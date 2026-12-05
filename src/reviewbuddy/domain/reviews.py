"""Define review results and check findings against the actual code changes."""

import re
from dataclasses import dataclass, field
from typing import Literal

from .merge_requests import DiffRefs

# These values describe the overall outcome of a review.
Verdict = Literal["findings", "clean", "incomplete"]
# These levels describe the effect of an individual finding.
Severity = Literal["critical", "high", "medium", "low"]
# A line can belong to the version before or after a change.
DiffSide = Literal["old", "new"]

# Cap each individual file patch at 2 MiB and a whole MR at 10 review parts.
MAX_FILE_PATCH_BYTES = 2 * 1024 * 1024
MAX_REVIEW_PARTS = 10
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


@dataclass
class FileDiff:
    """Hold one file's changes and the line numbers they affect."""

    old_path: str
    new_path: str
    patch: str = ""
    additions: set[int] = field(default_factory=set)
    removals: set[int] = field(default_factory=set)


@dataclass
class Patch:
    """Hold the available file diffs and explain any gaps in coverage."""

    files: list[FileDiff] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CodeSuggestion:
    """Replace an inclusive range of lines on the new side of a diff."""

    start_line: int
    end_line: int
    replacement: str


@dataclass(frozen=True)
class Finding:
    """Describe a problem, its location, its impact, and a suggested fix."""

    severity: Severity
    path: str
    side: Literal["old", "new", "file"]
    line: int
    title: str
    explanation: str
    remediation: str
    suggestion: CodeSuggestion | None = None


@dataclass(frozen=True)
class ReviewResult:
    """Hold the review engine's verdict, summary, and proposed findings."""

    verdict: Verdict
    summary: str
    findings: list[Finding]


@dataclass(frozen=True)
class DiffPosition:
    """Identify a changed line in a specific merge request diff."""

    refs: DiffRefs
    old_path: str
    new_path: str
    side: DiffSide
    line: int


@dataclass(frozen=True)
class VerifiedFinding:
    """Pair a finding with its verified inline location and suggestion."""

    finding: Finding
    position: DiffPosition | None
    suggestion: CodeSuggestion | None = None


@dataclass(frozen=True)
class FileSummary:
    """Summarize one changed file for cross-part review context."""

    old_path: str
    new_path: str
    additions: int
    removals: int
    has_patch: bool


@dataclass(frozen=True)
class FindingDigest:
    """Carry a compact summary of an already-reported finding across review parts."""

    path: str
    side: Literal["old", "new", "file"]
    line: int
    severity: Severity
    title: str


@dataclass(frozen=True)
class ReviewPart:
    """Hold one chunk of file diffs to review in a single model run."""

    index: int
    total: int
    files: list[FileDiff]


@dataclass(frozen=True)
class ReviewPartContext:
    """Provide whole-MR context and prior findings to one part of a split review."""

    index: int
    total: int
    changed_files: list[FileSummary]
    prior_findings: list[FindingDigest]


def part_patch_bytes(context_tokens: int | None, max_patch_bytes: int) -> int:
    """Derive the per-part patch byte budget from model context and review ceiling."""
    if context_tokens is None:
        return max(2_000, max_patch_bytes)
    # Reserve half the context window for prompts, tool calls, and output (~4 bytes/token).
    context_budget = context_tokens * 2
    return max(2_000, min(context_budget, max_patch_bytes))


def _split_file_diff(file: FileDiff, max_part_bytes: int) -> list[FileDiff]:
    """Split an oversized file diff along hunk boundaries, keeping the diff header."""
    lines = file.patch.split("\n")
    hunk_starts = [
        index for index, line in enumerate(lines) if _HUNK_HEADER.match(line)
    ]
    if len(hunk_starts) <= 1:
        return [file]

    header = "\n".join(lines[: hunk_starts[0]])
    header_bytes = len(header.encode("utf-8")) + 1
    hunks = [
        "\n".join(
            lines[
                start : (
                    hunk_starts[position + 1]
                    if position + 1 < len(hunk_starts)
                    else len(lines)
                )
            ]
        )
        for position, start in enumerate(hunk_starts)
    ]

    pieces: list[FileDiff] = []
    current_hunks: list[str] = []
    current_bytes = header_bytes
    for hunk in hunks:
        hunk_bytes = len(hunk.encode("utf-8")) + 1
        if current_hunks and current_bytes + hunk_bytes > max_part_bytes:
            pieces.append(
                FileDiff(
                    file.old_path,
                    file.new_path,
                    header + "\n" + "\n".join(current_hunks),
                    file.additions,
                    file.removals,
                )
            )
            current_hunks = [hunk]
            current_bytes = header_bytes + hunk_bytes
        else:
            current_hunks.append(hunk)
            current_bytes += hunk_bytes
    if current_hunks:
        pieces.append(
            FileDiff(
                file.old_path,
                file.new_path,
                header + "\n" + "\n".join(current_hunks),
                file.additions,
                file.removals,
            )
        )
    return pieces


def split_patch(
    patch: Patch,
    max_part_bytes: int,
    *,
    max_parts: int = MAX_REVIEW_PARTS,
) -> list[ReviewPart] | None:
    """Pack file diffs into bounded parts, returning None if the MR exceeds max_parts."""
    budget = max(2_000, max_part_bytes)
    units: list[FileDiff] = []
    for file in patch.files:
        if not file.patch:
            continue
        if len(file.patch.encode("utf-8")) > budget:
            units.extend(_split_file_diff(file, budget))
        else:
            units.append(file)
    if not units:
        return []

    grouped: list[list[FileDiff]] = []
    current: list[FileDiff] = []
    current_bytes = 0
    for unit in units:
        size = len(unit.patch.encode("utf-8"))
        if current and current_bytes + size > budget:
            grouped.append(current)
            current = [unit]
            current_bytes = size
        else:
            current.append(unit)
            current_bytes += size
    if current:
        grouped.append(current)

    if len(grouped) > max_parts:
        return None
    total = len(grouped)
    return [
        ReviewPart(index=index, total=total, files=files)
        for index, files in enumerate(grouped, 1)
    ]


@dataclass(frozen=True)
class ReviewDecision:
    """Hold the verdict and findings the service can publish."""

    verdict: Verdict
    findings: list[VerifiedFinding]
    summary: str
    limitations: list[str]


def _new_line_suggestion(finding: Finding, file: FileDiff) -> CodeSuggestion | None:
    """Check that the suggestion replaces only adjacent added lines."""
    suggestion = finding.suggestion
    if suggestion is None or not (
        1 <= suggestion.start_line <= finding.line <= suggestion.end_line
    ):
        return None
    if all(
        line in file.additions
        for line in range(suggestion.start_line, suggestion.end_line + 1)
    ):
        return suggestion
    return None


def _inline_finding(
    finding: Finding, patch: Patch, refs: DiffRefs
) -> VerifiedFinding | None:
    """Check the finding's line and any suggested replacement against the diff."""
    for file in patch.files:
        if (
            finding.side == "new"
            and finding.path == file.new_path
            and finding.line in file.additions
        ):
            position = DiffPosition(
                refs, file.old_path, file.new_path, "new", finding.line
            )
            return VerifiedFinding(
                finding, position, _new_line_suggestion(finding, file)
            )
        if (
            finding.side == "old"
            and finding.path == file.old_path
            and finding.line in file.removals
        ):
            position = DiffPosition(
                refs, file.old_path, file.new_path, "old", finding.line
            )
            return VerifiedFinding(finding, position)
    return None


def evaluate_review(
    result: ReviewResult, patch: Patch, refs: DiffRefs
) -> ReviewDecision:
    """Check proposed findings and decide how complete the review is.

    Keep findings that point to a changed line or file, and remove duplicates.
    Incomplete coverage or an invalid finding makes the review incomplete.
    """
    findings: list[VerifiedFinding] = []
    limitations = patch.limitations.copy()
    seen: set[tuple[str, str, int, str]] = set()
    changed_paths = {
        path for file in patch.files for path in (file.old_path, file.new_path)
    }
    for finding in result.findings[:20]:
        verified = _inline_finding(finding, patch, refs)
        if verified is None:
            if not (
                finding.side == "file"
                and finding.line == 0
                and finding.path in changed_paths
            ):
                limitations.append(
                    "A reported finding could not be verified against a changed line."
                )
                continue
            verified = VerifiedFinding(finding, None)
        key = (
            finding.path,
            finding.side,
            finding.line,
            finding.title.casefold().strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        findings.append(verified)
    if len(result.findings) > 20:
        limitations.append("Publication is limited to 20 findings.")
    if result.verdict == "incomplete":
        limitations.append(
            "The reviewer reported insufficient context for a complete review."
        )

    clean = result.verdict == "clean" and not limitations and not result.findings
    if limitations or (not findings and not clean):
        return ReviewDecision(
            "incomplete",
            findings,
            "",
            list(
                dict.fromkeys(
                    limitations or ["The reported outcome could not be verified."]
                )
            ),
        )

    verdict: Verdict = "clean" if clean else "findings"
    # A model summary may contain unsupported findings when its verdict changes.
    summary = result.summary if result.verdict == verdict else ""
    return ReviewDecision(verdict, findings, summary, [])
