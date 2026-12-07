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

# Cap each individual file patch at 2 MiB, a whole MR at 10 parts, and 20 published findings.
MAX_FILE_PATCH_BYTES = 2 * 1024 * 1024
MAX_REVIEW_PARTS = 10
MAX_PUBLISHED_FINDINGS = 20
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_SYNTHETIC_HUNK_OVERHEAD = 48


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
class OpenThread:
    """Summarize an unresolved ReviewBuddy thread from an earlier commit."""

    discussion_id: str
    severity: Severity
    path: str
    side: Literal["old", "new", "file"]
    line: int
    title: str
    has_replies: bool = False


@dataclass(frozen=True)
class ReviewResult:
    """Hold the review engine's verdict, summary, proposed findings, and thread status."""

    verdict: Verdict
    summary: str
    findings: list[Finding]
    resolved_thread_ids: list[str] = field(default_factory=list)
    still_open_thread_ids: list[str] = field(default_factory=list)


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


def _split_oversized_hunk(
    header_bytes: int, hunk: str, max_part_bytes: int
) -> list[str]:
    """Split one oversized unified diff hunk on line boundaries with valid headers."""
    hunk_lines = hunk.split("\n")
    match = _HUNK_HEADER.match(hunk_lines[0])
    if not match or len(hunk_lines) <= 2:
        return [hunk]

    body_lines = hunk_lines[1:]
    trailing_newline = bool(body_lines) and body_lines[-1] == ""
    if trailing_newline:
        body_lines = body_lines[:-1]
    if not body_lines:
        return [hunk]

    old_line, new_line = map(int, match.groups())
    sub_old_start, sub_new_start = old_line, new_line
    sub_old_count = sub_new_count = 0
    sub_lines: list[str] = []
    sub_bytes = header_bytes + _SYNTHETIC_HUNK_OVERHEAD
    pieces: list[str] = []

    def flush(*, final: bool = False) -> None:
        nonlocal sub_old_start, sub_new_start, sub_old_count, sub_new_count, sub_bytes
        if not sub_lines:
            return
        sub_header = (
            f"@@ -{sub_old_start},{sub_old_count} +{sub_new_start},{sub_new_count} @@"
        )
        body = "\n".join(sub_lines)
        if final and trailing_newline:
            body += "\n"
        pieces.append(f"{sub_header}\n{body}")
        sub_lines.clear()
        sub_old_start, sub_new_start = old_line, new_line
        sub_old_count = sub_new_count = 0
        sub_bytes = header_bytes + _SYNTHETIC_HUNK_OVERHEAD

    for line in body_lines:
        line_bytes = len(line.encode("utf-8")) + 1
        if (
            sub_lines
            and not line.startswith("\\")
            and sub_bytes + line_bytes > max_part_bytes
        ):
            flush()
        sub_lines.append(line)
        sub_bytes += line_bytes
        if line.startswith("+"):
            new_line += 1
            sub_new_count += 1
        elif line.startswith("-"):
            old_line += 1
            sub_old_count += 1
        elif line.startswith(" "):
            old_line += 1
            new_line += 1
            sub_old_count += 1
            sub_new_count += 1

    flush(final=True)
    return pieces or [hunk]


def _split_file_diff(file: FileDiff, max_part_bytes: int) -> list[FileDiff]:
    """Split an oversized file diff along hunk or line boundaries, keeping the diff header."""
    lines = file.patch.split("\n")
    hunk_starts = [
        index for index, line in enumerate(lines) if _HUNK_HEADER.match(line)
    ]
    if not hunk_starts:
        return [file]

    header = "\n".join(lines[: hunk_starts[0]])
    prefix = f"{header}\n" if header else ""
    header_bytes = len(prefix.encode("utf-8"))
    raw_hunks = [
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
    hunks: list[str] = []
    for hunk in raw_hunks:
        if header_bytes + len(hunk.encode("utf-8")) > max_part_bytes:
            hunks.extend(_split_oversized_hunk(header_bytes, hunk, max_part_bytes))
        else:
            hunks.append(hunk)

    pieces: list[FileDiff] = []
    current_hunks: list[str] = []
    current_bytes = header_bytes
    for hunk in hunks:
        hunk_bytes = len(hunk.encode("utf-8")) + (1 if current_hunks else 0)
        if current_hunks and current_bytes + hunk_bytes > max_part_bytes:
            pieces.append(
                FileDiff(
                    file.old_path,
                    file.new_path,
                    prefix + "\n".join(current_hunks),
                    file.additions,
                    file.removals,
                )
            )
            current_hunks = [hunk]
            current_bytes = header_bytes + len(hunk.encode("utf-8"))
        else:
            current_hunks.append(hunk)
            current_bytes += hunk_bytes
    if current_hunks:
        pieces.append(
            FileDiff(
                file.old_path,
                file.new_path,
                prefix + "\n".join(current_hunks),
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
    """Pack file diffs into bounded parts, returning None if the MR exceeds limits."""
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
    group_bytes: list[int] = []
    for unit in units:
        size = len(unit.patch.encode("utf-8"))
        if size > budget:
            return None
        if grouped and group_bytes[-1] + size <= budget:
            grouped[-1].append(unit)
            group_bytes[-1] += size
            continue
        placed = False
        for index in range(len(grouped) - 1):
            if group_bytes[index] + size <= budget:
                grouped[index].append(unit)
                group_bytes[index] += size
                placed = True
                break
        if not placed:
            grouped.append([unit])
            group_bytes.append(size)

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


@dataclass(frozen=True)
class FindingAnchorIssue:
    """Describe why a candidate finding or its code suggestion cannot anchor cleanly."""

    finding_index: int
    path: str
    side: Literal["old", "new", "file"]
    line: int
    reason: str
    nearby_valid_lines: tuple[int, ...] = ()
    suggestion_issue: str | None = None


def _nearest_lines(valid: set[int], target: int, limit: int = 8) -> tuple[int, ...]:
    """Return up to limit valid line numbers closest to target, sorted ascending."""
    if not valid:
        return ()
    closest = sorted(valid, key=lambda number: (abs(number - target), number))[:limit]
    return tuple(sorted(closest))


def _diagnose_suggestion(finding: Finding, additions: set[int]) -> str | None:
    """Explain why a code suggestion would be dropped during publication, if invalid."""
    suggestion = finding.suggestion
    if suggestion is None:
        return None
    if finding.side != "new":
        return "Suggestions are only valid on added lines (side='new'); set suggestion to null."
    if not (1 <= suggestion.start_line <= finding.line <= suggestion.end_line):
        return "Suggestion start_line..end_line must be positive and include the finding's line."
    if (
        max(finding.line - suggestion.start_line, suggestion.end_line - finding.line)
        > 100
    ):
        return (
            "Suggestion range exceeds GitLab's 100-line limit from the anchored line."
        )
    replacement = suggestion.replacement.replace("\r\n", "\n")
    if not replacement.strip() or any(
        token in replacement for token in ("````", "\r", "\0")
    ):
        return (
            "Suggestion replacement must be non-empty and cannot contain four-backtick "
            "fences or control characters."
        )
    missing = [
        number
        for number in range(suggestion.start_line, suggestion.end_line + 1)
        if number not in additions
    ]
    if missing:
        sample = ", ".join(map(str, missing[:8]))
        return (
            f"Suggestion range includes non-added lines ({sample}); limit it to "
            "consecutive added lines or set suggestion to null."
        )
    return None


def diagnose_finding_anchors(
    findings: list[Finding],
    patch: Patch,
    *,
    other_changed_paths: set[str] | None = None,
) -> list[FindingAnchorIssue]:
    """Check candidate findings and suggestions against diff lines for pre-publication repair."""
    changed_paths = {
        path for file in patch.files for path in (file.old_path, file.new_path)
    }
    extra_paths = (other_changed_paths or set()) - changed_paths
    issues: list[FindingAnchorIssue] = []

    for index, finding in enumerate(findings):
        if finding.side == "new":
            matches = [file for file in patch.files if file.new_path == finding.path]
            if not matches:
                if finding.path in extra_paths:
                    reason = (
                        "Path is changed in another review part; inspect its diff "
                        "with read_patch or drop if already covered."
                    )
                elif renamed := [
                    file.new_path
                    for file in patch.files
                    if file.old_path == finding.path
                ]:
                    reason = (
                        f"Path matches old_path of a renamed file; use new_path "
                        f"'{renamed[0]}' for side='new'."
                    )
                else:
                    reason = "Path is not a changed file in this merge request."
                issues.append(
                    FindingAnchorIssue(
                        index, finding.path, finding.side, finding.line, reason
                    )
                )
                continue
            additions = set().union(*(file.additions for file in matches))
            if finding.line not in additions:
                issues.append(
                    FindingAnchorIssue(
                        index,
                        finding.path,
                        finding.side,
                        finding.line,
                        "Line is not an added line in the diff for this file.",
                        nearby_valid_lines=_nearest_lines(additions, finding.line),
                    )
                )
                continue
            if suggestion_issue := _diagnose_suggestion(finding, additions):
                issues.append(
                    FindingAnchorIssue(
                        index,
                        finding.path,
                        finding.side,
                        finding.line,
                        "Finding line is valid, but its code suggestion is invalid.",
                        suggestion_issue=suggestion_issue,
                    )
                )
        elif finding.side == "old":
            matches = [file for file in patch.files if file.old_path == finding.path]
            if not matches:
                if finding.path in extra_paths:
                    reason = (
                        "Path is changed in another review part; inspect its diff "
                        "with read_patch or drop if already covered."
                    )
                elif renamed := [
                    file.old_path
                    for file in patch.files
                    if file.new_path == finding.path
                ]:
                    reason = (
                        f"Path matches new_path of a renamed file; use old_path "
                        f"'{renamed[0]}' for side='old'."
                    )
                else:
                    reason = "Path is not a changed file in this merge request."
                issues.append(
                    FindingAnchorIssue(
                        index, finding.path, finding.side, finding.line, reason
                    )
                )
                continue
            removals = set().union(*(file.removals for file in matches))
            if finding.line not in removals:
                issues.append(
                    FindingAnchorIssue(
                        index,
                        finding.path,
                        finding.side,
                        finding.line,
                        "Line is not a removed line in the diff for this file.",
                        nearby_valid_lines=_nearest_lines(removals, finding.line),
                    )
                )
                continue
            if suggestion_issue := _diagnose_suggestion(finding, set()):
                issues.append(
                    FindingAnchorIssue(
                        index,
                        finding.path,
                        finding.side,
                        finding.line,
                        "Finding line is valid, but its code suggestion is invalid.",
                        suggestion_issue=suggestion_issue,
                    )
                )
        else:
            if finding.path not in changed_paths and finding.path not in extra_paths:
                issues.append(
                    FindingAnchorIssue(
                        index,
                        finding.path,
                        finding.side,
                        finding.line,
                        "Path is not a changed file in this merge request.",
                    )
                )
                continue
            if finding.line != 0:
                issues.append(
                    FindingAnchorIssue(
                        index,
                        finding.path,
                        finding.side,
                        finding.line,
                        "File-level findings must use line=0.",
                    )
                )
                continue
            if suggestion_issue := _diagnose_suggestion(finding, set()):
                issues.append(
                    FindingAnchorIssue(
                        index,
                        finding.path,
                        finding.side,
                        finding.line,
                        "Finding location is valid, but its code suggestion is invalid.",
                        suggestion_issue=suggestion_issue,
                    )
                )
    return issues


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
    for finding in result.findings[:MAX_PUBLISHED_FINDINGS]:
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
    if len(result.findings) > MAX_PUBLISHED_FINDINGS:
        limitations.append(
            f"Publication is limited to {MAX_PUBLISHED_FINDINGS} findings."
        )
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
