"""Define review results and check findings against the actual code changes."""

from dataclasses import dataclass, field
from typing import Literal

from .merge_requests import DiffRefs

# These values describe the overall outcome of a review.
Verdict = Literal["findings", "clean", "incomplete"]
# These levels describe the effect of an individual finding.
Severity = Literal["critical", "high", "medium", "low"]
# A line can belong to the version before or after a change.
DiffSide = Literal["old", "new"]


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
