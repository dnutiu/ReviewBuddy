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
class Finding:
    """Describe a problem, its location, its impact, and a suggested fix."""

    severity: Severity
    path: str
    side: Literal["old", "new", "file"]
    line: int
    title: str
    explanation: str
    remediation: str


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
    """Pair a checked finding with its optional inline location."""

    finding: Finding
    position: DiffPosition | None


@dataclass(frozen=True)
class ReviewDecision:
    """Hold the verdict and findings the service can publish."""

    verdict: Verdict
    findings: list[VerifiedFinding]
    summary: str
    limitations: list[str]


def _finding_position(
    finding: Finding, patch: Patch, refs: DiffRefs
) -> DiffPosition | None:
    """Find the added or removed line named by a finding."""
    for file in patch.files:
        if (
            finding.side == "new"
            and finding.path == file.new_path
            and finding.line in file.additions
        ):
            return DiffPosition(refs, file.old_path, file.new_path, "new", finding.line)
        if (
            finding.side == "old"
            and finding.path == file.old_path
            and finding.line in file.removals
        ):
            return DiffPosition(refs, file.old_path, file.new_path, "old", finding.line)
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
        position = _finding_position(finding, patch, refs)
        if position is None and not (
            finding.side == "file"
            and finding.line == 0
            and finding.path in changed_paths
        ):
            limitations.append(
                "A reported finding could not be verified against a changed line."
            )
            continue
        key = (
            finding.path,
            finding.side,
            finding.line,
            finding.title.casefold().strip(),
        )
        if key in seen:
            continue
        seen.add(key)
        findings.append(VerifiedFinding(finding, position))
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
