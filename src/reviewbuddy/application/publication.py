"""Turn review decisions and failures into GitLab notes."""

import html
import re
from collections import Counter
from dataclasses import dataclass

from ..domain.merge_requests import DiffRefs
from ..domain.reviews import (
    DiffPosition,
    FindingDigest,
    ReviewDecision,
    Severity,
    Verdict,
    VerifiedFinding,
)

# List the most serious findings first in the summary.
SEVERITY_EMOJI: dict[Severity, str] = {
    "critical": "🚨",
    "high": "🔴",
    "medium": "⚠️",
    "low": "💡",
}

REVIEW_SUMMARY_PREFIX = "**📝 ReviewBuddy · "
_FINDING_HEADING = re.compile(
    r"^\*\*[^*]*\[(?:CRITICAL|HIGH|MEDIUM|LOW)\]\*\*\s+(.+)$", re.IGNORECASE
)
_FINDING_LOCATION = re.compile(r"^\*\*Location\*\*\s+(.+)$")


def finding_fingerprint(body: str) -> tuple[str, str] | None:
    """Extract a normalized (location, title) key from a ReviewBuddy finding note."""
    lines = body.splitlines()
    if not lines:
        return None
    heading = _FINDING_HEADING.match(lines[0].strip())
    if not heading:
        return None
    title = " ".join(heading.group(1).split()).casefold()
    for line in lines[1:6]:
        location = _FINDING_LOCATION.match(line.strip())
        if location:
            normalized_location = " ".join(location.group(1).split()).casefold()
            if normalized_location and title:
                return (normalized_location, title)
    return None


@dataclass(frozen=True)
class Note:
    """Hold a comment, with an optional inline location and suggestion block."""

    body: str
    position: DiffPosition | None = None
    inline_suggestion: str | None = None


@dataclass(frozen=True)
class OpenReviewNote:
    """Represent an unresolved ReviewBuddy note on a merge request."""

    body: str
    discussion_id: str | None = None
    resolvable: bool = False


@dataclass(frozen=True)
class PublicationPlan:
    """Keep the notes, summary, verdict, and approval decision for a review."""

    findings: list[Note]
    summary: str
    verdict: Verdict
    approve: bool


@dataclass(frozen=True)
class ChunkPlan:
    """Keep one review part's verified notes, summary, verdict, and digests."""

    findings: list[Note]
    summary: str
    verdict: Verdict
    limitations: list[str]
    severity_counts: dict[Severity, int]
    digests: list[FindingDigest]


def _safe_text(value: str, limit: int) -> str:
    """Shorten text, put it on one line, and escape markup characters."""
    text = " ".join(value[:limit].split())
    return re.sub(r"([\\`*_{}\[\]()!#@|])", r"\\\1", html.escape(text, quote=False))


def _suggestion_block(verified: VerifiedFinding) -> str | None:
    """Format the verified replacement as a GitLab suggestion block."""
    position = verified.position
    suggestion = verified.suggestion
    if position is None or suggestion is None:
        return None

    above = position.line - suggestion.start_line
    below = suggestion.end_line - position.line
    # GitLab limits the range to 100 lines on either side of the anchor.
    if max(above, below) > 100:
        return None

    replacement = suggestion.replacement.replace("\r\n", "\n")
    fence = "````"
    if not replacement.strip() or any(
        token in replacement for token in (fence, "\r", "\0")
    ):
        return None
    if not replacement.endswith("\n"):
        replacement += "\n"
    return f"{fence}suggestion:-{above}+{below}\n{replacement}{fence}"


def _format_duration(seconds: float) -> str:
    """Format an elapsed review duration in human-readable units."""
    elapsed = max(0.0, seconds)
    if round(elapsed, 1) < 60:
        return f"{elapsed:.1f}s"
    minutes, secs = divmod(round(elapsed), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    return f"{minutes}m {secs}s"


def started_note(refs: DiffRefs, estimated_duration: str | None = None) -> Note:
    """Announce that ReviewBuddy has started reviewing the merge request diff."""
    body = (
        "**👀 ReviewBuddy · Review started**\n\n"
        f"I started reviewing commit `{refs.head_sha[:12]}` "
        f"(diff `{refs.base_sha[:12]}..{refs.head_sha[:12]}`)."
    )
    if estimated_duration and estimated_duration.strip():
        body += f"\n\n**Estimated duration** {_safe_text(estimated_duration, 80)}"
    return Note(body)


def failure_note(head: str, reason: str) -> Note:
    """Explain which commit failed review and why."""
    return Note(
        "**⚠️ ReviewBuddy · Review failed**\n\n"
        f"I couldn’t finish reviewing commit `{head[:12]}`.\n\n"
        f"**Reason** {_safe_text(reason, 500)}"
    )


def _format_finding_notes(
    findings: list[VerifiedFinding],
) -> tuple[list[Note], Counter[Severity]]:
    """Format verified findings into GitLab notes and count their severities."""
    notes: list[Note] = []
    severity_counts: Counter[Severity] = Counter()
    for verified in findings:
        finding = verified.finding
        severity = finding.severity
        severity_counts[severity] += 1
        location = _safe_text(finding.path, 500)
        if finding.line > 0:
            location += f" · {finding.side} line {finding.line}"
        body = (
            f"**{SEVERITY_EMOJI[severity]} [{severity.upper()}]** "
            f"{_safe_text(finding.title, 180)}\n\n"
            f"**Location** {location}\n\n"
            f"**Impact** {_safe_text(finding.explanation, 1600)}\n\n"
            f"**Suggested fix** {_safe_text(finding.remediation, 1000)}"
        )
        notes.append(Note(body, verified.position, _suggestion_block(verified)))
    return notes, severity_counts


def _format_summary(
    *,
    verdict: Verdict,
    finding_count: int,
    severity_counts: Counter[Severity],
    summary_text: str,
    limitations: list[str],
    refs: DiffRefs,
    duration_seconds: float | None = None,
    summary_limit: int = 700,
) -> str:
    """Render the final ReviewBuddy summary comment for a merge request."""
    commit = f"`{refs.head_sha[:12]}`"
    if verdict == "incomplete":
        heading = "Review incomplete"
        intro = f"I couldn’t complete my review of commit {commit}."
    else:
        heading = (
            "No actionable findings"
            if verdict == "clean"
            else f"{finding_count} actionable finding{'s' if finding_count != 1 else ''}"
        )
        intro = f"Thanks for the update! I reviewed commit {commit}."
    summary = f"{REVIEW_SUMMARY_PREFIX}{heading}**\n\n{intro}"
    if severity_counts:
        breakdown = ", ".join(
            f"{emoji} {severity_counts[severity]} {severity}"
            for severity, emoji in SEVERITY_EMOJI.items()
            if severity_counts[severity]
        )
        summary += f"\n\n**Severity** {breakdown}"
    if summary_text.strip():
        summary += f"\n\n{_safe_text(summary_text, summary_limit)}"
    if limitations:
        summary += "\n\n" + "\n".join(
            f"- {_safe_text(reason, 500)}" for reason in limitations[:10]
        )
        if len(limitations) > 10:
            summary += f"\n- {len(limitations) - 10} additional limitations"
    if duration_seconds is not None:
        summary += f"\n\n**Duration** {_format_duration(duration_seconds)}"
    return summary


def plan_chunk_publication(decision: ReviewDecision, refs: DiffRefs) -> ChunkPlan:
    """Format one review part's verified findings and compact digests."""
    notes, severity_counts = _format_finding_notes(decision.findings)
    digests = [
        FindingDigest(
            verified.finding.path,
            verified.finding.side,
            verified.finding.line,
            verified.finding.severity,
            verified.finding.title,
        )
        for verified in decision.findings
    ]
    return ChunkPlan(
        findings=notes,
        summary=decision.summary,
        verdict=decision.verdict,
        limitations=list(decision.limitations),
        severity_counts=dict(severity_counts),
        digests=digests,
    )


def combine_chunk_publications(
    chunks: list[ChunkPlan],
    patch_limitations: list[str],
    refs: DiffRefs,
    auto_approve: bool,
    *,
    duration_seconds: float | None = None,
) -> PublicationPlan:
    """Merge completed chunk results into the final summary and approval decision."""
    severity_counts: Counter[Severity] = Counter()
    total_findings = 0
    limitations = list(patch_limitations)
    summaries: list[str] = []
    for index, chunk in enumerate(chunks, 1):
        severity_counts.update(chunk.severity_counts)
        total_findings += len(chunk.findings)
        limitations.extend(chunk.limitations)
        if chunk.summary.strip():
            summaries.append(f"Part {index}/{len(chunks)}: {chunk.summary.strip()}")
    unique_limitations = list(dict.fromkeys(limitations))

    if unique_limitations or any(chunk.verdict == "incomplete" for chunk in chunks):
        verdict: Verdict = "incomplete"
    elif total_findings:
        verdict = "findings"
    else:
        verdict = "clean"

    combined_summary = " ".join(summaries) if verdict != "incomplete" else ""
    summary = _format_summary(
        verdict=verdict,
        finding_count=total_findings,
        severity_counts=severity_counts,
        summary_text=combined_summary,
        limitations=unique_limitations,
        refs=refs,
        duration_seconds=duration_seconds,
        summary_limit=1400,
    )
    return PublicationPlan(
        findings=[],
        summary=summary,
        verdict=verdict,
        approve=auto_approve and verdict == "clean",
    )


def plan_publication(
    decision: ReviewDecision,
    refs: DiffRefs,
    auto_approve: bool,
    *,
    duration_seconds: float | None = None,
) -> PublicationPlan:
    """Format the findings and summary, and flag clean reviews for approval."""
    notes, severity_counts = _format_finding_notes(decision.findings)
    summary = _format_summary(
        verdict=decision.verdict,
        finding_count=len(notes),
        severity_counts=severity_counts,
        summary_text=decision.summary,
        limitations=decision.limitations,
        refs=refs,
        duration_seconds=duration_seconds,
    )
    return PublicationPlan(
        notes, summary, decision.verdict, auto_approve and decision.verdict == "clean"
    )
