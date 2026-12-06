"""Turn review decisions and failures into GitLab notes."""

import html
import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal, cast

from ..domain.merge_requests import DiffRefs
from ..domain.reviews import (
    DiffPosition,
    FindingDigest,
    OpenThread,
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
REVIEW_STARTED_HEADING = "**👀 ReviewBuddy · Review started**"
_FINDING_HEADING = re.compile(
    r"^\*\*[^*]*\[(?P<severity>CRITICAL|HIGH|MEDIUM|LOW)\]\*\*\s+(?P<title>.+)$",
    re.IGNORECASE,
)
_FINDING_LOCATION = re.compile(r"^\*\*Location\*\*\s+(.+)$")
_LOCATION_WITH_LINE = re.compile(r"^(.+?)\s+·\s+(old|new)\s+line\s+(\d+)$")
_SAFE_ESCAPED = re.compile(r"\\([\\`*_{}\[\]()!#@|])")
_SEVERITY_PREFIX = "**Severity** "


@dataclass(frozen=True)
class _FindingNote:
    severity: Severity
    title: str
    location: str

    def fingerprint(self) -> tuple[str, str]:
        return (
            " ".join(self.location.split()).casefold(),
            " ".join(self.title.split()).casefold(),
        )


def _parse_finding_note(body: str) -> _FindingNote | None:
    """Read the severity, title, and location of a published finding."""
    lines = body.splitlines()
    if not lines:
        return None
    heading = _FINDING_HEADING.match(lines[0].strip())
    if not heading:
        return None
    for line in lines[1:6]:
        location = _FINDING_LOCATION.match(line.strip())
        if location:
            return _FindingNote(
                cast(Severity, heading["severity"].lower()),
                heading["title"],
                location[1],
            )
    return None


def finding_fingerprint(body: str) -> tuple[str, str] | None:
    """Extract a normalized (location, title) key from a ReviewBuddy finding note."""
    finding = _parse_finding_note(body)
    return finding.fingerprint() if finding else None


def _unescape_safe_text(value: str) -> str:
    """Reverse _safe_text escaping for structured comparison and model context."""
    return html.unescape(_SAFE_ESCAPED.sub(r"\1", value))


def open_thread_from_note(note: "OpenReviewNote") -> OpenThread | None:
    """Parse an unresolved, resolvable ReviewBuddy finding note into an OpenThread."""
    if not note.resolvable or not note.discussion_id:
        return None
    parsed = _parse_finding_note(note.body)
    if parsed is None:
        return None
    if match := _LOCATION_WITH_LINE.fullmatch(parsed.location.strip()):
        path = _unescape_safe_text(match[1])
        side = cast(Literal["old", "new", "file"], match[2])
        line = int(match[3])
    else:
        path = _unescape_safe_text(parsed.location.strip())
        side = "file"
        line = 0
    return OpenThread(
        discussion_id=note.discussion_id,
        severity=parsed.severity,
        path=path,
        side=side,
        line=line,
        title=_unescape_safe_text(parsed.title),
        has_replies=note.has_replies,
    )


@dataclass(frozen=True)
class Note:
    """Hold a comment, with an optional inline location and suggestion block."""

    body: str
    position: DiffPosition | None = None
    inline_suggestion: str | None = None
    resolvable: bool = False


@dataclass(frozen=True)
class OpenReviewNote:
    """Represent an unresolved ReviewBuddy note on a merge request."""

    body: str
    discussion_id: str | None = None
    resolvable: bool = False
    has_replies: bool = False


@dataclass(frozen=True)
class PublicationPlan:
    """Keep the notes, summary, verdict, and approval decision for a review."""

    findings: list[Note]
    summary: str
    verdict: Verdict
    approve: bool
    finding_count: int | None = None
    fingerprints: tuple[tuple[str, str], ...] | None = None
    resolved_thread_ids: tuple[str, ...] = ()
    still_open_thread_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ChunkPlan:
    """Keep one review part's verified notes, summary, verdict, and digests."""

    findings: list[Note]
    summary: str
    verdict: Verdict
    limitations: list[str]
    severity_counts: dict[Severity, int]
    digests: list[FindingDigest]
    resolved_thread_ids: tuple[str, ...] = ()
    still_open_thread_ids: tuple[str, ...] = ()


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
        f"{REVIEW_STARTED_HEADING}\n\n"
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
        notes.append(
            Note(body, verified.position, _suggestion_block(verified), resolvable=True)
        )
    return notes, severity_counts


def _finding_heading(count: int) -> str:
    if not count:
        return "No actionable findings"
    return f"{count} actionable finding{'s' if count != 1 else ''}"


def _format_severity(counts: Counter[Severity]) -> str:
    breakdown = ", ".join(
        f"{emoji} {counts[severity]} {severity}"
        for severity, emoji in SEVERITY_EMOJI.items()
        if counts[severity]
    )
    return f"{_SEVERITY_PREFIX}{breakdown}"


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
        heading = _finding_heading(finding_count)
        intro = f"Thanks for the update! I reviewed commit {commit}."
    summary = f"{REVIEW_SUMMARY_PREFIX}{heading}**\n\n{intro}"
    if severity_counts:
        summary += f"\n\n{_format_severity(severity_counts)}"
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


def summary_with_open_findings(
    plan: PublicationPlan, open_notes: list[OpenReviewNote]
) -> tuple[str, int]:
    """Update the saved summary using the actionable findings still open in GitLab."""
    findings: dict[tuple[str, str], _FindingNote] = {}
    for note in open_notes:
        if finding := _parse_finding_note(note.body):
            findings.setdefault(finding.fingerprint(), finding)

    count = len(findings)
    heading, intro, *details = plan.summary.split("\n\n")
    if plan.verdict != "incomplete":
        heading = f"{REVIEW_SUMMARY_PREFIX}{_finding_heading(count)}**"
    if details and details[0].startswith(_SEVERITY_PREFIX):
        details.pop(0)
    if not findings:
        return "\n\n".join([heading, intro, *details]), count

    counts = Counter(finding.severity for finding in findings.values())
    findings_list = "\n".join(
        f"- {emoji} **[{severity.upper()}]** {finding.title} · {finding.location}"
        for severity, emoji in SEVERITY_EMOJI.items()
        for finding in findings.values()
        if finding.severity == severity
    )
    return "\n\n".join(
        [heading, intro, _format_severity(counts), findings_list, *details]
    ), count


def plan_chunk_publication(
    decision: ReviewDecision,
    refs: DiffRefs,
    *,
    resolved_thread_ids: tuple[str, ...] = (),
    still_open_thread_ids: tuple[str, ...] = (),
) -> ChunkPlan:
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
        resolved_thread_ids=resolved_thread_ids,
        still_open_thread_ids=still_open_thread_ids,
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
    still_open_ids: set[str] = set()
    resolved_ids: set[str] = set()
    for index, chunk in enumerate(chunks, 1):
        severity_counts.update(chunk.severity_counts)
        total_findings += len(chunk.findings)
        limitations.extend(chunk.limitations)
        still_open_ids.update(chunk.still_open_thread_ids)
        resolved_ids.update(chunk.resolved_thread_ids)
        if chunk.summary.strip():
            summaries.append(f"Part {index}/{len(chunks)}: {chunk.summary.strip()}")
    resolved_ids -= still_open_ids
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
    fingerprints = tuple(
        sorted(
            {
                fp
                for chunk in chunks
                for note in chunk.findings
                if (fp := finding_fingerprint(note.body)) is not None
            }
        )
    )
    return PublicationPlan(
        findings=[],
        summary=summary,
        verdict=verdict,
        approve=auto_approve and verdict == "clean",
        finding_count=total_findings,
        fingerprints=fingerprints,
        resolved_thread_ids=tuple(sorted(resolved_ids)),
        still_open_thread_ids=tuple(sorted(still_open_ids)),
    )


def plan_publication(
    decision: ReviewDecision,
    refs: DiffRefs,
    auto_approve: bool,
    *,
    duration_seconds: float | None = None,
    resolved_thread_ids: tuple[str, ...] = (),
    still_open_thread_ids: tuple[str, ...] = (),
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
        notes,
        summary,
        decision.verdict,
        auto_approve and decision.verdict == "clean",
        resolved_thread_ids=resolved_thread_ids,
        still_open_thread_ids=still_open_thread_ids,
    )
