"""Turn review decisions and failures into GitLab notes."""

import html
import re
from collections import Counter
from dataclasses import dataclass

from ..domain.merge_requests import DiffRefs
from ..domain.reviews import (
    DiffPosition,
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


@dataclass(frozen=True)
class Note:
    """Hold a comment, with an optional inline location and suggestion block."""

    body: str
    position: DiffPosition | None = None
    inline_suggestion: str | None = None


@dataclass(frozen=True)
class PublicationPlan:
    """Keep the notes, summary, verdict, and approval decision for a review."""

    findings: list[Note]
    summary: str
    verdict: Verdict
    approve: bool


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


def started_note(refs: DiffRefs) -> Note:
    """Announce that ReviewBuddy has started reviewing the merge request diff."""
    return Note(
        "**👀 ReviewBuddy · Review started**\n\n"
        f"I started reviewing commit `{refs.head_sha[:12]}` "
        f"(diff `{refs.base_sha[:12]}..{refs.head_sha[:12]}`)."
    )


def failure_note(head: str, reason: str) -> Note:
    """Explain which commit failed review and why."""
    return Note(
        "**⚠️ ReviewBuddy · Review failed**\n\n"
        f"I couldn’t finish reviewing commit `{head[:12]}`.\n\n"
        f"**Reason** {_safe_text(reason, 500)}"
    )


def plan_publication(
    decision: ReviewDecision,
    refs: DiffRefs,
    auto_approve: bool,
    *,
    duration_seconds: float | None = None,
) -> PublicationPlan:
    """Format the findings and summary, and flag clean reviews for approval."""
    notes: list[Note] = []
    severity_counts: Counter[Severity] = Counter()
    for verified in decision.findings:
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

    commit = f"`{refs.head_sha[:12]}`"
    if decision.verdict == "incomplete":
        heading = "Review incomplete"
        intro = f"I couldn’t complete my review of commit {commit}."
    else:
        heading = (
            "No actionable findings"
            if decision.verdict == "clean"
            else f"{len(notes)} actionable finding{'s' if len(notes) != 1 else ''}"
        )
        intro = f"Thanks for the update! I reviewed commit {commit}."
    summary = f"**📝 ReviewBuddy · {heading}**\n\n{intro}"
    if severity_counts:
        breakdown = ", ".join(
            f"{emoji} {severity_counts[severity]} {severity}"
            for severity, emoji in SEVERITY_EMOJI.items()
            if severity_counts[severity]
        )
        summary += f"\n\n**Severity** {breakdown}"
    if decision.summary.strip():
        summary += f"\n\n{_safe_text(decision.summary, 700)}"
    if decision.limitations:
        summary += "\n\n" + "\n".join(
            f"- {_safe_text(reason, 500)}" for reason in decision.limitations[:10]
        )
        if len(decision.limitations) > 10:
            summary += f"\n- {len(decision.limitations) - 10} additional limitations"
    if duration_seconds is not None:
        summary += f"\n\n**Duration** {_format_duration(duration_seconds)}"
    return PublicationPlan(
        notes, summary, decision.verdict, auto_approve and decision.verdict == "clean"
    )
