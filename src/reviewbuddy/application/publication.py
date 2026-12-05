"""Turn review decisions and failures into GitLab notes."""

import html
import re
from collections import Counter
from dataclasses import dataclass

from ..domain.merge_requests import DiffRefs
from ..domain.reviews import DiffPosition, ReviewDecision, Severity, Verdict

SEVERITY_ORDER: tuple[Severity, ...] = ("critical", "high", "medium", "low")


@dataclass(frozen=True)
class Note:
    """Hold a comment and its optional inline location."""

    body: str
    position: DiffPosition | None = None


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


def failure_note(head: str, reason: str) -> Note:
    """Explain which commit failed review and why."""
    return Note(
        "**ReviewBuddy · Review failed**\n\n"
        f"Review of commit `{head[:12]}` failed after retries.\n\n"
        f"**Reason** {_safe_text(reason, 500)}"
    )


def plan_publication(
    decision: ReviewDecision, refs: DiffRefs, auto_approve: bool
) -> PublicationPlan:
    """Format the findings and summary, and flag clean reviews for approval."""
    notes: list[Note] = []
    severity_counts: Counter[Severity] = Counter()
    for verified in decision.findings:
        finding = verified.finding
        severity_counts[finding.severity] += 1
        location = _safe_text(finding.path, 500)
        if finding.line > 0:
            location += f" · {finding.side} line {finding.line}"
        body = (
            f"**[{finding.severity.upper()}]** {_safe_text(finding.title, 180)}\n\n"
            f"**Location** {location}\n\n"
            f"**Impact** {_safe_text(finding.explanation, 1600)}\n\n"
            f"**Suggested fix** {_safe_text(finding.remediation, 1000)}"
        )
        notes.append(Note(body, verified.position))

    if decision.verdict == "incomplete":
        heading = "Review incomplete"
    elif decision.verdict == "clean":
        heading = "No actionable findings"
    else:
        heading = f"{len(notes)} actionable finding{'s' if len(notes) != 1 else ''}"
    summary = f"**ReviewBuddy · {heading}**\n\nReviewed commit `{refs.head_sha[:12]}`."
    if severity_counts:
        breakdown = ", ".join(
            f"{severity_counts[severity]} {severity}"
            for severity in SEVERITY_ORDER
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
    return PublicationPlan(
        notes, summary, decision.verdict, auto_approve and decision.verdict == "clean"
    )
