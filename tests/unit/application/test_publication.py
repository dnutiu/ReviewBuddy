"""Verify formatting and approval decisions for GitLab notes."""

import pytest

from reviewbuddy.application.publication import (
    OpenReviewNote,
    failure_note,
    finding_fingerprint,
    open_thread_from_note,
    plan_publication,
    started_note,
)
from reviewbuddy.domain.reviews import (
    CodeSuggestion,
    DiffPosition,
    Finding,
    OpenThread,
    ReviewDecision,
    VerifiedFinding,
)


@pytest.mark.parametrize(
    ("verdict", "auto_approve", "expected"),
    [
        ("clean", True, True),
        ("clean", False, False),
        ("incomplete", True, False),
    ],
)
def test_publication_allows_approval_only_for_configured_clean_reviews(
    refs, verdict, auto_approve, expected
):
    decision = ReviewDecision(verdict, [], "", [])

    plan = plan_publication(decision, refs, auto_approve)

    assert plan.approve is expected
    assert "**Severity**" not in plan.summary


def test_summary_escapes_markup_and_reports_the_number_of_omitted_limitations(refs):
    decision = ReviewDecision(
        verdict="incomplete",
        findings=[],
        summary="Check <tag>\n   and `literal`.",
        limitations=[f"Limit {index}" for index in range(12)],
    )

    plan = plan_publication(decision, refs, auto_approve=True)

    assert plan.summary.startswith("**📝 ReviewBuddy · Review incomplete**")
    assert f"I couldn’t complete my review of commit `{refs.head_sha[:12]}`." in (
        plan.summary.splitlines()
    )
    assert "Check &lt;tag&gt; and \\`literal\\`." in plan.summary
    assert "- Limit 9\n- 2 additional limitations" in plan.summary
    assert "Limit 10" not in plan.summary


@pytest.mark.parametrize("verdict", ["findings", "incomplete"])
def test_summary_counts_findings_in_descending_severity_order(refs, verdict):
    findings = [
        VerifiedFinding(
            Finding(
                severity,
                f"file-{index}.py",
                "file",
                0,
                "Missing default",
                "Value may be absent.",
                "Set the default.",
            ),
            None,
        )
        for index, severity in enumerate(("low", "high", "critical", "high", "medium"))
    ]
    decision = ReviewDecision(verdict, findings, "", [])

    plan = plan_publication(decision, refs, auto_approve=True)

    assert (
        "**Severity** 🚨 1 critical, 🔴 2 high, ⚠️ 1 medium, 💡 1 low"
        in plan.summary.splitlines()
    )
    assert [note.body.splitlines()[0] for note in plan.findings] == [
        "**💡 [LOW]** Missing default",
        "**🔴 [HIGH]** Missing default",
        "**🚨 [CRITICAL]** Missing default",
        "**🔴 [HIGH]** Missing default",
        "**⚠️ [MEDIUM]** Missing default",
    ]


def test_file_level_finding_has_no_inline_position_or_approval(refs):
    finding = Finding(
        "medium",
        "change.md",
        "file",
        0,
        "Missing default",
        "Value may be absent.",
        "Set the default.",
    )
    decision = ReviewDecision("findings", [VerifiedFinding(finding, None)], "", [])

    plan = plan_publication(decision, refs, auto_approve=True)

    assert not plan.approve
    assert "1 actionable finding" in plan.summary
    assert "**Severity** ⚠️ 1 medium" in plan.summary.splitlines()
    (note,) = plan.findings
    assert note.position is None
    assert note.resolvable is True
    assert "**Location** change.md" in note.body.splitlines()


@pytest.mark.parametrize(
    ("start", "replacement", "expected"),
    [
        (
            105,
            "    check()\n    return value",
            "````suggestion:-0+0\n    check()\n    return value\n````",
        ),
        (
            104,
            "```python\nreturn value\n```\n",
            "````suggestion:-1+0\n```python\nreturn value\n```\n````",
        ),
        (4, "return value", None),
        (105, "\n  \t", None),
        (105, "    code\n````", None),
    ],
)
def test_publication_formats_usable_suggestions(refs, start, replacement, expected):
    suggestion = CodeSuggestion(start, 105, replacement)
    finding = Finding(
        "medium",
        "new.py",
        "new",
        105,
        "Missing check",
        "Invalid input.",
        "Add a check.",
        suggestion,
    )
    position = DiffPosition(refs, "old.py", "new.py", "new", 105)
    decision = ReviewDecision(
        "findings", [VerifiedFinding(finding, position, suggestion)], "", []
    )

    (note,) = plan_publication(decision, refs, auto_approve=False).findings

    assert note.inline_suggestion == expected
    assert "**Suggested fix** Add a check." in note.body


def test_failure_note_collapses_whitespace_escapes_markup_and_limits_the_reason(refs):
    note = failure_note(refs.head_sha, "<retry>\n *failed* " + "x" * 600)

    assert note.position is None
    assert note.body.startswith("**⚠️ ReviewBuddy · Review failed**")
    assert f"`{refs.head_sha[:12]}`" in note.body
    expected_prefix = r"**Reason** &lt;retry&gt; \*failed\* "
    assert note.body.splitlines()[-1] == expected_prefix + "x" * (
        500 - len("<retry>\n *failed* ")
    )


def test_started_note_mentions_the_commit_and_diff_range(refs):
    note = started_note(refs, estimated_duration="~2-3 minutes")

    assert note.position is None
    assert note.body.startswith("**👀 ReviewBuddy · Review started**")
    assert f"`{refs.head_sha[:12]}`" in note.body
    assert f"`{refs.base_sha[:12]}..{refs.head_sha[:12]}`" in note.body
    assert "**Estimated duration** ~2-3 minutes" in note.body.splitlines()
    assert "**Estimated duration**" not in started_note(refs).body


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(12.34, "12.3s"), (59.96, "1m 0s"), (135.2, "2m 15s"), (3665.0, "1h 1m 5s")],
)
def test_summary_includes_formatted_review_duration(refs, seconds, expected):
    decision = ReviewDecision("clean", [], "", [])

    plan = plan_publication(
        decision, refs, auto_approve=False, duration_seconds=seconds
    )

    assert f"**Duration** {expected}" in plan.summary.splitlines()


def test_finding_fingerprint_distinguishes_lines_and_ignores_non_findings(refs):
    line_42 = (
        "**🔴 [HIGH]** Missing  Null Check\n\n"
        "**Location** src/app.py · new line 42\n\n"
        "**Impact** Crash."
    )
    line_99 = (
        "**🔴 [HIGH]** Missing Null Check\n\n"
        "**Location** src/app.py · new line 99\n\n"
        "**Impact** Crash."
    )
    assert finding_fingerprint(line_42) == (
        "src/app.py · new line 42",
        "missing null check",
    )
    assert finding_fingerprint(line_42) != finding_fingerprint(line_99)
    assert finding_fingerprint(started_note(refs).body) is None
    assert finding_fingerprint(failure_note(refs.head_sha, "Error").body) is None


def test_open_thread_from_note_unescapes_paths_and_ignores_unresolvable():
    inline_note = OpenReviewNote(
        body=(
            r"**🔴 [HIGH]** Missing `check`"
            "\n\n"
            r"**Location** src/my\_app.py · new line 42"
            "\n\n"
            "**Impact** Crash."
        ),
        discussion_id="disc-1",
        resolvable=True,
        has_replies=True,
    )
    file_note = OpenReviewNote(
        body=(
            "**⚠️ [MEDIUM]** Unused file\n\n"
            r"**Location** docs/my\_guide.md"
        ),
        discussion_id="disc-2",
        resolvable=True,
    )
    unresolvable = OpenReviewNote(
        body=file_note.body, discussion_id="disc-3", resolvable=False
    )

    assert open_thread_from_note(inline_note) == OpenThread(
        discussion_id="disc-1",
        severity="high",
        path="src/my_app.py",
        side="new",
        line=42,
        title="Missing `check`",
        has_replies=True,
    )
    assert open_thread_from_note(file_note) == OpenThread(
        discussion_id="disc-2",
        severity="medium",
        path="docs/my_guide.md",
        side="file",
        line=0,
        title="Unused file",
        has_replies=False,
    )
    assert open_thread_from_note(unresolvable) is None
