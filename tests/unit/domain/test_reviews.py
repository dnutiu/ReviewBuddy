"""Verify findings and verdicts against the changed paths and lines."""

from dataclasses import replace

import pytest

from reviewbuddy.domain.reviews import (
    CodeSuggestion,
    DiffPosition,
    FileDiff,
    Finding,
    Patch,
    ReviewResult,
    evaluate_review,
)


@pytest.fixture
def diff():
    return Patch(files=[FileDiff("old.conf", "new.conf", additions={7}, removals={5})])


@pytest.fixture
def finding():
    return Finding(
        "medium",
        "new.conf",
        "new",
        7,
        "Missing default",
        "A value may be absent.",
        "Use a default.",
    )


@pytest.mark.parametrize(
    ("path", "side", "line"),
    [
        ("old.conf", "old", 5),
        ("new.conf", "new", 7),
        ("old.conf", "file", 0),
        ("new.conf", "file", 0),
    ],
)
def test_valid_findings_keep_the_appropriate_position(
    diff, refs, finding, path, side, line
):
    suggestion = CodeSuggestion(line, line, "default = 1")
    proposed = replace(finding, path=path, side=side, line=line, suggestion=suggestion)

    decision = evaluate_review(
        ReviewResult("findings", "One finding", [proposed]), diff, refs
    )

    assert decision.verdict == "findings"
    assert decision.summary == "One finding"
    assert decision.limitations == []
    assert [verified.finding for verified in decision.findings] == [proposed]
    expected = (
        None
        if side == "file"
        else DiffPosition(refs, "old.conf", "new.conf", side, line)
    )
    assert decision.findings[0].position == expected
    assert decision.findings[0].suggestion == (suggestion if side == "new" else None)


@pytest.mark.parametrize(
    ("start", "end", "valid"),
    [(6, 8, True), (8, 8, False), (7, 10, False), (7, 6, False)],
)
def test_suggestion_includes_its_anchor_and_only_adjacent_added_lines(
    diff, refs, finding, start, end, valid
):
    diff.files[0].additions.update({6, 8, 10})
    suggestion = CodeSuggestion(start, end, "default = 1")
    finding = replace(finding, suggestion=suggestion)

    decision = evaluate_review(ReviewResult("findings", "", [finding]), diff, refs)

    assert decision.verdict == "findings"
    assert decision.limitations == []
    (verified,) = decision.findings
    assert verified.finding == finding
    assert verified.suggestion == (suggestion if valid else None)


@pytest.mark.parametrize(
    ("path", "side", "line"),
    [
        ("old.conf", "new", 7),
        ("new.conf", "old", 5),
        ("new.conf", "new", 8),
        ("new.conf", "file", 7),
        ("other.conf", "file", 0),
    ],
)
def test_invalid_findings_make_the_review_incomplete_without_dropping_valid_findings(
    diff,
    refs,
    finding,
    path,
    side,
    line,
):
    invalid = replace(finding, path=path, side=side, line=line)

    decision = evaluate_review(
        ReviewResult("findings", "Unsupported summary", [invalid, finding, invalid]),
        diff,
        refs,
    )

    assert decision.verdict == "incomplete"
    assert decision.summary == ""
    assert [verified.finding for verified in decision.findings] == [finding]
    assert decision.limitations == [
        "A reported finding could not be verified against a changed line."
    ]
    assert diff.limitations == []


def test_duplicate_titles_on_the_same_line_are_only_published_once(diff, refs, finding):
    duplicate = replace(finding, title=f" {finding.title.upper()} ", severity="low")
    distinct = replace(finding, title="Invalid type")

    decision = evaluate_review(
        ReviewResult("findings", "", [finding, duplicate, distinct]), diff, refs
    )

    assert [verified.finding for verified in decision.findings] == [finding, distinct]
    assert decision.verdict == "findings"


def test_model_summary_is_dropped_when_the_verdict_changes(diff, refs, finding):
    decision = evaluate_review(
        ReviewResult("clean", "Nothing to report", [finding]), diff, refs
    )

    assert decision.verdict == "findings"
    assert decision.summary == ""


def test_review_publication_caps_findings_and_marks_the_review_incomplete(
    diff, refs, finding
):
    findings = [replace(finding, title=f"Finding {index}") for index in range(21)]

    decision = evaluate_review(
        ReviewResult("findings", "21 findings", findings), diff, refs
    )

    assert decision.verdict == "incomplete"
    assert decision.limitations == ["Publication is limited to 20 findings."]
    assert [verified.finding for verified in decision.findings] == findings[:20]


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [
        ("findings", "The reported outcome could not be verified."),
        (
            "incomplete",
            "The reviewer reported insufficient context for a complete review.",
        ),
    ],
)
def test_review_requires_a_supported_outcome(diff, refs, verdict, expected):
    decision = evaluate_review(ReviewResult(verdict, "Summary", []), diff, refs)

    assert decision.verdict == "incomplete"
    assert decision.limitations == [expected]
    assert decision.summary == ""
