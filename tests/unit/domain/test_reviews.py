"""Verify findings and verdicts against the changed paths and lines."""

from dataclasses import replace

import pytest

from reviewbuddy.domain.reviews import (
    CodeSuggestion,
    DiffPosition,
    FileDiff,
    Finding,
    FindingAnchorIssue,
    Patch,
    ReviewResult,
    diagnose_finding_anchors,
    evaluate_review,
    part_patch_bytes,
    split_patch,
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


@pytest.mark.parametrize(
    ("context_tokens", "max_patch_bytes", "expected"),
    [
        (None, 120_000, 120_000),
        (1_000_000, 500_000, 500_000),
        (32_000, 500_000, 64_000),
        (500, 120_000, 2_000),
    ],
)
def test_part_patch_bytes_derives_budget_from_context_and_ceiling(
    context_tokens, max_patch_bytes, expected
):
    assert part_patch_bytes(context_tokens, max_patch_bytes) == expected


def test_split_patch_packs_files_and_splits_oversized_file_on_hunk_boundaries():
    hunk_a = "@@ -1,2 +1,2 @@\n-old\n+" + "a" * 1200
    hunk_b = "@@ -20,2 +20,2 @@\n-old\n+" + "b" * 1200
    big_file = FileDiff(
        "big.py",
        "big.py",
        f"diff --git a/big.py b/big.py\n{hunk_a}\n{hunk_b}",
        {1, 20},
        {1, 20},
    )
    small_file = FileDiff("small.py", "small.py", "@@ -1 +1 @@\n+x\n", {1}, set())
    empty_file = FileDiff("binary.bin", "binary.bin", "")

    parts = split_patch(
        Patch([big_file, small_file, empty_file]),
        max_part_bytes=2000,
    )

    assert parts is not None
    assert len(parts) == 2
    assert [(part.index, part.total) for part in parts] == [(1, 2), (2, 2)]
    assert [file.new_path for file in parts[0].files] == ["big.py"]
    assert hunk_a in parts[0].files[0].patch
    assert hunk_b not in parts[0].files[0].patch
    assert [file.new_path for file in parts[1].files] == ["big.py", "small.py"]
    assert hunk_b in parts[1].files[0].patch


def test_split_patch_returns_none_when_diff_exceeds_max_parts():
    files = [
        FileDiff(f"f{i}.py", f"f{i}.py", "@@ -1 +1 @@\n+" + "x" * 1800, {1}, set())
        for i in range(4)
    ]

    assert split_patch(Patch(files), max_part_bytes=2000, max_parts=3) is None
    assert split_patch(Patch([FileDiff("bin.png", "bin.png", "")]), 2000) == []


def test_split_patch_subsplits_single_oversized_hunk_preserving_line_numbers():
    lines = [f"+line_{i:03d}_" + "x" * 90 for i in range(1, 41)]
    patch_text = (
        "diff --git a/big.py b/big.py\n"
        "new file mode 100644\n"
        "@@ -0,0 +1,40 @@\n" + "\n".join(lines) + "\n"
    )
    big_file = FileDiff("big.py", "big.py", patch_text, set(range(1, 41)), set())

    parts = split_patch(Patch([big_file]), max_part_bytes=2000)

    assert parts is not None
    assert len(parts) >= 2
    for part in parts:
        total = sum(len(file.patch.encode("utf-8")) for file in part.files)
        assert total <= 2000
    assert "@@ -0,0 +1," in parts[0].files[0].patch
    assert "+line_001_" in parts[0].files[0].patch
    assert "+line_040_" in parts[-1].files[0].patch
    # Subsequent sub-hunk headers must advance the new-side line number accurately.
    second_patch = parts[1].files[0].patch
    assert "@@ -0,0 +1," not in second_patch
    assert "diff --git a/big.py b/big.py" in second_patch


def test_split_patch_returns_none_when_single_line_exceeds_budget():
    minified = FileDiff(
        "bundle.js",
        "bundle.js",
        "diff --git a/bundle.js b/bundle.js\n@@ -0,0 +1,1 @@\n+" + "x" * 2500 + "\n",
        {1},
        set(),
    )

    assert split_patch(Patch([minified]), max_part_bytes=2000) is None


def test_split_patch_packs_smaller_files_into_earlier_part_with_slack():
    files = [
        FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+" + "a" * 1200, {1}, set()),
        FileDiff("b.py", "b.py", "@@ -1 +1 @@\n+" + "b" * 1400, {1}, set()),
        FileDiff("c.py", "c.py", "@@ -1 +1 @@\n+" + "c" * 700, {1}, set()),
    ]

    parts = split_patch(Patch(files), max_part_bytes=2000)

    assert parts is not None
    assert len(parts) == 2
    assert [file.new_path for file in parts[0].files] == ["a.py", "c.py"]
    assert [file.new_path for file in parts[1].files] == ["b.py"]


def test_diagnose_finding_anchors_accepts_valid_lines_files_and_suggestions(
    diff, finding
):
    diff.files[0].additions.update({6, 7, 8})
    valid_findings = [
        replace(finding, suggestion=CodeSuggestion(6, 8, "default = 1")),
        replace(finding, path="old.conf", side="old", line=5),
        replace(finding, path="new.conf", side="file", line=0),
    ]

    assert diagnose_finding_anchors(valid_findings, diff) == []


def test_diagnose_finding_anchors_reports_nearby_lines_and_rename_mismatches(
    diff, finding
):
    diff.files[0].additions.update({10, 12, 30})
    diff.files[0].removals.update({2, 5, 9})
    findings = [
        replace(finding, path="new.conf", side="new", line=11),
        replace(finding, path="old.conf", side="new", line=7),
        replace(finding, path="old.conf", side="old", line=6),
        replace(finding, path="new.conf", side="old", line=5),
        replace(finding, path="other_part.py", side="new", line=3),
        replace(finding, path="unknown.py", side="new", line=1),
        replace(finding, path="new.conf", side="file", line=7),
    ]

    issues = diagnose_finding_anchors(
        findings, diff, other_changed_paths={"other_part.py"}
    )

    assert len(issues) == 7
    assert issues[0] == FindingAnchorIssue(
        0,
        "new.conf",
        "new",
        11,
        "Line is not an added line in the diff for this file.",
        nearby_valid_lines=(7, 10, 12, 30),
    )
    assert "use new_path 'new.conf'" in issues[1].reason
    assert issues[2].nearby_valid_lines == (2, 5, 9)
    assert "use old_path 'old.conf'" in issues[3].reason
    assert "another review part" in issues[4].reason
    assert "not a changed file" in issues[5].reason
    assert "line=0" in issues[6].reason


def test_diagnose_finding_anchors_flags_invalid_suggestions(diff, finding):
    diff.files[0].additions.update(set(range(1, 130)))
    diff.files[0].additions.discard(9)
    findings = [
        replace(finding, line=7, suggestion=CodeSuggestion(7, 10, "fixed")),
        replace(finding, line=10, suggestion=CodeSuggestion(10, 115, "fixed")),
        replace(finding, line=7, suggestion=CodeSuggestion(7, 7, "````\ncode")),
        replace(
            finding,
            path="old.conf",
            side="old",
            line=5,
            suggestion=CodeSuggestion(5, 5, "fixed"),
        ),
        replace(
            finding,
            path="new.conf",
            side="file",
            line=0,
            suggestion=CodeSuggestion(1, 1, "fixed"),
        ),
    ]

    issues = diagnose_finding_anchors(findings, diff)

    assert len(issues) == 5
    assert "non-added lines (9)" in (issues[0].suggestion_issue or "")
    assert "100-line limit" in (issues[1].suggestion_issue or "")
    assert "four-backtick" in (issues[2].suggestion_issue or "")
    assert "side='new'" in (issues[3].suggestion_issue or "")
    assert "side='new'" in (issues[4].suggestion_issue or "")
