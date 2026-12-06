"""Exercise the review workflow with SQLite and simulated external services."""

import json
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from unittest.mock import Mock, call

import httpx
import pytest

from reviewbuddy.application.ports import (
    CodeCheckout,
    MergeRequestGateway,
    MergeRequestUnavailable,
    ReviewEngine,
    ReviewFailure,
)
from reviewbuddy.application.publication import OpenReviewNote, finding_fingerprint
from reviewbuddy.application.repositories import Job
from reviewbuddy.application.review import (
    DiffPending,
    ReviewMergeRequest,
    report_review_failure,
)
from reviewbuddy.domain.merge_requests import Project
from reviewbuddy.domain.reviews import (
    CodeSuggestion,
    DiffPosition,
    FileDiff,
    Finding,
    Patch,
    ReviewResult,
)
from reviewbuddy.infrastructure.sqlite import SqliteProjectMemoryRepository


@pytest.fixture
def job(merge_request, refs):
    return Job(
        "webhook", merge_request.target_project_id, merge_request.iid, refs.head_sha, 1
    )


@pytest.fixture
def gateway(project, merge_request):
    gateway = Mock(spec=MergeRequestGateway)
    gateway.project.return_value = project
    gateway.merge_request.return_value = merge_request
    gateway.published_markers.return_value = set()
    gateway.open_review_notes.return_value = []
    gateway.approve.return_value = True

    def publish(_project_id, _iid, note, _marker):
        if finding_fingerprint(note.body) is not None:
            gateway.open_review_notes.return_value.append(OpenReviewNote(note.body))

    gateway.publish.side_effect = publish
    return gateway


@pytest.fixture
def source():
    source = Mock()
    source.patch.return_value = Patch(
        files=[
            FileDiff(
                "old.conf",
                "new.conf",
                "@@ -5,1 +7,1 @@\n-old_value\n+new_value\n",
                {7},
                {5},
            ),
        ]
    )
    return source


@pytest.fixture
def reviewer(gateway, source, jobs, tmp_path):
    checkout = Mock(spec=CodeCheckout)
    checkout.checkout.side_effect = lambda *args: nullcontext(source)
    engine = Mock(spec=ReviewEngine)
    engine.estimate_duration.return_value = "~1 minute"
    engine.review.return_value = ReviewResult("clean", "Clean.", [])
    return ReviewMergeRequest(
        merge_requests=gateway,
        checkout=checkout,
        engine=engine,
        plans=jobs,
        memory=SqliteProjectMemoryRepository(tmp_path / "memory.sqlite3"),
        origin="test",
        auto_approve=True,
    )


@pytest.mark.parametrize(
    ("approved", "expected"),
    [
        (True, "✅ I approved this revision."),
        (False, "GitLab declined the approval."),
    ],
)
def test_clean_review_approves_the_reviewed_sha(
    reviewer, gateway, job, approved, expected
):
    gateway.approve.return_value = approved

    reviewer.run(job)

    gateway.approve.assert_called_once_with(job.project_id, job.iid, job.head)
    assert len(gateway.publish.call_args_list) == 2
    started = gateway.publish.call_args_list[0].args[2].body
    summary = gateway.publish.call_args_list[1].args[2].body
    assert started.startswith("**👀 ReviewBuddy · Review started**")
    assert "**Estimated duration** ~1 minute" in started
    reviewer.engine.estimate_duration.assert_called_once_with(
        files_changed=1,
        lines_added=1,
        lines_removed=1,
        patch_bytes=len("@@ -5,1 +7,1 @@\n-old_value\n+new_value\n".encode()),
        parts=1,
    )
    assert summary.startswith("**📝 ReviewBuddy · No actionable findings**")
    assert "Thanks for the update!" in summary
    assert "**Duration** " in summary
    assert expected in summary
    assert gateway.mock_calls[-2:] == [
        call.publish(*gateway.publish.call_args.args),
        call.prune_review_comments(
            job.project_id, job.iid, gateway.publish.call_args.args[3]
        ),
    ]


def test_incomplete_diff_never_approves(reviewer, gateway, source, job):
    source.patch.return_value.limitations.append("Patch limit reached.")

    reviewer.run(job)

    gateway.approve.assert_not_called()
    assert "Review incomplete" in gateway.publish.call_args_list[-1].args[2].body


def test_empty_patch_skips_the_engine_and_publishes_an_incomplete_review(
    reviewer, gateway, source, job
):
    source.patch.return_value = Patch(
        limitations=["The merge request has no file changes."]
    )

    reviewer.run(job)

    reviewer.engine.review.assert_not_called()
    gateway.approve.assert_not_called()
    assert (
        "The merge request has no file changes."
        in gateway.publish.call_args_list[-1].args[2].body
    )


def test_new_diff_with_same_head_is_stale(reviewer, gateway, merge_request, refs, job):
    retargeted = replace(merge_request, diff_refs=replace(refs, start_sha="3" * 40))
    gateway.merge_request.side_effect = [merge_request, retargeted]

    reviewer.run(job)

    gateway.approve.assert_not_called()
    gateway.publish.assert_called_once()
    assert "Review started" in gateway.publish.call_args.args[2].body


@pytest.mark.parametrize("missing", ["diff_refs", "sha"])
def test_review_waits_for_gitlab_to_prepare_the_requested_revision(
    reviewer, gateway, merge_request, job, missing
):
    gateway.merge_request.return_value = replace(merge_request, **{missing: None})

    with pytest.raises(DiffPending, match="expected revision"):
        reviewer.run(job)

    reviewer.checkout.checkout.assert_not_called()
    gateway.publish.assert_not_called()


def test_pending_approval_resumes_the_saved_plan(reviewer, gateway, merge_request, job):
    gateway.merge_request.return_value = replace(merge_request, approval_pending=True)
    with pytest.raises(DiffPending, match="still preparing"):
        reviewer.run(job)
    gateway.approve.assert_not_called()
    gateway.publish.assert_called_once()
    assert "Review started" in gateway.publish.call_args.args[2].body

    gateway.merge_request.return_value = merge_request
    reviewer.run(job)
    reviewer.run(job)

    reviewer.engine.review.assert_called_once()
    gateway.approve.assert_called_once()
    assert len(gateway.publish.call_args_list) == 2
    assert "Review started" in gateway.publish.call_args_list[0].args[2].body
    assert "No actionable findings" in gateway.publish.call_args_list[1].args[2].body


def test_revision_changes_during_approval(reviewer, gateway, merge_request, job):
    retargeted = replace(merge_request, target_branch="release")
    gateway.merge_request.side_effect = [merge_request, merge_request, retargeted]

    reviewer.run(job)

    gateway.approve.assert_called_once()
    gateway.publish.assert_called_once()
    assert "Review started" in gateway.publish.call_args.args[2].body
    assert reviewer.memory.recall("gitlab_test_namespace_7", job.project_id) == []


def test_resume_after_inline_thread_was_accepted(reviewer, gateway, refs, job):
    finding = Finding(
        severity="medium",
        path="old.conf",
        side="old",
        line=5,
        title="Removed fallback",
        explanation="Existing clients require the fallback.",
        remediation="Preserve the fallback.",
    )
    reviewer.engine.review.return_value = ReviewResult("findings", "", [finding])
    gateway.publish.side_effect = [None, TimeoutError]
    with pytest.raises(TimeoutError):
        reviewer.run(job)
    gateway.prune_review_comments.assert_not_called()

    _, _, note, marker = gateway.publish.call_args_list[1].args
    assert note.position == DiffPosition(refs, "old.conf", "new.conf", "old", 5)
    gateway.published_markers.return_value = {marker}
    gateway.open_review_notes.return_value = [OpenReviewNote(note.body)]
    gateway.publish.reset_mock(side_effect=True)

    reviewer.run(job)

    reviewer.engine.review.assert_called_once()
    gateway.publish.assert_called_once()
    assert "1 actionable finding" in gateway.publish.call_args.args[2].body
    gateway.approve.assert_not_called()


def test_summary_cleanup_retries_without_reposting_the_review(reviewer, gateway, job):
    gateway.prune_review_comments.side_effect = [TimeoutError, None]
    with pytest.raises(TimeoutError):
        reviewer.run(job)

    _, _, note, marker = gateway.publish.call_args.args
    assert note.body.startswith("**📝 ReviewBuddy · ")
    gateway.published_markers.return_value = {marker}
    gateway.publish.reset_mock()

    report_review_failure(gateway, reviewer.plans, reviewer.origin, job, "Timed out.")
    reviewer.run(replace(job, attempts=2))
    reviewer.run(job)

    gateway.publish.assert_not_called()
    gateway.approve.assert_called_once()
    reviewer.engine.review.assert_called_once()
    assert gateway.prune_review_comments.call_args_list == [
        call(job.project_id, job.iid, marker),
        call(job.project_id, job.iid, marker),
    ]


@pytest.fixture
def note_transport(gitlab_gateway, gateway, job):
    """Run publication through the HTTP adapter with an in-memory GitLab note list."""
    accepted: list[str] = []
    mr_path = f"/api/v4/projects/{job.project_id}/merge_requests/{job.iid}"

    def connect(post_note):
        def handle(request):
            if request.method == "GET" and request.url.path == "/api/v4/user":
                return httpx.Response(200, json={"id": 1})
            if request.method == "GET" and request.url.path == f"{mr_path}/discussions":
                notes = [{"author": {"id": 1}, "body": body} for body in accepted]
                return httpx.Response(200, json=[{"notes": notes}])
            if request.method == "POST" and request.url.path in {
                f"{mr_path}/notes",
                f"{mr_path}/discussions",
            }:
                post_note(request, json.loads(request.content)["body"])
                return httpx.Response(201, json={})
            pytest.fail(
                f"Unexpected GitLab request: {request.method} {request.url.path}"
            )

        gitlab = gitlab_gateway(handle)
        gateway.published_markers.side_effect = gitlab.published_markers
        gateway.open_review_notes.side_effect = gitlab.open_review_notes
        gateway.publish.side_effect = gitlab.publish
        clients.callback(gitlab.close)

    with ExitStack() as clients:
        yield connect, accepted


def test_inline_suggestion_is_published_from_the_saved_plan_after_retry(
    reviewer, gateway, refs, job, note_transport
):
    finding = Finding(
        severity="medium",
        path="new.conf",
        side="new",
        line=7,
        title="Missing default",
        explanation="Existing clients expect a default.",
        remediation="Keep the default in the new config.",
        suggestion=CodeSuggestion(7, 7, "default_value = true"),
    )
    reviewer.engine.review.return_value = ReviewResult("findings", "", [finding])
    connect, accepted = note_transport
    inline_bodies = []

    def post_note(request, body):
        if request.url.path.endswith("/discussions"):
            position = json.loads(request.content)["position"]
            assert position["head_sha"] == refs.head_sha
            assert position["new_path"] == "new.conf"
            assert position["new_line"] == 7
            inline_bodies.append(body)
            if len(inline_bodies) == 1:
                raise httpx.ReadTimeout("GitLab timed out", request=request)
        accepted.append(body)

    connect(post_note)
    with pytest.raises(httpx.ReadTimeout):
        reviewer.run(job)
    reviewer.run(replace(job, attempts=2))

    started, inline, summary = accepted
    assert "Review started" in started
    assert inline_bodies == [inline, inline]
    assert "````suggestion:-0+0\ndefault_value = true\n````" in inline
    assert "<!-- reviewbuddy:" in inline
    assert "1 actionable finding" in summary
    reviewer.engine.review.assert_called_once()
    gateway.approve.assert_not_called()


@pytest.mark.parametrize(
    "retarget", [False, True], ids=["new-head", "same-head-retarget"]
)
def test_summary_can_land_after_revision_changes(
    reviewer, gateway, merge_request, refs, job, note_transport, retarget
):
    """Replay the stale summary race in StaleSummary.cfg."""
    reviewer.auto_approve = False
    connect, accepted = note_transport
    current = merge_request
    revision_at_acceptance = []
    gateway.merge_request.side_effect = lambda *_: current

    def post_note(_request, body):
        nonlocal current
        if "Review started" in body:
            accepted.append(body)
            return
        if retarget:
            current = replace(
                merge_request,
                target_branch="release",
                diff_refs=replace(refs, start_sha="3" * 40),
            )
        else:
            new_head = "3" * 40
            current = replace(
                merge_request, sha=new_head, diff_refs=replace(refs, head_sha=new_head)
            )
        accepted.append(body)
        revision_at_acceptance.append(current)

    connect(post_note)
    reviewer.run(job)

    assert len(accepted) == 2
    assert "Review started" in accepted[0]
    assert f"I reviewed commit `{refs.head_sha[:12]}`" in accepted[1]
    (stale,) = revision_at_acceptance
    assert not stale.matches_revision(refs, merge_request.target_branch)


def test_retry_can_duplicate_marker_while_original_post_is_in_flight(
    reviewer, job, note_transport
):
    """Replay the overlapping POST requests in DuplicateMarker.cfg."""
    finding = Finding(
        severity="medium",
        path="old.conf",
        side="old",
        line=5,
        title="Removed fallback",
        explanation="Clients fail.",
        remediation="Keep the fallback.",
    )
    reviewer.engine.review.return_value = ReviewResult("findings", "", [finding])
    connect, accepted = note_transport
    pending = None

    def post_note(http_request, body):
        nonlocal pending
        if http_request.url.path.endswith("/notes"):
            accepted.append(body)
        elif pending is None:
            pending = body
            raise httpx.ReadTimeout(
                "The first POST is still in flight", request=http_request
            )
        else:
            accepted.extend((pending, body))

    connect(post_note)
    with pytest.raises(httpx.ReadTimeout):
        reviewer.run(job)
    reviewer.run(replace(job, attempts=2))

    started, original, duplicate, summary = accepted
    assert "Review started" in started
    assert original == duplicate
    assert "<!-- reviewbuddy:" in original
    assert "1 actionable finding" in summary
    assert summary.count("Removed fallback") == 1
    reviewer.engine.review.assert_called_once()


def test_equal_mr_iids_and_revisions_are_reviewed_separately(
    reviewer, gateway, merge_request, job
):
    reviewer.run(job)

    gateway.project.return_value = Project(
        id=84, path_with_namespace="org/another-project", namespace_id=7
    )
    gateway.merge_request.return_value = replace(merge_request, target_project_id=84)
    reviewer.run(replace(job, project_id=84))

    assert gateway.approve.call_args_list == [
        call(42, job.iid, job.head),
        call(84, job.iid, job.head),
    ]
    assert [args[0] for args, _ in gateway.publish.call_args_list] == [42, 42, 84, 84]
    assert [args[0].id for args, _ in reviewer.checkout.checkout.call_args_list] == [
        42,
        84,
    ]
    assert [args[-1] for args, _ in reviewer.engine.review.call_args_list] == [[], []]
    assert (
        gateway.publish.call_args_list[1].args[3]
        != gateway.publish.call_args_list[3].args[3]
    )


def test_start_announcement_is_not_duplicated_when_review_retries_before_saving_plan(
    reviewer, gateway, refs, job, note_transport
):
    connect, accepted = note_transport
    connect(lambda _request, body: accepted.append(body))
    reviewer.engine.review.side_effect = [
        RuntimeError("Transient model error"),
        ReviewResult("clean", "Clean.", []),
    ]

    with pytest.raises(RuntimeError, match="Transient model error"):
        reviewer.run(job)
    reviewer.run(replace(job, attempts=2))

    started, summary = accepted
    assert f"`{refs.head_sha[:12]}`" in started
    assert f"`{refs.base_sha[:12]}..{refs.head_sha[:12]}`" in started
    assert "No actionable findings" in summary


def test_project_unavailable_to_service_account_is_not_reviewed(reviewer, gateway, job):
    gateway.project.side_effect = MergeRequestUnavailable(404)

    reviewer.run(job)

    reviewer.checkout.checkout.assert_not_called()
    reviewer.engine.review.assert_not_called()
    gateway.publish.assert_not_called()


def test_failure_comment_includes_reason_and_is_reused_on_retry(reviewer, gateway, job):
    report_review_failure(
        gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed."
    )
    project, iid, note, marker = gateway.publish.call_args.args
    assert (project, iid) == (job.project_id, job.iid)
    assert job.head[:12] in note.body
    assert "Git fetch failed." in note.body

    gateway.published_markers.return_value = {marker}
    report_review_failure(
        gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed."
    )

    gateway.publish.assert_called_once()


@pytest.mark.parametrize("changed_during_lookup", [False, True])
def test_failure_comment_is_skipped_for_superseded_revision(
    reviewer,
    gateway,
    merge_request,
    job,
    changed_during_lookup,
):
    stale = replace(merge_request, sha="3" * 40)
    gateway.merge_request.side_effect = (
        [merge_request, stale] if changed_during_lookup else [stale]
    )

    report_review_failure(
        gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed."
    )

    gateway.publish.assert_not_called()


def test_failure_comment_is_skipped_for_completed_review(reviewer, gateway, job):
    reviewer.run(job)
    gateway.publish.reset_mock()

    report_review_failure(
        gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed."
    )

    gateway.publish.assert_not_called()


def test_chunked_review_publishes_each_part_immediately_deduplicates_and_resumes(
    reviewer, gateway, source, job, note_transport
):
    reviewer.part_bytes = 2_000
    file_a = FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+" + "a" * 1600, {1}, set())
    file_b = FileDiff("b.py", "b.py", "@@ -1 +1 @@\n+" + "b" * 1600, {1}, set())
    source.patch.return_value = Patch([file_a, file_b])

    finding_a = Finding("high", "a.py", "new", 1, "Bug A", "Impact A.", "Fix A.")
    finding_b = Finding("low", "b.py", "new", 1, "Bug B", "Impact B.", "Fix B.")
    connect, accepted = note_transport
    connect(lambda _request, body: accepted.append(body))

    seen_contexts = []
    published_when_part2_ran = []

    def review_side_effect(project, mr, src, part_patch, history, *, part_context=None):
        seen_contexts.append(part_context)
        if part_context.index == 1:
            return ReviewResult("findings", "Found Bug A.", [finding_a])
        published_when_part2_ran.append(len(accepted))
        if len(published_when_part2_ran) == 1:
            raise ReviewFailure("Transient part 2 failure")
        # Return finding_a again to verify cross-part deduplication.
        return ReviewResult("findings", "Found Bug B.", [finding_a, finding_b])

    reviewer.engine.review.side_effect = review_side_effect

    with pytest.raises(ReviewFailure, match="Transient part 2 failure"):
        reviewer.run(job)

    # Part 1's finding was posted before part 2 even started.
    assert published_when_part2_ran == [2]
    assert len(accepted) == 2
    assert "Review started" in accepted[0]
    assert "Bug A" in accepted[1]

    # Retry skips part 1 (reuses saved chunk) and finishes part 2 + summary.
    reviewer.run(replace(job, attempts=2))

    assert len(seen_contexts) == 3
    assert [ctx.index for ctx in seen_contexts] == [1, 2, 2]
    assert seen_contexts[1].prior_findings[0].title == "Bug A"
    assert [f.new_path for f in seen_contexts[1].changed_files] == ["a.py", "b.py"]
    assert len(accepted) == 4
    assert "Bug B" in accepted[2]
    assert "2 actionable findings" in accepted[3]
    assert "🔴 1 high" in accepted[3]
    assert "💡 1 low" in accepted[3]
    assert "**Duration** " in accepted[3]
    gateway.approve.assert_not_called()


def test_chunked_review_fails_immediately_when_diff_exceeds_ten_parts(
    reviewer, source, job
):
    reviewer.part_bytes = 2_000
    source.patch.return_value = Patch(
        [
            FileDiff(f"f{i}.py", f"f{i}.py", "@@ -1 +1 @@\n+" + "x" * 1800, {1}, set())
            for i in range(11)
        ]
    )

    with pytest.raises(ReviewFailure, match="Diff too large") as error:
        reviewer.run(job)

    assert error.value.retryable is False
    reviewer.engine.review.assert_not_called()


def test_open_thread_suppresses_duplicate_finding_on_subsequent_commit(
    reviewer, gateway, merge_request, refs, job
):
    finding = Finding(
        severity="high",
        path="old.conf",
        side="old",
        line=5,
        title="Removed fallback",
        explanation="Existing clients require the fallback.",
        remediation="Preserve the fallback.",
    )
    reviewer.engine.review.return_value = ReviewResult("findings", "", [finding])

    # Commit 1 posts the finding thread.
    reviewer.run(job)
    first_finding_body = gateway.publish.call_args_list[1].args[2].body
    assert "Removed fallback" in first_finding_body

    # Commit 2 sees the finding thread still open (unresolved) on GitLab.
    new_head = "9" * 40
    next_refs = replace(refs, head_sha=new_head)
    gateway.merge_request.return_value = replace(
        merge_request, sha=new_head, diff_refs=next_refs
    )
    gateway.open_review_notes.return_value = [
        OpenReviewNote(first_finding_body, discussion_id="disc-1", resolvable=True)
    ]
    gateway.publish.reset_mock()

    reviewer.run(replace(job, key="webhook-2", head=new_head))

    # Only started + summary are posted; duplicate finding is skipped, thread stays open, and MR is not approved.
    bodies = [call.args[2].body for call in gateway.publish.call_args_list]
    assert len(bodies) == 2
    assert "Review started" in bodies[0]
    assert "1 actionable finding" in bodies[1]
    gateway.resolve_discussion.assert_not_called()
    gateway.approve.assert_not_called()

    # Once the thread is resolved, a subsequent commit posts the finding again.
    third_head = "a" * 40
    gateway.merge_request.return_value = replace(
        merge_request, sha=third_head, diff_refs=replace(refs, head_sha=third_head)
    )
    gateway.open_review_notes.return_value = []
    gateway.publish.reset_mock()

    reviewer.run(replace(job, key="webhook-3", head=third_head))

    bodies = [call.args[2].body for call in gateway.publish.call_args_list]
    assert len(bodies) == 3
    assert "Removed fallback" in bodies[1]


def test_fixed_threads_are_resolved_on_complete_review_but_not_on_incomplete(
    reviewer, gateway, merge_request, refs, source, job
):
    fixed_note = OpenReviewNote(
        "**🔴 [HIGH]** Fixed bug\n\n**Location** old.conf · old line 5\n\n**Impact** Bug.",
        discussion_id="disc-fixed",
        resolvable=True,
    )
    still_open_note = OpenReviewNote(
        "**⚠️ [MEDIUM]** Still broken\n\n**Location** new.conf · new line 7\n\n**Impact** Bug.",
        discussion_id="disc-open",
        resolvable=True,
    )
    gateway.open_review_notes.return_value = [fixed_note, still_open_note]

    # Incomplete review must NOT resolve any open threads.
    source.patch.return_value.limitations.append("Patch limit reached.")
    reviewer.engine.review.return_value = ReviewResult("clean", "Clean.", [])
    reviewer.run(job)
    gateway.resolve_discussion.assert_not_called()
    incomplete_summary = gateway.publish.call_args.args[2].body
    assert "Review incomplete" in incomplete_summary
    assert "Fixed bug · old.conf · old line 5" in incomplete_summary
    assert "Still broken · new.conf · new line 7" in incomplete_summary

    new_head = "8" * 40
    gateway.merge_request.return_value = replace(
        merge_request, sha=new_head, diff_refs=replace(refs, head_sha=new_head)
    )
    source.patch.return_value.limitations.clear()
    new_finding = Finding("low", "old.conf", "old", 5, "New issue", "Bug.", "Fix.")

    def resolve(_project_id, _iid, discussion_id):
        if discussion_id == "disc-fixed":
            gateway.open_review_notes.return_value.remove(fixed_note)
            return True
        return False

    gateway.resolve_discussion.side_effect = resolve
    reviewer.engine.review.return_value = ReviewResult("findings", "", [new_finding])
    reviewer.run(replace(job, key="webhook-2", head=new_head))

    assert gateway.resolve_discussion.call_args_list == [
        call(job.project_id, job.iid, "disc-fixed"),
        call(job.project_id, job.iid, "disc-open"),
    ]
    summary = gateway.publish.call_args.args[2].body
    assert summary.startswith("**📝 ReviewBuddy · 2 actionable findings**")
    assert "**Severity** ⚠️ 1 medium, 💡 1 low" in summary
    assert "Still broken · new.conf · new line 7" in summary
    assert "New issue · old.conf · old line 5" in summary
    assert "Fixed bug" not in summary


def test_clean_review_does_not_approve_if_an_earlier_finding_is_open(
    reviewer, gateway, job
):
    gateway.open_review_notes.return_value = [
        OpenReviewNote("**🔴 [HIGH]** Earlier issue\n\n**Location** old.conf")
    ]

    reviewer.run(job)

    summary = gateway.publish.call_args.args[2].body
    assert summary.startswith("**📝 ReviewBuddy · 1 actionable finding**")
    assert "Earlier issue · old.conf" in summary
    gateway.approve.assert_not_called()


def test_distinct_lines_with_same_path_and_title_are_both_published(
    reviewer, gateway, source, job
):
    source.patch.return_value = Patch(
        [
            FileDiff(
                "app.py",
                "app.py",
                "@@ -1,1 +1,2 @@\n+first\n+second\n",
                {1, 2},
                set(),
            )
        ]
    )
    first = Finding("high", "app.py", "new", 1, "Missing check", "Impact 1.", "Fix 1.")
    second = Finding("high", "app.py", "new", 2, "Missing check", "Impact 2.", "Fix 2.")
    reviewer.engine.review.return_value = ReviewResult("findings", "", [first, second])

    reviewer.run(job)

    bodies = [call.args[2].body for call in gateway.publish.call_args_list]
    assert len(bodies) == 4
    assert "app.py · new line 1" in bodies[1]
    assert "app.py · new line 2" in bodies[2]
    assert "2 actionable findings" in bodies[3]


def test_resuming_saved_multipart_findings_plan_still_resolves_fixed_threads(
    reviewer, gateway, source, job
):
    reviewer.part_bytes = 2_000
    file_a = FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+" + "a" * 1600, {1}, set())
    file_b = FileDiff("b.py", "b.py", "@@ -1 +1 @@\n+" + "b" * 1600, {1}, set())
    source.patch.return_value = Patch([file_a, file_b])

    fixed_note = OpenReviewNote(
        "**🔴 [HIGH]** Fixed earlier bug\n\n**Location** a.py · new line 1\n\n**Impact** Old.",
        discussion_id="disc-fixed",
        resolvable=True,
    )
    gateway.open_review_notes.return_value = [fixed_note]

    finding_a = Finding("high", "a.py", "new", 1, "Bug A", "Impact A.", "Fix A.")
    finding_b = Finding("low", "b.py", "new", 1, "Bug B", "Impact B.", "Fix B.")

    def review_side_effect(
        project, mr, src, part_patch, history, *, part_context=None, open_threads=None
    ):
        if part_context.index == 1:
            return ReviewResult("findings", "Found A.", [finding_a])
        return ReviewResult("findings", "Found B.", [finding_b])

    reviewer.engine.review.side_effect = review_side_effect

    attempts = 0

    def resolve(_project_id, _iid, discussion_id):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("Transient resolve timeout")
        if (
            discussion_id == "disc-fixed"
            and fixed_note in gateway.open_review_notes.return_value
        ):
            gateway.open_review_notes.return_value.remove(fixed_note)
        return True

    gateway.resolve_discussion.side_effect = resolve

    with pytest.raises(TimeoutError, match="Transient resolve timeout"):
        reviewer.run(job)

    # Retry loads the saved multi-part PublicationPlan and must still resolve fixed_note.
    reviewer.run(replace(job, attempts=2))

    assert gateway.resolve_discussion.call_args_list == [
        call(job.project_id, job.iid, "disc-fixed"),
        call(job.project_id, job.iid, "disc-fixed"),
    ]
    summary = gateway.publish.call_args.args[2].body
    assert "Fixed earlier bug" not in summary
    assert "2 actionable findings" in summary
    memory = reviewer.memory.recall("gitlab_test_namespace_7", job.project_id)
    assert memory and "findings, 2 published findings." in memory[-1]


def test_multipart_review_enforces_global_twenty_finding_cap(
    reviewer, gateway, source, job
):
    reviewer.part_bytes = 2_000
    file_a = FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+" + "a" * 1600, {1}, set())
    file_b = FileDiff("b.py", "b.py", "@@ -1 +1 @@\n+" + "b" * 1600, {1}, set())
    source.patch.return_value = Patch([file_a, file_b])

    part1_findings = [
        Finding("low", "a.py", "new", 1, f"Issue A{i}", "Impact.", "Fix.")
        for i in range(15)
    ]
    part2_findings = [
        Finding("low", "b.py", "new", 1, f"Issue B{i}", "Impact.", "Fix.")
        for i in range(10)
    ]

    def review_side_effect(project, mr, src, part_patch, history, *, part_context=None):
        return ReviewResult(
            "findings",
            "Found issues.",
            part1_findings if part_context.index == 1 else part2_findings,
        )

    reviewer.engine.review.side_effect = review_side_effect

    reviewer.run(job)

    finding_posts = [
        call.args[2].body
        for call in gateway.publish.call_args_list
        if finding_fingerprint(call.args[2].body) is not None
    ]
    assert len(finding_posts) == 20
    summary = gateway.publish.call_args.args[2].body
    assert "Review incomplete" in summary
    assert "Publication is limited to 20 findings." in summary


def test_still_open_thread_ids_keep_shifted_thread_open_without_duplicate(
    reviewer, gateway, source, job
):
    shifted_note = OpenReviewNote(
        "**🔴 [HIGH]** Missing null check\n\n**Location** new.conf · new line 4\n\n**Impact** Crash.",
        discussion_id="disc-shifted",
        resolvable=True,
    )
    gateway.open_review_notes.return_value = [shifted_note]
    reviewer.engine.review.return_value = ReviewResult(
        "clean",
        "No new issues.",
        [],
        still_open_thread_ids=["disc-shifted"],
    )

    reviewer.run(job)

    passed_threads = reviewer.engine.review.call_args.kwargs["open_threads"]
    assert [t.discussion_id for t in passed_threads] == ["disc-shifted"]
    gateway.resolve_discussion.assert_not_called()
    gateway.approve.assert_not_called()
    summary = gateway.publish.call_args.args[2].body
    assert summary.startswith("**📝 ReviewBuddy · 1 actionable finding**")
    assert "Missing null check · new.conf · new line 4" in summary


def test_explicit_resolved_thread_closes_covered_file_even_with_unrelated_binary(
    reviewer, gateway, source, job
):
    source.patch.return_value = Patch(
        files=[
            FileDiff(
                "old.conf",
                "new.conf",
                "@@ -5,1 +7,1 @@\n-old_value\n+new_value\n",
                {7},
                {5},
            ),
            FileDiff("logo.png", "logo.png", ""),
        ],
        limitations=["Binary change in logo.png."],
    )
    covered_note = OpenReviewNote(
        "**🔴 [HIGH]** Fixed config bug\n\n**Location** new.conf · new line 7\n\n**Impact** Bad.",
        discussion_id="disc-config",
        resolvable=True,
    )
    unpatched_note = OpenReviewNote(
        "**⚠️ [MEDIUM]** Asset issue\n\n**Location** logo.png\n\n**Impact** Bad.",
        discussion_id="disc-binary",
        resolvable=True,
    )
    gateway.open_review_notes.return_value = [covered_note, unpatched_note]

    def resolve(_project_id, _iid, discussion_id):
        if discussion_id == "disc-config":
            gateway.open_review_notes.return_value.remove(covered_note)
            return True
        return False

    gateway.resolve_discussion.side_effect = resolve
    reviewer.engine.review.return_value = ReviewResult(
        "clean",
        "Config is clean.",
        [],
        resolved_thread_ids=["disc-config", "disc-binary"],
    )

    reviewer.run(job)

    # Covered file thread is resolved; unpatched binary file thread is refused; MR is not approved.
    gateway.resolve_discussion.assert_called_once_with(
        job.project_id, job.iid, "disc-config"
    )
    gateway.approve.assert_not_called()
    summary = gateway.publish.call_args.args[2].body
    assert "Review incomplete" in summary
    assert "Fixed config bug" not in summary
    assert "Asset issue · logo.png" in summary


def test_replied_thread_is_not_implicitly_resolved_without_explicit_confirmation(
    reviewer, gateway, job
):
    replied_note = OpenReviewNote(
        "**⚠️ [MEDIUM]** Discussed behavior\n\n**Location** new.conf · new line 7\n\n**Impact** Note.",
        discussion_id="disc-replied",
        resolvable=True,
        has_replies=True,
    )
    gateway.open_review_notes.return_value = [replied_note]
    reviewer.engine.review.return_value = ReviewResult("clean", "Clean.", [])

    reviewer.run(job)

    gateway.resolve_discussion.assert_not_called()
    gateway.approve.assert_not_called()


def test_multipart_review_scopes_open_threads_per_part(reviewer, gateway, source, job):
    reviewer.part_bytes = 2_000
    file_a = FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+" + "a" * 1600, {1}, set())
    file_b = FileDiff("b.py", "b.py", "@@ -1 +1 @@\n+" + "b" * 1600, {1}, set())
    source.patch.return_value = Patch([file_a, file_b])

    thread_a = OpenReviewNote(
        "**🔴 [HIGH]** Bug A\n\n**Location** a.py · new line 1\n\n**Impact** A.",
        discussion_id="disc-a",
        resolvable=True,
    )
    thread_b = OpenReviewNote(
        "**🔴 [HIGH]** Bug B\n\n**Location** b.py · new line 1\n\n**Impact** B.",
        discussion_id="disc-b",
        resolvable=True,
    )
    thread_reverted = OpenReviewNote(
        "**💡 [LOW]** Reverted\n\n**Location** old_removed.py · new line 3\n\n**Impact** C.",
        discussion_id="disc-reverted",
        resolvable=True,
    )
    gateway.open_review_notes.return_value = [thread_a, thread_b, thread_reverted]

    seen_threads: dict[int, list[str]] = {}

    def review_side_effect(
        project, mr, src, part_patch, history, *, part_context=None, open_threads=None
    ):
        seen_threads[part_context.index] = [
            t.discussion_id for t in (open_threads or [])
        ]
        if part_context.index == 1:
            return ReviewResult(
                "clean",
                "Part 1 clean.",
                [],
                resolved_thread_ids=["disc-a", "disc-reverted"],
            )
        return ReviewResult(
            "clean", "Part 2 clean.", [], still_open_thread_ids=["disc-b"]
        )

    reviewer.engine.review.side_effect = review_side_effect

    reviewer.run(job)

    assert seen_threads == {1: ["disc-a", "disc-reverted"], 2: ["disc-b"]}
    assert gateway.resolve_discussion.call_args_list == [
        call(job.project_id, job.iid, "disc-a"),
        call(job.project_id, job.iid, "disc-reverted"),
    ]
