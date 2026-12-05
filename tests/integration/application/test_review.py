"""Exercise the review workflow with SQLite and simulated external services."""

from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import Mock, call

import pytest

from reviewbuddy.application.ports import CodeCheckout, MergeRequestGateway, MergeRequestUnavailable, ReviewEngine
from reviewbuddy.application.repositories import Job
from reviewbuddy.application.review import DiffPending, ReviewMergeRequest, report_review_failure
from reviewbuddy.domain.merge_requests import Project
from reviewbuddy.domain.reviews import DiffPosition, FileDiff, Finding, Patch, ReviewResult
from reviewbuddy.infrastructure.sqlite import SqliteProjectMemoryRepository


@pytest.fixture
def job(merge_request, refs):
    return Job("webhook", merge_request.target_project_id, merge_request.iid, refs.head_sha, 1)


@pytest.fixture
def gateway(project, merge_request):
    gateway = Mock(spec=MergeRequestGateway)
    gateway.project.return_value = project
    gateway.merge_request.return_value = merge_request
    gateway.published_markers.return_value = set()
    gateway.approve.return_value = True
    return gateway


@pytest.fixture
def source():
    source = Mock()
    source.patch.return_value = Patch(files=[
        FileDiff("old.conf", "new.conf", "@@ -5,1 +7,1 @@\n-old_value\n+new_value\n", {7}, {5}),
    ])
    return source


@pytest.fixture
def reviewer(gateway, source, jobs, tmp_path):
    checkout = Mock(spec=CodeCheckout)
    checkout.checkout.side_effect = lambda *args: nullcontext(source)
    engine = Mock(spec=ReviewEngine)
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


@pytest.mark.parametrize(("approved", "expected"), [
    (True, "Approved by ReviewBuddy."),
    (False, "GitLab declined the approval."),
])
def test_clean_review_approves_the_reviewed_sha(reviewer, gateway, job, approved, expected):
    gateway.approve.return_value = approved

    reviewer.run(job)

    gateway.approve.assert_called_once_with(job.project_id, job.iid, job.head)
    gateway.publish.assert_called_once()
    assert expected in gateway.publish.call_args.args[2].body


def test_incomplete_diff_never_approves(reviewer, gateway, source, job):
    source.patch.return_value.limitations.append("Patch limit reached.")

    reviewer.run(job)

    gateway.approve.assert_not_called()
    assert "Review incomplete" in gateway.publish.call_args.args[2].body


def test_empty_patch_skips_the_engine_and_publishes_an_incomplete_review(reviewer, gateway, source, job):
    source.patch.return_value = Patch(limitations=["The merge request has no file changes."])

    reviewer.run(job)

    reviewer.engine.review.assert_not_called()
    gateway.approve.assert_not_called()
    assert "The merge request has no file changes." in gateway.publish.call_args.args[2].body


def test_new_diff_with_same_head_is_stale(reviewer, gateway, merge_request, refs, job):
    retargeted = replace(merge_request, diff_refs=replace(refs, start_sha="3" * 40))
    gateway.merge_request.side_effect = [merge_request, retargeted]

    reviewer.run(job)

    gateway.approve.assert_not_called()
    gateway.publish.assert_not_called()


@pytest.mark.parametrize("missing", ["diff_refs", "sha"])
def test_review_waits_for_gitlab_to_prepare_the_requested_revision(reviewer, gateway, merge_request, job, missing):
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
    gateway.publish.assert_not_called()

    gateway.merge_request.return_value = merge_request
    reviewer.run(job)
    reviewer.run(job)

    reviewer.engine.review.assert_called_once()
    gateway.approve.assert_called_once()
    gateway.publish.assert_called_once()


def test_revision_changes_during_approval(reviewer, gateway, merge_request, job):
    retargeted = replace(merge_request, target_branch="release")
    gateway.merge_request.side_effect = [merge_request, merge_request, retargeted]

    reviewer.run(job)

    gateway.approve.assert_called_once()
    gateway.publish.assert_not_called()
    assert reviewer.memory.recall("gitlab_test_namespace_7", job.project_id) == []


def test_resume_after_inline_thread_was_accepted(reviewer, gateway, refs, job):
    finding = Finding(
        severity="medium", path="old.conf", side="old", line=5, title="Removed fallback",
        explanation="Existing clients require the fallback.", remediation="Preserve the fallback.",
    )
    reviewer.engine.review.return_value = ReviewResult("findings", "", [finding])
    gateway.publish.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        reviewer.run(job)

    _, _, note, marker = gateway.publish.call_args.args
    assert note.position == DiffPosition(refs, "old.conf", "new.conf", "old", 5)
    gateway.published_markers.return_value = {marker}
    gateway.publish.reset_mock(side_effect=True)

    reviewer.run(job)

    reviewer.engine.review.assert_called_once()
    gateway.publish.assert_called_once()
    assert "1 actionable finding" in gateway.publish.call_args.args[2].body
    gateway.approve.assert_not_called()


def test_equal_mr_iids_and_revisions_are_reviewed_separately(reviewer, gateway, merge_request, job):
    reviewer.run(job)

    gateway.project.return_value = Project(id=84, path_with_namespace="org/another-project", namespace_id=7)
    gateway.merge_request.return_value = replace(merge_request, target_project_id=84)
    reviewer.run(replace(job, project_id=84))

    assert gateway.approve.call_args_list == [call(42, job.iid, job.head), call(84, job.iid, job.head)]
    assert [args[0] for args, _ in gateway.publish.call_args_list] == [42, 84]
    assert [args[0].id for args, _ in reviewer.checkout.checkout.call_args_list] == [42, 84]
    assert [args[-1] for args, _ in reviewer.engine.review.call_args_list] == [[], []]
    assert gateway.publish.call_args_list[0].args[3] != gateway.publish.call_args_list[1].args[3]


def test_project_unavailable_to_service_account_is_not_reviewed(reviewer, gateway, job):
    gateway.project.side_effect = MergeRequestUnavailable(404)

    reviewer.run(job)

    reviewer.checkout.checkout.assert_not_called()
    reviewer.engine.review.assert_not_called()
    gateway.publish.assert_not_called()


def test_failure_comment_includes_reason_and_is_reused_on_retry(reviewer, gateway, job):
    report_review_failure(gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed.")
    project, iid, note, marker = gateway.publish.call_args.args
    assert (project, iid) == (job.project_id, job.iid)
    assert job.head[:12] in note.body
    assert "Git fetch failed." in note.body

    gateway.published_markers.return_value = {marker}
    report_review_failure(gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed.")

    gateway.publish.assert_called_once()


@pytest.mark.parametrize("changed_during_lookup", [False, True])
def test_failure_comment_is_skipped_for_superseded_revision(
    reviewer, gateway, merge_request, job, changed_during_lookup,
):
    stale = replace(merge_request, sha="3" * 40)
    gateway.merge_request.side_effect = [merge_request, stale] if changed_during_lookup else [stale]

    report_review_failure(gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed.")

    gateway.publish.assert_not_called()


def test_failure_comment_is_skipped_for_completed_review(reviewer, gateway, job):
    reviewer.run(job)
    gateway.publish.reset_mock()

    report_review_failure(gateway, reviewer.plans, reviewer.origin, job, "Git fetch failed.")

    gateway.publish.assert_not_called()
