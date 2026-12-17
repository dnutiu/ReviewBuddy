"""Verify worker tasks release locks and report safe GitLab failures."""

import fcntl
from unittest.mock import Mock, patch

import httpx
import pytest

from reviewbuddy.application.ports import RemoteRequestError, ReviewFailure
from reviewbuddy.application.repositories import Job
from reviewbuddy.application.worker import JobFailure
from reviewbuddy.infrastructure.git import merge_request_lock_path
from reviewbuddy.infrastructure.review_task import ReviewTask
from reviewbuddy.infrastructure.sqlite import SqliteProjectMemoryRepository


@pytest.fixture
def task(tmp_path, jobs, make_settings, secrets):
    return ReviewTask(
        settings=make_settings(),
        data_dir=tmp_path,
        origin="test",
        plans=jobs,
        memory=SqliteProjectMemoryRepository(tmp_path / "memory.sqlite3"),
        gitlab_token=secrets.gitlab_token,
        model_api_key=secrets.require_model_api_key("openai"),
    )


def test_review_task_defers_when_an_existing_worker_holds_the_lock(task, refs):
    job = Job("delivery", 42, 3, refs.head_sha, 1)
    path = merge_request_lock_path(task.data_dir, task.origin, job.project_id, job.iid)
    path.parent.mkdir()
    with patch.object(ReviewTask, "_review_or_comment") as review:
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert task(job) == "Another worker is still reviewing this merge request."
            review.assert_not_called()

        assert task(job) is None
        review.assert_called_once_with(job)


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (httpx.ReadTimeout("Internal details"), "A request to GitLab timed out."),
        (
            httpx.ConnectError("Internal details"),
            "The worker could not connect to GitLab.",
        ),
        (RemoteRequestError(503), "GitLab returned HTTP 503."),
    ],
)
def test_review_task_closes_failed_gitlab_connections(
    task, refs, monkeypatch, failure, message
):
    gateway = Mock()
    gateway.merge_request.side_effect = failure
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.review_task.GitLabGateway", lambda *args: gateway
    )

    result = task(Job("delivery", 42, 3, refs.head_sha, 1))

    assert result == message
    gateway.close.assert_called_once()


@pytest.mark.parametrize(("attempts", "retrying"), [(1, False), (2, True)])
def test_worker_uses_retry_prompt_after_first_attempt(task, refs, attempts, retrying):
    with (
        patch("reviewbuddy.infrastructure.review_task.GitLabGateway"),
        patch("reviewbuddy.infrastructure.review_task.ReviewMergeRequest"),
        patch("reviewbuddy.infrastructure.review_task.LangChainReviewEngine") as engine,
    ):
        assert task(Job("delivery", 42, 3, refs.head_sha, attempts)) is None

    engine.assert_called_once_with(task.settings, "test-key", retrying=retrying)


def test_review_task_returns_non_retryable_failure_for_oversized_diffs(task, refs):
    reason = "Diff too large for the configured model context."
    with patch.object(
        ReviewTask,
        "_review_or_comment",
        side_effect=ReviewFailure(reason, retryable=False),
    ):
        result = task(Job("delivery", 42, 3, refs.head_sha, 1))

    assert result == JobFailure(reason, retryable=False)
