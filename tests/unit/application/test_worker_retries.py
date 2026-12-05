"""Verify retry and terminal failure decisions before they reach the queue."""

from unittest.mock import Mock

import pytest

from reviewbuddy.application.repositories import Job, ReviewJobRepository
from reviewbuddy.application.worker import _complete


@pytest.fixture
def jobs():
    return Mock(spec=ReviewJobRepository)


@pytest.mark.parametrize(("attempts", "delay"), [(1, 5), (2, 10), (5, 80)])
def test_retry_delay_grows_for_failed_reviews(jobs, refs, attempts, delay):
    job = Job("delivery", 42, 3, refs.head_sha, attempts)

    _complete(jobs, job, "Temporary failure")

    jobs.fail.assert_called_once_with(job, delay)
    jobs.finish.assert_not_called()
    jobs.queue_failure_comment.assert_not_called()


def test_exhausted_review_attempts_queue_a_failure_comment(jobs, refs):
    job = Job("delivery", 42, 3, refs.head_sha, 6)

    _complete(jobs, job, "Git fetch failed")

    jobs.queue_failure_comment.assert_called_once_with(job, "Git fetch failed")
    jobs.fail.assert_not_called()


@pytest.mark.parametrize("reason", [None, "GitLab is unavailable"])
def test_terminal_failure_comments_end_with_a_failed_job(jobs, refs, reason):
    job = Job("delivery", 42, 3, refs.head_sha, 6, "Git fetch failed")

    _complete(jobs, job, reason)

    jobs.fail.assert_called_once_with(job, None)
    jobs.finish.assert_not_called()
    jobs.queue_failure_comment.assert_not_called()
