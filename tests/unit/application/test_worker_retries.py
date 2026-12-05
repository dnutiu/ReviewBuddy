"""Verify retry and terminal failure decisions before they reach the queue."""

import logging
from unittest.mock import Mock

import pytest

from reviewbuddy.application.repositories import Job, ReviewJobRepository
from reviewbuddy.application.worker import JobFailure, _complete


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


def test_exhausted_review_attempts_queue_a_failure_comment(jobs, refs, caplog):
    job = Job("delivery", 42, 3, refs.head_sha, 6)

    with caplog.at_level(logging.ERROR):
        _complete(jobs, job, "Git fetch failed")

    jobs.queue_failure_comment.assert_called_once_with(job, "Git fetch failed")
    jobs.fail.assert_not_called()
    assert any(
        record.levelno == logging.ERROR and "Git fetch failed" in record.message
        for record in caplog.records
    )


def test_non_retryable_failure_immediately_queues_a_failure_comment(jobs, refs, caplog):
    job = Job("delivery", 42, 3, refs.head_sha, 1)
    reason = "Diff too large for the configured model context."

    with caplog.at_level(logging.ERROR):
        _complete(jobs, job, JobFailure(reason, retryable=False), elapsed_seconds=4.2)

    jobs.queue_failure_comment.assert_called_once_with(job, reason)
    jobs.fail.assert_not_called()
    assert any(
        record.levelno == logging.ERROR
        and reason in record.message
        and "in 4.2s" in record.message
        for record in caplog.records
    )


def test_completed_review_logs_elapsed_duration(jobs, refs, caplog):
    job = Job("delivery", 42, 3, refs.head_sha, 1)

    with caplog.at_level(logging.INFO):
        _complete(jobs, job, None, elapsed_seconds=12.5)

    jobs.finish.assert_called_once_with(job)
    assert any(
        record.levelno == logging.INFO and "in 12.5s" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("reason", [None, "GitLab is unavailable"])
def test_terminal_failure_comments_end_with_a_failed_job(jobs, refs, reason):
    job = Job("delivery", 42, 3, refs.head_sha, 6, "Git fetch failed")

    _complete(jobs, job, reason)

    jobs.fail.assert_called_once_with(job, None)
    jobs.finish.assert_not_called()
    jobs.queue_failure_comment.assert_not_called()
