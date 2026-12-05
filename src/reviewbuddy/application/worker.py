"""Run queued jobs in a process pool and handle their results."""

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, Executor, Future, wait
from dataclasses import dataclass

from .repositories import Job, ReviewJobRepository

# Log job lifecycle, elapsed durations, retries, and process pool errors.
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JobFailure:
    """Carry a failure reason and whether the job should be retried."""

    reason: str
    retryable: bool = True


TaskResult = str | JobFailure | None


def _job_kind(job: Job) -> str:
    """Describe the job type for lifecycle logs."""
    if job.failure_reason is not None and not job.compatibility:
        return "failure comment"
    return "compatibility check" if job.compatibility else "review"


def _complete(
    jobs: ReviewJobRepository,
    job: Job,
    result: TaskResult,
    *,
    elapsed_seconds: float | None = None,
) -> None:
    """Record success, schedule a retry, or queue a final failure comment."""
    duration = f" in {elapsed_seconds:.1f}s" if elapsed_seconds is not None else ""
    if result is None:
        if job.failure_reason is None:
            jobs.finish(job)
        else:
            jobs.fail(job, None)
        logger.info(
            "Finished %s for project %s MR !%s at %.12s%s",
            _job_kind(job),
            job.project_id,
            job.iid,
            job.head or "current",
            duration,
        )
        return

    if isinstance(result, JobFailure):
        reason, retryable = result.reason, result.retryable
    else:
        reason, retryable = result, True

    if retryable and job.attempts < 6:
        jobs.fail(job, 5 * 2 ** (job.attempts - 1))
        outcome = "will be retried"
        log = logger.warning
    elif job.failure_reason is None:
        jobs.queue_failure_comment(job, reason)
        outcome = "failed, comment queued"
        log = logger.error
    else:
        jobs.fail(job, None)
        outcome = "failure comment could not be posted"
        log = logger.error
    log(
        "Project %s MR !%s at %.12s attempt %s %s%s. %s",
        job.project_id,
        job.iid,
        job.head or "current",
        job.attempts,
        outcome,
        duration,
        reason,
    )


def work(
    run_job: Callable[[Job], TaskResult],
    jobs: ReviewJobRepository,
    stop: threading.Event,
    *,
    make_pool: Callable[[], Executor],
    max_workers: int,
    max_per_project: int,
) -> None:
    """Fill the process pool from the queue and wait for completed jobs.

    Respect the project limit when claiming work, rebuild a broken pool, and
    finish tracking submitted jobs when the service stops.
    """
    pool = make_pool()
    pending: dict[Future[TaskResult], tuple[Job, float]] = {}
    broken = False
    try:
        while pending or not stop.is_set():
            if broken and not pending and not stop.is_set():
                pool.shutdown(wait=True, cancel_futures=True)
                pool = make_pool()
                broken = False

            while not stop.is_set() and not broken and len(pending) < max_workers:
                job = jobs.claim(max_per_project=max_per_project)
                if job is None:
                    break
                started_at = time.monotonic()
                logger.info(
                    "Started %s for project %s MR !%s at %.12s (attempt %s)",
                    _job_kind(job),
                    job.project_id,
                    job.iid,
                    job.head or "current",
                    job.attempts,
                )
                try:
                    pending[pool.submit(run_job, job)] = (job, started_at)
                except Exception as error:
                    logger.warning(
                        "Could not submit a worker task (%s)", type(error).__name__
                    )
                    _complete(
                        jobs,
                        job,
                        "The review task could not be submitted to a worker process.",
                        elapsed_seconds=time.monotonic() - started_at,
                    )
                    broken = True

            if not pending:
                stop.wait(1)
                continue
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                job, started_at = pending.pop(future)
                try:
                    reason = future.result()
                except BrokenExecutor:
                    broken = True
                    reason = "A review worker process exited unexpectedly."
                except Exception as error:
                    logger.warning(
                        "Could not get a worker result (%s)", type(error).__name__
                    )
                    reason = "The review worker could not return a result."
                _complete(
                    jobs,
                    job,
                    reason,
                    elapsed_seconds=time.monotonic() - started_at,
                )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
