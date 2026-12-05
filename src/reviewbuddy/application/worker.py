"""Run queued jobs in a process pool and handle their results."""

import logging
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, BrokenExecutor, Executor, Future, wait

from .repositories import Job, ReviewJobRepository

# Log failed jobs, retries, and process pool errors.
logger = logging.getLogger(__name__)


def _complete(jobs: ReviewJobRepository, job: Job, reason: str | None) -> None:
    """Record success, schedule a retry, or queue a final failure comment."""
    if reason is None:
        if job.failure_reason is None:
            jobs.finish(job)
        else:
            jobs.fail(job, None)
        return

    if job.attempts < 6:
        jobs.fail(job, 5 * 2 ** (job.attempts - 1))
        outcome = "will be retried"
    elif job.failure_reason is None:
        jobs.queue_failure_comment(job, reason)
        outcome = "failed, comment queued"
    else:
        jobs.fail(job, None)
        outcome = "failure comment could not be posted"
    logger.warning(
        "Project %s MR !%s at %.12s attempt %s %s. %s",
        job.project_id,
        job.iid,
        job.head,
        job.attempts,
        outcome,
        reason,
    )


def work(
    run_job: Callable[[Job], str | None],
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
    pending: dict[Future[str | None], Job] = {}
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
                try:
                    pending[pool.submit(run_job, job)] = job
                except Exception as error:
                    logger.warning(
                        "Could not submit a worker task (%s)", type(error).__name__
                    )
                    _complete(
                        jobs,
                        job,
                        "The review task could not be submitted to a worker process.",
                    )
                    broken = True

            if not pending:
                stop.wait(1)
                continue
            done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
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
                _complete(jobs, job, reason)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
