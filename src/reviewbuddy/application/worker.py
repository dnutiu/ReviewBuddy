import logging
import threading

from .ports import RemoteRequestError
from .repositories import ReviewJobRepository
from .review import ReviewMergeRequest

logger = logging.getLogger(__name__)


def work(reviewer: ReviewMergeRequest, jobs: ReviewJobRepository, stop: threading.Event) -> None:
    while not stop.is_set():
        job = jobs.claim()
        if not job:
            stop.wait(1)
            continue
        try:
            reviewer.run(job)
        except Exception as error:
            status = f" HTTP {error.status_code}" if isinstance(error, RemoteRequestError) else ""
            delay = 5 * 2 ** (job.attempts - 1) if job.attempts < 6 else None
            jobs.fail(job, delay)
            logger.warning(
                "Project %s MR !%s at %.12s attempt %s %s (%s%s)",
                job.project_id, job.iid, job.head, job.attempts,
                "will be retried" if delay is not None else "failed",
                type(error).__name__, status,
            )
        else:
            jobs.finish(job)
