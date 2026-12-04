"""Connect the web server, storage, and worker pool at startup."""

import asyncio
import fcntl
import hashlib
import multiprocessing
import threading
from collections.abc import AsyncIterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from starlette.applications import Starlette

from .application.polling import poll
from .application.worker import work
from .config import Secrets, Settings
from .infrastructure.gitlab import GitLabGateway
from .infrastructure.review_task import ReviewTask
from .infrastructure.sqlite import SqliteProjectMemoryRepository, SqliteReviewRepository
from .interfaces.web import create_web_app


def create_app(settings: Settings, secrets: Secrets, data_dir: Path) -> Starlette:
    """Start the shared review workflow with the configured source of review jobs."""
    webhook_token = None
    if settings.gitlab.mode == "webhook":
        if secrets.gitlab_webhook_token is None:
            raise ValueError("GITLAB_WEBHOOK_TOKEN is required in webhook mode")
        webhook_token = secrets.gitlab_webhook_token.get_secret_value().encode()

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Run the coordinator and optional poller under the data directory lock."""
        data_dir.mkdir(parents=True, exist_ok=True)
        with (data_dir / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("ReviewBuddy already has a worker using this data directory") from None

            gitlab_url = settings.gitlab.url
            origin = hashlib.sha256(gitlab_url.encode()).hexdigest()[:20]
            jobs = SqliteReviewRepository(data_dir / f"jobs-{origin}.sqlite3")
            if project_id := settings.gitlab.legacy_project_id:
                legacy = hashlib.sha256(f"{gitlab_url}/{project_id}".encode()).hexdigest()[:20]
                jobs.import_project(data_dir / f"jobs-{legacy}.sqlite3", project_id)
            memory = SqliteProjectMemoryRepository(data_dir / "memory.sqlite3")

            run_job = ReviewTask(
                settings=settings,
                data_dir=data_dir,
                origin=origin,
                plans=jobs,
                memory=memory,
                gitlab_token=secrets.gitlab_token,
                openai_api_key=secrets.openai_api_key,
            )
            capacity = settings.review.max_concurrent_reviews
            make_pool = partial(
                ProcessPoolExecutor, max_workers=capacity, mp_context=multiprocessing.get_context("spawn")
            )
            stop = threading.Event()
            worker = threading.Thread(
                target=work,
                args=(run_job, jobs, stop),
                kwargs={
                    "make_pool": make_pool,
                    "max_workers": capacity,
                    "max_per_project": settings.review.max_concurrent_reviews_per_project,
                },
                daemon=True,
                name="review-coordinator",
            )
            app.state.jobs = jobs
            app.state.worker = worker
            app.state.poller = None
            threads = [worker]
            gitlab = None
            if settings.gitlab.mode == "polling":
                gitlab = GitLabGateway(gitlab_url, secrets.gitlab_token.get_secret_value())
                poller = threading.Thread(
                    target=poll,
                    args=(gitlab, jobs, stop),
                    kwargs={
                        "interval_seconds": settings.gitlab.poll_interval_seconds,
                        "project_ids": settings.gitlab.poll_project_ids,
                    },
                    daemon=True,
                    name="gitlab-poller",
                )
                app.state.poller = poller
                threads.append(poller)
            try:
                for thread in threads:
                    thread.start()
                yield
            finally:
                stop.set()
                try:
                    await asyncio.gather(*(asyncio.to_thread(thread.join) for thread in threads if thread.ident))
                finally:
                    if gitlab is not None:
                        gitlab.close()

    return create_web_app(webhook_token, lifespan)
