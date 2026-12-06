"""Connect the web server, storage, and worker pool at startup."""

import asyncio
import fcntl
import hashlib
import multiprocessing
import os
import threading
from collections.abc import AsyncIterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import UTC
from functools import partial
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from starlette.applications import Starlette

from .application.polling import poll
from .application.worker import work
from .config import Secrets, Settings
from .infrastructure.gitlab import GitLabGateway
from .infrastructure.repository_cleanup import prune_cached_repositories
from .infrastructure.review_task import ReviewTask
from .infrastructure.sqlite import SqliteProjectMemoryRepository, SqliteReviewRepository
from .interfaces.web import create_web_app
from .logging_config import configure_logging


def create_app(settings: Settings, secrets: Secrets, data_dir: Path) -> Starlette:
    """Start the shared review workflow with the configured source of review jobs."""
    webhook_token = None
    if settings.gitlab.mode == "webhook":
        if secrets.gitlab_webhook_token is None:
            raise ValueError("GITLAB_WEBHOOK_TOKEN is required in webhook mode")
        webhook_token = secrets.gitlab_webhook_token.get_secret_value().encode()
    model_api_key = secrets.require_model_api_key(settings.model.provider)
    if (
        settings.model.provider == "azure-openai"
        and not os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    ):
        raise ValueError(
            "AZURE_OPENAI_ENDPOINT is required for model.provider=azure-openai"
        )
    if settings.model.provider == "google-vertex":
        if not os.getenv("GOOGLE_CLOUD_PROJECT", "").strip():
            raise ValueError(
                "GOOGLE_CLOUD_PROJECT is required for model.provider=google-vertex"
            )
        if not os.getenv("GOOGLE_CLOUD_LOCATION", "").strip():
            raise ValueError(
                "GOOGLE_CLOUD_LOCATION is required for model.provider=google-vertex"
            )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Run the coordinator, scheduler, and optional poller under the data directory lock."""
        data_dir.mkdir(parents=True, exist_ok=True)
        with (data_dir / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(
                    "ReviewBuddy already has a worker using this data directory"
                ) from None

            gitlab_url = settings.gitlab.url
            origin = hashlib.sha256(gitlab_url.encode()).hexdigest()[:20]
            jobs = SqliteReviewRepository(data_dir / f"jobs-{origin}.sqlite3")
            if project_id := settings.gitlab.legacy_project_id:
                legacy = hashlib.sha256(
                    f"{gitlab_url}/{project_id}".encode()
                ).hexdigest()[:20]
                jobs.import_project(data_dir / f"jobs-{legacy}.sqlite3", project_id)
            memory = SqliteProjectMemoryRepository(data_dir / "memory.sqlite3")

            run_job = ReviewTask(
                settings=settings,
                data_dir=data_dir,
                origin=origin,
                plans=jobs,
                memory=memory,
                gitlab_token=secrets.gitlab_token,
                model_api_key=model_api_key,
            )
            capacity = settings.review.max_concurrent_reviews
            make_pool = partial(
                ProcessPoolExecutor,
                max_workers=capacity,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=configure_logging,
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
            app.state.compatibility = jobs
            app.state.worker = worker
            app.state.poller = None
            threads = [worker]
            gitlab = GitLabGateway(gitlab_url, secrets.gitlab_token.get_secret_value())
            scheduler = BackgroundScheduler(timezone=UTC)
            try:
                scheduler.add_job(
                    prune_cached_repositories,
                    "cron",
                    hour=3,
                    minute=0,
                    args=(
                        data_dir,
                        origin,
                        gitlab,
                        settings.review.repository_retention_days,
                        stop,
                    ),
                    id="repository-cleanup",
                )
                if settings.gitlab.mode == "polling":
                    poller = threading.Thread(
                        target=poll,
                        args=(gitlab, jobs, stop),
                        kwargs={
                            "interval_seconds": settings.gitlab.poll_interval_seconds,
                            "project_ids": settings.gitlab.poll_project_ids,
                            "compatibility": jobs,
                            "gitlab_url": gitlab_url,
                        },
                        daemon=True,
                        name="gitlab-poller",
                    )
                    app.state.poller = poller
                    threads.append(poller)
                else:
                    for owner in jobs.active_compatibility_owners():
                        jobs.queue_compatibility_scan(owner)
                for thread in threads:
                    thread.start()
                scheduler.start()
                yield
            finally:
                stop.set()
                try:
                    if scheduler.running:
                        await asyncio.to_thread(scheduler.shutdown)
                    await asyncio.gather(
                        *(
                            asyncio.to_thread(thread.join)
                            for thread in threads
                            if thread.ident
                        )
                    )
                finally:
                    gitlab.close()

    return create_web_app(webhook_token, lifespan, gitlab_url=settings.gitlab.url)
