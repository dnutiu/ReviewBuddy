import asyncio
import fcntl
import hashlib
import hmac
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from pydantic import TypeAdapter, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .config import Secrets, Settings
from .gitlab import Commit, MergeRequestHook
from .jobs import Jobs
from .review import Reviewer

logger = logging.getLogger(__name__)
commit_adapter = TypeAdapter(Commit)


def work(reviewer: Reviewer, jobs: Jobs, stop: threading.Event) -> None:
    while not stop.is_set():
        job = jobs.claim()
        if not job:
            stop.wait(1)
            continue
        try:
            reviewer.run(job)
        except Exception as error:
            code = f" HTTP {error.response.status_code}" if isinstance(error, httpx.HTTPStatusError) else ""
            retrying = jobs.retry(job)
            logger.warning(
                "Project %s MR !%s at %.12s attempt %s %s (%s%s)",
                job.project_id, job.iid, job.head, job.attempts,
                "will be retried" if retrying else "failed",
                type(error).__name__, code,
            )
        else:
            jobs.finish(job)


def create_app(settings: Settings, secrets: Secrets, data_dir: Path) -> Starlette:
    webhook_token = secrets.gitlab_webhook_token.get_secret_value().encode()

    @asynccontextmanager
    async def lifespan(app: Starlette):
        data_dir.mkdir(parents=True, exist_ok=True)
        with (data_dir / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("ReviewBuddy already has a worker using this data directory") from None
            origin = hashlib.sha256(settings.gitlab.url.encode()).hexdigest()[:20]
            jobs = Jobs(data_dir / f"jobs-{origin}.sqlite3")
            if project_id := settings.gitlab.legacy_project_id:
                legacy = hashlib.sha256(f"{settings.gitlab.url}/{project_id}".encode()).hexdigest()[:20]
                jobs.import_project(data_dir / f"jobs-{legacy}.sqlite3", project_id)
            reviewer = Reviewer(settings, secrets, data_dir, jobs)
            stop = threading.Event()
            worker = threading.Thread(target=work, args=(reviewer, jobs, stop), daemon=True)
            app.state.jobs = jobs
            app.state.worker = worker
            worker.start()
            try:
                yield
            finally:
                stop.set()
                await asyncio.to_thread(worker.join)
                reviewer.close()

    async def health(request: Request) -> JSONResponse:
        alive = request.app.state.worker.is_alive()
        return JSONResponse({"ok": alive}, status_code=200 if alive else 503)

    async def hook(request: Request) -> JSONResponse:
        if not hmac.compare_digest(request.headers.get("X-Gitlab-Token", "").encode(), webhook_token):
            return JSONResponse({"detail": "Invalid webhook token"}, status_code=401)
        if not request.app.state.worker.is_alive():
            return JSONResponse({"detail": "Review worker unavailable"}, status_code=503)
        if request.headers.get("X-Gitlab-Event") != "Merge Request Hook":
            return JSONResponse({"status": "ignored"})
        payload = bytearray()
        async for part in request.stream():
            if len(payload) + len(part) > 1024 * 1024:
                return JSONResponse({"detail": "Webhook too large"}, status_code=413)
            payload.extend(part)
        try:
            event = MergeRequestHook.model_validate_json(payload)
        except ValidationError:
            return JSONResponse({"detail": "Invalid merge request event"}, status_code=400)
        attrs = event.object_attributes
        if event.object_kind != "merge_request" or not event.should_review():
            return JSONResponse({"status": "ignored"})
        try:
            head = commit_adapter.validate_python(attrs.last_commit.get("id"))
        except ValidationError:
            return JSONResponse({"detail": "Missing merge request commit SHA"}, status_code=400)
        # GitLab reuses Idempotency-Key on retries. Older deliveries can be
        # deduplicated by payload, and review plans also deduplicate diff versions.
        delivery = request.headers.get("Idempotency-Key")
        key = hashlib.sha256(delivery.encode() if delivery else payload).hexdigest()
        added = await run_in_threadpool(
            request.app.state.jobs.enqueue, key, attrs.target_project_id, attrs.iid, head
        )
        return JSONResponse(
            {"status": "queued" if added else "duplicate"},
            status_code=202 if added else 200,
        )

    return Starlette(
        lifespan=lifespan,
        routes=[
            Route("/healthz", health),
            Route("/webhooks/gitlab", hook, methods=["POST"]),
        ],
    )
