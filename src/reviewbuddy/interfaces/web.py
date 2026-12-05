"""Receive GitLab webhooks and expose the worker health endpoint."""

import hashlib
import hmac
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    Field,
    PositiveInt,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import Lifespan

from ..application.repositories import CompatibilityRepository, ReviewJobRepository
from ..domain.compatibility import linked_merge_requests
from ..domain.merge_requests import COMMIT_SHA_PATTERN

# Validate the commit ID before placing a webhook on the queue.
commit_adapter = TypeAdapter(
    Annotated[str, StringConstraints(pattern=COMMIT_SHA_PATTERN)]
)


class HookAttributes(BaseModel):
    """Read the merge request, commit, and action from a webhook."""

    action: str
    iid: PositiveInt
    target_project_id: PositiveInt
    last_commit: dict[str, Any] = Field(default_factory=dict)
    oldrev: str | None = None
    description: str | None = None


class MergeRequestHook(BaseModel):
    """Represent a GitLab merge request event and its changed fields."""

    object_kind: str
    object_attributes: HookAttributes
    changes: dict[str, Any] = Field(default_factory=dict)

    def should_review(self) -> bool:
        """Check whether the event opens a review or changes what should be reviewed."""
        attrs = self.object_attributes
        if attrs.action in {"open", "reopen"}:
            return True
        if attrs.action != "update":
            return False
        return bool(
            attrs.oldrev
            or {"draft", "work_in_progress", "target_branch"} & self.changes.keys()
        )

    def changes_compatibility(self) -> bool:
        action = self.object_attributes.action
        return (
            self.should_review()
            or action in {"close", "merge"}
            or (action == "update" and "description" in self.changes)
        )

    def has_linked_merge_requests(self, gitlab_url: str | None) -> bool:
        change = self.changes.get("description")
        descriptions = [self.object_attributes.description]
        if isinstance(change, dict):
            descriptions.extend((change.get("previous"), change.get("current")))
        return any(
            isinstance(value, str) and linked_merge_requests(value, gitlab_url)
            for value in descriptions
        )


def _queue_compatibility(
    event: MergeRequestHook,
    key: str,
    head: str,
    jobs: ReviewJobRepository,
    compatibility: CompatibilityRepository,
    gitlab_url: str | None,
) -> tuple[bool, bool]:
    """Queue each affected owner once for this delivery."""
    attrs = event.object_attributes
    member = (attrs.target_project_id, attrs.iid)
    owners = compatibility.compatibility_owners(member)
    if event.has_linked_merge_requests(gitlab_url):
        owners.add(member)
    added = False
    for owner in sorted(owners):
        project_id, iid = owner
        job_key = f"compatibility:hook:{key}:{member[0]}:{member[1]}:{iid}"
        added |= jobs.enqueue(job_key, project_id, iid, head if owner == member else "")
    return bool(owners), added


def create_web_app(
    webhook_token: bytes | None,
    lifespan: Lifespan[Starlette],
    *,
    gitlab_url: str | None = None,
) -> Starlette:
    """Serve the health route and enable webhooks when a token is configured."""

    async def health(request: Request) -> JSONResponse:
        """Report whether the review coordinator and optional poller are running."""
        poller = request.app.state.poller
        alive = request.app.state.worker.is_alive() and (
            poller is None or poller.is_alive()
        )
        return JSONResponse({"ok": alive}, status_code=200 if alive else 503)

    async def hook(request: Request) -> JSONResponse:
        """Authenticate the webhook and queue valid merge request events."""
        if webhook_token is None or not hmac.compare_digest(
            request.headers.get("X-Gitlab-Token", "").encode(), webhook_token
        ):
            return JSONResponse({"detail": "Invalid webhook token"}, status_code=401)
        if not request.app.state.worker.is_alive():
            return JSONResponse(
                {"detail": "Review worker unavailable"}, status_code=503
            )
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
            return JSONResponse(
                {"detail": "Invalid merge request event"}, status_code=400
            )
        attrs = event.object_attributes
        if event.object_kind != "merge_request":
            return JSONResponse({"status": "ignored"})
        regular = event.should_review()
        head = ""
        if regular:
            try:
                head = commit_adapter.validate_python(attrs.last_commit.get("id"))
            except ValidationError:
                return JSONResponse(
                    {"detail": "Missing merge request commit SHA"}, status_code=400
                )
        # GitLab reuses Idempotency-Key on retries. Older deliveries can be
        # deduplicated by payload, and review plans also deduplicate diff versions.
        delivery = request.headers.get("Idempotency-Key")
        key = hashlib.sha256(delivery.encode() if delivery else payload).hexdigest()
        jobs: ReviewJobRepository = request.app.state.jobs
        added = regular and await run_in_threadpool(
            jobs.enqueue, key, attrs.target_project_id, attrs.iid, head
        )
        compatibility: CompatibilityRepository | None = getattr(
            request.app.state, "compatibility", None
        )
        affected = False
        if compatibility is not None and event.changes_compatibility():
            affected, queued = await run_in_threadpool(
                _queue_compatibility, event, key, head, jobs, compatibility, gitlab_url
            )
            added |= queued
        if not regular and not affected:
            return JSONResponse({"status": "ignored"})
        return JSONResponse(
            {"status": "queued" if added else "duplicate"},
            status_code=202 if added else 200,
        )

    routes = [Route("/healthz", health)]
    if webhook_token is not None:
        routes.append(Route("/webhooks/gitlab", hook, methods=["POST"]))
    return Starlette(lifespan=lifespan, routes=routes)
