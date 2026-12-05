"""Verify webhook admission and health responses with an isolated queue."""

from contextlib import asynccontextmanager
from hashlib import sha256
from unittest.mock import Mock, call

import pytest
from starlette.testclient import TestClient

from reviewbuddy.application.repositories import ReviewJobRepository
from reviewbuddy.interfaces.web import create_web_app


HOOK = "/webhooks/gitlab"
HEADERS = {"X-Gitlab-Event": "Merge Request Hook", "X-Gitlab-Token": "test-hook"}


@pytest.fixture
def client():
    @asynccontextmanager
    async def lifespan(app):
        app.state.jobs = Mock(spec=ReviewJobRepository)
        app.state.jobs.enqueue.return_value = True
        app.state.worker = Mock()
        app.state.worker.is_alive.return_value = True
        app.state.poller = None
        yield

    with TestClient(create_web_app(b"test-hook", lifespan)) as client:
        yield client


@pytest.fixture
def payload(refs):
    return {
        "object_kind": "merge_request",
        "object_attributes": {
            "action": "open",
            "iid": 3,
            "source_project_id": 100,
            "target_project_id": 42,
            "last_commit": {"id": refs.head_sha},
        },
    }


@pytest.mark.parametrize("token", [None, "wrong-token"])
def test_webhook_rejects_unauthenticated_delivery(client, payload, token):
    headers = {"X-Gitlab-Event": "Merge Request Hook"}
    if token is not None:
        headers["X-Gitlab-Token"] = token

    response = client.post(HOOK, json=payload, headers=headers)

    assert response.status_code == 401
    client.app.state.jobs.enqueue.assert_not_called()


@pytest.mark.parametrize(
    ("worker", "poller", "status"),
    [
        (True, None, 200),
        (True, True, 200),
        (True, False, 503),
        (False, None, 503),
    ],
)
def test_health_checks_worker_and_optional_poller(client, worker, poller, status):
    client.app.state.worker.is_alive.return_value = worker
    if poller is not None:
        client.app.state.poller = Mock()
        client.app.state.poller.is_alive.return_value = poller

    response = client.get("/healthz")

    assert response.status_code == status
    assert response.json() == {"ok": status == 200}


def test_webhook_returns_unavailable_when_worker_stops(client, payload):
    client.app.state.worker.is_alive.return_value = False

    assert client.post(HOOK, json=payload, headers=HEADERS).status_code == 503
    client.app.state.jobs.enqueue.assert_not_called()


def test_webhook_ignores_other_event_headers_without_reading_the_body(client):
    response = client.post(
        HOOK,
        content=b"invalid JSON",
        headers={**HEADERS, "X-Gitlab-Event": "Push Hook"},
    )

    assert response.json() == {"status": "ignored"}
    client.app.state.jobs.enqueue.assert_not_called()


@pytest.mark.parametrize(
    ("kind", "action", "changes"),
    [
        ("issue", "open", {}),
        ("merge_request", "merge", {}),
        (
            "merge_request",
            "update",
            {"description": {"current": "Updated description"}},
        ),
    ],
)
def test_webhook_ignores_unrelated_events(client, payload, kind, action, changes):
    payload["object_kind"] = kind
    payload["object_attributes"]["action"] = action
    payload["changes"] = changes

    response = client.post(HOOK, json=payload, headers=HEADERS)

    assert response.status_code == 200
    assert response.json() == {"status": "ignored"}
    client.app.state.jobs.enqueue.assert_not_called()


@pytest.mark.parametrize(
    ("oldrev", "changes"),
    [
        ("1" * 40, {}),
        (None, {"draft": {"previous": True, "current": False}}),
        (None, {"work_in_progress": {"previous": True, "current": False}}),
        (None, {"target_branch": {"previous": "main", "current": "release"}}),
    ],
)
def test_webhook_queues_updates_that_change_the_review(
    client, payload, refs, oldrev, changes
):
    payload["object_attributes"].update(action="update", oldrev=oldrev)
    payload["changes"] = changes

    response = client.post(
        HOOK, json=payload, headers={**HEADERS, "Idempotency-Key": "delivery"}
    )

    assert response.status_code == 202
    assert response.json() == {"status": "queued"}
    client.app.state.jobs.enqueue.assert_called_once_with(
        sha256(b"delivery").hexdigest(), 42, 3, refs.head_sha
    )


def test_webhook_deduplicates_an_older_delivery_using_the_payload_and_accepts_sha256(
    client, payload
):
    head = "b" * 64
    payload["object_attributes"].update(action="reopen", last_commit={"id": head})
    client.app.state.jobs.enqueue.side_effect = [True, False]

    first = client.post(HOOK, json=payload, headers=HEADERS)
    second = client.post(HOOK, json=payload, headers=HEADERS)

    assert (first.status_code, second.status_code) == (202, 200)
    assert second.json() == {"status": "duplicate"}
    key = sha256(first.request.content).hexdigest()
    assert client.app.state.jobs.enqueue.call_args_list == [call(key, 42, 3, head)] * 2


@pytest.mark.parametrize("commit", [{}, {"id": "not-a-sha"}])
def test_webhook_rejects_missing_or_invalid_commit(client, payload, commit):
    payload["object_attributes"]["last_commit"] = commit

    response = client.post(HOOK, json=payload, headers=HEADERS)

    assert response.status_code == 400
    assert response.json() == {"detail": "Missing merge request commit SHA"}
    client.app.state.jobs.enqueue.assert_not_called()


def test_webhook_rejects_malformed_json(client):
    response = client.post(HOOK, content=b"{", headers=HEADERS)

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid merge request event"}
    client.app.state.jobs.enqueue.assert_not_called()


@pytest.mark.parametrize("field", ["iid", "target_project_id"])
def test_webhook_rejects_nonpositive_ids(client, payload, field):
    payload["object_attributes"][field] = 0

    response = client.post(HOOK, json=payload, headers=HEADERS)

    assert response.status_code == 400
    assert response.json() == {"detail": "Invalid merge request event"}
    client.app.state.jobs.enqueue.assert_not_called()


def test_webhook_rejects_oversized_delivery(client):
    response = client.post(HOOK, content=b"x" * (1024 * 1024 + 1), headers=HEADERS)

    assert response.status_code == 413
    client.app.state.jobs.enqueue.assert_not_called()
