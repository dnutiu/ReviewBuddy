"""Verify that cache cleanup preserves recent and active repositories."""

import fcntl
import logging
from datetime import UTC, datetime, timedelta
from threading import Event

import httpx
import pytest

from reviewbuddy.infrastructure.git import merge_request_lock_path
from reviewbuddy.infrastructure.repository_cleanup import prune_cached_repositories


@pytest.fixture
def clone(tmp_path):
    def create(project_id, origin="test-origin"):
        path = tmp_path / "repositories" / origin / str(project_id)
        (path / ".git").mkdir(parents=True)
        return path

    return create


def test_cleanup_checks_recent_merge_requests_in_any_state(
    tmp_path, clone, gitlab_gateway, caplog
):
    old, recent, unavailable = (clone(project_id) for project_id in (1, 2, 3))
    other_origin = clone(1, origin="other-origin")
    interrupted = old.parent / ".pruned-4"
    interrupted.mkdir()
    before = datetime.now(UTC)

    def respond(request: httpx.Request) -> httpx.Response:
        filters = request.url.params
        assert filters["scope"] == filters["state"] == "all"
        cutoff = datetime.fromisoformat(filters["created_after"])
        assert (
            before - timedelta(days=45)
            <= cutoff
            <= datetime.now(UTC) - timedelta(days=45)
        )
        project_id = request.url.path.split("/")[-2]
        if project_id == "3":
            return httpx.Response(503)
        return httpx.Response(
            200, json=[{"iid": 1, "state": "merged"}] if project_id == "2" else []
        )

    prune_cached_repositories(
        tmp_path, "test-origin", gitlab_gateway(respond), 45, Event()
    )

    assert not old.exists()
    assert not interrupted.exists()
    assert recent.exists()
    assert unavailable.exists()
    assert other_origin.exists()
    assert (
        "reviewbuddy.infrastructure.repository_cleanup",
        logging.WARNING,
        "GitLab could not check repository 3 for recent MRs (HTTP 503)",
    ) in caplog.record_tuples


@pytest.mark.parametrize(
    ("worktree_name", "owner_project", "owner_iid"),
    [("mr-42", 1, 42), ("mr-42-compat-7-84", 7, 84)],
)
def test_cleanup_keeps_an_active_worktree_until_its_review_releases_it(
    tmp_path, clone, gitlab_gateway, worktree_name, owner_project, owner_iid
):
    cached = clone(1)
    worktree = cached.parent / "worktrees" / "1" / worktree_name
    worktree.mkdir(parents=True)
    gateway = gitlab_gateway(lambda request: httpx.Response(200, json=[]))
    lock_path = merge_request_lock_path(
        tmp_path, "test-origin", owner_project, owner_iid
    )
    lock_path.parent.mkdir()
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prune_cached_repositories(tmp_path, "test-origin", gateway, 30, Event())
        assert cached.exists()
        assert worktree.exists()

    prune_cached_repositories(tmp_path, "test-origin", gateway, 30, Event())
    assert not cached.exists()
    assert not worktree.exists()
    assert (worktree.parent / ".lock").is_file()
