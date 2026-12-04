"""Verify that cache cleanup preserves recent and active repositories."""

import fcntl
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event
from unittest.mock import patch

import httpx
from apscheduler.schedulers.background import BackgroundScheduler
from starlette.testclient import TestClient

from reviewbuddy.bootstrap import create_app
from reviewbuddy.config import Secrets, Settings
from reviewbuddy.infrastructure.git import merge_request_lock_path
from reviewbuddy.infrastructure.gitlab import GitLabGateway
from reviewbuddy.infrastructure.repository_cleanup import prune_cached_repositories


class RepositoryCleanupTest(unittest.TestCase):
    """Run cleanup against temporary caches and simulated GitLab responses."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data_dir = Path(temp.name)
        self.cache = self.data_dir / "repositories" / "test-origin"
        self.gateway = GitLabGateway("https://gitlab.example.test", "test-token")
        self.gateway.client.close()
        self.addCleanup(self.gateway.close)

    def _clone(self, project_id: int) -> Path:
        clone = self.cache / str(project_id)
        (clone / ".git").mkdir(parents=True)
        return clone

    def test_cleanup_checks_recent_merge_requests_in_any_state(self) -> None:
        old, recent, unavailable = (self._clone(project_id) for project_id in (1, 2, 3))
        other_origin = self.cache.parent / "other-origin" / "1"
        (other_origin / ".git").mkdir(parents=True)
        interrupted = self.cache / ".pruned-4"
        interrupted.mkdir()
        before = datetime.now(UTC)

        def respond(request: httpx.Request) -> httpx.Response:
            filters = request.url.params
            self.assertEqual(filters["scope"], "all")
            self.assertEqual(filters["state"], "all")
            cutoff = datetime.fromisoformat(filters["created_after"])
            self.assertGreaterEqual(cutoff, before - timedelta(days=45))
            self.assertLessEqual(cutoff, datetime.now(UTC) - timedelta(days=45))
            project_id = request.url.path.split("/")[-2]
            if project_id == "3":
                return httpx.Response(503)
            return httpx.Response(200, json=[{"iid": 1, "state": "merged"}] if project_id == "2" else [])

        self.gateway.client = httpx.Client(
            base_url="https://gitlab.example.test/api/v4/", transport=httpx.MockTransport(respond)
        )
        with self.assertLogs("reviewbuddy.infrastructure.repository_cleanup", level="WARNING"):
            prune_cached_repositories(self.data_dir, self.cache.name, self.gateway, 45, Event())

        self.assertFalse(old.exists())
        self.assertFalse(interrupted.exists())
        self.assertTrue(recent.exists())
        self.assertTrue(unavailable.exists())
        self.assertTrue(other_origin.exists())

    def test_cleanup_keeps_an_active_worktree_until_its_review_releases_it(self) -> None:
        clone = self._clone(1)
        worktree = self.cache / "worktrees" / "1" / "mr-42"
        worktree.mkdir(parents=True)
        self.gateway.client = httpx.Client(
            base_url="https://gitlab.example.test/api/v4/",
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=[])),
        )
        lock_path = merge_request_lock_path(self.data_dir, self.cache.name, 1, 42)
        lock_path.parent.mkdir()
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            prune_cached_repositories(self.data_dir, self.cache.name, self.gateway, 30, Event())
            self.assertTrue(clone.exists())
            self.assertTrue(worktree.exists())

        prune_cached_repositories(self.data_dir, self.cache.name, self.gateway, 30, Event())
        self.assertFalse(clone.exists())
        self.assertFalse(worktree.exists())
        self.assertTrue((worktree.parent / ".lock").is_file())


class RepositoryCleanupScheduleTest(unittest.TestCase):
    """Run the cron job under the application lifespan in either GitLab mode."""

    def test_schedule_uses_the_configured_retention_in_both_modes(self) -> None:
        for mode in ("polling", "webhook"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                settings = Settings(
                    gitlab={"url": "https://gitlab.example.test", "mode": mode},
                    model={"provider": "openai", "id": "test"},
                    review={"repository_retention_days": 45},
                    system_prompt="Test prompt",
                    instructions=["Test instruction"],
                )
                secrets = Secrets(
                    gitlab_token="test-token", gitlab_webhook_token="test-hook", openai_api_key="test-key"
                )
                scheduler = BackgroundScheduler(timezone=UTC)
                with (
                    patch("reviewbuddy.bootstrap.BackgroundScheduler", return_value=scheduler),
                    patch("reviewbuddy.bootstrap.work", side_effect=lambda task, jobs, stop, **kwargs: stop.wait()),
                    patch("reviewbuddy.bootstrap.poll", side_effect=lambda source, jobs, stop, **kwargs: stop.wait()),
                    TestClient(create_app(settings, secrets, Path(temp))),
                ):
                    job = scheduler.get_job("repository-cleanup")
                    self.assertTrue(scheduler.running)
                    self.assertIs(job.func, prune_cached_repositories)
                    self.assertEqual(job.args[3], 45)
                    fire_time = job.next_run_time
                    self.assertEqual((fire_time.hour, fire_time.minute, fire_time.utcoffset()), (3, 0, timedelta(0)))
                self.assertFalse(scheduler.running)
