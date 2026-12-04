"""Verify polling discovery, repeat scans, and revision deduplication."""

import os
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import httpx
from starlette.testclient import TestClient

from reviewbuddy.application.polling import poll_once
from reviewbuddy.application.ports import MergeRequestUnavailable, PollingSource
from reviewbuddy.bootstrap import create_app
from reviewbuddy.config import Secrets, Settings
from reviewbuddy.domain.merge_requests import DiffRefs, MergeRequest
from reviewbuddy.infrastructure.gitlab import GitLabGateway
from reviewbuddy.infrastructure.sqlite import SqliteReviewRepository
from reviewbuddy.main import main


class PollingTest(unittest.TestCase):
    """Run scans using a temporary SQLite queue and simulated GitLab API."""

    def setUp(self) -> None:
        """Create shared settings, credentials, and a reviewable revision."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.settings = Settings(
            gitlab={"url": "https://gitlab.example.com", "poll_interval_seconds": 1},
            model={"provider": "openai", "id": "test"},
            system_prompt="Review the patch.",
            instructions=["Read changed code."],
        )
        with patch.dict(os.environ, {"GITLAB_WEBHOOK_TOKEN": ""}):
            self.secrets = Secrets(gitlab_token="test-pat", openai_api_key="test-key")
        self.refs = DiffRefs("1" * 40, "1" * 40, "2" * 40)
        self.mr = MergeRequest(
            iid=3, target_project_id=42, state="opened", title="Update config",
            source_branch="change", target_branch="main", sha=self.refs.head_sha, diff_refs=self.refs,
        )

    def test_scans_deduplicate_diffs_across_restarts_without_requeueing_failures(self) -> None:
        """Check that the same diff stays failed while a retargeted diff can run."""
        source = Mock(spec=PollingSource)
        source.open_merge_request_iids.side_effect = lambda _: iter([self.mr.iid])
        source.merge_request.return_value = self.mr
        jobs = SqliteReviewRepository(self.path / "jobs.sqlite3")
        stop = threading.Event()

        self.assertEqual(poll_once(source, jobs, (42,), stop), 1)
        first = jobs.claim(max_per_project=1)
        jobs.fail(first, None)

        reopened = SqliteReviewRepository(jobs.path)
        self.assertEqual(poll_once(source, reopened, (42,), stop), 0)
        self.assertIsNone(reopened.claim(max_per_project=1))

        source.merge_request.return_value = replace(
            self.mr, target_branch="release", diff_refs=replace(self.refs, start_sha="3" * 40),
        )
        self.assertEqual(poll_once(source, reopened, (42,), stop), 1)
        retry = reopened.claim(max_per_project=1)
        self.assertEqual(retry.head, first.head)
        self.assertNotEqual(retry.key, first.key)
        source.member_project_ids.assert_not_called()
        reopened.finish(retry)
        self.assertTrue(reopened.enqueue(first.key, first.project_id, first.iid, first.head))
        self.assertEqual(reopened.claim(max_per_project=1).attempts, 1)

    def test_scan_skips_unavailable_projects_drafts_and_unprepared_diffs(self) -> None:
        """Continue the scan past unavailable projects and ineligible requests."""
        source = Mock(spec=PollingSource)
        source.member_project_ids.return_value = iter([7, 42])
        source.open_merge_request_iids.side_effect = [MergeRequestUnavailable(403), iter([1, 2, 3])]
        source.merge_request.side_effect = [
            replace(self.mr, iid=1, draft=True),
            replace(self.mr, iid=2, diff_refs=None),
            self.mr,
        ]
        jobs = SqliteReviewRepository(self.path / "jobs.sqlite3")

        self.assertEqual(poll_once(source, jobs, (), threading.Event()), 1)
        self.assertEqual(jobs.claim(max_per_project=1).iid, self.mr.iid)

    def test_polling_app_recovers_from_a_failed_scan_and_disables_webhooks(self) -> None:
        """Run repeated API scans without a webhook token or listener route."""
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            """Mock a transient failure, paginated projects, and one ready diff."""
            requests.append(request)
            path = request.url.path
            if len(requests) == 1:
                return httpx.Response(503)
            if path == "/api/v4/projects":
                if request.url.params["page"] == "1":
                    return httpx.Response(
                        200, json=[{"id": 7}],
                        headers={"Link": '<https://other.example/projects?page=2>; rel="next"'},
                    )
                return httpx.Response(200, json=[{"id": 42}])
            if path == "/api/v4/projects/7/merge_requests":
                return httpx.Response(404)
            if path == "/api/v4/projects/42/merge_requests":
                return httpx.Response(200, json=[
                    {"iid": 2, "state": "opened", "draft": True},
                    {"iid": 3, "state": "opened"},
                ])
            if path == "/api/v4/projects/42/merge_requests/3":
                return httpx.Response(200, json={
                    "iid": 3, "target_project_id": 42, "state": "opened", "title": "Update config",
                    "source_branch": "change", "target_branch": "main", "sha": self.mr.sha,
                    "diff_refs": {
                        "base_sha": self.refs.base_sha,
                        "start_sha": self.refs.start_sha,
                        "head_sha": self.refs.head_sha,
                    },
                })
            raise AssertionError(f"Unexpected GitLab request {path}")

        gateway = GitLabGateway(self.settings.gitlab.url, "test-pat")
        self.addCleanup(gateway.close)
        gateway.client.close()
        gateway.client = httpx.Client(
            base_url="https://gitlab.example.com/api/v4/",
            transport=httpx.MockTransport(respond),
        )
        with patch("reviewbuddy.bootstrap.GitLabGateway", return_value=gateway), patch(
            "reviewbuddy.bootstrap.work", side_effect=lambda task, jobs, stop, **kwargs: stop.wait()
        ):
            app = create_app(self.settings, self.secrets, self.path)
            with TestClient(app) as client:
                self.assertEqual(client.get("/healthz").status_code, 200)
                self.assertEqual(client.post("/webhooks/gitlab").status_code, 404)
                deadline = time.monotonic() + 5
                while (job := app.state.jobs.claim(max_per_project=1)) is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                self.assertIsNotNone(job)
                self.assertEqual((job.project_id, job.iid, job.head), (42, 3, self.mr.sha))

        self.assertTrue(all(request.url.host == "gitlab.example.com" for request in requests))
        self.assertEqual(requests[1].url.params["membership"], "true")
        self.assertTrue(gateway.client.is_closed)

    def test_webhook_mode_requires_the_webhook_token(self) -> None:
        """Check that the webhook token remains mandatory for webhook deployments."""
        settings = self.settings.model_copy(
            update={"gitlab": self.settings.gitlab.model_copy(update={"mode": "webhook"})}
        )
        with self.assertRaisesRegex(ValueError, "GITLAB_WEBHOOK_TOKEN"):
            create_app(settings, self.secrets, self.path)

    def test_polling_cli_binds_health_to_loopback(self) -> None:
        """Check that polling keeps the HTTP listener local even with a public host setting."""
        self.assertEqual(self.settings.gitlab.mode, "polling")
        with (
            patch.dict(os.environ, {"REVIEWBUDDY_HOST": "0.0.0.0", "REVIEWBUDDY_DATA_DIR": str(self.path)}),
            patch("reviewbuddy.main.Settings", return_value=self.settings),
            patch("reviewbuddy.main.Secrets", return_value=self.secrets),
            patch("reviewbuddy.main.logging"),
            patch("reviewbuddy.main.uvicorn.run") as serve,
        ):
            main()

        self.assertEqual(serve.call_args.kwargs["host"], "127.0.0.1")
