import re
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import httpx
from starlette.testclient import TestClient

from reviewbuddy.agent import Finding, ReviewResult
from reviewbuddy.config import Secrets, Settings
from reviewbuddy.gitlab import MARKER, DiffRefs, MergeRequest, Project
from reviewbuddy.jobs import Job, Jobs
from reviewbuddy.repository import FileDiff, Patch
from reviewbuddy.review import Reviewer
from reviewbuddy.server import create_app


class ReviewTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.settings = Settings(
            gitlab={"url": "https://gitlab.example.com"},
            model={"provider": "openai", "id": "test"},
            review={"auto_approve": True},
            system_prompt="Review the patch.",
            instructions=["Read changed code."],
        )
        self.secrets = Secrets(
            gitlab_token="test-pat", gitlab_webhook_token="test-hook", openai_api_key="test-key"
        )
        self.jobs = Jobs(self.path / "jobs.sqlite3")
        self.reviewer = Reviewer(self.settings, self.secrets, self.path, self.jobs)
        self.reviewer.close()
        self.gitlab = self.reviewer.gitlab = Mock()
        self.gitlab.project.return_value = Project(
            id=42, path_with_namespace="org/project", namespace={"id": 7}
        )
        self.gitlab.published_markers.return_value = set()
        self.refs = DiffRefs(base_sha="1" * 40, start_sha="1" * 40, head_sha="2" * 40)
        self.mr = MergeRequest(
            iid=3, target_project_id=42, state="opened", title="Update config",
            source_branch="change", target_branch="main", sha=self.refs.head_sha, diff_refs=self.refs,
        )
        self.gitlab.merge_request.return_value = self.mr
        self.job = Job("webhook", 42, self.mr.iid, self.refs.head_sha, 1)
        self.file = FileDiff("old.conf", "new.conf", "100644", "100644")
        self.file.set_patch("@@ -5,1 +7,1 @@\n-old_value\n+new_value\n")
        with_checkout = patch("reviewbuddy.review.Repository.checkout")
        self.checkout = with_checkout.start()
        self.checkout.return_value.patch.return_value = Patch(files=[self.file])
        self.addCleanup(with_checkout.stop)
        with_model = patch("reviewbuddy.review.review_code")
        self.model = with_model.start()
        self.addCleanup(with_model.stop)

    def clean_result(self):
        self.model.return_value = ReviewResult(verdict="clean", summary="Clean.", findings=[])

    def test_clean_review_approves_the_reviewed_sha(self):
        self.clean_result()
        self.gitlab.approve.return_value = True
        self.reviewer.run(self.job)
        self.gitlab.approve.assert_called_once_with(42, self.mr.iid, self.refs.head_sha)
        self.assertIn("Approved by ReviewBuddy.", self.gitlab.publish.call_args.args[2])

    def test_incomplete_diff_never_approves(self):
        self.clean_result()
        self.checkout.return_value.patch.return_value.limitations.append("Patch limit reached.")
        self.reviewer.run(self.job)
        self.gitlab.approve.assert_not_called()
        self.assertIn("Review incomplete", self.gitlab.publish.call_args.args[2])

    def test_new_diff_with_same_head_is_stale(self):
        self.clean_result()
        retargeted = self.mr.model_copy(update={
            "diff_refs": self.refs.model_copy(update={"start_sha": "3" * 40}),
        })
        self.gitlab.merge_request.side_effect = [self.mr, retargeted]
        self.reviewer.run(self.job)
        self.gitlab.approve.assert_not_called()
        self.gitlab.publish.assert_not_called()

    def test_resume_after_inline_thread_was_accepted(self):
        finding = Finding(
            severity="medium", path="old.conf", side="old", line=5, title="Removed fallback",
            explanation="Existing clients require the fallback.", remediation="Preserve the fallback.",
        )
        self.model.return_value = ReviewResult(verdict="findings", summary="", findings=[finding])
        self.gitlab.publish.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.reviewer.run(self.job)

        _, _, body, position = self.gitlab.publish.call_args.args
        self.assertEqual(position["old_path"], "old.conf")
        self.assertEqual(position["new_path"], "new.conf")
        self.assertEqual(position["old_line"], 5)
        self.assertNotIn("new_line", position)
        self.gitlab.published_markers.return_value = set(re.findall(MARKER, body))
        self.gitlab.publish.reset_mock(side_effect=True)
        self.reviewer.run(self.job)
        self.model.assert_called_once()
        self.gitlab.publish.assert_called_once()
        self.assertIn("1 actionable finding", self.gitlab.publish.call_args.args[2])
        self.gitlab.approve.assert_not_called()

    def test_equal_mr_iids_and_revisions_are_reviewed_separately(self):
        self.clean_result()
        self.gitlab.approve.return_value = True
        self.reviewer.run(self.job)

        self.gitlab.project.return_value = Project(
            id=84, path_with_namespace="org/another-project", namespace={"id": 7}
        )
        self.gitlab.merge_request.return_value = self.mr.model_copy(update={"target_project_id": 84})
        self.reviewer.run(Job(self.job.key, 84, self.job.iid, self.job.head, 1))

        self.assertEqual(self.gitlab.approve.call_args_list, [
            call(42, self.job.iid, self.job.head),
            call(84, self.job.iid, self.job.head),
        ])
        self.assertEqual([args[0] for args, _ in self.gitlab.publish.call_args_list], [42, 84])
        self.assertEqual([args[2] for args, _ in self.checkout.call_args_list], [42, 84])
        self.assertEqual([args[-1] for args, _ in self.model.call_args_list], [[], []])
        self.assertNotEqual(
            MARKER.search(self.gitlab.publish.call_args_list[0].args[2]).group(1),
            MARKER.search(self.gitlab.publish.call_args_list[1].args[2]).group(1),
        )

    def test_project_unavailable_to_service_account_is_not_reviewed(self):
        request = httpx.Request("GET", "https://gitlab.example.com/api/v4/projects/42")
        response = httpx.Response(404, request=request)
        self.gitlab.project.side_effect = httpx.HTTPStatusError(
            "Unavailable", request=response.request, response=response,
        )
        self.reviewer.run(self.job)
        self.checkout.assert_not_called()
        self.model.assert_not_called()
        self.gitlab.publish.assert_not_called()

    def test_webhook_keys_are_deduplicated_within_each_target_project(self):
        app = create_app(self.settings, self.secrets, self.path)
        headers = {
            "X-Gitlab-Event": "Merge Request Hook",
            "X-Gitlab-Token": "test-hook",
            "Idempotency-Key": "same-event-key",
        }
        with patch("reviewbuddy.server.work", side_effect=lambda reviewer, jobs, stop: stop.wait()):
            with TestClient(app) as client:
                for project_id in (42, 84):
                    payload = {
                        "object_kind": "merge_request",
                        "object_attributes": {
                            "action": "open", "iid": 3, "source_project_id": 100,
                            "target_project_id": project_id, "last_commit": {"id": self.job.head},
                        },
                    }
                    accepted = client.post("/webhooks/gitlab", json=payload, headers=headers)
                    duplicate = client.post("/webhooks/gitlab", json=payload, headers=headers)
                    self.assertEqual(accepted.status_code, 202)
                    self.assertEqual(duplicate.json()["status"], "duplicate")
                queued = [app.state.jobs.claim(), app.state.jobs.claim()]
                self.assertEqual([job.project_id for job in queued], [42, 84])
                self.assertIsNone(app.state.jobs.claim())

    def test_legacy_queue_recovers_running_jobs_and_publication_plans(self):
        legacy_path = self.path / "legacy.sqlite3"
        with closing(sqlite3.connect(legacy_path)) as db, db:
            db.executescript("""
                CREATE TABLE jobs (key, iid, head, attempts, available_at, state);
                CREATE TABLE reviews (key, plan, done);
                INSERT INTO reviews VALUES ('finished', 'plan', 1);
            """)
            db.execute("INSERT INTO jobs VALUES ('legacy-hook', 3, ?, 1, 0, 'running')", (self.job.head,))

        self.jobs.import_project(legacy_path, 42)
        job = self.jobs.claim()
        self.assertEqual(job, Job("legacy-hook", 42, 3, self.job.head, 2))
        self.assertEqual(self.jobs.review("finished"), ("plan", 1))
        self.jobs.finish(job)

        self.jobs.import_project(legacy_path, 42)
        self.assertIsNone(self.jobs.claim())
