"""Test review decisions, publication retries, and webhook queueing."""

import json
import sqlite3
import unittest
from contextlib import closing, nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from starlette.testclient import TestClient

from reviewbuddy.application.ports import CodeCheckout, MergeRequestGateway, MergeRequestUnavailable, ReviewEngine
from reviewbuddy.application.publication import Note, PublicationPlan
from reviewbuddy.application.repositories import Job, StoredReview
from reviewbuddy.application.review import ReviewMergeRequest, report_review_failure
from reviewbuddy.bootstrap import create_app
from reviewbuddy.config import Secrets, Settings
from reviewbuddy.domain.merge_requests import DiffRefs, MergeRequest, Project
from reviewbuddy.domain.reviews import DiffPosition, FileDiff, Finding, Patch, ReviewResult
from reviewbuddy.infrastructure.sqlite import SqliteProjectMemoryRepository, SqliteReviewRepository


class ReviewTest(unittest.TestCase):
    """Run reviews against a temporary database and fake external services."""

    def setUp(self):
        """Create a review job, a changed file, and the services used by each test."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.settings = Settings(
            gitlab={"url": "https://gitlab.example.com", "mode": "webhook"},
            model={"provider": "openai", "id": "test"},
            review={"auto_approve": True},
            system_prompt="Review the patch.",
            instructions=["Read changed code."],
        )
        self.secrets = Secrets(
            gitlab_token="test-pat", gitlab_webhook_token="test-hook", openai_api_key="test-key"
        )
        self.jobs = SqliteReviewRepository(self.path / "jobs.sqlite3")
        self.gitlab = Mock(spec=MergeRequestGateway)
        self.gitlab.project.return_value = Project(
            id=42, path_with_namespace="org/project", namespace_id=7
        )
        self.gitlab.published_markers.return_value = set()
        self.refs = DiffRefs(base_sha="1" * 40, start_sha="1" * 40, head_sha="2" * 40)
        self.mr = MergeRequest(
            iid=3, target_project_id=42, state="opened", title="Update config",
            source_branch="change", target_branch="main", sha=self.refs.head_sha, diff_refs=self.refs,
        )
        self.gitlab.merge_request.return_value = self.mr
        self.job = Job("webhook", 42, self.mr.iid, self.refs.head_sha, 1)
        file = FileDiff(
            "old.conf", "new.conf", "@@ -5,1 +7,1 @@\n-old_value\n+new_value\n", {7}, {5},
        )
        self.checkout = Mock(spec=CodeCheckout)
        self.source = Mock()
        self.source.patch.return_value = Patch(files=[file])
        self.checkout.checkout.side_effect = lambda *args: nullcontext(self.source)
        self.engine = Mock(spec=ReviewEngine)
        self.reviewer = ReviewMergeRequest(
            merge_requests=self.gitlab,
            checkout=self.checkout,
            engine=self.engine,
            plans=self.jobs,
            memory=SqliteProjectMemoryRepository(self.path / "memory.sqlite3"),
            origin="test",
            auto_approve=True,
        )

    def clean_result(self):
        """Have the fake engine return a completed review with no findings."""
        self.engine.review.return_value = ReviewResult(verdict="clean", summary="Clean.", findings=[])

    def test_clean_review_approves_the_reviewed_sha(self):
        """Check that approval targets the exact commit reviewed."""
        self.clean_result()
        self.gitlab.approve.return_value = True
        self.reviewer.run(self.job)
        self.gitlab.approve.assert_called_once_with(42, self.mr.iid, self.refs.head_sha)
        self.assertIn("Approved by ReviewBuddy.", self.gitlab.publish.call_args.args[2].body)

    def test_incomplete_diff_never_approves(self):
        """Check that a partial patch produces a comment without approval."""
        self.clean_result()
        self.source.patch.return_value.limitations.append("Patch limit reached.")
        self.reviewer.run(self.job)
        self.gitlab.approve.assert_not_called()
        self.assertIn("Review incomplete", self.gitlab.publish.call_args.args[2].body)

    def test_new_diff_with_same_head_is_stale(self):
        """Check that a changed start commit blocks publication even when the head matches."""
        self.clean_result()
        retargeted = replace(self.mr, diff_refs=replace(self.refs, start_sha="3" * 40))
        self.gitlab.merge_request.side_effect = [self.mr, retargeted]
        self.reviewer.run(self.job)
        self.gitlab.approve.assert_not_called()
        self.gitlab.publish.assert_not_called()

    def test_resume_after_inline_thread_was_accepted(self):
        """Resume a saved plan and skip the thread GitLab already accepted."""
        finding = Finding(
            severity="medium", path="old.conf", side="old", line=5, title="Removed fallback",
            explanation="Existing clients require the fallback.", remediation="Preserve the fallback.",
        )
        self.engine.review.return_value = ReviewResult(verdict="findings", summary="", findings=[finding])
        self.gitlab.publish.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.reviewer.run(self.job)

        _, _, note, marker = self.gitlab.publish.call_args.args
        self.assertEqual(note.position, DiffPosition(self.refs, "old.conf", "new.conf", "old", 5))
        self.gitlab.published_markers.return_value = {marker}
        self.gitlab.publish.reset_mock(side_effect=True)
        self.reviewer.run(self.job)
        self.engine.review.assert_called_once()
        self.gitlab.publish.assert_called_once()
        self.assertIn("1 actionable finding", self.gitlab.publish.call_args.args[2].body)
        self.gitlab.approve.assert_not_called()

    def test_equal_mr_iids_and_revisions_are_reviewed_separately(self):
        """Check that matching merge request numbers and commits stay separate across projects."""
        self.clean_result()
        self.gitlab.approve.return_value = True
        self.reviewer.run(self.job)

        self.gitlab.project.return_value = Project(
            id=84, path_with_namespace="org/another-project", namespace_id=7
        )
        self.gitlab.merge_request.return_value = replace(self.mr, target_project_id=84)
        self.reviewer.run(Job(self.job.key, 84, self.job.iid, self.job.head, 1))

        self.assertEqual(self.gitlab.approve.call_args_list, [
            call(42, self.job.iid, self.job.head),
            call(84, self.job.iid, self.job.head),
        ])
        self.assertEqual([args[0] for args, _ in self.gitlab.publish.call_args_list], [42, 84])
        self.assertEqual([args[0].id for args, _ in self.checkout.checkout.call_args_list], [42, 84])
        self.assertEqual([args[-1] for args, _ in self.engine.review.call_args_list], [[], []])
        self.assertNotEqual(
            self.gitlab.publish.call_args_list[0].args[3],
            self.gitlab.publish.call_args_list[1].args[3],
        )

    def test_project_unavailable_to_service_account_is_not_reviewed(self):
        """Check that missing project access stops the review before checkout."""
        self.gitlab.project.side_effect = MergeRequestUnavailable(404)
        self.reviewer.run(self.job)
        self.checkout.checkout.assert_not_called()
        self.engine.review.assert_not_called()
        self.gitlab.publish.assert_not_called()

    def test_failure_comment_includes_reason_and_is_reused_on_retry(self):
        """Verify the failure explanation and check that retries avoid duplicate comments."""
        report_review_failure(self.gitlab, self.jobs, "test", self.job, "Git fetch failed.")
        project, iid, note, marker = self.gitlab.publish.call_args.args
        self.assertEqual((project, iid), (self.job.project_id, self.job.iid))
        self.assertIn(self.job.head[:12], note.body)
        self.assertIn("Git fetch failed.", note.body)

        self.gitlab.published_markers.return_value = {marker}
        report_review_failure(self.gitlab, self.jobs, "test", self.job, "Git fetch failed.")
        self.gitlab.publish.assert_called_once()

    def test_failure_comment_is_skipped_for_superseded_head_or_completed_review(self):
        """Skip failure comments once the revision changes or the review succeeds."""
        self.gitlab.merge_request.return_value = replace(self.mr, sha="3" * 40)
        report_review_failure(self.gitlab, self.jobs, "test", self.job, "Git fetch failed.")
        self.gitlab.publish.assert_not_called()

        self.gitlab.merge_request.return_value = self.mr
        self.clean_result()
        self.reviewer.run(self.job)
        self.gitlab.publish.reset_mock()
        report_review_failure(self.gitlab, self.jobs, "test", self.job, "Git fetch failed.")
        self.gitlab.publish.assert_not_called()

    def test_webhook_keys_are_deduplicated_within_each_target_project(self):
        """Check that webhook delivery keys are unique within each target project."""
        app = create_app(self.settings, self.secrets, self.path)
        headers = {
            "X-Gitlab-Event": "Merge Request Hook",
            "X-Gitlab-Token": "test-hook",
            "Idempotency-Key": "same-event-key",
        }
        with patch("reviewbuddy.bootstrap.work", side_effect=lambda task, jobs, stop, **kwargs: stop.wait()):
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
                queued = [app.state.jobs.claim(max_per_project=1), app.state.jobs.claim(max_per_project=1)]
                self.assertEqual([job.project_id for job in queued], [42, 84])
                self.assertIsNone(app.state.jobs.claim(max_per_project=1))

    def test_legacy_queue_recovers_running_jobs_and_publication_plans(self):
        """Import interrupted jobs and saved notes from the old database format."""
        legacy_path = self.path / "legacy.sqlite3"
        position = {
            "position_type": "text", **asdict(self.refs),
            "old_path": "old.conf", "new_path": "new.conf", "old_line": 5,
        }
        data = {
            "findings": [{"body": "Finding", "position": position}],
            "summary": "Summary", "verdict": "findings", "approve": False,
        }
        with closing(sqlite3.connect(legacy_path)) as db, db:
            db.executescript("""
                CREATE TABLE jobs (key, iid, head, attempts, available_at, state);
                CREATE TABLE reviews (key, plan, done);
            """)
            db.execute("INSERT INTO jobs VALUES ('legacy-hook', 3, ?, 1, 0, 'running')", (self.job.head,))
            db.execute("INSERT INTO reviews VALUES ('finished', ?, 1)", (json.dumps(data),))

        self.jobs.import_project(legacy_path, 42)
        job = self.jobs.claim(max_per_project=1)
        self.assertEqual(job, Job("legacy-hook", 42, 3, self.job.head, 2))
        plan = PublicationPlan(
            [Note("Finding", DiffPosition(self.refs, "old.conf", "new.conf", "old", 5))],
            "Summary", "findings", False,
        )
        self.assertEqual(self.jobs.review("finished"), StoredReview(plan, True))
        self.jobs.finish(job)

        self.jobs.import_project(legacy_path, 42)
        self.assertIsNone(self.jobs.claim(max_per_project=1))
