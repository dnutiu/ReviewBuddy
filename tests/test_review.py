import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from reviewbuddy.agent import Finding, ReviewResult
from reviewbuddy.config import Secrets, Settings
from reviewbuddy.gitlab import MARKER, DiffRefs, MergeRequest, Project
from reviewbuddy.jobs import Job, Jobs
from reviewbuddy.repository import FileDiff, Patch
from reviewbuddy.review import Reviewer


class ReviewTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name)
        settings = Settings(
            gitlab={"url": "https://gitlab.example.com", "project_id": 42},
            model={"provider": "openai", "id": "test"},
            review={"auto_approve": True},
            system_prompt="Review the patch.",
            instructions=["Read changed code."],
        )
        secrets = Secrets(
            gitlab_token="test-pat", gitlab_webhook_token="test-hook", openai_api_key="test-key"
        )
        self.jobs = Jobs(path / "jobs.sqlite3")
        self.reviewer = Reviewer(settings, secrets, path, self.jobs)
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
        self.job = Job("webhook", self.mr.iid, self.refs.head_sha, 1)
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
        self.gitlab.approve.assert_called_once_with(self.mr.iid, self.refs.head_sha)
        self.assertIn("Approved by ReviewBuddy.", self.gitlab.publish.call_args.args[1])

    def test_incomplete_diff_never_approves(self):
        self.clean_result()
        self.checkout.return_value.patch.return_value.limitations.append("Patch limit reached.")
        self.reviewer.run(self.job)
        self.gitlab.approve.assert_not_called()
        self.assertIn("Review incomplete", self.gitlab.publish.call_args.args[1])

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

        _, body, position = self.gitlab.publish.call_args.args
        self.assertEqual(position["old_path"], "old.conf")
        self.assertEqual(position["new_path"], "new.conf")
        self.assertEqual(position["old_line"], 5)
        self.assertNotIn("new_line", position)
        self.gitlab.published_markers.return_value = set(re.findall(MARKER, body))
        self.gitlab.publish.reset_mock(side_effect=True)
        self.reviewer.run(self.job)
        self.model.assert_called_once()
        self.gitlab.publish.assert_called_once()
        self.assertIn("1 actionable finding", self.gitlab.publish.call_args.args[1])
        self.gitlab.approve.assert_not_called()
