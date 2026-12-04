"""Test process pool scheduling, recovery, and failure notifications."""

import multiprocessing
import os
import sqlite3
import threading
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from reviewbuddy.application.repositories import Job
from reviewbuddy.application.worker import work
from reviewbuddy.infrastructure.sqlite import SqliteReviewRepository


def wait_for_file(path: Path) -> bool:
    """Wait briefly for another process to create a test marker."""
    deadline = time.monotonic() + 10
    while not path.exists():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.01)
    return True


def run_parallel_job(directory: Path, job: Job) -> str | None:
    """Use marker files to check when each project job starts or finishes."""
    if job.key == "first":
        (directory / "first").write_text(str(os.getpid()))
        if not wait_for_file(directory / "other-project"):
            return "Another project never ran in parallel."
        (directory / "first-complete").touch()
    elif job.key == "other-project":
        if not wait_for_file(directory / "first"):
            return "The first project never ran in parallel."
        (directory / "other-project").write_text(str(os.getpid()))
    elif (directory / "first-complete").exists():
        (directory / "same-project-complete").touch()
    return None


def run_crashing_job(directory: Path, job: Job) -> str | None:
    """Crash the review worker and record the reason carried by its failure job."""
    if job.failure_reason is None:
        os._exit(7)
    (directory / "failure-comment").write_text(job.failure_reason)
    return None


def run_five_parallel_jobs(directory: Path, job: Job) -> str | None:
    """Keep five jobs active at once by waiting for all their markers."""
    (directory / f"mr-{job.iid}").write_text(str(os.getpid()))
    for iid in range(1, 6):
        if not wait_for_file(directory / f"mr-{iid}"):
            return "Five merge requests did not run concurrently."
    return None


class WorkerTest(unittest.TestCase):
    """Exercise the coordinator and SQLite queue with local worker processes."""

    def setUp(self):
        """Create a fresh SQLite queue and a commit ID for test jobs."""
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.jobs = SqliteReviewRepository(self.path / "jobs.sqlite3")
        self.head = "2" * 40

    def _run_until(self, task, completed, *, max_workers: int = 2, max_per_project: int = 1) -> None:
        """Run the coordinator until the expected result appears, then stop it."""
        stop = threading.Event()
        pool = partial(
            ProcessPoolExecutor, max_workers=max_workers, mp_context=multiprocessing.get_context("spawn")
        )
        coordinator = threading.Thread(
            target=work,
            args=(partial(task, self.path), self.jobs, stop),
            kwargs={"make_pool": pool, "max_workers": max_workers, "max_per_project": max_per_project},
        )
        coordinator.start()
        try:
            deadline = time.monotonic() + 15
            while coordinator.is_alive() and not completed() and time.monotonic() < deadline:
                stop.wait(0.03)
            self.assertTrue(completed())
        finally:
            stop.set()
            coordinator.join(timeout=12)
            self.assertFalse(coordinator.is_alive())

    def _states(self) -> dict[str, str]:
        """Read the queued jobs and their current states."""
        with closing(sqlite3.connect(self.jobs.path)) as db:
            return dict(db.execute("SELECT key, state FROM jobs"))

    def test_pool_runs_different_projects_in_parallel_and_serializes_each_project(self):
        """Verify that a project limit of one still allows other projects to run."""
        self.jobs.enqueue("first", 10, 1, self.head)
        self.jobs.enqueue("same-project", 10, 2, self.head)
        self.jobs.enqueue("other-project", 20, 1, self.head)

        self._run_until(run_parallel_job, lambda: list(self._states().values()).count("done") == 3)

        first_pid = (self.path / "first").read_text()
        other_pid = (self.path / "other-project").read_text()
        self.assertNotEqual(first_pid, other_pid)
        self.assertNotIn(str(os.getpid()), {first_pid, other_pid})
        self.assertTrue((self.path / "same-project-complete").exists())

    def test_pool_can_review_five_merge_requests_in_one_project_at_once(self):
        """Verify that one project can run five independent review processes."""
        for iid in range(1, 6):
            self.jobs.enqueue(f"mr-{iid}", 10, iid, self.head)

        self._run_until(
            run_five_parallel_jobs,
            lambda: list(self._states().values()).count("done") == 5,
            max_workers=5,
            max_per_project=5,
        )

        pids = {(self.path / f"mr-{iid}").read_text() for iid in range(1, 6)}
        self.assertEqual(len(pids), 5)
        self.assertNotIn(str(os.getpid()), pids)

    def test_claim_enforces_project_capacity_and_merge_request_exclusion(self):
        """Check the project limit and that only one job per merge request can run."""
        self.jobs.enqueue("first", 10, 1, self.head)
        self.jobs.enqueue("same-mr", 10, 1, "3" * 40)
        self.jobs.enqueue("second", 10, 2, self.head)
        self.jobs.enqueue("third", 10, 3, self.head)
        self.jobs.enqueue("other-project", 20, 1, self.head)

        first = self.jobs.claim(max_per_project=2)
        second = self.jobs.claim(max_per_project=2)
        other = self.jobs.claim(max_per_project=2)
        self.assertEqual((first.key, second.key, other.key), ("first", "second", "other-project"))
        self.assertIsNone(self.jobs.claim(max_per_project=2))

        self.jobs.finish(first)
        self.assertEqual(self.jobs.claim(max_per_project=2).key, "same-mr")
        self.jobs.finish(second)
        self.assertEqual(self.jobs.claim(max_per_project=2).key, "third")

    def test_broken_pool_is_replaced_to_post_the_terminal_failure(self):
        """Check that a new process pool can handle the crashed job's final failure."""
        self.jobs.enqueue("crash", 10, 1, self.head)
        with closing(sqlite3.connect(self.jobs.path)) as db, db:
            db.execute("UPDATE jobs SET attempts = 5")

        self._run_until(run_crashing_job, lambda: self._states() == {"crash": "failed"})

        self.assertEqual(
            (self.path / "failure-comment").read_text(),
            "A review worker process exited unexpectedly.",
        )

    def test_failure_notification_survives_restart_and_can_be_retried(self):
        """Check that an interrupted failure comment can resume from SQLite."""
        old_path = self.path / "old-schema.sqlite3"
        with closing(sqlite3.connect(old_path)) as db, db:
            db.execute("""
                CREATE TABLE jobs (
                    key TEXT NOT NULL, project_id INTEGER NOT NULL, iid INTEGER NOT NULL,
                    head TEXT NOT NULL, attempts INTEGER NOT NULL, available_at REAL NOT NULL,
                    state TEXT NOT NULL, PRIMARY KEY (project_id, key)
                )
            """)
            db.execute("INSERT INTO jobs VALUES ('last-attempt', 10, 1, ?, 5, 0, 'running')", (self.head,))

        upgraded = SqliteReviewRepository(old_path)
        review_job = upgraded.claim(max_per_project=1)
        self.assertEqual(review_job, Job("last-attempt", 10, 1, self.head, 6))
        upgraded.queue_failure_comment(review_job, "Git fetch failed.")
        expected = Job("last-attempt", 10, 1, self.head, 1, "Git fetch failed.")
        self.assertEqual(upgraded.claim(max_per_project=1), expected)

        reopened = SqliteReviewRepository(old_path)
        self.assertEqual(
            reopened.claim(max_per_project=1),
            Job("last-attempt", 10, 1, self.head, 2, "Git fetch failed."),
        )
