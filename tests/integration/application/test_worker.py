"""Test process pool scheduling, recovery, and failure notifications."""

import multiprocessing
import os
import sqlite3
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path

from reviewbuddy.application.repositories import Job
from reviewbuddy.application.worker import work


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


def run_until(jobs, directory, task, completed, *, max_workers=2, max_per_project=1):
    """Run the coordinator until the expected result appears, then stop it."""
    stop = threading.Event()
    pool = partial(
        ProcessPoolExecutor,
        max_workers=max_workers,
        mp_context=multiprocessing.get_context("spawn"),
    )
    coordinator = threading.Thread(
        target=work,
        args=(partial(task, directory), jobs, stop),
        kwargs={
            "make_pool": pool,
            "max_workers": max_workers,
            "max_per_project": max_per_project,
        },
    )
    coordinator.start()
    try:
        deadline = time.monotonic() + 15
        while (
            coordinator.is_alive() and not completed() and time.monotonic() < deadline
        ):
            stop.wait(0.03)
        assert completed(), job_states(jobs)
    finally:
        stop.set()
        coordinator.join(timeout=12)
        assert not coordinator.is_alive()


def job_states(jobs):
    with closing(sqlite3.connect(jobs.path)) as db:
        return dict(db.execute("SELECT key, state FROM jobs"))


def test_pool_runs_different_projects_in_parallel_and_serializes_each_project(
    jobs, tmp_path, refs
):
    jobs.enqueue("first", 10, 1, refs.head_sha)
    jobs.enqueue("same-project", 10, 2, refs.head_sha)
    jobs.enqueue("other-project", 20, 1, refs.head_sha)

    run_until(
        jobs,
        tmp_path,
        run_parallel_job,
        lambda: list(job_states(jobs).values()).count("done") == 3,
    )

    first_pid = (tmp_path / "first").read_text()
    other_pid = (tmp_path / "other-project").read_text()
    assert first_pid != other_pid
    assert str(os.getpid()) not in {first_pid, other_pid}
    assert (tmp_path / "same-project-complete").exists()


def test_pool_can_review_five_merge_requests_in_one_project_at_once(
    jobs, tmp_path, refs
):
    for iid in range(1, 6):
        jobs.enqueue(f"mr-{iid}", 10, iid, refs.head_sha)

    run_until(
        jobs,
        tmp_path,
        run_five_parallel_jobs,
        lambda: list(job_states(jobs).values()).count("done") == 5,
        max_workers=5,
        max_per_project=5,
    )

    pids = {(tmp_path / f"mr-{iid}").read_text() for iid in range(1, 6)}
    assert len(pids) == 5
    assert str(os.getpid()) not in pids


def test_broken_pool_is_replaced_to_post_the_terminal_failure(jobs, tmp_path, refs):
    jobs.enqueue("crash", 10, 1, refs.head_sha)
    with closing(sqlite3.connect(jobs.path)) as db, db:
        db.execute("UPDATE jobs SET attempts = 5")

    run_until(
        jobs,
        tmp_path,
        run_crashing_job,
        lambda: job_states(jobs) == {"crash": "failed"},
    )

    assert (
        tmp_path / "failure-comment"
    ).read_text() == "A review worker process exited unexpectedly."
