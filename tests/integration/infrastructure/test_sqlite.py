"""Verify persistence, legacy upgrades, and atomic queue claims."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from threading import Barrier
from types import SimpleNamespace

from reviewbuddy.application.publication import ChunkPlan, Note, PublicationPlan
from reviewbuddy.application.repositories import Job, StoredChunk, StoredReview
from reviewbuddy.domain.reviews import DiffPosition, FindingDigest
from reviewbuddy.infrastructure.sqlite import (
    SqliteProjectMemoryRepository,
    SqliteReviewRepository,
)


def test_claim_enforces_project_capacity_and_merge_request_exclusion(jobs, refs):
    jobs.enqueue("first", 10, 1, refs.head_sha)
    first = jobs.claim(max_per_project=2)
    jobs.enqueue("same-mr", 10, 1, "3" * 40)
    jobs.enqueue("second", 10, 2, refs.head_sha)
    jobs.enqueue("third", 10, 3, refs.head_sha)
    jobs.enqueue("other-project", 20, 1, refs.head_sha)

    second = jobs.claim(max_per_project=2)
    other = jobs.claim(max_per_project=2)
    assert (first.key, second.key, other.key) == ("first", "second", "other-project")
    assert jobs.claim(max_per_project=2) is None

    jobs.finish(first)
    assert jobs.claim(max_per_project=2).key == "same-mr"
    jobs.finish(second)
    assert jobs.claim(max_per_project=2).key == "third"


def test_concurrent_claims_never_run_two_revisions_of_the_same_merge_request(
    jobs, refs
):
    jobs.enqueue("first", 10, 1, refs.head_sha)
    first = jobs.claim(max_per_project=2)
    assert first == Job("first", 10, 1, refs.head_sha, 1)
    jobs.enqueue("second", 10, 1, "3" * 40)
    assert jobs.claim(max_per_project=2) is None

    jobs.finish(first)
    start = Barrier(2)

    def claim():
        start.wait(timeout=5)
        return jobs.claim(max_per_project=2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = [pool.submit(claim) for _ in range(2)]
        active = [
            job for future in claims if (job := future.result(timeout=10)) is not None
        ]

    assert active == [Job("second", 10, 1, "3" * 40, 1)]


def test_enqueue_supersedes_older_queued_jobs_for_the_same_merge_request(jobs, refs):
    jobs.enqueue("rev-1", 10, 1, refs.head_sha)
    jobs.enqueue("compatibility:hook:1", 10, 1, refs.head_sha)
    jobs.enqueue("other-mr", 10, 2, refs.head_sha)
    jobs.enqueue("rev-2", 10, 1, "3" * 40)
    jobs.enqueue("rev-3", 10, 1, "5" * 40)

    claimed = []
    while (job := jobs.claim(max_per_project=5)) is not None:
        claimed.append(job)
        jobs.finish(job)

    assert [job.key for job in claimed] == [
        "compatibility:hook:1",
        "other-mr",
        "rev-3",
    ]


def test_superseded_running_job_does_not_retry_or_queue_failure_comment(jobs, refs):
    jobs.enqueue("rev-1", 10, 1, refs.head_sha)
    running = jobs.claim(max_per_project=2)
    jobs.enqueue("rev-2", 10, 1, "3" * 40)

    jobs.fail(running, 5)
    assert jobs.claim(max_per_project=2) == Job("rev-2", 10, 1, "3" * 40, 1)

    jobs.enqueue("rev-3", 10, 1, "5" * 40)
    jobs.queue_failure_comment(Job("rev-2", 10, 1, "3" * 40, 6), "Stale failure")
    assert jobs.claim(max_per_project=2) == Job("rev-3", 10, 1, "5" * 40, 1)


def test_restart_supersedes_older_queued_revisions(tmp_path, refs):
    path = tmp_path / "restart.sqlite3"
    repo = SqliteReviewRepository(path)
    repo.enqueue("rev-1", 10, 1, refs.head_sha)
    repo.claim(max_per_project=2)
    repo.enqueue("rev-2", 10, 1, "3" * 40)

    reopened = SqliteReviewRepository(path)

    assert reopened.claim(max_per_project=2) == Job("rev-2", 10, 1, "3" * 40, 1)
    assert reopened.claim(max_per_project=2) is None


def test_compatibility_poll_coalesces_and_shares_the_mr_lock(jobs, refs):
    owner = (10, 1)
    jobs.enqueue("regular", *owner, refs.head_sha)
    regular = jobs.claim(max_per_project=2)
    start = Barrier(2)

    def queue_poll():
        start.wait(timeout=5)
        return jobs.queue_compatibility_scan(owner)

    with ThreadPoolExecutor(max_workers=2) as pool:
        scans = [pool.submit(queue_poll) for _ in range(2)]
        assert sorted(scan.result(timeout=10) for scan in scans) == [False, True]

    assert jobs.claim(max_per_project=2) is None
    jobs.finish(regular)
    compatibility = jobs.claim(max_per_project=2)
    assert compatibility.compatibility
    assert (compatibility.project_id, compatibility.iid) == owner
    assert not jobs.queue_compatibility_scan(owner)

    jobs.enqueue("next-regular", *owner, refs.head_sha)
    assert jobs.claim(max_per_project=2) is None
    jobs.finish(compatibility)
    assert jobs.queue_compatibility_scan(owner)
    assert jobs.claim(max_per_project=2).key == "next-regular"


def test_claim_only_retries_after_the_delay(jobs, refs, monkeypatch):
    now = 100
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.sqlite.time", SimpleNamespace(time=lambda: now)
    )
    jobs.enqueue("delivery", 10, 1, refs.head_sha)
    first = jobs.claim(max_per_project=1)
    jobs.fail(first, 5)

    now = 104
    assert jobs.claim(max_per_project=1) is None

    now = 105
    assert jobs.claim(max_per_project=1) == Job("delivery", 10, 1, refs.head_sha, 2)


def test_failure_notification_survives_restart_and_can_be_retried(tmp_path, refs):
    old_path = tmp_path / "old-schema.sqlite3"
    with closing(sqlite3.connect(old_path)) as db, db:
        db.execute("""
            CREATE TABLE jobs (
                key TEXT NOT NULL, project_id INTEGER NOT NULL, iid INTEGER NOT NULL,
                head TEXT NOT NULL, attempts INTEGER NOT NULL, available_at REAL NOT NULL,
                state TEXT NOT NULL, PRIMARY KEY (project_id, key)
            )
        """)
        db.execute(
            "INSERT INTO jobs VALUES ('last-attempt', 10, 1, ?, 5, 0, 'running')",
            (refs.head_sha,),
        )

    upgraded = SqliteReviewRepository(old_path)
    review = upgraded.claim(max_per_project=1)
    assert review == Job("last-attempt", 10, 1, refs.head_sha, 6)
    upgraded.queue_failure_comment(review, "Git fetch failed.")
    assert upgraded.claim(max_per_project=1) == Job(
        "last-attempt", 10, 1, refs.head_sha, 1, "Git fetch failed."
    )

    reopened = SqliteReviewRepository(old_path)
    assert reopened.claim(max_per_project=1) == Job(
        "last-attempt", 10, 1, refs.head_sha, 2, "Git fetch failed."
    )


def test_legacy_queue_recovers_running_jobs_and_publication_plans(tmp_path, jobs, refs):
    legacy_path = tmp_path / "legacy.sqlite3"
    position = {
        "position_type": "text",
        **asdict(refs),
        "old_path": "old.conf",
        "new_path": "new.conf",
        "old_line": 5,
    }
    data = {
        "findings": [{"body": "Finding", "position": position}],
        "summary": "Summary",
        "verdict": "findings",
        "approve": False,
    }
    with closing(sqlite3.connect(legacy_path)) as db, db:
        db.executescript("""
            CREATE TABLE jobs (key, iid, head, attempts, available_at, state);
            CREATE TABLE reviews (key, plan, done);
        """)
        db.execute(
            "INSERT INTO jobs VALUES ('legacy-hook', 3, ?, 1, 0, 'running')",
            (refs.head_sha,),
        )
        db.execute("INSERT INTO reviews VALUES ('finished', ?, 1)", (json.dumps(data),))

    jobs.import_project(legacy_path, 42)

    job = jobs.claim(max_per_project=1)
    assert job == Job("legacy-hook", 42, 3, refs.head_sha, 2)
    plan = PublicationPlan(
        [Note("Finding", DiffPosition(refs, "old.conf", "new.conf", "old", 5))],
        "Summary",
        "findings",
        False,
    )
    assert jobs.review("finished") == StoredReview(plan, True)
    jobs.finish(job)

    jobs.import_project(legacy_path, 42)
    assert jobs.claim(max_per_project=1) is None


def test_project_memory_keeps_recent_outcomes_isolated_by_namespace_and_project(
    tmp_path,
):
    path = tmp_path / "memory.sqlite3"
    memory = SqliteProjectMemoryRepository(path)
    for index in range(10):
        memory.record("origin-a", 42, "org/project", f"Review {index}")
    memory.record("origin-b", 42, "org/project", "Another instance")
    memory.record("origin-a", 84, "org/other", "Another project")

    reopened = SqliteProjectMemoryRepository(path)

    assert reopened.recall("origin-a", 42) == [
        f"Review {index}" for index in range(2, 10)
    ]
    assert reopened.recall("origin-b", 42) == ["Another instance"]
    assert reopened.recall("origin-a", 84) == ["Another project"]
    assert reopened.recall("origin-a", 100) == []


def test_project_memory_reads_and_appends_legacy_entity_memory_records(tmp_path):
    path = tmp_path / "legacy-memory.sqlite3"
    legacy_payload = {
        "entity_id": "project_42",
        "entity_type": "project",
        "name": "org/project",
        "description": None,
        "properties": {},
        "aliases": [],
        "facts": [],
        "events": [
            {
                "id": "2222e9dc",
                "content": "MR !1 clean",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
            }
        ],
        "relationships": [],
        "namespace": None,
    }
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            """
            CREATE TABLE project_memory (
                namespace TEXT NOT NULL,
                project_id INTEGER NOT NULL,
                entity TEXT NOT NULL,
                PRIMARY KEY (namespace, project_id)
            )
            """
        )
        db.execute(
            "INSERT INTO project_memory VALUES (?, ?, ?)",
            ("origin-a", 42, json.dumps(legacy_payload)),
        )

    memory = SqliteProjectMemoryRepository(path)

    assert memory.recall("origin-a", 42) == ["MR !1 clean"]
    memory.record("origin-a", 42, "org/project", "MR !2 findings (1)")
    assert SqliteProjectMemoryRepository(path).recall("origin-a", 42) == [
        "MR !1 clean",
        "MR !2 findings (1)",
    ]


def test_review_chunks_persist_positions_digests_and_completion_across_reopen(
    tmp_path, refs
):
    path = tmp_path / "chunks.sqlite3"
    repo = SqliteReviewRepository(path)
    chunk = ChunkPlan(
        findings=[
            Note(
                "Finding body",
                DiffPosition(refs, "a.py", "a.py", "new", 10),
                "````suggestion:-0+0\nfixed()\n````",
            )
        ],
        summary="Part 1 summary",
        verdict="findings",
        limitations=[],
        severity_counts={"high": 1},
        digests=[FindingDigest("a.py", "new", 10, "high", "Bug")],
    )

    repo.save_review_chunk("review-key", 1, chunk)
    reopened = SqliteReviewRepository(path)
    assert reopened.review_chunk("review-key", 1) == StoredChunk(chunk, False)

    reopened.complete_review_chunk("review-key", 1)
    assert SqliteReviewRepository(path).review_chunk("review-key", 1) == StoredChunk(
        chunk, True
    )


def test_saved_review_persists_finding_count_and_fingerprints(tmp_path):
    path = tmp_path / "plans.sqlite3"
    repo = SqliteReviewRepository(path)
    plan = PublicationPlan(
        findings=[Note("File finding", resolvable=True)],
        summary="Summary",
        verdict="findings",
        approve=False,
        finding_count=2,
        fingerprints=(("a.py · new line 1", "bug a"), ("b.py · new line 2", "bug b")),
        resolved_thread_ids=("disc-1",),
        still_open_thread_ids=("disc-2",),
    )

    repo.save_review("multi-key", plan)

    assert SqliteReviewRepository(path).review("multi-key") == StoredReview(plan, False)
