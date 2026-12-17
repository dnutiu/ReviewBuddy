"""Store review jobs, publication plans, and project history in SQLite."""

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..application.publication import ChunkPlan, Note, PublicationPlan
from ..application.repositories import (
    CompatibilityReport,
    CompatibilityRepository,
    Job,
    MergeRequestId,
    ProjectMemoryRepository,
    ReviewJobRepository,
    ReviewPlanRepository,
    StoredChunk,
    StoredReview,
)
from ..domain.reviews import FindingDigest
from .diff_position import decode_position, encode_position


class SqliteReviewRepository(
    ReviewJobRepository, ReviewPlanRepository, CompatibilityRepository
):
    """Keep the review queue and publication plans across restarts."""

    def __init__(self, path: Path):
        """Prepare the database and requeue work interrupted during a restart."""
        self.path = path
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    key TEXT NOT NULL,
                    project_id INTEGER NOT NULL,
                    iid INTEGER NOT NULL,
                    head TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at REAL NOT NULL,
                    state TEXT NOT NULL DEFAULT 'queued',
                    failure_reason TEXT,
                    PRIMARY KEY (project_id, key)
                );
                CREATE INDEX IF NOT EXISTS ready_jobs ON jobs(state, available_at);
                CREATE INDEX IF NOT EXISTS running_merge_requests
                    ON jobs(project_id, iid) WHERE state = 'running';
                CREATE TABLE IF NOT EXISTS reviews (
                    key TEXT PRIMARY KEY,
                    plan TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS review_chunks (
                    review_key TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    plan TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (review_key, chunk_index)
                );
                CREATE TABLE IF NOT EXISTS compatibility_groups (
                    project_id INTEGER NOT NULL,
                    iid INTEGER NOT NULL,
                    active INTEGER NOT NULL,
                    revision TEXT,
                    body TEXT,
                    published INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (project_id, iid)
                );
                CREATE TABLE IF NOT EXISTS compatibility_members (
                    owner_project INTEGER NOT NULL,
                    owner_iid INTEGER NOT NULL,
                    member_project INTEGER NOT NULL,
                    member_iid INTEGER NOT NULL,
                    PRIMARY KEY (owner_project, owner_iid, member_project, member_iid)
                );
                CREATE INDEX IF NOT EXISTS compatibility_member_lookup
                    ON compatibility_members(member_project, member_iid);
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
            if "failure_reason" not in columns:
                db.execute("ALTER TABLE jobs ADD COLUMN failure_reason TEXT")
            db.execute("UPDATE jobs SET state = 'queued' WHERE state = 'running'")
            db.execute("""
                UPDATE jobs SET state = 'done'
                WHERE state = 'queued'
                  AND key NOT LIKE 'compatibility:%'
                  AND EXISTS (
                    SELECT 1 FROM jobs AS newer
                    WHERE newer.project_id = jobs.project_id
                      AND newer.iid = jobs.iid
                      AND newer.key NOT LIKE 'compatibility:%'
                      AND newer.rowid > jobs.rowid
                  )
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a short-lived connection and close it after the transaction."""
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def import_project(self, path: Path, project_id: int) -> None:
        """Recover jobs and publication plans from the former per-project database."""
        if not path.is_file():
            return
        with self._connect() as db:
            db.execute("ATTACH DATABASE ? AS legacy", (str(path),))
            db.execute(
                """
                INSERT OR IGNORE INTO jobs (key, project_id, iid, head, attempts, available_at, state)
                SELECT key, ?, iid, head, attempts, available_at,
                    CASE WHEN state = 'running' THEN 'queued' ELSE state END
                FROM legacy.jobs
                """,
                (project_id,),
            )
            db.execute("""
                INSERT OR IGNORE INTO reviews (key, plan, done)
                SELECT key, plan, done FROM legacy.reviews
                """)

    def _has_newer_review_job(self, db: sqlite3.Connection, job: Job) -> bool:
        """Check whether a newer regular review job exists for the same MR."""
        if job.compatibility:
            return False
        row = db.execute(
            """
            SELECT 1 FROM jobs AS current
            JOIN jobs AS newer
              ON newer.project_id = current.project_id
             AND newer.iid = current.iid
            WHERE current.project_id = ?
              AND current.key = ?
              AND newer.key NOT LIKE 'compatibility:%'
              AND newer.rowid > current.rowid
            LIMIT 1
            """,
            (job.project_id, job.key),
        ).fetchone()
        return row is not None

    def enqueue(
        self,
        key: str,
        project_id: int,
        iid: int,
        head: str,
        *,
        retry_failed: bool = True,
    ) -> bool:
        """Queue a new delivery, retry when requested, and supersede older queued jobs."""
        with self._connect() as db:
            row = db.execute(
                """
                INSERT INTO jobs (key, project_id, iid, head, available_at) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id, key) DO UPDATE SET state = 'queued', attempts = 0,
                    failure_reason = NULL, available_at = excluded.available_at
                    WHERE jobs.state = 'failed' AND ?
                """,
                (key, project_id, iid, head, time.time(), retry_failed),
            )
            queued = row.rowcount > 0
            if queued and not key.startswith("compatibility:"):
                current = db.execute(
                    "SELECT rowid FROM jobs WHERE project_id = ? AND key = ?",
                    (project_id, key),
                ).fetchone()
                if current is not None:
                    db.execute(
                        """
                        UPDATE jobs SET state = 'done'
                        WHERE project_id = ?
                          AND iid = ?
                          AND state = 'queued'
                          AND key != ?
                          AND key NOT LIKE 'compatibility:%'
                          AND rowid < ?
                        """,
                        (project_id, iid, key, current[0]),
                    )
            return queued

    def claim(self, *, max_per_project: int) -> Job | None:
        """Mark the next eligible job as running and count the attempt.

        Skip projects at their running job limit and merge requests that
        already have a running job.
        """
        with self._connect() as db:
            row = db.execute(
                """
                UPDATE jobs SET state = 'running', attempts = attempts + 1
                WHERE rowid = (
                    SELECT queued.rowid FROM jobs AS queued
                    WHERE queued.state = 'queued' AND queued.available_at <= ?
                      AND (
                        SELECT count(*) FROM jobs AS running
                        WHERE running.state = 'running' AND running.project_id = queued.project_id
                      ) < ?
                      AND NOT EXISTS (
                        SELECT 1 FROM jobs AS running
                        WHERE running.state = 'running' AND running.project_id = queued.project_id
                          AND running.iid = queued.iid
                      )
                    ORDER BY queued.available_at, queued.rowid LIMIT 1
                )
                RETURNING key, project_id, iid, head, attempts, failure_reason
                """,
                (time.time(), max_per_project),
            ).fetchone()
        return Job(*row) if row else None

    def queue_compatibility_scan(self, owner: MergeRequestId) -> bool:
        """Coalesce polling refreshes while an owner already has one queued."""
        with self._connect() as db:
            row = db.execute(
                """
                INSERT INTO jobs (key, project_id, iid, head, available_at)
                VALUES (?, ?, ?, '', ?)
                ON CONFLICT(project_id, key) DO UPDATE SET state = 'queued',
                    attempts = 0, failure_reason = NULL,
                    available_at = excluded.available_at
                    WHERE jobs.state IN ('done', 'failed')
                """,
                (f"compatibility:poll:{owner[1]}", *owner, time.time()),
            )
            return row.rowcount > 0

    def compatibility_owners(self, member: MergeRequestId) -> set[MergeRequestId]:
        """Find groups to refresh after an MR event, including its own group."""
        with self._connect() as db:
            rows = db.execute(
                """
                SELECT owner_project, owner_iid FROM compatibility_members
                    WHERE member_project = ? AND member_iid = ?
                UNION SELECT project_id, iid FROM compatibility_groups
                    WHERE project_id = ? AND iid = ? AND active = 1
                """,
                (*member, *member),
            )
            return set(rows)

    def active_compatibility_owners(self) -> list[MergeRequestId]:
        with self._connect() as db:
            return db.execute(
                "SELECT project_id, iid FROM compatibility_groups WHERE active = 1"
            ).fetchall()

    def track_compatibility(
        self, owner: MergeRequestId, members: set[MergeRequestId], *, active: bool
    ) -> None:
        """Replace group membership and its reverse lookup atomically."""
        with self._connect() as db:
            db.execute(
                """
                INSERT INTO compatibility_groups (project_id, iid, active) VALUES (?, ?, ?)
                ON CONFLICT(project_id, iid) DO UPDATE SET active = excluded.active
                """,
                (*owner, active),
            )
            db.execute(
                "DELETE FROM compatibility_members WHERE owner_project = ? AND owner_iid = ?",
                owner,
            )
            db.executemany(
                "INSERT INTO compatibility_members VALUES (?, ?, ?, ?)",
                ((*owner, *member) for member in members),
            )

    def compatibility_report(self, owner: MergeRequestId) -> CompatibilityReport | None:
        with self._connect() as db:
            row = db.execute(
                """
                SELECT revision, body, published FROM compatibility_groups
                    WHERE project_id = ? AND iid = ? AND revision IS NOT NULL
                """,
                owner,
            ).fetchone()
        return CompatibilityReport(row[0], row[1], bool(row[2])) if row else None

    def save_compatibility_report(
        self, owner: MergeRequestId, report: CompatibilityReport
    ) -> None:
        with self._connect() as db:
            db.execute(
                """
                UPDATE compatibility_groups SET revision = ?, body = ?, published = ?
                    WHERE project_id = ? AND iid = ?
                """,
                (report.revision, report.body, report.published, *owner),
            )

    def finish(self, job: Job) -> None:
        """Mark a successfully processed job as done."""
        with self._connect() as db:
            db.execute(
                "UPDATE jobs SET state = 'done' WHERE project_id = ? AND key = ?",
                (job.project_id, job.key),
            )

    def fail(self, job: Job, retry_delay_seconds: int | None) -> None:
        """Mark a job as failed, supersede it if a newer revision exists, or schedule a retry."""
        with self._connect() as db:
            if retry_delay_seconds is not None and self._has_newer_review_job(db, job):
                db.execute(
                    "UPDATE jobs SET state = 'done' WHERE project_id = ? AND key = ?",
                    (job.project_id, job.key),
                )
                return
            state = "failed" if retry_delay_seconds is None else "queued"
            db.execute(
                "UPDATE jobs SET state = ?, available_at = ? WHERE project_id = ? AND key = ?",
                (
                    state,
                    time.time() + (retry_delay_seconds or 0),
                    job.project_id,
                    job.key,
                ),
            )

    def queue_failure_comment(self, job: Job, reason: str) -> None:
        """Reuse the job entry to post a failure comment unless superseded."""
        with self._connect() as db:
            if self._has_newer_review_job(db, job):
                db.execute(
                    "UPDATE jobs SET state = 'done' WHERE project_id = ? AND key = ?",
                    (job.project_id, job.key),
                )
                return
            db.execute(
                """
                UPDATE jobs SET state = 'queued', attempts = 0, available_at = ?, failure_reason = ?
                WHERE project_id = ? AND key = ?
                """,
                (time.time(), reason, job.project_id, job.key),
            )

    def review(self, key: str) -> StoredReview | None:
        """Load a saved publication plan and rebuild its comment locations."""
        with self._connect() as db:
            row = db.execute(
                "SELECT plan, done FROM reviews WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        notes = [
            Note(
                item["body"],
                decode_position(item["position"]) if item["position"] else None,
                item.get("inline_suggestion"),
                resolvable=bool(item.get("resolvable", False)),
            )
            for item in data["findings"]
        ]
        raw_fingerprints = data.get("fingerprints")
        fingerprints = (
            tuple((pair[0], pair[1]) for pair in raw_fingerprints)
            if raw_fingerprints is not None
            else None
        )
        plan = PublicationPlan(
            notes,
            data["summary"],
            data["verdict"],
            data["approve"],
            finding_count=data.get("finding_count"),
            fingerprints=fingerprints,
            resolved_thread_ids=tuple(data.get("resolved_thread_ids", ())),
            still_open_thread_ids=tuple(data.get("still_open_thread_ids", ())),
        )
        return StoredReview(plan, bool(row[1]))

    def save_review(self, key: str, plan: PublicationPlan) -> None:
        """Save the notes and approval decision before publishing them."""
        data: dict[str, object] = {
            "findings": [
                {
                    "body": note.body,
                    "position": encode_position(note.position)
                    if note.position
                    else None,
                    "inline_suggestion": note.inline_suggestion,
                    **({"resolvable": True} if note.resolvable else {}),
                }
                for note in plan.findings
            ],
            "summary": plan.summary,
            "verdict": plan.verdict,
            "approve": plan.approve,
        }
        if plan.finding_count is not None:
            data["finding_count"] = plan.finding_count
        if plan.fingerprints is not None:
            data["fingerprints"] = [list(fp) for fp in plan.fingerprints]
        if plan.resolved_thread_ids:
            data["resolved_thread_ids"] = list(plan.resolved_thread_ids)
        if plan.still_open_thread_ids:
            data["still_open_thread_ids"] = list(plan.still_open_thread_ids)
        with self._connect() as db:
            db.execute(
                "INSERT INTO reviews (key, plan) VALUES (?, ?)", (key, json.dumps(data))
            )

    def complete_review(self, key: str) -> None:
        """Record that the plan has been fully published."""
        with self._connect() as db:
            db.execute("UPDATE reviews SET done = 1 WHERE key = ?", (key,))

    def review_chunk(self, key: str, chunk_index: int) -> StoredChunk | None:
        """Load a saved review part and rebuild its comment locations."""
        with self._connect() as db:
            row = db.execute(
                "SELECT plan, done FROM review_chunks WHERE review_key = ? AND chunk_index = ?",
                (key, chunk_index),
            ).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        notes = [
            Note(
                item["body"],
                decode_position(item["position"]) if item["position"] else None,
                item.get("inline_suggestion"),
                resolvable=bool(item.get("resolvable", False)),
            )
            for item in data["findings"]
        ]
        digests = [FindingDigest(**item) for item in data.get("digests", [])]
        plan = ChunkPlan(
            findings=notes,
            summary=data["summary"],
            verdict=data["verdict"],
            limitations=data.get("limitations", []),
            severity_counts=data.get("severity_counts", {}),
            digests=digests,
            resolved_thread_ids=tuple(data.get("resolved_thread_ids", ())),
            still_open_thread_ids=tuple(data.get("still_open_thread_ids", ())),
        )
        return StoredChunk(plan, bool(row[1]))

    def save_review_chunk(self, key: str, chunk_index: int, plan: ChunkPlan) -> None:
        """Save one review part's verified notes before publishing them."""
        data: dict[str, object] = {
            "findings": [
                {
                    "body": note.body,
                    "position": encode_position(note.position)
                    if note.position
                    else None,
                    "inline_suggestion": note.inline_suggestion,
                    **({"resolvable": True} if note.resolvable else {}),
                }
                for note in plan.findings
            ],
            "summary": plan.summary,
            "verdict": plan.verdict,
            "limitations": plan.limitations,
            "severity_counts": plan.severity_counts,
            "digests": [
                {
                    "path": digest.path,
                    "side": digest.side,
                    "line": digest.line,
                    "severity": digest.severity,
                    "title": digest.title,
                }
                for digest in plan.digests
            ],
        }
        if plan.resolved_thread_ids:
            data["resolved_thread_ids"] = list(plan.resolved_thread_ids)
        if plan.still_open_thread_ids:
            data["still_open_thread_ids"] = list(plan.still_open_thread_ids)
        with self._connect() as db:
            db.execute(
                "INSERT INTO review_chunks (review_key, chunk_index, plan) VALUES (?, ?, ?)",
                (key, chunk_index, json.dumps(data)),
            )

    def complete_review_chunk(self, key: str, chunk_index: int) -> None:
        """Record that one review part's findings have been published."""
        with self._connect() as db:
            db.execute(
                "UPDATE review_chunks SET done = 1 WHERE review_key = ? AND chunk_index = ?",
                (key, chunk_index),
            )


@dataclass
class _ProjectMemoryRecord:
    """Persist project review outcomes in the existing project_memory JSON shape."""

    entity_id: str
    entity_type: str = "project"
    name: str | None = None
    events: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> _ProjectMemoryRecord:
        raw_events = data.get("events")
        events = (
            [
                {str(k): str(v) for k, v in event.items()}
                for event in raw_events
                if isinstance(event, dict)
            ]
            if isinstance(raw_events, list)
            else []
        )
        name = data.get("name")
        return cls(
            entity_id=str(data.get("entity_id", "")),
            entity_type=str(data.get("entity_type", "project")),
            name=name if isinstance(name, str) else None,
            events=events,
        )

    def add_event(self, content: str) -> None:
        timestamp = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        self.events.append(
            {
                "id": uuid4().hex[:8],
                "content": content,
                "created_at": timestamp,
                "updated_at": timestamp,
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "entity_id": self.entity_id,
            "entity_type": self.entity_type,
            "name": self.name,
            "events": self.events,
        }


class SqliteProjectMemoryRepository(ProjectMemoryRepository):
    """Store recent review outcomes in a per-project JSON memory record."""

    def __init__(self, path: Path):
        """Create the project history table if it is missing."""
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS project_memory (
                    namespace TEXT NOT NULL,
                    project_id INTEGER NOT NULL,
                    entity TEXT NOT NULL,
                    PRIMARY KEY (namespace, project_id)
                )
            """)

    def _entity(
        self, db: sqlite3.Connection, namespace: str, project_id: int
    ) -> _ProjectMemoryRecord:
        """Load the project memory record or start an empty one."""
        row = db.execute(
            "SELECT entity FROM project_memory WHERE namespace = ? AND project_id = ?",
            (namespace, project_id),
        ).fetchone()
        if row:
            return _ProjectMemoryRecord.from_dict(json.loads(row[0]))
        return _ProjectMemoryRecord(
            entity_id=f"project_{project_id}", entity_type="project"
        )

    def recall(self, namespace: str, project_id: int) -> list[str]:
        """Return up to eight recent outcomes for the project."""
        with closing(sqlite3.connect(self.path)) as db:
            entity = self._entity(db, namespace, project_id)
        return [event["content"] for event in entity.events[-8:] if "content" in event]

    def record(self, namespace: str, project_id: int, name: str, outcome: str) -> None:
        """Save one outcome and keep the latest thirty events in the project's history."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            entity = self._entity(db, namespace, project_id)
            entity.name = name
            entity.add_event(outcome)
            entity.events = entity.events[-30:]
            db.execute(
                """
                INSERT INTO project_memory VALUES (?, ?, ?)
                ON CONFLICT(namespace, project_id) DO UPDATE SET entity = excluded.entity
                """,
                (namespace, project_id, json.dumps(entity.to_dict())),
            )
