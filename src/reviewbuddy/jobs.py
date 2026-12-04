import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Job:
    key: str
    iid: int
    head: str
    attempts: int


class Jobs:
    """Durable webhook queue and outbound review plans for a single worker."""

    def __init__(self, path: Path):
        self.path = path
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    key TEXT PRIMARY KEY,
                    iid INTEGER NOT NULL,
                    head TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    available_at REAL NOT NULL,
                    state TEXT NOT NULL DEFAULT 'queued'
                );
                CREATE INDEX IF NOT EXISTS ready_jobs ON jobs(state, available_at);
                CREATE TABLE IF NOT EXISTS reviews (
                    key TEXT PRIMARY KEY,
                    plan TEXT NOT NULL,
                    done INTEGER NOT NULL DEFAULT 0
                );
            """)
            db.execute("UPDATE jobs SET state = 'queued' WHERE state = 'running'")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def enqueue(self, key: str, iid: int, head: str) -> bool:
        with self.connect() as db:
            row = db.execute(
                """
                INSERT INTO jobs (key, iid, head, available_at) VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET state = 'queued', attempts = 0,
                    available_at = excluded.available_at WHERE jobs.state = 'failed'
                """,
                (key, iid, head, time.time()),
            )
            return row.rowcount > 0

    def claim(self) -> Job | None:
        with self.connect() as db:
            row = db.execute(
                """
                UPDATE jobs SET state = 'running', attempts = attempts + 1
                WHERE key = (
                    SELECT key FROM jobs WHERE state = 'queued' AND available_at <= ?
                    ORDER BY available_at, rowid LIMIT 1
                )
                RETURNING key, iid, head, attempts
                """,
                (time.time(),),
            ).fetchone()
        return Job(*row) if row else None

    def finish(self, job: Job) -> None:
        with self.connect() as db:
            db.execute("UPDATE jobs SET state = 'done' WHERE key = ?", (job.key,))

    def retry(self, job: Job) -> bool:
        retry = job.attempts < 6
        delay = 5 * 2 ** (job.attempts - 1) if retry else 0
        with self.connect() as db:
            db.execute(
                "UPDATE jobs SET state = ?, available_at = ? WHERE key = ?",
                ("queued" if retry else "failed", time.time() + delay, job.key),
            )
        return retry

    def review(self, key: str) -> tuple[str, int] | None:
        with self.connect() as db:
            return db.execute("SELECT plan, done FROM reviews WHERE key = ?", (key,)).fetchone()

    def save_review(self, key: str, plan: str) -> None:
        with self.connect() as db:
            db.execute("INSERT INTO reviews (key, plan) VALUES (?, ?)", (key, plan))

    def complete_review(self, key: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE reviews SET done = 1 WHERE key = ?", (key,))
