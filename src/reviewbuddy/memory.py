import json
import sqlite3
from contextlib import closing
from pathlib import Path

from agno.learn.schemas import EntityMemory


class ProjectMemory:
    """Persist Agno project entities with a bounded history for each GitLab scope."""

    def __init__(self, path: Path):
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

    def _entity(self, db: sqlite3.Connection, namespace: str, project_id: int) -> EntityMemory:
        row = db.execute(
            "SELECT entity FROM project_memory WHERE namespace = ? AND project_id = ?",
            (namespace, project_id),
        ).fetchone()
        if row:
            return EntityMemory.from_dict(json.loads(row[0]))
        return EntityMemory(entity_id=f"project_{project_id}", entity_type="project")

    def recall(self, namespace: str, project_id: int) -> list[str]:
        with closing(sqlite3.connect(self.path)) as db:
            entity = self._entity(db, namespace, project_id)
        return [event["content"] for event in entity.events[-8:]]

    def record(self, namespace: str, project_id: int, name: str, outcome: str) -> None:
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
