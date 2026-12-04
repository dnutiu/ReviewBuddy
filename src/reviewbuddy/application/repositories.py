from dataclasses import dataclass
from typing import Protocol

from .publication import PublicationPlan


@dataclass(frozen=True)
class Job:
    key: str
    project_id: int
    iid: int
    head: str
    attempts: int
    failure_reason: str | None = None


@dataclass(frozen=True)
class StoredReview:
    plan: PublicationPlan
    completed: bool


class ReviewJobRepository(Protocol):
    def enqueue(self, key: str, project_id: int, iid: int, head: str) -> bool: ...

    def claim(self, *, max_per_project: int) -> Job | None: ...

    def finish(self, job: Job) -> None: ...

    def fail(self, job: Job, retry_delay_seconds: int | None) -> None: ...

    def queue_failure_comment(self, job: Job, reason: str) -> None: ...


class ReviewPlanRepository(Protocol):
    def review(self, key: str) -> StoredReview | None: ...

    def save_review(self, key: str, plan: PublicationPlan) -> None: ...

    def complete_review(self, key: str) -> None: ...


class ProjectMemoryRepository(Protocol):
    def recall(self, namespace: str, project_id: int) -> list[str]: ...

    def record(self, namespace: str, project_id: int, name: str, outcome: str) -> None: ...
