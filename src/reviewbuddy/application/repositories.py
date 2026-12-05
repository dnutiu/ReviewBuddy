"""Define how the application stores jobs, review plans, and project history."""

from dataclasses import dataclass
from typing import Protocol

from .publication import ChunkPlan, PublicationPlan


@dataclass(frozen=True)
class Job:
    """Identify a queued review or failure comment and track its attempts."""

    key: str
    project_id: int
    iid: int
    head: str
    attempts: int
    failure_reason: str | None = None

    @property
    def compatibility(self) -> bool:
        return self.key.startswith("compatibility:")


MergeRequestId = tuple[int, int]


@dataclass(frozen=True)
class CompatibilityReport:
    """Keep the rendered note so a retry can resume publication."""

    revision: str
    body: str
    published: bool


class CompatibilityRepository(Protocol):
    """Track declarations, their companions, and the latest report."""

    def compatibility_owners(self, member: MergeRequestId) -> set[MergeRequestId]: ...

    def active_compatibility_owners(self) -> list[MergeRequestId]: ...

    def track_compatibility(
        self, owner: MergeRequestId, members: set[MergeRequestId], *, active: bool
    ) -> None: ...

    def compatibility_report(
        self, owner: MergeRequestId
    ) -> CompatibilityReport | None: ...

    def save_compatibility_report(
        self, owner: MergeRequestId, report: CompatibilityReport
    ) -> None: ...

    def queue_compatibility_scan(self, owner: MergeRequestId) -> bool: ...


@dataclass(frozen=True)
class StoredReview:
    """Pair a saved publication plan with its completion state."""

    plan: PublicationPlan
    completed: bool


@dataclass(frozen=True)
class StoredChunk:
    """Pair a saved review part plan with its publication completion state."""

    plan: ChunkPlan
    completed: bool


class ReviewJobRepository(Protocol):
    """Store webhook jobs and track their progress through the worker queue."""

    def enqueue(
        self,
        key: str,
        project_id: int,
        iid: int,
        head: str,
        *,
        retry_failed: bool = True,
    ) -> bool:
        """Queue a delivery and optionally allow an earlier failure to be retried."""
        ...

    def claim(self, *, max_per_project: int) -> Job | None:
        """Claim a ready job within the project and merge request limits."""
        ...

    def finish(self, job: Job) -> None:
        """Mark a job as completed."""
        ...

    def fail(self, job: Job, retry_delay_seconds: int | None) -> None:
        """Schedule a retry when given a delay, or mark the job as failed."""
        ...

    def queue_failure_comment(self, job: Job, reason: str) -> None:
        """Queue a failure comment with its own attempts."""
        ...


class ReviewPlanRepository(Protocol):
    """Store review plans so publication can resume after an interruption."""

    def review(self, key: str) -> StoredReview | None:
        """Look up a saved plan and its completion state."""
        ...

    def save_review(self, key: str, plan: PublicationPlan) -> None:
        """Store a plan before it is published."""
        ...

    def complete_review(self, key: str) -> None:
        """Mark a saved plan as fully published."""
        ...

    def review_chunk(self, key: str, chunk_index: int) -> StoredChunk | None:
        """Look up a saved review part and its publication state."""
        ...

    def save_review_chunk(self, key: str, chunk_index: int, plan: ChunkPlan) -> None:
        """Store one review part's findings before publishing them."""
        ...

    def complete_review_chunk(self, key: str, chunk_index: int) -> None:
        """Mark one review part as fully published."""
        ...


class ProjectMemoryRepository(Protocol):
    """Keep a history of review outcomes for each project."""

    def recall(self, namespace: str, project_id: int) -> list[str]:
        """Load recent outcomes for the requested project."""
        ...

    def record(self, namespace: str, project_id: int, name: str, outcome: str) -> None:
        """Add a review outcome to the project's history."""
        ...
