"""Define the services and code-reading tools the review workflow needs."""

from collections.abc import Iterator
from contextlib import AbstractContextManager
from typing import Protocol

from ..domain.merge_requests import DiffRefs, MergeRequest, Project
from ..domain.reviews import OpenThread, Patch, ReviewPartContext, ReviewResult
from .publication import Note, OpenReviewNote


class RemoteRequestError(RuntimeError):
    """Carry the HTTP status from a failed request to an external service."""

    def __init__(self, status_code: int):
        """Build a message from the response status."""
        super().__init__(f"Remote request failed with status {status_code}")
        self.status_code = status_code


class MergeRequestUnavailable(RemoteRequestError):
    """The project or merge request is unavailable to the service account."""


class ReviewFailure(RuntimeError):
    """Carry a safe explanation of a failed review for a GitLab comment."""

    def __init__(self, message: str, *, retryable: bool = True):
        """Store the safe failure message and whether the job should be retried."""
        super().__init__(message)
        self.retryable = retryable


class MergeRequestGateway(Protocol):
    """Read projects and merge requests, and publish review results."""

    def project(self, project_id: int) -> Project:
        """Read a project's identity and namespace."""
        ...

    def merge_request(self, project_id: int, iid: int) -> MergeRequest:
        """Read a merge request and its current revision."""
        ...

    def published_markers(self, project_id: int, iid: int) -> set[str]:
        """Find the markers for review notes already published."""
        ...

    def open_review_notes(self, project_id: int, iid: int) -> list[OpenReviewNote]:
        """Return unresolved ReviewBuddy notes on the merge request."""
        ...

    def resolve_discussion(self, project_id: int, iid: int, discussion_id: str) -> bool:
        """Resolve an open merge request discussion thread."""
        ...

    def publish(self, project_id: int, iid: int, note: Note, marker: str) -> None:
        """Post a marked review note to a merge request."""
        ...

    def prune_review_comments(self, project_id: int, iid: int, marker: str) -> None:
        """Remove older summaries and start notes once the marked summary is visible."""
        ...

    def approve(self, project_id: int, iid: int, head: str) -> bool:
        """Request approval for a specific commit and report whether it succeeded."""
        ...


class PollingSource(Protocol):
    """Discover merge requests using the service account's GitLab access."""

    def member_project_ids(self) -> Iterator[int]:
        """List the active projects the service account belongs to."""
        ...

    def open_merge_request_iids(self, project_id: int) -> Iterator[int]:
        """List open merge requests that are ready for review in a project."""
        ...

    def merge_request(self, project_id: int, iid: int) -> MergeRequest:
        """Get the current merge request and the commits that define its diff."""
        ...


class SourceRevision(Protocol):
    """Provide read access to a merge request's exact code revision."""

    @property
    def refs(self) -> DiffRefs:
        """Return the commits that define the diff."""
        ...

    def patch(
        self,
        *,
        max_files: int | None = None,
        max_patch_bytes: int | None = None,
        max_file_bytes: int | None = None,
        max_total_bytes: int | None = None,
    ) -> Patch:
        """Read the changes and report any gaps in the patch."""
        ...

    def read_file(
        self, path: str, revision: str, start_line: int, line_count: int
    ) -> str:
        """Read a range of lines from a file at the chosen revision."""
        ...

    def read_patch(self, path: str, start_hunk: int = 1, hunk_count: int = 5) -> str:
        """Read numbered diff hunks for a changed file in this revision."""
        ...

    def list_files(self, prefix: str = "", offset: int = 0) -> str:
        """List a page of tracked paths under a directory."""
        ...


class CodeCheckout(Protocol):
    """Provide a temporary checkout for a merge request review."""

    def checkout(
        self, project: Project, iid: int, refs: DiffRefs
    ) -> AbstractContextManager[SourceRevision]:
        """Open the requested revision and release the checkout after use."""
        ...


class ReviewEngine(Protocol):
    """Analyze the diff and propose findings for the workflow to verify."""

    def estimate_duration(
        self,
        *,
        files_changed: int,
        lines_added: int,
        lines_removed: int,
        patch_bytes: int,
        parts: int,
    ) -> str | None:
        """Estimate how long the review will take, or return None if unavailable."""
        ...

    def review(
        self,
        project: Project,
        mr: MergeRequest,
        source: SourceRevision,
        patch: Patch,
        history: list[str],
        *,
        part_context: ReviewPartContext | None = None,
        open_threads: list[OpenThread] | None = None,
    ) -> ReviewResult:
        """Review the patch using the source files and previous project outcomes."""
        ...
