from contextlib import AbstractContextManager
from typing import Protocol

from ..domain.merge_requests import DiffRefs, MergeRequest, Project
from ..domain.reviews import Patch, ReviewResult
from .publication import Note


class RemoteRequestError(RuntimeError):
    def __init__(self, status_code: int):
        super().__init__(f"Remote request failed with status {status_code}")
        self.status_code = status_code


class MergeRequestUnavailable(RemoteRequestError):
    """The project or merge request is unavailable to the service account."""


class ReviewFailure(RuntimeError):
    """A failure described by service-owned text suitable for a GitLab comment."""


class MergeRequestGateway(Protocol):
    def project(self, project_id: int) -> Project: ...

    def merge_request(self, project_id: int, iid: int) -> MergeRequest: ...

    def published_markers(self, project_id: int, iid: int) -> set[str]: ...

    def publish(self, project_id: int, iid: int, note: Note, marker: str) -> None: ...

    def approve(self, project_id: int, iid: int, head: str) -> bool: ...


class SourceRevision(Protocol):
    @property
    def refs(self) -> DiffRefs: ...

    def patch(self) -> Patch: ...

    def read_file(self, path: str, revision: str, start_line: int, line_count: int) -> str: ...

    def list_files(self, prefix: str = "", offset: int = 0) -> str: ...


class CodeCheckout(Protocol):
    def checkout(
        self, project: Project, iid: int, refs: DiffRefs
    ) -> AbstractContextManager[SourceRevision]: ...


class ReviewEngine(Protocol):
    def review(
        self, project: Project, mr: MergeRequest, source: SourceRevision,
        patch: Patch, history: list[str],
    ) -> ReviewResult: ...
