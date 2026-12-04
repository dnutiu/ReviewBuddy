import re
from collections.abc import Iterator
from typing import Annotated, Any

import httpx
from pydantic import BaseModel, PositiveInt, StringConstraints, field_validator

from ..application.ports import MergeRequestUnavailable, RemoteRequestError
from ..application.publication import Note
from ..domain.merge_requests import COMMIT_SHA_PATTERN, DiffRefs, MergeRequest, Project
from .diff_position import encode_position

Commit = Annotated[str, StringConstraints(pattern=COMMIT_SHA_PATTERN)]
MARKER = re.compile(r"<!-- reviewbuddy:([0-9a-f]{64}:[0-9]+) -->")


class _DiffRefsResponse(BaseModel):
    base_sha: Commit
    start_sha: Commit
    head_sha: Commit


class _MergeRequestResponse(BaseModel):
    iid: PositiveInt
    target_project_id: PositiveInt
    state: str
    draft: bool = False
    work_in_progress: bool = False
    title: str
    description: str | None = None
    source_branch: str
    target_branch: str
    sha: Commit | None = None
    diff_refs: _DiffRefsResponse | None = None
    detailed_merge_status: str | None = None

    @field_validator("diff_refs", mode="before")
    @classmethod
    def handle_pending_refs(cls, value: Any) -> Any:
        return value or None

    def to_domain(self) -> MergeRequest:
        refs = DiffRefs(**self.diff_refs.model_dump()) if self.diff_refs else None
        return MergeRequest(
            iid=self.iid,
            target_project_id=self.target_project_id,
            state=self.state,
            title=self.title,
            description=self.description,
            source_branch=self.source_branch,
            target_branch=self.target_branch,
            draft=self.draft or self.work_in_progress,
            sha=self.sha,
            diff_refs=refs,
            approval_pending=self.detailed_merge_status in {"checking", "approvals_syncing", "preparing"},
        )


class _NamespaceResponse(BaseModel):
    id: PositiveInt


class _ProjectResponse(BaseModel):
    id: PositiveInt
    path_with_namespace: str
    namespace: _NamespaceResponse


class GitLabGateway:
    def __init__(self, url: str, token: str):
        self.client = httpx.Client(
            base_url=f"{url}/api/v4/",
            headers={"PRIVATE-TOKEN": token},
            timeout=30,
            follow_redirects=False,
        )
        self.user_id: int | None = None

    def close(self) -> None:
        self.client.close()

    @staticmethod
    def _check_status(response: httpx.Response) -> None:
        if not response.is_success:
            raise RemoteRequestError(response.status_code)

    def _get(self, path: str) -> Any:
        response = self.client.get(path)
        if response.status_code in {403, 404}:
            raise MergeRequestUnavailable(response.status_code)
        self._check_status(response)
        return response.json()

    @staticmethod
    def _mr_path(project_id: int, iid: int) -> str:
        return f"projects/{project_id}/merge_requests/{iid}"

    def project(self, project_id: int) -> Project:
        project = _ProjectResponse.model_validate(self._get(f"projects/{project_id}"))
        if project.id != project_id:
            raise ValueError("GitLab returned an unexpected project")
        return Project(project.id, project.path_with_namespace, project.namespace.id)

    def merge_request(self, project_id: int, iid: int) -> MergeRequest:
        mr = _MergeRequestResponse.model_validate(self._get(self._mr_path(project_id, iid)))
        if mr.iid != iid or mr.target_project_id != project_id:
            raise ValueError("GitLab returned an unexpected merge request")
        return mr.to_domain()

    def _discussions(self, project_id: int, iid: int) -> Iterator[dict[str, Any]]:
        page = "1"
        while page:
            response = self.client.get(
                f"{self._mr_path(project_id, iid)}/discussions",
                params={"per_page": 100, "page": page},
            )
            self._check_status(response)
            discussions = response.json()
            yield from discussions
            next_page = response.headers.get("X-Next-Page", "")
            if not next_page and "next" in response.links:
                # GitLab.com can omit X-* pagination headers. Keep requests on the configured origin.
                next_page = httpx.URL(response.links["next"]["url"]).params.get("page", "")
            if next_page and (not next_page.isdecimal() or int(next_page) <= int(page)):
                raise ValueError("Invalid GitLab pagination response")
            page = next_page

    def published_markers(self, project_id: int, iid: int) -> set[str]:
        if self.user_id is None:
            self.user_id = int(self._get("user")["id"])
        return {
            match.group(1)
            for discussion in self._discussions(project_id, iid)
            for note in discussion["notes"]
            if note["author"]["id"] == self.user_id
            for match in MARKER.finditer(note["body"])
        }

    def publish(self, project_id: int, iid: int, note: Note, marker: str) -> None:
        path = self._mr_path(project_id, iid)
        body = f"{note.body}\n\n<!-- reviewbuddy:{marker} -->"
        if note.position:
            response = self.client.post(
                f"{path}/discussions", json={"body": body, "position": encode_position(note.position)}
            )
            if response.status_code not in {400, 422}:
                self._check_status(response)
                return
            # A large or renamed diff can have no matching GitLab line even when it exists locally.
            body += "\n\nGitLab could not attach this finding to the diff."
        self._check_status(self.client.post(f"{path}/notes", json={"body": body}))

    def approve(self, project_id: int, iid: int, head: str) -> bool:
        response = self.client.post(f"{self._mr_path(project_id, iid)}/approve", json={"sha": head})
        if response.status_code in {400, 401, 403, 404, 405, 409, 422}:
            return False
        self._check_status(response)
        return True
