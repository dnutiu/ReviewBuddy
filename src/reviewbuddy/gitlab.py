import re
from collections.abc import Iterator
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field, PositiveInt, StringConstraints, field_validator

from .config import GitLabConfig

Commit = Annotated[str, StringConstraints(pattern=r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")]
MARKER = re.compile(r"<!-- reviewbuddy:([0-9a-f]{64}:[0-9]+) -->")


class DiffRefs(BaseModel):
    base_sha: Commit
    start_sha: Commit
    head_sha: Commit


class MergeRequest(BaseModel):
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
    diff_refs: DiffRefs | None = None
    detailed_merge_status: str | None = None

    @field_validator("diff_refs", mode="before")
    @classmethod
    def handle_pending_refs(cls, value: Any) -> Any:
        return value or None


class Project(BaseModel):
    id: PositiveInt
    path_with_namespace: str
    namespace: dict[str, Any]

    @property
    def namespace_id(self) -> int:
        return int(self.namespace["id"])


class HookAttributes(BaseModel):
    action: str
    iid: PositiveInt
    target_project_id: PositiveInt
    last_commit: dict[str, Any] = Field(default_factory=dict)
    oldrev: str | None = None


class MergeRequestHook(BaseModel):
    object_kind: str
    object_attributes: HookAttributes
    changes: dict[str, Any] = Field(default_factory=dict)

    def should_review(self) -> bool:
        attrs = self.object_attributes
        if attrs.action in {"open", "reopen"}:
            return True
        if attrs.action != "update":
            return False
        return bool(attrs.oldrev or {"draft", "work_in_progress", "target_branch"} & self.changes.keys())


class GitLab:
    def __init__(self, config: GitLabConfig, token: str):
        self.config = config
        self.client = httpx.Client(
            base_url=f"{config.url}/api/v4/",
            headers={"PRIVATE-TOKEN": token},
            timeout=30,
            follow_redirects=False,
        )
        self.user_id: int | None = None

    def _get(self, path: str) -> Any:
        response = self.client.get(path)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _mr_path(project_id: int, iid: int) -> str:
        return f"projects/{project_id}/merge_requests/{iid}"

    def project(self, project_id: int) -> Project:
        project = Project.model_validate(self._get(f"projects/{project_id}"))
        if project.id != project_id:
            raise ValueError("GitLab returned an unexpected project")
        return project

    def repository_url(self, project: Project) -> str:
        parts = project.path_with_namespace.split("/")
        if len(parts) < 2 or any(not part or part in {".", ".."} for part in parts):
            raise ValueError("Invalid GitLab project path")
        path = "/".join(quote(part, safe="") for part in parts)
        return f"{self.config.url}/{path}.git"

    def merge_request(self, project_id: int, iid: int) -> MergeRequest:
        mr = MergeRequest.model_validate(self._get(self._mr_path(project_id, iid)))
        if mr.iid != iid or mr.target_project_id != project_id:
            raise ValueError("GitLab returned an unexpected merge request")
        return mr

    def _discussions(self, project_id: int, iid: int) -> Iterator[dict[str, Any]]:
        page = "1"
        while page:
            response = self.client.get(
                f"{self._mr_path(project_id, iid)}/discussions",
                params={"per_page": 100, "page": page},
            )
            response.raise_for_status()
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

    def publish(
        self, project_id: int, iid: int, body: str, position: dict[str, str | int] | None = None
    ) -> None:
        path = self._mr_path(project_id, iid)
        if position:
            response = self.client.post(f"{path}/discussions", json={"body": body, "position": position})
            if response.status_code not in {400, 422}:
                response.raise_for_status()
                return
            # A large or renamed diff can have no matching GitLab line even when it exists locally.
            body += "\n\nGitLab could not attach this finding to the diff."
        self.client.post(f"{path}/notes", json={"body": body}).raise_for_status()

    def approve(self, project_id: int, iid: int, head: str) -> bool:
        response = self.client.post(f"{self._mr_path(project_id, iid)}/approve", json={"sha": head})
        if response.status_code in {400, 401, 403, 404, 405, 409, 422}:
            return False
        response.raise_for_status()
        return True
