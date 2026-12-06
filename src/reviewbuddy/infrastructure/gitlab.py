"""Read merge requests and publish review results through the GitLab API."""

import re
from collections.abc import Iterator
from datetime import datetime
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, PositiveInt, StringConstraints, field_validator

from ..application.ports import MergeRequestUnavailable, RemoteRequestError
from ..application.publication import (
    REVIEW_STARTED_HEADING,
    REVIEW_SUMMARY_PREFIX,
    Note,
    OpenReviewNote,
)
from ..domain.merge_requests import COMMIT_SHA_PATTERN, DiffRefs, MergeRequest, Project
from .diff_position import encode_position

# Apply the commit ID format to fields read from GitLab.
Commit = Annotated[str, StringConstraints(pattern=COMMIT_SHA_PATTERN)]
# Find the hidden IDs that let a retry recognize comments already posted.
MARKER = re.compile(r"<!-- reviewbuddy:([0-9a-f]{64}:[0-9]+) -->")


class _DiffRefsResponse(BaseModel):
    """Read the commit IDs from the GitLab diff response."""

    base_sha: Commit
    start_sha: Commit
    head_sha: Commit


class _MergeRequestListing(BaseModel):
    """Read the fields needed to select a merge request from a list."""

    iid: PositiveInt
    state: str
    draft: bool = False
    work_in_progress: bool = False


class _MergeRequestResponse(_MergeRequestListing):
    """Read the GitLab fields needed to review a merge request."""

    target_project_id: PositiveInt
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
        """Treat missing or partially populated diff commits as pending."""
        if isinstance(value, dict) and any(
            value.get(key) is None for key in ("base_sha", "start_sha", "head_sha")
        ):
            return None
        return value or None

    def to_domain(self) -> MergeRequest:
        """Convert the GitLab response into the application's merge request."""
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
            approval_pending=self.detailed_merge_status
            in {"checking", "approvals_syncing", "preparing"},
        )


class _NamespaceResponse(BaseModel):
    """Read a GitLab project's namespace ID."""

    id: PositiveInt


class _ProjectListing(BaseModel):
    """Read the project ID from the GitLab project list."""

    id: PositiveInt


class _ProjectResponse(_ProjectListing):
    """Read the project ID, path, and namespace from GitLab."""

    path_with_namespace: str
    namespace: _NamespaceResponse


class GitLabGateway:
    """Use a service account to read merge requests, comment, and approve."""

    def __init__(self, url: str, token: str):
        """Open an HTTP client for the configured GitLab instance."""
        self.client = httpx.Client(
            base_url=f"{url}/api/v4/",
            headers={"PRIVATE-TOKEN": token},
            timeout=30,
            follow_redirects=False,
        )
        self.user_id: int | None = None

    def close(self) -> None:
        """Close the GitLab client's connections."""
        self.client.close()

    @staticmethod
    def _check_status(response: httpx.Response) -> None:
        """Raise an application error for an unsuccessful response."""
        if not response.is_success:
            raise RemoteRequestError(response.status_code)

    def _get(self, path: str) -> Any:
        """Read a JSON resource and report when it is unavailable."""
        response = self.client.get(path)
        if response.status_code in {403, 404}:
            raise MergeRequestUnavailable(response.status_code)
        self._check_status(response)
        return response.json()

    @staticmethod
    def _mr_path(project_id: int, iid: int) -> str:
        """Build the API path for a merge request within its project."""
        return f"projects/{project_id}/merge_requests/{iid}"

    def project(self, project_id: int) -> Project:
        """Read the project and confirm that GitLab returned the requested ID."""
        project = _ProjectResponse.model_validate(self._get(f"projects/{project_id}"))
        if project.id != project_id:
            raise ValueError("GitLab returned an unexpected project")
        return Project(project.id, project.path_with_namespace, project.namespace.id)

    def project_id_by_path(self, path: str) -> int:
        """Resolve a same-instance project path to its numeric ID."""
        project = _ProjectResponse.model_validate(
            self._get(f"projects/{quote(path, safe='')}")
        )
        if project.path_with_namespace.casefold() != path.casefold():
            raise MergeRequestUnavailable(404)
        return project.id

    def upsert_compatibility_note(self, project_id: int, iid: int, body: str) -> None:
        """Update the owner's existing bot-authored report or create it once."""
        if self.user_id is None:
            self.user_id = int(self._get("user")["id"])
        marker = "<!-- reviewbuddy-compatibility -->"
        body = f"{body}\n\n{marker}"
        path = f"{self._mr_path(project_id, iid)}/notes"
        for note in self._pages(path):
            if note["author"]["id"] == self.user_id and note["body"].endswith(
                f"\n\n{marker}"
            ):
                if note["body"] != body:
                    self._check_status(
                        self.client.put(
                            f"{path}/{int(note['id'])}", json={"body": body}
                        )
                    )
                return
        self._check_status(self.client.post(path, json={"body": body}))

    def merge_request(self, project_id: int, iid: int) -> MergeRequest:
        """Read the requested merge request and its current revision."""
        mr = _MergeRequestResponse.model_validate(
            self._get(self._mr_path(project_id, iid))
        )
        if mr.iid != iid or mr.target_project_id != project_id:
            raise ValueError("GitLab returned an unexpected merge request")
        return mr.to_domain()

    def _pages(self, path: str, **filters: str) -> Iterator[dict[str, Any]]:
        """Read a paginated list while keeping all requests on the configured host."""
        page = "1"
        while page:
            response = self.client.get(
                path, params={"per_page": 100, "page": page, **filters}
            )
            self._check_status(response)
            yield from response.json()
            next_page = response.headers.get("X-Next-Page", "")
            if not next_page and "next" in response.links:
                # GitLab.com can omit X-* pagination headers. Keep requests on the configured origin.
                next_page = httpx.URL(response.links["next"]["url"]).params.get(
                    "page", ""
                )
            if next_page and (not next_page.isdecimal() or int(next_page) <= int(page)):
                raise ValueError("Invalid GitLab pagination response")
            page = next_page

    def member_project_ids(self) -> Iterator[int]:
        """List active projects where the service account has membership."""
        for project in self._pages(
            "projects", membership="true", archived="false", simple="true"
        ):
            yield _ProjectListing.model_validate(project).id

    def open_merge_request_iids(self, project_id: int) -> Iterator[int]:
        """List open, non-draft merge requests for the selected project."""
        try:
            for entry in self._pages(
                f"projects/{project_id}/merge_requests", state="opened", scope="all"
            ):
                mr = _MergeRequestListing.model_validate(entry)
                if mr.state == "opened" and not (mr.draft or mr.work_in_progress):
                    yield mr.iid
        except RemoteRequestError as error:
            if error.status_code in {403, 404}:
                raise MergeRequestUnavailable(error.status_code) from error
            raise

    def has_recent_merge_request(self, project_id: int, since: datetime) -> bool:
        """Check whether GitLab has a merge request created at or after the cutoff."""
        response = self.client.get(
            f"projects/{project_id}/merge_requests",
            params={
                "scope": "all",
                "state": "all",
                "created_after": since.isoformat(),
                "per_page": 1,
            },
        )
        self._check_status(response)
        entries = response.json()
        if not isinstance(entries, list):
            raise ValueError("Invalid GitLab merge request listing")
        return bool(entries)

    def published_markers(self, project_id: int, iid: int) -> set[str]:
        """Find the saved markers in comments posted by the service account."""
        if self.user_id is None:
            self.user_id = int(self._get("user")["id"])
        return {
            match.group(1)
            for discussion in self._pages(
                f"{self._mr_path(project_id, iid)}/discussions"
            )
            for note in discussion["notes"]
            if note["author"]["id"] == self.user_id
            for match in MARKER.finditer(note["body"])
        }

    def open_review_notes(self, project_id: int, iid: int) -> list[OpenReviewNote]:
        """Return unresolved ReviewBuddy notes on the merge request."""
        if self.user_id is None:
            self.user_id = int(self._get("user")["id"])
        notes: list[OpenReviewNote] = []
        for discussion in self._pages(f"{self._mr_path(project_id, iid)}/discussions"):
            raw_id = discussion.get("id")
            discussion_id = str(raw_id) if raw_id is not None else None
            discussion_notes = discussion["notes"]
            has_replies = any(
                entry["author"]["id"] != self.user_id for entry in discussion_notes
            )
            for note in discussion_notes:
                if note["author"]["id"] != self.user_id:
                    continue
                if note.get("resolved"):
                    continue
                if MARKER.search(note["body"]):
                    notes.append(
                        OpenReviewNote(
                            body=note["body"],
                            discussion_id=discussion_id,
                            resolvable=bool(note.get("resolvable", False)),
                            has_replies=has_replies,
                        )
                    )
        return notes

    def resolve_discussion(self, project_id: int, iid: int, discussion_id: str) -> bool:
        """Resolve an open merge request discussion thread."""
        response = self.client.put(
            f"{self._mr_path(project_id, iid)}/discussions/{quote(discussion_id, safe='')}",
            json={"resolved": True},
        )
        if response.status_code in {400, 403, 404, 405, 409, 422}:
            return False
        self._check_status(response)
        return True

    def publish(self, project_id: int, iid: int, note: Note, marker: str) -> None:
        """Post a marked comment and try to attach it to the changed line.

        If GitLab rejects the inline position, post a resolvable discussion on
        the merge request itself so the finding can still be resolved once fixed.
        """
        path = self._mr_path(project_id, iid)
        marker_suffix = f"\n\n<!-- reviewbuddy:{marker} -->"
        body = note.body + marker_suffix
        if note.position:
            inline_body = body
            # Keep review markers in replacement code from being counted on retry.
            if note.inline_suggestion and not MARKER.search(note.inline_suggestion):
                inline_body = f"{note.body}\n\n{note.inline_suggestion}{marker_suffix}"
            response = self.client.post(
                f"{path}/discussions",
                json={"body": inline_body, "position": encode_position(note.position)},
            )
            if response.status_code not in {400, 422}:
                self._check_status(response)
                return
            # A large or renamed diff can have no matching GitLab line even when it exists locally.
            body += "\n\nGitLab could not attach this finding to the diff."
            self._check_status(
                self.client.post(f"{path}/discussions", json={"body": body})
            )
            return
        endpoint = f"{path}/discussions" if note.resolvable else f"{path}/notes"
        self._check_status(self.client.post(endpoint, json={"body": body}))

    def prune_review_comments(self, project_id: int, iid: int, marker: str) -> None:
        """Delete standalone start notes and summaries older than the newest summary."""
        if self.user_id is None:
            self.user_id = int(self._get("user")["id"])
        path = f"{self._mr_path(project_id, iid)}/notes"
        review_notes: dict[int, bool] = {}
        replacement_visible = False
        for note in self._pages(path, sort="desc", order_by="created_at"):
            if (
                note["author"]["id"] != self.user_id
                or note.get("system")
                or note.get("type") is not None
            ):
                continue
            body = note["body"]
            is_summary = body.startswith(REVIEW_SUMMARY_PREFIX)
            if not is_summary and not body.startswith(f"{REVIEW_STARTED_HEADING}\n"):
                continue
            match = MARKER.fullmatch(body.rpartition("\n")[2])
            if not match or not match[1].endswith(":0"):
                continue
            review_notes[int(note["id"])] = is_summary
            if is_summary and match[1] == marker:
                replacement_visible = True

        # Wait until the replacement is visible and finish paging before deleting.
        if not replacement_visible:
            return
        newest_summary = next(
            note_id for note_id, is_summary in review_notes.items() if is_summary
        )
        note_ids = list(review_notes)
        for note_id in note_ids[note_ids.index(newest_summary) + 1 :]:
            response = self.client.delete(f"{path}/{note_id}")
            if response.status_code != 404:
                self._check_status(response)

    def approve(self, project_id: int, iid: int, head: str) -> bool:
        """Request approval for the reviewed commit and report whether it was accepted."""
        response = self.client.post(
            f"{self._mr_path(project_id, iid)}/approve", json={"sha": head}
        )
        if response.status_code in {400, 401, 403, 404, 405, 409, 422}:
            return False
        self._check_status(response)
        return True
