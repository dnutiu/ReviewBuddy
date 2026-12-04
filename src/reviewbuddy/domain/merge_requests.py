"""Describe GitLab projects and the merge request revisions they contain."""

from dataclasses import dataclass

# Validate the 40-digit SHA-1 or 64-digit SHA-256 commit IDs used by Git.
COMMIT_SHA_PATTERN = r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$"


@dataclass(frozen=True)
class DiffRefs:
    """Keep the base, start, and head commits that identify a diff."""

    base_sha: str
    start_sha: str
    head_sha: str


@dataclass(frozen=True)
class Project:
    """Identify a project and the GitLab namespace that contains it."""

    id: int
    path_with_namespace: str
    namespace_id: int


@dataclass(frozen=True)
class MergeRequest:
    """Describe the current state and source revision of a merge request."""

    iid: int
    target_project_id: int
    state: str
    title: str
    source_branch: str
    target_branch: str
    draft: bool = False
    description: str | None = None
    sha: str | None = None
    diff_refs: DiffRefs | None = None
    approval_pending: bool = False

    @property
    def reviewable(self) -> bool:
        """Check whether the merge request is open and ready for review."""
        return self.state == "opened" and not self.draft

    def matches_revision(self, refs: DiffRefs, target_branch: str) -> bool:
        """Check whether the merge request still matches the reviewed diff."""
        return (
            self.reviewable
            and self.sha == refs.head_sha
            and self.diff_refs == refs
            and self.target_branch == target_branch
        )
