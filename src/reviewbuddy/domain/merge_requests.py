from dataclasses import dataclass

COMMIT_SHA_PATTERN = r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$"


@dataclass(frozen=True)
class DiffRefs:
    base_sha: str
    start_sha: str
    head_sha: str


@dataclass(frozen=True)
class Project:
    id: int
    path_with_namespace: str
    namespace_id: int


@dataclass(frozen=True)
class MergeRequest:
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
        return self.state == "opened" and not self.draft

    def matches_revision(self, refs: DiffRefs, target_branch: str) -> bool:
        return (
            self.reviewable
            and self.sha == refs.head_sha
            and self.diff_refs == refs
            and self.target_branch == target_branch
        )
