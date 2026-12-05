"""Resolve related merge requests and publish an advisory compatibility report."""

import hashlib
import json
import re
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from html import escape
from typing import Protocol

from ..domain.compatibility import (
    MAX_COMPANIONS,
    CompatibilityResult,
    Evidence,
    linked_merge_requests,
)
from ..domain.merge_requests import DiffRefs, MergeRequest, Project
from ..domain.reviews import Patch
from .ports import (
    CodeCheckout,
    MergeRequestUnavailable,
    ReviewFailure,
    SourceRevision,
)
from .repositories import CompatibilityReport, CompatibilityRepository, MergeRequestId


class CompatibilityGateway(Protocol):
    """Resolve MR references and maintain the owner note."""

    def project(self, project_id: int) -> Project: ...

    def merge_request(self, project_id: int, iid: int) -> MergeRequest: ...

    def project_id_by_path(self, path: str) -> int: ...

    def upsert_compatibility_note(
        self, project_id: int, iid: int, body: str
    ) -> None: ...


@dataclass(frozen=True)
class Member:
    """Identify a reviewable MR and its pinned revisions."""

    project: Project
    mr: MergeRequest
    refs: DiffRefs

    @property
    def label(self) -> str:
        return f"{self.project.path_with_namespace}!{self.mr.iid}"


@dataclass(frozen=True)
class MemberSource:
    """Expose one member's bounded diff and pinned source tools."""

    member: Member
    source: SourceRevision
    patch: Patch


class CompatibilityEngine(Protocol):
    """Compare code across a group of pinned merge requests."""

    def review_compatibility(
        self, sources: list[MemberSource]
    ) -> CompatibilityResult: ...


@dataclass(frozen=True)
class Group:
    """Capture the resolved declaration, including unavailable evidence."""

    members: list[Member]
    related: set[MergeRequestId]
    limitations: list[str]
    pending: bool = False

    @property
    def revision(self) -> str:
        data = {
            "members": [
                (
                    member.project.id,
                    member.label,
                    member.mr.target_branch,
                    asdict(member.refs),
                )
                for member in self.members
            ],
            "related": sorted(self.related),
            "limitations": self.limitations,
            "pending": self.pending,
        }
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _plain(value: str, limit: int = 1000) -> str:
    """Render untrusted text without Markdown links, mentions, or quick actions."""
    value = escape(" ".join(value[:limit].split()), quote=False)
    value = re.sub(r"([\\`*_{}\[\]().!|~])", r"\\\1", value)
    return value.replace("@", "&#64;")


def _member(project: Project, mr: MergeRequest) -> Member | None:
    refs = mr.diff_refs
    return Member(project, mr, refs) if refs and refs.head_sha == mr.sha else None


class ReviewCompatibility:
    """Review the exact revisions declared on an owner MR."""

    def __init__(
        self,
        gateway: CompatibilityGateway,
        repository: CompatibilityRepository,
        checkout: CodeCheckout,
        engine: CompatibilityEngine,
        *,
        gitlab_url: str,
        allowed_project_groups: frozenset[frozenset[int]],
        max_files: int,
        max_patch_bytes: int,
    ):
        self.gateway = gateway
        self.repository = repository
        self.checkout = checkout
        self.engine = engine
        self.gitlab_url = gitlab_url
        self.allowed_project_groups = allowed_project_groups
        self.max_files = max_files
        self.max_patch_bytes = max_patch_bytes

    def _group(self, owner: MergeRequestId) -> Group | None:
        mr = self.gateway.merge_request(*owner)
        references = linked_merge_requests(mr.description, self.gitlab_url)
        if not mr.reviewable or not references:
            return None

        owner_project = self.gateway.project(owner[0])
        references = {
            reference.in_project(owner_project.path_with_namespace)
            for reference in references
        }
        references = {
            ref for ref in references if ref.path is not None or ref.iid != owner[1]
        }
        if not references:
            return None

        limitations: list[str] = []
        related: set[MergeRequestId] = set()
        member = _member(owner_project, mr)
        members = [member] if member else []
        pending = member is None
        if pending:
            limitations.append("The declaring MR's diff is still being prepared.")

        if len(references) > MAX_COMPANIONS:
            limitations.append(
                f"Link up to {MAX_COMPANIONS} other merge requests for review."
            )
            return Group(members, related, limitations, pending)

        for reference in sorted(references, key=str):
            try:
                path = reference.path
                project_id = self.gateway.project_id_by_path(path) if path else owner[0]
                identity = (project_id, reference.iid)
                if identity == owner or identity in related:
                    continue
                if project_id != owner[0] and not any(
                    owner[0] in group and project_id in group
                    for group in self.allowed_project_groups
                ):
                    raise MergeRequestUnavailable(403)
                related.add(identity)
                project = (
                    owner_project
                    if project_id == owner[0]
                    else self.gateway.project(project_id)
                )
                companion = self.gateway.merge_request(*identity)
            except MergeRequestUnavailable:
                limitations.append(f"Unavailable reference: {reference}.")
                continue
            if not companion.reviewable:
                limitations.append(f"{reference} must be open and ready for review.")
                continue
            if member := _member(project, companion):
                members.append(member)
            else:
                pending = True
                limitations.append(f"The diff for {reference} is still being prepared.")

        if not related and not limitations:
            return None
        return Group(
            sorted(members, key=lambda member: (member.project.id, member.mr.iid)),
            related,
            limitations,
            pending,
        )

    def run(self, owner: MergeRequestId, failure_reason: str | None = None) -> None:
        """Resume a pending report or review the newest available group."""
        try:
            group = self._group(owner)
        except MergeRequestUnavailable:
            self.repository.track_compatibility(owner, set(), active=False)
            return
        stored = self.repository.compatibility_report(owner)
        if group is None:
            if stored and stored.revision != "inactive":
                self.gateway.upsert_compatibility_note(
                    *owner,
                    "### ReviewBuddy compatibility review\n\nThis report is inactive.",
                )
                self.repository.save_compatibility_report(
                    owner, CompatibilityReport("inactive", "", True)
                )
            self.repository.track_compatibility(owner, set(), active=False)
            return

        self.repository.track_compatibility(owner, group.related, active=True)
        revision = group.revision
        report_revision = revision
        if failure_reason and (not stored or stored.revision != revision):
            report_revision = f"failed:{revision}"
        if stored and stored.revision == report_revision and stored.published:
            if group.pending and failure_reason is None:
                raise ReviewFailure("GitLab is still preparing a compatibility diff.")
            return

        if stored and stored.revision == report_revision:
            report = stored
        else:
            body = (
                self._render(group, [], [failure_reason])
                if failure_reason
                else self._review(group)
            )
            report = CompatibilityReport(report_revision, body, False)

        try:
            current = self._group(owner)
        except MergeRequestUnavailable:
            current = None
        if current is None or current.revision != revision:
            raise ReviewFailure("A merge request changed during compatibility review.")

        self.repository.save_compatibility_report(owner, report)
        self.gateway.upsert_compatibility_note(*owner, report.body)
        self.repository.save_compatibility_report(
            owner, replace(report, published=True)
        )
        if group.pending and failure_reason is None:
            raise ReviewFailure("GitLab is still preparing a compatibility diff.")

    def _review(self, group: Group) -> str:
        findings: list[str] = []
        limitations: list[str] = []
        count = len(group.members)
        if count < 2:
            return self._render(group, [], ["Fewer than two revisions were available."])

        files, extra_files = divmod(self.max_files, count)
        patch_bytes, extra_bytes = divmod(self.max_patch_bytes, count)
        with ExitStack() as stack:
            sources = []
            for index, member in enumerate(group.members):
                source = stack.enter_context(
                    self.checkout.checkout(member.project, member.mr.iid, member.refs)
                )
                patch = source.patch(
                    max_files=files + (index < extra_files),
                    max_patch_bytes=patch_bytes + (index < extra_bytes),
                )
                sources.append(MemberSource(member, source, patch))
                limitations.extend(
                    f"{member.label}: {detail}" for detail in patch.limitations
                )
            result = self.engine.review_compatibility(sources)
            if result.incomplete:
                limitations.append("The reviewer reported insufficient evidence.")
            if len(result.findings) > 20:
                limitations.append("Publication is limited to 20 findings.")
            for finding in result.findings[:20]:
                locations = [_citation(sources, item) for item in finding.evidence[:2]]
                if (
                    len(finding.evidence) != 2
                    or finding.evidence[0].member == finding.evidence[1].member
                    or not all(locations)
                ):
                    limitations.append(
                        "A finding could not be verified against both revisions."
                    )
                    continue
                findings.append(
                    f"- **{_plain(finding.title)}** — {_plain(finding.impact)} "
                    f"{_plain(finding.remediation)}\n"
                    f"  Evidence: {' • '.join(locations)}"
                )
        return self._render(group, findings, limitations)

    @staticmethod
    def _render(group: Group, findings: list[str], limitations: list[str]) -> str:
        limitations = list(dict.fromkeys([*group.limitations, *limitations]))
        status = "Findings" if findings else "No compatibility findings"
        if limitations:
            status = "Incomplete"
        sections = ["### ReviewBuddy compatibility review", f"**{status}**"]
        if group.members:
            revisions = "\n".join(
                f"- {_plain(member.label)} at `{member.refs.head_sha}`"
                for member in group.members
            )
            sections.append(f"Revisions considered\n\n{revisions}")
        sections.extend(findings)
        if limitations:
            gaps = "\n".join(f"- {_plain(gap)}" for gap in limitations)
            sections.append(f"Coverage gaps\n\n{gaps}")
        return "\n\n".join(sections)


def _citation(sources: list[MemberSource], evidence: Evidence) -> str:
    if not 1 <= evidence.member <= len(sources) or evidence.line < 1:
        return ""
    entry = sources[evidence.member - 1]
    result = entry.source.read_file(evidence.path, evidence.revision, evidence.line, 1)
    prefix = f"{evidence.line}: "
    if not result.startswith(prefix) or not result[len(prefix) :].strip():
        return ""
    refs = entry.member.refs
    sha = refs.head_sha if evidence.revision == "head" else refs.base_sha
    path = _plain(evidence.path)
    return f"{_plain(entry.member.label)} @ `{sha}` · {path} line {evidence.line}"
