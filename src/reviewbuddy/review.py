import hashlib
import html
import json
import logging
import re
from pathlib import Path

import httpx
from pydantic import BaseModel

from .agent import Finding, ReviewResult, review_code
from .config import Secrets, Settings
from .gitlab import DiffRefs, GitLab, MergeRequest
from .jobs import Job, Jobs
from .memory import ProjectMemory
from .repository import Patch, Repository

logger = logging.getLogger(__name__)


class DiffPending(RuntimeError):
    pass


class Note(BaseModel):
    body: str
    position: dict[str, str | int] | None = None


class Plan(BaseModel):
    findings: list[Note]
    summary: str
    verdict: str
    approve: bool


def safe_text(value: str, limit: int) -> str:
    text = " ".join(value[:limit].split())
    return re.sub(r"([\\`*_{}\[\]()!#@|])", r"\\\1", html.escape(text, quote=False))


def finding_position(
    finding: Finding, patch: Patch, refs: DiffRefs
) -> dict[str, str | int] | None:
    for file in patch.files:
        anchor = {
            "position_type": "text",
            **refs.model_dump(),
            "old_path": file.old_path,
            "new_path": file.new_path,
        }
        if finding.side == "new" and finding.path == file.new_path and finding.line in file.additions:
            return {**anchor, "new_line": finding.line}
        if finding.side == "old" and finding.path == file.old_path and finding.line in file.removals:
            return {**anchor, "old_line": finding.line}
    return None


def make_plan(result: ReviewResult, patch: Patch, refs: DiffRefs, auto_approve: bool) -> Plan:
    notes: list[Note] = []
    limitations = patch.limitations.copy()
    seen: set[tuple[str, str, int, str]] = set()
    changed_paths = {path for file in patch.files for path in (file.old_path, file.new_path)}
    for finding in result.findings[:20]:
        position = finding_position(finding, patch, refs)
        if position is None and not (
            finding.side == "file" and finding.line == 0 and finding.path in changed_paths
        ):
            limitations.append("A reported finding could not be verified against a changed line.")
            continue
        key = (finding.path, finding.side, finding.line, finding.title.casefold().strip())
        if key in seen:
            continue
        seen.add(key)
        location = safe_text(finding.path, 500)
        if finding.line > 0:
            location += f" · {finding.side} line {finding.line}"
        body = (
            f"**[{finding.severity.upper()}]** {safe_text(finding.title, 180)}\n\n"
            f"**Location** {location}\n\n"
            f"**Impact** {safe_text(finding.explanation, 1600)}\n\n"
            f"**Suggested fix** {safe_text(finding.remediation, 1000)}"
        )
        notes.append(Note(body=body, position=position))
    if len(result.findings) > 20:
        limitations.append("Publication is limited to 20 findings.")
    if result.verdict == "incomplete":
        limitations.append("The reviewer reported insufficient context for a complete review.")

    clean = result.verdict == "clean" and not notes and not limitations and not result.findings
    incomplete = bool(limitations) or (not notes and not clean)
    verdict = "incomplete" if incomplete else ("clean" if clean else "findings")
    if incomplete:
        heading = "Review incomplete"
    elif clean:
        heading = "No actionable findings"
    else:
        heading = f"{len(notes)} actionable finding{'s' if len(notes) != 1 else ''}"
    summary = f"**ReviewBuddy · {heading}**\n\nReviewed commit `{refs.head_sha[:12]}`."
    # A model summary may contain unsupported findings. Only use it when the
    # claimed outcome can be published consistently with the verified anchors.
    if not incomplete and result.verdict == verdict and result.summary.strip():
        summary += f"\n\n{safe_text(result.summary, 700)}"
    if incomplete:
        reasons = list(dict.fromkeys(limitations or ["The reported outcome could not be verified."]))
        summary += "\n\n" + "\n".join(f"- {safe_text(reason, 500)}" for reason in reasons[:10])
        if len(reasons) > 10:
            summary += f"\n- {len(reasons) - 10} additional limitations"
    return Plan(findings=notes, summary=summary, verdict=verdict, approve=auto_approve and clean)


class Reviewer:
    def __init__(self, settings: Settings, secrets: Secrets, data_dir: Path, jobs: Jobs):
        self.settings = settings
        self.secrets = secrets
        self.jobs = jobs
        self.gitlab = GitLab(settings.gitlab, secrets.gitlab_token.get_secret_value())
        self.memory = ProjectMemory(data_dir / "memory.sqlite3")
        self.cache = data_dir / "repositories"
        self.origin = hashlib.sha256(settings.gitlab.url.encode()).hexdigest()[:20]

    def close(self) -> None:
        self.gitlab.client.close()

    def _current(self, job: Job, refs: DiffRefs, target_branch: str) -> MergeRequest | None:
        current = self.gitlab.merge_request(job.project_id, job.iid)
        if (
            current.state == "opened"
            and not current.draft
            and not current.work_in_progress
            and current.sha == refs.head_sha
            and current.diff_refs == refs
            and current.target_branch == target_branch
        ):
            return current
        return None

    def run(self, job: Job) -> None:
        try:
            mr = self.gitlab.merge_request(job.project_id, job.iid)
            if mr.state != "opened" or mr.draft or mr.work_in_progress:
                return
            project = self.gitlab.project(job.project_id)
        except httpx.HTTPStatusError as error:
            if error.response.status_code not in {403, 404}:
                raise
            logger.info("Project %s MR !%s is unavailable to the service account", job.project_id, job.iid)
            return

        refs = mr.diff_refs
        if refs is None or refs.head_sha != job.head or mr.sha != job.head:
            raise DiffPending("GitLab has not returned the expected revision")

        namespace = f"gitlab_{self.origin}_namespace_{project.namespace_id}"
        version = (namespace, project.id, job.iid, mr.target_branch, refs.base_sha, refs.start_sha, refs.head_sha)
        key = hashlib.sha256(json.dumps(version).encode()).hexdigest()
        saved = self.jobs.review(key)
        if saved and saved[1]:
            return

        if saved:
            plan = Plan.model_validate_json(saved[0])
        else:
            repo = Repository.checkout(
                self.cache, self.origin, project.id, job.iid, self.gitlab.repository_url(project),
                self.secrets.gitlab_token.get_secret_value(), refs,
            )
            patch = repo.patch(self.settings.review)
            if any(file.patch for file in patch.files):
                history = self.memory.recall(namespace, project.id)
                result = review_code(
                    self.settings, self.secrets.openai_api_key.get_secret_value(),
                    project, mr, repo, patch, history,
                )
            else:
                result = ReviewResult(verdict="incomplete", findings=[], summary="")
            plan = make_plan(result, patch, refs, self.settings.review.auto_approve)
            self.jobs.save_review(key, plan.model_dump_json())

        published = self.gitlab.published_markers(job.project_id, job.iid)
        for index, note in enumerate(plan.findings, 1):
            marker = f"{key}:{index}"
            if marker in published:
                continue
            if not self._current(job, refs, mr.target_branch):
                return
            self.gitlab.publish(
                job.project_id, job.iid, f"{note.body}\n\n<!-- reviewbuddy:{marker} -->", note.position
            )

        marker = f"{key}:0"
        if marker not in published:
            current = self._current(job, refs, mr.target_branch)
            if not current:
                return
            summary = plan.summary
            if plan.approve and self.settings.review.auto_approve:
                if current.detailed_merge_status in {"checking", "approvals_syncing", "preparing"}:
                    raise DiffPending("GitLab is still preparing the revision for approval")
                approved = self.gitlab.approve(job.project_id, job.iid, refs.head_sha)
                if not self._current(job, refs, mr.target_branch):
                    return
                summary += (
                    "\n\nApproved by ReviewBuddy."
                    if approved else "\n\nGitLab declined the approval. A human can review the approval rules."
                )
            self.gitlab.publish(job.project_id, job.iid, f"{summary}\n\n<!-- reviewbuddy:{marker} -->")

        self.memory.record(
            namespace, project.id, project.path_with_namespace,
            f"MR !{job.iid}, commit {refs.head_sha[:12]}, base {refs.base_sha[:12]}: "
            f"{plan.verdict}, {len(plan.findings)} published findings.",
        )
        self.jobs.complete_review(key)
        logger.info("Reviewed project %s MR !%s at %.12s (%s)", job.project_id, job.iid, job.head, plan.verdict)
