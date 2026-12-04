import hashlib
import json
import logging

from ..domain.merge_requests import DiffRefs, MergeRequest, Project
from ..domain.reviews import ReviewResult, evaluate_review
from .ports import CodeCheckout, MergeRequestGateway, MergeRequestUnavailable, ReviewEngine
from .publication import Note, PublicationPlan, plan_publication
from .repositories import Job, ProjectMemoryRepository, ReviewPlanRepository

logger = logging.getLogger(__name__)


class DiffPending(RuntimeError):
    pass


class ReviewMergeRequest:
    def __init__(
        self,
        *,
        merge_requests: MergeRequestGateway,
        checkout: CodeCheckout,
        engine: ReviewEngine,
        plans: ReviewPlanRepository,
        memory: ProjectMemoryRepository,
        origin: str,
        auto_approve: bool,
    ):
        self.merge_requests = merge_requests
        self.checkout = checkout
        self.engine = engine
        self.plans = plans
        self.memory = memory
        self.origin = origin
        self.auto_approve = auto_approve

    def run(self, job: Job) -> None:
        try:
            mr = self.merge_requests.merge_request(job.project_id, job.iid)
            if not mr.reviewable:
                return
            project = self.merge_requests.project(job.project_id)
        except MergeRequestUnavailable:
            logger.info("Project %s MR !%s is unavailable to the service account", job.project_id, job.iid)
            return

        refs = mr.diff_refs
        if refs is None or refs.head_sha != job.head or mr.sha != job.head:
            raise DiffPending("GitLab has not returned the expected revision")

        namespace = f"gitlab_{self.origin}_namespace_{project.namespace_id}"
        version = (namespace, project.id, job.iid, mr.target_branch, refs.base_sha, refs.start_sha, refs.head_sha)
        key = hashlib.sha256(json.dumps(version).encode()).hexdigest()
        stored = self.plans.review(key)
        if stored and stored.completed:
            return

        if stored:
            plan = stored.plan
        else:
            plan = self._plan(project, mr, refs, namespace)
            self.plans.save_review(key, plan)

        if not self._publish(job, refs, mr.target_branch, key, plan):
            return

        self.memory.record(
            namespace, project.id, project.path_with_namespace,
            f"MR !{job.iid}, commit {refs.head_sha[:12]}, base {refs.base_sha[:12]}: "
            f"{plan.verdict}, {len(plan.findings)} published findings.",
        )
        self.plans.complete_review(key)
        logger.info("Reviewed project %s MR !%s at %.12s (%s)", job.project_id, job.iid, job.head, plan.verdict)

    def _plan(self, project: Project, mr: MergeRequest, refs: DiffRefs, namespace: str) -> PublicationPlan:
        source = self.checkout.checkout(project, mr.iid, refs)
        patch = source.patch()
        if any(file.patch for file in patch.files):
            history = self.memory.recall(namespace, project.id)
            result = self.engine.review(project, mr, source, patch, history)
        else:
            result = ReviewResult("incomplete", "", [])
        return plan_publication(evaluate_review(result, patch, refs), refs, self.auto_approve)

    def _current(self, job: Job, refs: DiffRefs, target_branch: str) -> MergeRequest | None:
        current = self.merge_requests.merge_request(job.project_id, job.iid)
        return current if current.matches_revision(refs, target_branch) else None

    def _publish(
        self, job: Job, refs: DiffRefs, target_branch: str, key: str, plan: PublicationPlan
    ) -> bool:
        published = self.merge_requests.published_markers(job.project_id, job.iid)
        for index, note in enumerate(plan.findings, 1):
            marker = f"{key}:{index}"
            if marker in published:
                continue
            if not self._current(job, refs, target_branch):
                return False
            self.merge_requests.publish(job.project_id, job.iid, note, marker)

        marker = f"{key}:0"
        if marker in published:
            return True

        current = self._current(job, refs, target_branch)
        if not current:
            return False
        summary = plan.summary
        if plan.approve and self.auto_approve:
            if current.approval_pending:
                raise DiffPending("GitLab is still preparing the revision for approval")
            approved = self.merge_requests.approve(job.project_id, job.iid, refs.head_sha)
            if not self._current(job, refs, target_branch):
                return False
            summary += (
                "\n\nApproved by ReviewBuddy."
                if approved else "\n\nGitLab declined the approval. A human can review the approval rules."
            )
        self.merge_requests.publish(job.project_id, job.iid, Note(summary), marker)
        return True
