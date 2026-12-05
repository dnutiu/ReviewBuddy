"""Review the requested revision and publish its results to GitLab."""

import hashlib
import json
import logging
import time

from ..domain.merge_requests import DiffRefs, MergeRequest, Project
from ..domain.reviews import ReviewResult, evaluate_review
from .ports import (
    CodeCheckout,
    MergeRequestGateway,
    MergeRequestUnavailable,
    ReviewEngine,
    ReviewFailure,
)
from .publication import (
    Note,
    PublicationPlan,
    failure_note,
    plan_publication,
    started_note,
)
from .repositories import Job, ProjectMemoryRepository, ReviewPlanRepository

# Log review outcomes and merge requests that no longer need a review.
logger = logging.getLogger(__name__)


class DiffPending(ReviewFailure):
    """Signal that the requested revision or its approval status is still pending."""

    pass


def _review_scope(
    origin: str, project: Project, mr: MergeRequest, refs: DiffRefs
) -> tuple[str, str]:
    """Build the namespace and key for this exact review."""
    namespace = f"gitlab_{origin}_namespace_{project.namespace_id}"
    version = (
        namespace,
        project.id,
        mr.iid,
        mr.target_branch,
        refs.base_sha,
        refs.start_sha,
        refs.head_sha,
    )
    return namespace, hashlib.sha256(json.dumps(version).encode()).hexdigest()


def _started_marker(key: str) -> str:
    """Build the marker for a review-started comment on one exact diff."""
    return hashlib.sha256(f"started:{key}".encode()).hexdigest() + ":0"


def report_review_failure(
    merge_requests: MergeRequestGateway,
    plans: ReviewPlanRepository,
    origin: str,
    job: Job,
    reason: str,
) -> None:
    """Post one failure comment if the revision still needs a review.

    Check whether the revision is current, already reviewed, or already has
    a failure comment before posting.
    """
    marker = (
        hashlib.sha256(
            f"failure:{job.project_id}:{job.iid}:{job.head}".encode()
        ).hexdigest()
        + ":0"
    )
    try:
        mr = merge_requests.merge_request(job.project_id, job.iid)
        if not mr.reviewable or mr.sha != job.head:
            return
        if mr.diff_refs:
            project = merge_requests.project(job.project_id)
            _, key = _review_scope(origin, project, mr, mr.diff_refs)
            if (stored := plans.review(key)) and stored.completed:
                return
        if marker in merge_requests.published_markers(job.project_id, job.iid):
            return
        current = merge_requests.merge_request(job.project_id, job.iid)
        if current.reviewable and current.sha == job.head:
            merge_requests.publish(
                job.project_id, job.iid, failure_note(job.head, reason), marker
            )
    except MergeRequestUnavailable:
        logger.info(
            "Project %s MR !%s is unavailable for a failure comment",
            job.project_id,
            job.iid,
        )


class ReviewMergeRequest:
    """Run a review or resume publishing an existing review plan."""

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
        """Store the services and settings used for each review."""
        self.merge_requests = merge_requests
        self.checkout = checkout
        self.engine = engine
        self.plans = plans
        self.memory = memory
        self.origin = origin
        self.auto_approve = auto_approve

    def run(self, job: Job) -> None:
        """Process one queued review and remember the outcome after publishing."""
        try:
            mr = self.merge_requests.merge_request(job.project_id, job.iid)
            if not mr.reviewable:
                return
            project = self.merge_requests.project(job.project_id)
        except MergeRequestUnavailable:
            logger.info(
                "Project %s MR !%s is unavailable to the service account",
                job.project_id,
                job.iid,
            )
            return

        refs = mr.diff_refs
        if refs is None or refs.head_sha != job.head or mr.sha != job.head:
            raise DiffPending("GitLab has not returned the expected revision")

        namespace, key = _review_scope(self.origin, project, mr, refs)
        stored = self.plans.review(key)
        if stored and stored.completed:
            return

        if stored:
            plan = stored.plan
        else:
            self._announce_started(job, refs, key)
            plan = self._plan(project, mr, refs, namespace)
            self.plans.save_review(key, plan)

        if not self._publish(job, refs, mr.target_branch, key, plan):
            return

        self.memory.record(
            namespace,
            project.id,
            project.path_with_namespace,
            f"MR !{job.iid}, commit {refs.head_sha[:12]}, base {refs.base_sha[:12]}: "
            f"{plan.verdict}, {len(plan.findings)} published findings.",
        )
        self.plans.complete_review(key)
        logger.info(
            "Reviewed project %s MR !%s at %.12s (%s)",
            job.project_id,
            job.iid,
            job.head,
            plan.verdict,
        )

    def _announce_started(self, job: Job, refs: DiffRefs, key: str) -> None:
        """Post one start comment for this diff unless it was already announced."""
        marker = _started_marker(key)
        published = self.merge_requests.published_markers(job.project_id, job.iid)
        if marker in published or f"{key}:0" in published:
            return
        self.merge_requests.publish(job.project_id, job.iid, started_note(refs), marker)

    def _plan(
        self, project: Project, mr: MergeRequest, refs: DiffRefs, namespace: str
    ) -> PublicationPlan:
        """Check out the code, review the patch, and prepare the notes."""
        started_at = time.monotonic()
        with self.checkout.checkout(project, mr.iid, refs) as source:
            patch = source.patch()
            if any(file.patch for file in patch.files):
                history = self.memory.recall(namespace, project.id)
                result = self.engine.review(project, mr, source, patch, history)
            else:
                result = ReviewResult("incomplete", "", [])
        return plan_publication(
            evaluate_review(result, patch, refs),
            refs,
            self.auto_approve,
            duration_seconds=time.monotonic() - started_at,
        )

    def _current(
        self, job: Job, refs: DiffRefs, target_branch: str
    ) -> MergeRequest | None:
        """Reload the merge request and return it if the reviewed diff is current."""
        current = self.merge_requests.merge_request(job.project_id, job.iid)
        return current if current.matches_revision(refs, target_branch) else None

    def _publish(
        self,
        job: Job,
        refs: DiffRefs,
        target_branch: str,
        key: str,
        plan: PublicationPlan,
    ) -> bool:
        """Post missing notes and optionally approve the current revision.

        Check the revision again before each write. Use existing note markers
        to pick up where an earlier attempt left off.
        """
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
            approved = self.merge_requests.approve(
                job.project_id, job.iid, refs.head_sha
            )
            if not self._current(job, refs, target_branch):
                return False
            summary += (
                "\n\n✅ I approved this revision."
                if approved
                else "\n\nGitLab declined the approval. Please check the approval rules."
            )
        self.merge_requests.publish(job.project_id, job.iid, Note(summary), marker)
        return True
