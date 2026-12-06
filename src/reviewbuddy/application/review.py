"""Review the requested revision and publish its results to GitLab."""

import hashlib
import json
import logging
import time

from ..domain.merge_requests import DiffRefs, MergeRequest, Project
from ..domain.reviews import (
    MAX_FILE_PATCH_BYTES,
    MAX_PUBLISHED_FINDINGS,
    MAX_REVIEW_PARTS,
    FileDiff,
    FileSummary,
    FindingDigest,
    OpenThread,
    Patch,
    ReviewDecision,
    ReviewPart,
    ReviewPartContext,
    ReviewResult,
    evaluate_review,
    split_patch,
)
from .ports import (
    CodeCheckout,
    MergeRequestGateway,
    MergeRequestUnavailable,
    ReviewEngine,
    ReviewFailure,
    SourceRevision,
)
from .publication import (
    ChunkPlan,
    Note,
    OpenReviewNote,
    PublicationPlan,
    combine_chunk_publications,
    failure_note,
    finding_fingerprint,
    open_thread_from_note,
    plan_chunk_publication,
    plan_publication,
    started_note,
    summary_with_open_findings,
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


def _partition_store_key(key: str, parts: list[ReviewPart]) -> str:
    """Bind saved chunk state to the exact diff split so config changes do not mix parts."""
    layout = [
        [(file.old_path, file.new_path, len(file.patch)) for file in part.files]
        for part in parts
    ]
    return hashlib.sha256(json.dumps([key, layout]).encode()).hexdigest()


def _part_scope_key(key: str, part_index: int) -> str:
    """Derive a deterministic 64-hex marker prefix for one review part."""
    return hashlib.sha256(f"{key}:part:{part_index}".encode()).hexdigest()


def _validated_thread_updates(
    result: ReviewResult,
    patch: Patch,
    open_threads: list[OpenThread],
    *,
    part_files: list[FileDiff] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Filter model-reported thread updates against open threads and reviewed files."""
    if not open_threads:
        return (), ()
    by_id = {thread.discussion_id: thread for thread in open_threads}
    still_open = tuple(
        sorted({tid for tid in result.still_open_thread_ids if tid in by_id})
    )
    if result.verdict == "incomplete":
        return (), still_open

    all_paths = {p for file in patch.files for p in (file.old_path, file.new_path)}
    unpatched_paths = {
        p
        for file in patch.files
        if not file.patch
        for p in (file.old_path, file.new_path)
    }
    covered_files = part_files if part_files is not None else patch.files
    reviewed_paths = {
        p
        for file in covered_files
        if file.patch
        for p in (file.old_path, file.new_path)
    }
    still_open_set = set(still_open)
    resolved = tuple(
        sorted(
            {
                tid
                for tid in result.resolved_thread_ids
                if tid in by_id
                and tid not in still_open_set
                and by_id[tid].path not in unpatched_paths
                and (
                    by_id[tid].path in reviewed_paths
                    or by_id[tid].path not in all_paths
                )
            }
        )
    )
    return resolved, still_open


def report_review_failure(
    merge_requests: MergeRequestGateway,
    plans: ReviewPlanRepository,
    origin: str,
    job: Job,
    reason: str,
) -> None:
    """Post one failure comment if the revision still needs a review.

    Check whether the revision is current or already has a summary or failure comment.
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
        summary_marker = None
        if mr.diff_refs:
            project = merge_requests.project(job.project_id)
            _, key = _review_scope(origin, project, mr, mr.diff_refs)
            if (stored := plans.review(key)) and stored.completed:
                return
            summary_marker = f"{key}:0"
        published = merge_requests.published_markers(job.project_id, job.iid)
        if marker in published or summary_marker in published:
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
        part_bytes: int = 120_000,
        max_files: int | None = None,
    ):
        """Store the services and settings used for each review."""
        self.merge_requests = merge_requests
        self.checkout = checkout
        self.engine = engine
        self.plans = plans
        self.memory = memory
        self.origin = origin
        self.auto_approve = auto_approve
        self.part_bytes = part_bytes
        self.max_files = max_files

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

        published_findings = 0
        current_fingerprints: set[tuple[str, str]] | None = None
        if stored:
            plan = stored.plan
            published_findings = (
                plan.finding_count
                if plan.finding_count is not None
                else len(plan.findings)
            )
            if plan.fingerprints is not None:
                current_fingerprints = set(plan.fingerprints)
            elif plan.findings or plan.verdict == "clean":
                current_fingerprints = {
                    fp
                    for note in plan.findings
                    if (fp := finding_fingerprint(note.body)) is not None
                }
        else:
            result = self._run_review_parts(job, project, mr, refs, namespace, key)
            if result is None:
                return
            plan, published_findings, current_fingerprints = result
            self.plans.save_review(key, plan)

        if not self._publish(
            job,
            refs,
            mr.target_branch,
            key,
            plan,
            current_fingerprints=current_fingerprints,
        ):
            return

        self.memory.record(
            namespace,
            project.id,
            project.path_with_namespace,
            f"MR !{job.iid}, commit {refs.head_sha[:12]}, base {refs.base_sha[:12]}: "
            f"{plan.verdict}, {published_findings} published findings.",
        )
        self.plans.complete_review(key)
        logger.info(
            "Reviewed project %s MR !%s at %.12s (%s)",
            job.project_id,
            job.iid,
            job.head,
            plan.verdict,
        )

    def _announce_started(
        self, job: Job, refs: DiffRefs, key: str, patch: Patch, parts: int
    ) -> None:
        """Post one start comment for this diff unless it was already announced."""
        marker = _started_marker(key)
        published = self.merge_requests.published_markers(job.project_id, job.iid)
        if marker in published or f"{key}:0" in published:
            return
        estimated: str | None = None
        if parts > 0:
            estimator = getattr(self.engine, "estimate_duration", None)
            if callable(estimator):
                result = estimator(
                    files_changed=len(patch.files),
                    lines_added=sum(len(file.additions) for file in patch.files),
                    lines_removed=sum(len(file.removals) for file in patch.files),
                    patch_bytes=sum(
                        len(file.patch.encode("utf-8")) for file in patch.files
                    ),
                    parts=parts,
                )
                if isinstance(result, str) and result.strip():
                    estimated = result.strip()
        self.merge_requests.publish(
            job.project_id, job.iid, started_note(refs, estimated), marker
        )

    def _run_review_parts(
        self,
        job: Job,
        project: Project,
        mr: MergeRequest,
        refs: DiffRefs,
        namespace: str,
        key: str,
    ) -> tuple[PublicationPlan, int, set[tuple[str, str]]] | None:
        """Check out the revision and review it in one run or multiple bounded parts."""
        started_at = time.monotonic()
        with self.checkout.checkout(project, mr.iid, refs) as source:
            patch = source.patch(
                max_files=self.max_files,
                max_file_bytes=MAX_FILE_PATCH_BYTES,
                max_total_bytes=self.part_bytes * MAX_REVIEW_PARTS,
            )
            metadata_bytes = sum(
                len(file.old_path.encode("utf-8"))
                + len(file.new_path.encode("utf-8"))
                + 96
                for file in patch.files
            )
            effective_part_bytes = max(
                2_000,
                self.part_bytes - min(metadata_bytes, self.part_bytes // 2),
            )
            parts = split_patch(
                patch, effective_part_bytes, max_parts=MAX_REVIEW_PARTS
            )
            if parts is None:
                raise ReviewFailure(
                    f"Diff too large for review (exceeds {MAX_REVIEW_PARTS} parts).",
                    retryable=False,
                )
            self._announce_started(job, refs, key, patch, len(parts))
            if not parts:
                plan = plan_publication(
                    evaluate_review(ReviewResult("incomplete", "", []), patch, refs),
                    refs,
                    self.auto_approve,
                    duration_seconds=time.monotonic() - started_at,
                )
                return plan, len(plan.findings), set()
            history = self.memory.recall(namespace, project.id)
            open_threads = [
                thread
                for note in self.merge_requests.open_review_notes(
                    job.project_id, job.iid
                )
                if (thread := open_thread_from_note(note)) is not None
            ]
            if len(parts) == 1:
                if open_threads:
                    result = self.engine.review(
                        project,
                        mr,
                        source,
                        patch,
                        history,
                        open_threads=open_threads,
                    )
                else:
                    result = self.engine.review(project, mr, source, patch, history)
                resolved_ids, still_open_ids = _validated_thread_updates(
                    result, patch, open_threads
                )
                plan = plan_publication(
                    evaluate_review(result, patch, refs),
                    refs,
                    self.auto_approve,
                    duration_seconds=time.monotonic() - started_at,
                    resolved_thread_ids=resolved_ids,
                    still_open_thread_ids=still_open_ids,
                )
                fingerprints = {
                    fp
                    for note in plan.findings
                    if (fp := finding_fingerprint(note.body)) is not None
                }
                return plan, len(plan.findings), fingerprints
            return self._review_multiple_parts(
                job=job,
                project=project,
                mr=mr,
                refs=refs,
                key=key,
                source=source,
                patch=patch,
                parts=parts,
                history=history,
                started_at=started_at,
                open_threads=open_threads,
            )

    def _review_multiple_parts(
        self,
        *,
        job: Job,
        project: Project,
        mr: MergeRequest,
        refs: DiffRefs,
        key: str,
        source: SourceRevision,
        patch: Patch,
        parts: list[ReviewPart],
        history: list[str],
        started_at: float,
        open_threads: list[OpenThread] | None = None,
    ) -> tuple[PublicationPlan, int, set[tuple[str, str]]] | None:
        """Review each part in a fresh model run, saving and posting findings as each finishes."""
        changed_files = [
            FileSummary(
                old_path=file.old_path,
                new_path=file.new_path,
                additions=len(file.additions),
                removals=len(file.removals),
                has_patch=bool(file.patch),
            )
            for file in patch.files
        ]
        all_patch_paths = {
            p for file in patch.files for p in (file.old_path, file.new_path)
        }
        threads = open_threads or []
        validation_patch = Patch(files=patch.files, limitations=[])
        chunk_store_key = _partition_store_key(key, parts)
        prior_digests: list[FindingDigest] = []
        seen_keys: set[tuple[str, str, int, str]] = set()
        chunk_plans: list[ChunkPlan] = []
        published_count = 0
        published_cache: set[str] | None = None
        open_fp_cache: set[tuple[str, str]] | None = None

        for part in parts:
            part_key = _part_scope_key(chunk_store_key, part.index)
            stored_chunk = self.plans.review_chunk(chunk_store_key, part.index)
            if stored_chunk is None:
                if part.index > 1 and not self._current(job, refs, mr.target_branch):
                    return None
                part_patch = Patch(files=part.files, limitations=patch.limitations)
                part_context = ReviewPartContext(
                    index=part.index,
                    total=part.total,
                    changed_files=changed_files,
                    prior_findings=list(prior_digests),
                )
                part_paths = {
                    p for file in part.files for p in (file.old_path, file.new_path)
                }
                part_open_threads = [
                    thread
                    for thread in threads
                    if thread.path in part_paths
                    or (part.index == 1 and thread.path not in all_patch_paths)
                ]
                if part_open_threads:
                    result = self.engine.review(
                        project,
                        mr,
                        source,
                        part_patch,
                        history,
                        part_context=part_context,
                        open_threads=part_open_threads,
                    )
                else:
                    result = self.engine.review(
                        project,
                        mr,
                        source,
                        part_patch,
                        history,
                        part_context=part_context,
                    )
                resolved_ids, still_open_ids = _validated_thread_updates(
                    result, patch, part_open_threads, part_files=part.files
                )
                decision = evaluate_review(result, validation_patch, refs)
                unique_findings = [
                    verified
                    for verified in decision.findings
                    if (
                        verified.finding.path,
                        verified.finding.side,
                        verified.finding.line,
                        verified.finding.title.casefold().strip(),
                    )
                    not in seen_keys
                ]
                remaining_findings = max(0, MAX_PUBLISHED_FINDINGS - published_count)
                limitations = list(decision.limitations)
                if len(unique_findings) > remaining_findings:
                    unique_findings = unique_findings[:remaining_findings]
                    limitations.append(
                        f"Publication is limited to {MAX_PUBLISHED_FINDINGS} findings."
                    )
                deduped = ReviewDecision(
                    "incomplete" if limitations else decision.verdict,
                    unique_findings,
                    "" if limitations else decision.summary,
                    limitations,
                )
                chunk_plan = plan_chunk_publication(
                    deduped,
                    refs,
                    resolved_thread_ids=resolved_ids,
                    still_open_thread_ids=still_open_ids,
                )
                self.plans.save_review_chunk(chunk_store_key, part.index, chunk_plan)
            else:
                chunk_plan = stored_chunk.plan

            if stored_chunk is None or not stored_chunk.completed:
                if chunk_plan.findings:
                    if published_cache is None:
                        published_cache = self.merge_requests.published_markers(
                            job.project_id, job.iid
                        )
                    if open_fp_cache is None:
                        open_fp_cache = self._open_finding_fingerprints(
                            job.project_id, job.iid
                        )
                    if not self._publish_notes(
                        job,
                        refs,
                        mr.target_branch,
                        part_key,
                        chunk_plan.findings,
                        published=published_cache,
                        open_fingerprints=open_fp_cache,
                    ):
                        return None
                self.plans.complete_review_chunk(chunk_store_key, part.index)

            published_count += len(chunk_plan.findings)
            for digest in chunk_plan.digests:
                prior_digests.append(digest)
                seen_keys.add(
                    (
                        digest.path,
                        digest.side,
                        digest.line,
                        digest.title.casefold().strip(),
                    )
                )
            chunk_plans.append(chunk_plan)

        total_findings = sum(len(chunk.findings) for chunk in chunk_plans)
        fingerprints = {
            fp
            for chunk in chunk_plans
            for note in chunk.findings
            if (fp := finding_fingerprint(note.body)) is not None
        }
        plan = combine_chunk_publications(
            chunk_plans,
            patch.limitations,
            refs,
            self.auto_approve,
            duration_seconds=time.monotonic() - started_at,
        )
        return plan, total_findings, fingerprints

    @staticmethod
    def _fingerprints_from_notes(
        notes: list[OpenReviewNote],
    ) -> set[tuple[str, str]]:
        """Extract normalized (location, title) keys from open ReviewBuddy notes."""
        return {
            fingerprint
            for note in notes
            if (fingerprint := finding_fingerprint(note.body)) is not None
        }

    def _open_finding_fingerprints(
        self, project_id: int, iid: int
    ) -> set[tuple[str, str]]:
        """Collect normalized (location, title) keys of unresolved ReviewBuddy findings."""
        return self._fingerprints_from_notes(
            self.merge_requests.open_review_notes(project_id, iid)
        )

    def _resolve_fixed_threads(
        self,
        job: Job,
        refs: DiffRefs,
        target_branch: str,
        plan: PublicationPlan,
        current_fingerprints: set[tuple[str, str]] | None,
        *,
        open_notes: list[OpenReviewNote] | None = None,
    ) -> tuple[bool, bool]:
        """Resolve open ReviewBuddy finding threads confirmed fixed or absent in a complete review.

        Returns (still_current, attempted_resolution).
        """
        explicit_resolved = set(plan.resolved_thread_ids)
        explicit_still_open = set(plan.still_open_thread_ids)
        allow_implicit = (
            plan.verdict != "incomplete" and current_fingerprints is not None
        )
        if not explicit_resolved and not allow_implicit:
            return True, False
        notes = (
            open_notes
            if open_notes is not None
            else self.merge_requests.open_review_notes(job.project_id, job.iid)
        )
        to_resolve: list[str] = []
        seen: set[str] = set()
        for open_note in notes:
            if not open_note.resolvable or not open_note.discussion_id:
                continue
            if open_note.discussion_id in seen:
                continue
            if open_note.discussion_id in explicit_still_open:
                continue
            fingerprint = finding_fingerprint(open_note.body)
            if fingerprint is None:
                continue
            if current_fingerprints is not None and fingerprint in current_fingerprints:
                continue
            should_resolve = open_note.discussion_id in explicit_resolved or (
                allow_implicit
                and not open_note.has_replies
                and (plan.verdict == "clean" or fingerprint not in current_fingerprints)
            )
            if should_resolve:
                seen.add(open_note.discussion_id)
                to_resolve.append(open_note.discussion_id)
        for discussion_id in to_resolve:
            if not self._current(job, refs, target_branch):
                return False, bool(to_resolve)
            self.merge_requests.resolve_discussion(
                job.project_id, job.iid, discussion_id
            )
        return True, bool(to_resolve)

    def _publish_notes(
        self,
        job: Job,
        refs: DiffRefs,
        target_branch: str,
        marker_prefix: str,
        notes: list[Note],
        *,
        published: set[str] | None = None,
        open_fingerprints: set[tuple[str, str]] | None = None,
    ) -> bool:
        """Post unpublished finding notes, skipping any already open in an unresolved thread."""
        if not notes:
            return True
        if published is None:
            published = self.merge_requests.published_markers(job.project_id, job.iid)
        if open_fingerprints is None:
            open_fingerprints = self._open_finding_fingerprints(job.project_id, job.iid)
        for index, note in enumerate(notes, 1):
            marker = f"{marker_prefix}:{index}"
            if marker in published:
                continue
            fingerprint = finding_fingerprint(note.body)
            if fingerprint is not None and fingerprint in open_fingerprints:
                continue
            if not self._current(job, refs, target_branch):
                return False
            self.merge_requests.publish(job.project_id, job.iid, note, marker)
            published.add(marker)
            if fingerprint is not None:
                open_fingerprints.add(fingerprint)
        return True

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
        *,
        current_fingerprints: set[tuple[str, str]] | None = None,
    ) -> bool:
        """Publish the review and remove superseded review status comments.

        Check the revision before publishing or approving. Use existing note
        markers to resume interrupted publication and skip findings with an
        open ReviewBuddy thread on the merge request.
        """
        published = self.merge_requests.published_markers(job.project_id, job.iid)
        open_notes = self.merge_requests.open_review_notes(job.project_id, job.iid)
        open_fingerprints = (
            self._fingerprints_from_notes(open_notes) if plan.findings else set()
        )
        posted_findings = False
        for index, note in enumerate(plan.findings, 1):
            marker = f"{key}:{index}"
            if marker in published:
                continue
            fingerprint = finding_fingerprint(note.body)
            if fingerprint is not None and fingerprint in open_fingerprints:
                continue
            if not self._current(job, refs, target_branch):
                return False
            self.merge_requests.publish(job.project_id, job.iid, note, marker)
            posted_findings = True
            published.add(marker)
            if fingerprint is not None:
                open_fingerprints.add(fingerprint)

        still_current, resolved_any = self._resolve_fixed_threads(
            job,
            refs,
            target_branch,
            plan,
            current_fingerprints,
            open_notes=open_notes,
        )
        if not still_current:
            return False

        marker = f"{key}:0"
        if marker not in published:
            if posted_findings or resolved_any:
                open_notes = self.merge_requests.open_review_notes(
                    job.project_id, job.iid
                )
            summary, open_finding_count = summary_with_open_findings(plan, open_notes)
            current = self._current(job, refs, target_branch)
            if not current:
                return False
            if plan.approve and self.auto_approve and not open_finding_count:
                if current.approval_pending:
                    raise DiffPending(
                        "GitLab is still preparing the revision for approval"
                    )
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
        self.merge_requests.prune_review_comments(job.project_id, job.iid, marker)
        return True
