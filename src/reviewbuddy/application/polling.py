"""Discover open merge requests and queue ready revisions for review."""

import hashlib
import json
import logging
import threading

from ..domain.compatibility import linked_merge_requests
from .ports import MergeRequestUnavailable, PollingSource, RemoteRequestError
from .repositories import CompatibilityRepository, ReviewJobRepository

# Report poll failures and how many new reviews were queued.
logger = logging.getLogger(__name__)


def poll_once(
    source: PollingSource,
    jobs: ReviewJobRepository,
    project_ids: tuple[int, ...],
    stop: threading.Event,
    *,
    compatibility: CompatibilityRepository | None = None,
    gitlab_url: str | None = None,
) -> int:
    """Queue each ready diff once, including across polling service restarts."""
    queued = 0
    owners = (
        set(compatibility.active_compatibility_owners()) if compatibility else set()
    )
    for project_id in project_ids or source.member_project_ids():
        if stop.is_set():
            return queued
        try:
            for iid in source.open_merge_request_iids(project_id):
                if stop.is_set():
                    return queued
                try:
                    mr = source.merge_request(project_id, iid)
                except MergeRequestUnavailable:
                    continue
                if compatibility and linked_merge_requests(mr.description, gitlab_url):
                    owners.add((project_id, iid))
                refs = mr.diff_refs
                if not mr.reviewable or refs is None or refs.head_sha != mr.sha:
                    continue
                revision = (
                    "poll",
                    project_id,
                    iid,
                    mr.target_branch,
                    refs.base_sha,
                    refs.start_sha,
                    refs.head_sha,
                )
                key = hashlib.sha256(json.dumps(revision).encode()).hexdigest()
                queued += jobs.enqueue(
                    key, project_id, iid, refs.head_sha, retry_failed=False
                )
        except MergeRequestUnavailable:
            logger.info(
                "Skipping unavailable project %s during GitLab polling", project_id
            )
    if compatibility:
        for owner in sorted(owners):
            if stop.is_set():
                break
            queued += compatibility.queue_compatibility_scan(owner)
    return queued


def poll(
    source: PollingSource,
    jobs: ReviewJobRepository,
    stop: threading.Event,
    *,
    interval_seconds: int,
    project_ids: tuple[int, ...],
    compatibility: CompatibilityRepository | None = None,
    gitlab_url: str | None = None,
) -> None:
    """Scan immediately and wait the configured interval between scans."""
    while not stop.is_set():
        try:
            queued = poll_once(
                source,
                jobs,
                project_ids,
                stop,
                compatibility=compatibility,
                gitlab_url=gitlab_url,
            )
            if queued:
                logger.info("GitLab polling queued %s review jobs", queued)
        except RemoteRequestError as error:
            logger.warning("GitLab polling failed with HTTP %s", error.status_code)
        except Exception as error:
            logger.warning("GitLab polling failed (%s)", type(error).__name__)
        stop.wait(interval_seconds)
