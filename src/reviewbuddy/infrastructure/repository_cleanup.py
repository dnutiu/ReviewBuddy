"""Reclaim local Git caches for projects without recent merge requests."""

import fcntl
import logging
import re
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Event

import httpx

from ..application.ports import RemoteRequestError
from .git import merge_request_lock_path
from .gitlab import GitLabGateway

logger = logging.getLogger(__name__)


def _detach_idle_repository(data_dir: Path, project: Path, destination: Path) -> bool:
    """Move a cached clone out of use once all of its worktrees are idle."""
    cache = project.parent
    worktrees = cache / "worktrees" / project.name
    worktrees.mkdir(parents=True, exist_ok=True)
    with (worktrees / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False

        abandoned = []
        for path in worktrees.iterdir():
            match = re.fullmatch(
                r"mr-([1-9][0-9]*)(?:-compat-([1-9][0-9]*)-([1-9][0-9]*))?",
                path.name,
            )
            if match is None:
                continue
            lock_path = merge_request_lock_path(
                data_dir,
                cache.name,
                int(match[2] or project.name),
                int(match[3] or match[1]),
            )
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            # Reviews release the project lock during analysis but keep their MR lock.
            with lock_path.open("a") as mr_lock:
                try:
                    fcntl.flock(mr_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
            abandoned.append(path)

        for path in abandoned:
            shutil.rmtree(path)
        project.rename(destination)
        return True


def prune_cached_repositories(
    data_dir: Path, origin: str, gitlab: GitLabGateway, retention_days: int, stop: Event
) -> None:
    """Remove inactive clones for the configured GitLab instance."""
    cache = data_dir.resolve() / "repositories" / origin
    if not cache.is_dir():
        return
    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    entries = list(cache.iterdir())
    # Finish any deletions interrupted after a clone was moved out of use.
    for path in entries:
        if stop.is_set():
            return
        if re.fullmatch(r"\.pruned-[1-9][0-9]*", path.name):
            try:
                shutil.rmtree(path)
            except OSError as error:
                logger.warning(
                    "Could not remove detached repository %s (%s)",
                    path.name,
                    type(error).__name__,
                )

    for project in entries:
        if stop.is_set():
            return
        if (
            not re.fullmatch(r"[1-9][0-9]*", project.name)
            or project.is_symlink()
            or not (project / ".git").is_dir()
        ):
            continue
        project_id = int(project.name)
        destination = cache / f".pruned-{project_id}"
        try:
            if gitlab.has_recent_merge_request(project_id, cutoff) or stop.is_set():
                continue
            if _detach_idle_repository(data_dir, project, destination):
                shutil.rmtree(destination)
                logger.info(
                    "Removed inactive repository cache for project %s", project_id
                )
        except RemoteRequestError as error:
            logger.warning(
                "GitLab could not check repository %s for recent MRs (HTTP %s)",
                project_id,
                error.status_code,
            )
        except (httpx.RequestError, OSError, ValueError) as error:
            logger.warning(
                "Could not clean repository cache for project %s (%s)",
                project_id,
                type(error).__name__,
            )
