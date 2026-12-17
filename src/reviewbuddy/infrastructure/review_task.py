"""Run a review or publish a failure comment in a worker process."""

import fcntl
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import SecretStr

from ..application.compatibility import ReviewCompatibility
from ..application.ports import RemoteRequestError, ReviewFailure
from ..application.repositories import Job
from ..application.review import ReviewMergeRequest, report_review_failure
from ..application.worker import JobFailure, TaskResult
from ..config import Settings
from ..domain.reviews import MAX_REVIEW_PARTS, part_patch_bytes
from .git import GitCheckout, merge_request_lock_path
from .gitlab import GitLabGateway
from .langchain_engine import LangChainReviewEngine
from .llm_models import effective_context_tokens
from .sqlite import SqliteProjectMemoryRepository, SqliteReviewRepository

# Record unexpected worker errors with the affected merge request.
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReviewTask:
    """Carry the settings and database paths needed by a worker process."""

    settings: Settings
    data_dir: Path
    origin: str
    plans: SqliteReviewRepository
    memory: SqliteProjectMemoryRepository
    gitlab_token: SecretStr
    model_api_key: SecretStr | None

    def __call__(self, job: Job) -> TaskResult:
        """Run the job and return a safe explanation if it fails."""
        try:
            self._run(job)
        except ReviewFailure as error:
            if not error.retryable:
                return JobFailure(str(error), retryable=False)
            return str(error)
        except RemoteRequestError as error:
            logger.error(
                "Project %s MR !%s at %.12s GitLab request failed with HTTP %s",
                job.project_id,
                job.iid,
                job.head,
                error.status_code,
            )
            return f"GitLab returned HTTP {error.status_code}."
        except httpx.TimeoutException:
            return "A request to GitLab timed out."
        except httpx.RequestError:
            return "The worker could not connect to GitLab."
        except sqlite3.Error:
            logger.exception(
                "Project %s MR !%s at %.12s hit a SQLite error",
                job.project_id,
                job.iid,
                job.head,
            )
            return "SQLite could not read or persist the review state."
        except Exception as error:
            logger.exception(
                "Project %s MR !%s at %.12s hit an unexpected error (%s)",
                job.project_id,
                job.iid,
                job.head,
                type(error).__name__,
            )
            return "The review worker encountered an unexpected error. See the ReviewBuddy logs."
        return None

    def _run(self, job: Job) -> None:
        """Take the merge request lock before processing the job."""
        lock_path = merge_request_lock_path(
            self.data_dir, self.origin, job.project_id, job.iid
        )
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            try:
                # A child can outlive a coordinator that was killed abruptly.
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ReviewFailure(
                    "Another worker is still reviewing this merge request."
                ) from None
            self._review_or_comment(job)

    def _review_or_comment(self, job: Job) -> None:
        """Open a GitLab connection and review the code or report a prior failure."""
        config = self.settings.review
        url = self.settings.gitlab.url
        token = self.gitlab_token.get_secret_value()
        gitlab = GitLabGateway(url, token)
        try:
            if job.failure_reason is not None and not job.compatibility:
                report_review_failure(
                    gitlab, self.plans, self.origin, job, job.failure_reason
                )
                return
            owner = (job.project_id, job.iid)
            checkout = GitCheckout(
                self.data_dir / "repositories",
                self.origin,
                url,
                token,
                config,
                compatibility_owner=owner if job.compatibility else None,
            )
            engine = LangChainReviewEngine(
                self.settings,
                self.model_api_key.get_secret_value() if self.model_api_key else None,
                retrying=job.attempts > 1,
            )
            if job.compatibility:
                ReviewCompatibility(
                    gateway=gitlab,
                    repository=self.plans,
                    checkout=checkout,
                    engine=engine,
                    gitlab_url=url,
                    allowed_project_groups=config.compatibility.allowed_project_groups,
                    max_files=config.max_files,
                    max_patch_bytes=config.max_patch_bytes,
                ).run(owner, job.failure_reason)
                return
            ReviewMergeRequest(
                merge_requests=gitlab,
                checkout=checkout,
                engine=engine,
                plans=self.plans,
                memory=self.memory,
                origin=self.origin,
                auto_approve=config.auto_approve,
                part_bytes=part_patch_bytes(
                    effective_context_tokens(self.settings.model),
                    config.max_patch_bytes,
                ),
                max_files=config.max_files * MAX_REVIEW_PARTS,
            ).run(job)
        finally:
            gitlab.close()
