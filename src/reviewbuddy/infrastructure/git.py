"""Cache Git repositories and open isolated worktrees for reviews."""

import base64
import fcntl
import os
import re
import selectors
import shutil
import subprocess  # nosec B404
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

from ..application.ports import ReviewFailure
from ..config import ReviewConfig
from ..domain.merge_requests import DiffRefs, Project
from ..domain.reviews import MAX_FILE_PATCH_BYTES, FileDiff, Patch

# Capture the starting line numbers from a Git diff hunk header.
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


class GitError(ReviewFailure):
    """Report a Git operation failure in terms safe to share with the author."""

    pass


class OutputLimit(GitError):
    """Signal that a Git command produced more output than the review can use."""

    pass


def git(
    cwd: Path, *args: str, token: str | None = None, limit: int = 1024 * 1024
) -> bytes:
    """Run Git with a timeout and a maximum output size.

    Use a controlled environment and pass credentials to Git only when the
    caller supplies a token for a remote operation.
    """
    config = {
        "core.hooksPath": os.devnull,
        "credential.helper": "",
        "http.followRedirects": "false",
        "protocol.allow": "never",
        "protocol.https.allow": "always",
    }
    if token is not None:
        auth = base64.b64encode(f"oauth2:{token}".encode()).decode()
        config["http.extraHeader"] = f"Authorization: Basic {auth}"
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_COUNT": str(len(config)),
        "LC_ALL": "C",
    }
    for index, (key, value) in enumerate(config.items()):
        env[f"GIT_CONFIG_KEY_{index}"] = key
        env[f"GIT_CONFIG_VALUE_{index}"] = value

    deadline = time.monotonic() + 180
    # Resolve Git from the service's PATH and pass arguments directly as argv.
    with (
        subprocess.Popen(  # nosec B603, B607
            ["git", "--literal-pathspecs", *args],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        # Popen creates the stream when stdout is set to PIPE.
        assert process.stdout is not None  # nosec B101
        selector.register(process.stdout, selectors.EVENT_READ)
        output = bytearray()
        try:
            while selector.select(max(0, deadline - time.monotonic())):
                chunk = os.read(
                    process.stdout.fileno(), min(65536, limit + 1 - len(output))
                )
                if not chunk:
                    break
                output.extend(chunk)
                if len(output) > limit:
                    raise OutputLimit("Git output exceeded the review limit")
                if time.monotonic() >= deadline:
                    raise GitError("Git operation timed out")
            else:
                raise GitError("Git operation timed out")
            if process.wait(timeout=max(0.1, deadline - time.monotonic())) != 0:
                raise GitError(f"Git {args[0]} failed")
        except subprocess.TimeoutExpired:
            raise GitError("Git operation timed out") from None
        finally:
            if process.poll() is None:
                process.kill()
    return bytes(output)


def _read_hunks(file: FileDiff, patch: str) -> None:
    """Record the added and removed line numbers from the file's diff."""
    file.patch = patch
    old_line = new_line = 0
    in_hunk = False
    for line in patch.split("\n"):
        if hunk := HUNK.match(line):
            old_line, new_line = map(int, hunk.groups())
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            file.additions.add(new_line)
            new_line += 1
        elif in_hunk and line.startswith("-"):
            file.removals.add(old_line)
            old_line += 1
        elif in_hunk and line.startswith(" "):
            old_line += 1
            new_line += 1


def merge_request_lock_path(
    data_dir: Path, origin: str, project_id: int, iid: int
) -> Path:
    """Locate the worker lock for one merge request."""
    return data_dir / "merge-request-locks" / f"{origin}-{project_id}-{iid}.lock"


class GitCheckout:
    """Reuse a project's Git cache while giving each review its own directory."""

    def __init__(
        self,
        cache: Path,
        origin: str,
        gitlab_url: str,
        token: str,
        config: ReviewConfig,
        *,
        compatibility_owner: tuple[int, int] | None = None,
    ):
        """Set the cache location and GitLab connection details."""
        self.cache = cache.resolve() / origin
        self.gitlab_url = gitlab_url
        self.token = token
        self.config = config
        self.compatibility_owner = compatibility_owner

    def _repository_url(self, project: Project) -> str:
        """Build the clone URL from the configured host and the project path."""
        parts = project.path_with_namespace.split("/")
        if len(parts) < 2 or any(not part or part in {".", ".."} for part in parts):
            raise ValueError("Invalid GitLab project path")
        path = "/".join(quote(part, safe="") for part in parts)
        return f"{self.gitlab_url}/{path}.git"

    @contextmanager
    def checkout(
        self, project: Project, iid: int, refs: DiffRefs
    ) -> Iterator["GitRevision"]:
        """Fetch the merge request and open a worktree at the expected commit.

        Lock the shared project cache while updating refs and worktrees.
        Release the lock during the review and remove the worktree afterward.
        """
        url = self._repository_url(project)
        cache = self.cache
        project_path = cache / str(project.id)
        worktrees = cache / "worktrees" / str(project.id)
        worktrees.mkdir(parents=True, exist_ok=True)
        path = worktrees / f"mr-{iid}"
        if self.compatibility_owner is not None:
            owner_project, owner_iid = self.compatibility_owner
            path = worktrees / f"mr-{iid}-compat-{owner_project}-{owner_iid}"
        with (worktrees / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not project_path.exists():
                with tempfile.TemporaryDirectory(dir=cache, prefix="clone-") as temp:
                    git(
                        cache,
                        "clone",
                        "--no-checkout",
                        "--no-tags",
                        "--single-branch",
                        "--template=",
                        "--",
                        url,
                        temp,
                        token=self.token,
                    )
                    Path(temp).rename(project_path)

            ref = f"refs/reviewbuddy/mr-{iid}"
            git(
                project_path,
                "fetch",
                "--no-tags",
                "--no-recurse-submodules",
                "--no-auto-maintenance",
                "--",
                url,
                f"+refs/merge-requests/{iid}/head:{ref}",
                token=self.token,
            )
            if (
                git(project_path, "rev-parse", "--verify", ref).decode().strip()
                != refs.head_sha
            ):
                raise GitError("The merge request ref moved")
            git(project_path, "cat-file", "-e", f"{refs.base_sha}^{{commit}}")
            if path.exists():
                # The per-MR job lock makes a leftover worktree ours to reclaim.
                shutil.rmtree(path)
                git(project_path, "worktree", "prune", "--expire=now")
            git(
                project_path,
                "worktree",
                "add",
                "--detach",
                "--no-checkout",
                "--force",
                "--",
                str(path),
                refs.head_sha,
            )
            fcntl.flock(lock, fcntl.LOCK_UN)
            try:
                git(
                    path,
                    "checkout",
                    "--detach",
                    "--force",
                    "--no-recurse-submodules",
                    refs.head_sha,
                )
                yield GitRevision(path, refs, self.config)
            finally:
                fcntl.flock(lock, fcntl.LOCK_EX)
                git(project_path, "worktree", "remove", "--force", "--", str(path))


class GitRevision:
    """Read the changes and files for the exact revision under review."""

    def __init__(self, path: Path, refs: DiffRefs, config: ReviewConfig):
        """Store the worktree path, commit IDs, and review limits."""
        self.path = path
        self.refs = refs
        self.config = config
        self._changed_paths: dict[str, tuple[str, str]] | None = None

    def _changed_file_paths(self) -> dict[str, tuple[str, str]]:
        """Map each changed file's old and new path to its (old_path, new_path) pair."""
        if self._changed_paths is not None:
            return self._changed_paths
        options = ("--find-renames", "--no-ext-diff", "--no-textconv")
        raw = git(
            self.path,
            "diff",
            "--raw",
            "-z",
            *options,
            self.refs.base_sha,
            self.refs.head_sha,
            "--",
        )
        mapping: dict[str, tuple[str, str]] = {}
        fields = iter(raw.rstrip(b"\0").split(b"\0")) if raw else iter(())
        for entry in fields:
            _, _, _, _, status = entry.decode("ascii").split()
            raw_old = next(fields)
            raw_new = next(fields) if status.startswith(("R", "C")) else raw_old
            try:
                old_path = raw_old.decode()
                new_path = raw_new.decode()
            except UnicodeDecodeError:
                continue
            mapping[new_path] = (old_path, new_path)
            mapping.setdefault(old_path, (old_path, new_path))
        self._changed_paths = mapping
        return mapping

    def patch(
        self,
        *,
        max_files: int | None = None,
        max_patch_bytes: int | None = None,
        max_file_bytes: int | None = None,
        max_total_bytes: int | None = None,
    ) -> Patch:
        """Read changed files and their diffs within the review limits.

        When max_file_bytes is supplied, each individual file diff is capped at
        that size without a shared total byte cap so the caller can split large
        merge requests into multiple review parts. When max_total_bytes is also
        supplied, collection stops early once cumulative patch bytes exceed it.
        """
        patch = Patch()
        revs = (self.refs.base_sha, self.refs.head_sha)
        options = ("--find-renames", "--no-ext-diff", "--no-textconv")
        try:
            raw = git(self.path, "diff", "--raw", "-z", *options, *revs, "--")
        except OutputLimit:
            return Patch(
                limitations=["The changed-file list exceeded the review limit."]
            )

        fields = iter(raw.rstrip(b"\0").split(b"\0")) if raw else iter(())
        file_limit = (
            max_files
            if max_files is not None
            else (None if max_file_bytes is not None else self.config.max_files)
        )
        remaining = (
            None
            if max_file_bytes is not None and max_patch_bytes is None
            else (
                self.config.max_patch_bytes
                if max_patch_bytes is None
                else max_patch_bytes
            )
        )
        total_bytes = 0
        for index, entry in enumerate(fields):
            if max_total_bytes is not None and total_bytes > max_total_bytes:
                break
            if file_limit is not None and index >= file_limit:
                patch.limitations.append(
                    "Additional files exceeded the configured file limit."
                )
                break
            before, after, _, _, status = entry.decode("ascii").split()
            old_path = next(fields)
            new_path = next(fields) if status.startswith(("R", "C")) else old_path
            try:
                file = FileDiff(old_path.decode(), new_path.decode())
            except UnicodeDecodeError:
                patch.limitations.append(
                    "A changed path could not be decoded as UTF-8."
                )
                continue
            patch.files.append(file)
            if "160000" in (before[1:], after):
                patch.limitations.append(
                    f"Submodule contents are unavailable for {file.new_path}."
                )
                continue
            paths = [file.old_path]
            if file.new_path != file.old_path:
                paths.append(file.new_path)
            if remaining is not None and max_file_bytes is not None:
                diff_limit = min(remaining, max_file_bytes)
            elif max_file_bytes is not None:
                diff_limit = max_file_bytes
            else:
                assert remaining is not None  # nosec B101
                diff_limit = remaining
            try:
                data = git(
                    self.path,
                    "diff",
                    "--patch",
                    "--no-color",
                    *options,
                    *revs,
                    "--",
                    *paths,
                    limit=diff_limit,
                )
                # Git pathspecs also match descendants when a file becomes a directory.
                headers = sum(
                    line.startswith(b"diff --git ") for line in data.split(b"\n")
                )
                if headers != 1:
                    patch.limitations.append(f"Patch unavailable for {file.new_path}.")
                elif b"\x00" in data or any(
                    line.startswith(b"Binary files ") for line in data.split(b"\n")
                ):
                    patch.limitations.append(f"Binary change in {file.new_path}.")
                elif b"version https://git-lfs.github.com/spec/v1" in data:
                    patch.limitations.append(
                        f"Git LFS content is unavailable for {file.new_path}."
                    )
                else:
                    text = data.decode()
                    _read_hunks(file, text)
                    total_bytes += len(text.encode("utf-8"))
                    if remaining is not None:
                        remaining -= len(data)
            except OutputLimit:
                if max_file_bytes is not None and remaining is None:
                    patch.limitations.append(
                        f"Patch exceeded the 2 MB per-file limit for {file.new_path}."
                    )
                else:
                    patch.limitations.append(
                        f"Patch unavailable within the review limits for {file.new_path}."
                    )
            except UnicodeDecodeError:
                patch.limitations.append(
                    f"Patch unavailable within the review limits for {file.new_path}."
                )
        if not patch.files and not patch.limitations:
            patch.limitations.append("The merge request has no file changes.")
        return patch

    def read_file(
        self, path: str, revision: str, start_line: int, line_count: int
    ) -> str:
        """Read up to 200 lines of a tracked text file from base or head."""
        if (
            revision not in {"base", "head"}
            or start_line < 1
            or not 1 <= line_count <= 200
        ):
            return "Use revision base or head, start_line >= 1, and 1 to 200 lines."
        if (
            not path
            or "\x00" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            return "Use a repository-relative tracked file path."
        sha = self.refs.base_sha if revision == "base" else self.refs.head_sha
        try:
            entry = git(
                self.path, "ls-tree", "-z", "--full-tree", sha, "--", path, limit=8192
            )
            if not entry or entry.count(b"\0") != 1:
                return "No tracked file at that path in this revision."
            metadata, name = entry[:-1].split(b"\t", 1)
            mode, kind, oid = metadata.split()
            if (
                name != path.encode()
                or kind != b"blob"
                or mode not in {b"100644", b"100755"}
            ):
                return "This path is unavailable as a regular tracked file."
            data = git(self.path, "cat-file", "blob", oid.decode(), limit=256 * 1024)
            if b"\x00" in data:
                return "This file is binary."
            lines = data.decode().split("\n")
            content = "\n".join(
                f"{number}: {line}"
                for number, line in enumerate(
                    lines[start_line - 1 : start_line - 1 + line_count], start_line
                )
            )
            if len(content) > 16000:
                return content[:16000] + "\n[Output truncated. Request fewer lines.]"
            return content or "The requested lines are outside the file."
        except GitError, UnicodeError:
            return "This file could not be read as UTF-8 within the file size limit."

    def read_patch(self, path: str, start_hunk: int = 1, hunk_count: int = 5) -> str:
        """Read up to 20 diff hunks for a changed file in this revision."""
        if start_hunk < 1 or not 1 <= hunk_count <= 20:
            return "Use start_hunk >= 1 and 1 to 20 hunks."
        if (
            not path
            or "\x00" in path
            or any(part in {"", ".", ".."} for part in path.split("/"))
        ):
            return "Use a repository-relative tracked file path."
        options = ("--find-renames", "--no-ext-diff", "--no-textconv")
        try:
            changed = self._changed_file_paths()
        except GitError:
            return "This file's patch is unavailable."
        pair = changed.get(path)
        if pair is None:
            return "No diff found for that path in this revision."
        old_path, new_path = pair
        paths = [old_path] if old_path == new_path else [old_path, new_path]
        try:
            data = git(
                self.path,
                "diff",
                "--patch",
                "--no-color",
                *options,
                self.refs.base_sha,
                self.refs.head_sha,
                "--",
                *paths,
                limit=MAX_FILE_PATCH_BYTES,
            )
        except OutputLimit:
            return "This file's patch exceeds the 2 MB per-file size limit."
        except GitError:
            return "This file's patch is unavailable."
        if not data:
            return "No diff found for that path in this revision."
        if sum(line.startswith(b"diff --git ") for line in data.split(b"\n")) != 1:
            return "This file's patch is unavailable."
        if b"\x00" in data or any(
            line.startswith(b"Binary files ") for line in data.split(b"\n")
        ):
            return "This file is binary."
        try:
            text = data.decode()
        except UnicodeDecodeError:
            return "This file's patch could not be decoded as UTF-8."

        lines = text.split("\n")
        hunk_starts = [index for index, line in enumerate(lines) if HUNK.match(line)]
        if not hunk_starts:
            return text[:16000]
        total_hunks = len(hunk_starts)
        if start_hunk > total_hunks:
            return (
                f"The requested hunk is outside the patch ({total_hunks} hunks total)."
            )
        header = "\n".join(lines[: hunk_starts[0]])
        end_index = min(start_hunk - 1 + hunk_count, total_hunks)
        selected = [
            "\n".join(
                lines[
                    hunk_starts[position] : (
                        hunk_starts[position + 1]
                        if position + 1 < total_hunks
                        else len(lines)
                    )
                ]
            )
            for position in range(start_hunk - 1, end_index)
        ]
        content = (
            f"[Hunks {start_hunk}-{end_index} of {total_hunks}]\n"
            + header
            + "\n"
            + "\n".join(selected)
        )
        if len(content) > 16000:
            return content[:16000] + "\n[Output truncated. Request fewer hunks.]"
        return content

    def list_files(self, prefix: str = "", offset: int = 0) -> str:
        """List up to 100 tracked paths under a directory at the MR head."""
        prefix = prefix.rstrip("/")
        if (
            offset < 0
            or "\x00" in prefix
            or any(part in {".", ".."} for part in prefix.split("/"))
        ):
            return "Use a repository-relative directory and a nonnegative offset."
        paths = [prefix] if prefix else []
        try:
            output = git(
                self.path,
                "ls-tree",
                "-r",
                "-z",
                "--name-only",
                self.refs.head_sha,
                "--",
                *paths,
            )
        except GitError:
            return "Directory listing unavailable. Use a narrower prefix."
        names = (
            output.decode(errors="replace").rstrip("\0").split("\0") if output else []
        )
        return "\n".join(names[offset : offset + 100])[:12000] or "No matching paths."
