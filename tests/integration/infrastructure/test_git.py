"""Exercise diff parsing, source tools, and checkout against real Git repositories."""

from dataclasses import replace
from pathlib import Path

import pytest

from reviewbuddy.config import ReviewConfig
from reviewbuddy.domain.merge_requests import DiffRefs
from reviewbuddy.infrastructure import git as adapter
from reviewbuddy.infrastructure.git import GitCheckout, GitError, GitRevision, git


def commit(path: Path, message: str) -> str:
    git(path, "add", "--all")
    git(
        path,
        "-c",
        "user.name=ReviewBuddy Test",
        "-c",
        "user.email=test@example.test",
        "commit",
        "--no-gpg-sign",
        "-m",
        message,
    )
    return git(path, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def repository(tmp_path):
    path = tmp_path / "source"
    path.mkdir()
    git(path, "init", "--initial-branch=main", "--template=")

    lines = [f"line {number:02d}\n" for number in range(1, 21)]
    original = path / "original.txt"
    original.write_text("".join(lines))
    base = commit(path, "Base")

    original.rename(path / "renamed.txt")
    lines[7] = "changed line 08\n"
    (path / "renamed.txt").write_text("".join(lines))
    (path / "docs").mkdir()
    (path / "docs" / "notes.txt").write_text("New notes\n")
    (path / "image.bin").write_bytes(b"\x00\x01\x02")
    (path / "link").symlink_to("renamed.txt")
    head = commit(path, "Change")

    return path, DiffRefs(base, base, head)


def test_git_diff_maps_renamed_paths_and_only_changed_lines(repository):
    path, refs = repository
    patch = GitRevision(path, refs, ReviewConfig()).patch()
    files = {file.new_path: file for file in patch.files}

    renamed = files["renamed.txt"]
    assert renamed.old_path == "original.txt"
    assert renamed.additions == renamed.removals == {8}
    assert "-line 08\n+changed line 08\n" in renamed.patch
    assert files["docs/notes.txt"].additions == {1}
    assert files["docs/notes.txt"].removals == set()
    assert files["image.bin"].patch == ""
    assert patch.limitations == ["Binary change in image.bin."]


def test_git_diff_reports_files_omitted_at_the_file_limit(repository):
    path, refs = repository

    patch = GitRevision(path, refs, ReviewConfig(max_files=1)).patch()

    assert len(patch.files) == 1
    assert patch.limitations == ["Additional files exceeded the configured file limit."]


def test_git_diff_reports_a_patch_that_exceeds_the_byte_budget(repository):
    path, refs = repository
    (path / "large.txt").write_text("A" * 2500 + "\n")
    refs = replace(refs, head_sha=commit(path, "Large addition"))

    patch = GitRevision(path, refs, ReviewConfig(max_patch_bytes=2000)).patch()

    assert (
        "Patch unavailable within the review limits for large.txt." in patch.limitations
    )
    large = next(file for file in patch.files if file.new_path == "large.txt")
    assert large.patch == ""
    assert large.additions == set()
    assert any(file.patch for file in patch.files)


def test_source_reads_the_requested_commit_and_only_regular_text_files(repository):
    path, refs = repository
    source = GitRevision(path, refs, ReviewConfig())
    (path / "renamed.txt").write_text("Worktree edit\n")

    assert source.read_file("original.txt", "base", 8, 2) == "8: line 08\n9: line 09"
    assert source.read_file("renamed.txt", "head", 8, 1) == "8: changed line 08"
    assert (
        source.read_file("original.txt", "head", 1, 1)
        == "No tracked file at that path in this revision."
    )
    assert source.read_file("image.bin", "head", 1, 1) == "This file is binary."
    assert (
        source.read_file("link", "head", 1, 1)
        == "This path is unavailable as a regular tracked file."
    )
    assert source.list_files("docs/") == "docs/notes.txt"
    assert source.list_files("docs/", offset=1) == "No matching paths."
    hunk_view = source.read_patch("renamed.txt", start_hunk=1, hunk_count=5)
    assert "[Hunks 1-1 of 1]" in hunk_view
    assert "rename from original.txt" in hunk_view
    assert "-line 08" in hunk_view
    assert "+changed line 08" in hunk_view
    assert source.read_patch("original.txt", start_hunk=1, hunk_count=5) == hunk_view
    assert (
        source.read_patch("docs")
        == "No diff found for that path in this revision."
    )
    assert (
        source.read_patch("renamed.txt", start_hunk=2)
        == "The requested hunk is outside the patch (1 hunks total)."
    )
    assert source.read_patch("image.bin") == "This file is binary."
    assert (
        source.read_patch("../escape.txt")
        == "Use a repository-relative tracked file path."
    )


def test_git_diff_with_per_file_cap_skips_only_oversized_file(repository):
    path, refs = repository
    (path / "huge.txt").write_text("Z" * 2500 + "\n")
    (path / "z_small.txt").write_text("small change\n")
    refs = replace(refs, head_sha=commit(path, "Huge and small"))

    patch = GitRevision(
        path, refs, ReviewConfig(max_files=1, max_patch_bytes=2000)
    ).patch(max_file_bytes=2000)

    assert "Patch exceeded the 2 MB per-file limit for huge.txt." in patch.limitations
    files = {file.new_path: file for file in patch.files}
    assert files["huge.txt"].patch == ""
    assert "+small change" in files["z_small.txt"].patch
    assert "+changed line 08" in files["renamed.txt"].patch


def test_git_diff_stops_early_when_cumulative_bytes_exceed_max_total_bytes(repository):
    path, refs = repository
    for index in range(5):
        (path / f"file_{index}.txt").write_text("X" * 1000 + "\n")
    refs = replace(refs, head_sha=commit(path, "Several large files"))

    patch = GitRevision(path, refs, ReviewConfig()).patch(
        max_file_bytes=2000, max_total_bytes=1500
    )

    non_empty = [file for file in patch.files if file.patch]
    assert sum(len(file.patch.encode("utf-8")) for file in non_empty) > 1500
    assert "file_2.txt" not in {file.new_path for file in patch.files}
    assert "file_4.txt" not in {file.new_path for file in patch.files}


@pytest.fixture
def local_checkout(tmp_path, repository, merge_request, monkeypatch):
    remote, refs = repository
    git(
        remote,
        "update-ref",
        f"refs/merge-requests/{merge_request.iid}/head",
        refs.head_sha,
    )

    def local_remote(cwd: Path, *args: str, **kwargs):
        # Substitute the local repository only for the two network operations.
        if args[0] in {"clone", "fetch"}:
            command = (
                str(remote) if arg.endswith("/org/project.git") else arg for arg in args
            )
            return git(cwd, "-c", "protocol.file.allow=always", *command, **kwargs)
        return git(cwd, *args, **kwargs)

    monkeypatch.setattr(adapter, "git", local_remote)
    checkout = GitCheckout(
        tmp_path / "cache",
        "test-origin",
        "https://gitlab.example.test",
        "fake",
        ReviewConfig(),
    )
    return checkout, refs


def test_checkout_removes_worktree_even_if_review_fails(
    local_checkout, project, merge_request
):
    checkout, refs = local_checkout

    with pytest.raises(RuntimeError, match="Review interrupted"):
        with checkout.checkout(project, merge_request.iid, refs) as source:
            path = source.path
            assert git(path, "rev-parse", "HEAD").decode().strip() == refs.head_sha
            raise RuntimeError("Review interrupted")

    assert not path.exists()
    assert str(path).encode() not in git(
        checkout.cache / str(project.id), "worktree", "list", "--porcelain"
    )
    with checkout.checkout(project, merge_request.iid, refs) as source:
        assert source.read_file("renamed.txt", "head", 8, 1) == "8: changed line 08"


def test_checkout_rejects_an_mr_ref_that_has_moved(
    local_checkout, project, merge_request
):
    checkout, refs = local_checkout

    with pytest.raises(GitError, match="merge request ref moved"):
        with checkout.checkout(
            project, merge_request.iid, replace(refs, head_sha=refs.base_sha)
        ):
            pytest.fail("A worktree was opened for the wrong commit")

    assert not (
        checkout.cache / "worktrees" / str(project.id) / f"mr-{merge_request.iid}"
    ).exists()
