"""Exercise linked reviews through Git, the queue, and both discovery modes."""

import json
from contextlib import asynccontextmanager
from dataclasses import replace
from threading import Event
from unittest.mock import Mock, call

import pytest
from starlette.testclient import TestClient

from reviewbuddy.application.compatibility import ReviewCompatibility
from reviewbuddy.application.polling import poll_once
from reviewbuddy.application.ports import RemoteRequestError, ReviewFailure
from reviewbuddy.domain.compatibility import (
    CompatibilityFinding,
    CompatibilityResult,
    Evidence,
)
from reviewbuddy.domain.merge_requests import DiffRefs, Project
from reviewbuddy.infrastructure import git as git_adapter
from reviewbuddy.infrastructure import langchain_engine
from reviewbuddy.infrastructure.git import GitCheckout, git
from reviewbuddy.infrastructure.review_task import ReviewTask
from reviewbuddy.infrastructure.schemas import (
    CompatibilityResponse,
    ContractItem,
    MemberContractResponse,
)
from reviewbuddy.infrastructure.sqlite import (
    SqliteProjectMemoryRepository,
    SqliteReviewRepository,
)
from reviewbuddy.interfaces.web import create_web_app


OWNER = (42, 3)
COMPANION = (84, 7)
GITLAB_URL = "https://gitlab.example.test"


def commit(path, message):
    git(path, "add", "--all")
    git(
        path,
        "-c",
        "user.name=ReviewBuddy",
        "-c",
        "user.email=test@example.test",
        "commit",
        "--no-gpg-sign",
        "-m",
        message,
    )
    return git(path, "rev-parse", "HEAD").decode().strip()


@pytest.fixture
def group(tmp_path, merge_request, make_settings, monkeypatch):
    projects = {
        42: Project(42, "org/frontend", 7),
        84: Project(84, "org/backend", 7),
    }
    requests = {}
    paths = {}
    for (project_id, iid), text in (
        (OWNER, "const id = response.userId;\n"),
        (COMPANION, "return { id: user.id };\n"),
    ):
        project = projects[project_id]
        path = tmp_path / str(project_id)
        path.mkdir()
        git(path, "init", "--initial-branch=main", "--template=")
        (path / "contract.txt").write_text("old contract\n")
        base = commit(path, "Base")
        (path / "contract.txt").write_text(text)
        head = commit(path, "Change")
        git(path, "update-ref", f"refs/merge-requests/{iid}/head", head)
        description = f"Works with the [backend changes]({GITLAB_URL}/org/backend/-/merge_requests/7)."
        requests[project_id, iid] = replace(
            merge_request,
            iid=iid,
            target_project_id=project_id,
            sha=head,
            diff_refs=DiffRefs(base, base, head),
            description=description if project_id == 42 else None,
        )
        paths[f"https://gitlab.example.test/{project.path_with_namespace}.git"] = path

    def local_remote(cwd, *args, **kwargs):
        if args[0] in {"clone", "fetch"}:
            args = tuple(str(paths[arg]) if arg in paths else arg for arg in args)
            return git(cwd, "-c", "protocol.file.allow=always", *args, **kwargs)
        return git(cwd, *args, **kwargs)

    monkeypatch.setattr(git_adapter, "git", local_remote)
    gateway = Mock()
    gateway.merge_request.side_effect = lambda *identity: requests[identity]
    gateway.project.side_effect = projects.__getitem__
    gateway.project_id_by_path.return_value = 84
    gateway.open_merge_request_iids.return_value = [3]
    repository = SqliteReviewRepository(tmp_path / "jobs.sqlite3")
    settings = make_settings(
        review={
            "compatibility": {
                "allowed_project_groups": [[42, 84, 105, 117, 129], [210, 225]],
            }
        }
    )
    checkout = GitCheckout(
        tmp_path / "repositories",
        "test-origin",
        settings.gitlab.url,
        "fake",
        settings.review,
        compatibility_owner=OWNER,
    )
    return gateway, requests, repository, checkout, settings


def workflow(group, engine, *, allowed_groups=None, max_files=60):
    gateway, _, repository, checkout, settings = group
    if allowed_groups is None:
        allowed_groups = settings.review.compatibility.allowed_project_groups
    return ReviewCompatibility(
        gateway,
        repository,
        checkout,
        engine,
        gitlab_url=GITLAB_URL,
        allowed_project_groups=allowed_groups,
        max_files=max_files,
        max_patch_bytes=120_000,
    )


def test_review_compares_pinned_repositories_and_publishes_verified_evidence(
    group, monkeypatch, tmp_path, secrets
):
    gateway, requests, repository, checkout, settings = group
    agents = []

    def make_agent(**kwargs):
        agent = Mock()
        agents.append((kwargs["name"], agent))

        def invoke(state, **_):
            payload = state["messages"][0]["content"]
            if kwargs["output_schema"] is MemberContractResponse:
                member_data = json.loads(payload.split("\n\n", 1)[1])
                read_file, list_files, read_patch = kwargs["tools"]
                assert (
                    kwargs["tool_call_limit"]
                    == settings.review.workflow.compatibility_extract_tool_calls
                )
                if member_data["member"] == 1:
                    assert member_data["diff_refs"]["head_sha"] == requests[OWNER].sha
                    assert "response.userId" in member_data["files"][0]["patch"]
                    assert "contract.txt" in list_files.invoke({})
                    assert "response.userId" in read_file.invoke(
                        {
                            "path": "contract.txt",
                            "revision": "head",
                            "start_line": 1,
                            "line_count": 1,
                        }
                    )
                    assert "response.userId" in read_patch.invoke(
                        {"path": "contract.txt"}
                    )
                    item = ContractItem(
                        kind="payload",
                        role="consumer",
                        identifier="response.userId",
                        summary="Reads userId from response",
                        revision="head",
                        path="contract.txt",
                        line=1,
                    )
                else:
                    assert (
                        member_data["diff_refs"]["head_sha"] == requests[COMPANION].sha
                    )
                    assert "return { id:" in member_data["files"][0]["patch"]
                    assert "contract.txt" in list_files.invoke({})
                    assert "return { id:" in read_file.invoke(
                        {
                            "path": "contract.txt",
                            "revision": "head",
                            "start_line": 1,
                            "line_count": 1,
                        }
                    )
                    item = ContractItem(
                        kind="payload",
                        role="producer",
                        identifier="id",
                        summary="Returns id field",
                        revision="head",
                        path="contract.txt",
                        line=1,
                    )
                return {
                    "structured_response": MemberContractResponse(
                        summary="Extracted", contracts=[item], incomplete=False
                    ),
                    "messages": [],
                }

            frontend, backend = json.loads(payload.split("\n\n", 1)[1])
            assert frontend["diff_refs"]["head_sha"] == requests[OWNER].sha
            assert backend["diff_refs"]["head_sha"] == requests[COMPANION].sha
            assert frontend["extracted_contracts"]["contracts"][0]["identifier"] == (
                "response.userId"
            )
            assert backend["extracted_contracts"]["contracts"][0]["identifier"] == "id"
            read_file, list_files, read_patch = kwargs["tools"]
            assert "backend!7" in list_files.invoke({"member": 2})
            assert "return { id:" in read_file.invoke(
                {
                    "member": 2,
                    "path": "contract.txt",
                    "revision": "head",
                    "start_line": 1,
                    "line_count": 1,
                }
            )
            assert "return { id:" in read_patch.invoke(
                {"member": 2, "path": "contract.txt"}
            )
            assert kwargs["tool_call_limit"] == settings.review.max_tool_calls
            finding = {
                "title": "User ID field mismatch",
                "impact": "The caller reads an undefined user ID.",
                "remediation": "Use the same payload key.",
                "evidence": [
                    {
                        "member": member,
                        "revision": "head",
                        "path": "contract.txt",
                        "line": 1,
                    }
                    for member in (1, 2)
                ],
            }
            response = CompatibilityResponse.model_validate(
                {"incomplete": False, "findings": [finding]}
            )
            return {"structured_response": response, "messages": []}

        agent.invoke.side_effect = invoke
        return agent

    monkeypatch.setattr(langchain_engine, "create_review_agent", make_agent)
    monkeypatch.setattr(langchain_engine, "build_model", Mock())
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.review_task.GitLabGateway", lambda *args: gateway
    )
    task = ReviewTask(
        settings=settings,
        data_dir=tmp_path,
        origin="test-origin",
        plans=repository,
        memory=SqliteProjectMemoryRepository(tmp_path / "memory.sqlite3"),
        gitlab_token=secrets.gitlab_token,
        model_api_key=secrets.openai_api_key,
    )
    ordinary = GitCheckout(
        checkout.cache.parent,
        "test-origin",
        settings.gitlab.url,
        "fake",
        settings.review,
    )
    with ordinary.checkout(gateway.project(42), 3, requests[OWNER].diff_refs) as source:
        repository.queue_compatibility_scan(OWNER)
        job = repository.claim(max_per_project=1)
        assert task(job) is None
        assert source.path.is_dir()
        assert task(job) is None
    assert len(agents) == 3
    project, iid, body = gateway.upsert_compatibility_note.call_args.args
    assert (project, iid) == OWNER
    assert "User ID field mismatch" in body
    assert all(request.sha in body for request in requests.values())
    assert body.count("contract\\.txt line 1") == 2
    assert repository.compatibility_owners(COMPANION) == {OWNER}
    gateway.approve.assert_not_called()


def test_single_stage_compatibility_mode_compares_full_diffs_in_one_agent_call(
    group, monkeypatch, tmp_path, secrets, make_settings
):
    gateway, requests, repository, checkout, _ = group
    settings = make_settings(
        review={
            "compatibility": {
                "allowed_project_groups": [[42, 84, 105, 117, 129], [210, 225]],
            },
            "workflow": {"compatibility_two_stage": False},
        }
    )
    agents = []

    def make_agent(**kwargs):
        agent = Mock()
        agents.append(agent)

        def invoke(state, **_):
            payload = state["messages"][0]["content"]
            frontend, backend = json.loads(payload)
            assert "response.userId" in frontend["files"][0]["patch"]
            assert "return { id:" in backend["files"][0]["patch"]
            read_file, list_files = kwargs["tools"]
            assert "backend!7" in list_files.invoke({"member": 2})
            assert "return { id:" in read_file.invoke(
                {
                    "member": 2,
                    "path": "contract.txt",
                    "revision": "head",
                    "start_line": 1,
                    "line_count": 1,
                }
            )
            finding = {
                "title": "User ID field mismatch",
                "impact": "The caller reads an undefined user ID.",
                "remediation": "Use the same payload key.",
                "evidence": [
                    {
                        "member": member,
                        "revision": "head",
                        "path": "contract.txt",
                        "line": 1,
                    }
                    for member in (1, 2)
                ],
            }
            response = CompatibilityResponse.model_validate(
                {"incomplete": False, "findings": [finding]}
            )
            return {"structured_response": response, "messages": []}

        agent.invoke.side_effect = invoke
        return agent

    monkeypatch.setattr(langchain_engine, "create_review_agent", make_agent)
    monkeypatch.setattr(langchain_engine, "build_model", Mock())
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.review_task.GitLabGateway", lambda *args: gateway
    )
    task = ReviewTask(
        settings=settings,
        data_dir=tmp_path,
        origin="test-origin",
        plans=repository,
        memory=SqliteProjectMemoryRepository(tmp_path / "memory.sqlite3"),
        gitlab_token=secrets.gitlab_token,
        model_api_key=secrets.openai_api_key,
    )
    repository.queue_compatibility_scan(OWNER)
    job = repository.claim(max_per_project=1)
    assert task(job) is None
    assert len(agents) == 1
    assert (
        "User ID field mismatch" in gateway.upsert_compatibility_note.call_args.args[-1]
    )


@pytest.mark.parametrize(
    "max_files, status", [(60, "No compatibility findings"), (1, "Incomplete")]
)
def test_review_reports_clean_and_limited_coverage(group, max_files, status):
    gateway, _, _, _, _ = group
    engine = Mock()
    engine.review_compatibility.return_value = CompatibilityResult([], False)
    workflow(group, engine, max_files=max_files).run(OWNER)
    assert f"**{status}**" in gateway.upsert_compatibility_note.call_args.args[-1]


@pytest.mark.parametrize(
    "evidence",
    [Evidence(1, "head", "contract.txt", 1), Evidence(2, "head", "missing.txt", 1)],
)
def test_report_requires_verified_evidence_from_two_mrs(group, evidence):
    gateway, _, _, _, _ = group
    engine = Mock()
    finding = CompatibilityFinding(
        "Unverified mismatch",
        "The caller reads an undefined user ID.",
        "Use the same payload key.",
        [Evidence(1, "head", "contract.txt", 1), evidence],
    )
    engine.review_compatibility.return_value = CompatibilityResult([finding], False)

    workflow(group, engine).run(OWNER)

    body = gateway.upsert_compatibility_note.call_args.args[-1]
    assert "**Incomplete**" in body
    assert "could not be verified against both revisions" in body
    assert "Unverified mismatch" not in body


def test_denied_companion_is_not_fetched_or_sent_to_the_model(group):
    gateway, _, repository, _, _ = group
    engine = Mock()
    overlapping_groups = frozenset({frozenset({42, 105}), frozenset({84, 105})})
    workflow(group, engine, allowed_groups=overlapping_groups).run(OWNER)
    assert gateway.merge_request.call_args_list == [call(*OWNER), call(*OWNER)]
    engine.review_compatibility.assert_not_called()
    assert not repository.compatibility_owners(COMPANION)
    body = gateway.upsert_compatibility_note.call_args.args[-1]
    assert "Unavailable reference" in body


def test_either_project_in_a_group_can_host_the_report(group):
    gateway, requests, repository, _, _ = group
    requests[COMPANION] = replace(
        requests[COMPANION], description="Works with frontend!3."
    )
    gateway.project_id_by_path.return_value = OWNER[0]
    engine = Mock()
    engine.review_compatibility.return_value = CompatibilityResult([], False)

    workflow(group, engine).run(COMPANION)

    engine.review_compatibility.assert_called_once()
    assert gateway.upsert_compatibility_note.call_args.args[:2] == COMPANION
    assert repository.compatibility_owners(OWNER) == {COMPANION}


def test_changed_group_discards_stale_results_and_retries_publication(group):
    gateway, requests, repository, _, _ = group
    engine = Mock()

    def move_target(sources):
        requests[COMPANION] = replace(requests[COMPANION], target_branch="release")
        return CompatibilityResult([], False)

    engine.review_compatibility.side_effect = move_target
    runner = workflow(group, engine)
    with pytest.raises(ReviewFailure, match="changed during compatibility review"):
        runner.run(OWNER)
    gateway.upsert_compatibility_note.assert_not_called()

    gateway.upsert_compatibility_note.side_effect = RemoteRequestError(503)
    with pytest.raises(RemoteRequestError):
        runner.run(OWNER)
    assert not repository.compatibility_report(OWNER).published

    recovered = SqliteReviewRepository(repository.path)
    runner.repository = recovered
    gateway.upsert_compatibility_note.side_effect = None
    gateway.upsert_compatibility_note.reset_mock()
    runner.run(OWNER)
    assert recovered.compatibility_report(OWNER).published
    assert engine.review_compatibility.call_count == 2
    gateway.upsert_compatibility_note.assert_called_once()

    requests[OWNER] = replace(requests[OWNER], description="Feature overview")
    runner.run(OWNER)
    assert "inactive" in gateway.upsert_compatibility_note.call_args.args[-1]
    assert not recovered.compatibility_owners(COMPANION)


def test_refresh_replaces_a_report_after_a_companion_push_during_publication(
    group, tmp_path
):
    gateway, requests, _, _, _ = group
    engine = Mock()
    engine.review_compatibility.return_value = CompatibilityResult([], False)
    runner = workflow(group, engine)
    old_head = requests[COMPANION].sha

    def push_during_first_write(*args):
        remote = tmp_path / "84"
        (remote / "contract.txt").write_text("return { userId: user.id };\n")
        head = commit(remote, "Fix the contract before GitLab accepts the note")
        git(remote, "update-ref", "refs/merge-requests/7/head", head)
        old = requests[COMPANION]
        requests[COMPANION] = replace(
            old, sha=head, diff_refs=replace(old.diff_refs, head_sha=head)
        )

    gateway.upsert_compatibility_note.side_effect = push_during_first_write
    runner.run(OWNER)
    first_report = gateway.upsert_compatibility_note.call_args.args[-1]
    new_head = requests[COMPANION].sha
    assert old_head in first_report
    assert new_head not in first_report

    gateway.upsert_compatibility_note.side_effect = None
    runner.run(OWNER)
    assert engine.review_compatibility.call_count == 2
    latest = gateway.upsert_compatibility_note.call_args.args
    assert latest[:2] == OWNER
    assert new_head in latest[-1]
    assert old_head not in latest[-1]


def test_failure_report_allows_next_refresh_to_review_the_same_revision(group):
    gateway, _, _, _, _ = group
    engine = Mock()
    engine.review_compatibility.return_value = CompatibilityResult([], False)
    runner = workflow(group, engine)

    runner.run(OWNER, failure_reason="The model provider timed out.")
    engine.review_compatibility.assert_not_called()
    body = gateway.upsert_compatibility_note.call_args.args[-1]
    assert "**Incomplete**" in body

    runner.run(OWNER)
    engine.review_compatibility.assert_called_once()
    body = gateway.upsert_compatibility_note.call_args.args[-1]
    assert "**No compatibility findings**" in body


@pytest.mark.parametrize("same_project", [True, False])
def test_discovery_refreshes_owner_after_companion_only_event(
    group, same_project, tmp_path
):
    gateway, requests, repository, _, _ = group
    companion = COMPANION
    if same_project:
        companion = (OWNER[0], COMPANION[1])
        requests[companion] = replace(requests[COMPANION], target_project_id=OWNER[0])
        requests[OWNER] = replace(requests[OWNER], description="Works with !7.")
    engine = Mock()
    engine.review_compatibility.return_value = CompatibilityResult([], False)
    runner = workflow(group, engine)
    remote = tmp_path / str(companion[0])
    ref = "refs/merge-requests/7/head"
    if same_project:
        git(
            remote,
            "-c",
            "protocol.file.allow=always",
            "fetch",
            str(tmp_path / "84"),
            f"{ref}:{ref}",
        )

    def drain():
        while job := repository.claim(max_per_project=1):
            if job.compatibility:
                runner.run((job.project_id, job.iid))
            repository.finish(job)

    poll_once(
        gateway,
        repository,
        (42,),
        Event(),
        compatibility=repository,
        gitlab_url=GITLAB_URL,
    )
    drain()
    assert engine.review_compatibility.call_count == 1

    original = requests[companion]
    (remote / "contract.txt").write_text("return { userId: user.id };\n")
    head = commit(remote, "Fix the contract")
    git(remote, "update-ref", ref, head)
    requests[companion] = replace(
        original, sha=head, diff_refs=replace(original.diff_refs, head_sha=head)
    )
    poll_once(
        gateway,
        repository,
        (42,),
        Event(),
        compatibility=repository,
        gitlab_url=GITLAB_URL,
    )
    drain()
    assert engine.review_compatibility.call_count == 2

    @asynccontextmanager
    async def lifespan(app):
        app.state.jobs = app.state.compatibility = repository
        app.state.worker = Mock()
        yield

    requests[companion] = original
    git(remote, "update-ref", ref, original.sha)
    payload = {
        "object_kind": "merge_request",
        "object_attributes": {
            "action": "update",
            "iid": companion[1],
            "target_project_id": companion[0],
            "last_commit": {"id": requests[companion].sha},
            "oldrev": head,
        },
    }
    headers = {"X-Gitlab-Event": "Merge Request Hook", "X-Gitlab-Token": "token"}
    with TestClient(create_web_app(b"token", lifespan)) as client:
        for expected in (202, 200):
            response = client.post("/webhooks/gitlab", json=payload, headers=headers)
            assert response.status_code == expected
            drain()
    assert engine.review_compatibility.call_count == 3


def test_webhook_reconciles_link_edits_and_unready_companions(group):
    gateway, requests, repository, _, _ = group
    engine = Mock()
    engine.review_compatibility.return_value = CompatibilityResult([], False)
    runner = workflow(group, engine)
    description = requests[OWNER].description

    @asynccontextmanager
    async def lifespan(app):
        app.state.jobs = app.state.compatibility = repository
        app.state.worker = Mock()
        yield

    def send(client, member, action, changes=None):
        response = client.post(
            "/webhooks/gitlab",
            headers={"X-Gitlab-Event": "Merge Request Hook", "X-Gitlab-Token": "token"},
            json={
                "object_kind": "merge_request",
                "object_attributes": {
                    "action": action,
                    "target_project_id": member[0],
                    "iid": member[1],
                },
                "changes": changes or {},
            },
        )
        assert response.status_code == 202
        job = repository.claim(max_per_project=1)
        assert job.compatibility and (job.project_id, job.iid) == OWNER
        runner.run(OWNER)
        repository.finish(job)
        assert repository.claim(max_per_project=1) is None

    with TestClient(
        create_web_app(b"token", lifespan, gitlab_url=GITLAB_URL)
    ) as client:
        send(client, OWNER, "update", {"description": {"current": description}})
        body = gateway.upsert_compatibility_note.call_args.args[-1]
        assert "No compatibility findings" in body

        requests[COMPANION] = replace(requests[COMPANION], state="merged")
        send(client, COMPANION, "merge")
        body = gateway.upsert_compatibility_note.call_args.args[-1]
        assert "must be open and ready" in body

        requests[OWNER] = replace(requests[OWNER], description=None)
        send(client, OWNER, "update", {"description": {"previous": description}})
        assert "inactive" in gateway.upsert_compatibility_note.call_args.args[-1]
    assert engine.review_compatibility.call_count == 1
