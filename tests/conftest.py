"""Share fake configuration, merge requests, and GitLab transport setup."""

import os
from contextlib import ExitStack
from unittest.mock import patch

import httpx
import pytest

from reviewbuddy.config import Secrets, Settings
from reviewbuddy.domain.merge_requests import DiffRefs, MergeRequest, Project
from reviewbuddy.infrastructure.gitlab import GitLabGateway


@pytest.fixture
def refs():
    return DiffRefs("1" * 40, "4" * 40, "2" * 40)


@pytest.fixture
def project():
    return Project(id=42, path_with_namespace="org/project", namespace_id=7)


@pytest.fixture
def merge_request(project, refs):
    return MergeRequest(
        iid=3,
        target_project_id=project.id,
        state="opened",
        title="Update config",
        source_branch="change",
        target_branch="main",
        sha=refs.head_sha,
        diff_refs=refs,
    )


@pytest.fixture
def make_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("REVIEWBUDDY_CONFIG", str(tmp_path / "unused.yaml"))
    for name in tuple(os.environ):
        if name.upper().startswith(("GITLAB__", "MODEL__", "REVIEW__", "MCP_SERVERS")):
            monkeypatch.delenv(name)

    def create(*, gitlab=None, model=None, review=None, mcp_servers=None):
        return Settings(
            gitlab={"url": "https://gitlab.example.test", **(gitlab or {})},
            model={"provider": "openai", "id": "test", **(model or {})},
            review=review or {},
            mcp_servers=mcp_servers or {},
            system_prompt="Review the patch.",
            instructions=["Read changed code."],
        )

    return create


@pytest.fixture
def secrets():
    return Secrets(
        gitlab_token="test-pat",
        gitlab_webhook_token="test-hook",
        openai_api_key="test-key",
    )


@pytest.fixture
def gitlab_gateway():
    """Create real gateways whose HTTP requests are handled inside the test."""
    client = httpx.Client
    with ExitStack() as stack:

        def create(handler, url="https://gitlab.example.test"):
            with patch.object(
                httpx,
                "Client",
                side_effect=lambda **kwargs: client(
                    **kwargs,
                    transport=httpx.MockTransport(handler),
                ),
            ):
                gateway = GitLabGateway(url, "test-pat")
            stack.callback(gateway.close)
            return gateway

        yield create
