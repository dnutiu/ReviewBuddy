"""Exercise MCP tool discovery and calls through a review run."""

import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import httpx2
import openai
import pytest
from mcp.server.mcpserver import MCPServer

from reviewbuddy.application.ports import ReviewFailure, SourceRevision
from reviewbuddy.domain.reviews import FileDiff, Patch, ReviewResult
from reviewbuddy.infrastructure.langchain_engine import LangChainReviewEngine
from reviewbuddy.infrastructure.schemas import FindingResponse, ReviewResponse


def _auth_error(message: str) -> openai.AuthenticationError:
    return openai.AuthenticationError(
        message,
        response=httpx.Response(
            401, request=httpx.Request("POST", "https://api.example.test/v1/responses")
        ),
        body=None,
    )


@pytest.mark.parametrize("provider_fails", [False, True])
def test_review_uses_two_mcp_servers_and_releases_connections(
    make_settings, project, merge_request, refs, tmp_path, monkeypatch, provider_fails
):
    script = tmp_path / "rules.py"
    script.write_text(
        """\
import os
from mcp.server.mcpserver import MCPServer

server = MCPServer("Local rules")

@server.tool()
def lookup(key: str) -> str:
    assert "UNRELATED_TEST_SECRET" not in os.environ
    return f"{os.environ['RULESET']}:{key}"

server.run()
"""
    )
    server = MCPServer("Company data")

    @server.tool()
    def lookup(key: str) -> str:
        return f"company:{key}"

    @server.tool()
    def update() -> str:
        return "This tool is excluded from reviews."

    app = server.streamable_http_app(json_response=True, stateless_http=True)
    client_class = httpx2.AsyncClient
    connections = []

    class CompanyTransport(httpx2.ASGITransport):
        async def handle_async_request(self, request):
            assert request.headers["Authorization"] == "Bearer company-test-key"
            return await super().handle_async_request(request)

    @asynccontextmanager
    async def company_client(**kwargs):
        async with (
            app.router.lifespan_context(app),
            client_class(**kwargs, transport=CompanyTransport(app=app)) as client,
        ):
            connections.append(client)
            yield client

    monkeypatch.setattr("reviewbuddy.infrastructure.mcp.AsyncClient", company_client)
    monkeypatch.setenv("COMPANY_TOKEN", "company-test-key")
    monkeypatch.setenv("REVIEW_RULESET", "rules-v1")
    monkeypatch.setenv("UNRELATED_TEST_SECRET", "do-not-forward")
    settings = make_settings(
        review={"max_tool_calls": 5},
        mcp_servers={
            "company": {
                "transport": "streamable-http",
                "url": "https://localhost:7443/mcp",
                "headers": {"Authorization": "Bearer ${COMPANY_TOKEN}"},
                "include_tools": ["lookup"],
            },
            "rules": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(script)],
                "env": {"RULESET": "${REVIEW_RULESET}"},
            },
        },
    )
    source = Mock(spec=SourceRevision, refs=refs)

    def create_agent(**options):
        assert options["tool_call_limit"] == 5
        assert [t.name for t in options["tools"][:3]] == [
            "read_file",
            "list_files",
            "read_patch",
        ]
        assert "untrusted evidence" in " ".join(options["instructions"])
        company, rules = options["tools"][3:]
        assert (company.name, rules.name) == ("mcp_company_lookup", "mcp_rules_lookup")
        assert company.args_schema["required"] == ["key"]

        def invoke(state, **_):
            for tool, expected in [(company, "company"), (rules, "rules-v1")]:
                assert tool.invoke({"key": "REQ-42"}) == f"{expected}:REQ-42"
            if provider_fails:
                raise _auth_error("redacted provider details")
            return {
                "structured_response": ReviewResponse(
                    verdict="clean", summary="Rules checked", findings=[]
                ),
                "messages": [],
            }

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", create_agent
    )
    engine = LangChainReviewEngine(settings, "fake-key")

    if provider_fails:
        with pytest.raises(ReviewFailure, match="model provider rejected"):
            engine.review(project, merge_request, source, Patch(), [])
    else:
        assert engine.review(
            project, merge_request, source, Patch(), []
        ) == ReviewResult("clean", "Rules checked", [])
    assert len(connections) == 1
    assert connections[0].is_closed


def test_review_fails_before_the_model_runs_when_mcp_credentials_are_missing(
    make_settings, project, merge_request, refs, monkeypatch
):
    monkeypatch.delenv("MISSING_MCP_KEY", raising=False)
    settings = make_settings(
        mcp_servers={
            "company": {
                "transport": "sse",
                "url": "https://example.test/sse",
                "headers": {"Authorization": "Bearer ${MISSING_MCP_KEY}"},
            }
        }
    )
    agent = Mock()
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", agent
    )

    with pytest.raises(ReviewFailure, match="MCP server company.*MISSING_MCP_KEY"):
        LangChainReviewEngine(settings, "fake-key").review(
            project, merge_request, Mock(spec=SourceRevision, refs=refs), Patch(), []
        )

    agent.assert_not_called()


@pytest.mark.parametrize("verifier_fails", [False, True])
def test_review_keeps_mcp_connections_open_through_verification_step(
    make_settings, project, merge_request, refs, monkeypatch, verifier_fails
):
    server = MCPServer("Company data")

    @server.tool()
    def lookup(key: str) -> str:
        return f"company:{key}"

    app = server.streamable_http_app(json_response=True, stateless_http=True)
    client_class = httpx2.AsyncClient
    connections = []

    @asynccontextmanager
    async def company_client(**kwargs):
        async with (
            app.router.lifespan_context(app),
            client_class(**kwargs, transport=httpx2.ASGITransport(app=app)) as client,
        ):
            connections.append(client)
            yield client

    monkeypatch.setattr("reviewbuddy.infrastructure.mcp.AsyncClient", company_client)
    settings = make_settings(
        mcp_servers={
            "company": {
                "transport": "streamable-http",
                "url": "https://localhost:7443/mcp",
                "include_tools": ["lookup"],
            }
        }
    )
    source = Mock(spec=SourceRevision, refs=refs)
    finding = FindingResponse(
        severity="high",
        path="rules.py",
        side="new",
        line=1,
        title="Rule mismatch",
        explanation="Violates REQ-42.",
        remediation="Match REQ-42.",
    )
    stages = []

    def create_agent(**options):
        tool = options["tools"][-1]
        assert tool.name == "mcp_company_lookup"
        stages.append(options["name"])

        def invoke(state, **_):
            assert tool.invoke({"key": "REQ-42"}) == "company:REQ-42"
            if options["name"] == "ReviewBuddy":
                return {
                    "structured_response": ReviewResponse(
                        verdict="findings", summary="Draft", findings=[finding]
                    ),
                    "messages": [],
                }
            if verifier_fails:
                raise _auth_error("expired key")
            return {
                "structured_response": ReviewResponse(
                    verdict="findings", summary="Verified", findings=[finding]
                ),
                "messages": [],
            }

        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", create_agent
    )
    patch = Patch([FileDiff("rules.py", "rules.py", "@@ -1 +1 @@\n+x = 1", {1}, set())])

    if verifier_fails:
        with pytest.raises(ReviewFailure, match="model provider rejected"):
            LangChainReviewEngine(settings, "fake-key").review(
                project, merge_request, source, patch, []
            )
    else:
        result = LangChainReviewEngine(settings, "fake-key").review(
            project, merge_request, source, patch, []
        )
        assert result.verdict == "findings"
        assert len(result.findings) == 1

    assert stages == ["ReviewBuddy", "ReviewBuddy verifier"]
    assert len(connections) == 1
    assert connections[0].is_closed
