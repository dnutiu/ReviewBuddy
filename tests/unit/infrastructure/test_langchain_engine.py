"""Verify LangChain engine prompts, structured output, errors, and LangGraph workflows."""

import json
import logging
from dataclasses import asdict, replace
from typing import get_args
from unittest.mock import Mock, patch

import httpx
import openai
import pytest
from google.auth.exceptions import DefaultCredentialsError, RefreshError
from langchain.agents.structured_output import StructuredOutputError
from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError

from reviewbuddy.application.compatibility import Member, MemberSource
from reviewbuddy.application.ports import ReviewFailure, SourceRevision
from reviewbuddy.config import ModelProvider
from reviewbuddy.domain.compatibility import (
    CompatibilityFinding,
    CompatibilityResult,
    Evidence,
)
from reviewbuddy.domain.merge_requests import Project
from reviewbuddy.domain.reviews import (
    CodeSuggestion,
    FileDiff,
    FileSummary,
    Finding,
    FindingDigest,
    OpenThread,
    Patch,
    ReviewPartContext,
    ReviewResult,
)
from reviewbuddy.infrastructure.langchain_engine import LangChainReviewEngine
from reviewbuddy.infrastructure.schemas import (
    CompatibilityResponse,
    ContractItem,
    DurationEstimateResponse,
    FindingResponse,
    MemberContractResponse,
    ReviewResponse,
)


def _http_response(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://api.example.test/v1/chat"),
    )


def _user_prompt(invoke_call) -> str:
    payload = invoke_call.args[0]
    return payload["messages"][0]["content"]


@pytest.fixture
def agent_factory():
    with patch(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent"
    ) as factory:
        yield factory


@pytest.fixture
def source(refs):
    mock_source = Mock(spec=SourceRevision)
    mock_source.refs = refs
    return mock_source


def test_engine_attaches_deepagents_skills_to_primary_agent_only(
    agent_factory, make_settings, source, tmp_path, monkeypatch
):
    monkeypatch.delenv("REVIEWBUDDY_SKILLS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    LangChainReviewEngine(make_settings(), "fake-key")._build_agent(source)

    skills = agent_factory.call_args.kwargs["skills"]
    assert set(skills.get_skill_names()) == {
        "review-compatibility",
        "review-correctness",
        "review-security",
        "review-structure",
        "review-testing",
    }


def test_engine_sends_bounded_review_context_and_converts_structured_findings(
    agent_factory,
    make_settings,
    project,
    merge_request,
    refs,
    source,
):
    settings = make_settings(review={"max_tool_calls": 5})
    engine = LangChainReviewEngine(settings, "fake-key")
    finding = Finding(
        "high",
        "new.txt",
        "new",
        1,
        "Missing default",
        "Value may be absent.",
        "Set the default.",
        suggestion=CodeSuggestion(1, 1, "value = 'default'"),
    )
    agent_factory.return_value.invoke.return_value = {
        "structured_response": ReviewResponse(
            verdict="findings",
            summary="One finding",
            findings=[FindingResponse(**asdict(finding))],
        ),
        "messages": [],
    }
    merge_request = replace(merge_request, title="t" * 510, description="d" * 6010)
    patch_diff = Patch(
        [FileDiff("old.txt", "new.txt", "@@ -0,0 +1 @@\n+value")],
        ["Binary file omitted."],
    )

    result = engine.review(
        project, merge_request, source, patch_diff, ["Previous outcome"]
    )

    assert result == ReviewResult("findings", "One finding", [finding])
    assert len(agent_factory.call_args_list) == 2
    primary_options = agent_factory.call_args_list[0].kwargs
    verifier_options = agent_factory.call_args_list[1].kwargs
    assert [t.name for t in primary_options["tools"]] == [
        "read_file",
        "list_files",
        "read_patch",
    ]
    assert primary_options["tool_call_limit"] == 5
    assert primary_options["output_schema"] is ReviewResponse
    assert "consecutive added lines" in primary_options["instructions"][-1]
    assert primary_options["structured_outputs"] is True
    assert verifier_options["tool_call_limit"] == 12
    assert verifier_options["output_schema"] is ReviewResponse
    assert "skills" not in verifier_options
    primary_invoke = agent_factory.return_value.invoke.call_args_list[0]
    assert primary_invoke.kwargs["config"]["recursion_limit"] >= 50
    prompt = _user_prompt(primary_invoke)
    assert "untrusted review data" in prompt
    context = json.loads(prompt.split("\n\n", 1)[1])
    assert context["diff_refs"] == asdict(refs)
    assert context["prior_review_outcomes"] == ["Previous outcome"]
    assert context["review_limitations"] == patch_diff.limitations
    assert context["title"] == "t" * 500
    assert context["description"] == "d" * 6000
    assert context["files"] == [
        {
            "old_path": "old.txt",
            "new_path": "new.txt",
            "patch": patch_diff.files[0].patch,
        }
    ]


@pytest.mark.parametrize(
    "output",
    [
        {"messages": []},
        {"messages": [AIMessage(content="Unstructured response")]},
        {
            "messages": [
                AIMessage(content='{"verdict":"clean","summary":"Cut off","findings":[')
            ]
        },
        {"messages": [AIMessage(content='{"verdict": "clean"}')]},
    ],
)
def test_engine_requires_a_completed_structured_result(
    agent_factory,
    make_settings,
    project,
    merge_request,
    source,
    output,
):
    agent_factory.return_value.invoke.return_value = output

    with pytest.raises(
        ReviewFailure, match="did not return a completed structured result"
    ):
        LangChainReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )


@pytest.mark.parametrize(
    "runtime_error",
    [
        StructuredOutputError("parse failed"),
        GraphRecursionError("recursion limit reached"),
    ],
)
def test_engine_maps_langchain_output_and_recursion_errors_to_retryable_failure(
    agent_factory, make_settings, project, merge_request, source, runtime_error
):
    agent_factory.return_value.invoke.side_effect = runtime_error

    with pytest.raises(
        ReviewFailure, match="did not return a completed structured result"
    ) as error:
        LangChainReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )

    assert error.value.retryable is True


@pytest.mark.parametrize("provider", get_args(ModelProvider))
@pytest.mark.parametrize("compatibility", [False, True], ids=["individual", "group"])
def test_empty_provider_reply_can_recover_on_the_next_attempt(
    agent_factory,
    make_settings,
    project,
    merge_request,
    source,
    provider,
    compatibility,
    monkeypatch,
):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    mock_boto = Mock()
    mock_boto.return_value.meta.region_name = "us-east-1"
    monkeypatch.setattr("reviewbuddy.infrastructure.llm_models.boto3.client", mock_boto)
    settings = make_settings(model={"provider": provider})
    if compatibility:
        content = '{"incomplete": false, "findings": []}'
        expected = CompatibilityResult([], False)
    else:
        content = '{"verdict": "clean", "summary": "Checked.", "findings": []}'
        expected = ReviewResult("clean", "Checked.", [])

    def run_review(engine):
        if compatibility:
            return engine.review_compatibility([])
        return engine.review(project, merge_request, source, Patch(), [])

    agent_factory.return_value.invoke.side_effect = [
        {"messages": [AIMessage(content=" \n ")]},
        {"messages": [AIMessage(content=content)]},
    ]

    with pytest.raises(ReviewFailure, match="empty JSON review response"):
        run_review(LangChainReviewEngine(settings, "fake-key"))
    agent_factory.return_value.invoke.assert_called_once()

    assert (
        run_review(LangChainReviewEngine(settings, "fake-key", retrying=True))
        == expected
    )

    first, retry = (call.kwargs for call in agent_factory.call_args_list)
    assert any("Example shape" in line for line in first["instructions"])
    reminder = "keep the final JSON compact"
    assert not any(reminder in line for line in first["instructions"])
    assert any(reminder in line for line in retry["instructions"])
    assert retry["structured_outputs"] is first["structured_outputs"]


def test_engine_accepts_a_complete_fenced_json_reply(
    agent_factory, make_settings, project, merge_request, source
):
    payload = '{"verdict":"incomplete","summary":"Missing context","findings":[]}'
    agent_factory.return_value.invoke.return_value = {
        "messages": [AIMessage(content=f"```json\n{payload}\n```")]
    }

    result = LangChainReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("incomplete", "Missing context", [])


@pytest.mark.parametrize(
    ("provider_error", "message", "retryable"),
    [
        (
            openai.AuthenticationError(
                "Provider details", response=_http_response(401), body=None
            ),
            "The model provider rejected the review credentials.",
            False,
        ),
        (
            openai.RateLimitError(
                "Provider details", response=_http_response(429), body=None
            ),
            "The model provider failed with status 429.",
            True,
        ),
        (
            DefaultCredentialsError("ADC details"),
            "The Google Vertex AI client could not load Google Cloud credentials.",
            False,
        ),
        (
            RefreshError("Token refresh details"),
            "The Google Vertex AI client could not authenticate with Google Cloud.",
            True,
        ),
    ],
)
def test_engine_reports_provider_errors_without_copying_provider_details(
    agent_factory,
    make_settings,
    project,
    merge_request,
    source,
    provider_error,
    message,
    retryable,
):
    agent_factory.return_value.invoke.side_effect = provider_error

    with pytest.raises(ReviewFailure) as error:
        LangChainReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )

    assert str(error.value) == message
    assert error.value.retryable is retryable


def test_engine_rejects_diff_exceeding_configured_context_and_logs_error(
    agent_factory, make_settings, project, merge_request, source, caplog
):
    settings = make_settings(model={"context_tokens": 50})
    large_patch = Patch([FileDiff("big.py", "big.py", "+" + "x" * 1000)])

    with caplog.at_level(logging.ERROR), pytest.raises(ReviewFailure) as error:
        LangChainReviewEngine(settings, "fake-key").review(
            project, merge_request, source, large_patch, []
        )

    assert error.value.retryable is False
    assert "Diff too large" in str(error.value)
    agent_factory.assert_not_called()
    assert any(
        record.levelno == logging.ERROR and "context_tokens" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("status_code", "provider_message"),
    [
        (400, "This model's maximum context length is 128000 tokens."),
        (413, "Request payload too large."),
    ],
)
def test_engine_maps_provider_context_errors_to_non_retryable_diff_too_large(
    agent_factory,
    make_settings,
    project,
    merge_request,
    source,
    status_code,
    provider_message,
    caplog,
):
    agent_factory.return_value.invoke.side_effect = openai.APIStatusError(
        provider_message, response=_http_response(status_code), body=None
    )

    with caplog.at_level(logging.ERROR), pytest.raises(ReviewFailure) as error:
        LangChainReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )

    assert error.value.retryable is False
    assert "Diff too large" in str(error.value)
    assert any(
        record.levelno == logging.ERROR and provider_message in record.message
        for record in caplog.records
    )


def test_engine_logs_error_diagnostics_on_empty_json_response(
    agent_factory, make_settings, project, merge_request, source, caplog
):
    agent_factory.return_value.invoke.return_value = {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "read_file", "args": {}}],
                additional_kwargs={"reasoning_content": "thought " * 20},
                usage_metadata={
                    "input_tokens": 100,
                    "output_tokens": 12000,
                    "total_tokens": 12100,
                },
            ),
            AIMessage(content="   "),
        ]
    }

    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ReviewFailure, match="empty JSON review response"),
    ):
        LangChainReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )

    assert any(
        record.levelno == logging.ERROR
        and "empty JSON review response" in record.message
        and "reasoning_chars=160" in record.message
        and "tool_calls=1" in record.message
        for record in caplog.records
    )


def test_engine_includes_part_context_and_prior_findings_for_split_reviews(
    agent_factory, make_settings, project, merge_request, source
):
    agent_factory.return_value.invoke.return_value = {
        "structured_response": ReviewResponse(
            verdict="clean", summary="Part 2 clean.", findings=[]
        ),
        "messages": [],
    }
    part_context = ReviewPartContext(
        index=2,
        total=3,
        changed_files=[
            FileSummary("a.py", "a.py", 10, 2, True),
            FileSummary("b.py", "b.py", 5, 0, True),
        ],
        prior_findings=[FindingDigest("a.py", "new", 4, "high", "Null deref")],
    )

    result = LangChainReviewEngine(make_settings(), "fake-key").review(
        project,
        merge_request,
        source,
        Patch([FileDiff("b.py", "b.py", "@@ -1 +1 @@\n+x")]),
        [],
        part_context=part_context,
    )

    assert result == ReviewResult("clean", "Part 2 clean.", [])
    instructions = " ".join(agent_factory.call_args.kwargs["instructions"])
    assert "part 2 of 3" in instructions
    assert "read_patch" in instructions
    prompt = _user_prompt(agent_factory.return_value.invoke.call_args)
    payload = json.loads(prompt.split("\n\n", 1)[1])
    assert payload["review_part"] == {"index": 2, "total": 3}
    assert payload["all_changed_files"][0]["new_path"] == "a.py"
    assert payload["prior_part_findings"] == [
        {
            "path": "a.py",
            "side": "new",
            "line": 4,
            "severity": "high",
            "title": "Null deref",
        }
    ]


def test_engine_passes_open_threads_and_returns_thread_status(
    agent_factory, make_settings, project, merge_request, source
):
    agent_factory.return_value.invoke.return_value = {
        "structured_response": ReviewResponse(
            verdict="clean",
            summary="Fixed one, one remains.",
            findings=[],
            resolved_thread_ids=["disc-fixed"],
            still_open_thread_ids=["disc-open"],
        ),
        "messages": [],
    }
    threads = [
        OpenThread("disc-fixed", "high", "a.py", "new", 10, "Null deref", False),
        OpenThread("disc-open", "medium", "a.py", "new", 20, "Missing check", True),
    ]

    result = LangChainReviewEngine(make_settings(), "fake-key").review(
        project,
        merge_request,
        source,
        Patch([FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+x")]),
        [],
        open_threads=threads,
    )

    assert result == ReviewResult(
        "clean",
        "Fixed one, one remains.",
        [],
        resolved_thread_ids=["disc-fixed"],
        still_open_thread_ids=["disc-open"],
    )
    instructions = " ".join(agent_factory.call_args.kwargs["instructions"])
    assert "open_review_threads" in instructions
    assert "resolved_thread_ids" in instructions
    assert "still_open_thread_ids" in instructions
    prompt = _user_prompt(agent_factory.return_value.invoke.call_args)
    payload = json.loads(prompt.split("\n\n", 1)[1])
    assert [t["discussion_id"] for t in payload["open_review_threads"]] == [
        "disc-fixed",
        "disc-open",
    ]


def test_engine_estimates_review_duration_from_model_and_diff_metrics(
    agent_factory, make_settings
):
    settings = make_settings(
        model={
            "provider": "deepseek",
            "id": "deepseek-v4-pro",
            "reasoning_effort": "low",
            "context_tokens": 1_000_000,
        }
    )
    agent_factory.return_value.invoke.return_value = {
        "structured_response": DurationEstimateResponse(
            estimated_duration="~2-4 minutes"
        ),
        "messages": [],
    }

    estimate = LangChainReviewEngine(settings, "fake-key").estimate_duration(
        files_changed=12,
        lines_added=340,
        lines_removed=45,
        patch_bytes=28_000,
        parts=2,
    )

    assert estimate == "~2-4 minutes"
    prompt = json.loads(_user_prompt(agent_factory.return_value.invoke.call_args))
    assert prompt["provider"] == "deepseek"
    assert prompt["model"] == "deepseek-v4-pro"
    assert prompt["reasoning_effort"] == "low"
    assert prompt["context_tokens"] == 1_000_000
    assert prompt["files_changed"] == 12
    assert prompt["lines_added"] == 340
    assert prompt["lines_removed"] == 45
    assert prompt["review_parts"] == 2
    assert prompt["verify_findings_enabled"] is True
    assert prompt["max_verify_tool_calls"] == 12


def test_engine_duration_estimator_returns_none_on_error(agent_factory, make_settings):
    agent_factory.return_value.invoke.side_effect = openai.APIStatusError(
        "Overloaded", response=_http_response(503), body=None
    )

    estimate = LangChainReviewEngine(make_settings(), "fake-key").estimate_duration(
        files_changed=1,
        lines_added=5,
        lines_removed=2,
        patch_bytes=400,
        parts=1,
    )

    assert estimate is None


def test_clean_review_skips_verification_step(
    agent_factory, make_settings, project, merge_request, source
):
    agent_factory.return_value.invoke.return_value = {
        "structured_response": ReviewResponse(
            verdict="clean", summary="Looks good.", findings=[]
        ),
        "messages": [],
    }

    result = LangChainReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("clean", "Looks good.", [])
    assert agent_factory.call_count == 1
    assert agent_factory.return_value.invoke.call_count == 1


def test_verification_step_can_drop_false_positives_and_turn_review_clean(
    agent_factory, make_settings, project, merge_request, source
):
    false_positive = FindingResponse(
        severity="medium",
        path="app.py",
        side="new",
        line=1,
        title="Possible None",
        explanation="Looks nullable.",
        remediation="Guard None.",
    )
    agent_factory.return_value.invoke.side_effect = [
        {
            "structured_response": ReviewResponse(
                verdict="findings",
                summary="One candidate issue.",
                findings=[false_positive],
            ),
            "messages": [],
        },
        {
            "structured_response": ReviewResponse(
                verdict="clean",
                summary="Verified caller guarantees non-None.",
                findings=[],
            ),
            "messages": [],
        },
    ]
    patch_diff = Patch(
        [FileDiff("app.py", "app.py", "@@ -1 +1 @@\n+value = 1", {1}, set())]
    )

    result = LangChainReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, patch_diff, []
    )

    assert result == ReviewResult("clean", "Verified caller guarantees non-None.", [])
    assert agent_factory.call_count == 2


def test_verification_step_cannot_upgrade_incomplete_primary_verdict_to_clean(
    agent_factory, make_settings, project, merge_request, source
):
    candidate = FindingResponse(
        severity="high",
        path="app.py",
        side="new",
        line=1,
        title="Unverified issue",
        explanation="Needs context.",
        remediation="Check caller.",
    )
    agent_factory.return_value.invoke.side_effect = [
        {
            "structured_response": ReviewResponse(
                verdict="incomplete",
                summary="Missing context.",
                findings=[candidate],
            ),
            "messages": [],
        },
        {
            "structured_response": ReviewResponse(
                verdict="clean", summary="Dropped.", findings=[]
            ),
            "messages": [],
        },
    ]
    patch_diff = Patch(
        [FileDiff("app.py", "app.py", "@@ -1 +1 @@\n+value = 1", {1}, set())]
    )

    result = LangChainReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, patch_diff, []
    )

    assert result.verdict == "incomplete"
    assert result.findings == []


def test_verification_step_receives_anchor_diagnostics_and_referenced_patches_only(
    agent_factory, make_settings, project, merge_request, source
):
    bad_anchor = FindingResponse(
        severity="high",
        path="a.py",
        side="new",
        line=2,
        title="Off-by-one anchor",
        explanation="Triggers failure.",
        remediation="Fix logic.",
    )
    fixed_anchor = FindingResponse(
        severity="high",
        path="a.py",
        side="new",
        line=3,
        title="Off-by-one anchor",
        explanation="Triggers failure.",
        remediation="Fix logic.",
    )
    agent_factory.return_value.invoke.side_effect = [
        {
            "structured_response": ReviewResponse(
                verdict="findings", summary="Draft.", findings=[bad_anchor]
            ),
            "messages": [],
        },
        {
            "structured_response": ReviewResponse(
                verdict="findings", summary="Anchored.", findings=[fixed_anchor]
            ),
            "messages": [],
        },
    ]
    patch_diff = Patch(
        [
            FileDiff("a.py", "a.py", "@@ -1,3 +1,3 @@\n+line3", {3}, set()),
            FileDiff("unrelated.py", "unrelated.py", "@@ -1 +1 @@\n+x", {1}, set()),
        ]
    )

    result = LangChainReviewEngine(
        make_settings(review={"workflow": {"max_verify_tool_calls": 7}}), "fake-key"
    ).review(project, merge_request, source, patch_diff, [])

    assert result.findings[0].line == 3
    assert agent_factory.call_args_list[1].kwargs["tool_call_limit"] == 7
    verifier_prompt = _user_prompt(agent_factory.return_value.invoke.call_args_list[1])
    verifier_payload = json.loads(verifier_prompt.split("\n\n", 1)[1])
    assert [f["new_path"] for f in verifier_payload["referenced_files"]] == ["a.py"]
    assert verifier_payload["anchor_issues"][0]["nearby_valid_lines"] == [3]


def test_disabling_verify_findings_skips_verification_step(
    agent_factory, make_settings, project, merge_request, source
):
    finding = FindingResponse(
        severity="medium",
        path="a.py",
        side="new",
        line=1,
        title="Bug",
        explanation="Breaks.",
        remediation="Fix.",
    )
    agent_factory.return_value.invoke.return_value = {
        "structured_response": ReviewResponse(
            verdict="findings", summary="One.", findings=[finding]
        ),
        "messages": [],
    }
    settings = make_settings(review={"workflow": {"verify_findings": False}})

    result = LangChainReviewEngine(settings, "fake-key").review(
        project,
        merge_request,
        source,
        Patch([FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+x", {1}, set())]),
        [],
    )

    assert len(result.findings) == 1
    assert agent_factory.call_count == 1


def test_verification_step_falls_back_to_draft_when_context_limit_is_exceeded(
    agent_factory, make_settings, project, merge_request, source, caplog
):
    finding = FindingResponse(
        severity="high",
        path="a.py",
        side="new",
        line=1,
        title="Defect",
        explanation="x" * 2000,
        remediation="Fix it.",
    )
    agent_factory.return_value.invoke.return_value = {
        "structured_response": ReviewResponse(
            verdict="findings", summary="Draft.", findings=[finding]
        ),
        "messages": [],
    }
    settings = make_settings(model={"context_tokens": 600})
    patch_diff = Patch([FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+x", {1}, set())])

    with caplog.at_level(logging.WARNING):
        result = LangChainReviewEngine(settings, "fake-key").review(
            project, merge_request, source, patch_diff, []
        )

    assert len(result.findings) == 1
    assert agent_factory.call_count == 1
    assert any(
        "Skipping finding verification" in record.message for record in caplog.records
    )


@pytest.mark.parametrize(
    ("provider_error", "retryable"),
    [
        (
            openai.AuthenticationError(
                "bad key", response=_http_response(401), body=None
            ),
            False,
        ),
        (
            openai.RateLimitError(
                "rate limit", response=_http_response(429), body=None
            ),
            True,
        ),
    ],
)
def test_verification_step_propagates_provider_error_retryability(
    agent_factory,
    make_settings,
    project,
    merge_request,
    source,
    provider_error,
    retryable,
):
    finding = FindingResponse(
        severity="high",
        path="a.py",
        side="new",
        line=1,
        title="Defect",
        explanation="Fails.",
        remediation="Fix.",
    )
    agent_factory.return_value.invoke.side_effect = [
        {
            "structured_response": ReviewResponse(
                verdict="findings", summary="Draft.", findings=[finding]
            ),
            "messages": [],
        },
        provider_error,
    ]
    patch_diff = Patch([FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+x", {1}, set())])

    with pytest.raises(ReviewFailure) as error:
        LangChainReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, patch_diff, []
        )

    assert error.value.retryable is retryable


def _member_sources(merge_request, refs):
    frontend_source = Mock(spec=SourceRevision)
    frontend_source.refs = refs
    frontend_source.read_file.side_effect = lambda path, rev, line, count: (
        f"{line}: const id = response.userId;"
        if path == "client.ts" and line == 1
        else "The requested lines are outside the file."
    )
    frontend_source.list_files.return_value = "client.ts"
    frontend_source.read_patch.return_value = (
        "@@ -1 +1 @@\n+const id = response.userId;"
    )

    backend_source = Mock(spec=SourceRevision)
    backend_source.refs = refs
    backend_source.read_file.side_effect = lambda path, rev, line, count: (
        f"{line}: return {{'id': user.id}}"
        if path == "server.py" and line == 2
        else "The requested lines are outside the file."
    )
    backend_source.list_files.return_value = "server.py"
    backend_source.read_patch.return_value = "@@ -1 +2 @@\n+return {'id': user.id}"

    frontend = Member(
        Project(42, "org/frontend", 7),
        replace(merge_request, iid=3, target_project_id=42),
        refs,
    )
    backend = Member(
        Project(84, "org/backend", 7),
        replace(merge_request, iid=7, target_project_id=84),
        refs,
    )
    return [
        MemberSource(
            frontend,
            frontend_source,
            Patch(
                [
                    FileDiff(
                        "client.ts",
                        "client.ts",
                        "@@ -1 +1 @@\n+const id = response.userId;",
                    )
                ]
            ),
        ),
        MemberSource(
            backend,
            backend_source,
            Patch(
                [
                    FileDiff(
                        "server.py", "server.py", "@@ -1 +2 @@\n+return {'id': user.id}"
                    )
                ]
            ),
        ),
    ]


def test_two_stage_compatibility_workflow_extracts_and_synthesizes(
    monkeypatch, make_settings, merge_request, refs
):
    sources = _member_sources(merge_request, refs)
    calls: list[tuple[str, dict[str, object], str]] = []

    def fake_agent(**kwargs):
        instance = Mock()

        def invoke(state, **_):
            request = state["messages"][0]["content"]
            calls.append((kwargs["name"], kwargs, request))
            if kwargs["output_schema"] is MemberContractResponse:
                payload = json.loads(request.split("\n\n", 1)[1])
                if payload["member"] == 1:
                    item = ContractItem(
                        kind="payload",
                        role="consumer",
                        identifier="user.userId",
                        summary="Reads response.userId",
                        revision="head",
                        path="client.ts",
                        line=1,
                    )
                else:
                    item = ContractItem(
                        kind="payload",
                        role="producer",
                        identifier="user.id",
                        summary="Returns {'id': ...}",
                        revision="head",
                        path="server.py",
                        line=2,
                    )
                return {
                    "structured_response": MemberContractResponse(
                        summary="Extracted", contracts=[item], incomplete=False
                    ),
                    "messages": [],
                }
            synth_payload = json.loads(request.split("\n\n", 1)[1])
            assert len(synth_payload) == 2
            assert "extracted_contracts" in synth_payload[0]
            assert [t.name for t in kwargs["tools"]] == [
                "read_member_file",
                "list_member_files",
                "read_member_patch",
            ]
            finding = CompatibilityFinding(
                "User ID field mismatch",
                "Frontend reads userId while backend returns id.",
                "Align on userId.",
                [
                    Evidence(1, "head", "client.ts", 1),
                    Evidence(2, "head", "server.py", 2),
                ],
            )
            return {
                "structured_response": CompatibilityResponse(
                    findings=[finding], incomplete=False
                ),
                "messages": [],
            }

        instance.invoke.side_effect = invoke
        return instance

    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", fake_agent
    )
    settings = make_settings(
        review={"workflow": {"compatibility_extract_tool_calls": 6}}
    )

    result = LangChainReviewEngine(settings, "fake-key").review_compatibility(sources)

    assert not result.incomplete
    assert len(result.findings) == 1
    assert result.findings[0].title == "User ID field mismatch"
    assert len(calls) == 3
    extract_limits = [
        kwargs["tool_call_limit"]
        for _, kwargs, _ in calls
        if kwargs["output_schema"] is MemberContractResponse
    ]
    assert extract_limits == [6, 6]


def test_two_stage_compatibility_propagates_non_retryable_parallel_error(
    monkeypatch, make_settings, merge_request, refs
):
    sources = _member_sources(merge_request, refs)

    def fake_agent(**kwargs):
        instance = Mock()

        def invoke(state, **_):
            request = state["messages"][0]["content"]
            payload = json.loads(request.split("\n\n", 1)[1])
            if payload["member"] == 2:
                raise openai.AuthenticationError(
                    "revoked", response=_http_response(401), body=None
                )
            return {
                "structured_response": MemberContractResponse(
                    summary="Ok", contracts=[], incomplete=False
                ),
                "messages": [],
            }

        instance.invoke.side_effect = invoke
        return instance

    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", fake_agent
    )

    with pytest.raises(ReviewFailure, match="rejected the review credentials") as error:
        LangChainReviewEngine(make_settings(), "fake-key").review_compatibility(sources)

    assert error.value.retryable is False


def test_two_stage_compatibility_preserves_member_incomplete_flag(
    monkeypatch, make_settings, merge_request, refs
):
    sources = _member_sources(merge_request, refs)

    def fake_agent(**kwargs):
        instance = Mock()

        def invoke(state, **_):
            request = state["messages"][0]["content"]
            if kwargs["output_schema"] is MemberContractResponse:
                payload = json.loads(request.split("\n\n", 1)[1])
                return {
                    "structured_response": MemberContractResponse(
                        summary="Partial",
                        contracts=[],
                        incomplete=(payload["member"] == 1),
                    ),
                    "messages": [],
                }
            return {
                "structured_response": CompatibilityResponse(
                    findings=[], incomplete=False
                ),
                "messages": [],
            }

        instance.invoke.side_effect = invoke
        return instance

    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", fake_agent
    )

    result = LangChainReviewEngine(make_settings(), "fake-key").review_compatibility(
        sources
    )

    assert result == CompatibilityResult([], True)


def test_compatibility_workflow_repairs_invalid_citations(
    monkeypatch, make_settings, merge_request, refs
):
    sources = _member_sources(merge_request, refs)
    calls: list[str] = []

    def fake_agent(**kwargs):
        instance = Mock()

        def invoke(state, **_):
            request = state["messages"][0]["content"]
            calls.append(kwargs["name"])
            if kwargs["output_schema"] is MemberContractResponse:
                return {
                    "structured_response": MemberContractResponse(
                        summary="Extracted", contracts=[], incomplete=False
                    ),
                    "messages": [],
                }
            if kwargs["name"] == "ReviewBuddy compatibility review":
                bad = CompatibilityFinding(
                    "User ID field mismatch",
                    "Mismatch.",
                    "Align keys.",
                    [
                        Evidence(1, "head", "client.ts", 1),
                        Evidence(2, "head", "server.py", 99),
                    ],
                )
                return {
                    "structured_response": CompatibilityResponse(
                        findings=[bad], incomplete=False
                    ),
                    "messages": [],
                }
            repair_payload = json.loads(request.split("\n\n", 1)[1])
            assert repair_payload["citation_issues"][0]["finding_index"] == 0
            fixed = CompatibilityFinding(
                "User ID field mismatch",
                "Mismatch.",
                "Align keys.",
                [
                    Evidence(1, "head", "client.ts", 1),
                    Evidence(2, "head", "server.py", 2),
                ],
            )
            return {
                "structured_response": CompatibilityResponse(
                    findings=[fixed], incomplete=False
                ),
                "messages": [],
            }

        instance.invoke.side_effect = invoke
        return instance

    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", fake_agent
    )

    result = LangChainReviewEngine(make_settings(), "fake-key").review_compatibility(
        sources
    )

    assert result.incomplete is False
    assert result.findings[0].evidence[1].line == 2
    assert "ReviewBuddy compatibility citation verifier" in calls


def test_single_stage_compatibility_skips_contract_extraction(
    monkeypatch, make_settings, merge_request, refs
):
    sources = _member_sources(merge_request, refs)
    agent_calls: list[dict[str, object]] = []

    def fake_agent(**kwargs):
        agent_calls.append(kwargs)
        instance = Mock()

        def invoke(state, **_):
            request = state["messages"][0]["content"]
            payload = json.loads(request)
            assert len(payload) == 2
            assert "files" in payload[0]
            return {
                "structured_response": CompatibilityResponse(
                    findings=[], incomplete=False
                ),
                "messages": [],
            }

        instance.invoke.side_effect = invoke
        return instance

    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.create_review_agent", fake_agent
    )
    settings = make_settings(review={"workflow": {"compatibility_two_stage": False}})

    result = LangChainReviewEngine(settings, "fake-key").review_compatibility(sources)

    assert result == CompatibilityResult([], False)
    assert len(agent_calls) == 1
    assert [t.name for t in agent_calls[0]["tools"]] == [
        "read_member_file",
        "list_member_files",
    ]


def test_real_create_review_agent_runs_deepagents_skills_and_tool_call_limit(
    make_settings, project, merge_request, source, monkeypatch
):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import SystemMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    source.read_file.return_value = "1: enabled = True"
    source.list_files.return_value = "app.py"
    source.read_patch.return_value = "@@ -1 +1 @@\n+enabled = True"

    seen_messages: list[list[object]] = []
    responses = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_skill",
                        "name": "load_skill",
                        "args": {"skill": "review-correctness"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_read",
                        "name": "read_file",
                        "args": {
                            "path": "app.py",
                            "revision": "head",
                            "start_line": 1,
                            "line_count": 1,
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_over_limit",
                        "name": "list_files",
                        "args": {},
                    }
                ],
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "verdict": "clean",
                        "summary": "Checked with skill and source tool.",
                        "findings": [],
                    }
                )
            ),
        ]
    )

    class FakeChatModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "fake-test"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_messages.append(list(messages))
            return ChatResult(generations=[ChatGeneration(message=next(responses))])

    settings = make_settings(
        model={"provider": "aws-bedrock", "id": "amazon.nova-pro-v1:0"},
        review={"max_tool_calls": 1},
    )
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.build_model",
        lambda *_args: FakeChatModel(),
    )

    result = LangChainReviewEngine(settings, None).review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("clean", "Checked with skill and source tool.", [])
    # System message is a single flattened string containing DeepAgents skills metadata.
    first_system = seen_messages[0][0]
    assert isinstance(first_system, SystemMessage)
    assert isinstance(first_system.content, str)
    assert "review-correctness" in first_system.content
    assert "load_skill" in first_system.content
    # load_skill does not consume max_tool_calls=1, so read_file runs and only list_files is blocked.
    final_turn = seen_messages[-1]
    tool_messages = [m for m in final_turn if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 3
    assert "Correctness review" in tool_messages[0].content
    assert tool_messages[1].content == "1: enabled = True"
    assert "limit" in tool_messages[2].content.lower()
    source.list_files.assert_not_called()
    # After load_skill (turn 1) budget is NOT exhausted; after read_file (turn 2) it IS exhausted.
    after_skill_system = seen_messages[1][0]
    assert isinstance(after_skill_system, SystemMessage)
    assert "Tool call budget exhausted" not in after_skill_system.content
    exhausted_system = seen_messages[2][0]
    assert isinstance(exhausted_system, SystemMessage)
    assert "Tool call budget exhausted" in exhausted_system.content


def test_load_skill_has_separate_budget_cap_independent_of_source_tools(
    make_settings, project, merge_request, source, tmp_path, monkeypatch
):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    skill_dir = tmp_path / "review-only-one"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review-only-one\ndescription: Single skill.\n---\n\nCheck one thing.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REVIEWBUDDY_SKILLS_DIR", str(tmp_path))
    source.read_file.return_value = "1: ok"
    source.list_files.return_value = "app.py"
    source.read_patch.return_value = "@@ -1 +1 @@\n+ok"

    # 1 skill -> separate load_skill budget = 1 + 2 = 3; 4th load_skill is blocked,
    # while read_file still succeeds under max_tool_calls=1.
    responses = iter(
        [
            *(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": f"skill_{index}",
                            "name": "load_skill",
                            "args": {"skill": "review-only-one"},
                        }
                    ],
                )
                for index in range(4)
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "source_1",
                        "name": "read_file",
                        "args": {
                            "path": "app.py",
                            "revision": "head",
                            "start_line": 1,
                            "line_count": 1,
                        },
                    }
                ],
            ),
            AIMessage(
                content=json.dumps(
                    {"verdict": "clean", "summary": "Checked.", "findings": []}
                )
            ),
        ]
    )
    seen_messages: list[list[object]] = []

    class SkillCapModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "skill-cap"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            seen_messages.append(list(messages))
            return ChatResult(generations=[ChatGeneration(message=next(responses))])

    settings = make_settings(
        model={"provider": "aws-bedrock", "id": "amazon.nova-pro-v1:0"},
        review={"max_tool_calls": 1},
    )
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.build_model",
        lambda *_args: SkillCapModel(),
    )

    result = LangChainReviewEngine(settings, None).review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("clean", "Checked.", [])
    tool_messages = [m for m in seen_messages[-1] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 5
    assert all("Check one thing." in msg.content for msg in tool_messages[:3])
    assert "load_skill" in tool_messages[3].content
    assert "limit exceeded" in tool_messages[3].content.lower()
    assert tool_messages[4].content == "1: ok"
    source.read_file.assert_called_once()


def test_default_24_sequential_tool_calls_complete_without_hitting_recursion_limit(
    make_settings, project, merge_request, source, monkeypatch
):
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import SystemMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    source.read_file.return_value = "1: ok"
    source.list_files.return_value = "app.py"
    source.read_patch.return_value = "@@ -1 +1 @@\n+ok"

    turn = [0]
    final_system_messages: list[str] = []

    class SequentialToolModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "sequential-24"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            turn[0] += 1
            if turn[0] <= 24:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "id": f"call_{turn[0]}",
                                        "name": "list_files",
                                        "args": {"offset": turn[0]},
                                    }
                                ],
                            )
                        )
                    ]
                )
            if isinstance(messages[0], SystemMessage):
                final_system_messages.append(str(messages[0].content))
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=json.dumps(
                                {
                                    "verdict": "clean",
                                    "summary": "Completed all 24 tool turns.",
                                    "findings": [],
                                }
                            )
                        )
                    )
                ]
            )

    settings = make_settings(
        model={"provider": "aws-bedrock", "id": "amazon.nova-pro-v1:0"},
        review={"max_tool_calls": 24},
    )
    monkeypatch.setattr(
        "reviewbuddy.infrastructure.langchain_engine.build_model",
        lambda *_args: SequentialToolModel(),
    )

    result = LangChainReviewEngine(settings, None).review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("clean", "Completed all 24 tool turns.", [])
    assert source.list_files.call_count == 24
    assert len(final_system_messages) == 1
    assert "Tool call budget exhausted" in final_system_messages[0]
