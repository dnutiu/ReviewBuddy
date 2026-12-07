"""Verify how model context, structured output, and errors cross the adapter."""

import json
import logging
from dataclasses import asdict, replace
from types import SimpleNamespace
from typing import get_args
from unittest.mock import Mock, patch

import pytest
from agno.exceptions import ModelAuthenticationError, ModelProviderError
from agno.models.anthropic import Claude
from agno.models.aws import AwsBedrock
from agno.models.azure import AzureOpenAI
from agno.models.deepseek import DeepSeek
from agno.models.google import Gemini
from agno.models.mistral import MistralChat
from agno.models.ollama import Ollama
from agno.models.openai import OpenAIResponses
from agno.models.openrouter import OpenRouter
from agno.models.vertexai.claude import Claude as VertexClaude
from agno.models.xai import xAI
from agno.run.base import RunStatus
from botocore.exceptions import NoRegionError
from google.auth.exceptions import DefaultCredentialsError, RefreshError

from reviewbuddy.application.compatibility import Member, MemberSource
from reviewbuddy.application.ports import ReviewFailure, SourceRevision
from reviewbuddy.config import ModelConfig, ModelProvider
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
from reviewbuddy.infrastructure.agno import (
    AgnoReviewEngine,
    CompatibilityResponse,
    ContractItem,
    DurationEstimateResponse,
    FindingResponse,
    MemberContractResponse,
    ReviewResponse,
    build_model,
    effective_context_tokens,
)


@pytest.mark.parametrize(
    ("provider", "model_id", "model_class", "effort_field", "effort"),
    [
        ("openai", "gpt-6-luna", OpenAIResponses, "reasoning_effort", "medium"),
        ("anthropic", "claude-opus-5-5", Claude, "output_config", {"effort": "medium"}),
        ("google", "gemini-4-neon", Gemini, "thinking_level", "medium"),
        ("xai", "grok-4.5", xAI, "reasoning_effort", "medium"),
    ],
)
def test_model_factory_applies_provider_settings(
    provider, model_id, model_class, effort_field, effort
):
    config = ModelConfig(
        provider=provider, id=model_id, reasoning_effort="medium", timeout_seconds=45
    )

    model = build_model(config, "fake-key")

    assert isinstance(model, model_class)
    assert model.id == model_id
    assert model.api_key == "fake-key"
    assert model.timeout == 45
    assert getattr(model, effort_field) == effort
    assert model.supports_native_structured_outputs


def test_ollama_uses_the_configured_host_without_a_key(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://ollama:11434")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    config = ModelConfig(
        provider="ollama",
        id="gpt-oss:20b",
        context_tokens=131_072,
        max_output_tokens=16_000,
        timeout_seconds=180,
    )

    model = build_model(config, None)

    assert isinstance(model, Ollama)
    assert model.id == "gpt-oss:20b"
    assert model.host == "http://ollama:11434"
    assert model.timeout == 180
    assert model.api_key is None
    assert model.options == {"num_predict": 16_000, "num_ctx": 131_072}
    assert model.supports_native_structured_outputs


def test_deepseek_defaults_to_384k_output_and_1m_context():
    config = ModelConfig(
        provider="deepseek",
        id="deepseek-v4-pro",
        reasoning_effort="high",
    )

    model = build_model(config, "deepseek-key")

    assert isinstance(model, DeepSeek)
    assert model.max_tokens == 393_216
    assert effective_context_tokens(config) == 1_000_000


@pytest.mark.parametrize(
    ("provider", "attr"),
    [
        ("openai", "max_output_tokens"),
        ("anthropic", "max_tokens"),
        ("google", "max_output_tokens"),
        ("google-vertex", "max_output_tokens"),
        ("deepseek", "max_tokens"),
        ("mistral", "max_tokens"),
        ("xai", "max_completion_tokens"),
        ("aws-bedrock", "max_tokens"),
        ("openrouter", "max_tokens"),
        ("azure-openai", "max_completion_tokens"),
    ],
)
def test_all_providers_apply_configured_max_output_tokens(provider, attr, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.setattr("reviewbuddy.infrastructure.agno.boto3.client", Mock())
    config = ModelConfig(
        provider=provider,
        id="test-model",
        context_tokens=200_000,
        max_output_tokens=24_000,
    )

    model = build_model(config, "fake-key")

    assert getattr(model, attr) == 24_000
    assert effective_context_tokens(config) == 200_000


def test_mistral_configures_sdk_timeout_in_milliseconds():
    config = ModelConfig(
        provider="mistral", id="mistral-large-latest", timeout_seconds=45.5
    )

    model = build_model(config, "mistral-key")

    assert isinstance(model, MistralChat)
    assert model.id == "mistral-large-latest"
    sdk_config = model.get_client().sdk_configuration
    assert sdk_config.security.api_key == "mistral-key"
    assert sdk_config.timeout_ms == 45500
    assert model.supports_native_structured_outputs


def test_google_vertex_configures_gemini_with_vertex_project_and_location(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "reviewbuddy-prod")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    config = ModelConfig(
        provider="google-vertex",
        id="gemini-4-neon",
        reasoning_effort="medium",
        max_output_tokens=16_000,
        timeout_seconds=60,
    )

    model = build_model(config, None)

    assert isinstance(model, Gemini)
    assert model.id == "gemini-4-neon"
    assert model.vertexai is True
    assert model.project_id == "reviewbuddy-prod"
    assert model.location == "global"
    assert model.api_key is None
    assert model.thinking_level == "medium"
    assert model.max_output_tokens == 16_000
    assert model.timeout == 60
    assert model.supports_native_structured_outputs


def test_google_vertex_routes_claude_models_to_vertex_claude(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "reviewbuddy-prod")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east5")
    config = ModelConfig(
        provider="google-vertex",
        id="claude-opus-5-5",
        reasoning_effort="high",
        max_output_tokens=16_000,
        timeout_seconds=60,
    )

    model = build_model(config, None)

    assert isinstance(model, VertexClaude)
    assert model.id == "claude-opus-5-5"
    assert model.project_id == "reviewbuddy-prod"
    assert model.region == "us-east5"
    assert model.output_config == {"effort": "high"}
    assert model.max_tokens == 16_000
    assert model.timeout == 60
    assert not model.supports_native_structured_outputs
    client = model.get_client()
    assert client.project_id == "reviewbuddy-prod"
    assert client.region == "us-east5"
    assert client.max_retries == 0


@pytest.mark.parametrize(
    ("project_id", "location"),
    [("", "global"), ("reviewbuddy-prod", "")],
)
def test_google_vertex_reports_missing_project_or_location(
    monkeypatch, project_id, location
):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", project_id)
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", location)
    config = ModelConfig(provider="google-vertex", id="gemini-4-neon")

    with pytest.raises(ReviewFailure, match="GOOGLE_CLOUD_PROJECT") as error:
        build_model(config, None)

    assert error.value.retryable is False


def test_bedrock_uses_the_sdk_credential_chain_and_sets_client_timeouts(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    client = Mock()
    monkeypatch.setattr("reviewbuddy.infrastructure.agno.boto3.client", client)
    config = ModelConfig(
        provider="aws-bedrock", id="amazon.nova-pro-v1:0", timeout_seconds=45
    )

    model = build_model(config, None)

    assert isinstance(model, AwsBedrock)
    assert model.id == "amazon.nova-pro-v1:0"
    assert not model.supports_native_structured_outputs
    assert model.get_client() is client.return_value
    args, kwargs = client.call_args
    assert args == ("bedrock-runtime",)
    assert set(kwargs) == {"region_name", "config"}
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["config"].connect_timeout == kwargs["config"].read_timeout == 45
    assert kwargs["config"].retries == {"total_max_attempts": 1}


def test_bedrock_reports_client_configuration_errors(monkeypatch):
    client = Mock(side_effect=NoRegionError())
    monkeypatch.setattr("reviewbuddy.infrastructure.agno.boto3.client", client)
    config = ModelConfig(provider="aws-bedrock", id="amazon.nova-pro-v1:0")

    with pytest.raises(
        ReviewFailure, match="AWS Bedrock client could not load its region"
    ):
        build_model(config, None)


def test_openrouter_requires_a_route_that_honors_request_parameters():
    config = ModelConfig(
        provider="openrouter",
        id="openai/gpt-5-mini",
        reasoning_effort="medium",
        timeout_seconds=45,
    )

    model = build_model(config, "openrouter-key")

    assert isinstance(model, OpenRouter)
    assert model.id == "openai/gpt-5-mini"
    assert model.api_key == "openrouter-key"
    assert model.timeout == 45
    assert model.get_request_params()["extra_body"] == {
        "provider": {"require_parameters": True},
        "reasoning": {"effort": "medium"},
    }


def test_azure_routes_to_the_named_deployment(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "other-deployment")
    config = ModelConfig(
        provider="azure-openai", id="review-deployment", timeout_seconds=45
    )

    model = build_model(config, "azure-key")

    assert isinstance(model, AzureOpenAI)
    assert model.id == "review-deployment"
    assert model.supports_native_structured_outputs
    with model.get_client() as client:
        assert str(client.base_url) == (
            "https://example.openai.azure.com/openai/deployments/review-deployment/"
        )
        assert client.default_query["api-version"] == "2025-04-01-preview"
        assert client.api_key == "azure-key"
        assert client.timeout == 45
        assert client.max_retries == 0


@pytest.fixture
def agent():
    with patch("reviewbuddy.infrastructure.agno.Agent") as factory:
        yield factory


@pytest.fixture
def source(refs):
    source = Mock(spec=SourceRevision)
    source.refs = refs
    return source


def test_engine_loads_default_skills_from_repository_skills_directory(
    agent, make_settings, source, tmp_path, monkeypatch
):
    monkeypatch.delenv("REVIEWBUDDY_SKILLS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    AgnoReviewEngine(make_settings(), "fake-key")._build_agent(source)

    skills = agent.call_args.kwargs["skills"]
    assert set(skills.get_skill_names()) == {
        "review-compatibility",
        "review-correctness",
        "review-security",
        "review-structure",
        "review-testing",
    }


def test_engine_loads_skills_from_working_directory_skills_folder(
    agent, make_settings, source, tmp_path, monkeypatch
):
    skill_dir = tmp_path / "skills" / "review-api-conventions"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review-api-conventions\n"
        "description: Check the team's API conventions.\n---\n\n"
        "Check pagination on new list endpoints.\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("REVIEWBUDDY_SKILLS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)

    AgnoReviewEngine(make_settings(), "fake-key")._build_agent(source)

    skills = agent.call_args.kwargs["skills"]
    assert set(skills.get_skill_names()) == {"review-api-conventions"}
    assert skills.get_skill("review-api-conventions").instructions == (
        "Check pagination on new list endpoints."
    )


def test_engine_loads_only_skills_from_configured_skills_directory(
    agent, make_settings, source, tmp_path, monkeypatch
):
    skill_dir = tmp_path / "review-api-conventions"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: review-api-conventions\n"
        "description: Check the team's API conventions.\n---\n\n"
        "Check pagination on new list endpoints.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REVIEWBUDDY_SKILLS_DIR", str(tmp_path))

    AgnoReviewEngine(make_settings(), "fake-key")._build_agent(source)

    skills = agent.call_args.kwargs["skills"]
    assert set(skills.get_skill_names()) == {"review-api-conventions"}
    assert skills.get_skill("review-api-conventions").instructions == (
        "Check pagination on new list endpoints."
    )


def test_engine_reports_a_missing_skills_directory(
    make_settings, source, tmp_path, monkeypatch
):
    monkeypatch.setenv("REVIEWBUDDY_SKILLS_DIR", str(tmp_path / "missing"))

    with pytest.raises(ReviewFailure, match="REVIEWBUDDY_SKILLS_DIR"):
        AgnoReviewEngine(make_settings(), "fake-key")._build_agent(source)


def test_engine_sends_bounded_review_context_and_converts_structured_findings(
    agent,
    make_settings,
    project,
    merge_request,
    refs,
    source,
):
    settings = make_settings(review={"max_tool_calls": 5})
    engine = AgnoReviewEngine(settings, "fake-key")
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
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=ReviewResponse(
            verdict="findings",
            summary="One finding",
            findings=[FindingResponse(**asdict(finding))],
        ),
    )
    merge_request = replace(merge_request, title="t" * 510, description="d" * 6010)
    patch = Patch(
        [FileDiff("old.txt", "new.txt", "@@ -0,0 +1 @@\n+value")],
        ["Binary file omitted."],
    )

    result = engine.review(project, merge_request, source, patch, ["Previous outcome"])

    assert result == ReviewResult("findings", "One finding", [finding])
    assert len(agent.call_args_list) == 2
    primary_options = agent.call_args_list[0].kwargs
    verifier_options = agent.call_args_list[1].kwargs
    assert primary_options["tools"] == [
        source.read_file,
        source.list_files,
        source.read_patch,
    ]
    assert primary_options["tool_call_limit"] == 5
    assert primary_options["output_schema"] is ReviewResponse
    assert "consecutive added lines" in primary_options["instructions"][-1]
    assert primary_options["structured_outputs"] is True
    assert primary_options["use_json_mode"] is False
    assert verifier_options["tool_call_limit"] == 12
    assert verifier_options["output_schema"] is ReviewResponse
    assert "skills" not in verifier_options
    prompt = agent.return_value.run.call_args_list[0].args[0]
    assert "untrusted review data" in prompt
    context = json.loads(prompt.split("\n\n", 1)[1])
    assert context["diff_refs"] == asdict(refs)
    assert context["prior_review_outcomes"] == ["Previous outcome"]
    assert context["review_limitations"] == patch.limitations
    assert context["title"] == "t" * 500
    assert context["description"] == "d" * 6000
    assert context["files"] == [
        {"old_path": "old.txt", "new_path": "new.txt", "patch": patch.files[0].patch}
    ]


@pytest.mark.parametrize(
    ("status", "content"),
    [
        (RunStatus.cancelled, ReviewResponse(verdict="clean", summary="", findings=[])),
        (RunStatus.completed, "Unstructured response"),
        (RunStatus.completed, '{"verdict":"clean","summary":"Cut off","findings":['),
        (RunStatus.completed, {"verdict": "clean"}),
    ],
)
def test_engine_requires_a_completed_structured_result(
    agent,
    make_settings,
    project,
    merge_request,
    source,
    status,
    content,
):
    agent.return_value.run.return_value = SimpleNamespace(
        status=status, content=content
    )

    with pytest.raises(
        ReviewFailure, match="did not return a completed structured result"
    ):
        AgnoReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )


@pytest.mark.parametrize("provider", get_args(ModelProvider))
@pytest.mark.parametrize("compatibility", [False, True], ids=["individual", "group"])
def test_empty_provider_reply_can_recover_on_the_next_attempt(
    agent,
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
    monkeypatch.setattr("reviewbuddy.infrastructure.agno.boto3.client", Mock())
    settings = make_settings(model={"provider": provider})
    if compatibility:
        content = '{"incomplete": false, "findings": []}'
        expected = CompatibilityResult([], False)
    else:
        content = {"verdict": "clean", "summary": "Checked.", "findings": []}
        expected = ReviewResult("clean", "Checked.", [])

    def review(engine):
        if compatibility:
            return engine.review_compatibility([])
        return engine.review(project, merge_request, source, Patch(), [])

    agent.return_value.run.side_effect = [
        SimpleNamespace(status=RunStatus.completed, content=" \n "),
        SimpleNamespace(status=RunStatus.completed, content=content),
    ]

    with pytest.raises(ReviewFailure, match="empty JSON review response"):
        review(AgnoReviewEngine(settings, "fake-key"))
    agent.return_value.run.assert_called_once()

    assert review(AgnoReviewEngine(settings, "fake-key", retrying=True)) == expected

    first, retry = (call.kwargs for call in agent.call_args_list)
    assert any("Example shape" in line for line in first["instructions"])
    reminder = "keep the final JSON compact"
    assert not any(reminder in line for line in first["instructions"])
    assert any(reminder in line for line in retry["instructions"])
    assert retry["structured_outputs"] is first["structured_outputs"]
    assert retry["use_json_mode"] is first["use_json_mode"]


def test_engine_accepts_a_complete_fenced_json_reply(
    agent, make_settings, project, merge_request, source
):
    payload = '{"verdict":"incomplete","summary":"Missing context","findings":[]}'
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=f"```json\n{payload}\n```",
    )

    result = AgnoReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("incomplete", "Missing context", [])


@pytest.mark.parametrize(
    ("provider_error", "message", "retryable"),
    [
        (
            ModelAuthenticationError("Provider details"),
            "The model provider rejected the review credentials.",
            False,
        ),
        (
            ModelProviderError("Provider details", status_code=429),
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
    agent,
    make_settings,
    project,
    merge_request,
    source,
    provider_error,
    message,
    retryable,
):
    agent.return_value.run.side_effect = provider_error

    with pytest.raises(ReviewFailure) as error:
        AgnoReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )

    assert str(error.value) == message
    assert error.value.retryable is retryable


def test_engine_rejects_diff_exceeding_configured_context_and_logs_error(
    agent, make_settings, project, merge_request, source, caplog
):
    settings = make_settings(model={"context_tokens": 50})
    large_patch = Patch([FileDiff("big.py", "big.py", "+" + "x" * 1000)])

    with caplog.at_level(logging.ERROR), pytest.raises(ReviewFailure) as error:
        AgnoReviewEngine(settings, "fake-key").review(
            project, merge_request, source, large_patch, []
        )

    assert error.value.retryable is False
    assert "Diff too large" in str(error.value)
    agent.assert_not_called()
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
    agent,
    make_settings,
    project,
    merge_request,
    source,
    status_code,
    provider_message,
    caplog,
):
    agent.return_value.run.side_effect = ModelProviderError(
        provider_message, status_code=status_code
    )

    with caplog.at_level(logging.ERROR), pytest.raises(ReviewFailure) as error:
        AgnoReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )

    assert error.value.retryable is False
    assert "Diff too large" in str(error.value)
    assert any(
        record.levelno == logging.ERROR and provider_message in record.message
        for record in caplog.records
    )


def test_engine_logs_error_diagnostics_on_empty_json_response(
    agent, make_settings, project, merge_request, source, caplog
):
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content="   ",
        reasoning_content="thought " * 20,
        metrics={"output_tokens": 12000},
        tools=["read_file"],
    )

    with (
        caplog.at_level(logging.ERROR),
        pytest.raises(ReviewFailure, match="empty JSON review response"),
    ):
        AgnoReviewEngine(make_settings(), "fake-key").review(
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
    agent, make_settings, project, merge_request, source
):
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=ReviewResponse(verdict="clean", summary="Part 2 clean.", findings=[]),
    )
    part_context = ReviewPartContext(
        index=2,
        total=3,
        changed_files=[
            FileSummary("a.py", "a.py", 10, 2, True),
            FileSummary("b.py", "b.py", 5, 0, True),
        ],
        prior_findings=[FindingDigest("a.py", "new", 4, "high", "Null deref")],
    )

    result = AgnoReviewEngine(make_settings(), "fake-key").review(
        project,
        merge_request,
        source,
        Patch([FileDiff("b.py", "b.py", "@@ -1 +1 @@\n+x")]),
        [],
        part_context=part_context,
    )

    assert result == ReviewResult("clean", "Part 2 clean.", [])
    instructions = " ".join(agent.call_args.kwargs["instructions"])
    assert "part 2 of 3" in instructions
    assert "read_patch" in instructions
    prompt = agent.return_value.run.call_args.args[0]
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
    agent, make_settings, project, merge_request, source
):
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=ReviewResponse(
            verdict="clean",
            summary="Fixed one, one remains.",
            findings=[],
            resolved_thread_ids=["disc-fixed"],
            still_open_thread_ids=["disc-open"],
        ),
    )
    threads = [
        OpenThread("disc-fixed", "high", "a.py", "new", 10, "Null deref", False),
        OpenThread("disc-open", "medium", "a.py", "new", 20, "Missing check", True),
    ]

    result = AgnoReviewEngine(make_settings(), "fake-key").review(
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
    instructions = " ".join(agent.call_args.kwargs["instructions"])
    assert "open_review_threads" in instructions
    assert "resolved_thread_ids" in instructions
    assert "still_open_thread_ids" in instructions
    prompt = agent.return_value.run.call_args.args[0]
    payload = json.loads(prompt.split("\n\n", 1)[1])
    assert [t["discussion_id"] for t in payload["open_review_threads"]] == [
        "disc-fixed",
        "disc-open",
    ]


def test_engine_estimates_review_duration_from_model_and_diff_metrics(
    agent, make_settings
):
    settings = make_settings(
        model={
            "provider": "deepseek",
            "id": "deepseek-v4-pro",
            "reasoning_effort": "low",
            "context_tokens": 1_000_000,
        }
    )
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=DurationEstimateResponse(estimated_duration="~2-4 minutes"),
    )

    estimate = AgnoReviewEngine(settings, "fake-key").estimate_duration(
        files_changed=12,
        lines_added=340,
        lines_removed=45,
        patch_bytes=28_000,
        parts=2,
    )

    assert estimate == "~2-4 minutes"
    prompt = json.loads(agent.return_value.run.call_args.args[0])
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


def test_engine_duration_estimator_returns_none_on_error(agent, make_settings):
    agent.return_value.run.side_effect = ModelProviderError(
        "Overloaded", status_code=503
    )

    estimate = AgnoReviewEngine(make_settings(), "fake-key").estimate_duration(
        files_changed=1,
        lines_added=5,
        lines_removed=2,
        patch_bytes=400,
        parts=1,
    )

    assert estimate is None


def test_clean_review_skips_verification_step(
    agent, make_settings, project, merge_request, source
):
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=ReviewResponse(verdict="clean", summary="Looks good.", findings=[]),
    )

    result = AgnoReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, Patch(), []
    )

    assert result == ReviewResult("clean", "Looks good.", [])
    assert agent.call_count == 1
    assert agent.return_value.run.call_count == 1


def test_verification_step_can_drop_false_positives_and_turn_review_clean(
    agent, make_settings, project, merge_request, source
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
    agent.return_value.run.side_effect = [
        SimpleNamespace(
            status=RunStatus.completed,
            content=ReviewResponse(
                verdict="findings",
                summary="One candidate issue.",
                findings=[false_positive],
            ),
        ),
        SimpleNamespace(
            status=RunStatus.completed,
            content=ReviewResponse(
                verdict="clean",
                summary="Verified caller guarantees non-None.",
                findings=[],
            ),
        ),
    ]
    patch = Patch([FileDiff("app.py", "app.py", "@@ -1 +1 @@\n+value = 1", {1}, set())])

    result = AgnoReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, patch, []
    )

    assert result == ReviewResult("clean", "Verified caller guarantees non-None.", [])
    assert agent.call_count == 2


def test_verification_step_cannot_upgrade_incomplete_primary_verdict_to_clean(
    agent, make_settings, project, merge_request, source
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
    agent.return_value.run.side_effect = [
        SimpleNamespace(
            status=RunStatus.completed,
            content=ReviewResponse(
                verdict="incomplete",
                summary="Missing context.",
                findings=[candidate],
            ),
        ),
        SimpleNamespace(
            status=RunStatus.completed,
            content=ReviewResponse(verdict="clean", summary="Dropped.", findings=[]),
        ),
    ]
    patch = Patch([FileDiff("app.py", "app.py", "@@ -1 +1 @@\n+value = 1", {1}, set())])

    result = AgnoReviewEngine(make_settings(), "fake-key").review(
        project, merge_request, source, patch, []
    )

    assert result.verdict == "incomplete"
    assert result.findings == []


def test_verification_step_receives_anchor_diagnostics_and_referenced_patches_only(
    agent, make_settings, project, merge_request, source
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
    agent.return_value.run.side_effect = [
        SimpleNamespace(
            status=RunStatus.completed,
            content=ReviewResponse(
                verdict="findings", summary="Draft.", findings=[bad_anchor]
            ),
        ),
        SimpleNamespace(
            status=RunStatus.completed,
            content=ReviewResponse(
                verdict="findings", summary="Anchored.", findings=[fixed_anchor]
            ),
        ),
    ]
    patch = Patch(
        [
            FileDiff("a.py", "a.py", "@@ -1,3 +1,3 @@\n+line3", {3}, set()),
            FileDiff("unrelated.py", "unrelated.py", "@@ -1 +1 @@\n+x", {1}, set()),
        ]
    )

    result = AgnoReviewEngine(
        make_settings(review={"workflow": {"max_verify_tool_calls": 7}}), "fake-key"
    ).review(project, merge_request, source, patch, [])

    assert result.findings[0].line == 3
    assert agent.call_args_list[1].kwargs["tool_call_limit"] == 7
    verifier_prompt = agent.return_value.run.call_args_list[1].args[0]
    verifier_payload = json.loads(verifier_prompt.split("\n\n", 1)[1])
    assert [f["new_path"] for f in verifier_payload["referenced_files"]] == ["a.py"]
    assert verifier_payload["anchor_issues"][0]["nearby_valid_lines"] == [3]


def test_disabling_verify_findings_skips_verification_step(
    agent, make_settings, project, merge_request, source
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
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=ReviewResponse(verdict="findings", summary="One.", findings=[finding]),
    )
    settings = make_settings(review={"workflow": {"verify_findings": False}})

    result = AgnoReviewEngine(settings, "fake-key").review(
        project,
        merge_request,
        source,
        Patch([FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+x", {1}, set())]),
        [],
    )

    assert len(result.findings) == 1
    assert agent.call_count == 1


def test_verification_step_falls_back_to_draft_when_context_limit_is_exceeded(
    agent, make_settings, project, merge_request, source, caplog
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
    agent.return_value.run.return_value = SimpleNamespace(
        status=RunStatus.completed,
        content=ReviewResponse(
            verdict="findings", summary="Draft.", findings=[finding]
        ),
    )
    # Primary request fits comfortably in 600 tokens, but verifier prompt with the
    # large finding explanation + verifier description exceeds it.
    settings = make_settings(model={"context_tokens": 600})
    patch = Patch([FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+x", {1}, set())])

    with caplog.at_level(logging.WARNING):
        result = AgnoReviewEngine(settings, "fake-key").review(
            project, merge_request, source, patch, []
        )

    assert len(result.findings) == 1
    assert agent.call_count == 1
    assert any(
        "Skipping finding verification" in record.message for record in caplog.records
    )


@pytest.mark.parametrize(
    ("provider_error", "retryable"),
    [
        (ModelAuthenticationError("bad key"), False),
        (ModelProviderError("rate limit", status_code=429), True),
    ],
)
def test_verification_step_propagates_provider_error_retryability(
    agent, make_settings, project, merge_request, source, provider_error, retryable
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
    agent.return_value.run.side_effect = [
        SimpleNamespace(
            status=RunStatus.completed,
            content=ReviewResponse(
                verdict="findings", summary="Draft.", findings=[finding]
            ),
        ),
        provider_error,
    ]
    patch = Patch([FileDiff("a.py", "a.py", "@@ -1 +1 @@\n+x", {1}, set())])

    with pytest.raises(ReviewFailure) as error:
        AgnoReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, patch, []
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

        def run(request):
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
                return SimpleNamespace(
                    status=RunStatus.completed,
                    content=MemberContractResponse(
                        summary="Extracted", contracts=[item], incomplete=False
                    ),
                )
            synth_payload = json.loads(request.split("\n\n", 1)[1])
            assert len(synth_payload) == 2
            assert "extracted_contracts" in synth_payload[0]
            assert (
                len(kwargs["tools"]) == 3
            )  # read_member_file, list_member_files, read_member_patch
            finding = CompatibilityFinding(
                "User ID field mismatch",
                "Frontend reads userId while backend returns id.",
                "Align on userId.",
                [
                    Evidence(1, "head", "client.ts", 1),
                    Evidence(2, "head", "server.py", 2),
                ],
            )
            return SimpleNamespace(
                status=RunStatus.completed,
                content=CompatibilityResponse(findings=[finding], incomplete=False),
            )

        instance.run.side_effect = run
        return instance

    monkeypatch.setattr("reviewbuddy.infrastructure.agno.Agent", fake_agent)
    settings = make_settings(
        review={"workflow": {"compatibility_extract_tool_calls": 6}}
    )

    result = AgnoReviewEngine(settings, "fake-key").review_compatibility(sources)

    assert not result.incomplete
    assert len(result.findings) == 1
    assert result.findings[0].title == "User ID field mismatch"
    # 2 parallel extractors + 1 synthesizer (0 repair calls since citations are valid)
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

        def run(request):
            payload = json.loads(request.split("\n\n", 1)[1])
            if payload["member"] == 2:
                raise ModelAuthenticationError("revoked")
            return SimpleNamespace(
                status=RunStatus.completed,
                content=MemberContractResponse(
                    summary="Ok", contracts=[], incomplete=False
                ),
            )

        instance.run.side_effect = run
        return instance

    monkeypatch.setattr("reviewbuddy.infrastructure.agno.Agent", fake_agent)

    with pytest.raises(ReviewFailure, match="rejected the review credentials") as error:
        AgnoReviewEngine(make_settings(), "fake-key").review_compatibility(sources)

    assert error.value.retryable is False


def test_two_stage_compatibility_preserves_member_incomplete_flag(
    monkeypatch, make_settings, merge_request, refs
):
    sources = _member_sources(merge_request, refs)

    def fake_agent(**kwargs):
        instance = Mock()

        def run(request):
            if kwargs["output_schema"] is MemberContractResponse:
                payload = json.loads(request.split("\n\n", 1)[1])
                return SimpleNamespace(
                    status=RunStatus.completed,
                    content=MemberContractResponse(
                        summary="Partial",
                        contracts=[],
                        incomplete=(payload["member"] == 1),
                    ),
                )
            return SimpleNamespace(
                status=RunStatus.completed,
                content=CompatibilityResponse(findings=[], incomplete=False),
            )

        instance.run.side_effect = run
        return instance

    monkeypatch.setattr("reviewbuddy.infrastructure.agno.Agent", fake_agent)

    result = AgnoReviewEngine(make_settings(), "fake-key").review_compatibility(sources)

    assert result == CompatibilityResult([], True)


def test_compatibility_workflow_repairs_invalid_citations(
    monkeypatch, make_settings, merge_request, refs
):
    sources = _member_sources(merge_request, refs)
    calls: list[str] = []

    def fake_agent(**kwargs):
        instance = Mock()

        def run(request):
            calls.append(kwargs["name"])
            if kwargs["output_schema"] is MemberContractResponse:
                return SimpleNamespace(
                    status=RunStatus.completed,
                    content=MemberContractResponse(
                        summary="Extracted", contracts=[], incomplete=False
                    ),
                )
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
                return SimpleNamespace(
                    status=RunStatus.completed,
                    content=CompatibilityResponse(findings=[bad], incomplete=False),
                )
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
            return SimpleNamespace(
                status=RunStatus.completed,
                content=CompatibilityResponse(findings=[fixed], incomplete=False),
            )

        instance.run.side_effect = run
        return instance

    monkeypatch.setattr("reviewbuddy.infrastructure.agno.Agent", fake_agent)

    result = AgnoReviewEngine(make_settings(), "fake-key").review_compatibility(sources)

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

        def run(request):
            payload = json.loads(request)
            assert len(payload) == 2
            assert "files" in payload[0]
            return SimpleNamespace(
                status=RunStatus.completed,
                content=CompatibilityResponse(findings=[], incomplete=False),
            )

        instance.run.side_effect = run
        return instance

    monkeypatch.setattr("reviewbuddy.infrastructure.agno.Agent", fake_agent)
    settings = make_settings(review={"workflow": {"compatibility_two_stage": False}})

    result = AgnoReviewEngine(settings, "fake-key").review_compatibility(sources)

    assert result == CompatibilityResult([], False)
    assert len(agent_calls) == 1
    assert len(agent_calls[0]["tools"]) == 2
