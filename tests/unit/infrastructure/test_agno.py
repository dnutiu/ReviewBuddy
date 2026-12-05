"""Verify how model context, structured output, and errors cross the adapter."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from agno.exceptions import ModelAuthenticationError, ModelProviderError
from agno.models.anthropic import Claude
from agno.models.google import Gemini
from agno.models.openai import OpenAIResponses
from agno.run.base import RunStatus

from reviewbuddy.application.ports import ReviewFailure, SourceRevision
from reviewbuddy.config import ModelConfig
from reviewbuddy.domain.reviews import (
    CodeSuggestion,
    FileDiff,
    Finding,
    Patch,
    ReviewResult,
)
from reviewbuddy.infrastructure.agno import (
    AgnoReviewEngine,
    FindingResponse,
    ReviewResponse,
    build_model,
)


@pytest.mark.parametrize(
    ("provider", "model_id", "model_class", "effort_field", "effort"),
    [
        ("openai", "gpt-6-luna", OpenAIResponses, "reasoning_effort", "medium"),
        ("anthropic", "claude-opus-5-5", Claude, "output_config", {"effort": "medium"}),
        ("google", "gemini-4-neon", Gemini, "thinking_level", "medium"),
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


@pytest.fixture
def agent():
    with patch("reviewbuddy.infrastructure.agno.Agent") as factory:
        yield factory


@pytest.fixture
def source(refs):
    source = Mock(spec=SourceRevision)
    source.refs = refs
    return source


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
    options = agent.call_args.kwargs
    assert options["tools"] == [source.read_file, source.list_files]
    assert options["tool_call_limit"] == 5
    assert options["output_schema"] is ReviewResponse
    assert "consecutive added lines" in options["instructions"][-1]
    assert options["structured_outputs"] is True
    assert options["use_json_mode"] is False
    prompt = agent.return_value.run.call_args.args[0]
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


@pytest.mark.parametrize(
    ("provider_error", "message"),
    [
        (
            ModelAuthenticationError("Provider details"),
            "The model provider rejected the review credentials.",
        ),
        (
            ModelProviderError("Provider details", status_code=429),
            "The model provider failed with status 429.",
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
):
    agent.return_value.run.side_effect = provider_error

    with pytest.raises(ReviewFailure) as error:
        AgnoReviewEngine(make_settings(), "fake-key").review(
            project, merge_request, source, Patch(), []
        )

    assert str(error.value) == message
