"""Verify LangChain model provider configuration, context limits, and error mapping."""

import logging
from unittest.mock import Mock

import anthropic
import httpx
import ollama
import openai
import pytest
from botocore.exceptions import ClientError, NoRegionError
from google.auth.exceptions import DefaultCredentialsError, RefreshError
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_openrouter import ChatOpenRouter
from langchain_xai import ChatXAI

from reviewbuddy.application.ports import ReviewFailure
from reviewbuddy.config import ModelConfig
from reviewbuddy.infrastructure.llm_models import (
    ReviewDeepSeekChat,
    build_model,
    check_context_limit,
    effective_context_tokens,
    map_provider_error,
    supports_native_structured_output,
)


def _dummy_response(status_code: int) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=httpx.Request("POST", "https://api.example.test/v1/chat"),
    )


@pytest.mark.parametrize(
    (
        "provider",
        "model_id",
        "model_class",
        "key_attr",
        "timeout_attr",
        "effort_attr",
        "effort",
    ),
    [
        (
            "openai",
            "gpt-6-luna",
            ChatOpenAI,
            "openai_api_key",
            "request_timeout",
            "reasoning",
            {"effort": "medium"},
        ),
        (
            "anthropic",
            "claude-opus-5-5",
            ChatAnthropic,
            "anthropic_api_key",
            "default_request_timeout",
            "output_config",
            {"effort": "medium"},
        ),
        (
            "google",
            "gemini-4-neon",
            ChatGoogleGenerativeAI,
            "google_api_key",
            "timeout",
            "reasoning_effort",
            "medium",
        ),
        (
            "xai",
            "grok-4.5",
            ChatXAI,
            "xai_api_key",
            "request_timeout",
            "reasoning_effort",
            "medium",
        ),
    ],
)
def test_model_factory_applies_provider_settings(
    provider, model_id, model_class, key_attr, timeout_attr, effort_attr, effort
):
    config = ModelConfig(
        provider=provider, id=model_id, reasoning_effort="medium", timeout_seconds=45
    )

    model = build_model(config, "fake-key")

    assert isinstance(model, model_class)
    assert getattr(model, key_attr).get_secret_value() == "fake-key"
    assert getattr(model, timeout_attr) == 45
    assert getattr(model, effort_attr) == effort
    assert model.max_retries == 0
    assert supports_native_structured_output(config) is True


def test_openai_uses_responses_api_and_disables_storage_and_parallel_tools():
    config = ModelConfig(
        provider="openai", id="gpt-6-luna", reasoning_effort="high", timeout_seconds=45
    )

    model = build_model(config, "openai-key")

    assert isinstance(model, ChatOpenAI)
    assert model.use_responses_api is True
    assert model.store is False
    assert model.truncation == "disabled"
    assert model.model_kwargs["parallel_tool_calls"] is False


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

    assert isinstance(model, ChatOllama)
    assert model.model == "gpt-oss:20b"
    assert model.base_url == "http://ollama:11434"
    assert model.num_predict == 16_000
    assert model.num_ctx == 131_072
    assert model.client_kwargs == {"timeout": 180}
    assert supports_native_structured_output(config) is True


def test_deepseek_defaults_to_384k_output_and_1m_context_and_preserves_reasoning():
    config = ModelConfig(
        provider="deepseek",
        id="deepseek-v4-pro",
        reasoning_effort="high",
    )

    model = build_model(config, "deepseek-key")

    assert isinstance(model, ReviewDeepSeekChat)
    assert model.max_tokens == 393_216
    assert model.extra_body == {
        "response_format": {"type": "json_object"},
        "thinking": {"type": "enabled"},
    }
    assert effective_context_tokens(config) == 1_000_000
    assert supports_native_structured_output(config) is False

    payload = model._get_request_payload(
        [
            HumanMessage(content="Review"),
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "read_file", "args": {}}],
                additional_kwargs={"reasoning_content": "Inspect settings"},
            ),
            ToolMessage(content="enabled = True", tool_call_id="call_1"),
        ]
    )
    assert payload["messages"][1]["reasoning_content"] == "Inspect settings"


@pytest.mark.parametrize(
    ("provider", "attr"),
    [
        ("openai", "max_tokens"),
        ("anthropic", "max_tokens"),
        ("google", "max_output_tokens"),
        ("google-vertex", "max_output_tokens"),
        ("deepseek", "max_tokens"),
        ("ollama", "num_predict"),
        ("mistral", "max_tokens"),
        ("xai", "max_tokens"),
        ("aws-bedrock", "max_tokens"),
        ("openrouter", "max_tokens"),
        ("azure-openai", "max_tokens"),
    ],
)
def test_all_providers_apply_configured_max_output_tokens(provider, attr, monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "example-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    mock_boto = Mock()
    mock_boto.return_value.meta.region_name = "us-east-1"
    monkeypatch.setattr("reviewbuddy.infrastructure.llm_models.boto3.client", mock_boto)
    config = ModelConfig(
        provider=provider,
        id="test-model",
        context_tokens=200_000,
        max_output_tokens=24_000,
    )

    model = build_model(config, "fake-key")

    assert getattr(model, attr) == 24_000
    assert effective_context_tokens(config) == 200_000


def test_mistral_configures_integer_timeout_and_zero_retries():
    config = ModelConfig(
        provider="mistral", id="mistral-large-latest", timeout_seconds=45.5
    )

    model = build_model(config, "mistral-key")

    assert isinstance(model, ChatMistralAI)
    assert model.model == "mistral-large-latest"
    assert model.mistral_api_key.get_secret_value() == "mistral-key"
    assert model.timeout == 46
    assert model.max_retries == 0
    assert supports_native_structured_output(config) is True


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

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model == "gemini-4-neon"
    assert model.vertexai is True
    assert model.project == "reviewbuddy-prod"
    assert model.location == "global"
    assert model.reasoning_effort == "medium"
    assert model.max_output_tokens == 16_000
    assert model.timeout == 60
    assert supports_native_structured_output(config) is True


def test_google_vertex_routes_claude_models_to_anthropic_vertex(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "reviewbuddy-prod")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east5")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    config = ModelConfig(
        provider="google-vertex",
        id="claude-opus-5-5",
        reasoning_effort="high",
        max_output_tokens=16_000,
        timeout_seconds=60,
    )

    model = build_model(config, None)

    assert isinstance(model, ChatAnthropic)
    assert isinstance(model.client, anthropic.AnthropicVertex)
    assert model.model == "claude-opus-5-5"
    assert model.client.project_id == "reviewbuddy-prod"
    assert model.client.region == "us-east5"
    assert model.client.max_retries == 0
    assert model.output_config == {"effort": "high"}
    assert model.max_tokens == 16_000
    assert model.default_request_timeout == 60
    assert supports_native_structured_output(config) is False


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
    client.return_value.meta.region_name = "us-east-1"
    monkeypatch.setattr("reviewbuddy.infrastructure.llm_models.boto3.client", client)
    config = ModelConfig(
        provider="aws-bedrock", id="amazon.nova-pro-v1:0", timeout_seconds=45
    )

    model = build_model(config, None)

    assert isinstance(model, ChatBedrockConverse)
    assert model.model_id == "amazon.nova-pro-v1:0"
    assert model.max_tokens == 4_096
    assert supports_native_structured_output(config) is False
    assert model.client is client.return_value
    args, kwargs = client.call_args
    assert args == ("bedrock-runtime",)
    assert set(kwargs) == {"region_name", "config"}
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["config"].connect_timeout == kwargs["config"].read_timeout == 45
    assert kwargs["config"].retries == {"total_max_attempts": 1}


def test_bedrock_reports_client_configuration_errors(monkeypatch):
    client = Mock(side_effect=NoRegionError())
    monkeypatch.setattr("reviewbuddy.infrastructure.llm_models.boto3.client", client)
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

    assert isinstance(model, ChatOpenRouter)
    assert model.model_name == "openai/gpt-5-mini"
    assert model.openrouter_api_key.get_secret_value() == "openrouter-key"
    assert model.request_timeout == 45_000
    assert model.max_retries == 0
    assert model._default_params["provider"] == {"require_parameters": True}
    assert model._default_params["reasoning"] == {"effort": "medium"}


def test_azure_routes_to_the_named_deployment(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "other-deployment")
    config = ModelConfig(
        provider="azure-openai", id="review-deployment", timeout_seconds=45
    )

    model = build_model(config, "azure-key")

    assert isinstance(model, AzureChatOpenAI)
    assert model.deployment_name == "review-deployment"
    assert supports_native_structured_output(config) is True
    assert str(model.root_client.base_url) == (
        "https://example.openai.azure.com/openai/deployments/review-deployment/"
    )
    assert model.root_client.default_query["api-version"] == "2025-04-01-preview"
    assert model.root_client.api_key == "azure-key"
    assert model.root_client.timeout == 45
    assert model.root_client.max_retries == 0


def test_check_context_limit_raises_non_retryable_failure_and_logs(caplog):
    config = ModelConfig(provider="openai", id="gpt-6-luna", context_tokens=20)

    with caplog.at_level(logging.ERROR), pytest.raises(ReviewFailure) as error:
        check_context_limit(config, "system", "x" * 200)

    assert error.value.retryable is False
    assert "Diff too large" in str(error.value)
    assert any(
        record.levelno == logging.ERROR and "context_tokens" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize(
    ("provider_error", "message", "retryable"),
    [
        (
            openai.AuthenticationError(
                "Secret provider detail", response=_dummy_response(401), body=None
            ),
            "The model provider rejected the review credentials.",
            False,
        ),
        (
            anthropic.AuthenticationError(
                "Secret provider detail", response=_dummy_response(401), body=None
            ),
            "The model provider rejected the review credentials.",
            False,
        ),
        (
            openai.RateLimitError(
                "Rate limited", response=_dummy_response(429), body=None
            ),
            "The model provider failed with status 429.",
            True,
        ),
        (
            openai.BadRequestError(
                "This model's maximum context length is 128000 tokens.",
                response=_dummy_response(400),
                body=None,
            ),
            "Diff too large for the configured model context.",
            False,
        ),
        (
            openai.APIStatusError(
                "Request payload too large.",
                response=_dummy_response(413),
                body=None,
            ),
            "Diff too large for the configured model context.",
            False,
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
        (
            ClientError(
                {
                    "Error": {"Code": "AccessDeniedException", "Message": "denied"},
                    "ResponseMetadata": {"HTTPStatusCode": 403},
                },
                "Converse",
            ),
            "The model provider rejected the review credentials.",
            False,
        ),
        (
            ClientError(
                {
                    "Error": {
                        "Code": "ValidationException",
                        "Message": "Input is too long for requested model.",
                    },
                    "ResponseMetadata": {"HTTPStatusCode": 400},
                },
                "Converse",
            ),
            "Diff too large for the configured model context.",
            False,
        ),
        (
            ollama.ResponseError("server error", status_code=503),
            "The model provider failed with status 503.",
            True,
        ),
        (
            httpx.ReadTimeout("timed out"),
            "The model provider request timed out.",
            True,
        ),
    ],
)
def test_map_provider_error_sanitizes_messages_and_sets_retryability(
    provider_error, message, retryable
):
    config = ModelConfig(provider="openai", id="gpt-6-luna")

    mapped = map_provider_error(config, "test", provider_error, 0.0)

    assert isinstance(mapped, ReviewFailure)
    assert str(mapped) == message
    assert mapped.retryable is retryable
