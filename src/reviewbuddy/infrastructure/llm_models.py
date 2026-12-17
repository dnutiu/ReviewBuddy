"""Build configured LangChain chat models and translate provider errors."""

import logging
import math
import re
import time
from os import getenv
from typing import Any

import anthropic
import boto3
import httpx
import ollama
import openai
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from google.auth.exceptions import DefaultCredentialsError, GoogleAuthError
from google.genai import errors as google_genai_errors
from langchain_anthropic import ChatAnthropic
from langchain_aws import ChatBedrockConverse
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_deepseek import ChatDeepSeek
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_openrouter import ChatOpenRouter
from langchain_xai import ChatXAI
from pydantic import SecretStr

from ..application.ports import ReviewFailure
from ..config import ModelConfig

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_TOKENS = 12_000
DEFAULT_BEDROCK_OUTPUT_TOKENS = 4_096
DEFAULT_DEEPSEEK_OUTPUT_TOKENS = 393_216
DEFAULT_DEEPSEEK_CONTEXT_TOKENS = 1_000_000
DIFF_TOO_LARGE_MESSAGE = "Diff too large for the configured model context."

_CONTEXT_LIMIT_ERROR = re.compile(
    r"(?:context[\s_-]*length|maximum[\s_-]*context|token[\s_-]*limit|"
    r"too[\s_-]*many[\s_-]*tokens|prompt[\s_-]*(?:is[\s_-]*)?too[\s_-]*long|"
    r"input[\s_-]*(?:is[\s_-]*)?too[\s_-]*long|request[\s_-]*(?:is[\s_-]*)?too[\s_-]*large|"
    r"exceeds?[\s_-]*(?:the[\s_-]*)?(?:model(?:'s)?[\s_-]*)?"
    r"(?:max(?:imum)?[\s_-]*)?(?:context|token|input)|"
    r"max_prompt_tokens|context_window_exceeded)",
    re.IGNORECASE,
)

_BEDROCK_AUTH_ERROR_CODES = frozenset(
    {
        "AccessDeniedException",
        "ExpiredTokenException",
        "InvalidSignatureException",
        "UnrecognizedClientException",
    }
)


class ReviewDeepSeekChat(ChatDeepSeek):
    """Preserve DeepSeek reasoning_content across multi-turn tool-call loops."""

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        messages = self._convert_input(input_).to_messages()
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        serialized_messages = payload.get("messages")
        if isinstance(serialized_messages, list):
            for source_msg, serialized in zip(
                messages, serialized_messages, strict=False
            ):
                if not isinstance(serialized, dict):
                    continue
                if serialized.get("role") == "system" and isinstance(
                    serialized.get("content"), list
                ):
                    text_parts = [
                        block.get("text", "")
                        for block in serialized["content"]
                        if isinstance(block, dict) and block.get("type") == "text"
                    ]
                    serialized["content"] = "".join(text_parts)
                if (
                    serialized.get("role") == "assistant"
                    and isinstance(source_msg, AIMessage)
                    and (
                        reasoning := source_msg.additional_kwargs.get(
                            "reasoning_content"
                        )
                    )
                    is not None
                ):
                    serialized["reasoning_content"] = reasoning
        return payload


def effective_output_tokens(config: ModelConfig) -> int:
    """Resolve the maximum output token limit for the configured model."""
    if config.max_output_tokens is not None:
        return config.max_output_tokens
    if config.provider == "deepseek":
        return DEFAULT_DEEPSEEK_OUTPUT_TOKENS
    if config.provider == "aws-bedrock":
        return DEFAULT_BEDROCK_OUTPUT_TOKENS
    return DEFAULT_OUTPUT_TOKENS


def effective_context_tokens(config: ModelConfig) -> int | None:
    """Resolve the context window token limit for the configured model."""
    if config.context_tokens is not None:
        return config.context_tokens
    if config.provider == "deepseek":
        return DEFAULT_DEEPSEEK_CONTEXT_TOKENS
    return None


def supports_native_structured_output(config: ModelConfig) -> bool:
    """Report whether the configured provider uses native structured output schemas."""
    if config.provider in {"aws-bedrock", "deepseek"}:
        return False
    return not (config.provider == "google-vertex" and config.id.startswith("claude-"))


def check_context_limit(config: ModelConfig, system_text: str, request: str) -> None:
    """Fail immediately when the serialized review exceeds the configured context."""
    context_tokens = effective_context_tokens(config)
    if context_tokens is None:
        return
    estimated_tokens = (
        len(system_text.encode("utf-8")) + len(request.encode("utf-8")) + 3
    ) // 4
    if estimated_tokens > context_tokens:
        logger.error(
            "Review request for %s/%s exceeded configured context_tokens "
            "(estimated=%s > limit=%s).",
            config.provider,
            config.id,
            estimated_tokens,
            context_tokens,
        )
        raise ReviewFailure(DIFF_TOO_LARGE_MESSAGE, retryable=False)


def _extract_status_code(error: Exception) -> int | None:
    """Extract an HTTP status code from a provider SDK exception when present."""
    for attr in ("status_code", "code"):
        value = getattr(error, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(error, "response", None)
    if isinstance(response, dict):
        metadata = response.get("ResponseMetadata")
        if isinstance(metadata, dict):
            code = metadata.get("HTTPStatusCode")
            if isinstance(code, int):
                return code
    else:
        code = getattr(response, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _is_context_length_error(status_code: int | None, error: Exception) -> bool:
    """Detect provider responses indicating that the prompt exceeded context limits."""
    if status_code == 413:
        return True
    if status_code not in {None, 400, 422}:
        return False
    details = f"{getattr(error, 'message', '')} {error}"
    return bool(_CONTEXT_LIMIT_ERROR.search(details))


def is_context_limit_text(text: str) -> bool:
    """Report whether raw provider error text indicates a context-length limit."""
    return bool(_CONTEXT_LIMIT_ERROR.search(text))


def map_provider_error(
    config: ModelConfig, label: str, error: Exception, started_at: float
) -> ReviewFailure | None:
    """Translate provider SDK errors into safe ReviewFailure instances.

    Returns None when the exception is not a recognized model provider failure.
    """
    elapsed = time.monotonic() - started_at

    if isinstance(error, DefaultCredentialsError):
        logger.error(
            "Google Cloud credentials error for %s/%s (%s) after %.1fs: %s",
            config.provider,
            config.id,
            label,
            elapsed,
            error,
        )
        return ReviewFailure(
            "The Google Vertex AI client could not load Google Cloud credentials.",
            retryable=False,
        )

    if isinstance(error, GoogleAuthError):
        logger.error(
            "Google Cloud auth error for %s/%s (%s) after %.1fs: %s",
            config.provider,
            config.id,
            label,
            elapsed,
            error,
        )
        return ReviewFailure(
            "The Google Vertex AI client could not authenticate with Google Cloud."
        )

    if isinstance(error, (openai.AuthenticationError, anthropic.AuthenticationError)):
        logger.error(
            "Model authentication error for %s/%s (%s) after %.1fs: %s",
            config.provider,
            config.id,
            label,
            elapsed,
            error,
        )
        return ReviewFailure(
            "The model provider rejected the review credentials.",
            retryable=False,
        )

    if isinstance(error, ClientError):
        status_code = _extract_status_code(error)
        error_code = str(error.response.get("Error", {}).get("Code", ""))
        logger.error(
            "AWS Bedrock error for %s/%s (%s, code=%s, status=%s) after %.1fs: %s",
            config.provider,
            config.id,
            label,
            error_code,
            status_code,
            elapsed,
            error,
        )
        if error_code in _BEDROCK_AUTH_ERROR_CODES or status_code in {401, 403}:
            return ReviewFailure(
                "The model provider rejected the review credentials.",
                retryable=False,
            )
        if _is_context_length_error(status_code, error):
            return ReviewFailure(DIFF_TOO_LARGE_MESSAGE, retryable=False)
        return ReviewFailure(
            f"The model provider failed with status {status_code or error_code or 'unknown'}."
        )

    status_code = _extract_status_code(error)
    if (
        isinstance(
            error,
            (
                openai.APIStatusError,
                anthropic.APIStatusError,
                google_genai_errors.APIError,
                httpx.HTTPStatusError,
                ollama.ResponseError,
            ),
        )
        or status_code is not None
    ):
        logger.error(
            "Model provider error for %s/%s (%s, status=%s) after %.1fs: %s",
            config.provider,
            config.id,
            label,
            status_code,
            elapsed,
            error,
        )
        if status_code in {401, 403}:
            return ReviewFailure(
                "The model provider rejected the review credentials.",
                retryable=False,
            )
        if _is_context_length_error(status_code, error):
            return ReviewFailure(DIFF_TOO_LARGE_MESSAGE, retryable=False)
        return ReviewFailure(f"The model provider failed with status {status_code}.")

    if isinstance(
        error,
        (
            openai.APITimeoutError,
            anthropic.APITimeoutError,
            httpx.TimeoutException,
            TimeoutError,
        ),
    ):
        logger.error(
            "Model provider timeout for %s/%s (%s) after %.1fs: %s",
            config.provider,
            config.id,
            label,
            elapsed,
            error,
        )
        return ReviewFailure("The model provider request timed out.")

    if isinstance(
        error,
        (
            openai.APIConnectionError,
            anthropic.APIConnectionError,
            httpx.RequestError,
            BotoCoreError,
            ollama.RequestError,
        ),
    ):
        logger.error(
            "Model provider connection error for %s/%s (%s) after %.1fs: %s",
            config.provider,
            config.id,
            label,
            elapsed,
            error,
        )
        return ReviewFailure("The worker could not connect to the model provider.")

    return None


def _secret(value: str | None) -> SecretStr | None:
    """Wrap an optional credential string in SecretStr for LangChain models."""
    return SecretStr(value) if value is not None else None


def build_model(config: ModelConfig, api_key: str | None) -> BaseChatModel:
    """Create the configured LangChain chat model with provider request options."""
    output_tokens = effective_output_tokens(config)
    context_tokens = effective_context_tokens(config)

    if config.provider == "anthropic":
        return ChatAnthropic(
            model=config.id,
            api_key=_secret(api_key),
            timeout=config.timeout_seconds,
            output_config={"effort": config.reasoning_effort}
            if config.reasoning_effort
            else None,
            max_tokens=output_tokens,
            max_retries=0,
        )

    if config.provider == "google":
        return ChatGoogleGenerativeAI(
            model=config.id,
            api_key=_secret(api_key),
            timeout=config.timeout_seconds,
            thinking_level=config.reasoning_effort,
            max_output_tokens=output_tokens,
            max_retries=0,
        )

    if config.provider == "google-vertex":
        project_id = getenv("GOOGLE_CLOUD_PROJECT", "").strip()
        location = getenv("GOOGLE_CLOUD_LOCATION", "").strip()
        if not project_id or not location:
            raise ReviewFailure(
                "GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION are required for "
                "Google Vertex AI.",
                retryable=False,
            )
        if config.id.startswith("claude-"):
            vertex_client = anthropic.AnthropicVertex(
                project_id=project_id,
                region=location,
                timeout=config.timeout_seconds,
                max_retries=0,
            )
            async_vertex_client = anthropic.AsyncAnthropicVertex(
                project_id=project_id,
                region=location,
                timeout=config.timeout_seconds,
                max_retries=0,
            )
            return ChatAnthropic(
                model=config.id,
                client=vertex_client,
                async_client=async_vertex_client,
                timeout=config.timeout_seconds,
                output_config={"effort": config.reasoning_effort}
                if config.reasoning_effort
                else None,
                max_tokens=output_tokens,
                max_retries=0,
            )
        return ChatGoogleGenerativeAI(
            model=config.id,
            vertexai=True,
            project=project_id,
            location=location,
            timeout=config.timeout_seconds,
            thinking_level=config.reasoning_effort,
            max_output_tokens=output_tokens,
            max_retries=0,
        )

    if config.provider == "deepseek":
        extra_body: dict[str, Any] = {"response_format": {"type": "json_object"}}
        if config.reasoning_effort:
            extra_body["thinking"] = {"type": "enabled"}
        return ReviewDeepSeekChat(
            model=config.id,
            api_key=_secret(api_key),
            reasoning_effort=config.reasoning_effort,
            timeout=config.timeout_seconds,
            max_retries=0,
            max_tokens=output_tokens,
            extra_body=extra_body,
        )

    if config.provider == "ollama":
        return ChatOllama(
            model=config.id,
            base_url=getenv("OLLAMA_HOST") or None,
            num_predict=output_tokens,
            num_ctx=context_tokens,
            client_kwargs={"timeout": config.timeout_seconds},
        )

    if config.provider == "mistral":
        return ChatMistralAI(
            model=config.id,
            api_key=_secret(api_key),
            timeout=math.ceil(config.timeout_seconds),
            max_retries=0,
            max_tokens=output_tokens,
        )

    if config.provider == "xai":
        return ChatXAI(
            model=config.id,
            api_key=_secret(api_key),
            reasoning_effort=config.reasoning_effort,
            timeout=config.timeout_seconds,
            max_retries=0,
            max_tokens=output_tokens,
        )

    if config.provider == "aws-bedrock":
        region_name = getenv("AWS_REGION") or None
        boto_config = Config(
            connect_timeout=config.timeout_seconds,
            read_timeout=config.timeout_seconds,
            retries={"total_max_attempts": 1},
        )
        try:
            client = boto3.client(
                "bedrock-runtime",
                region_name=region_name,
                config=boto_config,
            )
            control_client = (
                boto3.client("bedrock", region_name=region_name, config=boto_config)
                if "application-inference-profile" in config.id
                else client
            )
        except BotoCoreError as error:
            logger.error("AWS Bedrock client initialization failed: %s", error)
            raise ReviewFailure(
                "The AWS Bedrock client could not load its region or credentials."
            ) from None
        inferred_region = getattr(getattr(client, "meta", None), "region_name", None)
        resolved_region = region_name or (
            inferred_region if isinstance(inferred_region, str) else None
        )
        return ChatBedrockConverse(
            model=config.id,
            client=client,
            bedrock_client=control_client,
            region_name=resolved_region,
            max_tokens=output_tokens,
        )

    if config.provider == "openrouter":
        return ChatOpenRouter(
            model=config.id,
            api_key=_secret(api_key),
            timeout=max(1, round(config.timeout_seconds * 1000)),
            max_retries=0,
            max_tokens=output_tokens,
            openrouter_provider={"require_parameters": True},
            reasoning={"effort": config.reasoning_effort}
            if config.reasoning_effort
            else None,
        )

    if config.provider == "azure-openai":
        return AzureChatOpenAI(
            azure_deployment=config.id,
            api_key=_secret(api_key),
            azure_endpoint=getenv("AZURE_OPENAI_ENDPOINT") or None,
            api_version=getenv("AZURE_OPENAI_API_VERSION") or "2024-10-21",
            reasoning_effort=config.reasoning_effort,
            max_tokens=output_tokens,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    return ChatOpenAI(
        model=config.id,
        api_key=_secret(api_key),
        use_responses_api=True,
        reasoning={"effort": config.reasoning_effort}
        if config.reasoning_effort
        else None,
        timeout=config.timeout_seconds,
        max_retries=0,
        max_tokens=output_tokens,
        store=False,
        truncation="disabled",
        model_kwargs={"parallel_tool_calls": False},
    )
