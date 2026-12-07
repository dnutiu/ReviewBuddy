"""Verify default configuration, overrides, and rejected values."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from reviewbuddy.config import (
    CompatibilityConfig,
    GitLabConfig,
    Secrets,
    Settings,
    WorkflowConfig,
)


@pytest.fixture
def compose_config(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "configuration.yaml"
    with patch.dict(os.environ, {"REVIEWBUDDY_CONFIG": str(path)}, clear=True):
        yield Settings()


def test_compose_environment_overrides_the_gitlab_url(compose_config, monkeypatch):
    monkeypatch.setenv("GITLAB__URL", "https://gitlab.example.test")
    monkeypatch.setenv("MODEL__ID", "")

    settings = Settings()

    assert settings.gitlab.url == "https://gitlab.example.test"
    assert settings.gitlab.mode == "polling"
    assert settings.gitlab.poll_interval_seconds == 60
    assert settings.model.id == compose_config.model.id


@pytest.mark.parametrize(
    ("provider", "model_id"),
    [("google", "gemini-4-neon"), ("deepseek", "deepseek-flash")],
)
def test_compose_can_override_the_model_provider_and_id(
    compose_config, monkeypatch, provider, model_id
):
    monkeypatch.setenv("GITLAB__URL", "")
    monkeypatch.setenv("MODEL__PROVIDER", provider)
    monkeypatch.setenv("MODEL__ID", model_id)

    settings = Settings()

    assert settings.gitlab.url == compose_config.gitlab.url
    assert settings.model.provider == provider
    assert settings.model.id == model_id


def test_model_token_limits_can_be_configured_and_overridden(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(
        """\
model:
  provider: deepseek
  id: deepseek-v4-pro
  context_tokens: 1000000
  max_output_tokens: 393216
gitlab:
  url: https://gitlab.example.test
system_prompt: Review the patch.
instructions:
  - Read changed code.
"""
    )
    monkeypatch.setenv("REVIEWBUDDY_CONFIG", str(path))

    loaded = Settings()
    assert loaded.model.context_tokens == 1_000_000
    assert loaded.model.max_output_tokens == 393_216

    monkeypatch.setenv("MODEL__CONTEXT_TOKENS", "256000")
    monkeypatch.setenv("MODEL__MAX_OUTPUT_TOKENS", "32000")

    overridden = Settings()
    assert overridden.model.context_tokens == 256_000
    assert overridden.model.max_output_tokens == 32_000


@pytest.mark.parametrize("field", ["context_tokens", "max_output_tokens"])
@pytest.mark.parametrize("invalid", [0, -1])
def test_model_token_limits_reject_non_positive_values(make_settings, field, invalid):
    with pytest.raises(ValidationError):
        make_settings(model={field: invalid})


def test_repository_retention_can_be_overridden(compose_config, monkeypatch):
    assert compose_config.review.repository_retention_days == 30
    monkeypatch.setenv("REVIEW__REPOSITORY_RETENTION_DAYS", "45")

    assert Settings().review.repository_retention_days == 45


def test_workflow_settings_load_defaults_and_support_env_overrides(
    compose_config, monkeypatch
):
    workflow = compose_config.review.workflow
    assert workflow.verify_findings is True
    assert workflow.max_verify_tool_calls == 12
    assert workflow.compatibility_two_stage is True
    assert workflow.compatibility_extract_tool_calls == 12

    monkeypatch.setenv("REVIEW__WORKFLOW__VERIFY_FINDINGS", "false")
    monkeypatch.setenv("REVIEW__WORKFLOW__MAX_VERIFY_TOOL_CALLS", "6")
    monkeypatch.setenv("REVIEW__WORKFLOW__COMPATIBILITY_TWO_STAGE", "false")
    monkeypatch.setenv("REVIEW__WORKFLOW__COMPATIBILITY_EXTRACT_TOOL_CALLS", "8")

    overridden = Settings().review.workflow
    assert overridden.verify_findings is False
    assert overridden.max_verify_tool_calls == 6
    assert overridden.compatibility_two_stage is False
    assert overridden.compatibility_extract_tool_calls == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_verify_tool_calls": 0},
        {"max_verify_tool_calls": 61},
        {"compatibility_extract_tool_calls": 0},
        {"compatibility_extract_tool_calls": 61},
        {"unknown_option": True},
    ],
)
def test_workflow_settings_reject_invalid_values(kwargs):
    with pytest.raises(ValidationError):
        WorkflowConfig(**kwargs)


def test_compatibility_groups_are_unordered_and_deduplicated():
    config = CompatibilityConfig(
        allowed_project_groups=[[1, 2, 3], [3, 2, 1], [4, 5, 6, 7, 8]]
    )
    assert config.allowed_project_groups == {
        frozenset({1, 2, 3}),
        frozenset({4, 5, 6, 7, 8}),
    }


@pytest.mark.parametrize("group", [[1, 1], [1, 0]])
def test_compatibility_groups_require_two_distinct_positive_project_ids(group):
    with pytest.raises(ValidationError):
        CompatibilityConfig(allowed_project_groups=[group])


def test_mcp_servers_are_loaded_from_yaml(compose_config, tmp_path, monkeypatch):
    assert compose_config.mcp_servers == {}
    path = tmp_path / "config.yaml"
    path.write_text(
        """\
model: {provider: openai, id: test}
gitlab: {url: 'https://gitlab.example.test'}
system_prompt: Review the patch.
instructions: [Read changed code.]
mcp_servers:
  company:
    transport: streamable-http
    url: 'https://company.example.test/mcp?tools=all'
    headers: {Authorization: 'Bearer ${COMPANY_TOKEN}'}
    include_tools: [lookup]
  search:
    transport: stdio
    command: search-server
    args: ['--literal', ' value ']
    env: {SEARCH_TOKEN: '${SEARCH_TOKEN}'}
"""
    )
    monkeypatch.setenv("REVIEWBUDDY_CONFIG", str(path))

    servers = Settings().mcp_servers

    assert list(servers) == ["company", "search"]
    assert servers["company"].url.endswith("?tools=all")
    assert servers["company"].include_tools == ("lookup",)
    assert servers["company"].timeout_seconds == 15
    assert "COMPANY_TOKEN" not in repr(servers["company"])
    assert servers["search"].args == ("--literal", " value ")


@pytest.mark.parametrize(
    "server",
    [
        {"transport": "stdio", "url": "https://example.test/mcp"},
        {"transport": "sse", "url": "https://user:pass@example.test/mcp"},
        {"transport": "streamable-http", "url": "ftp://example.test/mcp"},
        {"transport": "stdio", "command": "simple", "include_tools": []},
    ],
)
def test_mcp_servers_reject_invalid_connection_settings(make_settings, server):
    with pytest.raises(ValidationError):
        make_settings(mcp_servers={"company": server})


def test_explicit_setting_takes_precedence_over_environment(
    compose_config, monkeypatch
):
    monkeypatch.setenv("MODEL__ID", "environment-model")

    settings = Settings(model={"id": "explicit-model"})

    assert settings.model.id == "explicit-model"
    assert settings.model.provider == compose_config.model.provider


@pytest.mark.parametrize(
    "url",
    [
        "http://gitlab.example.test",
        "https://user:pass@gitlab.example.test",
        "https://gitlab.example.test/gitlab/api/v4/",
        "https://gitlab.example.test/?query=value",
        "https://gitlab.example.test/#fragment",
    ],
)
def test_gitlab_url_requires_an_https_instance_base_url(url):
    with pytest.raises(ValidationError, match="GitLab instance HTTPS URL"):
        GitLabConfig(url=url)


def test_gitlab_url_preserves_a_self_hosted_subpath():
    assert (
        GitLabConfig(url="https://gitlab.example.test/internal/").url
        == "https://gitlab.example.test/internal"
    )


def test_missing_configuration_reports_the_expected_path(tmp_path, monkeypatch):
    path = tmp_path / "missing.yaml"
    monkeypatch.setenv("REVIEWBUDDY_CONFIG", str(path))

    with pytest.raises(FileNotFoundError) as error:
        Settings()

    assert str(path) in str(error.value)


def test_credential_validation_does_not_print_the_value():
    invalid = "invalid token"
    with pytest.raises(ValidationError, match="no whitespace") as error:
        Secrets(
            gitlab_token=invalid, gitlab_webhook_token=None, openai_api_key="test-key"
        )

    assert invalid not in str(error.value)
