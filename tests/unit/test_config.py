"""Verify default configuration, overrides, and rejected values."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from reviewbuddy.config import GitLabConfig, Secrets, Settings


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


def test_repository_retention_can_be_overridden(compose_config, monkeypatch):
    assert compose_config.review.repository_retention_days == 30
    monkeypatch.setenv("REVIEW__REPOSITORY_RETENTION_DAYS", "45")

    assert Settings().review.repository_retention_days == 45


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
