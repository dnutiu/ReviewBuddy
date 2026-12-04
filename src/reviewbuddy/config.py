import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ModelConfig(Options):
    provider: Literal["openai"]
    id: str = Field(min_length=1)
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    timeout_seconds: float = Field(default=90, gt=0, le=300)


class GitLabConfig(Options):
    url: str
    legacy_project_id: int | None = Field(default=None, gt=0, validation_alias="project_id")

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path.rstrip("/").endswith("/api/v4")
            or any(char.isspace() for char in value)
        ):
            raise ValueError("use the GitLab instance HTTPS URL without credentials or /api/v4")
        return value.rstrip("/")


class ReviewConfig(Options):
    auto_approve: bool = False
    max_concurrent_reviews: int = Field(default=10, ge=1, le=16)
    max_concurrent_reviews_per_project: int = Field(default=5, ge=1, le=16)
    max_files: int = Field(default=60, gt=0, le=200)
    max_patch_bytes: int = Field(default=120_000, ge=2_000, le=500_000)
    max_tool_calls: int = Field(default=24, ge=1, le=60)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
        str_strip_whitespace=True,
    )

    model: ModelConfig
    gitlab: GitLabConfig
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    system_prompt: str = Field(min_length=1)
    instructions: list[str] = Field(min_length=1)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        data_dir = Path(os.environ.get("REVIEWBUDDY_DATA_DIR", "data"))
        config_path = Path(os.environ.get("REVIEWBUDDY_CONFIG", data_dir / "config.yaml"))
        if not config_path.is_file():
            if init_settings():
                return (init_settings,)
            raise FileNotFoundError(f"ReviewBuddy configuration missing at {config_path}")
        return (init_settings, YamlConfigSettingsSource(settings_cls, yaml_file=config_path))


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    gitlab_token: SecretStr
    gitlab_webhook_token: SecretStr
    openai_api_key: SecretStr

    @field_validator("gitlab_token", "gitlab_webhook_token", "openai_api_key")
    @classmethod
    def validate_secret(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value() or any(char.isspace() for char in value.get_secret_value()):
            raise ValueError("secret must be nonempty and contain no whitespace")
        return value
