"""Load and validate ReviewBuddy settings and credentials."""

import os
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    SecretStr,
    StringConstraints,
    field_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)


ModelProvider = Literal[
    "openai",
    "anthropic",
    "google",
    "google-vertex",
    "deepseek",
    "ollama",
    "mistral",
    "xai",
    "aws-bedrock",
    "openrouter",
    "azure-openai",
]


class Options(BaseModel):
    """Give each settings section common rules for keys and whitespace."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ModelConfig(Options):
    """Choose the review model and set its reasoning level, token limits, and timeout."""

    provider: ModelProvider
    id: str = Field(min_length=1)
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    context_tokens: PositiveInt | None = None
    max_output_tokens: PositiveInt | None = None
    timeout_seconds: float = Field(default=90, gt=0, le=300)


class GitLabConfig(Options):
    """Choose the GitLab instance, how to discover MRs, and what to poll."""

    url: str
    mode: Literal["webhook", "polling"] = "polling"
    poll_interval_seconds: int = Field(default=60, gt=0)
    poll_project_ids: tuple[PositiveInt, ...] = ()
    legacy_project_id: int | None = Field(
        default=None, gt=0, validation_alias="project_id"
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        """Check that the URL is a GitLab HTTPS base URL without credentials."""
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
            raise ValueError(
                "use the GitLab instance HTTPS URL without credentials or /api/v4"
            )
        return value.rstrip("/")


ProjectGroup = Annotated[frozenset[PositiveInt], Field(min_length=2)]


class CompatibilityConfig(Options):
    """Control which projects may share evidence in compatibility reports."""

    allowed_project_groups: frozenset[ProjectGroup] = frozenset()


class WorkflowConfig(Options):
    """Configure LangGraph workflow stages for MR and compatibility reviews."""

    verify_findings: bool = True
    max_verify_tool_calls: int = Field(default=12, ge=1, le=60)
    compatibility_two_stage: bool = True
    compatibility_extract_tool_calls: int = Field(default=12, ge=1, le=60)


class ReviewConfig(Options):
    """Set review limits, concurrency, approval behavior, and cache retention."""

    auto_approve: bool = False
    max_concurrent_reviews: int = Field(default=10, ge=1, le=16)
    max_concurrent_reviews_per_project: int = Field(default=5, ge=1, le=16)
    max_files: int = Field(default=60, gt=0, le=200)
    max_patch_bytes: int = Field(default=120_000, ge=2_000, le=500_000)
    max_tool_calls: int = Field(default=24, ge=1, le=60)
    repository_retention_days: PositiveInt = 30
    compatibility: CompatibilityConfig = Field(default_factory=CompatibilityConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)


McpServerName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]*$")]


class McpServerOptions(Options):
    """Set the tool allowlist and request timeout for one MCP server."""

    model_config = ConfigDict(hide_input_in_errors=True)

    include_tools: tuple[str, ...] | None = Field(default=None, min_length=1)
    timeout_seconds: float = Field(default=15, gt=0, le=300)


class McpHttpServerConfig(McpServerOptions):
    """Connect to a remote MCP endpoint with optional environment-backed headers."""

    transport: Literal["streamable-http", "sse"]
    url: str
    headers: dict[str, SecretStr] = Field(default_factory=dict)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        """Accept MCP endpoints without embedded credentials or fragments."""
        url = urlsplit(value)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.fragment
            or any(char.isspace() for char in value)
        ):
            raise ValueError(
                "use an HTTP(S) MCP endpoint without credentials or a fragment"
            )
        return value


class McpStdioServerConfig(McpServerOptions):
    """Start a local MCP executable with explicitly configured environment values."""

    transport: Literal["stdio"]
    command: str = Field(min_length=1)
    args: tuple[Annotated[str, StringConstraints(strip_whitespace=False)], ...] = ()
    env: dict[str, SecretStr] = Field(default_factory=dict)


McpServerConfig = Annotated[
    McpHttpServerConfig | McpStdioServerConfig, Field(discriminator="transport")
]


class Settings(BaseSettings):
    """Load review settings from YAML with support for environment overrides."""

    model_config = SettingsConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
        str_strip_whitespace=True,
        env_nested_delimiter="__",
        env_ignore_empty=True,
    )

    model: ModelConfig
    gitlab: GitLabConfig
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    mcp_servers: dict[McpServerName, McpServerConfig] = Field(default_factory=dict)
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
        """Locate the YAML file and give explicit values and the environment precedence."""
        data_dir = Path(os.environ.get("REVIEWBUDDY_DATA_DIR", "data"))
        config_path = Path(
            os.environ.get("REVIEWBUDDY_CONFIG", data_dir / "config.yaml")
        )
        if not config_path.is_file():
            if init_settings():
                return (init_settings, env_settings)
            raise FileNotFoundError(
                f"ReviewBuddy configuration missing at {config_path}"
            )
        return (
            init_settings,
            env_settings,
            YamlConfigSettingsSource(settings_cls, yaml_file=config_path),
        )


class Secrets(BaseSettings):
    """Read the GitLab and model credentials from the environment."""

    model_config = SettingsConfigDict(hide_input_in_errors=True, env_ignore_empty=True)

    gitlab_token: SecretStr
    gitlab_webhook_token: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    deepseek_api_key: SecretStr | None = None
    mistral_api_key: SecretStr | None = None
    xai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    azure_openai_api_key: SecretStr | None = None

    @field_validator(
        "gitlab_token",
        "gitlab_webhook_token",
        "openai_api_key",
        "anthropic_api_key",
        "google_api_key",
        "deepseek_api_key",
        "mistral_api_key",
        "xai_api_key",
        "openrouter_api_key",
        "azure_openai_api_key",
    )
    @classmethod
    def validate_secret(cls, value: SecretStr | None) -> SecretStr | None:
        """Check that any supplied credential has a value and no whitespace."""
        if value is not None and (
            not value.get_secret_value()
            or any(char.isspace() for char in value.get_secret_value())
        ):
            raise ValueError("secret must be nonempty and contain no whitespace")
        return value

    def require_model_api_key(self, provider: ModelProvider) -> SecretStr | None:
        """Require an API key only for providers that authenticate with one."""
        if provider in {"ollama", "aws-bedrock", "google-vertex"}:
            return None
        name = f"{provider.replace('-', '_')}_api_key"
        api_key = getattr(self, name)
        if api_key is None:
            raise ValueError(
                f"{name.upper()} is required for model.provider={provider}"
            )
        return api_key
