"""Application settings for local development and isolated server environments."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import dotenv_values

from ai_consultant_bot.webhooks import build_webhook_url

DEFAULT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
SECRET_FIELDS = (
    "umnico_login",
    "umnico_password",
    "umnico_api_key",
    "openrouter_api_key",
    "openrouter_proxy_url",
    "admin_token",
    "webhook_token",
)


@dataclass(frozen=True)
class Settings:
    environment: str = "local"
    public_base_url: str = ""
    register_webhook: bool = True
    database_path: Path = Path("data/consultant.sqlite3")
    knowledge_base_path: Path = Path("knowledge_base")
    log_level: str = "INFO"
    default_model: str = "openai/gpt-6.1-sol"
    decision_api_model: str = "typesafe/jev-1.13"
    decision_min_confidence: float = 0.80
    # Retired Chat Completions settings; never used by the Jev layer.
    decision_model: str = ""
    support_model: str = ""
    decision_max_tokens: int = 256
    decision_timeout: float = 10.0
    # Legacy bootstrap only; saved connector settings take precedence.
    umnico_enabled: bool = False
    umnico_base_url: str = "https://api.umnico.com"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    umnico_login: str = field(default="", repr=False)
    umnico_password: str = field(default="", repr=False)
    umnico_api_key: str = field(default="", repr=False)
    # Explicit sender used in the confirmed test account; change for another account.
    umnico_user_id: str = "2583899"
    openrouter_api_key: str = field(default="", repr=False)
    openrouter_proxy_url: str = field(default="", repr=False)
    admin_token: str = field(default="", repr=False)
    webhook_token: str = field(default="", repr=False)
    umnico_history_verified: bool = True
    umnico_send_verified: bool = True
    server_host: str = "127.0.0.1"
    server_port: int = 8000
    server_startup_timeout: float = 10.0
    server_shutdown_timeout: float = 5.0
    webhook_name: str = "AI Consultant Bot"
    webhook_limit: int = 10
    history_max_pages: int = 100
    webhook_max_bytes: int = 1_048_576
    connect_timeout: float = 5.0
    read_timeout: float = 20.0
    openrouter_read_timeout: float = 60.0
    database_timeout: float = 5.0
    token_refresh_margin: float = 30.0
    max_completion_tokens: int = 1000
    processing_poll_interval: float = 1.0
    history_context_messages: int = 30
    history_context_chars: int = 16000
    knowledge_file_max_bytes: int = 1_048_576
    knowledge_max_chars: int = 50_000
    knowledge_max_documents: int = 100
    post_context_chars: int = 1500
    consultation_reply_max_chars: int = 450
    lead_field_max_chars: int = 300
    panel_host: str = "127.0.0.1"
    panel_port: int = 8501
    panel_page_size: int = 50
    panel_request_timeout: float = 30.0
    model_test_env_file: Path | None = None
    panel_refresh_interval: float = 10.0
    panel_history_refresh_interval: float = 3.0
    model_max_chars: int = 200

    @property
    def external_apis_enabled(self) -> bool:
        return self.environment != "staging"

    def __post_init__(self) -> None:
        if self.environment not in {"local", "staging", "production"}:
            raise ValueError("APP_ENV must be local, staging or production")
        if self.public_base_url:
            build_webhook_url(self.public_base_url, "validation")
        if self.environment != "local":
            if not self.database_path.is_absolute() or not self.knowledge_base_path.is_absolute():
                raise ValueError("Server data and knowledge paths must be absolute")
            if self.server_host != "127.0.0.1":
                raise ValueError("Server environments must listen on IPv4 loopback")
        if self.environment == "production" and not self.public_base_url:
            raise ValueError("PUBLIC_BASE_URL is required in production")
        if self.openrouter_proxy_url:
            try:
                proxy = httpx.URL(self.openrouter_proxy_url)
                if (
                    proxy.scheme not in {"http", "https"}
                    or not proxy.host
                    or proxy.path not in {"", "/"}
                    or proxy.query
                    or proxy.fragment
                    or (proxy.port is not None and not 1 <= proxy.port <= 65535)
                    or any(char.isspace() for char in self.openrouter_proxy_url)
                ):
                    raise ValueError
            except (httpx.InvalidURL, ValueError):
                raise ValueError(
                    "OPENROUTER_PROXY_URL must be an HTTP(S) proxy URL "
                    "without path, query or fragment"
                ) from None
        for name in (
            "connect_timeout",
            "read_timeout",
            "openrouter_read_timeout",
            "decision_timeout",
            "database_timeout",
            "server_startup_timeout",
            "server_shutdown_timeout",
            "processing_poll_interval",
            "panel_request_timeout",
            "panel_refresh_interval",
            "panel_history_refresh_interval",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.token_refresh_margin) or self.token_refresh_margin < 0:
            raise ValueError("token_refresh_margin must be finite and nonnegative")
        if self.max_completion_tokens <= 0:
            raise ValueError("max_completion_tokens must be positive")
        if type(self.decision_max_tokens) is not int or not 16 <= self.decision_max_tokens <= 2048:
            raise ValueError("decision_max_tokens must be between 16 and 2048")
        for name in (
            "history_context_messages",
            "history_context_chars",
            "knowledge_file_max_bytes",
            "knowledge_max_chars",
            "knowledge_max_documents",
            "post_context_chars",
            "consultation_reply_max_chars",
            "lead_field_max_chars",
            "panel_page_size",
            "model_max_chars",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 1 <= self.server_port <= 65535:
            raise ValueError("server_port must be between 1 and 65535")
        if not 1 <= self.panel_port <= 65535 or self.panel_port == self.server_port:
            raise ValueError("panel_port must be valid and different from server_port")
        if self.panel_host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Panel must listen on localhost")
        if self.history_max_pages <= 0 or self.webhook_max_bytes <= 0:
            raise ValueError("History and webhook limits must be positive")
        if self.webhook_limit <= 0 or not self.webhook_name.strip():
            raise ValueError("Webhook limit and name must be set")
        if not self.default_model.strip():
            raise ValueError("DEFAULT_MODEL must not be empty")
        if (
            type(self.decision_min_confidence) not in (int, float)
            or not math.isfinite(self.decision_min_confidence)
            or not 0 <= self.decision_min_confidence <= 1
        ):
            raise ValueError("decision_min_confidence must be between 0 and 1")
        if not self.decision_api_model:
            raise ValueError("decision_api_model must not be empty")
        for model in (self.decision_api_model, self.decision_model, self.support_model):
            if (
                not isinstance(model, str)
                or len(model) > self.model_max_chars
                or any(char.isspace() for char in model)
            ):
                raise ValueError("Invalid role model identifier")
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("Invalid LOG_LEVEL")


def load_settings(
    env_file: Path | None = None, *, environ: Mapping[str, str] | None = None
) -> Settings:
    """Load secrets and deployment settings, with process values taking precedence.

    AI_CONSULTANT_ENV_FILE selects an explicit file outside the source tree.
    Server processes must select a file; they never fall back to the local .env.
    No parent search, interpolation, environment mutation or network access occurs.
    """
    process = os.environ if environ is None else environ
    values: dict[str, str] = {}
    selected_file = process.get("AI_CONSULTANT_ENV_FILE", "").strip()
    explicit_file = env_file is not None or bool(selected_file)
    if process.get("APP_ENV", "local").strip() != "local" and not explicit_file:
        raise ValueError("Server environments require AI_CONSULTANT_ENV_FILE")
    path = (
        env_file
        if env_file is not None
        else Path(selected_file)
        if selected_file
        else DEFAULT_ENV_FILE
    )
    if explicit_file or path.exists():
        with path.open(encoding="utf-8") as stream:
            values.update(
                (key, value)
                for key, value in dotenv_values(stream=stream, interpolate=False).items()
                if value is not None
            )
    values.update(process)
    kwargs: dict[str, str | int | bool | Path] = {}
    for name in SECRET_FIELDS:
        key = name.upper()
        if key not in values:
            continue
        value = values[key]
        kwargs[name] = value if name == "umnico_password" else value.strip()
    for key, name in {
        "APP_ENV": "environment",
        "PUBLIC_BASE_URL": "public_base_url",
        "SERVER_HOST": "server_host",
        "LOG_LEVEL": "log_level",
        "UMNICO_USER_ID": "umnico_user_id",
    }.items():
        if key in values:
            kwargs[name] = values[key].strip()
    for name in ("server_port", "panel_port"):
        if name.upper() in values:
            kwargs[name] = int(values[name.upper()])
    for name in ("database_path", "knowledge_base_path"):
        if name.upper() in values:
            value = values[name.upper()].strip()
            if not value:
                raise ValueError(f"{name.upper()} must not be empty")
            kwargs[name] = Path(value)
    if value := values.get("AI_CONSULTANT_MODEL_TEST_ENV_FILE", "").strip():
        kwargs["model_test_env_file"] = Path(value)
    if "UMNICO_ENABLED" in values:
        value = values["UMNICO_ENABLED"].strip().lower()
        if value not in {"true", "false"}:
            raise ValueError("UMNICO_ENABLED must be true or false")
        kwargs["umnico_enabled"] = value == "true"
    if "REGISTER_WEBHOOK" in values:
        value = values["REGISTER_WEBHOOK"].strip().lower()
        if value not in {"true", "false"}:
            raise ValueError("REGISTER_WEBHOOK must be true or false")
        kwargs["register_webhook"] = value == "true"
    return Settings(**kwargs)
