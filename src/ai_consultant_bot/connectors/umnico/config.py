"""Umnico configuration, validation and legacy environment bootstrap."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class UmnicoConfig:
    umnico_base_url: str = "https://api.umnico.com"
    umnico_login: str = field(default="", repr=False)
    umnico_password: str = field(default="", repr=False)
    umnico_api_key: str = field(default="", repr=False)
    umnico_user_id: str = ""
    webhook_token: str = field(default="", repr=False)
    public_base_url: str = ""
    register_webhook: bool = True
    webhook_max_bytes: int = 1_048_576
    webhook_name: str = "AI Consultant Bot"
    webhook_limit: int = 10
    umnico_history_verified: bool = True
    umnico_send_verified: bool = True
    history_max_pages: int = 100
    connect_timeout: float = 5.0
    read_timeout: float = 20.0
    token_refresh_margin: float = 30.0
    external_apis_enabled: bool = True
