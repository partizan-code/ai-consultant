"""Normalized channel contracts; no provider imports or network configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ChatKey:
    account_id: str
    lead_id: str
    integration_id: str
    source_type: str
    source_id: str
    connector_id: str


@dataclass(frozen=True)
class MessageEvent:
    chat: ChatKey
    external_id: str
    direction: str
    text: str
    occurred_at: str
    source_real_id: str | None = None
    sender_id: str | None = None
    post_url: str | None = None
    post_description: str | None = None
    post_owner: str | None = None
    custom_id: str | None = None
    profile_username: str | None = None
    profile_url: str | None = None
    profile_label: str | None = None
    post_photo_url: str | None = None
    reply_block_reason: str | None = None


@dataclass(frozen=True)
class HistoryPage:
    events: list[MessageEvent]
    cursor: int


class MessagingConnector(Protocol):
    connector_id: str
    webhook_max_bytes: int
    history_max_pages: int

    def authenticate_webhook(self, token: str) -> None: ...

    def parse_event(self, payload: Any) -> MessageEvent | None: ...

    def reply_block_reason(self, source_type: str) -> str | None: ...

    async def resolve_route(self, route: dict[str, Any]) -> dict[str, Any]: ...

    async def history(self, route: dict[str, Any], cursor: int | None) -> HistoryPage: ...

    async def send(self, route: dict[str, Any], text: str, request_id: str) -> None: ...

    async def register(self, public_base_url: str) -> None: ...

    async def aclose(self) -> None: ...
