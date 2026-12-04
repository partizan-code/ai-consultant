"""Application composition: add/remove adapters here without changing AI or UI."""

import httpx

from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.registry import ConnectorDefinition
from ai_consultant_bot.connectors.umnico.definition import definition


def definitions(
    settings: Settings, transport: httpx.AsyncBaseTransport | None = None
) -> list[ConnectorDefinition]:
    return [definition(settings, transport=transport)]


def needs_public_url(settings: Settings) -> bool:
    return any(
        item.initial["enabled"] and item.initial.get("register_webhook")
        for item in definitions(settings)
    )
