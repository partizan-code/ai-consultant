"""Umnico adapter and compatibility ingestion helper."""

from typing import Any

from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.umnico.events import parse_event


def ingest_event(settings: Settings, payload: Any) -> str:
    from ai_consultant_bot.messaging import ingest_event as store_event

    return store_event(settings, parse_event(payload))
