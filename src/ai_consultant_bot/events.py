"""Compatibility imports for the former Umnico event parser location."""

from ai_consultant_bot.connectors.base import MessageEvent as MessageEvent
from ai_consultant_bot.connectors.umnico.events import (
    history_timestamp as history_timestamp,
)
from ai_consultant_bot.connectors.umnico.events import (
    parse_event as parse_event,
)
from ai_consultant_bot.connectors.umnico.events import (
    parse_history_message as parse_history_message,
)
