"""Single legacy route during migration; no intent classifier or extra model call."""

from typing import Protocol

from ai_consultant_bot.ai_core.contracts import AgentRequest

LEGACY_CONSULTATION = "legacy_consultation"


class AgentRouter(Protocol):
    def route(self, request: AgentRequest) -> str: ...


class LegacyAgentRouter:
    def route(self, request: AgentRequest) -> str:
        return LEGACY_CONSULTATION
