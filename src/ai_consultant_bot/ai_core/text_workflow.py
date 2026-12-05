"""Explicit composition root for the administrative chat and CLI only."""

from ai_consultant_bot.ai_core.decision import DEFAULT_DECISION_POLICY, DecisionRouter
from ai_consultant_bot.ai_core.knowledge import KnowledgeSpecialist
from ai_consultant_bot.ai_core.legacy import LegacyConsultationAgent
from ai_consultant_bot.ai_core.orchestrator import MainOrchestrator
from ai_consultant_bot.ai_core.query_planner import (
    DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
    KnowledgeQueryPlanner,
)
from ai_consultant_bot.ai_core.registry import AgentRegistry
from ai_consultant_bot.ai_core.responses import ResponseComposer, ResponseValidator
from ai_consultant_bot.ai_core.routing import (
    KNOWLEDGE,
    LEGACY_CONSULTATION,
    SUPPORT,
    TextWorkflowRouter,
)
from ai_consultant_bot.ai_core.runtime import AgentRuntime
from ai_consultant_bot.ai_core.support import DEFAULT_SUPPORT_SYSTEM_PROMPT, SupportSpecialist
from ai_consultant_bot.config import Settings
from ai_consultant_bot.openrouter import OpenRouterClient


def create_text_orchestrator(
    settings: Settings,
    client: OpenRouterClient,
    support_system_prompt: str = DEFAULT_SUPPORT_SYSTEM_PROMPT,
    decision_policy: str = DEFAULT_DECISION_POLICY,
    knowledge_query_planner_prompt: str = DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
) -> MainOrchestrator:
    registry = AgentRegistry()
    registry.register(LEGACY_CONSULTATION, LegacyConsultationAgent(settings, client))
    registry.register(
        KNOWLEDGE,
        KnowledgeSpecialist(
            planner=KnowledgeQueryPlanner(settings, client, knowledge_query_planner_prompt)
        ),
    )
    registry.register(SUPPORT, SupportSpecialist(settings, client, support_system_prompt))
    return MainOrchestrator(
        AgentRuntime(registry),
        TextWorkflowRouter(),
        ResponseComposer(),
        ResponseValidator(settings),
        DecisionRouter(settings, client, decision_policy),
    )
