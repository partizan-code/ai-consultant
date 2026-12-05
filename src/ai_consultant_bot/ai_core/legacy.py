"""Composition root and adapter for the unchanged consultation prompt and parser."""

from collections.abc import Mapping, Sequence
from typing import Literal
from uuid import uuid4

from ai_consultant_bot.ai_core.contracts import (
    AgentError,
    AgentRequest,
    AgentResult,
    AgentStatus,
    BusinessContext,
    ClientState,
    ConsultationOutput,
    HistoryMessage,
    PostField,
    RequestMetadata,
)
from ai_consultant_bot.ai_core.orchestrator import MainOrchestrator
from ai_consultant_bot.ai_core.registry import AgentRegistry
from ai_consultant_bot.ai_core.responses import ResponseComposer, ResponseValidator
from ai_consultant_bot.ai_core.routing import LEGACY_CONSULTATION, LegacyAgentRouter
from ai_consultant_bot.ai_core.runtime import AgentRuntime
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.consultation import SYSTEM_PROMPT, build_prompt, parse_consultation
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.openrouter import CompletionAPIError, OpenRouterClient
from ai_consultant_bot.storage import Lead


def build_legacy_request(
    *,
    history: Sequence[dict[str, str]],
    lead: Lead,
    post: Mapping[PostField, str | None],
    source_type: str,
    model: str,
    knowledge: Sequence[KnowledgeDocument],
    dialogue_state: Mapping[str, bool] | None = None,
    request_id: str | None = None,
    session_id: str | None = None,
    conversation_id: str | None = None,
    session_generation: int = 0,
) -> AgentRequest:
    messages = tuple(HistoryMessage(item["direction"], item["text"]) for item in history)
    return AgentRequest(
        request_id=request_id or uuid4().hex,
        session_id=session_id,
        conversation_id=conversation_id,
        session_generation=session_generation,
        message=next(
            (item.text for item in reversed(messages) if item.direction == "incoming"), ""
        ),
        history=messages,
        state=ClientState(lead, (dialogue_state or {}).get("payment_options_mentioned", False)),
        business=BusinessContext(tuple(knowledge), post),
        metadata=RequestMetadata(model, source_type),
    )


class LegacyConsultationAgent:
    def __init__(
        self,
        settings: Settings,
        client: OpenRouterClient,
        *,
        system_prompt: str = SYSTEM_PROMPT,
        normalization_profile: Literal["legacy", "sales"] = "legacy",
        system_prompt_extension: str = "",
        ambiguous_system_instruction: str = "",
    ) -> None:
        self._settings = settings
        self._client = client
        self._system_prompt = system_prompt
        self._normalization_profile = normalization_profile
        self._system_prompt_extension = system_prompt_extension
        self._ambiguous_system_instruction = ambiguous_system_instruction

    async def execute(self, request: AgentRequest) -> AgentResult:
        history = [{"direction": item.direction, "text": item.text} for item in request.history]
        completion_received = False
        usage = None
        try:
            completion = await self._client.complete_with_usage(
                build_prompt(
                    history=history,
                    lead=request.state.lead,
                    post=dict(request.business.post),
                    source_type=request.metadata.source_type,
                    knowledge=request.business.knowledge,
                    dialogue_state={
                        "payment_options_mentioned": request.state.payment_options_mentioned
                    },
                    reply_max_chars=self._settings.consultation_reply_max_chars,
                    lead_field_max_chars=self._settings.lead_field_max_chars,
                    system_prompt=self._system_prompt,
                    system_prompt_extension="\n\n".join(
                        instruction
                        for instruction in (
                            self._system_prompt_extension,
                            self._ambiguous_system_instruction
                            if request.routing_decision is not None
                            and (
                                request.routing_decision.intent == "ambiguous"
                                or request.routing_decision.needs_clarification
                            )
                            else "",
                        )
                        if instruction
                    ),
                ),
                model=request.metadata.model,
            )
            completion_received = True
            usage = completion.usage
            consultation = parse_consultation(
                completion.text,
                history,
                self._settings,
                known_lead=request.state.lead,
                normalization_profile=self._normalization_profile,
            )
        except APIError as error:
            if isinstance(error, CompletionAPIError):
                usage = error.usage
            return AgentResult(
                AgentStatus.FAILED,
                error=AgentError(
                    error.service, error.code, error.status_code, error.definitely_not_sent
                ),
                completion_received=completion_received,
                usage=usage,
            )
        return AgentResult(
            AgentStatus.SUCCESS,
            output=ConsultationOutput(consultation),
            completion_received=True,
            usage=usage,
        )


def create_orchestrator(settings: Settings, client: OpenRouterClient) -> MainOrchestrator:
    registry = AgentRegistry()
    registry.register(LEGACY_CONSULTATION, LegacyConsultationAgent(settings, client))
    return MainOrchestrator(
        AgentRuntime(registry), LegacyAgentRouter(), ResponseComposer(), ResponseValidator(settings)
    )
