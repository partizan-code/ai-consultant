"""Immutable request snapshots and typed sequential specialist results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import Literal, Protocol

from ai_consultant_bot.consultation import Consultation
from ai_consultant_bot.decisions import DecisionsResponse
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_usage import ModelUsage
from ai_consultant_bot.storage import Lead

type PostField = Literal["post_url", "post_description", "post_owner"]


class AgentStatus(StrEnum):
    SUCCESS = "success"
    NEEDS_CLARIFICATION = "needs_clarification"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    FAILED = "failed"


@dataclass(frozen=True)
class HistoryMessage:
    direction: Literal["incoming", "outgoing"]
    text: str


@dataclass(frozen=True)
class ClientState:
    lead: Lead = field(default_factory=Lead)
    payment_options_mentioned: bool = False


@dataclass(frozen=True)
class BusinessContext:
    knowledge: tuple[KnowledgeDocument, ...] = ()
    post: Mapping[PostField, str | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A frozen dataclass alone does not freeze a caller-owned mapping.
        object.__setattr__(self, "post", MappingProxyType(dict(self.post)))


@dataclass(frozen=True)
class RequestMetadata:
    model: str
    source_type: str = "message"


class RoutingReason(StrEnum):
    KNOWLEDGE_SUPPORT_ELIGIBLE = "knowledge_support_eligible"
    SALES_ELIGIBLE = "sales_eligible"
    INTENT_REQUIRES_LEGACY = "intent_requires_legacy"
    NEEDS_CLARIFICATION = "needs_clarification"
    MULTIPLE_INTENTS = "multiple_intents"
    CONFIDENCE_UNAVAILABLE = "confidence_unavailable"
    CONFIDENCE_BELOW_THRESHOLD = "confidence_below_threshold"
    AMBIGUOUS_PROBABILITY_HIGH = "ambiguous_probability_high"
    DECISION_ERROR = "decision_error"


@dataclass(frozen=True)
class RoutingDecision:
    intent: Literal["company_information", "service", "sales", "product", "mixed", "ambiguous"]
    workflow_id: Literal["knowledge_support", "sales", "legacy_consultation"]
    knowledge_queries: tuple[str, ...]
    needs_clarification: bool
    reason_code: Literal[
        "information_question",
        "service_question",
        "sales_request",
        "product_question",
        "mixed_request",
        "unclear_request",
        "context_followup",
        "clarification_required",
        "decision_error",
    ]
    routing_reasons: tuple[RoutingReason, ...] = ()


@dataclass(frozen=True)
class DecisionResult:
    decision: RoutingDecision
    completion_received: bool = False
    error_code: str | None = None
    response: DecisionsResponse | None = None
    confidence: float | None = None
    usage: ModelUsage | None = None


@dataclass(frozen=True)
class AgentRequest:
    """History is the bounded prompt snapshot, including the current incoming message."""

    request_id: str
    message: str
    history: tuple[HistoryMessage, ...]
    state: ClientState
    business: BusinessContext
    metadata: RequestMetadata
    session_id: str | None = None
    conversation_id: str | None = None
    session_generation: int = 0
    previous_results: tuple[StepResult, ...] = ()
    routing_decision: RoutingDecision | None = None


@dataclass(frozen=True)
class AgentError:
    """Safe metadata only: no exception text, prompts, URLs or customer data."""

    service: str
    code: str
    status_code: int | None = None
    definitely_not_sent: bool = False


@dataclass(frozen=True)
class ConsultationOutput:
    consultation: Consultation


# Runtime alias preserves constructors and isinstance checks for existing consumers.
LegacyConsultationOutput = ConsultationOutput


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    source: str
    text: str
    relevance: float


class QueryPlannerStatus(StrEnum):
    PLANNED = "planned"
    ORIGINAL_TEXT_FALLBACK = "original_text_fallback"


@dataclass(frozen=True)
class KnowledgeOutput:
    evidence: tuple[Evidence, ...] = ()
    query_planner_status: QueryPlannerStatus | None = None


class SupportKind(StrEnum):
    ANSWER = "answer"
    CLARIFICATION = "clarification"
    INSUFFICIENT_INFORMATION = "insufficient_information"


SUPPORT_STATUSES = {
    SupportKind.ANSWER: AgentStatus.SUCCESS,
    SupportKind.CLARIFICATION: AgentStatus.NEEDS_CLARIFICATION,
    SupportKind.INSUFFICIENT_INFORMATION: AgentStatus.INSUFFICIENT_EVIDENCE,
}


@dataclass(frozen=True)
class SupportOutput:
    reply: str
    kind: SupportKind
    evidence_ids: tuple[str, ...] = ()


type AgentOutput = ConsultationOutput | KnowledgeOutput | SupportOutput


@dataclass(frozen=True)
class AgentResult:
    status: AgentStatus
    output: AgentOutput | None = None
    error: AgentError | None = None
    # Distinguish an HTTP failure from a rejected HTTP 200 completion for accounting.
    completion_received: bool = False
    usage: ModelUsage | None = None

    @property
    def consultation(self) -> Consultation | None:
        if isinstance(self.output, ConsultationOutput):
            return self.output.consultation
        return None

    @property
    def draft(self) -> str | None:
        if isinstance(self.output, SupportOutput):
            return self.output.reply
        return self.consultation.reply if self.consultation is not None else None


@dataclass(frozen=True)
class StepResult:
    agent_id: str
    result: AgentResult


@dataclass(frozen=True)
class WorkflowStep:
    agent_id: str


@dataclass(frozen=True)
class WorkflowPlan:
    workflow_id: str
    steps: tuple[WorkflowStep, ...]


@dataclass(frozen=True)
class ComposedResponse:
    status: AgentStatus
    text: str | None
    consultation: Consultation | None
    error: AgentError | None
    completion_received: bool
    output: AgentOutput | None = None
    steps: tuple[StepResult, ...] = ()
    evidence: tuple[Evidence, ...] = ()


@dataclass(frozen=True)
class OrchestrationResult:
    """Only a validated customer reply may leave the orchestrator."""

    request_id: str
    agent_id: str
    output: ConsultationOutput | SupportOutput
    completion_received: bool
    steps: tuple[StepResult, ...] = ()
    evidence: tuple[Evidence, ...] = ()
    conversation_id: str | None = None
    session_id: str | None = None
    session_generation: int = 0
    routing: DecisionResult | None = None

    @property
    def consultation(self) -> Consultation | None:
        return self.output.consultation if isinstance(self.output, ConsultationOutput) else None

    @property
    def text(self) -> str:
        return (
            self.output.reply
            if isinstance(self.output, SupportOutput)
            else self.output.consultation.reply
        )


class Agent(Protocol):
    async def execute(self, request: AgentRequest) -> AgentResult: ...


def valid_lead(lead: object) -> bool:
    return isinstance(lead, Lead) and all(
        getattr(lead, item.name) is None or isinstance(getattr(lead, item.name), str)
        for item in fields(Lead)
    )


def valid_request(request: object) -> bool:
    if not isinstance(request, AgentRequest):
        return False
    return (
        isinstance(request.request_id, str)
        and bool(request.request_id.strip())
        and (request.session_id is None or isinstance(request.session_id, str))
        and (request.conversation_id is None or isinstance(request.conversation_id, str))
        and type(request.session_generation) is int
        and request.session_generation >= 0
        and isinstance(request.previous_results, tuple)
        and all(valid_step_result(item) for item in request.previous_results)
        and isinstance(request.message, str)
        and isinstance(request.history, tuple)
        and all(
            isinstance(item, HistoryMessage)
            and item.direction in ("incoming", "outgoing")
            and isinstance(item.text, str)
            for item in request.history
        )
        and isinstance(request.state, ClientState)
        and valid_lead(request.state.lead)
        and type(request.state.payment_options_mentioned) is bool
        and isinstance(request.business, BusinessContext)
        and isinstance(request.business.knowledge, tuple)
        and all(
            isinstance(item, KnowledgeDocument)
            and isinstance(item.source, str)
            and isinstance(item.text, str)
            for item in request.business.knowledge
        )
        and all(
            key in ("post_url", "post_description", "post_owner")
            and (value is None or isinstance(value, str))
            for key, value in request.business.post.items()
        )
        and isinstance(request.metadata, RequestMetadata)
        and isinstance(request.metadata.model, str)
        and bool(request.metadata.model.strip())
        and isinstance(request.metadata.source_type, str)
        and bool(request.metadata.source_type.strip())
    )


def valid_consultation(consultation: object) -> bool:
    if not isinstance(consultation, Consultation) or not valid_lead(consultation.lead):
        return False
    names = {item.name for item in fields(Lead)}
    cleared = consultation.cleared_fields
    return (
        isinstance(consultation.reply, str)
        and isinstance(cleared, tuple)
        and all(isinstance(name, str) and name in names for name in cleared)
        and len(set(cleared)) == len(cleared)
        and all(getattr(consultation.lead, name) is None for name in cleared)
    )


def valid_output(output: object) -> bool:
    if isinstance(output, ConsultationOutput):
        return valid_consultation(output.consultation)
    if isinstance(output, KnowledgeOutput):
        return (
            (
                output.query_planner_status is None
                or isinstance(output.query_planner_status, QueryPlannerStatus)
            )
            and isinstance(output.evidence, tuple)
            and all(
                isinstance(item, Evidence)
                and isinstance(item.evidence_id, str)
                and bool(item.evidence_id.strip())
                and isinstance(item.source, str)
                and bool(item.source.strip())
                and isinstance(item.text, str)
                and bool(item.text.strip())
                and type(item.relevance) in (float, int)
                and isfinite(item.relevance)
                and item.relevance > 0
                for item in output.evidence
            )
            and len({item.evidence_id for item in output.evidence}) == len(output.evidence)
        )
    if isinstance(output, SupportOutput):
        return (
            isinstance(output.reply, str)
            and isinstance(output.kind, SupportKind)
            and isinstance(output.evidence_ids, tuple)
            and all(isinstance(item, str) and bool(item.strip()) for item in output.evidence_ids)
            and len(set(output.evidence_ids)) == len(output.evidence_ids)
        )
    return False


def valid_step_result(step: object) -> bool:
    return (
        isinstance(step, StepResult)
        and isinstance(step.agent_id, str)
        and bool(step.agent_id.strip())
        and valid_result(step.result)
    )


def valid_result(result: object) -> bool:
    if (
        not isinstance(result, AgentResult)
        or not isinstance(result.status, AgentStatus)
        or type(result.completion_received) is not bool
        or (result.output is not None and not valid_output(result.output))
    ):
        return False
    if result.error is not None and (
        not isinstance(result.error, AgentError)
        or not isinstance(result.error.service, str)
        or not result.error.service
        or not isinstance(result.error.code, str)
        or not result.error.code
        or (
            result.error.status_code is not None
            and (
                type(result.error.status_code) is not int
                or not 100 <= result.error.status_code <= 599
            )
        )
        or type(result.error.definitely_not_sent) is not bool
    ):
        return False
    if result.status is AgentStatus.FAILED:
        return result.error is not None and result.output is None
    if result.error is not None or result.output is None:
        return False
    if isinstance(result.output, SupportOutput):
        return result.status is SUPPORT_STATUSES[result.output.kind]
    return result.status is AgentStatus.SUCCESS
