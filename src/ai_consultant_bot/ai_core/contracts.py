"""Immutable request snapshots and typed specialist results for the legacy migration."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, Protocol

from ai_consultant_bot.consultation import Consultation
from ai_consultant_bot.knowledge import KnowledgeDocument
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


@dataclass(frozen=True)
class AgentError:
    """Safe metadata only: no exception text, prompts, URLs or customer data."""

    service: str
    code: str
    status_code: int | None = None
    definitely_not_sent: bool = False


@dataclass(frozen=True)
class AgentResult:
    status: AgentStatus
    draft: str | None = None
    consultation: Consultation | None = None
    error: AgentError | None = None
    # Distinguish an HTTP failure from a rejected HTTP 200 completion for accounting.
    completion_received: bool = False


@dataclass(frozen=True)
class ComposedResponse:
    status: AgentStatus
    text: str | None
    consultation: Consultation | None
    error: AgentError | None
    completion_received: bool


@dataclass(frozen=True)
class OrchestrationResult:
    """Only a successfully validated consultation may leave the orchestrator."""

    request_id: str
    agent_id: str
    consultation: Consultation
    completion_received: bool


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


def valid_result(result: object) -> bool:
    if (
        not isinstance(result, AgentResult)
        or not isinstance(result.status, AgentStatus)
        or type(result.completion_received) is not bool
        or (result.draft is not None and not isinstance(result.draft, str))
        or (result.consultation is not None and not valid_consultation(result.consultation))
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
    if result.status is AgentStatus.SUCCESS:
        return (
            result.error is None
            and result.consultation is not None
            and result.draft == result.consultation.reply
        )
    return result.status is not AgentStatus.FAILED or result.error is not None
