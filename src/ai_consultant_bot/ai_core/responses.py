"""Deterministic composition and a final gate before any persistence or sending."""

from dataclasses import fields

from ai_consultant_bot.ai_core.contracts import (
    AgentResult,
    AgentStatus,
    ComposedResponse,
    valid_result,
)
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.consultation import Consultation
from ai_consultant_bot.storage import Lead


class OrchestrationError(APIError):
    def __init__(
        self,
        service: str,
        code: str,
        status_code: int | None = None,
        *,
        definitely_not_sent: bool = False,
        completion_received: bool = False,
    ) -> None:
        super().__init__(service, code, status_code, definitely_not_sent=definitely_not_sent)
        self.completion_received = completion_received


class ResponseComposer:
    def compose(self, result: AgentResult) -> ComposedResponse:
        return ComposedResponse(
            result.status,
            result.draft,
            result.consultation,
            result.error,
            result.completion_received,
        )


class ResponseValidator:
    def __init__(self, settings: Settings) -> None:
        self._reply_max_chars = settings.consultation_reply_max_chars
        self._lead_field_max_chars = settings.lead_field_max_chars

    def validate(self, response: ComposedResponse) -> Consultation:
        if not isinstance(response, ComposedResponse) or not valid_result(
            AgentResult(
                response.status,
                response.text,
                response.consultation,
                response.error,
                response.completion_received,
            )
        ):
            raise OrchestrationError(
                "ai_core",
                "invalid_composed_response",
                completion_received=(
                    isinstance(response, ComposedResponse) and response.completion_received is True
                ),
            )
        if response.status is not AgentStatus.SUCCESS:
            if response.error is not None:
                error = response.error
                raise OrchestrationError(
                    error.service,
                    error.code,
                    error.status_code,
                    definitely_not_sent=error.definitely_not_sent,
                    completion_received=response.completion_received,
                )
            raise OrchestrationError(
                "ai_core", "agent_not_successful", completion_received=response.completion_received
            )
        consultation = response.consultation
        if (
            not response.text.strip()
            or len(response.text) > self._reply_max_chars
            or any(
                value is not None and (not value.strip() or len(value) > self._lead_field_max_chars)
                for item in fields(Lead)
                for value in (getattr(consultation.lead, item.name),)
            )
        ):
            raise OrchestrationError(
                "ai_core",
                "invalid_composed_response",
                completion_received=response.completion_received,
            )
        return consultation
