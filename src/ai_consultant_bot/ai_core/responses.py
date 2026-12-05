"""Deterministic composition and a final gate before any persistence or sending."""

from dataclasses import fields
from typing import NoReturn

from ai_consultant_bot.ai_core.contracts import (
    AgentResult,
    AgentStatus,
    ComposedResponse,
    ConsultationOutput,
    KnowledgeOutput,
    StepResult,
    SupportKind,
    SupportOutput,
    valid_result,
    valid_step_result,
)
from ai_consultant_bot.ai_core.routing import KNOWLEDGE, LEGACY_CONSULTATION, SUPPORT
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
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
        self.usage_trace: dict | None = None


class ResponseComposer:
    def compose(self, results: tuple[StepResult, ...] | AgentResult) -> ComposedResponse:
        # A single result remains useful for callers checking the legacy adapter.
        steps = (
            (StepResult(LEGACY_CONSULTATION, results),)
            if isinstance(results, AgentResult)
            else results
        )
        result = steps[-1].result
        evidence = tuple(
            evidence
            for step in steps
            if isinstance(step.result.output, KnowledgeOutput)
            for evidence in step.result.output.evidence
        )
        return ComposedResponse(
            result.status,
            result.draft,
            result.consultation,
            result.error,
            any(step.result.completion_received for step in steps),
            result.output,
            steps,
            evidence,
        )


class ResponseValidator:
    def __init__(self, settings: Settings) -> None:
        self._reply_max_chars = settings.consultation_reply_max_chars
        self._lead_field_max_chars = settings.lead_field_max_chars

    def validate(self, response: ComposedResponse) -> ConsultationOutput | SupportOutput:
        if not isinstance(response, ComposedResponse) or not valid_result(
            AgentResult(
                response.status,
                response.output,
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
        if response.status is AgentStatus.FAILED:
            if response.error is not None:
                error = response.error
                raise OrchestrationError(
                    error.service,
                    error.code,
                    error.status_code,
                    definitely_not_sent=error.definitely_not_sent,
                    completion_received=response.completion_received,
                )
        if (
            not isinstance(response.steps, tuple)
            or not response.steps
            or not all(valid_step_result(step) for step in response.steps)
            or response.steps[-1].result.output != response.output
            or response.steps[-1].result.status != response.status
            or response.completion_received
            != any(step.result.completion_received for step in response.steps)
            or any(step.result.status is AgentStatus.FAILED for step in response.steps)
            or not isinstance(response.text, str)
            or not response.text.strip()
            or len(response.text) > self._reply_max_chars
        ):
            self._reject(response)
        output = response.output
        consultation = response.consultation
        if isinstance(output, ConsultationOutput):
            if (
                tuple(step.agent_id for step in response.steps)
                not in ((LEGACY_CONSULTATION,), ("sales",))
                or consultation != output.consultation
                or response.text != consultation.reply
                or response.evidence
                or any(
                    value is not None
                    and (not value.strip() or len(value) > self._lead_field_max_chars)
                    for item in fields(Lead)
                    for value in (getattr(consultation.lead, item.name),)
                )
            ):
                self._reject(response)
            return output
        if not isinstance(output, SupportOutput):
            self._reject(response)
        if (
            tuple(step.agent_id for step in response.steps) != (KNOWLEDGE, SUPPORT)
            or not isinstance(response.steps[0].result.output, KnowledgeOutput)
            or consultation is not None
            or response.text != output.reply
            or response.evidence != response.steps[0].result.output.evidence
            or not set(output.evidence_ids) <= {item.evidence_id for item in response.evidence}
            or (output.kind is SupportKind.ANSWER and not output.evidence_ids)
        ):
            self._reject(response)
        return output

    @staticmethod
    def _reject(response: ComposedResponse) -> NoReturn:
        raise OrchestrationError(
            "ai_core",
            "invalid_composed_response",
            completion_received=response.completion_received,
        )
