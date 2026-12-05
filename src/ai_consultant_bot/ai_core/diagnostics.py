"""Content-free projection of a validated workflow for the test chat."""

from collections.abc import Sequence

from ai_consultant_bot.ai_core.contracts import (
    DecisionResult,
    KnowledgeOutput,
    LegacyConsultationOutput,
    OrchestrationResult,
    SupportOutput,
)
from ai_consultant_bot.decisions import ChoiceAnswer, NoulAnswer
from ai_consultant_bot.knowledge import KnowledgeDocument


def _decision_trace(routing: DecisionResult) -> dict:
    response = routing.response
    answers = response.answers if response else {}
    primary = answers.get("primary_intent")
    clarify = answers.get("needs_clarification")
    multiple = answers.get("multiple_intents")
    return {
        "model": response.model if response else None,
        "provider": response.provider if response else None,
        "confidence": routing.confidence,
        "needs_clarification_noul": clarify.noul if isinstance(clarify, NoulAnswer) else None,
        "multiple_intents_noul": multiple.noul if isinstance(multiple, NoulAnswer) else None,
        "ambiguous_probability": (
            primary.probabilities.get("ambiguous")
            if isinstance(primary, ChoiceAnswer) and primary.probabilities is not None
            else None
        ),
        "intent": routing.decision.intent,
        "workflow": routing.decision.workflow_id,
        "reason_code": routing.decision.reason_code,
        "routing_reasons": [reason.value for reason in routing.decision.routing_reasons],
        "error_code": routing.error_code,
        "cost": response.usage.cost if response else None,
        "input_tokens": response.usage.input_tokens if response else None,
        "output_tokens": response.usage.output_tokens if response else None,
    }


def workflow_trace(result: OrchestrationResult, knowledge: Sequence[KnowledgeDocument]) -> dict:
    """Keep diagnostics out of dialogue state and never serialize agent payloads."""
    used_ids = (
        set(result.output.evidence_ids) if isinstance(result.output, SupportOutput) else set()
    )
    return {
        "request_id": result.request_id,
        "workflow_id": result.agent_id,
        "status": result.steps[-1].result.status.value,
        "decision": _decision_trace(result.routing) if result.routing else None,
        "steps": [
            *(
                [
                    {
                        "stage": "decision",
                        "status": "fallback" if result.routing.error_code else "success",
                    }
                ]
                if result.routing
                else []
            ),
            {"stage": "routing", "status": "success"},
            *(
                {
                    "stage": step.agent_id,
                    "status": step.result.status.value,
                    **(
                        {"query_planner_status": step.result.output.query_planner_status.value}
                        if isinstance(step.result.output, KnowledgeOutput)
                        and step.result.output.query_planner_status is not None
                        else {}
                    ),
                }
                for step in result.steps
            ),
            {"stage": "composition", "status": "success"},
            {"stage": "validation", "status": "success"},
        ],
        "sources": [
            {"evidence_id": item.evidence_id, "source": item.source}
            for item in result.evidence
            if item.evidence_id in used_ids
        ],
        # Legacy has no citations: supplied context must not be presented as used evidence.
        "context_sources": (
            list(dict.fromkeys(item.source for item in knowledge))
            if isinstance(result.output, LegacyConsultationOutput)
            else []
        ),
    }
