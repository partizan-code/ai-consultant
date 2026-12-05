"""Content-free projection of a validated workflow for the test chat."""

from collections.abc import Sequence
from dataclasses import asdict
from math import fsum

from ai_consultant_bot.ai_core.contracts import (
    DecisionResult,
    KnowledgeOutput,
    LegacyConsultationOutput,
    OrchestrationResult,
    StepResult,
    SupportOutput,
)
from ai_consultant_bot.decisions import ChoiceAnswer, NoulAnswer
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_usage import ModelUsage


def _decision_usage(routing: DecisionResult) -> ModelUsage | None:
    if routing.usage is not None:
        return routing.usage
    # Older callers may still construct DecisionResult using only its typed response.
    response = routing.response
    if response is not None:
        return ModelUsage(
            response.model,
            response.provider,
            response.usage.input_tokens,
            response.usage.output_tokens,
            response.usage.cost,
            response.id,
        )
    return ModelUsage() if routing.completion_received else None


def llm_usage_trace(routing: DecisionResult | None, steps: Sequence[StepResult]) -> dict:
    """One entry per executed call, including failed attempts with unknown accounting.

    None means no call; an empty ModelUsage means an attempted call without metadata.
    Generation IDs deduplicate projections, never synthesize identity from model/stage.
    """
    calls = []
    seen = set()

    def add(stage: str, usage: ModelUsage | None) -> None:
        if usage is None:
            return
        if usage.generation_id is not None:
            if usage.generation_id in seen:
                return
            seen.add(usage.generation_id)
        values = (usage.input_tokens, usage.output_tokens, usage.cost_usd)
        availability = (
            "available"
            if all(value is not None for value in values)
            else "partial"
            if any(value is not None for value in values)
            else "unavailable"
        )
        calls.append({"stage": stage, **asdict(usage), "usage_status": availability})

    if routing is not None:
        add("decision", _decision_usage(routing))
    for step in steps:
        stage = "query_planner" if step.agent_id == "knowledge" else step.agent_id
        usage = step.result.usage
        if usage is None and step.result.completion_received:
            usage = ModelUsage()
        add(stage, usage)
    missing = [call["stage"] for call in calls if call["cost_usd"] is None]
    known_cost = fsum(call["cost_usd"] for call in calls if call["cost_usd"] is not None)

    def tokens(key: str) -> int | None:
        return (
            sum(call[key] for call in calls)
            if all(call[key] is not None for call in calls)
            else None
        )

    return {
        "llm_calls": calls,
        "usage_summary": {
            "known_cost_usd": known_cost,
            "total_cost_usd": known_cost if not missing else None,
            "cost_complete": not missing,
            "missing_cost_stages": missing,
            "total_input_tokens": tokens("input_tokens"),
            "total_output_tokens": tokens("output_tokens"),
        },
    }


def _decision_trace(routing: DecisionResult) -> dict:
    response = routing.response
    answers = response.answers if response else {}
    primary = answers.get("primary_intent")
    clarify = answers.get("needs_clarification")
    multiple = answers.get("multiple_intents")
    usage = _decision_usage(routing)
    return {
        "model": usage.model if usage else None,
        "provider": usage.provider if usage else None,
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
        "cost": usage.cost_usd if usage else None,
        "input_tokens": usage.input_tokens if usage else None,
        "output_tokens": usage.output_tokens if usage else None,
    }


def workflow_trace(result: OrchestrationResult, knowledge: Sequence[KnowledgeDocument]) -> dict:
    """Keep diagnostics out of dialogue state and never serialize agent payloads."""
    used_ids = (
        set(result.output.evidence_ids) if isinstance(result.output, SupportOutput) else set()
    )
    return {
        **llm_usage_trace(result.routing, result.steps),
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
