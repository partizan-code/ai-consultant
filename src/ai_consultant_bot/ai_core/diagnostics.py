"""Content-free projection of a validated workflow for the test chat."""

from collections.abc import Sequence

from ai_consultant_bot.ai_core.contracts import (
    KnowledgeOutput,
    LegacyConsultationOutput,
    OrchestrationResult,
    SupportOutput,
)
from ai_consultant_bot.knowledge import KnowledgeDocument


def workflow_trace(result: OrchestrationResult, knowledge: Sequence[KnowledgeDocument]) -> dict:
    """Keep diagnostics out of dialogue state and never serialize agent payloads."""
    used_ids = (
        set(result.output.evidence_ids) if isinstance(result.output, SupportOutput) else set()
    )
    return {
        "request_id": result.request_id,
        "workflow_id": result.agent_id,
        "status": result.steps[-1].result.status.value,
        "decision": (
            {
                "model": result.routing.response.model if result.routing.response else None,
                "provider": result.routing.response.provider if result.routing.response else None,
                "confidence": result.routing.confidence,
                "intent": result.routing.decision.intent,
                "workflow": result.routing.decision.workflow_id,
                "cost": result.routing.response.usage.cost if result.routing.response else None,
                "input_tokens": result.routing.response.usage.input_tokens
                if result.routing.response
                else None,
                "output_tokens": result.routing.response.usage.output_tokens
                if result.routing.response
                else None,
            }
            if result.routing
            else None
        ),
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
