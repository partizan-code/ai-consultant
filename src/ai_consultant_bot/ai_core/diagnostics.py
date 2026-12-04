"""Content-free projection of a validated workflow for the test chat."""

from collections.abc import Sequence

from ai_consultant_bot.ai_core.contracts import (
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
                {"stage": step.agent_id, "status": step.result.status.value}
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
