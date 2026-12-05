"""Content-bearing diagnostics, explicitly captured only for the admin test chat."""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

from ai_consultant_bot.ai_core.contracts import (
    Evidence,
    OrchestrationResult,
    QueryPlannerStatus,
    SupportKind,
    SupportOutput,
)
from ai_consultant_bot.ai_core.diagnostics import workflow_trace
from ai_consultant_bot.knowledge import KnowledgeDocument


@dataclass(frozen=True)
class RetrievalDiagnostics:
    queries: tuple[str, ...]
    planner_status: QueryPlannerStatus | None
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class SupportDiagnostics:
    kind: SupportKind
    selected_evidence_ids: tuple[str, ...]
    unused_evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SandboxWorkflowDiagnostics:
    retrieval: RetrievalDiagnostics
    support: SupportDiagnostics


def sandbox_workflow_trace(
    result: OrchestrationResult,
    knowledge: Sequence[KnowledgeDocument],
    retrieval: RetrievalDiagnostics | None,
) -> dict:
    """Project only explicit fields; never include requests or raw model payloads."""
    trace = workflow_trace(result, knowledge)
    if retrieval is not None and isinstance(result.output, SupportOutput):
        trace["knowledge_support"] = asdict(
            SandboxWorkflowDiagnostics(
                retrieval,
                SupportDiagnostics(
                    result.output.kind,
                    result.output.evidence_ids,
                    tuple(
                        item.evidence_id
                        for item in retrieval.evidence
                        if item.evidence_id not in result.output.evidence_ids
                    ),
                ),
            )
        )
    return trace
