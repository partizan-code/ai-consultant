"""Allowlisted Python execution plans; intent understanding belongs to the LLM."""

from typing import Protocol

from ai_consultant_bot.ai_core.contracts import (
    AgentRequest,
    RoutingDecision,
    RoutingReason,
    WorkflowPlan,
    WorkflowStep,
)

LEGACY_CONSULTATION = "legacy_consultation"
KNOWLEDGE = "knowledge"
SUPPORT = "support"
SALES = "sales"
LEGACY_PLAN = WorkflowPlan(LEGACY_CONSULTATION, (WorkflowStep(LEGACY_CONSULTATION),))
SUPPORT_PLAN = WorkflowPlan("knowledge_support", (WorkflowStep(KNOWLEDGE), WorkflowStep(SUPPORT)))
SALES_PLAN = WorkflowPlan(SALES, (WorkflowStep(SALES),))
WORKFLOWS = {plan.workflow_id: plan for plan in (LEGACY_PLAN, SUPPORT_PLAN, SALES_PLAN)}
MAX_KNOWLEDGE_QUERIES = 3
MAX_QUERY_CHARS = 200
INTENTS = frozenset(("company_information", "service", "sales", "product", "mixed", "ambiguous"))
REASON_CODES = frozenset(
    (
        "information_question",
        "service_question",
        "sales_request",
        "product_question",
        "mixed_request",
        "unclear_request",
        "context_followup",
        "clarification_required",
        "decision_error",
    )
)


def valid_decision(decision: object) -> bool:
    return (
        isinstance(decision, RoutingDecision)
        and isinstance(decision.intent, str)
        and decision.intent in INTENTS
        and isinstance(decision.workflow_id, str)
        and decision.workflow_id in WORKFLOWS
        and type(decision.needs_clarification) is bool
        and isinstance(decision.reason_code, str)
        and decision.reason_code in REASON_CODES
        and isinstance(decision.routing_reasons, tuple)
        and all(isinstance(reason, RoutingReason) for reason in decision.routing_reasons)
        and isinstance(decision.knowledge_queries, tuple)
        and len(decision.knowledge_queries) <= MAX_KNOWLEDGE_QUERIES
        and all(
            isinstance(query, str) and query.strip() == query and 0 < len(query) <= MAX_QUERY_CHARS
            for query in decision.knowledge_queries
        )
        and len(set(decision.knowledge_queries)) == len(decision.knowledge_queries)
        and (
            decision.workflow_id != SUPPORT_PLAN.workflow_id
            or (
                decision.intent in ("company_information", "service")
                and not decision.needs_clarification
            )
        )
        and (
            decision.workflow_id != SALES
            or (
                decision.intent == "sales"
                and not decision.needs_clarification
                and decision.reason_code in ("sales_request", "context_followup")
                and all(
                    reason is RoutingReason.SALES_ELIGIBLE for reason in decision.routing_reasons
                )
            )
        )
    )


class AgentRouter(Protocol):
    def route(self, decision: RoutingDecision | AgentRequest) -> WorkflowPlan: ...


class LegacyAgentRouter:
    def route(self, request: AgentRequest) -> WorkflowPlan:
        return LEGACY_PLAN


class TextWorkflowRouter:
    def route(self, decision: RoutingDecision) -> WorkflowPlan:
        if not valid_decision(decision):
            return LEGACY_PLAN
        return WORKFLOWS[decision.workflow_id]
