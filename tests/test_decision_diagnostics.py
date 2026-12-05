"""Routing reasons and their content-free UI projection using synthetic Decisions."""

import asyncio
import json

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ai_consultant_bot.ai_core.contracts import RoutingReason
from ai_consultant_bot.ai_core.diagnostics import workflow_trace
from ai_consultant_bot.ai_core.legacy import build_legacy_request
from ai_consultant_bot.ai_core.routing import LEGACY_PLAN, SUPPORT_PLAN, TextWorkflowRouter
from ai_consultant_bot.ai_core.text_workflow import create_text_orchestrator
from ai_consultant_bot.config import Settings
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import Lead
from tests.decision_fixtures import decision_response_data, is_decision, is_query_planner


def show_trace(trace):
    from ai_consultant_bot.model_sandbox_panel import show_agent_work

    show_agent_work(trace)


def run_workflow(raw, *, failure=None):
    request = build_legacy_request(
        request_id="synthetic-request",
        history=[{"direction": "incoming", "text": "private-message"}],
        lead=Lead(name="private-name", phone="private-phone"),
        post={},
        source_type="message",
        model="synthetic/model",
        knowledge=[KnowledgeDocument("facts.md", "private-knowledge")],
    )

    def handler(http_request):
        body = json.loads(http_request.content)
        if is_decision(body):
            if failure == "http":
                return httpx.Response(503, text="private-provider-body")
            if failure == "timeout":
                raise TimeoutError("private-exception")
            if failure == "json":
                return httpx.Response(200, text="private-invalid-json")
            return httpx.Response(200, json=raw)
        if is_query_planner(body):
            data = {"knowledge_queries": ["private-query"]}
        elif "evidence_ids" in body["messages"][0]["content"]:
            data = {"reply": "Уточните вопрос.", "kind": "clarification", "evidence_ids": []}
        else:
            data = {"reply": "Уточните вопрос.", "lead": {}}
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]},
        )

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            return await create_text_orchestrator(settings, client).run(request)

    result = asyncio.run(run())
    return result, workflow_trace(result, request.business.knowledge)


@pytest.mark.parametrize(
    "intent,confidence,clarify,multiple,ambiguous,reasons",
    [
        ("service", 0.99, 0.10, 0.05, 0.01, ("knowledge_support_eligible",)),
        ("company_information", 1.0, 0.10, 0.05, 0.01, ("knowledge_support_eligible",)),
        ("mixed", 0.99, 0.10, 0.10, 0.01, ("intent_requires_legacy",)),
        ("ambiguous", 0.99, 0.10, 0.10, None, ("intent_requires_legacy",)),
        ("service", 0.99, 0.50, 0.10, 0.01, ("needs_clarification",)),
        ("service", 0.99, 0.10, 0.50, 0.01, ("multiple_intents",)),
        ("service", 0.99, 0.10, 0.10, 0.50, ("ambiguous_probability_high",)),
        ("service", 0.799, 0.10, 0.10, 0.01, ("confidence_below_threshold",)),
        ("product", 0.99, 0.10, 0.10, 0.01, ("intent_requires_legacy",)),
        (
            "product",
            0.79,
            0.85,
            0.65,
            0.50,
            (
                "intent_requires_legacy",
                "needs_clarification",
                "multiple_intents",
                "confidence_below_threshold",
                "ambiguous_probability_high",
            ),
        ),
        ("service", None, 0.0, 0.0, None, ("confidence_unavailable",)),
        ("service", 0.99, 0.0, 0.0, None, ("knowledge_support_eligible",)),
    ],
)
def test_reasons_match_executed_workflow_and_streamlit(
    intent, confidence, clarify, multiple, ambiguous, reasons
):
    raw = decision_response_data(intent=intent)
    primary = raw["answers"]["primary_intent"]
    if confidence is None:
        del primary["confidence"]
    else:
        primary["confidence"] = confidence
    if ambiguous is None:
        del primary["probabilities"]
    else:
        primary["probabilities"] = {
            key: ambiguous if key == "ambiguous" else 1 - ambiguous if key == intent else 0
            for key in primary["probabilities"]
        }
    raw["answers"]["needs_clarification"]["noul"] = clarify
    raw["answers"]["multiple_intents"]["noul"] = multiple
    result, trace = run_workflow(raw)
    routing = result.routing
    expected_plan = SUPPORT_PLAN if reasons == ("knowledge_support_eligible",) else LEGACY_PLAN
    assert TextWorkflowRouter().route(routing.decision) == expected_plan
    assert result.agent_id == expected_plan.workflow_id
    assert tuple(step.agent_id for step in result.steps) == tuple(
        step.agent_id for step in expected_plan.steps
    )
    assert routing.error_code is None
    assert all(isinstance(reason, RoutingReason) for reason in routing.decision.routing_reasons)
    assert routing.decision.routing_reasons == tuple(RoutingReason(reason) for reason in reasons)
    decision = trace["decision"]
    assert decision["routing_reasons"] == list(reasons)
    assert decision["confidence"] == confidence
    assert decision["needs_clarification_noul"] == clarify
    assert decision["multiple_intents_noul"] == multiple
    assert decision["ambiguous_probability"] == ambiguous
    assert decision["reason_code"] == routing.decision.reason_code
    assert "private-" not in json.dumps(trace)

    app = AppTest.from_function(show_trace, args=(trace,)).run()
    assert not app.exception
    texts = [item.value for item in app.text]
    for label, value in (
        ("Confidence", confidence),
        ("Noul: необходимость уточнения", clarify),
        ("Noul: несколько намерений", multiple),
        ("Probability: ambiguous", ambiguous),
    ):
        if value is None:
            assert not any(text.startswith(label + ":") for text in texts)
        else:
            assert f"{label}: {value}" in texts
    assert "Причина маршрутизации: " + ", ".join(reasons) in texts
    assert f"Код намерения: {routing.decision.reason_code}" in texts
    assert f"Workflow: {result.agent_id}" in texts


@pytest.mark.parametrize(
    "failure,error_code,received",
    [
        ("http", "decision_provider_error", False),
        ("timeout", "decision_timeout", False),
        ("json", "invalid_routing_decision", True),
        ("refusal", "decision_refusal", True),
        ("noul_refusal", "decision_refusal", True),
    ],
)
def test_decision_errors_show_only_safe_codes_and_available_values(failure, error_code, received):
    raw = decision_response_data()
    if failure in ("refusal", "noul_refusal"):
        key = "primary_intent" if failure == "refusal" else "needs_clarification"
        raw["answers"][key] = {"type": "refusal", "reason": "private-refusal"}
    result, trace = run_workflow(raw, failure=failure)
    decision = trace["decision"]
    assert result.agent_id == "legacy_consultation"
    assert result.routing.completion_received is received
    assert decision["routing_reasons"] == ["decision_error"]
    assert decision["reason_code"] == "decision_error"
    assert decision["error_code"] == error_code
    assert decision["confidence"] is None
    assert decision["needs_clarification_noul"] == (0.0 if failure == "refusal" else None)
    assert decision["multiple_intents_noul"] == (
        0.0 if failure in ("refusal", "noul_refusal") else None
    )
    assert decision["ambiguous_probability"] == (0.0 if failure == "noul_refusal" else None)
    assert "private-" not in json.dumps(trace)
    app = AppTest.from_function(show_trace, args=(trace,)).run()
    assert not app.exception
    texts = [item.value for item in app.text]
    assert f"Ошибка Decision: {error_code}" in texts
    assert "Причина маршрутизации: decision_error" in texts
