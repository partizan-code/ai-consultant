"""Request-local accounting from synthetic responses; no real API or browser calls."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ai_consultant_bot.ai_core.contracts import (
    AgentResult,
    AgentStatus,
    KnowledgeOutput,
    RoutingDecision,
    StepResult,
    SupportKind,
    SupportOutput,
)
from ai_consultant_bot.ai_core.diagnostics import llm_usage_trace, workflow_trace
from ai_consultant_bot.ai_core.knowledge import KnowledgeSpecialist
from ai_consultant_bot.ai_core.legacy import LegacyConsultationAgent, build_legacy_request
from ai_consultant_bot.ai_core.query_planner import KnowledgeQueryPlanner
from ai_consultant_bot.ai_core.support import SupportSpecialist
from ai_consultant_bot.ai_core.text_workflow import create_text_orchestrator
from ai_consultant_bot.config import Settings
from ai_consultant_bot.model_sandbox import ModelDialogue
from ai_consultant_bot.model_usage import ModelUsage
from ai_consultant_bot.openrouter import CompletionAPIError, CompletionResult, OpenRouterClient
from ai_consultant_bot.panel_client import PanelError, admin_request
from ai_consultant_bot.storage import Lead, open_database
from ai_consultant_bot.web import create_app
from tests.decision_fixtures import decision_response_data, is_decision, is_query_planner


def request_data():
    return build_legacy_request(
        history=[{"direction": "incoming", "text": "private-message"}],
        lead=Lead(),
        post={},
        source_type="message",
        model="requested/model",
        knowledge=(),
    )


def chat_response(content, *, stage="support", cost=0.000017):
    return {
        "model": "actual/" + stage,
        "provider": "actual-provider",
        "id": "generation-" + stage,
        "usage": {"prompt_tokens": 31, "completion_tokens": 9, "cost": cost},
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
    }


def workflow_handler(*, legacy=False, planner_invalid=False, decision_invalid=False, missing=False):
    calls = []

    def handler(request):
        body = json.loads(request.content)
        assert request.url.path in ("/api/alpha/decisions", "/api/v1/chat/completions")
        if is_decision(body):
            calls.append("decision")
            data = decision_response_data(
                workflow="legacy_consultation" if legacy else "knowledge_support"
            )
            data.update(id="generation-decision", provider="decision-provider")
            data["usage"] = {"input_tokens": 13, "output_tokens": 0, "cost": 0.000013}
            if decision_invalid:
                data["answers"] = {}
        else:
            assert body["usage"] == {"include": True}
            if is_query_planner(body):
                stage = "query_planner"
                content = "invalid-json" if planner_invalid else '{"knowledge_queries":["вопрос"]}'
            else:
                stage = "legacy_consultation" if legacy or decision_invalid else "support"
                content = json.dumps(
                    {"reply": "Уточните вопрос.", "lead": {}}
                    if stage == "legacy_consultation"
                    else {"reply": "Уточните вопрос.", "kind": "clarification", "evidence_ids": []}
                )
            calls.append(stage)
            data = chat_response(content, stage=stage)
            if missing and stage == "support":
                data.pop("model")
                data.pop("provider")
                data["usage"].pop("cost")
                data["usage"].pop("completion_tokens")
        return httpx.Response(200, json=data)

    return handler, calls


@pytest.mark.parametrize("cost", [0, 0.0000000000037, None])
def test_completion_usage_and_text_compatibility_issue_one_request_each(cost):
    data = chat_response("  synthetic answer  ", cost=cost)
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=data)

    async def run():
        async with OpenRouterClient(
            Settings(openrouter_api_key="synthetic-key"), transport=httpx.MockTransport(handler)
        ) as client:
            messages = [{"role": "user", "content": "synthetic"}]
            result = await client.complete_with_usage(
                messages, model="requested/model", max_tokens=25
            )
            assert result == CompletionResult(
                "synthetic answer",
                ModelUsage("actual/support", "actual-provider", 31, 9, cost, "generation-support"),
            )
            assert await client.complete(messages) == "synthetic answer"

    asyncio.run(run())
    assert len(calls) == 2
    assert all(call["usage"] == {"include": True} for call in calls)
    assert calls[0]["model"] == "requested/model" and calls[0]["max_tokens"] == 25


@pytest.mark.parametrize(
    "usage",
    [None, {}, {"prompt_tokens": True, "completion_tokens": -1, "cost": "0"}, {"cost": 10**400}],
)
def test_missing_or_invalid_metadata_is_never_inferred(usage):
    data = chat_response("answer")
    for key in ("model", "provider", "id"):
        data.pop(key)
    data["usage"] = usage

    async def run():
        async with OpenRouterClient(
            Settings(openrouter_api_key="synthetic-key"),
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data)),
        ) as client:
            result = await client.complete_with_usage([{"role": "user", "content": "synthetic"}])
            assert result.usage == ModelUsage()

    asyncio.run(run())


@pytest.mark.parametrize(
    "legacy,planner_invalid,decision_invalid",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (False, False, True),
    ],
)
def test_all_executed_calls_are_counted_once_including_parse_fallbacks(
    legacy, planner_invalid, decision_invalid
):
    handler, calls = workflow_handler(
        legacy=legacy, planner_invalid=planner_invalid, decision_invalid=decision_invalid
    )

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            result = await create_text_orchestrator(settings, client).run(request_data())
            trace = workflow_trace(result, ())
            assert [call["stage"] for call in trace["llm_calls"]] == calls
            assert all(call["usage_status"] == "available" for call in trace["llm_calls"])
            assert trace["usage_summary"] == {
                "known_cost_usd": pytest.approx(0.000013 + 0.000017 * (len(calls) - 1)),
                "total_cost_usd": pytest.approx(0.000013 + 0.000017 * (len(calls) - 1)),
                "cost_complete": True,
                "missing_cost_stages": [],
                "total_input_tokens": 13 + 31 * (len(calls) - 1),
                "total_output_tokens": 9 * (len(calls) - 1),
            }
            assert trace["decision"]["cost"] == 0.000013
            assert trace["llm_calls"][0]["provider"] == "decision-provider"
            assert "private-" not in json.dumps(trace)
            if planner_invalid:
                assert (
                    result.steps[0].result.output.query_planner_status == "original_text_fallback"
                )
            if decision_invalid:
                assert result.routing.response is None
                assert trace["decision"]["model"] == "typesafe/jev-1.13-test"
                assert trace["decision"]["error_code"] == "invalid_routing_decision"
            return trace

    trace = asyncio.run(run())
    assert len(calls) == (2 if legacy or decision_invalid else 3)
    app = AppTest.from_function(show_trace, args=(trace,)).run(timeout=15)
    assert not app.exception
    assert len(app.table[0].value) == len(calls)
    assert app.table[0].value["USD"].tolist() == ["0.000013"] + ["0.000017"] * (len(calls) - 1)
    assert any(text.value.startswith("Общая стоимость: $") for text in app.text)


def show_trace(trace):
    from ai_consultant_bot.model_sandbox_panel import show_agent_work

    show_agent_work(trace)


def test_unknown_cost_marks_summary_incomplete_and_ui_keeps_missing_values():
    handler, calls = workflow_handler(missing=True)

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            result = await create_text_orchestrator(settings, client).run(request_data())
            return workflow_trace(result, ())

    trace = asyncio.run(run())
    summary = trace["usage_summary"]
    assert calls == ["decision", "query_planner", "support"]
    assert summary["known_cost_usd"] == pytest.approx(0.000030)
    assert summary["total_cost_usd"] is None and not summary["cost_complete"]
    assert summary["missing_cost_stages"] == ["support"]
    assert summary["total_input_tokens"] == 75 and summary["total_output_tokens"] is None
    assert trace["llm_calls"][-1]["usage_status"] == "partial"
    app = AppTest.from_function(show_trace, args=(trace,)).run(timeout=15)
    assert not app.exception
    row = app.table[0].value.iloc[-1]
    assert row["Модель"] == row["Provider"] == row["Output"] == row["USD"] == "—"
    texts = [text.value for text in app.text]
    assert (
        "Известная стоимость: $0.00003 USD. Итог неполный — стоимость Support недоступна." in texts
    )
    assert not any(text.startswith("Общая стоимость:") for text in texts)


@pytest.mark.parametrize("failure", ["http", "timeout", "json", "missing_metadata"])
def test_decision_without_accounting_keeps_legacy_cost_as_subtotal(failure):
    legacy_handler, _ = workflow_handler(legacy=True)
    calls = []

    def handler(request):
        calls.append(request.url.path)
        if not is_decision(json.loads(request.content)):
            return legacy_handler(request)
        if failure == "http":
            return httpx.Response(503)
        if failure == "timeout":
            raise httpx.ReadTimeout("synthetic", request=request)
        if failure == "json":
            return httpx.Response(200, text="invalid-json")
        data = decision_response_data()
        for key in ("model", "provider", "usage", "id"):
            data.pop(key)
        return httpx.Response(200, json=data)

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            result = await create_text_orchestrator(settings, client).run(request_data())
            trace = workflow_trace(result, ())
            assert [call["stage"] for call in trace["llm_calls"]] == [
                "decision",
                "legacy_consultation",
            ]
            decision = trace["llm_calls"][0]
            assert decision == {
                "stage": "decision",
                "model": None,
                "provider": None,
                "input_tokens": None,
                "output_tokens": None,
                "cost_usd": None,
                "generation_id": None,
                "usage_status": "unavailable",
            }
            summary = trace["usage_summary"]
            assert summary["known_cost_usd"] == 0.000017
            assert summary["total_cost_usd"] is None and not summary["cost_complete"]
            assert summary["missing_cost_stages"] == ["decision"]

    asyncio.run(run())
    assert len(calls) == 2


@pytest.mark.parametrize("disabled", [True, False])
def test_errors_before_sending_and_support_without_knowledge_do_not_add_calls(disabled, tmp_path):
    def forbidden(request):
        pytest.fail("No request should have been sent")

    async def run():
        settings = Settings(
            environment="staging" if disabled else "local",
            openrouter_api_key="synthetic-key" if disabled else "",
            database_path=tmp_path / "unused.sqlite3",
            knowledge_base_path=tmp_path / "knowledge",
        )
        async with OpenRouterClient(settings, transport=httpx.MockTransport(forbidden)) as client:
            legacy = await LegacyConsultationAgent(settings, client).execute(request_data())
            support = await SupportSpecialist(settings, client).execute(request_data())
            assert legacy.status is support.status is AgentStatus.FAILED
            assert legacy.usage is support.usage is None
            assert (
                llm_usage_trace(
                    None,
                    (StepResult("legacy_consultation", legacy), StepResult("support", support)),
                )["llm_calls"]
                == []
            )

    asyncio.run(run())


@pytest.mark.parametrize("agent_id", ["query_planner", "support", "legacy_consultation"])
@pytest.mark.parametrize("failure", ["parser", "envelope", "http", "timeout"])
def test_usage_survives_agent_failures_and_unavailable_calls_are_not_free(agent_id, failure):
    data = chat_response("invalid-json", stage=agent_id, cost=0)
    if failure == "envelope":
        data["choices"][0]["finish_reason"] = "length"
    calls = []

    def handler(request):
        calls.append(request)
        if failure == "http":
            return httpx.Response(503, text="private-body")
        if failure == "timeout":
            raise httpx.ReadTimeout("private-timeout", request=request)
        return httpx.Response(200, json=data)

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            request = request_data()
            if agent_id == "query_planner":
                request = replace(
                    request,
                    routing_decision=RoutingDecision(
                        "service", "knowledge_support", (), False, "service_question"
                    ),
                )
                result = await KnowledgeSpecialist(
                    planner=KnowledgeQueryPlanner(settings, client)
                ).execute(request)
                assert result.output.query_planner_status == "original_text_fallback"
            else:
                knowledge = StepResult(
                    "knowledge", AgentResult(AgentStatus.SUCCESS, KnowledgeOutput())
                )
                request = replace(request, previous_results=(knowledge,))
                agent = (
                    SupportSpecialist(settings, client)
                    if agent_id == "support"
                    else LegacyConsultationAgent(settings, client)
                )
                result = await agent.execute(request)
                assert result.status is AgentStatus.FAILED
            trace = llm_usage_trace(
                None,
                (StepResult("knowledge" if agent_id == "query_planner" else agent_id, result),),
            )
            assert len(trace["llm_calls"]) == 1
            summary = trace["usage_summary"]
            if failure in ("http", "timeout"):
                assert result.usage == ModelUsage()
                assert summary["total_cost_usd"] is None
                assert summary["missing_cost_stages"] == [agent_id]
                assert trace["llm_calls"][0]["usage_status"] == "unavailable"
            else:
                assert result.usage.cost_usd == 0
                assert summary["total_cost_usd"] == 0 and summary["cost_complete"]
                assert result.usage.model == "actual/" + agent_id

    asyncio.run(run())
    assert len(calls) == 1


def test_duplicate_generation_ids_and_local_knowledge_are_not_billed_twice():
    usage = ModelUsage("actual/model", None, 2, 0, 0, "same-generation")
    first = StepResult(
        "knowledge", AgentResult(AgentStatus.SUCCESS, KnowledgeOutput(), usage=usage)
    )
    second = StepResult(
        "support",
        AgentResult(
            AgentStatus.NEEDS_CLARIFICATION,
            SupportOutput("Уточните вопрос.", SupportKind.CLARIFICATION),
            usage=usage,
        ),
    )
    local = StepResult("knowledge", AgentResult(AgentStatus.SUCCESS, KnowledgeOutput()))
    trace = llm_usage_trace(None, (first, second, local))
    assert len(trace["llm_calls"]) == 1
    assert trace["usage_summary"]["total_input_tokens"] == 2
    assert trace["usage_summary"]["total_cost_usd"] == 0
    anonymous = replace(usage, generation_id=None)
    assert (
        len(
            llm_usage_trace(
                None,
                (
                    replace(first, result=replace(first.result, usage=anonymous)),
                    replace(second, result=replace(second.result, usage=anonymous)),
                ),
            )["llm_calls"]
        )
        == 2
    )


def test_completion_error_retains_only_safe_usage():
    data = chat_response("private-content")
    data["choices"] = []

    async def run():
        async with OpenRouterClient(
            Settings(openrouter_api_key="synthetic-key"),
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data)),
        ) as client:
            with pytest.raises(CompletionAPIError) as caught:
                await client.complete_with_usage([{"role": "user", "content": "private-prompt"}])
            assert caught.value.usage.cost_usd == 0.000017
            assert "private-" not in str(vars(caught.value))

    asyncio.run(run())


def test_usage_stays_out_of_dialogue_state_and_sqlite(tmp_path):
    settings = Settings(
        openrouter_api_key="synthetic-key",
        admin_token="synthetic-admin",
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
    )
    handler, calls = workflow_handler()
    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            with open_database(settings.database_path, timeout=1) as db:
                before = list(db.iterdump())
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://testserver",
                headers={"Authorization": "Bearer synthetic-admin"},
            ) as client:
                state = ModelDialogue(settings, knowledge=()).state()
                for _ in range(2):
                    response = await client.post(
                        "/admin/test-chat/reply", json={"text": "вопрос", "state": state}
                    )
                    assert response.status_code == 200
                    body = response.json()
                    assert len(body["trace"]["llm_calls"]) == 3
                    assert body["trace"]["usage_summary"]["cost_complete"]
                    state = body["state"]
                    assert all(set(item) == {"direction", "text"} for item in state["history"])
                    assert all(
                        key not in json.dumps(state)
                        for key in (
                            "usage",
                            "cost_usd",
                            "generation-",
                            "actual-provider",
                            "actual/",
                        )
                    )
            with open_database(settings.database_path, timeout=1) as db:
                assert list(db.iterdump()) == before

    asyncio.run(run())
    assert len(calls) == 6


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("failure", ["parser", "http"])
def test_failed_test_chat_delivers_safe_cost_diagnostics_without_advancing_state(
    legacy, failure, tmp_path
):
    settings = Settings(
        openrouter_api_key="synthetic-key",
        admin_token="synthetic-admin",
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
    )
    base_handler, calls = workflow_handler(legacy=legacy)

    def handler(request):
        body = json.loads(request.content)
        response = base_handler(request)
        if not is_decision(body) and not is_query_planner(body):
            if failure == "http":
                return httpx.Response(503, text="private-body")
            data = response.json()
            data["choices"][0]["message"]["content"] = "private-malformed-reply"
            return httpx.Response(200, json=data)
        return response

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            with open_database(settings.database_path, timeout=1) as db:
                before = list(db.iterdump())
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://testserver",
                headers={"Authorization": "Bearer synthetic-admin"},
            ) as client:
                dialogue = ModelDialogue(settings, knowledge=())
                state = dialogue.state()
                response = await client.post(
                    "/admin/test-chat/reply", json={"text": "private-message", "state": state}
                )
                assert response.status_code == 409
                body = response.json()
                assert set(body) == {"error_code", "usage_trace"}
                trace = body["usage_trace"]
                assert [call["stage"] for call in trace["llm_calls"]] == calls
                summary = trace["usage_summary"]
                if failure == "http":
                    assert summary["total_cost_usd"] is None and not summary["cost_complete"]
                    assert summary["missing_cost_stages"] == [calls[-1]]
                else:
                    assert summary["cost_complete"]
                    assert summary["total_cost_usd"] == pytest.approx(
                        0.000030 if legacy else 0.000047
                    )
                assert summary["known_cost_usd"] == pytest.approx(
                    0.000013 + 0.000017 * (len(calls) - 1 - (failure == "http"))
                )
                assert "private-" not in json.dumps(body)
                assert dialogue.state() == state
            with open_database(settings.database_path, timeout=1) as db:
                assert list(db.iterdump()) == before
            return body

    body = asyncio.run(run())
    assert len(calls) == (2 if legacy else 3)
    with pytest.raises(PanelError) as caught:
        admin_request(
            settings,
            "POST",
            "test-chat/reply",
            {},
            transport=httpx.MockTransport(lambda request: httpx.Response(409, json=body)),
        )
    assert caught.value.usage_trace == body["usage_trace"]
