"""Sales in the administrative workflow: synthetic HTTP, temporary SQLite, no egress."""

import asyncio
import json
from copy import deepcopy
from dataclasses import asdict, replace

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from ai_consultant_bot.ai_core.contracts import RoutingDecision, RoutingReason
from ai_consultant_bot.ai_core.diagnostics import workflow_trace
from ai_consultant_bot.ai_core.legacy import build_legacy_request
from ai_consultant_bot.ai_core.responses import ResponseComposer
from ai_consultant_bot.ai_core.routing import LEGACY_PLAN, SALES_PLAN, TextWorkflowRouter
from ai_consultant_bot.ai_core.sales import DEFAULT_SALES_SYSTEM_PROMPT, SALES_PROMPT_MAX_CHARS
from ai_consultant_bot.ai_core.text_workflow import create_text_orchestrator
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_sandbox import ModelDialogue
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import Lead, open_database
from ai_consultant_bot.web import create_app
from tests.decision_fixtures import decision_response_data, is_decision, is_query_planner


def completion(data, *, generation="synthetic-sales"):
    return httpx.Response(
        200,
        json={
            "id": generation,
            "model": "synthetic/model",
            "provider": "Synthetic",
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "cost": 0.001},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(data, ensure_ascii=False)},
                }
            ],
        },
    )


@pytest.mark.parametrize(
    "intent,gate,workflow,stages",
    [
        ("sales", None, "sales", ["sales"]),
        ("product", None, "legacy_consultation", ["legacy_consultation"]),
        ("mixed", None, "legacy_consultation", ["legacy_consultation"]),
        ("ambiguous", None, "legacy_consultation", ["legacy_consultation"]),
        ("company_information", None, "knowledge_support", ["knowledge", "support"]),
        ("service", None, "knowledge_support", ["knowledge", "support"]),
        ("sales", "low_confidence", "legacy_consultation", ["legacy_consultation"]),
        ("sales", "missing_confidence", "legacy_consultation", ["legacy_consultation"]),
        ("sales", "needs_clarification", "legacy_consultation", ["legacy_consultation"]),
        ("sales", "multiple_intents", "legacy_consultation", ["legacy_consultation"]),
        ("sales", "ambiguous_probability", "legacy_consultation", ["legacy_consultation"]),
        ("sales", "decision_error", "legacy_consultation", ["legacy_consultation"]),
        ("sales", "confidence_boundary", "sales", ["sales"]),
        ("sales", "noul_below_boundary", "sales", ["sales"]),
    ],
)
def test_decision_executes_only_eligible_test_workflow(intent, gate, workflow, stages):
    raw = decision_response_data(intent=intent)
    primary = raw["answers"]["primary_intent"]
    if gate == "low_confidence":
        primary["confidence"] = 0.799
    elif gate == "confidence_boundary":
        primary["confidence"] = 0.8
    elif gate == "missing_confidence":
        del primary["confidence"]
        del primary["probabilities"]
    elif gate in ("needs_clarification", "multiple_intents"):
        raw["answers"][gate]["noul"] = 0.5
    elif gate == "noul_below_boundary":
        raw["answers"]["needs_clarification"]["noul"] = 0.499
        raw["answers"]["multiple_intents"]["noul"] = 0.499
    elif gate == "ambiguous_probability":
        primary["probabilities"]["sales"] = 0.5
        primary["probabilities"]["ambiguous"] = 0.5
    elif gate == "decision_error":
        raw["answers"] = {}
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            return httpx.Response(200, json=raw)
        if is_query_planner(body):
            return completion({"knowledge_queries": ["адрес"]}, generation="synthetic-planner")
        if workflow == "knowledge_support":
            evidence = json.loads(body["messages"][1]["content"])["evidence"]
            return completion(
                {
                    "reply": "Адрес: Примерная 1.",
                    "kind": "answer",
                    "evidence_ids": [evidence[0]["evidence_id"]],
                }
            )
        return completion({"reply": "Расскажите о пожеланиях.", "lead": {}})

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            core = create_text_orchestrator(settings, client)
            assert set(core._runtime._registry.available_ids) == {
                "knowledge",
                "support",
                "sales",
                "legacy_consultation",
            }
            return await core.run(
                build_legacy_request(
                    history=[{"direction": "incoming", "text": "Синтетическое обращение"}],
                    lead=Lead(),
                    post={},
                    source_type="message",
                    model="selected/model",
                    knowledge=[KnowledgeDocument("salon.md", "## Адрес\nАдрес: Примерная 1.")],
                )
            )

    result = asyncio.run(run())
    assert result.agent_id == workflow
    assert [step.agent_id for step in result.steps] == stages
    assert len(calls) == (3 if workflow == "knowledge_support" else 2)
    assert sum(is_decision(body) for body in calls) == 1
    if gate:
        reason = {
            "low_confidence": "confidence_below_threshold",
            "missing_confidence": "confidence_unavailable",
            "needs_clarification": "needs_clarification",
            "multiple_intents": "multiple_intents",
            "ambiguous_probability": "ambiguous_probability_high",
            "decision_error": "decision_error",
        }.get(gate, "sales_eligible")
        assert reason in result.routing.decision.routing_reasons


@pytest.mark.parametrize(
    "changes",
    [
        {"intent": "product"},
        {"needs_clarification": True},
        {"reason_code": "decision_error"},
        {"routing_reasons": (RoutingReason.MULTIPLE_INTENTS,)},
        {"routing_reasons": (RoutingReason.CONFIDENCE_BELOW_THRESHOLD,)},
        {"routing_reasons": (RoutingReason.AMBIGUOUS_PROBABILITY_HIGH,)},
    ],
)
def test_invalid_sales_decision_never_selects_sales(changes):
    decision = RoutingDecision("sales", "sales", (), False, "sales_request")
    assert TextWorkflowRouter().route(decision) == SALES_PLAN
    assert TextWorkflowRouter().route(replace(decision, **changes)) == LEGACY_PLAN


@pytest.mark.parametrize("quote_style", ["message", "clause", "number"])
def test_model_dialogue_applies_dimension_corrections_through_sales_specialist(quote_style):
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=())
    calls = []
    current_updates = {}
    turns = [
        ("350 х 120", {"dimensions": "350 х 120"}, Lead(dimensions="350 х 120")),
        (
            "Перемерил, длина всё-таки 3800 мм.",
            {
                "dimensions": {
                    "append": [
                        {
                            "message": "Перемерил, длина всё-таки 3800 мм.",
                            "clause": "длина всё-таки 3800 мм",
                            "number": "3800",
                        }[quote_style]
                    ]
                }
            },
            Lead(dimensions="380 х 120"),
        ),
        (
            "Глубина теперь 1300 мм. Минск.",
            {"dimensions": {"append": ["Глубина теперь 1300 мм"]}, "city": "Минск"},
            Lead(dimensions="380 х 130", city="Минск"),
        ),
        (
            "Длина теперь 3900 или 4000 мм; бюджет 5000 BYN",
            {"dimensions": {"append": ["3900"]}, "budget": "5000 BYN"},
            Lead(dimensions="380 х 130", city="Минск", budget="5000 BYN"),
        ),
    ]

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            return httpx.Response(200, json=decision_response_data(intent="sales"))
        context = json.loads(body["messages"][-1]["content"])
        assert context["known_lead"] == asdict(dialogue.lead)
        assert context["history"][-1] == {"direction": "incoming", "text": text}
        return completion({"reply": "Пожелания учтены.", "lead": current_updates})

    async def run():
        nonlocal current_updates, text
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            for text, updates, expected in turns:
                current_updates = updates
                result = await dialogue.reply_result(text, client)
                assert result.agent_id == "sales"
                assert [step.agent_id for step in result.steps] == ["sales"]
                assert dialogue.lead == expected
                assert dialogue.state()["lead"] == asdict(expected)
                assert dialogue.history[-2:] == [
                    {"direction": "incoming", "text": text},
                    {"direction": "outgoing", "text": result.text},
                ]

    text = ""
    asyncio.run(run())
    assert len(calls) == 2 * len(turns)
    assert sum(is_decision(body) for body in calls) == len(turns)


def test_model_dialogue_merges_normalized_sales_lead_and_diagnostics_are_read_only():
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=())
    turns = [
        (
            "Анна, угловой диван",
            {"name": "Анна", "furniture_type": "угловой диван"},
            Lead(name="Анна", furniture_type="диван угловой"),
        ),
        (
            "Длина 240 см",
            {"dimensions": "Длина 240 см"},
            Lead(name="Анна", furniture_type="диван угловой", dimensions="240 х 0"),
        ),
        (
            "Глубина 180 см",
            {"dimensions": {"append": ["Глубина 180 см"]}},
            Lead(name="Анна", furniture_type="диван угловой", dimensions="240 х 180"),
        ),
        (
            "Бюджет 5 000 BYN, срок 2 недели",
            {"budget": "5 000 BYN", "purchase_time": "2 недели"},
            Lead(
                name="Анна",
                furniture_type="диван угловой",
                dimensions="240 х 180",
                budget="5000 BYN",
                purchase_time="14 дней",
            ),
        ),
        (
            "Теперь прямой диван, длина 220 см",
            {"furniture_type": "прямой диван", "dimensions": {"append": ["длина 220 см"]}},
            Lead(
                name="Анна",
                furniture_type="диван прямой",
                dimensions="220 х 180",
                budget="5000 BYN",
                purchase_time="14 дней",
            ),
        ),
        (
            "Забудьте имя",
            {"name": {"clear": "Забудьте имя"}},
            Lead(
                furniture_type="диван прямой",
                dimensions="220 х 180",
                budget="5000 BYN",
                purchase_time="14 дней",
            ),
        ),
        (
            "Телефон не дам",
            {},
            Lead(
                furniture_type="диван прямой",
                dimensions="220 х 180",
                budget="5000 BYN",
                purchase_time="14 дней",
            ),
        ),
        (
            "Мой номер +1 202 555 0123",
            {"phone": "+1 202 555 0123"},
            Lead(
                phone="+12025550123",
                furniture_type="диван прямой",
                dimensions="220 х 180",
                budget="5000 BYN",
                purchase_time="14 дней",
            ),
        ),
        (
            "Удалите мой телефон",
            {"phone": {"clear": "Удалите мой телефон"}},
            Lead(
                furniture_type="диван прямой",
                dimensions="220 х 180",
                budget="5000 BYN",
                purchase_time="14 дней",
            ),
        ),
    ]
    calls = []
    current_updates = {}

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            return httpx.Response(200, json=decision_response_data(intent="sales"))
        context = json.loads(body["messages"][-1]["content"])
        assert context["known_lead"] == asdict(dialogue.lead)
        assert context["history"][-1]["direction"] == "incoming"
        return completion({"reply": "Пожелания учтены.", "lead": current_updates})

    async def run():
        nonlocal current_updates
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            for index, (text, updates, expected) in enumerate(turns, 1):
                current_updates = updates
                result = await dialogue.reply_result(text, client)
                assert result.agent_id == "sales"
                assert dialogue.lead == expected
                assert len(dialogue.history) == index * 2
                assert dialogue.history[-2:] == [
                    {"direction": "incoming", "text": text},
                    {"direction": "outgoing", "text": result.text},
                ]
                before = dialogue.state()
                trace = workflow_trace(result, dialogue.knowledge.documents)
                snapshot = deepcopy(trace)
                assert trace["workflow_id"] == trace["decision"]["workflow"] == "sales"
                assert [step["stage"] for step in trace["steps"]] == [
                    "decision",
                    "routing",
                    "sales",
                    "composition",
                    "validation",
                ]
                assert [call["stage"] for call in trace["llm_calls"]] == ["decision", "sales"]
                assert trace["llm_calls"][1]["input_tokens"] == 100
                assert trace["llm_calls"][1]["output_tokens"] == 30
                assert trace["llm_calls"][1]["cost_usd"] == 0.001
                assert trace["usage_summary"]["total_cost_usd"] == pytest.approx(0.001072)
                assert trace["usage_summary"]["total_input_tokens"] == 340
                assert "# РОЛЬ И ЦЕЛЬ" not in json.dumps(trace, ensure_ascii=False)
                if index == 1:
                    app = AppTest.from_function(show_sales_trace, args=(trace,)).run(timeout=15)
                    assert not app.exception
                    assert app.table[0].value["Этап"].tolist() == ["Decision", "Sales"]
                    assert any("Продажная консультация (Sales)" in item.value for item in app.text)
                    assert any(item.value == "Маршрут: sales" for item in app.text)
                assert trace == snapshot and dialogue.state() == before
        assert len(calls) == 2 * len(turns)

    asyncio.run(run())


def show_sales_trace(trace):
    from ai_consultant_bot.model_sandbox_panel import show_agent_work

    show_agent_work(trace)


@pytest.mark.parametrize("failure", ["bad_payload", "invalid_composition"])
def test_failed_sales_never_changes_dialogue_or_returns_unvalidated_reply(
    monkeypatch, tmp_path, failure
):
    settings = Settings(
        openrouter_api_key="synthetic-key",
        admin_token="synthetic-admin",
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
    )
    dialogue = ModelDialogue(settings, knowledge=())
    dialogue.lead = Lead(city="Минск")
    before = dialogue.state()
    calls = []
    if failure == "invalid_composition":
        original = ResponseComposer.compose
        monkeypatch.setattr(
            ResponseComposer,
            "compose",
            lambda self, steps: replace(original(self, steps), text="unvalidated"),
        )

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            return httpx.Response(200, json=decision_response_data(intent="sales"))
        return completion({} if failure == "bad_payload" else {"reply": "Ответ", "lead": {}})

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(APIError):
                await dialogue.reply_result("Хочу купить диван", client)
        assert dialogue.state() == before
        assert len(calls) == 2
        app = create_app(settings, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://testserver",
                headers={"Authorization": "Bearer synthetic-admin"},
            ) as client:
                response = await client.post(
                    "/admin/test-chat/reply",
                    json={"text": "Хочу купить диван", "state": before},
                )
                assert response.status_code == 409
                body = response.json()
                assert "reply" not in body and "state" not in body
                assert [call["stage"] for call in body["usage_trace"]["llm_calls"]] == [
                    "decision",
                    "sales",
                ]
                assert body["usage_trace"]["llm_calls"][1]["cost_usd"] == 0.001
        assert dialogue.state() == before and len(calls) == 4

    asyncio.run(run())


def test_sales_prompt_api_is_atomic_persistent_and_used_on_the_next_request(tmp_path):
    settings = Settings(
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
        admin_token="synthetic-admin",
        openrouter_api_key="synthetic-key",
    )
    systems = []

    def handler(request):
        body = json.loads(request.content)
        if is_decision(body):
            return httpx.Response(200, json=decision_response_data(intent="sales"))
        systems.append(body["messages"][0]["content"])
        assert body["model"] == "saved/model"
        return completion(
            {"reply": "Пожелания учтены.", "lead": {"furniture_type": "угловой диван"}}
        )

    async def run():
        saved = None
        schema = None
        for restart in (False, True):
            app = create_app(settings, transport=httpx.MockTransport(handler))
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app),
                    base_url="http://testserver",
                    headers={"Authorization": "Bearer synthetic-admin"},
                ) as client:
                    selected = (await client.get("/admin/settings")).json()
                    if not restart:
                        assert selected["sales_system_prompt"] == DEFAULT_SALES_SYSTEM_PROMPT
                        with open_database(settings.database_path, timeout=1) as db:
                            schema = db.execute(
                                "SELECT type, name, sql FROM sqlite_master ORDER BY name"
                            ).fetchall()
                        assert (
                            await client.put("/admin/settings", json={"model": "saved/model"})
                        ).status_code == 200
                    else:
                        assert selected == saved
                    dialogue = ModelDialogue(settings, knowledge=())
                    for prompt in (
                        [None, "  Saved Sales policy  "] if not restart else ["Saved Sales policy"]
                    ):
                        if prompt is not None:
                            assert (
                                await client.put(
                                    "/admin/settings", json={"sales_system_prompt": prompt}
                                )
                            ).status_code == 200
                        response = await client.post(
                            "/admin/test-chat/reply",
                            json={"text": "Нужен угловой диван", "state": dialogue.state()},
                        )
                        assert response.status_code == 200
                        body = response.json()
                        assert body["state"]["lead"]["furniture_type"] == "диван угловой"
                        assert len(body["state"]["lead"]) == 7
                        assert body["trace"]["workflow_id"] == "sales"
                    saved = (await client.get("/admin/settings")).json()
                    for invalid in ("", " \n", "x" * (SALES_PROMPT_MAX_CHARS + 1), None, True, {}):
                        response = await client.put(
                            "/admin/settings",
                            json={"model": "other/model", "sales_system_prompt": invalid},
                        )
                        assert response.status_code == 400
                        assert (await client.get("/admin/settings")).json() == saved
                with open_database(settings.database_path, timeout=1) as db:
                    assert (
                        db.execute(
                            "SELECT type, name, sql FROM sqlite_master ORDER BY name"
                        ).fetchall()
                        == schema
                    )
                    for table in (
                        "chats",
                        "messages",
                        "leads",
                        "jobs",
                        "api_calls",
                        "outgoing_attempts",
                    ):
                        assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert saved["sales_system_prompt"] == "Saved Sales policy"

    asyncio.run(run())
    assert systems[0] == DEFAULT_SALES_SYSTEM_PROMPT.strip().replace(
        "__REPLY_MAX_CHARS__", "450"
    ).replace("__LEAD_FIELD_MAX_CHARS__", "300")
    assert systems[1:] == ["Saved Sales policy", "Saved Sales policy"]
