"""One Lead contract across test specialists; all model responses are synthetic."""

import asyncio
import json
from dataclasses import asdict

import httpx
import pytest

from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_sandbox import ModelDialogue
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import Lead
from tests.decision_fixtures import decision_response_data, is_decision, is_query_planner

KNOWLEDGE = (KnowledgeDocument("delivery.md", "## Доставка\nДоставка в Минск доступна."),)


def completion(data):
    return httpx.Response(
        200,
        json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]},
    )


def decision(route):
    data = decision_response_data(
        intent="sales" if route in ("low_confidence", "decision_error") else route
    )
    if route == "low_confidence":
        data["answers"]["primary_intent"]["confidence"] = 0.79
    if route == "decision_error":
        data["answers"] = {}
    return httpx.Response(200, json=data)


def exercise(turns, *, initial=None):
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=KNOWLEDGE)
    dialogue.lead = initial or Lead()
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            return decision(route)
        if is_query_planner(body):
            return completion({"knowledge_queries": ["доставка Минск"]})
        context = json.loads(body["messages"][-1]["content"])
        if route == "service":
            evidence = json.loads(body["messages"][1]["content"])["evidence"]
            assert evidence
            return completion(
                {"reply": reply, "kind": "answer", "evidence_ids": [evidence[0]["evidence_id"]]}
            )
        assert context["known_lead"] == asdict(dialogue.lead)
        assert context["history"][-1] == {"direction": "incoming", "text": text}
        return completion({"reply": reply, "lead": updates})

    async def run():
        nonlocal route, text, updates, reply
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            for text, route, lead_updates, expected in turns:
                updates = lead_updates
                reply = "Доставка в Минск доступна." if route == "service" else "Ответ на вопрос."
                before_calls = len(calls)
                result = await dialogue.reply_result(text, client)
                workflow = (
                    "sales"
                    if route == "sales"
                    else "knowledge_support"
                    if route == "service"
                    else "legacy_consultation"
                )
                assert result.agent_id == workflow
                assert [step.agent_id for step in result.steps] == (
                    ["knowledge", "support"] if route == "service" else [workflow]
                )
                assert result.text == reply
                assert len(calls) - before_calls == (3 if route == "service" else 2)
                assert dialogue.lead == expected
                assert dialogue.state()["lead"] == asdict(expected)
                assert dialogue.history[-2:] == [
                    {"direction": "incoming", "text": text},
                    {"direction": "outgoing", "text": reply},
                ]

    route = text = reply = ""
    updates = {}
    asyncio.run(run())
    return dialogue


@pytest.mark.parametrize("model_quote", [None, "АЙПЕТРИ", {"set": ["АЙПЕТРИ"]}])
def test_s03_preserves_modular_sofa_through_product_and_support(model_quote):
    modular = Lead(furniture_type="диван модульный", budget="5000 BYN")
    exercise(
        [
            (
                "Хочу купить модульный диван, бюджет 5000 рублей",
                "sales",
                {"furniture_type": "модульный диван", "budget": "5000 рублей"},
                modular,
            ),
            (
                "Какая глубина у модели АЙПЕТРИ?",
                "product",
                {"furniture_type": model_quote},
                modular,
            ),
            ("Есть ли доставка в Минск?", "service", {}, modular),
            (
                "Бюджет теперь 5500 рублей, купить хочу через две недели",
                "sales",
                {"budget": "5500 рублей", "purchase_time": "две недели"},
                Lead(furniture_type="диван модульный", budget="5500 BYN", purchase_time="14 дней"),
            ),
        ]
    )


@pytest.mark.parametrize(
    "legacy_route", ["product", "ambiguous", "low_confidence", "decision_error"]
)
def test_real_changes_and_partial_updates_survive_legacy_fallback(legacy_route):
    initial = Lead(
        name="Анна", furniture_type="диван модульный", dimensions="350 х 120", budget="5000 BYN"
    )
    corrected = Lead(
        name="Анна",
        furniture_type="диван прямой",
        dimensions="380 х 120",
        budget="5500 BYN",
        purchase_time="14 дней",
    )
    reset_size = Lead(**{**asdict(corrected), "dimensions": "0 х 130"})
    exercise(
        [
            (
                "Теперь хочу прямой диван; длина теперь 3800 мм; бюджет 5 500 рублей; две недели",
                legacy_route,
                {
                    "furniture_type": {"set": ["прямой диван"]},
                    "dimensions": {"append": ["длина теперь 3800 мм"]},
                    "budget": "5 500 рублей",
                    "purchase_time": "две недели",
                },
                corrected,
            ),
            ("Есть ли доставка в Минск?", "service", {}, corrected),
            ("Какова цена АЙПЕТРИ?", "product", {}, corrected),
            (
                "Размеры не знаю; бюджет примерно 6000 рублей",
                "sales",
                {"dimensions": None, "budget": "примерно 6000 рублей"},
                corrected,
            ),
            (
                "Замените размеры: глубина 1300 мм",
                legacy_route,
                {"dimensions": {"set": ["глубина 1300 мм"]}},
                reset_size,
            ),
            (
                "Отзываю бюджет; имя не скажу",
                legacy_route,
                {"budget": {"clear": "Отзываю бюджет"}, "name": None},
                Lead(**{**asdict(reset_size), "budget": None}),
            ),
            (
                "Забудьте размеры",
                "sales",
                {"dimensions": {"clear": "Забудьте размеры"}},
                Lead(name="Анна", furniture_type="диван прямой", purchase_time="14 дней"),
            ),
        ],
        initial=initial,
    )


@pytest.mark.parametrize(
    "field,quote",
    [
        ("furniture_type", "АЙПЕТРИ"),
        ("furniture_type", "синий велюр для сна с ящиком"),
        ("dimensions", "глубина модели АЙПЕТРИ"),
        ("budget", "Сколько стоит АЙПЕТРИ?"),
    ],
)
def test_model_mentions_and_non_lead_wishes_stay_in_history(field, quote):
    initial = Lead(furniture_type="диван модульный", dimensions="350 х 120", budget="5000 BYN")
    dialogue = exercise([(quote, "product", {field: quote}, initial)], initial=initial)
    assert dialogue.history[0]["text"] == quote


@pytest.mark.parametrize("route", ["sales", "product", "low_confidence"])
@pytest.mark.parametrize(
    "invalid",
    [
        {"city": "Из outgoing"},
        {"budget": "6000 BYN"},
        {"furniture_type": {"append": ["АЙПЕТРИ"]}},
        {"dimensions": {"set": ["длина 240 см", "глубина 180 см"]}},
        {"city": {"clear": "Удалите город"}},
        {"unexpected": "АЙПЕТРИ"},
        {"budget": ["5000 рублей"]},
    ],
)
def test_invalid_contract_or_evidence_rejects_entire_turn_on_both_routes(route, invalid):
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=KNOWLEDGE)
    dialogue.lead = Lead(city="Минск", budget="5000 BYN")
    dialogue.history = [{"direction": "outgoing", "text": "Из outgoing; 6000 BYN; Удалите город"}]
    before = dialogue.state()
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            return decision(route)
        return completion({"reply": "Непроверенный ответ", "lead": invalid})

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(APIError, match="invalid_consultation_response"):
                await dialogue.reply_result("АЙПЕТРИ; длина 240 см; 5000 рублей", client)

    asyncio.run(run())
    assert len(calls) == 2
    assert dialogue.state() == before
