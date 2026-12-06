"""Sandbox-only ambiguity instructions, context and validation on MockTransport."""

import asyncio
import json
from dataclasses import asdict, replace

import httpx
import pytest

from ai_consultant_bot.ai_core.legacy import (
    LegacyConsultationAgent,
    build_legacy_request,
    create_orchestrator,
)
from ai_consultant_bot.ai_core.responses import OrchestrationError, ResponseComposer
from ai_consultant_bot.ai_core.text_workflow import (
    AMBIGUOUS_LEGACY_INSTRUCTION,
    create_text_orchestrator,
)
from ai_consultant_bot.config import Settings
from ai_consultant_bot.consultation import (
    SYSTEM_PROMPT,
    TEST_LEGACY_PAYMENT_INSTRUCTION,
    TEST_LEGACY_SYSTEM_PROMPT,
    build_prompt,
)
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_sandbox import ModelDialogue
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import Lead
from tests.decision_fixtures import decision_response_data, is_decision

KNOWLEDGE = (
    KnowledgeDocument(
        "synthetic.md",
        "Стартовый бюджет категории диванов: 2500 BYN. Модель БРУНО, точная цена неизвестна. "
        "Дату и стоимость доставки согласует логистика.",
    ),
)


def completion(data):
    return httpx.Response(
        200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]}
    )


@pytest.mark.parametrize(
    "intent,clarify",
    [("ambiguous", 0.0), ("service", 0.57)],
)
@pytest.mark.parametrize(
    "previous,current,reply",
    [
        ([], "А сколько это стоит?", "Уточните, пожалуйста, стоимость чего вас интересует?"),
        ([], "Какие у этого условия?", "Уточните, пожалуйста, о чём вы спрашиваете?"),
        (
            [
                {"direction": "incoming", "text": "Сколько стоит диван БРУНО?"},
                {"direction": "outgoing", "text": "Стоимость зависит от комплектации БРУНО."},
            ],
            "А сколько это стоит?",
            "Точной цены БРУНО нет. Стоимость нужной комплектации можно уточнить у менеджера.",
        ),
        (
            [
                {"direction": "incoming", "text": "Сколько стоит доставка в Минск?"},
                {"direction": "outgoing", "text": "Стоимость доставки уточнит логистика."},
            ],
            "А сколько это стоит?",
            "Стоимость доставки в Минск нужно уточнить у логистики.",
        ),
        (
            [{"direction": "incoming", "text": "Сколько стоит диван БРУНО?"}],
            "А сколько стоит доставка этого дивана?",
            "Стоимость доставки дивана нужно уточнить у логистики.",
        ),
        (
            [{"direction": "incoming", "text": "Сколько стоит доставка в Минск?"}],
            "Теперь хочу узнать цену дивана БРУНО.",
            "Точную стоимость комплектации БРУНО нужно уточнить у менеджера.",
        ),
    ],
)
def test_synthetic_ambiguous_continuations_keep_context_and_lead(
    previous, current, reply, intent, clarify
):
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=KNOWLEDGE)
    dialogue.history = previous.copy()
    # Known furniture must not override a delivery question or resolve an unrelated pronoun.
    dialogue.lead = Lead(furniture_type="диван БРУНО", city="Минск", budget="3500")
    dialogue.payment_options_mentioned = True
    before_lead = dialogue.lead
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            raw = decision_response_data(intent=intent)
            raw["answers"]["primary_intent"]["confidence"] = 0.62
            raw["answers"]["needs_clarification"]["noul"] = clarify
            return httpx.Response(200, json=raw)
        messages = body["messages"]
        instruction = messages[0]["content"]
        assert instruction.endswith(AMBIGUOUS_LEGACY_INSTRUCTION)
        for rule in (
            "Проверь, назван ли он в текущем сообщении",
            "явно указанный новый предмет имеет приоритет",
            "если она однозначно определяет предмет, продолжай о нём",
            "используй только при однозначной связи с текущим запросом",
            "База знаний (knowledge) сама по себе не определяет предмет вопроса",
            "сначала задай нейтральный уточняющий вопрос",
            "До выяснения предмета не сообщай цены и тарифы",
            "не начинай\nпродажную квалификацию",
            "Не придумывай цену, тариф или условия",
            "Нехватка данных для точного расчёта не означает",
            "Не добавляй альтернативные предположения",
            "При разговоре о доставке не добавляй стоимость дивана",
            "не переключай тему на доставку",
            "Не повторяй уже известные характеристики",
            "Для точного расчёта доставки направь к логистике",
            "без самостоятельного расчёта или подмены её\nстартовым бюджетом категории",
        ):
            assert rule in instruction
        payload = json.loads(messages[2]["content"])
        assert payload["history"] == [*previous, {"direction": "incoming", "text": current}]
        assert payload["known_lead"] == asdict(before_lead)
        assert payload["dialogue_state"] == {"payment_options_mentioned": True}
        assert json.loads(messages[1]["content"])["knowledge"] == [asdict(KNOWLEDGE[0])]
        return completion({"reply": reply, "lead": {}})

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            return await dialogue.reply_result(current, client)

    result = asyncio.run(run())
    assert len(calls) == 2
    assert result.routing.decision.intent == intent
    assert result.routing.decision.needs_clarification is (clarify >= 0.5)
    assert result.agent_id == "legacy_consultation"
    assert result.completion_received and result.steps[0].result.completion_received
    assert result.consultation.reply == result.text == reply
    assert dialogue.lead == before_lead
    assert dialogue.payment_options_mentioned
    assert dialogue.history == [
        *previous,
        {"direction": "incoming", "text": current},
        {"direction": "outgoing", "text": reply},
    ]
    assert "2500" not in result.text and "BYN" not in result.text
    assert "бюджет" not in result.text and "телефон" not in result.text
    if not previous:
        assert "Уточните" in result.text and "диван" not in result.text


@pytest.mark.parametrize(
    "mode", ["production", "plain_agent", "product", "service", "service_clarify", "ambiguous"]
)
def test_only_test_workflow_ambiguous_or_clarify_gets_context_extension(mode):
    settings = Settings(openrouter_api_key="synthetic-key")
    request = build_legacy_request(
        history=[{"direction": "incoming", "text": "А сколько это стоит?"}],
        lead=Lead(),
        post={},
        source_type="message",
        model="synthetic/model",
        knowledge=KNOWLEDGE,
    )
    expected_prompt = build_prompt(
        history=[{"direction": "incoming", "text": request.message}],
        lead=request.state.lead,
        post={},
        source_type="message",
        knowledge=KNOWLEDGE,
        system_prompt=(
            SYSTEM_PROMPT if mode in ("production", "plain_agent") else TEST_LEGACY_SYSTEM_PROMPT
        ),
    )
    calls = []

    def handler(http_request):
        body = json.loads(http_request.content)
        calls.append(body)
        if is_decision(body):
            raw = decision_response_data(intent="service" if mode == "service_clarify" else mode)
            if mode == "service_clarify":
                raw["answers"]["needs_clarification"]["noul"] = 0.85
            if mode == "service":
                raw["answers"]["primary_intent"]["confidence"] = 0.79
            return httpx.Response(200, json=raw)
        assert body["messages"][1:] == expected_prompt[1:]
        expected_system = expected_prompt[0]["content"]
        if mode not in ("production", "plain_agent"):
            expected_system += "\n\n" + TEST_LEGACY_PAYMENT_INSTRUCTION
        if mode in ("ambiguous", "service_clarify"):
            expected_system += "\n\n" + AMBIGUOUS_LEGACY_INSTRUCTION
        assert body["messages"][0]["content"] == expected_system
        return completion({"reply": "Уточните предмет вопроса.", "lead": {}})

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            if mode == "plain_agent":
                await LegacyConsultationAgent(settings, client).execute(request)
                return
            factory = create_orchestrator if mode == "production" else create_text_orchestrator
            result = await factory(settings, client).run(request)
            assert result.agent_id == "legacy_consultation" and result.completion_received
            assert (result.routing is None) is (mode == "production")

    asyncio.run(run())
    assert len(calls) == (1 if mode in ("production", "plain_agent") else 2)


def test_delivery_followup_through_model_dialogue_and_text_factory():
    """D09.2: both turns go through real decision/routing/composition with mocked wire data."""
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=KNOWLEDGE)
    first = "Сколько стоит доставка дивана в Минск?"
    followup = "А сколько это стоит?"
    replies = [
        "Стоимость доставки в Минск нужно уточнить у логистики.",
        "Точную стоимость доставки в Минск согласует логистика.",
    ]
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            raw = decision_response_data(intent="service")
            raw["answers"]["primary_intent"]["confidence"] = 0.62
            raw["answers"]["needs_clarification"]["noul"] = 0.57
            if body["state"]["message"] == followup:
                assert body["state"]["history"] == [
                    {"direction": "incoming", "text": first},
                    {"direction": "outgoing", "text": replies[0]},
                ]
            return httpx.Response(200, json=raw)
        messages = body["messages"]
        assert messages[0]["content"].endswith(AMBIGUOUS_LEGACY_INSTRUCTION)
        history = json.loads(messages[2]["content"])["history"]
        index = 0 if len(history) == 1 else 1
        assert history[-1]["text"] == (first if index == 0 else followup)
        assert "не добавляй стоимость дивана" in messages[0]["content"]
        return completion({"reply": replies[index], "lead": {}})

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            initial = await dialogue.reply_result(first, client)
            result = await dialogue.reply_result(followup, client)
        assert initial.text == replies[0] and result.text == replies[1]
        assert result.agent_id == "legacy_consultation"
        assert result.routing.decision.needs_clarification
        assert result.routing.confidence == 0.62
        assert "2500" not in result.text and "диван" not in result.text
        assert "Уточните" not in result.text
        assert len(dialogue.history) == 4

    asyncio.run(run())
    assert len(calls) == 4


@pytest.mark.parametrize("failure", ["lead", "format", "validator", "provider"])
def test_ambiguous_keeps_parser_validator_and_completion_boundaries(failure, monkeypatch):
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=KNOWLEDGE)
    before = dialogue.state()
    if failure == "validator":
        original_compose = ResponseComposer.compose

        def invalid_composition(self, steps):
            return replace(original_compose(self, steps), text="private-invalid-text")

        monkeypatch.setattr(ResponseComposer, "compose", invalid_composition)

    def handler(request):
        body = json.loads(request.content)
        if is_decision(body):
            return httpx.Response(200, json=decision_response_data(intent="ambiguous"))
        assert body["messages"][0]["content"].endswith(AMBIGUOUS_LEGACY_INSTRUCTION)
        if failure == "provider":
            return httpx.Response(503)
        if failure == "format":
            return completion("private-invalid-json")
        return completion(
            {
                "reply": "Уточните предмет вопроса.",
                "lead": {"city": "private-invented-city"} if failure == "lead" else {},
            }
        )

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(OrchestrationError) as caught:
                await dialogue.reply_result("А сколько это стоит?", client)
        assert caught.value.completion_received  # The Decision answer was already received.
        assert caught.value.code == (
            "invalid_composed_response"
            if failure == "validator"
            else "http_error"
            if failure == "provider"
            else "invalid_consultation_response"
        )
        assert dialogue.state() == before

    asyncio.run(run())
