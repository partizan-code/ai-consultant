"""Standalone Sales through the AI Core, using synthetic data and MockTransport only."""

import asyncio
import json
from dataclasses import asdict, replace

import httpx
import pytest

from ai_consultant_bot.ai_core.contracts import (
    AgentResult,
    AgentStatus,
    ConsultationOutput,
    LegacyConsultationOutput,
    RoutingDecision,
    StepResult,
    WorkflowPlan,
    WorkflowStep,
)
from ai_consultant_bot.ai_core.diagnostics import llm_usage_trace, workflow_trace
from ai_consultant_bot.ai_core.legacy import (
    LegacyConsultationAgent,
    build_legacy_request,
    create_orchestrator,
)
from ai_consultant_bot.ai_core.orchestrator import MainOrchestrator
from ai_consultant_bot.ai_core.registry import AgentRegistry
from ai_consultant_bot.ai_core.responses import (
    OrchestrationError,
    ResponseComposer,
    ResponseValidator,
)
from ai_consultant_bot.ai_core.routing import LEGACY_CONSULTATION, WORKFLOWS
from ai_consultant_bot.ai_core.runtime import AgentRuntime
from ai_consultant_bot.ai_core.sales import (
    DEFAULT_SALES_SYSTEM_PROMPT,
    SALES_PROMPT_MAX_CHARS,
    SalesSpecialist,
    validate_sales_prompt,
)
from ai_consultant_bot.config import Settings
from ai_consultant_bot.consultation import (
    SYSTEM_PROMPT,
    Consultation,
    build_prompt,
)
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_usage import ModelUsage
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import Lead

USAGE = ModelUsage("synthetic/model", "synthetic-provider", 100, 30, 0.001, "synthetic-gen")


class SalesRouter:
    """Explicit test-only plan, independent of Decision and production routing."""

    def route(self, request):
        return WorkflowPlan("sales", (WorkflowStep("sales"),))


def sales_core(settings, client):
    registry = AgentRegistry()
    registry.register("sales", SalesSpecialist(settings, client))
    return MainOrchestrator(
        AgentRuntime(registry), SalesRouter(), ResponseComposer(), ResponseValidator(settings)
    )


def request_data(text="Нужен угловой диван для сна", *, lead=None, history=None):
    return build_legacy_request(
        request_id="sales-request",
        session_id="synthetic-session",
        history=history or [{"direction": "incoming", "text": text}],
        lead=lead or Lead(),
        post={"post_description": "Synthetic post"},
        source_type="comment",
        model="selected/model",
        knowledge=[KnowledgeDocument("synthetic.md", "Synthetic business fact")],
        dialogue_state={"payment_options_mentioned": True},
    )


def completion(raw, *, finish_reason="stop"):
    return httpx.Response(
        200,
        json={
            "id": USAGE.generation_id,
            "model": USAGE.model,
            "provider": USAGE.provider,
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, "cost": 0.001},
            "choices": [{"finish_reason": finish_reason, "message": {"content": raw}}],
        },
    )


def response(lead=None, reply="Для какого помещения выбираете диван?"):
    return json.dumps({"reply": reply, "lead": lead or {}}, ensure_ascii=False)


@pytest.mark.parametrize(
    "agent_type,profile", [(SalesSpecialist, "sales"), (LegacyConsultationAgent, "legacy")]
)
def test_single_completion_preserves_context_and_selects_prompt_and_profile(agent_type, profile):
    request = request_data(lead=Lead(name="Анна"))
    settings = Settings(openrouter_api_key="synthetic-key", consultation_reply_max_chars=400)
    calls = []

    def handler(http_request):
        assert http_request.method == "POST"
        assert http_request.url.path == "/api/v1/chat/completions"
        calls.append(json.loads(http_request.content))
        return completion(response({"furniture_type": "угловой диван"}))

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            return await agent_type(settings, client).execute(request)

    result = asyncio.run(run())
    assert len(calls) == 1
    prompt = DEFAULT_SALES_SYSTEM_PROMPT.strip() if profile == "sales" else SYSTEM_PROMPT
    assert calls[0]["messages"] == build_prompt(
        history=[asdict(item) for item in request.history],
        lead=request.state.lead,
        post=dict(request.business.post),
        source_type=request.metadata.source_type,
        knowledge=request.business.knowledge,
        dialogue_state={"payment_options_mentioned": True},
        reply_max_chars=400,
        system_prompt=prompt,
    )
    assert calls[0]["model"] == "selected/model"
    assert calls[0]["usage"] == {"include": True}
    assert "__REPLY_MAX_CHARS__" not in calls[0]["messages"][0]["content"]
    assert result.status is AgentStatus.SUCCESS
    assert result.consultation.lead.furniture_type == (
        "диван угловой" if profile == "sales" else "угловой диван"
    )
    assert result.usage == USAGE
    assert result.completion_received
    assert LegacyConsultationOutput is ConsultationOutput
    assert isinstance(result.output, ConsultationOutput)


def test_sales_prompt_override_never_inherits_legacy_extensions():
    request = replace(
        request_data(),
        routing_decision=RoutingDecision(
            "ambiguous", "legacy_consultation", (), True, "clarification_required"
        ),
    )
    systems = []

    def handler(http_request):
        systems.append(json.loads(http_request.content)["messages"][0]["content"])
        return completion(response())

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await LegacyConsultationAgent(
                settings,
                client,
                system_prompt_extension="legacy-payment-marker",
                ambiguous_system_instruction="legacy-ambiguous-marker",
            ).execute(request)
            await SalesSpecialist(settings, client).execute(request)
            await SalesSpecialist(
                settings, client, system_prompt="  Custom sales policy  "
            ).execute(request)

    asyncio.run(run())
    assert systems[0].endswith("legacy-payment-marker\n\nlegacy-ambiguous-marker")
    assert systems[1] == DEFAULT_SALES_SYSTEM_PROMPT.strip().replace(
        "__REPLY_MAX_CHARS__", "450"
    ).replace("__LEAD_FIELD_MAX_CHARS__", "300")
    assert systems[2] == "Custom sales policy"
    assert not systems[1].startswith(SYSTEM_PROMPT[:100])


@pytest.mark.parametrize("prompt", [None, 123, "", " \n", "x" * (SALES_PROMPT_MAX_CHARS + 1)])
def test_invalid_sales_prompt_is_rejected_before_io(prompt):
    with pytest.raises(ValueError, match="Invalid sales system prompt"):
        SalesSpecialist(Settings(), None, system_prompt=prompt)


def test_sales_prompt_validation_and_key_safety_constraints():
    assert validate_sales_prompt("  policy \n") == "policy"
    assert validate_sales_prompt("x" * SALES_PROMPT_MAX_CHARS) == "x" * SALES_PROMPT_MAX_CHARS
    prompt = validate_sales_prompt(DEFAULT_SALES_SYSTEM_PROMPT)
    # Protect a few material boundaries, without snapshotting the policy's wording.
    assert "Отказ сообщить телефон не означает отзыв ранее сохранённого номера" in prompt
    assert "Не используй append для furniture_type" in prompt
    assert "дословные цитаты из incoming без нормализации" in prompt
    assert "Ты не Product Specialist" in prompt
    assert "пока отказ присутствует в доступной history" in prompt


@pytest.mark.parametrize(
    "text,known,updates,expected,cleared",
    [
        (
            "Анна, угловой диван, 2400 х 1600 мм, 5 000 BYN, 2 недели",
            Lead(),
            {
                "name": "Анна",
                "furniture_type": "угловой диван",
                "dimensions": "2400 х 1600 мм",
                "budget": "5 000 BYN",
                "purchase_time": "2 недели",
            },
            Lead(
                name="Анна",
                furniture_type="диван угловой",
                dimensions="240 х 160",
                budget="5000 BYN",
                purchase_time="14 дней",
            ),
            (),
        ),
        (
            "Теперь прямой диван",
            Lead(furniture_type="диван угловой"),
            {"furniture_type": "прямой диван"},
            Lead(furniture_type="диван прямой"),
            (),
        ),
        (
            "Глубина 180 см",
            Lead(dimensions="240 х 160"),
            {"dimensions": {"append": ["Глубина 180 см"]}},
            Lead(dimensions="240 х 180"),
            (),
        ),
        (
            "Длина 220 см",
            Lead(dimensions="240 х 160"),
            {"dimensions": {"set": ["Длина 220 см"]}},
            Lead(dimensions="220 х 0"),
            (),
        ),
        (
            "Забудьте телефон",
            Lead(phone="+12025550123"),
            {"phone": {"clear": "Забудьте телефон"}},
            Lead(),
            ("phone",),
        ),
        ("Телефон не дам", Lead(phone="+12025550123"), {}, Lead(), ()),
        (
            "Номер +1 202 555 0123",
            Lead(),
            {"phone": "+1 202 555 0123"},
            Lead(phone="+12025550123"),
            (),
        ),
    ],
)
def test_partial_lead_updates_pass_orchestrator_composer_validator(
    text, known, updates, expected, cleared
):
    request = request_data(text, lead=known)
    calls = []

    def handler(http_request):
        calls.append(http_request)
        return completion(response(updates))

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            return await sales_core(settings, client).run(request)

    result = asyncio.run(run())
    assert len(calls) == 1
    assert result.agent_id == "sales"
    assert result.consultation == Consultation(
        "Для какого помещения выбираете диван?", expected, cleared
    )
    assert result.output.consultation is result.consultation
    assert result.session_id == request.session_id
    assert result.steps[0].result.usage == USAGE
    assert request.state.lead == known
    trace = workflow_trace(result, request.business.knowledge)
    assert trace["context_sources"] == ["synthetic.md"]
    assert trace["sources"] == []
    assert trace["llm_calls"] == [{"stage": "sales", **asdict(USAGE), "usage_status": "available"}]


@pytest.mark.parametrize(
    "raw",
    [
        "PRIVATE unvalidated reply",
        response({"city": "absent-from-incoming"}),
        response({"new_field": "PRIVATE"}),
        response({"furniture_type": {"append": ["угловой"]}}),
        response(reply="x" * 451),
    ],
)
def test_parse_error_never_releases_unvalidated_reply_and_preserves_usage(raw):
    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(
            settings, transport=httpx.MockTransport(lambda _: completion(raw))
        ) as client:
            agent_result = await SalesSpecialist(settings, client).execute(request_data())
            assert agent_result.status is AgentStatus.FAILED
            assert agent_result.output is agent_result.draft is None
            assert agent_result.completion_received
            assert agent_result.usage == USAGE
            with pytest.raises(OrchestrationError) as captured:
                await sales_core(settings, client).run(request_data())
        error = captured.value
        assert error.code == "invalid_consultation_response"
        assert error.completion_received
        assert error.usage_trace["llm_calls"][0]["generation_id"] == USAGE.generation_id
        assert "PRIVATE" not in str(error)

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["http", "timeout", "completion"])
def test_failed_completion_retains_safe_error_and_usage(failure):
    def handler(http_request):
        if failure == "http":
            return httpx.Response(429, text="PRIVATE provider error")
        if failure == "timeout":
            raise httpx.ReadTimeout("PRIVATE timeout", request=http_request)
        return completion("PRIVATE truncated response", finish_reason="length")

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            return await SalesSpecialist(settings, client).execute(request_data())

    result = asyncio.run(run())
    assert result.status is AgentStatus.FAILED
    assert result.output is None
    assert (
        result.error.code
        == {
            "http": "http_error",
            "timeout": "timeout",
            "completion": "invalid_completion_response",
        }[failure]
    )
    assert result.error.status_code == (429 if failure == "http" else None)
    assert result.usage == (USAGE if failure == "completion" else ModelUsage())
    assert not result.completion_received  # Same accounting semantics as Legacy.
    trace = llm_usage_trace(None, (StepResult("sales", result),))
    assert len(trace["llm_calls"]) == 1
    assert "PRIVATE" not in repr(result)


def test_phone_refusal_history_and_later_voluntary_contact_are_preserved():
    history = [
        {"direction": "incoming", "text": "Телефон не дам"},
        {"direction": "outgoing", "text": "Будем рады видеть вас в салоне."},
        {"direction": "incoming", "text": "Передумала, мой номер +1 202 555 0123"},
    ]
    request = request_data(history=history)

    def handler(http_request):
        payload = json.loads(json.loads(http_request.content)["messages"][2]["content"])
        assert payload["history"] == history
        return completion(response({"phone": "+1 202 555 0123"}, "Спасибо за контакт."))

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            return await sales_core(settings, client).run(request)

    assert asyncio.run(run()).consultation.lead.phone == "+12025550123"


@pytest.mark.parametrize(
    "number,reply",
    [
        ("12345", "полный номер с кодом страны"),
        ("+1 202 555 0123 ext 5", "основной номер без добавочного"),
    ],
)
def test_invalid_phone_keeps_other_updates_without_confirming_contact(number, reply):
    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(
            settings,
            transport=httpx.MockTransport(
                lambda _: completion(
                    response({"phone": number, "city": "Минск"}, "Номер сохранён.")
                )
            ),
        ) as client:
            return await sales_core(settings, client).run(request_data(f"Минск, {number}"))

    result = asyncio.run(run())
    assert result.consultation.lead == Lead(city="Минск")
    assert reply in result.text
    assert "сохранён" not in result.text


@pytest.mark.parametrize(
    "change",
    [
        {"status": AgentStatus.NEEDS_CLARIFICATION},
        {"output": Consultation("Ответ.", Lead())},
        {"text": "Подменённый ответ"},
        {"text": "x" * 451},
        {"consultation": Consultation("Ответ.", Lead(city="Иной город"))},
    ],
)
def test_validator_rejects_mismatched_sales_response(change):
    result = AgentResult(AgentStatus.SUCCESS, ConsultationOutput(Consultation("Ответ.", Lead())))
    composed = ResponseComposer().compose((StepResult("sales", result),))
    with pytest.raises(OrchestrationError, match="invalid_composed_response"):
        ResponseValidator(Settings()).validate(replace(composed, **change))


@pytest.mark.parametrize(
    "consultation,agents",
    [
        (Consultation("Ответ.", Lead(city=123)), ("sales",)),
        (Consultation("Ответ.", Lead(city="x" * 301)), ("sales",)),
        (Consultation("Ответ.", Lead(), ("unknown",)), ("sales",)),
        (Consultation("Ответ.", Lead(), ("city", "city")), ("sales",)),
        (Consultation("Ответ.", Lead(city="Минск"), ("city",)), ("sales",)),
        (Consultation("Ответ.", Lead()), ("unknown",)),
        (Consultation("Ответ.", Lead()), ("sales", "legacy_consultation")),
        (Consultation("Ответ.", Lead()), ("knowledge", "sales")),
        (Consultation("Ответ.", Lead()), ("sales", "knowledge")),
    ],
)
def test_validator_keeps_lead_clear_and_step_order_guards(consultation, agents):
    result = AgentResult(AgentStatus.SUCCESS, ConsultationOutput(consultation))
    composed = ResponseComposer().compose(tuple(StepResult(agent, result) for agent in agents))
    with pytest.raises(OrchestrationError, match="invalid_composed_response"):
        ResponseValidator(Settings()).validate(composed)


def test_sales_cancellation_propagates_through_mock_transport_and_core():
    async def run():
        started = asyncio.Event()
        calls = 0

        async def handler(http_request):
            nonlocal calls
            calls += 1
            started.set()
            await asyncio.Event().wait()

        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            task = asyncio.create_task(sales_core(settings, client).run(request_data()))
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert calls == 1

    asyncio.run(run())


def test_production_factory_still_excludes_sales_while_test_allowlist_includes_it():
    calls = []

    def handler(http_request):
        calls.append(json.loads(http_request.content))
        return completion(response({"furniture_type": "угловой диван"}))

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            core = create_orchestrator(settings, client)
            assert core._runtime._registry.available_ids == (LEGACY_CONSULTATION,)
            return await core.run(request_data())

    result = asyncio.run(run())
    assert result.agent_id == LEGACY_CONSULTATION
    assert result.consultation.lead.furniture_type == "угловой диван"
    assert len(calls) == 1
    assert (
        calls[0]["messages"][0]["content"]
        == build_prompt(history=[], lead=Lead(), post={}, source_type="message", knowledge=[])[0][
            "content"
        ]
    )
    assert set(WORKFLOWS) == {LEGACY_CONSULTATION, "knowledge_support", "sales"}
