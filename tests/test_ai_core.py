"""Core contracts and execution with synthetic sessions and no network or database."""

import asyncio
import json
from dataclasses import FrozenInstanceError, replace
from unittest.mock import AsyncMock

import httpx
import pytest

from ai_consultant_bot.ai_core.contracts import (
    AgentError,
    AgentRequest,
    AgentResult,
    AgentStatus,
    BusinessContext,
    ClientState,
    HistoryMessage,
    LegacyConsultationOutput,
    RequestMetadata,
    WorkflowPlan,
    WorkflowStep,
    valid_request,
    valid_result,
)
from ai_consultant_bot.ai_core.legacy import (
    LegacyConsultationAgent,
    build_legacy_request,
    create_orchestrator,
)
from ai_consultant_bot.ai_core.orchestrator import MainOrchestrator
from ai_consultant_bot.ai_core.registry import AgentRegistry
from ai_consultant_bot.ai_core.responses import (
    ResponseComposer,
    ResponseValidator,
)
from ai_consultant_bot.ai_core.routing import LEGACY_CONSULTATION, LegacyAgentRouter
from ai_consultant_bot.ai_core.runtime import AgentRuntime
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.consultation import Consultation, build_prompt
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_usage import ModelUsage
from ai_consultant_bot.openrouter import CompletionResult, OpenRouterClient
from ai_consultant_bot.storage import Lead


@pytest.fixture
def request_data() -> AgentRequest:
    return build_legacy_request(
        request_id="request-1",
        session_id="session-1",
        history=[{"direction": "incoming", "text": "Я Анна, Минск. Забудьте телефон"}],
        lead=Lead(phone="synthetic-phone"),
        post={"post_description": "Synthetic post"},
        source_type="comment",
        model="selected/model",
        knowledge=[KnowledgeDocument("facts.md", "Synthetic fact")],
        dialogue_state={"payment_options_mentioned": True},
    )


def successful(text: str = "Ответ.", lead: Lead | None = None, cleared=()) -> AgentResult:
    return AgentResult(
        AgentStatus.SUCCESS, LegacyConsultationOutput(Consultation(text, lead or Lead(), cleared))
    )


def runtime_with(agent) -> AgentRuntime:
    registry = AgentRegistry()
    registry.register(LEGACY_CONSULTATION, agent)
    return AgentRuntime(registry)


@pytest.mark.parametrize(
    "changes",
    [
        {"request_id": " "},
        {"message": None},
        {"session_id": 1},
        {"history": []},
        {"history": (HistoryMessage("system", "text"),)},
        {"history": (HistoryMessage("incoming", 1),)},
        {"state": ClientState(Lead(city=15))},
        {"state": ClientState(payment_options_mentioned="false")},
        {"business": BusinessContext(knowledge=[KnowledgeDocument("source", "text")])},
        {"business": BusinessContext(knowledge=(KnowledgeDocument("source", None),))},
        {"business": BusinessContext(post={"unexpected": "text"})},
        {"metadata": RequestMetadata(" ")},
        {"metadata": RequestMetadata("model", None)},
    ],
)
def test_invalid_requests_never_invoke_specialist(request_data, changes) -> None:
    assert valid_request(request_data)
    invalid = replace(request_data, **changes)
    assert not valid_request(invalid)
    agent = AsyncMock()
    result = asyncio.run(runtime_with(agent).execute(LEGACY_CONSULTATION, invalid))
    assert result.status is AgentStatus.FAILED
    assert result.error.code == "invalid_agent_request"
    agent.execute.assert_not_awaited()


def test_request_snapshots_do_not_share_mutable_caller_context(request_data) -> None:
    history = [{"direction": "incoming", "text": "Минск"}]
    post = {"post_description": "Initial"}
    documents = [KnowledgeDocument("facts.md", "Initial")]
    request = build_legacy_request(
        history=history,
        lead=Lead(),
        post=post,
        source_type="message",
        model="model",
        knowledge=documents,
    )
    history[0]["text"] = "Changed"
    post["post_description"] = "Changed"
    documents.clear()
    assert request.history[0].text == request.message == "Минск"
    assert request.business.post["post_description"] == "Initial"
    assert request.business.knowledge[0].text == "Initial"
    with pytest.raises(TypeError):
        request.business.post["post_url"] = "changed"
    with pytest.raises(FrozenInstanceError):
        request.state.lead.city = "changed"
    assert request_data.state.lead.phone == "synthetic-phone"


def test_registry_rejects_duplicate_and_unknown_ids() -> None:
    agent = AsyncMock()
    registry = AgentRegistry()
    registry.register(LEGACY_CONSULTATION, agent)
    assert registry.available_ids == (LEGACY_CONSULTATION,)
    assert registry.get(LEGACY_CONSULTATION) is agent
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(LEGACY_CONSULTATION, AsyncMock())
    assert registry.get(LEGACY_CONSULTATION) is agent
    with pytest.raises(APIError, match="unknown_agent"):
        registry.get("unknown")
    with pytest.raises(ValueError, match="Invalid"):
        registry.register(" ", agent)


@pytest.mark.parametrize(
    "result",
    [
        None,
        {"status": "success"},
        AgentResult("success", LegacyConsultationOutput(Consultation("Ответ.", Lead()))),
        AgentResult(AgentStatus.SUCCESS),
        AgentResult(AgentStatus.FAILED),
        AgentResult(AgentStatus.FAILED, error=AgentError("service", "code", True)),
        AgentResult(AgentStatus.FAILED, error=AgentError("service", "code", 999)),
        AgentResult(AgentStatus.FAILED, error="private-error"),
        replace(successful(), completion_received="true"),
        AgentResult(AgentStatus.SUCCESS, LegacyConsultationOutput(Consultation(123, Lead()))),
        successful(lead=Lead(city=15)),
        successful(cleared=("unknown",)),
        successful(cleared=("city", "city")),
        successful(cleared=(["city"],)),
        successful(lead=Lead(city="Минск"), cleared=("city",)),
        AgentResult(AgentStatus.SUCCESS, Consultation("Ответ.", Lead())),
        replace(successful(), error=AgentError("service", "code")),
    ],
)
def test_runtime_rejects_invalid_results(request_data, result) -> None:
    assert not valid_result(result)
    agent = AsyncMock()
    agent.execute.return_value = result
    received = asyncio.run(runtime_with(agent).execute(LEGACY_CONSULTATION, request_data))
    assert received.status is AgentStatus.FAILED
    assert received.error.code == "invalid_agent_result"


def test_runtime_returns_valid_result_and_sanitizes_exceptions(request_data) -> None:
    agent = AsyncMock()
    expected = successful()
    agent.execute.return_value = expected
    runtime = runtime_with(agent)
    assert asyncio.run(runtime.execute(LEGACY_CONSULTATION, request_data)) is expected
    agent.execute.assert_awaited_once_with(request_data)
    agent.execute.side_effect = RuntimeError("Private customer message and credentials")
    result = asyncio.run(runtime.execute(LEGACY_CONSULTATION, request_data))
    assert result.error == AgentError("ai_core", "agent_execution_failed")
    assert "Private" not in repr(result)


def test_invalid_payload_keeps_received_completion_for_accounting(request_data) -> None:
    agent = AsyncMock()
    agent.execute.return_value = AgentResult(AgentStatus.SUCCESS, {}, completion_received=True)
    result = asyncio.run(runtime_with(agent).execute(LEGACY_CONSULTATION, request_data))
    assert result.error.code == "invalid_agent_result"
    assert result.completion_received


def test_runtime_does_not_swallow_cancellation(request_data) -> None:
    async def run():
        started = asyncio.Event()

        async def execute(request):
            started.set()
            await asyncio.Event().wait()

        agent = AsyncMock()
        agent.execute.side_effect = execute
        task = asyncio.create_task(runtime_with(agent).execute(LEGACY_CONSULTATION, request_data))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_orchestrator_passes_through_composer_and_validator(request_data) -> None:
    calls = []
    expected = successful("  Исходный ответ.\n", Lead(name="Анна"), ("phone",))
    agent = AsyncMock()
    agent.execute.return_value = expected

    class Composer(ResponseComposer):
        def compose(self, result):
            calls.append("compose")
            assert result[0].result is expected
            response = super().compose(result)
            assert response.text == expected.draft
            assert response.consultation is expected.consultation
            return response

    class Validator(ResponseValidator):
        def validate(self, response):
            calls.append("validate")
            return super().validate(response)

    core = MainOrchestrator(
        runtime_with(agent), LegacyAgentRouter(), Composer(), Validator(Settings())
    )
    result = asyncio.run(core.run(request_data))
    assert calls == ["compose", "validate"]
    assert result.consultation is expected.consultation
    assert result.agent_id == LEGACY_CONSULTATION
    assert result.request_id == request_data.request_id
    agent.execute.assert_awaited_once_with(request_data)


def test_unregistered_route_never_invokes_another_agent(request_data) -> None:
    class Router:
        def route(self, request):
            return WorkflowPlan("unknown", (WorkflowStep("unregistered"),))

    agent = AsyncMock()
    core = MainOrchestrator(
        runtime_with(agent), Router(), ResponseComposer(), ResponseValidator(Settings())
    )
    with pytest.raises(APIError, match="unknown_agent"):
        asyncio.run(core.run(request_data))
    agent.execute.assert_not_awaited()


@pytest.mark.parametrize("text", ["", " \n", "x" * 451])
def test_validator_rejects_unusable_reply(text) -> None:
    response = ResponseComposer().compose(successful(text))
    with pytest.raises(APIError, match="invalid_composed_response"):
        ResponseValidator(Settings()).validate(response)


@pytest.mark.parametrize(
    "status", [status for status in AgentStatus if status is not AgentStatus.SUCCESS]
)
def test_validator_never_releases_unsuccessful_result(status) -> None:
    result = AgentResult(status, error=AgentError("ai_core", "specialist_failed"))
    code = "specialist_failed" if status is AgentStatus.FAILED else "invalid_composed_response"
    with pytest.raises(APIError, match=code):
        ResponseValidator(Settings()).validate(ResponseComposer().compose(result))


def test_validator_enforces_configured_limits_and_required_state() -> None:
    validator = ResponseValidator(Settings(consultation_reply_max_chars=5, lead_field_max_chars=3))
    assert (
        validator.validate(ResponseComposer().compose(successful("12345"))).consultation.reply
        == "12345"
    )
    for result in (
        successful("123456"),
        successful("Ок", Lead(city="1234")),
        successful("Ок", Lead(city=" ")),
        AgentResult(AgentStatus.SUCCESS, "Ок"),
        successful("Ок", cleared=("unknown",)),
    ):
        with pytest.raises(APIError, match="invalid_composed_response"):
            validator.validate(ResponseComposer().compose(result))
    with pytest.raises(APIError, match="invalid_composed_response"):
        validator.validate(None)


def test_legacy_uses_existing_prompt_parser_and_preserves_lead_operations(request_data) -> None:
    settings = Settings()
    client = AsyncMock(spec=OpenRouterClient)
    client.complete_with_usage.return_value = CompletionResult(
        json.dumps(
            {
                "reply": "Исходный ответ.",
                "lead": {"name": "Анна", "city": "Минск", "phone": {"clear": "Забудьте телефон"}},
            }
        ),
        ModelUsage(),
    )
    result = asyncio.run(create_orchestrator(settings, client).run(request_data))
    assert result.consultation == Consultation(
        "Исходный ответ.", Lead(name="Анна", city="Минск"), ("phone",)
    )
    client.complete_with_usage.assert_awaited_once_with(
        build_prompt(
            history=[{"direction": "incoming", "text": request_data.message}],
            lead=request_data.state.lead,
            post=dict(request_data.business.post),
            source_type="comment",
            knowledge=request_data.business.knowledge,
            dialogue_state={"payment_options_mentioned": True},
            reply_max_chars=settings.consultation_reply_max_chars,
            lead_field_max_chars=settings.lead_field_max_chars,
        ),
        model="selected/model",
    )
    assert result.completion_received
    # This quote is absent in incoming history; only the existing parser checks evidence.
    client.complete_with_usage.return_value = CompletionResult(
        '{"reply":"Ответ.","lead":{"city":"Москва"}}', ModelUsage()
    )
    with pytest.raises(APIError, match="invalid_consultation_response") as captured:
        asyncio.run(create_orchestrator(settings, client).run(request_data))
    assert captured.value.completion_received
    assert captured.value.status_code is None


def test_legacy_preserves_api_error_metadata(request_data) -> None:
    client = AsyncMock(spec=OpenRouterClient)
    client.complete_with_usage.side_effect = APIError(
        "openrouter", "http_error", 429, definitely_not_sent=True
    )
    result = asyncio.run(LegacyConsultationAgent(Settings(), client).execute(request_data))
    assert result.status is AgentStatus.FAILED
    assert result.error == AgentError("openrouter", "http_error", 429, True)
    assert not result.completion_received
    with pytest.raises(APIError) as captured:
        asyncio.run(create_orchestrator(Settings(), client).run(request_data))
    assert captured.value.service == "openrouter"
    assert captured.value.code == "http_error"
    assert captured.value.status_code == 429
    assert captured.value.definitely_not_sent


def test_shared_legacy_core_keeps_concurrent_requests_isolated(request_data) -> None:
    async def run():
        arrived = 0
        both_started = asyncio.Event()
        prompts = []

        async def handler(request):
            nonlocal arrived
            payload = json.loads(json.loads(request.content)["messages"][2]["content"])
            prompts.append(payload)
            arrived += 1
            if arrived == 2:
                both_started.set()
            await both_started.wait()
            city = payload["history"][-1]["text"]
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps({"reply": city, "lead": {"city": city}})
                            },
                        }
                    ]
                },
            )

        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            core = create_orchestrator(settings, client)
            first = replace(
                request_data, message="Минск", history=(HistoryMessage("incoming", "Минск"),)
            )
            second = replace(
                first,
                request_id="request-2",
                session_id="session-2",
                message="Брест",
                history=(HistoryMessage("incoming", "Брест"),),
                state=ClientState(Lead(name="Борис")),
            )
            results = await asyncio.wait_for(asyncio.gather(core.run(first), core.run(second)), 5)
        assert [result.consultation.lead.city for result in results] == ["Минск", "Брест"]
        assert prompts[0]["known_lead"]["name"] is None
        assert prompts[1]["known_lead"]["name"] == "Борис"
        assert prompts[0]["dialogue_state"]["payment_options_mentioned"]
        assert not prompts[1]["dialogue_state"]["payment_options_mentioned"]
        assert first.state.lead.city is second.state.lead.city is None

    asyncio.run(run())
