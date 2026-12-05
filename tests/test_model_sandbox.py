"""Model sandbox isolation and conversation state, with synthetic keys and mocked HTTP."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from loguru import logger

from ai_consultant_bot import model_sandbox
from ai_consultant_bot.ai_core.responses import ResponseComposer
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.model_sandbox import ModelDialogue, load_model_settings
from ai_consultant_bot.model_usage import ModelUsage
from ai_consultant_bot.openrouter import CompletionResult, OpenRouterClient
from tests.decision_fixtures import decision_completion, decision_response_data, is_decision


def test_model_settings_ignore_backend_secrets_and_process_overrides(tmp_path, monkeypatch) -> None:
    path = tmp_path / "model.env"
    path.write_text(
        "OPENROUTER_API_KEY=synthetic-model-key\nAPP_ENV=production\n"
        "REGISTER_WEBHOOK=true\nUMNICO_LOGIN=private-login\nUMNICO_PASSWORD=private-password\n"
        "ADMIN_TOKEN=private-admin\nDATABASE_PATH=private.sqlite3\nMODEL_TEST_MODEL=test/model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", "unexpected-process-key")
    monkeypatch.setenv("AI_CONSULTANT_ENV_FILE", str(tmp_path / "missing.env"))
    settings = load_model_settings(path)
    assert settings.environment == "local"
    assert not settings.register_webhook
    assert not any((settings.umnico_login, settings.umnico_password, settings.admin_token))
    assert settings.openrouter_api_key == "synthetic-model-key"
    assert settings.default_model == "test/model"
    assert settings.knowledge_base_path == tmp_path / "knowledge_base"
    assert load_model_settings(path, model="override/model").default_model == "override/model"


def test_missing_explicit_model_file_or_key_fails_closed(tmp_path) -> None:
    with pytest.raises(OSError):
        load_model_settings(tmp_path / "absent.env")
    path = tmp_path / "model.env"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_settings(path)


def test_phone_normalization_rejection_and_retraction_in_test_workflow():
    settings = Settings(openrouter_api_key="synthetic-key")
    dialogue = ModelDialogue(settings, knowledge=())
    replies = iter(
        [
            {"phone": "29 491 19 11", "name": "Анна"},
            {"phone": "+375 (29) 491-19-11"},
            {"phone": "123", "city": "Минск"},
            {"phone": "+375294911911 доб. 123"},
            {"phone": {"clear": "Удалите мой телефон"}},
        ]
    )
    records = []
    sink = logger.add(lambda message: records.append(message.record))

    def handler(request):
        body = json.loads(request.content)
        if is_decision(body):
            return decision_completion(workflow="legacy_consultation")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {"reply": "Телефон сохранён!", "lead": next(replies)}
                            )
                        },
                    }
                ]
            },
        )

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply("Анна, телефон 29 491 19 11", client)
            assert dialogue.lead.phone == "+375294911911"
            await dialogue.reply("Повторяю +375 (29) 491-19-11", client)
            assert dialogue.lead.phone == "+375294911911"
            reply = await dialogue.reply("Минск, другой телефон 123", client)
            assert reply == "Укажите полный номер с кодом страны, пожалуйста."
            assert dialogue.lead == model_sandbox.Lead(
                name="Анна", city="Минск", phone="+375294911911"
            )
            reply = await dialogue.reply("+375294911911 доб. 123", client)
            assert reply == "Укажите основной номер без добавочного, пожалуйста."
            assert dialogue.lead.phone == "+375294911911"
            assert dialogue.state()["lead"]["phone"] == "+375294911911"
            await dialogue.reply("Удалите мой телефон", client)
            assert dialogue.lead == model_sandbox.Lead(name="Анна", city="Минск")

    try:
        asyncio.run(run())
    finally:
        logger.remove(sink)
    assert "+375294911911" not in str(records)
    assert "29 491 19 11" not in str(records)
    assert dialogue.history[0]["text"] == "Анна, телефон 29 491 19 11"


def test_dialogue_updates_and_clears_lead_without_database_or_umnico(tmp_path: Path) -> None:
    path = tmp_path / "model.env"
    path.write_text("OPENROUTER_API_KEY=synthetic-key\n", encoding="utf-8")
    settings = load_model_settings(path)
    dialogue = ModelDialogue(settings)
    payloads = []
    responses = iter(
        [
            {"reply": "Есть рассрочка. Какой диван нужен?", "lead": {"city": "Минск"}},
            {"reply": "Хорошо.", "lead": {"city": {"clear": "Забудьте город"}}},
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "openrouter.ai"
        assert request.headers["Authorization"] == "Bearer synthetic-key"
        if is_decision(json.loads(request.content)):
            return decision_completion(workflow="legacy_consultation")
        payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(next(responses), ensure_ascii=False),
                        },
                    }
                ]
            },
        )

    async def run() -> None:
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply("Я из Минск", client)
            assert dialogue.lead.city == "Минск"
            await dialogue.reply("Забудьте город", client)
            assert dialogue.lead.city is None
            previous = list(dialogue.history)
            with pytest.raises(ValueError):
                await dialogue.reply("x" * (settings.history_context_chars + 1), client)
            assert dialogue.history == previous

    asyncio.run(run())
    second_context = json.loads(payloads[1]["messages"][2]["content"])
    assert second_context["known_lead"]["city"] == "Минск"
    assert second_context["dialogue_state"]["payment_options_mentioned"]
    assert second_context["history"][1]["direction"] == "outgoing"
    assert list(tmp_path.iterdir()) == [path]


def test_invalid_model_response_does_not_advance_dialogue(tmp_path: Path) -> None:
    path = tmp_path / "model.env"
    path.write_text("OPENROUTER_API_KEY=synthetic-key\n", encoding="utf-8")
    settings = load_model_settings(path)
    dialogue = ModelDialogue(settings)

    async def run() -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": "invalid-json"}},
                    ]
                },
            )
        )
        async with OpenRouterClient(settings, transport=transport) as client:
            with pytest.raises(APIError, match="invalid_consultation_response"):
                await dialogue.reply("Здравствуйте", client)

    asyncio.run(run())
    assert dialogue.history == []
    assert dialogue.lead.city is None


@pytest.mark.parametrize("cancelled", [False, True])
def test_core_failure_does_not_change_restored_state(tmp_path, monkeypatch, cancelled) -> None:
    settings = Settings(
        knowledge_base_path=tmp_path / "absent", database_path=tmp_path / "unused.sqlite3"
    )
    dialogue = ModelDialogue(settings)
    dialogue.lead = model_sandbox.Lead(city="Минск")
    dialogue.history = [{"direction": "incoming", "text": "Я из Минск"}]
    dialogue.payment_options_mentioned = True
    before = dialogue.state()
    original = ResponseComposer.compose

    def compose(self, result):
        if cancelled:
            raise asyncio.CancelledError
        response = original(self, result)
        return replace(response, text=" ", consultation=replace(response.consultation, reply=" "))

    monkeypatch.setattr(ResponseComposer, "compose", compose)

    class Client:
        async def decisions(self, request):
            return decision_response_data(workflow="legacy_consultation")

        async def complete_with_usage(self, messages, *, model, max_tokens=None):
            return CompletionResult(
                '{"reply":"Ответ.","lead":{"city":{"clear":"Забудьте город"}}}', ModelUsage()
            )

    records = []
    sink = logger.add(lambda message: records.append(message.record))
    try:
        with pytest.raises(asyncio.CancelledError if cancelled else APIError):
            asyncio.run(dialogue.reply("Забудьте город", Client()))
    finally:
        logger.remove(sink)
    events = [record["extra"] for record in records]
    assert events[-1]["stage"] == "request"
    assert events[-1]["status"] == ("cancelled" if cancelled else "failed")
    assert events[-2]["stage"] == ("composition" if cancelled else "validation")
    assert "Забудьте город" not in str(records)
    assert dialogue.state() == before
    assert not settings.database_path.exists()


@pytest.mark.parametrize("invalid_composition", [False, True])
def test_cli_runs_common_core_with_explicit_test_settings(
    tmp_path, monkeypatch, capsys, invalid_composition
) -> None:
    path = tmp_path / "model.env"
    path.write_text(
        "OPENROUTER_API_KEY=synthetic-cli-key\nMODEL_TEST_MODEL=cli/model\n", encoding="utf-8"
    )
    calls = []

    def handler(request):
        assert request.url.host == "openrouter.ai"
        assert request.headers["Authorization"] == "Bearer synthetic-cli-key"
        payload = json.loads(request.content)
        if is_decision(payload):
            return decision_completion(workflow="legacy_consultation")
        assert payload["model"] == "cli/model"
        calls.append(payload)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": '{"reply":"Тестовый ответ.","lead":{"city":"Минск"}}'
                        },
                    }
                ]
            },
        )

    monkeypatch.setattr(
        model_sandbox,
        "OpenRouterClient",
        lambda settings: OpenRouterClient(settings, transport=httpx.MockTransport(handler)),
    )
    if invalid_composition:
        original = ResponseComposer.compose

        def compose(self, result):
            return replace(original(self, result), text="Different unvalidated text")

        monkeypatch.setattr(ResponseComposer, "compose", compose)
    monkeypatch.setattr(
        "sys.argv", ["model_sandbox", "--env-file", str(path), "--message", "Минск"]
    )
    assert model_sandbox.main() == int(invalid_composition)
    assert len(calls) == 1
    assert ("Лейла: Тестовый ответ." in capsys.readouterr().out) is not invalid_composition
    assert list(tmp_path.iterdir()) == [path]
