"""CLI uses the shared loader and the same in-memory V2 core, without client storage."""

import asyncio
import json
from dataclasses import replace

import httpx

from ai_consultant_bot import model_sandbox
from ai_consultant_bot.config import Settings
from ai_consultant_bot.openrouter import OpenRouterClient
from tests.test_ai_core_v2 import response, tool_call


def test_cli_uses_v2_tools_history_costs_and_reset(monkeypatch, capsys):
    calls = []
    settings = Settings(openrouter_api_key="synthetic", default_model="openai/synthetic")

    def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if payload["tool_choice"] == "auto":
            return response(calls=[tool_call()])
        return response(number=2)

    monkeypatch.setattr(
        model_sandbox,
        "OpenRouterClient",
        lambda settings: OpenRouterClient(settings, transport=httpx.MockTransport(handler)),
    )
    entries = iter(["Вопрос", "/reset", "После очистки", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(entries))
    asyncio.run(model_sandbox.run_dialogue(settings, []))
    assert len(calls) == 4
    assert calls[0]["messages"][-1]["content"] == "Вопрос"
    assert [m["role"] for m in calls[2]["messages"]] == ["system", "user"]
    assert calls[2]["messages"][-1]["content"] == "После очистки"
    assert "Стоимость: $0.003 USD" in capsys.readouterr().out


def test_cli_loads_common_settings_and_accepts_explicit_model(monkeypatch):
    settings = Settings(openrouter_api_key="synthetic")
    calls = []
    monkeypatch.setattr(model_sandbox, "load_settings", lambda: settings)

    async def run(selected, messages):
        calls.append((selected, messages))

    monkeypatch.setattr(model_sandbox, "run_dialogue", run)
    monkeypatch.setattr(
        "sys.argv", ["model-test", "--model", "openai/synthetic", "--message", "Вопрос"]
    )
    assert model_sandbox.main() == 0
    assert calls == [(replace(settings, default_model="openai/synthetic"), ["Вопрос"])]
