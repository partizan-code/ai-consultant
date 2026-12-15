"""One administrative V2 route: authentication, tools, costs and persistence isolation."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from loguru import logger

from ai_consultant_bot.ai_core import empty_state
from ai_consultant_bot.config import Settings
from ai_consultant_bot.storage import open_database
from ai_consultant_bot.web import create_app
from tests.test_ai_core_v2 import response, tool_call
from tests.test_v2_knowledge import SYNTHETIC_MARKDOWN, read_call

PATH = "/admin/test-chat/reply"
HEADERS = {"Authorization": "Bearer synthetic-admin"}


def sandbox_settings(tmp_path, **kwargs):
    return replace(
        Settings(
            database_path=tmp_path / "test.sqlite3",
            knowledge_base_path=tmp_path / "shared",
            register_webhook=False,
            admin_token="synthetic-admin",
            openrouter_api_key="synthetic-key",
        ),
        **kwargs,
    )


@pytest.mark.parametrize("with_skill", [False, True])
def test_single_route_auth_selected_model_history_costs_and_isolation(tmp_path, with_skill):
    settings = sandbox_settings(tmp_path, umnico_api_key="must-not-use")
    requests = []

    def handler(request):
        assert request.url.host == "openrouter.ai", "Test dialogue must never call a connector"
        assert request.url.path == "/api/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer synthetic-key"
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["model"] == "openai/synthetic-selected"
        if "response_format" in payload:
            return response(
                text=json.dumps(
                    {
                        "lead_patch": empty_state()["lead"],
                        "contact_signal": None,
                        "dialogue_signal": None,
                    }
                ),
                number=3,
            )
        if with_skill and payload["tool_choice"] == "auto":
            return response(calls=[tool_call()])
        return response(number=2 if with_skill else 1)

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                state = empty_state()
                before = deepcopy(state)
                body = {"text": "Вопрос", "state": state}
                assert (await client.post(PATH, json=body)).status_code == 401
                assert not requests
                assert (
                    await client.post("/admin/test-chat/v2/reply", headers=HEADERS, json=body)
                ).status_code == 404
                assert (
                    await client.post("/admin/chats/1/suggestion", headers=HEADERS)
                ).status_code == 404
                assert (
                    await client.post("/admin/knowledge/reload", headers=HEADERS)
                ).status_code == 404
                await client.put(
                    "/admin/settings", headers=HEADERS, json={"model": "openai/synthetic-selected"}
                )
                result = await client.post(PATH, headers=HEADERS, json=body)
                assert result.status_code == 200
                data = result.json()
                assert state == before
                assert data["state"]["history"] == [
                    {"direction": "incoming", "text": "Вопрос"},
                    {"direction": "outgoing", "text": "Здравствуйте!"},
                ]
                assert data["state"]["session_id"] == state["session_id"]
                assert len(requests) == (3 if with_skill else 2)
                assert data["trace"]["usage_summary"]["total_cost_usd"] == (
                    0.006 if with_skill else 0.004
                )
                assert data["trace"]["tools"] == (
                    [{"name": "load_skill", "skill_id": "online-communication", "status": "loaded"}]
                    if with_skill
                    else []
                )
                follow_up = await client.post(
                    PATH, headers=HEADERS, json={"text": "Продолжение", "state": data["state"]}
                )
                assert follow_up.status_code == 200
                dialogue_request = next(
                    item for item in reversed(requests) if item.get("tool_choice") == "auto"
                )
                assert dialogue_request["messages"][1:3] == [
                    {"role": "user", "content": "Вопрос"},
                    {"role": "assistant", "content": "Здравствуйте!"},
                ]
            with open_database(settings.database_path, timeout=1) as db:
                for table in (
                    "chats",
                    "messages",
                    "leads",
                    "jobs",
                    "outgoing_attempts",
                    "api_calls",
                ):
                    assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        # Stored model survives restart.
        async with app.router.lifespan_context(app):
            with open_database(settings.database_path, timeout=1) as db:
                assert db.execute("SELECT value FROM settings WHERE key='model'").fetchone()[0] == (
                    "openai/synthetic-selected"
                )

    asyncio.run(run())


def test_existing_optional_snapshot_is_read_once_and_kept_out_of_diagnostics(tmp_path, monkeypatch):
    source = tmp_path / "private-delivery.md"
    source.write_text(SYNTHETIC_MARKDOWN, encoding="utf-8")
    settings = sandbox_settings(tmp_path, v2_knowledge_file=source)
    settings.knowledge_base_path.mkdir()
    (settings.knowledge_base_path / "unused.md").write_text("UNUSED-SHARED-SOURCE")
    reads, requests, logs = [], [], []
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        if path == source:
            reads.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert "UNUSED-SHARED-SOURCE" not in request.content.decode()
        if "response_format" in payload:
            assert "SYNTHETIC-DELIVERY-7391" not in request.content.decode()
            return response(
                text=json.dumps(
                    {
                        "lead_patch": empty_state()["lead"],
                        "contact_signal": None,
                        "dialogue_signal": None,
                    }
                ),
                number=3,
            )
        if payload["tool_choice"] == "auto":
            assert "SYNTHETIC-DELIVERY-7391" not in request.content.decode()
            return response(calls=[read_call(), tool_call("skill_1")])
        result = next(item for item in payload["messages"] if item.get("tool_call_id") == "read_1")
        assert json.loads(result["content"])["body"] == SYNTHETIC_MARKDOWN
        return response(text="Синтетический ответ", number=2)

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            assert reads == [source]
            source.unlink()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                for _ in range(2):
                    result = await client.post(
                        PATH,
                        headers=HEADERS,
                        json={"text": "Доставка в Минск?", "state": empty_state()},
                    )
                    assert result.status_code == 200
                    trace = result.json()["trace"]
                    assert trace["tools"][0] == {
                        "name": "read_knowledge",
                        "document_id": "delivery-by",
                        "status": "read",
                    }
                    assert trace["usage_summary"]["total_cost_usd"] == 0.006
                    assert "SYNTHETIC-DELIVERY-7391" not in json.dumps(trace)
                assert reads == [source]
                result = await client.get("/admin/settings", headers=HEADERS)
                assert result.json() == {"model": settings.default_model}
                assert str(source) not in result.text

    sink = logger.add(lambda message: logs.append(message.record["message"]))
    try:
        asyncio.run(run())
    finally:
        logger.remove(sink)
    for forbidden in (str(source), SYNTHETIC_MARKDOWN, "SYNTHETIC-DELIVERY-7391", "arguments"):
        assert forbidden not in "\n".join(logs)


@pytest.mark.parametrize("kind", ["missing_key", "incompatible", "error_trace", "invalid_state"])
def test_errors_preserve_history_and_do_not_fall_back(tmp_path, kind):
    settings = sandbox_settings(
        tmp_path, openrouter_api_key="" if kind == "missing_key" else "synthetic"
    )
    requests = []

    def handler(request):
        requests.append(request)
        return response(calls=[tool_call()]) if len(requests) == 1 else httpx.Response(502)

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                if kind == "incompatible":
                    await client.put(
                        "/admin/settings", headers=HEADERS, json={"model": "other/synthetic"}
                    )
                state = empty_state()
                if kind == "invalid_state":
                    state["lead"] = {}
                before = deepcopy(state)
                result = await client.post(
                    PATH, headers=HEADERS, json={"text": "Вопрос", "state": state}
                )
                assert result.status_code == (400 if kind == "invalid_state" else 409)
                assert state == before
                assert len(requests) == (2 if kind == "error_trace" else 0)
                if kind == "error_trace":
                    trace = result.json()["usage_trace"]
                    assert trace["usage_summary"]["known_cost_usd"] == 0.001
                    assert not trace["usage_summary"]["cost_complete"]
                    assert trace["status"] == "failed"
                    assert trace["error"] == {
                        "code": "http_error",
                        "stage": "v2_round_1",
                        "http_status": 502,
                    }
                # No settings or prompts belonging to V1 are editable anymore.
                assert (
                    await client.put(
                        "/admin/settings", headers=HEADERS, json={"decision_api_model": "old/model"}
                    )
                ).status_code == 400

    asyncio.run(run())


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        {},
        {"text": "x"},
        {"text": "", "state": {}},
        {"text": 1, "state": {}},
        {"text": " ", "state": {}},
        {"text": "x" * 16001, "state": {}},
    ],
)
def test_invalid_message_is_rejected_before_model_request(tmp_path, invalid):
    def forbidden(request):
        pytest.fail("Invalid requests must not reach the model")

    app = create_app(sandbox_settings(tmp_path), transport=httpx.MockTransport(forbidden))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                assert (await client.post(PATH, headers=HEADERS, json=invalid)).status_code == 400

    asyncio.run(run())
