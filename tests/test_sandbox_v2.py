"""Administrative V2 route: auth, staging credentials and database isolation."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest

from ai_consultant_bot.ai_core_v2 import empty_state
from ai_consultant_bot.model_sandbox_panel import empty_test_state
from ai_consultant_bot.storage import open_database
from ai_consultant_bot.web import create_app
from tests.test_ai_core_v2 import response, tool_call
from tests.test_sandbox_chat import sandbox_settings

PATH = "/admin/test-chat/v2/reply"
HEADERS = {"Authorization": "Bearer synthetic-admin"}


@pytest.mark.parametrize("environment", ["local", "staging", "production"])
def test_v2_route_auth_availability_credentials_and_isolation(tmp_path, monkeypatch, environment):
    model_file = tmp_path / "model.env"
    model_file.write_text(
        "OPENROUTER_API_KEY=synthetic-isolated-key\nOPENROUTER_PROXY_URL=http://127.0.0.1:18080\n",
        encoding="utf-8",
    )
    settings = sandbox_settings(
        tmp_path,
        environment=environment,
        model_test_env_file=model_file,
        openrouter_api_key="synthetic-app-key",
        umnico_api_key="must-not-use",
        public_base_url="https://example.org" if environment == "production" else "",
    )
    requests, client_configs = [], []
    from ai_consultant_bot.openrouter import create_http_client

    def factory(*args, **kwargs):
        client_configs.append(kwargs)
        return create_http_client(*args, **kwargs)

    monkeypatch.setattr("ai_consultant_bot.openrouter.create_http_client", factory)

    def handler(request):
        assert request.url.host == "openrouter.ai", "V2 must never call a connector"
        expected = "synthetic-isolated-key" if environment == "staging" else "synthetic-app-key"
        assert request.headers["Authorization"] == f"Bearer {expected}"
        requests.append(json.loads(request.content))
        return response(calls=[tool_call()]) if len(requests) == 1 else response(number=2)

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                body = {"text": "Вопрос", "state": empty_state()}
                no_auth = await client.post(PATH, json=body)
                assert no_auth.status_code == (404 if environment == "production" else 401)
                if environment == "production":
                    assert (await client.post(PATH, headers=HEADERS, json=body)).status_code == 404
                    assert not requests
                    return
                await client.put(
                    "/admin/settings", headers=HEADERS, json={"model": "openai/synthetic-selected"}
                )
                result = await client.post(PATH, headers=HEADERS, json=body)
                assert result.status_code == 200
                data = result.json()
                assert data["state"]["engine"] == "v2"
                assert data["state"]["session_id"] == body["state"]["session_id"]
                assert data["model"] == "openai/synthetic-selected"
                assert data["trace"]["usage_summary"]["total_cost_usd"] == 0.003
                assert all(request["model"] == data["model"] for request in requests)
                if environment == "staging":
                    assert client_configs[-1]["proxy_url"] == "http://127.0.0.1:18080"
                    assert client_configs[-1]["enabled"]
                    assert not settings.external_apis_enabled
                # V1 state cannot be submitted to V2, including before calling the model.
                body["state"] = empty_test_state()
                assert (await client.post(PATH, headers=HEADERS, json=body)).status_code == 400
                assert len(requests) == 2
            with open_database(settings.database_path, timeout=1) as db:
                for table in ("chats", "messages", "leads", "jobs", "outgoing_attempts"):
                    assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["staging_no_file", "incompatible", "error_trace", "invalid_file"])
def test_v2_controlled_errors_preserve_state_and_do_not_fall_back(tmp_path, kind):
    settings = sandbox_settings(
        tmp_path,
        environment="staging" if kind in {"staging_no_file", "invalid_file"} else "local",
        openrouter_api_key="must-not-use" if kind == "staging_no_file" else "synthetic-key",
    )
    if kind == "invalid_file":
        settings = replace(settings, model_test_env_file=tmp_path / "absent.env")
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
                result = await client.post(
                    PATH, headers=HEADERS, json={"text": "Вопрос", "state": state}
                )
                assert result.status_code == (503 if kind == "invalid_file" else 409)
                assert state["history"] == []
                if kind == "error_trace":
                    trace = result.json()["usage_trace"]
                    assert trace["engine"] == "v2" and trace["status"] == "failed"
                    assert len(trace["llm_calls"]) == 2
                    assert trace["usage_summary"]["known_cost_usd"] == 0.001
                    assert trace["usage_summary"]["total_cost_usd"] is None
                else:
                    assert not requests

    asyncio.run(run())
