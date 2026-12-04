"""Connector isolation and lifecycle with temporary SQLite and synthetic transports."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ai_consultant_bot.admin import set_pause
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.registry import ConnectorDefinition, ConnectorRegistry
from ai_consultant_bot.connectors.umnico.definition import definition
from ai_consultant_bot.connectors.umnico.events import parse_event
from ai_consultant_bot.knowledge import KnowledgeBase
from ai_consultant_bot.messaging import import_history, ingest_event, send_text
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.processing import process_next_job
from ai_consultant_bot.storage import (
    claim_next_job,
    conversation_chat_ids,
    initialize_database,
    open_database,
    save_chat,
)
from ai_consultant_bot.web import create_app


def incoming(message_id: str = "one") -> dict:
    return {
        "type": "message.incoming",
        "accountId": 123,
        "leadId": 456,
        "message": {
            "messageId": message_id,
            "datetime": "2026-11-20T10:00:00Z",
            "incoming": True,
            "sa": {"id": 88},
            "source": {"id": "source", "realId": 255, "type": "message"},
            "message": {"text": "Нужен диван"},
        },
    }


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    result = Settings(
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "kb",
        umnico_api_key="private-api",
        webhook_token="private-hook",
        admin_token="private-admin",
        umnico_user_id="15",
        register_webhook=False,
    )
    with open_database(result.database_path, timeout=1) as db:
        initialize_database(db, result)
    return result


def update(registry: ConnectorRegistry, *, enabled: bool, **values: object):
    return registry.update(
        "umnico",
        {"revision": registry.get("umnico").revision, "enabled": enabled, "values": values},
    )


def query(settings: Settings, sql: str) -> list[dict]:
    with open_database(settings.database_path, timeout=1) as db:
        return [dict(row) for row in db.execute(sql)]


def test_disabled_startup_persistence_secret_redaction_and_atomic_validation(
    settings: Settings,
) -> None:
    calls = []

    def forbidden(request):
        calls.append(request)
        raise AssertionError("Disabled connector must not use the network")

    transport = httpx.MockTransport(forbidden)

    async def run():
        registry = ConnectorRegistry(settings, [definition(settings, transport=transport)])
        await registry.register_enabled()
        assert registry.enabled_ids == []
        with pytest.raises(APIError, match="connector_disabled"):
            async with registry.operation("umnico"):
                pytest.fail("Unexpected lease")
        original = registry.client("umnico")
        description = await update(
            registry, enabled=False, umnico_api_key="replacement-secret", read_timeout=8
        )
        assert original._http.is_closed
        assert "private-" not in json.dumps(description) and "replacement-secret" not in json.dumps(
            description
        )
        with pytest.raises(ValueError):
            await update(registry, enabled=True, umnico_base_url="http://invalid.example")
        assert registry.describe("umnico") == description
        with pytest.raises(APIError, match="configuration_conflict"):
            await registry.update("umnico", {"revision": 0, "enabled": True, "values": {}})
        await registry.aclose()
        changed_environment = replace(settings, umnico_api_key="must-not-override")
        restarted = ConnectorRegistry(
            changed_environment, [definition(changed_environment, transport=transport)]
        )
        assert restarted.get("umnico").values["umnico_api_key"] == "replacement-secret"
        assert restarted.get("umnico").values["read_timeout"] == 8
        assert restarted.enabled_ids == []
        await restarted.aclose()

    asyncio.run(run())
    assert calls == []


@pytest.mark.parametrize("timeout", [False, True])
def test_disable_drains_send_without_stopping_other_connector_or_retrying(
    settings: Settings, timeout: bool
) -> None:
    ingest_event(settings, parse_event(incoming()))
    calls = []

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def handler(request):
            calls.append(request.url.path)
            entered.set()
            await release.wait()
            if timeout:
                raise httpx.ReadTimeout("synthetic", request=request)
            return httpx.Response(200, json=[{"messageId": "sent"}])

        other = SimpleNamespace(connector_id="other", aclose=lambda: asyncio.sleep(0))
        other_definition = ConnectorDefinition(
            "other", "Other", (), {"enabled": True}, lambda _: other
        )
        registry = ConnectorRegistry(
            settings,
            [definition(settings, transport=httpx.MockTransport(handler)), other_definition],
        )
        await update(registry, enabled=True)
        active = registry.client("umnico")

        async def send():
            async with registry.operation("umnico") as client:
                return await send_text(
                    settings, client, chat_id=1, text="Ответ", request_id="send-one"
                )

        sending = asyncio.create_task(send())
        await asyncio.wait_for(entered.wait(), 2)
        disabling = asyncio.create_task(update(registry, enabled=False))
        await asyncio.sleep(0)
        assert not disabling.done()
        async with registry.operation("other") as client:
            assert client is other
        release.set()
        result = await sending
        await disabling
        assert result["status"] == ("unknown" if timeout else "sent")
        assert active._http.is_closed and registry.enabled_ids == ["other"]
        await update(registry, enabled=True)
        async with registry.operation("umnico") as client:
            assert (
                await send_text(settings, client, chat_id=1, text="Ответ", request_id="send-one")
            )["status"] == result["status"]
            if timeout:
                with pytest.raises(APIError, match="unresolved_send"):
                    await send_text(settings, client, chat_id=1, text="Другой", request_id="new")
        await registry.aclose()

    asyncio.run(run())
    assert len(calls) == 1


def test_disable_during_generation_retains_job_until_reenabled(settings: Settings) -> None:
    event = parse_event(incoming())
    with open_database(settings.database_path, timeout=1) as db, db:
        save_chat(db, event.chat)
    set_pause(settings, 1, False)
    ingest_event(settings, event)
    calls = []

    async def run():
        registry = None
        disable_during_generation = True

        async def handler(request):
            calls.append(request.url.path)
            if request.url.path.endswith("chat/completions"):
                if disable_during_generation:
                    await update(registry, enabled=False)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": '{"reply":"Какие размеры дивана вам нужны?","lead":{}}'
                                },
                            }
                        ]
                    },
                )
            return httpx.Response(200, json=[{"messageId": "sent"}])

        transport = httpx.MockTransport(handler)
        registry = ConnectorRegistry(settings, [definition(settings, transport=transport)])
        with open_database(settings.database_path, timeout=1) as db, db:
            assert claim_next_job(db, registry.enabled_ids) is None
        await update(registry, enabled=True)
        async with OpenRouterClient(
            replace(settings, openrouter_api_key="synthetic"), transport=transport
        ) as model:
            assert await process_next_job(
                settings,
                KnowledgeBase(settings),
                model,
                registry.client("umnico"),
                registry=registry,
            )
            assert query(settings, "SELECT status FROM jobs")[0]["status"] == "pending"
            assert query(settings, "SELECT * FROM outgoing_attempts") == []
            disable_during_generation = False
            await update(registry, enabled=True)
            assert await process_next_job(
                settings,
                KnowledgeBase(settings),
                model,
                registry.client("umnico"),
                registry=registry,
            )
        assert query(settings, "SELECT status FROM jobs")[0]["status"] == "done"
        assert query(settings, "SELECT status FROM outgoing_attempts")[0]["status"] == "sent"
        await registry.aclose()

    asyncio.run(run())
    assert sum(path.endswith("/messages") for path in calls) == 1


def test_equal_external_ids_in_different_connections_do_not_merge_or_confirm(
    settings: Settings,
) -> None:
    first = parse_event(incoming())
    second = replace(first, chat=replace(first.chat, connector_id="other"))
    assert ingest_event(settings, first) == "saved"
    assert ingest_event(settings, second) == "saved"
    with open_database(settings.database_path, timeout=1) as db, db:
        assert conversation_chat_ids(db, 1) == [1]
        assert conversation_chat_ids(db, 2) == [2]
        db.execute(
            "INSERT INTO outgoing_attempts(request_id, chat_id, text, status) VALUES ('one', 1, 'Ответ', 'unknown')"
        )
    receipt = replace(
        second, direction="outgoing", external_id="receipt", text="Ответ", custom_id="one"
    )
    ingest_event(settings, receipt)
    assert query(settings, "SELECT status FROM outgoing_attempts")[0]["status"] == "unknown"


def test_disabled_webhook_retains_queue_and_late_receipt_without_external_io(
    settings: Settings,
) -> None:
    def forbidden(request):
        raise AssertionError("No live API calls")

    app = create_app(settings, transport=httpx.MockTransport(forbidden))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                headers = {"Authorization": "Bearer private-admin"}
                assert (await client.get("/admin/connectors")).status_code == 401
                response = await client.get("/admin/connectors", headers=headers)
                assert "private-" not in response.text
                assert response.json()["items"][0]["active"] is False
                assert (
                    await client.post("/webhooks/umnico/private-hook", json=incoming())
                ).json() == {"status": "saved"}
                set_pause(settings, 1, False)
                await client.post("/webhooks/umnico/private-hook", json=incoming("second"))
                assert query(settings, "SELECT status FROM jobs")[0]["status"] == "pending"
                response = await client.post(
                    "/admin/chats/1/send-text",
                    headers=headers,
                    json={"request_id": "new", "text": "Ответ"},
                )
                assert response.json()["error_code"] == "connector_disabled"
                with open_database(settings.database_path, timeout=1) as db, db:
                    db.execute(
                        "INSERT INTO outgoing_attempts(request_id, chat_id, text, status) VALUES ('prior', 1, 'Ответ', 'unknown')"
                    )
                receipt = incoming("receipt")
                receipt["type"] = "message.outgoing"
                receipt["message"].update(
                    incoming=False, customId="prior", message={"text": "Ответ"}
                )
                assert (
                    await client.post("/webhooks/umnico/private-hook", json=receipt)
                ).json() == {"status": "saved"}
                replay = await client.post(
                    "/admin/chats/1/send-text",
                    headers=headers,
                    json={"request_id": "prior", "text": "Ответ"},
                )
                assert replay.json()["status"] == "sent"

    asyncio.run(run())


def test_invalid_connector_configuration_does_not_stop_backend(settings: Settings) -> None:
    settings = replace(settings, umnico_enabled=True, umnico_login="incomplete")
    app = create_app(settings, transport=httpx.MockTransport(lambda _: pytest.fail("Network")))

    async def run():
        async with app.router.lifespan_context(app):
            assert app.state.connectors.enabled_ids == []
            assert app.state.connectors.describe("umnico")["error_code"] == "configuration_invalid"
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                assert (await client.get("/health")).status_code == 200

    asyncio.run(run())


def test_history_disable_stops_between_pages_and_preserves_imported_data(settings):
    ingest_event(settings, parse_event(incoming()))
    calls = []

    async def run():
        entered, release = asyncio.Event(), asyncio.Event()

        async def handler(request):
            calls.append(request.url.path)
            entered.set()
            await release.wait()
            message = incoming("old")["message"]
            message["sentAt"] = message.pop("datetime")
            return httpx.Response(200, json={"messages": [message], "source": 255, "cursor": 1})

        registry = ConnectorRegistry(
            settings, [definition(settings, transport=httpx.MockTransport(handler))]
        )
        await update(registry, enabled=True)
        importing = asyncio.create_task(
            import_history(settings, registry.client("umnico"), 1, registry=registry)
        )
        await asyncio.wait_for(entered.wait(), 2)
        disabling = asyncio.create_task(update(registry, enabled=False))
        await asyncio.sleep(0)
        release.set()
        await disabling
        with pytest.raises(APIError, match="connector_disabled"):
            await importing
        assert query(settings, "SELECT external_id FROM messages ORDER BY id") == [
            {"external_id": "one"},
            {"external_id": "old"},
        ]
        await registry.aclose()

    asyncio.run(run())
    assert len(calls) == 1


def test_second_umnico_instance_has_own_identity_and_webhook_route(settings):
    from ai_consultant_bot.webhooks import build_webhook_url

    transport = httpx.MockTransport(lambda _: pytest.fail("No network"))

    async def run():
        registry = ConnectorRegistry(
            settings,
            [
                definition(settings, transport=transport),
                definition(settings, transport=transport, connector_id="umnico-second"),
            ],
        )
        first = registry.client("umnico").parse_event(incoming())
        second = registry.client("umnico-second").parse_event(incoming())
        assert first.chat.connector_id == "umnico"
        assert second.chat.connector_id == "umnico-second"
        assert ingest_event(settings, first) == "saved"
        assert ingest_event(settings, second) == "saved"
        assert (
            build_webhook_url("https://example.org", "secret", "umnico-second")
            == "https://example.org/webhooks/umnico-second/secret"
        )
        await registry.aclose()

    asyncio.run(run())


def test_registration_failure_is_local_to_connector(settings):
    settings = replace(
        settings, umnico_enabled=True, register_webhook=True, public_base_url="https://example.org"
    )

    def handler(request):
        return httpx.Response(403, json={"error": "private-provider-body"})

    async def run():
        registry = ConnectorRegistry(
            settings, [definition(settings, transport=httpx.MockTransport(handler))]
        )
        await registry.register_enabled()
        assert registry.describe("umnico")["error_code"] == "http_error"
        assert "private-provider-body" not in json.dumps(registry.describe("umnico"))
        await registry.aclose()

    asyncio.run(run())


def test_disable_then_backend_shutdown_preserves_unsent_generation_for_restart(settings):
    settings = replace(
        settings,
        umnico_enabled=True,
        openrouter_api_key="synthetic-model",
        processing_poll_interval=0.01,
    )
    event = parse_event(incoming())
    with open_database(settings.database_path, timeout=1) as db, db:
        save_chat(db, event.chat)
    set_pause(settings, 1, False)
    ingest_event(settings, event)

    async def run():
        entered, sent = asyncio.Event(), asyncio.Event()
        stop_first = True

        async def handler(request):
            if request.url.path.endswith("chat/completions"):
                entered.set()
                if stop_first:
                    await asyncio.Event().wait()
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "content": '{"reply":"Какие размеры дивана вам нужны?","lead":{}}'
                                },
                            }
                        ]
                    },
                )
            sent.set()
            return httpx.Response(200, json=[{"messageId": "sent"}])

        transport = httpx.MockTransport(handler)
        first = create_app(settings, transport=transport)
        async with first.router.lifespan_context(first):
            await asyncio.wait_for(entered.wait(), 2)
            await update(first.state.connectors, enabled=False)
        assert query(settings, "SELECT status FROM jobs")[0]["status"] == "pending"
        assert query(settings, "SELECT * FROM outgoing_attempts") == []
        stop_first = False
        restarted = create_app(settings, transport=transport)
        async with restarted.router.lifespan_context(restarted):
            assert restarted.state.connectors.enabled_ids == []
            await update(restarted.state.connectors, enabled=True)
            await asyncio.wait_for(sent.wait(), 2)
        assert query(settings, "SELECT status FROM outgoing_attempts")[0]["status"] == "sent"
        assert query(settings, "SELECT status FROM jobs")[0]["status"] == "done"

    asyncio.run(run())
