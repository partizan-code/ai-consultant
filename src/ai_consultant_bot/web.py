"""Authenticated administration, in-memory AI dialogue and passive event ingestion."""

from __future__ import annotations

import json
import secrets
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from loguru import logger
from starlette.concurrency import run_in_threadpool

from ai_consultant_bot.admin import (
    chat_detail,
    list_chats,
    read_settings,
    service_status,
    set_pause,
    update_settings,
)
from ai_consultant_bot.ai_core import V2Dialogue, V2Error
from ai_consultant_bot.ai_core.knowledge import load_knowledge
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.catalog import definitions as builtin_definitions
from ai_consultant_bot.connectors.registry import ConnectorDefinition, ConnectorRegistry
from ai_consultant_bot.messaging import (
    get_chat_route,
    import_conversation_history,
    ingest_event,
    send_text,
)
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import initialize_database, open_database


async def read_payload(request: Request, limit: int) -> Any:
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > limit:
            raise HTTPException(413, "Request body too large")
    try:
        return json.loads(body)
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(400, "Invalid JSON") from None


def create_app(
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    connector_definitions: list[ConnectorDefinition] | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        with open_database(settings.database_path, timeout=settings.database_timeout) as connection:
            initialize_database(connection, settings)
        logger.info("SQLite готова к работе.")
        app.state.v2_knowledge = await run_in_threadpool(load_knowledge, settings)
        connectors = ConnectorRegistry(
            settings,
            connector_definitions
            if connector_definitions is not None
            else builtin_definitions(settings, transport=transport),
        )
        app.state.connectors = connectors
        async with OpenRouterClient(settings, transport=transport) as openrouter:
            app.state.openrouter = openrouter
            try:
                yield
            finally:
                await connectors.aclose()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def require_admin(request: Request) -> None:
        if not settings.admin_token:
            raise HTTPException(503, "Admin token is not configured")
        expected = f"Bearer {settings.admin_token}".encode()
        actual = request.headers.get("Authorization", "").encode()
        if not secrets.compare_digest(expected, actual):
            raise HTTPException(401, "Unauthorized")

    @app.exception_handler(APIError)
    async def api_error(request: Request, error: APIError) -> JSONResponse:
        logger.warning("Операция API не выполнена: {}.", error)
        content: dict[str, Any] = {"error_code": error.code}
        if (
            request.url.path == "/admin/test-chat/reply"
            and isinstance(error, V2Error)
            and error.usage_trace is not None
        ):
            content["usage_trace"] = error.usage_trace
        return JSONResponse(status_code=409, content=content)

    @app.exception_handler(sqlite3.Error)
    async def database_error(request: Request, error: sqlite3.Error) -> JSONResponse:
        logger.error("Ошибка SQLite: операция не выполнена (HTTP 503).")
        return JSONResponse(status_code=503, content={"error_code": "storage_unavailable"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/admin/settings", dependencies=[Depends(require_admin)])
    def get_settings() -> dict[str, Any]:
        return read_settings(settings)

    @app.put("/admin/settings", dependencies=[Depends(require_admin)])
    async def put_settings(request: Request) -> dict[str, Any]:
        payload = await read_payload(request, settings.webhook_max_bytes)
        if (
            not isinstance(payload, dict)
            or not payload
            or set(payload) != {"model"}
            or not isinstance(payload["model"], str)
        ):
            raise HTTPException(400, "Invalid settings")
        try:
            return await run_in_threadpool(update_settings, settings, **payload)
        except ValueError:
            raise HTTPException(400, "Invalid settings") from None

    @app.get("/admin/connectors", dependencies=[Depends(require_admin)])
    def list_connectors(request: Request) -> dict[str, Any]:
        registry = request.app.state.connectors
        return {"items": [registry.describe(key) for key in registry.entries]}

    @app.get("/admin/connectors/{connector_id}", dependencies=[Depends(require_admin)])
    def connector_details(connector_id: str, request: Request) -> dict[str, Any]:
        return request.app.state.connectors.describe(connector_id)

    @app.put("/admin/connectors/{connector_id}", dependencies=[Depends(require_admin)])
    async def configure_connector(connector_id: str, request: Request) -> dict[str, Any]:
        payload = await read_payload(request, settings.webhook_max_bytes)
        if not isinstance(payload, dict):
            raise HTTPException(400, "Invalid connector settings")
        try:
            return await request.app.state.connectors.update(connector_id, payload)
        except ValueError as error:
            raise HTTPException(400, str(error)) from None

    @app.get("/admin/chats", dependencies=[Depends(require_admin)])
    def chats(offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
        return list_chats(settings, offset)

    @app.post("/admin/test-chat/reply", dependencies=[Depends(require_admin)])
    async def test_chat_reply(request: Request) -> dict[str, Any]:
        payload = await read_payload(request, settings.webhook_max_bytes)
        if (
            not isinstance(payload, dict)
            or set(payload) != {"text", "state"}
            or not isinstance(payload["text"], str)
            or not payload["text"].strip()
            or len(payload["text"]) > settings.history_context_chars
        ):
            raise HTTPException(400, "Invalid test message")
        selected = await run_in_threadpool(read_settings, settings)
        test_settings = replace(settings, default_model=selected["model"])
        dialogue = V2Dialogue(test_settings, knowledge=request.app.state.v2_knowledge)
        try:
            dialogue.restore(payload["state"])
        except ValueError:
            raise HTTPException(400, "Invalid test dialogue state") from None
        # Request-local state only: no client records, jobs or connector calls.
        reply, trace = await dialogue.reply(
            payload["text"], request.app.state.openrouter, extract_client_card=True
        )
        return {
            "reply": reply,
            "state": dialogue.state(),
            "model": selected["model"],
            "trace": trace,
        }

    @app.get("/admin/chats/{chat_id}", dependencies=[Depends(require_admin)])
    def detail(chat_id: int, offset: int = Query(default=0, ge=0)) -> dict[str, Any]:
        try:
            return chat_detail(settings, chat_id, offset)
        except LookupError:
            raise HTTPException(404, "Chat not found") from None

    @app.post("/admin/chats/{chat_id}/pause", dependencies=[Depends(require_admin)])
    async def pause(chat_id: int, request: Request) -> dict[str, bool]:
        payload = await read_payload(request, settings.webhook_max_bytes)
        if (
            not isinstance(payload, dict)
            or set(payload) != {"paused"}
            or type(payload["paused"]) is not bool
        ):
            raise HTTPException(400, "Boolean paused is required")
        try:
            return await run_in_threadpool(set_pause, settings, chat_id, payload["paused"])
        except LookupError:
            raise HTTPException(404, "Chat not found") from None

    @app.get("/admin/status", dependencies=[Depends(require_admin)])
    def status() -> dict[str, Any]:
        return service_status(settings)

    @app.post("/webhooks/{connector_id}/{token}")
    async def webhook(connector_id: str, token: str, request: Request) -> dict[str, str]:
        # Passive reception stays available while disabled: preserve incoming data
        # and late receipts. Disabled connectors cannot perform outbound I/O.
        try:
            adapter = request.app.state.connectors.client(connector_id)
            adapter.authenticate_webhook(token)
        except APIError as error:
            logger.warning("Webhook отклонён: ошибка авторизации (HTTP {}).", error.status_code)
            raise HTTPException(error.status_code or 401, error.code) from None
        try:
            payload = await read_payload(request, adapter.webhook_max_bytes)
            event = adapter.parse_event(payload)
            result = await run_in_threadpool(ingest_event, settings, event)
        except ValueError:
            logger.warning("Webhook отклонён: некорректная структура события (HTTP 400).")
            raise HTTPException(400, "Invalid channel event") from None
        except HTTPException as error:
            logger.warning(
                "Webhook отклонён: некорректное тело запроса (HTTP {}).", error.status_code
            )
            raise
        return {"status": result}

    @app.post("/admin/chats/{chat_id}/import-history", dependencies=[Depends(require_admin)])
    async def history(chat_id: int, request: Request) -> dict[str, int]:
        try:
            route = await run_in_threadpool(get_chat_route, settings, chat_id)
            registry = request.app.state.connectors
            connector = registry.client(route["connector_id"])
            return {
                "imported": await import_conversation_history(
                    settings, connector, chat_id, registry=registry
                )
            }
        except LookupError:
            raise HTTPException(404, "Chat not found") from None

    @app.post("/admin/chats/{chat_id}/send-text", dependencies=[Depends(require_admin)])
    async def send(chat_id: int, request: Request) -> dict[str, Any]:
        payload = await read_payload(request, settings.webhook_max_bytes)
        if (
            not isinstance(payload, dict)
            or not isinstance(payload.get("text"), str)
            or not isinstance(payload.get("request_id"), str)
            or len(payload["request_id"]) > 128
        ):
            raise HTTPException(400, "Text and request_id are required")
        try:
            # Replays return durable state even after disabling the connection.
            if (
                not payload["text"].strip()
                or not payload["request_id"].strip()
                or payload["request_id"].startswith("consultation:")
            ):
                raise ValueError("Invalid send request")
            route = await run_in_threadpool(get_chat_route, settings, chat_id)
            with open_database(settings.database_path, timeout=settings.database_timeout) as db:
                previous = db.execute(
                    "SELECT * FROM outgoing_attempts WHERE request_id = ?", (payload["request_id"],)
                ).fetchone()
            if previous is not None:
                if previous["chat_id"] != chat_id or previous["text"] != payload["text"]:
                    raise ValueError("Conflicting request ID")
                result = dict(previous)
            else:
                async with request.app.state.connectors.operation(
                    route["connector_id"]
                ) as connector:
                    result = await send_text(
                        settings,
                        connector,
                        chat_id=chat_id,
                        text=payload["text"],
                        request_id=payload["request_id"],
                    )
        except LookupError:
            raise HTTPException(404, "Chat not found") from None
        except ValueError:
            raise HTTPException(409, "Invalid text or conflicting request_id") from None
        return {key: result[key] for key in ("request_id", "status", "error_code")}

    return app
