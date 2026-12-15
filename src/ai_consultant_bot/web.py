"""Thin FastAPI endpoints and lifecycle for the single-backend consultation worker."""

from __future__ import annotations

import asyncio
import json
import secrets
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress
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
from ai_consultant_bot.ai_core.responses import OrchestrationError
from ai_consultant_bot.ai_core.sandbox_diagnostics import (
    RetrievalDiagnostics,
    sandbox_workflow_trace,
)
from ai_consultant_bot.ai_core_v2 import V2Dialogue, V2Error
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.catalog import definitions as builtin_definitions
from ai_consultant_bot.connectors.registry import ConnectorDefinition, ConnectorRegistry
from ai_consultant_bot.knowledge import KnowledgeBase, KnowledgeLimitError
from ai_consultant_bot.messaging import (
    get_chat_route,
    import_conversation_history,
    ingest_event,
    send_text,
)
from ai_consultant_bot.model_sandbox import ModelDialogue, load_model_settings
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.processing import generate_suggestion, run_worker
from ai_consultant_bot.storage import initialize_database, open_database, recover_interrupted_jobs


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
            with connection:
                recover_interrupted_jobs(connection)
        logger.info("SQLite готова к работе.")
        knowledge = KnowledgeBase(settings)
        try:
            await run_in_threadpool(knowledge.reload)
        except (OSError, ValueError):
            logger.warning(
                "База знаний не загружена; консультации доступны без сведений о товарах."
            )
        app.state.knowledge = knowledge
        connectors = ConnectorRegistry(
            settings,
            connector_definitions
            if connector_definitions is not None
            else builtin_definitions(settings, transport=transport),
        )
        app.state.connectors = connectors
        async with OpenRouterClient(settings, transport=transport) as openrouter:
            app.state.openrouter = openrouter
            worker = None
            if settings.openrouter_api_key and settings.external_apis_enabled:
                worker = asyncio.create_task(
                    run_worker(settings, knowledge, openrouter, connectors)
                )
                logger.info("Обработчик консультаций запущен.")
            else:
                logger.warning("Обработчик консультаций выключен; задания остаются в очереди.")
            try:
                yield
            finally:
                if worker is not None:
                    worker.cancel()
                    with suppress(asyncio.CancelledError):
                        await worker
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
            request.url.path in {"/admin/test-chat/reply", "/admin/test-chat/v2/reply"}
            and isinstance(error, (OrchestrationError, V2Error))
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
            or not set(payload)
            <= {
                "model",
                "decision_api_model",
                "support_model",
                "decision_min_confidence",
                "decision_policy",
                "decision_clarification_policy",
                "decision_multiple_intents_policy",
                "knowledge_query_planner_prompt",
                "support_system_prompt",
                "sales_system_prompt",
            }
            or any(
                (
                    type(value) not in (int, float)
                    if key == "decision_min_confidence"
                    else not isinstance(value, str)
                )
                for key, value in payload.items()
            )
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

    async def test_model_settings() -> tuple[Settings, dict]:
        test_settings = settings
        if not settings.external_apis_enabled:
            if settings.model_test_env_file is None:
                raise APIError("openrouter", "external_api_disabled")
            try:
                model_settings = await run_in_threadpool(
                    load_model_settings, settings.model_test_env_file
                )
                test_settings = replace(
                    settings,
                    environment="local",
                    register_webhook=False,
                    openrouter_api_key=model_settings.openrouter_api_key,
                    openrouter_proxy_url=model_settings.openrouter_proxy_url,
                )
            except (OSError, ValueError):
                raise HTTPException(503, "Test model configuration is unavailable") from None
        selected = await run_in_threadpool(read_settings, settings)
        test_settings = replace(
            test_settings,
            default_model=selected["model"],
            decision_api_model=selected["decision_api_model"],
            support_model=selected["support_model"],
            decision_min_confidence=selected["decision_min_confidence"],
        )
        return test_settings, selected

    @asynccontextmanager
    async def test_model_client(request: Request, test_settings: Settings):
        if settings.external_apis_enabled:
            yield request.app.state.openrouter
        else:
            async with OpenRouterClient(test_settings, transport=transport) as client:
                yield client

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
        test_settings, selected = await test_model_settings()
        dialogue = ModelDialogue(
            test_settings,
            knowledge=request.app.state.knowledge.documents,
            support_system_prompt=selected["support_system_prompt"],
            sales_system_prompt=selected["sales_system_prompt"],
            decision_policy=selected["decision_policy"],
            decision_clarification_policy=selected["decision_clarification_policy"],
            decision_multiple_intents_policy=selected["decision_multiple_intents_policy"],
            knowledge_query_planner_prompt=selected["knowledge_query_planner_prompt"],
        )
        try:
            dialogue.restore(payload["state"])
        except ValueError:
            raise HTTPException(400, "Invalid test dialogue state") from None
        # This route never creates chat rows, jobs or a channel sending path.
        diagnostics: list[RetrievalDiagnostics] = []
        async with test_model_client(request, test_settings) as client:
            result = await dialogue.reply_result(
                payload["text"], client, diagnostics_sink=diagnostics.append
            )
        return {
            "reply": result.text,
            "state": dialogue.state(),
            "model": selected["model"],
            "trace": sandbox_workflow_trace(
                result, dialogue.knowledge.documents, diagnostics[0] if diagnostics else None
            ),
        }

    if settings.environment in {"local", "staging"}:

        @app.post("/admin/test-chat/v2/reply", dependencies=[Depends(require_admin)])
        async def test_chat_v2_reply(request: Request) -> dict[str, Any]:
            payload = await read_payload(request, settings.webhook_max_bytes)
            if (
                not isinstance(payload, dict)
                or set(payload) != {"text", "state"}
                or not isinstance(payload["text"], str)
                or not payload["text"].strip()
                or len(payload["text"]) > settings.history_context_chars
            ):
                raise HTTPException(400, "Invalid test message")
            dialogue = V2Dialogue(settings)
            try:
                dialogue.restore(payload["state"])
            except ValueError:
                raise HTTPException(400, "Invalid V2 dialogue state") from None
            test_settings, selected = await test_model_settings()
            if not selected["model"].startswith("openai/"):
                raise APIError("ai_core_v2", "v2_incompatible_model")
            dialogue.settings = test_settings
            async with test_model_client(request, test_settings) as client:
                reply, trace = await dialogue.reply(payload["text"], client)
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

    @app.post("/admin/chats/{chat_id}/suggestion", dependencies=[Depends(require_admin)])
    async def suggestion(chat_id: int, request: Request) -> dict[str, str]:
        try:
            text = await generate_suggestion(
                settings, request.app.state.knowledge, request.app.state.openrouter, chat_id
            )
        except LookupError:
            raise HTTPException(404, "Chat not found") from None
        return {"text": text}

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

    @app.post("/admin/knowledge/reload", dependencies=[Depends(require_admin)])
    async def reload_knowledge(request: Request) -> dict[str, int]:
        try:
            count = await run_in_threadpool(request.app.state.knowledge.reload)
        except KnowledgeLimitError as exc:
            raise HTTPException(
                409,
                {
                    "error_code": "knowledge_limit_exceeded",
                    "message": f"{exc} Предыдущая версия базы знаний сохранена.",
                },
            ) from None
        except (OSError, ValueError):
            raise HTTPException(
                409, "Knowledge reload failed; previous snapshot retained"
            ) from None
        logger.info("База знаний обновлена: документов — {}.", count)
        return {"documents": count}

    @app.post("/webhooks/{connector_id}/{token}")
    async def webhook(connector_id: str, token: str, request: Request) -> dict[str, str]:
        # Passive reception stays available while disabled: preserve incoming data
        # and late receipts. Only outbound I/O and queue processing are stopped.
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
