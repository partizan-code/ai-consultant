"""Pinned test chat API isolation; all HTTP is mocked and SQLite is temporary."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from loguru import logger

from ai_consultant_bot.ai_core.responses import ResponseComposer
from ai_consultant_bot.ai_core.text_workflow import AMBIGUOUS_LEGACY_INSTRUCTION
from ai_consultant_bot.config import Settings, load_settings
from ai_consultant_bot.model_sandbox_panel import empty_test_state
from ai_consultant_bot.storage import open_database
from ai_consultant_bot.web import create_app
from tests.decision_fixtures import (
    decision_completion,
    is_decision,
    is_query_planner,
    planner_completion,
)


def sandbox_settings(tmp_path, **kwargs) -> Settings:
    return Settings(
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
        admin_token="synthetic-admin",
        **kwargs,
    )


def completion(reply="Здравствуйте!", lead=None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {"reply": reply, "lead": lead or {}}, ensure_ascii=False
                        ),
                    },
                }
            ]
        },
    )


def test_production_test_chat_uses_selected_model_and_loaded_knowledge_without_customer_rows(
    tmp_path,
) -> None:
    settings = sandbox_settings(
        tmp_path,
        environment="production",
        public_base_url="https://example.org",
        openrouter_api_key="synthetic-production-key",
        umnico_api_key="synthetic-umnico",
        model_test_env_file=tmp_path / "must-not-read.env",
    )
    settings.knowledge_base_path.mkdir()
    (settings.knowledge_base_path / "facts.md").write_text("Synthetic fact", encoding="utf-8")
    prompts = []

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        if is_decision(json.loads(request.content)):
            return decision_completion(workflow="legacy_consultation")
        assert request.url.host == "openrouter.ai", "Test chat must never call Umnico"
        assert request.headers["Authorization"] == "Bearer synthetic-production-key"
        prompts.append(json.loads(request.content))
        assert prompts[-1]["messages"][0]["content"].endswith(AMBIGUOUS_LEGACY_INSTRUCTION)
        return completion("Чем помочь?", {"city": "Минск"})

    app = create_app(settings, transport=httpx.MockTransport(handler))
    headers = {"Authorization": "Bearer synthetic-admin"}

    async def run():
        async with app.router.lifespan_context(app):
            # The prompt must use the loaded snapshot, not silently reread files.
            (settings.knowledge_base_path / "facts.md").unlink()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://testserver",
            ) as client:
                body = {"text": "Я из Минск", "state": empty_test_state()}
                assert (await client.post("/admin/test-chat/reply", json=body)).status_code == 401
                await client.put(
                    "/admin/settings", headers=headers, json={"model": "selected/model"}
                )
                response = await client.post("/admin/test-chat/reply", headers=headers, json=body)
                assert response.status_code == 200
                state = response.json()["state"]
                assert state["lead"]["city"] == "Минск"
                response = await client.post(
                    "/admin/test-chat/reply",
                    headers=headers,
                    json={"text": "Нужен диван", "state": state},
                )
                assert response.status_code == 200
                # A fresh state starts a new conversation even in the same server process.
                response = await client.post("/admin/test-chat/reply", headers=headers, json=body)
                assert response.status_code == 200
            with open_database(
                settings.database_path, timeout=settings.database_timeout
            ) as connection:
                for table in ("chats", "messages", "leads", "jobs", "outgoing_attempts"):
                    assert connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0

    asyncio.run(run())
    assert len(prompts) == 3
    assert all(prompt["model"] == "selected/model" for prompt in prompts)
    assert (
        json.loads(prompts[0]["messages"][1]["content"])["knowledge"][0]["text"] == "Synthetic fact"
    )
    second = json.loads(prompts[1]["messages"][2]["content"])
    assert second["known_lead"]["city"] == "Минск" and len(second["history"]) == 3
    fresh = json.loads(prompts[2]["messages"][2]["content"])
    assert fresh["known_lead"]["city"] is None and len(fresh["history"]) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_staging_test_chat_requires_explicit_file_and_never_enables_umnico(
    tmp_path, enabled
) -> None:
    path = tmp_path / "model.env"
    path.write_text(
        "OPENROUTER_API_KEY=synthetic-test-key\nUMNICO_API_KEY=must-not-use\n",
        encoding="utf-8",
    )
    settings = sandbox_settings(
        tmp_path,
        environment="staging",
        openrouter_api_key="must-not-use",
        umnico_api_key="must-not-use",
        model_test_env_file=path if enabled else None,
    )
    requests = []

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        if is_decision(json.loads(request.content)):
            return decision_completion(workflow="legacy_consultation")
        assert enabled
        assert request.url.host == "openrouter.ai"
        assert request.headers["Authorization"] == "Bearer synthetic-test-key"
        requests.append(request)
        return completion()

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://testserver",
            ) as client:
                response = await client.post(
                    "/admin/test-chat/reply",
                    headers={"Authorization": "Bearer synthetic-admin"},
                    json={"text": "Здравствуйте", "state": empty_test_state()},
                )
                assert response.status_code == (200 if enabled else 409)
                status = await client.get(
                    "/admin/status",
                    headers={"Authorization": "Bearer synthetic-admin"},
                )
                assert not status.json()["worker_enabled"]

    asyncio.run(run())
    assert len(requests) == int(enabled)


def test_admin_test_chat_rejects_unvalidated_composition(tmp_path, monkeypatch) -> None:
    settings = sandbox_settings(tmp_path, openrouter_api_key="synthetic-key")
    original = ResponseComposer.compose

    def compose(self, result):
        return replace(original(self, result), text="Unvalidated change")

    monkeypatch.setattr(ResponseComposer, "compose", compose)
    calls = []

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        if is_decision(json.loads(request.content)):
            return decision_completion(workflow="legacy_consultation")
        assert request.url.host == "openrouter.ai"
        calls.append(request)
        return completion("Ответ.", {"city": "Минск"})

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://testserver"
            ) as client:
                response = await client.post(
                    "/admin/test-chat/reply",
                    headers={"Authorization": "Bearer synthetic-admin"},
                    json={"text": "Минск", "state": empty_test_state()},
                )
                assert response.status_code == 409
                body = response.json()
                assert set(body) == {"error_code", "usage_trace"}
                assert body["error_code"] == "invalid_composed_response"
                assert [call["stage"] for call in body["usage_trace"]["llm_calls"]] == [
                    "decision",
                    "legacy_consultation",
                ]
                assert body["usage_trace"]["usage_summary"]["total_cost_usd"] is None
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

    asyncio.run(run())
    assert len(calls) == 1


@pytest.mark.parametrize(
    "invalid",
    [
        {"text": "", "state": empty_test_state()},
        {"text": "x" * 16001, "state": empty_test_state()},
        {"text": "Привет", "state": {}},
        {"text": "Привет", "state": {**empty_test_state(), "history": "invalid"}},
        {"text": "Привет", "state": {**empty_test_state(), "lead": {"city": "x"}}},
        {"text": "Привет", "state": {**empty_test_state(), "payment_options_mentioned": "false"}},
    ],
)
def test_invalid_test_message_is_rejected_before_model_request(tmp_path, invalid) -> None:
    settings = sandbox_settings(tmp_path, openrouter_api_key="synthetic-key")

    def forbidden(request):
        pytest.fail("Invalid test requests must not call external APIs")

    app = create_app(settings, transport=httpx.MockTransport(forbidden))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://testserver",
            ) as client:
                response = await client.post(
                    "/admin/test-chat/reply",
                    headers={"Authorization": "Bearer synthetic-admin"},
                    json=invalid,
                )
                assert response.status_code == 400

    asyncio.run(run())


def test_model_test_file_setting_is_explicit_and_can_be_cleared(tmp_path) -> None:
    path = tmp_path / "settings.env"
    model_path = tmp_path / "model.env"
    path.write_text(
        f"AI_CONSULTANT_MODEL_TEST_ENV_FILE={model_path.as_posix()}\n", encoding="utf-8"
    )
    settings = load_settings(path, environ={})
    assert settings.model_test_env_file == model_path
    assert replace(settings, model_test_env_file=None).model_test_env_file is None
    assert (
        load_settings(path, environ={"AI_CONSULTANT_MODEL_TEST_ENV_FILE": ""}).model_test_env_file
        is None
    )


@pytest.mark.parametrize("kind", ["legacy", "answer", "clarification", "insufficient_information"])
@pytest.mark.parametrize("planner_fallback", [False, True])
def test_test_chat_trace_is_request_local_and_does_not_expose_payloads(
    tmp_path, kind, planner_fallback
) -> None:
    settings = sandbox_settings(tmp_path, openrouter_api_key="private-key-marker")
    settings.knowledge_base_path.mkdir()
    (settings.knowledge_base_path / "service.md").write_text(
        "## Доставка\nДоставка: private-knowledge-marker.\n"
        "## Оплата\nОплата доставки: другой фрагмент.",
        encoding="utf-8",
    )
    selected_sources = []

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            assert kind != "legacy"
            if planner_fallback:
                return httpx.Response(503, text="private-provider-marker")
            return planner_completion(("доставка private-query-marker",))
        if is_decision(json.loads(request.content)):
            return decision_completion(
                workflow="legacy_consultation" if kind == "legacy" else "knowledge_support",
                queries=("доставка",),
            )
        if kind == "legacy":
            return completion("private-reply-marker")
        body = json.loads(request.content)
        evidence = json.loads(body["messages"][1]["content"])["evidence"]
        assert len(evidence) > 1
        selected_sources.append(evidence[0])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "reply": "private-reply-marker",
                                    "kind": kind,
                                    "evidence_ids": [evidence[0]["evidence_id"]]
                                    if kind == "answer"
                                    else [],
                                }
                            )
                        },
                    }
                ]
            },
        )

    app = create_app(settings, transport=httpx.MockTransport(handler))
    traces, records = [], []

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app),
                base_url="http://testserver",
                headers={"Authorization": "Bearer synthetic-admin"},
            ) as client:
                await client.put(
                    "/admin/settings", json={"support_system_prompt": "private-prompt-marker"}
                )
                state = empty_test_state()
                state["lead"]["city"] = "private-lead-marker"
                for _ in range(2):
                    response = await client.post(
                        "/admin/test-chat/reply",
                        json={
                            "text": "private-message-marker "
                            + ("Нужен диван" if kind == "legacy" else "Доставка"),
                            "state": state,
                        },
                    )
                    assert response.status_code == 200
                    body = response.json()
                    traces.append(body["trace"])
                    state = body["state"]
                    assert "trace" not in state
                    assert all(set(item) == {"direction", "text"} for item in state["history"])
                    assert "query_planner_status" not in json.dumps(state)
            with open_database(settings.database_path, timeout=1) as db:
                for table in ("chats", "messages", "leads", "jobs", "api_calls"):
                    assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
                persisted = " ".join(db.iterdump())
                for field in (
                    "query_planner_status",
                    "routing_reasons",
                    "needs_clarification_noul",
                    "multiple_intents_noul",
                    "ambiguous_probability",
                ):
                    assert field not in persisted

    sink = logger.add(lambda message: records.append(message.record))
    try:
        asyncio.run(run())
    finally:
        logger.remove(sink)
    assert traces[0]["request_id"] != traces[1]["request_id"]
    expected_status = {
        "legacy": "success",
        "answer": "success",
        "clarification": "needs_clarification",
        "insufficient_information": "insufficient_evidence",
    }[kind]
    for trace in traces:
        assert trace["status"] == expected_status
        agents = ["legacy_consultation"] if kind == "legacy" else ["knowledge", "support"]
        assert trace["workflow_id"] == (
            "legacy_consultation" if kind == "legacy" else "knowledge_support"
        )
        assert [step["stage"] for step in trace["steps"]] == [
            "decision",
            "routing",
            *agents,
            "composition",
            "validation",
        ]
        assert trace["steps"][-3]["status"] == expected_status
        if kind == "legacy":
            assert all("query_planner_status" not in step for step in trace["steps"])
        else:
            assert trace["steps"][2] == {
                "stage": "knowledge",
                "status": "success",
                "query_planner_status": "original_text_fallback" if planner_fallback else "planned",
            }
        if kind == "answer":
            assert trace["sources"] == [
                {
                    "source": selected_sources[0]["source"],
                    "evidence_id": selected_sources[0]["evidence_id"],
                }
            ]
        else:
            assert trace["sources"] == []
        assert trace["context_sources"] == (["service.md"] if kind == "legacy" else [])
        events = [
            record for record in records if record["extra"].get("request_id") == trace["request_id"]
        ]
        assert [(event["extra"]["stage"], event["extra"]["status"]) for event in events] == [
            ("request", "started"),
            ("decision", "started"),
            ("decision", "success"),
            ("routing", "started"),
            ("routing", "success"),
            *[
                (stage, status)
                for stage in agents
                for status in ("started", expected_status if stage == agents[-1] else "success")
            ],
            ("composition", "started"),
            ("composition", "success"),
            ("validation", "started"),
            ("validation", "success"),
            ("request", expected_status),
        ]
        assert all(trace["request_id"] in event["message"] for event in events)
        assert all(event["exception"] is None for event in events)
    # The existing projection and logs stay content-free. The explicitly separate
    # sandbox projection intentionally contains queries and bounded evidence.
    content_free = [
        {key: value for key, value in trace.items() if key != "knowledge_support"}
        for trace in traces
    ]
    for trace_index, trace in enumerate(traces):
        if kind == "legacy":
            assert "knowledge_support" not in trace
        else:
            details = trace["knowledge_support"]
            assert set(details) == {"retrieval", "support"}
            assert len(details["retrieval"]["evidence"]) > 1
            assert "private-knowledge-marker" in json.dumps(details)
            assert details["retrieval"]["queries"] == (
                [
                    "private-message-marker Доставка",
                    *(["private-reply-marker"] if trace_index else []),
                ]
                if planner_fallback
                else ["доставка private-query-marker"]
            )
            assert details["support"]["kind"] == kind
            assert details["support"]["selected_evidence_ids"] == (
                [selected_sources[0]["evidence_id"]] if kind == "answer" else []
            )
            assert len(details["support"]["unused_evidence_ids"]) >= 1
    diagnostic_output = json.dumps(content_free) + str(
        [(record["message"], record["extra"]) for record in records]
    )
    for marker in ("message", "reply", "prompt", "knowledge", "lead", "key", "provider", "query"):
        assert f"private-{marker}-marker" not in diagnostic_output


@pytest.mark.parametrize("failure", ["provider", "format", "validator"])
def test_failed_test_chat_logs_request_and_stages_without_unvalidated_text(
    tmp_path, monkeypatch, failure
) -> None:
    settings = sandbox_settings(tmp_path, openrouter_api_key="synthetic-key")
    if failure == "validator":
        original = ResponseComposer.compose
        monkeypatch.setattr(
            ResponseComposer,
            "compose",
            lambda self, steps: replace(original(self, steps), text="private-invalid-text"),
        )

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        if is_decision(json.loads(request.content)):
            return decision_completion(workflow="legacy_consultation")
        if failure == "provider":
            return httpx.Response(503, text="private-provider-body")
        if failure == "format":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": "private-malformed-reply"}}
                    ]
                },
            )
        return completion("private-reply-text")

    app = create_app(settings, transport=httpx.MockTransport(handler))
    records = []

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://testserver"
            ) as client:
                response = await client.post(
                    "/admin/test-chat/reply",
                    headers={"Authorization": "Bearer synthetic-admin"},
                    json={"text": "private-client-text", "state": empty_test_state()},
                )
                assert response.status_code == 409 and "reply" not in response.json()
                assert "trace" not in response.json()

    sink = logger.add(lambda message: records.append(message.record))
    try:
        asyncio.run(run())
    finally:
        logger.remove(sink)
    events = [record["extra"] for record in records if "request_id" in record["extra"]]
    assert len({event["request_id"] for event in events}) == 1
    assert events[-1]["stage"] == "request" and events[-1]["status"] == "failed"
    assert any(event["stage"] == "validation" and event["status"] == "failed" for event in events)
    if failure != "validator":
        assert any(
            event["stage"] == "legacy_consultation" and event["status"] == "failed"
            for event in events
        )
    assert "private-" not in str([(record["message"], record["extra"]) for record in records])
    assert all(record["exception"] is None for record in records)
