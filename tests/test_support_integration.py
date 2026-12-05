"""Support settings, session identity and API isolation with temporary SQLite."""

import asyncio
import json
from dataclasses import replace

import httpx
import pytest
from loguru import logger

from ai_consultant_bot import model_sandbox
from ai_consultant_bot.admin import list_chats, read_settings
from ai_consultant_bot.ai_core.responses import ResponseComposer
from ai_consultant_bot.ai_core.support import (
    DEFAULT_SUPPORT_SYSTEM_PROMPT,
    SUPPORT_PROMPT_MAX_CHARS,
)
from ai_consultant_bot.ai_core.text_workflow import create_text_orchestrator
from ai_consultant_bot.config import Settings
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_sandbox_panel import empty_test_state
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import (
    ChatKey,
    initialize_database,
    load_consultation_context,
    open_database,
    save_chat,
    save_message,
)
from ai_consultant_bot.web import create_app
from tests.decision_fixtures import (
    decision_completion,
    is_decision,
    is_query_planner,
    planner_completion,
)
from tests.delivery_fixtures import DELIVERY_CASES, DELIVERY_DOCUMENTS, TARIFF_REPLY

HEADERS = {"Authorization": "Bearer synthetic-admin"}


def completion(data):
    return httpx.Response(
        200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}]}
    )


def settings_for(tmp_path):
    return Settings(
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
        admin_token="synthetic-admin",
        openrouter_api_key="synthetic-key",
    )


def assert_no_customer_data(settings):
    with open_database(settings.database_path, timeout=1) as db:
        for table in ("chats", "messages", "leads", "jobs", "outgoing_attempts", "api_calls"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


@pytest.mark.parametrize("case", DELIVERY_CASES, ids=lambda c: c.case_id)
def test_admin_delivery_diagnostics_do_not_enter_sqlite_history_or_logs(tmp_path, case):
    settings = settings_for(tmp_path)
    settings.knowledge_base_path.mkdir()
    for document in DELIVERY_DOCUMENTS:
        (settings.knowledge_base_path / document.source).write_text(document.text, encoding="utf-8")
    records, retrieval_payloads, support_contexts = [], [], []

    def handler(request):
        body = json.loads(request.content)
        if is_decision(body):
            return decision_completion()
        if is_query_planner(body):
            return planner_completion(case.queries)
        context = json.loads(body["messages"][1]["content"])
        support_contexts.append(context)
        retrieval_payloads.append(context["evidence"])
        return completion(
            {
                "reply": case.reply,
                "kind": "answer",
                "evidence_ids": [
                    next(
                        item["evidence_id"]
                        for item in context["evidence"]
                        if item["text"].startswith(section + "\n")
                    )
                    for section in case.used_sections
                ],
            }
        )

    async def run():
        app = create_app(settings, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://testserver"
            ) as client:
                state = empty_test_state()
                body = {"text": case.message, "state": state}
                assert (await client.post("/admin/test-chat/reply", json=body)).status_code == 401
                if case.case_id == "K05":
                    previous = await client.post(
                        "/admin/test-chat/reply",
                        headers=HEADERS,
                        json={"text": "Сколько стоит доставка дивана в Минск?", "state": state},
                    )
                    assert previous.status_code == 200
                    assert previous.json()["reply"] == TARIFF_REPLY
                    state = previous.json()["state"]
                response = await client.post(
                    "/admin/test-chat/reply",
                    headers=HEADERS,
                    json={"text": case.message, "state": state},
                )
                assert response.status_code == 200
                data = response.json()
                assert data["reply"] == case.reply
                trace = data["trace"]
                details = trace["knowledge_support"]
                assert set(details["retrieval"]) == {"queries", "planner_status", "evidence"}
                assert details["retrieval"]["queries"] == list(case.queries)
                assert details["retrieval"]["planner_status"] == "planned"
                assert details["retrieval"]["evidence"] == retrieval_payloads[-1]
                selected = details["support"]["selected_evidence_ids"]
                unused = details["support"]["unused_evidence_ids"]
                assert set(selected).isdisjoint(unused)
                assert set(selected) | set(unused) == {
                    item["evidence_id"] for item in retrieval_payloads[-1]
                }
                assert {item["evidence_id"] for item in trace["sources"]} == set(selected)
                assert len(selected) == len(case.used_sections)
                assert unused
                assert "knowledge_support" not in json.dumps(data["state"])
                assert "evidence_id" not in json.dumps(data["state"])
                assert all(set(item) == {"direction", "text"} for item in data["state"]["history"])
                if case.case_id == "K05":
                    # The browser returns the previous state; Support receives both
                    # turns unchanged, including the subject of the short follow-up.
                    assert support_contexts[-1]["history"] == [
                        *state["history"],
                        {"direction": "incoming", "text": case.message},
                    ]
                    assert len(support_contexts) == 2
                    assert len(state["history"]) == 2
                    assert any("2500 BYN" in item["text"] for item in retrieval_payloads[-1])
            with open_database(settings.database_path, timeout=1) as db:
                dump = " ".join(db.iterdump())
                for query in case.queries:
                    assert query not in dump
                assert "kb_" not in dump and "3,50" not in dump
        assert_no_customer_data(settings)

    sink = logger.add(lambda message: records.append(message.record))
    try:
        asyncio.run(run())
    finally:
        logger.remove(sink)
    logs = str([(item["message"], item["extra"]) for item in records])
    for query in case.queries:
        assert query not in logs
    assert case.reply not in logs
    assert "3,50" not in logs and "611-84-22" not in logs and "kb_" not in logs


def test_support_prompt_applies_without_restart_and_persists_with_session_state(tmp_path):
    settings = settings_for(tmp_path)
    settings.knowledge_base_path.mkdir()
    (settings.knowledge_base_path / "facts.md").write_text(
        "## Доставка\nУсловия доставки согласовываются отдельно.", encoding="utf-8"
    )
    payloads, logs = [], []

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        assert request.url.host == "openrouter.ai"
        body = json.loads(request.content)
        if is_decision(body):
            return decision_completion()
        payloads.append(body)
        context = json.loads(body["messages"][1]["content"])
        return completion(
            {
                "reply": "Условия доставки согласовываются отдельно.",
                "kind": "answer",
                "evidence_ids": [context["evidence"][0]["evidence_id"]],
            }
        )

    async def run():
        app = create_app(settings, transport=httpx.MockTransport(handler))
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://testserver", headers=HEADERS
            ) as client:
                saved = (await client.get("/admin/settings")).json()
                assert saved["support_system_prompt"] == DEFAULT_SUPPORT_SYSTEM_PROMPT
                initial = empty_test_state()
                initial["lead"]["city"] = "Синтетический город"
                response_state = initial
                for index in range(2):
                    prompt = f"Синтетическая закрытая инструкция {index}"
                    response = await client.put(
                        "/admin/settings",
                        json={"model": "selected/model", "support_system_prompt": prompt},
                    )
                    assert response.status_code == 200
                    state = response_state
                    response = await client.post(
                        "/admin/test-chat/reply",
                        json={"text": "Какие условия доставки?", "state": state},
                    )
                    assert response.status_code == 200
                    response_state = response.json()["state"]
                    assert response_state["session_id"] == initial["session_id"]
                    assert response_state["conversation_id"] == initial["conversation_id"]
                    assert response_state["session_generation"] == 0
                    assert response_state["lead"] == initial["lead"]
                    assert payloads[-1]["model"] == "selected/model"
                    assert payloads[-1]["messages"][0]["content"].startswith(prompt)
                assert len(json.loads(payloads[1]["messages"][1]["content"])["history"]) == 3
        restarted = create_app(settings, transport=httpx.MockTransport(handler))
        async with restarted.router.lifespan_context(restarted):
            assert (
                read_settings(settings)["support_system_prompt"]
                == "Синтетическая закрытая инструкция 1"
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(restarted),
                base_url="http://testserver",
                headers=HEADERS,
            ) as client:
                fresh = empty_test_state()
                response = await client.post(
                    "/admin/test-chat/reply",
                    json={"text": "Какие условия доставки?", "state": fresh},
                )
                assert response.status_code == 200
                assert response.json()["state"]["session_id"] != initial["session_id"]
                context = json.loads(payloads[-1]["messages"][1]["content"])
                assert len(context["history"]) == 1
                assert context["state"]["lead"]["city"] is None
        assert_no_customer_data(settings)

    sink = logger.add(lambda message: logs.append(str(message)))
    try:
        asyncio.run(run())
    finally:
        logger.remove(sink)
    assert "Синтетическая закрытая инструкция" not in "".join(logs)
    assert "Синтетический город" not in "".join(logs)
    assert len(payloads) == 3


@pytest.mark.parametrize("prompt", ["", " \n", "x" * (SUPPORT_PROMPT_MAX_CHARS + 1), None, 123])
def test_invalid_prompt_does_not_save_other_settings(tmp_path, prompt):
    settings = settings_for(tmp_path)
    app = create_app(settings, transport=httpx.MockTransport(lambda _: pytest.fail("Network")))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://testserver", headers=HEADERS
            ) as client:
                before = (await client.get("/admin/settings")).json()
                response = await client.put(
                    "/admin/settings",
                    json={"model": "other/model", "support_system_prompt": prompt},
                )
                assert response.status_code == 400
                assert (await client.get("/admin/settings")).json() == before

    asyncio.run(run())


@pytest.mark.parametrize("invalid_composition", [False, True])
def test_unvalidated_support_answer_never_leaves_admin_endpoint(
    tmp_path, monkeypatch, invalid_composition
):
    settings = settings_for(tmp_path)
    original = ResponseComposer.compose
    if invalid_composition:

        def compose(self, results):
            return replace(original(self, results), text="Непроверенный ответ")

        monkeypatch.setattr(ResponseComposer, "compose", compose)

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        if is_decision(json.loads(request.content)):
            return decision_completion(queries=("гарантия",))
        if invalid_composition:
            return completion(
                {
                    "reply": "Данных недостаточно.",
                    "kind": "insufficient_information",
                    "evidence_ids": [],
                }
            )
        return completion(
            {"reply": "Выдуманный факт", "kind": "answer", "evidence_ids": ["not-found"]}
        )

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://testserver", headers=HEADERS
            ) as client:
                initial = empty_test_state()
                response = await client.post(
                    "/admin/test-chat/reply", json={"text": "Какая гарантия?", "state": initial}
                )
                assert response.status_code == 409
                assert "reply" not in response.json() and "Выдуманный" not in response.text
                assert initial["history"] == []
        assert_no_customer_data(settings)

    asyncio.run(run())


@pytest.mark.parametrize("field", ["connector_id", "account_id", "lead_id", "integration_id"])
def test_conversation_identity_matches_grouping_and_separates_connections(tmp_path, field):
    settings = settings_for(tmp_path)
    key = ChatKey("account", "lead", "integration", "message", "direct", "umnico")
    with open_database(settings.database_path, timeout=1) as db:
        initialize_database(db, settings)
        with db:
            direct = save_chat(db, key)
            comment = save_chat(db, replace(key, source_type="comment", source_id="comment"))
            other = save_chat(db, replace(key, **{field: "other"}))
            contexts = []
            for chat_id in (direct, comment, other):
                save_message(
                    db,
                    chat_id=chat_id,
                    external_id="message",
                    direction="incoming",
                    text="Привет",
                    occurred_at="2026-12-04T10:00:00Z",
                )
                message_id = db.execute("SELECT MAX(id) FROM messages").fetchone()[0]
                contexts.append(
                    load_consultation_context(
                        db, {"chat_id": chat_id, "message_id": message_id}, settings
                    )
                )
        assert (
            contexts[0]["conversation_id"]
            == contexts[1]["conversation_id"]
            == f"conversation:{direct}"
        )
        assert contexts[2]["conversation_id"] != contexts[0]["conversation_id"]
    assert list_chats(settings)["total"] == 2


def test_shared_text_orchestrator_keeps_concurrent_session_evidence_isolated(tmp_path):
    async def run():
        started = 0
        both_started = asyncio.Event()
        contexts = []

        async def handler(request):
            if is_query_planner(json.loads(request.content)):
                return planner_completion()
            nonlocal started
            if is_decision(json.loads(request.content)):
                return decision_completion(queries=("гарантия",))
            context = json.loads(json.loads(request.content)["messages"][1]["content"])
            contexts.append(context)
            started += 1
            if started == 2:
                both_started.set()
            await both_started.wait()
            item = context["evidence"][0]
            return completion(
                {"reply": item["text"], "kind": "answer", "evidence_ids": [item["evidence_id"]]}
            )

        settings = settings_for(tmp_path)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            core = create_text_orchestrator(settings, client)
            requests = [
                model_sandbox.build_legacy_request(
                    history=[{"direction": "incoming", "text": "Какая гарантия?"}],
                    lead=model_sandbox.Lead(),
                    post={},
                    source_type="message",
                    model="selected/model",
                    knowledge=[KnowledgeDocument(f"{name}.md", f"Гарантия {name}")],
                    conversation_id=name,
                    session_id=name,
                )
                for name in ("first", "second")
            ]
            results = await asyncio.wait_for(
                asyncio.gather(*(core.run(request) for request in requests)), 5
            )
        assert [result.session_id for result in results] == ["first", "second"]
        assert [result.evidence[0].source for result in results] == ["first.md", "second.md"]
        assert results[0].output.evidence_ids != results[1].output.evidence_ids
        assert all(len(context["evidence"]) == 1 for context in contexts)

    asyncio.run(run())


def test_cli_service_message_uses_text_workflow_without_database(tmp_path, monkeypatch, capsys):
    path = tmp_path / "model.env"
    path.write_text(
        "OPENROUTER_API_KEY=synthetic-key\nMODEL_TEST_MODEL=cli/model\n", encoding="utf-8"
    )
    calls = []

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        payload = json.loads(request.content)
        if is_decision(payload):
            return decision_completion(queries=("гарантия",))
        calls.append(payload)
        assert payload["model"] == "cli/model"
        context = json.loads(payload["messages"][1]["content"])
        assert context["evidence"] == []
        return completion(
            {
                "reply": "Данных о гарантии нет.",
                "kind": "insufficient_information",
                "evidence_ids": [],
            }
        )

    monkeypatch.setattr(
        model_sandbox,
        "OpenRouterClient",
        lambda settings: OpenRouterClient(settings, transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(
        "sys.argv", ["model_sandbox", "--env-file", str(path), "--message", "Какая гарантия?"]
    )
    assert model_sandbox.main() == 0
    assert "Лейла: Данных о гарантии нет." in capsys.readouterr().out
    assert len(calls) == 1 and list(tmp_path.iterdir()) == [path]
