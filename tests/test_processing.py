"""End-to-end queue behavior with temporary SQLite and mocked HTTP only."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from ai_consultant_bot.admin import set_pause
from ai_consultant_bot.ai_core.responses import ResponseComposer
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.umnico import ingest_event
from ai_consultant_bot.events import parse_event
from ai_consultant_bot.knowledge import KnowledgeBase
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.processing import generate_suggestion, process_next_job
from ai_consultant_bot.storage import (
    Lead,
    initialize_database,
    open_database,
    recover_interrupted_jobs,
    save_chat,
    save_lead,
    set_setting,
    store_event,
)
from ai_consultant_bot.umnico import UmnicoClient


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    settings = Settings(
        database_path=tmp_path / "test.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
        openrouter_api_key="synthetic-openrouter",
        umnico_api_key="synthetic-umnico",
        umnico_user_id="15",
    )
    with open_database(settings.database_path, timeout=1) as connection:
        initialize_database(connection, settings)
    return settings


def event(
    message_id: str = "new", text: str = "Нужен диван, я Анна, Минск", source: str = "message"
) -> dict:
    return {
        "type": "message.incoming",
        "accountId": 123,
        "leadId": 456,
        "message": {
            "messageId": message_id,
            "datetime": "2026-11-20T10:00:00Z",
            "incoming": True,
            "sa": {"id": 88},
            "source": {"id": "source", "realId": 255, "type": source},
            "message": {"text": text},
        },
    }


def rows(settings: Settings, table: str) -> list[dict]:
    assert table in {"jobs", "leads", "chats", "api_calls", "outgoing_attempts"}
    with open_database(settings.database_path, timeout=1) as connection:
        return [dict(row) for row in connection.execute(f"SELECT * FROM {table}").fetchall()]


def completion(
    reply: str = "Здравствуйте! Какие размеры дивана вам нужны?", **lead: object
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"reply": reply, "lead": lead})},
                }
            ]
        },
    )


async def process(settings: Settings, handler, knowledge: KnowledgeBase | None = None) -> bool:
    if knowledge is None:
        knowledge = KnowledgeBase(settings)
        knowledge.reload()
    async with (
        OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as router,
        UmnicoClient(settings, transport=httpx.MockTransport(handler)) as umnico,
    ):
        return await process_next_job(settings, knowledge, router, umnico)


async def suggest(settings: Settings, handler, knowledge: KnowledgeBase | None = None) -> str:
    if knowledge is None:
        knowledge = KnowledgeBase(settings)
        knowledge.reload()
    async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as router:
        return await generate_suggestion(settings, knowledge, router, 1)


def activate(settings: Settings) -> None:
    with open_database(settings.database_path, timeout=1) as connection, connection:
        save_chat(connection, parse_event(event()).chat)
    set_pause(settings, 1, False)


@pytest.mark.parametrize("source", ["message", "comment"])
def test_paused_incoming_and_pause_never_generate(settings: Settings, source: str) -> None:
    ingest_event(settings, event(source=source))
    set_pause(settings, 1, False)
    ingest_event(settings, event("active", source=source))
    set_pause(settings, 1, True)
    ingest_event(settings, event("paused", source=source))
    assert not asyncio.run(process(settings, lambda request: pytest.fail("No background request")))
    assert not rows(settings, "leads") and not rows(settings, "outgoing_attempts")


@pytest.mark.parametrize(
    "phone,expected,reply",
    [
        ("29 491 19 11", "+375294911911", "Спасибо!"),
        ("+44 20 8366 1177", "+442083661177", "Спасибо!"),
        ("123", None, "Укажите полный номер с кодом страны, пожалуйста."),
        ("+375294911911 доб. 123", None, "Укажите основной номер без добавочного, пожалуйста."),
    ],
)
def test_production_queue_uses_same_phone_rules(settings, phone, expected, reply):
    activate(settings)
    ingest_event(settings, event(text=f"Анна, Минск, телефон {phone}"))

    def handler(request):
        if request.url.host == "openrouter.ai":
            return completion("Спасибо!", name="Анна", city="Минск", phone=phone)
        assert json.loads(request.content)["message"]["text"] == reply
        return httpx.Response(200, json=[{"messageId": "sent-phone-test"}])

    assert asyncio.run(process(settings, handler))
    lead = rows(settings, "leads")[0]
    assert lead["name"] == "Анна" and lead["city"] == "Минск"
    assert lead["phone"] == expected
    assert rows(settings, "outgoing_attempts")[0]["text"] == reply


@pytest.mark.parametrize("change", ["incoming", "activate", "manual"])
def test_requested_suggestion_rejects_changed_conversation(settings: Settings, change: str) -> None:
    ingest_event(settings, event())

    def handler(request):
        if change == "activate":
            set_pause(settings, 1, False)
        else:
            newer = event("newer", "Уточнение")
            if change == "manual":
                newer["type"] = "message.outgoing"
                newer["message"]["incoming"] = False
            ingest_event(settings, newer)
        return completion(name="Анна")

    with pytest.raises(APIError):
        asyncio.run(suggest(settings, handler))
    assert not rows(settings, "leads") and not rows(settings, "outgoing_attempts")


@pytest.mark.parametrize("knowledge_state", ["missing", "empty", "unrelated"])
def test_model_reply_and_partial_lead_with_any_knowledge_state(
    settings: Settings, knowledge_state: str
) -> None:
    if knowledge_state != "missing":
        settings.knowledge_base_path.mkdir()
    if knowledge_state == "unrelated":
        (settings.knowledge_base_path / "care.txt").write_text(
            "Уход: сухая чистка.", encoding="utf-8"
        )
    ingest_event(settings, event())
    with open_database(settings.database_path, timeout=1) as connection, connection:
        save_lead(connection, 1, Lead(phone="+375290000000"))
        set_setting(connection, "model", "chosen/model")
    calls = []
    reply = "Анна, здравствуйте! Какие размеры дивана и бюджет вы рассматриваете?"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        body = json.loads(request.content)
        calls.append(body)
        assert body["model"] == "chosen/model"
        knowledge = json.loads(body["messages"][1]["content"])["knowledge"]
        assert knowledge == (
            [{"source": "care.txt", "text": "Уход: сухая чистка."}]
            if knowledge_state == "unrelated"
            else []
        )
        payload = json.loads(body["messages"][2]["content"])
        assert payload["known_lead"]["phone"] == "+375290000000"
        return completion(reply, name="Анна", city="Минск", furniture_type="диван", phone=None)

    assert asyncio.run(suggest(settings, handler)) == reply
    assert ingest_event(settings, event()) == "duplicate"
    assert len(calls) == 1
    lead = rows(settings, "leads")[0]
    assert lead["name"] == "Анна" and lead["city"] == "Минск"
    assert lead["phone"] == "+375290000000" and lead["budget"] is None
    assert not rows(settings, "jobs")
    assert rows(settings, "outgoing_attempts") == []
    assert rows(settings, "api_calls")[0]["service"] == "openrouter"


def test_knowledge_and_imported_history_are_context_only(settings: Settings) -> None:
    ingest_event(settings, event())
    old = event("old", "Мой бюджет 2000")
    old["message"]["datetime"] = "2026-11-19T10:00:00Z"
    with open_database(settings.database_path, timeout=1) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        store_event(connection, parse_event(old), imported=True)
    settings.knowledge_base_path.mkdir()
    (settings.knowledge_base_path / "sofa.md").write_text("Диван Альфа: велюр.", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        data = json.loads(messages[2]["content"])
        assert data["history"][0]["text"] == "Мой бюджет 2000"
        assert json.loads(messages[1]["content"])["knowledge"][0]["text"] == "Диван Альфа: велюр."
        return completion("У дивана Альфа обивка велюр.", budget="2000")

    asyncio.run(suggest(settings, handler))
    assert not rows(settings, "jobs")
    assert rows(settings, "leads")[0]["budget"] == "2000"


def test_entire_knowledge_reaches_model_without_keyword_matches(settings: Settings) -> None:
    ingest_event(settings, event(text="Здравствуйте"))
    settings.knowledge_base_path.mkdir()
    documents = []
    for index in range(6):
        text = f"# Раздел {index}\n" + "Материалы и условия.\n" * 100 + f"КОНЕЦ {index}"
        source = f"section-{index}.md"
        (settings.knowledge_base_path / source).write_bytes(text.encode("utf-8"))
        documents.append({"source": source, "text": text})

    def handler(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        assert json.loads(messages[1]["content"]) == {"knowledge": documents}
        assert json.loads(messages[2]["content"])["history"][-1]["text"] == "Здравствуйте"
        return completion()

    assert asyncio.run(suggest(settings, handler))
    assert not rows(settings, "jobs")


@pytest.mark.parametrize("outcome", ["sent", "unknown", "failed"])
def test_auto_send_no_pause_and_no_retry(settings: Settings, outcome: str) -> None:
    activate(settings)
    ingest_event(settings, event("initial"))
    set_pause(settings, 1, False)
    ingest_event(settings, event())
    calls = []
    reply = "Анна, какие размеры дивана вам подойдут?"

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("chat/completions"):
            return completion(reply, furniture_type="диван")
        assert request.url.path == "/v2/messaging/456/messages"
        assert json.loads(request.content)["customId"] == "consultation:2"
        assert json.loads(request.content)["message"]["text"] == reply
        if outcome == "unknown":
            raise httpx.ReadTimeout("private-timeout", request=request)
        return httpx.Response(400 if outcome == "failed" else 200, json=[{"messageId": "sent"}])

    asyncio.run(process(settings, handler))
    assert not asyncio.run(process(settings, handler))
    assert rows(settings, "chats")[0]["paused"] == 0
    assert rows(settings, "jobs")[-1]["status"] == ("unknown" if outcome == "unknown" else "done")
    assert len(calls) == 2
    if outcome == "unknown":
        receipt = event("sent", reply)
        receipt["type"] = "message.outgoing"
        receipt["message"].update(incoming=False, customId="consultation:2")
        ingest_event(settings, receipt)
        assert rows(settings, "jobs")[0]["status"] == "done"


def test_comment_uses_direct_history_and_lead_without_auto_sending(settings: Settings) -> None:
    ingest_event(settings, event("direct", "Я Анна, нужен диван"))
    with open_database(settings.database_path, timeout=1) as connection, connection:
        connection.execute("UPDATE jobs SET status = 'done'")
        save_lead(connection, 1, Lead(name="Анна", city="Минск"))
    ingest_event(settings, event("comment", "А этот подойдёт?", source="comment"))

    def handler(request):
        assert request.url.path.endswith("chat/completions")
        content = json.loads(json.loads(request.content)["messages"][2]["content"])
        assert [item["text"] for item in content["history"]] == [
            "Я Анна, нужен диван",
            "А этот подойдёт?",
        ]
        assert content["known_lead"]["name"] == "Анна"
        assert content["known_lead"]["city"] == "Минск"
        return completion()

    asyncio.run(suggest(settings, handler))
    assert not rows(settings, "outgoing_attempts")


def test_comment_during_direct_generation_invalidates_old_reply(settings: Settings) -> None:
    activate(settings)
    ingest_event(settings, event())

    def handler(request):
        assert request.url.path.endswith("chat/completions")
        ingest_event(settings, event("comment", "Уточнение", source="comment"))
        return completion()

    asyncio.run(process(settings, handler))
    assert not rows(settings, "outgoing_attempts")
    assert [row["status"] for row in rows(settings, "jobs")] == ["done", "pending"]


@pytest.mark.parametrize("change", ["incoming", "pause"])
def test_changes_during_generation_prevent_stale_save(settings: Settings, change: str) -> None:
    activate(settings)
    ingest_event(settings, event())
    if change == "pause":
        set_pause(settings, 1, False)
        ingest_event(settings, event("active"))

    def handler(request):
        assert request.url.path.endswith("chat/completions")
        if change == "incoming":
            ingest_event(settings, event("newer", "Нужна кровать"))
        else:
            set_pause(settings, 1, change == "pause")
        return completion(name="Анна")

    asyncio.run(process(settings, handler))
    assert not rows(settings, "outgoing_attempts")
    assert rows(settings, "leads") == []
    if change == "pause":
        assert not asyncio.run(process(settings, lambda request: pytest.fail("Paused")))


@pytest.mark.parametrize("error", ["json", "lead", "http", "cancel"])
def test_generation_errors_do_not_save_lead_or_suggestion(settings: Settings, error: str) -> None:
    activate(settings)
    ingest_event(settings, event())

    def handler(request: httpx.Request) -> httpx.Response:
        if error == "cancel":
            raise asyncio.CancelledError
        if error == "json":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "not JSON"},
                        }
                    ]
                },
            )
        if error == "lead":
            return completion(city="Москва")
        return httpx.Response(500, text="private-body")

    with pytest.raises(asyncio.CancelledError if error == "cancel" else APIError):
        asyncio.run(process(settings, handler))
    assert rows(settings, "jobs")[0]["status"] == ("pending" if error == "cancel" else "failed")
    assert rows(settings, "leads") == []
    assert rows(settings, "api_calls")[0]["error_code"]
    calls = rows(settings, "api_calls")
    assert len(calls) == 1
    assert calls[0]["status_code"] == (
        200 if error in {"json", "lead"} else 500 if error == "http" else None
    )


@pytest.mark.parametrize("entry", ["job", "suggestion"])
def test_final_validator_failure_prevents_saving_and_sending(settings, monkeypatch, entry) -> None:
    if entry == "job":
        activate(settings)
    ingest_event(settings, event())
    original = ResponseComposer.compose

    def compose(self, result):
        response = original(self, result)
        text = "x" * (settings.consultation_reply_max_chars + 1)
        return replace(response, text=text, consultation=replace(response.consultation, reply=text))

    monkeypatch.setattr(ResponseComposer, "compose", compose)
    requests = []

    def handler(request):
        requests.append(request.url.path)
        assert request.url.path.endswith("chat/completions")
        return completion(name="Анна")

    with pytest.raises(APIError, match="invalid_composed_response"):
        asyncio.run(process(settings, handler) if entry == "job" else suggest(settings, handler))
    assert len(requests) == 1
    assert rows(settings, "leads") == rows(settings, "outgoing_attempts") == []
    calls = rows(settings, "api_calls")
    assert len(calls) == 1 and calls[0]["status_code"] == 200
    assert calls[0]["error_code"] == "invalid_composed_response"
    if entry == "job":
        assert rows(settings, "jobs")[0]["status"] == "failed"


@pytest.mark.parametrize("state", [None, "sent", "unknown", "failed"])
def test_restart_retries_generation_but_never_uncertain_send(
    settings: Settings, state: str | None
) -> None:
    activate(settings)
    ingest_event(settings, event())
    with open_database(settings.database_path, timeout=1) as connection, connection:
        connection.execute("UPDATE jobs SET status = 'processing'")
        if state:
            connection.execute(
                "INSERT INTO outgoing_attempts(request_id, chat_id, text, status) VALUES (?, 1, 'text', ?)",
                ("consultation:1", state),
            )
        assert recover_interrupted_jobs(connection) == 1
    expected = "pending" if state is None else "unknown" if state == "unknown" else "done"
    assert rows(settings, "jobs")[0]["status"] == expected


def test_new_message_during_route_lookup_blocks_stale_auto_send(settings: Settings) -> None:
    activate(settings)
    incoming = event()
    incoming["message"]["source"].pop("realId")
    initial = event("initial")
    initial["message"]["source"].pop("realId")
    ingest_event(settings, initial)
    set_pause(settings, 1, False)
    ingest_event(settings, incoming)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("chat/completions"):
            return completion()
        assert request.method == "GET" and request.url.path.endswith("/threads")
        ingest_event(settings, event("newer"))
        return httpx.Response(
            200, json=[{"id": "source", "type": "message", "saId": 88, "realId": 255}]
        )

    asyncio.run(process(settings, handler))
    assert not rows(settings, "outgoing_attempts")


def test_trigger_is_retained_in_bounded_history(settings: Settings) -> None:
    settings = replace(settings, history_context_messages=1, history_context_chars=12)
    ingest_event(settings, event(text="Диван Минск"))
    future = event("imported", "long imported message that must not replace the trigger")
    future["message"]["datetime"] = "2026-11-21T10:00:00Z"
    with open_database(settings.database_path, timeout=1) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        store_event(connection, parse_event(future), imported=True)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(json.loads(request.content)["messages"][2]["content"])
        assert payload["history"] == [{"direction": "incoming", "text": "Диван Минск"}]
        return completion(city="Минск")

    asyncio.run(suggest(settings, handler))


def test_comment_post_and_knowledge_are_not_lead_evidence(settings: Settings) -> None:
    comment = event(text="Расскажите подробнее", source="comment")
    comment["message"]["preview"] = {"description": "Диван Альфа", "owner": "shop"}
    ingest_event(settings, comment)
    settings.knowledge_base_path.mkdir()
    (settings.knowledge_base_path / "sofas.txt").write_text("Диван Альфа: велюр.", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        data = json.loads(messages[2]["content"])
        assert json.loads(messages[1]["content"])["knowledge"][0]["text"] == "Диван Альфа: велюр."
        assert data["post"]["post_description"] == "Диван Альфа"
        return completion("Диван Альфа в велюре.", furniture_type="диван")

    with pytest.raises(APIError, match="invalid_consultation_response"):
        asyncio.run(suggest(settings, handler))
    assert not rows(settings, "leads")


def test_cancelled_auto_send_remains_unknown(settings: Settings) -> None:
    activate(settings)
    ingest_event(settings, event("initial"))
    set_pause(settings, 1, False)
    ingest_event(settings, event())

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("chat/completions"):
            return completion()
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(process(settings, handler))
    assert rows(settings, "jobs")[-1]["status"] == "unknown"
    assert rows(settings, "outgoing_attempts")[0]["status"] == "unknown"


def test_activation_discards_queued_work_until_next_incoming(settings: Settings) -> None:
    ingest_event(settings, event())
    set_pause(settings, 1, False)
    assert not asyncio.run(
        process(settings, lambda request: pytest.fail("Activation must not send"))
    )
    # Active comments still extract a lead, but never send or expose a suggestion.
    ingest_event(settings, event("comment", source="comment"))
    asyncio.run(process(settings, lambda request: completion(name="Анна")))
    assert not rows(settings, "outgoing_attempts")
    assert rows(settings, "leads")[0]["name"] == "Анна"


def test_external_manager_reply_cancels_generation(settings: Settings) -> None:
    activate(settings)
    ingest_event(settings, event())

    def handler(request):
        outgoing = event("manager", "Ответ из Umnico")
        outgoing["type"] = "message.outgoing"
        outgoing["message"]["incoming"] = False
        ingest_event(settings, outgoing)
        return completion("Запоздавший текст")

    asyncio.run(process(settings, handler))
    assert not rows(settings, "leads")
    assert rows(settings, "chats")[0]["paused"] == 1
    assert not asyncio.run(process(settings, lambda request: pytest.fail("No unanswered input")))


def test_payment_memory_survives_bounded_history(settings: Settings) -> None:
    settings = replace(settings, history_context_messages=1)
    previous = event("old-offer", "Можно рассмотреть рассрочку.")
    previous["type"] = "message.outgoing"
    previous["message"]["incoming"] = False
    ingest_event(settings, previous)
    ingest_event(settings, event("new-incoming", "Всё ещё дорого"))

    def handler(request):
        payload = json.loads(json.loads(request.content)["messages"][2]["content"])
        assert payload["history"] == [{"direction": "incoming", "text": "Всё ещё дорого"}]
        assert payload["dialogue_state"]["payment_options_mentioned"] is True
        return completion("Какой бюджет вы рассматриваете?")

    asyncio.run(suggest(settings, handler))


def test_characteristics_and_retraction_flow_through_processing(settings: Settings) -> None:
    ingest_event(settings, event("first", "угловой диван"))
    asyncio.run(suggest(settings, lambda request: completion(furniture_type="угловой диван")))
    with open_database(settings.database_path, timeout=1) as connection, connection:
        save_lead(connection, 1, Lead(phone="old"))
    ingest_event(settings, event("second", "для ежедневного сна. Не используйте старый номер"))

    def handler(request):
        return completion(
            "Какой размер нужен?",
            furniture_type={"append": ["для ежедневного сна"]},
            phone={"clear": "Не используйте старый номер"},
        )

    asyncio.run(suggest(settings, handler))
    lead = rows(settings, "leads")[0]
    assert lead["furniture_type"] == "угловой диван; для ежедневного сна"
    assert lead["phone"] is None


def test_stale_retraction_cannot_clear_a_lead(settings: Settings) -> None:
    ingest_event(settings, event(text="Не используйте старый номер"))
    with open_database(settings.database_path, timeout=1) as connection, connection:
        save_lead(connection, 1, Lead(phone="old"))

    def handler(request):
        ingest_event(settings, event("newer", "Оставьте прежний номер"))
        return completion("Хорошо.", phone={"clear": "Не используйте старый номер"})

    with pytest.raises(APIError, match="consultation_superseded"):
        asyncio.run(suggest(settings, handler))
    assert rows(settings, "leads")[0]["phone"] == "old"


def test_overlong_model_reply_is_not_saved_or_sent(settings: Settings) -> None:
    ingest_event(settings, event())
    with pytest.raises(APIError, match="invalid_consultation_response"):
        asyncio.run(suggest(settings, lambda request: completion("я" * 451, name="Анна")))
    assert not rows(settings, "leads")
    assert not rows(settings, "outgoing_attempts")
