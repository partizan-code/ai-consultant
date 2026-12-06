"""Headless Streamlit actions with synthetic data and a fully substituted backend."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from streamlit.runtime.scriptrunner_utils.script_requests import ScriptRequests
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import parse_tree_from_messages
from streamlit.testing.v1.local_script_runner import LocalScriptRunner

from ai_consultant_bot.config import Settings
from ai_consultant_bot.panel import format_message_time
from ai_consultant_bot.panel_client import PanelError, admin_request
from ai_consultant_bot.panel_startup import main


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    state = SimpleNamespace(
        settings={"model": "chosen/model"},
        connectors=[],
        paused=True,
        suggestion_text="Ответ",
        suggestion_failure=False,
        attempts=[],
        calls=[],
        comment=False,
        reply_chat_id=None,
        failure=False,
        outcome="sent",
        lose_send_response=False,
        status={"calls": [], "last_error": None, "jobs": {}, "worker_enabled": False},
        messages=[],
        phone=None,
        chats=[
            {
                "id": 1,
                "name": "Анна",
                "source_id": "sender",
                "source_type": "message",
            },
        ],
    )

    def request(settings, method, path, payload=None):
        state.calls.append((method, path, payload))
        if state.failure:
            raise PanelError("Синтетический backend недоступен")
        if path.startswith("connectors/") and method == "PUT":
            connector = state.connectors[0]
            assert payload["revision"] == connector["revision"]
            connector["revision"] += 1
            connector["active"] = connector["enabled"] = payload["enabled"]
            for item in connector["fields"]:
                if item["name"] in payload["values"]:
                    if item["kind"] == "secret":
                        item["configured"] = bool(payload["values"][item["name"]])
                    else:
                        item["value"] = payload["values"][item["name"]]
            return connector
        if path == "connectors":
            return {"items": state.connectors}
        if path == "settings":
            if method == "PUT":
                state.settings = payload
            return state.settings
        if path == "status":
            return state.status
        if path == "knowledge/reload":
            return {"documents": 2}
        if path == "chats" or path.startswith("chats?offset="):
            offset = int(path.partition("offset=")[2] or 0)
            return {
                "total": len(state.chats),
                "items": state.chats[offset : offset + settings.panel_page_size],
            }
        if path in {"chats/1", "chats/2"}:
            return {
                "chat": {
                    "paused": state.paused,
                    "profile_label": "Instagram",
                    "profile_url": next(
                        (
                            "https://www.instagram.com/" + chat["profile_username"] + "/"
                            for chat in state.chats
                            if chat["id"] == int(path.rsplit("/", 1)[1])
                            and chat.get("profile_username")
                        ),
                        None,
                    ),
                    "profile_username": next(
                        chat.get("profile_username")
                        for chat in state.chats
                        if chat["id"] == int(path.rsplit("/", 1)[1])
                    ),
                },
                "lead": {
                    key: state.phone if key == "phone" else None
                    for key in (
                        "name",
                        "phone",
                        "furniture_type",
                        "dimensions",
                        "budget",
                        "city",
                        "purchase_time",
                    )
                },
                "messages": state.messages,
                "message_total": len(state.messages),
                "attempts": state.attempts,
                "reply_block_reason": "comment_private_reply_unverified" if state.comment else None,
                "reply_chat_id": state.reply_chat_id,
            }
        if path == "chats/1/pause":
            state.paused = payload["paused"]
            return payload
        if path == "chats/1/import-history":
            return {"imported": 0}
        if path.endswith("/suggestion"):
            if state.suggestion_failure:
                raise PanelError("Не удалось получить подсказку")
            return {"text": state.suggestion_text}
        if path.endswith("/send-text"):
            state.paused = True
            state.attempts.append(
                {
                    **payload,
                    "status": state.outcome,
                    "error_code": None,
                    "created_at": "2026-11-20",
                    "confirmed": False,
                }
            )
            if state.lose_send_response:
                raise PanelError("Синтетический ответ backend потерян")
            return state.attempts[-1]
        raise AssertionError(path)

    monkeypatch.setattr("ai_consultant_bot.panel.admin_request", request)
    return state


def panel(*, page_size: int = 50) -> AppTest:
    # Explicit Settings: never read the user's .env or open their database.
    return AppTest.from_string(
        "from ai_consultant_bot.panel import render_panel\n"
        "from ai_consultant_bot.config import Settings\n"
        f"render_panel(Settings(admin_token='synthetic-admin', panel_page_size={page_size}))\n",
        default_timeout=10,
    ).run(timeout=30)


def button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


@pytest.mark.parametrize("test_chat", [False, True])
@pytest.mark.parametrize(
    "phone,display",
    [("+375294911911", "+375 29 491-19-11"), ("старый номер", "старый номер")],
)
def test_phone_card_formats_without_modifying_contact_or_calling_backend(
    backend, test_chat, phone, display
):
    backend.phone = phone
    app = panel()
    if test_chat:
        app.button(key="test_chat_tab").click().run()
        app.session_state["test_chat_state"]["lead"]["phone"] = phone
        app.run()
    assert not app.exception
    texts = [item.value for item in app.text]
    assert display in texts
    assert not any("оператор" in value.casefold() for value in texts)
    assert backend.phone == phone
    if test_chat:
        assert app.session_state["test_chat_state"]["lead"]["phone"] == phone
    assert all(method == "GET" for method, _, _ in backend.calls)


def test_pinned_test_chat_is_available_without_customer_chats(backend: SimpleNamespace) -> None:
    backend.chats = []
    app = panel()
    assert app.button[0].label == "Тестовый чат"
    assert "Тест модели" not in app.radio(key="panel_section").options
    app.button(key="test_chat_tab").click().run()
    assert not app.exception
    assert app.session_state["selected_chat_id"] == "test"
    assert len(app.text_area) == 1
    assert not app.toggle
    assert not any(
        item.label in ("Использовать подсказку", "Импортировать историю") for item in app.button
    )
    assert all(method == "GET" for method, _, _ in backend.calls)


def test_test_chat_reset_clears_draft_history_lead_and_does_not_replay(
    backend: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    requests = []

    def reply_request(settings, method, path, payload):
        assert method == "POST" and path == "test-chat/reply"
        assert (
            settings.panel_request_timeout
            > settings.decision_timeout
            + settings.openrouter_read_timeout
            + settings.connect_timeout
        )
        requests.append(deepcopy(payload))
        state = deepcopy(payload["state"])
        state["history"] += [
            {"direction": "incoming", "text": payload["text"]},
            {"direction": "outgoing", "text": "Какой диван нужен?"},
        ]
        state["lead"]["city"] = payload["text"]
        return {"reply": "Какой диван нужен?", "state": state, "model": "selected/model"}

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply_request)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    app.text_area[0].set_value("Минск")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and len(requests) == 1
    assert app.session_state["test_chat_state"]["lead"]["city"] == "Минск"
    assert len(app.chat_message) == 2 and app.text_area[0].value == ""
    app.run()
    assert len(requests) == 1
    # Leaving the test chat and returning preserves its session data.
    app.button(key="chat_tab_1").click().run()
    app.button(key="test_chat_tab").click().run()
    assert len(app.chat_message) == 2
    previous_session = dict(app.session_state["test_chat_state"])
    app.text_area[0].set_value("Не отправлять").run()
    app.button(key="test_chat_reset").click().run()
    app.run()
    assert not app.exception and not app.chat_message and app.text_area[0].value == ""
    assert all(value is None for value in app.session_state["test_chat_state"]["lead"].values())
    assert not app.session_state["test_chat_state"]["payment_options_mentioned"]
    reset_state = app.session_state["test_chat_state"]
    assert reset_state["conversation_id"] == previous_session["conversation_id"]
    assert reset_state["session_id"] != previous_session["session_id"]
    assert reset_state["session_generation"] == previous_session["session_generation"] + 1
    app.button(key="test_chat_reset").click().run()
    assert len(requests) == 1
    app.text_area[0].set_value("Гомель")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and len(requests) == 2
    assert requests[1]["state"]["history"] == []
    assert all(value is None for value in requests[1]["state"]["lead"].values())
    assert app.session_state["test_chat_state"]["lead"]["city"] == "Гомель"
    assert not backend.attempts
    assert all(method == "GET" for method, _, _ in backend.calls)


@pytest.mark.parametrize("with_usage", [False, True])
def test_test_chat_backend_failure_keeps_draft_and_dialogue(
    backend: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    with_usage: bool,
) -> None:
    from ai_consultant_bot.ai_core.contracts import AgentError, AgentResult, AgentStatus, StepResult
    from ai_consultant_bot.ai_core.diagnostics import llm_usage_trace
    from ai_consultant_bot.model_usage import ModelUsage

    trace = (
        llm_usage_trace(
            None,
            (
                StepResult(
                    "support",
                    AgentResult(
                        AgentStatus.FAILED,
                        error=AgentError("openrouter", "http_error"),
                        usage=ModelUsage(),
                    ),
                ),
            ),
        )
        if with_usage
        else None
    )

    def failed_reply(*args, **kwargs):
        raise PanelError("Тестовый ответ недоступен", usage_trace=trace)

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", failed_reply)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    app.text_area[0].set_value("Минск")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and app.error[0].value == "Тестовый ответ недоступен"
    assert app.text_area[0].value == "Минск" and not app.chat_message
    assert app.session_state["test_chat_state"]["history"] == []
    if with_usage:
        assert len(app.table) == 1
        assert app.table[0].value.iloc[0]["USD"] == "—"
        assert any(
            "Итог неполный — стоимость Support недоступна." in text.value for text in app.text
        )
    else:
        assert not app.table


@pytest.mark.parametrize(
    "planner_status,planner_label",
    [
        ("planned", "Поисковые запросы подготовлены"),
        ("original_text_fallback", "Использованы исходное очищенное сообщение и история"),
    ],
)
def test_agent_diagnostics_belong_to_each_reply_and_clear_with_test_chat(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, planner_status, planner_label
) -> None:
    from copy import deepcopy

    calls = []

    def reply_request(settings, method, path, payload):
        calls.append(deepcopy(payload))
        index = len(calls)
        state = deepcopy(payload["state"])
        state["history"] += [
            {"direction": "incoming", "text": payload["text"]},
            {"direction": "outgoing", "text": f"Ответ {index}"},
        ]
        return {
            "reply": f"Ответ {index}",
            "state": state,
            "model": "selected/model",
            "trace": {
                "request_id": f"request-{index}",
                "workflow_id": "knowledge_support" if index == 1 else "legacy_consultation",
                "status": "success",
                "steps": [
                    {"stage": "decision", "status": "success" if index == 1 else "fallback"},
                    *(
                        [
                            {
                                "stage": "knowledge",
                                "status": "success",
                                "query_planner_status": planner_status,
                            }
                        ]
                        if index == 1
                        else []
                    ),
                    {
                        "stage": "support" if index == 1 else "legacy_consultation",
                        "status": "success",
                    },
                ],
                "sources": [{"source": "service.md", "evidence_id": "evidence-1"}]
                if index == 1
                else [],
                "context_sources": [] if index == 1 else ["catalog.md"],
                **(
                    {
                        "knowledge_support": {
                            "retrieval": {
                                "queries": [
                                    "доставка синтетический-город",
                                    "согласование логистика",
                                ],
                                "planner_status": planner_status,
                                "evidence": [
                                    {
                                        "source": "service.md",
                                        "evidence_id": "evidence-1",
                                        "relevance": 7.25,
                                        "text": "Полный ограниченный фрагмент доставки <script>данные</script>",
                                    },
                                    {
                                        "source": "other.md",
                                        "evidence_id": "evidence-2",
                                        "relevance": 1.5,
                                        "text": "Другой найденный фрагмент",
                                    },
                                ],
                            },
                            "support": {
                                "kind": "answer",
                                "selected_evidence_ids": ["evidence-1"],
                                "unused_evidence_ids": ["evidence-2"],
                            },
                        }
                    }
                    if index == 1
                    else {}
                ),
            },
        }

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply_request)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    for text in ("Условия доставки?", "Нужен диван"):
        app.text_area[0].set_value(text)
        button(app, "Отправить сообщение").click().run()
    assert not app.exception and len(app.chat_message) == 4
    assert [item.label for item in app.expander] == ["Работа агентов"] * 2
    assert all(not item.proto.expanded for item in app.expander)
    first = " ".join(item.value for item in app.chat_message[1].text)
    second = " ".join(item.value for item in app.chat_message[3].text)
    assert "request-1" in first and "request-2" not in first
    assert "knowledge_support" in first and "service.md · evidence-1" in first
    assert f"Планирование запросов (Planner): {planner_label}" in first
    for text in (
        "Количество запросов: 2",
        "доставка синтетический-город",
        "согласование логистика",
        "relevance=7.2500 · Выбран Support",
        "relevance=1.5000 · Не выбран Support",
        "Полный ограниченный фрагмент доставки <script>данные</script>",
        "Другой найденный фрагмент",
        "SupportKind: answer",
        "Выбранные Evidence ID: evidence-1",
        "Не выбранные Evidence ID: evidence-2",
    ):
        assert text in first and text not in second
    assert "Переход к Legacy" not in first
    assert "request-2" in second and "request-1" not in second
    assert "legacy_consultation" in second and "catalog.md" in second
    assert "Decision Layer — Переход к Legacy" in second
    assert "Планирование запросов (Planner)" not in second
    assert any("не отмечает использованные" in item.value for item in app.chat_message[3].caption)
    assert "trace" not in calls[1]["state"]
    app.run()
    assert len(calls) == 2 and len(app.expander) == 2
    app.button(key="chat_tab_1").click().run()
    assert not any(item.label == "Работа агентов" for item in app.expander)
    app.button(key="test_chat_tab").click().run()
    assert len(app.expander) == 2
    app.button(key="test_chat_reset").click().run()
    assert not app.chat_message and not app.expander


def test_test_chat_is_present_in_production_and_old_section_migrates(
    backend: SimpleNamespace,
) -> None:
    app = AppTest.from_string(
        "from pathlib import Path\n"
        "from ai_consultant_bot.panel import render_panel\n"
        "from ai_consultant_bot.config import Settings\n"
        "render_panel(Settings(environment='production', public_base_url='https://example.org', "
        "database_path=Path.cwd() / 'unused.sqlite3', knowledge_base_path=Path.cwd() / 'unused-kb', "
        "admin_token='synthetic-admin'))\n"
    )
    app.session_state["panel_section"] = "Тест модели"
    app.run(timeout=30)
    assert not app.exception and app.session_state["selected_chat_id"] == "test"
    assert app.radio(key="panel_section").value == "Чаты и заявки"
    assert app.button(key="test_chat_tab").proto.type == "primary"


def test_panel_settings_status_and_reload(backend: SimpleNamespace) -> None:
    app = panel()
    assert not app.exception
    app.radio(key="panel_section").set_value("Настройки").run()
    app.text_input[0].set_value("new/model")
    app.text_input(key="settings_decision_api_model").set_value("fast/model")
    app.text_input(key="settings_support_model").set_value("support/model")
    app.number_input(key="settings_decision_min_confidence").set_value(0.85)
    app.text_area(key="settings_decision_policy").set_value("Новая инструкция Decision.")
    app.text_area(key="settings_decision_clarification_policy").set_value(
        "Новая инструкция Clarify."
    )
    app.text_area(key="settings_decision_multiple_intents_policy").set_value(
        "Новая инструкция Multi."
    )
    app.text_area(key="settings_support_system_prompt").set_value("Новая инструкция Support.")
    app.text_area(key="settings_sales_system_prompt").set_value("Новая инструкция Sales.")
    app.text_area(key="settings_knowledge_query_planner_prompt").set_value(
        "Новая инструкция Planner."
    )
    button(app, "Сохранить настройки").click().run()
    assert backend.settings == {
        "model": "new/model",
        "decision_api_model": "fast/model",
        "support_model": "support/model",
        "decision_min_confidence": 0.85,
        "decision_policy": "Новая инструкция Decision.",
        "decision_clarification_policy": "Новая инструкция Clarify.",
        "decision_multiple_intents_policy": "Новая инструкция Multi.",
        "support_system_prompt": "Новая инструкция Support.",
        "sales_system_prompt": "Новая инструкция Sales.",
        "knowledge_query_planner_prompt": "Новая инструкция Planner.",
    }
    button(app, "Обновить базу знаний").click().run()
    assert any("документов — 2" in item.value for item in app.success)
    app.radio(key="panel_section").set_value("Состояние").run()
    assert not app.exception and len(app.warning) == 1


@pytest.mark.parametrize(
    "enabled,reason,kind,message",
    [
        (
            False,
            "staging",
            "info",
            "Автоматическая обработка клиентских обращений отключена в режиме staging.",
        ),
        (
            False,
            "missing_openrouter_key",
            "warning",
            "Ключ OpenRouter не задан; обработчик консультаций выключен.",
        ),
        (
            False,
            None,
            "warning",
            "Автоматическая обработка клиентских обращений отключена.",
        ),
        (True, None, None, None),
    ],
)
def test_panel_worker_status_uses_backend_reason(
    backend: SimpleNamespace,
    enabled: bool,
    reason: str | None,
    kind: str | None,
    message: str | None,
) -> None:
    backend.status["worker_enabled"] = enabled
    if reason is not None:
        backend.status["worker_disabled_reason"] = reason
    # The panel uses local Settings, so staging must be identified by the backend.
    app = panel()
    app.radio(key="panel_section").set_value("Состояние").run()
    assert not app.exception
    if kind == "info":
        assert message in [item.value for item in app.info]
        assert not app.warning
    elif kind == "warning":
        assert [item.value for item in app.warning] == [message]
    else:
        assert not app.warning
        assert not any("обработк" in item.value.lower() for item in app.info)


def test_panel_activation_keeps_editor_and_hides_suggestion_button(
    backend: SimpleNamespace,
) -> None:
    app = panel()
    assert not app.toggle(key="bot_active_1").value
    app.text_area[0].set_value("Мои правки")
    app.toggle(key="bot_active_1").set_value(True).run()
    assert not backend.paused
    assert app.text_area[0].value == "Мои правки"
    assert not any(item.label == "Использовать подсказку" for item in app.button)
    assert [payload for method, path, payload in backend.calls if path == "chats/1/pause"] == [
        {"paused": False},
    ]
    assert not backend.attempts and not app.exception


def test_panel_manual_reply_and_refresh_do_not_resend(backend: SimpleNamespace) -> None:
    app = panel()
    app.text_area[0].set_value("Здравствуйте")
    button(app, "Отправить сообщение").click().run()
    assert backend.paused
    assert not app.toggle(key="bot_active_1").value
    assert len(backend.attempts) == 1
    app.run()
    assert len(backend.attempts) == 1 and not app.exception
    assert app.text_area[0].value == ""


@pytest.mark.parametrize("test_chat", [False, True])
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize("existing_history", [False, True])
def test_message_is_visible_before_send_request_finishes(
    backend: SimpleNamespace,
    timer: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    test_chat: bool,
    failed: bool,
    existing_history: bool,
) -> None:
    import ai_consultant_bot.panel as views

    original_request = views.admin_request
    observed = []
    previous = (
        [
            {
                "direction": "incoming",
                "text": "Предыдущее сообщение",
                "occurred_at": "2026-11-19T16:00:00Z",
                "imported": False,
            }
        ]
        if existing_history
        else []
    )
    previous_texts = [message["text"] for message in previous]
    backend.messages = previous

    def request(settings, method, path, payload=None):
        if method != "POST":
            return original_request(settings, method, path, payload)
        # Inspect the UI already emitted to the browser while the request is still in progress.
        tree = parse_tree_from_messages(timer.runner.forward_msgs())
        assert [message.text[0].value for message in tree.chat_message] == [
            *previous_texts,
            "Сразу в ленте",
        ]
        message = tree.chat_message[-1]
        assert message.name == ("user" if test_chat else "assistant")
        assert ("Ожидание ответа…" if test_chat else "Отправляется…") in message.caption[0].value
        observed.append(path)
        if failed:
            raise PanelError("Синтетическая ошибка отправки")
        if test_chat:
            return {"reply": "Ответ модели", "state": payload["state"], "model": "test/model"}
        return original_request(settings, method, path, payload)

    monkeypatch.setattr(views, "admin_request", request)
    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", request)
    app = panel()
    if test_chat:
        app.button(key="test_chat_tab").click().run()
        app.session_state["test_chat_messages"] = previous
    app.text_area[0].set_value("Сразу в ленте")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception
    assert observed == ["test-chat/reply" if test_chat else "chats/1/send-text"]
    if failed:
        assert app.error[0].value == "Синтетическая ошибка отправки"
        assert app.text_area[0].value == "Сразу в ленте"
        assert [message.text[0].value for message in app.chat_message] == previous_texts
    else:
        assert [message.text[0].value for message in app.chat_message] == (
            [*previous_texts, "Сразу в ленте", "Ответ модели"]
            if test_chat
            else [*previous_texts, "Сразу в ленте"]
        )
        assert app.text_area[0].value == ""
        assert not any("…" in caption.value for caption in app.caption)
    app.run()
    assert not app.exception and len(observed) == 1


def test_panel_unknown_disables_new_manual_send(backend: SimpleNamespace) -> None:
    backend.outcome = "unknown"
    app = panel()
    app.text_area[0].set_value("Здравствуйте")
    button(app, "Отправить сообщение").click().run()
    assert button(app, "Отправить сообщение").disabled
    app.run()
    assert len(backend.attempts) == 1 and not app.exception


def test_send_refreshes_history_immediately_and_restarts_history_timer(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    app = panel()
    history_timers = {key for key, interval in timer.registrations if interval == 3.0}
    assert len(history_timers) == 1
    list_timer = timer.registrations[0]
    assert list_timer[1] == 10.0
    app.text_area[0].set_value("Ответ без ожидания webhook")
    backend.calls.clear()
    timer.active = True
    timer.only = -1
    button(app, "Отправить сообщение").click().run()
    assert not app.exception
    assert [message.text[0].value for message in app.chat_message] == ["Ответ без ожидания webhook"]
    assert app.text_area[0].value == ""
    send_index = next(
        i for i, (_, path, _) in enumerate(backend.calls) if path.endswith("send-text")
    )
    assert ("GET", "chats/1", None) in backend.calls[send_index + 1 :]
    assert ("GET", "chats", None) in backend.calls[send_index + 1 :]
    new_timers = {key for key, interval in timer.registrations if interval == 3.0} - history_timers
    assert len(new_timers) == 1
    assert timer.registrations.count(list_timer) >= 2
    # A normal history tick retains the restarted timer and never sends again.
    timer.only = None
    app.run()
    assert not app.exception and len(backend.attempts) == 1
    assert {key for key, interval in timer.registrations if interval == 3.0} == (
        history_timers | new_timers
    )
    # The webhook's confirmed message replaces the immediate preview.
    backend.attempts[0]["confirmed"] = True
    backend.messages.append(
        {
            "direction": "outgoing",
            "text": "Ответ без ожидания webhook",
            "occurred_at": "2026-11-20T16:00:00Z",
            "imported": False,
            "post_url": None,
            "post_description": None,
            "post_owner": None,
        }
    )
    app.run()
    assert not app.exception and len(app.chat_message) == 1
    assert app.chat_message[0].text[0].value == "Ответ без ожидания webhook"


def test_history_has_no_page_selector_and_keeps_latest_messages_after_send(
    backend: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_consultant_bot.panel as views

    backend.messages = [
        {
            "direction": "incoming",
            "text": f"Сообщение {index}",
            "occurred_at": f"2026-11-19T16:0{index}:00Z",
            "imported": False,
            "post_url": None,
            "post_description": None,
            "post_owner": None,
        }
        for index in range(2)
    ]
    original_request = views.admin_request

    def request(settings, method, path, payload=None):
        base, _, offset = path.partition("?offset=")
        result = original_request(settings, method, base, payload)
        if base == "chats/1" and method == "GET":
            index = len(backend.messages) - 1 - int(offset or 0)
            return {**result, "messages": backend.messages[index : index + 1]}
        return result

    monkeypatch.setattr(views, "admin_request", request)
    app = panel(page_size=1)
    app.session_state["messages_1"] = 2
    app.run()
    assert not app.number_input
    assert app.chat_message[0].text[0].value == "Сообщение 1"
    app.text_area[0].set_value("Новый ответ")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and not app.number_input
    assert [message.text[0].value for message in app.chat_message] == [
        "Сообщение 1",
        "Новый ответ",
    ]
    assert len(backend.attempts) == 1


def test_panel_comment_and_backend_error(backend: SimpleNamespace) -> None:
    backend.comment = True
    app = panel()
    assert button(app, "Отправить сообщение").disabled
    backend.failure = True
    app.run()
    assert app.error[0].value == "Синтетический backend недоступен" and not app.exception


def test_panel_http_auth_loopback_and_no_retry() -> None:
    calls = []

    def handler(request):
        calls.append(request)
        assert request.url.host == "127.0.0.1"
        assert request.headers["Authorization"] == "Bearer private-admin"
        raise httpx.ReadTimeout("private-detail", request=request)

    with pytest.raises(PanelError) as caught:
        admin_request(
            Settings(admin_token="private-admin"),
            "POST",
            "chats/1/send-text",
            {"text": "private-text"},
            transport=httpx.MockTransport(handler),
        )
    assert len(calls) == 1
    assert "private-" not in str(caught.value)


@pytest.mark.parametrize("limit", [False, True])
def test_panel_knowledge_reload_errors_are_specific_and_safe(limit: bool) -> None:
    def handler(request):
        return httpx.Response(
            409,
            json={
                "detail": {
                    "error_code": "knowledge_limit_exceeded" if limit else "other",
                    "message": "private-body",
                }
            },
        )

    with pytest.raises(PanelError) as caught:
        admin_request(
            Settings(admin_token="synthetic-admin"),
            "POST",
            "knowledge/reload",
            transport=httpx.MockTransport(handler),
        )
    message = str(caught.value)
    assert "Предыдущая загруженная версия сохранена" in message
    assert ("Превышен лимит" if limit else "UTF-8") in message
    assert "private-body" not in message


@pytest.mark.parametrize("status", [302, 400, 401, 404, 409, 503])
def test_panel_http_errors_are_safe(status: int) -> None:
    def handler(request):
        return httpx.Response(
            status, text="private-response", headers={"Location": "https://private.example"}
        )

    with pytest.raises(PanelError) as caught:
        admin_request(
            Settings(admin_token="private-token"),
            "GET",
            "chats",
            transport=httpx.MockTransport(handler),
        )
    assert "private-" not in str(caught.value)


@pytest.mark.parametrize(
    "response,expected",
    [
        (
            httpx.Response(
                409,
                json={"error_code": "invalid_history_response", "detail": "private-body"},
            ),
            "Коннектор вернул неожиданный формат ответа",
        ),
        (httpx.Response(409, json={"error_code": "private-code"}), "разделе «Состояние»"),
        (httpx.Response(409, json={"error_code": ["private-code"]}), "разделе «Состояние»"),
        (httpx.Response(409, json=["private-body"]), "разделе «Состояние»"),
        (httpx.Response(409, text="private-invalid-json"), "разделе «Состояние»"),
    ],
)
def test_panel_history_conflict_is_specific_and_safe(
    response: httpx.Response, expected: str
) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return response

    with pytest.raises(PanelError) as caught:
        admin_request(
            Settings(admin_token="private-token"),
            "POST",
            "chats/1/import-history",
            transport=httpx.MockTransport(handler),
        )
    message = str(caught.value)
    assert "Не удалось импортировать историю" in message and expected in message
    assert "пауз" not in message and "private-" not in message
    assert len(calls) == 1


def test_panel_launcher_is_local_and_has_no_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(admin_token="private-admin")
    monkeypatch.setattr("ai_consultant_bot.panel_startup.load_settings", lambda: settings)
    calls = []
    monkeypatch.setattr(
        "ai_consultant_bot.panel_startup.subprocess.run",
        lambda command, **kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )
    assert main() == 0
    assert "--server.address=127.0.0.1" in calls[0]
    assert "--server.port=8501" in calls[0]
    assert "private-admin" not in " ".join(calls[0])
    monkeypatch.setattr(
        "ai_consultant_bot.panel_startup.load_settings", lambda: replace(settings, admin_token="")
    )
    assert main() == 1 and len(calls) == 1


def test_server_panel_uses_public_origin_and_keeps_browser_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        environment="production",
        public_base_url="https://ai.example.org",
        database_path=tmp_path / "db.sqlite3",
        knowledge_base_path=tmp_path / "knowledge",
        server_port=8100,
        admin_token="private-admin",
    )
    monkeypatch.setattr("ai_consultant_bot.panel_startup.load_settings", lambda: settings)
    calls = []
    monkeypatch.setattr(
        "ai_consultant_bot.panel_startup.subprocess.run",
        lambda command, **kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )
    assert main() == 0
    assert "--browser.serverAddress=ai.example.org" in calls[0]
    assert "--browser.serverPort=443" in calls[0]
    assert "--server.enableCORS=true" in calls[0]
    assert "--server.enableXsrfProtection=true" in calls[0]
    assert "--server.fileWatcherType=none" in calls[0]


@pytest.fixture
def timer(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Deliver Streamlit's registered timer event without a browser or wall-clock waits.

    AppTest has no public timer driver. Intercept its runner only in these tests;
    production code uses the public st.fragment API.
    """
    state = SimpleNamespace(active=False, registrations=[], deliver=False, only=None, interval=None)
    original_run = LocalScriptRunner.run
    original_request = ScriptRequests.request_rerun

    def run(runner, *args, **kwargs):
        state.runner = runner
        state.deliver = state.active
        state.fragment_ids = list(
            dict.fromkeys(
                fragment_id
                for fragment_id, _ in state.registrations
                if runner._fragment_storage.contains(fragment_id)
            )
        )
        if state.only is not None:
            state.fragment_ids = [state.fragment_ids[state.only]]
        if state.interval is not None:
            intervals = dict(state.registrations)
            state.fragment_ids = [
                fragment_id
                for fragment_id in state.fragment_ids
                if intervals[fragment_id] == state.interval
            ]
        if state.active:
            # AppTest seeds a full rerun in the constructor; replace it with the
            # timer request rather than coalescing it into a full page redraw.
            runner._requests.on_scriptrunner_ready()
        result = original_run(runner, *args, **kwargs)
        state.registrations.extend(
            (message.auto_rerun.fragment_id, message.auto_rerun.interval)
            for message in runner.forward_msgs()
            if message.HasField("auto_rerun")
        )
        return result

    def request(runner, data):
        if state.deliver:
            state.deliver = False
            data = replace(data, fragment_id_queue=state.fragment_ids, is_auto_rerun=True)
        return original_request(runner, data)

    monkeypatch.setattr(LocalScriptRunner, "run", run)
    monkeypatch.setattr(ScriptRequests, "request_rerun", request)
    return state


def test_timer_updates_chat_without_redrawing_form_or_sending(
    backend: SimpleNamespace, timer: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_consultant_bot.panel as views

    original_form = views.show_manual_reply
    form_calls = []

    def form(*args):
        form_calls.append(1)
        return original_form(*args)

    monkeypatch.setattr(views, "show_manual_reply", form)
    backend.chats.append({**backend.chats[0], "id": 2, "name": "Борис"})
    app = panel()
    app.button(key="chat_tab_2").click().run()
    # AppTest omits unsubmitted form values on .run(); seed the stored widget
    # value, then verify a real fragment event never redraws that form.
    app.session_state["manual_text_2_0"] = "Набираемый ответ"
    app.run()
    assert app.text_area[0].value == "Набираемый ответ"
    form_count = len(form_calls)
    backend.messages.append(
        {
            "direction": "incoming",
            "occurred_at": "2026-11-20T16:00:00Z",
            "imported": False,
            "text": "Новое сообщение",
            "post_url": None,
            "post_description": None,
            "post_owner": None,
        }
    )
    backend.calls.clear()
    assert {interval for _, interval in timer.registrations} == {3.0, 10.0}
    timer.active = True
    app.run()
    assert not app.exception
    assert any(item.value == "Новое сообщение" for item in app.text)
    assert len(form_calls) == form_count
    assert backend.calls == [
        ("GET", "chats", None),
        ("GET", "chats/2", None),
        ("GET", "chats/2", None),
        ("GET", "chats/2", None),
    ]
    assert app.session_state["selected_chat_id"] == 2
    # A subsequent full rerun still has the same text and selected chat.
    timer.active = False
    app.run()
    assert not app.exception and app.text_area[0].value == "Набираемый ответ"
    assert app.button(key="chat_tab_2").proto.type == "primary"
    assert not backend.attempts


def test_history_timer_does_not_refresh_other_data_or_editor(
    backend: SimpleNamespace, timer: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_consultant_bot.panel as views

    history_runs = []
    original_messages = views.show_messages

    def show_messages(*args):
        history_runs.append(1)
        return original_messages(*args)

    monkeypatch.setattr(views, "show_messages", show_messages)
    app = panel()
    app.session_state["manual_text_1_0"] = "Набираемый ответ"
    backend.messages.append(
        {
            "direction": "incoming",
            "text": "Новое сообщение клиента",
            "occurred_at": "2026-11-21T16:00:00Z",
            "imported": False,
            "post_url": None,
            "post_description": None,
            "post_owner": None,
        }
    )
    backend.paused = False
    backend.calls.clear()
    timer.active = True
    timer.interval = 3.0
    app.run()
    assert not app.exception and backend.calls == [("GET", "chats/1", None)]
    assert app.chat_message[0].text[0].value == "Новое сообщение клиента"
    assert app.session_state["manual_text_1_0"] == "Набираемый ответ"
    assert not app.session_state["bot_active_1"]
    history_count = len(history_runs)
    timer.interval = 10.0
    app.run()
    assert not app.exception and app.session_state["bot_active_1"]
    assert len(history_runs) == history_count
    assert app.session_state["manual_text_1_0"] == "Набираемый ответ"


def test_scroll_initialization_changes_on_full_refresh_but_not_timer(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    def scroll_script(app):
        scripts = [item for item in app.html if item.proto.unsafe_allow_javascript]
        assert len(scripts) == 1
        return scripts[0].value

    app = panel()
    first = scroll_script(app)
    assert 'const view = "1:0:1"' in first
    app.run()
    refreshed = scroll_script(app)
    assert not app.exception and 'const view = "1:0:2"' in refreshed
    timer.active = True
    app.run()
    assert not app.exception and scroll_script(app) == refreshed
    timer.active = False
    app.run()
    assert not app.exception and 'const view = "1:0:3"' in scroll_script(app)
    assert all(method == "GET" for method, _, _ in backend.calls)


def test_chat_tabs_open_only_selected_chat_and_keep_selection(backend: SimpleNamespace) -> None:
    backend.chats.append({**backend.chats[0], "id": 2, "name": "Борис"})
    app = panel()
    assert not app.sidebar.radio and not app.selectbox
    backend.calls.clear()
    app.button(key="chat_tab_2").click().run()
    assert not app.exception
    assert app.session_state["selected_chat_id"] == 2
    assert any(path == "chats/2" for _, path, _ in backend.calls)
    assert not any(path == "chats/1" for _, path, _ in backend.calls)
    assert app.button(key="chat_tab_2").proto.type == "primary"
    assert app.button(key="chat_tab_1").proto.type == "secondary"
    app.radio(key="panel_section").set_value("Настройки").run()
    app.radio(key="panel_section").set_value("Чаты и заявки").run()
    app.run()
    assert not app.exception and app.session_state["selected_chat_id"] == 2
    assert not backend.attempts


def test_chat_tabs_follow_pagination(backend: SimpleNamespace) -> None:
    backend.chats.append({**backend.chats[0], "id": 2, "name": "Борис"})
    app = panel(page_size=1)
    assert app.session_state["selected_chat_id"] == 1
    app.number_input(key="chats_page").set_value(2).run()
    assert not app.exception and app.session_state["selected_chat_id"] == 2
    assert [item.key for item in app.button if (item.key or "").startswith("chat_tab_")] == [
        "chat_tab_2"
    ]
    app.number_input(key="chats_page").set_value(1).run()
    assert not app.exception and app.session_state["selected_chat_id"] == 1


@pytest.mark.parametrize("username, title", [("partizan_code", "partizan_code"), (None, "sender")])
def test_chat_title_uses_login_instead_of_account_or_lead_name(
    backend: SimpleNamespace, username: str | None, title: str
) -> None:
    backend.chats[0]["profile_username"] = username
    backend.chats[0]["account_name"] = "Старое имя аккаунта"
    app = panel()
    assert not app.exception
    assert app.button(key="chat_tab_1").label == f"{title} · #1"
    assert title not in [item.value for item in app.subheader]
    card = app.main.get_by_key("client_card")
    assert card.caption[0].value == "Instagram"
    if username:
        assert len(card.html) == 1
        assert f'href="https://www.instagram.com/{username}/"' in card.html[0].value
        assert f">{username}</a>" in card.html[0].value
    else:
        assert not card.html and card.text[0].value == "—"
    assert not any("Переписка обновляется" in item.value for item in app.caption)
    assert "Анна" not in [item.value for item in app.subheader]
    assert "Старое имя аккаунта" not in [item.value for item in app.subheader]


def test_login_title_refresh_does_not_request_display_name(backend: SimpleNamespace) -> None:
    backend.chats[0]["profile_username"] = "partizan_code"
    app = panel()
    # A running Streamlit session may still contain state from the old lookup.
    app.session_state["profile_error_1"] = "Имя аккаунта недоступно"
    app.session_state["refresh_account_profile"] = True
    app.run()
    assert not app.exception and not app.warning
    app.run()
    assert not app.exception and not app.warning
    assert app.button(key="chat_tab_1").label == "partizan_code · #1"
    assert all("/account-profile" not in path for _, path, _ in backend.calls)
    assert all(method == "GET" for method, _, _ in backend.calls)
    assert not backend.attempts


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [
        ("2026-11-20T16:04:59Z", "20-11-2026 16:04"),
        ("2026-01-02T03:04:05.123456+03:00", "02-01-2026 03:04"),
        ("2026-11-20 16:04:05", "20-11-2026 16:04"),
        ("", "—"),
        ("invalid", "—"),
    ],
)
def test_message_time_format(timestamp: str, expected: str) -> None:
    assert format_message_time(timestamp) == expected


@pytest.mark.parametrize("photo", [None, "https://example.test/photo.jpg"])
def test_compact_messages_keep_text_context_and_import_marker(
    backend: SimpleNamespace, photo: str | None
) -> None:
    backend.messages = [
        {
            "direction": "incoming",
            "occurred_at": "2026-11-20T16:04:59Z",
            "imported": True,
            "text": "<script>alert('text')</script>\nВторая строка",
            "post_url": "https://example.test/post",
            "post_description": "Описание поста",
            "post_owner": "Автор",
            "post_photo_url": photo,
        },
        {
            "direction": "outgoing",
            "occurred_at": "2026-11-20T16:05:00Z",
            "imported": False,
            "text": None,
            "post_url": None,
            "post_description": None,
            "post_owner": None,
        },
    ]
    app = panel()
    assert not app.exception and len(app.chat_message) == 2
    assert app.chat_message[0].caption[0].value == "20-11-2026 16:04 · импорт"
    assert app.chat_message[1].caption[0].value == "20-11-2026 16:05"
    assert [item.value for item in app.chat_message[0].text] == [
        backend.messages[0]["text"],
        "Пост: https://example.test/post",
        "Описание поста",
        "Автор поста: Автор",
    ]
    assert app.chat_message[1].text[0].value == "[Сообщение без текста]"
    images = app.chat_message[0].get("image")
    assert len(images) == (1 if photo else 0)
    if photo:
        assert images[0].proto.imgs[0].url == photo
    assert not app.chat_message[1].get("image")


def test_grouped_chat_uses_direct_route_for_suggestion(
    backend: SimpleNamespace,
) -> None:
    backend.reply_chat_id = 2  # The first event was a comment, Direct arrived later.
    backend.chats[0]["source_types"] = "comment,message"
    app = panel()
    assert not app.exception and not button(app, "Использовать подсказку").disabled
    assert not button(app, "Отправить сообщение").disabled
    app.text_area[0].set_value("Ответ в существующий Direct")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception
    sends = [path for method, path, _ in backend.calls if method == "POST"]
    assert sends == ["chats/2/send-text"]
    assert len(backend.attempts) == 1


def test_timer_recovers_from_backend_error(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    app = panel()
    timer.active = True
    backend.failure = True
    app.run()
    assert not app.exception and app.error[0].value == "Синтетический backend недоступен"
    backend.failure = False
    backend.paused = True
    app.run()
    assert not app.exception and not app.error
    assert not app.toggle(key="bot_active_1").value
    assert all(method == "GET" for method, _, _ in backend.calls)


def test_timer_updates_chat_list_without_switching_or_resetting_reply(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    app = panel(page_size=1)
    app.session_state["manual_text_1_0"] = "Набираемый ответ"
    app.run()
    backend.chats.insert(0, {**backend.chats[0], "id": 2, "profile_username": "new_client"})
    backend.calls.clear()
    timer.active = True
    app.run()
    assert not app.exception
    assert app.button(key="chat_tab_2").label == "new_client · #2"
    assert app.session_state["selected_chat_id"] == 1
    assert app.session_state["manual_text_1_0"] == "Набираемый ответ"
    assert all(method == "GET" for method, _, _ in backend.calls)
    assert not any(item.label == "Обновить данные" for item in app.button)


@pytest.mark.parametrize("initial", ["empty", "unavailable"])
def test_timer_opens_first_chat_after_empty_list_or_initial_error(
    backend: SimpleNamespace, timer: SimpleNamespace, initial: str
) -> None:
    chats = backend.chats
    backend.chats = [] if initial == "empty" else chats
    backend.failure = initial == "unavailable"
    app = panel()
    assert not app.exception and not app.text_area
    assert timer.registrations and all(interval == 10 for _, interval in timer.registrations)
    backend.chats = chats
    backend.failure = False
    backend.calls.clear()
    timer.active = True
    app.run()
    assert not app.exception and not app.error and len(app.text_area) == 1
    assert app.session_state["selected_chat_id"] == 1
    assert all(method == "GET" for method, _, _ in backend.calls)


def test_timer_updates_manual_send_availability_without_redrawing_input(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    backend.comment = True
    app = panel()
    app.session_state["manual_text_1_0"] = "Набираемый ответ"
    app.run()
    assert button(app, "Отправить сообщение").disabled
    backend.comment = False
    backend.reply_chat_id = 2
    timer.active = True
    app.run()
    assert not app.exception and not button(app, "Отправить сообщение").disabled
    assert app.session_state["manual_text_1_0"] == "Набираемый ответ"
    backend.attempts.append(
        {
            "request_id": "external",
            "status": "unknown",
            "text": "Другой ответ",
            "created_at": "2026-11-21",
            "confirmed": False,
            "error_code": None,
        }
    )
    app.run()
    assert not app.exception and button(app, "Отправить сообщение").disabled
    backend.attempts[0]["status"] = "sent"
    backend.attempts[0]["confirmed"] = True
    app.run()
    assert not app.exception and not button(app, "Отправить сообщение").disabled
    assert app.session_state["manual_text_1_0"] == "Набираемый ответ"
    # Exercise a real form submission rerun scoped to the controls fragment.
    timer.only = -1
    button(app, "Отправить сообщение").click().run()
    assert not app.exception
    assert [path for method, path, _ in backend.calls if method == "POST"] == ["chats/2/send-text"]


def test_timer_recovers_lost_send_response_without_resending(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    backend.lose_send_response = True
    app = panel()
    app.text_area[0].set_value("Здравствуйте")
    timer.active = True
    timer.only = -1
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and app.error
    assert len(backend.attempts) == 1
    backend.calls.clear()
    app.run()
    assert app.session_state["manual_revision_1"] == 1
    assert "manual_attempt_1" not in app.session_state
    # Recovery requests a full rerun and changes the controls' fragment ID. Let
    # AppTest rebuild its tree instead of replaying an obsolete timer registration.
    timer.active = False
    app.run()
    assert not app.exception and not app.error and app.text_area[0].value == ""
    assert len(backend.attempts) == 1
    assert all(method == "GET" for method, _, _ in backend.calls)
    # The recovered original text must not become a fresh request on a second click.
    app.session_state["manual_text_1_0"] = "Здравствуйте"
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and len(backend.attempts) == 1
    assert app.text_area[0].value == ""
    assert all(method == "GET" for method, _, _ in backend.calls)


def test_timer_keeps_settings_edits_and_shows_current_saved_values(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    app = panel()
    app.radio(key="panel_section").set_value("Настройки").run()
    app.session_state["settings_model"] = "unsaved/model"
    app.session_state["settings_support_system_prompt"] = "Несохранённая инструкция"
    app.session_state["settings_sales_system_prompt"] = "Несохранённая инструкция Sales"
    app.session_state["settings_decision_api_model"] = "unsaved/decision"
    app.session_state["settings_support_model"] = "unsaved/support"
    app.session_state["settings_decision_policy"] = "Несохранённая инструкция Decision"
    app.session_state["settings_decision_clarification_policy"] = "Несохранённая инструкция Clarify"
    app.session_state["settings_decision_multiple_intents_policy"] = (
        "Несохранённая инструкция Multi"
    )
    app.run()
    backend.settings = {"model": "external/model"}
    backend.calls.clear()
    timer.active = True
    app.run()
    assert not app.exception
    assert app.session_state["settings_model"] == "unsaved/model"
    assert app.session_state["settings_support_system_prompt"] == "Несохранённая инструкция"
    assert app.session_state["settings_sales_system_prompt"] == "Несохранённая инструкция Sales"
    assert app.session_state["settings_decision_api_model"] == "unsaved/decision"
    assert app.session_state["settings_support_model"] == "unsaved/support"
    assert app.session_state["settings_decision_policy"] == "Несохранённая инструкция Decision"
    assert (
        app.session_state["settings_decision_clarification_policy"]
        == "Несохранённая инструкция Clarify"
    )
    assert (
        app.session_state["settings_decision_multiple_intents_policy"]
        == "Несохранённая инструкция Multi"
    )
    assert any("external/model" in item.value for item in app.caption)
    assert backend.calls == [("GET", "settings", None)]


@pytest.mark.parametrize("section", ["Состояние", "Настройки"])
def test_section_timer_recovers_from_initial_error(
    backend: SimpleNamespace, timer: SimpleNamespace, section: str
) -> None:
    app = panel()
    backend.failure = True
    app.radio(key="panel_section").set_value(section).run()
    assert app.error and not app.exception
    backend.failure = False
    backend.status["worker_enabled"] = True
    backend.status["last_error"] = {"code": "synthetic_error"}
    backend.calls.clear()
    timer.active = True
    app.run()
    assert not app.exception and not app.error
    if section == "Состояние":
        assert len(app.table) == 1 and not app.warning
    else:
        assert len(app.text_input) == 3
    assert all(method == "GET" for method, _, _ in backend.calls)


def test_timer_clamps_chat_page_when_list_shrinks(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    backend.chats.append({**backend.chats[0], "id": 2})
    app = panel(page_size=1)
    app.number_input(key="chats_page").set_value(2).run()
    backend.chats.pop()
    timer.active = True
    app.run()
    assert not app.exception and app.session_state["selected_chat_id"] == 1
    backend.chats.clear()
    app.run()
    assert not app.exception and not app.text_area
    assert "selected_chat_id" not in app.session_state


def test_suggestion_generated_only_on_click_and_replaces_editor(backend: SimpleNamespace) -> None:
    app = panel()
    assert not any("Подсказка ИИ" == item.value for item in app.caption)
    assert not any(path.endswith("/suggestion") for _, path, _ in backend.calls)
    button(app, "Использовать подсказку").click().run()
    assert not app.exception and app.text_area[0].value == "Ответ"
    app.text_area[0].set_value("Мои правки")
    backend.suggestion_text = "Новая подсказка"
    button(app, "Использовать подсказку").click().run()
    assert not app.exception and app.text_area[0].value == "Новая подсказка"
    assert not app.warning
    assert len([path for _, path, _ in backend.calls if path.endswith("/suggestion")]) == 2
    assert not backend.attempts
    assert not any(item.value == "Новая подсказка" for item in app.text)
    app.text_area[0].set_value("Редактированный ответ")
    button(app, "Отправить сообщение").click().run()
    assert backend.attempts[0]["text"] == "Редактированный ответ"
    assert app.text_area[0].value == ""


def test_suggestion_error_preserves_editor(backend: SimpleNamespace) -> None:
    app = panel()
    backend.suggestion_failure = True
    app.text_area[0].set_value("Мои правки")
    button(app, "Использовать подсказку").click().run()
    assert not app.exception and app.text_area[0].value == "Мои правки"
    assert app.error and not backend.attempts


@pytest.mark.parametrize("outcome", ["failed", "blocked", "unknown"])
def test_unsuccessful_send_preserves_editor(backend: SimpleNamespace, outcome: str) -> None:
    backend.outcome = outcome
    app = panel()
    app.text_area[0].set_value("Сохранить этот текст")
    button(app, "Отправить сообщение").click().run()
    app.run()
    assert not app.exception and app.text_area[0].value == "Сохранить этот текст"
    assert not app.chat_message
    assert "chat_refresh_revision" not in app.session_state


def test_timer_preserves_editor_without_generating_suggestion(
    backend: SimpleNamespace, timer: SimpleNamespace
) -> None:
    app = panel()
    window = app.main.get_by_key("conversation_window")
    history = window.get_by_key("chat_thread")
    assert history.proto.height_config.pixel_height == 420
    assert not history.text_area and not history.button
    assert len(window.text_area) == 1
    assert any(item.label == "Отправить сообщение" for item in window.button)
    assert any(item.label == "Использовать подсказку" for item in window.button)
    app.session_state["manual_text_1_0"] = "Набираемый ответ"
    app.run()
    backend.suggestion_text = "Новая подсказка"
    timer.active = True
    app.run()
    assert not app.exception
    assert not any(item.value == "Новая подсказка" for item in app.text)
    assert not any(path.endswith("/suggestion") for _, path, _ in backend.calls)
    assert app.session_state["manual_text_1_0"] == "Набираемый ответ"
    assert not backend.attempts


def test_connector_settings_keep_secret_blank_and_save_without_revealing_it(backend):
    backend.connectors = [
        {
            "id": "example",
            "label": "Example",
            "revision": 0,
            "enabled": False,
            "active": False,
            "error_code": None,
            "fields": [
                {"name": "token", "label": "Секрет", "kind": "secret", "configured": True},
                {
                    "name": "timeout",
                    "label": "Тайм-аут",
                    "kind": "int",
                    "value": 10,
                    "minimum": 1,
                    "maximum": 60,
                },
            ],
        }
    ]
    app = panel()
    app.radio(key="panel_section").set_value("Настройки").run()
    assert not app.exception
    assert app.text_input(key="connector_example_0_token").value == ""
    app.checkbox(key="connector_example_0_enabled").set_value(True)
    app.number_input(key="connector_example_0_timeout").set_value(15)
    button(app, "Сохранить коннектор").click().run()
    assert not app.exception
    saved = [
        payload
        for method, path, payload in backend.calls
        if method == "PUT" and path == "connectors/example"
    ]
    assert saved == [{"revision": 0, "enabled": True, "values": {"timeout": 15}}]
    app.text_input(key="connector_example_1_token").set_value("synthetic-new-secret")
    button(app, "Сохранить коннектор").click().run()
    assert not app.exception
    assert app.text_input(key="connector_example_2_token").value == ""
