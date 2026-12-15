"""Streamlit mode isolation and stale response handling without a live backend."""

from copy import deepcopy

import httpx
import pytest

from ai_consultant_bot.config import Settings
from ai_consultant_bot.model_usage import ModelUsage, usage_trace
from ai_consultant_bot.panel_client import PanelError, admin_request
from tests.test_panel import backend as backend
from tests.test_panel import button, panel


def trace(status="success"):
    return {
        "engine": "v2",
        "model": "openai/synthetic",
        "status": status,
        "tools": [{"name": "load_skill", "skill_id": "online-communication", "status": "loaded"}],
        **usage_trace([("v2_round_1", ModelUsage(cost_usd=0.01))]),
    }


def test_single_v2_chat_history_draft_and_reset(backend, monkeypatch):
    requests = []

    def reply(settings, method, path, payload):
        assert settings.panel_request_timeout > 2 * (
            settings.connect_timeout + settings.openrouter_read_timeout
        )
        requests.append((path, deepcopy(payload)))
        state = deepcopy(payload["state"])
        state["history"] += [
            {"direction": "incoming", "text": payload["text"]},
            {"direction": "outgoing", "text": "Ответ"},
        ]
        return {"reply": "Ответ", "state": state, "model": "openai/synthetic", "trace": trace()}

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    assert all(radio.key != "test_chat_engine" for radio in app.radio)
    assert [b.label for b in app.button].count("Тестовый чат") == 1
    app.text_area[0].set_value("Вопрос V2")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and len(app.chat_message) == 2
    assert requests[0][0] == "test-chat/reply"
    assert requests[0][1]["state"]["engine"] == "v2"
    assert len(app.table) == 1
    assert any("online-communication" in item.value for item in app.text)
    previous = deepcopy(app.session_state["test_chat_state"])
    app.text_area[0].set_value("Продолжение")
    button(app, "Отправить сообщение").click().run()
    assert requests[1][1]["state"] == previous
    app.session_state[app.text_area[0].key] = "Черновик"
    app.run()
    app.button(key="test_chat_reset").click().run()
    app.run()
    assert not app.chat_message and app.text_area[0].value == "" and len(requests) == 2
    after = app.session_state["test_chat_state"]
    assert after["session_generation"] == previous["session_generation"] + 1
    assert after["session_id"] != previous["session_id"]
    assert after["history"] == [] and after["conversation_id"] == previous["conversation_id"]


@pytest.mark.parametrize("code,http_status", [("empty_completion_text", None), ("http_error", 401)])
def test_panel_v2_error_keeps_draft_history_and_displays_usage(
    backend, monkeypatch, code, http_status
):
    diagnostics = trace("failed")
    diagnostics["error"] = {"code": code, "stage": "v2_round_2"}
    if http_status is not None:
        diagnostics["error"]["http_status"] = http_status

    def fail(*args):
        raise PanelError("Синтетическая ошибка", usage_trace=diagnostics)

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", fail)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    before = deepcopy(app.session_state["test_chat_state"])
    app.text_area[0].set_value("Сохранить")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception
    assert app.error[0].value == "Не удалось отправить ответ. Попробуйте ещё раз."
    assert app.text_area[0].value == "Сохранить" and len(app.table) == 1
    assert app.session_state["test_chat_state"] == before
    assert not app.chat_message
    texts = [item.value for item in app.text]
    assert "Итог: Ошибка" in texts
    assert f"Причина: {code}" in texts and "Этап: Раунд 2" in texts
    assert "Общая стоимость: $0.01 USD" in texts
    assert ("HTTP: 401" in texts) is (http_status == 401)


def test_panel_client_does_not_infer_key_failure_from_missing_text():
    diagnostics = trace("failed")
    diagnostics["error"] = {"code": "empty_completion_text", "stage": "v2_round_2"}
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            409, json={"error_code": "empty_completion_text", "usage_trace": diagnostics}
        )

    with pytest.raises(PanelError) as caught:
        admin_request(
            Settings(admin_token="synthetic"),
            "POST",
            "test-chat/reply",
            transport=httpx.MockTransport(handler),
        )
    assert len(requests) == 1
    assert caught.value.usage_trace == diagnostics
    assert "OpenRouter" not in str(caught.value) and "ключ" not in str(caught.value)


@pytest.mark.parametrize("with_skill", [False, True])
@pytest.mark.parametrize("failed", [False, True])
def test_panel_v2_shows_document_id_status_and_round_costs(
    backend, monkeypatch, with_skill, failed
):
    def reply(settings, method, path, payload):
        diagnostics = trace("failed" if failed else "success")
        diagnostics["tools"] = (diagnostics["tools"] if with_skill else []) + [
            {"name": "read_knowledge", "document_id": "delivery-by", "status": "read"}
        ]
        diagnostics.update(
            usage_trace(
                [
                    ("v2_round_1", ModelUsage(cost_usd=0.01)),
                    ("v2_round_2", ModelUsage(cost_usd=0.02)),
                ]
            )
        )
        if failed:
            raise PanelError("Синтетическая ошибка", usage_trace=diagnostics)
        state = deepcopy(payload["state"])
        state["history"] = [
            {"direction": "incoming", "text": payload["text"]},
            {"direction": "outgoing", "text": "Ответ"},
        ]
        return {"reply": "Ответ", "state": state, "model": "openai/synthetic", "trace": diagnostics}

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    app.text_area[0].set_value("Доставка в Минск?")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception
    texts = [item.value for item in app.text]
    assert "Документ: delivery-by · read" in texts
    assert ("Навык: online-communication · loaded" in texts) is with_skill
    assert ("Навык не загружался." in texts) is not with_skill
    assert len(app.table) == 1 and len(app.table[0].value) == 2
    assert "Общая стоимость: $0.03 USD" in texts


@pytest.mark.parametrize(
    "stale", ["engine", "session", "conversation", "generation", "reset", "revision"]
)
def test_panel_v2_discards_stale_results(backend, monkeypatch, stale):
    app = panel()
    app.button(key="test_chat_tab").click().run()

    def reply(settings, method, path, payload):
        state = deepcopy(payload["state"])
        if stale == "engine":
            state["engine"] = "current"
        elif stale == "session":
            state["session_id"] = "f" * 32
        elif stale == "conversation":
            state["conversation_id"] = "f" * 32
        elif stale == "generation":
            state["session_generation"] += 1
        elif stale == "reset":
            from ai_consultant_bot.model_sandbox_panel import reset_test_chat

            reset_test_chat()
        elif stale == "revision":
            import streamlit as st

            st.session_state["test_chat_revision"] += 1
        state["lead"]["name"] = "Поздняя карточка"
        state["contact_status"] = "contact_refused"
        return {
            "reply": "Поздний ответ",
            "state": state,
            "model": "openai/synthetic",
            "trace": trace(),
        }

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply)
    app.text_area[0].set_value("Вопрос")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception
    assert app.session_state["test_chat_messages"] == []
    assert app.session_state["test_chat_state"]["lead"]["name"] is None
    assert app.session_state["test_chat_state"]["contact_status"] == "active"


def test_panel_card_seven_fields_persistence_phone_failure_and_reset(backend, monkeypatch):
    from ai_consultant_bot.ai_core.lead_extraction import EXTRACTION_TIMEOUT, empty_lead
    from ai_consultant_bot.model_sandbox_panel import LEAD_LABELS

    replies = []
    filled = {
        "name": "Анна",
        "phone": "+375294911911",
        "furniture_type": "диван угловой",
        "dimensions": "350 х 120",
        "budget": "6000 BYN",
        "city": "Слуцк",
        "purchase_time": "3 мес",
    }

    def reply(settings, method, path, payload):
        assert settings.panel_request_timeout >= (
            2 * (settings.connect_timeout + settings.openrouter_read_timeout)
            + EXTRACTION_TIMEOUT
            + 5
        )
        state = deepcopy(payload["state"])
        if replies:
            assert state["lead"] == filled
        state["lead"] = filled
        state["contact_status"] = "phone_received"
        state["history"] += [
            {"direction": "incoming", "text": payload["text"]},
            {"direction": "outgoing", "text": "Готовый ответ"},
        ]
        diagnostics = trace()
        diagnostics["lead_extraction"] = {"status": "failed" if replies else "success"}
        replies.append(payload)
        return {
            "reply": "Готовый ответ",
            "state": state,
            "model": "openai/synthetic",
            "trace": diagnostics,
        }

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    assert all(
        label in [caption.value for caption in app.caption] for label in LEAD_LABELS.values()
    )
    assert [item.value for item in app.text].count("—") == 7
    for text in ("Сведения клиента", "Продолжение"):
        app.text_area[0].set_value(text)
        button(app, "Отправить сообщение").click().run()
        assert not app.exception
        assert app.session_state["test_chat_state"]["lead"] == filled
        texts = [item.value for item in app.text]
        assert "Телефон получен" in [item.value for item in app.caption]
        assert "+375 29 491-19-11" in texts
        assert all(value in texts for key, value in filled.items() if key != "phone")
    assert "Карточка клиента: Ошибка извлечения" in texts
    assert len(app.chat_message) == 4
    app.button(key="test_chat_reset").click().run()
    assert app.session_state["test_chat_state"]["lead"] == empty_lead()
    assert app.session_state["test_chat_state"]["contact_status"] == "active"
    assert "Контакт не получен" in [item.value for item in app.caption]
    assert not app.chat_message and not app.table
    assert [item.value for item in app.text].count("—") == 7


def test_panel_displays_eight_skill_ids_three_cost_stages_and_refusal(backend, monkeypatch):
    from ai_consultant_bot.ai_core.skills import SKILLS

    batches = [list(SKILLS)[:4], list(SKILLS)[4:]]

    def reply(settings, method, path, payload):
        diagnostics = trace()
        diagnostics["tools"] = [
            {"name": "load_skill", "skill_id": key, "status": "loaded"} for key in batches.pop(0)
        ]
        diagnostics["lead_extraction"] = {"status": "success"}
        diagnostics.update(
            usage_trace(
                [
                    ("lead_extraction", ModelUsage(cost_usd=0.01)),
                    ("v2_round_1", ModelUsage(cost_usd=0.02)),
                    ("v2_round_2", ModelUsage(cost_usd=0.03)),
                ]
            )
        )
        state = deepcopy(payload["state"])
        state["contact_status"] = "contact_refused"
        return {"reply": "Ответ", "state": state, "model": "openai/synthetic", "trace": diagnostics}

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    for text in ("телефон не оставлю", "Сколько стоит?"):
        app.text_area[0].set_value(text)
        button(app, "Отправить сообщение").click().run()
        assert not app.exception
    assert "Отказ от контакта" in [item.value for item in app.caption]
    texts = [item.value for item in app.text]
    assert all(f"Навык: {key} · loaded" in texts for key in SKILLS)
    assert len(app.table) == 2 and all(len(table.value) == 3 for table in app.table)
    assert all(item.value != "Телефон получен" for item in app.caption)
    app.button(key="test_chat_reset").click().run()
    assert "Контакт не получен" in [item.value for item in app.caption]
    assert not app.table


def test_reset_discards_late_error_and_its_cost_display(backend, monkeypatch):
    def fail(*args):
        from ai_consultant_bot.model_sandbox_panel import reset_test_chat

        reset_test_chat()
        raise PanelError("Поздняя ошибка", usage_trace=trace("failed"))

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", fail)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    app.text_area[0].set_value("Вопрос")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and not app.error and not app.table
    assert app.session_state["test_chat_state"]["history"] == []
    assert app.session_state["test_chat_messages"] == []
