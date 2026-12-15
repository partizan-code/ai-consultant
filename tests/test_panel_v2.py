"""Streamlit mode isolation and stale response handling without a live backend."""

from copy import deepcopy

import pytest

from ai_consultant_bot.model_usage import ModelUsage, usage_trace
from ai_consultant_bot.panel_client import PanelError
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


def test_panel_v2_routes_histories_drafts_and_reset_are_independent(backend, monkeypatch):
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
        return {
            "reply": "Ответ",
            "state": state,
            "model": "openai/synthetic",
            "trace": trace() if "v2" in path else None,
        }

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", reply)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    assert app.radio(key="test_chat_engine").value == "Текущий"
    app.text_area[0].set_value("Текущий вопрос")
    button(app, "Отправить сообщение").click().run()
    current = deepcopy(app.session_state["test_chat_state"])
    # AppTest omits unsubmitted form values, so seed the stored editor value.
    app.session_state[app.text_area[0].key] = "Черновик текущего"
    app.run()
    app.radio(key="test_chat_engine").set_value("V2").run()
    assert not app.exception and not app.chat_message and app.text_area[0].value == ""
    app.text_area[0].set_value("Вопрос V2")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and len(app.chat_message) == 2
    assert requests[0][0] == "test-chat/reply" and requests[1][0] == "test-chat/v2/reply"
    assert requests[1][1]["state"]["engine"] == "v2"
    assert len(app.table) == 1
    assert any("online-communication" in item.value for item in app.text)
    assert app.session_state["test_chat_state"] == current
    previous = deepcopy(app.session_state["test_chat_v2_state"])
    app.session_state[app.text_area[0].key] = "Черновик V2"
    app.run()
    app.radio(key="test_chat_engine").set_value("Текущий").run()
    assert app.text_area[0].value == "Черновик текущего" and len(app.chat_message) == 2
    app.radio(key="test_chat_engine").set_value("V2").run()
    assert app.text_area[0].value == "Черновик V2"
    app.button(key="test_chat_v2_reset").click().run()
    app.run()
    assert not app.chat_message and app.text_area[0].value == "" and len(requests) == 2
    after = app.session_state["test_chat_v2_state"]
    assert after["session_generation"] == previous["session_generation"] + 1
    assert after["session_id"] != previous["session_id"]
    assert app.session_state["test_chat_state"] == current


def test_panel_v2_error_keeps_draft_history_and_displays_usage(backend, monkeypatch):
    def fail(*args):
        raise PanelError("Синтетическая ошибка", usage_trace=trace("failed"))

    monkeypatch.setattr("ai_consultant_bot.model_sandbox_panel.admin_request", fail)
    app = panel()
    app.button(key="test_chat_tab").click().run()
    app.radio(key="test_chat_engine").set_value("V2").run()
    before = deepcopy(app.session_state["test_chat_v2_state"])
    app.text_area[0].set_value("Сохранить")
    button(app, "Отправить сообщение").click().run()
    assert not app.exception and app.error[0].value == "Синтетическая ошибка"
    assert app.text_area[0].value == "Сохранить" and len(app.table) == 1
    assert app.session_state["test_chat_v2_state"] == before
    assert not app.chat_message


@pytest.mark.parametrize("stale", ["engine", "session", "generation", "reset", "mode"])
def test_panel_v2_discards_stale_results(backend, monkeypatch, stale):
    app = panel()
    app.button(key="test_chat_tab").click().run()
    app.radio(key="test_chat_engine").set_value("V2").run()

    def reply(settings, method, path, payload):
        state = deepcopy(payload["state"])
        if stale == "engine":
            state["engine"] = "current"
        elif stale == "session":
            state["session_id"] = "f" * 32
        elif stale == "generation":
            state["session_generation"] += 1
        elif stale == "reset":
            from ai_consultant_bot.model_sandbox_panel import reset_test_chat

            reset_test_chat("v2")
        else:
            # Simulate another rerun changing the selected mode during the request.
            from streamlit.runtime.scriptrunner import get_script_run_ctx

            ctx = get_script_run_ctx()
            ctx.session_state._state._new_session_state["test_chat_engine"] = "Текущий"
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
    assert app.session_state["test_chat_v2_messages"] == []
