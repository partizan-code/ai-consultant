"""Pinned test conversation UI; all generation goes through the authenticated backend."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ai_consultant_bot.ai_core import empty_state
from ai_consultant_bot.ai_core.dialogue_exit import DIALOGUE_STATUS_LABELS, EXIT_REASON_LABELS
from ai_consultant_bot.ai_core.lead_extraction import EXTRACTION_TIMEOUT, empty_lead
from ai_consultant_bot.config import Settings
from ai_consultant_bot.panel_client import PanelError, admin_request
from ai_consultant_bot.phones import format_phone

LEAD_LABELS = {
    "name": "Имя",
    "phone": "Телефон",
    "furniture_type": "Мебель",
    "dimensions": "Размеры",
    "budget": "Бюджет",
    "city": "Город",
    "purchase_time": "Срок покупки",
}
CONTACT_STATUS_LABELS = {
    "active": "Контакт не получен",
    "phone_received": "Телефон получен",
    "contact_refused": "Отказ от контакта",
}

TEST_CHAT_ID = "test"
AGENT_STATUS_LABELS = {"success": "Успешно", "failed": "Ошибка", "skipped": "Пропущено"}
OUTCOME_LABELS = {
    "closed_without_reply": "Диалог завершён — ответ не сформирован",
    "ignored_closed": "Диалог завершён — ответ не сформирован",
    "closing_reply_failed": "Диалог завершён — ошибка последней реплики",
}
LLM_STAGE_LABELS = {
    "v2_round_1": "Раунд 1",
    "v2_round_2": "Раунд 2",
    "lead_extraction": "Карточка клиента",
}
EXTRACTION_STATUS_LABELS = {
    "success": "Успешно",
    "failed": "Ошибка извлечения",
    "timeout": "Превышено время извлечения",
    "invalid_response": "Некорректный ответ",
    "skipped": "Пропущено",
}
USAGE_STATUS_LABELS = {
    "available": "Доступен",
    "partial": "Частичный",
    "unavailable": "Недоступен",
}


def _usd(value: float) -> str:
    # Significant digits preserve even sub-nanodollar costs and real zero values.
    return format(Decimal(f"{value:.12g}"), "f")


def show_llm_usage(trace: dict) -> None:
    calls, summary = trace.get("llm_calls"), trace.get("usage_summary")
    if calls is None or summary is None:
        return
    st.caption("Расходы LLM по этапам (USD)")
    st.table(
        [
            {
                "Этап": LLM_STAGE_LABELS.get(call["stage"], call["stage"]),
                "Модель": call["model"] if call["model"] is not None else "—",
                "Provider": call["provider"] if call["provider"] is not None else "—",
                "Input": str(call["input_tokens"]) if call["input_tokens"] is not None else "—",
                "Output": str(call["output_tokens"]) if call["output_tokens"] is not None else "—",
                "USD": _usd(call["cost_usd"]) if call["cost_usd"] is not None else "—",
                "Usage": USAGE_STATUS_LABELS[call["usage_status"]],
            }
            for call in calls
        ]
    )
    if summary["cost_complete"]:
        st.text(f"Общая стоимость: ${_usd(summary['total_cost_usd'])} USD")
    else:
        missing = ", ".join(
            LLM_STAGE_LABELS.get(stage, stage) for stage in summary["missing_cost_stages"]
        )
        st.text(
            f"Известная стоимость: ${_usd(summary['known_cost_usd'])} USD. "
            f"Итог неполный — стоимость {missing} недоступна."
        )
    for key, label in (("total_input_tokens", "Входные"), ("total_output_tokens", "Выходные")):
        value = summary[key]
        st.text(f"{label} токены всего: {value if value is not None else 'недоступно'}")


def show_agent_work(trace: dict | None) -> None:
    with st.expander("Работа агентов", expanded=False):
        if trace is None:
            st.caption("Диагностика недоступна для этого ответа.")
            return
        show_v2_work(trace)


def show_v2_work(trace: dict) -> None:
    if label := OUTCOME_LABELS.get(trace.get("outcome")):
        st.caption(label)
    if status := trace.get("dialogue_status"):
        st.text(DIALOGUE_STATUS_LABELS[status])
    if reason := trace.get("exit_reason"):
        st.text("Завершение: " + EXIT_REASON_LABELS[reason])
    if "non_target_streak" in trace:
        st.text(f"Подтверждения нецелевого обращения: {trace['non_target_streak']}")
    st.text("Модель: " + trace["model"])
    st.text("Итог: " + AGENT_STATUS_LABELS.get(trace["status"], trace["status"]))
    if error := trace.get("error"):
        st.text("Причина: " + error["code"])
        st.text("Этап: " + LLM_STAGE_LABELS.get(error["stage"], error["stage"]))
        if error.get("http_status") is not None:
            st.text(f"HTTP: {error['http_status']}")
    if extraction := trace.get("lead_extraction"):
        st.text("Карточка клиента: " + EXTRACTION_STATUS_LABELS[extraction["status"]])
    for tool in trace["tools"]:
        if tool["name"] == "load_skill":
            st.text(f"Навык: {tool['skill_id']} · {tool['status']}")
        elif tool["name"] == "read_knowledge":
            st.text(f"Документ: {tool['document_id']} · {tool['status']}")
    if not any(tool["name"] == "load_skill" for tool in trace["tools"]):
        st.text("Навык не загружался.")
    show_llm_usage(trace)


def reset_test_chat() -> None:
    # A new form identity prevents a previous submission from replaying.
    st.session_state["test_chat_revision"] = st.session_state.get("test_chat_revision", 0) + 1
    state = empty_state()
    previous = st.session_state.get("test_chat_state")
    if previous is not None:
        state["conversation_id"] = previous["conversation_id"]
        state["session_generation"] = previous["session_generation"] + 1
    st.session_state["test_chat_state"] = state
    st.session_state["test_chat_messages"] = []
    st.session_state["test_chat_draft"] = ""
    st.session_state.pop("test_chat_model", None)


def show_test_chat(
    settings: Settings,
    client_card: DeltaGenerator,
    render_messages: Callable,
    create_history: Callable[[], tuple[DeltaGenerator, DeltaGenerator]],
) -> None:
    # Streamlit discards widgets that are not rendered. Keep drafts separately.
    prefix = "test_chat"
    saved_revision = st.session_state.get("test_chat_revision")
    editor_key = f"test_chat_text_{saved_revision}"
    if editor_key in st.session_state:
        st.session_state["test_chat_draft"] = st.session_state[editor_key]
    if "test_chat_state" not in st.session_state:
        reset_test_chat()
    state = deepcopy(st.session_state[f"{prefix}_state"])
    revision = st.session_state[f"{prefix}_revision"]
    editor_key = f"{prefix}_text_{revision}"
    if editor_key not in st.session_state:
        st.session_state[editor_key] = st.session_state[f"{prefix}_draft"]

    def current_request() -> bool:
        return (
            st.session_state[f"{prefix}_revision"] == revision
            and st.session_state[f"{prefix}_state"] == state
        )

    with client_card.container(border=False, key="client_card"):
        st.subheader("Карточка клиента")
        contact_status = state.get(
            "contact_status", "phone_received" if state.get("lead", {}).get("phone") else "active"
        )
        st.caption(CONTACT_STATUS_LABELS[contact_status])
        st.caption(DIALOGUE_STATUS_LABELS[state.get("dialogue_status", "active")])
        if reason := state.get("exit_reason"):
            st.caption(EXIT_REASON_LABELS[reason])
        for field, label in LEAD_LABELS.items():
            with st.container(gap=2):
                st.caption(label)
                value = state.get("lead", empty_lead())[field]
                st.text((format_phone(value) if field == "phone" else value) or "—")
        st.caption("Модель и расходы отображаются в диагностике каждого ответа.")
    with st.container(border=False, key="conversation_window"):
        with st.container(horizontal=True, vertical_alignment="center", key="conversation_header"):
            st.subheader("Тестовый чат")
        detail = {"messages": st.session_state[f"{prefix}_messages"]}
        history, pending_message = create_history()
        render_messages(settings, -1, detail, history)
        with st.container(key="reply_composer"):
            with st.form(f"{prefix}_form_{revision}"):
                text = st.text_area(
                    "Сообщение тестового клиента",
                    label_visibility="collapsed",
                    placeholder="Введите сообщение от лица клиента… Enter — отправить, Shift+Enter — новая строка.",
                    max_chars=settings.history_context_chars,
                    key=editor_key,
                )
                with st.container(
                    horizontal=True,
                    horizontal_alignment="distribute",
                    key="test_chat_actions",
                ):
                    submitted = st.form_submit_button(
                        "Отправить сообщение", key=f"reply_send_{prefix}_{revision}"
                    )
                    st.form_submit_button(
                        "Очистить чат",
                        key=f"{prefix}_reset",
                        on_click=reset_test_chat,
                    )
            if submitted:
                if not text.strip():
                    st.info("Введите сообщение.")
                    return
                request_settings = replace(
                    settings,
                    panel_request_timeout=max(
                        settings.panel_request_timeout,
                        2 * (settings.openrouter_read_timeout + settings.connect_timeout)
                        + EXTRACTION_TIMEOUT
                        + 5,
                    ),
                )
                now = datetime.now(UTC).isoformat()
                incoming = {
                    "direction": "incoming",
                    "text": text,
                    "occurred_at": now,
                    "imported": False,
                }
                render_messages(
                    settings,
                    -1,
                    {
                        "messages": [
                            {**incoming, "pending": "Ожидание ответа…"},
                        ]
                    },
                    pending_message,
                    initialize_scroll=False,
                )
                try:
                    with st.spinner("Лейла готовит ответ…"):
                        result = admin_request(
                            request_settings,
                            "POST",
                            "test-chat/reply",
                            {"text": text, "state": state},
                        )
                except PanelError as error:
                    pending_message.empty()
                    if not current_request():
                        return
                    st.error("Не удалось отправить ответ. Попробуйте ещё раз.")
                    with st.expander("Работа агентов", expanded=False):
                        if error.usage_trace is not None:
                            show_v2_work(error.usage_trace)
                        else:
                            st.text(str(error))
                    return
                if (
                    not current_request()
                    or result["state"].get("engine") != state.get("engine")
                    or result["state"]["session_id"] != state["session_id"]
                    or result["state"]["conversation_id"] != state["conversation_id"]
                    or result["state"]["session_generation"] != state["session_generation"]
                ):
                    pending_message.empty()
                    return
                additions = [incoming]
                if result["reply"] is not None:
                    additions.append(
                        {
                            "direction": "outgoing",
                            "text": result["reply"],
                            "trace": result.get("trace"),
                            "occurred_at": datetime.now(UTC).isoformat(),
                            "imported": False,
                        }
                    )
                else:
                    incoming["trace"] = result.get("trace")
                st.session_state[f"{prefix}_messages"] = (
                    st.session_state[f"{prefix}_messages"] + additions
                )[-settings.panel_page_size :]
                st.session_state[f"{prefix}_state"] = result["state"]
                st.session_state[f"{prefix}_model"] = result["model"]
                st.session_state[f"{prefix}_draft"] = ""
                st.session_state[f"{prefix}_revision"] = revision + 1
                st.session_state["chat_scroll_revision"] = (
                    st.session_state.get("chat_scroll_revision", 0) + 1
                )
                st.rerun()
