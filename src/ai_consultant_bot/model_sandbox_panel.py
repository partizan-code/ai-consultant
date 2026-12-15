"""Pinned test conversation UI; all generation goes through the authenticated backend."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ai_consultant_bot.ai_core_v2 import empty_state as empty_v2_state
from ai_consultant_bot.config import Settings
from ai_consultant_bot.panel_client import PanelError, admin_request
from ai_consultant_bot.phones import format_phone
from ai_consultant_bot.storage import Lead

TEST_CHAT_ID = "test"
AGENT_STAGE_LABELS = {
    "decision": "Decision Layer",
    "routing": "Выбор маршрута (Router)",
    "knowledge": "Поиск источников (Knowledge)",
    "support": "Ответ по источникам (Support)",
    "sales": "Продажная консультация (Sales)",
    "legacy_consultation": "Консультация (Legacy)",
    "composition": "Сборка ответа (Composer)",
    "validation": "Проверка ответа (Validator)",
}
AGENT_STATUS_LABELS = {
    "fallback": "Переход к Legacy",
    "success": "Успешно",
    "needs_clarification": "Нужно уточнение",
    "insufficient_evidence": "Недостаточно данных",
    "failed": "Ошибка",
}
QUERY_PLANNER_STATUS_LABELS = {
    "planned": "Поисковые запросы подготовлены",
    "original_text_fallback": "Использованы исходное очищенное сообщение и история",
}
LLM_STAGE_LABELS = {
    "decision": "Decision",
    "query_planner": "Query Planner",
    "support": "Support",
    "sales": "Sales",
    "legacy_consultation": "Legacy",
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
        if trace.get("engine") == "v2":
            show_v2_work(trace)
            return
        st.text("ID запроса: " + trace["request_id"])
        st.text("Маршрут: " + trace["workflow_id"])
        st.text("Итог: " + AGENT_STATUS_LABELS.get(trace["status"], trace["status"]))
        decision = trace.get("decision")
        if decision:
            for key, label in (
                ("model", "Decision Model"),
                ("provider", "Provider"),
                ("confidence", "Confidence"),
                ("needs_clarification_noul", "Noul: необходимость уточнения"),
                ("multiple_intents_noul", "Noul: несколько намерений"),
                ("ambiguous_probability", "Probability: ambiguous"),
                ("intent", "Intent"),
                ("workflow", "Workflow"),
                ("reason_code", "Код намерения"),
                ("error_code", "Ошибка Decision"),
            ):
                if decision.get(key) is not None:
                    st.text(f"{label}: {decision[key]}")
            if decision.get("routing_reasons"):
                st.text("Причина маршрутизации: " + ", ".join(decision["routing_reasons"]))
        show_llm_usage(trace)
        for index, step in enumerate(trace["steps"], start=1):
            label = AGENT_STAGE_LABELS.get(step["stage"], step["stage"])
            status = AGENT_STATUS_LABELS.get(step["status"], step["status"])
            st.text(f"{index}. {label} — {status}")
            planner_status = QUERY_PLANNER_STATUS_LABELS.get(step.get("query_planner_status"))
            if planner_status is not None:
                st.text(f"Планирование запросов (Planner): {planner_status}")
        st.caption("Использованные источники")
        for source in trace["sources"]:
            st.text(f"{source['source']} · {source['evidence_id']}")
        if trace["workflow_id"] in ("legacy_consultation", "sales"):
            specialist = LLM_STAGE_LABELS[trace["workflow_id"]]
            st.caption(
                f"{specialist} не отмечает использованные фрагменты. "
                "Документы, переданные в контекст консультации:"
            )
            for source in trace["context_sources"]:
                st.text(source)
            if not trace["context_sources"]:
                st.text("Документы не передавались.")
        elif not trace["sources"]:
            st.text("Ответ без ссылок на источники.")
        details = trace.get("knowledge_support")
        if details is not None:
            retrieval, support = details["retrieval"], details["support"]
            st.caption("Planner: фактические поисковые запросы")
            status = retrieval["planner_status"]
            st.text(
                "Статус Planner: "
                + QUERY_PLANNER_STATUS_LABELS.get(status, status or "Без Planner")
            )
            st.text(f"Количество запросов: {len(retrieval['queries'])}")
            for index, query in enumerate(retrieval["queries"], start=1):
                st.text(f"{index}. {query}")
            st.caption("Retrieval: все найденные фрагменты (в пределах лимита выдачи)")
            selected = set(support["selected_evidence_ids"])
            for item in retrieval["evidence"]:
                usage = "Выбран Support" if item["evidence_id"] in selected else "Не выбран Support"
                st.text(
                    f"{item['source']} · {item['evidence_id']} · "
                    f"relevance={item['relevance']:.4f} · {usage}"
                )
                st.text(item["text"])
            if not retrieval["evidence"]:
                st.text("Фрагменты не найдены.")
            st.caption("Support: ссылки, заявленные моделью в ответе")
            st.text("SupportKind: " + support["kind"])
            st.text(
                "Выбранные Evidence ID: " + (", ".join(support["selected_evidence_ids"]) or "—")
            )
            st.text(
                "Не выбранные Evidence ID: " + (", ".join(support["unused_evidence_ids"]) or "—")
            )


def show_v2_work(trace: dict) -> None:
    st.text("Модель: " + trace["model"])
    st.text("Итог: " + AGENT_STATUS_LABELS.get(trace["status"], trace["status"]))
    for tool in trace["tools"]:
        st.text(f"Навык: {tool['skill_id']} · {tool['status']}")
    if not trace["tools"]:
        st.text("Навык не загружался.")
    show_llm_usage(trace)


def empty_test_state() -> dict:
    return {
        "history": [],
        "lead": asdict(Lead()),
        "payment_options_mentioned": False,
        "conversation_id": uuid4().hex,
        "session_id": uuid4().hex,
        "session_generation": 0,
    }


def reset_test_chat(engine: str = "current") -> None:
    # Change the editor/form identity too, so a previous submission cannot replay.
    prefix = "test_chat_v2" if engine == "v2" else "test_chat"
    st.session_state[f"{prefix}_revision"] = st.session_state.get(f"{prefix}_revision", 0) + 1
    state = empty_v2_state() if engine == "v2" else empty_test_state()
    previous = st.session_state.get(f"{prefix}_state")
    if previous is not None:
        state["conversation_id"] = previous.get("conversation_id", state["conversation_id"])
        state["session_generation"] = previous.get("session_generation", 0) + 1
    st.session_state[f"{prefix}_state"] = state
    st.session_state[f"{prefix}_messages"] = []
    st.session_state[f"{prefix}_draft"] = ""
    st.session_state.pop(f"{prefix}_model", None)


def show_test_chat(
    settings: Settings,
    client_card: DeltaGenerator,
    lead_labels: dict[str, str],
    render_messages: Callable,
    create_history: Callable[[], tuple[DeltaGenerator, DeltaGenerator]],
) -> None:
    # Streamlit discards widgets that are not rendered. Keep drafts separately.
    for saved_prefix in ("test_chat", "test_chat_v2"):
        saved_revision = st.session_state.get(f"{saved_prefix}_revision")
        editor_key = f"{saved_prefix}_text_{saved_revision}"
        if editor_key in st.session_state:
            st.session_state[f"{saved_prefix}_draft"] = st.session_state[editor_key]
    mode = "Текущий"
    if settings.environment in {"local", "staging"}:
        mode = st.radio(
            "Режим тестового чата", ["Текущий", "V2"], horizontal=True, key="test_chat_engine"
        )
    engine = "v2" if mode == "V2" else "current"
    prefix = "test_chat_v2" if engine == "v2" else "test_chat"
    if f"{prefix}_state" not in st.session_state:
        reset_test_chat(engine)
    state = deepcopy(st.session_state[f"{prefix}_state"])
    revision = st.session_state[f"{prefix}_revision"]
    editor_key = f"{prefix}_text_{revision}"
    if editor_key not in st.session_state:
        st.session_state[editor_key] = st.session_state[f"{prefix}_draft"]
    with client_card.container(border=False, key="client_card"):
        if engine == "current":
            st.subheader("Карточка клиента")
            st.caption("Тестовый клиент")
            for key, label in lead_labels.items():
                with st.container(gap=2):
                    st.caption(label)
                    value = state["lead"][key]
                    st.text((format_phone(value) if key == "phone" else value) or "—")
        else:
            st.subheader("V2 · текстовый диалог")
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
                        args=(engine,),
                    )
            if submitted:
                if not text.strip():
                    st.info("Введите сообщение.")
                    return
                request_settings = replace(
                    settings,
                    panel_request_timeout=max(
                        settings.panel_request_timeout,
                        settings.decision_timeout
                        + 2 * (settings.openrouter_read_timeout + settings.connect_timeout)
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
                            "test-chat/v2/reply" if engine == "v2" else "test-chat/reply",
                            {"text": text, "state": state},
                        )
                except PanelError as error:
                    pending_message.empty()
                    st.error(str(error))
                    if error.usage_trace is not None:
                        with st.expander("Работа агентов", expanded=False):
                            if engine == "v2":
                                show_v2_work(error.usage_trace)
                            else:
                                show_llm_usage(error.usage_trace)
                    return
                if (
                    st.session_state.get("test_chat_engine", "Текущий") != mode
                    or st.session_state[f"{prefix}_revision"] != revision
                    or st.session_state[f"{prefix}_state"]["session_id"] != state["session_id"]
                    or st.session_state[f"{prefix}_state"]["session_generation"]
                    != state["session_generation"]
                    or result["state"].get("engine") != state.get("engine")
                    or result["state"]["session_id"] != state["session_id"]
                    or result["state"]["conversation_id"] != state["conversation_id"]
                    or result["state"]["session_generation"] != state["session_generation"]
                ):
                    return
                additions = [
                    incoming,
                    {
                        "direction": "outgoing",
                        "text": result["reply"],
                        "trace": result.get("trace"),
                        "occurred_at": datetime.now(UTC).isoformat(),
                        "imported": False,
                    },
                ]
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
