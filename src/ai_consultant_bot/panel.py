"""Administrator views through the backend, including the pinned isolated test chat."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ai_consultant_bot.ai_core.decision import (
    DECISION_PROMPT_MAX_CHARS,
    DEFAULT_DECISION_CLARIFICATION_POLICY,
    DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY,
    DEFAULT_DECISION_POLICY,
)
from ai_consultant_bot.ai_core.query_planner import (
    DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
    QUERY_PLANNER_PROMPT_MAX_CHARS,
)
from ai_consultant_bot.ai_core.sales import DEFAULT_SALES_SYSTEM_PROMPT, SALES_PROMPT_MAX_CHARS
from ai_consultant_bot.ai_core.support import (
    DEFAULT_SUPPORT_SYSTEM_PROMPT,
    SUPPORT_PROMPT_MAX_CHARS,
)
from ai_consultant_bot.config import Settings, load_settings
from ai_consultant_bot.model_sandbox_panel import TEST_CHAT_ID, show_agent_work, show_test_chat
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
STATUS_LABELS = {
    "sent": "Принят каналом",
    "failed": "Ошибка",
    "unknown": "Результат неизвестен — повтор заблокирован",
    "blocked": "Отправка заблокирована",
}
CHAT_SCROLL_SCRIPT = Path(__file__).with_name("chat_scroll.js").read_text(encoding="utf-8")
CHAT_KEYBOARD_SCRIPT = Path(__file__).with_name("chat_keyboard.js").read_text(encoding="utf-8")
PANEL_STYLES = """
<style>
    .st-key-chat_scroll_init { display: none; }
    .st-key-reply_composer [data-testid="InputInstructions"] > span:first-child:not(:only-child) {
        display: none;
    }
    .st-key-reply_composer [data-testid="InputInstructions"] > span:nth-child(2)::before {
        display: none;
    }
    /* Keep content below Streamlit's fixed toolbar. */
    .block-container { padding-top: 4rem; }
    .block-container :is(h1, h2, h3, h4, h5, h6) {
        font-size: 1.125rem;
        line-height: 1.35;
    }
    .st-key-panel_header [data-testid="stVerticalBlock"] { gap: 0.35rem; }
    .st-key-panel_header h1 {
        padding: 0;
        margin: 0;
    }
    .st-key-panel_header hr { margin: 0.35rem 0; }
    /* Horizontal layouts remove heading padding; normalize all three column titles. */
    :is(.st-key-chat_tabs, .st-key-conversation_header, .st-key-client_card)
        [data-testid="stHeading"] {
        min-height: 2.5rem;
        display: flex;
        align-items: center;
    }
    :is(.st-key-chat_tabs, .st-key-conversation_header, .st-key-client_card)
        [data-testid="stHeading"] [data-testid="stMarkdownContainer"] {
        margin-bottom: 0;
    }
    :is(.st-key-chat_tabs, .st-key-conversation_header, .st-key-client_card)
        [data-testid="stHeading"] h3 {
        padding: 0;
        margin: 0;
    }
    .st-key-chat_tabs button { text-align: left; justify-content: flex-start; }
    .st-key-chat_tabs [data-testid="stVerticalBlock"] { gap: 0.4rem; }
    .st-key-test_chat_actions { flex-direction: row-reverse; }
    /* Streamlit inserts layout wrappers between keyed containers and columns. */
    .st-key-chat_layout [data-testid="stColumn"] {
        box-sizing: border-box;
        padding-inline: 1rem;
    }
    .st-key-chat_layout [data-testid="stColumn"]:has(.st-key-chat_tabs) {
        padding-left: 0;
    }
    .st-key-chat_layout [data-testid="stColumn"]:has(.st-key-client_card) {
        padding-right: 0;
    }
    @media (min-width: 641px) {
        /* Reserve the viewport once, including the toolbar clearance and bottom padding. */
        .block-container:has(.st-key-chat_layout) {
            box-sizing: border-box;
            height: 100dvh;
            min-height: 0;
            padding-bottom: 0.75rem;
            display: flex;
            flex-direction: column;
            overflow: hidden;
        }
        /* Carry the available height through Streamlit's layout and fragment wrappers.
           The columns must also stretch before any conversation is selected. */
        .block-container :is(
            [data-testid="stLayoutWrapper"], [data-testid="stVerticalBlock"]
        ):has(.st-key-chat_layout),
        .st-key-chat_layout,
        .st-key-chat_layout :is(
            [data-testid="stLayoutWrapper"], [data-testid="stVerticalBlock"],
            [data-testid="stHorizontalBlock"]
        ):has([data-testid="stColumn"], .st-key-conversation_window),
        .st-key-conversation_window,
        .st-key-conversation_window :is(
            [data-testid="stLayoutWrapper"], [data-testid="stVerticalBlock"]
        ):has(.st-key-chat_thread) {
            flex: 1 1 0;
            min-height: 0;
            height: 100%;
        }
        .st-key-chat_layout [data-testid="stColumn"] {
            display: flex;
            flex-direction: column;
            height: 100%;
            min-height: 0;
            overflow: hidden;
        }
        .st-key-chat_layout [data-testid="stColumn"] {
            min-width: 0;
        }
        .st-key-chat_layout [data-testid="stColumn"]:has(.st-key-conversation_window) {
            border-inline: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.25));
        }
        .st-key-chat_thread {
            height: 100%;
            min-height: 0;
            flex: 1 1 0;
            overflow-y: auto;
            overflow-x: hidden;
        }
        .st-key-conversation_window [data-testid="stLayoutWrapper"]:has(
            > .st-key-reply_composer
        ),
        .st-key-reply_composer {
            flex: 0 0 auto;
            height: auto;
        }
        .st-key-reply_composer textarea {
            resize: none;
        }
        .st-key-chat_layout [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
        .st-key-chat_layout :is(
            [data-testid="stLayoutWrapper"], [data-testid="stVerticalBlock"]
        ):has(.st-key-client_card),
        .st-key-chat_layout :is(
            [data-testid="stLayoutWrapper"], [data-testid="stVerticalBlock"]
        ):has(.st-key-chat_list_scroll) {
            flex: 1 1 0;
            height: 100%;
            min-height: 0;
        }
        .st-key-chat_list_scroll {
            flex: 1 1 0;
            height: 100%;
            min-height: 0;
            overflow-y: auto;
        }
        .st-key-client_card {
            height: 100%;
            min-height: 0;
            overflow-y: auto;
        }
    }
    .st-key-chat_thread {
        border-top: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.25));
        border-bottom: 1px solid var(--st-border-color, rgba(128, 128, 128, 0.25));
        border-radius: 0;
        box-sizing: border-box;
        width: 100%;
        max-width: 100%;
    }
    .st-key-chat_thread [data-testid="stVerticalBlock"] { gap: 0.25rem; }
    .st-key-chat_thread:has([data-testid="stChatMessage"]) [data-testid="stAlert"] {
        display: none;
    }
    .st-key-chat_thread [data-testid="stChatMessage"] {
        padding: 0.45rem 0.65rem;
        gap: 0.5rem;
        border-radius: 0.65rem;
    }
    .st-key-chat_thread [data-testid="stChatMessage"]:has(
        [data-testid="stChatMessageAvatarAssistant"]
    ) {
        width: fit-content;
        max-width: min(70%, 38rem);
        margin-left: auto;
        flex-direction: row-reverse;
    }
    .st-key-chat_thread [data-testid="stChatMessageContent"] {
        margin: 0;
        flex-grow: 0;
    }
    .st-key-chat_thread [data-testid="stChatMessage"]:has(
        [data-testid="stChatMessageAvatarAssistant"]
    ) [data-testid="stCaptionContainer"] {
        text-align: right;
    }
    .st-key-chat_thread [data-testid="stText"] {
        font-size: 0.9rem;
        line-height: 1.35;
    }
    .st-key-chat_thread [data-testid="stCaptionContainer"] {
        /* Streamlit's negative markdown margin assumes a full paragraph margin. */
        margin: 0;
        font-size: 0.68rem;
        line-height: 1.25;
        opacity: 0.65;
    }
    .st-key-chat_thread [data-testid="stCaptionContainer"] p {
        margin: 0;
        font-size: inherit;
        line-height: inherit;
    }
</style>
"""


def format_message_time(value: str) -> str:
    """Format the stored timestamp without changing its time zone."""
    try:
        return datetime.fromisoformat(value).strftime("%d-%m-%Y %H:%M")
    except ValueError:
        return "—"


def page_offset(label: str, total: int, settings: Settings, key: str) -> int:
    pages = max(1, (total + settings.panel_page_size - 1) // settings.panel_page_size)
    if key in st.session_state:
        st.session_state[key] = min(max(1, st.session_state[key]), pages)
    if pages == 1:
        return 0
    page = st.number_input(label, min_value=1, max_value=pages, step=1, key=key)
    return (int(page) - 1) * settings.panel_page_size


def show_result(result: dict) -> None:
    status = result["status"]
    if status == "sent":
        return
    message = STATUS_LABELS.get(status, status)
    if result.get("error_code"):
        message += f" ({result['error_code']})"
    st.warning(message)


def run_history_refresh(function: Callable[..., None], settings: Settings, *args: object) -> None:
    def refresh() -> None:
        function(settings, *args)

    # Streamlit retains a timer for the same function and call site across app reruns.
    # A new identity after sending starts a fresh interval for the history.
    revision = st.session_state.get("chat_refresh_revision", 0)
    refresh.__qualname__ = f"{function.__qualname__}_refresh_{revision}"
    st.fragment(run_every=settings.panel_history_refresh_interval)(refresh)()


def refresh_after_send() -> None:
    st.session_state["chat_refresh_revision"] = st.session_state.get("chat_refresh_revision", 0) + 1
    st.rerun()


def show_chat(settings: Settings, chat_id: int, client_card: DeltaGenerator) -> None:
    # A full rerun opens at the latest message; timer updates follow only at the bottom.
    st.session_state["chat_scroll_revision"] = st.session_state.get("chat_scroll_revision", 0) + 1
    # The timer redraws data and buttons only; the editor keeps its widget state.
    with st.container(border=False, key="conversation_window"):
        st.fragment(run_every=settings.panel_refresh_interval)(show_chat_updates)(
            settings, chat_id, client_card
        )
        history, pending_message = create_chat_history()
        run_history_refresh(show_history_updates, settings, chat_id, history)
        show_manual_reply(settings, chat_id, pending_message)


def show_chat_updates(settings: Settings, chat_id: int, client_card: DeltaGenerator) -> None:
    # Catch inside the fragment too: timer reruns do not enter render_panel's try block.
    try:
        show_chat_data(settings, chat_id, client_card)
    except PanelError as error:
        st.error(str(error))


def show_history_updates(settings: Settings, chat_id: int, history: DeltaGenerator) -> None:
    try:
        show_messages(
            settings, chat_id, admin_request(settings, "GET", f"chats/{chat_id}"), history
        )
    except PanelError as error:
        st.error(str(error))


def change_bot_state(settings: Settings, chat_id: int) -> None:
    try:
        admin_request(
            settings,
            "POST",
            f"chats/{chat_id}/pause",
            {"paused": not st.session_state[f"bot_active_{chat_id}"]},
        )
    except PanelError as error:
        st.session_state[f"bot_state_error_{chat_id}"] = str(error)


def show_chat_data(settings: Settings, chat_id: int, client_card: DeltaGenerator) -> None:
    detail = admin_request(settings, "GET", f"chats/{chat_id}")
    st.session_state[f"chat_attempts_{chat_id}"] = detail["attempts"]
    # Replace the whole card on timer reruns instead of appending to the right column.
    with client_card.container(border=False, key="client_card"):
        st.subheader("Карточка клиента")
        with st.container(gap=2):
            st.caption(detail["chat"].get("profile_label") or "Профиль клиента")
            username = detail["chat"].get("profile_username")
            if username:
                profile_url = detail["chat"].get("profile_url")
                parsed = urlsplit(profile_url or "")
                if (
                    parsed.scheme not in {"http", "https"}
                    or not parsed.hostname
                    or parsed.username
                    or parsed.password
                ):
                    st.text(username)
                    profile_url = None
                if profile_url:
                    st.html(
                        f'<a href="{escape(profile_url, quote=True)}" target="_blank" rel="noopener noreferrer">'
                        f"{escape(username)}</a>"
                    )
            else:
                st.text("—")
        for key, label in LEAD_LABELS.items():
            with st.container(gap=2):
                st.caption(label)
                value = detail["lead"][key]
                st.text((format_phone(value) if key == "phone" else value) or "—")
    paused = bool(detail["chat"]["paused"])
    # Backend state wins after manual replies, timer updates, and failed changes.
    st.session_state[f"bot_active_{chat_id}"] = not paused
    with st.container(horizontal=True, vertical_alignment="center", key="conversation_header"):
        st.subheader("Переписка")
        st.toggle(
            "Бот отключен" if paused else "Бот активен",
            key=f"bot_active_{chat_id}",
            on_change=change_bot_state,
            args=(settings, chat_id),
            width=200,
        )
    if error := st.session_state.pop(f"bot_state_error_{chat_id}", None):
        st.error(error)
    blocked = detail["reply_block_reason"]
    if blocked:
        if blocked == "ambiguous_direct_route":
            st.warning("Найдено несколько каналов для ответа; маршрут требует уточнения.")
        else:
            st.warning("Личный ответ после комментария пока недоступен: " + blocked)


def create_chat_history() -> tuple[DeltaGenerator, DeltaGenerator]:
    # Each fragment owns a stable slot: saved history and the message being sent.
    with st.container(height=420, border=False, key="chat_thread", autoscroll=False):
        return st.empty(), st.empty()


def show_messages(
    settings: Settings,
    chat_id: int,
    detail: dict,
    history: DeltaGenerator,
    *,
    initialize_scroll: bool = True,
) -> None:
    messages = detail["messages"]
    pending = [
        {
            "direction": "outgoing",
            "text": attempt["text"],
            "occurred_at": attempt["created_at"],
            "imported": False,
        }
        for attempt in detail.get("attempts", [])
        if attempt["status"] == "sent" and not attempt["confirmed"]
    ]
    if pending:

        def message_time(message: dict) -> datetime:
            timestamp = datetime.fromisoformat(message["occurred_at"])
            return timestamp if timestamp.tzinfo else timestamp.replace(tzinfo=UTC)

        messages = sorted([*messages, *pending], key=message_time)
    with history.container():
        if not messages:
            st.info("В этом чате пока нет сообщений.")
        for message in messages:
            role = "user" if message["direction"] == "incoming" else "assistant"
            with st.chat_message(role):
                st.text(message["text"] or "[Сообщение без текста]")
                if message.get("post_url"):
                    st.text("Пост: " + message["post_url"])
                if message.get("post_description"):
                    st.text(message["post_description"])
                if message.get("post_owner"):
                    st.text("Автор поста: " + message["post_owner"])
                if message.get("post_photo_url"):
                    st.image(message["post_photo_url"], width=260)
                st.caption(
                    format_message_time(message["occurred_at"])
                    + (" · импорт" if message["imported"] else "")
                    + (" · " + message["pending"] if message.get("pending") else "")
                )
                if chat_id == -1 and role == "assistant":
                    show_agent_work(message.get("trace"))
    if initialize_scroll:
        with st.container(key="chat_scroll_init"):
            revision = st.session_state.get("chat_scroll_revision", 0)
            script = CHAT_SCROLL_SCRIPT.replace("__CHAT_VIEW__", f"{chat_id}:0:{revision}")
            st.html(
                f"<script>{script}\n{CHAT_KEYBOARD_SCRIPT}</script>", unsafe_allow_javascript=True
            )


def show_manual_reply(settings: Settings, chat_id: int, pending_message: DeltaGenerator) -> None:
    revision_key = f"manual_revision_{chat_id}"
    pending_key = f"manual_attempt_{chat_id}"
    pending = st.session_state.get(pending_key)
    attempts = st.session_state.get(f"chat_attempts_{chat_id}", [])
    # A full rerun can clear a recovered send before creating the input widget.
    if pending and any(
        a["request_id"] == pending["request_id"] and a["status"] == "sent" for a in attempts
    ):
        del st.session_state[pending_key]
        revision = st.session_state.get(revision_key, 0)
        if st.session_state.get(f"manual_text_{chat_id}_{revision}", "") == pending["text"]:
            st.session_state[revision_key] = revision + 1
    revision = st.session_state.get(revision_key, 0)
    with st.container(key="reply_composer"):
        st.text_area(
            "Текст ответа",
            label_visibility="collapsed",
            max_chars=settings.consultation_reply_max_chars,
            key=f"manual_text_{chat_id}_{revision}",
            placeholder=(
                "Введите сообщение... Отправка поставит бота на паузу.\n"
                "Enter — отправить, Shift+Enter — новая строка."
            ),
        )
        # Refresh controls independently so typing is never overwritten by the timer.
        st.fragment(run_every=settings.panel_refresh_interval)(show_manual_updates)(
            settings, chat_id, revision, pending_message
        )


def show_manual_updates(
    settings: Settings, chat_id: int, revision: int, pending_message: DeltaGenerator
) -> None:
    # Reserve the pending slot on full runs, then clear it on control/timer reruns.
    pending_message.empty()
    try:
        detail = admin_request(settings, "GET", f"chats/{chat_id}")
    except PanelError as error:
        st.error(str(error))
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.button("Отправить сообщение", disabled=True)
        return
    uncertain = any(a["status"] == "unknown" for a in detail["attempts"])
    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        key=f"reply_actions_{chat_id}",
    ):
        with st.container(horizontal=True, width="content"):
            import_history = st.button("Импортировать историю", key=f"history_{chat_id}")
            selected = st.button("Использовать подсказку") if detail["chat"]["paused"] else False
        submit = st.button(
            "Отправить сообщение",
            key=f"reply_send_{chat_id}",
            disabled=bool(detail["reply_block_reason"]) or uncertain,
        )
    if import_history:
        route_id = detail.get("reply_chat_id") or chat_id
        try:
            result = admin_request(settings, "POST", f"chats/{route_id}/import-history")
            st.success(
                f"Добавлено сообщений: {result['imported']}. Переписка обновится автоматически."
            )
        except PanelError as error:
            st.error(str(error))
    if selected:
        try:
            with st.spinner("Генерация подсказки..."):
                suggestion = admin_request(settings, "POST", f"chats/{chat_id}/suggestion")
        except PanelError as error:
            st.error(str(error))
            return
        st.session_state[f"manual_revision_{chat_id}"] = revision + 1
        st.session_state[f"manual_text_{chat_id}_{revision + 1}"] = suggestion["text"]
        st.rerun()
    revision_key = f"manual_revision_{chat_id}"
    pending_key = f"manual_attempt_{chat_id}"
    pending = st.session_state.get(pending_key)
    saved = next(
        (a for a in detail["attempts"] if pending and a["request_id"] == pending["request_id"]),
        None,
    )
    if saved:
        show_result(saved)
        if saved["status"] == "sent" and not submit:
            del st.session_state[pending_key]
            if st.session_state.get(f"manual_text_{chat_id}_{revision}", "") == pending["text"]:
                st.session_state[revision_key] = revision + 1
            st.session_state["send_result"] = saved
            refresh_after_send()
    if submit:
        text = st.session_state.get(f"manual_text_{chat_id}_{revision}", "")
        # Never turn a recovered successful send into a second outgoing request.
        if saved and saved["status"] != "unknown":
            del st.session_state[pending_key]
            if saved["status"] == "sent" and pending["text"] == text:
                st.session_state[revision_key] = revision + 1
                refresh_after_send()
            pending = None
        if not text.strip():
            st.warning("Введите текст ответа.")
        else:
            if pending and pending["text"] != text:
                st.warning("Дождитесь обновления и выясните результат предыдущего ответа.")
            else:
                body = pending or {"request_id": str(uuid4()), "text": text}
                st.session_state[pending_key] = body
                route_id = detail.get("reply_chat_id") or chat_id
                show_messages(
                    settings,
                    chat_id,
                    {
                        "messages": [
                            {
                                "direction": "outgoing",
                                "text": text,
                                "occurred_at": datetime.now(UTC).isoformat(),
                                "imported": False,
                                "pending": "Отправляется…",
                            },
                        ],
                    },
                    pending_message,
                    initialize_scroll=False,
                )
                try:
                    result = admin_request(settings, "POST", f"chats/{route_id}/send-text", body)
                except PanelError as error:
                    pending_message.empty()
                    st.error(str(error))
                    return
                st.session_state["send_result"] = result
                if result["status"] != "unknown":
                    del st.session_state[pending_key]
                    if result["status"] == "sent":
                        st.session_state[revision_key] = revision + 1
                        refresh_after_send()
                st.rerun()


def show_chats(settings: Settings) -> None:
    # The old left column used 1/4 of the width; 3/16 is 25% narrower.
    with st.container(key="chat_layout"):
        chat_list, conversation, client = st.columns([3, 10, 3], gap=None)
    client_card = client.empty()
    chat_tabs = chat_list.container(key="chat_tabs")
    with chat_tabs:
        st.fragment(run_every=settings.panel_refresh_interval)(show_chat_list)(settings)
    if chat_id := st.session_state.get("selected_chat_id"):
        with conversation:
            if chat_id == TEST_CHAT_ID:
                show_test_chat(
                    settings, client_card, LEAD_LABELS, show_messages, create_chat_history
                )
            else:
                show_chat(settings, chat_id, client_card)


def show_chat_list(settings: Settings) -> None:
    # Register the timer before the first request, even with no chats or no backend.
    st.subheader("Чаты")
    if st.button(
        "Тестовый чат",
        key="test_chat_tab",
        type="primary" if st.session_state.get("selected_chat_id") == TEST_CHAT_ID else "secondary",
        use_container_width=True,
    ):
        st.session_state["selected_chat_id"] = TEST_CHAT_ID
        st.rerun()
    try:
        listing = admin_request(settings, "GET", "chats")
        if not listing["total"]:
            selected = st.session_state.get("selected_chat_id")
            if selected not in (None, TEST_CHAT_ID):
                st.session_state.pop("selected_chat_id", None)
                st.rerun()
            return
        offset = page_offset("Страница чатов", listing["total"], settings, "chats_page")
        if offset:
            listing = admin_request(settings, "GET", f"chats?offset={offset}")
        chats = {chat["id"]: chat for chat in listing["items"]}
        if not chats:
            st.info("На этой странице нет чатов.")
            return
        page_changed = st.session_state.get("chat_list_offset", offset) != offset
        st.session_state["chat_list_offset"] = offset
        if st.session_state.get("selected_chat_id") != TEST_CHAT_ID and (
            st.session_state.get("selected_chat_id") is None
            or (page_changed and st.session_state["selected_chat_id"] not in chats)
        ):
            st.session_state["selected_chat_id"] = next(iter(chats))
            st.rerun()
        with st.container(height=560, border=False, key="chat_list_scroll"):
            for chat_id, chat in chats.items():
                name = chat_title(chat)
                if st.button(
                    f"{name} · #{chat_id}",
                    key=f"chat_tab_{chat_id}",
                    type="primary"
                    if st.session_state["selected_chat_id"] == chat_id
                    else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["selected_chat_id"] = chat_id
                    st.rerun()
    except PanelError as error:
        st.error(str(error))


def chat_title(chat: dict) -> str:
    return chat.get("profile_username") or chat["source_id"]


def show_status(settings: Settings) -> None:
    data = admin_request(settings, "GET", "status")
    if not data["worker_enabled"]:
        reason = data.get("worker_disabled_reason")
        if reason == "staging":
            st.info("Автоматическая обработка клиентских обращений отключена в режиме staging.")
        elif reason == "missing_openrouter_key":
            st.warning("Ключ OpenRouter не задан; обработчик консультаций выключен.")
        else:
            st.warning("Автоматическая обработка клиентских обращений отключена.")
    st.subheader("Последняя ошибка")
    if data["last_error"]:
        st.table([data["last_error"]])
    else:
        st.info("Ошибок API пока нет.")
    st.subheader("Последние обращения")
    if data["calls"]:
        st.dataframe(data["calls"], hide_index=True)
    else:
        st.info("Обращений к API пока нет.")


def show_settings(settings: Settings) -> None:
    st.fragment(run_every=settings.panel_refresh_interval)(show_settings_updates)(settings)
    data = st.session_state.get("panel_settings")
    if data is None:
        return
    with st.form("settings"):
        model = st.text_input(
            "Основная модель Legacy (OpenRouter)",
            value=data["model"],
            max_chars=settings.model_max_chars,
            key="settings_model",
        )
        st.caption(
            "Основная модель используется в production и Sales. "
            "Decision, Support и Sales работают в тестовом чате."
        )
        decision_model = st.text_input(
            "Decision Model (OpenRouter Decisions API)",
            value=data.get("decision_api_model", "typesafe/jev-1.13"),
            max_chars=settings.model_max_chars,
            key="settings_decision_api_model",
            help="Отдельная модель Decisions API, по умолчанию typesafe/jev-1.13.",
        )
        support_model = st.text_input(
            "Support Model",
            value=data.get("support_model", ""),
            max_chars=settings.model_max_chars,
            key="settings_support_model",
            help="Пустое значение использует основную модель Legacy.",
        )
        decision_confidence = st.number_input(
            "Минимальный confidence Decision",
            min_value=0.0,
            max_value=1.0,
            value=float(data.get("decision_min_confidence", 0.80)),
            step=0.05,
            key="settings_decision_min_confidence",
            help="Предварительный порог; требует проверки на размеченных диалогах.",
        )
        decision_prompt = st.text_area(
            "Decision Policy",
            value=data.get("decision_policy", DEFAULT_DECISION_POLICY),
            max_chars=DECISION_PROMPT_MAX_CHARS,
            height=260,
            key="settings_decision_policy",
            help="Инструкция только для определения primary_intent.",
        )
        clarification_prompt = st.text_area(
            "Decision Clarification Policy",
            value=data.get("decision_clarification_policy", DEFAULT_DECISION_CLARIFICATION_POLICY),
            max_chars=DECISION_PROMPT_MAX_CHARS,
            height=200,
            key="settings_decision_clarification_policy",
            help="Инструкция только для needs_clarification: нужно ли уточнить маршрут.",
        )
        multiple_intents_prompt = st.text_area(
            "Decision Multiple Intents Policy",
            value=data.get(
                "decision_multiple_intents_policy", DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY
            ),
            max_chars=DECISION_PROMPT_MAX_CHARS,
            height=200,
            key="settings_decision_multiple_intents_policy",
            help="Инструкция только для multiple_intents: есть ли независимые задачи.",
        )
        planner_prompt = st.text_area(
            "Knowledge Query Planner Prompt",
            value=data.get(
                "knowledge_query_planner_prompt", DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT
            ),
            max_chars=QUERY_PLANNER_PROMPT_MAX_CHARS,
            height=200,
            key="settings_knowledge_query_planner_prompt",
        )
        support_prompt = st.text_area(
            "Инструкция Support Specialist",
            value=data.get("support_system_prompt", DEFAULT_SUPPORT_SYSTEM_PROMPT),
            max_chars=SUPPORT_PROMPT_MAX_CHARS,
            height=260,
            key="settings_support_system_prompt",
        )
        sales_prompt = st.text_area(
            "Инструкция Sales Specialist",
            value=data.get("sales_system_prompt", DEFAULT_SALES_SYSTEM_PROMPT),
            max_chars=SALES_PROMPT_MAX_CHARS,
            height=260,
            key="settings_sales_system_prompt",
        )
        if st.form_submit_button("Сохранить настройки"):
            admin_request(
                settings,
                "PUT",
                "settings",
                {
                    "model": model,
                    "decision_api_model": decision_model,
                    "support_model": support_model,
                    "decision_min_confidence": decision_confidence,
                    "decision_policy": decision_prompt,
                    "decision_clarification_policy": clarification_prompt,
                    "decision_multiple_intents_policy": multiple_intents_prompt,
                    "knowledge_query_planner_prompt": planner_prompt,
                    "support_system_prompt": support_prompt,
                    "sales_system_prompt": sales_prompt,
                },
            )
            st.success("Настройки сохранены.")
    show_connector_settings(settings)
    if st.button("Обновить базу знаний"):
        result = admin_request(settings, "POST", "knowledge/reload")
        st.success(f"База знаний обновлена: документов — {result['documents']}.")


def show_connector_settings(settings: Settings) -> None:
    data = admin_request(settings, "GET", "connectors")
    st.subheader("Коннекторы")
    st.caption(
        "Отключение запрещает внешние операции. Входящие события и поздние подтверждения сохраняются; очередь ждёт включения."
    )
    for connector in data["items"]:
        prefix = f"connector_{connector['id']}_{connector['revision']}"
        with st.expander(connector["label"]):
            st.caption("Включён" if connector["active"] else "Отключён")
            if connector["error_code"]:
                st.warning(f"Ошибка подключения: {connector['error_code']}")
            with st.form(prefix):
                enabled = st.checkbox(
                    "Включить коннектор", value=connector["enabled"], key=prefix + "_enabled"
                )
                values = {}
                for item in connector["fields"]:
                    key = prefix + "_" + item["name"]
                    if item["kind"] == "secret":
                        value = st.text_input(
                            item["label"],
                            value="",
                            type="password",
                            key=key,
                            help="Секрет сохранён. Пустое поле оставляет его без изменений."
                            if item["configured"]
                            else "Секрет не задан.",
                        )
                        clear = st.checkbox("Удалить: " + item["label"], key=key + "_clear")
                        if clear or value:
                            values[item["name"]] = "" if clear else value
                    elif item["kind"] == "bool":
                        values[item["name"]] = st.checkbox(
                            item["label"], value=item["value"], key=key
                        )
                    elif item["kind"] in {"int", "float"}:
                        cast = int if item["kind"] == "int" else float
                        values[item["name"]] = st.number_input(
                            item["label"],
                            value=cast(item["value"]),
                            min_value=cast(item["minimum"]),
                            max_value=cast(item["maximum"]),
                            key=key,
                        )
                    else:
                        values[item["name"]] = st.text_input(
                            item["label"], value=item["value"], key=key
                        )
                if st.form_submit_button("Сохранить коннектор"):
                    admin_request(
                        settings,
                        "PUT",
                        "connectors/" + connector["id"],
                        {"revision": connector["revision"], "enabled": enabled, "values": values},
                    )
                    st.rerun()


def show_settings_updates(settings: Settings) -> None:
    try:
        data = admin_request(settings, "GET", "settings")
    except PanelError as error:
        st.error(str(error))
        return
    first_load = "panel_settings" not in st.session_state
    st.session_state["panel_settings"] = data
    if first_load:
        st.rerun()
    # Keep saved values current without overwriting unsaved editor input.
    st.caption(f"Сохранено: модель {data['model']}.")


def show_status_updates(settings: Settings) -> None:
    try:
        show_status(settings)
    except PanelError as error:
        st.error(str(error))


def render_panel(settings: Settings) -> None:
    st.set_page_config(page_title="Мебельный консультант", page_icon="💬", layout="wide")
    st.html(PANEL_STYLES)
    if st.session_state.get("panel_section") == "Тест модели":
        st.session_state["panel_section"] = "Чаты и заявки"
        st.session_state["selected_chat_id"] = TEST_CHAT_ID
        st.session_state.pop("model_test_dialogue", None)
    with st.container(key="panel_header"):
        st.title("Мебельный консультант")
        section = st.radio(
            "Раздел",
            ["Чаты и заявки", "Состояние", "Настройки"],
            horizontal=True,
            label_visibility="collapsed",
            key="panel_section",
        )
        st.divider()
    if "send_result" in st.session_state:
        show_result(st.session_state.pop("send_result"))
    try:
        if section == "Состояние":
            st.fragment(run_every=settings.panel_refresh_interval)(show_status_updates)(settings)
        else:
            {"Чаты и заявки": show_chats, "Настройки": show_settings}[section](settings)
    except PanelError as error:
        st.error(str(error))


if __name__ == "__main__":
    try:
        render_panel(load_settings())
    except (OSError, ValueError):
        st.error("Не удалось загрузить конфигурацию. Проверьте настройки и .env.")
