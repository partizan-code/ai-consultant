"""Panel queries and local administrative operations; no integration calls."""

from __future__ import annotations

import math
import sqlite3
from dataclasses import asdict
from typing import Any

from ai_consultant_bot.ai_core.decision import (
    DEFAULT_DECISION_CLARIFICATION_POLICY,
    DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY,
    DEFAULT_DECISION_POLICY,
    validate_decision_policy,
)
from ai_consultant_bot.ai_core.query_planner import (
    DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
    validate_query_planner_prompt,
)
from ai_consultant_bot.ai_core.sales import DEFAULT_SALES_SYSTEM_PROMPT, validate_sales_prompt
from ai_consultant_bot.ai_core.support import DEFAULT_SUPPORT_SYSTEM_PROMPT, validate_support_prompt
from ai_consultant_bot.config import Settings
from ai_consultant_bot.storage import (
    conversation_chat_ids,
    get_conversation_lead,
    get_setting,
    invalidate_conversation,
    open_database,
    set_setting,
)

CONVERSATIONS = """
WITH members AS (
    SELECT *, MIN(id) OVER (PARTITION BY connector_id, account_id, lead_id, integration_id) AS conversation_id
    FROM chats
)
"""


def read_settings(settings: Settings) -> dict[str, Any]:
    with open_database(settings.database_path, timeout=settings.database_timeout) as connection:
        connection.execute("BEGIN")
        return {
            "model": get_setting(connection, "model"),
            "decision_api_model": read_optional_setting(
                connection, "decision_api_model", settings.decision_api_model
            ),
            "decision_min_confidence": float(
                read_optional_setting(
                    connection, "decision_min_confidence", str(settings.decision_min_confidence)
                )
            ),
            "support_model": read_optional_setting(connection, "support_model", ""),
            "decision_policy": read_optional_setting(
                connection, "decision_policy", DEFAULT_DECISION_POLICY
            ),
            "decision_clarification_policy": read_optional_setting(
                connection, "decision_clarification_policy", DEFAULT_DECISION_CLARIFICATION_POLICY
            ),
            "decision_multiple_intents_policy": read_optional_setting(
                connection,
                "decision_multiple_intents_policy",
                DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY,
            ),
            "knowledge_query_planner_prompt": read_optional_setting(
                connection, "knowledge_query_planner_prompt", DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT
            ),
            "support_system_prompt": read_support_prompt(connection),
            "sales_system_prompt": read_optional_setting(
                connection, "sales_system_prompt", DEFAULT_SALES_SYSTEM_PROMPT
            ),
        }


def read_optional_setting(connection: sqlite3.Connection, key: str, default: str) -> str:
    try:
        return get_setting(connection, key)
    except KeyError:
        return default


def read_support_prompt(connection: sqlite3.Connection) -> str:
    try:
        return get_setting(connection, "support_system_prompt")
    except KeyError:
        return DEFAULT_SUPPORT_SYSTEM_PROMPT


def update_settings(
    settings: Settings,
    model: str | None = None,
    support_system_prompt: str | None = None,
    decision_api_model: str | None = None,
    decision_min_confidence: float | None = None,
    support_model: str | None = None,
    decision_policy: str | None = None,
    knowledge_query_planner_prompt: str | None = None,
    sales_system_prompt: str | None = None,
    decision_clarification_policy: str | None = None,
    decision_multiple_intents_policy: str | None = None,
) -> dict[str, Any]:
    values = {}
    for key, value in (
        ("model", model),
        ("decision_api_model", decision_api_model),
        ("support_model", support_model),
    ):
        if value is not None:
            if not isinstance(value, str):
                raise ValueError("Invalid model identifier")
            value = value.strip()
            if (
                (not value and key in {"model", "decision_api_model"})
                or len(value) > settings.model_max_chars
                or any(c.isspace() for c in value)
            ):
                raise ValueError("Invalid model identifier")
            values[key] = value
    if support_system_prompt is not None:
        values["support_system_prompt"] = validate_support_prompt(support_system_prompt)
    if sales_system_prompt is not None:
        values["sales_system_prompt"] = validate_sales_prompt(sales_system_prompt)
    if decision_policy is not None:
        values["decision_policy"] = validate_decision_policy(decision_policy)
    if decision_clarification_policy is not None:
        values["decision_clarification_policy"] = validate_decision_policy(
            decision_clarification_policy
        )
    if decision_multiple_intents_policy is not None:
        values["decision_multiple_intents_policy"] = validate_decision_policy(
            decision_multiple_intents_policy
        )
    if knowledge_query_planner_prompt is not None:
        values["knowledge_query_planner_prompt"] = validate_query_planner_prompt(
            knowledge_query_planner_prompt
        )
    if decision_min_confidence is not None:
        if (
            type(decision_min_confidence) not in (int, float)
            or not math.isfinite(decision_min_confidence)
            or not 0 <= decision_min_confidence <= 1
        ):
            raise ValueError("Invalid decision confidence threshold")
        values["decision_min_confidence"] = float(decision_min_confidence)
    if not values:
        raise ValueError("Settings are required")
    with open_database(settings.database_path, timeout=settings.database_timeout) as connection:
        with connection:
            for key, value in values.items():
                set_setting(connection, key, str(value))
    return values


def list_chats(settings: Settings, offset: int = 0) -> dict[str, Any]:
    with open_database(settings.database_path, timeout=settings.database_timeout) as connection:
        connection.execute("BEGIN")
        rows = connection.execute(
            CONVERSATIONS + "SELECT c.*, (SELECT p.profile_username FROM chat_profiles p "
            "JOIN members g ON g.id = p.chat_id WHERE g.conversation_id = c.id "
            "ORDER BY julianday(p.occurred_at) DESC, p.chat_id DESC LIMIT 1) AS profile_username, "
            "(SELECT text FROM messages m JOIN members g ON g.id = m.chat_id "
            "WHERE g.conversation_id = c.id ORDER BY m.id DESC LIMIT 1) AS last_text, "
            "(SELECT GROUP_CONCAT(DISTINCT source_type) FROM members g "
            "WHERE g.conversation_id = c.id) AS source_types, "
            "(SELECT MAX(paused) FROM members g WHERE g.conversation_id = c.id) "
            "AS conversation_paused FROM members c WHERE c.id = c.conversation_id "
            "ORDER BY (SELECT MAX(m.id) FROM messages m JOIN members g ON g.id = m.chat_id "
            "WHERE g.conversation_id = c.id) DESC, c.id DESC "
            "LIMIT ? OFFSET ?",
            (settings.panel_page_size, offset),
        ).fetchall()
        return {
            "items": [
                {
                    **dict(row),
                    **asdict(get_conversation_lead(connection, row["id"])),
                    "paused": row["conversation_paused"],
                }
                for row in rows
            ],
            "total": connection.execute(
                CONVERSATIONS + "SELECT COUNT(DISTINCT conversation_id) FROM members"
            ).fetchone()[0],
        }


def chat_detail(settings: Settings, chat_id: int, offset: int = 0) -> dict[str, Any]:
    with open_database(settings.database_path, timeout=settings.database_timeout) as connection:
        # Keep the snapshot consistent while the worker/webhooks write on other connections.
        connection.execute("BEGIN")
        member_ids = conversation_chat_ids(connection, chat_id)
        placeholders = ",".join("?" for _ in member_ids)
        chat = connection.execute("SELECT * FROM chats WHERE id = ?", (member_ids[0],)).fetchone()
        chat = dict(chat)
        members = connection.execute(
            f"SELECT id, source_type, paused, reply_block_reason FROM chats WHERE id IN ({placeholders})",
            member_ids,
        ).fetchall()
        chat["paused"] = max(row["paused"] for row in members)
        profile = connection.execute(
            f"SELECT profile_username, profile_url, profile_label FROM chat_profiles WHERE chat_id IN ({placeholders}) "
            "ORDER BY julianday(occurred_at) DESC, chat_id DESC LIMIT 1",
            member_ids,
        ).fetchone()
        for name in ("profile_username", "profile_url", "profile_label"):
            chat[name] = profile[name] if profile else None
        direct_ids = [row["id"] for row in members if row["reply_block_reason"] is None]
        reply_block_reason = (
            None
            if len(direct_ids) == 1
            else "ambiguous_direct_route"
            if direct_ids
            else next(
                (row["reply_block_reason"] for row in members if row["reply_block_reason"]),
                "reply_not_supported",
            )
        )
        messages = connection.execute(
            "SELECT m.*, ctx.post_url, ctx.post_description, ctx.post_owner, "
            "ctx.reply_block_reason, p.photo_url AS post_photo_url "
            "FROM messages m LEFT JOIN message_context ctx "
            "ON ctx.message_id = m.id LEFT JOIN message_previews p ON p.message_id = m.id "
            f"WHERE m.chat_id IN ({placeholders}) "
            "ORDER BY julianday(m.occurred_at) DESC, m.id DESC LIMIT ? OFFSET ?",
            (*member_ids, settings.panel_page_size, offset),
        ).fetchall()
        attempts = connection.execute(
            "SELECT a.*, EXISTS (SELECT 1 FROM outgoing_receipts r JOIN messages m "
            "ON m.id = r.message_id WHERE r.custom_id = a.request_id "
            "AND m.chat_id = a.chat_id AND m.text = a.text) AS confirmed "
            f"FROM outgoing_attempts a WHERE a.chat_id IN ({placeholders}) "
            "ORDER BY a.created_at DESC LIMIT ?",
            (*member_ids, settings.panel_page_size),
        ).fetchall()
        return {
            "chat": chat,
            "reply_chat_id": direct_ids[0] if len(direct_ids) == 1 else None,
            "lead": asdict(get_conversation_lead(connection, chat_id)),
            "messages": [dict(row) for row in reversed(messages)],
            "message_total": connection.execute(
                f"SELECT COUNT(*) FROM messages WHERE chat_id IN ({placeholders})", member_ids
            ).fetchone()[0],
            "attempts": [dict(row) for row in attempts],
            "reply_block_reason": reply_block_reason,
        }


def set_pause(settings: Settings, chat_id: int, paused: bool) -> dict[str, bool]:
    with open_database(settings.database_path, timeout=settings.database_timeout) as connection:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            member_ids = conversation_chat_ids(connection, chat_id)
            previous = connection.execute(
                "SELECT MAX(paused) FROM chats WHERE id IN ("
                + ",".join("?" for _ in member_ids)
                + ")",
                member_ids,
            ).fetchone()[0]
            if bool(previous) == paused:
                return {"paused": paused}
            invalidate_conversation(connection, chat_id)
            for member_id in member_ids:
                connection.execute(
                    "UPDATE chats SET paused = ? WHERE id = ?", (int(paused), member_id)
                )
    return {"paused": paused}


def service_status(settings: Settings) -> dict[str, Any]:
    with open_database(settings.database_path, timeout=settings.database_timeout) as connection:
        rows = connection.execute(
            "SELECT * FROM api_calls ORDER BY id DESC LIMIT ?", (settings.panel_page_size,)
        ).fetchall()
        errors = connection.execute(
            "SELECT * FROM api_calls WHERE error_code IS NOT NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        jobs = connection.execute(
            "SELECT status, COUNT(*) AS count FROM jobs GROUP BY status"
        ).fetchall()
        return {
            "calls": [dict(row) for row in rows],
            "last_error": dict(errors) if errors else None,
            "jobs": {row["status"]: row["count"] for row in jobs},
            "worker_enabled": bool(settings.openrouter_api_key) and settings.external_apis_enabled,
            "worker_disabled_reason": (
                "staging"
                if not settings.external_apis_enabled
                else "missing_openrouter_key"
                if not settings.openrouter_api_key
                else None
            ),
        }
