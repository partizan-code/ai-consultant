"""SQLite schema and persistence operations; no network access."""

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.base import ChatKey as ChatKey

if TYPE_CHECKING:
    from ai_consultant_bot.connectors.base import MessageEvent

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chats (
    id INTEGER PRIMARY KEY,
    connector_id TEXT NOT NULL DEFAULT 'umnico',
    account_id TEXT NOT NULL,
    lead_id TEXT NOT NULL,
    integration_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_id TEXT NOT NULL,
    paused INTEGER NOT NULL DEFAULT 1 CHECK (paused IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    reply_block_reason TEXT,
    UNIQUE (connector_id, account_id, lead_id, integration_id, source_type, source_id)
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    chat_id INTEGER NOT NULL REFERENCES chats(id),
    external_id TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('incoming', 'outgoing')),
    text TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    imported INTEGER NOT NULL DEFAULT 0 CHECK (imported IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (chat_id, external_id)
);
CREATE TABLE IF NOT EXISTS chat_profiles (
    chat_id INTEGER PRIMARY KEY REFERENCES chats(id),
    profile_username TEXT NOT NULL,
    profile_url TEXT,
    profile_label TEXT,
    occurred_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS leads (
    chat_id INTEGER PRIMARY KEY REFERENCES chats(id),
    name TEXT,
    phone TEXT,
    furniture_type TEXT,
    dimensions TEXT,
    budget TEXT,
    city TEXT,
    purchase_time TEXT,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    message_id INTEGER NOT NULL UNIQUE REFERENCES messages(id),
    generation INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'done', 'failed', 'unknown')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE TABLE IF NOT EXISTS api_calls (
    id INTEGER PRIMARY KEY,
    service TEXT NOT NULL,
    operation TEXT NOT NULL,
    status_code INTEGER,
    elapsed_ms INTEGER NOT NULL,
    error_code TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS messages_external_id ON messages(external_id);
CREATE TABLE IF NOT EXISTS message_context (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id),
    source_real_id TEXT,
    sender_id TEXT,
    post_url TEXT,
    post_description TEXT,
    post_owner TEXT,
    reply_block_reason TEXT
);
CREATE TABLE IF NOT EXISTS outgoing_attempts (
    request_id TEXT PRIMARY KEY,
    chat_id INTEGER NOT NULL REFERENCES chats(id),
    message_id INTEGER REFERENCES messages(id),
    text TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('unknown', 'sent', 'failed', 'blocked')),
    error_code TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE UNIQUE INDEX IF NOT EXISTS one_uncertain_send_per_chat
    ON outgoing_attempts(chat_id) WHERE status = 'unknown';
CREATE TABLE IF NOT EXISTS outgoing_receipts (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id),
    custom_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS outgoing_receipt_custom_id ON outgoing_receipts(custom_id);
CREATE TABLE IF NOT EXISTS message_previews (
    message_id INTEGER PRIMARY KEY REFERENCES messages(id),
    photo_url TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class Lead:
    name: str | None = None
    phone: str | None = None
    furniture_type: str | None = None
    dimensions: str | None = None
    budget: str | None = None
    city: str | None = None
    purchase_time: str | None = None


@contextmanager
def open_database(path: Path, *, timeout: float) -> Generator[sqlite3.Connection]:
    """Create the parent if needed and close the connection even on failure.

    Callers use `with connection:` to group writes into an atomic transaction.
    Use one connection per processing unit/thread rather than sharing connections.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=timeout)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
    finally:
        connection.close()


def initialize_database(connection: sqlite3.Connection, settings: Settings) -> None:
    """Initialize a new database idempotently without overwriting saved settings."""
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(jobs)")}
    if columns and "generation" not in columns:
        raise RuntimeError("Stop backend and run python -m ai_consultant_bot.migrate_suggestions")
    chat_columns = {row["name"] for row in connection.execute("PRAGMA table_info(chats)")}
    if chat_columns and "connector_id" not in chat_columns:
        raise RuntimeError(
            "Stop backend, back up and run python -m ai_consultant_bot.migrate_connectors"
        )
    connection.executescript(SCHEMA)
    with connection:
        connection.executemany(
            "INSERT INTO settings(key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
            [("model", settings.default_model)],
        )


def get_setting(connection: sqlite3.Connection, key: str) -> str:
    row = connection.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    if row is None:
        raise KeyError(key)
    return row["value"]


def set_setting(connection: sqlite3.Connection, key: str, value: str) -> None:
    if key != "model":
        raise ValueError("Unsupported persistent setting")
    if not value.strip():
        raise ValueError("Invalid persistent setting value")
    connection.execute(
        "INSERT INTO settings(key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def save_chat(connection: sqlite3.Connection, key: ChatKey) -> int:
    values = tuple(asdict(key).values())
    connection.execute(
        "INSERT INTO chats(account_id, lead_id, integration_id, source_type, source_id, connector_id, paused) "
        "VALUES (?, ?, ?, ?, ?, ?, COALESCE((SELECT MAX(paused) FROM chats "
        "WHERE account_id = ? AND lead_id = ? AND integration_id = ? AND connector_id = ?), 1)) "
        "ON CONFLICT DO NOTHING",
        (*values, key.account_id, key.lead_id, key.integration_id, key.connector_id),
    )
    row = connection.execute(
        "SELECT id FROM chats WHERE account_id = ? AND lead_id = ? AND integration_id = ? "
        "AND source_type = ? AND source_id = ? AND connector_id = ?",
        values,
    ).fetchone()
    return row["id"]


def conversation_chat_ids(connection: sqlite3.Connection, chat_id: int) -> list[int]:
    """Group routes within a single connection, account, customer and integration."""
    rows = connection.execute(
        "SELECT peer.id FROM chats c JOIN chats peer ON peer.account_id = c.account_id "
        "AND peer.lead_id = c.lead_id AND peer.integration_id = c.integration_id AND peer.connector_id = c.connector_id "
        "WHERE c.id = ? ORDER BY peer.id",
        (chat_id,),
    ).fetchall()
    if not rows:
        raise LookupError("Chat not found")
    return [row["id"] for row in rows]


def save_message_preview(
    connection: sqlite3.Connection, message_id: int, event: MessageEvent
) -> None:
    if event.post_photo_url is not None:
        connection.execute(
            "INSERT INTO message_previews(message_id, photo_url) VALUES (?, ?) "
            "ON CONFLICT(message_id) DO UPDATE SET photo_url = excluded.photo_url",
            (message_id, event.post_photo_url),
        )


def save_message(
    connection: sqlite3.Connection,
    *,
    chat_id: int,
    external_id: str,
    direction: str,
    text: str,
    occurred_at: str,
    imported: bool = False,
) -> bool:
    """Return true only for a new message; replay never overwrites stored history.

    Queueing and source metadata are handled by store_event.
    """
    cursor = connection.execute(
        "INSERT INTO messages(chat_id, external_id, direction, text, occurred_at, imported) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(chat_id, external_id) DO NOTHING",
        (chat_id, external_id, direction, text, occurred_at, int(imported)),
    )
    return cursor.rowcount == 1


def save_lead(
    connection: sqlite3.Connection,
    chat_id: int,
    lead: Lead,
    *,
    cleared_fields: tuple[str, ...] = (),
) -> None:
    """Merge updates; explicit retractions clear every route of this conversation."""
    values = asdict(lead)
    if any(field not in values or values[field] is not None for field in cleared_fields):
        raise ValueError("Invalid lead field retraction")
    if cleared_fields:
        member_ids = conversation_chat_ids(connection, chat_id)
        placeholders = ",".join("?" for _ in member_ids)
        # Column names come only from the validated Lead fields above.
        assignments = ", ".join(f"{field} = NULL" for field in dict.fromkeys(cleared_fields))
        connection.execute(
            f"UPDATE leads SET {assignments} WHERE chat_id IN ({placeholders})", member_ids
        )
    connection.execute(
        "INSERT INTO leads(chat_id, name, phone, furniture_type, dimensions, budget, city, "
        "purchase_time) VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(chat_id) DO UPDATE SET "
        "name = COALESCE(excluded.name, leads.name), "
        "phone = COALESCE(excluded.phone, leads.phone), "
        "furniture_type = COALESCE(excluded.furniture_type, leads.furniture_type), "
        "dimensions = COALESCE(excluded.dimensions, leads.dimensions), "
        "budget = COALESCE(excluded.budget, leads.budget), "
        "city = COALESCE(excluded.city, leads.city), "
        "purchase_time = COALESCE(excluded.purchase_time, leads.purchase_time), "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        (chat_id, *asdict(lead).values()),
    )


def store_event(
    connection: sqlite3.Connection, event: MessageEvent, *, imported: bool = False
) -> bool:
    """Caller holds BEGIN IMMEDIATE; deduplicate across lead/source changes.

    External message IDs are scoped to connection, account and integration.
    Replayed imported messages stay imported and never acquire a reply job.
    """
    existing = connection.execute(
        "SELECT m.id, m.direction, m.chat_id, c.lead_id, c.source_type, c.source_id "
        "FROM messages m JOIN chats c ON c.id = m.chat_id "
        "WHERE c.account_id = ? AND c.integration_id = ? AND m.external_id = ? AND c.connector_id = ?",
        (
            event.chat.account_id,
            event.chat.integration_id,
            event.external_id,
            event.chat.connector_id,
        ),
    ).fetchone()
    if existing is not None:
        if existing["direction"] != event.direction:
            raise ValueError("Conflicting message direction")
        if (
            existing["lead_id"] == event.chat.lead_id
            and existing["source_type"] == event.chat.source_type
            and existing["source_id"] == event.chat.source_id
        ):
            save_chat_profile(connection, existing["chat_id"], event)
            save_message_preview(connection, existing["id"], event)
        save_outgoing_receipt(connection, existing["id"], event)
        return False
    chat_id = save_chat(connection, event.chat)
    connection.execute(
        "UPDATE chats SET reply_block_reason = ? WHERE id = ?", (event.reply_block_reason, chat_id)
    )
    save_chat_profile(connection, chat_id, event)
    save_message(
        connection,
        chat_id=chat_id,
        external_id=event.external_id,
        direction=event.direction,
        text=event.text,
        occurred_at=event.occurred_at,
        imported=imported,
    )
    message_id = connection.execute(
        "SELECT id FROM messages WHERE chat_id = ? AND external_id = ?",
        (chat_id, event.external_id),
    ).fetchone()["id"]
    connection.execute(
        "INSERT INTO message_context(message_id, source_real_id, sender_id, post_url, "
        "post_description, post_owner, reply_block_reason) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            message_id,
            event.source_real_id,
            event.sender_id,
            event.post_url,
            event.post_description,
            event.post_owner,
            event.reply_block_reason,
        ),
    )
    save_outgoing_receipt(connection, message_id, event)
    save_message_preview(connection, message_id, event)
    if not imported:
        own_receipt = (
            event.direction == "outgoing"
            and connection.execute(
                "SELECT 1 FROM outgoing_attempts WHERE request_id = ? AND chat_id = ? AND text = ?",
                (event.custom_id, chat_id, event.text),
            ).fetchone()
        )
        if not own_receipt:
            invalidate_conversation(connection, chat_id)
        if event.direction == "outgoing" and not own_receipt:
            for member_id in conversation_chat_ids(connection, chat_id):
                connection.execute("UPDATE chats SET paused = 1 WHERE id = ?", (member_id,))
    return True


def save_chat_profile(connection: sqlite3.Connection, chat_id: int, event: MessageEvent) -> None:
    """Enrich replayed history too, without letting older logins replace newer ones."""
    if event.direction != "incoming" or event.profile_username is None:
        return
    connection.execute(
        "INSERT INTO chat_profiles(chat_id, profile_username, occurred_at, profile_url, profile_label) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(chat_id) DO UPDATE SET profile_username = excluded.profile_username, "
        "occurred_at = excluded.occurred_at, profile_url = excluded.profile_url, profile_label = excluded.profile_label "
        "WHERE julianday(excluded.occurred_at) >= julianday(chat_profiles.occurred_at)",
        (
            chat_id,
            event.profile_username,
            event.occurred_at,
            event.profile_url,
            event.profile_label,
        ),
    )


def reconcile_outgoing_attempt(connection: sqlite3.Connection, request_id: str) -> None:
    """A matching outgoing receipt resolves uncertainty, never authorizes a resend."""
    connection.execute(
        "UPDATE outgoing_attempts SET status = 'sent', error_code = NULL "
        "WHERE request_id = ? AND status IN ('unknown', 'failed') AND EXISTS ("
        "SELECT 1 FROM outgoing_receipts r JOIN messages m ON m.id = r.message_id "
        "WHERE r.custom_id = outgoing_attempts.request_id "
        "AND m.chat_id = outgoing_attempts.chat_id AND m.text = outgoing_attempts.text "
        "AND m.direction = 'outgoing')",
        (request_id,),
    )
    confirmed = connection.execute(
        "SELECT 1 FROM outgoing_attempts WHERE request_id = ? AND status = 'sent'",
        (request_id,),
    ).fetchone()
    if confirmed:
        connection.execute(
            "UPDATE jobs SET status = 'done' WHERE 'consultation:' || id = ? "
            "AND status IN ('processing', 'unknown')",
            (request_id,),
        )


def save_outgoing_receipt(
    connection: sqlite3.Connection, message_id: int, event: MessageEvent
) -> None:
    if event.direction != "outgoing" or event.custom_id is None:
        return
    # A duplicate under a different route must not confirm a send in the old chat.
    matches = connection.execute(
        "SELECT 1 FROM messages m JOIN chats c ON c.id = m.chat_id "
        "WHERE m.id = ? AND m.text = ? AND m.direction = 'outgoing' "
        "AND c.account_id = ? AND c.lead_id = ? AND c.integration_id = ? "
        "AND c.source_type = ? AND c.source_id = ? AND c.connector_id = ?",
        (message_id, event.text, *asdict(event.chat).values()),
    ).fetchone()
    if matches is None:
        return
    previous = connection.execute(
        "SELECT custom_id FROM outgoing_receipts WHERE message_id = ?", (message_id,)
    ).fetchone()
    if previous is not None and previous["custom_id"] != event.custom_id:
        raise ValueError("Conflicting custom ID")
    connection.execute(
        "INSERT INTO outgoing_receipts(message_id, custom_id) VALUES (?, ?) "
        "ON CONFLICT(message_id) DO NOTHING",
        (message_id, event.custom_id),
    )
    reconcile_outgoing_attempt(connection, event.custom_id)


def record_api_call(
    connection: sqlite3.Connection,
    operation: str,
    elapsed_ms: int,
    *,
    status_code: int | None = None,
    error_code: str | None = None,
    service: str = "connector",
) -> None:
    connection.execute(
        "INSERT INTO api_calls(service, operation, status_code, elapsed_ms, error_code) "
        "VALUES (?, ?, ?, ?, ?)",
        (service, operation, status_code, elapsed_ms, error_code),
    )


def get_lead(connection: sqlite3.Connection, chat_id: int) -> Lead:
    row = connection.execute("SELECT * FROM leads WHERE chat_id = ?", (chat_id,)).fetchone()
    return Lead(**{name: row[name] for name in asdict(Lead())}) if row else Lead()


def get_conversation_lead(connection: sqlite3.Connection, chat_id: int) -> Lead:
    member_ids = conversation_chat_ids(connection, chat_id)
    placeholders = ",".join("?" for _ in member_ids)
    rows = connection.execute(
        f"SELECT * FROM leads WHERE chat_id IN ({placeholders}) "
        "ORDER BY julianday(updated_at) DESC, chat_id DESC",
        member_ids,
    ).fetchall()
    return Lead(
        **{
            name: next((row[name] for row in rows if row[name] is not None), None)
            for name in asdict(Lead())
        }
    )


def cancel_generation(connection: sqlite3.Connection, chat_id: int) -> None:
    """Invalidate queued and in-flight work. A reserved send cannot be recalled."""
    connection.execute(
        "UPDATE jobs SET status = 'done', generation = generation + 1 "
        "WHERE status IN ('pending', 'processing') "
        "AND message_id IN (SELECT id FROM messages WHERE chat_id = ?) "
        "AND NOT EXISTS (SELECT 1 FROM outgoing_attempts a "
        "WHERE a.request_id = 'consultation:' || jobs.id AND a.status IN ('sent', 'unknown'))",
        (chat_id,),
    )


def invalidate_conversation(connection: sqlite3.Connection, chat_id: int) -> None:
    member_ids = conversation_chat_ids(connection, chat_id)
    for member_id in member_ids:
        cancel_generation(connection, member_id)
