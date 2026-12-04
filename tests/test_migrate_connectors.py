"""Connector migration and rollback on disposable databases, never working data."""

import sqlite3
from pathlib import Path

import pytest

from ai_consultant_bot.config import Settings
from ai_consultant_bot.migrate_connectors import migrate, migrate_file
from ai_consultant_bot.storage import SCHEMA, initialize_database, open_database


def legacy(path: Path) -> None:
    schema = SCHEMA.replace("    connector_id TEXT NOT NULL DEFAULT 'umnico',\n", "")
    schema = schema.replace("    reply_block_reason TEXT,\n", "")
    schema = schema.replace("UNIQUE (connector_id, account_id,", "UNIQUE (account_id,")
    schema = schema.replace("profile_username", "instagram_username")
    schema = schema.replace("    profile_url TEXT,\n    profile_label TEXT,\n", "")
    with sqlite3.connect(path) as db:
        db.executescript(schema)
        db.execute("INSERT INTO settings VALUES ('model', 'chosen/model')")
        db.execute(
            "INSERT INTO chats(id, account_id, lead_id, integration_id, source_type, source_id, paused) VALUES (7, 'a', 'l', 'i', 'message', 's', 0)"
        )
        db.execute(
            "INSERT INTO messages(id, chat_id, external_id, direction, text, occurred_at) VALUES (9, 7, 'msg', 'incoming', 'Диван', '2026-11-20T10:00:00Z')"
        )
        db.execute("INSERT INTO leads(chat_id, name) VALUES (7, 'Анна')")
        db.execute("INSERT INTO chat_profiles VALUES (7, 'customer', '2026-11-20T10:00:00Z')")
        db.execute(
            "INSERT INTO outgoing_attempts(request_id, chat_id, text, status) VALUES ('consultation:3', 7, 'Ответ', 'unknown')"
        )
        db.execute("INSERT INTO jobs(id, message_id, status) VALUES (3, 9, 'unknown')")


def test_explicit_migration_preserves_data_and_backup(tmp_path: Path) -> None:
    database, backup = tmp_path / "legacy.sqlite3", tmp_path / "backup.sqlite3"
    legacy(database)
    with open_database(database, timeout=1) as db:
        tables = ("messages", "leads", "jobs", "outgoing_attempts", "outgoing_receipts", "settings")
        before = {
            name: [dict(row) for row in db.execute(f"SELECT * FROM {name}")] for name in tables
        }
        with pytest.raises(RuntimeError, match="migrate_connectors"):
            initialize_database(db, Settings())
        assert "connector_id" not in {row[1] for row in db.execute("PRAGMA table_info(chats)")}
    migrate_file(database, backup)
    with open_database(database, timeout=1) as db:
        migrate(db)
        initialize_database(db, Settings())
        assert {
            name: [dict(row) for row in db.execute(f"SELECT * FROM {name}")] for name in tables
        } == before
        chat = db.execute("SELECT * FROM chats").fetchone()
        assert chat["id"] == 7 and chat["paused"] == 0 and chat["connector_id"] == "umnico"
        profile = db.execute("SELECT * FROM chat_profiles").fetchone()
        assert profile["profile_username"] == "customer"
        assert profile["profile_url"] == "https://www.instagram.com/customer/"
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    with sqlite3.connect(backup) as db:
        assert "connector_id" not in {row[1] for row in db.execute("PRAGMA table_info(chats)")}
        assert db.execute("SELECT status FROM outgoing_attempts").fetchone()[0] == "unknown"
    with pytest.raises(FileExistsError):
        migrate_file(database, backup)


def test_migration_rolls_back_on_invalid_foreign_keys(tmp_path: Path) -> None:
    database = tmp_path / "bad.sqlite3"
    legacy(database)
    with sqlite3.connect(database) as db:
        db.execute("UPDATE messages SET chat_id = 999")
    with open_database(database, timeout=1) as db:
        with pytest.raises(sqlite3.IntegrityError, match="rolled back"):
            migrate(db)
        assert "connector_id" not in {row[1] for row in db.execute("PRAGMA table_info(chats)")}
        assert db.execute("SELECT id FROM chats").fetchone()[0] == 7
        assert db.execute("SELECT chat_id FROM messages").fetchone()[0] == 999
        assert db.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_missing_source_never_creates_database_or_empty_backup(tmp_path):
    database, backup = tmp_path / "missing.sqlite3", tmp_path / "backup.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        migrate_file(database, backup)
    assert not database.exists() and not backup.exists()
