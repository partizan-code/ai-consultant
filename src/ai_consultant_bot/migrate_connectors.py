"""Explicit offline migration of channel identities; backend must be stopped."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

from ai_consultant_bot.storage import SCHEMA


def migrate(connection: sqlite3.Connection) -> None:
    """Preserve local IDs, jobs, receipts and send uncertainty in one transaction."""
    if connection.in_transaction:
        raise ValueError("Migration requires a connection without an active transaction")
    connection.execute("PRAGMA foreign_keys = OFF")
    try:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            columns = {row[1] for row in connection.execute("PRAGMA table_info(chats)")}
            if not columns:
                raise ValueError("Existing chats table required")
            jobs = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
            if "generation" not in jobs:
                raise ValueError("Run migrate_suggestions first")
            if "connector_id" not in columns:
                statement = SCHEMA.split("CREATE TABLE IF NOT EXISTS chats (", 1)[1].split(";", 1)[
                    0
                ]
                connection.execute("CREATE TABLE chats_new (" + statement)
                names = "id, account_id, lead_id, integration_id, source_type, source_id, paused, created_at"
                connection.execute(f"INSERT INTO chats_new ({names}) SELECT {names} FROM chats")
                connection.execute("DROP TABLE chats")
                connection.execute("ALTER TABLE chats_new RENAME TO chats")
                connection.execute(
                    "UPDATE chats SET reply_block_reason = 'comment_private_reply_unverified' "
                    "WHERE source_type = 'comment'"
                )
            profiles = {row[1] for row in connection.execute("PRAGMA table_info(chat_profiles)")}
            if "instagram_username" in profiles:
                connection.execute(
                    "ALTER TABLE chat_profiles RENAME COLUMN instagram_username TO profile_username"
                )
            if profiles and "profile_url" not in profiles:
                connection.execute("ALTER TABLE chat_profiles ADD COLUMN profile_url TEXT")
                connection.execute("ALTER TABLE chat_profiles ADD COLUMN profile_label TEXT")
                connection.execute(
                    "UPDATE chat_profiles SET profile_url = 'https://www.instagram.com/' || profile_username || '/', "
                    "profile_label = 'Instagram'"
                )
            if connection.execute("PRAGMA foreign_key_check").fetchone():
                raise sqlite3.IntegrityError("Foreign key check failed; migration rolled back")
    finally:
        connection.execute("PRAGMA foreign_keys = ON")


def migrate_file(database: Path, backup: Path) -> None:
    if database.resolve() == backup.resolve():
        raise ValueError("Backup must use a separate path")
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=rw", uri=True, timeout=5)
    try:
        # Check the source first; a misspelled path must not leave an empty backup.
        # Exclusive creation prevents overwriting an earlier backup.
        with backup.open("xb"):
            pass
        with sqlite3.connect(backup) as destination:
            connection.backup(destination)
        migrate(connection)
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument(
        "--backup", type=Path, required=True, help="New backup file; never overwritten"
    )
    args = parser.parse_args()
    migrate_file(args.database, args.backup)
    print(
        "Migration completed; original database preserved in backup. Connector is disabled by default."
    )


if __name__ == "__main__":
    main()
