"""Per-connector lifecycle, persistent configuration and serialized external operations."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.base import MessagingConnector
from ai_consultant_bot.storage import open_database


@dataclass(frozen=True)
class ConfigField:
    name: str
    label: str
    kind: str
    minimum: float = 0
    maximum: float = 0


@dataclass(frozen=True)
class ConnectorDefinition:
    connector_id: str
    label: str
    fields: tuple[ConfigField, ...]
    initial: dict[str, Any] = field(repr=False)
    create: Callable[[dict[str, Any]], MessagingConnector] = field(repr=False)


@dataclass
class ConnectorEntry:
    definition: ConnectorDefinition
    values: dict[str, Any] = field(repr=False)
    client: MessagingConnector | None = field(repr=False)
    revision: int = 0
    error_code: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)


class ConnectorRegistry:
    def __init__(self, settings: Settings, definitions: list[ConnectorDefinition]) -> None:
        self.settings = settings
        self.entries: dict[str, ConnectorEntry] = {}
        for definition in definitions:
            with open_database(settings.database_path, timeout=settings.database_timeout) as db:
                row = db.execute(
                    "SELECT value FROM settings WHERE key = ?",
                    (f"connector:{definition.connector_id}",),
                ).fetchone()
            revision, error_code = 0, None
            values = dict(definition.initial)
            client = None
            try:
                saved = json.loads(row[0]) if row else None
                if saved:
                    values.update(saved["values"])
                    revision = saved["revision"]
                client = definition.create(values)
            except (ValueError, TypeError, KeyError):
                error_code = "configuration_invalid"
            self.entries[definition.connector_id] = ConnectorEntry(
                definition, values, client, revision, error_code
            )

    @property
    def enabled_ids(self) -> list[str]:
        if not self.settings.external_apis_enabled:
            return []
        return [
            key
            for key, entry in self.entries.items()
            if entry.values["enabled"] and entry.client is not None
        ]

    def get(self, connector_id: str) -> ConnectorEntry:
        try:
            return self.entries[connector_id]
        except KeyError:
            raise APIError("connector", "connector_not_found") from None

    def client(self, connector_id: str) -> MessagingConnector:
        entry = self.get(connector_id)
        if entry.client is None:
            raise APIError("connector", "connector_unavailable")
        return entry.client

    @asynccontextmanager
    async def operation(self, connector_id: str) -> AsyncIterator[MessagingConnector]:
        entry = self.get(connector_id)
        async with entry.lock:
            if connector_id not in self.enabled_ids:
                raise APIError("connector", "connector_disabled")
            yield self.client(connector_id)

    def describe(self, connector_id: str) -> dict[str, Any]:
        entry = self.get(connector_id)
        return {
            "id": connector_id,
            "label": entry.definition.label,
            "enabled": entry.values["enabled"],
            "active": connector_id in self.enabled_ids,
            "revision": entry.revision,
            "error_code": entry.error_code,
            "fields": [
                {
                    "name": item.name,
                    "label": item.label,
                    "kind": item.kind,
                    **(
                        {"configured": bool(entry.values[item.name])}
                        if item.kind == "secret"
                        else {
                            "value": entry.values[item.name],
                            "minimum": item.minimum,
                            "maximum": item.maximum,
                        }
                    ),
                }
                for item in entry.definition.fields
            ],
        }

    async def update(self, connector_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = self.get(connector_id)
        async with entry.lock:
            if set(payload) != {"revision", "enabled", "values"} or not isinstance(
                payload["values"], dict
            ):
                raise ValueError("Некорректные настройки коннектора")
            if type(payload["revision"]) is not int or payload["revision"] != entry.revision:
                raise APIError("connector", "configuration_conflict")
            if type(payload["enabled"]) is not bool:
                raise ValueError("Активность должна быть логическим значением")
            fields = {item.name: item for item in entry.definition.fields}
            if set(payload["values"]) - fields.keys():
                raise ValueError("Неизвестный параметр коннектора")
            values = {**entry.values, **payload["values"], "enabled": payload["enabled"]}
            for name, item in fields.items():
                value = values[name]
                if item.kind in {"text", "secret"}:
                    if (
                        not isinstance(value, str)
                        or len(value) > 8192
                        or "\n" in value
                        or "\r" in value
                    ):
                        raise ValueError(f"Некорректное поле: {item.label}")
                    if item.kind == "text":
                        values[name] = value.strip()
                elif item.kind == "bool":
                    if type(value) is not bool:
                        raise ValueError(f"Некорректное поле: {item.label}")
                elif (
                    type(value) not in ({int} if item.kind == "int" else {int, float})
                    or not math.isfinite(value)
                    or not item.minimum <= value <= item.maximum
                ):
                    raise ValueError(f"Некорректное поле: {item.label}")
            # Existing routes and queued sends belong to this connection. Moving its
            # credentials to another account requires a separate connection/migration.
            replacement = entry.definition.create(values)
            revision = entry.revision + 1
            try:
                with (
                    open_database(
                        self.settings.database_path, timeout=self.settings.database_timeout
                    ) as db,
                    db,
                ):
                    db.execute(
                        "INSERT INTO settings(key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (
                            f"connector:{connector_id}",
                            json.dumps({"revision": revision, "values": values}),
                        ),
                    )
            except BaseException:
                await replacement.aclose()
                raise
            previous = entry.client
            entry.values, entry.client, entry.revision = values, replacement, revision
            entry.error_code = None
            if previous is not None:
                await previous.aclose()
            await self._register(entry)
            return self.describe(connector_id)

    async def _register(self, entry: ConnectorEntry) -> None:
        if entry.definition.connector_id not in self.enabled_ids:
            return
        try:
            await self.client(entry.definition.connector_id).register(
                entry.values.get("public_base_url", "")
            )
        except APIError as error:
            entry.error_code = error.code

    async def register_enabled(self) -> None:
        for entry in self.entries.values():
            async with entry.lock:
                await self._register(entry)

    async def aclose(self) -> None:
        for entry in self.entries.values():
            async with entry.lock:
                if entry.client is not None:
                    await entry.client.aclose()
