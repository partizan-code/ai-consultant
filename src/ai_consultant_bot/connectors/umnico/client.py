"""Umnico client using the tested Direct contracts and bounded, single requests."""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from loguru import logger

from ai_consultant_bot.api_http import APIError, create_http_client, request_json
from ai_consultant_bot.connectors.base import HistoryPage, MessageEvent
from ai_consultant_bot.connectors.umnico.config import UmnicoConfig
from ai_consultant_bot.connectors.umnico.events import parse_event, parse_history_message
from ai_consultant_bot.webhooks import build_webhook_url


def normalize_jwt(value: str) -> str:
    if "\r" in value or "\n" in value:
        raise ValueError("JWT must not contain line breaks")
    parts = value.strip().split()
    if len(parts) == 1 and parts[0].lower() not in {"jwt", "bearer"}:
        return f"JWT {parts[0]}"
    if len(parts) == 2 and parts[0].lower() == "jwt":
        return f"JWT {parts[1]}"
    raise ValueError("Expected a JWT token with an optional JWT prefix")


def messaging_id(value: str) -> str:
    """Internal lead/source IDs are positive integers, never arbitrary URL paths."""
    if not value.isascii() or not value.isdecimal() or int(value) <= 0:
        raise APIError("umnico", "invalid_messaging_identifier")
    return str(int(value))


@dataclass(frozen=True)
class AccessToken:
    value: str = field(repr=False)
    expires_at: datetime


@dataclass(frozen=True)
class WebhookRegistration:
    webhook_id: int
    created: bool


def webhook_url_key(value: str) -> httpx.URL:
    try:
        url = httpx.URL(value)
    except (httpx.InvalidURL, ValueError):
        raise APIError("umnico", "invalid_webhook_response") from None
    return url.copy_with(path=url.path.rstrip("/"))


def validate_webhook(data: Any, expected_url: str) -> int:
    if (
        not isinstance(data, dict)
        or type(data.get("id")) is not int
        or data["id"] <= 0
        or not isinstance(data.get("url"), str)
        or webhook_url_key(data["url"]) != webhook_url_key(expected_url)
        or type(data.get("status")) is not int
        or data["status"] not in {0, 1}
    ):
        raise APIError("umnico", "invalid_webhook_response")
    if data["status"] == 0:
        raise APIError("umnico", "webhook_disabled")
    return data["id"]


def parse_token(payload: Any) -> AccessToken:
    try:
        if not isinstance(payload, dict):
            raise ValueError
        raw, expires = payload["token"], payload["expiresAt"]
        if not isinstance(raw, str) or not isinstance(expires, str):
            raise ValueError
        parsed = datetime.fromisoformat(expires.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
        return AccessToken(normalize_jwt(raw), parsed)
    except (KeyError, ValueError):
        raise APIError("umnico", "invalid_token_response") from None


def log_history_response_shape(data: Any) -> None:
    """Log only fixed field names and JSON types, never values or arbitrary keys."""
    fields = data if isinstance(data, dict) else {}
    field_types = {
        name: type(fields[name]).__name__ if name in fields else "missing"
        for name in ("messages", "cursor", "source")
    }
    messages = fields.get("messages")
    item_types = (
        sorted({type(item).__name__ for item in messages}) if isinstance(messages, list) else []
    )
    cursor = fields.get("cursor")
    logger.warning(
        "Некорректный формат истории Umnico: response_type={}; messages_type={}; "
        "message_item_types={}; cursor_type={}; cursor_negative={}; source_type={}.",
        type(data).__name__,
        field_types["messages"],
        item_types,
        field_types["cursor"],
        cursor < 0 if type(cursor) is int else None,
        field_types["source"],
    )


class UmnicoClient:
    @property
    def webhook_max_bytes(self) -> int:
        return self._settings.webhook_max_bytes

    def authenticate_webhook(self, token: str) -> None:
        if not self._settings.webhook_token:
            raise APIError("umnico", "webhook_not_configured", 503)
        if not secrets.compare_digest(token.encode(), self._settings.webhook_token.encode()):
            raise APIError("umnico", "unauthorized_webhook", 401)

    @property
    def history_max_pages(self) -> int:
        return self._settings.history_max_pages

    def parse_event(self, payload: Any) -> MessageEvent | None:
        return parse_event(payload, self.connector_id)

    def reply_block_reason(self, source_type: str) -> str | None:
        if source_type == "comment":
            return "comment_private_reply_unverified"
        if not self._settings.umnico_send_verified:
            return "send_contract_unverified"
        return None

    async def resolve_route(self, route: dict[str, Any]) -> dict[str, Any]:
        if route["source_real_id"] is not None:
            return route
        threads = await self.list_threads(route["lead_id"])
        matches = {
            str(item["realId"])
            for item in threads
            if item["id"] == route["source_id"]
            and item["type"] == route["source_type"]
            and str(item["saId"]) == route["integration_id"]
            and item["realId"] is not None
        }
        if not matches:
            raise APIError("umnico", "missing_source_real_id")
        if len(matches) != 1:
            raise APIError("umnico", "ambiguous_source_real_id")
        return {**route, "source_real_id": matches.pop()}

    async def history(self, route: dict[str, Any], cursor: int | None) -> HistoryPage:
        data = await self.history_page(route["lead_id"], route["source_real_id"], cursor=cursor)
        if any(item.get("messageId") is None for item in data["messages"]):
            raise APIError("umnico", "history_message_id_missing")
        try:
            events = [parse_history_message(route, item) for item in data["messages"]]
        except ValueError:
            raise APIError("umnico", "invalid_history_message") from None
        return HistoryPage(events, data["cursor"])

    async def send(self, route: dict[str, Any], text: str, request_id: str) -> None:
        try:
            await self.send_text(
                lead_id=route["lead_id"],
                source_real_id=route["source_real_id"],
                integration_id=route["integration_id"],
                text=text,
                custom_id=request_id,
            )
        except APIError as error:
            if error.code in {
                "send_contract_unverified",
                "external_api_disabled",
                "missing_or_invalid_sender",
                "missing_or_invalid_api_key",
                "invalid_messaging_identifier",
            }:
                raise APIError(
                    error.service, error.code, error.status_code, definitely_not_sent=True
                ) from None
            raise

    async def register(self, public_base_url: str) -> None:
        if self._settings.register_webhook:
            await self.ensure_webhook(
                build_webhook_url(public_base_url, self._settings.webhook_token, self.connector_id)
            )

    def __init__(
        self,
        settings: UmnicoConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        connector_id: str = "umnico",
    ) -> None:
        self.connector_id = connector_id
        self._settings = settings
        self._access: AccessToken | None = None
        self._refresh: AccessToken | None = None
        self._auth_lock = asyncio.Lock()
        self._webhook_lock = asyncio.Lock()
        self._http = create_http_client(
            settings.umnico_base_url,
            connect_timeout=settings.connect_timeout,
            read_timeout=settings.read_timeout,
            transport=transport,
            enabled=settings.external_apis_enabled,
        )

    async def __aenter__(self) -> UmnicoClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def _login(self) -> None:
        data = await request_json(
            self._http,
            "umnico",
            "POST",
            "v2/auth/login",
            body={"login": self._settings.umnico_login, "pass": self._settings.umnico_password},
        )
        self._accept_tokens(data, require_refresh=True)

    def _accept_tokens(self, data: Any, *, require_refresh: bool = False) -> None:
        if not isinstance(data, dict) or "accessToken" not in data:
            raise APIError("umnico", "invalid_token_response")
        access = parse_token(data["accessToken"])
        refresh = self._refresh
        if "refreshToken" in data:
            refresh = parse_token(data["refreshToken"])
        elif require_refresh:
            raise APIError("umnico", "invalid_token_response")
        if access.expires_at <= datetime.now(UTC):
            raise APIError("umnico", "expired_token_response")
        self._access, self._refresh = access, refresh

    async def _authorization(self) -> str:
        if not self._settings.umnico_login:
            try:
                return normalize_jwt(self._settings.umnico_api_key)
            except ValueError:
                raise APIError("umnico", "missing_or_invalid_api_key") from None
        async with self._auth_lock:
            now = datetime.now(UTC)
            margin = timedelta(seconds=self._settings.token_refresh_margin)
            if self._access and self._access.expires_at > now + margin:
                return self._access.value
            if self._refresh and self._refresh.expires_at > now:
                try:
                    data = await request_json(
                        self._http,
                        "umnico",
                        "POST",
                        "v2/auth/tokens",
                        headers={"Authorization": self._refresh.value},
                    )
                except APIError as error:
                    if error.status_code != 401:
                        raise
                    await self._login()
                else:
                    self._accept_tokens(data)
            else:
                await self._login()
            assert self._access is not None
            return self._access.value

    async def _request(self, method: str, path: str, *, body: dict[str, Any] | None = None) -> Any:
        authorization = await self._authorization()
        try:
            return await request_json(
                self._http,
                "umnico",
                method,
                path,
                headers={"Authorization": authorization},
                body=body,
            )
        except APIError as error:
            if error.status_code == 401 and self._access and self._access.value == authorization:
                self._access = None
            raise

    async def _get_list(self, path: str) -> list[dict[str, Any]]:
        data = await self._request("GET", path)
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise APIError("umnico", "invalid_response")
        return data

    async def list_webhooks(self) -> list[dict[str, Any]]:
        return await self._get_list("v2/webhooks/")

    async def list_integrations(self) -> list[dict[str, Any]]:
        return await self._get_list("v2/integrations")

    async def list_managers(self) -> list[dict[str, Any]]:
        """Read employees; choosing a sender remains an explicit Settings decision."""
        return await self._get_list("v2/managers")

    async def list_threads(self, lead_id: str) -> list[dict[str, Any]]:
        data = await self._get_list(f"v2/messaging/{messaging_id(lead_id)}/threads")
        threads = []
        for item in data:
            if (
                not isinstance(item.get("id"), str)
                or not item["id"].strip()
                or not isinstance(item.get("type"), str)
                or type(item.get("saId")) is not int
                or item["saId"] <= 0
                or (
                    item.get("realId") is not None
                    and (type(item["realId"]) is not int or item["realId"] <= 0)
                )
            ):
                raise APIError("umnico", "invalid_threads_response")
            # In particular, source.token never leaves this method.
            threads.append(
                {key: item.get(key) for key in ("id", "realId", "type", "saId", "expiresAt")}
            )
        return threads

    async def ensure_webhook(self, url: str) -> WebhookRegistration:
        """Check before one POST; never change existing records or retry creation."""
        expected = webhook_url_key(url)
        if (
            expected.scheme != "https"
            or not expected.host
            or expected.userinfo
            or expected.query
            or expected.fragment
        ):
            raise ValueError("Webhook URL must be HTTPS without credentials, query or fragment")
        async with self._webhook_lock:
            webhooks = await self.list_webhooks()
            matches = []
            for webhook in webhooks:
                if not isinstance(webhook.get("url"), str):
                    raise APIError("umnico", "invalid_webhook_response")
                if webhook_url_key(webhook["url"]) == expected:
                    matches.append(webhook)
            if matches:
                active = next((item for item in matches if item.get("status") == 1), matches[0])
                return WebhookRegistration(validate_webhook(active, url), created=False)
            if len(webhooks) >= self._settings.webhook_limit:
                raise APIError("umnico", "webhook_limit_reached")
            data = await self._request(
                "POST",
                "v2/webhooks/",
                body={"url": url, "name": self._settings.webhook_name, "events": []},
            )
            return WebhookRegistration(validate_webhook(data, url), created=True)

    async def history_page(
        self, lead_id: str, source_real_id: str, *, cursor: int | None = None
    ) -> dict[str, Any]:
        if not self._settings.umnico_history_verified:
            raise APIError("umnico", "history_contract_unverified")
        lead_id, source_real_id = messaging_id(lead_id), messaging_id(source_real_id)
        if cursor is not None and (type(cursor) is not int or cursor <= 0):
            raise APIError("umnico", "invalid_history_cursor")
        data = await self._request(
            "POST",
            f"v2/messaging/{lead_id}/history/{source_real_id}",
            body={} if cursor is None else {"cursor": cursor},
        )
        # An empty page can end with a null cursor, retaining the requested source.
        # Normalize only this explicit end marker; missing cursors stay invalid.
        if (
            isinstance(data, dict)
            and isinstance(data.get("messages"), list)
            and not data["messages"]
            and "cursor" in data
            and data["cursor"] is None
            and type(data.get("source")) is int
            and data["source"] in {0, int(source_real_id)}
        ):
            return {**data, "cursor": 0}
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("messages"), list)
            or any(not isinstance(item, dict) for item in data["messages"])
            or type(data.get("cursor")) is not int
            or data["cursor"] < 0
            or type(data.get("source")) is not int
        ):
            log_history_response_shape(data)
            raise APIError("umnico", "invalid_history_response")
        if not data["messages"]:
            if data["source"] != 0 or data["cursor"] != 0:
                raise APIError("umnico", "invalid_history_end")
        elif data["source"] != int(source_real_id):
            raise APIError("umnico", "history_source_mismatch")
        elif data["cursor"] == 0:
            raise APIError("umnico", "invalid_history_cursor")
        return data

    async def send_text(
        self,
        *,
        lead_id: str,
        source_real_id: str,
        integration_id: str,
        text: str,
        custom_id: str,
    ) -> None:
        if not self._settings.umnico_send_verified:
            raise APIError("umnico", "send_contract_unverified")
        lead_id, source_real_id = messaging_id(lead_id), messaging_id(source_real_id)
        try:
            user_id = int(self._settings.umnico_user_id)
            sa_id = int(integration_id)
            if user_id <= 0 or sa_id <= 0:
                raise ValueError
        except ValueError:
            raise APIError("umnico", "missing_or_invalid_sender") from None
        if not text.strip() or not custom_id.strip() or not source_real_id.strip():
            raise ValueError("Text, custom ID and source are required")
        data = await self._request(
            "POST",
            f"v2/messaging/{lead_id}/messages",
            body={
                "source": int(source_real_id),
                "userId": user_id,
                "saId": sa_id,
                "customId": custom_id,
                "message": {"text": text},
            },
        )
        if (
            not isinstance(data, list)
            or not data
            or any(not isinstance(item, dict) or not item for item in data)
        ):
            raise APIError("umnico", "invalid_send_response")
