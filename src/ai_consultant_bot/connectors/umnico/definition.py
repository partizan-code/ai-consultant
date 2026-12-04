"""Umnico settings schema and legacy bootstrap at the composition boundary."""

from typing import Any

from ai_consultant_bot.config import Settings
from ai_consultant_bot.connectors.registry import ConfigField, ConnectorDefinition
from ai_consultant_bot.connectors.umnico.config import UmnicoConfig
from ai_consultant_bot.webhooks import build_webhook_url


def definition(
    settings: Settings, *, transport: Any = None, connector_id: str = "umnico"
) -> ConnectorDefinition:
    from ai_consultant_bot.connectors.umnico.client import UmnicoClient

    fields = (
        ConfigField("umnico_base_url", "Адрес API", "text"),
        ConfigField("umnico_login", "Логин", "secret"),
        ConfigField("umnico_password", "Пароль", "secret"),
        ConfigField("umnico_api_key", "JWT", "secret"),
        ConfigField("umnico_user_id", "ID сотрудника-отправителя", "text"),
        ConfigField("webhook_token", "Секрет webhook", "secret"),
        ConfigField("public_base_url", "Публичный HTTPS-адрес backend", "text"),
        ConfigField("register_webhook", "Регистрировать webhook", "bool"),
        ConfigField("webhook_name", "Название webhook", "text"),
        ConfigField("webhook_max_bytes", "Лимит тела webhook, байт", "int", 1024, 10485760),
        ConfigField("webhook_limit", "Лимит регистраций webhook", "int", 1, 1000),
        ConfigField("umnico_history_verified", "Контракт истории подтверждён", "bool"),
        ConfigField("umnico_send_verified", "Контракт отправки подтверждён", "bool"),
        ConfigField("history_max_pages", "Лимит страниц истории", "int", 1, 10000),
        ConfigField("connect_timeout", "Тайм-аут подключения, с", "float", 0.1, 120),
        ConfigField("read_timeout", "Тайм-аут ответа API, с", "float", 0.1, 300),
        ConfigField("token_refresh_margin", "Запас обновления токена, с", "float", 0, 3600),
    )
    initial = {item.name: getattr(settings, item.name) for item in fields}
    initial["enabled"] = settings.umnico_enabled

    def create(values: dict[str, Any]) -> UmnicoClient:
        config = UmnicoConfig(
            **{item.name: values[item.name] for item in fields},
            external_apis_enabled=settings.external_apis_enabled,
        )
        if values["enabled"] and bool(config.umnico_login) != bool(config.umnico_password):
            raise ValueError("Логин и пароль задаются вместе")
        if values["enabled"]:
            if not (config.umnico_login or config.umnico_api_key) or not config.webhook_token:
                raise ValueError("Для подключения нужны доступ к API и секрет webhook")
            if config.umnico_send_verified and (
                not config.umnico_user_id.isascii()
                or not config.umnico_user_id.isdecimal()
                or int(config.umnico_user_id) <= 0
            ):
                raise ValueError("Укажите положительный ID сотрудника-отправителя")
            if config.register_webhook and not config.public_base_url:
                raise ValueError("Для регистрации нужен публичный HTTPS-адрес backend")
        if config.webhook_token:
            build_webhook_url(
                config.public_base_url or "https://validation.example", config.webhook_token
            )
        if not config.webhook_name.strip():
            raise ValueError("Название webhook не должно быть пустым")
        return UmnicoClient(config, transport=transport, connector_id=connector_id)

    return ConnectorDefinition(connector_id, "Umnico", fields, initial, create)
