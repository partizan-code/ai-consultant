"""Local tunnel or noninteractive server startup, with optional registration."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import httpx
import uvicorn
from loguru import logger

from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings, load_settings
from ai_consultant_bot.connectors.catalog import needs_public_url
from ai_consultant_bot.logging_config import configure_logging
from ai_consultant_bot.web import create_app
from ai_consultant_bot.webhooks import build_webhook_url


def prompt_tunnel_url() -> str:
    while True:
        value = input("Текущий HTTPS-адрес туннеля tuna (без пути): ").strip()
        try:
            build_webhook_url(value, "validation")
        except ValueError:
            print("Укажите публичный HTTPS-адрес вида https://your-tunnel.example.com")
        else:
            return value


async def register_when_ready(
    server: uvicorn.Server,
    settings: Settings,
    webhook_url: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
) -> None:
    async with asyncio.timeout(settings.server_startup_timeout):
        while not server.started:
            if server.should_exit:
                raise RuntimeError("Server did not start")
            await asyncio.sleep(0.05)
    await server.config.app.state.connectors.register_enabled()


async def serve_backend(server: uvicorn.Server) -> None:
    try:
        await server.serve()
        if not server.started:
            raise RuntimeError("Server did not start")
    except SystemExit:
        # Uvicorn exits on bind/lifespan failure; keep cleanup in our event loop.
        raise RuntimeError("Server startup failed") from None


async def run_application(settings: Settings, tunnel_url: str | None = None) -> int:
    """Run the server before registering its callback; stop cleanly on failure."""
    public_url = tunnel_url or settings.public_base_url
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(replace(settings, public_base_url=public_url)),
            host=settings.server_host,
            port=settings.server_port,
            access_log=False,
            proxy_headers=False,
            timeout_graceful_shutdown=settings.server_shutdown_timeout,
        )
    )
    server_task = asyncio.create_task(serve_backend(server))
    registration_task = (
        asyncio.create_task(register_when_ready(server, settings, public_url))
        if settings.external_apis_enabled
        else None
    )
    try:
        if registration_task is None:
            logger.info("Запуск без регистрации webhook.")
            await server_task
            return 0
        done, _ = await asyncio.wait(
            (server_task, registration_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if registration_task not in done:
            await server_task
            return 1
        await registration_task
        logger.info("AI consultant bot is ready.")
        await server_task
        return 0
    except APIError as error:
        logger.error("Регистрация webhook не выполнена: {}.", error)
        return 1
    except (OSError, RuntimeError, TimeoutError):
        logger.error("Не удалось запустить сервер или дождаться его готовности.")
        return 1
    finally:
        if registration_task is not None:
            registration_task.cancel()
            await asyncio.gather(registration_task, return_exceptions=True)
        server.should_exit = True
        try:
            async with asyncio.timeout(settings.server_shutdown_timeout):
                await asyncio.wait((server_task,))
        except TimeoutError:
            server_task.cancel()
        await asyncio.gather(server_task, return_exceptions=True)


def main(settings: Settings | None = None, tunnel_url: str | None = None) -> int:
    """Python arguments support embedding/testing; no command-line arguments are read."""
    try:
        settings = load_settings() if settings is None else settings
    except (OSError, ValueError):
        logger.error("Не удалось загрузить конфигурацию: проверьте файл настроек и окружение.")
        return 1
    configure_logging(settings.log_level)
    try:
        if needs_public_url(settings) and settings.external_apis_enabled:
            tunnel_url = tunnel_url or settings.public_base_url
            if not tunnel_url:
                tunnel_url = prompt_tunnel_url()
        return asyncio.run(run_application(settings, tunnel_url))
    except (EOFError, KeyboardInterrupt):
        logger.info("Запуск остановлен пользователем.")
        return 0
    except ValueError:
        logger.error("Некорректный адрес туннеля или формат WEBHOOK_TOKEN.")
        return 1
