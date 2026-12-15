"""Explicit in-memory CLI for the same V2 dialogue used by the administrative chat."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace

from loguru import logger

from ai_consultant_bot.ai_core import V2Dialogue
from ai_consultant_bot.ai_core.knowledge import load_knowledge
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings, load_settings
from ai_consultant_bot.logging_config import configure_logging
from ai_consultant_bot.openrouter import OpenRouterClient


async def run_dialogue(settings: Settings, messages: list[str]) -> None:
    dialogue = V2Dialogue(settings, knowledge=load_knowledge(settings))
    async with OpenRouterClient(settings) as client:

        async def answer(text: str) -> None:
            reply, trace = await dialogue.reply(text, client)
            print(f"Лейла: {reply}")
            summary = trace["usage_summary"]
            label = "Стоимость" if summary["cost_complete"] else "Известная стоимость (неполная)"
            print(f"{label}: ${summary['known_cost_usd']:.12g} USD")

        if messages:
            for text in messages:
                print(f"Клиент: {text}")
                await answer(text)
            return
        print("Введите сообщение. /reset — очистить чат, /exit — завершить.")
        while True:
            text = input("Клиент: ").strip()
            if text == "/exit":
                return
            if text == "/reset":
                dialogue.reset()
            elif text:
                await answer(text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="OpenRouter model ID; overrides DEFAULT_MODEL")
    parser.add_argument("--message", action="append", default=[], help="Repeat for a dialogue")
    args = parser.parse_args()
    try:
        settings = load_settings()
        if args.model is not None:
            settings = replace(settings, default_model=args.model)
        configure_logging(settings.log_level)
        print(f"Модель: {settings.default_model}")
        print("Реальные платные запросы к OpenRouter. Используйте вымышленные данные.")
        print("Диалог хранится в памяти; клиентские записи и коннекторы не используются.")
        asyncio.run(run_dialogue(settings, args.message))
    except APIError as error:
        logger.error("Тест модели не выполнен: {}.", error)
        return 1
    except (OSError, ValueError):
        logger.error("Проверьте проектный .env и длину сообщения.")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nДиалог завершён.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
