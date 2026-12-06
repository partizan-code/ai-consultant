"""Explicit OpenRouter-only development chat; no backend, Umnico or database access."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from dotenv import dotenv_values
from loguru import logger

from ai_consultant_bot.ai_core.contracts import OrchestrationResult
from ai_consultant_bot.ai_core.decision import (
    DEFAULT_DECISION_CLARIFICATION_POLICY,
    DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY,
    DEFAULT_DECISION_POLICY,
    validate_decision_policy,
)
from ai_consultant_bot.ai_core.legacy import build_legacy_request
from ai_consultant_bot.ai_core.query_planner import (
    DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
    validate_query_planner_prompt,
)
from ai_consultant_bot.ai_core.sales import DEFAULT_SALES_SYSTEM_PROMPT, validate_sales_prompt
from ai_consultant_bot.ai_core.sandbox_diagnostics import RetrievalDiagnostics
from ai_consultant_bot.ai_core.support import DEFAULT_SUPPORT_SYSTEM_PROMPT, validate_support_prompt
from ai_consultant_bot.ai_core.text_workflow import create_text_orchestrator
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.knowledge import KnowledgeBase, KnowledgeDocument
from ai_consultant_bot.logging_config import configure_logging
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import Lead


def load_model_settings(path: Path, *, model: str | None = None) -> Settings:
    """Read only model settings from an explicit file, ignoring process credentials."""
    with path.open(encoding="utf-8") as stream:
        values = dotenv_values(stream=stream, interpolate=False)
    key = (values.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise ValueError("OPENROUTER_API_KEY is required")
    knowledge_path = Path(values.get("KNOWLEDGE_BASE_PATH") or "knowledge_base")
    if not knowledge_path.is_absolute():
        knowledge_path = path.resolve().parent / knowledge_path
    return Settings(
        environment="local",
        register_webhook=False,
        openrouter_api_key=key,
        openrouter_proxy_url=(values.get("OPENROUTER_PROXY_URL") or "").strip(),
        default_model=model or values.get("MODEL_TEST_MODEL") or Settings().default_model,
        decision_api_model=(
            values.get("MODEL_TEST_DECISION_API_MODEL") or Settings().decision_api_model
        ).strip(),
        decision_min_confidence=float(values.get("MODEL_TEST_DECISION_MIN_CONFIDENCE") or "0.80"),
        support_model=(values.get("MODEL_TEST_SUPPORT_MODEL") or "").strip(),
        knowledge_base_path=knowledge_path,
    )


class ModelDialogue:
    def __init__(
        self,
        settings: Settings,
        *,
        knowledge: Sequence[KnowledgeDocument] | None = None,
        support_system_prompt: str = DEFAULT_SUPPORT_SYSTEM_PROMPT,
        decision_policy: str = DEFAULT_DECISION_POLICY,
        decision_clarification_policy: str = DEFAULT_DECISION_CLARIFICATION_POLICY,
        decision_multiple_intents_policy: str = DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY,
        knowledge_query_planner_prompt: str = DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
        sales_system_prompt: str = DEFAULT_SALES_SYSTEM_PROMPT,
    ) -> None:
        self.settings = settings
        self.support_system_prompt = validate_support_prompt(support_system_prompt)
        self.sales_system_prompt = validate_sales_prompt(sales_system_prompt)
        self.decision_policy = validate_decision_policy(decision_policy)
        self.decision_clarification_policy = validate_decision_policy(decision_clarification_policy)
        self.decision_multiple_intents_policy = validate_decision_policy(
            decision_multiple_intents_policy
        )
        self.knowledge_query_planner_prompt = validate_query_planner_prompt(
            knowledge_query_planner_prompt
        )
        self.conversation_id = uuid4().hex
        self.session_id = uuid4().hex
        self.session_generation = 0
        self.knowledge = KnowledgeBase(settings)
        if knowledge is None:
            self.knowledge.reload()
        else:
            self.knowledge.documents = tuple(knowledge)
        self.history: list[dict[str, str]] = []
        self.lead = Lead()
        self.payment_options_mentioned = False

    def reset(self) -> None:
        self.session_id = uuid4().hex
        self.session_generation += 1
        self.history = []
        self.lead = Lead()
        self.payment_options_mentioned = False

    def restore(self, state: object) -> None:
        """Restore bounded, plain session data without loading any client records."""
        if not isinstance(state, dict) or set(state) != {
            "history",
            "lead",
            "payment_options_mentioned",
            "conversation_id",
            "session_id",
            "session_generation",
        }:
            raise ValueError("Invalid test dialogue state")
        history, lead = state["history"], state["lead"]
        if (
            not isinstance(history, list)
            or len(history) > self.settings.history_context_messages + 1
            or not isinstance(lead, dict)
            or set(lead) != set(asdict(Lead()))
            or type(state["payment_options_mentioned"]) is not bool
            or type(state["session_generation"]) is not int
            or state["session_generation"] < 0
            or any(
                not isinstance(state[key], str)
                or len(state[key]) != 32
                or any(char not in "0123456789abcdef" for char in state[key])
                for key in ("conversation_id", "session_id")
            )
        ):
            raise ValueError("Invalid test dialogue state")
        total = 0
        for item in history:
            if (
                not isinstance(item, dict)
                or set(item) != {"direction", "text"}
                or item["direction"] not in ("incoming", "outgoing")
                or not isinstance(item["text"], str)
            ):
                raise ValueError("Invalid test dialogue history")
            total += len(item["text"])
        if total > self.settings.history_context_chars + self.settings.consultation_reply_max_chars:
            raise ValueError("Test dialogue history exceeds context limit")
        if any(
            value is not None
            and (not isinstance(value, str) or len(value) > self.settings.lead_field_max_chars)
            for value in lead.values()
        ):
            raise ValueError("Invalid test dialogue lead")
        self.history = [dict(item) for item in history]
        self.lead = Lead(**lead)
        self.payment_options_mentioned = state["payment_options_mentioned"]
        self.conversation_id = state["conversation_id"]
        self.session_id = state["session_id"]
        self.session_generation = state["session_generation"]

    def state(self) -> dict:
        return {
            "history": [dict(item) for item in self.history],
            "lead": asdict(self.lead),
            "payment_options_mentioned": self.payment_options_mentioned,
            "conversation_id": self.conversation_id,
            "session_id": self.session_id,
            "session_generation": self.session_generation,
        }

    async def reply(self, text: str, client: OpenRouterClient) -> str:
        return (await self.reply_result(text, client)).text

    async def reply_result(
        self,
        text: str,
        client: OpenRouterClient,
        *,
        diagnostics_sink: Callable[[RetrievalDiagnostics], None] | None = None,
    ) -> OrchestrationResult:
        """Return validated workflow metadata along with the reply, without storing it in history."""
        text = text.strip()
        if not text or len(text) > self.settings.history_context_chars:
            raise ValueError("Message is empty or exceeds the context limit")
        before = self.state()
        history = [*self.history, {"direction": "incoming", "text": text}]
        remaining = self.settings.history_context_chars
        context: list[dict[str, str]] = []
        for item in reversed(history[-self.settings.history_context_messages :]):
            if len(item["text"]) > remaining:
                break
            context.append(item)
            remaining -= len(item["text"])
        context.reverse()
        request = build_legacy_request(
            history=context,
            lead=self.lead,
            post={},
            source_type="message",
            knowledge=self.knowledge.documents,
            dialogue_state={"payment_options_mentioned": self.payment_options_mentioned},
            model=self.settings.default_model,
            conversation_id=self.conversation_id,
            session_id=self.session_id,
            session_generation=self.session_generation,
        )
        result = await create_text_orchestrator(
            self.settings,
            client,
            self.support_system_prompt,
            self.decision_policy,
            self.knowledge_query_planner_prompt,
            sales_system_prompt=self.sales_system_prompt,
            decision_clarification_policy=self.decision_clarification_policy,
            decision_multiple_intents_policy=self.decision_multiple_intents_policy,
            diagnostics_sink=diagnostics_sink,
        ).run(request)
        if self.state() != before:
            raise APIError("ai_core", "test_dialogue_superseded")
        if result.consultation is not None:
            consultation = result.consultation
            fields = asdict(self.lead)
            fields.update(
                {
                    key: value
                    for key, value in asdict(consultation.lead).items()
                    if value is not None
                }
            )
            fields.update({key: None for key in consultation.cleared_fields})
            self.lead = Lead(**fields)
        self.history = [*context, {"direction": "outgoing", "text": result.text}]
        self.payment_options_mentioned |= any(
            word in result.text.casefold() for word in ("рассроч", "кредит", "частями")
        )
        return result


async def run_dialogue(settings: Settings, messages: list[str]) -> None:
    dialogue = ModelDialogue(settings)
    async with OpenRouterClient(settings) as client:
        if messages:
            for text in messages:
                print(f"Клиент: {text}")
                print(f"Лейла: {await dialogue.reply(text, client)}")
            return
        print("Введите тестовое сообщение. /exit или Ctrl+C завершает диалог.")
        while True:
            text = input("Клиент: ").strip()
            if text == "/exit":
                return
            if text:
                print(f"Лейла: {await dialogue.reply(text, client)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env.model-test"))
    parser.add_argument("--model", help="OpenRouter model ID; overrides MODEL_TEST_MODEL")
    parser.add_argument("--message", action="append", default=[], help="Repeat for a dialogue")
    args = parser.parse_args()
    configure_logging("INFO")
    try:
        settings = load_model_settings(args.env_file, model=args.model)
        print(f"Модель: {settings.default_model}")
        print("Реальные платные запросы к OpenRouter. Используйте вымышленные данные.")
        print("Umnico не подключён. Диалог хранится только в памяти этого процесса.")
        asyncio.run(run_dialogue(settings, args.message))
    except APIError as error:
        logger.error("Тест модели не выполнен: {}.", error)
        return 1
    except (OSError, ValueError):
        logger.error("Проверьте отдельный файл настроек, базу знаний и длину сообщения.")
        return 1
    except (EOFError, KeyboardInterrupt):
        print("\nДиалог завершён.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
