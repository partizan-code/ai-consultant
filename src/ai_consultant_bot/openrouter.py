"""Minimal non-streaming OpenRouter chat client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, TypedDict

import httpx

from ai_consultant_bot.api_http import APIError, create_http_client, request_json
from ai_consultant_bot.config import Settings
from ai_consultant_bot.model_usage import ModelUsage, extract_model_usage


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class CompletionResult:
    text: str
    usage: ModelUsage


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolCompletionResult:
    text: str | None
    tool_calls: tuple[ToolCall, ...]
    assistant_message: dict
    usage: ModelUsage


class CompletionAPIError(APIError):
    """Preserve accounting from rejected responses without retaining their content."""

    def __init__(self, error: APIError, usage: ModelUsage) -> None:
        super().__init__(
            error.service,
            error.code,
            error.status_code,
            definitely_not_sent=error.definitely_not_sent,
        )
        self.usage = usage


class OpenRouterClient:
    def __init__(
        self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._settings = settings
        self._http = create_http_client(
            settings.openrouter_base_url,
            connect_timeout=settings.connect_timeout,
            read_timeout=settings.openrouter_read_timeout,
            transport=transport,
            proxy_url=settings.openrouter_proxy_url or None,
        )

    async def __aenter__(self) -> OpenRouterClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def complete(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """Backward-compatible text-only interface; exactly one generation request."""
        return (await self.complete_with_usage(messages, model=model, max_tokens=max_tokens)).text

    async def complete_with_usage(
        self,
        messages: list[ChatMessage],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> CompletionResult:
        """Caller supplies a stored model override; secrets are never persisted here."""
        key = self._settings.openrouter_api_key
        if not key or any(char.isspace() for char in key):
            raise APIError("openrouter", "missing_or_invalid_api_key")
        selected_model = self._settings.default_model if model is None else model
        if not selected_model.strip() or not messages:
            raise ValueError("A model and at least one message are required")
        if max_tokens is not None and (type(max_tokens) is not int or max_tokens <= 0):
            raise ValueError("max_tokens must be a positive integer")
        try:
            data = await request_json(
                self._http,
                "openrouter",
                "POST",
                "chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                body={
                    "model": selected_model,
                    "messages": messages,
                    "max_tokens": self._settings.max_completion_tokens
                    if max_tokens is None
                    else max_tokens,
                    "stream": False,
                    "usage": {"include": True},
                },
            )
        except APIError as error:
            if error.code == "external_api_disabled":
                raise
            raise CompletionAPIError(error, ModelUsage()) from None
        usage = extract_model_usage(data)
        try:
            if not isinstance(data, dict) or "error" in data:
                raise ValueError
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if choice.get("finish_reason") != "stop":
                raise ValueError
            if not isinstance(text, str) or not text.strip():
                raise ValueError
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise CompletionAPIError(
                APIError("openrouter", "invalid_completion_response"), usage
            ) from None
        return CompletionResult(text.strip(), usage)

    async def complete_tool_round(
        self,
        messages: list[dict],
        *,
        model: str,
        tools: list[dict],
        tool_choice: str = "auto",
    ) -> ToolCompletionResult:
        """One non-streaming tool round; intermediate payloads stay request-local."""
        key = self._settings.openrouter_api_key
        if not key or any(char.isspace() for char in key):
            raise APIError("openrouter", "missing_or_invalid_api_key")
        if not model.strip() or not messages:
            raise ValueError("A model and at least one message are required")
        try:
            data = await request_json(
                self._http,
                "openrouter",
                "POST",
                "chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                body={
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": tool_choice,
                    "provider": {"require_parameters": True},
                    "max_completion_tokens": self._settings.max_completion_tokens,
                    "stream": False,
                    "usage": {"include": True},
                },
            )
        except APIError as error:
            raise CompletionAPIError(error, ModelUsage()) from None
        usage = extract_model_usage(data)
        rejection_code = "invalid_tool_completion_response"
        try:
            if not isinstance(data, dict):
                raise ValueError
            if "error" in data:
                rejection_code = "completion_provider_error"
                raise ValueError
            choice = data["choices"][0]
            finish = choice["finish_reason"]
            if "error" in choice or finish == "error":
                rejection_code = "completion_provider_error"
                raise ValueError
            if finish in ("length", "content_filter"):
                rejection_code = (
                    "completion_truncated" if finish == "length" else "completion_filtered"
                )
                raise ValueError
            message = choice["message"]
            if message["role"] != "assistant":
                raise ValueError
            if message.get("refusal"):
                rejection_code = "completion_refused"
                raise ValueError
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError
            raw_calls = message.get("tool_calls", [])
            if not isinstance(raw_calls, list):
                raise ValueError
            calls = []
            ids = set()
            for call in raw_calls:
                identifier, function = call["id"], call["function"]
                if (
                    call["type"] != "function"
                    or not isinstance(identifier, str)
                    or not identifier.strip()
                    or identifier in ids
                    or not isinstance(function["name"], str)
                    or not function["name"].strip()
                    or not isinstance(function["arguments"], str)
                ):
                    raise ValueError
                ids.add(identifier)
                calls.append(ToolCall(identifier, function["name"], function["arguments"]))
            if calls:
                if finish != "tool_calls":
                    raise ValueError
            else:
                if finish != "stop":
                    raise ValueError
                if not content or not content.strip():
                    rejection_code = "empty_completion_text"
                    raise ValueError
            assistant = {"role": "assistant", "content": content}
            if calls:
                assistant["tool_calls"] = raw_calls
                if "reasoning_details" in message:
                    assistant["reasoning_details"] = message["reasoning_details"]
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise CompletionAPIError(APIError("openrouter", rejection_code), usage) from None
        return ToolCompletionResult(
            None if calls else content.strip(), tuple(calls), assistant, usage
        )

    async def complete_structured(
        self, messages: list[ChatMessage], *, model: str, name: str, schema: dict
    ) -> CompletionResult:
        """One strict Chat Completions request, without tools, retries or JSON fallback."""
        key = self._settings.openrouter_api_key
        if not key or any(char.isspace() for char in key):
            raise APIError("openrouter", "missing_or_invalid_api_key")
        if not model.strip() or not messages:
            raise ValueError("A model and at least one message are required")
        try:
            data = await request_json(
                self._http,
                "openrouter",
                "POST",
                "chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                body={
                    "model": model,
                    "messages": messages,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": name, "strict": True, "schema": schema},
                    },
                    "provider": {"require_parameters": True},
                    "max_completion_tokens": self._settings.max_completion_tokens,
                    "stream": False,
                    "usage": {"include": True},
                },
            )
        except APIError as error:
            raise CompletionAPIError(error, ModelUsage()) from None
        usage = extract_model_usage(data)
        try:
            if not isinstance(data, dict) or "error" in data:
                raise ValueError
            choice = data["choices"][0]
            message = choice["message"]
            text = message["content"]
            if (
                choice["finish_reason"] != "stop"
                or message["role"] != "assistant"
                or message.get("refusal")
                or message.get("tool_calls")
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise ValueError
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise CompletionAPIError(
                APIError("openrouter", "invalid_structured_response"), usage
            ) from None
        return CompletionResult(text, usage)
