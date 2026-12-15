"""Shared OpenRouter accounting from synthetic responses."""

import asyncio
import json

import httpx
import pytest

from ai_consultant_bot.config import Settings
from ai_consultant_bot.model_usage import ModelUsage
from ai_consultant_bot.openrouter import CompletionAPIError, CompletionResult, OpenRouterClient


def chat_response(content, *, stage="support", cost=0.000017):
    return {
        "model": "actual/" + stage,
        "provider": "actual-provider",
        "id": "generation-" + stage,
        "usage": {"prompt_tokens": 31, "completion_tokens": 9, "cost": cost},
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
    }


@pytest.mark.parametrize("cost", [0, 0.0000000000037, None])
def test_completion_usage_and_text_compatibility_issue_one_request_each(cost):
    data = chat_response("  synthetic answer  ", cost=cost)
    calls = []

    def handler(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=data)

    async def run():
        async with OpenRouterClient(
            Settings(openrouter_api_key="synthetic-key"), transport=httpx.MockTransport(handler)
        ) as client:
            messages = [{"role": "user", "content": "synthetic"}]
            result = await client.complete_with_usage(
                messages, model="requested/model", max_tokens=25
            )
            assert result == CompletionResult(
                "synthetic answer",
                ModelUsage("actual/support", "actual-provider", 31, 9, cost, "generation-support"),
            )
            assert await client.complete(messages) == "synthetic answer"

    asyncio.run(run())
    assert len(calls) == 2
    assert all(call["usage"] == {"include": True} for call in calls)
    assert calls[0]["model"] == "requested/model" and calls[0]["max_tokens"] == 25


@pytest.mark.parametrize(
    "usage",
    [None, {}, {"prompt_tokens": True, "completion_tokens": -1, "cost": "0"}, {"cost": 10**400}],
)
def test_missing_or_invalid_metadata_is_never_inferred(usage):
    data = chat_response("answer")
    for key in ("model", "provider", "id"):
        data.pop(key)
    data["usage"] = usage

    async def run():
        async with OpenRouterClient(
            Settings(openrouter_api_key="synthetic-key"),
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data)),
        ) as client:
            result = await client.complete_with_usage([{"role": "user", "content": "synthetic"}])
            assert result.usage == ModelUsage()

    asyncio.run(run())


def test_completion_error_retains_only_safe_usage():
    data = chat_response("private-content")
    data["choices"] = []

    async def run():
        async with OpenRouterClient(
            Settings(openrouter_api_key="synthetic-key"),
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=data)),
        ) as client:
            with pytest.raises(CompletionAPIError) as caught:
                await client.complete_with_usage([{"role": "user", "content": "private-prompt"}])
            assert caught.value.usage.cost_usd == 0.000017
            assert "private-" not in str(vars(caught.value))

    asyncio.run(run())


def test_usage_summary_counts_each_generation_once_and_keeps_real_zero():
    from ai_consultant_bot.model_usage import usage_trace

    billed = ModelUsage(input_tokens=10, output_tokens=3, cost_usd=0.01, generation_id="same")
    free = ModelUsage(input_tokens=5, output_tokens=0, cost_usd=0.0, generation_id="free")
    trace = usage_trace([("first", billed), ("duplicate", billed), ("free", free)])
    assert [call["stage"] for call in trace["llm_calls"]] == ["first", "free"]
    summary = trace["usage_summary"]
    assert summary["cost_complete"] and summary["total_cost_usd"] == 0.01
    assert summary["total_input_tokens"] == 15 and summary["total_output_tokens"] == 3


def test_unknown_usage_keeps_billed_subtotal_without_claiming_a_total():
    from ai_consultant_bot.model_usage import usage_trace

    trace = usage_trace(
        [
            ("first", ModelUsage(cost_usd=0.01)),
            ("failed", ModelUsage()),
        ]
    )
    summary = trace["usage_summary"]
    assert summary["known_cost_usd"] == 0.01
    assert summary["total_cost_usd"] is None and not summary["cost_complete"]
    assert summary["missing_cost_stages"] == ["failed"]
