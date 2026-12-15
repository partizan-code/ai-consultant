"""V2 rounds, limits and accounting with synthetic HTTP responses only."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest

from ai_consultant_bot.ai_core import V2Dialogue, V2Error
from ai_consultant_bot.ai_core.skills import load_skill
from ai_consultant_bot.config import Settings
from ai_consultant_bot.openrouter import OpenRouterClient


def tool_call(
    identifier="call_1", name="load_skill", arguments='{"skill_id":"online-communication"}'
):
    return {
        "id": identifier,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def response(*, calls=None, text="Здравствуйте!", finish=None, number=1, reasoning=None):
    message = {"role": "assistant", "content": text if calls is None else None}
    if calls is not None:
        message["tool_calls"] = calls
    if reasoning is not None:
        message["reasoning_details"] = reasoning
    return httpx.Response(
        200,
        json={
            "id": f"gen_{number}",
            "model": "openai/synthetic",
            "provider": "synthetic",
            "choices": [
                {"finish_reason": finish or ("tool_calls" if calls else "stop"), "message": message}
            ],
            "usage": {
                "prompt_tokens": 10 * number,
                "completion_tokens": number,
                "cost": 0.001 * number,
            },
        },
    )


@pytest.mark.parametrize("count", [0, 1, 4])
def test_v2_direct_and_tool_rounds_preserve_protocol_and_usage(count):
    requests = []
    reasoning = [{"type": "reasoning.encrypted", "data": "synthetic-encrypted", "index": 0}]
    skill = load_skill()
    settings = Settings(openrouter_api_key="synthetic", max_completion_tokens=123)

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["max_completion_tokens"] == 123 and "max_tokens" not in payload
        assert payload["provider"] == {"require_parameters": True}
        assert payload["tools"][0]["function"]["name"] == "load_skill"
        assert request.headers["Authorization"] == "Bearer synthetic"
        if len(requests) == 1:
            assert skill not in json.dumps(payload, ensure_ascii=False)
            return (
                response(calls=[tool_call(str(i)) for i in range(count)], reasoning=reasoning)
                if count
                else response()
            )
        messages = payload["messages"]
        assert messages[2]["reasoning_details"] == reasoning
        assert messages[2]["tool_calls"] == [tool_call(str(i)) for i in range(count)]
        assert messages[3:] == [
            {"role": "tool", "tool_call_id": str(i), "content": skill} for i in range(count)
        ]
        assert payload["tool_choice"] == "none"
        return response(text="Какой город вас интересует?", number=2)

    async def run():
        dialogue = V2Dialogue(settings)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            reply, trace = await dialogue.reply("Где ваш салон?", client)
        assert len(requests) == (2 if count else 1)
        assert len(dialogue.state()["history"]) == 2
        assert dialogue.state()["history"][-1]["text"] == reply
        assert len(trace["tools"]) == count
        assert trace["usage_summary"]["total_cost_usd"] == (0.003 if count else 0.001)
        assert trace["usage_summary"]["total_input_tokens"] == (30 if count else 10)
        assert len(trace["llm_calls"]) == (2 if count else 1)
        encoded = json.dumps(trace, ensure_ascii=False)
        for forbidden in (
            "Где ваш салон?",
            skill,
            "synthetic-encrypted",
            "arguments",
            "tool_call_id",
        ):
            assert forbidden not in encoded

    asyncio.run(run())


@pytest.mark.parametrize(
    "calls",
    [
        [tool_call(name="private-tool-name")],
        [tool_call(arguments='{"skill_id":"../../private"}')],
        [tool_call(arguments='{"skill_id":"online-communication","extra":1}')],
        [
            tool_call(
                arguments='{"skill_id":"online-communication","skill_id":"online-communication"}'
            )
        ],
        [tool_call(arguments='{"skill_id":4}')],
        [tool_call(arguments='{"skill_id":null}')],
        [tool_call(arguments='{"skill_id":["online-communication"]}')],
        [tool_call(arguments='{"skill_id":"unknown"}')],
        [tool_call(arguments='{"skill_id":"."}')],
        [tool_call(arguments='{"skill_id":".."}')],
        [tool_call(arguments="[]")],
        [tool_call(arguments="{")],
        [tool_call(), tool_call()],
        [tool_call(str(i)) for i in range(5)],
    ],
)
def test_v2_rejects_bad_tool_batches_without_loading_or_changing_history(calls, monkeypatch):
    requests = []

    def forbidden():
        raise AssertionError("Rejected batch must not load a skill")

    monkeypatch.setattr("ai_consultant_bot.ai_core.load_skill", forbidden)

    def handler(request):
        requests.append(request)
        return response(calls=calls)

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error) as caught:
                await dialogue.reply("Синтетический вопрос", client)
        assert dialogue.state() == before and len(requests) == 1
        assert caught.value.usage_trace["usage_summary"]["total_cost_usd"] == 0.001
        assert "private" not in json.dumps(caught.value.usage_trace)

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["http", "timeout", "json", "empty", "length", "tool", "long"])
def test_v2_second_round_failures_keep_first_usage_and_state(failure):
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return response(calls=[tool_call()])
        if failure == "http":
            return httpx.Response(502, text="secret body")
        if failure == "timeout":
            raise httpx.ReadTimeout("secret timeout")
        if failure == "json":
            return httpx.Response(200, text="invalid json")
        return response(
            calls=[tool_call()] if failure == "tool" else None,
            text="" if failure == "empty" else "x" * 451 if failure == "long" else "partial",
            finish="length" if failure == "length" else None,
            number=2,
        )

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error) as caught:
                await dialogue.reply("Вопрос", client)
        assert len(requests) == 2 and dialogue.state() == before
        trace = caught.value.usage_trace
        assert len(trace["llm_calls"]) == 2
        assert trace["llm_calls"][0]["cost_usd"] == 0.001
        unknown = failure in {"http", "timeout", "json"}
        assert trace["usage_summary"]["cost_complete"] is not unknown
        assert trace["usage_summary"]["total_cost_usd"] == (None if unknown else 0.003)
        assert "secret" not in str(caught.value) + json.dumps(trace)

    asyncio.run(run())


def test_v2_deadline_cancels_without_retry_and_keeps_usage():
    requests = []

    async def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return response(calls=[tool_call()])
        await asyncio.sleep(1)
        raise AssertionError("Deadline must cancel the second request")

    async def run():
        settings = Settings(
            openrouter_api_key="synthetic", connect_timeout=0.01, openrouter_read_timeout=0.01
        )
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error, match="v2_deadline_exceeded") as caught:
                await dialogue.reply("Вопрос", client)
        assert dialogue.state() == before and len(requests) == 2
        assert caught.value.usage_trace["usage_summary"]["known_cost_usd"] == 0.001
        assert not caught.value.usage_trace["usage_summary"]["cost_complete"]

    asyncio.run(run())


def test_v2_context_keeps_recent_complete_pairs():
    settings = Settings(
        openrouter_api_key="synthetic", history_context_messages=5, history_context_chars=50
    )
    dialogue = V2Dialogue(settings)
    state = dialogue.state()
    state["history"] = [
        {"direction": direction, "text": text}
        for text in ("old", "recent")
        for direction in ("incoming", "outgoing")
    ]
    dialogue.restore(state)

    async def run():
        async with OpenRouterClient(
            settings, transport=httpx.MockTransport(lambda r: response(text="Ответ"))
        ) as client:
            await dialogue.reply("Вопрос", client)
        history = dialogue.state()["history"]
        assert len(history) == 4 and history[0]["text"] == "recent"
        dialogue.restore(dialogue.state())
        # A new text consuming all context drops whole older pairs.
        await_reply = replace(settings, history_context_chars=5)
        dialogue.settings = await_reply
        async with OpenRouterClient(
            await_reply, transport=httpx.MockTransport(lambda r: response(text="Ответ"))
        ) as client:
            await dialogue.reply("12345", client)
        assert dialogue.state()["history"] == []

    asyncio.run(run())


@pytest.mark.parametrize(
    "change",
    [
        {"engine": "current"},
        {"session_generation": True},
        {"session_id": "bad"},
        {"history": [{"direction": "incoming", "text": "unpaired"}]},
        {
            "history": [
                {"direction": "outgoing", "text": "x"},
                {"direction": "incoming", "text": "y"},
            ]
        },
        {"extra": "forbidden"},
    ],
)
def test_v2_restore_rejects_invalid_state(change):
    dialogue = V2Dialogue(Settings())
    before = dialogue.state()
    changed = deepcopy(before)
    changed.update(change)
    with pytest.raises(ValueError):
        dialogue.restore(changed)
    assert dialogue.state() == before


@pytest.mark.parametrize(
    "message,finish",
    [
        ({"role": "user", "content": "wrong role"}, "stop"),
        ({"role": "assistant", "content": ["not plain text"]}, "stop"),
        ({"role": "assistant", "content": "partial"}, "length"),
        ({"role": "assistant", "content": "partial"}, "content_filter"),
        ({"role": "assistant", "tool_calls": [tool_call("")]}, "tool_calls"),
        ({"role": "assistant", "tool_calls": [tool_call(arguments={})]}, "tool_calls"),
        ({"role": "assistant", "tool_calls": [tool_call()]}, "stop"),
        ({"role": "assistant", "tool_calls": {}}, "tool_calls"),
    ],
)
def test_v2_transport_rejects_malformed_first_response_with_accounting(message, finish):
    requests = []

    def handler(request):
        requests.append(request)
        data = response().json()
        data["choices"] = [{"message": message, "finish_reason": finish}]
        return httpx.Response(200, json=data)

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            expected = {
                "length": "completion_truncated",
                "content_filter": "completion_filtered",
            }.get(finish, "invalid_tool_completion_response")
            with pytest.raises(V2Error, match=expected) as caught:
                await dialogue.reply("Вопрос", client)
        assert len(requests) == 1 and dialogue.state() == before
        assert caught.value.usage_trace["usage_summary"]["total_cost_usd"] == 0.001

    asyncio.run(run())


def test_v2_missing_usage_is_unknown_and_tool_payloads_do_not_cross_user_turns():
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return response(calls=[tool_call()], reasoning=[{"data": "synthetic-reasoning"}])
        if len(requests) == 3:
            assert [item["role"] for item in payload["messages"]] == [
                "system",
                "user",
                "assistant",
                "user",
            ]
            assert not any(
                "reasoning_details" in item or "tool_calls" in item for item in payload["messages"]
            )
            assert load_skill() not in json.dumps(payload, ensure_ascii=False)
        data = response(number=len(requests)).json()
        data.pop("usage")
        return httpx.Response(200, json=data)

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            _, trace = await dialogue.reply("Вопрос", client)
            assert trace["usage_summary"]["known_cost_usd"] == 0.001
            assert trace["usage_summary"]["total_cost_usd"] is None
            _, trace = await dialogue.reply("Продолжение", client)
            assert trace["llm_calls"][0]["usage_status"] == "unavailable"
            assert trace["usage_summary"]["total_cost_usd"] is None
        assert len(requests) == 3

    asyncio.run(run())
