"""Synthetic V2 snapshots, strict tool batches, protocol and history isolation."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from loguru import logger

from ai_consultant_bot.ai_core import V2Dialogue, V2Error
from ai_consultant_bot.ai_core.knowledge import (
    DOCUMENT_ID,
    V2KnowledgeDocument,
    load_knowledge,
)
from ai_consultant_bot.ai_core.skills import load_skill
from ai_consultant_bot.config import Settings, load_settings
from ai_consultant_bot.openrouter import OpenRouterClient
from tests.test_ai_core_v2 import response, tool_call

SYNTHETIC_MARKDOWN = (
    "# Синтетическая доставка — не условия LEX’S\n"
    "Маркер: SYNTHETIC-DELIVERY-7391.\n"
    "Минск: тестовый тариф 731 BYN только для дивана ZETA. Другие города — уточнить.\n"
    "Дата согласуется отдельно. Занос: 43 BYN за этаж. Сборка: 89 BYN.\n"
    "Источник: вымышленная тестовая спецификация. Проверка фикстуры: 2026-12-15.\n"
)


def read_call(identifier="read_1", arguments='{"document_id":"delivery-by"}'):
    return tool_call(identifier, "read_knowledge", arguments)


def test_v2_knowledge_setting_uses_server_file_and_process_precedence(tmp_path):
    env_file = tmp_path / "backend.env"
    source = tmp_path / "delivery.md"
    env_file.write_text(f'AI_CONSULTANT_V2_KNOWLEDGE_FILE="{source}"\n', encoding="utf-8")
    assert load_settings(env_file, environ={}).v2_knowledge_file == source
    assert (
        load_settings(env_file, environ={"AI_CONSULTANT_V2_KNOWLEDGE_FILE": "  "}).v2_knowledge_file
        is None
    )
    assert (
        load_settings(
            env_file, environ={"AI_CONSULTANT_V2_KNOWLEDGE_FILE": "other.md"}
        ).v2_knowledge_file
        == tmp_path / "other.md"
    )
    assert str(source) not in repr(Settings(v2_knowledge_file=source))


@pytest.mark.parametrize("text", [SYNTHETIC_MARKDOWN, "Я" * 4000, "\ufeff" + SYNTHETIC_MARKDOWN])
def test_v2_knowledge_loads_complete_utf8_with_character_boundary(tmp_path, text):
    source = tmp_path / "delivery.MD"
    source.write_text(text, encoding="utf-8")
    document = load_knowledge(
        Settings(v2_knowledge_file=source, knowledge_base_path=tmp_path / "shared")
    )
    assert document.text == text.removeprefix("\ufeff")
    assert document.card() == {
        "document_id": "delivery-by",
        "title": "Доставка диванов по Беларуси",
        "description": (
            "География и тарифы доставки диванов LEX’S по Беларуси, "
            "согласование даты, занос и сборка."
        ),
        "region": "BY",
    }
    assert json.loads(document.tool_result()) == {
        "document_id": DOCUMENT_ID,
        "region": "BY",
        "body": document.text,
    }
    assert document.text not in repr(document)


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("unset", None),
        ("missing", "not_a_file"),
        ("directory", "not_a_file"),
        ("unreadable", "unreadable"),
        ("invalid_utf8", "invalid_utf8"),
        ("empty", "empty_document"),
        ("whitespace", "empty_document"),
        ("bytes", "byte_limit_exceeded"),
        ("characters", "character_limit_exceeded"),
        ("extension", "not_markdown"),
        ("shared", "inside_shared_knowledge"),
        ("symlink_shared", "inside_shared_knowledge"),
    ],
)
def test_v2_unavailable_snapshot_keeps_skill_only_and_logs_safe_reason(
    tmp_path, monkeypatch, kind, reason
):
    source = tmp_path / "private-source.md"
    shared = tmp_path / "shared"
    shared.mkdir()
    if kind == "shared":
        source = shared / source.name
    if kind == "extension":
        source = source.with_suffix(".txt")
    if kind == "directory":
        source.mkdir()
    elif kind not in {"unset", "missing"}:
        raw = {
            "invalid_utf8": b"\xffprivate-source-body",
            "empty": b"",
            "whitespace": b" \n\t",
            "characters": ("Я" * 4001).encode(),
        }.get(kind, SYNTHETIC_MARKDOWN.encode())
        source.write_bytes(raw)
    if kind == "symlink_shared":
        target = shared / "target.md"
        source.rename(target)
        source.symlink_to(target)
    if kind == "unreadable":
        original_open = Path.open

        def guarded_open(path, *args, **kwargs):
            if path == source:
                raise PermissionError(f"private error: {source} {SYNTHETIC_MARKDOWN}")
            return original_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", guarded_open)
    settings = Settings(
        openrouter_api_key="synthetic-key",
        knowledge_base_path=shared,
        knowledge_file_max_bytes=30 if kind == "bytes" else 100_000,
        v2_knowledge_file=None if kind == "unset" else source,
    )
    logs = []
    sink = logger.add(lambda message: logs.append(message.record["message"]))
    try:
        document = load_knowledge(settings)
    finally:
        logger.remove(sink)
    assert document is None
    assert logs == ([] if reason is None else [f"Источник V2 delivery-by недоступен: {reason}"])
    assert str(source) not in str(logs) and SYNTHETIC_MARKDOWN not in str(logs)

    def handler(request):
        payload = json.loads(request.content)
        assert "read_knowledge" not in request.content.decode()
        assert "delivery-by" not in request.content.decode()
        assert [tool["function"]["name"] for tool in payload["tools"]] == ["load_skill"]
        return response()

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            _, trace = await V2Dialogue(settings, knowledge=document).reply("Привет", client)
        assert trace["status"] == "success"

    asyncio.run(run())


@pytest.mark.parametrize("order", [[], ["read"], ["read", "skill"], ["skill", "read"]])
def test_v2_document_card_then_tool_results_usage_and_history(tmp_path, order):
    source = tmp_path / "private-delivery.md"
    source.write_text(SYNTHETIC_MARKDOWN, encoding="utf-8")
    settings = Settings(openrouter_api_key="synthetic-key", v2_knowledge_file=source)
    document = load_knowledge(settings)
    source.unlink()  # All subsequent reads must come from the startup snapshot.
    requests = []
    calls = [read_call() if name == "read" else tool_call("skill_1") for name in order]
    expected_tools = [
        {"name": "read_knowledge", "document_id": DOCUMENT_ID, "status": "read"}
        if name == "read"
        else {"name": "load_skill", "skill_id": "online-communication", "status": "loaded"}
        for name in order
    ]

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        reading_schema = payload["tools"][1]["function"]["parameters"]
        assert reading_schema == {
            "type": "object",
            "properties": {"document_id": {"type": "string", "enum": [DOCUMENT_ID]}},
            "required": ["document_id"],
            "additionalProperties": False,
        }
        assert json.dumps(document.card(), ensure_ascii=False) in payload["messages"][0]["content"]
        if len(requests) == 1:
            assert payload["tool_choice"] == "auto"
            assert SYNTHETIC_MARKDOWN not in request.content.decode()
            assert "SYNTHETIC-DELIVERY-7391" not in request.content.decode()
            assert load_skill() not in request.content.decode()
            return response(calls=calls) if calls else response(text="Ответ")
        assert payload["tool_choice"] == "none"
        assert payload["messages"][2]["tool_calls"] == calls
        results = payload["messages"][3:]
        assert len(results) == len(calls)
        for result, call in zip(results, calls, strict=True):
            assert result["role"] == "tool" and result["tool_call_id"] == call["id"]
            if call["function"]["name"] == "read_knowledge":
                assert json.loads(result["content"]) == {
                    "document_id": DOCUMENT_ID,
                    "region": "BY",
                    "body": SYNTHETIC_MARKDOWN,
                }
            else:
                assert result["content"] == load_skill()
        return response(text="Синтетический ответ", number=2)

    async def run():
        dialogue = V2Dialogue(settings, knowledge=document)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            reply, trace = await dialogue.reply("Доставка в Минск?", client)
        assert len(requests) == (2 if order else 1)
        assert reply == ("Синтетический ответ" if order else "Ответ")
        assert dialogue.state()["history"][-1]["text"] == reply
        assert trace["tools"] == expected_tools
        assert len(trace["llm_calls"]) == (2 if order else 1)
        assert trace["usage_summary"]["total_cost_usd"] == (0.003 if order else 0.001)
        for forbidden in (SYNTHETIC_MARKDOWN, "SYNTHETIC-DELIVERY-7391", str(source), "arguments"):
            assert forbidden not in json.dumps(trace, ensure_ascii=False)

    asyncio.run(run())


@pytest.mark.parametrize(
    "arguments",
    [
        '{"document_id":"unknown-private-id"}',
        '{"document_id":"../../private.md"}',
        '{"document_id":"https://private.example/document"}',
        '{"document_id":"delivery-by","extra":"private-value"}',
        '{"document_id":"delivery-by","document_id":"delivery-by"}',
        '{"document_id":"delivery-by","path":"private-path"}',
        '{"document_id":4}',
        '{"document_id":null}',
        '{"document_id":"DELIVERY-BY"}',
        "{}",
        "[]",
        "{",
    ],
)
def test_v2_invalid_read_rejects_entire_batch_and_preserves_history(arguments, monkeypatch):
    def forbidden(*args):
        pytest.fail("Rejected batch must not execute either tool")

    monkeypatch.setattr("ai_consultant_bot.ai_core.load_skill", forbidden)
    monkeypatch.setattr(V2KnowledgeDocument, "tool_result", forbidden)
    requests = []

    def handler(request):
        requests.append(request)
        return response(calls=[tool_call("skill"), read_call(arguments=arguments)])

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings, knowledge=V2KnowledgeDocument(SYNTHETIC_MARKDOWN))
        state = dialogue.state()
        state["history"] = [
            {"direction": "incoming", "text": "Доставка дивана в Минск?"},
            {"direction": "outgoing", "text": "Уточню условия."},
        ]
        dialogue.restore(state)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error, match="v2_invalid_arguments") as caught:
                await dialogue.reply("А занос?", client)
        assert dialogue.state() == state and len(requests) == 1
        trace = caught.value.usage_trace
        assert trace["tools"] == [] and trace["usage_summary"]["total_cost_usd"] == 0.001
        assert "arguments" not in trace
        for forbidden_text in ("private", '"arguments"', "SYNTHETIC-DELIVERY-7391"):
            assert forbidden_text not in json.dumps(trace) + str(caught.value)

    asyncio.run(run())


@pytest.mark.parametrize("count", [4, 5])
def test_v2_read_batch_obeys_tool_limit(count, monkeypatch):
    settings = Settings(openrouter_api_key="synthetic")
    requests, executions = [], []
    original_result = V2KnowledgeDocument.tool_result

    def recorded_result(document):
        executions.append(True)
        return original_result(document)

    monkeypatch.setattr(V2KnowledgeDocument, "tool_result", recorded_result)

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return response(calls=[read_call(f"read_{i}") for i in range(count)])
        assert [item["tool_call_id"] for item in payload["messages"][3:]] == [
            f"read_{i}" for i in range(count)
        ]
        return response(number=2)

    async def run():
        dialogue = V2Dialogue(settings, knowledge=V2KnowledgeDocument(SYNTHETIC_MARKDOWN))
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            if count == 5:
                with pytest.raises(V2Error, match="v2_tool_limit"):
                    await dialogue.reply("Вопрос", client)
                assert dialogue.state() == before and not executions
                assert len(requests) == 1
            else:
                _, trace = await dialogue.reply("Вопрос", client)
                assert len(executions) == 4 and len(requests) == 2
                assert len(trace["tools"]) == 4

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["disabled", "unknown", "second_round_http", "second_round_tool"])
def test_v2_read_controlled_failures_keep_history_and_accounting(mode):
    settings = Settings(openrouter_api_key="synthetic")
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return response(
                calls=[tool_call(name="private-unknown-tool") if mode == "unknown" else read_call()]
            )
        if mode == "second_round_http":
            return httpx.Response(502, text="private-error")
        return response(calls=[read_call("read_again")], number=2)

    async def run():
        dialogue = V2Dialogue(
            settings,
            knowledge=None if mode == "disabled" else V2KnowledgeDocument(SYNTHETIC_MARKDOWN),
        )
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error) as caught:
                await dialogue.reply("Вопрос", client)
        assert dialogue.state() == before
        trace = caught.value.usage_trace
        if mode in {"disabled", "unknown"}:
            assert caught.value.code == "v2_unsupported_tool"
            assert len(requests) == 1 and trace["tools"] == []
        else:
            assert len(requests) == 2 and trace["tools"] == [
                {"name": "read_knowledge", "document_id": DOCUMENT_ID, "status": "read"}
            ]
        if mode == "second_round_http":
            assert trace["usage_summary"]["known_cost_usd"] == 0.001
            assert trace["usage_summary"]["total_cost_usd"] is None
        else:
            assert trace["usage_summary"]["total_cost_usd"] == (
                0.003 if mode == "second_round_tool" else 0.001
            )
        for forbidden_text in ("private", "SYNTHETIC-DELIVERY-7391", '"arguments"'):
            assert forbidden_text not in json.dumps(trace) + str(caught.value)

    asyncio.run(run())


def test_v2_follow_up_retains_city_and_subject_but_reads_source_again():
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) % 2:
            assert "SYNTHETIC-DELIVERY-7391" not in request.content.decode()
            if len(requests) == 3:
                assert payload["messages"][1:] == [
                    {"role": "user", "content": "Доставка дивана в Минск?"},
                    {"role": "assistant", "content": "Синтетические условия."},
                    {"role": "user", "content": "А сколько занос?"},
                ]
            return response(calls=[read_call(f"read_{len(requests)}")])
        return response(text="Синтетические условия.", number=2)

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        document = V2KnowledgeDocument(SYNTHETIC_MARKDOWN)
        dialogue = V2Dialogue(settings, knowledge=document)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply("Доставка дивана в Минск?", client)
            restored = V2Dialogue(settings, knowledge=document)
            restored.restore(dialogue.state())
            _, trace = await restored.reply("А сколько занос?", client)
        assert len(requests) == 4
        assert trace["tools"] == [
            {"name": "read_knowledge", "document_id": DOCUMENT_ID, "status": "read"}
        ]
        assert len(trace["llm_calls"]) == 2
        assert trace["usage_summary"]["total_cost_usd"] == 0.003
        assert "SYNTHETIC-DELIVERY-7391" not in json.dumps(restored.state())

    asyncio.run(run())
