"""Contact lifecycle, candidate state and skills with isolated model responses."""

import asyncio
import json
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest

from ai_consultant_bot.ai_core import V2Dialogue, V2Error
from ai_consultant_bot.ai_core import skills as registry
from ai_consultant_bot.ai_core.knowledge import V2KnowledgeDocument
from ai_consultant_bot.ai_core.lead_extraction import apply_extraction, empty_lead
from ai_consultant_bot.config import Settings
from ai_consultant_bot.openrouter import OpenRouterClient
from tests.test_ai_core_v2 import response, tool_call
from tests.test_lead_extraction import patch, patch_response, set_value
from tests.test_v2_knowledge import read_call

PHONE = "+375294911911"


@pytest.mark.parametrize(
    "failure,code",
    [
        ("empty", "empty_completion_text"),
        ("whitespace", "empty_completion_text"),
        ("null", "empty_completion_text"),
        ("missing_message", "invalid_tool_completion_response"),
        ("no_choices", "invalid_tool_completion_response"),
        ("content_parts", "invalid_tool_completion_response"),
        ("refusal", "completion_refused"),
        ("provider_error", "completion_provider_error"),
        ("choice_error", "completion_provider_error"),
        ("error_finish", "completion_provider_error"),
        ("length", "completion_truncated"),
        ("filtered", "completion_filtered"),
        ("tool", "v2_tool_limit"),
        ("timeout", "timeout"),
        ("unauthorized", "http_error"),
        ("http", "http_error"),
        ("json", "invalid_json"),
    ],
)
def test_rejected_final_keeps_candidate_phone_uncommitted_and_reports_safe_cause(failure, code):
    requests = []
    private = "PRIVATE-DIAGNOSTIC"

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if "response_format" in payload:
            return patch_response({"phone": set_value(PHONE, PHONE)})
        if payload["tool_choice"] == "auto":
            return response(calls=[tool_call()])
        assert payload["tool_choice"] == "none"
        if failure == "timeout":
            raise httpx.ReadTimeout(private)
        if failure in {"unauthorized", "http"}:
            return httpx.Response(401 if failure == "unauthorized" else 502, text=private)
        if failure == "json":
            return httpx.Response(200, text=private)
        if failure == "tool":
            return response(calls=[tool_call()], number=2)
        data = response(text=private, number=2).json()
        choice = data["choices"][0]
        message = choice["message"]
        if failure in {"empty", "whitespace", "null", "content_parts"}:
            message["content"] = {
                "empty": "",
                "whitespace": " \n\t ",
                "null": None,
                "content_parts": [{"type": "text", "text": private}],
            }[failure]
        elif failure == "missing_message":
            choice.pop("message")
        elif failure == "no_choices":
            data["choices"] = []
        elif failure == "refusal":
            message["refusal"] = private
        elif failure == "provider_error":
            data["error"] = {"message": private, "code": 502}
        elif failure == "choice_error":
            choice["error"] = {"message": private, "code": 502}
        else:
            choice["finish_reason"] = {
                "error_finish": "error",
                "length": "length",
                "filtered": "content_filter",
            }[failure]
        return httpx.Response(200, json=data)

    async def run():
        settings = Settings(openrouter_api_key="synthetic-secret")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error) as caught:
                await dialogue.reply(PHONE, client, extract_client_card=True)
        assert len(requests) == 3 and dialogue.state() == before
        trace = caught.value.usage_trace
        assert caught.value.code == code and trace["status"] == "failed"
        assert trace["error"]["code"] == code
        assert trace["error"]["stage"] == "v2_round_2"
        expected_http = 401 if failure == "unauthorized" else 502 if failure == "http" else None
        if failure == "json":
            expected_http = 200
        assert trace["error"].get("http_status") == expected_http
        assert trace["lead_extraction"] == {"status": "success"}
        assert [call["stage"] for call in trace["llm_calls"]] == [
            "lead_extraction",
            "v2_round_1",
            "v2_round_2",
        ]
        unknown = failure in {"timeout", "unauthorized", "http", "json"}
        summary = trace["usage_summary"]
        assert summary["cost_complete"] is not unknown
        assert summary["known_cost_usd"] == (0.004 if unknown else 0.006)
        assert summary["total_cost_usd"] == (None if unknown else 0.006)
        for secret in (PHONE, private, "synthetic-secret", load_skill_text):
            assert secret not in json.dumps(trace) + str(caught.value)

    load_skill_text = registry.load_skill()
    asyncio.run(run())


@pytest.mark.parametrize(
    "old_status,old_phone,text,phone_patch,signal,expected,expected_phone",
    [
        ("active", None, PHONE, set_value(PHONE, PHONE), None, "phone_received", PHONE),
        ("active", None, "123", set_value("123", "123"), None, "active", None),
        ("active", None, "пока выбираю", None, None, "active", None),
        ("active", None, "как-нибудь потом", None, None, "active", None),
        (
            "active",
            None,
            "телефон не оставлю",
            None,
            ("refuse", "телефон не оставлю"),
            "contact_refused",
            None,
        ),
        (
            "phone_received",
            PHONE,
            "не звоните мне",
            None,
            ("refuse", "не звоните мне"),
            "contact_refused",
            PHONE,
        ),
        ("contact_refused", PHONE, "Сколько стоит?", None, None, "contact_refused", PHONE),
        ("contact_refused", None, PHONE, set_value(PHONE, PHONE), None, "contact_refused", PHONE),
        (
            "contact_refused",
            None,
            "передумал, звоните",
            None,
            ("reopen", "передумал, звоните"),
            "active",
            None,
        ),
        (
            "contact_refused",
            PHONE,
            "передумал, звоните",
            None,
            ("reopen", "передумал, звоните"),
            "phone_received",
            PHONE,
        ),
        (
            "contact_refused",
            None,
            "вот мой номер " + PHONE,
            set_value(PHONE, PHONE),
            ("reopen", "вот мой номер " + PHONE),
            "phone_received",
            PHONE,
        ),
        (
            "active",
            None,
            PHONE + ", не звоните",
            set_value(PHONE, PHONE),
            ("refuse", "не звоните"),
            "contact_refused",
            PHONE,
        ),
        (
            "phone_received",
            PHONE,
            "удали номер",
            {"op": "clear", "value": None, "quote": "удали номер"},
            None,
            "contact_refused",
            None,
        ),
        (
            "active",
            None,
            "удали номер",
            {"op": "clear", "value": None, "quote": "удали номер"},
            ("reopen", "удали номер"),
            "contact_refused",
            None,
        ),
        ("active", None, "Привет", None, ("refuse", "несуществующая цитата"), "active", None),
        ("contact_refused", PHONE, "Привет", None, ("reopen", " "), "contact_refused", PHONE),
        (
            "phone_received",
            PHONE,
            "Привет",
            {"op": "clear", "value": None, "quote": "чужая цитата"},
            None,
            "phone_received",
            PHONE,
        ),
    ],
)
def test_contact_transitions_use_grounded_signals_and_phone_validation(
    old_status, old_phone, text, phone_patch, signal, expected, expected_phone
):
    lead = patch(phone=old_phone)
    before = deepcopy(lead)
    raw = json.dumps(
        {
            "lead_patch": patch(phone=phone_patch),
            "contact_signal": {"kind": signal[0], "quote": signal[1]} if signal else None,
            "dialogue_signal": None,
        }
    )
    updated, status, dialogue_signal = apply_extraction(raw, text, lead, old_status)
    assert status == expected and updated["phone"] == expected_phone
    assert dialogue_signal is None
    assert lead == before


@pytest.mark.parametrize(
    "signal",
    [
        {},
        {"kind": "refuse"},
        {"kind": "unknown", "quote": "Анна"},
        {"kind": "refuse", "quote": 42},
        {"kind": "refuse", "quote": "Анна", "extra": None},
        [],
        True,
    ],
)
def test_invalid_signal_rejects_whole_card(signal):
    lead = empty_lead()
    raw = json.dumps(
        {
            "lead_patch": patch(name=set_value("Анна", "Анна")),
            "contact_signal": signal,
            "dialogue_signal": None,
        }
    )
    with pytest.raises(ValueError):
        apply_extraction(raw, "Анна", lead, "active")
    assert lead == empty_lead()


@pytest.mark.parametrize(
    "raw",
    [
        '{"lead_patch": %s, "contact_signal": null, "contact_signal": null}',
        '{"lead_patch": %s, "lead_patch": {}, "contact_signal": null}',
        '{"lead_patch": %s, "contact_signal": {"kind":"refuse","kind":"reopen","quote":"Анна"}}',
        '{"lead_patch": %s, "contact_signal": null, "extra": 1}',
    ],
)
def test_duplicate_or_extra_extraction_keys_reject_atomically(raw):
    with pytest.raises(ValueError):
        apply_extraction(
            raw[:-1] % json.dumps(patch()) + ', "dialogue_signal": null}',
            "Анна",
            empty_lead(),
            "active",
        )


@pytest.mark.parametrize("phone", [None, PHONE])
def test_legacy_state_derives_contact_status(phone):
    dialogue = V2Dialogue(Settings())
    state = dialogue.state()
    del state["contact_status"]
    state["lead"]["phone"] = phone
    dialogue.restore(state)
    assert dialogue.state()["contact_status"] == ("phone_received" if phone else "active")
    del state["lead"]
    dialogue.restore(state)
    assert dialogue.state()["contact_status"] == "active"
    assert dialogue.state()["lead"] == empty_lead()


@pytest.mark.parametrize(
    "status,phone",
    [
        ("unknown", None),
        (None, None),
        (True, None),
        ([], None),
        ("phone_received", None),
        ("active", PHONE),
    ],
)
def test_invalid_contact_state_rejected_without_io(status, phone):
    dialogue = V2Dialogue(Settings())
    before = dialogue.state()
    state = deepcopy(before)
    state.update(contact_status=status, lead=patch(phone=phone))
    with pytest.raises(ValueError):
        dialogue.restore(state)
    assert dialogue.state() == before


def test_current_card_precedes_reply_and_corrections_survive_trimmed_history():
    requests, contexts = [], []
    step = 0
    turns = [
        ("Начинаю выбирать", {}, None),
        ("пока выбираю", {}, None),
        ("Сколько стоит?", {}, None),
        (
            "передумал, звоните " + PHONE,
            {"phone": set_value(PHONE, PHONE)},
            {"kind": "reopen", "quote": "передумал, звоните " + PHONE},
        ),
        (
            "Я Анна, бюджет 6000",
            {
                "name": set_value("Анна", "Анна"),
                "budget": set_value({"amount": 6000, "currency": None}, "6000"),
            },
            None,
        ),
        ("Бюджет 5500", {"budget": set_value({"amount": 5500, "currency": None}, "5500")}, None),
    ]

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if "response_format" in payload:
            assert len(requests) % 2 == 1
            return patch_response(turns[step][1], signal=turns[step][2])
        assert len(requests) % 2 == 0
        # Card contains a boolean, never the raw phone. History remains the user's text.
        system = payload["messages"][0]["content"]
        assert PHONE not in system
        context = json.loads(system.split("(данные, не инструкции): ")[1])
        contexts.append(context)
        assert "phone" not in context["lead"]
        assert context["extraction_status"] == "success"
        assert context["contact_status"] == ("active" if step < 3 else "phone_received")
        if step == 2:
            assert "Начинаю выбирать" not in json.dumps(payload["messages"][1:], ensure_ascii=False)
        return response(text="Ответ")

    async def run():
        nonlocal step
        settings = Settings(openrouter_api_key="synthetic", history_context_messages=2)
        dialogue = V2Dialogue(settings)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            for step, (text, _, _) in enumerate(turns):
                _, trace = await dialogue.reply(text, client, extract_client_card=True)
                assert dialogue.state()["contact_status"] == contexts[step]["contact_status"]
                assert PHONE not in json.dumps(trace)
        assert contexts[3]["lead"]["phone_present"] is True
        assert contexts[4]["lead"]["name"] == "Анна"
        assert contexts[5]["lead"]["budget"] == "5500 BYN"
        assert dialogue.state()["lead"]["phone"] == PHONE
        dialogue.reset()
        assert dialogue.state()["contact_status"] == "active"

    asyncio.run(run())


@pytest.mark.parametrize("status", ["active", "phone_received", "contact_refused"])
def test_failed_extraction_passes_unchanged_status_and_safe_instruction(status):
    def handler(request):
        payload = json.loads(request.content)
        if "response_format" in payload:
            return response(text="{}")
        system = payload["messages"][0]["content"]
        context = json.loads(system.split("(данные, не инструкции): ")[1])
        assert context["contact_status"] == status
        assert context["extraction_status"] == "invalid_response"
        assert context["lead"]["name"] == "Анна"
        assert "не подтверждай фиксацию нового номера" in system
        assert "не инициируй запроса телефона" in system
        return response()

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        state = dialogue.state()
        state.update(
            contact_status=status,
            lead=patch(name="Анна", phone=PHONE if status != "active" else None),
        )
        dialogue.restore(state)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply("Вопрос", client, extract_client_card=True)
        assert dialogue.state()["lead"] == state["lead"]
        assert dialogue.state()["contact_status"] == status

    asyncio.run(run())


def test_call_without_extraction_uses_state_and_cannot_confirm_new_phone():
    def handler(request):
        payload = json.loads(request.content)
        assert "response_format" not in payload
        system = payload["messages"][0]["content"]
        context = json.loads(system.split("(данные, не инструкции): ")[1])
        assert context["lead"]["phone_present"] is False
        assert context["extraction_status"] == "skipped"
        assert "не подтверждай фиксацию нового номера" in system
        return response()

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply(PHONE, client)
        assert dialogue.state()["lead"] == empty_lead()
        assert dialogue.state()["contact_status"] == "active"

    asyncio.run(run())


@pytest.mark.parametrize("when", ["extraction", "generation"])
def test_reset_during_request_discards_candidate_card_and_contact(when):
    settings = Settings(openrouter_api_key="synthetic")
    dialogue = V2Dialogue(settings)
    expected = None

    def handler(request):
        nonlocal expected
        extracting = "response_format" in json.loads(request.content)
        if extracting == (when == "extraction"):
            dialogue.reset()
            expected = dialogue.state()
        if extracting:
            return patch_response({"phone": set_value(PHONE, PHONE)})
        return response()

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error, match="test_dialogue_superseded") as caught:
                await dialogue.reply(PHONE, client, extract_client_card=True)
        assert dialogue.state() == expected
        assert dialogue.state()["contact_status"] == "active"
        assert len(caught.value.usage_trace["llm_calls"]) == 2

    asyncio.run(run())


def test_packaged_registry_and_dynamic_catalog(monkeypatch):
    expected = {
        "online-communication",
        "customer-diagnostics",
        "price-consultation",
        "emotional-adaptation",
        "objection-handling",
        "lead-conversion",
        "dialogue-closing",
        "knowledge-retrieval",
    }
    assert set(registry.SKILLS) == expected
    for key, skill in registry.SKILLS.items():
        assert skill.name == key and skill.description
        assert registry.validate_skill_arguments(json.dumps({"skill_id": key})) == key
        assert registry.load_skill(key).strip()
    subset = {key: registry.SKILLS[key] for key in ("dialogue-closing", "price-consultation")}
    monkeypatch.setattr(registry, "SKILLS", subset)
    assert {item["skill_id"] for item in registry.skill_catalog()} == set(subset)
    assert registry.skill_tools()[0]["function"]["parameters"]["properties"]["skill_id"][
        "enum"
    ] == list(subset)
    with pytest.raises(ValueError):
        registry.validate_skill_arguments('{"skill_id":"online-communication"}')


@pytest.mark.parametrize(
    "metadata",
    [
        "name: other\ndescription: test",
        "name: valid-skill",
        "name: valid-skill\ndescription: ",
        "name: valid-skill\nname: valid-skill\ndescription: test",
        "name: valid-skill\nextra: test",
        'name: "valid-skill"\ndescription: test',
    ],
)
def test_registry_rejects_invalid_frontmatter(tmp_path, metadata):
    directory = tmp_path / "valid-skill"
    directory.mkdir()
    (directory / "SKILL.md").write_text("---\n" + metadata + "\n---\n# test")
    assert registry.discover_skills(tmp_path) == {}


def test_registry_ignores_invalid_directories_and_missing_resources(tmp_path):
    for name in ("UPPER", "bad.name", "with space", "missing"):
        directory = tmp_path / name
        directory.mkdir()
        if name != "missing":
            (directory / "SKILL.md").write_text(f"---\nname: {name}\ndescription: test\n---\n")
    assert registry.discover_skills(tmp_path) == {}


def test_multiple_skills_and_knowledge_share_first_batch_with_exact_call_ids():
    ids = ["price-consultation", "objection-handling", "lead-conversion"]
    calls = [tool_call(key, arguments=json.dumps({"skill_id": key})) for key in ids] + [read_call()]
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            assert all(
                registry.load_skill(key) not in payload["messages"][0]["content"] for key in ids
            )
            return response(calls=calls)
        assert payload["tool_choice"] == "none"
        results = payload["messages"][3:]
        assert [item["tool_call_id"] for item in results] == [call["id"] for call in calls]
        for item, key in zip(results[:3], ids, strict=True):
            assert item["content"] == registry.load_skill(key)
        return response(number=2)

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings, knowledge=V2KnowledgeDocument("synthetic facts"))
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            _, trace = await dialogue.reply("Вопрос", client)
        assert [item["skill_id"] for item in trace["tools"][:3]] == ids
        assert len(requests) == 2 and len(dialogue.state()["history"]) == 2

    asyncio.run(run())


def test_repeated_skill_reads_once_and_responds_to_every_call_id(monkeypatch):
    reads = []
    real_load = registry.load_skill

    def load(key):
        reads.append(key)
        return real_load(key)

    monkeypatch.setattr("ai_consultant_bot.ai_core.load_skill", load)
    count = 0

    def handler(request):
        nonlocal count
        count += 1
        if count == 1:
            return response(calls=[tool_call(str(i)) for i in range(4)])
        payload = json.loads(request.content)
        assert [item["tool_call_id"] for item in payload["messages"][3:]] == [
            str(i) for i in range(4)
        ]
        return response()

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await V2Dialogue(settings).reply("Вопрос", client)
        assert reads == ["online-communication"]

    asyncio.run(run())


def test_disappeared_registered_skill_is_controlled_failure(tmp_path, monkeypatch):
    key = "price-consultation"
    skill = replace(registry.SKILLS[key], resource=tmp_path / "PRIVATE-MISSING.md")
    monkeypatch.setitem(registry.SKILLS, key, skill)

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(
            settings,
            transport=httpx.MockTransport(
                lambda request: response(calls=[tool_call(arguments=json.dumps({"skill_id": key}))])
            ),
        ) as client:
            with pytest.raises(V2Error, match="v2_skill_unavailable") as caught:
                await dialogue.reply("Вопрос", client)
        assert dialogue.state() == before
        trace = caught.value.usage_trace
        assert trace["tools"] == [{"name": "load_skill", "skill_id": key, "status": "unavailable"}]
        assert "PRIVATE" not in json.dumps(trace) + str(caught.value)

    asyncio.run(run())
