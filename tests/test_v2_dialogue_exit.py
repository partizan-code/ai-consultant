"""Terminal sandbox lifecycle with synthetic extraction, no live model or connector."""

import asyncio
import json
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest

from ai_consultant_bot.ai_core import V2Dialogue, V2Error
from ai_consultant_bot.ai_core.dialogue_exit import DIALOGUE_DEFAULTS, EXIT_REASON_LABELS
from ai_consultant_bot.ai_core.lead_extraction import (
    CITY_PLACEHOLDERS,
    SOFA_TYPES,
    apply_extraction,
    validate_lead,
)
from ai_consultant_bot.config import Settings
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import open_database
from ai_consultant_bot.web import create_app
from tests.test_ai_core_v2 import response, tool_call
from tests.test_lead_extraction import patch, patch_response, set_value
from tests.test_sandbox_v2 import HEADERS, PATH, sandbox_settings

PHONE = "+375294911911"
TEXT = f"Хочу диван, я из Минска, мой телефон {PHONE}"


def qualified_patch(furniture="диван", city="Минск"):
    return {
        "phone": set_value(PHONE, PHONE),
        "city": set_value(city, "Минска"),
        "furniture_type": set_value(furniture, "диван"),
    }


def signal(kind, quote=TEXT):
    return {"kind": kind, "quote": quote}


@pytest.mark.parametrize("furniture", [*SOFA_TYPES, "другое", None])
def test_three_criteria_and_single_final_response(furniture):
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if "response_format" in payload:
            changes = qualified_patch(furniture)
            if furniture is None:
                changes.pop("furniture_type")
            return patch_response(changes)
        context = json.loads(
            payload["messages"][0]["content"].split("(данные, не инструкции): ")[1]
        )
        assert PHONE not in payload["messages"][0]["content"]
        assert context["lead"]["phone_present"]
        assert context["dialogue_status"] == ("closed" if furniture in SOFA_TYPES else "active")
        return response(text="Спасибо, записал номер и пожелания.")

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            reply, trace = await dialogue.reply(TEXT, client, extract_client_card=True)
        state = dialogue.state()
        assert bool(state["exit_reason"]) is (furniture in SOFA_TYPES)
        assert state["exit_reason"] == (
            "qualification_complete" if furniture in SOFA_TYPES else None
        )
        assert all(
            state["lead"][key] is None for key in ("name", "budget", "dimensions", "purchase_time")
        )
        assert len(state["history"]) == 2 and state["history"][-1]["text"] == reply
        assert trace["outcome"] == "answered" and len(requests) == 2
        restored = V2Dialogue(settings)
        restored.restore(state)
        assert restored.state() == state

    asyncio.run(run())


@pytest.mark.parametrize("city", [None, " НЕ ЗНАЮ ", "—"])
def test_phone_without_city_stays_active_then_city_closes(city):
    step = 0

    def handler(request):
        payload = json.loads(request.content)
        if "response_format" not in payload:
            return response()
        if step:
            return patch_response({"city": set_value("Минск", "Минск")})
        changes = qualified_patch(city=city)
        if city is None:
            changes.pop("city")
        return patch_response(changes)

    async def run():
        nonlocal step
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply(TEXT, client, extract_client_card=True)
            assert dialogue.state()["dialogue_status"] == "active"
            assert dialogue.state()["contact_status"] == "phone_received"
            assert dialogue.state()["lead"]["city"] is None
            step = 1
            await dialogue.reply("Минск", client, extract_client_card=True)
        assert dialogue.state()["exit_reason"] == "qualification_complete"

    asyncio.run(run())


def test_invalid_phone_and_missing_city_in_delivery_question_do_not_qualify():
    step = 0

    def handler(request):
        if "response_format" not in json.loads(request.content):
            return response()
        return patch_response(
            {
                "furniture_type": set_value("диван", "диван"),
                "phone": set_value("123", "123") if not step else set_value(PHONE, PHONE),
                "city": set_value("Минск", "Минск") if not step else None,
            }
        )

    async def run():
        nonlocal step
        settings = Settings(openrouter_api_key="synthetic")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            for step, text in enumerate(
                (
                    "Хочу диван, Минск, телефон 123",
                    f"Доставка в Минск сколько стоит? Хочу диван, {PHONE}",
                )
            ):
                dialogue = V2Dialogue(settings)
                await dialogue.reply(text, client, extract_client_card=True)
                assert dialogue.state()["dialogue_status"] == "active"
                assert dialogue.state()["lead"]["phone"] == (None if step == 0 else PHONE)
                assert dialogue.state()["lead"]["city"] == ("Минск" if step == 0 else None)

    asyncio.run(run())


@pytest.mark.parametrize("city", sorted(CITY_PLACEHOLDERS))
def test_city_placeholders_are_invalid_in_state_and_skipped_in_extraction(city):
    with pytest.raises(ValueError):
        validate_lead(patch(city=city.upper()))
    raw = patch_response({"city": set_value(f" {city.upper()} ", city)}).json()
    lead, status, kind = apply_extraction(
        raw["choices"][0]["message"]["content"], city, patch(), "active"
    )
    assert lead == patch() and status == "active" and kind is None


@pytest.mark.parametrize("reason", list(EXIT_REASON_LABELS))
@pytest.mark.parametrize("complete", [False, True])
def test_exit_priority_and_terminal_guard_for_every_reason(reason, complete, monkeypatch):
    requests = []
    settings = Settings(openrouter_api_key="synthetic")
    dialogue = V2Dialogue(settings)
    initial = dialogue.state()
    if reason == "non_target":
        initial["non_target_streak"] = 1
    dialogue.restore(initial)

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if "response_format" in payload:
            return patch_response(
                qualified_patch() if complete or reason == "qualification_complete" else {},
                signal=signal("refuse") if reason == "contact_refused" else None,
                dialogue_signal=signal(reason)
                if reason not in ("contact_refused", "qualification_complete")
                else None,
            )
        assert reason != "do_not_contact"
        return response(text="Последняя реплика")

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            reply, trace = await dialogue.reply(TEXT, client, extract_client_card=True)
            state = dialogue.state()
            assert state["dialogue_status"] == "closed" and state["exit_reason"] == reason
            assert state["non_target_streak"] == (2 if reason == "non_target" else 0)
            assert len(requests) == (1 if reason == "do_not_contact" else 2)
            assert (reply is None) is (reason == "do_not_contact")
            assert len(state["history"]) == (0 if reply is None else 2)
            if reason == "do_not_contact":
                assert state["contact_status"] == "contact_refused"
                assert state["lead"]["phone"] == (PHONE if complete else None)
                assert trace["outcome"] == "closed_without_reply"
            # Restore and change to an incompatible model: guard must precede setup.
            dialogue.restore(state)
            dialogue.settings = replace(settings, default_model="incompatible/model")
            forbidden = Mock(side_effect=AssertionError("Closed dialogue performed I/O"))
            for name in ("extract_lead", "skill_catalog", "skill_tools", "load_skill"):
                monkeypatch.setattr(f"ai_consultant_bot.ai_core.{name}", forbidden)
            monkeypatch.setattr(client, "complete_tool_round", forbidden)
            for extracting in (False, True):
                result, ignored = await dialogue.reply(
                    "передумал, позовите человека", client, extract_client_card=extracting
                )
                assert result is None and dialogue.state() == state
                assert ignored["outcome"] == "ignored_closed" and ignored["status"] == "skipped"
                assert ignored["lead_extraction"] == {"status": "skipped"}
                assert ignored["llm_calls"] == ignored["tools"] == []
                assert ignored["usage_summary"]["total_cost_usd"] == 0
                assert ignored["usage_summary"]["total_input_tokens"] == 0
                assert ignored["usage_summary"]["total_output_tokens"] == 0
                assert ignored["usage_summary"]["cost_complete"] is True
            forbidden.assert_not_called()
        dialogue.reset()
        after = dialogue.state()
        assert all(after[key] == value for key, value in DIALOGUE_DEFAULTS.items())
        assert after["session_generation"] == state["session_generation"] + 1
        assert after["session_id"] != state["session_id"]

    asyncio.run(run())


@pytest.mark.parametrize("second", ["non_target", None, "invalid_quote", "invalid_extraction"])
def test_non_target_streak_counts_turns_resets_and_suppresses_qualification(second):
    step = 0

    def handler(request):
        payload = json.loads(request.content)
        if "response_format" not in payload:
            return response()
        if step and second == "invalid_extraction":
            return response(text="{}", number=3)
        kind = "non_target" if not step or second in ("non_target", "invalid_quote") else None
        quote = "чужая цитата" if step and second == "invalid_quote" else TEXT
        return patch_response(dialogue_signal=signal(kind, quote) if kind else None)

    async def run():
        nonlocal step
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        state = dialogue.state()
        state.update(
            lead=patch(phone=PHONE, city="Минск", furniture_type="диван"),
            contact_status="phone_received",
        )
        dialogue.restore(state)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply(TEXT, client, extract_client_card=True)
            assert dialogue.state()["non_target_streak"] == 1
            assert dialogue.state()["dialogue_status"] == "active"
            step = 1
            await dialogue.reply(TEXT, client, extract_client_card=True)
        current = dialogue.state()
        assert current["non_target_streak"] == (2 if second == "non_target" else 0)
        assert current["exit_reason"] == (
            "non_target"
            if second == "non_target"
            else None
            if second == "invalid_extraction"
            else "qualification_complete"
        )

    asyncio.run(run())


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        True,
        {"kind": "unknown", "quote": TEXT},
        {"kind": "human_requested", "quote": 1},
        {"kind": "human_requested", "quote": TEXT, "extra": None},
    ],
)
def test_invalid_dialogue_signal_rejects_card_atomically(bad):
    raw = patch_response(qualified_patch(), dialogue_signal=bad).json()["choices"][0]["message"][
        "content"
    ]
    lead = patch()
    with pytest.raises(ValueError):
        apply_extraction(raw, TEXT, lead, "active")
    assert lead == patch()


@pytest.mark.parametrize("quote", ["", " ", "из предыдущей реплики"])
def test_ungrounded_signal_does_not_discard_valid_patch(quote):
    raw = patch_response(
        {"phone": set_value(PHONE, PHONE)}, dialogue_signal=signal("do_not_contact", quote)
    ).json()["choices"][0]["message"]["content"]
    lead, status, kind = apply_extraction(raw, TEXT, patch(), "active")
    assert lead["phone"] == PHONE and status == "phone_received" and kind is None


@pytest.mark.parametrize(
    "suffix",
    [
        ', "dialogue_signal": null',
        ', "dialogue_signal": {"kind":"negative","kind":"human_requested","quote":"x"}',
    ],
)
def test_duplicate_dialogue_keys_reject_response(suffix):
    raw = json.dumps({"lead_patch": patch(), "contact_signal": None, "dialogue_signal": None})
    with pytest.raises(ValueError):
        apply_extraction(raw[:-1] + suffix + "}", "x", patch(), "active")


@pytest.mark.parametrize(
    "fields",
    [
        {"dialogue_status": "closed"},
        {"exit_reason": None},
        {"non_target_streak": 0},
        {"dialogue_status": "active", "exit_reason": "negative", "non_target_streak": 0},
        {"dialogue_status": "active", "exit_reason": None, "non_target_streak": True},
        {"dialogue_status": "active", "exit_reason": None, "non_target_streak": 2},
        {"dialogue_status": "unknown", "exit_reason": None, "non_target_streak": 0},
        {"dialogue_status": "closed", "exit_reason": "unknown", "non_target_streak": 0},
        {"dialogue_status": "closed", "exit_reason": [], "non_target_streak": 0},
        {"dialogue_status": "closed", "exit_reason": "negative", "non_target_streak": 2},
        {"dialogue_status": "closed", "exit_reason": "non_target", "non_target_streak": 1},
        {
            "dialogue_status": "closed",
            "exit_reason": "qualification_complete",
            "non_target_streak": 0,
        },
        {"dialogue_status": "closed", "exit_reason": "contact_refused", "non_target_streak": 0},
        {"dialogue_status": "closed", "exit_reason": "do_not_contact", "non_target_streak": 0},
    ],
)
def test_restore_rejects_partial_or_inconsistent_exit_state(fields):
    dialogue = V2Dialogue(Settings())
    before = dialogue.state()
    state = {key: value for key, value in before.items() if key not in DIALOGUE_DEFAULTS}
    state.update(fields)
    with pytest.raises(ValueError):
        dialogue.restore(state)
    assert dialogue.state() == before


@pytest.mark.parametrize("contact", ["active", "phone_received", "contact_refused"])
def test_legacy_restore_does_not_infer_closed(contact):
    dialogue = V2Dialogue(Settings())
    state = dialogue.state()
    for key in DIALOGUE_DEFAULTS:
        del state[key]
    state["lead"]["phone"] = PHONE if contact == "phone_received" else None
    state["contact_status"] = contact
    dialogue.restore(state)
    assert all(dialogue.state()[key] == value for key, value in DIALOGUE_DEFAULTS.items())


@pytest.mark.parametrize("failure", ["empty", "http", "deadline", "tool_limit"])
@pytest.mark.parametrize(
    "reason",
    [
        "qualification_complete",
        "human_requested",
        "service_request",
        "negative",
        "customer_finished",
        "contact_refused",
        "non_target",
    ],
)
def test_terminal_reply_failure_commits_closure_and_usage_without_history(failure, reason):
    calls = []

    async def handler(request):
        payload = json.loads(request.content)
        calls.append(payload)
        if "response_format" in payload:
            return patch_response(
                qualified_patch(),
                signal=signal("refuse") if reason == "contact_refused" else None,
                dialogue_signal=signal(reason)
                if reason not in ("qualification_complete", "contact_refused")
                else None,
            )
        if failure == "deadline":
            await asyncio.sleep(0.1)
        if failure == "http":
            return httpx.Response(502, text="PRIVATE")
        if failure == "tool_limit":
            return response(calls=[tool_call(str(i)) for i in range(5)])
        return response(text="")

    async def run():
        settings = Settings(
            openrouter_api_key="synthetic", connect_timeout=0.005, openrouter_read_timeout=0.005
        )
        dialogue = V2Dialogue(settings)
        if reason == "non_target":
            initial = dialogue.state()
            initial["non_target_streak"] = 1
            dialogue.restore(initial)
        initial = dialogue.state()
        initial["history"] = [
            {"direction": "incoming", "text": "Здравствуйте"},
            {"direction": "outgoing", "text": "Как помочь?"},
        ]
        dialogue.restore(initial)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            reply, trace = await dialogue.reply(TEXT, client, extract_client_card=True)
            assert reply is None and trace["outcome"] == "closing_reply_failed"
            assert trace["status"] == "failed" and trace["error"]["stage"] == "v2_round_1"
            assert trace["usage_summary"]["known_cost_usd"] == (
                0.004 if failure in ("empty", "tool_limit") else 0.003
            )
            state = dialogue.state()
            assert state["exit_reason"] == reason and state["history"] == before["history"]
            assert state["lead"]["phone"] == PHONE
            result, ignored = await dialogue.reply("Продолжение", client, extract_client_card=True)
            assert result is None and ignored["outcome"] == "ignored_closed" and len(calls) == 2
        assert "PRIVATE" not in json.dumps(trace)

    asyncio.run(run())


@pytest.mark.parametrize(
    "when,reason",
    [
        ("extraction", "human_requested"),
        ("generation", "human_requested"),
        ("failed_generation", "human_requested"),
        ("extraction", "do_not_contact"),
    ],
)
def test_late_terminal_results_never_replace_reset(when, reason):
    settings = Settings(openrouter_api_key="synthetic")
    dialogue = V2Dialogue(settings)
    reset_state = None

    def handler(request):
        nonlocal reset_state
        extracting = "response_format" in json.loads(request.content)
        if extracting == (when == "extraction"):
            dialogue.reset()
            reset_state = dialogue.state()
        if extracting:
            return patch_response(dialogue_signal=signal(reason))
        return response(text="" if when == "failed_generation" else "Ответ")

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error, match="test_dialogue_superseded"):
                await dialogue.reply(TEXT, client, extract_client_card=True)
        assert dialogue.state() == reset_state

    asyncio.run(run())


@pytest.mark.parametrize("error_type", [asyncio.CancelledError, RuntimeError])
def test_cancellation_and_programming_errors_are_not_terminal_success(error_type):
    def handler(request):
        if "response_format" in json.loads(request.content):
            return patch_response(dialogue_signal=signal("human_requested"))
        raise error_type()

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(error_type):
                await dialogue.reply(TEXT, client, extract_client_card=True)
        assert dialogue.state() == before

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["failed", "timeout", "invalid_response"])
@pytest.mark.parametrize("final_success", [False, True])
def test_failed_extraction_never_closes_and_streak_commits_only_with_reply(
    failure, final_success, monkeypatch
):
    monkeypatch.setattr("ai_consultant_bot.ai_core.lead_extraction.EXTRACTION_TIMEOUT", 0.005)

    async def handler(request):
        if "response_format" in json.loads(request.content):
            if failure == "failed":
                return httpx.Response(502, text="PRIVATE")
            if failure == "timeout":
                await asyncio.sleep(0.1)
            return response(text="{}", number=3)
        return response(text="Ответ" if final_success else "")

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        before.update(
            lead=patch(phone=PHONE, city="Минск", furniture_type="диван"),
            contact_status="phone_received",
            non_target_streak=1,
        )
        dialogue.restore(before)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            if final_success:
                _, trace = await dialogue.reply(TEXT, client, extract_client_card=True)
                assert trace["lead_extraction"]["status"] == failure
                assert dialogue.state()["non_target_streak"] == 0
            else:
                with pytest.raises(V2Error):
                    await dialogue.reply(TEXT, client, extract_client_card=True)
                assert dialogue.state() == before
        assert dialogue.state()["dialogue_status"] == "active"
        assert dialogue.state()["lead"] == before["lead"]

    asyncio.run(run())


@pytest.mark.parametrize(
    "dialogue_signal,expected",
    [
        ("non_target", "contact_refused"),
        ("human_requested", "human_requested"),
        ("do_not_contact", "do_not_contact"),
    ],
)
def test_phone_refusal_priority_and_reopen_cannot_override_message_ban(dialogue_signal, expected):
    def handler(request):
        if "response_format" in json.loads(request.content):
            return patch_response(
                qualified_patch(),
                signal=signal("reopen" if dialogue_signal == "do_not_contact" else "refuse"),
                dialogue_signal=signal(dialogue_signal),
            )
        return response()

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply(TEXT, client, extract_client_card=True)
        state = dialogue.state()
        assert state["exit_reason"] == expected and state["contact_status"] == "contact_refused"
        assert state["lead"]["phone"] == PHONE

    asyncio.run(run())


def test_low_level_call_does_not_make_new_qualification_decision():
    def handler(request):
        assert "response_format" not in json.loads(request.content)
        return response()

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        state = dialogue.state()
        state.update(
            lead=patch(phone=PHONE, city="Минск", furniture_type="диван"),
            contact_status="phone_received",
        )
        dialogue.restore(state)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            await dialogue.reply(TEXT, client)
        assert dialogue.state()["dialogue_status"] == "active"

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["human_requested", "do_not_contact", "failed_final"])
def test_api_accepts_closure_and_null_without_persistent_records(tmp_path, kind):
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if "response_format" in payload:
            return patch_response(
                dialogue_signal=signal("human_requested" if kind == "failed_final" else kind)
            )
        return response(text="" if kind == "failed_final" else "Запрос зафиксирован")

    settings = sandbox_settings(tmp_path)
    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                state = V2Dialogue(settings).state()
                unauthenticated = await client.post(PATH, json={"text": TEXT, "state": state})
                assert unauthenticated.status_code == 401 and not requests
                result = await client.post(
                    PATH, headers=HEADERS, json={"text": TEXT, "state": state}
                )
                assert result.status_code == 200
                data = result.json()
                assert (data["reply"] is None) is (kind != "human_requested")
                assert data["state"]["dialogue_status"] == "closed"
                assert data["trace"]["status"] == (
                    "failed" if kind == "failed_final" else "success"
                )
                count = len(requests)
                ignored = await client.post(
                    PATH, headers=HEADERS, json={"text": "передумал", "state": data["state"]}
                )
                assert ignored.status_code == 200 and ignored.json()["reply"] is None
                assert ignored.json()["state"] == data["state"] and len(requests) == count
                assert ignored.json()["trace"]["usage_summary"]["total_cost_usd"] == 0
            with open_database(settings.database_path, timeout=1) as db:
                for table in (
                    "chats",
                    "messages",
                    "leads",
                    "jobs",
                    "outgoing_attempts",
                    "api_calls",
                ):
                    assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0

    asyncio.run(run())
