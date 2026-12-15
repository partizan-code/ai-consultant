"""Strict lead patches and administrative extraction with synthetic data only."""

import asyncio
import json
from copy import deepcopy

import httpx
import pytest

from ai_consultant_bot.ai_core import V2Dialogue, V2Error, empty_state
from ai_consultant_bot.ai_core.lead_extraction import (
    EXTRACTION_SCHEMA,
    apply_patch,
    empty_lead,
)
from ai_consultant_bot.config import Settings
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import open_database
from ai_consultant_bot.web import create_app
from tests.test_ai_core_v2 import response, tool_call
from tests.test_sandbox_v2 import HEADERS, PATH, sandbox_settings


def patch(**changes):
    return {**empty_lead(), **changes}


def set_value(value, quote):
    return {"op": "set", "value": value, "quote": quote}


def patch_response(changes=None, *, signal=None, dialogue_signal=None, number=3):
    body = {
        "lead_patch": patch(**(changes or {})),
        "contact_signal": signal,
        "dialogue_signal": dialogue_signal,
    }
    return response(text=json.dumps(body, ensure_ascii=False), number=number)


def apply(text, lead=None, **changes):
    return apply_patch(json.dumps(patch(**changes)), text, lead or empty_lead())


def test_customer_example_partial_dimensions_and_no_information():
    text = (
        "Хочу угловой диван. Размеры 3500 × 1200 мм. Бюджет 6000 рублей. "
        "Я из Слуцка, хочу купить через 3 месяца"
    )
    lead = apply(
        text,
        furniture_type=set_value("диван угловой", "угловой диван"),
        dimensions=set_value(
            {
                "length": {"amount": 3500, "unit": "mm"},
                "depth": {"amount": 1200, "unit": "mm"},
            },
            "3500 × 1200 мм",
        ),
        budget=set_value({"amount": 6000, "currency": None}, "Бюджет 6000 рублей"),
        city=set_value("Слуцк", "Я из Слуцка"),
        purchase_time=set_value("3 мес", "через 3 месяца"),
    )
    assert lead == patch(
        furniture_type="диван угловой",
        dimensions="350 х 120",
        budget="6000 BYN",
        city="Слуцк",
        purchase_time="3 мес",
    )
    correction = set_value({"length": {"amount": 3800, "unit": "mm"}, "depth": None}, "3800 мм")
    corrected = apply("Перемерил, длина всё-таки 3800 мм", lead, dimensions=correction)
    assert corrected == {**lead, "dimensions": "380 х 120"}
    assert apply("Длина 3800 мм", dimensions=correction)["dimensions"] == "380 х 0"
    for text in (
        "Какая глубина у модели АЙПЕТРИ?",
        "Сколько стоит доставка в Минск?",
        "Пока не знаю",
        "",
        "Спасибо",
    ):
        assert apply(text, lead) == lead
    assert apply("Хочу диван", lead, furniture_type=set_value("диван", "диван")) == lead
    assert (
        apply(
            "Передумал: теперь просто диван",
            lead,
            furniture_type=set_value("диван", "Передумал: теперь просто диван"),
        )["furniture_type"]
        == "диван"
    )


def test_contacts_budget_corrections_and_explicit_retraction():
    text = "Меня зовут Анна. Мой номер +375 29 491-19-11. Бюджет до 6000"
    lead = apply(
        text,
        name=set_value(" Анна ", "Меня зовут Анна"),
        phone=set_value("+375 29 491-19-11", "+375 29 491-19-11"),
        budget=set_value({"amount": 6000, "currency": None}, "до 6000"),
    )
    assert lead == patch(name="Анна", phone="+375294911911", budget="6000 BYN")
    assert apply("Телефон 123", lead, phone=set_value("123", "123")) == lead
    assert apply(
        "Это не мой номер, удали его",
        lead,
        phone={
            "op": "clear",
            "value": None,
            "quote": "Это не мой номер, удали его",
        },
    ) == {**lead, "phone": None}
    assert apply("Я Ольга", lead, name=set_value("Ольга", "Я Ольга"))["name"] == "Ольга"
    assert (
        apply(
            "Бюджет 500 USD",
            lead,
            budget=set_value(
                {
                    "amount": 500,
                    "currency": "USD",
                },
                "500 USD",
            ),
        )["budget"]
        == "500 USD"
    )
    assert (
        apply(
            "Бюджет 7000 российских рублей",
            lead,
            budget=set_value(
                {
                    "amount": 7000,
                    "currency": "RUB",
                },
                "7000 российских рублей",
            ),
        )["budget"]
        == "7000 RUB"
    )
    # A model cannot discard an extension lying outside its short quote.
    assert (
        apply(
            "+375 29 491-19-11 доб. 123",
            phone=set_value(
                "+375 29 491-19-11",
                "+375 29 491-19-11",
            ),
        )["phone"]
        is None
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("name", " "),
        ("city", "x" * 101),
        ("phone", "123"),
        ("purchase_time", "когда-нибудь"),
        ("budget", {"amount": -1, "currency": None}),
        ("budget", {"amount": 6000, "currency": "not currency"}),
        ("dimensions", {"length": {"amount": -1, "unit": "cm"}, "depth": None}),
    ],
)
def test_invalid_or_unquoted_values_preserve_individual_fields(field, value):
    lead = patch(name="Анна", city="Слуцк", phone="+375294911911", purchase_time="3 мес")
    assert apply("текущий ввод", lead, **{field: set_value(value, "текущий ввод")}) == lead
    assert apply("текущий ввод", lead, **{field: set_value(value, "прошлое сообщение")}) == lead
    assert apply("текущий ввод", lead, **{field: set_value(value, " ")}) == lead


@pytest.mark.parametrize(
    "raw",
    [
        "{}",
        "[]",
        "null",
        "",
        "```json\n{}\n```",
        json.dumps({**patch(), "extra": None}),
        json.dumps(patch(name={"op": "clear", "value": "Анна", "quote": "Анна"})),
        json.dumps(patch(name={"op": "set", "value": None, "quote": "Анна"})),
        json.dumps(patch(name={"op": "set", "value": "Анна", "quote": "Анна", "extra": 1})),
        json.dumps(patch(budget=set_value({"amount": True, "currency": None}, "Анна"))),
        json.dumps(patch(dimensions=set_value({"length": None}, "Анна"))),
        json.dumps(patch(name=set_value(42, "Анна"))),
        json.dumps(patch()).replace('"name": null', '"name": null, "name": null'),
        json.dumps(patch(budget=set_value({"amount": 1, "currency": None}, "Анна"))).replace(
            '"amount": 1', '"amount": 1, "amount": 2'
        ),
        json.dumps(patch(budget=set_value({"amount": float("nan"), "currency": None}, "Анна"))),
    ],
)
def test_invalid_contract_is_rejected_atomically(raw):
    lead = patch(name="Анна", city="Слуцк")
    before = deepcopy(lead)
    with pytest.raises(ValueError):
        apply_patch(raw, "Анна", lead)
    assert lead == before


@pytest.mark.parametrize(
    "lead",
    [
        {},
        [],
        {**patch(), "extra": None},
        patch(name=42),
        patch(city=""),
        patch(phone="123"),
        patch(furniture_type="стул"),
        patch(dimensions="350 x 120"),
        patch(budget="6000"),
        patch(purchase_time="не знаю"),
    ],
)
def test_invalid_session_lead_rejected_before_io(tmp_path, lead):
    requests = []
    app = create_app(
        sandbox_settings(tmp_path),
        transport=httpx.MockTransport(lambda request: requests.append(request)),
    )

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                result = await client.post(
                    PATH,
                    headers=HEADERS,
                    json={
                        "text": "Вопрос",
                        "state": {**empty_state(), "lead": lead},
                    },
                )
                assert result.status_code == 400
        assert not requests

    asyncio.run(run())


def test_legacy_state_restores_empty_card_and_reset_clears_all_fields():
    dialogue = V2Dialogue(Settings())
    state = dialogue.state()
    del state["lead"]
    dialogue.restore(state)
    assert dialogue.state()["lead"] == empty_lead()
    current = dialogue.state()
    current["lead"] = patch(name="Анна", phone="+375294911911", dimensions="350 х 120")
    current["contact_status"] = "phone_received"
    dialogue.restore(current)
    dialogue.reset()
    assert dialogue.state()["lead"] == empty_lead() and not dialogue.state()["history"]


@pytest.mark.parametrize("with_tools", [False, True])
def test_api_extracts_once_before_reply_with_strict_schema_usage_and_isolation(
    tmp_path, with_tools
):
    requests = []
    settings = sandbox_settings(tmp_path)
    state = empty_state()
    state["lead"] = patch(name="ПРЕЖНЯЯ-КАРТОЧКА")
    state["history"] = [
        {"direction": "incoming", "text": "СТАРАЯ-ИСТОРИЯ"},
        {"direction": "outgoing", "text": "ПРЕЖНИЕ-УСЛОВИЯ-ДОСТАВКИ. Как вас зовут?"},
    ]

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.host == "openrouter.ai"
        assert request.headers["Authorization"] == "Bearer synthetic-key"
        assert body["model"] == "openai/synthetic-selected"
        if "response_format" in body:
            assert "tools" not in body and "tool_choice" not in body
            assert body["response_format"] == {
                "type": "json_schema",
                "json_schema": {
                    "name": "lead_extraction",
                    "strict": True,
                    "schema": EXTRACTION_SCHEMA,
                },
            }
            assert body["provider"] == {"require_parameters": True}
            assert body["usage"] == {"include": True} and body["stream"] is False
            assert len(body["messages"]) == 2
            assert json.loads(body["messages"][1]["content"]) == {
                "current_message": "Анна",
                "previous_question": "Как вас зовут?",
            }
            assert all(
                secret not in request.content.decode()
                for secret in (
                    "СТАРАЯ-ИСТОРИЯ",
                    "ПРЕЖНЯЯ-КАРТОЧКА",
                    "tool_call_id",
                    "ПРЕЖНИЕ-УСЛОВИЯ-ДОСТАВКИ",
                )
            )
            return patch_response({"name": set_value("Анна", "Анна")})
        assert len(requests) >= 2
        assert '"name": "Анна"' in body["messages"][0]["content"]
        if with_tools and len(requests) == 2:
            return response(calls=[tool_call()])
        return response(number=2 if with_tools else 1)

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                await client.put(
                    "/admin/settings", headers=HEADERS, json={"model": "openai/synthetic-selected"}
                )
                result = await client.post(
                    PATH, headers=HEADERS, json={"text": "Анна", "state": state}
                )
                assert result.status_code == 200
                data = result.json()
                assert data["state"]["lead"]["name"] == "Анна"
                assert data["reply"] == "Здравствуйте!"
                assert data["trace"]["lead_extraction"] == {"status": "success"}
                assert data["trace"]["usage_summary"]["total_cost_usd"] == (
                    0.006 if with_tools else 0.004
                )
                assert data["trace"]["usage_summary"]["total_input_tokens"] == (
                    60 if with_tools else 40
                )
                assert data["trace"]["llm_calls"][0]["stage"] == "lead_extraction"
                assert "Анна" not in json.dumps(data["trace"], ensure_ascii=False)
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
        assert len(requests) == (3 if with_tools else 2)

    asyncio.run(run())


@pytest.mark.parametrize(
    "failure",
    [
        "http",
        "timeout",
        "deadline",
        "schema",
        "duplicate",
        "refusal",
        "length",
        "empty",
        "json",
        "unsupported",
    ],
)
def test_failed_extraction_preserves_answer_card_and_safe_accounting(
    tmp_path, monkeypatch, failure
):
    requests = []
    monkeypatch.setattr("ai_consultant_bot.ai_core.lead_extraction.EXTRACTION_TIMEOUT", 0.03)

    async def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if "response_format" not in body:
            return response()
        if failure in {"http", "unsupported"}:
            return httpx.Response(
                400 if failure == "unsupported" else 502, text="PRIVATE-EXTRACTOR"
            )
        if failure == "timeout":
            raise httpx.ReadTimeout("PRIVATE-EXTRACTOR")
        if failure == "deadline":
            await asyncio.sleep(1)
        if failure == "json":
            return httpx.Response(200, text="PRIVATE-EXTRACTOR")
        data = patch_response(number=2).json()
        if failure == "schema":
            data["choices"][0]["message"]["content"] = '{"PRIVATE-EXTRACTOR": 1}'
        if failure == "duplicate":
            data["choices"][0]["message"]["content"] = json.dumps(patch()).replace(
                '"name": null', '"name": "PRIVATE-EXTRACTOR", "name": null'
            )
        if failure == "refusal":
            data["choices"][0]["message"]["refusal"] = "PRIVATE-EXTRACTOR"
        if failure == "length":
            data["choices"][0]["finish_reason"] = "length"
        if failure == "empty":
            data["choices"][0]["message"]["content"] = ""
        return httpx.Response(200, json=data)

    app = create_app(sandbox_settings(tmp_path), transport=httpx.MockTransport(handler))

    async def run():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                state = empty_state()
                state["lead"] = patch(name="Анна", phone="+375294911911")
                state["contact_status"] = "phone_received"
                result = await client.post(
                    PATH, headers=HEADERS, json={"text": "Продолжение", "state": state}
                )
                assert result.status_code == 200
                data = result.json()
                assert data["reply"] == "Здравствуйте!" and len(data["state"]["history"]) == 2
                assert data["state"]["lead"] == state["lead"]
                diagnostics = data["trace"]
                assert diagnostics["status"] == "success"
                assert diagnostics["lead_extraction"]["status"] != "success"
                assert "PRIVATE-EXTRACTOR" not in result.text
                assert "Анна" not in json.dumps(diagnostics, ensure_ascii=False)
                known = failure in {"schema", "duplicate", "refusal", "length", "empty"}
                assert diagnostics["usage_summary"]["cost_complete"] is known
                assert diagnostics["llm_calls"][0]["cost_usd"] == (0.002 if known else None)
        assert len(requests) == 2

    asyncio.run(run())


def test_api_card_accumulates_between_turns_and_fresh_session_is_empty(tmp_path):
    settings = sandbox_settings(tmp_path)
    current_turn = 0
    requests = []
    steps = [
        (
            "Анна, +375294911911",
            {
                "name": set_value("Анна", "Анна"),
                "phone": set_value("+375294911911", "+375294911911"),
            },
        ),
        (
            "Длина 3500 мм",
            {
                "dimensions": set_value(
                    {
                        "length": {"amount": 3500, "unit": "mm"},
                        "depth": None,
                    },
                    "3500 мм",
                )
            },
        ),
        (
            "Глубина 120 см",
            {
                "dimensions": set_value(
                    {
                        "length": None,
                        "depth": {"amount": 120, "unit": "cm"},
                    },
                    "120 см",
                )
            },
        ),
        (
            "Перемерил, длина 3800 мм",
            {
                "dimensions": set_value(
                    {
                        "length": {"amount": 3800, "unit": "mm"},
                        "depth": None,
                    },
                    "3800 мм",
                )
            },
        ),
        ("Какая глубина у модели АЙПЕТРИ? Сколько стоит доставка в Минск?", {}),
        ("Мой номер 123", {"phone": set_value("123", "123")}),
        (
            "Удали мой телефон",
            {"phone": {"op": "clear", "value": None, "quote": "Удали мой телефон"}},
        ),
        ("После очистки", {}),
    ]

    def handler(request):
        body = json.loads(request.content)
        requests.append(body)
        if "response_format" in body:
            context = json.loads(body["messages"][-1]["content"])
            assert context == {"current_message": steps[current_turn][0]}
            return patch_response(steps[current_turn][1], number=2)
        return response()

    app = create_app(settings, transport=httpx.MockTransport(handler))

    async def run():
        nonlocal current_turn
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                state = empty_state()
                original = deepcopy(state)
                for current_turn, (text, _) in enumerate(steps):
                    if current_turn == len(steps) - 1:
                        state = empty_state()
                    result = await client.post(
                        PATH, headers=HEADERS, json={"text": text, "state": state}
                    )
                    assert result.status_code == 200
                    state = result.json()["state"]
                    expected = patch(name="Анна", phone="+375294911911")
                    if current_turn >= 1:
                        expected["dimensions"] = (
                            "350 х 0"
                            if current_turn == 1
                            else "350 х 120"
                            if current_turn == 2
                            else "380 х 120"
                        )
                    if current_turn == 6:
                        expected["phone"] = None
                    if current_turn == 7:
                        expected = empty_lead()
                        assert len(state["history"]) == 2
                    assert state["lead"] == expected
                assert original["lead"] == empty_lead()
        assert len(requests) == 2 * len(steps)

    asyncio.run(run())


def test_generation_failure_discards_candidate_but_keeps_extraction_usage():
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return patch_response({"phone": set_value("+375294911911", "+375294911911")})
        return httpx.Response(502)

    async def run():
        settings = Settings(openrouter_api_key="synthetic")
        dialogue = V2Dialogue(settings)
        before = dialogue.state()
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(V2Error) as caught:
                await dialogue.reply("+375294911911", client, extract_client_card=True)
        assert dialogue.state() == before
        trace = caught.value.usage_trace
        assert trace["lead_extraction"] == {"status": "success"}
        assert [call["stage"] for call in trace["llm_calls"]] == ["lead_extraction", "v2_round_1"]
        assert trace["usage_summary"]["known_cost_usd"] == 0.003
        assert len(requests) == 2

    asyncio.run(run())
