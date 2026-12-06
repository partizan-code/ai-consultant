"""Sales parser contracts using synthetic quotes, temporary SQLite and MockTransport."""

import asyncio
import json
from dataclasses import asdict

import httpx
import pytest

from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.consultation import parse_consultation
from ai_consultant_bot.openrouter import OpenRouterClient
from ai_consultant_bot.storage import (
    ChatKey,
    Lead,
    get_lead,
    initialize_database,
    open_database,
    save_chat,
    save_lead,
)


def sales(values, text="", *, history=None, known=None):
    return parse_consultation(
        json.dumps({"reply": "Уточните, пожалуйста.", "lead": values}, ensure_ascii=False),
        history if history is not None else [{"direction": "incoming", "text": text}],
        Settings(),
        known_lead=known,
        normalization_profile="sales",
    )


@pytest.mark.parametrize(
    "quote,expected",
    [
        ("диван", "диван"),
        ("Нужен диван для сна", "диван"),
        ("диван-кровать", "диван"),
        ("угловой диван", "диван угловой"),
        ("УГЛОВОГО ДИВАНА", "диван угловой"),
        ("Г-образный диван", "диван угловой"),
        ("прямой диван", "диван прямой"),
        ("прямого дивана", "диван прямой"),
        ("прямые диваны", "диван прямой"),
        ("П-образный диван", "диван п-образный"),
        ("п образного дивана", "диван п-образный"),
        ("П–образный", "диван п-образный"),
        ("модульный диван", "диван модульный"),
        ("модульного дивана", "диван модульный"),
        ("другое", "другое"),
        ("кресло", "другое"),
        ("кровать", "другое"),
        ("другую мебель", "другое"),
    ],
)
def test_furniture_categories(quote, expected):
    assert sales({"furniture_type": quote}, quote).lead.furniture_type == expected


@pytest.mark.parametrize(
    "quote",
    [
        "что-нибудь удобное",
        "велюр",
        "не угловой",
        "диван или кресло",
        "угловой или прямой",
        "угловой модульный диван",
        "п-образный прямой",
        "диван; кровать",
        "примерно угловой",
    ],
)
def test_invalid_or_ambiguous_furniture_skips_only_that_field(quote):
    result = sales({"furniture_type": quote, "name": "Анна"}, f"Анна, {quote}")
    assert result.lead == Lead(name="Анна")


def test_furniture_set_combines_evidence_into_one_category_and_rejects_append():
    text = "диван, угловой, для сна"
    result = sales({"furniture_type": {"set": ["диван", "угловой", "для сна"]}}, text)
    assert result.lead.furniture_type == "диван угловой"
    with pytest.raises(APIError, match="invalid_consultation_response"):
        sales({"furniture_type": {"append": ["угловой"]}}, text)


@pytest.mark.parametrize(
    "quote,expected",
    [
        ("383 х 180", "383 х 180"),
        ("383x180 см", "383 х 180"),
        ("383 × 180 сантиметров", "383 х 180"),
        ("383 на 180 см", "383 х 180"),
        ("Размеры: 3830 х 1800 мм", "383 х 180"),
        ("3830 мм х 180 см", "383 х 180"),
        ("383 см х 1800 мм", "383 х 180"),
        ("383 х 180 мм", "38,3 х 18"),
        ("383,5 х 180,25 мм", "38,35 х 18,025"),
        ("38.30 x 18.00 см", "38,3 х 18"),
        ("1,00000000000000000000000000000001 х 2 мм", "0,100000000000000000000000000000001 х 0,2"),
        ("длина 383 см", "383 х 0"),
        ("глубиной 1800 мм", "0 х 180"),
        ("383 см в длину", "383 х 0"),
        ("180 см по глубине", "0 х 180"),
        ("длина 383 см, глубина 180 см", "383 х 180"),
        ("глубина 180; длина 383", "383 х 180"),
        ("длина 383 и глубина 180", "383 х 180"),
        ("383 х 0", "383 х 0"),
        ("0 х 180", "0 х 180"),
    ],
)
def test_dimensions_in_centimeters_without_rounding(quote, expected):
    assert sales({"dimensions": quote}, quote).lead.dimensions == expected


@pytest.mark.parametrize(
    "question,source,quote,expected",
    [
        ("Какая длина нужна?", "3830 мм", "3830 мм", "383 х 0"),
        ("А по глубине?", "180", "180", "0 х 180"),
        ("Какая длина?", "180", "180", "180 х 0"),
        ("Какой размер?", "Глубина 180 см", "180 см", "0 х 180"),
        ("Какая длина?", "Глубина 180 см", "180", "0 х 180"),
        ("Какая длина?", "3830 мм", "3830", "383 х 0"),
        ("А глубина?", "180", "180", "0 х 180"),
    ],
)
def test_single_axis_comes_from_incoming_or_preceding_question(question, source, quote, expected):
    history = [
        {"direction": "outgoing", "text": question},
        {"direction": "incoming", "text": source},
    ]
    before = [dict(turn) for turn in history]
    assert sales({"dimensions": quote}, history=history).lead.dimensions == expected
    assert history == before


@pytest.mark.parametrize(
    "quote",
    [
        "180",
        "180 см",
        "383 х 180 х 90",
        "длина 180-200 см",
        "около 180 см",
        "длина -180 см",
        "ширина 383 см",
        "высота 90 см",
        "спальное место 200 х 180",
        "1e3 х 180",
        "NaN х 180",
        "2 м х 1 м",
        "длина 180 или 200 см",
        "длина 180; длина 200",
    ],
)
def test_ambiguous_dimensions_keep_clarification_and_other_updates(quote):
    result = sales({"dimensions": quote, "city": "Минск"}, f"Минск, {quote}")
    assert result.lead == Lead(city="Минск")
    assert result.reply == "Уточните, пожалуйста."


@pytest.mark.parametrize("question", ["Какие длина и глубина?", "Какой размер?", "Длина известна."])
def test_ambiguous_assistant_context_does_not_assign_an_axis(question):
    assert (
        sales(
            {"dimensions": "180"},
            history=[
                {"direction": "outgoing", "text": question},
                {"direction": "incoming", "text": "180"},
            ],
        ).lead.dimensions
        is None
    )


def test_context_uses_matching_incoming_turn_and_never_a_later_question():
    history = [
        {"direction": "outgoing", "text": "Какая длина?"},
        {"direction": "incoming", "text": "383"},
        {"direction": "outgoing", "text": "Какая глубина?"},
        {"direction": "incoming", "text": "180"},
    ]
    assert (
        sales({"dimensions": {"set": ["383", "180"]}}, history=history).lead.dimensions
        == "383 х 180"
    )
    assert (
        sales(
            {"dimensions": "180"},
            history=[
                {"direction": "incoming", "text": "180"},
                {"direction": "outgoing", "text": "Какая глубина?"},
            ],
        ).lead.dimensions
        is None
    )


@pytest.mark.parametrize(
    "operation,quote,known,expected",
    [
        ("append", "глубина 180", "383 х 0", "383 х 180"),
        ("append", "длина 383", "0 х 180", "383 х 180"),
        ("append", "длина 4000 мм", "383 х 180", "400 х 180"),
        ("append", "глубина 190", "383 х 180", "383 х 190"),
        ("append", "400 х 190", "383 х 180", "400 х 190"),
        ("set", "400 х 190", "383 х 180", "400 х 190"),
        ("set", "длина 400", "383 х 180", "400 х 0"),
        ("set", "глубина 190", "383 х 180", "0 х 190"),
        ("append", "длина 383", None, "383 х 0"),
        ("append", "глубина 180", "160 см", None),
        ("append", "383 х 180", "160 см", "383 х 180"),
    ],
)
def test_dimensions_set_and_append_semantics(operation, quote, known, expected):
    result = sales({"dimensions": {operation: [quote]}}, quote, known=Lead(dimensions=known))
    assert result.lead.dimensions == expected


@pytest.mark.parametrize("operation", ["string", "set", "append"])
@pytest.mark.parametrize(
    "source,quote",
    [
        ("длина всё-таки 3800 мм", "длина всё-таки 3800 мм"),
        ("длина теперь 3800 мм", "длина теперь 3800 мм"),
        ("Перемерил, длина всё-таки 3800 мм.", "Перемерил, длина всё-таки 3800 мм."),
        ("Перемерил, длина всё-таки 3800 мм.", "длина всё-таки 3800 мм"),
        ("Перемерил, длина всё-таки 3800 мм.", "длина всё-таки 3800"),
        ("Перемерил, длина всё-таки 3800 мм.", "3800 мм"),
        ("Перемерил, длина всё-таки 3800 мм.", "3800"),
    ],
)
def test_dimension_correction_quotes_preserve_operation_semantics(operation, source, quote):
    update = quote if operation == "string" else {operation: [quote]}
    result = sales({"dimensions": update}, source, known=Lead(dimensions="350 х 120"))
    assert result.lead.dimensions == ("380 х 120" if operation == "append" else "380 х 0")


@pytest.mark.parametrize("quote", ["глубина теперь 1300 мм", "1300 мм", "1300"])
def test_depth_correction_keeps_known_length(quote):
    result = sales(
        {"dimensions": {"append": [quote]}},
        "Перемерил, глубина теперь 1300 мм.",
        known=Lead(dimensions="380 х 120"),
    )
    assert result.lead.dimensions == "380 х 130"


@pytest.mark.parametrize("quote", ["240 см — это длина", "240 см", "240"])
def test_reversed_explicit_axis_without_previous_dimensions(quote):
    assert sales({"dimensions": quote}, "240 см — это длина").lead.dimensions == "240 х 0"


@pytest.mark.parametrize(
    "source,quote,expected",
    [
        ("Длина теперь 3800 мм. Глубину пока не знаю.", "Длина теперь 3800 мм", "380 х 120"),
        ("Длина теперь 3800 мм. Глубину пока не знаю.", "3800", "380 х 120"),
        ("Глубину пока не знаю. Длина всё-таки 3800 мм.", "3800 мм", "380 х 120"),
        ("Длина теперь 3800.5 мм. Глубину не знаю.", "3800.5 мм", "380,05 х 120"),
        ("240 см — это длина. Глубину не знаю.", "240 см", "240 х 120"),
    ],
)
def test_unknown_axis_in_another_sentence_does_not_block_exact_dimension(source, quote, expected):
    result = sales({"dimensions": {"append": [quote]}}, source, known=Lead(dimensions="350 х 120"))
    assert result.lead.dimensions == expected


@pytest.mark.parametrize(
    "source,quote",
    [
        ("длина теперь не 3800 мм", "3800 мм"),
        ("не длина всё-таки 3800 мм", "длина всё-таки 3800 мм"),
        ("длина теперь 3800–4000 мм", "3800"),
        ("длина всё-таки от 3800 до 4000 мм", "3800"),
        ("длина теперь 3800 или 4000 мм", "3800"),
        ("длина теперь примерно 3800 мм", "3800"),
        ("длина теперь -3800 мм", "3800"),
        ("длина теперь 3800 м", "длина теперь 3800 м"),
        ("теперь 3800 мм", "3800 мм"),
        ("длина и глубина теперь 3800 мм", "3800 мм"),
        ("длина и глубина теперь 3800 мм", "глубина теперь 3800 мм"),
        ("длина, глубина теперь 3800 мм", "3800"),
        ("240 см — это не длина", "240 см"),
        ("240 см — это длина или глубина", "240 см"),
        ("Длина теперь не 3800 мм. Глубину не знаю.", "3800"),
    ],
)
def test_ambiguous_correction_keeps_dimensions_and_valid_other_updates(source, quote):
    result = sales(
        {"dimensions": {"append": [quote]}, "city": "Минск"},
        f"Минск; {source}",
        known=Lead(dimensions="350 х 120"),
    )
    assert result.lead == Lead(city="Минск")


@pytest.mark.parametrize("profile", [None, "legacy"])
def test_legacy_dimension_correction_keeps_original_quotes(profile):
    quote = "Перемерил, длина всё-таки 3800 мм."
    result = parse_consultation(
        json.dumps({"reply": "Хорошо.", "lead": {"dimensions": {"append": [quote]}}}),
        [{"direction": "incoming", "text": quote}],
        Settings(),
        known_lead=Lead(dimensions="350 х 120"),
        **({} if profile is None else {"normalization_profile": profile}),
    )
    assert result.lead.dimensions == f"350 х 120; {quote}"


@pytest.mark.parametrize("operation", ["string", "set", "append"])
def test_corrected_dimensions_still_require_verbatim_incoming_evidence(operation):
    quote = "длина теперь 3800 мм"
    update = quote if operation == "string" else {operation: [quote]}
    with pytest.raises(APIError, match="invalid_consultation_response"):
        sales(
            {"dimensions": update},
            history=[
                {"direction": "incoming", "text": "Перемерил, длина всё-таки 3800 мм."},
                {"direction": "outgoing", "text": quote},
            ],
            known=Lead(dimensions="350 х 120"),
        )


@pytest.mark.parametrize(
    "quote,expected",
    [
        ("5840", "5840 BYN"),
        ("5840 BYN", "5840 BYN"),
        ("5 840 BYN", "5840 BYN"),
        ("5\u00a0840 рублей", "5840 BYN"),
        ("5\u202f840,50 бел. руб.", "5840,50 BYN"),
        ("Бюджет: 5840.05 белорусских рублей", "5840,05 BYN"),
        ("5840,00 руб.", "5840,00 BYN"),
        ("5840.5000 BYN", "5840,5000 BYN"),
        ("1,234,567.50 BYN", "1234567,50 BYN"),
        ("1.234.567,50 BYN", "1234567,50 BYN"),
        ("5840,123456789012345678901234567890 BYN", "5840,123456789012345678901234567890 BYN"),
    ],
)
def test_budget_uses_decimal_and_preserves_explicit_fraction(quote, expected):
    assert sales({"budget": quote}, quote).lead.budget == expected


@pytest.mark.parametrize(
    "quote",
    [
        "5840 USD",
        "5840 EUR",
        "5840 RUB",
        "5840 BYR",
        "5840 $",
        "5840 GBP",
        "5840 российских рублей",
        "от 5000 до 6000 BYN",
        "5000–6000",
        "5000 или 6000",
        "примерно 5840",
        "5,840 BYN",
        "5.840 BYN",
        "5 84 BYN",
        "-5840 BYN",
        "0 BYN",
        "NaN BYN",
        "1e3 BYN",
        "5 тысяч",
    ],
)
def test_invalid_budget_is_skipped_independently(quote):
    assert sales({"budget": quote, "city": "Минск"}, f"Минск, {quote}").lead == Lead(city="Минск")


@pytest.mark.parametrize("source", ["5840 USD", "5840 GBP", "от 5840 до 6000 BYN"])
def test_cropped_budget_does_not_hide_foreign_currency_or_range(source):
    assert sales({"budget": "5840"}, source).lead.budget is None


def test_unknown_field_does_not_contaminate_other_field_context():
    result = sales(
        {"budget": "5840", "purchase_time": "3 месяца", "dimensions": "180"},
        "Размеры не знаю; бюджет 5840, через 3 месяца; глубина 180 см",
    )
    assert result.lead == Lead(budget="5840 BYN", purchase_time="3 мес", dimensions="0 х 180")


def test_incoming_axis_context_is_local_to_the_quoted_clause():
    result = sales({"dimensions": {"set": ["383", "180"]}}, "Длина 383, глубина 180")
    assert result.lead.dimensions == "383 х 180"


@pytest.mark.parametrize(
    "field,quote,source",
    [
        ("budget", "5840", "15840 BYN"),
        ("budget", "5840", "5840,50 BYN"),
        ("budget", "840", "5 840 BYN"),
        ("budget", "5", "5 840 BYN"),
        ("purchase_time", "год", "2 года"),
        ("furniture_type", "диван", "диванная ткань"),
        ("dimensions", "180", "Глубина 1800 мм"),
    ],
)
def test_partial_word_or_number_is_not_a_complete_sales_value(field, quote, source):
    assert getattr(sales({field: quote}, source).lead, field) is None


@pytest.mark.parametrize("field", ["furniture_type", "dimensions", "budget", "purchase_time"])
def test_punctuation_is_skipped_without_losing_valid_fields(field):
    assert sales({field: ".", "city": "Минск"}, "Минск; .").lead == Lead(city="Минск")


@pytest.mark.parametrize("source", ["-5840 BYN", "−5840 BYN", ".5840 BYN"])
def test_cropped_amount_cannot_hide_its_sign_or_decimal_point(source):
    assert sales({"budget": "5840"}, source).lead.budget is None


@pytest.mark.parametrize(
    "quote,source,expected",
    [
        ("383 х 180", "383 х 180 мм", "38,3 х 18"),
        ("длина 3830", "длина 3830 мм", "383 х 0"),
        ("383 см х 1800", "383 см х 1800 мм", "383 х 180"),
        ("длина 383", "длина 383 до 400 см", None),
    ],
)
def test_dimension_context_preserves_units_and_rejects_cropped_ranges(quote, source, expected):
    assert sales({"dimensions": quote}, source).lead.dimensions == expected


@pytest.mark.parametrize(
    "quote,expected",
    [
        ("90 дней", "90 дней"),
        ("через 3 дня", "3 дней"),
        ("2 недели", "14 дней"),
        ("через одну неделю", "7 дней"),
        ("две недели", "14 дней"),
        ("3 месяца", "3 мес"),
        ("в течение 3 месяцев", "3 мес"),
        ("3 мес.", "3 мес"),
        ("полгода", "6 мес"),
        ("1 год", "12 мес"),
        ("2 года", "24 мес"),
        ("пять лет", "60 мес"),
        ("месяц", "1 мес"),
    ],
)
def test_purchase_time_in_days_and_months(quote, expected):
    assert sales({"purchase_time": quote}, quote).lead.purchase_time == expected


@pytest.mark.parametrize(
    "quote",
    [
        "скоро",
        "в марте",
        "к 5 декабря",
        "2027-01-01",
        "через пару месяцев",
        "2-3 месяца",
        "3 месяца или полгода",
        "примерно 3 месяца",
        "до 3 месяцев",
        "1 месяц и 2 недели",
        "недель",
        "месяцев",
    ],
)
def test_ambiguous_purchase_time_is_not_converted(quote):
    assert sales({"purchase_time": quote}, quote).lead.purchase_time is None


@pytest.mark.parametrize(
    "field,quote",
    [
        ("name", "Анна"),
        ("phone", "+375294911911"),
        ("city", "Минск"),
        ("furniture_type", "угловой"),
        ("dimensions", "383 х 180"),
        ("budget", "5840"),
        ("purchase_time", "3 месяца"),
    ],
)
def test_every_sales_value_requires_incoming_evidence(field, quote):
    with pytest.raises(APIError, match="invalid_consultation_response"):
        sales(
            {"city": "Гродно", field: quote},
            history=[
                {"direction": "incoming", "text": "Гродно"},
                {"direction": "outgoing", "text": quote},
            ],
            known=Lead(**{field: quote}),
        )


@pytest.mark.parametrize(
    "value",
    [
        {"set": ["длина 383", "180 см"]},
        {"set": ["длина 383", "глубина 180"]},
    ],
)
def test_each_dimension_quote_is_checked_even_if_normalization_would_skip(value):
    with pytest.raises(APIError, match="invalid_consultation_response"):
        sales({"dimensions": value}, "длина 383")


@pytest.mark.parametrize(
    "phone,expected,reply",
    [
        ("29 491 19 11", "+375294911911", "Уточните, пожалуйста."),
        ("+44 20 8366 1177", "+442083661177", "Уточните, пожалуйста."),
        ("123", None, "Укажите полный номер с кодом страны, пожалуйста."),
        ("+375294911911 доб. 123", None, "Укажите основной номер без добавочного, пожалуйста."),
    ],
)
def test_existing_phone_validation_is_shared_with_sales(phone, expected, reply):
    result = sales({"phone": phone, "budget": "5840"}, f"Бюджет 5840 BYN; телефон {phone}")
    assert result.lead == Lead(phone=expected, budget="5840 BYN")
    assert result.reply == reply


def test_phone_extension_cannot_be_removed_by_cropping_sales_quote():
    result = sales({"phone": "+375294911911"}, "+375294911911 доб. 123")
    assert result.lead.phone is None
    assert result.reply == "Укажите основной номер без добавочного, пожалуйста."


def test_partial_updates_null_retractions_and_dimension_sequence_use_existing_storage(tmp_path):
    with open_database(tmp_path / "sales.sqlite3", timeout=1) as db:
        initialize_database(db, Settings())
        chat_id = save_chat(db, ChatKey("synthetic", "l", "i", "message", "s", "umnico"))
        save_lead(db, chat_id, Lead(name="Анна", phone="+375294911911", city="Минск"))
        steps = [
            ({"dimensions": "длина 383"}, "длина 383", "383 х 0"),
            ({"dimensions": {"append": ["глубина 180"]}}, "глубина 180", "383 х 180"),
            ({"dimensions": {"append": ["длина 400"]}}, "длина 400", "400 х 180"),
            ({"dimensions": None, "budget": "не знаю"}, "не знаю", "400 х 180"),
            ({"dimensions": {"set": ["глубина 190"]}}, "глубина 190", "0 х 190"),
            ({"dimensions": {"clear": "отзываю размеры"}}, "отзываю размеры", None),
        ]
        for values, text, dimensions in steps:
            result = sales(values, text, known=get_lead(db, chat_id))
            with db:
                save_lead(db, chat_id, result.lead, cleared_fields=result.cleared_fields)
            stored = get_lead(db, chat_id)
            assert stored == Lead(
                name="Анна", phone="+375294911911", city="Минск", dimensions=dimensions
            )


@pytest.mark.parametrize("field", list(asdict(Lead())))
def test_clear_and_null_keep_existing_semantics_for_every_field(field):
    assert sales({field: None}).lead == Lead()
    result = sales({field: {"clear": "отзываю данные"}}, "отзываю данные")
    assert result.lead == Lead()
    assert result.cleared_fields == (field,)
    with pytest.raises(APIError):
        sales({field: {"clear": "отзываю данные"}}, "ничего не отзываю")


@pytest.mark.parametrize("profile", [None, "legacy"])
def test_legacy_profile_remains_default_with_original_values_and_append(profile):
    values = {
        "furniture_type": {"append": ["для сна"]},
        "dimensions": "180 мм",
        "budget": "5 840 руб.",
        "purchase_time": "в марте",
    }
    kwargs = {} if profile is None else {"normalization_profile": profile}
    result = parse_consultation(
        json.dumps({"reply": "Хорошо.", "lead": values}),
        [{"direction": "incoming", "text": "для сна; 180 мм; 5 840 руб.; в марте"}],
        Settings(),
        known_lead=Lead(furniture_type="диван"),
        **kwargs,
    )
    assert result.lead == Lead(
        furniture_type="диван; для сна",
        dimensions="180 мм",
        budget="5 840 руб.",
        purchase_time="в марте",
    )


@pytest.mark.parametrize(
    "values",
    [
        {"dimensions": ["383 х 180"]},
        {"dimensions": {"append": []}},
        {"budget": {"set": ["5840"]}},
        {"dimensions": {"set": ["383 х 180"] * 9}},
        {"dimensions": {"unknown": ["383 х 180"]}},
        {"dimensions": True},
        {"unexpected": "5840"},
    ],
)
def test_sales_keeps_strict_structure_and_operation_validation(values):
    with pytest.raises(APIError):
        sales(values, "383 х 180; 5840")


def test_sales_is_applied_after_mocked_structured_completion():
    settings = Settings(openrouter_api_key="synthetic-key")
    history = [
        {"direction": "incoming", "text": "Анна, угловой диван 3830 х 1800 мм, 5840 BYN, 2 недели"}
    ]

    def handler(request):
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "reply": "Спасибо!",
                                    "lead": {
                                        "name": "Анна",
                                        "furniture_type": "угловой диван",
                                        "dimensions": "3830 х 1800 мм",
                                        "budget": "5840 BYN",
                                        "purchase_time": "2 недели",
                                    },
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ]
            },
        )

    async def run():
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            raw = await client.complete([{"role": "user", "content": "synthetic"}])
        return parse_consultation(raw, history, settings, normalization_profile="sales")

    result = asyncio.run(run())
    assert result.lead == Lead(
        name="Анна",
        furniture_type="диван угловой",
        dimensions="383 х 180",
        budget="5840 BYN",
        purchase_time="14 дней",
    )
