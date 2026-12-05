"""Phone metadata checks use synthetic examples, with no external validation."""

import phonenumbers
import pytest

from ai_consultant_bot.phones import format_phone, is_valid_phone, normalize_phone, parse_phone


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("29 491 19 11", "+375294911911"),
        ("+375294911911", "+375294911911"),
        ("+375 (29) 491-19-11", "+375294911911"),
        ("8 (029) 491-19-11", "+375294911911"),
        ("+44 20 8366 1177", "+442083661177"),
    ],
)
def test_valid_phone_variants_normalize_to_e164(raw, expected):
    number = parse_phone(raw)
    assert is_valid_phone(number)
    assert normalize_phone(number) == expected


@pytest.mark.parametrize(
    "raw",
    ["123", "000000000", "+375111111111", "+999123456789", "", "нет телефона", "+12001230101"],
)
def test_invalid_phone_never_normalizes(raw):
    number = parse_phone(raw)
    assert not is_valid_phone(number)
    assert normalize_phone(number) is None


def test_possible_number_is_not_a_valid_contact():
    number = parse_phone("+12001230101")
    assert phonenumbers.is_possible_number(number)
    assert not is_valid_phone(number)
    assert normalize_phone(number) is None


@pytest.mark.parametrize("suffix", [" ext. 123", " доб. 123", ";ext=123"])
def test_extension_is_detected_and_never_silently_discarded(suffix):
    raw = "+375294911911" + suffix
    number = parse_phone(raw)
    assert is_valid_phone(number)
    assert number.extension == "123"
    assert normalize_phone(number) is None
    # Legacy contacts containing an extension remain readable, including the extension.
    assert "123" in format_phone(raw)


@pytest.mark.parametrize("quote", ["+375294911911", "Телефон +375294911911"])
def test_source_retains_extension_omitted_from_quote(quote):
    number = parse_phone(quote, source="Телефон +375294911911 доб. 123")
    assert number.extension == "123"
    assert normalize_phone(number) is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("+375294911911", "+375 29 491-19-11"),
        ("+442083661177", "+44 20 8366 1177"),
        ("старый некорректный номер", "старый некорректный номер"),
        ("123", "123"),
        ("", ""),
        (None, None),
    ],
)
def test_display_formats_valid_numbers_and_preserves_legacy_values(raw, expected):
    assert format_phone(raw) == expected
