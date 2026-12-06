"""Deterministic Sales field values. Call only with incoming-verified quotes."""

from __future__ import annotations

import re
from decimal import Decimal, localcontext

_NUMBER = r"[0-9]+(?:[.,][0-9]+)?"
_UNIT = r"(?:миллиметр[а-я]*|сантиметр[а-я]*|мм|см)"
_MEASURE = rf"(?P<number>{_NUMBER})\s*(?P<unit>{_UNIT})?"
_AXIS = r"(?:длин(?:а|у|ы|е|ой)|глубин(?:а|у|ы|е|ой))"
_PAIR = re.compile(
    rf"(?P<first>{_NUMBER})\s*(?P<unit1>{_UNIT})?\s*(?:[хx×*]|на)\s*"
    rf"(?P<second>{_NUMBER})\s*(?P<unit2>{_UNIT})?"
)
_LABELED = re.compile(
    rf"(?:(?:по|в)\s+)?(?P<axis>{_AXIS})\s*(?:(?:все-таки|теперь)\s+)?[:=]?\s*{_MEASURE}"
)
_REVERSED_LABEL = re.compile(rf"{_MEASURE}\s+(?:(?:по|в)\s+|(?:[—–-]\s*)?это\s+)?(?P<axis>{_AXIS})")
_UNCERTAIN = re.compile(
    r"\b(?:или|либо|примерно|около|приблизительно|возможно|наверное|от|до|не|более|менее)\b"
    r"|[~≈±<>/]|(?<=[0-9])\s*[-–—]\s*(?=[0-9])"
)


def normalize_sales_field(
    field: str,
    quotes: list[str],
    history: list[dict[str, str]],
    *,
    previous: str | None,
    operation: str,
) -> str | None:
    """None skips this field; evidence/operation validation stays in the parser."""
    if any(not _complete_quote(quote, _source(quote, history)[0]) for quote in quotes):
        return None
    if field == "furniture_type":
        return _furniture("; ".join(quotes))
    if field == "dimensions":
        return _dimensions(quotes, history, previous if operation == "append" else None)
    if field == "budget":
        source, _ = _source(quotes[0], history)
        return _budget(quotes[0], source)
    if field == "purchase_time":
        source, _ = _source(quotes[0], history)
        return None if _UNCERTAIN.search(source) else _purchase_time(quotes[0])
    return None


def _text(value: str) -> str:
    return " ".join(value.casefold().replace("ё", "е").split()).rstrip(" .!;")


def _furniture(value: str) -> str | None:
    value = _text(value).replace("–", "-").replace("—", "-")
    if _UNCERTAIN.search(value):
        return None
    # A sofa bed is still a sofa, rather than a sofa plus another furniture item.
    value = re.sub(r"\bдиван[а-я]*[- ]кроват[а-я]*\b", "диван", value)
    variants = {
        "диван угловой": r"\bуглов[а-я]*\b|\b[глl][- ]?образн[а-я]*\b",
        "диван прямой": r"\bпрям(?:ой|ые|ого|ому|ым|ом|ых|ыми|ая|ую)\b",
        "диван п-образный": r"\b[пpu][- ]?образн[а-я]*\b",
        "диван модульный": r"\bмодульн[а-я]*\b",
    }
    categories = {name for name, pattern in variants.items() if re.search(pattern, value)}
    sofa = bool(categories or re.search(r"\bдиван[а-я]*\b", value))
    other = bool(
        re.search(
            r"\b(?:другое|друг(?:ая|ую|ой) мебель|кресл[а-я]*|кроват[а-я]*|"
            r"стол(?:а|ы|ов|ик[а-я]*)?|шкаф[а-я]*|комод[а-я]*|кухн[а-я]*)\b",
            value,
        )
    )
    if len(categories) > 1 or (sofa and other):
        return None
    if categories:
        return categories.pop()
    return "диван" if sofa else "другое" if other else None


def _source(
    quote: str, history: list[dict[str, str]], *, dimensions: bool = False
) -> tuple[str, str]:
    """Use the latest matching incoming occurrence and its preceding assistant turn."""
    for index in range(len(history) - 1, -1, -1):
        item = history[index]
        if item["direction"] == "incoming" and quote.casefold() in item["text"].casefold():
            question = next(
                (
                    turn["text"]
                    for turn in reversed(history[:index])
                    if turn["direction"] == "outgoing"
                ),
                "",
            )
            return _quote_context(quote, _text(item["text"]), dimensions=dimensions), _text(
                question
            )
    return "", ""


def _quote_context(quote: str, source: str, *, dimensions: bool = False) -> str:
    """Keep the quoted clause, including adjacent qualifiers, units and currency."""
    start = source.rfind(_text(quote))
    end = start + len(_text(quote))
    left, right = 0, len(source)
    boundaries = r";|,(?![0-9])|\s+(?:и|а|но|также)\s+"
    if dimensions:
        boundaries += r"|[.!?](?![0-9])"
    for boundary in re.finditer(boundaries, source):
        if (
            dimensions
            and boundary.group().strip() in {",", "и"}
            and re.search(rf"\b{_AXIS}\s*$", source[: boundary.start()])
            and re.match(rf"\s*{_AXIS}\b", source[boundary.end() :])
        ):
            # "длина и глубина 240" does not establish a single axis.
            continue
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.start() >= end:
            right = boundary.start()
            break
    return source[left:right].strip()


def _complete_quote(quote: str, source: str) -> bool:
    """A substring of a word or number cannot establish its own field value."""
    quote = _text(quote)
    if not quote:
        return False
    start = source.rfind(quote)
    before, after = source[:start], source[start + len(quote) :]
    if before and (
        (before[-1].isalpha() and quote[0].isalpha())
        or (before[-1].isdigit() and quote[0].isdigit())
    ):
        return False
    if after and (
        (after[0].isalpha() and quote[-1].isalpha()) or (after[0].isdigit() and quote[-1].isdigit())
    ):
        return False
    if quote[0].isdigit() and re.search(r"[0-9][., ]$", before):
        return False
    if quote[0].isdigit() and re.search(r"(?:[-−]\s*|[.,])$", before):
        return False
    return not (quote[-1].isdigit() and re.match(r"(?:[.,][0-9]| [0-9]{3}\b)", after))


def _axis(value: str) -> str | None:
    axes = {
        "length" if match.group().startswith("длин") else "depth"
        for match in re.finditer(rf"\b{_AXIS}\b", value)
    }
    return axes.pop() if len(axes) == 1 else None


def _centimeters(number: str, unit: str | None) -> Decimal:
    # The input length bounds precision, including inputs longer than 28 digits.
    with localcontext() as context:
        context.prec = max(28, len(number) + 2)
        value = Decimal(number.replace(",", "."))
        return value / Decimal(10) if unit and unit.startswith(("мм", "милли")) else value


def _decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    return (text.rstrip("0").rstrip(".") if "." in text else text).replace(".", ",")


def _dimension_quote(quote: str, history: list[dict[str, str]]) -> dict[str, Decimal] | None:
    value = _text(quote)
    source, question = _source(quote, history, dimensions=True)
    if _UNCERTAIN.search(source) or re.search(rf"\b{_AXIS}\s*(?:и|,)\s*{_AXIS}\b", source):
        return None
    # A model may leave the unit just outside an otherwise complete numeric quote.
    start = source.rfind(_text(quote))
    suffix = re.match(rf"\s*(?P<unit>{_UNIT})\b", source[start + len(_text(quote)) :])
    suffix_unit = suffix["unit"] if suffix else None
    # Only overall length/depth are supported, never height or sleeping area.
    value = re.sub(r"^перемерил(?:а)?\s*,\s*", "", value)
    value = re.sub(r"^(?:(?:размеры?|габариты|диван|нужен|нужны|теперь)\s*:?\s*)+", "", value)
    pair = _PAIR.fullmatch(value)
    if pair:
        first_unit = pair["unit1"] or pair["unit2"] or suffix_unit
        second_unit = pair["unit2"] or suffix_unit or pair["unit1"]
        return {
            "length": _centimeters(pair["first"], first_unit),
            "depth": _centimeters(pair["second"], second_unit),
        }
    parts = re.split(r"\s*(?:;|,(?![0-9])|\bи\b)\s*", value)
    axes: dict[str, Decimal] = {}
    for part in parts:
        match = _LABELED.fullmatch(part) or _REVERSED_LABEL.fullmatch(part)
        if not match:
            break
        axis = _axis(match["axis"])
        number = _centimeters(match["number"], match["unit"] or suffix_unit)
        if axis in axes and axes[axis] != number:
            return None
        axes[axis] = number
    else:
        return axes
    single = re.fullmatch(_MEASURE, value)
    if not single:
        return None
    axis = _axis(source)
    if axis is None and not re.search(rf"\b{_AXIS}\b", source) and "?" in question:
        axis = _axis(question)
    if axis is None:
        return None
    unit = single["unit"] or suffix_unit
    return {axis: _centimeters(single["number"], unit)}


def _dimensions(
    quotes: list[str], history: list[dict[str, str]], previous: str | None
) -> str | None:
    updated: dict[str, Decimal] = {}
    for quote in quotes:
        axes = _dimension_quote(quote, history)
        if not axes or any(
            axis in updated and updated[axis] != value for axis, value in axes.items()
        ):
            return None
        updated.update(axes)
    known = (
        re.fullmatch(rf"(?P<first>{_NUMBER}) х (?P<second>{_NUMBER})", previous)
        if previous
        else None
    )
    if previous and known is None and len(updated) < 2:
        # A noncanonical Legacy value cannot be merged without guessing its axes.
        return None
    result = {"length": Decimal(0), "depth": Decimal(0)}
    if known:
        result.update(length=Decimal(known["first"].replace(",", ".")))
        result.update(depth=Decimal(known["second"].replace(",", ".")))
    result.update(updated)
    return f"{_decimal_text(result['length'])} х {_decimal_text(result['depth'])}"


_FOREIGN_CURRENCY = re.compile(
    r"\b(?:(?!byn\b)[a-z]{3}|доллар[а-я]*|евро|российск[а-я]*|рос\.? руб[а-я]*)\b|[$€₽£¥]"
)
_BYN = r"(?:byn|br|бел\.?\s*руб\.?|белорусск[а-я]*\s+рубл[а-я]*|рубл[а-я]*|руб\.?|р\.?)"


def _budget(quote: str, source: str) -> str | None:
    value = _text(quote)
    if _UNCERTAIN.search(source) or _FOREIGN_CURRENCY.search(source):
        return None
    value = re.sub(r"^(?:бюджет\s*[:=]?\s*)", "", value)
    value = re.sub(rf"\s*\b{_BYN}$", "", value).strip()
    # Spaces and repeated grouped punctuation are unambiguous thousands separators.
    if re.fullmatch(r"[0-9]{1,3}(?: [0-9]{3})+(?:[.,][0-9]+)?", value):
        value = value.replace(" ", "")
    elif re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3}){2,}(?:\.[0-9]+)?", value):
        value = value.replace(",", "")
    elif re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{3}){2,}(?:,[0-9]+)?", value):
        value = value.replace(".", "")
    elif re.fullmatch(r"[0-9]{1,3}[.,][0-9]{3}", value):
        return None
    if not re.fullmatch(_NUMBER, value):
        return None
    amount = Decimal(value.replace(",", "."))
    if amount <= 0:
        return None
    # Fixed point preserves an explicitly supplied fractional part, including zeros.
    return f"{format(amount, 'f').replace('.', ',')} BYN"


_COUNTS = {
    "один": 1,
    "одна": 1,
    "одну": 1,
    "две": 2,
    "два": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
}
_TIME_UNIT = r"(?:день|дня|дней|недел[яюьи]|недель|месяц(?:а|ев)?|мес\.?|год(?:а)?|лет)"


def _purchase_time(quote: str) -> str | None:
    value = re.sub(r"^(?:через|в течение)\s+", "", _text(quote))
    if value == "полгода":
        return "6 мес"
    match = re.fullmatch(
        rf"(?:(?P<count>[0-9]+|{'|'.join(_COUNTS)})\s+)?(?P<unit>{_TIME_UNIT})", value
    )
    if not match:
        return None
    count_text, unit = match["count"], match["unit"]
    if count_text is None:
        if unit not in {"день", "неделя", "неделю", "месяц", "год"}:
            return None
        count = 1
    else:
        count = (
            int(count_text)
            if count_text.isascii() and count_text.isdigit()
            else _COUNTS[count_text]
        )
    if unit.startswith("недел"):
        return f"{count * 7} дней"
    if unit.startswith(("год", "лет")):
        return f"{count * 12} мес"
    return f"{count} {'мес' if unit.startswith('мес') else 'дней'}"
