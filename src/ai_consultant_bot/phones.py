"""Local phone parsing and formatting; no ownership checks or network requests."""

import phonenumbers


def parse_phone(raw: str, *, source: str | None = None) -> phonenumbers.PhoneNumber | None:
    """Use BY for national input; an explicit international code takes precedence."""
    try:
        number = phonenumbers.parse(raw, region="BY")
    except phonenumbers.NumberParseException:
        # Neither the input nor parser exception may enter logs or diagnostics.
        return None
    if source is not None and not number.extension:
        # A model may quote only the main number. Keep an extension found at that
        # occurrence in the customer's text so normalization cannot discard it.
        quote_start = source.casefold().rfind(raw.casefold())
        quote_end = quote_start + len(raw)
        for match in phonenumbers.PhoneNumberMatcher(source, "BY"):
            if (
                quote_start >= 0
                and match.start < quote_end
                and quote_start < match.end
                and match.number.extension
                and phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)
                == phonenumbers.format_number(match.number, phonenumbers.PhoneNumberFormat.E164)
            ):
                return match.number
    return number


def is_valid_phone(number: phonenumbers.PhoneNumber | None) -> bool:
    return number is not None and phonenumbers.is_valid_number(number)


def normalize_phone(number: phonenumbers.PhoneNumber | None) -> str | None:
    """E.164 has no extension; reject it rather than silently losing contact data."""
    if not is_valid_phone(number) or number.extension:
        return None
    return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.E164)


def format_phone(raw: str | None) -> str | None:
    """Display valid contacts internationally; preserve unparseable legacy values."""
    if raw is None:
        return None
    number = parse_phone(raw)
    if not is_valid_phone(number):
        return raw
    return phonenumbers.format_number(number, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
