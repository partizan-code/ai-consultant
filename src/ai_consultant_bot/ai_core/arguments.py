"""Strict ID-only tool arguments, including rejection of duplicate JSON keys."""

import json


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate argument")
        result[key] = value
    return result


def validate_arguments(arguments: str, expected: dict[str, str]) -> None:
    try:
        data = json.loads(arguments, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ValueError("Invalid tool arguments") from None
    if not isinstance(data, dict) or data != expected:
        raise ValueError("Invalid tool arguments")
