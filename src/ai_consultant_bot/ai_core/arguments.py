"""Strict ID-only tool arguments, including rejection of duplicate JSON keys."""

import json


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate argument")
        result[key] = value
    return result


def parse_arguments(arguments: str) -> dict:
    try:
        data = json.loads(arguments, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ValueError("Invalid tool arguments") from None
    if not isinstance(data, dict):
        raise ValueError("Invalid tool arguments")
    return data


def validate_arguments(arguments: str, expected: dict[str, str]) -> None:
    if parse_arguments(arguments) != expected:
        raise ValueError("Invalid tool arguments")
