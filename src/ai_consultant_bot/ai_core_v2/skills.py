"""Fixed skill registry: model arguments can never become filesystem paths."""

import json
from importlib.resources import files

SKILL_ID = "online-communication"
SKILL_DESCRIPTION = (
    "Правила ответа на клиентский вопрос в переписке, включая уточнение неоднозначного запроса."
)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": f"Загрузить навык {SKILL_ID}: {SKILL_DESCRIPTION}",
            "parameters": {
                "type": "object",
                "properties": {"skill_id": {"type": "string", "enum": [SKILL_ID]}},
                "required": ["skill_id"],
                "additionalProperties": False,
            },
        },
    }
]


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate argument")
        result[key] = value
    return result


def validate_skill_arguments(arguments: str) -> None:
    try:
        data = json.loads(arguments, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        raise ValueError("Invalid skill arguments") from None
    if not isinstance(data, dict) or data != {"skill_id": SKILL_ID}:
        raise ValueError("Invalid skill arguments")


def load_skill() -> str:
    return (
        files("ai_consultant_bot.ai_core_v2")
        .joinpath("skills", SKILL_ID, "SKILL.md")
        .read_text(encoding="utf-8")
    )
