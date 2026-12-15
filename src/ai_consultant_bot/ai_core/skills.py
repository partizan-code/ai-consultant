"""Fixed skill registry: model arguments can never become filesystem paths."""

from importlib.resources import files

from ai_consultant_bot.ai_core.arguments import validate_arguments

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


def validate_skill_arguments(arguments: str) -> None:
    validate_arguments(arguments, {"skill_id": SKILL_ID})


def load_skill() -> str:
    return (
        files("ai_consultant_bot.ai_core")
        .joinpath("skills", SKILL_ID, "SKILL.md")
        .read_text(encoding="utf-8")
    )
