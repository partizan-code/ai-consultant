"""Packaged skill registry: model IDs only select already registered resources."""

import re
from dataclasses import dataclass, field
from importlib.resources import files
from importlib.resources.abc import Traversable

from ai_consultant_bot.ai_core.arguments import parse_arguments

SKILL_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    resource: Traversable = field(repr=False)


def discover_skills(root: Traversable) -> dict[str, Skill]:
    """Read only the two plain frontmatter fields; no YAML or Markdown execution."""
    registry = {}
    for directory in sorted(root.iterdir(), key=lambda item: item.name):
        if not SKILL_NAME.fullmatch(directory.name) or not directory.is_dir():
            continue
        resource = directory.joinpath("SKILL.md")
        try:
            lines = resource.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        if not lines or lines[0] != "---":
            continue
        metadata = {}
        for line in lines[1:]:
            if line == "---":
                break
            key, separator, value = line.partition(":")
            if not separator or key not in {"name", "description"} or key in metadata:
                metadata = {}
                break
            metadata[key] = value.strip()
        else:
            continue
        if (
            set(metadata) != {"name", "description"}
            or metadata["name"] != directory.name
            or not metadata["description"]
        ):
            continue
        registry[directory.name] = Skill(directory.name, metadata["description"], resource)
    return registry


SKILLS = discover_skills(files("ai_consultant_bot.ai_core").joinpath("skills"))


def skill_catalog() -> list[dict[str, str]]:
    return [{"skill_id": skill.name, "description": skill.description} for skill in SKILLS.values()]


def skill_tools() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "load_skill",
                "description": "Загрузить навык из доступного каталога по его точному ID.",
                "parameters": {
                    "type": "object",
                    "properties": {"skill_id": {"type": "string", "enum": list(SKILLS)}},
                    "required": ["skill_id"],
                    "additionalProperties": False,
                },
            },
        }
    ]


def validate_skill_arguments(arguments: str) -> str:
    data = parse_arguments(arguments)
    if (
        set(data) != {"skill_id"}
        or not isinstance(data["skill_id"], str)
        or data["skill_id"] not in SKILLS
    ):
        raise ValueError("Invalid skill arguments")
    return data["skill_id"]


def load_skill(skill_id: str = "online-communication") -> str:
    # Never join a resource path using model input, even after validation.
    return SKILLS[skill_id].resource.read_text(encoding="utf-8")
