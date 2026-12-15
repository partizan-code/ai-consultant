"""One optional startup snapshot; tool IDs never become paths or URLs."""

import json
from dataclasses import dataclass, field

from loguru import logger

from ai_consultant_bot.config import Settings

DOCUMENT_ID = "delivery-by"
DOCUMENT_TITLE = "Доставка диванов по Беларуси"
DOCUMENT_DESCRIPTION = (
    "География и тарифы доставки диванов LEX’S по Беларуси, согласование даты, занос и сборка."
)
DOCUMENT_REGION = "BY"
DOCUMENT_MAX_CHARS = 4_000
READ_KNOWLEDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_knowledge",
        "description": "Прочитать доступный документ об условиях доставки по его точному ID.",
        "parameters": {
            "type": "object",
            "properties": {"document_id": {"type": "string", "enum": [DOCUMENT_ID]}},
            "required": ["document_id"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class V2KnowledgeDocument:
    text: str = field(repr=False)

    def card(self) -> dict[str, str]:
        return {
            "document_id": DOCUMENT_ID,
            "title": DOCUMENT_TITLE,
            "description": DOCUMENT_DESCRIPTION,
            "region": DOCUMENT_REGION,
        }

    def tool_result(self) -> str:
        return json.dumps(
            {"document_id": DOCUMENT_ID, "region": DOCUMENT_REGION, "body": self.text},
            ensure_ascii=False,
        )


def load_knowledge(settings: Settings) -> V2KnowledgeDocument | None:
    """Load an explicitly configured optional snapshot without exposing source errors."""
    path = settings.v2_knowledge_file
    if path is None:
        return None
    reason = "unreadable"
    try:
        if path.suffix.casefold() != ".md":
            reason = "not_markdown"
        elif path.resolve().is_relative_to(settings.knowledge_base_path.resolve()):
            reason = "inside_shared_knowledge"
        elif not path.is_file():
            reason = "not_a_file"
        else:
            with path.open("rb") as stream:
                raw = stream.read(settings.knowledge_file_max_bytes + 1)
            if len(raw) > settings.knowledge_file_max_bytes:
                reason = "byte_limit_exceeded"
            else:
                text = raw.decode("utf-8-sig")
                if len(text) > DOCUMENT_MAX_CHARS:
                    reason = "character_limit_exceeded"
                elif not text.strip():
                    reason = "empty_document"
                else:
                    return V2KnowledgeDocument(text)
    except UnicodeError:
        reason = "invalid_utf8"
    except (OSError, ValueError, RuntimeError):
        # Never log exception strings: they may contain the local path or source text.
        pass
    logger.warning("Источник V2 {} недоступен: {}", DOCUMENT_ID, reason)
    return None
