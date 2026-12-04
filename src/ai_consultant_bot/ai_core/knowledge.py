"""Local lexical retrieval from existing knowledge snapshots, without generation."""

import re
from collections import Counter
from collections.abc import Callable, Iterator
from hashlib import sha256
from math import log
from unicodedata import normalize

from ai_consultant_bot.ai_core.contracts import (
    AgentRequest,
    AgentResult,
    AgentStatus,
    Evidence,
    KnowledgeOutput,
)
from ai_consultant_bot.knowledge import KnowledgeDocument

MAX_RESULTS = 4
MAX_FRAGMENT_CHARS = 1000
STOP_WORDS = frozenset(
    "как какой какая какие сколько где когда можно есть мне меня вас ваш ваша ваши "
    "это что для или при про под над без после пожалуйста расскажите узнать вы нам "
    "the what where when how can you your about does with have please".split()
)
TOPICS = (
    ("достав", "delivery"),
    ("оплат", "платеж", "платит", "payment"),
    ("рассроч", "installment"),
    ("кредит", "credit"),
    ("гарант", "warranty"),
    ("адрес", "address", "находит", "располож"),
    ("работ", "откры", "закры", "hours"),
    ("уход", "ухаж", "care"),
    ("чист", "clean"),
    ("сборк", "assembly"),
)


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", normalize("NFKC", text).casefold().replace("ё", "е")))


def terms(text: str) -> set[str]:
    result = set()
    text = normalized(text)
    if re.search(r"\bгде вы\b|\bкак (?:к вам )?добраться\b", text):
        result.add("адрес")
    for word in text.split():
        if word in STOP_WORDS or len(word) < 3:
            continue
        topic = next((group[0] for group in TOPICS if word.startswith(group)), None)
        if topic is not None:
            result.add(topic)
            continue
        # A small deterministic suffix heuristic, not a morphological model.
        word = re.sub(
            r"(?:иями|ами|ого|ему|ому|ыми|ими|ах|ях|ов|ев|ой|ый|ий|ая|яя|ое|ее|ие|ые|ия|ии|ию|а|я|ы|и|у|ю|е|о)$",
            "",
            word,
        )
        if len(word) >= 3:
            result.add(word)
    return result


def fragments(document: KnowledgeDocument, limit: int) -> Iterator[tuple[str, str]]:
    """Keep Markdown headings with bounded original text, without crossing sections."""
    heading = ""
    buffer = ""
    for line in document.text.splitlines(keepends=True):
        if re.match(r"^#{1,6}\s+", line):
            if buffer.strip():
                yield heading, (heading + buffer).strip()
            heading = line[: limit // 3].rstrip() + "\n"
            buffer = ""
            continue
        available = limit - len(heading)
        while line:
            room = available - len(buffer)
            if len(line) <= room:
                buffer += line
                break
            if buffer.strip():
                yield heading, (heading + buffer).strip()
                buffer = ""
                continue
            piece, line = line[:available], line[available:]
            if piece.strip():
                yield heading, (heading + piece).strip()
    if buffer.strip():
        yield heading, (heading + buffer).strip()


def search_knowledge(
    query: str,
    documents: tuple[KnowledgeDocument, ...],
    *,
    max_results: int = MAX_RESULTS,
    max_fragment_chars: int = MAX_FRAGMENT_CHARS,
) -> KnowledgeOutput:
    if max_results < 1 or max_fragment_chars < 32:
        raise ValueError("Invalid retrieval limits")
    wanted = terms(query)
    if not wanted:
        return KnowledgeOutput()
    candidates = [
        (document.source, heading, text, terms(text))
        for document in documents
        for heading, text in fragments(document, max_fragment_chars)
    ]
    frequency = Counter(term for *_, words in candidates for term in words)
    ranked = []
    phrase = normalized(query)
    for index, (source, heading, text, words) in enumerate(candidates):
        matches = wanted & words
        if not matches:
            continue
        score = sum(1 + log((len(candidates) + 1) / (frequency[word] + 1)) for word in matches)
        score += len(matches & terms(heading)) * 2
        score += 3 if phrase and phrase in normalized(text) else 0
        score *= len(matches) / len(wanted)
        evidence_id = "kb_" + sha256((source + "\0" + text).encode()).hexdigest()[:20]
        ranked.append((score, index, Evidence(evidence_id, source, text, score)))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected: dict[str, Evidence] = {}
    for _, _, item in ranked:
        selected.setdefault(item.evidence_id, item)
        if len(selected) == max_results:
            break
    return KnowledgeOutput(tuple(selected.values()))


class KnowledgeSpecialist:
    def __init__(
        self,
        search: Callable[[str, tuple[KnowledgeDocument, ...]], KnowledgeOutput] = search_knowledge,
    ) -> None:
        self._search = search

    async def execute(self, request: AgentRequest) -> AgentResult:
        return AgentResult(
            AgentStatus.SUCCESS, self._search(request.message, request.business.knowledge)
        )
