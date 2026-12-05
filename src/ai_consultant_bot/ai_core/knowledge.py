"""Local lexical retrieval from existing knowledge snapshots, without generation."""

import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from hashlib import sha256
from math import log
from typing import Protocol
from unicodedata import normalize

from ai_consultant_bot.ai_core.contracts import (
    AgentError,
    AgentRequest,
    AgentResult,
    AgentStatus,
    Evidence,
    KnowledgeOutput,
)
from ai_consultant_bot.ai_core.query_planner import KnowledgeQueryPlanner
from ai_consultant_bot.ai_core.routing import SUPPORT_PLAN, valid_decision
from ai_consultant_bot.knowledge import KnowledgeDocument

MAX_RESULTS = 4
MAX_FRAGMENT_CHARS = 1000


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", normalize("NFKC", text).casefold().replace("ё", "е")))


def terms(text: str) -> set[str]:
    # Language-independent lexical prefixes tolerate inflections. No intent/synonym mapping.
    return {word[:5] for word in normalized(text).split() if len(word) >= 3}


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
    query: str | Sequence[str],
    documents: tuple[KnowledgeDocument, ...],
    *,
    max_results: int = MAX_RESULTS,
    max_fragment_chars: int = MAX_FRAGMENT_CHARS,
) -> KnowledgeOutput:
    if max_results < 1 or max_fragment_chars < 32:
        raise ValueError("Invalid retrieval limits")
    queries = (query,) if isinstance(query, str) else tuple(query)
    planned = [(terms(item), normalized(item)) for item in queries if terms(item)]
    if not planned:
        return KnowledgeOutput()
    candidates = [
        (document.source, heading, text, terms(text))
        for document in documents
        for heading, text in fragments(document, max_fragment_chars)
    ]
    frequency = Counter(term for *_, words in candidates for term in words)
    ranked = []
    for index, (source, heading, text, words) in enumerate(candidates):
        scores = []
        for wanted, phrase in planned:
            matches = wanted & words
            if not matches:
                continue
            score = sum(1 + log((len(candidates) + 1) / (frequency[word] + 1)) for word in matches)
            score += len(matches & terms(heading)) * 2
            score += 3 if phrase and phrase in normalized(text) else 0
            scores.append(score * len(matches) / len(wanted))
        if not scores:
            continue
        score = max(scores)
        evidence_id = "kb_" + sha256((source + "\0" + text).encode()).hexdigest()[:20]
        ranked.append((score, index, Evidence(evidence_id, source, text, score)))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected: dict[str, Evidence] = {}
    for _, _, item in ranked:
        selected.setdefault(item.evidence_id, item)
        if len(selected) == max_results:
            break
    return KnowledgeOutput(tuple(selected.values()))


class KnowledgeRetriever(Protocol):
    def retrieve(
        self, queries: tuple[str, ...], documents: tuple[KnowledgeDocument, ...]
    ) -> KnowledgeOutput: ...


class LocalKnowledgeRetriever:
    def retrieve(
        self, queries: tuple[str, ...], documents: tuple[KnowledgeDocument, ...]
    ) -> KnowledgeOutput:
        return search_knowledge(queries, documents)


class KnowledgeSpecialist:
    def __init__(
        self,
        retriever: KnowledgeRetriever | None = None,
        *,
        planner: KnowledgeQueryPlanner | None = None,
    ) -> None:
        self._retriever = retriever if retriever is not None else LocalKnowledgeRetriever()
        self._planner = planner

    async def execute(self, request: AgentRequest) -> AgentResult:
        decision = request.routing_decision
        if not valid_decision(decision) or decision.workflow_id != SUPPORT_PLAN.workflow_id:
            return AgentResult(
                AgentStatus.FAILED, error=AgentError("ai_core", "missing_routing_decision")
            )
        received = False
        planner_status = None
        queries = decision.knowledge_queries
        if self._planner is not None:
            plan = await self._planner.plan(request)
            queries, received = plan.queries, plan.completion_received
            planner_status = plan.status
        elif not queries:
            queries = (request.message,)
        return AgentResult(
            AgentStatus.SUCCESS,
            replace(
                self._retriever.retrieve(queries, request.business.knowledge),
                query_planner_status=planner_status,
            ),
            completion_received=received,
        )
