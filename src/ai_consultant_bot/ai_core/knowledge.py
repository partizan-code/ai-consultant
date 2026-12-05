"""Local lexical retrieval from existing knowledge snapshots, without generation."""

import re
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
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
from ai_consultant_bot.ai_core.sandbox_diagnostics import RetrievalDiagnostics
from ai_consultant_bot.knowledge import KnowledgeDocument

MAX_RESULTS = 4
MAX_FRAGMENT_CHARS = 1000
# Function words should not give incidental prose more weight than a section title.
STOP_WORDS = frozenset(
    "как какие какой какая сколько стоит будет уже пока еще это этот этой того "
    "для что где когда без или при есть мне меня вас ваш вы и в на по с а не ли".split()
)


def normalized(text: str) -> str:
    return " ".join(re.findall(r"\w+", normalize("NFKC", text).casefold().replace("ё", "е")))


def terms(text: str) -> set[str]:
    # Language-independent lexical prefixes tolerate inflections. No intent/synonym mapping.
    return {
        word[:5] for word in normalized(text).split() if len(word) >= 3 and word not in STOP_WORDS
    }


def fragments(document: KnowledgeDocument, limit: int) -> Iterator[tuple[str, str]]:
    """Keep Markdown headings with bounded original text, without crossing sections."""
    heading = ""
    headings: list[tuple[int, str]] = []
    buffer = ""
    for line in document.text.splitlines(keepends=True):
        if match := re.match(r"^(#{1,6})\s+", line):
            if buffer.strip():
                yield heading, (heading + buffer).strip()
            level = len(match[1])
            headings = [(depth, title) for depth, title in headings if depth < level]
            headings.append((level, line.rstrip()))
            # Keep section ancestry, but do not repeat the document title everywhere.
            path = [title for depth, title in headings if depth > 1 or level == 1]
            heading = "\n".join(path)[: limit // 3].rstrip() + "\n"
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
    weights = {
        word: 1 + log((len(candidates) + 1) / (frequency[word] + 1))
        for wanted, _ in planned
        for word in wanted
    }
    rankings: list[list[tuple[float, int, str, str]]] = [[] for _ in planned]
    for index, (source, heading, text, words) in enumerate(candidates):
        heading_words = terms(heading)
        occurrences = Counter(
            word[:5]
            for word in normalized(text).split()
            if len(word) >= 3 and word not in STOP_WORDS
        )
        leaf_words = [
            word
            for word in normalized(heading.splitlines()[-1] if heading else "").split()
            if len(word) >= 3 and word not in STOP_WORDS
        ]
        for query_index, (wanted, phrase) in enumerate(planned):
            matches = wanted & words
            if not matches:
                continue
            matched_weight = sum(weights[word] for word in matches)
            # Prefer a focused matching heading over a long FAQ question mentioning
            # the same words. IDF and weighted coverage still reward specific facts.
            score = (
                sum(weights[word] * (1 + log(occurrences[word])) for word in matches)
                * (matched_weight / sum(weights[word] for word in wanted)) ** 0.5
            )
            score += (
                4
                * sum(weights[word] for word in matches & heading_words)
                / max(1, len(heading_words))
            )
            if leaf_words and leaf_words[0][:5] in matches:
                score += 6 * weights[leaf_words[0][:5]] / max(1, len(heading_words))
            score += 3 if phrase and phrase in normalized(text) else 0
            rankings[query_index].append((score, index, source, text))
    for ranking in rankings:
        ranking.sort(key=lambda item: (-item[0], item[1]))
    selected: dict[str, Evidence] = {}
    # Give each independent query its best remaining result before filling the
    # budget. A high-scoring topic must not crowd out the procedure/contact query.
    positions = [0] * len(rankings)
    while len(selected) < max_results:
        added = False
        for query_index, ranking in enumerate(rankings):
            while positions[query_index] < len(ranking):
                score, _, source, text = ranking[positions[query_index]]
                positions[query_index] += 1
                evidence_id = "kb_" + sha256((source + "\0" + text).encode()).hexdigest()[:20]
                if evidence_id not in selected:
                    selected[evidence_id] = Evidence(evidence_id, source, text, score)
                    added = True
                    break
            if len(selected) == max_results:
                break
        if not added:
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
        diagnostics_sink: Callable[[RetrievalDiagnostics], None] | None = None,
    ) -> None:
        self._retriever = retriever if retriever is not None else LocalKnowledgeRetriever()
        self._planner = planner
        self._diagnostics_sink = diagnostics_sink

    async def execute(self, request: AgentRequest) -> AgentResult:
        decision = request.routing_decision
        if not valid_decision(decision) or decision.workflow_id != SUPPORT_PLAN.workflow_id:
            return AgentResult(
                AgentStatus.FAILED, error=AgentError("ai_core", "missing_routing_decision")
            )
        received = False
        usage = None
        planner_status = None
        queries = decision.knowledge_queries
        if self._planner is not None:
            plan = await self._planner.plan(request)
            queries, received = plan.queries, plan.completion_received
            planner_status = plan.status
            usage = plan.usage
        elif not queries:
            queries = (request.message,)
        output = replace(
            self._retriever.retrieve(queries, request.business.knowledge),
            query_planner_status=planner_status,
        )
        if self._diagnostics_sink is not None:
            self._diagnostics_sink(RetrievalDiagnostics(queries, planner_status, output.evidence))
        return AgentResult(AgentStatus.SUCCESS, output, completion_received=received, usage=usage)
