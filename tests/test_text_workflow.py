"""Sequential text specialists on synthetic documents and mocked HTTP only."""

import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx
import pytest

from ai_consultant_bot.ai_core.contracts import (
    AgentError,
    AgentResult,
    AgentStatus,
    Evidence,
    KnowledgeOutput,
    QueryPlannerStatus,
    RoutingDecision,
    StepResult,
    SupportKind,
    SupportOutput,
    WorkflowPlan,
    WorkflowStep,
    valid_request,
    valid_result,
)
from ai_consultant_bot.ai_core.decision import DecisionRouter
from ai_consultant_bot.ai_core.knowledge import (
    MAX_FRAGMENT_CHARS,
    MAX_RESULTS,
    KnowledgeSpecialist,
    search_knowledge,
)
from ai_consultant_bot.ai_core.legacy import build_legacy_request, create_orchestrator
from ai_consultant_bot.ai_core.orchestrator import MainOrchestrator
from ai_consultant_bot.ai_core.registry import AgentRegistry
from ai_consultant_bot.ai_core.responses import ResponseComposer, ResponseValidator
from ai_consultant_bot.ai_core.routing import (
    KNOWLEDGE,
    LEGACY_CONSULTATION,
    LEGACY_PLAN,
    SUPPORT,
    SUPPORT_PLAN,
    TextWorkflowRouter,
)
from ai_consultant_bot.ai_core.runtime import AgentRuntime
from ai_consultant_bot.ai_core.support import (
    DEFAULT_SUPPORT_SYSTEM_PROMPT,
    SupportSpecialist,
    build_support_prompt,
    parse_support,
)
from ai_consultant_bot.ai_core.text_workflow import create_text_orchestrator
from ai_consultant_bot.api_http import APIError
from ai_consultant_bot.config import Settings
from ai_consultant_bot.knowledge import KnowledgeDocument
from ai_consultant_bot.model_sandbox import ModelDialogue
from ai_consultant_bot.model_usage import ModelUsage
from ai_consultant_bot.openrouter import CompletionResult, OpenRouterClient
from ai_consultant_bot.storage import Lead
from tests.decision_fixtures import (
    decision_completion,
    decision_data,
    decision_response_data,
    is_decision,
    is_query_planner,
    planner_completion,
)
from tests.delivery_fixtures import DATE_QUERIES, DELIVERY_CASES, DELIVERY_DOCUMENTS, TARIFF_REPLY

DOCUMENTS = (
    KnowledgeDocument("company.md", "## О компании\nКомпания основана в 2004 году.\n"),
    KnowledgeDocument(
        "service.md",
        "## Доставка\nДоставка согласовывается отдельно.\n"
        "## Гарантия\nГарантия определяется договором.\n"
        "## Оплата\nУсловия оплаты согласовываются при оформлении.\n",
    ),
)


def request_data(text="Какие условия доставки?", **overrides):
    return build_legacy_request(
        history=[{"direction": "incoming", "text": text}],
        lead=Lead(city="Синтетический город"),
        post={},
        source_type="message",
        model="chosen/model",
        knowledge=DOCUMENTS,
        conversation_id="conversation-1",
        session_id="session-1",
        **overrides,
    )


class FixedSupportRouter:
    def route(self, request):
        return SUPPORT_PLAN


def support_decision(**overrides):
    data = decision_data(**overrides)
    return RoutingDecision(**{**data, "knowledge_queries": tuple(data["knowledge_queries"])})


def support_json(evidence_ids=(), *, kind="answer", reply="Условия согласовываются отдельно."):
    return json.dumps({"reply": reply, "kind": kind, "evidence_ids": list(evidence_ids)})


def completion(content):
    return httpx.Response(
        200, json={"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    )


@pytest.mark.parametrize("query", ["Какие условия доставки?", "ДОСТАВКОЙ", "доставка"])
def test_search_ranks_service_and_preserves_original_source(query):
    output = search_knowledge(query, DOCUMENTS)
    assert output.evidence[0].source == "service.md"
    assert "## Доставка" in output.evidence[0].text
    assert "согласовывается отдельно" in output.evidence[0].text
    assert output.evidence[0].relevance > 0
    assert search_knowledge(query, DOCUMENTS) == output
    assert len({item.evidence_id for item in output.evidence}) == len(output.evidence)


def test_search_limits_large_markdown_and_does_not_transfer_all_documents():
    documents = (
        KnowledgeDocument("large.md", "## Доставка\n" + "Доставка по договору.\n" * 500),
        KnowledgeDocument("other.md", "Секретный нерелевантный маркер"),
    )
    output = search_knowledge("доставка", documents, max_results=3, max_fragment_chars=120)
    assert 1 <= len(output.evidence) <= 3
    assert all(len(item.text) <= 120 and item.source == "large.md" for item in output.evidence)
    assert all(item.text.startswith("## Доставка") for item in output.evidence)
    assert sum(len(item.text) for item in output.evidence) <= 360
    assert all(item.text != documents[0].text for item in output.evidence)


@pytest.mark.parametrize("query", ["космодром", "", "как вы", "unknown-planet"])
def test_no_knowledge_is_successful_and_empty(query):
    request = replace(
        request_data(query), business=replace(request_data().business, knowledge=DOCUMENTS)
    )
    request = replace(request, routing_decision=support_decision(queries=(query,)))
    if not query:
        assert search_knowledge(query, DOCUMENTS) == KnowledgeOutput()
        return
    result = asyncio.run(KnowledgeSpecialist().execute(request))
    assert result.status is AgentStatus.SUCCESS
    assert result.output == KnowledgeOutput()
    assert not result.completion_received
    assert result.output.query_planner_status is None


@pytest.mark.parametrize("status", [*QueryPlannerStatus, None, "planned", "private-query"])
def test_knowledge_planner_metadata_accepts_only_typed_status(status):
    result = AgentResult(AgentStatus.SUCCESS, KnowledgeOutput(query_planner_status=status))
    assert valid_result(result) is (status is None or isinstance(status, QueryPlannerStatus))


def test_search_ranks_phrase_and_heading_over_incidental_words():
    documents = (
        KnowledgeDocument("mention.md", "Можно обсудить оплату и график при оформлении."),
        KnowledgeDocument("hours.md", "## Режим работы\nРежим работы: ежедневно 10–20."),
    )
    assert search_knowledge("режим работы", documents).evidence[0].source == "hours.md"


@pytest.mark.parametrize(
    "case", [item for item in DELIVERY_CASES if item.case_id != "K05"], ids=lambda c: c.case_id
)
def test_delivery_retrieval_finds_substantive_sections_for_original_and_planned_queries(case):
    for query in (case.message, case.queries):
        evidence = search_knowledge(query, DELIVERY_DOCUMENTS).evidence
        assert len(evidence) <= MAX_RESULTS
        assert all(len(item.text) <= MAX_FRAGMENT_CHARS for item in evidence)
        for section in case.used_sections:
            assert any(item.text.startswith(section + "\n") for item in evidence)
        tariffs = next(
            item for item in evidence if item.text.startswith("## Доставка по Беларуси\n")
        )
        for fact in ("3,50", "минимум 85", "55 руб.", "+375 (29) 611-84-22"):
            assert fact in tariffs.text
        if case.case_id not in ("K03", "K06"):
            assert evidence[0] == tariffs
        if case.case_id == "K03":
            procedure = next(
                item.text for item in evidence if item.text.startswith("## Оформление")
            )
            assert "Уведомление о готовности и внесение остатка оплаты" in procedure
            assert "Согласование доставки и сборки" in procedure
            assert "100% оплаты" in tariffs.text
        if case.case_id == "K06":
            assembly = next(
                item.text for item in evidence if item.text.startswith("## Занос и сборка дивана\n")
            )
            assert "Занос и сборка мягкой мебели" in assembly
            assert "выполняются вместе с доставкой\nбез отдельной платы за сборку" in assembly
            assert "Точный состав работ и особенности заноса подтверждает логистика" in assembly
            assert "Доставка по Гомелю с заносом | 125 руб." in tariffs.text


def test_independent_queries_preserve_procedure_and_contact_without_duplicate_evidence():
    documents = (
        KnowledgeDocument(
            "procedure.md", "## Оформление заказа\nУведомление о готовности и остаток оплаты."
        ),
        KnowledgeDocument(
            "contacts.md", "## Контакт логистики\nСлужба логистики: синтетический контакт."
        ),
        *(
            KnowledgeDocument(
                f"incidental-{index}.md",
                f"## Оформление заказа {index}\nГотовность и оплата заказа.",
            )
            for index in range(8)
        ),
    )
    queries = (DATE_QUERIES[0], "контакт службы логистики")
    output = search_knowledge(queries, documents, max_results=2)
    assert {item.source for item in output.evidence} == {"procedure.md", "contacts.md"}
    combined = search_knowledge((*queries, *queries), documents)
    assert len(combined.evidence) == MAX_RESULTS
    assert len({item.evidence_id for item in combined.evidence}) == MAX_RESULTS


def test_markdown_subsections_keep_parent_context_and_fragment_limits():
    document = KnowledgeDocument(
        "nested.md", "# Компания\n## Доставка\n### Тарифы\n" + "За городом по километрам.\n" * 50
    )
    output = search_knowledge("доставка тарифы", (document,), max_fragment_chars=100)
    assert output.evidence
    assert all(item.text.startswith("## Доставка\n### Тарифы\n") for item in output.evidence)
    assert all(len(item.text) <= 100 for item in output.evidence)


@pytest.mark.parametrize("case", DELIVERY_CASES, ids=lambda c: c.case_id)
def test_mocked_delivery_workflow_distinguishes_retrieval_citations_and_reply(case, tmp_path):
    from ai_consultant_bot.ai_core.diagnostics import workflow_trace
    from ai_consultant_bot.ai_core.sandbox_diagnostics import sandbox_workflow_trace

    captured, support_contexts, planner_contexts, calls = [], [], [], []

    def handler(request):
        body = json.loads(request.content)
        if is_decision(body):
            calls.append("decision")
            return decision_completion()
        if is_query_planner(body):
            calls.append("planner")
            context = json.loads(body["messages"][1]["content"])
            planner_contexts.append(context)
            if case.case_id == "K05":
                assert "доставк" in json.dumps(context, ensure_ascii=False).lower()
            # Mock output exercises transport, parsing and forwarding. It cannot
            # establish whether a live model will follow the planner instruction.
            return planner_completion(case.queries)
        calls.append("support")
        context = json.loads(body["messages"][1]["content"])
        support_contexts.append(context)
        ids = [
            next(
                item["evidence_id"]
                for item in context["evidence"]
                if item["text"].startswith(section + "\n")
            )
            for section in case.used_sections
        ]
        return completion(support_json(ids, reply=case.reply))

    async def run():
        settings = Settings(
            openrouter_api_key="synthetic-key", knowledge_base_path=tmp_path / "absent"
        )
        dialogue = ModelDialogue(settings, knowledge=DELIVERY_DOCUMENTS)
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            if case.case_id == "K05":
                # K05.1 precedes the short contextual question K05.2.
                assert (
                    await dialogue.reply("Сколько стоит доставка дивана в Минск?", client)
                    == TARIFF_REPLY
                )
            result = await dialogue.reply_result(
                case.message, client, diagnostics_sink=captured.append
            )
        assert len(captured) == 1
        retrieval = captured[0]
        assert retrieval.queries == case.queries
        assert retrieval.planner_status is QueryPlannerStatus.PLANNED
        assert retrieval.evidence == result.evidence
        assert [item.evidence_id for item in retrieval.evidence] == [
            item["evidence_id"] for item in support_contexts[-1]["evidence"]
        ]
        assert result.text == case.reply
        assert len(result.text) <= settings.consultation_reply_max_chars
        assert result.output.kind is SupportKind.ANSWER
        assert len(result.output.evidence_ids) == len(case.used_sections)
        assert set(result.output.evidence_ids) < {item.evidence_id for item in result.evidence}
        assert "+375 (29) 611-84-22" in result.text
        if case.case_id != "K03":
            for fact in ("3,50 BYN/км", "85 BYN", "55 BYN"):
                assert fact in result.text
            assert "2500" not in result.text
            assert "Итог" in result.text or "итог" in result.text
        else:
            payment = next(
                item["text"]
                for item in support_contexts[-1]["evidence"]
                if item["text"].startswith("## Оплата\n")
            )
            assert "после уведомления\nо готовности до согласования отгрузки" in payment
            assert "Доставка осуществляется после полной оплаты" in payment
            assert (
                result.text.index("После уведомления о готовности")
                < result.text.index("внесите остаток оплаты")
                < result.text.index("затем согласуйте доставку и сборку со службой логистики")
            )
            assert (
                "Отгрузка и доставка осуществляются после полной оплаты по договору." in result.text
            )
            assert "Конкретную дату подтвердит логистика." in result.text
            # Full payment qualifies delivery, without adding a date-agreement prerequisite.
            assert result.text.count("полной оплаты") == 1
        if case.case_id == "K06":
            for fact in (
                "Доставка оплачивается",
                "по Гомелю с заносом — 125 BYN",
                "за пределами Гомеля — 3,50 BYN/км, минимум 85 BYN за выезд",
                "Занос и сборка мягкой мебели выполняются вместе с доставкой "
                "без дополнительной платы за сборку.",
                "Погрузочно-разгрузочные работы при загородной доставке — отдельно, 55 BYN.",
                "точный состав работ и особенности заноса подтвердит логистика",
            ):
                assert fact in result.text
            # The surcharge belongs only to loading/unloading, not assembly.
            assert result.text.count("55 BYN") == 1
        trace = sandbox_workflow_trace(result, DELIVERY_DOCUMENTS, retrieval)
        details = trace["knowledge_support"]
        assert details["support"]["selected_evidence_ids"] == result.output.evidence_ids
        assert len(details["support"]["unused_evidence_ids"]) == len(result.evidence) - len(
            case.used_sections
        )
        assert "knowledge_support" not in workflow_trace(result, DELIVERY_DOCUMENTS)
        state = dialogue.state()
        assert all(set(item) == {"direction", "text"} for item in state["history"])
        assert "evidence_id" not in json.dumps(state)
        assert "knowledge_queries" not in json.dumps(state)
        if case.case_id == "K05":
            expected_history = [
                {"direction": "incoming", "text": "Сколько стоит доставка дивана в Минск?"},
                {"direction": "outgoing", "text": TARIFF_REPLY},
                {"direction": "incoming", "text": case.message},
            ]
            assert support_contexts[-1]["history"] == expected_history
            assert planner_contexts[-1]["history"][0] == expected_history[0]
            assert planner_contexts[-1]["message"] == case.message
            assert support_contexts[-1]["message"] == case.message
            # The irrelevant price reaches Support; no retrieval exclusion or text filter
            # is responsible for its absence in the synthetic reply.
            assert any("2500 BYN" in item["text"] for item in support_contexts[-1]["evidence"])
            assert state["history"] == [
                *expected_history,
                {"direction": "outgoing", "text": TARIFF_REPLY},
            ]
        assert calls == ["decision", "planner", "support"] * (2 if case.case_id == "K05" else 1)

    asyncio.run(run())
    assert planner_contexts[-1]["message"] == case.message


def test_support_keeps_explicit_product_price_request_and_mocked_answer():
    # Check the Support boundary directly; this does not change product routing
    # or establish whether a live model correctly resolves the changed topic.
    history = [
        {"direction": "incoming", "text": "Сколько стоит доставка дивана в Минск?"},
        {"direction": "outgoing", "text": TARIFF_REPLY},
        {"direction": "incoming", "text": "А сколько стоит сам диван?"},
    ]
    request = build_legacy_request(
        history=history,
        lead=Lead(),
        post={},
        source_type="message",
        model="chosen/model",
        knowledge=DELIVERY_DOCUMENTS,
    )
    knowledge = search_knowledge("минимальный бюджет дивана", DELIVERY_DOCUMENTS)
    price = next(
        item
        for item in knowledge.evidence
        if item.text.startswith("## Минимальный бюджет дивана\n")
    )
    request = replace(
        request,
        previous_results=(StepResult(KNOWLEDGE, AgentResult(AgentStatus.SUCCESS, knowledge)),),
    )
    payloads = []
    reply = "Диваны — от 2500 BYN."

    def handler(http_request):
        payloads.append(json.loads(http_request.content))
        return completion(support_json([price.evidence_id], reply=reply))

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            result = await SupportSpecialist(settings, client).execute(request)
        assert result.status is AgentStatus.SUCCESS
        assert result.output == SupportOutput(reply, SupportKind.ANSWER, (price.evidence_id,))
        assert result.completion_received

    asyncio.run(run())
    assert len(payloads) == 1
    context = json.loads(payloads[0]["messages"][1]["content"])
    assert context["message"] == history[-1]["text"]
    assert context["history"] == history
    assert any("2500 BYN" in item["text"] for item in context["evidence"])


def test_support_prompt_preserves_semantic_rules_and_keeps_business_facts_in_evidence():
    request = request_data()
    knowledge = search_knowledge(DATE_QUERIES, DELIVERY_DOCUMENTS)
    messages = build_support_prompt(
        request, knowledge, DEFAULT_SUPPORT_SYSTEM_PROMPT, Settings().consultation_reply_max_chars
    )
    instruction = " ".join(messages[0]["content"].split())
    # Guard the instruction sent to Support; this does not evaluate model compliance.
    for rule in (
        "Учитывай все релевантные evidence",
        "самостоятельную часть вопроса",
        "существенные факты из выбранных evidence",
        "Не пропускай важные условия",
        "Отсутствие точных данных для расчёта не означает отсутствия опубликованных условий",
        "Короткие контекстные вопросы и отсылки разрешай по истории диалога",
        "сохраняя предмет текущего разговора",
        "Явно названный клиентом новый предмет имеет приоритет",
        "не добавляй смежные коммерческие сведения без запроса клиента",
        "Не превращай ответ в каталог связанных предложений",
        "Уточняй предмет только при реальной неоднозначности",
        "сохраняй порядок действий из evidence",
        "Точно называй, что и после чего согласуется",
        "согласование доставки и сборки, согласование отгрузки и выполнение отгрузки и доставки",
        "Сохраняй связь каждого условия с тем действием",
        "Если evidence требует полной оплаты по договору до отгрузки или доставки",
        "Не переноси условие полной оплаты до доставки или отгрузки на согласование даты",
        "Включай согласование доставки, сборки или монтажа",
        "Различай доставку, занос, сборку, погрузочно-разгрузочные и дополнительные работы",
        "Не смешивай состав и стоимость этих услуг",
        "и сборка выполняются вместе с доставкой без дополнительной платы за сборку",
        "что их подтверждает логистика",
    ):
        assert rule in instruction
    context = json.loads(messages[1]["content"])
    assert context["evidence"]
    for fact in ("125", "3,50", "85", "55", "+375 (29) 611-84-22"):
        assert fact not in instruction
        assert any(fact in item["text"] for item in context["evidence"])


@pytest.mark.parametrize(
    "query, expected",
    [
        ("адрес", "address.md"),
        ("адрес салона", "address.md"),
        ("режим работы", "hours.md"),
        ("уход", "care.md"),
    ],
)
def test_search_uses_planned_lexical_terms(query, expected):
    documents = (
        KnowledgeDocument("address.md", "## Адрес\nГомель, улица Примерная."),
        KnowledgeDocument("hours.md", "## Режим работы\nЕжедневно с 10 до 20."),
        KnowledgeDocument("care.md", "## Уход\nУсловия ухода за мебелью."),
    )
    assert search_knowledge(query, documents).evidence[0].source == expected


@pytest.mark.parametrize(
    "text",
    [
        "Какие условия доставки?",
        "Сколько стоит доставка дивана?",
        "Как оплатить заказ?",
        "Есть рассрочка?",
        "Что с гарантией?",
        "Ваш адрес?",
        "Где вы находитесь?",
        "Какой режим работы?",
        "До скольки вы работаете?",
        "Как ухаживать за диваном?",
        "Расскажите о компании",
        "What are your opening hours?",
        "What is the warranty?",
    ],
)
def test_explicit_service_routes_to_knowledge_support(text):
    client = AsyncMock(spec=OpenRouterClient)
    client.decisions.return_value = decision_response_data()
    result = asyncio.run(DecisionRouter(Settings(), client).decide(request_data(text)))
    assert TextWorkflowRouter().route(result.decision) == SUPPORT_PLAN
    assert client.decisions.call_args.args[0].state["message"] == text


@pytest.mark.parametrize(
    "text",
    [
        "Здравствуйте",
        "Нужен диван",
        "Сколько стоит диван?",
        "Цена дивана и доставка?",
        "Подберите диван с доставкой",
        "Какие модели доступны в рассрочку?",
        "Доставка и выбор обивки",
        "А сколько?",
        "Да",
        "Диван для сна",
        "Какие диваны есть с доставкой?",
        "Какие у вас диваны с доставкой?",
        "Какой диван можно заказать с доставкой?",
        "Покажите диваны в рассрочку",
    ],
)
def test_ambiguous_decision_keeps_legacy_regardless_of_message_text(text):
    client = AsyncMock(spec=OpenRouterClient)
    client.decisions.return_value = decision_response_data(workflow=LEGACY_CONSULTATION)
    result = asyncio.run(DecisionRouter(Settings(), client).decide(request_data(text)))
    assert TextWorkflowRouter().route(result.decision) == LEGACY_PLAN
    assert client.decisions.call_args.args[0].state["message"] == text


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"reply": "text"},
        SupportOutput("ok", "answer", ()),
        SupportOutput("ok", SupportKind.ANSWER, ["id"]),
        SupportOutput("ok", SupportKind.ANSWER, ("id", "id")),
        KnowledgeOutput([Evidence("id", "s", "fact", 1)]),
        KnowledgeOutput((Evidence("id", "s", "fact", float("nan")),)),
        KnowledgeOutput((Evidence("id", "s", "fact", True),)),
        KnowledgeOutput((Evidence("id", "s", "fact", -1),)),
        KnowledgeOutput((Evidence("id", "s", "fact", 1), Evidence("id", "s", "fact", 1))),
    ],
)
def test_contract_rejects_untyped_or_invalid_payload(payload):
    assert not valid_result(AgentResult(AgentStatus.SUCCESS, payload))


@pytest.mark.parametrize(
    "changes",
    [
        {"session_generation": True},
        {"session_generation": -1},
        {"conversation_id": 1},
        {"previous_results": []},
    ],
)
def test_request_rejects_invalid_identity_and_previous_results(changes):
    assert not valid_request(replace(request_data(), **changes))


@pytest.mark.parametrize(
    "raw",
    [
        "not-json",
        "```json\n{}\n```",
        "[]",
        "{}",
        '{"reply":"ok","reply":"other","kind":"answer","evidence_ids":["id"]}',
        support_json(["unknown"]),
        support_json(["id", "id"]),
        support_json([]),
        support_json(["id"], kind="unknown"),
        support_json(["id"], reply=" "),
        support_json(["id"], reply="x" * 451),
        '{"reply":"ok","kind":"answer","evidence_ids":"id"}',
        '{"reply":"ok","kind":"answer","evidence_ids":[1]}',
        '{"reply":"ok","kind":"answer","evidence_ids":["id"],"lead":{}}',
    ],
)
def test_support_strict_parser_fails_closed(raw):
    knowledge = KnowledgeOutput((Evidence("id", "facts.md", "fact", 1.0),))
    with pytest.raises(APIError, match="invalid_support_response"):
        parse_support(raw, knowledge, 450)


@pytest.mark.parametrize("kind", ["clarification", "insufficient_information"])
def test_support_empty_knowledge_allows_honest_non_answer(kind):
    output = parse_support(
        support_json(kind=kind, reply="Данных недостаточно. Уточните город?"),
        KnowledgeOutput(),
        450,
    )
    assert output.kind.value == kind and output.evidence_ids == ()


def test_text_workflow_passes_bounded_evidence_and_selected_model_once():
    calls = []

    def handler(request):
        if is_query_planner(json.loads(request.content)):
            return planner_completion()
        body = json.loads(request.content)
        calls.append(body)
        if is_decision(body):
            return decision_completion()
        assert body["model"] == "chosen/model"
        context = json.loads(body["messages"][1]["content"])
        assert context["message"] == "Какие условия доставки?"
        assert context["state"]["lead"]["city"] == "Синтетический город"
        assert "knowledge" not in context
        assert all(item["source"] == "service.md" for item in context["evidence"])
        assert "Компания основана" not in body["messages"][1]["content"]
        return completion(support_json([context["evidence"][0]["evidence_id"]]))

    async def run():
        settings = Settings(openrouter_api_key="synthetic-key")
        async with OpenRouterClient(settings, transport=httpx.MockTransport(handler)) as client:
            result = await create_text_orchestrator(settings, client).run(request_data())
        assert result.agent_id == "knowledge_support"
        assert result.consultation is None
        assert result.output.kind is SupportKind.ANSWER
        assert tuple(step.agent_id for step in result.steps) == (KNOWLEDGE, SUPPORT)
        assert result.evidence[0].evidence_id in result.output.evidence_ids
        assert result.completion_received
        assert result.session_id == "session-1"

    asyncio.run(run())
    assert len(calls) == 2


def test_workflow_order_and_previous_results_are_operation_local():
    calls = []
    knowledge = KnowledgeOutput((Evidence("id", "s", "fact", 1.0),))

    class Knowledge:
        async def execute(self, request):
            calls.append("knowledge")
            assert request.previous_results == ()
            return AgentResult(AgentStatus.SUCCESS, knowledge)

    class Support:
        async def execute(self, request):
            calls.append("support")
            assert request.previous_results == (
                StepResult(KNOWLEDGE, AgentResult(AgentStatus.SUCCESS, knowledge)),
            )
            return AgentResult(
                AgentStatus.SUCCESS, SupportOutput("Ответ", SupportKind.ANSWER, ("id",))
            )

    class Composer(ResponseComposer):
        def compose(self, results):
            calls.append("compose")
            return super().compose(results)

    class Validator(ResponseValidator):
        def validate(self, response):
            calls.append("validate")
            return super().validate(response)

    registry = AgentRegistry()
    registry.register(KNOWLEDGE, Knowledge())
    registry.register(SUPPORT, Support())
    core = MainOrchestrator(
        AgentRuntime(registry), FixedSupportRouter(), Composer(), Validator(Settings())
    )
    request = request_data()
    asyncio.run(core.run(request))
    assert calls == ["knowledge", "support", "compose", "validate"]
    assert request.previous_results == ()
    injected = replace(
        request,
        previous_results=(StepResult(KNOWLEDGE, AgentResult(AgentStatus.SUCCESS, knowledge)),),
    )
    with pytest.raises(APIError, match="invalid_agent_request"):
        asyncio.run(core.run(injected))


def test_failed_knowledge_stops_before_support_and_preserves_safe_error():
    registry = AgentRegistry()
    knowledge, support = AsyncMock(), AsyncMock()
    knowledge.execute.return_value = AgentResult(
        AgentStatus.FAILED, error=AgentError("search", "unavailable")
    )
    registry.register(KNOWLEDGE, knowledge)
    registry.register(SUPPORT, support)
    core = MainOrchestrator(
        AgentRuntime(registry),
        FixedSupportRouter(),
        ResponseComposer(),
        ResponseValidator(Settings()),
    )
    with pytest.raises(APIError, match="search: unavailable"):
        asyncio.run(core.run(request_data()))
    support.execute.assert_not_awaited()


@pytest.mark.parametrize("kind", ["clarification", "insufficient_information"])
def test_empty_knowledge_does_not_stop_workflow(kind):
    client = AsyncMock(spec=OpenRouterClient)
    client.decisions.return_value = decision_response_data()
    client.complete_with_usage.side_effect = [
        CompletionResult(json.dumps({"knowledge_queries": ["доставка"]}), ModelUsage()),
        CompletionResult(support_json(kind=kind, reply="Не хватает данных."), ModelUsage()),
    ]
    request = replace(request_data(), business=replace(request_data().business, knowledge=()))
    result = asyncio.run(create_text_orchestrator(Settings(), client).run(request))
    assert result.text == "Не хватает данных."
    assert result.output.kind.value == kind
    assert result.evidence == ()
    assert client.complete_with_usage.await_count == 2


@pytest.mark.parametrize("failure", ["format", "provider", "unknown_evidence"])
def test_support_errors_reject_reply_and_account_for_completion(failure):
    client = AsyncMock(spec=OpenRouterClient)
    client.decisions.return_value = decision_response_data()
    if failure == "provider":
        client.complete_with_usage.side_effect = [
            CompletionResult(json.dumps({"knowledge_queries": ["доставка"]}), ModelUsage()),
            APIError("openrouter", "http_error", 429, definitely_not_sent=True),
        ]
    else:
        client.complete_with_usage.side_effect = [
            CompletionResult(json.dumps({"knowledge_queries": ["доставка"]}), ModelUsage()),
            CompletionResult(
                "bad-json" if failure == "format" else support_json(["unknown"]), ModelUsage()
            ),
        ]
    with pytest.raises(APIError) as captured:
        asyncio.run(create_text_orchestrator(Settings(), client).run(request_data()))
    assert captured.value.completion_received
    if failure == "provider":
        assert captured.value.status_code == 429 and captured.value.definitely_not_sent
    else:
        assert captured.value.code == "invalid_support_response"


def test_support_requires_previous_knowledge_without_calling_model():
    client = AsyncMock(spec=OpenRouterClient)
    client.decisions.return_value = decision_response_data()
    result = asyncio.run(SupportSpecialist(Settings(), client).execute(request_data()))
    assert result.status is AgentStatus.FAILED
    assert result.error.code == "missing_knowledge_result"
    client.complete_with_usage.assert_not_awaited()


@pytest.mark.parametrize(
    "mutation", ["unknown_id", "wrong_text", "wrong_source", "wrong_status", "wrong_order"]
)
def test_final_validator_rejects_tampered_support_response(mutation):
    evidence = Evidence("id", "facts.md", "fact", 1.0)
    knowledge = StepResult(
        KNOWLEDGE, AgentResult(AgentStatus.SUCCESS, KnowledgeOutput((evidence,)))
    )
    support = StepResult(
        SUPPORT,
        AgentResult(
            AgentStatus.SUCCESS,
            SupportOutput("Ответ", SupportKind.ANSWER, ("id",)),
            completion_received=True,
        ),
    )
    response = ResponseComposer().compose((knowledge, support))
    if mutation == "unknown_id":
        response = replace(response, output=replace(response.output, evidence_ids=("other",)))
    elif mutation == "wrong_text":
        response = replace(response, text="Непроверенный ответ")
    elif mutation == "wrong_source":
        response = replace(response, evidence=(replace(evidence, source="other.md"),))
    elif mutation == "wrong_status":
        response = replace(response, status=AgentStatus.NEEDS_CLARIFICATION)
    else:
        response = replace(response, steps=(support, knowledge))
    with pytest.raises(APIError, match="invalid_composed_response") as error:
        ResponseValidator(Settings()).validate(response)
    assert error.value.completion_received


def test_production_factory_keeps_service_questions_on_legacy():
    client = AsyncMock(spec=OpenRouterClient)
    client.decisions.return_value = decision_response_data()
    client.complete_with_usage.return_value = CompletionResult(
        '{"reply":"Legacy ответ", "lead":{}}', ModelUsage()
    )
    result = asyncio.run(create_orchestrator(Settings(), client).run(request_data()))
    assert result.agent_id == LEGACY_CONSULTATION
    client.decisions.assert_not_awaited()
    assert result.consultation.reply == "Legacy ответ"
    assert len(client.complete_with_usage.call_args.args[0]) == 3


@pytest.mark.parametrize(
    "plan",
    [
        WorkflowPlan("empty", ()),
        WorkflowPlan("loop", (WorkflowStep(KNOWLEDGE), WorkflowStep(KNOWLEDGE))),
        WorkflowPlan("bad", ("knowledge",)),
    ],
)
def test_malformed_workflow_never_calls_an_agent(plan):
    agent = AsyncMock()
    registry = AgentRegistry()
    registry.register(KNOWLEDGE, agent)

    class Router:
        def route(self, request):
            return plan

    core = MainOrchestrator(
        AgentRuntime(registry), Router(), ResponseComposer(), ResponseValidator(Settings())
    )
    with pytest.raises(APIError, match="invalid_workflow_plan"):
        asyncio.run(core.run(request_data()))
    agent.execute.assert_not_awaited()


def test_model_dialogue_support_preserves_lead_and_session_and_resets_cleanly(tmp_path):
    dialogue = ModelDialogue(Settings(knowledge_base_path=tmp_path / "absent"), knowledge=DOCUMENTS)
    dialogue.lead = Lead(city="Минск", phone="synthetic-phone")
    before = dialogue.state()
    client = AsyncMock(spec=OpenRouterClient)
    client.decisions.return_value = decision_response_data()
    client.complete_with_usage.side_effect = [
        CompletionResult(json.dumps({"knowledge_queries": ["доставка"]}), ModelUsage()),
        CompletionResult(
            support_json(kind="clarification", reply="Уточните место доставки?"), ModelUsage()
        ),
    ]
    asyncio.run(dialogue.reply("Какие условия доставки?", client))
    assert dialogue.lead == Lead(city="Минск", phone="synthetic-phone")
    assert dialogue.session_id == before["session_id"]
    restored = ModelDialogue(dialogue.settings, knowledge=DOCUMENTS)
    restored.restore(dialogue.state())
    assert restored.state() == dialogue.state()
    dialogue.reset()
    assert dialogue.conversation_id == before["conversation_id"]
    assert dialogue.session_id != before["session_id"]
    assert dialogue.session_generation == 1
    assert dialogue.history == [] and dialogue.lead == Lead()
    assert restored.history and restored.session_id == before["session_id"]


def test_reset_during_generation_discards_late_result(tmp_path):
    async def run():
        dialogue = ModelDialogue(Settings(knowledge_base_path=tmp_path / "absent"), knowledge=())
        started, release = asyncio.Event(), asyncio.Event()

        class Client:
            async def decisions(self, request):
                return decision_response_data()

            async def complete_with_usage(self, messages, *, model, max_tokens=None):
                if "knowledge_queries" in messages[0]["content"]:
                    return CompletionResult(
                        json.dumps({"knowledge_queries": ["гарантия"]}), ModelUsage()
                    )
                started.set()
                await release.wait()
                return CompletionResult(
                    support_json(kind="insufficient_information", reply="Нет данных."), ModelUsage()
                )

        task = asyncio.create_task(dialogue.reply("Какая гарантия?", Client()))
        await started.wait()
        dialogue.reset()
        after = dialogue.state()
        release.set()
        with pytest.raises(APIError, match="test_dialogue_superseded"):
            await task
        assert dialogue.state() == after

    asyncio.run(run())
