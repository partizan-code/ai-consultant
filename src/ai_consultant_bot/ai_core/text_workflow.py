"""Explicit composition root for the administrative chat and CLI only."""

from collections.abc import Callable

from ai_consultant_bot.ai_core.decision import (
    DEFAULT_DECISION_CLARIFICATION_POLICY,
    DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY,
    DEFAULT_DECISION_POLICY,
    DecisionRouter,
)
from ai_consultant_bot.ai_core.knowledge import KnowledgeSpecialist
from ai_consultant_bot.ai_core.legacy import LegacyConsultationAgent
from ai_consultant_bot.ai_core.orchestrator import MainOrchestrator
from ai_consultant_bot.ai_core.query_planner import (
    DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
    KnowledgeQueryPlanner,
)
from ai_consultant_bot.ai_core.registry import AgentRegistry
from ai_consultant_bot.ai_core.responses import ResponseComposer, ResponseValidator
from ai_consultant_bot.ai_core.routing import (
    KNOWLEDGE,
    LEGACY_CONSULTATION,
    SALES,
    SUPPORT,
    TextWorkflowRouter,
)
from ai_consultant_bot.ai_core.runtime import AgentRuntime
from ai_consultant_bot.ai_core.sales import DEFAULT_SALES_SYSTEM_PROMPT, SalesSpecialist
from ai_consultant_bot.ai_core.sandbox_diagnostics import RetrievalDiagnostics
from ai_consultant_bot.ai_core.support import DEFAULT_SUPPORT_SYSTEM_PROMPT, SupportSpecialist
from ai_consultant_bot.config import Settings
from ai_consultant_bot.consultation import (
    TEST_LEGACY_PAYMENT_INSTRUCTION,
    TEST_LEGACY_SYSTEM_PROMPT,
)
from ai_consultant_bot.openrouter import OpenRouterClient

AMBIGUOUS_LEGACY_INSTRUCTION = """# ПРЕДМЕТ И ФОКУС ОБРАЩЕНИЯ
Decision Layer определил intent=ambiguous или needs_clarification=True.
Сначала установи предмет текущего запроса. Проверь, назван ли он в текущем сообщении:
явно указанный новый предмет имеет приоритет над прежней темой.
Для местоимений и отсылок используй предыдущую историю:
если она однозначно определяет предмет, продолжай о нём,
без повторного уточнения уже понятного запроса. Известные данные клиента и post
используй только при однозначной связи с текущим запросом, сохраняя границы контекста.
База знаний (knowledge) сама по себе не определяет предмет вопроса: наличие в ней
дивана, доставки или другой услуги не означает, что клиент спрашивает именно о них.
Нехватка данных для точного расчёта не означает, что предмет обращения неизвестен.
Положительный needs_clarification сам по себе не требует вопроса «О чём вы спрашиваете?».
Если отсылка не разрешается по контексту, сначала задай нейтральный уточняющий вопрос
о предмете обращения. До выяснения предмета не сообщай цены и тарифы, не начинай
продажную квалификацию и не запрашивай бюджет, город, имя или телефон.
При установленном предмете ответь по существу с учётом истории.
Не добавляй альтернативные предположения о других товарах и услугах.
При разговоре о доставке не добавляй стоимость дивана; при вопросе о цене дивана
не переключай тему на доставку. Не повторяй уже известные характеристики.
Не начинай продажную квалификацию, если текущий запрос не требует подбора товара.
Если точная стоимость неизвестна, сообщи только известные условия этого предмета.
Для точного расчёта доставки направь к логистике.
Не придумывай цену, тариф или условия, а также сроки.
Если точной цены выбранной модели нет, сообщи об этом и предложи уточнить стоимость
нужной комплектации у менеджера, без самостоятельного расчёта или подмены её
стартовым бюджетом категории из knowledge. Соблюдай прежний формат служебного JSON.
"""


def create_text_orchestrator(
    settings: Settings,
    client: OpenRouterClient,
    support_system_prompt: str = DEFAULT_SUPPORT_SYSTEM_PROMPT,
    decision_policy: str = DEFAULT_DECISION_POLICY,
    knowledge_query_planner_prompt: str = DEFAULT_KNOWLEDGE_QUERY_PLANNER_PROMPT,
    *,
    decision_clarification_policy: str = DEFAULT_DECISION_CLARIFICATION_POLICY,
    decision_multiple_intents_policy: str = DEFAULT_DECISION_MULTIPLE_INTENTS_POLICY,
    sales_system_prompt: str = DEFAULT_SALES_SYSTEM_PROMPT,
    diagnostics_sink: Callable[[RetrievalDiagnostics], None] | None = None,
) -> MainOrchestrator:
    registry = AgentRegistry()
    registry.register(
        LEGACY_CONSULTATION,
        LegacyConsultationAgent(
            settings,
            client,
            system_prompt=TEST_LEGACY_SYSTEM_PROMPT,
            normalization_profile="sales",
            system_prompt_extension=TEST_LEGACY_PAYMENT_INSTRUCTION,
            ambiguous_system_instruction=AMBIGUOUS_LEGACY_INSTRUCTION,
        ),
    )
    registry.register(
        KNOWLEDGE,
        KnowledgeSpecialist(
            planner=KnowledgeQueryPlanner(settings, client, knowledge_query_planner_prompt),
            diagnostics_sink=diagnostics_sink,
        ),
    )
    registry.register(SUPPORT, SupportSpecialist(settings, client, support_system_prompt))
    registry.register(SALES, SalesSpecialist(settings, client, system_prompt=sales_system_prompt))
    return MainOrchestrator(
        AgentRuntime(registry),
        TextWorkflowRouter(),
        ResponseComposer(),
        ResponseValidator(settings),
        DecisionRouter(
            settings,
            client,
            decision_policy,
            clarification_policy=decision_clarification_policy,
            multiple_intents_policy=decision_multiple_intents_policy,
        ),
    )
