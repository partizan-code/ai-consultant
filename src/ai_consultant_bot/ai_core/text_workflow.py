"""Explicit composition root for the administrative chat and CLI only."""

from ai_consultant_bot.ai_core.decision import DEFAULT_DECISION_POLICY, DecisionRouter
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
    SUPPORT,
    TextWorkflowRouter,
)
from ai_consultant_bot.ai_core.runtime import AgentRuntime
from ai_consultant_bot.ai_core.support import DEFAULT_SUPPORT_SYSTEM_PROMPT, SupportSpecialist
from ai_consultant_bot.config import Settings
from ai_consultant_bot.openrouter import OpenRouterClient

AMBIGUOUS_LEGACY_INSTRUCTION = """# НЕОДНОЗНАЧНОЕ ОБРАЩЕНИЕ
Decision Layer определил intent=ambiguous. Сначала установи предмет текущего запроса.
Проверь, назван ли он в текущем сообщении. Для местоимений и отсылок предыдущая
история имеет приоритет: если она однозначно определяет предмет, продолжай о нём,
без повторного уточнения уже понятного запроса. Известные данные клиента и post
используй только при однозначной связи с текущим запросом, сохраняя границы контекста.
База знаний (knowledge) сама по себе не определяет предмет вопроса: наличие в ней
дивана, доставки или другой услуги не означает, что клиент спрашивает именно о них.
Если отсылка не разрешается по контексту, сначала задай нейтральный уточняющий вопрос
о предмете обращения. До выяснения предмета не сообщай цены и тарифы, не начинай
продажную квалификацию и не запрашивай бюджет, город, имя или телефон.
При установленном предмете ответь по существу с учётом истории, без повторной
продажной квалификации без необходимости. Не придумывай цену, тариф или условия.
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
) -> MainOrchestrator:
    registry = AgentRegistry()
    registry.register(
        LEGACY_CONSULTATION,
        LegacyConsultationAgent(
            settings, client, ambiguous_system_instruction=AMBIGUOUS_LEGACY_INSTRUCTION
        ),
    )
    registry.register(
        KNOWLEDGE,
        KnowledgeSpecialist(
            planner=KnowledgeQueryPlanner(settings, client, knowledge_query_planner_prompt)
        ),
    )
    registry.register(SUPPORT, SupportSpecialist(settings, client, support_system_prompt))
    return MainOrchestrator(
        AgentRuntime(registry),
        TextWorkflowRouter(),
        ResponseComposer(),
        ResponseValidator(settings),
        DecisionRouter(settings, client, decision_policy),
    )
