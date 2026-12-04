"""Conservative, temporary intent rules for the text workflow prototype."""

import re
from typing import Protocol

from ai_consultant_bot.ai_core.contracts import AgentRequest, WorkflowPlan, WorkflowStep

LEGACY_CONSULTATION = "legacy_consultation"
KNOWLEDGE = "knowledge"
SUPPORT = "support"
LEGACY_PLAN = WorkflowPlan(LEGACY_CONSULTATION, (WorkflowStep(LEGACY_CONSULTATION),))
SUPPORT_PLAN = WorkflowPlan("knowledge_support", (WorkflowStep(KNOWLEDGE), WorkflowStep(SUPPORT)))

# Sales, product selection and mixed intents remain with the existing consultant.
SALES = re.compile(
    r"\b(?:подбер\w*|подбор\w*|выбр\w*|выбор\w*|порекоменду\w*|посовету\w*|"
    r"куп\w*|покуп\w*|заказат\w*|покаж\w*|(?:нужен|хочу|ищу)\s+диван\w*|"
    r"каки\w*\s+(?:(?:у\s+вас|есть|можно)\s+)*диван\w*|бюджет\w*|обивк\w*|размер\w*|"
    r"модел\w*|ассортимент\w*|каталог\w*|наличи\w*|ткани|цвет\w*|"
    r"recommend\w*|choose|buy|looking|price\s+of\s+(?:a\s+)?sofa)\b",
    re.IGNORECASE,
)
PRODUCT_PRICE = re.compile(
    r"(?:сколько\s+стоит|цен\w*|стоимост\w*)\s+(?:(?:этот|ваш)\s+)?диван\w*\b|"
    r"\bдиван\w*\b\s+(?:цен\w*|стоимост\w*|сколько\s+стоит)",
    re.IGNORECASE,
)
SERVICE = re.compile(
    r"\b(?:достав\w*|оплат\w*|платеж\w*|рассроч\w*|кредит\w*|гаранти\w*|"
    r"адрес\w*|самовывоз\w*|сборк\w*|возврат\w*|рекламаци\w*|ремонт\w*|"
    r"обслужив\w*|уход\w*|ухаж\w*|чист\w*|delivery|payment|installment\w*|warranty|"
    r"address|opening\s+hours|care|repair|refund)\b|"
    r"режим\s+работы|график\s+работы|часы\s+работы|как\s+(?:к\s+вам\s+)?добраться|(?:когда|до\s+скольки|во\s+сколько)\s+"
    r"(?:вы\s+)?(?:работаете|откры\w*|закры\w*)|где\s+(?:вы|находится|находитесь)\b|"
    r"(?:о\s+компании|ваш\w*\s+компани\w*|ваш\w*\s+салон\w*|"
    r"когда\s+(?:основана|открылась)\s+компания)",
    re.IGNORECASE,
)


class AgentRouter(Protocol):
    def route(self, request: AgentRequest) -> WorkflowPlan: ...


class LegacyAgentRouter:
    def route(self, request: AgentRequest) -> WorkflowPlan:
        return LEGACY_PLAN


class TextWorkflowRouter:
    def route(self, request: AgentRequest) -> WorkflowPlan:
        text = request.message.casefold().replace("ё", "е")
        if SALES.search(text) or PRODUCT_PRICE.search(text):
            return LEGACY_PLAN
        return SUPPORT_PLAN if SERVICE.search(text) else LEGACY_PLAN
