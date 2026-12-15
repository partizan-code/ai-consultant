"""Terminal policy for validated administrative dialogue state; no I/O."""

from ai_consultant_bot.ai_core.lead_extraction import DIALOGUE_SIGNALS, SOFA_TYPES

DIALOGUE_DEFAULTS = {"dialogue_status": "active", "exit_reason": None, "non_target_streak": 0}
EXIT_REASON_LABELS = {
    "do_not_contact": "Запрет дальнейшего общения",
    "human_requested": "Запрос менеджера",
    "service_request": "Обращение по заказу",
    "negative": "Выраженный негатив",
    "customer_finished": "Клиент завершил общение",
    "contact_refused": "Отказ от контакта",
    "non_target": "Нецелевой запрос",
    "qualification_complete": "Клиент квалифицирован",
}
DIALOGUE_STATUS_LABELS = {"active": "Диалог активен", "closed": "Диалог завершён"}


def qualified(lead: dict, contact_status: str) -> bool:
    """Inputs must have passed the canonical lead/contact validators."""
    return (
        lead["furniture_type"] in SOFA_TYPES
        and lead["city"] is not None
        and contact_status == "phone_received"
    )


def decide_exit(
    lead: dict, contact_status: str, signal: str | None, streak: int
) -> tuple[str | None, int]:
    """Apply priority once per successfully extracted turn of an active dialogue."""
    if signal in DIALOGUE_SIGNALS[:-1]:
        return signal, 0
    if contact_status == "contact_refused":
        return "contact_refused", 0
    if signal == "non_target":
        streak += 1
        return ("non_target" if streak == 2 else None), streak
    return ("qualification_complete" if qualified(lead, contact_status) else None), 0


def validate_dialogue_state(state: dict) -> None:
    """Validate the new fields together, after canonical lead/contact validation."""
    status, reason, streak = (state[key] for key in DIALOGUE_DEFAULTS)
    if type(streak) is not int:
        raise ValueError("Invalid V2 dialogue state")
    if status == "active" and reason is None and streak in (0, 1):
        return
    if (
        status != "closed"
        or not isinstance(reason, str)
        or reason not in EXIT_REASON_LABELS
        or streak != (2 if reason == "non_target" else 0)
        or (
            reason == "qualification_complete"
            and not qualified(state["lead"], state["contact_status"])
        )
        or (
            reason in ("contact_refused", "do_not_contact")
            and state["contact_status"] != "contact_refused"
        )
    ):
        raise ValueError("Invalid V2 dialogue state")
