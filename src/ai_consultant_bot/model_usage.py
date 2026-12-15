"""Allowlisted, request-local LLM accounting; no pricing estimates or payloads."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class ModelUsage:
    model: str | None = None
    provider: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    generation_id: str | None = None


def extract_model_usage(raw: object, *, decisions: bool = False) -> ModelUsage:
    """Keep valid accounting even if the completion/decision itself is rejected."""
    data = raw if isinstance(raw, dict) else {}
    usage = data.get("usage")
    usage = usage if isinstance(usage, dict) else {}

    def text(key: str) -> str | None:
        value = data.get(key)
        return value if isinstance(value, str) and value.strip() else None

    def tokens(key: str) -> int | None:
        value = usage.get(key)
        return value if type(value) is int and value >= 0 else None

    cost = usage.get("cost")
    cost_usd = None
    if type(cost) in (int, float):
        try:
            value = float(cost)
        except OverflowError:
            pass
        else:
            if isfinite(value) and value >= 0:
                cost_usd = value
    return ModelUsage(
        model=text("model"),
        provider=text("provider"),
        input_tokens=tokens("input_tokens" if decisions else "prompt_tokens"),
        output_tokens=tokens("output_tokens" if decisions else "completion_tokens"),
        cost_usd=cost_usd,
        generation_id=text("id"),
    )


def usage_trace(stages: Iterable[tuple[str, ModelUsage | None]]) -> dict:
    """Project call accounting without retaining model or tool payloads."""
    calls = []
    seen = set()

    def add(stage: str, usage: ModelUsage | None) -> None:
        if usage is None:
            return
        if usage.generation_id is not None:
            if usage.generation_id in seen:
                return
            seen.add(usage.generation_id)
        values = (usage.input_tokens, usage.output_tokens, usage.cost_usd)
        availability = (
            "available"
            if all(value is not None for value in values)
            else "partial"
            if any(value is not None for value in values)
            else "unavailable"
        )
        calls.append({"stage": stage, **asdict(usage), "usage_status": availability})

    for stage, usage in stages:
        add(stage, usage)
    missing = [call["stage"] for call in calls if call["cost_usd"] is None]
    known_cost = fsum(call["cost_usd"] for call in calls if call["cost_usd"] is not None)

    def tokens(key: str) -> int | None:
        return (
            sum(call[key] for call in calls)
            if all(call[key] is not None for call in calls)
            else None
        )

    return {
        "llm_calls": calls,
        "usage_summary": {
            "known_cost_usd": known_cost,
            "total_cost_usd": known_cost if not missing else None,
            "cost_complete": not missing,
            "missing_cost_stages": missing,
            "total_input_tokens": tokens("input_tokens"),
            "total_output_tokens": tokens("output_tokens"),
        },
    }
