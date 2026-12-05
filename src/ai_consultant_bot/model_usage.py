"""Allowlisted, request-local LLM accounting; no pricing estimates or payloads."""

from dataclasses import dataclass
from math import isfinite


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
