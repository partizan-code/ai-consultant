"""Bounded typed Decisions API contracts; only choice and noul are executable."""

from dataclasses import asdict, dataclass
from math import isclose, isfinite
from typing import Literal, NotRequired, TypedDict

from ai_consultant_bot.api_http import APIError

type JSONValue = str | int | float | bool | None | list[JSONValue] | dict[str, JSONValue]


@dataclass(frozen=True)
class ChoiceQuestion:
    instructions: str
    criteria: dict[str, str]
    type: Literal["choice"] = "choice"


@dataclass(frozen=True)
class NoulQuestion:
    instructions: str
    criteria: dict[str, str] | None = None
    type: Literal["noul"] = "noul"


type Question = ChoiceQuestion | NoulQuestion


@dataclass(frozen=True)
class DecisionsRequest:
    model: str
    state: dict[str, JSONValue]
    questions: dict[str, Question]

    def payload(self) -> dict[str, JSONValue]:
        return {
            "model": self.model,
            "state": self.state,
            "questions": {
                key: {name: value for name, value in asdict(question).items() if value is not None}
                for key, question in self.questions.items()
            },
        }


@dataclass(frozen=True)
class ChoiceAnswer:
    choice: str
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    type: Literal["choice"] = "choice"


def choice_confidence(answer: ChoiceAnswer, model: str) -> float | None:
    """Use validated Jev data; other models need a documented confidence policy."""
    if not model.startswith("typesafe/jev-"):
        return None
    if answer.confidence is not None:
        return answer.confidence
    if answer.probabilities is None or len(answer.probabilities) < 2:
        return None
    # https://docs.typesafe.ai/confidence — full distribution validated by the parser.
    baseline = 1 / len(answer.probabilities)
    return (max(answer.probabilities.values()) - baseline) / (1 - baseline)


@dataclass(frozen=True)
class NoulAnswer:
    noul: float
    confidence: float | None = None
    type: Literal["noul"] = "noul"


class ScoreAnswer(TypedDict):
    """Reserved wire variant; not accepted for current questions."""

    type: Literal["score"]
    score: float
    confidence: NotRequired[float]
    probabilities: NotRequired[dict[str, float]]
    legend: NotRequired[dict[str, str]]


class BoxAnswer(TypedDict):
    """Reserved wire variant; localization is outside the current workflow."""

    type: Literal["box"]
    box: dict[Literal["top", "bottom", "left", "right"], float]
    confidence: NotRequired[float]


@dataclass(frozen=True)
class RefusalAnswer:
    type: Literal["refusal"] = "refusal"


type DecisionAnswer = ChoiceAnswer | NoulAnswer | ScoreAnswer | BoxAnswer | RefusalAnswer


@dataclass(frozen=True)
class DecisionUsage:
    input_tokens: int
    output_tokens: int
    cost: float | None
    extra: dict[str, JSONValue]


@dataclass(frozen=True)
class DecisionsResponse:
    model: str
    answers: dict[str, ChoiceAnswer | NoulAnswer | RefusalAnswer]
    usage: DecisionUsage
    id: str | None = None
    provider: str | None = None


class DecisionsAPIError(APIError):
    def __init__(self, *, completion_received: bool) -> None:
        super().__init__("openrouter", "invalid_decisions_response")
        self.completion_received = completion_received


def _probability(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1 or not isfinite(value):
        raise ValueError
    return float(value)


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ValueError
    return value


def _json_value(value: object) -> JSONValue:
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and isfinite(value):
        return value
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {key: _json_value(item) for key, item in value.items()}
    raise ValueError


def parse_decisions_response(raw: object, questions: dict[str, Question]) -> DecisionsResponse:
    """Validate external data without catching bugs in callers or workflow policy."""
    try:
        if not isinstance(raw, dict) or "error" in raw:
            raise ValueError
        model = _text(raw["model"])
        answers, usage = raw["answers"], raw["usage"]
        if not isinstance(answers, dict) or set(answers) != set(questions):
            raise ValueError
        parsed: dict[str, ChoiceAnswer | NoulAnswer | RefusalAnswer] = {}
        for key, question in questions.items():
            answer = answers[key]
            if not isinstance(answer, dict):
                raise ValueError
            kind = answer["type"]
            if kind == "refusal":
                parsed[key] = RefusalAnswer()
                continue
            if kind != question.type:
                raise ValueError
            confidence = _probability(answer["confidence"]) if "confidence" in answer else None
            if isinstance(question, ChoiceQuestion):
                choice = _text(answer["choice"])
                if choice not in question.criteria:
                    raise ValueError
                probabilities = None
                if "probabilities" in answer:
                    values = answer["probabilities"]
                    if not isinstance(values, dict) or set(values) != set(question.criteria):
                        raise ValueError
                    probabilities = {name: _probability(value) for name, value in values.items()}
                    # Permit rounding only, never partial or inconsistent distributions.
                    if not isclose(sum(probabilities.values()), 1, abs_tol=1e-6):
                        raise ValueError
                    if probabilities[choice] < max(probabilities.values()):
                        raise ValueError
                parsed[key] = ChoiceAnswer(choice, probabilities, confidence)
            else:
                parsed[key] = NoulAnswer(_probability(answer["noul"]), confidence)
        if not isinstance(usage, dict):
            raise ValueError
        for name in ("input_tokens", "output_tokens"):
            if type(usage[name]) is not int or usage[name] < 0:
                raise ValueError
        cost = usage.get("cost")
        if cost is not None and (type(cost) not in (int, float) or not isfinite(cost) or cost < 0):
            raise ValueError
        return DecisionsResponse(
            model=model,
            answers=parsed,
            usage=DecisionUsage(
                usage["input_tokens"],
                usage["output_tokens"],
                float(cost) if cost is not None else None,
                {
                    key: _json_value(value)
                    for key, value in usage.items()
                    if key not in {"input_tokens", "output_tokens", "cost"}
                },
            ),
            id=_text(raw["id"]) if "id" in raw else None,
            provider=_text(raw["provider"]) if "provider" in raw else None,
        )
    except (KeyError, ValueError, RecursionError):
        raise DecisionsAPIError(completion_received=True) from None
