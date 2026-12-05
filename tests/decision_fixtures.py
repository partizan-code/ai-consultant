"""Fixed decisions for offline scenarios; never infer intent from customer text."""

import json

import httpx


def decision_data(*, workflow="knowledge_support", queries=("доставка",), **overrides):
    return {
        "intent": "service" if workflow == "knowledge_support" else "ambiguous",
        "workflow_id": workflow,
        "knowledge_queries": list(queries) if workflow == "knowledge_support" else [],
        "needs_clarification": False,
        "reason_code": "service_question" if workflow == "knowledge_support" else "unclear_request",
        **overrides,
    }


def decision_response_data(*, workflow="knowledge_support", queries=(), **overrides):
    intent = overrides.pop("intent", "service" if workflow == "knowledge_support" else "ambiguous")
    if intent == "information":
        intent = "company_information"
    return {
        "id": "gen-dec-synthetic",
        "model": "typesafe/jev-1.13-test",
        "provider": "TypeSafe",
        "answers": {
            "primary_intent": {
                "type": "choice",
                "choice": intent,
                "confidence": 0.96,
                "probabilities": {
                    key: 1.0 if key == intent else 0.0
                    for key in (
                        "company_information",
                        "service",
                        "sales",
                        "product",
                        "mixed",
                        "ambiguous",
                    )
                },
            },
            "needs_clarification": {
                "type": "noul",
                "noul": 1.0 if overrides.get("needs_clarification") else 0.0,
            },
            "multiple_intents": {"type": "noul", "noul": 0.0},
        },
        "usage": {
            "input_tokens": 240,
            "output_tokens": 0,
            "cost": 0.000072,
            "input_tokens_details": {"cached_tokens": 0},
        },
    }


def decision_completion(**kwargs):
    return httpx.Response(200, json=decision_response_data(**kwargs))


def is_decision(payload):
    return "questions" in payload


def is_query_planner(payload):
    return "messages" in payload and "knowledge_queries" in payload["messages"][0]["content"]


def planner_completion(queries=("доставка", "гарантия", "адрес")):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"knowledge_queries": list(queries)})},
                }
            ]
        },
    )
