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


def decision_completion(**kwargs):
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps(decision_data(**kwargs))},
                }
            ]
        },
    )


def is_decision(payload):
    return "workflows" in json.loads(payload["messages"][1]["content"])
