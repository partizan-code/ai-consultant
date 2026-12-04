"""Provider-independent async execution and contract checks."""

from ai_consultant_bot.ai_core.contracts import (
    AgentError,
    AgentRequest,
    AgentResult,
    AgentStatus,
    WorkflowPlan,
    valid_request,
    valid_result,
)
from ai_consultant_bot.ai_core.registry import AgentRegistry
from ai_consultant_bot.api_http import APIError


class AgentRuntime:
    def __init__(self, registry: AgentRegistry) -> None:
        self._registry = registry

    def check_plan(self, plan: WorkflowPlan) -> None:
        for step in plan.steps:
            self._registry.get(step.agent_id)

    async def execute(self, agent_id: str, request: AgentRequest) -> AgentResult:
        if not valid_request(request):
            return self._failure("invalid_agent_request")
        try:
            agent = self._registry.get(agent_id)
            result = await agent.execute(request)
        except APIError as error:
            return AgentResult(
                AgentStatus.FAILED,
                error=AgentError(
                    error.service, error.code, error.status_code, error.definitely_not_sent
                ),
            )
        except Exception:
            # CancelledError inherits BaseException and must propagate unchanged.
            return self._failure("agent_execution_failed")
        if not valid_result(result):
            return self._failure(
                "invalid_agent_result",
                completion_received=(
                    isinstance(result, AgentResult) and result.completion_received is True
                ),
            )
        return result

    @staticmethod
    def _failure(code: str, *, completion_received: bool = False) -> AgentResult:
        return AgentResult(
            AgentStatus.FAILED,
            error=AgentError("ai_core", code),
            completion_received=completion_received,
        )
