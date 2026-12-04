"""One specialist invocation, composition and validation; no transport or storage I/O."""

from ai_consultant_bot.ai_core.contracts import AgentRequest, OrchestrationResult
from ai_consultant_bot.ai_core.responses import ResponseComposer, ResponseValidator
from ai_consultant_bot.ai_core.routing import AgentRouter
from ai_consultant_bot.ai_core.runtime import AgentRuntime


class MainOrchestrator:
    def __init__(
        self,
        runtime: AgentRuntime,
        router: AgentRouter,
        composer: ResponseComposer,
        validator: ResponseValidator,
    ) -> None:
        self._runtime = runtime
        self._router = router
        self._composer = composer
        self._validator = validator

    async def run(self, request: AgentRequest) -> OrchestrationResult:
        agent_id = self._router.route(request)
        result = await self._runtime.execute(agent_id, request)
        response = self._composer.compose(result)
        consultation = self._validator.validate(response)
        return OrchestrationResult(
            request.request_id, agent_id, consultation, response.completion_received
        )
