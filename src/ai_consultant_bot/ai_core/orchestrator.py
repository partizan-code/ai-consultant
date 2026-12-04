"""Bounded sequential orchestration; no prompts, storage or transport I/O."""

from dataclasses import replace

from ai_consultant_bot.ai_core.contracts import (
    AgentRequest,
    AgentStatus,
    OrchestrationResult,
    StepResult,
    WorkflowPlan,
    WorkflowStep,
    valid_request,
)
from ai_consultant_bot.ai_core.responses import (
    OrchestrationError,
    ResponseComposer,
    ResponseValidator,
)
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
        # Step results are operation-local. Never accept caller-supplied/stale evidence.
        if not valid_request(request) or request.previous_results:
            raise OrchestrationError("ai_core", "invalid_agent_request")
        plan = self._router.route(request)
        if (
            not isinstance(plan, WorkflowPlan)
            or not isinstance(plan.workflow_id, str)
            or not plan.workflow_id.strip()
            or not isinstance(plan.steps, tuple)
            or not plan.steps
            or len(plan.steps) > 3
            or any(
                not isinstance(step, WorkflowStep)
                or not isinstance(step.agent_id, str)
                or not step.agent_id.strip()
                for step in plan.steps
            )
            or len({step.agent_id for step in plan.steps}) != len(plan.steps)
        ):
            raise OrchestrationError("ai_core", "invalid_workflow_plan")
        self._runtime.check_plan(plan)
        results: tuple[StepResult, ...] = ()
        for step in plan.steps:
            current = request if not results else replace(request, previous_results=results)
            result = await self._runtime.execute(step.agent_id, current)
            results += (StepResult(step.agent_id, result),)
            if result.status is AgentStatus.FAILED:
                break
        response = self._composer.compose(results)
        output = self._validator.validate(response)
        return OrchestrationResult(
            request_id=request.request_id,
            agent_id=plan.workflow_id,
            output=output,
            completion_received=response.completion_received,
            steps=response.steps,
            evidence=response.evidence,
            conversation_id=request.conversation_id,
            session_id=request.session_id,
            session_generation=request.session_generation,
        )
