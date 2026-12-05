"""Bounded sequential orchestration; no prompts, storage or transport I/O."""

from asyncio import CancelledError
from dataclasses import replace

from loguru import logger

from ai_consultant_bot.ai_core.contracts import (
    AgentError,
    AgentRequest,
    AgentResult,
    AgentStatus,
    OrchestrationResult,
    StepResult,
    WorkflowPlan,
    WorkflowStep,
    valid_request,
)
from ai_consultant_bot.ai_core.decision import DecisionRouter
from ai_consultant_bot.ai_core.diagnostics import llm_usage_trace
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
        decision_router: DecisionRouter | None = None,
    ) -> None:
        self._runtime = runtime
        self._router = router
        self._composer = composer
        self._validator = validator
        self._decision_router = decision_router

    async def run(self, request: AgentRequest) -> OrchestrationResult:
        # Step results are operation-local. Never accept caller-supplied/stale evidence.
        if (
            not valid_request(request)
            or request.previous_results
            or request.routing_decision is not None
        ):
            raise OrchestrationError("ai_core", "invalid_agent_request")
        workflow_id = "-"

        def log_stage(stage: str, status: str) -> None:
            # Explicit allowlist of metadata: never bind requests, payloads or exceptions.
            logger.bind(
                request_id=request.request_id,
                workflow_id=workflow_id,
                stage=stage,
                status=status,
            ).info(
                "AI Core request_id={} workflow_id={} stage={} status={}",
                request.request_id,
                workflow_id,
                stage,
                status,
            )

        log_stage("request", "started")
        stage = "routing"
        routing = None
        results: tuple[StepResult, ...] = ()
        try:
            if self._decision_router is not None:
                stage = "decision"
                log_stage(stage, "started")
                routing = await self._decision_router.decide(request)
                request = replace(request, routing_decision=routing.decision)
                log_stage(stage, "fallback" if routing.error_code else "success")
            stage = "routing"
            log_stage(stage, "started")
            plan = self._router.route(routing.decision if routing else request)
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
            workflow_id = plan.workflow_id
            log_stage(stage, "success")
            for step in plan.steps:
                stage = step.agent_id
                log_stage(stage, "started")
                current = request if not results else replace(request, previous_results=results)
                result = await self._runtime.execute(step.agent_id, current)
                log_stage(stage, result.status.value)
                results += (StepResult(step.agent_id, result),)
                if result.status is AgentStatus.FAILED:
                    break
            stage = "composition"
            log_stage(stage, "started")
            response = self._composer.compose(results)
            log_stage(stage, "success")
            stage = "validation"
            log_stage(stage, "started")
            output = self._validator.validate(response)
            log_stage(stage, "success")
        except CancelledError:
            log_stage(stage, "cancelled")
            log_stage("request", "cancelled")
            raise
        except Exception as error:
            log_stage(stage, "failed")
            log_stage("request", "failed")
            if isinstance(error, OrchestrationError):
                trace_steps = results
                if stage == "decision" and routing is None and error.completion_received:
                    trace_steps = (
                        StepResult(
                            "decision",
                            AgentResult(
                                AgentStatus.FAILED,
                                error=AgentError(error.service, error.code),
                                completion_received=True,
                            ),
                        ),
                    )
                error.usage_trace = llm_usage_trace(routing, trace_steps)
                if routing and routing.completion_received:
                    error.completion_received = True
            raise
        log_stage("request", response.status.value)
        return OrchestrationResult(
            request_id=request.request_id,
            agent_id=plan.workflow_id,
            output=output,
            completion_received=response.completion_received
            or bool(routing and routing.completion_received),
            steps=response.steps,
            evidence=response.evidence,
            conversation_id=request.conversation_id,
            session_id=request.session_id,
            session_generation=request.session_generation,
            routing=routing,
        )
