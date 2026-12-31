from __future__ import annotations

import asyncio

from app.agents.planner import PlannerArtifact
from app.agents.requirements import RequirementsArtifact
from app.agents.schemas import AgentInput
from app.backends.schemas import canonical_json
from app.control.orchestrator import Orchestrator
from app.control.state import IllegalTransitionError, Stage
from app.providers.base import AuthError, ModelUnavailableError, ProviderError
from app.agents.planner import PlannerArtifact, has_plannable_requirements


MAX_ATTEMPTS = 3
BASE_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 30.0
PERMANENT_ERRORS = (AuthError, ModelUnavailableError)

class StageFailedError(Exception):
    """Attempts ran out without a validated artifact."""


class PlanningFailedError(Exception):
    pass


class ClarificationNeededError(PlanningFailedError):
    """Approved requirements contain no FR or NFR items to plan."""



async def run_stage(
    orch: Orchestrator,
    agent,
    project_id: str,
    stage: Stage,
    task: str,
    max_attempts: int = MAX_ATTEMPTS,
):
    """Run an agent until it produces a validated artifact.

    Transient provider errors and validation rejections are retried. Every
    attempt is audited against stage. Permanent provider errors are raised
    immediately. When attempts run out, StageFailedError is raised and the
    caller decides the failure transition.
    """
    reason = "no attempts made"
    
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    reason = "no attempts made"
    for attempt in range(1, max_attempts + 1):
        try:
            output = await agent.run(AgentInput(task=task))
        except PERMANENT_ERRORS as e:
            orch.record_agent_attempt(project_id, stage, attempt, agent.name, error=e)
            raise
        except ProviderError as e:
            orch.record_agent_attempt(project_id, stage, attempt, agent.name, error=e)
            reason = str(e)
            if attempt < max_attempts:
                await _backoff(e, attempt)
            continue

        if (
            output.success
            and output.artifact is not None
            and artifact_validator is not None
        ):
            errors = artifact_validator(output.artifact)

            if errors:
                output = output.model_copy(
                    update={
                        "success": False,
                        "artifact": None,
                        "validation_errors": errors,
                    }
                )

        orch.record_agent_attempt(
            project_id,
            stage,
            attempt,
            agent.name,
            output=output,
        )

        if output.success and output.artifact is not None:
            return output.artifact

        reason = "; ".join(output.validation_errors)

    raise StageFailedError(
        f"{agent.name} produced no valid artifact after {max_attempts} attempts: {reason}"
    )


async def _backoff(error: ProviderError, attempt: int = 1) -> None:
    if error.retry_after is not None:
        delay = max(0.0, min(error.retry_after, MAX_BACKOFF_SECONDS))
    else:
        delay = min(BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)), MAX_BACKOFF_SECONDS)
    if delay > 0:
        await asyncio.sleep(delay)


async def plan_requirements(
    orch: Orchestrator,
    agent,
    project_id: str,
    request: str,
    max_attempts: int = MAX_ATTEMPTS,
) -> RequirementsArtifact:
    """Draft requirements from the raw request and open the scope gate."""
    state = orch.load(project_id)
    if state.stage is not Stage.PLANNING:
        raise IllegalTransitionError("requirements are drafted in the planning stage")
    try:
        artifact = await run_stage(
            orch, agent, project_id, Stage.PLANNING, request, max_attempts
        )
    except StageFailedError as e:
        orch.advance(project_id, Stage.FAILED)
        raise PlanningFailedError(str(e)) from e
    orch.submit(project_id, Stage.AWAITING_SCOPE_APPROVAL, canonical_json(artifact))
    return artifact


async def plan_tasks(
    orch: Orchestrator,
    agent,
    project_id: str,
    max_attempts: int = MAX_ATTEMPTS,
) -> PlannerArtifact:
    """Plan tasks from the approved requirements only, and open the plan gate.

    Refuses to run until the scope gate is approved. The input is the
    approved stored text, not the original request.
    """
    state = orch.load(project_id)
    if state.stage is not Stage.AWAITING_SCOPE_APPROVAL:
        raise IllegalTransitionError("tasks are planned after scope approval")
    approved = orch.approved_text(project_id, "scope")
    requirements = RequirementsArtifact.model_validate_json(approved)
    if not has_plannable_requirements(requirements):
        detail = (
            f"approved requirements contain no functional or non-functional items "
            f"to plan ({len(requirements.ambiguities)} ambiguities, "
            f"{len(requirements.constraints)} constraints)"
        )
        raise ClarificationNeededError(detail)
    try:
        plan = await run_stage(
            orch, agent, project_id, Stage.AWAITING_SCOPE_APPROVAL, approved, max_attempts
        )
    except StageFailedError as e:
        orch.advance(project_id, Stage.FAILED)
        raise PlanningFailedError(str(e)) from e
    orch.submit(project_id, Stage.AWAITING_PLAN_APPROVAL, canonical_json(plan))
    return plan

async def run_stage(
    orch: Orchestrator,
    agent,
    project_id: str,
    stage: Stage,
    task: str,
    max_attempts: int = MAX_ATTEMPTS,
    artifact_validator=None,
):
    """Run an agent until it produces a validated artifact.

    Transient provider errors and validation rejections are retried.
    Every attempt is audited against the current stage.
    """

    if max_attempts < 1:
        raise ValueError(
            f"max_attempts must be at least 1, got {max_attempts}"
        )

    reason = "no attempts made"

    for attempt in range(1, max_attempts + 1):
        try:
            output = await agent.run(
                AgentInput(task=task)
            )

        except PERMANENT_ERRORS as exc:
            orch.record_agent_attempt(
                project_id,
                stage,
                attempt,
                agent.name,
                error=exc,
            )
            raise

        except ProviderError as exc:
            orch.record_agent_attempt(
                project_id,
                stage,
                attempt,
                agent.name,
                error=exc,
            )

            reason = str(exc)

            if attempt < max_attempts:
                await _backoff(exc, attempt)

            continue

        if (
            output.success
            and output.artifact is not None
            and artifact_validator is not None
        ):
            errors = artifact_validator(output.artifact)

            if errors:
                output = output.model_copy(
                    update={
                        "success": False,
                        "artifact": None,
                        "validation_errors": errors,
                    }
                )

        orch.record_agent_attempt(
            project_id,
            stage,
            attempt,
            agent.name,
            output=output,
        )

        if output.success and output.artifact is not None:
            return output.artifact

        reason = "; ".join(output.validation_errors)

    raise StageFailedError(
        f"{agent.name} produced no valid artifact after "
        f"{max_attempts} attempts: {reason}"
    )