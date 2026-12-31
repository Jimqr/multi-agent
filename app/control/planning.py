from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.agents.requirements import RequirementsArtifact
from app.agents.schemas import AgentInput
from app.backends.schemas import canonical_json
from app.control.orchestrator import Orchestrator
from app.control.state import IllegalTransitionError, Stage
from app.providers.base import (
    AuthError,
    ModelUnavailableError,
    ProviderError,
)


MAX_PLANNING_ATTEMPTS = 3
MAX_BACKOFF_SECONDS = 30.0

# These won't resolve by retrying. Stop at once.
PERMANENT_ERRORS = (AuthError, ModelUnavailableError)


class PlanningFailedError(Exception):
    pass


async def plan_requirements(
    orch: Orchestrator,
    agent,
    project_id: str,
    request: str,
    review_root: str | Path,
    max_attempts: int = MAX_PLANNING_ATTEMPTS,
) -> RequirementsArtifact:
    """Produce a validated requirements artifact and open the scope gate.

    Retries transient provider failures and validation rejections, up to
    max_attempts. Every attempt is audited. A permanent provider error is
    raised immediately and leaves the project in PLANNING. When attempts
    run out, the project moves to FAILED.
    """
    state = orch.load(project_id)
    if state.stage is not Stage.PLANNING:
        raise IllegalTransitionError("requirements are drafted in the planning stage")

    reason = "no attempts made"
    for attempt in range(1, max_attempts + 1):
        try:
            output = await agent.run(AgentInput(task=request))
        except PERMANENT_ERRORS as e:
            orch.record_agent_attempt(project_id, attempt, agent.name, error=e)
            raise
        except ProviderError as e:
            orch.record_agent_attempt(project_id, attempt, agent.name, error=e)
            reason = str(e)
            if attempt < max_attempts:
                await _backoff(e)
            continue

        orch.record_agent_attempt(project_id, attempt, agent.name, output=output)
        if output.success and output.artifact is not None:
            artifact = output.artifact
            orch.submit(project_id, Stage.AWAITING_SCOPE_APPROVAL, canonical_json(artifact))
            _write_review_copy(review_root, project_id, artifact)
            return artifact
        reason = "; ".join(output.validation_errors)

    orch.advance(project_id, Stage.FAILED)
    raise PlanningFailedError(
        f"requirements not produced after {max_attempts} attempts: {reason}"
    )


async def _backoff(error: ProviderError) -> None:
    if error.retry_after:
        await asyncio.sleep(min(error.retry_after, MAX_BACKOFF_SECONDS))


def _write_review_copy(
    root: str | Path, project_id: str, artifact: RequirementsArtifact
) -> Path:
    """Write a readable copy for the human reviewer.

    The gate binds to the canonical JSON stored in state, not to this file.
    The copy exists so the reviewer can read the content.
    """
    path = Path(root) / project_id / "requirements.review.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(artifact.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
    return path