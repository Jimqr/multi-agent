from __future__ import annotations

from app.agents.planner import PlannerArtifact
from app.agents.reviewer import ReviewRequest
from app.backends.schemas import ChangeSet, ReviewResult, canonical_json
from app.control.orchestrator import Orchestrator
from app.control.planning import MAX_ATTEMPTS, StageFailedError, run_stage
from app.control.state import IllegalTransitionError, Stage


class ReviewFailedError(Exception):
    pass


async def review_changes(
    orch: Orchestrator,
    agent,
    project_id: str,
    changes: ChangeSet,
    max_attempts: int = MAX_ATTEMPTS,
) -> ReviewResult:
    """Review proposed changes against the approved plan and route the verdict."""
    state = orch.load(project_id)
    if state.stage is not Stage.REVIEWING:
        raise IllegalTransitionError("changes are reviewed in the reviewing stage")

    plan = PlannerArtifact.model_validate_json(orch.approved_text(project_id, "plan"))
    task = canonical_json(ReviewRequest(plan=plan, changes=changes))
    try:
        review = await run_stage(
            orch, agent, project_id, Stage.REVIEWING, task, max_attempts
        )
    except StageFailedError as e:
        orch.advance(project_id, Stage.FAILED, evidence={"reason": str(e)})
        raise ReviewFailedError(str(e)) from e

    changes_sha = orch.stash_artifact(canonical_json(changes))
    review_sha = orch.stash_artifact(canonical_json(review))
    orch.apply_review(
        project_id,
        review.verdict,
        changes_sha256=changes_sha,
        review_sha256=review_sha,
    )
    return review