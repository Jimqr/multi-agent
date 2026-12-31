from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from app.agents.base import BaseAgent
from app.agents.planner import PlannerArtifact
from app.agents.schemas import AgentInput, AgentOutput
from app.backends.schemas import ChangeSet, ReviewResult


class ReviewRequest(BaseModel):
    """The only input the reviewer sees: the approved plan and the proposed changes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan: PlannerArtifact
    changes: ChangeSet


def verify_findings(review: ReviewResult, changes: ChangeSet) -> list[str]:
    """Every finding that names a path must name a file in the change set."""
    changed = {c.path for c in changes.changes}
    return [
        f"finding references a path not in the change set: {f.path}"
        for f in review.findings
        if f.path is not None and f.path not in changed
    ]


class CodeReviewer(BaseAgent[ReviewResult]):
    name = "code_reviewer"
    artifact_model = ReviewResult
    max_tokens = 2048
    system_prompt = (
        "You are a Code Reviewer in a software development pipeline. "
        "You receive an approved technical plan and a proposed set of file changes. "
        "Decide whether the changes implement the plan's tasks.\n\n"
        "Rules:\n"
        "1. Judge only against the plan and the changes provided. Do not add requirements.\n"
        "2. Use severity blocker for defects that stop a task from working, major for "
        "significant problems, and minor for style or polish.\n"
        "3. Give the file path for each finding when the finding concerns a specific file. "
        "Use only paths that appear in the changes.\n"
        "4. Verdict approve only when there are no blocker or major findings. "
        "Verdict request_changes requires at least one blocker or major finding.\n"
        "5. Do not return modified files or code. Return only the review artifact."
    )

    async def run(self, agent_input: AgentInput) -> AgentOutput[ReviewResult]:
        output = await super().run(agent_input)
        if not output.success or output.artifact is None:
            return output
        request = ReviewRequest.model_validate_json(agent_input.task)
        errors = verify_findings(output.artifact, request.changes)
        if not errors:
            return output
        return output.model_copy(
            update={"success": False, "artifact": None, "validation_errors": errors}
        )