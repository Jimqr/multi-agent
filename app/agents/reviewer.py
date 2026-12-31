from __future__ import annotations

import json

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


def render_for_review(request: ReviewRequest) -> str:
    """Readable form of the review input shown to the model.

    Structured JSON escapes newlines inside file contents, which makes code
    hard to read. Validation still uses the structured request.
    """
    lines = [
        "APPROVED PLAN",
        "=============",
        json.dumps(request.plan.model_dump(mode="json"), indent=2, sort_keys=True),
        "",
        "PROPOSED CHANGES",
        "================",
    ]
    for change in request.changes.changes:
        lines += [
            f"--- FILE: {change.path} ({change.operation}) ---",
            change.content.rstrip("\n"),
            f"--- END FILE: {change.path} ---",
            "",
        ]
    return "\n".join(lines)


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
        "You receive an approved technical plan and a set of proposed files. "
        "Decide whether the changes correctly implement each task.\n\n"
        "Rules:\n"
        "1. For each task, read the implementation and the tests. Trace the code by hand "
        "for at least one edge case the task implies, such as empty input, header-only "
        "input, blank lines, or missing files. Report any behavior that does not match "
        "what the task requires.\n"
        "2. Check whether each test asserts the behavior the task requires. A test that "
        "would still pass with a wrong implementation is a major finding.\n"
        "3. Use severity blocker for defects that make a task incorrect, major for "
        "significant problems or weak tests, and minor for style or polish.\n"
        "4. Give the file path for each finding when it concerns a specific file. "
        "Use only paths listed under PROPOSED CHANGES.\n"
        "5. Verdict approve only when there are no blocker or major findings. "
        "Verdict request_changes requires at least one blocker or major finding.\n"
        "6. Do not return modified files or code. Return only the review artifact."
    )

    async def run(self, agent_input: AgentInput) -> AgentOutput[ReviewResult]:
        request = ReviewRequest.model_validate_json(agent_input.task)
        output = await super().run(AgentInput(task=render_for_review(request)))
        if not output.success or output.artifact is None:
            return output
        errors = verify_findings(output.artifact, request.changes)
        if not errors:
            return output
        return output.model_copy(
            update={"success": False, "artifact": None, "validation_errors": errors}
        )