from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.base import BaseAgent
from app.agents.planner import PlannerArtifact
from app.agents.schemas import AgentInput, AgentOutput
from app.backends.schemas import ChangeSet, Finding, ReviewResult


class ReviewRequest(BaseModel):
    """The only input the reviewer sees: the approved plan and the proposed changes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan: PlannerArtifact
    changes: ChangeSet


class EdgeCaseTrace(BaseModel):
    """A concrete hand-trace of one edge case against the proposed code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    case: str = Field(description="Concrete input, e.g. a blank line or empty CSV.")

    trace: str = Field(
        description="Line-by-line execution trace through the actual code."
    )
    matches_requirement: bool


class ReviewDraft(BaseModel):
    """Trace-first structured output so the model reasons before deciding verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    edge_case_traces: list[EdgeCaseTrace] = Field(
        min_length=1,
        description="Hand-trace at least one edge case per task before listing findings.",
    )
    findings: list[Finding]
    summary: str
    verdict: Literal["approve", "request_changes"]

    @model_validator(mode="after")
    def _check_trace_verdict_consistency(self) -> ReviewDraft:
        failed_traces = [t for t in self.edge_case_traces if not t.matches_requirement]
        if failed_traces:
            severe = [f for f in self.findings if f.severity in ("blocker", "major")]
            if not severe:
                ids = ", ".join(t.task_id for t in failed_traces)
                raise ValueError(
                    f"edge_case_traces failed for [{ids}] but no blocker or major finding was reported"
                )
            if self.verdict == "approve":
                raise ValueError(
                    "verdict cannot be 'approve' when an edge_case_trace has matches_requirement=False"
                )
        return self

    def to_result(self) -> ReviewResult:
        return ReviewResult(
            verdict=self.verdict,
            summary=self.summary,
            findings=self.findings,
        )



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

def verify_traces(draft: ReviewDraft, plan: PlannerArtifact) -> list[str]:
    """Every task must have a trace, and every trace must reference a valid task ID."""
    planned = {t.id for t in plan.tasks}
    traced = {t.task_id for t in draft.edge_case_traces}
    errors = [
        f"edge_case_trace references unknown task_id: {tid}"
        for tid in sorted(traced - planned)
    ]
    errors += [
        f"missing edge_case_trace for task_id: {tid}"
        for tid in sorted(planned - traced)
    ]
    return errors


class CodeReviewer(BaseAgent[ReviewDraft]):
    name = "code_reviewer"
    artifact_model = ReviewDraft
    max_tokens = 2048
    system_prompt = (
        "You are a Code Reviewer in a software development pipeline. "
        "You receive an approved technical plan and a set of proposed files. "
        "Decide whether the changes correctly implement each task.\n\n"
        "Rules:\n"
        "1. First populate edge_case_traces. For each task, trace the actual code "
        "line by line for concrete edge cases implied by the task (such as empty input, "
        "header-only input, blank lines, or missing files). "
        "Base your trace strictly on what the code and Python's standard library actually do.\n"
        "2. Check whether each test asserts the behavior the task requires. A test that "
        "would still pass with a wrong implementation is a major finding.\n"

        "IMPORTANT CSV REVIEW RULE:\n"
        "When reviewing CSV row counting, distinguish between a physical "
        "blank line and a non-empty CSV record. Python's csv.reader yields "
        "an empty list [] for a completely blank line. Therefore, "
        "sum(1 for _ in reader) counts blank lines, while "
        "sum(1 for row in reader if row) excludes them. "
        "If the task requires excluding blank lines, the first expression "
        "is incorrect. You must compare the actual implementation against "
        "the explicit expected behavior and the assertions in the tests. "
        "Never mark a trace as satisfying a requirement when your own "
        "execution trace demonstrates behavior that violates it.\n\n"
        "3. Next populate findings. Any edge_case_trace where matches_requirement is false "
        "must produce a blocker or major finding. Use severity blocker for defects that "
        "make a task incorrect, major for significant problems or weak tests, and minor "
        "for style or polish.\n"
        "4. Give the file path for each finding when it concerns a specific file. "
        "Use only paths listed under PROPOSED CHANGES.\n"
        "5. Finally set verdict. Verdict approve only when there are no blocker or major "
        "findings. Verdict request_changes requires at least one blocker or major finding.\n"
        "6. Do not return modified files or code. Return only the review artifact."
    )

    async def run(self, agent_input: AgentInput) -> AgentOutput[ReviewResult]:
        request = ReviewRequest.model_validate_json(agent_input.task)
        output = await super().run(AgentInput(task=render_for_review(request)))
        if not output.success or output.artifact is None:
            return output  # type: ignore[return-value]

        result = output.artifact.to_result()
        errors = verify_traces(output.artifact, request.plan) + verify_findings(
            result, request.changes
        )
        if errors:
            return output.model_copy(
                update={"success": False, "artifact": None, "validation_errors": errors}
            )  # type: ignore[return-value]
        return output.model_copy(update={"artifact": result})  # type: ignore[return-value]
