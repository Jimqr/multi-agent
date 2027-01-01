
from __future__ import annotations

from pathlib import Path

from app.backends.schemas import (
    ChangeSet,
    CheckResult,
    MergeCandidate,
    ReviewResult,
    canonical_json,
)
from app.check.project_runner import ProjectRunner, ProjectRunnerError
from app.control.orchestrator import Orchestrator
from app.control.state import IllegalTransitionError, Stage


class CheckExecutionFailedError(Exception):
    """Raised when project testing could not be completed."""


def run_checks(
    orch: Orchestrator,
    project_id: str,
    project_root: str | Path,
    changes: ChangeSet,
    review: ReviewResult,
    runner: ProjectRunner | None = None,
    max_attempts: int = 3,
) -> CheckResult:
    """Test reviewed changes and route the project according to the result."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    state = orch.load(project_id)

    if state.stage is not Stage.TESTING:
        raise IllegalTransitionError(
            "project checks can only run in the testing stage"
        )

    runner = runner or ProjectRunner()

    try:
        result, baseline_snapshot = runner.run_with_snapshot(
                            project_root,
                            changes,
                        )
    except ProjectRunnerError as exc:
        orch.advance(
            project_id,
            Stage.FAILED,
            evidence={
                "check_error": str(exc),
                "reason": "project testing could not be completed",
            },
        )
        raise CheckExecutionFailedError(str(exc)) from exc

    orch.record_check(project_id, result)

    if result.status == "passed":
        candidate = MergeCandidate(
            changes=changes,
            review=review,
            test=result,
            baseline_snapshot=baseline_snapshot,
        )
        orch.submit(
            project_id,
            Stage.AWAITING_MERGE_APPROVAL,
            canonical_json(candidate),
        )
    elif state.attempts + 1 >= max_attempts:
        orch.advance(
            project_id,
            Stage.FAILED,
            evidence={
                "check_status": result.status,
                "exit_code": result.exit_code,
                "reason": "testing retry budget exhausted",
            },
        )
    else:
        orch.advance(
            project_id,
            Stage.IMPLEMENTING,
            evidence={
                "check_status": result.status,
                "exit_code": result.exit_code,
                "reason": "project checks failed; implementation retry required",
            },
        )

    return result
