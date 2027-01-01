from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.backends.schemas import ChangeSet, ReviewResult
from app.check.project_runner import ProjectRunner
from app.control.checks import run_checks
from app.control.gates import GateNotApproved, GateRejected
from app.control.implementation import implement_tasks
from app.control.merge import merge_project
from app.control.orchestrator import Orchestrator
from app.control.planning import plan_requirements, plan_tasks
from app.control.review import review_changes
from app.control.state import ProjectState, Stage


@dataclass(frozen=True)
class PipelineResult:
    project_id: str
    stage: Stage
    action: str
    paused: bool = False
    terminal: bool = False
    message: str = ""


class DevelopmentPipeline:
    """Coordinates the existing development services one stage at a time.

    The Orchestrator remains the only authority allowed to advance state.
    Agent instances are injected by the caller.
    """

    def __init__(
        self,
        orch: Orchestrator,
        project_id: str,
        project_root: str | Path,
        *,
        requirements_agent,
        planner_agent,
        implementer_agent,
        reviewer_agent,
        runner: ProjectRunner | None = None,
        max_attempts: int = 3,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        self.orch = orch
        self.project_id = project_id
        self.project_root = Path(project_root)

        self.requirements_agent = requirements_agent
        self.planner_agent = planner_agent
        self.implementer_agent = implementer_agent
        self.reviewer_agent = reviewer_agent

        self.runner = runner
        self.max_attempts = max_attempts

    def _result(
        self,
        action: str,
        *,
        paused: bool = False,
        message: str = "",
    ) -> PipelineResult:
        state = self.orch.load(self.project_id)

        return PipelineResult(
            project_id=self.project_id,
            stage=state.stage,
            action=action,
            paused=paused,
            terminal=state.stage in {
                Stage.MERGED,
                Stage.FAILED,
                Stage.REJECTED,
            },
            message=message,
        )

    def _handle_rejection(
        self,
        error: GateRejected,
    ) -> PipelineResult:
        """Persist rejection if the service has not already done so."""

        state = self.orch.load(self.project_id)

        if state.stage is not Stage.REJECTED:
            comment = error.record.comment or "Approval rejected"
            self.orch.reject(
                self.project_id,
                f"{error.record.gate} gate rejected: {comment}",
            )

        return self._result(
            "approval_rejected",
            message=str(error),
        )

    def _find_stage_evidence(
        self,
        target: Stage,
        *required_keys: str,
    ) -> dict:
        """Find the latest stage transition containing required evidence."""

        events = self.orch.read_events(self.project_id)

        for event in reversed(events):
            if event.get("event_type") != "stage_changed":
                continue

            payload = event.get("payload", {})

            if payload.get("to") != target.value:
                continue

            evidence = payload.get("evidence")

            if not isinstance(evidence, dict):
                continue

            if all(key in evidence for key in required_keys):
                return evidence

        raise RuntimeError(
            f"cannot recover persisted evidence for stage {target.value}"
        )

    def _recover_changes(self) -> ChangeSet:
        evidence = self._find_stage_evidence(
            Stage.REVIEWING,
            "changes_sha256",
        )

        artifact_text = self.orch.get_artifact(
            evidence["changes_sha256"]
        )

        return ChangeSet.model_validate_json(artifact_text)

    def _recover_review(
        self,
        changes: ChangeSet,
    ) -> ReviewResult:
        evidence = self._find_stage_evidence(
            Stage.TESTING,
            "changes_sha256",
            "review_sha256",
        )

        # Ensure the review refers to the exact ChangeSet being tested.
        from app.backends.schemas import canonical_json
        from app.control.audit import sha256_text

        actual_hash = sha256_text(canonical_json(changes))

        if actual_hash != evidence["changes_sha256"]:
            raise RuntimeError(
                "persisted review references a different ChangeSet"
            )

        artifact_text = self.orch.get_artifact(
            evidence["review_sha256"]
        )

        return ReviewResult.model_validate_json(artifact_text)

    async def step(
        self,
        request: str | None = None,
    ) -> PipelineResult:
        """Execute one pipeline stage and return its resulting state.

        A request is required when the project is in PLANNING.
        If the process restarts during PLANNING, supply the original
        request again.
        """

        state = self.orch.load(self.project_id)

        # Terminal states cannot be resumed.
        if state.stage in {
            Stage.MERGED,
            Stage.FAILED,
            Stage.REJECTED,
        }:
            return self._result(
                "terminal",
                message="Project has already reached a terminal state.",
            )

        # CREATED -> PLANNING
        if state.stage is Stage.CREATED:
            self.orch.advance(
                self.project_id,
                Stage.PLANNING,
            )

            return self._result("entered_planning")

        # PLANNING -> AWAITING_SCOPE_APPROVAL
        if state.stage is Stage.PLANNING:
            if not request or not request.strip():
                raise ValueError(
                    "request is required while project is in PLANNING"
                )

            await plan_requirements(
                self.orch,
                self.requirements_agent,
                self.project_id,
                request,
                self.max_attempts,
            )

            return self._result("requirements_generated")

        # AWAITING_SCOPE_APPROVAL -> AWAITING_PLAN_APPROVAL
        if state.stage is Stage.AWAITING_SCOPE_APPROVAL:
            try:
                await plan_tasks(
                    self.orch,
                    self.planner_agent,
                    self.project_id,
                    self.max_attempts,
                )
            except GateNotApproved:
                return self._result(
                    "waiting_for_scope_approval",
                    paused=True,
                )
            except GateRejected as exc:
                return self._handle_rejection(exc)

            return self._result("plan_generated")

        # AWAITING_PLAN_APPROVAL -> IMPLEMENTING
        if state.stage is Stage.AWAITING_PLAN_APPROVAL:
            try:
                self.orch.advance(
                    self.project_id,
                    Stage.IMPLEMENTING,
                )
            except GateNotApproved:
                return self._result(
                    "waiting_for_plan_approval",
                    paused=True,
                )
            except GateRejected as exc:
                return self._handle_rejection(exc)

            return self._result("plan_approved")

        # IMPLEMENTING -> REVIEWING
        if state.stage is Stage.IMPLEMENTING:
            await implement_tasks(
                self.orch,
                self.implementer_agent,
                self.project_id,
                self.project_root,
                self.max_attempts,
            )

            return self._result("implementation_completed")

        # REVIEWING -> TESTING or IMPLEMENTING
        if state.stage is Stage.REVIEWING:
            changes = self._recover_changes()

            await review_changes(
                self.orch,
                self.reviewer_agent,
                self.project_id,
                changes,
                self.max_attempts,
            )

            return self._result("review_completed")

        # TESTING -> AWAITING_MERGE_APPROVAL or IMPLEMENTING/FAILED
        if state.stage is Stage.TESTING:
            changes = self._recover_changes()
            review = self._recover_review(changes)

            result = run_checks(
                self.orch,
                self.project_id,
                self.project_root,
                changes,
                review,
                runner=self.runner,
                max_attempts=self.max_attempts,
            )

            return self._result(
                "checks_completed",
                message=f"Check status: {result.status}",
            )

        # AWAITING_MERGE_APPROVAL -> MERGED
        if state.stage is Stage.AWAITING_MERGE_APPROVAL:
            try:
                merge_project(
                    self.orch,
                    self.project_id,
                    self.project_root,
                )
            except GateNotApproved:
                return self._result(
                    "waiting_for_merge_approval",
                    paused=True,
                )
            except GateRejected as exc:
                return self._handle_rejection(exc)

            return self._result("merge_completed")

        raise RuntimeError(
            f"unsupported pipeline stage: {state.stage}"
        )
