from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
from pathlib import Path

from app.backends.schemas import ChangeSet, ReviewResult, canonical_json
from app.control.checks import run_checks
from app.control.gates import GateNotApproved, GateRejected
from app.control.implementation import implement_tasks
from app.control.merge import merge_project
from app.control.orchestrator import Orchestrator
from app.control.planning import plan_requirements, plan_tasks
from app.control.review import review_changes
from app.control.state import Stage
from app.control.store import (
    ConcurrencyError,
    LeaseLostError,
    LeaseUnavailableError,
    Store,
)
from app.control.audit import sha256_text
from app.check.project_runner import ProjectRunner


@dataclass(frozen=True)
class PipelineResult:
    project_id: str
    stage: Stage
    action: str
    paused: bool = False
    terminal: bool = False
    message: str = ""


class _LeaseHeartbeat:
    """Renews a stage lease using its own SQLite connection."""

    def __init__(
        self,
        store_path: Path,
        lease,
        ttl_seconds: float,
    ):
        self.store_path = store_path
        self.lease = lease
        self.ttl_seconds = ttl_seconds
        self.interval = ttl_seconds / 3

        self.stop_event = threading.Event()
        self.failed = asyncio.Event()
        self.error: BaseException | None = None
        self.loop = asyncio.get_running_loop()

        self.thread = threading.Thread(
            target=self._run,
            name=f"lease-heartbeat-{lease.project_id}",
            daemon=True,
        )

    def _run(self):
        heartbeat_store = None

        try:
            heartbeat_store = Store(self.store_path)

            while not self.stop_event.wait(self.interval):
                heartbeat_store.renew_stage_lease(
                    self.lease,
                    ttl_seconds=self.ttl_seconds,
                )

        except BaseException as exc:
            self.error = exc

            # Notify the event loop safely from this thread.
            self.loop.call_soon_threadsafe(self.failed.set)

        finally:
            if heartbeat_store is not None:
                heartbeat_store.close()

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()

class DevelopmentPipeline:
    """Coordinates development services under an exclusive stage lease.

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
        lease_ttl_seconds: float = 60.0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")

        self.orch = orch
        self.project_id = project_id
        self.project_root = Path(project_root)

        self.requirements_agent = requirements_agent
        self.planner_agent = planner_agent
        self.implementer_agent = implementer_agent
        self.reviewer_agent = reviewer_agent

        self.runner = runner
        self.max_attempts = max_attempts
        self.lease_ttl_seconds = lease_ttl_seconds

    def _result(self, action, paused=False, message=""):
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

    def _handle_rejection(self, error, orch):
        state = orch.load(self.project_id)

        if state.stage is not Stage.REJECTED:
            comment = error.record.comment or "Approval rejected"
            orch.reject(
                self.project_id,
                f"{error.record.gate} gate rejected: {comment}",
            )

        return self._result(
            "approval_rejected",
            message=str(error),
        )

    def _find_stage_evidence(self, orch, target, *required_keys):
        events = orch.read_events(self.project_id)

        for event in reversed(events):
            if event.get("event_type") != "stage_changed":
                continue

            payload = event.get("payload") or {}

            if payload.get("to") != target.value:
                continue

            evidence = payload.get("evidence") or {}

            if all(key in evidence for key in required_keys):
                return evidence

        raise RuntimeError(
            f"Missing persisted evidence for stage {target.value}"
        )


    def _recover_changes(self, orch):
        evidence = self._find_stage_evidence(
            orch,
            Stage.REVIEWING,
            "changes_sha256",
        )

        artifact_text = orch.get_artifact(
            evidence["changes_sha256"]
        )

        if sha256_text(artifact_text) != evidence["changes_sha256"]:
            raise RuntimeError("Persisted changes artifact hash mismatch")

        return ChangeSet.model_validate_json(artifact_text)

    def _recover_review(self, orch, changes):
        evidence = self._find_stage_evidence(
            orch,
            Stage.TESTING,
            "changes_sha256",
            "review_sha256",
        )

        changes_text = canonical_json(changes)

        if sha256_text(changes_text) != evidence["changes_sha256"]:
            raise RuntimeError(
                "Persisted review references different changes"
            )

        artifact_text = orch.get_artifact(evidence["review_sha256"])

        if sha256_text(artifact_text) != evidence["review_sha256"]:
            raise RuntimeError("Persisted review artifact hash mismatch")

        return ReviewResult.model_validate_json(artifact_text)

    async def _execute_stage(self, state, orch, request):
        if state.stage is Stage.CREATED:
            orch.advance(self.project_id, Stage.PLANNING)
            return self._result("entered_planning")

        if state.stage is Stage.PLANNING:
            if not request:
                raise ValueError(
                    "request is required when the project is in PLANNING"
                )

            await plan_requirements(
                orch,
                self.requirements_agent,
                self.project_id,
                request,
            )

            return self._result("requirements_generated")

        if state.stage is Stage.AWAITING_SCOPE_APPROVAL:
            try:
                await plan_tasks(
                    orch,
                    self.planner_agent,
                    self.project_id,
                    max_attempts=self.max_attempts,
                )
            except GateNotApproved:
                return self._result(
                    "waiting_for_scope_approval",
                    paused=True,
                )
            except GateRejected as error:
                return self._handle_rejection(error, orch)

            return self._result("plan_generated")

        if state.stage is Stage.AWAITING_PLAN_APPROVAL:
            try:
                orch.advance(self.project_id, Stage.IMPLEMENTING)
            except GateNotApproved:
                return self._result(
                    "waiting_for_plan_approval",
                    paused=True,
                )
            except GateRejected as error:
                return self._handle_rejection(error, orch)

            return self._result("plan_approved")

        if state.stage is Stage.IMPLEMENTING:
            await implement_tasks(
                orch,
                self.implementer_agent,
                self.project_id,
                self.project_root,
                max_attempts=self.max_attempts,
            )

            return self._result("implementation_completed")

        if state.stage is Stage.REVIEWING:
            changes = self._recover_changes(orch)

            await review_changes(
                orch,
                self.reviewer_agent,
                self.project_id,
                changes,
                max_attempts=self.max_attempts,
            )

            return self._result("review_completed")

        if state.stage is Stage.TESTING:
            changes = self._recover_changes(orch)
            review = self._recover_review(orch, changes)

            result = run_checks(
                orch,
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

        if state.stage is Stage.AWAITING_MERGE_APPROVAL:
            try:
                merge_project(
                    orch,
                    self.project_id,
                    self.project_root,
                )
            except GateNotApproved:
                return self._result(
                    "waiting_for_merge_approval",
                    paused=True,
                )
            except GateRejected as error:
                return self._handle_rejection(error, orch)

            return self._result("merge_completed")

        raise RuntimeError(
            f"Unsupported pipeline stage: {state.stage.value}"
        )

    async def step(self, request: str | None = None) -> PipelineResult:
        state = self.orch.load(self.project_id)

        if state.stage in {
            Stage.MERGED,
            Stage.FAILED,
            Stage.REJECTED,
        }:
            return self._result("terminal")

        try:
            lease = self.orch._store.acquire_stage_lease(
                self.project_id,
                state.stage,
                ttl_seconds=self.lease_ttl_seconds,
            )
        except LeaseUnavailableError as error:
            return self._result(
                "stage_busy",
                paused=True,
                message=str(error),
            )
        except ConcurrencyError as error:
            return self._result(
                "stage_changed",
                paused=True,
                message=str(error),
            )

        worker_orch = self.orch.with_lease(lease)

        heartbeat = _LeaseHeartbeat(
            self.orch._store.path,
            lease,
            self.lease_ttl_seconds,
        )

        operation_task = None
        heartbeat_task = None
        operation_error = None

        try:
            heartbeat.start()

            operation_task = asyncio.create_task(
                self._execute_stage(
                    state,
                    worker_orch,
                    request,
                )
            )

            heartbeat_task = asyncio.create_task(
                heartbeat.failed.wait()
            )

            done, _ = await asyncio.wait(
                {operation_task, heartbeat_task},
                return_when=asyncio.FIRST_COMPLETED,
            )

            if heartbeat_task in done and heartbeat.error is not None:
                operation_task.cancel()

                try:
                    await operation_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    # Lease loss takes precedence over stage failure.
                    pass

                raise LeaseLostError(
                    f"Stage lease heartbeat failed: {heartbeat.error}"
                )

            result = await operation_task

        except BaseException as error:
            operation_error = error
            raise

        finally:
            if operation_task is not None and not operation_task.done():
                operation_task.cancel()

                try:
                    await operation_task
                except BaseException:
                    pass

            if heartbeat_task is not None:
                heartbeat_task.cancel()

                try:
                    await heartbeat_task
                except asyncio.CancelledError:
                    pass

            if heartbeat.thread.is_alive():
                heartbeat.stop()

            try:
                if operation_error is None:
                    if heartbeat.error is not None:
                        raise LeaseLostError(
                            f"Stage lease heartbeat failed: "
                            f"{heartbeat.error}"
                        )

                    self.orch._store.verify_stage_lease(lease)

            finally:
                self.orch._store.release_stage_lease(lease)

        return result
