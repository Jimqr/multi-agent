from __future__ import annotations

import copy
from pathlib import Path

from app.control import gates
from app.control.audit import AuditEvent, sha256_text
from app.control.gates import GateError, GateRecord, GateRejected
from app.control.state import (
    ALLOWED_TRANSITIONS,
    IllegalTransitionError,
    ProjectState,
    Stage,
)
from app.control.store import Store
from app.backends.schemas import CheckResult

ACTOR = "orchestrator"
HUMAN = "human"

STAGE_GATE: dict[Stage, str] = {
    Stage.AWAITING_SCOPE_APPROVAL: "scope",
    Stage.AWAITING_PLAN_APPROVAL: "plan",
    Stage.AWAITING_MERGE_APPROVAL: "merge",
}

GATE_ARTIFACT: dict[str, str] = {
    "scope": "requirements",
    "plan": "plan",
    "merge": "changes",
}


class Orchestrator:
    """The only code that advances project state.

    - Only legal transitions are attempted.
    - Leaving an approval stage requires an approved gate bound to the
      artifact hash recorded for that stage.
    - Entering an approval stage goes through submit().
    - Rejection goes through reject(), never through advance().
    - State changes only through Store.commit(), which writes the audit
      event in the same transaction and checks the expected stage.
    - Callers get a new ProjectState; the database is the source of truth.
    """

    def __init__(self, store: Store, approvals_root: str | Path) -> None:
        self._store = store
        self._approvals = Path(approvals_root)

    def create_project(self, project_id: str) -> ProjectState:
        state = ProjectState(project_id)
        self._store.create_project(
            state, AuditEvent(project_id, "project_created", ACTOR)
        )
        return state

    def load(self, project_id: str) -> ProjectState:
        state = self._store.load_state(project_id)
        if state is None:
            raise ValueError(f"unknown project {project_id!r}")
        return state

    def advance(self, project_id: str, target: Stage) -> ProjectState:
        """Move to a non-approval stage that isn't a rejection."""
        if target in STAGE_GATE or target is Stage.REJECTED:
            raise ValueError(
                f"{target.value} needs submit() or reject(), not advance()"
            )
        return self._move(project_id, target, artifact=None)

    def submit(
        self, project_id: str, target: Stage, artifact_text: str
    ) -> ProjectState:
        """Enter an approval stage with an artifact and open its gate.

        If the gate file can't be written after the commit, the project is
        in the approval stage with no pending file. Call ensure_pending_gate()
        to repair it. Nothing is approved by mistake.
        """
        gate = STAGE_GATE.get(target)
        if gate is None:
            raise ValueError(f"{target.value} is not an approval stage")
        name = GATE_ARTIFACT[gate]
        digest = sha256_text(artifact_text)
        working = self._move(project_id, target, artifact=(name, digest))
        gates.write_pending(self._approvals, project_id, gate, digest)
        return working
        
        
    def record_agent_attempt(self, project_id: str, attempt: int, agent_name: str, *, output=None, error=None,) -> None:
        """Audit one planning attempt. Only valid in the planning stage.
    
        Pass exactly one of output (the agent returned) or error (a provider
        failure). The stage does not change. The raw model text is stored as
        a hash, not as content.
        """
        current = self.load(project_id)
        if current.stage is not Stage.PLANNING:
            raise IllegalTransitionError("agent attempts are recorded in the planning stage")
        if (output is None) == (error is None):
            raise ValueError("pass exactly one of output or error")
    
        if output is not None:
            payload = {
                "agent": agent_name,
                "attempt": attempt,
                "outcome": "validated" if output.success else "rejected",
                "provider": output.provider,
                "model": output.model,
                "validation_errors": list(output.validation_errors),
                "raw_response_sha256": sha256_text(output.raw_response),
                "input_tokens": output.input_tokens,
                "output_tokens": output.output_tokens,
                "request_id": output.request_id,
            }
        else:
            payload = {
                "agent": agent_name,
                "attempt": attempt,
                "outcome": "provider_error",
                "error_type": type(error).__name__,
                "provider": error.provider,
                "model": error.model,
                "status_code": error.status_code,
                "message": error.message,
            }
    
        self._store.commit(
            current.stage,
            copy.deepcopy(current),
            AuditEvent(project_id, "agent_attempt", ACTOR, payload),
        )
        
    def record_check(self, project_id: str, result: CheckResult) -> None:
        """Audit a verification run. Only valid in the testing stage.
    
        The stage does not change. The event is written in the same
        transaction as a no-op state commit, so the expected-stage check still
        applies.
        """
        current = self.load(project_id)
        if current.stage is not Stage.TESTING:
            raise IllegalTransitionError("checks run only in the testing stage")
        self._store.commit(
            current.stage,
            copy.deepcopy(current),
            AuditEvent(
                project_id,
                "check_completed",
                ACTOR,
                {
                    "stage": current.stage.value,
                    "status": result.status,
                    "exit_code": result.exit_code,
                    "isolation": result.isolation,
                    "stdout_truncated": result.stdout_truncated,
                    "stderr_truncated": result.stderr_truncated,
                },
            ),
        )

    def reject(self, project_id: str, reason: str) -> ProjectState:
        """Explicitly reject a project. Only a human can do this.
    
        Allowed from any stage that permits rejection, including PLANNING.
        The reason is required and recorded in the audit event.
        """
        if not reason or not reason.strip():
            raise ValueError("a rejection needs a non-empty reason")
        current = self.load(project_id)
        if Stage.REJECTED not in ALLOWED_TRANSITIONS[current.stage]:
            raise IllegalTransitionError(
                f"{current.stage.value} -> rejected is not allowed"
            )
        working = copy.deepcopy(current)
        working.transition(Stage.REJECTED)
        self._store.commit(
            current.stage,
            working,
            AuditEvent(
                project_id,
                "rejected",
                HUMAN,
                {
                    "from": current.stage.value,
                    "to": Stage.REJECTED.value,
                    "gate": STAGE_GATE.get(current.stage),
                    "reason": reason.strip(),
                },
            ),
        )
        return working

    def ensure_pending_gate(self, project_id: str) -> Path | None:
        """Repair a missing pending gate for the current approval stage.

        Returns the gate path, or None if the project isn't waiting on a gate.
        An existing decision is never changed.
        """
        state = self.load(project_id)
        gate = STAGE_GATE.get(state.stage)
        if gate is None:
            return None
        digest = state.artifact_hashes.get(GATE_ARTIFACT[gate])
        if digest is None:
            raise GateError(f"{state.stage.value} has no recorded artifact")
        return gates.ensure_pending(self._approvals, project_id, gate, digest)

    # Internal

    def _move(
        self,
        project_id: str,
        target: Stage,
        artifact: tuple[str, str] | None,
    ) -> ProjectState:
        current = self.load(project_id)
        if target not in ALLOWED_TRANSITIONS[current.stage]:
            raise IllegalTransitionError(
                f"{current.stage.value} -> {target.value} is not allowed"
            )

        payload: dict = {"from": current.stage.value, "to": target.value}
        gate = STAGE_GATE.get(current.stage)
        if gate is not None:
            try:
                record = self._check_gate(current, gate)
            except GateRejected as e:
                self._record_gate_rejection(current, gate, e.record)
                raise
            payload.update(
                gate=gate,
                decision=record.decision,
                reviewer=record.reviewer,
            )

        working = copy.deepcopy(current)
        working.transition(target)
        if artifact is not None:
            name, digest = artifact
            working.artifact_hashes[name] = digest
            payload.update(artifact=name, artifact_hash=digest)

        self._store.commit(
            current.stage,
            working,
            AuditEvent(project_id, "stage_changed", ACTOR, payload),
        )
        return working

    def _check_gate(self, state: ProjectState, gate: str) -> GateRecord:
        artifact = GATE_ARTIFACT[gate]
        expected = state.artifact_hashes.get(artifact)
        if expected is None:
            raise GateError(f"no {artifact} artifact recorded for the {gate} gate")
        return gates.read_decision(self._approvals, state.project_id, gate, expected)

    def _record_gate_rejection(
        self, current: ProjectState, gate: str, record: GateRecord
    ) -> None:
        working = copy.deepcopy(current)
        working.transition(Stage.REJECTED)
        self._store.commit(
            current.stage,
            working,
            AuditEvent(
                current.project_id,
                "gate_rejected",
                HUMAN,
                {
                    "from": current.stage.value,
                    "to": Stage.REJECTED.value,
                    "gate": gate,
                    "reviewer": record.reviewer,
                    "comment": record.comment,
                    "artifact_hash": record.artifact_hash,
                },
            ),
        )