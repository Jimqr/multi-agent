from __future__ import annotations

import re
import copy
from pathlib import Path

from app.backends.schemas import CheckResult
from app.control import gates
from app.control.audit import AuditEvent, sha256_text
from app.control.gates import GateError, GateRecord, GateRejected
from app.control.state import (
    ALLOWED_TRANSITIONS,
    IllegalTransitionError,
    ProjectState,
    Stage,
)
from app.control.store import (
    CheckpointConflictError,
    StageLease,
    Store,
)

MAX_REVIEW_ROUNDS = 3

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

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(
        SHA256_PATTERN.fullmatch(value)
    )

class Orchestrator:
    """The only code that advances project state.

    - Only legal transitions are attempted.
    - Leaving an approval stage requires an approved gate bound to the
      artifact hash recorded for that stage.
    - Entering an approval stage goes through submit(), which stores the
      artifact content, records its hash, and opens the gate.
    - Rejection goes through reject() or a rejected gate, never advance().
    - State changes only through Store.commit(), which writes the audit
      event in the same transaction and checks the expected stage.
    """

    def __init__(
        self,
        store: Store,
        approvals_root: str | Path,
        *,
        lease: StageLease | None = None,
    ) -> None:
        self._store = store
        self._approvals = Path(approvals_root)
        self._lease = lease

    def with_lease(self, lease: StageLease) -> Orchestrator:
        """Create an Orchestrator bound to a specific stage lease."""
        return Orchestrator(
            self._store,
            self._approvals,
            lease=lease,
        )

    def _commit(
        self,
        expected_stage: Stage,
        state: ProjectState,
        event: AuditEvent,
    ) -> int:
        """Commit a state change with optimistic concurrency and lease fencing."""
        expected_version = self._store.get_version(state.project_id)

        if expected_version is None:
            raise ValueError(f"unknown project {state.project_id!r}")

        return self._store.commit(
            expected_stage,
            state,
            event,
            expected_version=expected_version,
            lease=self._lease,
        )

    def prepare_merge(
        self,
        transaction_id: str,
        project_id: str,
        project_root: str,
        candidate_sha256: str,
        backups: dict[str, tuple[bytes, int] | None],
        created_dirs: list[str],
    ) -> None:
        """Persist merge recovery information before filesystem writes."""
        self._store.prepare_merge(
            transaction_id,
            project_id,
            project_root,
            candidate_sha256,
            backups,
            created_dirs,
        )

    def get_merge_journals(
        self,
        project_root: str | None = None,
    ) -> list[dict]:
        return self._store.get_merge_journals(project_root)


    def get_pending_merges(
        self,
        project_id: str | None = None,
    ) -> list[dict]:
        return self._store.get_pending_merges(project_id)


    def finish_merge_recovery(self, transaction_id: str) -> None:
        self._store.finish_merge_recovery(transaction_id)


    def delete_merge_journal(self, transaction_id: str) -> None:
        self._store.delete_merge_journal(transaction_id)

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

    def advance(
        self, project_id: str, target: Stage, *, evidence: dict | None = None
    ) -> ProjectState:
        """Move to a non-approval stage that isn't a rejection."""
        if target in STAGE_GATE or target is Stage.REJECTED:
            raise ValueError(f"{target.value} needs submit() or reject(), not advance()")
        return self._move(project_id, target, artifact=None, evidence=evidence)

    def advance_merge(
        self,
        project_id: str,
        transaction_id: str,
        *,
        evidence: dict | None = None,
    ) -> ProjectState:
        """Commit the MERGED transition together with its journal status."""
        return self._move(
            project_id,
            Stage.MERGED,
            artifact=None,
            evidence=evidence,
            merge_transaction_id=transaction_id,
        )

    def _move(
        self,
        project_id: str,
        target: Stage,
        artifact: tuple[str, str] | None,
        evidence: dict | None = None,
        merge_transaction_id: str | None = None,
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
            payload.update(gate=gate, decision=record.decision, reviewer=record.reviewer)

        working = copy.deepcopy(current)
        working.transition(target)
        if artifact is not None:
            name, digest = artifact
            working.artifact_hashes[name] = digest
            payload.update(artifact=name, artifact_hash=digest)
        if evidence is not None:
            payload["evidence"] = dict(evidence)

        event = AuditEvent(project_id, "stage_changed", ACTOR, payload)

        if merge_transaction_id is None:
            self._commit(current.stage, working, event)
        else:
            if target is not Stage.MERGED:
                raise ValueError("merge transaction must target MERGED")

            expected_version = self._store.get_version(project_id)

            if expected_version is None:
                raise ValueError(f"unknown project {project_id!r}")

            self._store.commit_merge(
                current.stage,
                working,
                event,
                transaction_id=merge_transaction_id,
                expected_version=expected_version,
                lease=self._lease,
            )

        return working


    def stash_artifact(self, text: str) -> str:
        """Store content by digest so it can be retrieved later. Returns the digest."""
        digest = sha256_text(text)
        self._store.put_artifact(digest, text)
        return digest


    def apply_review(
        self,
        project_id: str,
        verdict: str,
        *,
        changes_sha256: str,
        review_sha256: str,
    ) -> ProjectState:
        """Route a review verdict. Only the orchestrator chooses the route.

        approve moves to testing. request_changes returns to implementation, or
        fails once the review budget is spent.
        """
        current = self.load(project_id)
        if current.stage is not Stage.REVIEWING:
            raise IllegalTransitionError("reviews are applied in the reviewing stage")
        evidence = {
            "review_verdict": verdict,
            "changes_sha256": changes_sha256,
            "review_sha256": review_sha256,
        }
        if verdict == "approve":
            target = Stage.TESTING
        elif verdict == "request_changes":
            target = (
                Stage.FAILED
                if current.attempts + 1 >= MAX_REVIEW_ROUNDS
                else Stage.IMPLEMENTING
            )
        else:
            raise ValueError(f"unknown verdict {verdict!r}")
        return self._move(project_id, target, artifact=None, evidence=evidence)

    def submit(
        self, project_id: str, target: Stage, artifact_text: str
    ) -> ProjectState:
        """Enter an approval stage with an artifact and open its gate.

        The artifact text is stored by digest before the transition. If the
        gate files can't be written afterwards, ensure_pending_gate() repairs
        them from the stored content.
        """
        gate = STAGE_GATE.get(target)
        if gate is None:
            raise ValueError(f"{target.value} is not an approval stage")
        name = GATE_ARTIFACT[gate]
        digest = sha256_text(artifact_text)
        self._store.put_artifact(digest, artifact_text)
        working = self._move(project_id, target, artifact=(name, digest))
        gates.write_pending(self._approvals, project_id, gate, digest)
        gates.ensure_review_copy(self._approvals, project_id, name, artifact_text)
        return working

    def approved_text(self, project_id: str, gate: str) -> str:
        """Return the artifact text behind an approved gate.

        Raises GateNotApproved or GateRejected if the gate isn't approved, so
        downstream agents can never consume unapproved content.
        """
        state = self.load(project_id)
        name = GATE_ARTIFACT[gate]
        digest = state.artifact_hashes.get(name)
        if digest is None:
            raise GateError(f"no {name} artifact recorded")
        gates.read_decision(self._approvals, project_id, gate, digest)
        text = self._store.get_artifact(digest)
        if text is None:
            raise GateError(f"content for approved {name} is missing")
        return text

    def reject(self, project_id: str, reason: str) -> ProjectState:
        """Explicitly reject a project. Recorded as a human action."""
        if not reason or not reason.strip():
            raise ValueError("a rejection needs a non-empty reason")
        current = self.load(project_id)
        if Stage.REJECTED not in ALLOWED_TRANSITIONS[current.stage]:
            raise IllegalTransitionError(
                f"{current.stage.value} -> rejected is not allowed"
            )
        working = copy.deepcopy(current)
        working.transition(Stage.REJECTED)
        self._commit(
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

    def record_check(self, project_id: str, result: CheckResult) -> None:
        """Audit a verification run. Only valid in the testing stage."""
        current = self.load(project_id)
        if current.stage is not Stage.TESTING:
            raise IllegalTransitionError("checks run only in the testing stage")
        self._commit(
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

    def record_agent_attempt(
        self,
        project_id: str,
        stage: Stage,
        attempt: int,
        agent_name: str,
        *,
        output=None,
        error=None,
    ) -> None:
        """Audit one agent attempt. The stage does not change.

        stage must be the project's current stage, so an attempt is always
        recorded against the stage it belongs to. Raw model text is stored
        as a hash.
        """
        current = self.load(project_id)
        if current.stage is not stage:
            raise IllegalTransitionError(
                f"{agent_name} attempts belong to {stage.value}; "
                f"project is in {current.stage.value}"
            )
        if (output is None) == (error is None):
            raise ValueError("pass exactly one of output or error")

        if output is not None:
            payload = {
                "stage": stage.value,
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
                "stage": stage.value,
                "agent": agent_name,
                "attempt": attempt,
                "outcome": "provider_error",
                "error_type": type(error).__name__,
                "provider": error.provider,
                "model": error.model,
                "status_code": error.status_code,
                "message": error.message,
            }

        self._commit(
            current.stage,
            copy.deepcopy(current),
            AuditEvent(project_id, "agent_attempt", ACTOR, payload),
        )

    def record_task_checkpoint(
        self,
        project_id: str,
        *,
        task_id: str,
        task_index: int,
        plan_sha256: str,
        task_input_sha256: str,
        output_text: str,
    ) -> str:
        """Persist a completed implementation task."""

        if (
            not isinstance(task_id, str)
            or not task_id
            or task_id != task_id.strip()
        ):
            raise ValueError("task_id must be a non-empty trimmed string")

        if (
            not isinstance(task_index, int)
            or isinstance(task_index, bool)
            or task_index < 0
        ):
            raise ValueError("task_index must be a non-negative integer")

        if not _valid_sha256(plan_sha256):
            raise ValueError("plan_sha256 must be a lowercase SHA-256 hash")

        if not _valid_sha256(task_input_sha256):
            raise ValueError(
                "task_input_sha256 must be a lowercase SHA-256 hash"
            )

        if not isinstance(output_text, str):
            raise ValueError("output_text must be a string")

        current = self.load(project_id)

        if current.stage is not Stage.IMPLEMENTING:
            raise IllegalTransitionError(
                "task checkpoints can only be recorded during implementation"
            )

        expected_version = self._store.get_version(project_id)

        if expected_version is None:
            raise ValueError(f"unknown project {project_id!r}")

        output_sha256 = self.stash_artifact(output_text)

        event = AuditEvent(
            project_id,
            "implementation_task_completed",
            ACTOR,
            {
                "task_id": task_id,
                "task_index": task_index,
                "plan_sha256": plan_sha256,
                "task_input_sha256": task_input_sha256,
                "output_sha256": output_sha256,
            },
        )

        self._store.commit_task_checkpoint(
            copy.deepcopy(current),
            event,
            task_id=task_id,
            task_index=task_index,
            plan_sha256=plan_sha256,
            expected_version=expected_version,
            lease=self._lease,
        )

        return output_sha256

    def get_task_checkpoints(
        self,
        project_id: str,
        plan_sha256: str,
    ) -> list[dict]:
        """Retrieve verified task checkpoints for one approved plan."""

        if not _valid_sha256(plan_sha256):
            raise ValueError("plan_sha256 must be a lowercase SHA-256 hash")

        checkpoints = []
        seen_ids = set()
        seen_indexes = set()

        for event in self.read_events(project_id):
            if event.get("event_type") != (
                "implementation_task_completed"
            ):
                continue

            payload = event.get("payload")

            if not isinstance(payload, dict):
                raise GateError("checkpoint has an invalid payload")

            checkpoint_plan = payload.get("plan_sha256")

            if not _valid_sha256(checkpoint_plan):
                raise GateError("checkpoint has an invalid plan hash")

            if checkpoint_plan != plan_sha256:
                continue

            task_id = payload.get("task_id")
            task_index = payload.get("task_index")
            task_input_sha256 = payload.get("task_input_sha256")
            output_sha256 = payload.get("output_sha256")

            if (
                not isinstance(task_id, str)
                or not task_id
                or task_id != task_id.strip()
            ):
                raise GateError("checkpoint has an invalid task ID")

            if (
                not isinstance(task_index, int)
                or isinstance(task_index, bool)
                or task_index < 0
            ):
                raise GateError("checkpoint has an invalid task index")

            if not _valid_sha256(task_input_sha256):
                raise GateError(
                    "checkpoint has an invalid task input hash"
                )

            if not _valid_sha256(output_sha256):
                raise GateError("checkpoint has an invalid output hash")

            if task_id in seen_ids:
                raise GateError(
                    f"duplicate checkpoint task ID: {task_id}"
                )

            if task_index in seen_indexes:
                raise GateError(
                    f"duplicate checkpoint task index: {task_index}"
                )

            try:
                artifact = self.get_artifact(output_sha256)
            except GateError as exc:
                raise GateError(
                    f"checkpoint artifact is missing: {output_sha256}"
                ) from exc
            except ValueError as exc:
                raise GateError(
                    f"checkpoint artifact is corrupted: {output_sha256}"
                ) from exc

            if artifact is None:
                raise GateError(
                    f"checkpoint artifact is missing: {output_sha256}"
                )

            seen_ids.add(task_id)
            seen_indexes.add(task_index)
            checkpoints.append(payload)

        checkpoints.sort(key=lambda item: item["task_index"])

        return checkpoints
    def ensure_pending_gate(self, project_id: str) -> Path | None:
        """Repair the gate file and review copy for the current approval stage.

        Rebuilds both from the stored artifact. Never changes an existing
        decision or an existing review copy.
        """
        state = self.load(project_id)
        gate = STAGE_GATE.get(state.stage)
        if gate is None:
            return None
        name = GATE_ARTIFACT[gate]
        digest = state.artifact_hashes.get(name)
        if digest is None:
            raise GateError(f"{state.stage.value} has no recorded artifact")
        text = self._store.get_artifact(digest)
        if text is None:
            raise GateError(f"content for {name} is missing; cannot repair")
        gates.ensure_review_copy(self._approvals, project_id, name, text)
        return gates.ensure_pending(self._approvals, project_id, gate, digest)

    # Internal

    def _check_gate(self, state: ProjectState, gate: str) -> GateRecord:
        name = GATE_ARTIFACT[gate]
        expected = state.artifact_hashes.get(name)
        if expected is None:
            raise GateError(f"no {name} artifact recorded for the {gate} gate")
        return gates.read_decision(self._approvals, state.project_id, gate, expected)

    def _record_gate_rejection(
        self, current: ProjectState, gate: str, record: GateRecord
    ) -> None:
        working = copy.deepcopy(current)
        working.transition(Stage.REJECTED)
        self._commit(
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

    def get_artifact(self, digest: str) -> str:
        """Retrieve and verify a content-addressed artifact."""
        text = self._store.get_artifact(digest)

        if text is None:
            raise GateError(f"artifact not found: {digest}")

        return text


    def read_events(self, project_id: str) -> list[dict]:
        """Return the project's persisted audit history."""
        return self._store.read_events(project_id)