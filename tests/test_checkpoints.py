
import json
import time
import pytest

from app.control.audit import AuditEvent, sha256_text
from app.control.gates import GateError
from app.control.orchestrator import Orchestrator
from app.control.state import ProjectState, Stage
from app.control.store import (
    CheckpointConflictError,
    ConcurrencyError,
    LeaseLostError,
    Store,
)
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

PROJECT_ID = "checkpoint-test"
PLAN_HASH = "a" * 64
INPUT_HASH = "b" * 64


def make_orchestrator(db_path):
    store = Store(db_path)
    orch = Orchestrator(store, db_path.parent / "approvals")

    store.create_project(
        ProjectState(
            PROJECT_ID,
            stage=Stage.IMPLEMENTING,
        ),
        AuditEvent(PROJECT_ID, "project_created", "test"),
    )

    return store, orch


def record(orch, **overrides):
    values = {
        "task_id": "task-1",
        "task_index": 0,
        "plan_sha256": PLAN_HASH,
        "task_input_sha256": INPUT_HASH,
        "output_text": '{"changes": []}',
    }
    values.update(overrides)
    return orch.record_task_checkpoint(PROJECT_ID, **values)


def test_checkpoint_rejects_invalid_hashes(tmp_path):
    store, orch = make_orchestrator(tmp_path / "test.db")

    try:
        with pytest.raises(ValueError, match="plan_sha256"):
            record(orch, plan_sha256="not-a-hash")

        with pytest.raises(ValueError, match="task_input_sha256"):
            record(orch, task_input_sha256="F" * 64)

        assert orch.get_task_checkpoints(PROJECT_ID, PLAN_HASH) == []
    finally:
        store.close()


@pytest.mark.parametrize("index", [-1, True, 1.5, "0"])
def test_checkpoint_rejects_invalid_task_index(tmp_path, index):
    store, orch = make_orchestrator(tmp_path / "test.db")

    try:
        with pytest.raises(ValueError, match="task_index"):
            record(orch, task_index=index)

        assert orch.get_task_checkpoints(PROJECT_ID, PLAN_HASH) == []
    finally:
        store.close()


def test_checkpoint_rejects_duplicate_task_id(tmp_path):
    store, orch = make_orchestrator(tmp_path / "test.db")

    try:
        record(orch)

        with pytest.raises(CheckpointConflictError):
            record(
                orch,
                task_id="task-1",
                task_index=1,
            )

        checkpoints = orch.get_task_checkpoints(PROJECT_ID, PLAN_HASH)
        assert len(checkpoints) == 1
        assert checkpoints[0]["task_index"] == 0
    finally:
        store.close()


def test_checkpoint_rejects_duplicate_task_index(tmp_path):
    store, orch = make_orchestrator(tmp_path / "test.db")

    try:
        record(orch)

        with pytest.raises(CheckpointConflictError):
            record(
                orch,
                task_id="task-2",
                task_index=0,
            )

        checkpoints = orch.get_task_checkpoints(PROJECT_ID, PLAN_HASH)
        assert len(checkpoints) == 1
        assert checkpoints[0]["task_id"] == "task-1"
    finally:
        store.close()


def test_two_store_connections_cannot_checkpoint_same_task(tmp_path):
    db_path = tmp_path / "concurrent.db"

    store1, orch1 = make_orchestrator(db_path)

    # A second connection observes the same persisted project.
    store2 = Store(db_path)
    orch2 = Orchestrator(store2, tmp_path / "approvals")

    try:
        first_hash = record(orch1)

        with pytest.raises(CheckpointConflictError):
            record(orch2)

        checkpoints = orch1.get_task_checkpoints(
            PROJECT_ID,
            PLAN_HASH,
        )

        assert len(checkpoints) == 1
        assert checkpoints[0]["output_sha256"] == first_hash

    finally:
        store1.close()
        store2.close()


def test_checkpoint_recovery_rejects_missing_artifact(tmp_path):
    store, orch = make_orchestrator(tmp_path / "test.db")

    try:
        # Insert a structurally valid checkpoint event that references
        # an artifact that was never stored.
        missing_hash = sha256_text("missing artifact")

        event = AuditEvent(
            PROJECT_ID,
            "implementation_task_completed",
            "test",
            {
                "task_id": "task-1",
                "task_index": 0,
                "plan_sha256": PLAN_HASH,
                "task_input_sha256": INPUT_HASH,
                "output_sha256": missing_hash,
            },
        )

        store._conn.execute(
            "INSERT INTO audit_events (project_id, event_json) VALUES (?, ?)",
            (PROJECT_ID, event.to_json()),
        )

        with pytest.raises(
            GateError,
            match="checkpoint artifact is missing",
        ):
            orch.get_task_checkpoints(PROJECT_ID, PLAN_HASH)
    
    finally:
        store.close()


def test_checkpoint_recovery_rejects_duplicate_indexes(tmp_path):
    store, orch = make_orchestrator(tmp_path / "test.db")

    try:
        record(orch)

        second_output = '{"changes": [{"path": "other.py"}]}'
        second_hash = orch.stash_artifact(second_output)

        duplicate = AuditEvent(
            PROJECT_ID,
            "implementation_task_completed",
            "test",
            {
                "task_id": "task-2",
                "task_index": 0,
                "plan_sha256": PLAN_HASH,
                "task_input_sha256": INPUT_HASH,
                "output_sha256": second_hash,
            },
        )

        store._conn.execute(
            "INSERT INTO audit_events (project_id, event_json) VALUES (?, ?)",
            (PROJECT_ID, duplicate.to_json()),
        )

        with pytest.raises(GateError, match="duplicate checkpoint task index"):
            orch.get_task_checkpoints(PROJECT_ID, PLAN_HASH)

    finally:
        store.close()

def test_simultaneous_checkpoint_writers(tmp_path):
    db_path = tmp_path / "simultaneous.db"

    store, orch = make_orchestrator(db_path)
    store.close()

    barrier = Barrier(2)

    def attempt():
        worker_store = Store(db_path)
        worker_orch = Orchestrator(
            worker_store,
            tmp_path / "approvals",
        )

        try:
            barrier.wait()

            record(worker_orch)
            return "success"

        except (CheckpointConflictError, ConcurrencyError):
            return "rejected"

        finally:
            worker_store.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(attempt),
            executor.submit(attempt),
        ]

        results = [future.result() for future in futures]

    assert results.count("success") == 1
    assert results.count("rejected") == 1

    verify_store = Store(db_path)

    try:
        verify_orch = Orchestrator(
            verify_store,
            tmp_path / "approvals",
        )

        checkpoints = verify_orch.get_task_checkpoints(
            PROJECT_ID,
            PLAN_HASH,
        )

        assert len(checkpoints) == 1

    finally:
        verify_store.close()
        
def test_expired_worker_cannot_record_task_checkpoint(tmp_path):
    store, orch = make_orchestrator(tmp_path / "test.db")

    try:
        old_lease = store.acquire_stage_lease(
            PROJECT_ID,
            Stage.IMPLEMENTING,
            ttl_seconds=0.05,
        )
        old_worker = orch.with_lease(old_lease)

        time.sleep(0.08)

        new_lease = store.acquire_stage_lease(
            PROJECT_ID,
            Stage.IMPLEMENTING,
        )

        with pytest.raises(LeaseLostError):
            record(old_worker)

        assert orch.get_task_checkpoints(
            PROJECT_ID,
            PLAN_HASH,
        ) == []

        store.verify_stage_lease(new_lease)

    finally:
        store.close()