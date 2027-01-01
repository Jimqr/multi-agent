import time

import pytest

from app.control.orchestrator import Orchestrator
from app.control.state import Stage
from app.control.store import LeaseLostError, Store


def make_project(tmp_path):
    store = Store(tmp_path / "state.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project("lease-test")
    orch.advance("lease-test", Stage.PLANNING)
    return store, orch


def submit_scope(orch):
    return orch.submit(
        "lease-test",
        Stage.AWAITING_SCOPE_APPROVAL,
        '{"scope": ["app/main.py"]}',
    )


def test_lease_bound_orchestrator_can_commit(tmp_path):
    store, orch = make_project(tmp_path)

    lease = store.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
    )
    worker = orch.with_lease(lease)

    state = submit_scope(worker)

    assert state.stage is Stage.AWAITING_SCOPE_APPROVAL
    assert store.load_state("lease-test").stage is (
        Stage.AWAITING_SCOPE_APPROVAL
    )

    store.close()


def test_expired_worker_cannot_commit_transition(tmp_path):
    store, orch = make_project(tmp_path)

    old_lease = store.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
        ttl_seconds=0.05,
    )
    old_worker = orch.with_lease(old_lease)

    time.sleep(0.08)

    new_lease = store.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
    )

    with pytest.raises(LeaseLostError):
        submit_scope(old_worker)

    assert store.load_state("lease-test").stage is Stage.PLANNING
    store.verify_stage_lease(new_lease)

    store.close()


def test_expired_worker_cannot_record_agent_attempt(tmp_path):
    store, orch = make_project(tmp_path)

    old_lease = store.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
        ttl_seconds=0.05,
    )
    old_worker = orch.with_lease(old_lease)

    time.sleep(0.08)

    store.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
    )

    with pytest.raises(LeaseLostError):
        old_worker.record_agent_attempt(
            "lease-test",
            Stage.PLANNING,
            1,
            "planner",
            error=type(
                "ProviderError",
                (),
                {
                    "provider": "test",
                    "model": "test",
                    "status_code": 500,
                    "message": "simulated failure",
                },
            )(),
        )

    events = store.read_events("lease-test")
    assert not any(
        event.get("event_type") == "agent_attempt"
        for event in events
    )

    store.close()


def test_unbound_orchestrator_still_works(tmp_path):
    store, orch = make_project(tmp_path)

    state = submit_scope(orch)

    assert state.stage is Stage.AWAITING_SCOPE_APPROVAL

    store.close()