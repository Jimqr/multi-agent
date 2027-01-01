
import time

import pytest

from app.control.orchestrator import Orchestrator
from app.control.state import Stage
from app.control.store import (
    ConcurrencyError,
    LeaseLostError,
    LeaseUnavailableError,
    Store,
)


def make_project(tmp_path):
    store = Store(tmp_path / "state.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project("lease-test")
    orch.advance("lease-test", Stage.PLANNING)
    return store


def test_acquire_and_release_lease(tmp_path):
    store = make_project(tmp_path)

    lease = store.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
    )

    store.verify_stage_lease(lease)

    assert store.release_stage_lease(lease) is True

    with pytest.raises(LeaseLostError):
        store.verify_stage_lease(lease)

    store.close()


def test_second_worker_cannot_acquire_active_lease(tmp_path):
    store1 = make_project(tmp_path)
    store2 = Store(tmp_path / "state.db")

    store1.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
    )

    with pytest.raises(LeaseUnavailableError):
        store2.acquire_stage_lease(
            "lease-test",
            Stage.PLANNING,
        )

    store1.close()
    store2.close()


def test_expired_lease_can_be_taken_over_with_new_generation(tmp_path):
    store1 = make_project(tmp_path)
    store2 = Store(tmp_path / "state.db")

    old_lease = store1.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
        ttl_seconds=0.05,
    )

    time.sleep(0.08)

    new_lease = store2.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
    )

    assert new_lease.generation == old_lease.generation + 1

    with pytest.raises(LeaseLostError):
        store1.verify_stage_lease(old_lease)

    store1.close()
    store2.close()


def test_old_worker_cannot_release_new_workers_lease(tmp_path):
    store1 = make_project(tmp_path)
    store2 = Store(tmp_path / "state.db")

    old_lease = store1.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
        ttl_seconds=0.05,
    )

    time.sleep(0.08)

    new_lease = store2.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
    )

    assert store1.release_stage_lease(old_lease) is False
    store2.verify_stage_lease(new_lease)

    store1.close()
    store2.close()


def test_lease_cannot_be_acquired_for_wrong_stage(tmp_path):
    store = make_project(tmp_path)

    with pytest.raises(ConcurrencyError):
        store.acquire_stage_lease(
            "lease-test",
            Stage.IMPLEMENTING,
        )

    store.close()


def test_lease_can_be_renewed(tmp_path):
    store = make_project(tmp_path)

    lease = store.acquire_stage_lease(
        "lease-test",
        Stage.PLANNING,
        ttl_seconds=0.05,
    )

    renewed = store.renew_stage_lease(
        lease,
        ttl_seconds=5,
    )

    assert renewed.generation == lease.generation
    assert renewed.expires_at > lease.expires_at

    store.verify_stage_lease(renewed)
    store.close()

