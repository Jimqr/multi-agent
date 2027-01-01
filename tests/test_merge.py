
import json

import pytest

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from app.backends.schemas import (
    ChangeSet,
    CheckResult,
    FileOperation,
    MergeCandidate,
    ReviewResult,
    canonical_json,
)
from app.control.gates import GateNotApproved, GateRejected
from app.control.merge import MergeFailedError, merge_project
from app.control.orchestrator import Orchestrator
from app.control.state import Stage
from app.control.store import Store


PROJECT = "merge-test"


def approve_gate(root, gate, decision="approved"):
    path = root / PROJECT / f"{gate}.json"
    data = json.loads(path.read_text())
    data.update(
        decision=decision,
        reviewer="human",
        comment="Reviewed",
    )
    path.write_text(json.dumps(data))


def make_candidate():
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="hello.txt",
                content="Hello, world!\n",
            )
        ]
    )

    review = ReviewResult(
        verdict="approve",
        summary="Changes are acceptable",
        findings=[],
    )

    test = CheckResult(
        status="passed",
        exit_code=0,
        stdout="1 passed",
        stderr="",
        stdout_truncated=False,
        stderr_truncated=False,
        isolation="process_only",
    )

    return MergeCandidate(
        changes=changes,
        review=review,
        test=test,
        baseline_snapshot={"hello.txt": "missing"},
    )


@pytest.fixture
def merge_env(tmp_path):
    store = Store(tmp_path / "state.db")
    approvals = tmp_path / "approvals"
    orch = Orchestrator(store, approvals)

    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)

    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        "requirements",
    )
    approve_gate(approvals, "scope")

    orch.submit(
        PROJECT,
        Stage.AWAITING_PLAN_APPROVAL,
        "plan",
    )
    approve_gate(approvals, "plan")

    orch.advance(PROJECT, Stage.IMPLEMENTING)
    orch.advance(PROJECT, Stage.REVIEWING)
    orch.advance(PROJECT, Stage.TESTING)

    project_root = tmp_path / "project"
    project_root.mkdir()

    candidate = make_candidate()

    orch.submit(
        PROJECT,
        Stage.AWAITING_MERGE_APPROVAL,
        canonical_json(candidate),
    )

    yield orch, store, approvals, project_root

    store.close()


def test_successful_merge_applies_changes_and_updates_state(merge_env):
    orch, store, approvals, project_root = merge_env

    approve_gate(approvals, "merge")

    state = merge_project(orch, PROJECT, project_root)

    assert state.stage is Stage.MERGED
    assert store.load_state(PROJECT).stage is Stage.MERGED
    assert (project_root / "hello.txt").read_text() == "Hello, world!\n"


def test_merge_is_blocked_while_approval_is_pending(merge_env):
    orch, store, _, project_root = merge_env

    with pytest.raises(GateNotApproved):
        merge_project(orch, PROJECT, project_root)

    assert store.load_state(PROJECT).stage is Stage.AWAITING_MERGE_APPROVAL
    assert not (project_root / "hello.txt").exists()


def test_rejected_merge_is_not_applied(merge_env):
    orch, store, approvals, project_root = merge_env

    approve_gate(approvals, "merge", decision="rejected")

    with pytest.raises(GateRejected):
        merge_project(orch, PROJECT, project_root)

    assert store.load_state(PROJECT).stage is Stage.AWAITING_MERGE_APPROVAL
    assert not (project_root / "hello.txt").exists()


def test_stale_project_file_blocks_merge(merge_env):
    orch, store, approvals, project_root = merge_env

    approve_gate(approvals, "merge")

    # The approved candidate expects this file not to exist.
    target = project_root / "hello.txt"
    target.write_text("Unexpected content\n")

    with pytest.raises(MergeFailedError):
        merge_project(orch, PROJECT, project_root)

    assert target.read_text() == "Unexpected content\n"
    assert store.load_state(PROJECT).stage is Stage.AWAITING_MERGE_APPROVAL


def test_filesystem_rolls_back_if_state_transition_fails(
    merge_env,
    monkeypatch,
):
    orch, store, approvals, project_root = merge_env

    approve_gate(approvals, "merge")

    def fail_advance(*args, **kwargs):
        raise RuntimeError("simulated state transition failure")

    monkeypatch.setattr(orch, "advance", fail_advance)

    with pytest.raises(RuntimeError, match="simulated state transition failure"):
        merge_project(orch, PROJECT, project_root)

    # The file must be removed because the state transition failed.
    assert not (project_root / "hello.txt").exists()
    assert store.load_state(PROJECT).stage is Stage.AWAITING_MERGE_APPROVAL


def test_concurrent_merges_allow_only_one_success(merge_env):
    orch, store, approvals, project_root = merge_env

    approve_gate(approvals, "merge")

    db_path = store.path
    barrier = Barrier(2)

    def attempt_merge():
        # Each worker must have its own SQLite connection.
        worker_store = Store(db_path)
        try:
            worker_orch = Orchestrator(worker_store, approvals)

            barrier.wait()

            try:
                merge_project(worker_orch, PROJECT, project_root)
                return "merged"
            except MergeFailedError:
                return "rejected"
        finally:
            worker_store.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(
            lambda _: attempt_merge(),
            range(2),
        ))

    assert results.count("merged") == 1
    assert results.count("rejected") == 1

    assert store.load_state(PROJECT).stage is Stage.MERGED
    assert (project_root / "hello.txt").read_text() == "Hello, world!\n"