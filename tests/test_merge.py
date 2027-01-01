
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

from app.control.orchestrator import Orchestrator
from app.control.state import Stage
from app.control.store import Store
from app.control.merge import (
    MergeFailedError,
    merge_project,
    recover_pending_merges,
)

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

    monkeypatch.setattr(orch, "advance_merge", fail_advance)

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

def test_recovery_restores_prepared_merge(merge_env):
    orch, store, _, project_root = merge_env

    (project_root / "existing.bin").write_bytes(b"replacement")
    (project_root / "new.txt").write_text("created by interrupted merge")

    transaction_id = "recovery-test-1"

    store.prepare_merge(
        transaction_id,
        PROJECT,
        str(project_root.resolve()),
        "a" * 64,
        {
            "existing.bin": (b"\x00\xfforiginal", 0o640),
            "new.txt": None,
        },
        [],
    )

    recovered = recover_pending_merges(orch, project_root)

    assert recovered == [transaction_id]
    assert (project_root / "existing.bin").read_bytes() == b"\x00\xfforiginal"
    assert (project_root / "existing.bin").stat().st_mode & 0o777 == 0o640
    assert not (project_root / "new.txt").exists()
    assert store.get_merge_journals(str(project_root.resolve())) == []


def test_recovery_does_not_undo_committed_merge(merge_env):
    orch, store, approvals, project_root = merge_env

    approve_gate(approvals, "merge")
    merge_project(orch, PROJECT, project_root)

    journals = store.get_merge_journals(str(project_root.resolve()))

    assert len(journals) == 1
    assert journals[0]["status"] == "committed"

    transaction_id = journals[0]["transaction_id"]

    recovered = recover_pending_merges(orch, project_root)

    assert recovered == [transaction_id]
    assert (project_root / "hello.txt").read_text() == "Hello, world!\n"
    assert store.load_state(PROJECT).stage is Stage.MERGED
    assert store.get_merge_journals(str(project_root.resolve())) == []


def test_recovery_failure_preserves_prepared_journal(
    merge_env,
    monkeypatch,
):
    orch, store, _, project_root = merge_env

    (project_root / "new.txt").write_text("created")

    transaction_id = "recovery-test-failure"

    store.prepare_merge(
        transaction_id,
        PROJECT,
        str(project_root.resolve()),
        "b" * 64,
        {"new.txt": None},
        [],
    )

    from app.backends.filesystem import FileSystemBackend, StagingError

    def fail_restore(*args, **kwargs):
        raise StagingError("simulated restoration failure")

    monkeypatch.setattr(
        FileSystemBackend,
        "restore_journal",
        fail_restore,
    )

    with pytest.raises(MergeFailedError, match="cannot recover merge"):
        recover_pending_merges(orch, project_root)

    journals = store.get_merge_journals(str(project_root.resolve()))

    assert len(journals) == 1
    assert journals[0]["status"] == "prepared"
    assert (project_root / "new.txt").read_text() == "created"


def test_recovery_is_scoped_to_project_root(merge_env, tmp_path):
    orch, store, _, project_root = merge_env

    other_root = tmp_path / "other-project"
    other_root.mkdir()

    first_id = "recovery-scope-1"
    second_id = "recovery-scope-2"

    (project_root / "first.txt").write_text("created")
    (other_root / "second.txt").write_text("created")

    store.prepare_merge(
        first_id,
        PROJECT,
        str(project_root.resolve()),
        "c" * 64,
        {"first.txt": None},
        [],
    )

    store.prepare_merge(
        second_id,
        PROJECT,
        str(other_root.resolve()),
        "d" * 64,
        {"second.txt": None},
        [],
    )

    recovered = recover_pending_merges(orch, project_root)

    assert recovered == [first_id]
    assert not (project_root / "first.txt").exists()
    assert (other_root / "second.txt").read_text() == "created"

    remaining = store.get_merge_journals(str(other_root.resolve()))

    assert len(remaining) == 1
    assert remaining[0]["transaction_id"] == second_id
    assert remaining[0]["status"] == "prepared"

def test_merge_automatically_recovers_interrupted_transaction(merge_env):
    orch, store, approvals, project_root = merge_env

    # Simulate filesystem changes from an interrupted earlier merge.
    (project_root / "hello.txt").write_text("partial merge")

    transaction_id = "interrupted-merge"

    store.prepare_merge(
        transaction_id,
        PROJECT,
        str(project_root.resolve()),
        "e" * 64,
        {"hello.txt": None},
        [],
    )

    approve_gate(approvals, "merge")

    state = merge_project(orch, PROJECT, project_root)

    # The interrupted file was removed before the new merge proceeded.
    assert state.stage is Stage.MERGED
    assert (project_root / "hello.txt").read_text() == "Hello, world!\n"

    journals = store.get_merge_journals(str(project_root.resolve()))

    # The old journal was recovered and the new one committed.
    assert len(journals) == 1
    assert journals[0]["status"] == "committed"
    assert journals[0]["transaction_id"] != transaction_id