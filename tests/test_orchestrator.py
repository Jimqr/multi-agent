import json

import pytest

from app.control import gates
from app.control.audit import sha256_text
from app.control.gates import GateError, GateNotApproved, GateRejected
from app.control.orchestrator import Orchestrator
from app.control.state import IllegalTransitionError, ProjectState, Stage
from app.control.store import ConcurrencyError, Store


def _approve(root, project, gate, decision="approved", reviewer="human", comment="ok"):
    path = root / project / f"{gate}.json"
    data = json.loads(path.read_text())
    data.update(decision=decision, reviewer=reviewer, comment=comment)
    path.write_text(json.dumps(data))


def _events(store, project):
    return [e["event_type"] for e in store.read_events(project)]


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "t.db")
    root = tmp_path / "approvals"
    yield Orchestrator(store, root), store, root
    store.close()


def _to_scope_gate(orch, text="requirements v1"):
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    orch.submit("p1", Stage.AWAITING_SCOPE_APPROVAL, text)

def test_full_gated_path_reaches_merged(env):
    orch, store, root = env
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    orch.submit("p1", Stage.AWAITING_SCOPE_APPROVAL, "requirements v1")
    _approve(root, "p1", "scope")
    orch.submit("p1", Stage.AWAITING_PLAN_APPROVAL, "plan v1")
    _approve(root, "p1", "plan")
    orch.advance("p1", Stage.IMPLEMENTING)
    orch.advance("p1", Stage.REVIEWING)
    orch.advance("p1", Stage.TESTING)
    orch.submit("p1", Stage.AWAITING_MERGE_APPROVAL, "changes v1")
    _approve(root, "p1", "merge")
    orch.advance("p1", Stage.MERGED)

    assert store.load_state("p1").stage == Stage.MERGED
    used = [
        e["payload"]["gate"]
        for e in store.read_events("p1")
        if "gate" in e["payload"]
    ]
    assert used == ["scope", "plan", "merge"]

def test_invalid_transition_writes_nothing(env):
    orch, store, _ = env
    orch.create_project("p1")
    with pytest.raises(IllegalTransitionError):
        orch.advance("p1", Stage.IMPLEMENTING)
    assert store.load_state("p1").stage == Stage.CREATED
    assert _events(store, "p1") == ["project_created"]


def test_submit_stores_hash_and_creates_pending_gate(env):
    orch, store, root = env
    _to_scope_gate(orch, "requirements v1")
    state = store.load_state("p1")
    assert state.stage == Stage.AWAITING_SCOPE_APPROVAL
    assert state.artifact_hashes["requirements"] == sha256_text("requirements v1")
    data = json.loads((root / "p1" / "scope.json").read_text())
    assert data["decision"] == "pending"


def test_advance_refuses_approval_and_rejected_targets(env):
    orch, _, _ = env
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    with pytest.raises(ValueError):
        orch.advance("p1", Stage.AWAITING_SCOPE_APPROVAL)
    with pytest.raises(ValueError):
        orch.advance("p1", Stage.REJECTED)


def test_missing_approval_blocks_next_stage(env):
    orch, store, _ = env
    _to_scope_gate(orch)
    with pytest.raises(GateNotApproved):
        orch.submit("p1", Stage.AWAITING_PLAN_APPROVAL, "plan v1")
    assert store.load_state("p1").stage == Stage.AWAITING_SCOPE_APPROVAL


def test_approved_gate_allows_next_transition(env):
    orch, store, root = env
    _to_scope_gate(orch)
    _approve(root, "p1", "scope")
    orch.submit("p1", Stage.AWAITING_PLAN_APPROVAL, "plan v1")
    assert store.load_state("p1").stage == Stage.AWAITING_PLAN_APPROVAL


def test_approval_for_old_hash_is_rejected(env):
    orch, store, root = env
    _to_scope_gate(orch, "requirements v1")
    _approve(root, "p1", "scope")
    path = root / "p1" / "scope.json"
    data = json.loads(path.read_text())
    data["artifact_hash"] = sha256_text("requirements v0")
    path.write_text(json.dumps(data))
    with pytest.raises(GateError):
        orch.submit("p1", Stage.AWAITING_PLAN_APPROVAL, "plan v1")
    assert store.load_state("p1").stage == Stage.AWAITING_SCOPE_APPROVAL


def test_rejected_gate_rejects_project_and_records_reason(env):
    orch, store, root = env
    _to_scope_gate(orch)
    _approve(root, "p1", "scope", decision="rejected", comment="out of scope")
    with pytest.raises(GateRejected):
        orch.submit("p1", Stage.AWAITING_PLAN_APPROVAL, "plan v1")
    assert store.load_state("p1").stage == Stage.REJECTED
    last = store.read_events("p1")[-1]
    assert last["event_type"] == "gate_rejected"
    assert last["payload"]["comment"] == "out of scope"
    assert last["payload"]["reviewer"] == "human"


def test_explicit_reject_records_reason(env):
    orch, store, _ = env
    _to_scope_gate(orch)
    orch.reject("p1", "no longer needed")
    assert store.load_state("p1").stage == Stage.REJECTED
    last = store.read_events("p1")[-1]
    assert last["event_type"] == "rejected"
    assert last["payload"]["reason"] == "no longer needed"


def test_reject_requires_reason(env):
    orch, store, _ = env
    orch.create_project("p1")
    with pytest.raises(ValueError):
        orch.reject("p1", "   ")
    assert store.load_state("p1").stage == Stage.CREATED

def test_cannot_reject_a_terminal_project(env):
    orch, _, _ = env
    _to_scope_gate(orch)
    orch.reject("p1", "stop")
    with pytest.raises(IllegalTransitionError):
        orch.reject("p1", "stop again")


def test_can_reject_during_planning_with_reason(env):
    orch, store, _ = env
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    orch.reject("p1", "wrong project")
    assert store.load_state("p1").stage == Stage.REJECTED
    last = store.read_events("p1")[-1]
    assert last["event_type"] == "rejected"
    assert last["actor"] == "human"
    assert last["payload"]["reason"] == "wrong project"
    assert last["payload"]["from"] == "planning"


def test_planning_rejection_requires_non_empty_reason(env):
    orch, store, _ = env
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    for bad in ["", "   "]:
        with pytest.raises(ValueError):
            orch.reject("p1", bad)
    assert store.load_state("p1").stage == Stage.PLANNING


def test_advance_cannot_reject_from_planning(env):
    orch, store, _ = env
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    with pytest.raises(ValueError):
        orch.advance("p1", Stage.REJECTED)
    assert store.load_state("p1").stage == Stage.PLANNING
    assert _events(store, "p1") == ["project_created", "stage_changed"]

def test_failed_commit_leaves_database_unchanged(env, monkeypatch):
    orch, store, _ = env
    orch.create_project("p1")

    def fail(*args, **kwargs):
        raise RuntimeError("disk error")

    monkeypatch.setattr(store, "commit", fail)
    with pytest.raises(RuntimeError):
        orch.advance("p1", Stage.PLANNING)
    monkeypatch.undo()

    assert store.load_state("p1").stage == Stage.CREATED
    assert _events(store, "p1") == ["project_created"]


def test_stale_transition_raises_concurrency_error(env, monkeypatch):
    orch, store, _ = env
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)

    # Simulate a process that read the project before the advance above.
    stale = ProjectState("p1", stage=Stage.CREATED)
    monkeypatch.setattr(orch, "load", lambda project_id: stale)
    with pytest.raises(ConcurrencyError):
        orch.advance("p1", Stage.PLANNING)
    monkeypatch.undo()

    assert store.load_state("p1").stage == Stage.PLANNING
    assert _events(store, "p1") == ["project_created", "stage_changed"]


def test_failed_gate_file_write_is_recoverable(env, monkeypatch):
    orch, store, root = env
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)

    def boom(*args, **kwargs):
        raise OSError("no space left")

    monkeypatch.setattr(gates, "write_pending", boom)
    with pytest.raises(OSError):
        orch.submit("p1", Stage.AWAITING_SCOPE_APPROVAL, "requirements v1")
    monkeypatch.undo()

    # The stage was committed, but the gate file is missing.
    assert store.load_state("p1").stage == Stage.AWAITING_SCOPE_APPROVAL
    assert not (root / "p1" / "scope.json").exists()

    # Repair creates the file. Approval then works normally.
    orch.ensure_pending_gate("p1")
    assert (root / "p1" / "scope.json").exists()
    _approve(root, "p1", "scope")
    orch.submit("p1", Stage.AWAITING_PLAN_APPROVAL, "plan v1")
    assert store.load_state("p1").stage == Stage.AWAITING_PLAN_APPROVAL


def test_ensure_pending_never_overwrites_a_decision(env):
    orch, _, root = env
    _to_scope_gate(orch)
    _approve(root, "p1", "scope")
    orch.ensure_pending_gate("p1")
    data = json.loads((root / "p1" / "scope.json").read_text())
    assert data["decision"] == "approved"


def test_ensure_pending_refuses_mismatched_file(env):
    orch, _, root = env
    _to_scope_gate(orch)
    path = root / "p1" / "scope.json"
    data = json.loads(path.read_text())
    data["artifact_hash"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(GateError):
        orch.ensure_pending_gate("p1")


def test_returned_state_matches_database(env):
    orch, store, _ = env
    orch.create_project("p1")
    returned = orch.advance("p1", Stage.PLANNING)
    assert returned == store.load_state("p1")


def test_task_checkpoint_is_persisted_and_retrievable(env):
    orch, store, _ = env

    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    orch.submit(
        "p1",
        Stage.AWAITING_SCOPE_APPROVAL,
        "requirements",
    )

    _approve(_, "p1", "scope")

    orch.submit(
        "p1",
        Stage.AWAITING_PLAN_APPROVAL,
        "plan",
    )

    _approve(_, "p1", "plan")
    orch.advance("p1", Stage.IMPLEMENTING)

    output = '{"changes": []}'

    digest = orch.record_task_checkpoint(
        "p1",
        task_id="T1",
        task_index=0,
        plan_sha256=sha256_text("plan"),
        task_input_sha256=sha256_text("input"),
        output_text=output,
    )

    checkpoints = orch.get_task_checkpoints(
        "p1",
        sha256_text("plan"),
    )

    assert len(checkpoints) == 1
    assert checkpoints[0]["task_id"] == "T1"
    assert checkpoints[0]["output_sha256"] == digest
    assert orch.get_artifact(digest) == output

    store.close()


def test_task_checkpoints_are_filtered_by_plan(env):
    orch, store, _ = env

    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    orch.submit("p1", Stage.AWAITING_SCOPE_APPROVAL, "requirements")

    _approve(_, "p1", "scope")

    orch.submit("p1", Stage.AWAITING_PLAN_APPROVAL, "plan")
    _approve(_, "p1", "plan")

    orch.advance("p1", Stage.IMPLEMENTING)

    orch.record_task_checkpoint(
        "p1",
        task_id="T1",
        task_index=0,
        plan_sha256=sha256_text("plan-A"),
        task_input_sha256=sha256_text("input"),
        output_text='{"changes": []}',
    )

    assert orch.get_task_checkpoints(
        "p1",
        sha256_text("plan-B"),
    ) == []

    store.close()