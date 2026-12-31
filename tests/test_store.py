import pytest

from app.control.audit import AuditEvent
from app.control.state import ProjectState, Stage
from app.control.store import ProjectExistsError, Store


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "t.db")
    yield s
    s.close()


def test_create_project_writes_state_and_event(store):
    state = ProjectState("p1", stage=Stage.CREATED)
    store.create_project(state, AuditEvent("p1", "project_created", "orchestrator"))
    assert store.load_state("p1").stage == Stage.CREATED
    assert [e["event_type"] for e in store.read_events("p1")] == ["project_created"]


def test_create_project_rejects_duplicates(store):
    store.create_project(
        ProjectState("p1"), AuditEvent("p1", "project_created", "orchestrator")
    )
    with pytest.raises(ProjectExistsError):
        store.create_project(
            ProjectState("p1"), AuditEvent("p1", "project_created", "orchestrator")
        )
    assert len(store.read_events("p1")) == 1


def test_commit_writes_state_and_event_together(store):
    store.create_project(
        ProjectState("p1"), AuditEvent("p1", "project_created", "orchestrator")
    )
    store.commit(
        Stage.CREATED,
        ProjectState("p1", stage=Stage.PLANNING),
        AuditEvent("p1", "stage_changed", "orchestrator", {"to": "planning"}),
    )
    assert store.load_state("p1").stage == Stage.PLANNING
    assert [e["event_type"] for e in store.read_events("p1")] == [
        "project_created",
        "stage_changed",
    ]


def test_commit_rejects_mismatched_project_ids(store):
    store.create_project(
        ProjectState("p1"), AuditEvent("p1", "project_created", "orchestrator")
    )
    with pytest.raises(ValueError):
        store.commit(
            Stage.CREATED,
            ProjectState("p1", stage=Stage.PLANNING),
            AuditEvent("p2", "stage_changed", "orchestrator"),
        )
    assert store.load_state("p1").stage == Stage.CREATED


def test_failed_event_write_rolls_back_state(store, monkeypatch):
    store.create_project(
        ProjectState("p1"), AuditEvent("p1", "project_created", "orchestrator")
    )

    def fail(*args, **kwargs):
        raise RuntimeError("disk error")

    monkeypatch.setattr(store, "_write_event", fail)
    with pytest.raises(RuntimeError):
        store.commit(
            Stage.CREATED,
            ProjectState("p1", stage=Stage.PLANNING),
            AuditEvent("p1", "stage_changed", "orchestrator"),
        )
    monkeypatch.undo()

    assert store.load_state("p1").stage == Stage.CREATED
    assert len(store.read_events("p1")) == 1
    
def test_state_round_trip(store):
    s = ProjectState("p1", stage=Stage.REVIEWING, attempts=2, artifact_hashes={"plan": "abc"})
    store.create_project(s, AuditEvent("p1", "project_created", "orchestrator"))
    assert store.load_state("p1") == s


def test_load_missing_project_returns_none(store):
    assert store.load_state("nope") is None