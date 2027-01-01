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

def test_prepare_merge_persists_backups_across_restart(tmp_path):
    db_path = tmp_path / "journal.db"
    project_root = tmp_path / "project"

    store = Store(db_path)
    store.create_project(
        ProjectState("p1"),
        AuditEvent("p1", "project_created", "orchestrator"),
    )

    store.prepare_merge(
        transaction_id="tx-1",
        project_id="p1",
        project_root=str(project_root),
        candidate_sha256="a" * 64,
        backups={
            "new.txt": None,
            "data.bin": (b"\x00\xff\x10", 0o640),
        },
        created_dirs=["nested"],
    )
    store.close()

    store = Store(db_path)
    try:
        journals = store.get_pending_merges("p1")

        assert len(journals) == 1
        journal = journals[0]

        assert journal["transaction_id"] == "tx-1"
        assert journal["project_id"] == "p1"
        assert journal["candidate_sha256"] == "a" * 64
        assert journal["backups"] == {
            "new.txt": None,
            "data.bin": (b"\x00\xff\x10", 0o640),
        }
        assert journal["created_dirs"] == ["nested"]
    finally:
        store.close()


def test_prepare_merge_rejects_duplicate_transaction_id(store, tmp_path):
    store.create_project(
        ProjectState("p1"),
        AuditEvent("p1", "project_created", "orchestrator"),
    )

    args = {
        "transaction_id": "tx-1",
        "project_id": "p1",
        "project_root": str(tmp_path / "project"),
        "candidate_sha256": "a" * 64,
        "backups": {"file.txt": None},
        "created_dirs": [],
    }

    store.prepare_merge(**args)

    with pytest.raises(Exception):
        store.prepare_merge(**args)

    assert len(store.get_pending_merges("p1")) == 1


def test_finish_merge_recovery_removes_journal_from_pending(store, tmp_path):
    store.create_project(
        ProjectState("p1"),
        AuditEvent("p1", "project_created", "orchestrator"),
    )

    store.prepare_merge(
        transaction_id="tx-1",
        project_id="p1",
        project_root=str(tmp_path / "project"),
        candidate_sha256="b" * 64,
        backups={"file.txt": None},
        created_dirs=[],
    )

    store.finish_merge_recovery("tx-1")

    assert store.get_pending_merges("p1") == []

    with pytest.raises(ValueError):
        store.finish_merge_recovery("tx-1")


def test_commit_merge_atomically_updates_state_event_and_journal(
    store, tmp_path
):
    store.create_project(
        ProjectState("p1", stage=Stage.AWAITING_MERGE_APPROVAL),
        AuditEvent("p1", "project_created", "orchestrator"),
    )

    store.prepare_merge(
        transaction_id="tx-1",
        project_id="p1",
        project_root=str(tmp_path / "project"),
        candidate_sha256="a" * 64,
        backups={"file.txt": None},
        created_dirs=[],
    )

    store.commit_merge(
        Stage.AWAITING_MERGE_APPROVAL,
        ProjectState("p1", stage=Stage.MERGED),
        AuditEvent("p1", "merge_committed", "orchestrator"),
        transaction_id="tx-1",
        expected_version=1,
    )

    assert store.load_state("p1").stage == Stage.MERGED
    assert store.read_events("p1")[-1]["event_type"] == "merge_committed"
    assert store.get_pending_merges("p1") == []

    status = store._conn.execute(
        "SELECT status FROM merge_journal WHERE transaction_id = ?",
        ("tx-1",),
    ).fetchone()[0]

    assert status == "committed"


def test_commit_merge_rolls_back_everything_on_event_failure(
    store, tmp_path, monkeypatch
):
    store.create_project(
        ProjectState("p1", stage=Stage.AWAITING_MERGE_APPROVAL),
        AuditEvent("p1", "project_created", "orchestrator"),
    )

    store.prepare_merge(
        transaction_id="tx-1",
        project_id="p1",
        project_root=str(tmp_path / "project"),
        candidate_sha256="b" * 64,
        backups={"file.txt": None},
        created_dirs=[],
    )

    def fail(*args, **kwargs):
        raise RuntimeError("simulated audit failure")

    monkeypatch.setattr(store, "_write_event", fail)

    with pytest.raises(RuntimeError, match="simulated audit failure"):
        store.commit_merge(
            Stage.AWAITING_MERGE_APPROVAL,
            ProjectState("p1", stage=Stage.MERGED),
            AuditEvent("p1", "merge_committed", "orchestrator"),
            transaction_id="tx-1",
            expected_version=1,
        )

    assert store.load_state("p1").stage == Stage.AWAITING_MERGE_APPROVAL

    status = store._conn.execute(
        "SELECT status FROM merge_journal WHERE transaction_id = ?",
        ("tx-1",),
    ).fetchone()[0]

    assert status == "prepared"
    assert len(store.read_events("p1")) == 1
    assert len(store.get_pending_merges("p1")) == 1
