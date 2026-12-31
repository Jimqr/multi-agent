import json

import pytest

from app.control.gates import GateError, GateNotApproved
from app.control.orchestrator import Orchestrator
from app.control.state import Stage
from app.control.store import Store


TEXT = '{"summary":"x"}'


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "t.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    orch.submit("p1", Stage.AWAITING_SCOPE_APPROVAL, TEXT)
    yield orch, store, tmp_path / "approvals"
    store.close()


def approve(root, gate):
    path = root / "p1" / f"{gate}.json"
    data = json.loads(path.read_text())
    data.update(decision="approved", reviewer="human", comment="ok")
    path.write_text(json.dumps(data))


def test_submit_stores_artifact_text_and_review_copy(env):
    orch, store, root = env
    from app.control.audit import sha256_text
    assert store.get_artifact(sha256_text(TEXT)) == TEXT
    assert (root / "p1" / "requirements.review.json").exists()


def test_missing_review_copy_is_regenerated(env):
    orch, store, root = env
    review = root / "p1" / "requirements.review.json"
    review.unlink()
    orch.ensure_pending_gate("p1")
    assert '"summary": "x"' in review.read_text()


def test_repair_never_changes_a_decision(env):
    orch, store, root = env
    approve(root, "scope")
    (root / "p1" / "requirements.review.json").unlink()
    orch.ensure_pending_gate("p1")
    data = json.loads((root / "p1" / "scope.json").read_text())
    assert data["decision"] == "approved"
    assert (root / "p1" / "requirements.review.json").exists()


def test_existing_review_copy_is_not_overwritten(env):
    orch, store, root = env
    review = root / "p1" / "requirements.review.json"
    review.write_text("hand edited\n")
    with pytest.raises(GateError):
        orch.ensure_pending_gate("p1")
    assert review.read_text() == "hand edited\n"


def test_repair_refuses_when_artifact_content_is_missing(env, monkeypatch):
    orch, store, root = env
    (root / "p1" / "scope.json").unlink()
    monkeypatch.setattr(store, "get_artifact", lambda digest: None)
    with pytest.raises(GateError):
        orch.ensure_pending_gate("p1")


def test_approved_text_requires_approval(env):
    orch, store, root = env
    with pytest.raises(GateNotApproved):
        orch.approved_text("p1", "scope")
    approve(root, "scope")
    assert orch.approved_text("p1", "scope") == TEXT


def test_put_artifact_rejects_mismatched_digest(env):
    orch, store, root = env
    with pytest.raises(ValueError):
        store.put_artifact("0" * 64, TEXT)