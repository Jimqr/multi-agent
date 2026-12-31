import json

import pytest

from app.control.gates import GateError, GateNotApproved, GateRejected, read_decision, write_pending


def _edit(root, project, gate, **changes):
    path = root / project / f"{gate}.json"
    data = json.loads(path.read_text())
    data.update(changes)
    path.write_text(json.dumps(data))


def test_pending_file_blocks(tmp_path):
    write_pending(tmp_path, "p1", "scope", "h1")
    with pytest.raises(GateNotApproved):
        read_decision(tmp_path, "p1", "scope", "h1")


def test_missing_file_blocks(tmp_path):
    with pytest.raises(GateNotApproved):
        read_decision(tmp_path, "p1", "scope", "h1")


def test_approved_with_reviewer_passes(tmp_path):
    write_pending(tmp_path, "p1", "scope", "h1")
    _edit(tmp_path, "p1", "scope", decision="approved", reviewer="human")
    assert read_decision(tmp_path, "p1", "scope", "h1").reviewer == "human"


def test_approval_without_reviewer_is_refused(tmp_path):
    write_pending(tmp_path, "p1", "scope", "h1")
    _edit(tmp_path, "p1", "scope", decision="approved")
    with pytest.raises(GateError):
        read_decision(tmp_path, "p1", "scope", "h1")


def test_hash_mismatch_is_refused(tmp_path):
    write_pending(tmp_path, "p1", "scope", "h1")
    _edit(tmp_path, "p1", "scope", decision="approved", reviewer="human")
    with pytest.raises(GateError):
        read_decision(tmp_path, "p1", "scope", "different")


def test_rejection_raises_gate_rejected(tmp_path):
    write_pending(tmp_path, "p1", "scope", "h1")
    _edit(tmp_path, "p1", "scope", decision="rejected", reviewer="human", comment="no")
    with pytest.raises(GateRejected):
        read_decision(tmp_path, "p1", "scope", "h1")


def test_invalid_decision_is_refused(tmp_path):
    write_pending(tmp_path, "p1", "scope", "h1")
    _edit(tmp_path, "p1", "scope", decision="maybe")
    with pytest.raises(GateError):
        read_decision(tmp_path, "p1", "scope", "h1")


def test_existing_gate_file_is_never_overwritten(tmp_path):
    write_pending(tmp_path, "p1", "scope", "h1")
    with pytest.raises(GateError):
        write_pending(tmp_path, "p1", "scope", "h2")


@pytest.mark.parametrize("project, gate", [("../x", "scope"), ("p1", "../scope"), ("p 1", "scope")])
def test_unsafe_names_are_rejected(tmp_path, project, gate):
    with pytest.raises(ValueError):
        write_pending(tmp_path, project, gate, "h1")