import pytest

from app.control.audit import AuditEvent, sha256_text


def test_serialization_matches_expected_value():
    e = AuditEvent(
        "p1", "stage_changed", "orchestrator",
        {"to": "planning"}, "2026-01-01T00:00:00+00:00",
    )
    expected = (
        '{"actor": "orchestrator", "event_type": "stage_changed", '
        '"payload": {"to": "planning"}, "project_id": "p1", '
        '"timestamp": "2026-01-01T00:00:00+00:00"}'
    )
    assert e.to_json() == expected


def test_nested_payload_mutation_does_not_change_record():
    data = {"artifact": {"hash": "abc"}}
    e = AuditEvent("p1", "written", "orchestrator", data, "2026-01-01T00:00:00+00:00")
    before = e.to_json()

    data["artifact"]["hash"] = "tampered"
    e.payload["artifact"]["hash"] = "tampered"

    assert e.to_json() == before
    assert '"hash": "abc"' in before


def test_non_serializable_payload_fails_at_construction():
    with pytest.raises(TypeError):
        AuditEvent("p1", "bad", "orchestrator", {"x": object()})


def test_sha256_is_stable():
    assert sha256_text("abc") == sha256_text("abc")
    assert sha256_text("abc") != sha256_text("abd")