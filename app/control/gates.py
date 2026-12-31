from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")
VALID_DECISIONS = frozenset({"pending", "approved", "rejected"})


class GateError(Exception):
    pass


class GateNotApproved(GateError):
    """No approval yet: the file is missing or still pending."""


class GateRejected(GateError):
    """A reviewer rejected the artifact. The record is kept for auditing."""

    def __init__(self, record: "GateRecord") -> None:
        super().__init__(f"{record.gate} rejected: {record.comment or 'no comment'}")
        self.record = record


@dataclass(frozen=True)
class GateRecord:
    gate: str
    artifact_hash: str
    decision: str
    reviewer: str | None
    comment: str | None


def _path(root: str | Path, project_id: str, gate: str) -> Path:
    for part in (project_id, gate):
        if not _SAFE_NAME.match(part):
            raise ValueError(f"unsafe name: {part!r}")
    return Path(root) / project_id / f"{gate}.json"


def _load(path: Path, gate: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise GateError(f"unreadable {gate} gate file: {e}") from e
    if not isinstance(data, dict):
        raise GateError(f"{gate} gate file must contain a JSON object")
    return data


def write_pending(
    root: str | Path, project_id: str, gate: str, artifact_hash: str
) -> Path:
    """Create a pending gate file. Refuses to overwrite an existing one."""
    path = _path(root, project_id, gate)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "gate": gate,
        "artifact_hash": artifact_hash,
        "decision": "pending",
        "reviewer": None,
        "comment": None,
    }
    try:
        with path.open("x", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
            f.write("\n")
    except FileExistsError as e:
        raise GateError(f"gate file already exists: {path}") from e
    return path


def ensure_pending(
    root: str | Path, project_id: str, gate: str, artifact_hash: str
) -> Path:
    """Recreate a missing pending gate. Never changes an existing decision."""
    path = _path(root, project_id, gate)
    if not path.exists():
        return write_pending(root, project_id, gate, artifact_hash)
    data = _load(path, gate)
    if data.get("artifact_hash") != artifact_hash:
        raise GateError(f"existing {gate} gate is for a different artifact")
    return path


def read_decision(
    root: str | Path, project_id: str, gate: str, expected_hash: str
) -> GateRecord:
    path = _path(root, project_id, gate)
    if not path.exists():
        raise GateNotApproved(f"no {gate} gate file")
    data = _load(path, gate)

    decision = data.get("decision")
    if decision not in VALID_DECISIONS:
        raise GateError(f"invalid decision {decision!r} in {gate} gate")
    if data.get("artifact_hash") != expected_hash:
        raise GateError(f"{gate} gate does not match the current artifact")

    record = GateRecord(
        gate=gate,
        artifact_hash=expected_hash,
        decision=decision,
        reviewer=data.get("reviewer"),
        comment=data.get("comment"),
    )
    if decision == "pending":
        raise GateNotApproved(f"{gate} gate is still pending")
    if not record.reviewer:
        raise GateError(f"{gate} decision must name a reviewer")
    if decision == "rejected":
        raise GateRejected(record)
    return record
    
def ensure_review_copy(
    root: str | Path, project_id: str, artifact_name: str, canonical_text: str
) -> Path:
    """Write a readable copy of an artifact. Verifies content if it already exists.

    The gate binds to the canonical text in state. This copy is only for reading.
    """
    for part in (project_id, artifact_name):
        if not _SAFE_NAME.match(part):
            raise ValueError(f"unsafe name: {part!r}")
    path = Path(root) / project_id / f"{artifact_name}.review.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        data = json.loads(canonical_text)
        text = json.dumps(data, indent=2, sort_keys=True) + "\n"
    except json.JSONDecodeError:
        text = canonical_text if canonical_text.endswith("\n") else canonical_text + "\n"
    try:
        with path.open("x", encoding="utf-8") as f:
            f.write(text)
    except FileExistsError:
        try:
            existing = path.read_text(encoding="utf-8")
        except OSError as e:
            raise GateError(f"unreadable review copy {path}: {e}") from e
        if existing != text:
            raise GateError(
                f"existing review copy for {artifact_name} is stale or modified: {path}"
            )
    return path
