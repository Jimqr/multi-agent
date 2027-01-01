
from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from app.backends.filesystem import FileSystemBackend, StagingError
from app.backends.schemas import MergeCandidate
from app.control.audit import sha256_text
from app.control.gates import GateError
from app.control.orchestrator import Orchestrator
from app.control.state import ProjectState, Stage


class MergeFailedError(Exception):
    """Raised when an approved candidate cannot be merged safely."""


def merge_project(
    orch: Orchestrator,
    project_id: str,
    project_root: str | Path,
    filesystem: FileSystemBackend | None = None,
) -> ProjectState:
    """Apply an approved and tested merge candidate transactionally."""

    state = orch.load(project_id)

    if state.stage is not Stage.AWAITING_MERGE_APPROVAL:
        raise MergeFailedError(
            "project is not awaiting merge approval"
        )

    # This verifies the human decision and its binding to the artifact hash.
    try:
        artifact_text = orch.approved_text(project_id, "merge")
    except GateError:
        raise

    expected_hash = state.artifact_hashes.get("changes")

    if expected_hash is None or sha256_text(artifact_text) != expected_hash:
        raise MergeFailedError(
            "approved merge artifact hash does not match project state"
        )

    try:
        candidate = MergeCandidate.model_validate_json(artifact_text)
    except ValidationError as exc:
        raise MergeFailedError(
            f"invalid merge candidate: {exc}"
        ) from exc

    if candidate.review.verdict != "approve":
        raise MergeFailedError(
            "merge candidate does not have an approved review"
        )

    if candidate.test.status != "passed":
        raise MergeFailedError(
            "merge candidate does not have successful test results"
        )

    backend = filesystem or FileSystemBackend()

    evidence = {
        "candidate_sha256": expected_hash,
        "changed_paths": [
            change.path for change in candidate.changes.changes
        ],
        "changed_file_count": len(candidate.changes.changes),
        "review_verdict": candidate.review.verdict,
        "test_status": candidate.test.status,
    }

    try:
        with backend.apply_transaction(
            project_root,
            candidate.changes,
            candidate.baseline_snapshot,
        ):
            # If this transition fails, the filesystem transaction rolls back.
            return orch.advance(
                project_id,
                Stage.MERGED,
                evidence=evidence,
            )

    except StagingError as exc:
        raise MergeFailedError(
            f"filesystem application failed: {exc}"
        ) from exc

