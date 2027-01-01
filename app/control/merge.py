
from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile

from contextlib import contextmanager
from pathlib import Path
from collections.abc import Iterator

from pydantic import ValidationError

from app.backends.filesystem import FileSystemBackend, StagingError
from app.backends.schemas import MergeCandidate
from app.control.audit import sha256_text
from app.control.gates import GateError
from app.control.orchestrator import Orchestrator
from app.control.state import ProjectState, Stage


class MergeFailedError(Exception):
    """Raised when an approved candidate cannot be merged safely."""


@contextmanager
def _project_merge_lock(
    project_root: str | Path,
) -> Iterator[None]:
    """Serialize merge transactions for the same project across processes."""

    root = Path(project_root).resolve(strict=True)

    if not root.is_dir():
        raise MergeFailedError("project_root must be a directory")

    identity = hashlib.sha256(
        str(root).encode("utf-8")
    ).hexdigest()

    lock_path = (
        Path(tempfile.gettempdir())
        / f"multi-agent-merge-{identity}.lock"
    )

    fd = os.open(
        lock_path,
        os.O_CREAT | os.O_RDWR,
        0o600,
    )

    try:
        fcntl.flock(fd, fcntl.LOCK_EX)

        yield

    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def merge_project(
    orch: Orchestrator,
    project_id: str,
    project_root: str | Path,
    filesystem: FileSystemBackend | None = None,
) -> ProjectState:
    """Apply an approved and tested merge candidate transactionally."""

    # Lock before reading state. A second worker must observe the
    # state committed by the first worker before attempting its merge.
    with _project_merge_lock(project_root):

        state = orch.load(project_id)

        if state.stage is not Stage.AWAITING_MERGE_APPROVAL:
            raise MergeFailedError(
                "project is not awaiting merge approval"
            )

        try:
            artifact_text = orch.approved_text(
                project_id,
                "merge",
            )
        except GateError:
            raise

        expected_hash = state.artifact_hashes.get("changes")

        if (
            expected_hash is None
            or sha256_text(artifact_text) != expected_hash
        ):
            raise MergeFailedError(
                "approved merge artifact hash does not match project state"
            )

        try:
            candidate = MergeCandidate.model_validate_json(
                artifact_text
            )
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
                return orch.advance(
                    project_id,
                    Stage.MERGED,
                    evidence=evidence,
                )

        except StagingError as exc:
            raise MergeFailedError(
                f"filesystem application failed: {exc}"
            ) from exc
