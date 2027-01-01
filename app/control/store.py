from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from app.control.state import ProjectState, Stage
from app.control.audit import AuditEvent, sha256_text

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    artifact_hashes TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS audit_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    event_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS artifacts (
    sha256 TEXT PRIMARY KEY,
    text TEXT NOT NULL
);
"""



class ProjectExistsError(Exception):
    pass


class ProjectNotFoundError(Exception):
    pass

class CheckpointConflictError(Exception):
    """A task checkpoint already exists for this plan and task identity."""

class ConcurrencyError(Exception):
    """The persisted stage no longer matches the stage the caller started from."""


class Store:
    """Owns the transaction boundary for project state and audit records.

    The database is the source of truth. Callers hold working copies of
    ProjectState and replace their copy only after commit() returns.
    There is no public method that writes state without an audit event.
    """

    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(str(path), isolation_level=None)
        self._conn.executescript(SCHEMA)
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(projects)").fetchall()
        }
        if "version" not in cols:
            self._conn.execute(
                "ALTER TABLE projects ADD COLUMN version INTEGER NOT NULL DEFAULT 1"
            )


    def close(self) -> None:
        self._conn.close()

    def create_project(self, state: ProjectState, event: AuditEvent) -> None:
        self._check_same_project(state, event)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            exists = self._conn.execute(
                "SELECT 1 FROM projects WHERE project_id=?", (state.project_id,)
            ).fetchone()
            if exists:
                raise ProjectExistsError(state.project_id)
            self._write_state(state)
            self._write_event(event)
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def commit(
        self,
        expected_stage: Stage,
        state: ProjectState,
        event: AuditEvent,
        *,
        expected_version: int | None = None,
    ) -> int:
        """Persist a transition and its audit event together.

        Fails if the project is missing, its persisted stage differs from
        expected_stage, or (when given) its persisted version differs from
        expected_version. Returns the new monotonically increasing version.
        """
        self._check_same_project(state, event)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT stage, version FROM projects WHERE project_id=?",
                (state.project_id,),
            ).fetchone()
            if row is None:
                raise ProjectNotFoundError(state.project_id)
            current_stage, current_version = Stage(row[0]), int(row[1])
            if current_stage != expected_stage:
                raise ConcurrencyError(
                    f"expected stage {expected_stage.value}, found {current_stage.value}"
                )
            if expected_version is not None and current_version != expected_version:
                raise ConcurrencyError(
                    f"expected version {expected_version}, found {current_version}"
                )
            new_version = current_version + 1
            self._write_state(state, version=new_version)
            self._write_event(event)
            self._conn.execute("COMMIT")
            return new_version
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
    
    def commit_task_checkpoint(
        self,
        state: ProjectState,
        event: AuditEvent,
        *,
        task_id: str,
        task_index: int,
        plan_sha256: str,
        expected_version: int,
    ) -> int:
        """Atomically validate uniqueness and persist a task checkpoint."""

        self._check_same_project(state, event)

        if state.stage is not Stage.IMPLEMENTING:
            raise ValueError("checkpoint state must be IMPLEMENTING")

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            row = self._conn.execute(
                "SELECT stage, version FROM projects WHERE project_id=?",
                (state.project_id,),
            ).fetchone()

            if row is None:
                raise ProjectNotFoundError(state.project_id)

            current_stage = Stage(row[0])
            current_version = int(row[1])

            if current_stage is not Stage.IMPLEMENTING:
                raise ConcurrencyError(
                    f"expected stage IMPLEMENTING, "
                    f"found {current_stage.value}"
                )

            if current_version != expected_version:
                raise ConcurrencyError(
                    f"expected version {expected_version}, "
                    f"found {current_version}"
                )

            rows = self._conn.execute(
                "SELECT event_json FROM audit_events WHERE project_id=?",
                (state.project_id,),
            ).fetchall()

            for (event_json,) in rows:
                existing = json.loads(event_json)

                if existing.get("event_type") != (
                    "implementation_task_completed"
                ):
                    continue

                payload = existing.get("payload")

                if not isinstance(payload, dict):
                    raise ValueError(
                        "existing checkpoint has an invalid payload"
                    )

                if payload.get("plan_sha256") != plan_sha256:
                    continue

                if (
                    payload.get("task_id") == task_id
                    or payload.get("task_index") == task_index
                ):
                    raise CheckpointConflictError(
                        "checkpoint already exists for this task "
                        "or task index"
                    )

            new_version = current_version + 1

            self._write_state(state, version=new_version)
            self._write_event(event)

            self._conn.execute("COMMIT")
            return new_version

        except Exception:
            self._conn.execute("ROLLBACK")
            raise


    def load_state(self, project_id: str) -> ProjectState | None:
        row = self._conn.execute(
            "SELECT stage, attempts, artifact_hashes FROM projects WHERE project_id=?",
            (project_id,),
        ).fetchone()
        if row is None:
            return None
        return ProjectState(
            project_id=project_id,
            stage=Stage(row[0]),
            attempts=row[1],
            artifact_hashes=json.loads(row[2]),
        )

    def read_events(self, project_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT event_json FROM audit_events WHERE project_id=? ORDER BY seq",
            (project_id,),
        ).fetchall()
        return [json.loads(r[0]) for r in rows]

    @staticmethod
    def _check_same_project(state: ProjectState, event: AuditEvent) -> None:
        if state.project_id != event.project_id:
            raise ValueError("State and audit event must belong to the same project")

    def get_version(self, project_id: str) -> int | None:
        row = self._conn.execute(
            "SELECT version FROM projects WHERE project_id=?", (project_id,)
        ).fetchone()
        return None if row is None else int(row[0])

    def _write_state(self, state: ProjectState, *, version: int = 1) -> None:
        self._conn.execute(
            "INSERT INTO projects (project_id, stage, attempts, artifact_hashes, version) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(project_id) DO UPDATE SET "
            "stage=excluded.stage, attempts=excluded.attempts, "
            "artifact_hashes=excluded.artifact_hashes, version=excluded.version",
            (
                state.project_id,
                state.stage.value,
                state.attempts,
                json.dumps(state.artifact_hashes, sort_keys=True),
                version,
            ),
        )

    def _write_event(self, event: AuditEvent) -> None:
        self._conn.execute(
            "INSERT INTO audit_events (project_id, event_json) VALUES (?, ?)",
            (event.project_id, event.to_json()),
        )
        
    def put_artifact(self, digest: str, text: str) -> None:
        """Store artifact text under its digest. Idempotent and content-addressed."""
        if sha256_text(text) != digest:
            raise ValueError("artifact text does not match its digest")
        self._conn.execute(
            "INSERT OR IGNORE INTO artifacts (sha256, text) VALUES (?, ?)",
            (digest, text),
        )

    def get_artifact(self, digest: str) -> str | None:
        row = self._conn.execute(
            "SELECT text FROM artifacts WHERE sha256=?", (digest,)
        ).fetchone()
        if row is None:
            return None
        if sha256_text(row[0]) != digest:
            raise ValueError(f"stored artifact {digest} is corrupted")
        return row[0]