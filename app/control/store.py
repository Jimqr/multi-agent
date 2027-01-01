
from __future__ import annotations

import json
import secrets
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from app.control.audit import AuditEvent, sha256_text
from app.control.state import ProjectState, Stage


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

CREATE TABLE IF NOT EXISTS project_leases (
    project_id TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    owner_token TEXT NOT NULL,
    generation INTEGER NOT NULL,
    expires_at REAL NOT NULL
);
"""


class ProjectExistsError(Exception):
    pass


class ProjectNotFoundError(Exception):
    pass


class CheckpointConflictError(Exception):
    """A task checkpoint already exists for this plan and task identity."""


class ConcurrencyError(Exception):
    """The persisted project state changed since the caller read it."""


class LeaseUnavailableError(Exception):
    """Another worker currently owns the project lease."""


class LeaseLostError(Exception):
    """The caller no longer owns a valid project lease."""


@dataclass(frozen=True)
class StageLease:
    project_id: str
    stage: Stage
    owner_token: str
    generation: int
    expires_at: float


class Store:
    """Owns persistence and transaction boundaries for project state."""

    def __init__(self, path: str | Path) -> None:

        self._path = Path(path)
        self._conn = sqlite3.connect(
            str(self._path),
            isolation_level=None,
            timeout=30,
        )
        self._conn.execute("PRAGMA busy_timeout = 30000")
        self._conn.executescript(SCHEMA)

        cols = {
            row[1]
            for row in self._conn.execute(
                "PRAGMA table_info(projects)"
            ).fetchall()
        }

        if "version" not in cols:
            self._conn.execute(
                "ALTER TABLE projects "
                "ADD COLUMN version INTEGER NOT NULL DEFAULT 1"
            )

    @property
    def path(self) -> Path:
        return self._path

    def close(self) -> None:
        self._conn.close()

    # ---------------------------------------------------------
    # Project state
    # ---------------------------------------------------------

    def create_project(
        self,
        state: ProjectState,
        event: AuditEvent,
    ) -> None:
        self._check_same_project(state, event)

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            exists = self._conn.execute(
                "SELECT 1 FROM projects WHERE project_id=?",
                (state.project_id,),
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
        lease: StageLease | None = None,
    ) -> int:
        """Atomically persist state, audit evidence, and optional lease check."""

        self._check_same_project(state, event)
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

            if current_stage != expected_stage:
                raise ConcurrencyError(
                    f"expected stage {expected_stage.value}, "
                    f"found {current_stage.value}"
                )

            if (
                expected_version is not None
                and current_version != expected_version
            ):
                raise ConcurrencyError(
                    f"expected version {expected_version}, "
                    f"found {current_version}"
                )

            if lease is not None:
                self._assert_lease_in_transaction(lease)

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
        lease: StageLease | None = None,
    ) -> int:
        """Atomically validate and persist a task checkpoint."""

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
                    "expected stage IMPLEMENTING, "
                    f"found {current_stage.value}"
                )

            if current_version != expected_version:
                raise ConcurrencyError(
                    f"expected version {expected_version}, "
                    f"found {current_version}"
                )

            if lease is not None:
                self._assert_lease_in_transaction(lease)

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
            """
            SELECT stage, attempts, artifact_hashes
            FROM projects
            WHERE project_id=?
            """,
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

    def get_version(self, project_id: str) -> int | None:
        row = self._conn.execute(
            "SELECT version FROM projects WHERE project_id=?",
            (project_id,),
        ).fetchone()

        return None if row is None else int(row[0])

    def read_events(self, project_id: str) -> list[dict]:
        rows = self._conn.execute(
            """
            SELECT event_json
            FROM audit_events
            WHERE project_id=?
            ORDER BY seq
            """,
            (project_id,),
        ).fetchall()

        return [json.loads(row[0]) for row in rows]

    # ---------------------------------------------------------
    # Stage leases
    # ---------------------------------------------------------

    def acquire_stage_lease(
        self,
        project_id: str,
        stage: Stage,
        *,
        ttl_seconds: float = 60.0,
    ) -> StageLease:
        """Acquire an unowned or expired project lease."""

        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        now = time.time()
        expires_at = now + ttl_seconds
        owner_token = secrets.token_hex(32)

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            project = self._conn.execute(
                "SELECT stage FROM projects WHERE project_id=?",
                (project_id,),
            ).fetchone()

            if project is None:
                raise ProjectNotFoundError(project_id)

            current_stage = Stage(project[0])

            if current_stage is not stage:
                raise ConcurrencyError(
                    f"expected stage {stage.value}, "
                    f"found {current_stage.value}"
                )

            row = self._conn.execute(
                """
                SELECT owner_token, generation, expires_at
                FROM project_leases
                WHERE project_id=?
                """,
                (project_id,),
            ).fetchone()

            if row is None:
                generation = 1

                self._conn.execute(
                    """
                    INSERT INTO project_leases
                    (project_id, stage, owner_token, generation, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        stage.value,
                        owner_token,
                        generation,
                        expires_at,
                    ),
                )

            else:
                _, old_generation, old_expiry = row

                if float(old_expiry) > now:
                    raise LeaseUnavailableError(
                        f"project {project_id} already has an active lease"
                    )

                generation = int(old_generation) + 1

                self._conn.execute(
                    """
                    UPDATE project_leases
                    SET stage=?, owner_token=?, generation=?, expires_at=?
                    WHERE project_id=?
                    """,
                    (
                        stage.value,
                        owner_token,
                        generation,
                        expires_at,
                        project_id,
                    ),
                )

            self._conn.execute("COMMIT")

            return StageLease(
                project_id=project_id,
                stage=stage,
                owner_token=owner_token,
                generation=generation,
                expires_at=expires_at,
            )

        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def renew_stage_lease(
        self,
        lease: StageLease,
        *,
        ttl_seconds: float = 60.0,
    ) -> StageLease:
        """Renew a lease only while its current ownership is still valid."""

        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")

        now = time.time()
        expires_at = now + ttl_seconds

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            self._assert_lease_in_transaction(lease)

            self._conn.execute(
                """
                UPDATE project_leases
                SET expires_at=?
                WHERE project_id=?
                """,
                (expires_at, lease.project_id),
            )

            self._conn.execute("COMMIT")

            return StageLease(
                project_id=lease.project_id,
                stage=lease.stage,
                owner_token=lease.owner_token,
                generation=lease.generation,
                expires_at=expires_at,
            )

        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def release_stage_lease(self, lease: StageLease) -> bool:
        """Release ownership without resetting the fencing generation."""

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            cursor = self._conn.execute(
                """
                UPDATE project_leases
                SET owner_token='', expires_at=0
                WHERE project_id=?
                  AND owner_token=?
                  AND generation=?
                  AND stage=?
                """,
                (
                    lease.project_id,
                    lease.owner_token,
                    lease.generation,
                    lease.stage.value,
                ),
            )

            self._conn.execute("COMMIT")
            return cursor.rowcount == 1

        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def verify_stage_lease(self, lease: StageLease) -> None:
        """Raise LeaseLostError unless the lease is still current and valid."""

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            self._assert_lease_in_transaction(lease)
            self._conn.execute("COMMIT")

        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _assert_lease_in_transaction(self, lease: StageLease) -> None:
        row = self._conn.execute(
            """
            SELECT stage, owner_token, generation, expires_at
            FROM project_leases
            WHERE project_id=?
            """,
            (lease.project_id,),
        ).fetchone()

        if row is None:
            raise LeaseLostError("project lease no longer exists")

        stage, owner_token, generation, expires_at = row

        if (
            stage != lease.stage.value
            or owner_token != lease.owner_token
            or int(generation) != lease.generation
            or float(expires_at) <= time.time()
        ):
            raise LeaseLostError(
                "project lease expired or ownership changed"
            )

    # ---------------------------------------------------------
    # Artifacts
    # ---------------------------------------------------------

    def put_artifact(self, digest: str, text: str) -> None:
        """Store immutable content-addressed artifact text."""

        if sha256_text(text) != digest:
            raise ValueError("artifact text does not match its digest")

        self._conn.execute(
            """
            INSERT OR IGNORE INTO artifacts (sha256, text)
            VALUES (?, ?)
            """,
            (digest, text),
        )

    def get_artifact(self, digest: str) -> str | None:
        row = self._conn.execute(
            "SELECT text FROM artifacts WHERE sha256=?",
            (digest,),
        ).fetchone()

        if row is None:
            return None

        if sha256_text(row[0]) != digest:
            raise ValueError(f"stored artifact {digest} is corrupted")

        return row[0]

    # ---------------------------------------------------------
    # Internal helpers
    # ---------------------------------------------------------

    @staticmethod
    def _check_same_project(
        state: ProjectState,
        event: AuditEvent,
    ) -> None:
        if state.project_id != event.project_id:
            raise ValueError(
                "State and audit event must belong to the same project"
            )

    def _write_state(
        self,
        state: ProjectState,
        *,
        version: int = 1,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO projects
            (project_id, stage, attempts, artifact_hashes, version)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                stage=excluded.stage,
                attempts=excluded.attempts,
                artifact_hashes=excluded.artifact_hashes,
                version=excluded.version
            """,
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
            """
            INSERT INTO audit_events (project_id, event_json)
            VALUES (?, ?)
            """,
            (event.project_id, event.to_json()),
        )
