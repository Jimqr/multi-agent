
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

CREATE TABLE IF NOT EXISTS merge_journal (
    transaction_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    project_root TEXT NOT NULL,
    candidate_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('prepared', 'committed', 'rolled_back')
    ),
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_merge_journal_project_status
ON merge_journal(project_id, status);

CREATE TABLE IF NOT EXISTS merge_journal_files (
    transaction_id TEXT NOT NULL,
    path TEXT NOT NULL,
    original_exists INTEGER NOT NULL CHECK (
        original_exists IN (0, 1)
    ),
    original_content BLOB,
    original_mode INTEGER,
    PRIMARY KEY (transaction_id, path),
    CHECK (
        (original_exists = 0
            AND original_content IS NULL
            AND original_mode IS NULL)
        OR
        (original_exists = 1
            AND original_content IS NOT NULL
            AND original_mode IS NOT NULL)
    )
);

CREATE TABLE IF NOT EXISTS merge_journal_dirs (
    transaction_id TEXT NOT NULL,
    path TEXT NOT NULL,
    PRIMARY KEY (transaction_id, path)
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

    def prepare_merge(
        self,
        transaction_id: str,
        project_id: str,
        project_root: str,
        candidate_sha256: str,
        backups: dict[str, tuple[bytes, int] | None],
        created_dirs: list[str],
    ) -> None:
        """Persist original filesystem state before applying a merge."""

        if not transaction_id or not transaction_id.strip():
            raise ValueError("transaction_id cannot be empty")

        if not Path(project_root).is_absolute():
            raise ValueError("project_root must be absolute")

        if (
            len(candidate_sha256) != 64
            or any(c not in "0123456789abcdef" for c in candidate_sha256)
        ):
            raise ValueError("invalid candidate SHA-256")

        if not backups:
            raise ValueError("merge journal needs file backups")

        def validate_relative_path(value: str) -> None:
            if (
                not value
                or value.startswith("/")
                or "\\" in value
                or any(part in ("", ".", "..") for part in value.split("/"))
            ):
                raise ValueError(f"invalid journal path: {value!r}")

        for path, backup in backups.items():
            validate_relative_path(path)

            if backup is not None:
                content, mode = backup
                if not isinstance(content, bytes):
                    raise TypeError("backup content must be bytes")
                if not isinstance(mode, int) or mode < 0:
                    raise ValueError("invalid backup permission mode")

        if len(created_dirs) != len(set(created_dirs)):
            raise ValueError("duplicate created directory paths")

        for path in created_dirs:
            validate_relative_path(path)

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            self._conn.execute(
                """
                INSERT INTO merge_journal (
                    transaction_id,
                    project_id,
                    project_root,
                    candidate_sha256,
                    status,
                    created_at
                )
                VALUES (?, ?, ?, ?, 'prepared', ?)
                """,
                (
                    transaction_id,
                    project_id,
                    str(Path(project_root)),
                    candidate_sha256,
                    time.time(),
                ),
            )

            for path, backup in backups.items():
                if backup is None:
                    content = None
                    mode = None
                    exists = 0
                else:
                    content, mode = backup
                    exists = 1

                self._conn.execute(
                    """
                    INSERT INTO merge_journal_files (
                        transaction_id,
                        path,
                        original_exists,
                        original_content,
                        original_mode
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        transaction_id,
                        path,
                        exists,
                        content,
                        mode,
                    ),
                )

            for path in created_dirs:
                self._conn.execute(
                    """
                    INSERT INTO merge_journal_dirs (
                        transaction_id,
                        path
                    )
                    VALUES (?, ?)
                    """,
                    (transaction_id, path),
                )

            self._conn.execute("COMMIT")

        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_pending_merges(
        self,
        project_id: str | None = None,
    ) -> list[dict]:
        """Return prepared merge journals with their original backups."""

        if project_id is None:
            rows = self._conn.execute(
                """
                SELECT transaction_id, project_id, project_root,
                       candidate_sha256, created_at
                FROM merge_journal
                WHERE status = 'prepared'
                ORDER BY created_at
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT transaction_id, project_id, project_root,
                       candidate_sha256, created_at
                FROM merge_journal
                WHERE status = 'prepared' AND project_id = ?
                ORDER BY created_at
                """,
                (project_id,),
            ).fetchall()

        result = []

        for (
            transaction_id,
            journal_project_id,
            project_root,
            candidate_sha256,
            created_at,
        ) in rows:
            file_rows = self._conn.execute(
                """
                SELECT path, original_exists,
                       original_content, original_mode
                FROM merge_journal_files
                WHERE transaction_id = ?
                ORDER BY path
                """,
                (transaction_id,),
            ).fetchall()

            dir_rows = self._conn.execute(
                """
                SELECT path
                FROM merge_journal_dirs
                WHERE transaction_id = ?
                ORDER BY path
                """,
                (transaction_id,),
            ).fetchall()

            backups = {}

            for path, exists, content, mode in file_rows:
                backups[path] = (
                    (bytes(content), int(mode))
                    if exists
                    else None
                )

            result.append(
                {
                    "transaction_id": transaction_id,
                    "project_id": journal_project_id,
                    "project_root": project_root,
                    "candidate_sha256": candidate_sha256,
                    "created_at": created_at,
                    "backups": backups,
                    "created_dirs": [row[0] for row in dir_rows],
                }
            )

        return result

    def get_merge_journals(
        self,
        project_root: str | None = None,
    ) -> list[dict]:
        """Return merge journal metadata for a project root."""
        if project_root is None:
            rows = self._conn.execute(
                """
                SELECT transaction_id, project_id, project_root,
                       candidate_sha256, status, created_at
                FROM merge_journal
                ORDER BY created_at
                """
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT transaction_id, project_id, project_root,
                       candidate_sha256, status, created_at
                FROM merge_journal
                WHERE project_root = ?
                ORDER BY created_at
                """,
                (str(Path(project_root)),),
            ).fetchall()

        return [
            {
                "transaction_id": row[0],
                "project_id": row[1],
                "project_root": row[2],
                "candidate_sha256": row[3],
                "status": row[4],
                "created_at": row[5],
            }
            for row in rows
        ]

    def delete_merge_journal(self, transaction_id: str) -> None:
        """Delete a completed merge journal and its backup records."""
        self._conn.execute("BEGIN IMMEDIATE")

        try:
            row = self._conn.execute(
                """
                SELECT status
                FROM merge_journal
                WHERE transaction_id = ?
                """,
                (transaction_id,),
            ).fetchone()

            if row is None or row[0] == "prepared":
                raise ValueError(
                    f"merge journal {transaction_id!r} is not completed"
                )

            self._conn.execute(
                "DELETE FROM merge_journal_files WHERE transaction_id = ?",
                (transaction_id,),
            )
            self._conn.execute(
                "DELETE FROM merge_journal_dirs WHERE transaction_id = ?",
                (transaction_id,),
            )
            self._conn.execute(
                "DELETE FROM merge_journal WHERE transaction_id = ?",
                (transaction_id,),
            )

            self._conn.execute("COMMIT")

        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def finish_merge_recovery(self, transaction_id: str) -> None:
        """Mark a prepared merge as rolled back after restoration."""

        cursor = self._conn.execute(
            """
            UPDATE merge_journal
            SET status = 'rolled_back'
            WHERE transaction_id = ? AND status = 'prepared'
            """,
            (transaction_id,),
        )

        if cursor.rowcount != 1:
            raise ValueError(
                f"merge journal {transaction_id!r} is not prepared"
            )

    def commit_merge(
        self,
        expected_stage: Stage,
        state: ProjectState,
        event: AuditEvent,
        *,
        transaction_id: str,
        expected_version: int,
        lease: StageLease | None = None,
    ) -> int:
        """Atomically commit MERGED state, audit event, and journal."""

        self._check_same_project(state, event)

        if state.stage is not Stage.MERGED:
            raise ValueError("merge commit must produce MERGED state")

        self._conn.execute("BEGIN IMMEDIATE")

        try:
            row = self._conn.execute(
                """
                SELECT stage, version
                FROM projects
                WHERE project_id = ?
                """,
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

            if current_version != expected_version:
                raise ConcurrencyError(
                    f"expected version {expected_version}, "
                    f"found {current_version}"
                )

            if lease is not None:
                self._assert_lease_in_transaction(lease)

            journal = self._conn.execute(
                """
                SELECT project_id, status
                FROM merge_journal
                WHERE transaction_id = ?
                """,
                (transaction_id,),
            ).fetchone()

            if (
                journal is None
                or journal[0] != state.project_id
                or journal[1] != "prepared"
            ):
                raise ValueError("merge journal is missing or not prepared")

            self._write_state(state, version=current_version + 1)
            self._write_event(event)

            cursor = self._conn.execute(
                """
                UPDATE merge_journal
                SET status = 'committed'
                WHERE transaction_id = ? AND status = 'prepared'
                """,
                (transaction_id,),
            )

            if cursor.rowcount != 1:
                raise ValueError("merge journal status changed unexpectedly")

            self._conn.execute("COMMIT")
            return current_version + 1

        except Exception:
            self._conn.execute("ROLLBACK")
            raise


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
