
from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile

from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from collections.abc import Iterator

from app.backends.schemas import ChangeSet, check_relative_path


EXCLUDED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "node_modules",
    "dist",
    "build",
}

EXCLUDED_FILES = {
    ".env",
}

MISSING_FILE = "missing"


class StagingError(Exception):
    """Raised when a project cannot be staged safely."""


class FileSystemBackend:
    """Create temporary project copies and apply proposed changes safely."""

    def __init__(self, temp_parent: str | Path | None = None):
        self.temp_parent = Path(temp_parent) if temp_parent else None

    @contextmanager
    def stage(
        self,
        project_root: str | Path,
        changes: ChangeSet,
    ) -> Iterator[Path]:
        """Yield a staged project containing the proposed changes."""

        with self.stage_with_snapshot(project_root, changes) as staged:
            staged_root, _ = staged
            yield staged_root

    @contextmanager
    def stage_with_snapshot(
        self,
        project_root: str | Path,
        changes: ChangeSet,
    ) -> Iterator[tuple[Path, dict[str, str]]]:
        """Yield the staged project and its pre-change file snapshot.

        Snapshot values are either:
        - "missing" for paths that did not exist.
        - "sha256:<digest>" for existing regular files.

        The snapshot is captured from the copied workspace before proposed
        changes are applied. Therefore, it describes the exact baseline
        against which the staged changes are tested.
        """

        try:
            source = Path(project_root).resolve(strict=True)
        except OSError as exc:
            raise StagingError(
                f"cannot resolve project directory: {exc}"
            ) from exc

        if not source.is_dir():
            raise StagingError("project_root must be a directory")

        try:
            with tempfile.TemporaryDirectory(
                prefix="project-stage-",
                dir=self.temp_parent,
            ) as temporary:
                staged_root = Path(temporary) / "project"

                shutil.copytree(
                    source,
                    staged_root,
                    symlinks=True,
                    ignore=self._ignore_entries,
                )

                self._reject_symlinks(staged_root)

                snapshot = self._capture_snapshot(
                    staged_root,
                    changes,
                )

                for operation in changes.changes:
                    self._apply(
                        staged_root,
                        operation.operation,
                        operation.path,
                        operation.content,
                    )

                yield staged_root, snapshot

        except StagingError:
            raise
        except OSError as exc:
            raise StagingError(
                f"staging operation failed: {exc}"
            ) from exc

    @staticmethod
    def _capture_snapshot(
        root: Path,
        changes: ChangeSet,
    ) -> dict[str, str]:
        """Capture the original state of every changed path."""

        snapshot: dict[str, str] = {}

        for operation in changes.changes:
            try:
                normalized = check_relative_path(operation.path)
            except ValueError as exc:
                raise StagingError(str(exc)) from exc

            parts = PurePosixPath(normalized).parts
            target = root.joinpath(*parts)

            current = root

            for part in parts[:-1]:
                current = current / part

                if current.is_symlink():
                    raise StagingError(
                        f"symlink parent is not allowed: {normalized}"
                    )

                if current.exists() and not current.is_dir():
                    raise StagingError(
                        f"parent component is not a directory: {normalized}"
                    )

            if target.is_symlink():
                raise StagingError(
                    f"target is a symlink: {normalized}"
                )

            if not target.exists():
                if operation.operation == "update":
                    raise StagingError(
                        f"cannot update missing file: {normalized}"
                    )

                snapshot[normalized] = MISSING_FILE
                continue

            try:
                metadata = target.lstat()
            except OSError as exc:
                raise StagingError(
                    f"cannot inspect target file {normalized}: {exc}"
                ) from exc

            if not stat.S_ISREG(metadata.st_mode):
                raise StagingError(
                    f"target is not a regular file: {normalized}"
                )

            if operation.operation == "create":
                raise StagingError(
                    f"cannot create existing file: {normalized}"
                )

            try:
                digest = hashlib.sha256(target.read_bytes()).hexdigest()
            except OSError as exc:
                raise StagingError(
                    f"cannot read target file {normalized}: {exc}"
                ) from exc

            snapshot[normalized] = f"sha256:{digest}"

        return snapshot

    @contextmanager
    def apply_transaction(
        self,
        project_root: str | Path,
        changes: ChangeSet,
        baseline_snapshot: dict[str, str],
    ) -> Iterator[None]:
        """Apply changes with baseline verification and exception rollback.

        All targets are checked before the first write. If applying changes
        or executing the transaction body raises, previously changed files
        are restored.
        """
        try:
            root = Path(project_root).resolve(strict=True)
        except OSError as exc:
            raise StagingError(
                f"cannot resolve project directory: {exc}"
            ) from exc

        if not root.is_dir():
            raise StagingError("project_root must be a directory")

        expected_paths = {change.path for change in changes.changes}

        if set(baseline_snapshot) != expected_paths:
            raise StagingError(
                "baseline snapshot paths must exactly match changed paths"
            )

        # Preflight every target and preserve original contents and modes.
        backups: dict[str, tuple[bytes, int] | None] = {}

        for operation in changes.changes:
            normalized = check_relative_path(operation.path)
            target = self._safe_target(root, normalized)
            expected = baseline_snapshot[normalized]

            if target.is_symlink():
                raise StagingError(f"target is a symlink: {normalized}")

            if not target.exists():
                if operation.operation != "create" or expected != MISSING_FILE:
                    raise StagingError(
                        f"baseline mismatch: {normalized} should exist"
                    )

                backups[normalized] = None
                continue

            try:
                metadata = target.lstat()
            except OSError as exc:
                raise StagingError(
                    f"cannot inspect {normalized}: {exc}"
                ) from exc

            if not stat.S_ISREG(metadata.st_mode):
                raise StagingError(
                    f"target is not a regular file: {normalized}"
                )

            if operation.operation == "create":
                raise StagingError(
                    f"cannot create existing file: {normalized}"
                )

            try:
                original = target.read_bytes()
            except OSError as exc:
                raise StagingError(
                    f"cannot read {normalized}: {exc}"
                ) from exc

            digest = hashlib.sha256(original).hexdigest()

            if expected != f"sha256:{digest}":
                raise StagingError(
                    f"baseline mismatch: {normalized} has changed"
                )

            backups[normalized] = (
                original,
                stat.S_IMODE(metadata.st_mode),
            )

        applied: list[str] = []
        created_directories: list[Path] = []

        try:
            for operation in changes.changes:
                normalized = operation.path
                target = self._safe_target(root, normalized)

                missing_parents = []
                parent = target.parent

                while parent != root and not parent.exists():
                    missing_parents.append(parent)
                    parent = parent.parent

                for directory in reversed(missing_parents):
                    directory.mkdir()
                    created_directories.append(directory)

                self._atomic_write(
                    target,
                    operation.content,
                    backups[normalized],
                )

                applied.append(normalized)

            yield

        except BaseException:
            rollback_errors = []

            for normalized in reversed(applied):
                target = self._safe_target(root, normalized)
                backup = backups[normalized]

                try:
                    if backup is None:
                        target.unlink(missing_ok=True)
                    else:
                        original, mode = backup
                        self._atomic_write(
                            target,
                            original.decode("utf-8"),
                            backup,
                            binary_content=original,
                        )
                        os.chmod(target, mode)

                except OSError as exc:
                    rollback_errors.append(
                        f"{normalized}: {exc}"
                    )

            for directory in reversed(created_directories):
                try:
                    directory.rmdir()
                except OSError:
                    pass

            if rollback_errors:
                raise StagingError(
                    "rollback incomplete: " + "; ".join(rollback_errors)
                )

            raise

    @staticmethod
    def _safe_target(root: Path, relative_path: str) -> Path:
        """Resolve a relative target while rejecting unsafe parents."""

        normalized = check_relative_path(relative_path)
        target = root.joinpath(*PurePosixPath(normalized).parts)

        current = root

        for part in PurePosixPath(normalized).parts[:-1]:
            current = current / part

            if current.is_symlink():
                raise StagingError(
                    f"symlink parent is not allowed: {normalized}"
                )

            if current.exists() and not current.is_dir():
                raise StagingError(
                    f"parent component is not a directory: {normalized}"
                )

        return target

    @staticmethod
    def _atomic_write(
        target: Path,
        content: str,
        backup: tuple[bytes, int] | None,
        *,
        binary_content: bytes | None = None,
    ) -> None:
        """Write a sibling temporary file and atomically replace the target."""

        temporary_path = None

        try:
            fd, name = tempfile.mkstemp(
                prefix=f".{target.name}.",
                suffix=".merge-tmp",
                dir=target.parent,
            )
            temporary_path = Path(name)

            with os.fdopen(fd, "wb") as temporary:
                data = (
                    binary_content
                    if binary_content is not None
                    else content.encode("utf-8")
                )
                temporary.write(data)

            if backup is not None:
                os.chmod(temporary_path, backup[1])
            else:
                # New files use a conventional readable source-file mode.
                os.chmod(temporary_path, 0o644)

            os.replace(temporary_path, target)

        except OSError as exc:
            raise StagingError(
                f"cannot write {target.name}: {exc}"
            ) from exc

        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    @staticmethod
    def _ignore_entries(
        directory: str,
        names: list[str],
    ) -> set[str]:
        """Exclude generated directories and common environment files."""

        ignored = set()

        for name in names:
            if name in EXCLUDED_DIRECTORIES:
                ignored.add(name)
            elif name in EXCLUDED_FILES:
                ignored.add(name)
            elif name.startswith(".env."):
                ignored.add(name)

        return ignored

    @staticmethod
    def _reject_symlinks(root: Path) -> None:
        """Reject symlinks in the copied project."""

        for current, directories, files in os.walk(
            root,
            followlinks=False,
        ):
            current_path = Path(current)

            for name in directories + files:
                candidate = current_path / name

                if candidate.is_symlink():
                    raise StagingError(
                        f"symlink is not allowed in staging: "
                        f"{candidate.relative_to(root)}"
                    )

    @staticmethod
    def _apply(
        root: Path,
        operation: str,
        relative_path: str,
        content: str,
    ) -> None:
        """Apply one operation inside the staged project."""

        try:
            normalized = check_relative_path(relative_path)
        except ValueError as exc:
            raise StagingError(str(exc)) from exc

        parts = PurePosixPath(normalized).parts
        target = root.joinpath(*parts)

        current = root

        for part in parts[:-1]:
            current = current / part

            if current.is_symlink():
                raise StagingError(
                    f"symlink parent is not allowed: {normalized}"
                )

            if current.exists() and not current.is_dir():
                raise StagingError(
                    f"parent component is not a directory: {normalized}"
                )

        if target.is_symlink():
            raise StagingError(
                f"target is a symlink: {normalized}"
            )

        exists = target.exists()

        if exists and target.is_dir():
            raise StagingError(
                f"target is a directory: {normalized}"
            )

        if operation == "create" and exists:
            raise StagingError(
                f"cannot create existing file: {normalized}"
            )

        if operation == "update" and not exists:
            raise StagingError(
                f"cannot update missing file: {normalized}"
            )

        if operation not in ("create", "update"):
            raise StagingError(
                f"unsupported operation: {operation}"
            )

        target.parent.mkdir(parents=True, exist_ok=True)

        resolved_parent = target.parent.resolve()

        try:
            resolved_parent.relative_to(root.resolve())
        except ValueError as exc:
            raise StagingError(
                f"path escapes staging directory: {normalized}"
            ) from exc

        if target.is_symlink():
            raise StagingError(
                f"target became a symlink: {normalized}"
            )

        target.write_text(content, encoding="utf-8")
