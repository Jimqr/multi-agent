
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
