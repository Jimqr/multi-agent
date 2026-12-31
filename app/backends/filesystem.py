
from __future__ import annotations

import os
import shutil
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
        """Yield a staged project containing the proposed changes.

        The original project is never modified.

        The returned path is valid only inside the with block.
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

                for operation in changes.changes:
                    self._apply(staged_root, operation.operation,
                                operation.path, operation.content)

                yield staged_root

        except StagingError:
            raise
        except OSError as exc:
            raise StagingError(
                f"staging operation failed: {exc}"
            ) from exc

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

        # Validate every existing parent component.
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

        # Confirm the resolved parent remains inside the workspace.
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

