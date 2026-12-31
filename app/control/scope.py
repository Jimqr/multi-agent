
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from app.agents.planner import PlannerArtifact
from app.backends.filesystem import EXCLUDED_DIRECTORIES, EXCLUDED_FILES
from app.backends.schemas import check_relative_path


class ScopeResolutionError(Exception):
    """Raised when an approved plan contains invalid file scopes."""


@dataclass(frozen=True)
class TaskScope:
    task_id: str
    files_to_create: tuple[str, ...]
    files_to_update: tuple[str, ...]
    files_to_read: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedScope:
    project_root: Path
    task_scopes: tuple[TaskScope, ...]

    def for_task(self, task_id: str) -> TaskScope:
        for scope in self.task_scopes:
            if scope.task_id == task_id:
                return scope

        raise ScopeResolutionError(
            f"no resolved scope for task {task_id!r}"
        )


class ScopeResolver:
    """Validate task file scopes against the project and dependencies."""

    def resolve(
        self,
        project_root: str | Path,
        plan: PlannerArtifact,
    ) -> ResolvedScope:
        root_path = Path(project_root)

        if root_path.is_symlink():
            raise ScopeResolutionError(
                "project root cannot be a symlink"
            )

        try:
            root = root_path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ScopeResolutionError(
                f"cannot resolve project root: {exc}"
            ) from exc

        if not root.is_dir():
            raise ScopeResolutionError(
                "project root must be a directory"
            )

        virtual_files = self._scan_files(root)
        creators: dict[str, str] = {}
        ancestors: dict[str, set[str]] = {}
        resolved: list[TaskScope] = []

        for task in plan.tasks:
            dependencies = set(task.depends_on)
            task_ancestors = set(dependencies)

            for dependency in dependencies:
                task_ancestors.update(ancestors[dependency])

            read_paths: list[str] = []
            create_paths: list[str] = []
            update_paths: list[str] = []

            # Read permissions are checked against the current virtual
            # project state, before this task's new files are registered.
            for path in task.files_to_read:
                normalized = self._validate_path(root, path)

                self._check_virtual_path(
                    normalized,
                    virtual_files,
                    creating=False,
                )

                if normalized not in virtual_files:
                    raise ScopeResolutionError(
                        f"{task.id} cannot read missing file: "
                        f"{normalized}"
                    )

                creator = creators.get(normalized)

                if (
                    creator is not None
                    and creator not in task_ancestors
                ):
                    raise ScopeResolutionError(
                        f"{task.id} cannot read {normalized}: "
                        f"it was created by {creator}, which is not "
                        "a dependency"
                    )

                read_paths.append(normalized)

            for path in task.files_to_create:
                normalized = self._validate_path(root, path)

                self._check_virtual_path(
                    normalized,
                    virtual_files | set(create_paths),
                    creating=True,
                )

                if normalized in virtual_files:
                    raise ScopeResolutionError(
                        f"{task.id} cannot create existing file: "
                        f"{normalized}"
                    )

                create_paths.append(normalized)

            for path in task.files_to_update:
                normalized = self._validate_path(root, path)

                self._check_virtual_path(
                    normalized,
                    virtual_files,
                    creating=False,
                )

                if normalized not in virtual_files:
                    raise ScopeResolutionError(
                        f"{task.id} cannot update missing file: "
                        f"{normalized}"
                    )

                creator = creators.get(normalized)

                if (
                    creator is not None
                    and creator not in task_ancestors
                ):
                    raise ScopeResolutionError(
                        f"{task.id} cannot update {normalized}: "
                        f"it was created by {creator}, which is not "
                        "a dependency"
                    )

                update_paths.append(normalized)

            # Register new files only after validating this task's reads
            # and updates. Later dependent tasks can then access them.
            for path in create_paths:
                virtual_files.add(path)
                creators[path] = task.id

            ancestors[task.id] = task_ancestors

            resolved.append(
                TaskScope(
                    task_id=task.id,
                    files_to_create=tuple(create_paths),
                    files_to_update=tuple(update_paths),
                    files_to_read=tuple(read_paths),
                )
            )

        return ResolvedScope(
            project_root=root,
            task_scopes=tuple(resolved),
        )

    @staticmethod
    def _check_virtual_path(
        path: str,
        virtual_files: set[str],
        *,
        creating: bool,
    ) -> None:
        parts = PurePosixPath(path).parts

        # A file cannot be used as a parent directory.
        for index in range(1, len(parts)):
            parent = "/".join(parts[:index])

            if parent in virtual_files:
                raise ScopeResolutionError(
                    f"path conflicts with existing file: {parent}"
                )

        # A file cannot replace a path that already has files beneath it.
        if creating:
            prefix = path + "/"

            if any(
                existing.startswith(prefix)
                for existing in virtual_files
            ):
                raise ScopeResolutionError(
                    f"file path conflicts with existing descendants: "
                    f"{path}"
                )

    @staticmethod
    def _validate_path(root: Path, path: str) -> str:
        try:
            normalized = check_relative_path(path)
        except (TypeError, ValueError) as exc:
            raise ScopeResolutionError(
                f"unsafe file path {path!r}: {exc}"
            ) from exc

        parts = PurePosixPath(normalized).parts
        current = root

        for index, part in enumerate(parts):
            if (
                part in EXCLUDED_DIRECTORIES
                or part in EXCLUDED_FILES
                or part.startswith(".env.")
            ):
                raise ScopeResolutionError(
                    f"path uses an excluded entry: {normalized}"
                )

            current = current / part

            if current.is_symlink():
                raise ScopeResolutionError(
                    f"symlink is not allowed: {normalized}"
                )

            if index < len(parts) - 1:
                if current.exists() and not current.is_dir():
                    raise ScopeResolutionError(
                        f"parent path is not a directory: {normalized}"
                    )

        try:
            current.resolve(strict=False).relative_to(root)
        except (ValueError, OSError, RuntimeError) as exc:
            raise ScopeResolutionError(
                f"path escapes project root: {normalized}"
            ) from exc

        if current.exists() and not current.is_file():
            raise ScopeResolutionError(
                f"path is not a regular file: {normalized}"
            )

        return normalized

    @staticmethod
    def _scan_files(root: Path) -> set[str]:
        """Collect regular files, rejecting symlinks."""

        files: set[str] = set()

        for current, directories, filenames in os.walk(
            root,
            followlinks=False,
        ):
            current_path = Path(current)

            for name in list(directories):
                candidate = current_path / name

                if candidate.is_symlink():
                    raise ScopeResolutionError(
                        f"symlink found in project: "
                        f"{candidate.relative_to(root)}"
                    )

                if (
                    name in EXCLUDED_DIRECTORIES
                    or name in EXCLUDED_FILES
                    or name.startswith(".env.")
                ):
                    directories.remove(name)

            for name in filenames:
                candidate = current_path / name

                if candidate.is_symlink():
                    raise ScopeResolutionError(
                        f"symlink found in project: "
                        f"{candidate.relative_to(root)}"
                    )

                if (
                    name in EXCLUDED_FILES
                    or name.startswith(".env.")
                ):
                    continue

                if candidate.is_file():
                    files.add(
                        candidate.relative_to(root).as_posix()
                    )

        return files
