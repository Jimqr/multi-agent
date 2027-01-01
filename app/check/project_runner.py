
from __future__ import annotations

from pathlib import Path

from app.backends.filesystem import FileSystemBackend, StagingError
from app.backends.schemas import ChangeSet, CheckResult
from app.check.runner import RunnerError, TestRunner


class ProjectRunnerError(Exception):
    """Raised when project staging or testing cannot be completed."""


class ProjectRunner:
    """Stage a project, apply proposed changes, and run its tests."""

    def __init__(
        self,
        filesystem: FileSystemBackend | None = None,
        test_runner: TestRunner | None = None,
    ):
        self.filesystem = filesystem or FileSystemBackend()
        self.test_runner = test_runner or TestRunner()

    def run(
        self,
        project_root: str | Path,
        changes: ChangeSet,
    ) -> CheckResult:
        """Test proposed changes against a temporary copy of a project."""

        try:
            with self.filesystem.stage(project_root, changes) as staged_root:
                return self.test_runner.run_project(staged_root)

        except (StagingError, RunnerError) as exc:
            raise ProjectRunnerError(
                f"project testing could not be completed: {exc}"
            ) from exc

    def run_with_snapshot(
        self,
        project_root: str | Path,
        changes: ChangeSet,
    ) -> tuple[CheckResult, dict[str, str]]:
        """Test proposed changes and return their original file snapshot.

        The snapshot is captured from the same staged baseline used for
        testing, before proposed changes are applied.
        """

        try:
            with self.filesystem.stage_with_snapshot(
                project_root,
                changes,
            ) as (staged_root, snapshot):
                result = self.test_runner.run_project(staged_root)
                return result, snapshot

        except (StagingError, RunnerError) as exc:
            raise ProjectRunnerError(
                f"project testing could not be completed: {exc}"
            ) from exc
