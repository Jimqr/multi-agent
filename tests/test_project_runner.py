from pathlib import Path

from pydantic import ValidationError
import pytest

from app.backends.filesystem import FileSystemBackend
from app.backends.schemas import ChangeSet, FileOperation
from app.check.project_runner import ProjectRunner, ProjectRunnerError


def make_changes(path: str, content: str) -> ChangeSet:
    return ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path=path,
                content=content,
            )
        ]
    )


def create_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()

    (project / "test_example.py").write_text(
        "def test_example():\n"
        "    assert 1 + 1 == 2\n",
        encoding="utf-8",
    )

    return project


def test_project_runner_passes_valid_changes(tmp_path):
    project = create_project(tmp_path)

    changes = make_changes(
        "example.py",
        "def add(a, b):\n"
        "    return a + b\n",
    )

    result = ProjectRunner().run(project, changes)

    assert result.status == "passed"


def test_project_runner_detects_failing_tests(tmp_path):
    project = create_project(tmp_path)

    (project / "test_example.py").write_text(
        "def test_example():\n"
        "    assert 1 + 1 == 3\n",
        encoding="utf-8",
    )

    changes = make_changes(
        "example.py",
        "def add(a, b):\n"
        "    return a + b\n",
    )

    result = ProjectRunner().run(project, changes)

    assert result.status == "failed"


def test_original_project_remains_unchanged(tmp_path):
    project = create_project(tmp_path)

    changes = make_changes(
        "new_file.py",
        "print('hello')\n",
    )

    ProjectRunner().run(project, changes)

    assert not (project / "new_file.py").exists()
    assert (project / "test_example.py").exists()


def test_project_runner_cleans_up_staging_directory(tmp_path):
    project = create_project(tmp_path)
    temp_parent = tmp_path / "temporary"
    temp_parent.mkdir()

    backend = FileSystemBackend(temp_parent=temp_parent)

    runner = ProjectRunner(filesystem=backend)

    changes = make_changes(
        "new_file.py",
        "print('hello')\n",
    )

    runner.run(project, changes)

    assert list(temp_parent.iterdir()) == []


def test_project_runner_rejects_invalid_changes_at_schema_boundary():
    with pytest.raises(ValidationError):
        make_changes(
            "../outside.py",
            "print('hello')\n",
        )