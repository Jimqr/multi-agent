
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.agents.planner import PlannerArtifact
from app.control.scope import (
    ScopeResolutionError,
    ScopeResolver,
)


def make_plan(tasks):
    return PlannerArtifact.model_validate({
        "summary": "Test file scope resolution",
        "tasks": tasks,
    })


def make_task(
    task_id,
    creates=None,
    updates=None,
    depends_on=None,
):
    return {
        "id": task_id,
        "title": f"Task {task_id}",
        "description": f"Implement {task_id}",
        "requirement_ids": ["FR-1"],
        "depends_on": depends_on or [],
        "files_to_create": creates or [],
        "files_to_update": updates or [],
    }


def test_accepts_update_of_existing_file(tmp_path):
    (tmp_path / "main.py").write_text("print('old')\n")

    plan = make_plan([
        make_task("T-1", updates=["main.py"]),
    ])

    result = ScopeResolver().resolve(tmp_path, plan)

    scope = result.for_task("T-1")

    assert scope.files_to_update == ("main.py",)
    assert scope.files_to_create == ()


def test_accepts_creation_of_new_file(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
    ])

    result = ScopeResolver().resolve(tmp_path, plan)

    assert result.for_task("T-1").files_to_create == ("main.py",)


def test_accepts_update_of_file_created_by_dependency(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
        make_task(
            "T-2",
            updates=["main.py"],
            depends_on=["T-1"],
        ),
    ])

    result = ScopeResolver().resolve(tmp_path, plan)

    assert result.for_task("T-1").files_to_create == ("main.py",)
    assert result.for_task("T-2").files_to_update == ("main.py",)


def test_rejects_duplicate_creation_across_tasks(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
        make_task(
            "T-2",
            creates=["main.py"],
            depends_on=["T-1"],
        ),
    ])

    with pytest.raises(ScopeResolutionError, match="cannot create existing file"):
        ScopeResolver().resolve(tmp_path, plan)


def test_rejects_update_of_missing_file(tmp_path):
    plan = make_plan([
        make_task("T-1", updates=["missing.py"]),
    ])

    with pytest.raises(ScopeResolutionError, match="cannot update missing file"):
        ScopeResolver().resolve(tmp_path, plan)


def test_rejects_update_without_creator_dependency(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
        make_task("T-2", creates=["other.py"]),
        make_task(
            "T-3",
            updates=["main.py"],
            depends_on=["T-2"],
        ),
    ])

    with pytest.raises(
        ScopeResolutionError,
        match="which is not a dependency",
    ):
        ScopeResolver().resolve(tmp_path, plan)


@pytest.mark.parametrize(
    "path",
    [
        "../outside.py",
        "/tmp/outside.py",
        ".git/config",
        "folder/../outside.py",
    ],
)
def test_rejects_unsafe_paths(tmp_path, path):
    with pytest.raises(ValidationError):
        make_plan([
            make_task("T-1", creates=[path]),
        ])

def test_rejects_symlink_in_project(tmp_path):
    target = tmp_path / "target.py"
    target.write_text("print('hello')\n")

    link = tmp_path / "linked.py"
    link.symlink_to(target)

    plan = make_plan([
        make_task("T-1", updates=["target.py"]),
    ])

    with pytest.raises(ScopeResolutionError, match="symlink found"):
        ScopeResolver().resolve(tmp_path, plan)


def test_rejects_project_root_that_is_a_file(tmp_path):
    root = tmp_path / "project.py"
    root.write_text("print('hello')\n")

    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
    ])

    with pytest.raises(ScopeResolutionError, match="must be a directory"):
        ScopeResolver().resolve(root, plan)


def test_does_not_modify_project(tmp_path):
    existing = tmp_path / "main.py"
    existing.write_text("original\n")

    plan = make_plan([
        make_task("T-1", updates=["main.py"]),
        make_task("T-2", creates=["new.py"]),
    ])

    ScopeResolver().resolve(tmp_path, plan)

    assert existing.read_text() == "original\n"
    assert not (tmp_path / "new.py").exists()


def test_resolved_scope_contains_only_plan_paths(tmp_path):
    (tmp_path / "main.py").write_text("original\n")

    plan = make_plan([
        make_task(
            "T-1",
            creates=["new.py"],
            updates=["main.py"],
        ),
    ])

    result = ScopeResolver().resolve(tmp_path, plan)
    scope = result.for_task("T-1")

    assert set(scope.files_to_create) == {"new.py"}
    assert set(scope.files_to_update) == {"main.py"}


def test_rejects_unknown_task_id(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
    ])

    result = ScopeResolver().resolve(tmp_path, plan)

    with pytest.raises(ScopeResolutionError, match="no resolved scope"):
        result.for_task("T-99")

def test_accepts_transitive_dependency(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
        make_task(
            "T-2",
            creates=["helper.py"],
            depends_on=["T-1"],
        ),
        make_task(
            "T-3",
            updates=["main.py"],
            depends_on=["T-2"],
        ),
    ])

    result = ScopeResolver().resolve(tmp_path, plan)

    assert result.for_task("T-3").files_to_update == ("main.py",)


def test_rejects_existing_file_as_parent_directory(tmp_path):
    (tmp_path / "src").write_text("not a directory")

    plan = make_plan([
        make_task("T-1", creates=["src/main.py"]),
    ])

    with pytest.raises(
        ScopeResolutionError,
        match="parent path is not a directory",
    ):
        ScopeResolver().resolve(tmp_path, plan)


def test_rejects_planned_file_as_parent_directory(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["src/main.py"]),
        make_task(
            "T-2",
            creates=["src/main.py/child.py"],
            depends_on=["T-1"],
        ),
    ])

    with pytest.raises(
        ScopeResolutionError,
        match="conflicts with existing file",
    ):
        ScopeResolver().resolve(tmp_path, plan)


def test_rejects_file_creation_over_existing_descendants(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')")

    plan = make_plan([
        make_task("T-1", creates=["src"]),
    ])

    with pytest.raises(ScopeResolutionError):
        ScopeResolver().resolve(tmp_path, plan)
        
def test_accepts_read_of_existing_file(tmp_path):
    (tmp_path / "config.py").write_text("DEBUG = True\n")

    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
    ])
    plan.tasks[0].files_to_read = ["config.py"]

    result = ScopeResolver().resolve(tmp_path, plan)

    assert result.for_task("T-1").files_to_read == ("config.py",)


def test_accepts_read_of_file_created_by_dependency(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["helper.py"]),
        make_task(
            "T-2",
            creates=["main.py"],
            depends_on=["T-1"],
        ),
    ])

    plan.tasks[1].files_to_read = ["helper.py"]

    result = ScopeResolver().resolve(tmp_path, plan)

    assert result.for_task("T-2").files_to_read == ("helper.py",)


def test_rejects_read_of_file_created_by_unrelated_task(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["helper.py"]),
        make_task("T-2", creates=["main.py"]),
    ])

    plan.tasks[1].files_to_read = ["helper.py"]

    with pytest.raises(
        ScopeResolutionError,
        match="which is not a dependency",
    ):
        ScopeResolver().resolve(tmp_path, plan)


def test_rejects_read_of_missing_file(tmp_path):
    plan = make_plan([
        make_task("T-1", creates=["main.py"]),
    ])

    plan.tasks[0].files_to_read = ["missing.py"]

    with pytest.raises(
        ScopeResolutionError,
        match="cannot read missing file",
    ):
        ScopeResolver().resolve(tmp_path, plan)
