import asyncio
import json

import pytest

from app.agents.implementer import Implementer
from app.backends.schemas import canonical_json
from app.control.implementation import (
    ImplementationFailedError,
    implement_tasks,
)
from app.control.orchestrator import Orchestrator
from app.control.state import IllegalTransitionError, Stage
from app.control.store import Store
from app.providers.stub import StubProvider

from test_planner import (
    PLAN,
    PROJECT,
    approve,
    scope_approved,
    make_planner,
)
from app.control.planning import plan_tasks


def make_implementer(provider):
    return Implementer(
        provider=provider,
        model="stub-model",
    )


def changes(*items):
    return json.dumps({"changes": list(items)})


def create(path, content):
    return {
        "operation": "create",
        "path": path,
        "content": content,
    }


def update(path, content):
    return {
        "operation": "update",
        "path": path,
        "content": content,
    }


def prepare_implementation(tmp_path):
    store = Store(tmp_path / "t.db")
    approvals_root = tmp_path / "approvals"

    orch = Orchestrator(
        store,
        approvals_root,
    )

    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)

    scope_approved(
        orch,
        approvals_root,
    )

    asyncio.run(
        plan_tasks(
            orch,
            make_planner(
                StubProvider([json.dumps(PLAN)])
            ),
            PROJECT,
        )
    )

    approve(approvals_root, "plan")

    orch.advance(
        PROJECT,
        Stage.IMPLEMENTING,
    )

    project_root = tmp_path / "project"
    project_root.mkdir()

    return store, orch, project_root


def valid_task_responses():
    first_task = changes(
        create(
            "pytest.ini",
            "[pytest]\ntestpaths = tests\n",
        ),
        create(
            "src/csv_inspector/__init__.py",
            "",
        ),
        create(
            "src/csv_inspector/main.py",
            "def inspect_csv(path):\n    pass\n",
        ),
    )

    second_task = changes(
        update(
            "src/csv_inspector/main.py",
            (
                "def inspect_csv(path):\n"
                "    with open(path, encoding='utf-8') as file:\n"
                "        rows = list(file)\n"
                "    return len(rows) - 1\n"
            ),
        ),
        create(
            "tests/test_main.py",
            (
                "from csv_inspector.main import inspect_csv\n"
                "\n"
                "def test_inspect_csv():\n"
                "    assert True\n"
            ),
        ),
    )

    return [first_task, second_task]


def test_implements_tasks_and_consolidates_changes(tmp_path):
    store, orch, project_root = prepare_implementation(tmp_path)

    provider = StubProvider(valid_task_responses())
    agent = make_implementer(provider)

    result = asyncio.run(
        implement_tasks(
            orch,
            agent,
            PROJECT,
            project_root,
        )
    )

    assert orch.load(PROJECT).stage is Stage.REVIEWING

    assert len(result.changes) == 4

    operations = {
        operation.path: operation
        for operation in result.changes
    }

    assert set(operations) == {
        "pytest.ini",
        "src/csv_inspector/__init__.py",
        "src/csv_inspector/main.py",
        "tests/test_main.py",
    }

    # main.py was created by T1 and updated by T2.
    # The final consolidated operation must still be create.
    main_operation = operations["src/csv_inspector/main.py"]

    assert main_operation.operation == "create"
    assert "encoding='utf-8'" in main_operation.content

    # The original project must remain untouched.
    assert list(project_root.iterdir()) == []

    store.close()


def test_dependent_task_receives_previous_task_content(tmp_path):
    store, orch, project_root = prepare_implementation(tmp_path)

    provider = StubProvider(valid_task_responses())
    agent = make_implementer(provider)

    asyncio.run(
        implement_tasks(
            orch,
            agent,
            PROJECT,
            project_root,
        )
    )

    assert len(provider.requests) == 2

    second_request = str(provider.requests[1])

    # T2 must receive T1's version of main.py.
    assert "def inspect_csv(path):" in second_request
    assert "pass" in second_request

    store.close()


def test_incomplete_task_response_is_retried(tmp_path):
    store, orch, project_root = prepare_implementation(tmp_path)

    incomplete_first_task = changes(
        create(
            "pytest.ini",
            "[pytest]\n",
        ),
        create(
            "src/csv_inspector/__init__.py",
            "",
        ),
        # Missing src/csv_inspector/main.py
    )

    provider = StubProvider(
        [
            incomplete_first_task,
            *valid_task_responses(),
        ]
    )

    agent = make_implementer(provider)

    result = asyncio.run(
        implement_tasks(
            orch,
            agent,
            PROJECT,
            project_root,
        )
    )

    assert orch.load(PROJECT).stage is Stage.REVIEWING

    # First task was retried, then second task executed.
    assert len(provider.requests) == 3

    assert any(
        operation.path == "src/csv_inspector/main.py"
        for operation in result.changes
    )

    store.close()


def test_implementation_rejects_wrong_stage(tmp_path):
    store = Store(tmp_path / "t.db")
    orch = Orchestrator(
        store,
        tmp_path / "approvals",
    )

    orch.create_project(PROJECT)

    project_root = tmp_path / "project"
    project_root.mkdir()

    agent = make_implementer(
        StubProvider([])
    )

    with pytest.raises(IllegalTransitionError):
        asyncio.run(
            implement_tasks(
                orch,
                agent,
                PROJECT,
                project_root,
            )
        )

    assert orch.load(PROJECT).stage is Stage.CREATED

    store.close()
