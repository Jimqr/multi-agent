import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.agents.implementer import (
    Implementer,
    ImplementationRequest,
    ProjectFile,
    verify_changes,
)
from app.agents.planner import Task
from app.agents.schemas import AgentInput
from app.backends.schemas import ChangeSet, FileOperation
from app.providers.base import ProviderResponse


def make_task():
    return Task(
        id="T-1",
        title="Add greeting function",
        description="Create a function that returns a greeting.",
        requirement_ids=["FR-1"],
        depends_on=[],
        files_to_create=["app/greetings.py"],
        files_to_update=["app/main.py"],
    )


def make_request():
    return ImplementationRequest(
        task=make_task(),
        project_files=[
            ProjectFile(
                path="app/main.py",
                content="def main():\n    pass\n",
            ),
            ProjectFile(
                path="app/config.py",
                content="DEBUG = False\n",
            ),
        ],
    )


def test_accepts_valid_update():
    request = make_request()
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="update",
                path="app/main.py",
                content="def main():\n    print('Hello')\n",
            )
        ]
    )

    errors = verify_changes(changes, request)

    assert errors == []


def test_accepts_valid_create():
    request = make_request()
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="app/greetings.py",
                content="def greet():\n    return 'Hello'\n",
            )
        ]
    )

    errors = verify_changes(changes, request)

    assert errors == []


def test_rejects_path_outside_allowed_scope():
    request = make_request()
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="app/unauthorized.py",
                content="print('Hello')",
            )
        ]
    )

    errors = verify_changes(changes, request)

    assert errors


def test_rejects_create_for_existing_file():
    request = make_request()
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="app/main.py",
                content="print('Hello')",
            )
        ]
    )

    errors = verify_changes(changes, request)

    assert errors


def test_rejects_update_for_missing_file():
    request = make_request()
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="update",
                path="app/greetings.py",
                content="print('Hello')",
            )
        ]
    )

    errors = verify_changes(changes, request)

    assert errors


def test_rejects_duplicate_project_file_paths():
    with pytest.raises(ValidationError):
        ImplementationRequest(
            task=make_task(),
            project_files=[
                ProjectFile(path="app/main.py", content="first"),
                ProjectFile(path="app/main.py", content="second"),
            ],
            allowed_paths=["app/main.py"],
        )


def test_accepts_read_only_context_outside_write_scope():
    request = make_request()

    assert len(request.project_files) == 2


def make_provider_response(changes):
    return ProviderResponse(
        text=json.dumps(changes),
        provider="stub",
        model="test-model",
        latency_s=0.1,
        input_tokens=100,
        output_tokens=50,
        finish_reason="stop",
        request_id="test-request",
    )

def test_rejects_missing_update_context():
    with pytest.raises(
        ValidationError,
        match="update targets missing from project context",
    ):
        ImplementationRequest(
            task=make_task(),
            project_files=[],
        )


def test_rejects_existing_create_target():
    task = make_task()

    with pytest.raises(
        ValidationError,
        match="create targets already exist",
    ):
        ImplementationRequest(
            task=task,
            project_files=[
                ProjectFile(
                    path="app/main.py",
                    content="pass",
                ),
                ProjectFile(
                    path="app/greetings.py",
                    content="already exists",
                ),
            ],
        )

def make_valid_request_json():
    return json.dumps(
        {
            "task": {
                "id": "T-1",
                "title": "Add greeting function",
                "description": "Create a function that returns a greeting.",
                "requirement_ids": ["FR-1"],
                "depends_on": [],
                "files_to_create": ["app/greetings.py"],
                "files_to_update": ["app/main.py"],
            },
            "project_files": [
                {
                    "path": "app/main.py",
                    "content": "def main():\n    pass\n",
                },
                {
                    "path": "app/config.py",
                    "content": "DEBUG = False\n",
                },
            ],
        }
    )

def make_implementer(provider):
    return Implementer(
        provider=provider,
        model="test-model",
    )


@pytest.mark.asyncio
async def test_run_accepts_valid_provider_changes():
    provider = AsyncMock()

    provider.generate.return_value = make_provider_response(
        {
            "changes": [
                {
                    "operation": "create",
                    "path": "app/greetings.py",
                    "content": "def greet():\n    return 'Hello'\n",
                }
            ]
        }
    )

    implementer = make_implementer(provider)

    output = await implementer.run(
        AgentInput(task=make_valid_request_json())
    )

    assert output.success is True
    assert output.artifact is not None
    assert output.artifact.changes[0].path == "app/greetings.py"
    assert output.validation_errors == []
    provider.generate.assert_awaited_once()

@pytest.mark.asyncio
async def test_run_rejects_provider_changes_outside_scope():
    provider = AsyncMock()

    provider.generate.return_value = make_provider_response(
        {
            "changes": [
                {
                    "operation": "create",
                    "path": "app/unauthorized.py",
                    "content": "print('unauthorized')",
                }
            ]
        }
    )

    implementer = make_implementer(provider)

    output = await implementer.run(
        AgentInput(task=make_valid_request_json())
    )

    assert output.success is False
    assert output.artifact is None
    assert any(
        "create operation is not authorized" in error
        for error in output.validation_errors
    )

    provider.generate.assert_awaited_once()
    
@pytest.mark.asyncio
async def test_run_rejects_malformed_request_before_provider_call():
    provider = AsyncMock()
    implementer = make_implementer(provider)

    with pytest.raises(ValidationError):
        await implementer.run(
            AgentInput(task="not valid JSON")
        )

    provider.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_run_rejects_provider_response_with_invalid_schema():
    provider = AsyncMock()

    provider.generate.return_value = make_provider_response(
        {
            "changes": [
                {
                    "operation": "invalid-operation",
                    "path": "app/main.py",
                    "content": "print('Hello')",
                }
            ]
        }
    )

    implementer = make_implementer(provider)

    output = await implementer.run(
        AgentInput(task=make_valid_request_json())
    )

    assert output.success is False
    assert output.artifact is None
    assert output.validation_errors
    provider.generate.assert_awaited_once()

def test_rejects_create_on_update_only_path():
    request = make_request()

    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="app/main.py",
                content="print('Hello')",
            )
        ]
    )

    errors = verify_changes(changes, request)

    assert errors
    assert "create operation is not authorized" in errors[0]


def test_rejects_update_on_create_only_path():
    request = make_request()

    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="update",
                path="app/greetings.py",
                content="print('Hello')",
            )
        ]
    )

    errors = verify_changes(changes, request)

    assert errors
    assert "update operation is not authorized" in errors[0]