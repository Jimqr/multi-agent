
from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.agents.base import BaseAgent
from app.agents.planner import Task
from app.agents.schemas import AgentInput, AgentOutput
from app.backends.schemas import ChangeSet, check_relative_path


MAX_CONTEXT_FILES = 100
MAX_CONTEXT_CHARS = 500_000


class ProjectFile(BaseModel):
    """A source file supplied as read-only implementation context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    content: str = Field(max_length=200_000)

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return check_relative_path(value)


class ImplementationRequest(BaseModel):
    """Controlled input for one approved implementation task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task
    project_files: list[ProjectFile] = Field(
        default_factory=list,
        max_length=MAX_CONTEXT_FILES,
    )

    @model_validator(mode="after")
    def _validate_context(self) -> "ImplementationRequest":
        file_paths = [file.path for file in self.project_files]

        if len(file_paths) != len(set(file_paths)):
            raise ValueError("project_files contains duplicate paths")

        total_chars = sum(
            len(file.content) for file in self.project_files
        )

        if total_chars > MAX_CONTEXT_CHARS:
            raise ValueError(
                f"project context exceeds {MAX_CONTEXT_CHARS} characters"
            )

        context_paths = set(file_paths)

        missing_updates = (
            set(self.task.files_to_update) - context_paths
        )

        if missing_updates:
            raise ValueError(
                "update targets missing from project context: "
                + ", ".join(sorted(missing_updates))
            )

        existing_creates = (
            set(self.task.files_to_create) & context_paths
        )

        if existing_creates:
            raise ValueError(
                "create targets already exist in project context: "
                + ", ".join(sorted(existing_creates))
            )

        return self


def verify_changes(
    changes: ChangeSet,
    request: ImplementationRequest,
) -> list[str]:
    """Verify proposed operations against exact task permissions."""

    errors: list[str] = []

    create_paths = set(request.task.files_to_create)
    update_paths = set(request.task.files_to_update)

    for operation in changes.changes:
        path = operation.path

        if operation.operation == "create":
            if path not in create_paths:
                errors.append(
                    f"{path}: create operation is not authorized "
                    "by the task"
                )

        elif operation.operation == "update":
            if path not in update_paths:
                errors.append(
                    f"{path}: update operation is not authorized "
                    "by the task"
                )

    return errors


class Implementer(BaseAgent[ChangeSet]):
    """Generate proposed changes for one approved planner task."""

    name = "implementer"
    artifact_model = ChangeSet
    max_tokens = 8192
    timeout = 120.0

    system_prompt = (
        "You are the Implementer in a controlled software development system. "
        "Your responsibility is to implement exactly one approved task.\n\n"
        "You receive a JSON request containing:\n"
        "- The approved planner task.\n"
        "- Relevant existing project files for read-only context.\n"
        "- The task's exact files_to_create and files_to_update permissions.\n\n"
        "Rules:\n"
        "1. Implement only the supplied task. Do not add unrelated features.\n"
        "2. Use operation=create only for paths in files_to_create.\n"
        "3. Use operation=update only for paths in files_to_update.\n"
        "4. Never modify a path outside these permissions.\n"
        "5. Project files are read-only context unless explicitly authorized "
        "by the task.\n"
        "6. Preserve existing behavior unless the task requires changing it.\n"
        "7. Follow the project's existing coding style and conventions.\n"
        "8. Return the complete content of every created or updated file.\n"
        "9. Do not return explanations, markdown, or partial file contents.\n"
        "10. Do not claim that tests were run or that changes were executed.\n"
        "11. If the task cannot be implemented with the supplied context, "
        "do not invent missing information.\n\n"
        "Return only a JSON ChangeSet."
    )

    async def run(
        self,
        agent_input: AgentInput,
    ) -> AgentOutput[ChangeSet]:
        request = ImplementationRequest.model_validate_json(
            agent_input.task
        )

        output = await super().run(agent_input)

        if not output.success or output.artifact is None:
            return output

        errors = verify_changes(output.artifact, request)

        if not errors:
            return output

        return output.model_copy(
            update={
                "success": False,
                "artifact": None,
                "validation_errors": errors,
            }
        )
