
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agents.base import BaseAgent
from app.agents.planner import Task
from app.agents.schemas import AgentInput, AgentOutput
from app.backends.schemas import (
    ChangeSet,
    check_relative_path,
)


MAX_CONTEXT_FILES = 100
MAX_CONTEXT_CHARS = 500_000


class ProjectFile(BaseModel):
    """A source file supplied to the Implementer as read-only context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    content: str = Field(max_length=200_000)

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return check_relative_path(value)


class ImplementationRequest(BaseModel):
    """Controlled input for one implementation task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Task
    project_files: list[ProjectFile] = Field(
        default_factory=list,
        max_length=MAX_CONTEXT_FILES,
    )
    allowed_paths: list[str] = Field(
        min_length=1,
        max_length=100,
    )

    @field_validator("allowed_paths")
    @classmethod
    def _validate_allowed_paths(cls, paths: list[str]) -> list[str]:
        normalized = [check_relative_path(path) for path in paths]

        if len(normalized) != len(set(normalized)):
            raise ValueError("allowed_paths contains duplicates")

        return normalized

    @model_validator(mode="after")
    def _validate_context(self) -> "ImplementationRequest":
        file_paths = [file.path for file in self.project_files]

        if len(file_paths) != len(set(file_paths)):
            raise ValueError("project_files contains duplicate paths")

        allowed = set(self.allowed_paths)

        unexpected = sorted(set(file_paths) - allowed)
        if unexpected:
            raise ValueError(
                "project_files contains paths outside allowed_paths: "
                + ", ".join(unexpected)
            )

        total_chars = sum(len(file.content) for file in self.project_files)
        if total_chars > MAX_CONTEXT_CHARS:
            raise ValueError(
                f"project context exceeds {MAX_CONTEXT_CHARS} characters"
            )

        return self


def verify_changes(
    changes: ChangeSet,
    request: ImplementationRequest,
) -> list[str]:
    """Check that proposed changes respect the supplied implementation scope."""

    errors: list[str] = []

    existing = {file.path for file in request.project_files}
    allowed = set(request.allowed_paths)

    for operation in changes.changes:
        if operation.path not in allowed:
            errors.append(
                f"{operation.path}: path is outside the allowed implementation scope"
            )
            continue

        if operation.operation == "create" and operation.path in existing:
            errors.append(
                f"{operation.path}: cannot create a file that already exists"
            )

        if operation.operation == "update" and operation.path not in existing:
            errors.append(
                f"{operation.path}: cannot update a file absent from project context"
            )

    return errors


class Implementer(BaseAgent[ChangeSet]):
    """Generate proposed file changes for one approved planner task."""

    name = "implementer"
    artifact_model = ChangeSet
    max_tokens = 8192
    timeout = 120.0

    system_prompt = (
        "You are the Implementer in a controlled software development system. "
        "Your responsibility is to implement exactly one approved task.\n\n"
        "You receive a JSON request containing:\n"
        "- The approved planner task.\n"
        "- Relevant existing project files.\n"
        "- The exact paths you are allowed to create or update.\n\n"
        "Rules:\n"
        "1. Implement only the supplied task. Do not add unrelated features.\n"
        "2. Never modify a path outside allowed_paths.\n"
        "3. Use operation=create only for a file that does not exist.\n"
        "4. Use operation=update only for a file supplied in project_files.\n"
        "5. Preserve existing behavior unless the task requires changing it.\n"
        "6. Follow the project's existing coding style and conventions.\n"
        "7. Return the complete content of every created or updated file.\n"
        "8. Do not return explanations, markdown, or partial file contents.\n"
        "9. Do not claim that tests were run or that changes were executed.\n"
        "10. If the task cannot be implemented with the supplied context, "
        "do not invent missing information. Return a validation-compatible "
        "response only when a valid implementation is possible.\n\n"
        "Return only a JSON ChangeSet."
    )

    async def run(
        self,
        agent_input: AgentInput,
    ) -> AgentOutput[ChangeSet]:
        # Reject malformed or incomplete requests before calling Gemini.
        request = ImplementationRequest.model_validate_json(agent_input.task)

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

