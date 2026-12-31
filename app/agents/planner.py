
from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agents.base import BaseAgent
from app.agents.requirements import Ambiguity, RequirementsArtifact
from app.agents.schemas import AgentInput, AgentOutput
from app.backends.schemas import check_relative_path


TASK_ID = re.compile(r"T-[1-9]\d*")
REQUIREMENT_ID = re.compile(r"(?:FR|NFR)-[1-9]\d*")


class _ArtifactModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class Task(_ArtifactModel):
    id: str
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    requirement_ids: list[str] = Field(min_length=1)
    depends_on: list[str] = Field(default_factory=list)

    files_to_read: list[str] = Field(default_factory=list)
    files_to_create: list[str] = Field(default_factory=list)
    files_to_update: list[str] = Field(default_factory=list)

    @field_validator(
        "files_to_read",
        "files_to_create",
        "files_to_update",
    )
    @classmethod
    def _validate_paths(cls, paths: list[str]) -> list[str]:
        normalized = [check_relative_path(path) for path in paths]

        if len(normalized) != len(set(normalized)):
            raise ValueError("file paths must not contain duplicates")

        return normalized

    @model_validator(mode="after")
    def _check_task(self) -> "Task":
        if not TASK_ID.fullmatch(self.id):
            raise ValueError(f"task id must look like T-1, got {self.id!r}")

        for rid in self.requirement_ids:
            if not REQUIREMENT_ID.fullmatch(rid):
                raise ValueError(
                    f"requirement id must look like FR-1 or NFR-1, got {rid!r}"
                )

        if not self.files_to_create and not self.files_to_update:
            raise ValueError("Task must specify at least one writable file path")

        if len(set(self.requirement_ids)) != len(self.requirement_ids):
            raise ValueError(f"{self.id} lists a requirement more than once")

        if len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError(f"{self.id} lists a dependency more than once")

        if self.id in self.depends_on:
            raise ValueError(f"{self.id} cannot depend on itself")

        create_update_overlap = (
            set(self.files_to_create) & set(self.files_to_update)
        )
        if create_update_overlap:
            raise ValueError(
                f"{self.id} cannot create and update the same path: "
                + ", ".join(sorted(create_update_overlap))
            )

        create_read_overlap = (
            set(self.files_to_create) & set(self.files_to_read)
        )
        if create_read_overlap:
            raise ValueError(
                f"{self.id} cannot read and create the same path: "
                + ", ".join(sorted(create_read_overlap))
            )

        return self


class PlannerArtifact(_ArtifactModel):
    summary: str = Field(min_length=1)
    tasks: list[Task] = Field(min_length=1)
    ambiguities: list[Ambiguity] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_order(self) -> "PlannerArtifact":
        ids = [task.id for task in self.tasks]

        if len(ids) != len(set(ids)):
            raise ValueError("task ids must be unique")

        seen: set[str] = set()

        for task in self.tasks:
            for dependency in task.depends_on:
                if dependency not in seen:
                    raise ValueError(
                        f"{task.id} depends on {dependency}, "
                        "which must be listed earlier"
                    )

            seen.add(task.id)

        return self


def has_plannable_requirements(requirements: RequirementsArtifact) -> bool:
    """Return True if there is at least one FR or NFR to turn into a task."""
    return bool(
        requirements.functional_requirements
        or requirements.non_functional_requirements
    )


def verify_coverage(
    plan: PlannerArtifact,
    requirements: RequirementsArtifact,
) -> list[str]:
    """Strict coverage: no unknown references, and every approved requirement covered."""
    approved = {
        requirement.id
        for requirement in (
            requirements.functional_requirements
            + requirements.non_functional_requirements
        )
    }

    errors: list[str] = []

    for task in plan.tasks:
        unknown = [
            rid for rid in task.requirement_ids
            if rid not in approved
        ]

        if unknown:
            errors.append(
                f"{task.id} references unapproved requirement(s): "
                + ", ".join(unknown)
            )

    covered = {
        rid
        for task in plan.tasks
        for rid in task.requirement_ids
    }

    uncovered = sorted(approved - covered)

    if uncovered:
        errors.append(
            "approved requirements not covered by any task: "
            + ", ".join(uncovered)
        )

    return errors


class TechnicalPlanner(BaseAgent[PlannerArtifact]):
    name = "technical_planner"
    artifact_model = PlannerArtifact
    max_tokens = 2048

    system_prompt = (
        "You are a Technical Planner in a software development pipeline. "
        "You receive a JSON requirements artifact that a human has already approved. "
        "Produce an ordered list of implementation tasks.\n\n"

        "Rules:\n"
        "1. Use only the approved requirements. Do not add features, requirements, "
        "or constraints that are not in the input.\n"
        "2. Every approved requirement ID must appear in at least one task's requirement_ids.\n"
        "3. Use only requirement IDs that appear in the input.\n"
        "4. Task IDs are T-1, T-2, and so on. A task may depend only on tasks listed "
        "before it.\n"
        "5. If something needed for a task is missing from the requirements, report it "
        "under ambiguities as a question. Do not guess.\n"
        "6. Every task must specify at least one path across "
        "files_to_create and files_to_update.\n"
        "7. files_to_read must list existing project files needed as read-only context. "
        "Do not list unrelated files.\n"
        "8. files_to_create must contain paths for new files only.\n"
        "9. files_to_update must contain paths for existing files only.\n"
        "10. A task may list the same path in files_to_read and files_to_update.\n"
        "11. Do not list a path in both files_to_read and files_to_create.\n"
        "12. Never use absolute paths, parent-directory traversal, or paths "
        "outside the project.\n"
        "13. Do not assign the same path to both files_to_create and files_to_update.\n"
        "14. Return only the JSON artifact.\n"
    )

    async def run(self, agent_input: AgentInput) -> AgentOutput[PlannerArtifact]:
        output = await super().run(agent_input)

        if not output.success or output.artifact is None:
            return output

        requirements = RequirementsArtifact.model_validate_json(agent_input.task)
        errors = verify_coverage(output.artifact, requirements)

        if not errors:
            return output

        return output.model_copy(
            update={
                "success": False,
                "artifact": None,
                "validation_errors": errors,
            }
        )
