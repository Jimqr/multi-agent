
from __future__ import annotations

from pathlib import Path

from app.agents.implementer import (
    ImplementationRequest,
    ProjectFile,
    verify_changes,
)
from app.agents.planner import PlannerArtifact
from app.backends.schemas import (
    ChangeSet,
    FileOperation,
    canonical_json,
)
from app.control.audit import sha256_text
from app.control.orchestrator import Orchestrator
from app.control.planning import (
    MAX_ATTEMPTS,
    StageFailedError,
    run_stage,
)
from app.control.scope import (
    ScopeResolutionError,
    ScopeResolver,
)
from app.control.state import IllegalTransitionError, Stage


MAX_FILE_BYTES = 800_000


class ImplementationFailedError(Exception):
    """Raised when the implementation stage cannot complete."""


def _read_project_file(root: Path, relative_path: str) -> str:
    """Read one safe, regular UTF-8 project file."""

    candidate = root / relative_path
    current = root

    for part in Path(relative_path).parts:
        current = current / part

        if current.is_symlink():
            raise ImplementationFailedError(
                f"symlink is not allowed: {relative_path}"
            )

    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ImplementationFailedError(
            f"cannot safely resolve {relative_path}: {exc}"
        ) from exc

    if not resolved.is_file():
        raise ImplementationFailedError(
            f"not a regular file: {relative_path}"
        )

    try:
        if resolved.stat().st_size > MAX_FILE_BYTES:
            raise ImplementationFailedError(
                f"file is too large for implementation context: "
                f"{relative_path}"
            )

        content = resolved.read_bytes().decode("utf-8")

    except UnicodeDecodeError as exc:
        raise ImplementationFailedError(
            f"file is not valid UTF-8: {relative_path}"
        ) from exc

    except OSError as exc:
        raise ImplementationFailedError(
            f"cannot read {relative_path}: {exc}"
        ) from exc

    if len(content) > 200_000:
        raise ImplementationFailedError(
            f"file exceeds the context character limit: {relative_path}"
        )

    return content


def _build_context(
    root: Path,
    task,
    overlay: dict[str, str],
) -> list[ProjectFile]:
    """Build context using only the task's read and update permissions."""

    paths = list(
        dict.fromkeys(
            [*task.files_to_read, *task.files_to_update]
        )
    )

    project_files: list[ProjectFile] = []

    for path in paths:
        if path in overlay:
            content = overlay[path]
        else:
            content = _read_project_file(root, path)

        project_files.append(
            ProjectFile(
                path=path,
                content=content,
            )
        )

    return project_files


def _mark_failed(
    orch: Orchestrator,
    project_id: str,
    reason: str,
) -> None:
    """Move an active implementation stage to FAILED."""

    state = orch.load(project_id)

    if state.stage is Stage.IMPLEMENTING:
        orch.advance(
            project_id,
            Stage.FAILED,
            evidence={"reason": reason},
        )


def _verify_task_completeness(changes, task) -> list[str]:
    expected = (
        set(task.files_to_create)
        | set(task.files_to_update)
    )

    actual = {
        operation.path
        for operation in changes.changes
    }

    return [
        f"{path}: authorized writable path was not returned"
        for path in sorted(expected - actual)
    ]


def _validate_task_changes(
    changes: ChangeSet,
    request: ImplementationRequest,
    task,
) -> None:
    """Apply the same validation to new and recovered task outputs."""

    completeness_errors = _verify_task_completeness(
        changes,
        task,
    )

    if completeness_errors:
        raise ImplementationFailedError(
            f"{task.id} returned incomplete changes: "
            + "; ".join(completeness_errors)
        )

    errors = verify_changes(changes, request)

    if errors:
        raise ImplementationFailedError(
            f"{task.id} returned invalid changes: "
            + "; ".join(errors)
        )


def _apply_task_changes(
    changes: ChangeSet,
    task_scope,
    task_id: str,
    overlay: dict[str, str],
    created_paths: set[str],
    consolidated: dict[str, FileOperation],
) -> None:
    """Apply validated task output to the in-memory accumulated result."""

    allowed_create = set(task_scope.files_to_create)
    allowed_update = set(task_scope.files_to_update)

    for operation in changes.changes:
        path = operation.path

        if operation.operation == "create":
            if path not in allowed_create:
                raise ImplementationFailedError(
                    f"{task_id} attempted unauthorized create: {path}"
                )

            created_paths.add(path)

        elif operation.operation == "update":
            if path not in allowed_update:
                raise ImplementationFailedError(
                    f"{task_id} attempted unauthorized update: {path}"
                )

        overlay[path] = operation.content

        final_operation = (
            "create"
            if path in created_paths
            else "update"
        )

        consolidated[path] = FileOperation(
            operation=final_operation,
            path=path,
            content=operation.content,
        )


async def implement_tasks(
    orch: Orchestrator,
    agent,
    project_id: str,
    project_root: str | Path,
    max_attempts: int = MAX_ATTEMPTS,
) -> ChangeSet:
    """Execute approved implementation tasks sequentially.

    Completed tasks are recovered from persistent checkpoints.
    Remaining tasks execute normally, using the reconstructed overlay.

    The original project is never modified.
    """

    state = orch.load(project_id)

    if state.stage is not Stage.IMPLEMENTING:
        raise IllegalTransitionError(
            "implementation tasks can only run in IMPLEMENTING stage"
        )

    if max_attempts < 1:
        raise ValueError(
            f"max_attempts must be at least 1, got {max_attempts}"
        )

    try:
        approved_text = orch.approved_text(project_id, "plan")

        plan = PlannerArtifact.model_validate_json(
            approved_text
        )

        plan_sha256 = state.artifact_hashes.get("plan")

        if not isinstance(plan_sha256, str) or not plan_sha256:
            raise ImplementationFailedError(
                "approved plan artifact hash is missing"
            )

        resolved = ScopeResolver().resolve(
            project_root,
            plan,
        )

        root = resolved.project_root

        # Recover checkpoints belonging to this exact approved plan.
        checkpoints = orch.get_task_checkpoints(
            project_id,
            plan_sha256,
        )

        checkpoints_by_index: dict[int, dict] = {}

        for checkpoint in checkpoints:
            index = checkpoint.get("task_index")

            if not isinstance(index, int) or isinstance(index, bool):
                raise ImplementationFailedError(
                    "checkpoint contains an invalid task index"
                )

            if index < 0 or index >= len(plan.tasks):
                raise ImplementationFailedError(
                    f"checkpoint task index is out of range: {index}"
                )

            if index in checkpoints_by_index:
                raise ImplementationFailedError(
                    f"duplicate checkpoint for task index {index}"
                )

            checkpoints_by_index[index] = checkpoint

        # A later checkpoint without an earlier one cannot be safely
        # reconstructed because its input may depend on earlier output.
        if checkpoints_by_index:
            highest_index = max(checkpoints_by_index)

            missing = [
                index
                for index in range(highest_index + 1)
                if index not in checkpoints_by_index
            ]

            if missing:
                raise ImplementationFailedError(
                    "implementation checkpoint sequence has gaps: "
                    + ", ".join(map(str, missing))
                )

        overlay: dict[str, str] = {}
        created_paths: set[str] = set()
        consolidated: dict[str, FileOperation] = {}

        for task_index, task in enumerate(plan.tasks):
            task_scope = resolved.for_task(task.id)

            project_files = _build_context(
                root,
                task,
                overlay,
            )

            request = ImplementationRequest(
                task=task,
                project_files=project_files,
            )

            request_text = canonical_json(request)
            input_sha256 = sha256_text(request_text)

            checkpoint = checkpoints_by_index.get(task_index)

            if checkpoint is not None:
                if checkpoint.get("task_id") != task.id:
                    raise ImplementationFailedError(
                        f"checkpoint task mismatch at index {task_index}: "
                        f"expected {task.id!r}, "
                        f"found {checkpoint.get('task_id')!r}"
                    )

                if checkpoint.get("task_input_sha256") != input_sha256:
                    raise ImplementationFailedError(
                        f"{task.id} checkpoint input does not match "
                        "the reconstructed task input"
                    )

                output_sha256 = checkpoint.get("output_sha256")

                if not isinstance(output_sha256, str):
                    raise ImplementationFailedError(
                        f"{task.id} checkpoint has an invalid output hash"
                    )

                try:
                    output_text = orch.get_artifact(output_sha256)
                    changes = ChangeSet.model_validate_json(output_text)
                except Exception as exc:
                    raise ImplementationFailedError(
                        f"cannot recover checkpoint for {task.id}: {exc}"
                    ) from exc

                _validate_task_changes(
                    changes,
                    request,
                    task,
                )

            else:
                changes = await run_stage(
                    orch,
                    agent,
                    project_id,
                    Stage.IMPLEMENTING,
                    request_text,
                    max_attempts,
                    artifact_validator=lambda result: (
                        _verify_task_completeness(result, task)
                    ),
                )

                _validate_task_changes(
                    changes,
                    request,
                    task,
                )

                # Persist only after the task output has passed validation.
                orch.record_task_checkpoint(
                    project_id,
                    task_id=task.id,
                    task_index=task_index,
                    plan_sha256=plan_sha256,
                    task_input_sha256=input_sha256,
                    output_text=canonical_json(changes),
                )

            # Recovered and newly generated results follow the same path.
            _apply_task_changes(
                changes,
                task_scope,
                task.id,
                overlay,
                created_paths,
                consolidated,
            )

        final_changes = ChangeSet(
            changes=list(consolidated.values())
        )

        digest = orch.stash_artifact(
            canonical_json(final_changes)
        )

        orch.advance(
            project_id,
            Stage.REVIEWING,
            evidence={
                "changes_sha256": digest,
                "task_count": len(plan.tasks),
                "changed_file_count": len(final_changes.changes),
            },
        )

        return final_changes

    except Exception as exc:
        _mark_failed(
            orch,
            project_id,
            str(exc),
        )

        if isinstance(exc, ImplementationFailedError):
            raise

        if isinstance(exc, StageFailedError):
            raise ImplementationFailedError(
                f"implementation attempts exhausted: {exc}"
            ) from exc

        if isinstance(exc, ScopeResolutionError):
            raise ImplementationFailedError(
                f"approved plan has invalid file scopes: {exc}"
            ) from exc

        raise ImplementationFailedError(
            f"implementation stage failed: {exc}"
        ) from exc
