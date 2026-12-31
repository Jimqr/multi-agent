from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Stage(str, Enum):
    CREATED = "created"
    PLANNING = "planning"
    AWAITING_SCOPE_APPROVAL = "awaiting_scope_approval"
    AWAITING_PLAN_APPROVAL = "awaiting_plan_approval"
    IMPLEMENTING = "implementing"
    REVIEWING = "reviewing"
    TESTING = "testing"
    AWAITING_MERGE_APPROVAL = "awaiting_merge_approval"
    MERGED = "merged"
    FAILED = "failed"
    REJECTED = "rejected"


ALLOWED_TRANSITIONS: dict[Stage, frozenset[Stage]] = {
    Stage.CREATED: frozenset({Stage.PLANNING, Stage.FAILED}),
    Stage.PLANNING: frozenset({Stage.AWAITING_SCOPE_APPROVAL, Stage.REJECTED, Stage.FAILED}),
    Stage.AWAITING_SCOPE_APPROVAL: frozenset({Stage.AWAITING_PLAN_APPROVAL, Stage.REJECTED, Stage.FAILED}),
    Stage.AWAITING_PLAN_APPROVAL: frozenset({Stage.IMPLEMENTING, Stage.REJECTED}),
    Stage.IMPLEMENTING: frozenset({Stage.REVIEWING, Stage.FAILED}),
    Stage.REVIEWING: frozenset({Stage.TESTING, Stage.IMPLEMENTING, Stage.FAILED}),
    Stage.TESTING: frozenset({Stage.AWAITING_MERGE_APPROVAL, Stage.IMPLEMENTING, Stage.FAILED}),
    Stage.AWAITING_MERGE_APPROVAL: frozenset({Stage.MERGED, Stage.REJECTED}),
    Stage.MERGED: frozenset(),
    Stage.FAILED: frozenset(),
    Stage.REJECTED: frozenset(),
}

# Retries re-enter IMPLEMENTING from these stages and count against the budget.
RETRY_SOURCES = frozenset({Stage.REVIEWING, Stage.TESTING})


class IllegalTransitionError(Exception):
    pass


@dataclass
class ProjectState:
    project_id: str
    stage: Stage = Stage.CREATED
    attempts: int = 0
    artifact_hashes: dict[str, str] = field(default_factory=dict)

    def transition(self, target: Stage) -> None:
        if target not in ALLOWED_TRANSITIONS[self.stage]:
            raise IllegalTransitionError(
                f"{self.stage.value} -> {target.value} is not allowed"
            )
        if target == Stage.IMPLEMENTING and self.stage in RETRY_SOURCES:
            self.attempts += 1
        self.stage = target

    @property
    def is_terminal(self) -> bool:
        return not ALLOWED_TRANSITIONS[self.stage]