from __future__ import annotations

import re
import json
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_PATH_CHARS = 200
MAX_FILE_CHARS = 200_000
MAX_CHANGES = 100


def check_relative_path(path: str) -> str:
    """Return a normalized relative path, or raise ValueError."""
    if not path or len(path) > MAX_PATH_CHARS:
        raise ValueError(f"path must be 1 to {MAX_PATH_CHARS} characters")
    if "\x00" in path or "\\" in path or path.endswith("/"):
        raise ValueError(f"unsafe path: {path!r}")
    posix = PurePosixPath(path)
    windows = PureWindowsPath(path)
    if posix.is_absolute() or windows.is_absolute() or windows.drive:
        raise ValueError(f"path must be relative: {path!r}")
    if not posix.parts or any(part in ("..", ".git") for part in posix.parts):
        raise ValueError(f"unsafe path: {path!r}")
    return str(posix)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FileOperation(_Strict):
    operation: Literal["create", "update"]
    path: str
    content: str = Field(max_length=MAX_FILE_CHARS)

    @field_validator("path")
    @classmethod
    def _valid_path(cls, value: str) -> str:
        return check_relative_path(value)


class ChangeSet(_Strict):
    changes: list[FileOperation] = Field(min_length=1, max_length=MAX_CHANGES)

    @model_validator(mode="after")
    def _no_duplicate_paths(self) -> "ChangeSet":
        paths = [c.path for c in self.changes]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate paths in change set")
        return self


Severity = Literal["blocker", "major", "minor"]


class Finding(_Strict):
    severity: Severity
    path: str | None = None
    message: str = Field(min_length=1, max_length=500)


class ReviewResult(_Strict):
    verdict: Literal["approve", "request_changes"]
    summary: str = Field(min_length=1, max_length=500)
    findings: list[Finding] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def _verdict_matches_findings(self) -> "ReviewResult":
        blocking = [f for f in self.findings if f.severity in ("blocker", "major")]
        if self.verdict == "approve" and blocking:
            raise ValueError("approve cannot carry blocker or major findings")
        if self.verdict == "request_changes" and not blocking:
            raise ValueError("request_changes needs at least one blocker or major finding")
        return self

class CheckResult(_Strict):
    status: Literal["passed", "failed", "timeout"]
    exit_code: int | None
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    isolation: Literal["process_only"]


class MergeCandidate(_Strict):
    """Everything the merge approval covers. Hashed as one unit."""

    changes: ChangeSet
    review: ReviewResult
    test: CheckResult
    baseline_snapshot: dict[str, str]

    @model_validator(mode="after")
    def _validate_baseline_snapshot(self) -> "MergeCandidate":
        expected_paths = {
            change.path for change in self.changes.changes
        }

        if set(self.baseline_snapshot) != expected_paths:
            raise ValueError(
                "baseline snapshot paths must exactly match changed paths"
            )

        for change in self.changes.changes:
            baseline = self.baseline_snapshot[change.path]

            if change.operation == "create":
                if baseline != "missing":
                    raise ValueError(
                        f"create operation requires missing baseline: {change.path}"
                    )

            elif change.operation == "update":
                if not re.fullmatch(r"sha256:[0-9a-f]{64}", baseline):
                    raise ValueError(
                        f"update operation requires a valid SHA-256 baseline: {change.path}"
                    )

        return self


def canonical_json(model: BaseModel) -> str:
    """Deterministic serialization. The artifact hash is computed over this."""
    return json.dumps(
        model.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )