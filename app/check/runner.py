from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

from app.backends.schemas import ChangeSet, CheckResult, check_relative_path


DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MAX_OUTPUT_CHARS = 20_000
ISOLATION = "process_only"

# Only these variables reach the check process. API keys and other secrets do not.
ENV_ALLOWLIST = ("PATH", "HOME", "TMPDIR", "PREFIX", "LD_LIBRARY_PATH", "LANG", "LC_ALL")


class RunnerError(Exception):
    """The check environment cannot run at all."""


class ChangeApplicationError(Exception):
    """A change cannot be applied to a fresh workspace."""


class TestRunner:
    __test__ = False  # stops pytest from collecting this class

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be positive")
        self.timeout = timeout
        self.max_output_chars = max_output_chars

    def run(
        self, changes: ChangeSet, base: dict[str, str] | None = None
    ) -> CheckResult:
        """Apply changes to a fresh workspace and run pytest there.

        base holds files that already exist in the project. Each one is
        written as a create, so it can't collide with a change.
        """
        if importlib.util.find_spec("pytest") is None:
            raise RunnerError("pytest is not installed for this interpreter")
        with tempfile.TemporaryDirectory(prefix="check-") as tmp:
            root = Path(tmp).resolve()
            for rel, content in (base or {}).items():
                self._apply(root, "create", rel, content)
            for op in changes.changes:
                self._apply(root, op.operation, op.path, op.content)
            return self._execute(root)

    
    def run_project(self, project_root: str | Path) -> CheckResult:
        """Run pytest directly against an existing project workspace.

        The caller owns the workspace lifecycle.
        This method does not copy, modify, or delete the project.
        """

        if importlib.util.find_spec("pytest") is None:
            raise RunnerError("pytest is not installed")

        root_path = Path(project_root)

        if root_path.is_symlink():
            raise RunnerError("project root cannot be a symlink")

        try:
            root = root_path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise RunnerError(
                f"cannot resolve project root: {exc}"
            ) from exc

        if not root.is_dir():
            raise RunnerError("project root must be a directory")

        return self._execute(root)


    def _apply(self, root: Path, operation: str, rel: str, content: str) -> None:
        try:
            check_relative_path(rel)
        except ValueError as e:
            raise ChangeApplicationError(str(e)) from e
        target = (root / rel).resolve()
        if root not in target.parents:
            raise ChangeApplicationError(f"path escapes workspace: {rel!r}")
        if operation not in ("create", "update"):
            raise ChangeApplicationError(f"unknown operation: {operation!r}")

        exists = target.exists()
        if operation == "create" and exists:
            raise ChangeApplicationError(f"create target already exists: {rel}")
        if operation == "update" and not exists:
            raise ChangeApplicationError(f"update target does not exist: {rel}")
        if target.is_dir():
            raise ChangeApplicationError(f"target is a directory: {rel}")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as e:
            raise ChangeApplicationError(f"cannot write {rel}: {e}") from e


    def _execute(self, root: Path) -> CheckResult:
        env = {
            k: os.environ[k]
            for k in ENV_ALLOWLIST
            if k in os.environ
        }
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
    
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-p",
            "no:cacheprovider",
        ]
    
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=root,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
    
            try:
                stdout, stderr = proc.communicate(
                    timeout=self.timeout
                )
    
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    
                stdout, stderr = proc.communicate()
    
                return self._result(
                    "timeout",
                    None,
                    stdout,
                    stderr,
                )
    
        except OSError as exc:
            raise RunnerError(
                f"could not start pytest: {exc}"
            ) from exc
    
        status = "passed" if proc.returncode == 0 else "failed"
    
        return self._result(
            status,
            proc.returncode,
            stdout,
            stderr,
        )
    
    def _result(self, status, exit_code, out, err) -> CheckResult:
        out_text, out_cut = _clip(_as_text(out), self.max_output_chars)
        err_text, err_cut = _clip(_as_text(err), self.max_output_chars)
        return CheckResult(
            status=status,
            exit_code=exit_code,
            stdout=out_text,
            stderr=err_text,
            stdout_truncated=out_cut,
            stderr_truncated=err_cut,
            isolation=ISOLATION,
        )


def _as_text(data) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _clip(text: str, limit: int) -> tuple[str, bool]:
    """Keep the tail: pytest's summary line is at the end of the output."""
    if len(text) <= limit:
        return text, False
    dropped = len(text) - limit
    return f"[... {dropped} characters truncated ...]\n" + text[-limit:], True