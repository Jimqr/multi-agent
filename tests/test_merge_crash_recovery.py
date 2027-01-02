
import os
import subprocess
import sys
from pathlib import Path

from app.control.merge import recover_pending_merges
from app.control.orchestrator import Orchestrator
from app.control.store import Store


PROJECT = "crash-recovery-test"
TRANSACTION = "crash-after-prepare"


def test_process_crash_after_journal_preparation(tmp_path):
    db_path = tmp_path / "state.db"
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    # Establish an original file whose contents and permissions
    # must survive the interrupted transaction.
    original = project_root / "existing.txt"
    original.write_bytes(b"original content")
    original.chmod(0o640)

    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)

    # The child prepares the durable journal and terminates
    # immediately after prepare_merge() returns.
    child_code = """
import os
import sys

from app.control.store import Store

db_path, project_id, project_root = sys.argv[1:]

store = Store(db_path)

store.prepare_merge(
    "crash-after-prepare",
    project_id,
    str(__import__("pathlib").Path(project_root).resolve()),
    "a" * 64,
    {
        "existing.txt": (b"original content", 0o640),
    },
    [],
)

os._exit(73)
"""

    repo_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            child_code,
            str(db_path),
            PROJECT,
            str(project_root),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=15,
    )

    try:
        # Confirm that the child really terminated at our
        # intentional crash point.
        assert result.returncode == 73, (
            f"Unexpected child exit: {result.returncode}\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

        journals = store.get_merge_journals(
            str(project_root.resolve())
        )

        assert len(journals) == 1
        assert journals[0]["transaction_id"] == TRANSACTION
        assert journals[0]["status"] == "prepared"

        # No filesystem changes should have occurred yet.
        assert original.read_bytes() == b"original content"

        # Recover using the parent process and its own connection.
        recovered = recover_pending_merges(orch, project_root)

        assert recovered == [TRANSACTION]
        assert original.read_bytes() == b"original content"
        assert original.stat().st_mode & 0o777 == 0o640

        assert store.get_merge_journals(
            str(project_root.resolve())
        ) == []

    finally:
        store.close()

def test_process_crash_during_filesystem_write(tmp_path):
    import hashlib

    db_path = tmp_path / "state.db"
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    original = project_root / "existing.txt"
    original_content = b"\x00original binary content\xff"
    original.write_bytes(original_content)
    original.chmod(0o640)

    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)

    transaction_id = "crash-during-write"

    child_code = """
import hashlib
import os
import sys
from pathlib import Path

from app.backends.filesystem import FileSystemBackend
from app.backends.schemas import ChangeSet, FileOperation
from app.control.store import Store

db_path, project_id, project_root = sys.argv[1:]
root = Path(project_root).resolve()

store = Store(db_path)
backend = FileSystemBackend()

original = bytes([0]) + b"original binary content" + bytes([255])
baseline = {
    "existing.txt": "sha256:" + hashlib.sha256(original).hexdigest()
}

changes = ChangeSet(
    changes=[
        FileOperation(
            operation="update",
            path="existing.txt",
            content="new replacement content",
        )
    ]
)

def prepare(root, backups, created_dirs):
    store.prepare_merge(
        "crash-during-write",
        project_id,
        str(root),
        "b" * 64,
        backups,
        created_dirs,
    )

original_atomic_write = FileSystemBackend._atomic_write

def crash_after_write(target, content, backup, *, binary_content=None):
    original_atomic_write(
        target,
        content,
        backup,
        binary_content=binary_content,
    )
    os._exit(74)

FileSystemBackend._atomic_write = staticmethod(crash_after_write)

with backend.apply_transaction(
    root,
    changes,
    baseline,
    prepare=prepare,
):
    pass
"""

    repo_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            child_code,
            str(db_path),
            PROJECT,
            str(project_root),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=15,
    )

    try:
        assert result.returncode == 74, (
            f"Unexpected child exit: {result.returncode}\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

        # The replacement must have reached the filesystem.
        assert original.read_bytes() == b"new replacement content"

        journals = store.get_merge_journals(
            str(project_root.resolve())
        )

        assert len(journals) == 1
        assert journals[0]["transaction_id"] == transaction_id
        assert journals[0]["status"] == "prepared"

        # Recovery must restore the original binary data and mode.
        recovered = recover_pending_merges(orch, project_root)

        assert recovered == [transaction_id]
        assert original.read_bytes() == original_content
        assert original.stat().st_mode & 0o777 == 0o640

        assert store.get_merge_journals(
            str(project_root.resolve())
        ) == []

    finally:
        store.close()


def test_process_crash_after_second_file_write(tmp_path):
    import hashlib

    db_path = tmp_path / "state.db"
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    originals = {
        "first.txt": (b"original first", 0o640),
        "second.txt": (b"original second", 0o600),
        "third.txt": (b"original third", 0o644),
    }

    for name, (content, mode) in originals.items():
        path = project_root / name
        path.write_bytes(content)
        path.chmod(mode)

    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)

    transaction_id = "crash-after-second-write"

    child_code = """
import hashlib
import os
import sys
from pathlib import Path

from app.backends.filesystem import FileSystemBackend
from app.backends.schemas import ChangeSet, FileOperation
from app.control.store import Store

db_path, project_id, project_root = sys.argv[1:]
root = Path(project_root).resolve()

store = Store(db_path)
backend = FileSystemBackend()

originals = {
    "first.txt": b"original first",
    "second.txt": b"original second",
    "third.txt": b"original third",
}

baseline = {
    name: "sha256:" + hashlib.sha256(content).hexdigest()
    for name, content in originals.items()
}

changes = ChangeSet(
    changes=[
        FileOperation(
            operation="update",
            path="first.txt",
            content="replacement first",
        ),
        FileOperation(
            operation="update",
            path="second.txt",
            content="replacement second",
        ),
        FileOperation(
            operation="update",
            path="third.txt",
            content="replacement third",
        ),
    ]
)

def prepare(root, backups, created_dirs):
    store.prepare_merge(
        "crash-after-second-write",
        project_id,
        str(root),
        "c" * 64,
        backups,
        created_dirs,
    )

original_atomic_write = FileSystemBackend._atomic_write
write_count = 0

def crash_after_second_write(
    target,
    content,
    backup,
    *,
    binary_content=None,
):
    global write_count

    original_atomic_write(
        target,
        content,
        backup,
        binary_content=binary_content,
    )

    write_count += 1

    if write_count == 2:
        os._exit(75)

FileSystemBackend._atomic_write = staticmethod(
    crash_after_second_write
)

with backend.apply_transaction(
    root,
    changes,
    baseline,
    prepare=prepare,
):
    pass
"""

    repo_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            child_code,
            str(db_path),
            PROJECT,
            str(project_root),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=15,
    )

    try:
        assert result.returncode == 75, (
            f"Unexpected child exit: {result.returncode}\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

        # First two files were replaced; third was never touched.
        assert (project_root / "first.txt").read_bytes() == b"replacement first"
        assert (project_root / "second.txt").read_bytes() == b"replacement second"
        assert (project_root / "third.txt").read_bytes() == b"original third"

        journals = store.get_merge_journals(
            str(project_root.resolve())
        )

        assert len(journals) == 1
        assert journals[0]["transaction_id"] == transaction_id
        assert journals[0]["status"] == "prepared"

        recovered = recover_pending_merges(orch, project_root)

        assert recovered == [transaction_id]

        for name, (content, mode) in originals.items():
            path = project_root / name
            assert path.read_bytes() == content
            assert path.stat().st_mode & 0o777 == mode

        assert store.get_merge_journals(
            str(project_root.resolve())
        ) == []

    finally:
        store.close()

def test_recovery_can_resume_after_recovery_process_crash(tmp_path):
    import hashlib

    db_path = tmp_path / "state.db"
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    originals = {
        "first.txt": (b"original first", 0o640),
        "second.txt": (b"original second", 0o600),
    }

    for name, (content, mode) in originals.items():
        path = project_root / name
        path.write_bytes(content)
        path.chmod(mode)

    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)

    transaction_id = "recovery-crash-test"

    repo_root = Path(__file__).resolve().parents[1]

    # First child: apply both replacements, then crash.
    merge_child = """
import hashlib
import os
import sys
from pathlib import Path

from app.backends.filesystem import FileSystemBackend
from app.backends.schemas import ChangeSet, FileOperation
from app.control.store import Store

db_path, project_id, project_root = sys.argv[1:]
root = Path(project_root).resolve()

store = Store(db_path)
backend = FileSystemBackend()

originals = {
    "first.txt": b"original first",
    "second.txt": b"original second",
}

baseline = {
    name: "sha256:" + hashlib.sha256(content).hexdigest()
    for name, content in originals.items()
}

changes = ChangeSet(
    changes=[
        FileOperation(
            operation="update",
            path="first.txt",
            content="replacement first",
        ),
        FileOperation(
            operation="update",
            path="second.txt",
            content="replacement second",
        ),
    ]
)

def prepare(root, backups, created_dirs):
    store.prepare_merge(
        "recovery-crash-test",
        project_id,
        str(root),
        "d" * 64,
        backups,
        created_dirs,
    )

original_atomic_write = FileSystemBackend._atomic_write
write_count = 0

def crash_after_second_write(
    target,
    content,
    backup,
    *,
    binary_content=None,
):
    global write_count

    original_atomic_write(
        target,
        content,
        backup,
        binary_content=binary_content,
    )

    write_count += 1

    if write_count == 2:
        os._exit(75)

FileSystemBackend._atomic_write = staticmethod(
    crash_after_second_write
)

with backend.apply_transaction(
    root,
    changes,
    baseline,
    prepare=prepare,
):
    pass
"""

    first_crash = subprocess.run(
        [
            sys.executable,
            "-c",
            merge_child,
            str(db_path),
            PROJECT,
            str(project_root),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=15,
    )

    try:
        assert first_crash.returncode == 75, (
            f"Unexpected merge child exit: {first_crash.returncode}\n"
            f"stdout: {first_crash.stdout}\n"
            f"stderr: {first_crash.stderr}"
        )

        assert (project_root / "first.txt").read_bytes() == b"replacement first"
        assert (project_root / "second.txt").read_bytes() == b"replacement second"

        # Second child: begin recovery, restore the first file,
        # then terminate before restoring the second.
        recovery_child = """
import os
import sys
from pathlib import Path

from app.backends.filesystem import FileSystemBackend
from app.control.merge import recover_pending_merges
from app.control.orchestrator import Orchestrator
from app.control.store import Store

db_path, approvals, project_root = sys.argv[1:]

store = Store(db_path)
orch = Orchestrator(store, approvals)

original_atomic_write = FileSystemBackend._atomic_write

def crash_after_first_restore(
    target,
    content,
    backup,
    *,
    binary_content=None,
):
    original_atomic_write(
        target,
        content,
        backup,
        binary_content=binary_content,
    )
    os._exit(76)

FileSystemBackend._atomic_write = staticmethod(
    crash_after_first_restore
)

recover_pending_merges(orch, Path(project_root))
"""

        recovery_crash = subprocess.run(
            [
                sys.executable,
                "-c",
                recovery_child,
                str(db_path),
                str(approvals),
                str(project_root),
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=15,
        )

        assert recovery_crash.returncode == 76, (
            f"Unexpected recovery child exit: {recovery_crash.returncode}\n"
            f"stdout: {recovery_crash.stdout}\n"
            f"stderr: {recovery_crash.stderr}"
        )

        # Recovery restored the first file before crashing.
        assert (project_root / "first.txt").read_bytes() == b"original first"
        assert (project_root / "second.txt").read_bytes() == b"replacement second"

        journals = store.get_merge_journals(
            str(project_root.resolve())
        )

        assert len(journals) == 1
        assert journals[0]["transaction_id"] == transaction_id
        assert journals[0]["status"] == "prepared"

        # Third process: recovery must safely resume.
        recovered = recover_pending_merges(orch, project_root)

        assert recovered == [transaction_id]

        for name, (content, mode) in originals.items():
            path = project_root / name
            assert path.read_bytes() == content
            assert path.stat().st_mode & 0o777 == mode

        assert store.get_merge_journals(
            str(project_root.resolve())
        ) == []

    finally:
        store.close()
