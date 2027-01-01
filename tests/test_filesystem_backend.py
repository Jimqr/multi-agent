
from pathlib import Path

import pytest

from app.backends.filesystem import (
    FileSystemBackend,
    StagingError,
)
from app.backends.schemas import ChangeSet, FileOperation


def make_changes(*operations):
    return ChangeSet(
        changes=[
            FileOperation(
                operation=operation,
                path=path,
                content=content,
            )
            for operation, path, content in operations
        ]
    )


def test_copies_current_project_files(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    source = project / "main.py"
    source.write_text("original", encoding="utf-8")

    with FileSystemBackend().stage(
        project,
        make_changes(
            ("update", "main.py", "updated"),
        ),
    ) as staged:
        assert (staged / "main.py").read_text() == "updated"

    assert source.read_text() == "original"


def test_includes_uncommitted_and_untracked_files(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    (project / "existing.py").write_text("uncommitted")
    (project / "new_file.py").write_text("untracked")

    with FileSystemBackend().stage(
        project,
        make_changes(
            ("update", "existing.py", "changed"),
        ),
    ) as staged:
        assert (staged / "existing.py").read_text() == "changed"
        assert (staged / "new_file.py").read_text() == "untracked"


def test_create_new_file(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    changes = make_changes(
        ("create", "src/module.py", "print('hello')"),
    )

    with FileSystemBackend().stage(project, changes) as staged:
        assert (staged / "src/module.py").read_text() == "print('hello')"


def test_original_project_is_unchanged(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    original = project / "main.py"
    original.write_text("original")

    changes = make_changes(
        ("update", "main.py", "modified"),
        ("create", "new.py", "new"),
    )

    with FileSystemBackend().stage(project, changes):
        pass

    assert original.read_text() == "original"
    assert not (project / "new.py").exists()


def test_git_and_environment_files_are_excluded(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    (project / ".git").mkdir()
    (project / ".git" / "config").write_text("git metadata")

    (project / ".venv").mkdir()
    (project / ".venv" / "data").write_text("venv")

    (project / "__pycache__").mkdir()
    (project / "__pycache__" / "data.pyc").write_text("cache")

    (project / ".env").write_text("SECRET=value")
    (project / ".env.local").write_text("SECRET=value")

    (project / "main.py").write_text("print('hello')")

    with FileSystemBackend().stage(
        project,
        make_changes(("update", "main.py", "updated")),
    ) as staged:
        assert (staged / "main.py").exists()
        assert not (staged / ".git").exists()
        assert not (staged / ".venv").exists()
        assert not (staged / "__pycache__").exists()
        assert not (staged / ".env").exists()
        assert not (staged / ".env.local").exists()


def test_create_existing_file_is_rejected(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    (project / "main.py").write_text("original")

    with pytest.raises(StagingError):
        with FileSystemBackend().stage(
            project,
            make_changes(("create", "main.py", "new")),
        ):
            pass


def test_update_missing_file_is_rejected(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    with pytest.raises(StagingError):
        with FileSystemBackend().stage(
            project,
            make_changes(("update", "missing.py", "content")),
        ):
            pass


def test_directory_target_is_rejected(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").mkdir()

    with pytest.raises(StagingError):
        with FileSystemBackend().stage(
            project,
            make_changes(("create", "src", "content")),
        ):
            pass


def test_symlink_in_project_is_rejected(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    outside = tmp_path / "outside.txt"
    outside.write_text("outside")

    try:
        (project / "link.txt").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(StagingError, match="symlink"):
        with FileSystemBackend().stage(
            project,
            make_changes(("create", "new.txt", "content")),
        ):
            pass


def test_invalid_project_root_is_rejected(tmp_path):
    with pytest.raises(StagingError):
        with FileSystemBackend().stage(
            tmp_path / "missing",
            make_changes(("create", "new.py", "content")),
        ):
            pass


def test_staging_directory_is_cleaned_up(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    with FileSystemBackend().stage(
        project,
        make_changes(("create", "new.py", "content")),
    ) as staged:
        staged_path = staged
        assert staged_path.exists()

    assert not staged_path.exists()


import hashlib


def test_stage_with_snapshot_records_existing_file_hash(tmp_path):
    from app.backends.filesystem import FileSystemBackend

    project = tmp_path / "project"
    project.mkdir()

    original = "print('original')\n"
    (project / "main.py").write_text(original, encoding="utf-8")

    changes = make_changes(
        ("update", "main.py", "print('updated')\n")
    )

    backend = FileSystemBackend()

    with backend.stage_with_snapshot(project, changes) as (
        staged_root,
        snapshot,
    ):
        expected = hashlib.sha256(original.encode("utf-8")).hexdigest()

        assert snapshot == {"main.py": f"sha256:{expected}"}
        assert (staged_root / "main.py").read_text(
            encoding="utf-8"
        ) == "print('updated')\n"

    # Original project remains unchanged.
    assert (project / "main.py").read_text(
        encoding="utf-8"
    ) == original


def test_stage_with_snapshot_records_missing_file(tmp_path):
    from app.backends.filesystem import FileSystemBackend, MISSING_FILE

    project = tmp_path / "project"
    project.mkdir()

    changes = make_changes(
        ("create", "src/new.py", "print('new')\n")
    )

    backend = FileSystemBackend()

    with backend.stage_with_snapshot(project, changes) as (
        staged_root,
        snapshot,
    ):
        assert snapshot == {"src/new.py": MISSING_FILE}
        assert (staged_root / "src/new.py").read_text(
            encoding="utf-8"
        ) == "print('new')\n"


def test_stage_with_snapshot_rejects_update_of_missing_file(tmp_path):
    from app.backends.filesystem import FileSystemBackend, StagingError

    project = tmp_path / "project"
    project.mkdir()

    changes = make_changes(
        ("update", "missing.py", "print('updated')\n")
    )

    backend = FileSystemBackend()

    with pytest.raises(StagingError, match="cannot update missing file"):
        with backend.stage_with_snapshot(project, changes):
            pass


def test_stage_with_snapshot_rejects_create_of_existing_file(tmp_path):
    from app.backends.filesystem import FileSystemBackend, StagingError

    project = tmp_path / "project"
    project.mkdir()
    (project / "main.py").write_text("original\n", encoding="utf-8")

    changes = make_changes(
        ("create", "main.py", "new\n")
    )

    backend = FileSystemBackend()

    with pytest.raises(StagingError, match="cannot create existing file"):
        with backend.stage_with_snapshot(project, changes):
            pass

def test_apply_transaction_updates_and_creates_files(tmp_path):
    import hashlib

    project = tmp_path / "project"
    project.mkdir()

    original = "old content"
    (project / "main.py").write_text(original, encoding="utf-8")

    changes = make_changes(
        ("update", "main.py", "new content"),
        ("create", "src/new.py", "created content"),
    )

    snapshot = {
        "main.py": (
            "sha256:"
            + hashlib.sha256(original.encode()).hexdigest()
        ),
        "src/new.py": "missing",
    }

    with FileSystemBackend().apply_transaction(
        project, changes, snapshot
    ):
        assert (project / "main.py").read_text() == "new content"
        assert (project / "src/new.py").read_text() == "created content"

    assert (project / "main.py").read_text() == "new content"


def test_apply_transaction_rejects_stale_file_without_writing(tmp_path):
    import hashlib

    project = tmp_path / "project"
    project.mkdir()

    (project / "first.py").write_text("first")
    (project / "second.py").write_text("changed outside")

    changes = make_changes(
        ("update", "first.py", "updated first"),
        ("update", "second.py", "updated second"),
    )

    snapshot = {
        "first.py": (
            "sha256:"
            + hashlib.sha256(b"first").hexdigest()
        ),
        "second.py": (
            "sha256:"
            + hashlib.sha256(b"original second").hexdigest()
        ),
    }

    with pytest.raises(StagingError, match="baseline mismatch"):
        with FileSystemBackend().apply_transaction(
            project, changes, snapshot
        ):
            pass

    assert (project / "first.py").read_text() == "first"
    assert (project / "second.py").read_text() == "changed outside"


def test_apply_transaction_rolls_back_on_body_exception(tmp_path):
    import hashlib

    project = tmp_path / "project"
    project.mkdir()

    (project / "main.py").write_text("original")

    changes = make_changes(
        ("update", "main.py", "updated"),
        ("create", "new.py", "new file"),
    )

    snapshot = {
        "main.py": (
            "sha256:"
            + hashlib.sha256(b"original").hexdigest()
        ),
        "new.py": "missing",
    }

    with pytest.raises(RuntimeError):
        with FileSystemBackend().apply_transaction(
            project, changes, snapshot
        ):
            raise RuntimeError("simulated failure")

    assert (project / "main.py").read_text() == "original"
    assert not (project / "new.py").exists()

def test_apply_transaction_rolls_back_binary_file(tmp_path):
    import hashlib

    project = tmp_path / "project"
    project.mkdir()

    original = b"\x89PNG\r\n\x1a\n\x00\xff\xfe"
    (project / "image.bin").write_bytes(original)

    changes = make_changes(
        ("update", "image.bin", "replacement content"),
    )

    snapshot = {
        "image.bin": (
            "sha256:" + hashlib.sha256(original).hexdigest()
        ),
    }

    with pytest.raises(RuntimeError):
        with FileSystemBackend().apply_transaction(
            project, changes, snapshot
        ):
            raise RuntimeError("simulated failure")

    assert (project / "image.bin").read_bytes() == original

def test_restore_journal_restores_binary_content_and_permissions(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    target = project / "image.bin"
    target.write_bytes(b"replacement")
    target.chmod(0o600)

    original = b"\x89PNG\r\n\x1a\n\x00\xff\xfe"

    FileSystemBackend.restore_journal(
        project,
        {
            "image.bin": (original, 0o640),
        },
        [],
    )

    assert target.read_bytes() == original
    assert target.stat().st_mode & 0o777 == 0o640


def test_restore_journal_deletes_created_files(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    (project / "new.py").write_text("created by merge")

    FileSystemBackend.restore_journal(
        project,
        {"new.py": None},
        [],
    )

    assert not (project / "new.py").exists()


def test_restore_journal_removes_created_nested_directories(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    nested = project / "src" / "generated"
    nested.mkdir(parents=True)
    (nested / "new.py").write_text("created")

    FileSystemBackend.restore_journal(
        project,
        {"src/generated/new.py": None},
        ["src", "src/generated"],
    )

    assert not nested.exists()
    assert not (project / "src").exists()


def test_restore_journal_is_idempotent(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    original = b"original binary data"
    target = project / "data.bin"
    target.write_bytes(b"replacement")

    (project / "new.txt").write_text("created")

    backups = {
        "data.bin": (original, 0o640),
        "new.txt": None,
    }

    for _ in range(2):
        FileSystemBackend.restore_journal(
            project,
            backups,
            [],
        )

    assert target.read_bytes() == original
    assert not (project / "new.txt").exists()


def test_restore_journal_rejects_symlink_target(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    outside = tmp_path / "outside.txt"
    outside.write_text("do not modify")

    (project / "target.txt").symlink_to(outside)

    with pytest.raises(StagingError, match="symlink"):
        FileSystemBackend.restore_journal(
            project,
            {"target.txt": (b"original", 0o644)},
            [],
        )

    assert outside.read_text() == "do not modify"


def test_restore_journal_rejects_symlink_parent(tmp_path):
    project = tmp_path / "project"
    project.mkdir()

    outside = tmp_path / "outside"
    outside.mkdir()

    (project / "linked").symlink_to(outside, target_is_directory=True)

    with pytest.raises(StagingError, match="symlink"):
        FileSystemBackend.restore_journal(
            project,
            {"linked/file.txt": (b"original", 0o644)},
            [],
        )

    assert not (outside / "file.txt").exists()