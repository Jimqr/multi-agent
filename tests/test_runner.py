import importlib.util

import pytest

from app.backends.fake import FakeBackend
from app.backends.schemas import ChangeSet, FileOperation
from app.check.runner import ChangeApplicationError, RunnerError, TestRunner


def _cs(*ops):
    return ChangeSet(changes=[
        FileOperation(operation=o, path=p, content=c) for o, p, c in ops
    ])


def test_correct_csv_inspector_passes():
    result = TestRunner().run(FakeBackend().implement(1))
    assert result.status == "passed"
    assert result.exit_code == 0
    assert result.isolation == "process_only"


def test_buggy_csv_inspector_fails_on_blank_lines():
    result = TestRunner().run(FakeBackend().implement(0))
    assert result.status == "failed"
    assert result.exit_code != 0
    assert "test_blank_lines_are_not_rows" in result.stdout


def test_timeout_is_reported():
    slow = _cs(("create", "tests/test_slow.py",
                "import time\n\ndef test_slow():\n    time.sleep(30)\n"))
    result = TestRunner(timeout=1.0).run(slow)
    assert result.status == "timeout"
    assert result.exit_code is None


def test_output_is_truncated_and_marked():
    noisy = _cs(("create", "tests/test_noisy.py",
                 "def test_noisy():\n    print('x' * 5000)\n    assert False\n"))
    result = TestRunner(max_output_chars=200).run(noisy)
    assert result.status == "failed"
    assert result.stdout_truncated
    assert len(result.stdout) < 400


def test_secrets_are_not_passed_to_check_process(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    probe = _cs(("create", "tests/test_env.py",
                 "import os\n\ndef test_no_secret():\n"
                 "    assert 'GEMINI_API_KEY' not in os.environ\n"))
    assert TestRunner().run(probe).status == "passed"


def test_missing_pytest_is_a_runner_error(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RunnerError):
        TestRunner().run(FakeBackend().implement(1))


def test_create_over_existing_base_file_is_refused():
    with pytest.raises(ChangeApplicationError):
        TestRunner().run(_cs(("create", "a.txt", "x")), base={"a.txt": "y"})


def test_update_of_missing_file_is_refused():
    with pytest.raises(ChangeApplicationError):
        TestRunner().run(_cs(("update", "b.txt", "x")))


def test_update_of_existing_base_file_is_applied():
    probe = _cs(
        ("update", "data.txt", "ok"),
        ("create", "tests/test_u.py",
         "def test_u():\n    assert open('data.txt').read() == 'ok'\n"),
    )
    assert TestRunner().run(probe, base={"data.txt": "old"}).status == "passed"


def test_base_path_escape_is_refused():
    with pytest.raises(ChangeApplicationError):
        TestRunner().run(_cs(("create", "tests/ok.py", "")), base={"../x": "y"})


def test_invalid_timeout_is_refused():
    with pytest.raises(ValueError):
        TestRunner(timeout=0)