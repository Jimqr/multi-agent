import pytest
from pydantic import ValidationError

from app.backends.schemas import ChangeSet, FileOperation, check_relative_path


@pytest.mark.parametrize(
    "bad",
    ["", ".", "/etc/passwd", "../x", "src/../x", "a\\b", ".git/config",
     "src/", "C:/x", "\x00x"],
)
def test_unsafe_paths_rejected(bad):
    with pytest.raises(ValueError):
        check_relative_path(bad)


def test_safe_path_is_normalized():
    assert check_relative_path("./src/main.py") == "src/main.py"


def test_unknown_operation_rejected():
    with pytest.raises(ValidationError):
        FileOperation(operation="delete", path="a.py", content="")


def test_duplicate_paths_rejected():
    with pytest.raises(ValidationError):
        ChangeSet(changes=[
            FileOperation(operation="create", path="a.py", content=""),
            FileOperation(operation="create", path="a.py", content="x"),
        ])


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        FileOperation(operation="create", path="a.py", content="", owner="agent")