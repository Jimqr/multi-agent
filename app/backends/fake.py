from __future__ import annotations

from app.backends.schemas import (
    ChangeSet,
    FileOperation,
    PlanDoc,
    RequirementsDoc,
    ReviewResult,
)


PYTEST_INI = "[pytest]\npythonpath = src\ntestpaths = tests\n"

INIT_SOURCE = (
    "from .main import CsvInspectError, inspect_csv, main\n"
    "\n"
    '__all__ = ["CsvInspectError", "inspect_csv", "main"]\n'
)

MAIN_SOURCE = '''import csv
import json
import sys
from pathlib import Path


class CsvInspectError(Exception):
    pass


def inspect_csv(path):
    p = Path(path)
    if not p.is_file():
        raise CsvInspectError("file not found: " + str(p))
    with p.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        try:
            columns = next(reader)
        except StopIteration:
            raise CsvInspectError("CSV file is empty") from None
        row_count = sum(1 for row in reader if row)
    if not columns or all(c == "" for c in columns):
        raise CsvInspectError("CSV header is empty")
    return {"columns": columns, "row_count": row_count}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("usage: csv-inspector <file.csv>", file=sys.stderr)
        return 2
    try:
        result = inspect_csv(args[0])
    except (CsvInspectError, UnicodeDecodeError) as e:
        print("error: " + str(e), file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0
'''

# The first attempt counts blank lines as rows. Only this expression differs.
MAIN_SOURCE_BUGGY = MAIN_SOURCE.replace(
    "sum(1 for row in reader if row)", "sum(1 for _ in reader)"
)

TEST_MAIN_SOURCE = '''import pytest

from csv_inspector.main import CsvInspectError, inspect_csv, main


def write(tmp_path, text):
    p = tmp_path / "data.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_reports_columns_and_row_count(tmp_path):
    p = write(tmp_path, "name,age,city\\nAda,36,London\\nLinus,55,Helsinki\\nGrace,85,NYC\\n")
    assert inspect_csv(p) == {"columns": ["name", "age", "city"], "row_count": 3}


def test_header_only_has_zero_rows(tmp_path):
    p = write(tmp_path, "a,b\\n")
    assert inspect_csv(p) == {"columns": ["a", "b"], "row_count": 0}


def test_blank_lines_are_not_rows(tmp_path):
    p = write(tmp_path, "a\\n1\\n\\n2\\n")
    assert inspect_csv(p)["row_count"] == 2


def test_missing_file_raises(tmp_path):
    with pytest.raises(CsvInspectError):
        inspect_csv(tmp_path / "nope.csv")


def test_empty_file_raises(tmp_path):
    with pytest.raises(CsvInspectError):
        inspect_csv(write(tmp_path, ""))


def test_main_prints_json(tmp_path, capsys):
    p = write(tmp_path, "a,b\\n1,2\\n")
    assert main([str(p)]) == 0
    assert '"row_count": 1' in capsys.readouterr().out


def test_main_usage_error(capsys):
    assert main([]) == 2
'''


class FakeBackend:
    """Deterministic stand-in for the real agents.

    Returns the same contract objects a real agent must return. It makes no
    network calls and reads no keys.
    """

    def requirements(self) -> RequirementsDoc:
        return RequirementsDoc(
            requirements=[
                "Accept a CSV file path on the command line",
                "Report column names",
                "Report the number of data rows",
                "Fail clearly on missing or empty input",
            ],
            acceptance_criteria=[
                "A three-row CSV reports row_count 3",
                "A missing file exits with status 1",
            ],
        )

    def plan(self) -> PlanDoc:
        return PlanDoc(
            tasks=[
                "Implement inspect_csv and main",
                "Write tests for counts, blank lines, and errors",
            ]
        )

    def implement(self, attempt: int = 0) -> ChangeSet:
        main = MAIN_SOURCE_BUGGY if attempt == 0 else MAIN_SOURCE
        return ChangeSet(
            changes=[
                FileOperation(operation="create", path="pytest.ini", content=PYTEST_INI),
                FileOperation(
                    operation="create",
                    path="src/csv_inspector/__init__.py",
                    content=INIT_SOURCE,
                ),
                FileOperation(
                    operation="create",
                    path="src/csv_inspector/main.py",
                    content=main,
                ),
                FileOperation(
                    operation="create",
                    path="tests/test_main.py",
                    content=TEST_MAIN_SOURCE,
                ),
            ]
        )

    def review(self, changes: ChangeSet) -> ReviewResult:
        required = {
            "pytest.ini",
            "src/csv_inspector/__init__.py",
            "src/csv_inspector/main.py",
            "tests/test_main.py",
        }
        present = {c.path for c in changes.changes}
        missing = sorted(required - present)
        if missing:
            return ReviewResult(
                verdict="request_changes",
                notes=["missing files: " + ", ".join(missing)],
            )
        return ReviewResult(verdict="approve", notes=["all required files present"])