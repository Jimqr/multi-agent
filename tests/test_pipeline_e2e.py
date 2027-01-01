
import asyncio
import json

from app.agents.implementer import Implementer
from app.agents.planner import TechnicalPlanner
from app.agents.requirements import RequirementsAnalyst
from app.agents.reviewer import CodeReviewer
from app.control.orchestrator import Orchestrator
from app.control.pipeline import DevelopmentPipeline
from app.control.state import Stage
from app.control.store import Store
from app.providers.stub import StubProvider

from test_planning import REQUEST, VALID


PROJECT = "pipeline-e2e"


PLAN = {
    "summary": "Create and test a CSV inspection function",
    "tasks": [
        {
            "id": "T-1",
            "title": "Create CSV inspector package",
            "description": "Create the package and initial module",
            "requirement_ids": ["FR-1"],
            "depends_on": [],
            "files_to_read": [],
            "files_to_create": [
                "pytest.ini",
                "src/csv_inspector/__init__.py",
                "src/csv_inspector/main.py",
            ],
            "files_to_update": [],
        },
        {
            "id": "T-2",
            "title": "Implement CSV inspection",
            "description": "Read CSV columns and count data rows",
            "requirement_ids": ["FR-2", "FR-3"],
            "depends_on": ["T-1"],
            "files_to_read": [
                "src/csv_inspector/main.py",
            ],
            "files_to_create": [
                "tests/test_main.py",
            ],
            "files_to_update": [
                "src/csv_inspector/main.py",
            ],
        },
    ],
    "ambiguities": [],
}


def approve_gate(root, gate):
    path = root / PROJECT / f"{gate}.json"
    data = json.loads(path.read_text(encoding="utf-8"))

    data.update(
        decision="approved",
        reviewer="human",
        comment="Approved by end-to-end test",
    )

    path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )


def implementation_responses():
    first_task = {
        "changes": [
            {
                "operation": "create",
                "path": "pytest.ini",
                "content": (
                    "[pytest]\n"
                    "testpaths = tests\n"
                    "pythonpath = src\n"
                ),
            },
            {
                "operation": "create",
                "path": "src/csv_inspector/__init__.py",
                "content": "",
            },
            {
                "operation": "create",
                "path": "src/csv_inspector/main.py",
                "content": (
                    "def inspect_csv(path):\n"
                    "    raise NotImplementedError\n"
                ),
            },
        ]
    }

    second_task = {
        "changes": [
            {
                "operation": "update",
                "path": "src/csv_inspector/main.py",
                "content": (
                    "import csv\n"
                    "\n"
                    "def inspect_csv(path):\n"
                    "    with open(path, newline='', "
                    "encoding='utf-8') as file:\n"
                    "        reader = csv.reader(file)\n"
                    "        columns = next(reader, [])\n"
                    "        row_count = sum(1 for _ in reader)\n"
                    "    return columns, row_count\n"
                ),
            },
            {
                "operation": "create",
                "path": "tests/test_main.py",
                "content": (
                    "from csv_inspector.main import inspect_csv\n"
                    "\n"
                    "def test_inspect_csv(tmp_path):\n"
                    "    csv_file = tmp_path / 'sample.csv'\n"
                    "    csv_file.write_text(\n"
                    "        'name,age\\nAda,36\\nGrace,40\\n',\n"
                    "        encoding='utf-8',\n"
                    "    )\n"
                    "\n"
                    "    assert inspect_csv(csv_file) == (\n"
                    "        ['name', 'age'],\n"
                    "        2,\n"
                    "    )\n"
                ),
            },
        ]
    }

    return [
        json.dumps(first_task),
        json.dumps(second_task),
    ]


def review_response():
    return {
        "edge_case_traces": [
            {
                "task_id": task["id"],
                "case": f"CSV implementation edge case for {task['id']}",
                "trace": "Implementation checked against its requirement",
                "matches_requirement": True,
            }
            for task in PLAN["tasks"]
        ],
        "verdict": "approve",
        "summary": "The implementation satisfies the planned requirements",
        "findings": [],
    }


def test_development_pipeline_completes_with_human_approvals(tmp_path):
    store = Store(tmp_path / "state.db")
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)

    pipeline = DevelopmentPipeline(
        orch,
        PROJECT,
        project_root,
        requirements_agent=RequirementsAnalyst(
            provider=StubProvider([json.dumps(VALID)]),
            model="stub-model",
        ),
        planner_agent=TechnicalPlanner(
            provider=StubProvider([json.dumps(PLAN)]),
            model="stub-model",
        ),
        implementer_agent=Implementer(
            provider=StubProvider(implementation_responses()),
            model="stub-model",
        ),
        reviewer_agent=CodeReviewer(
            provider=StubProvider([json.dumps(review_response())]),
            model="stub-model",
        ),
    )

    async def run_pipeline():
        # CREATED -> PLANNING
        result = await pipeline.step()
        assert result.stage is Stage.PLANNING

        # PLANNING -> AWAITING_SCOPE_APPROVAL
        result = await pipeline.step(request=REQUEST)
        assert result.stage is Stage.AWAITING_SCOPE_APPROVAL

        # Pending scope approval must pause.
        result = await pipeline.step()
        assert result.paused
        assert result.stage is Stage.AWAITING_SCOPE_APPROVAL

        # Human approves scope.
        approve_gate(approvals, "scope")

        # AWAITING_SCOPE_APPROVAL -> AWAITING_PLAN_APPROVAL
        result = await pipeline.step()
        assert result.stage is Stage.AWAITING_PLAN_APPROVAL

        # Pending plan approval must pause.
        result = await pipeline.step()
        assert result.paused
        assert result.stage is Stage.AWAITING_PLAN_APPROVAL

        # Human approves plan.
        approve_gate(approvals, "plan")

        # AWAITING_PLAN_APPROVAL -> IMPLEMENTING
        result = await pipeline.step()
        assert result.stage is Stage.IMPLEMENTING

        # IMPLEMENTING -> REVIEWING
        result = await pipeline.step()
        assert result.stage is Stage.REVIEWING

        # REVIEWING -> TESTING
        result = await pipeline.step()
        assert result.stage is Stage.TESTING

        # TESTING -> AWAITING_MERGE_APPROVAL
        result = await pipeline.step()
        assert result.stage is Stage.AWAITING_MERGE_APPROVAL

        # Testing must not modify the original project.
        assert list(project_root.iterdir()) == []

        # Pending merge approval must pause.
        result = await pipeline.step()
        assert result.paused
        assert result.stage is Stage.AWAITING_MERGE_APPROVAL

        # Human approves merge.
        approve_gate(approvals, "merge")

        # AWAITING_MERGE_APPROVAL -> MERGED
        result = await pipeline.step()

        assert result.stage is Stage.MERGED
        assert result.terminal

    try:
        asyncio.run(run_pipeline())

        # Verify that the actual implementation was merged.
        main_file = project_root / "src/csv_inspector/main.py"
        test_file = project_root / "tests/test_main.py"

        assert main_file.exists()
        assert test_file.exists()

        assert "csv.reader" in main_file.read_text(encoding="utf-8")
        assert "row_count" in main_file.read_text(encoding="utf-8")

        # The merged implementation and its test are present.
        assert "assert inspect_csv(csv_file)" in test_file.read_text(
            encoding="utf-8"
        )

        assert store.load_state(PROJECT).stage is Stage.MERGED

    finally:
        store.close()

