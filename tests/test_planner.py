import asyncio
import json

import pytest
from pydantic import ValidationError

from app.agents.planner import PlannerArtifact, TechnicalPlanner, verify_coverage
from app.agents.requirements import RequirementsArtifact
from app.backends.schemas import canonical_json
from app.control.audit import sha256_text
from app.control.gates import GateNotApproved
from app.control.orchestrator import Orchestrator
from app.control.planning import PlanningFailedError, plan_requirements, plan_tasks
from app.control.state import Stage
from app.control.store import Store
from app.providers.stub import StubProvider

from test_planning import REQUEST, VALID, make_analyst


PROJECT = "csv-inspector"

PLAN = {
    "summary": "Two tasks cover the three requirements",
    "tasks": [
        {
            "id": "T-1",
            "title": "Accept CSV path",
            "description": "Read the path argument and open the file",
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
            "title": "Report columns and row count",
            "description": "Read the header and count data rows",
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


def task(tid, reqs, deps=()):
    return {
        "id": tid,
        "title": "t",
        "description": "d",
        "requirement_ids": list(reqs),
        "depends_on": list(deps),
        "files_to_create": ["src/main.py"],
        "files_to_update": [],
    }
    
def test_duplicate_create_paths_are_rejected():
    bad = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_create": ["src/main.py", "src/main.py"],
            }
        ],
    }

    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def test_create_and_update_same_path_are_rejected():
    bad = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_create": ["src/main.py"],
                "files_to_update": ["src/main.py"],
            }
        ],
    }

    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def test_unsafe_file_path_is_rejected():
    bad = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_create": ["../outside.py"],
            }
        ],
    }

    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def test_task_requires_at_least_one_create_path():
    bad = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_create": [],
            }
        ],
    }

    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def variant(**changes):
    data = json.loads(json.dumps(PLAN))
    data["tasks"] = changes.get("tasks", data["tasks"])
    return json.dumps(data)


def make_planner(provider):
    # ASSUMPTION: same constructor shape as RequirementsAnalyst.
    return TechnicalPlanner(provider=provider, model="stub-model")


def approve(root, gate):
    path = root / PROJECT / f"{gate}.json"
    data = json.loads(path.read_text())
    data.update(decision="approved", reviewer="human", comment="ok")
    path.write_text(json.dumps(data))


def planner_outcomes(store):
    return [
        e["payload"]["outcome"]
        for e in store.read_events(PROJECT)
        if e["event_type"] == "agent_attempt" and e["payload"]["agent"] == "technical_planner"
    ]


def scope_approved(orch, root):
    asyncio.run(plan_requirements(
        orch, make_analyst(StubProvider([json.dumps(VALID)])), PROJECT, REQUEST,
    ))
    approve(root, "scope")


def run_plan(orch, script, max_attempts=3):
    return asyncio.run(plan_tasks(
        orch, make_planner(StubProvider(script)), PROJECT, max_attempts=max_attempts,
    ))


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "t.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)
    yield orch, store, tmp_path / "approvals"
    store.close()


def test_approved_scope_produces_plan_gate(env):
    orch, store, root = env
    scope_approved(orch, root)
    plan = run_plan(orch, [json.dumps(PLAN)])

    assert isinstance(plan, PlannerArtifact)
    state = store.load_state(PROJECT)
    assert state.stage is Stage.AWAITING_PLAN_APPROVAL
    assert state.artifact_hashes["plan"] == sha256_text(canonical_json(plan))
    assert (root / PROJECT / "plan.json").exists()
    assert (root / PROJECT / "plan.review.json").exists()
    assert planner_outcomes(store) == ["validated"]


def test_uncovered_requirement_is_rejected_and_retried(env):
    orch, store, root = env
    scope_approved(orch, root)
    missing_fr3 = json.loads(json.dumps(PLAN))
    missing_fr3["tasks"][1]["requirement_ids"] = ["FR-2"]
    run_plan(orch, [json.dumps(missing_fr3), json.dumps(PLAN)])
    assert planner_outcomes(store) == ["rejected", "validated"]


def test_unknown_requirement_reference_is_rejected(env):
    orch, store, root = env
    scope_approved(orch, root)
    bad = json.loads(json.dumps(PLAN))
    bad["tasks"][1]["requirement_ids"] = ["FR-2", "FR-3", "FR-9"]
    with pytest.raises(PlanningFailedError):
        run_plan(orch, [json.dumps(bad)] * 3)
    rejected = [e for e in store.read_events(PROJECT)
                if e["event_type"] == "agent_attempt"
                and e["payload"]["agent"] == "technical_planner"][0]
    assert any("FR-9" in err for err in rejected["payload"]["validation_errors"])


def test_exhausted_planner_fails_the_project(env):
    orch, store, root = env
    scope_approved(orch, root)
    bad = json.loads(json.dumps(PLAN))
    bad["tasks"][1]["requirement_ids"] = ["FR-2"]
    with pytest.raises(PlanningFailedError):
        run_plan(orch, [json.dumps(bad)] * 3)
    assert store.load_state(PROJECT).stage is Stage.FAILED


def test_planner_refuses_before_scope_approval(env):
    orch, store, root = env
    asyncio.run(plan_requirements(
        orch, make_analyst(StubProvider([json.dumps(VALID)])), PROJECT, REQUEST,
    ))
    with pytest.raises(GateNotApproved):
        run_plan(orch, [json.dumps(PLAN)])
    assert store.load_state(PROJECT).stage is Stage.AWAITING_SCOPE_APPROVAL
    assert planner_outcomes(store) == []


def test_plan_gate_hash_is_over_validated_structure(env):
    orch, store, root = env
    scope_approved(orch, root)
    expected = PlannerArtifact.model_validate(PLAN)
    run_plan(orch, [json.dumps(PLAN, indent=4)])
    assert store.load_state(PROJECT).artifact_hashes["plan"] == sha256_text(
        canonical_json(expected)
    )


def test_coverage_checker_reports_uncovered_and_unknown():
    requirements = RequirementsArtifact.model_validate(VALID)
    assert verify_coverage(PlannerArtifact.model_validate(PLAN), requirements) == []

    no_fr3 = json.loads(json.dumps(PLAN))
    no_fr3["tasks"][1]["requirement_ids"] = ["FR-2"]
    errors = verify_coverage(PlannerArtifact.model_validate(no_fr3), requirements)
    assert any("FR-3" in e for e in errors)


def test_forward_dependency_is_rejected():
    bad = {"summary": "x", "tasks": [task("T-1", ["FR-1"], ["T-2"]), task("T-2", ["FR-2"])]}
    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def test_self_dependency_is_rejected():
    bad = {"summary": "x", "tasks": [task("T-1", ["FR-1"], ["T-1"])]}
    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def test_ambiguities_are_allowed():
    data = json.loads(json.dumps(PLAN))
    data["ambiguities"] = [{"question": "Which header row?", "why_it_matters": "Column names"}]
    PlannerArtifact.model_validate(data)


def test_duplicate_read_paths_are_rejected():
    bad = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_read": ["config.py", "config.py"],
            }
        ],
    }

    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def test_read_and_update_same_path_are_allowed():
    data = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_read": ["src/main.py"],
                "files_to_create": [],
                "files_to_update": ["src/main.py"],
            }
        ],
    }

    plan = PlannerArtifact.model_validate(data)

    assert plan.tasks[0].files_to_read == ["src/main.py"]
    assert plan.tasks[0].files_to_update == ["src/main.py"]


def test_read_and_create_same_path_are_rejected():
    bad = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_read": ["src/main.py"],
                "files_to_create": ["src/main.py"],
                "files_to_update": [],
            }
        ],
    }

    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)


def test_unsafe_read_path_is_rejected():
    bad = {
        "summary": "x",
        "tasks": [
            {
                **task("T-1", ["FR-1"]),
                "files_to_read": ["../outside.py"],
            }
        ],
    }

    with pytest.raises(ValidationError):
        PlannerArtifact.model_validate(bad)
