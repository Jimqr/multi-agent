import asyncio
import json

import pytest

from app.agents.requirements import RequirementsArtifact, RequirementsAnalyst
from app.backends.schemas import canonical_json
from app.control.audit import sha256_text
from app.control.orchestrator import Orchestrator
from app.control.planning import (
    ClarificationNeededError,
    PlanningFailedError,
    plan_requirements,
    plan_tasks,
)
from app.control.state import IllegalTransitionError, Stage
from app.control.store import Store
from app.providers.base import AuthError, RateLimitError
from app.providers.stub import StubProvider


PROJECT = "csv-inspector"
REQUEST = "Build a command-line tool that reads a CSV file and reports its column names and row count."

VALID = {
    "summary": "CLI that reports CSV column names and row count",
    "functional_requirements": [
        {"id": "FR-1", "statement": "Read a CSV file given on the command line",
         "source_excerpt": "reads a CSV file"},
        {"id": "FR-2", "statement": "Report the CSV column names",
         "source_excerpt": "reports its column names"},
        {"id": "FR-3", "statement": "Report the CSV data row count",
         "source_excerpt": "row count"},
    ],
    "non_functional_requirements": [],
    "constraints": [],
    "assumptions": [
        {"id": "A-1", "statement": "The CSV has a header row",
         "impact_if_wrong": "The first data row would be read as column names"},
    ],
    "ambiguities": [
        {"question": "What should happen for an empty file?",
         "why_it_matters": "Determines error handling"},
    ],
    "acceptance_criteria": [
        {"requirement_id": "FR-1", "criterion": "Running the tool with a CSV path exits without error"},
        {"requirement_id": "FR-2", "criterion": "Output lists every column name in the header"},
        {"requirement_id": "FR-3", "criterion": "Output includes the number of data rows"},
    ],
}


def fabricated():
    bad = json.loads(json.dumps(VALID))
    bad["functional_requirements"][1]["source_excerpt"] = "lists every column"
    return json.dumps(bad)


def make_analyst(provider):
    # ASSUMPTION: adjust this one line to BaseAgent's real constructor.
    return RequirementsAnalyst(provider=provider, model="stub-model")

def plan(orch, root, script, max_attempts=3):
    agent = make_analyst(StubProvider(script))
    return asyncio.run(
        plan_requirements(orch, agent, PROJECT, REQUEST, max_attempts=max_attempts)
    )

def outcomes(store):
    return [
        e["payload"]["outcome"]
        for e in store.read_events(PROJECT)
        if e["event_type"] == "agent_attempt"
    ]


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "t.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)
    yield orch, store, tmp_path / "approvals"
    store.close()


def test_valid_response_reaches_scope_gate(env):
    orch, store, root = env
    artifact = plan(orch, root, [json.dumps(VALID)])

    assert isinstance(artifact, RequirementsArtifact)
    assert store.load_state(PROJECT).stage is Stage.AWAITING_SCOPE_APPROVAL
    assert (root / PROJECT / "scope.json").exists()
    assert (root / PROJECT / "requirements.review.json").exists()
    assert outcomes(store) == ["validated"]


def test_gate_hash_is_over_validated_structure_not_raw_text(env):
    orch, store, root = env
    artifact = RequirementsArtifact.model_validate(VALID)
    # Indented, differently ordered text should produce the same hash.
    plan(orch, root, [json.dumps(VALID, indent=4)])
    assert store.load_state(PROJECT).artifact_hashes["requirements"] == sha256_text(
        canonical_json(artifact)
    )


def test_fabricated_excerpt_is_audited_and_retried(env):
    orch, store, root = env
    plan(orch, root, [fabricated(), json.dumps(VALID)])
    assert outcomes(store) == ["rejected", "validated"]
    assert store.load_state(PROJECT).stage is Stage.AWAITING_SCOPE_APPROVAL


def test_rejection_reason_is_recorded(env):
    orch, store, root = env
    plan(orch, root, [fabricated(), json.dumps(VALID)])
    rejected = [
        e for e in store.read_events(PROJECT)
        if e["event_type"] == "agent_attempt" and e["payload"]["outcome"] == "rejected"
    ][0]
    assert any("FR-2" in err for err in rejected["payload"]["validation_errors"])


def test_exhausted_attempts_fail_the_project(env):
    orch, store, root = env
    with pytest.raises(PlanningFailedError):
        plan(orch, root, [fabricated()] * 3)
    assert store.load_state(PROJECT).stage is Stage.FAILED
    assert outcomes(store) == ["rejected"] * 3


def test_transient_provider_error_is_retried(env):
    orch, store, root = env
    plan(orch, root, [
        RateLimitError(provider="stub", message="429", status_code=429),
        json.dumps(VALID),
    ])
    assert outcomes(store) == ["provider_error", "validated"]
    assert store.load_state(PROJECT).stage is Stage.AWAITING_SCOPE_APPROVAL


def test_permanent_error_stops_immediately(env):
    orch, store, root = env
    with pytest.raises(AuthError):
        plan(orch, root, [
            AuthError(provider="stub", message="bad key", status_code=401),
            json.dumps(VALID),
        ])
    assert store.load_state(PROJECT).stage is Stage.PLANNING
    assert outcomes(store) == ["provider_error"]


def test_planning_requires_planning_stage(tmp_path):
    store = Store(tmp_path / "t.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project("other")
    agent = make_analyst(StubProvider([json.dumps(VALID)]))
    with pytest.raises(IllegalTransitionError):
        asyncio.run(plan_requirements(orch, agent, "other", REQUEST))
    store.close()

def test_plan_tasks_rejects_constraint_only_requirements(env):
    orch, store, root = env
    reqs = RequirementsArtifact.model_validate({
        "summary": "Only constraints so far",
        "functional_requirements": [],
        "non_functional_requirements": [],
        "constraints": [
            {
                "statement": "Must be Python 3.12+",
                "source_excerpt": "Must be Python 3.12+",
            }
        ],
        "assumptions": [],
        "ambiguities": [],
        "acceptance_criteria": [],
    })
    orch.create_project("p1")
    orch.advance("p1", Stage.PLANNING)
    orch.submit("p1", Stage.AWAITING_SCOPE_APPROVAL, canonical_json(reqs))
    gate_path = root / "p1" / "scope.json"
    gate_data = json.loads(gate_path.read_text(encoding="utf-8"))
    gate_data.update(decision="approved", reviewer="human", comment="ok")
    gate_path.write_text(json.dumps(gate_data), encoding="utf-8")


    with pytest.raises(ClarificationNeededError):
        asyncio.run(plan_tasks(orch, None, "p1"))

    assert orch.load("p1").stage is Stage.AWAITING_SCOPE_APPROVAL
