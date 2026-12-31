import asyncio
import json

import pytest
from pydantic import ValidationError

from app.agents.planner import PlannerArtifact
from app.agents.reviewer import CodeReviewer, ReviewRequest, verify_findings
from app.backends.fake import FakeBackend
from app.backends.schemas import ReviewResult, canonical_json
from app.control.audit import sha256_text
from app.control.orchestrator import Orchestrator
from app.control.planning import plan_tasks
from app.control.review import ReviewFailedError, review_changes
from app.control.state import IllegalTransitionError, Stage
from app.control.store import Store
from app.providers.stub import StubProvider

from test_planner import PLAN, approve, make_planner, scope_approved


PROJECT = "csv-inspector"
CHANGES = FakeBackend().implement(1)

TRACE = [
    {
        "task_id": task["id"],
        "case": f"edge case for {task['id']}",
        "trace": "traced",
        "matches_requirement": True,
    }
    for task in PLAN["tasks"]
]


APPROVE = {
    "verdict": "approve",
    "summary": "Changes match the plan",
    "findings": [{"severity": "minor", "path": "src/csv_inspector/main.py",
                  "message": "Consider a module docstring"}],
}
REQUEST_CHANGES = {
    "verdict": "request_changes",
    "summary": "Blank lines are counted as rows",
    "findings": [{"severity": "blocker", "path": "src/csv_inspector/main.py",
                  "message": "row_count counts blank lines"}],
}
BAD_PATH = {
    "verdict": "request_changes",
    "summary": "Problem in another file",
    "findings": [{"severity": "major", "path": "src/other.py", "message": "wrong file"}],
}


def as_draft(payload: dict) -> str:
    return json.dumps({"edge_case_traces": TRACE, **payload})


def make_reviewer(provider):
    # ASSUMPTION: same constructor shape as the other agents.
    return CodeReviewer(provider=provider, model="stub-model")


def review(orch, script, max_attempts=3):
    return asyncio.run(review_changes(
        orch, make_reviewer(StubProvider(script)), PROJECT, CHANGES,
        max_attempts=max_attempts,
    ))


def reviewer_outcomes(store):
    return [
        e["payload"]["outcome"]
        for e in store.read_events(PROJECT)
        if e["event_type"] == "agent_attempt" and e["payload"]["agent"] == "code_reviewer"
    ]


def to_reviewing(tmp_path):
    store = Store(tmp_path / "t.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)
    scope_approved(orch, tmp_path / "approvals")
    asyncio.run(plan_tasks(orch, make_planner(StubProvider([json.dumps(PLAN)])), PROJECT))
    approve(tmp_path / "approvals", "plan")
    orch.advance(PROJECT, Stage.IMPLEMENTING)
    orch.advance(PROJECT, Stage.REVIEWING)
    return store, orch


@pytest.fixture
def flow(tmp_path):
    store, orch = to_reviewing(tmp_path)
    yield store, orch
    store.close()


def test_approve_moves_to_testing_with_evidence(flow):
    store, orch = flow
    result = review(orch, [as_draft(APPROVE)])
    assert result.verdict == "approve"
    assert store.load_state(PROJECT).stage is Stage.TESTING

    last = [e for e in store.read_events(PROJECT) if e["event_type"] == "stage_changed"][-1]
    evidence = last["payload"]["evidence"]
    assert evidence["review_verdict"] == "approve"
    assert evidence["changes_sha256"] == sha256_text(canonical_json(CHANGES))
    assert store.get_artifact(evidence["changes_sha256"]) == canonical_json(CHANGES)


def test_request_changes_returns_to_implementation(flow):
    store, orch = flow
    review(orch, [as_draft(REQUEST_CHANGES)])
    state = store.load_state(PROJECT)
    assert state.stage is Stage.IMPLEMENTING
    assert state.attempts == 1


def test_review_rounds_are_capped(flow):
    store, orch = flow
    review(orch, [as_draft(REQUEST_CHANGES)])
    orch.advance(PROJECT, Stage.REVIEWING)
    review(orch, [as_draft(REQUEST_CHANGES)])
    orch.advance(PROJECT, Stage.REVIEWING)
    review(orch, [as_draft(REQUEST_CHANGES)])
    assert store.load_state(PROJECT).stage is Stage.FAILED


def test_finding_with_unknown_path_is_rejected_and_retried(flow):
    store, orch = flow
    review(orch, [as_draft(BAD_PATH), as_draft(APPROVE)])
    assert reviewer_outcomes(store) == ["rejected", "validated"]
    assert store.load_state(PROJECT).stage is Stage.TESTING


def test_exhausted_reviewer_fails_the_project(flow):
    store, orch = flow
    with pytest.raises(ReviewFailedError):
        review(orch, [as_draft(BAD_PATH)] * 3)
    assert store.load_state(PROJECT).stage is Stage.FAILED


def test_review_refused_outside_reviewing_stage(tmp_path):
    store = Store(tmp_path / "t.db")
    orch = Orchestrator(store, tmp_path / "approvals")
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)
    with pytest.raises(IllegalTransitionError):
        asyncio.run(review_changes(orch, make_reviewer(StubProvider([])), PROJECT, CHANGES))
    store.close()


def test_result_cannot_carry_changes():
    data = {"verdict": "approve", "summary": "ok", "findings": [], "changes": []}
    with pytest.raises(ValidationError):
        ReviewResult.model_validate(data)


def test_verdict_must_match_findings():
    with pytest.raises(ValidationError):
        ReviewResult.model_validate({
            "verdict": "approve", "summary": "x",
            "findings": [{"severity": "major", "message": "m"}],
        })
    with pytest.raises(ValidationError):
        ReviewResult.model_validate({
            "verdict": "request_changes", "summary": "x",
            "findings": [{"severity": "minor", "message": "m"}],
        })


def test_review_request_contains_only_plan_and_changes():
    assert set(ReviewRequest.model_fields) == {"plan", "changes"}


def test_verify_findings_checks_paths():
    assert verify_findings(ReviewResult.model_validate(APPROVE), CHANGES) == []
    assert verify_findings(ReviewResult.model_validate(BAD_PATH), CHANGES) != []
