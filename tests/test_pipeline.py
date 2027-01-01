import asyncio
import json

import pytest

from app.backends.schemas import (
ChangeSet,
CheckResult,
FileOperation,
ReviewResult,
canonical_json,
)
from app.control.audit import sha256_text
from app.control.gates import GateNotApproved
from app.control.orchestrator import Orchestrator
from app.control.pipeline import DevelopmentPipeline
from app.control.state import Stage
from app.control.store import Store

PROJECT = "pipeline-test"

def approve_gate(root, gate, decision="approved"):
    path = root / PROJECT / f"{gate}.json"
    data = json.loads(path.read_text())
    data.update(
    decision=decision,
    reviewer="human",
    comment="Reviewed",
    )
    path.write_text(json.dumps(data))

def make_pipeline(orch, root, **overrides):
    defaults = {
    "requirements_agent": object(),
    "planner_agent": object(),
    "implementer_agent": object(),
    "reviewer_agent": object(),
    }
    defaults.update(overrides)
    
    return DevelopmentPipeline(
        orch,
        PROJECT,
        root,
        **defaults,
    )

@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "state.db")
    approvals = tmp_path / "approvals"
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)
    
    yield orch, store, approvals, tmp_path / "project"
    
    store.close()

def test_created_stage_enters_planning(env):
    orch, store, approvals, project_root = env
    pipeline = make_pipeline(orch, project_root)
    
    result = asyncio.run(pipeline.step())
    
    assert result.stage is Stage.PLANNING
    assert result.action == "entered_planning"
    assert not result.paused

def test_planning_requires_original_request(env):
    orch, _, _, project_root = env
    orch.advance(PROJECT, Stage.PLANNING)
    
    pipeline = make_pipeline(orch, project_root)
    
    with pytest.raises(ValueError, match="request is required"):
        asyncio.run(pipeline.step())

def test_pending_scope_gate_pauses_without_running_planner(env):
    orch, store, approvals, project_root = env
    
    orch.advance(PROJECT, Stage.PLANNING)
    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        '{"summary":"requirements"}',
    )
    
    pipeline = make_pipeline(orch, project_root)
    
    result = asyncio.run(pipeline.step())
    
    assert result.stage is Stage.AWAITING_SCOPE_APPROVAL
    assert result.action == "waiting_for_scope_approval"
    assert result.paused
    assert store.load_state(PROJECT).stage is Stage.AWAITING_SCOPE_APPROVAL
    
def test_rejected_scope_gate_records_terminal_rejection(env):
    orch, store, approvals, project_root = env
    
    orch.advance(PROJECT, Stage.PLANNING)
    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        '{"summary":"requirements"}',
    )
    approve_gate(approvals, "scope", "rejected")
    
    pipeline = make_pipeline(orch, project_root)
    
    result = asyncio.run(pipeline.step())
    
    assert result.stage is Stage.REJECTED
    assert result.terminal
    assert result.action == "approval_rejected"
    assert store.load_state(PROJECT).stage is Stage.REJECTED
    
    events = store.read_events(PROJECT)
    assert any(
        event["event_type"] == "rejected"
        for event in events
    )

def test_review_recovers_changes_from_persisted_artifact(
env,
monkeypatch,
):
    orch, store, approvals, project_root = env
    
    orch.advance(PROJECT, Stage.PLANNING)
    
    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        '{"summary":"requirements"}',
    )
    approve_gate(approvals, "scope")
    
    orch.submit(
        PROJECT,
        Stage.AWAITING_PLAN_APPROVAL,
        '{"tasks":[]}',
    )
    approve_gate(approvals, "plan")
    
    orch.advance(PROJECT, Stage.IMPLEMENTING)
    
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="hello.txt",
                content="hello\n",
            )
        ]
    )
    
    digest = orch.stash_artifact(canonical_json(changes))
    orch.advance(
        PROJECT,
        Stage.REVIEWING,
        evidence={"changes_sha256": digest},
    )
    
    captured = {}

async def fake_review(
    orch_arg,
    agent,
    project_id,
    recovered_changes,
    max_attempts,
):
    captured["changes"] = recovered_changes

    review = ReviewResult(
        verdict="approve",
        summary="Looks good",
        findings=[],
    )

    review_digest = orch_arg.stash_artifact(
        canonical_json(review)
    )

    orch_arg.apply_review(
        project_id,
        review.verdict,
        changes_sha256=digest,
        review_sha256=review_digest,
    )

    return review

    monkeypatch.setattr(
        "app.control.pipeline.review_changes",
        fake_review,
    )
    
    pipeline = make_pipeline(orch, project_root)
    
    # Simulate constructing a new coordinator after a restart.
    restarted_orch = Orchestrator(store, approvals)
    restarted_pipeline = make_pipeline(
        restarted_orch,
        project_root,
    )
    
    result = asyncio.run(restarted_pipeline.step())
    
    assert captured["changes"] == changes
    assert result.stage is Stage.TESTING
    assert result.action == "review_completed"

def test_testing_recovers_exact_changes_and_review(
env,
monkeypatch,
):
    orch, store, approvals, project_root = env
    
    orch.advance(PROJECT, Stage.PLANNING)
    
    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        '{"summary":"requirements"}',
    )
    approve_gate(approvals, "scope")
    
    orch.submit(
        PROJECT,
        Stage.AWAITING_PLAN_APPROVAL,
        '{"tasks":[]}',
    )
    approve_gate(approvals, "plan")
    
    orch.advance(PROJECT, Stage.IMPLEMENTING)
    
    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="hello.txt",
                content="hello\n",
            )
        ]
    )
    changes_digest = orch.stash_artifact(canonical_json(changes))
    
    orch.advance(
        PROJECT,
        Stage.REVIEWING,
        evidence={"changes_sha256": changes_digest},
    )
    
    review = ReviewResult(
        verdict="approve",
        summary="Looks good",
        findings=[],
    )
    review_digest = orch.stash_artifact(canonical_json(review))
    
    orch.apply_review(
        PROJECT,
        review.verdict,
        changes_sha256=changes_digest,
        review_sha256=review_digest,
    )
    
    captured = {}

def fake_checks(
    orch_arg,
    project_id,
    root,
    recovered_changes,
    recovered_review,
    runner=None,
    max_attempts=3,
):
    captured["changes"] = recovered_changes
    captured["review"] = recovered_review

    return CheckResult(
        status="passed",
        exit_code=0,
        stdout="1 passed",
        stderr="",
        stdout_truncated=False,
        stderr_truncated=False,
        isolation="process_only",
    )

    monkeypatch.setattr(
        "app.control.pipeline.run_checks",
        fake_checks,
    )
    
    restarted_orch = Orchestrator(store, approvals)
    pipeline = make_pipeline(restarted_orch, project_root)
    
    result = asyncio.run(pipeline.step())
    
    assert captured["changes"] == changes
    assert captured["review"] == review
    assert result.stage is Stage.TESTING
    assert result.action == "checks_completed"
    assert "passed" in result.message