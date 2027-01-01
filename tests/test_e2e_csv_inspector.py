import asyncio

from app.control.planning import plan_requirements, plan_tasks
from app.providers.stub import StubProvider
from test_planner import PLAN, make_planner
from test_planning import REQUEST, VALID, make_analyst

import json

import pytest

from app.backends.fake import FakeBackend
from app.backends.schemas import MergeCandidate, canonical_json
from app.check.runner import TestRunner
from app.control.audit import sha256_text
from app.control.orchestrator import Orchestrator
from app.control.state import IllegalTransitionError, Stage
from app.control.store import Store


PROJECT = "csv-inspector"

def synthetic_snapshot(changes):
    """Snapshot for TestRunner.run(changes) with an empty base."""
    return {
        change.path: "missing"
        for change in changes.changes
    }


def approve(root, gate):
    path = root / PROJECT / f"{gate}.json"
    data = json.loads(path.read_text())
    data.update(decision="approved", reviewer="human", comment="ok")
    path.write_text(json.dumps(data))


def implement_until_tests_pass(orch, store, backend, runner, max_attempts=3):
    orch.advance(PROJECT, Stage.IMPLEMENTING)
    while True:
        attempt = store.load_state(PROJECT).attempts
        changes = backend.implement(attempt)
        review = backend.review(changes)
        assert review.verdict == "approve", review.notes
        orch.advance(PROJECT, Stage.REVIEWING)
        orch.advance(PROJECT, Stage.TESTING)
        result = runner.run(changes)
        orch.record_check(PROJECT, result)
        if result.status == "passed":
            return changes, review, result
        if attempt + 1 >= max_attempts:
            raise AssertionError("tests never passed")
        orch.advance(PROJECT, Stage.IMPLEMENTING)


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "t.db")
    root = tmp_path / "approvals"
    yield Orchestrator(store, root), store, root, FakeBackend(), TestRunner()
    store.close()


def _through_plan_approval(orch, root, backend):
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)
    asyncio.run(plan_requirements(
        orch, make_analyst(StubProvider([json.dumps(VALID)])), PROJECT, REQUEST,
    ))
    approve(root, "scope")
    asyncio.run(plan_tasks(
        orch, make_planner(StubProvider([json.dumps(PLAN)])), PROJECT,
    ))
    approve(root, "plan")


def test_csv_inspector_passes_all_three_gates(env):
    orch, store, root, backend, runner = env
    _through_plan_approval(orch, root, backend)
    changes, review, result = implement_until_tests_pass(orch, store, backend, runner)

    assert result.status == "passed"
    assert result.isolation == "process_only"

    candidate = MergeCandidate(
        changes=changes,
        review=review,
        test=result,
        baseline_snapshot=synthetic_snapshot(changes),
    )
    orch.submit(PROJECT, Stage.AWAITING_MERGE_APPROVAL, canonical_json(candidate))
    approve(root, "merge")
    orch.advance(PROJECT, Stage.MERGED)

    assert store.load_state(PROJECT).stage == Stage.MERGED
    gates_used = [
        e["payload"]["gate"] for e in store.read_events(PROJECT)
        if "gate" in e["payload"]
    ]
    assert gates_used == ["scope", "plan", "merge"]


def test_merge_approval_is_bound_to_changes_review_and_check(env):
    orch, store, root, backend, runner = env
    _through_plan_approval(orch, root, backend)
    changes, review, result = implement_until_tests_pass(orch, store, backend, runner)
    candidate = MergeCandidate(
        changes=changes,
        review=review,
        test=result,
        baseline_snapshot=synthetic_snapshot(changes),
    )
    orch.submit(PROJECT, Stage.AWAITING_MERGE_APPROVAL, canonical_json(candidate))

    merge_event = [
        e for e in store.read_events(PROJECT)
        if e["payload"].get("artifact") == "changes"
    ][-1]
    assert merge_event["payload"]["artifact_hash"] == sha256_text(canonical_json(candidate))


def test_failed_check_is_audited_and_retried(env):
    orch, store, root, backend, runner = env
    _through_plan_approval(orch, root, backend)
    implement_until_tests_pass(orch, store, backend, runner)

    assert store.load_state(PROJECT).attempts == 1
    checks = [
        e["payload"]["status"] for e in store.read_events(PROJECT)
        if e["event_type"] == "check_completed"
    ]
    assert checks == ["failed", "passed"]


def test_check_outside_testing_stage_is_refused(env):
    orch, store, root, backend, _ = env
    _through_plan_approval(orch, root, backend)
    with pytest.raises(IllegalTransitionError):
        orch.record_check(PROJECT, TestRunner().run(backend.implement(1)))
    assert store.read_events(PROJECT)[-1]["event_type"] == "stage_changed"


def test_merge_without_approval_is_blocked(env):
    orch, store, root, backend, runner = env
    _through_plan_approval(orch, root, backend)
    changes, review, result = implement_until_tests_pass(orch, store, backend, runner)
    candidate = MergeCandidate(
        changes=changes,
        review=review,
        test=result,
        baseline_snapshot=synthetic_snapshot(changes),
    )
    orch.submit(PROJECT, Stage.AWAITING_MERGE_APPROVAL, canonical_json(candidate))
    from app.control.gates import GateNotApproved
    with pytest.raises(GateNotApproved):
        orch.advance(PROJECT, Stage.MERGED)
    assert store.load_state(PROJECT).stage == Stage.AWAITING_MERGE_APPROVAL