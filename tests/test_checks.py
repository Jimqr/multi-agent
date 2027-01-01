
import pytest

from app.check.project_runner import ProjectRunnerError
from app.control.checks import (
    CheckExecutionFailedError,
    run_checks,
)
from app.control.state import IllegalTransitionError, Stage
from app.backends.schemas import CheckResult, ReviewResult

from test_review import CHANGES, PROJECT, to_reviewing
import json
from app.backends.schemas import CheckResult, MergeCandidate, ReviewResult


APPROVED_REVIEW = ReviewResult(
    verdict="approve",
    summary="Changes match the plan",
    findings=[],
)

def result(status="passed", exit_code=0):
    return CheckResult(
        status=status,
        exit_code=exit_code,
        stdout="2 passed",
        stderr="",
        stdout_truncated=False,
        stderr_truncated=False,
        isolation="process_only",
    )


class StubProjectRunner:
    def __init__(self, response=None, error=None):
        self.response = response or result()
        self.error = error
        self.calls = []

    def run_with_snapshot(self, project_root, changes):
        self.calls.append((project_root, changes))

        if self.error:
            raise self.error

        snapshot = {
            change.path: "missing"
            for change in changes.changes
        }

        return self.response, snapshot


def to_testing(tmp_path):
    store, orch = to_reviewing(tmp_path)
    orch.advance(PROJECT, Stage.TESTING)
    return store, orch


@pytest.fixture
def flow(tmp_path):
    store, orch = to_testing(tmp_path)
    yield store, orch
    store.close()


def test_passed_checks_move_to_merge_approval(flow, tmp_path):
    store, orch = flow
    runner = StubProjectRunner(result("passed", 0))

    checked = run_checks(
        orch,
        PROJECT,
        tmp_path,
        CHANGES,
        review=APPROVED_REVIEW,
        runner=runner,
    )

    assert checked.status == "passed"
    assert runner.calls == [(tmp_path, CHANGES)]
    assert store.load_state(PROJECT).stage is Stage.AWAITING_MERGE_APPROVAL

    events = store.read_events(PROJECT)
    check_events = [
        event for event in events
        if event["event_type"] == "check_completed"
    ]

    assert len(check_events) == 1
    assert check_events[0]["payload"]["status"] == "passed"

    state = store.load_state(PROJECT)
    assert state.stage is Stage.AWAITING_MERGE_APPROVAL

    merge_digest = state.artifact_hashes["changes"]
    merge_text = store.get_artifact(merge_digest)

    candidate = MergeCandidate.model_validate_json(merge_text)

    assert candidate.changes == CHANGES
    assert candidate.review == APPROVED_REVIEW
    assert candidate.test.status == "passed"
    assert candidate.baseline_snapshot == {
        change.path: "missing"
        for change in CHANGES.changes
    }

def test_failed_checks_return_to_implementation(flow, tmp_path):
    store, orch = flow
    runner = StubProjectRunner(result("failed", 1))

    checked = run_checks(
        orch,
        PROJECT,
        tmp_path,
        CHANGES,
        review=APPROVED_REVIEW,
        runner=runner,
    )

    assert checked.status == "failed"
    state = store.load_state(PROJECT)
    assert state.stage is Stage.IMPLEMENTING
    assert state.attempts == 1


def test_timeout_returns_to_implementation(flow, tmp_path):
    store, orch = flow
    runner = StubProjectRunner(result("timeout", None))

    checked = run_checks(
                orch,
                PROJECT,
                tmp_path,
                CHANGES,
                review=APPROVED_REVIEW,
                runner=runner,
            )

    assert checked.status == "timeout"
    assert store.load_state(PROJECT).stage is Stage.IMPLEMENTING


def test_failed_checks_exhaust_retry_budget(flow, tmp_path):
    store, orch = flow
    orch.load(PROJECT).attempts
    runner = StubProjectRunner(result("failed", 1))

    checked = run_checks(
            orch,
            PROJECT,
            tmp_path,
            CHANGES,
            review=APPROVED_REVIEW,
            runner=runner,
            max_attempts=1,
        )

    assert checked.status == "failed"
    assert store.load_state(PROJECT).stage is Stage.FAILED


def test_runner_error_fails_project(flow, tmp_path):
    store, orch = flow
    runner = StubProjectRunner(
        error=ProjectRunnerError("staging failed")
    )

    with pytest.raises(CheckExecutionFailedError):
        run_checks(
                orch,
                PROJECT,
                tmp_path,
                CHANGES,
                review=APPROVED_REVIEW,
                runner=runner,
            )

    assert store.load_state(PROJECT).stage is Stage.FAILED


def test_checks_refused_outside_testing(tmp_path):
    store, orch = to_reviewing(tmp_path)

    try:
        runner = StubProjectRunner()

        with pytest.raises(IllegalTransitionError):
            run_checks(
                    orch,
                    PROJECT,
                    tmp_path,
                    CHANGES,
                    review=APPROVED_REVIEW,
                    runner=runner,
                )

        assert runner.calls == []
    finally:
        store.close()


def test_invalid_retry_budget_is_rejected(flow, tmp_path):
    store, orch = flow

    with pytest.raises(ValueError):
        run_checks(
            orch,
            PROJECT,
            tmp_path,
            CHANGES,
            review=APPROVED_REVIEW,
            runner=StubProjectRunner(),
            max_attempts=0,
        )

