import pytest

from app.control.state import IllegalTransitionError, ProjectState, Stage


def test_happy_path_reaches_merged():
    s = ProjectState("p1")
    for target in [
        Stage.PLANNING,
        Stage.AWAITING_SCOPE_APPROVAL,
        Stage.AWAITING_PLAN_APPROVAL,
        Stage.IMPLEMENTING,
        Stage.REVIEWING,
        Stage.TESTING,
        Stage.AWAITING_MERGE_APPROVAL,
        Stage.MERGED,
    ]:
        s.transition(target)
    assert s.stage == Stage.MERGED
    assert s.is_terminal
    assert s.attempts == 0


def test_cannot_skip_scope_approval():
    s = ProjectState("p1", stage=Stage.PLANNING)
    with pytest.raises(IllegalTransitionError):
        s.transition(Stage.AWAITING_PLAN_APPROVAL)


def test_cannot_skip_plan_approval():
    s = ProjectState("p1", stage=Stage.AWAITING_SCOPE_APPROVAL)
    with pytest.raises(IllegalTransitionError):
        s.transition(Stage.IMPLEMENTING)


def test_cannot_implement_before_any_approval():
    s = ProjectState("p1", stage=Stage.PLANNING)
    with pytest.raises(IllegalTransitionError):
        s.transition(Stage.IMPLEMENTING)


def test_cannot_merge_without_merge_approval():
    s = ProjectState("p1", stage=Stage.TESTING)
    with pytest.raises(IllegalTransitionError):
        s.transition(Stage.MERGED)


def test_cannot_leave_terminal_state():
    s = ProjectState("p1", stage=Stage.MERGED)
    with pytest.raises(IllegalTransitionError):
        s.transition(Stage.PLANNING)


def test_review_retry_counts_attempts():
    s = ProjectState("p1", stage=Stage.REVIEWING)
    s.transition(Stage.IMPLEMENTING)
    assert s.attempts == 1

def test_planning_can_be_rejected():
    s = ProjectState("p1", stage=Stage.PLANNING)
    s.transition(Stage.REJECTED)
    assert s.is_terminal


def test_created_cannot_be_rejected_directly():
    s = ProjectState("p1", stage=Stage.CREATED)
    with pytest.raises(IllegalTransitionError):
        s.transition(Stage.REJECTED)

def test_testing_retry_counts_attempts():
    s = ProjectState("p1", stage=Stage.TESTING)
    s.transition(Stage.IMPLEMENTING)
    assert s.attempts == 1


def test_first_implementation_does_not_count_as_retry():
    s = ProjectState("p1", stage=Stage.AWAITING_PLAN_APPROVAL)
    s.transition(Stage.IMPLEMENTING)
    assert s.attempts == 0