
import asyncio
import json

from app.agents.requirements import RequirementsArtifact
from app.agents.planner import PlannerArtifact, TechnicalPlanner
from app.backends.schemas import (
    ChangeSet,
    CheckResult,
    FileOperation,
    MergeCandidate,
    ReviewResult,
    canonical_json,
)
from app.control.orchestrator import Orchestrator
from app.control.pipeline import DevelopmentPipeline
from app.control.state import Stage
from app.control.store import Store
from app.providers.stub import StubProvider

from test_planner import PLAN
from test_planning import VALID


PROJECT = "pipeline-restart"


def approve_gate(root, gate):
    path = root / PROJECT / f"{gate}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(
        decision="approved",
        reviewer="human",
        comment="Approved after restart",
    )
    path.write_text(json.dumps(data), encoding="utf-8")


def make_pipeline(orch, project_root, planner_agent=None):
    return DevelopmentPipeline(
        orch,
        PROJECT,
        project_root,
        requirements_agent=object(),
        planner_agent=planner_agent or object(),
        implementer_agent=object(),
        reviewer_agent=object(),
    )


def restart_store(db_path, approvals):
    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    return store, orch


def test_restart_while_scope_approval_is_pending(tmp_path):
    db_path = tmp_path / "state.db"
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)
    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        canonical_json(RequirementsArtifact.model_validate(VALID)),
    )

    # Simulate the original process shutting down.
    store.close()

    store, restarted_orch = restart_store(db_path, approvals)

    planner = TechnicalPlanner(
        provider=StubProvider([json.dumps(PLAN)]),
        model="stub-model",
    )
    pipeline = make_pipeline(
        restarted_orch,
        project_root,
        planner,
    )

    try:
        # The pending gate must still pause after restart.
        result = asyncio.run(pipeline.step())

        assert result.stage is Stage.AWAITING_SCOPE_APPROVAL
        assert result.paused

        # Human approval happens after restart.
        approve_gate(approvals, "scope")

        result = asyncio.run(pipeline.step())

        assert result.stage is Stage.AWAITING_PLAN_APPROVAL
        assert result.action == "plan_generated"

    finally:
        store.close()


def test_restart_while_plan_approval_is_pending(tmp_path):
    db_path = tmp_path / "state.db"
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)

    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        canonical_json(RequirementsArtifact.model_validate(VALID)),
    )
    approve_gate(approvals, "scope")

    orch.submit(
        PROJECT,
        Stage.AWAITING_PLAN_APPROVAL,
        canonical_json(PlannerArtifact.model_validate(PLAN)),
    )

    store.close()

    store, restarted_orch = restart_store(db_path, approvals)
    pipeline = make_pipeline(restarted_orch, project_root)

    try:
        result = asyncio.run(pipeline.step())

        assert result.stage is Stage.AWAITING_PLAN_APPROVAL
        assert result.paused

        approve_gate(approvals, "plan")

        result = asyncio.run(pipeline.step())

        assert result.stage is Stage.IMPLEMENTING
        assert result.action == "plan_approved"

    finally:
        store.close()


def test_restart_while_merge_approval_is_pending(tmp_path):
    db_path = tmp_path / "state.db"
    approvals = tmp_path / "approvals"
    project_root = tmp_path / "project"
    project_root.mkdir()

    store = Store(db_path)
    orch = Orchestrator(store, approvals)
    orch.create_project(PROJECT)
    orch.advance(PROJECT, Stage.PLANNING)

    orch.submit(
        PROJECT,
        Stage.AWAITING_SCOPE_APPROVAL,
        canonical_json(RequirementsArtifact.model_validate(VALID)),
    )
    approve_gate(approvals, "scope")

    orch.submit(
        PROJECT,
        Stage.AWAITING_PLAN_APPROVAL,
        canonical_json(PlannerArtifact.model_validate(PLAN)),
    )
    approve_gate(approvals, "plan")

    orch.advance(PROJECT, Stage.IMPLEMENTING)
    orch.advance(PROJECT, Stage.REVIEWING)
    orch.advance(PROJECT, Stage.TESTING)

    changes = ChangeSet(
        changes=[
            FileOperation(
                operation="create",
                path="hello.txt",
                content="Hello after restart!\n",
            )
        ]
    )

    review = ReviewResult(
        verdict="approve",
        summary="Changes are acceptable",
        findings=[],
    )

    check = CheckResult(
        status="passed",
        exit_code=0,
        stdout="1 passed",
        stderr="",
        stdout_truncated=False,
        stderr_truncated=False,
        isolation="process_only",
    )

    candidate = MergeCandidate(
        changes=changes,
        review=review,
        test=check,
        baseline_snapshot={"hello.txt": "missing"},
    )

    orch.submit(
        PROJECT,
        Stage.AWAITING_MERGE_APPROVAL,
        canonical_json(candidate),
    )

    store.close()

    store, restarted_orch = restart_store(db_path, approvals)
    pipeline = make_pipeline(restarted_orch, project_root)

    try:
        result = asyncio.run(pipeline.step())

        assert result.stage is Stage.AWAITING_MERGE_APPROVAL
        assert result.paused
        assert not (project_root / "hello.txt").exists()

        approve_gate(approvals, "merge")

        result = asyncio.run(pipeline.step())

        assert result.stage is Stage.MERGED
        assert result.action == "merge_completed"
        assert (project_root / "hello.txt").read_text(
            encoding="utf-8"
        ) == "Hello after restart!\n"

    finally:
        store.close()

