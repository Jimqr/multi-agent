"""Run the real Requirements Analyst, Technical Planner, and Code Reviewer
once each against a live provider.

Collects results only. Changes no project state, writes no database rows,
and makes at most one attempt per agent.

Usage (from the project root, keys in .env):
    python -m scripts.live_pipeline gemini

Run with -m, not as a plain file path, so the `app` package is importable.
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.agents.planner import TechnicalPlanner
from app.agents.requirements import RequirementsAnalyst
from app.agents.reviewer import CodeReviewer, ReviewRequest
from app.agents.schemas import AgentInput
from app.backends.fake import FakeBackend
from app.backends.schemas import canonical_json
from app.providers.base import ProviderError
from app.providers.registry import load_registry

REQUEST = (
    "Build a command-line tool that reads a CSV file and reports its "
    "column names and row count."
)
RUNS_DIR = Path("live_runs")
EXIT_OK, EXIT_FAILED, EXIT_CONFIG = 0, 1, 2


async def run_stage(stage: str, agent, task_text: str, run_dir: Path):
    """Run one agent once. Returns (artifact or None, record dict)."""
    try:
        output = await agent.run(AgentInput(task=task_text))
    except ProviderError as e:
        record = {
            "stage": stage,
            "agent": agent.name,
            "outcome": "provider_error",
            "error_type": type(e).__name__,
            "status_code": e.status_code,
            "message": e.message,
        }
        _write(run_dir / f"{stage}.json", record)
        return None, record

    record = {
        "stage": stage,
        "agent": agent.name,
        "outcome": "validated" if output.success else "rejected",
        "provider": output.provider,
        "model": output.model,
        "latency_s": output.latency_s,
        "input_tokens": output.input_tokens,
        "output_tokens": output.output_tokens,
        "finish_reason": output.finish_reason,
        "request_id": output.request_id,
        "validation_errors": list(output.validation_errors),
        "raw_response": output.raw_response,
    }
    _write(run_dir / f"{stage}.json", record)
    if output.success and output.artifact is not None:
        (run_dir / f"{stage}.artifact.json").write_text(
            json.dumps(output.artifact.model_dump(mode="json"), indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        return output.artifact, record
    return None, record


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _report(record: dict) -> None:
    model = f" ({record['model']})" if record.get("model") else ""
    print(f"[{record['stage']}]{model} {record['outcome']}")
    for err in record.get("validation_errors", []):
        print(f"    - {err}")
    if record["outcome"] == "provider_error":
        print(f"    - {record['error_type']}: {record['message']}")



async def main(provider_name: str) -> int:
    registry = load_registry()
    if provider_name not in registry.available():
        print(f"{provider_name}: API key not set. Available: {registry.available()}")
        return EXIT_CONFIG

    provider = registry.get(provider_name)
    analyst_model = registry.model_for(provider_name, role="analyst")
    planner_model = registry.model_for(provider_name, role="planner")
    reviewer_model = registry.model_for(provider_name, role="reviewer")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = RUNS_DIR / stamp / provider_name
    run_dir.mkdir(parents=True, exist_ok=False)
    print(
        f"provider={provider_name} "
        f"models=(analyst={analyst_model}, planner={planner_model}, reviewer={reviewer_model}) "
        f"output={run_dir}"
    )

    analyst = RequirementsAnalyst(provider=provider, model=analyst_model)
    requirements, record = await run_stage("1-requirements", analyst, REQUEST, run_dir)
    _report(record)
    if requirements is None:
        return EXIT_FAILED

    planner = TechnicalPlanner(provider=provider, model=planner_model)
    plan, record = await run_stage(
        "2-plan", planner, canonical_json(requirements), run_dir
    )
    _report(record)
    if plan is None:
        return EXIT_FAILED

    changes = FakeBackend().implement(1)
    reviewer = CodeReviewer(provider=provider, model=reviewer_model)
    review_input = canonical_json(ReviewRequest(plan=plan, changes=changes))
    _, record = await run_stage("3-review", reviewer, review_input, run_dir)
    _report(record)
    return EXIT_OK if record["outcome"] == "validated" else EXIT_FAILED


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m scripts.live_pipeline <provider>")
        sys.exit(EXIT_CONFIG)
    sys.exit(asyncio.run(main(sys.argv[1])))