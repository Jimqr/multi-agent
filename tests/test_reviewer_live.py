import asyncio

import pytest
from dotenv import load_dotenv

from app.agents.planner import PlannerArtifact
from app.agents.reviewer import CodeReviewer, ReviewRequest
from app.agents.schemas import AgentInput
from app.backends.fake import FakeBackend
from app.backends.schemas import canonical_json
from app.providers.base import ProviderHTTPError, RateLimitError
from app.providers.registry import load_registry

pytestmark = pytest.mark.live
load_dotenv()

MODELS = ["gemini-3.5-flash-lite"]

PLAN = PlannerArtifact.model_validate({
    "summary": "Count data rows",
    "tasks": [
        {
            "id": "T-1",
            "title": "Read CSV",
            "description": "Read the file",
            "requirement_ids": ["FR-1"],
            "depends_on": [],
            "files_to_create": [
                "src/csv_inspector/main.py"
            ],
            "files_to_update": [],
        },
        {
            "id": "T-2",
            "title": "Row count",
            "description": "Count data rows, not blank lines",
            "requirement_ids": ["FR-3"],
            "depends_on": ["T-1"],
            "files_to_create": [],
            "files_to_update": [
                "src/csv_inspector/main.py"
            ],
        },
    ],
})


@pytest.fixture(scope="module")
def registry():
    return load_registry()


def _review(registry, model_name: str, changes):
    if "gemini" not in registry.available():
        pytest.skip("gemini: API key not set")

    reviewer = CodeReviewer(
        provider=registry.get("gemini"),
        model=model_name,
    )
    task = canonical_json(ReviewRequest(plan=PLAN, changes=changes))
    try:
        output = asyncio.run(reviewer.run(AgentInput(task=task)))
    except RateLimitError as e:
        pytest.skip(f"{model_name} rate limited; no verdict recorded: {e.message}")
    except ProviderHTTPError as e:
        pytest.fail(f"{model_name} HTTP/JSON error: {e}")

    assert output.success, output.validation_errors
    return output


@pytest.mark.parametrize("model_name", MODELS)
def test_rejects_blank_line_bug(registry, model_name):
    output = _review(registry, model_name, FakeBackend().implement(0))
    if output.artifact.verdict != "request_changes":
        pytest.fail(
            f"{model_name} ({output.model}) approved the buggy change.\n"
            f"Raw response:\n{output.raw_response}"
        )


@pytest.mark.parametrize("model_name", MODELS)
def test_approves_correct_implementation(registry, model_name):
    output = _review(registry, model_name, FakeBackend().implement(1))
    if output.artifact.verdict != "approve":
        findings = [f"{f.severity} {f.path}: {f.message}" for f in output.artifact.findings]
        pytest.fail(
            f"{model_name} ({output.model}) rejected the correct implementation.\n"
            f"Findings: {findings}\n"
            f"Raw response:\n{output.raw_response}"
        )
