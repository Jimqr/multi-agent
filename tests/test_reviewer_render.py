import asyncio
import json

from app.agents.planner import PlannerArtifact
from app.agents.reviewer import CodeReviewer, ReviewRequest, render_for_review
from app.agents.schemas import AgentInput
from app.backends.fake import FakeBackend
from app.backends.schemas import canonical_json
from app.providers.stub import StubProvider

from test_planner import PLAN


PLAN_ARTIFACT = PlannerArtifact.model_validate(PLAN)
APPROVE = json.dumps({"verdict": "approve", "summary": "ok", "findings": []})


def test_rendering_keeps_real_line_breaks():
    request = ReviewRequest(plan=PLAN_ARTIFACT, changes=FakeBackend().implement(0))
    rendered = render_for_review(request)
    assert "--- FILE: src/csv_inspector/main.py (create) ---" in rendered
    assert "        row_count = sum(1 for _ in reader)" in rendered
    body = rendered.split("PROPOSED CHANGES")[1]
    main_block = body.split("--- FILE: src/csv_inspector/main.py")[1].split(
        "--- END FILE: src/csv_inspector/main.py"
    )[0]
    assert main_block.count("\n") > 20


def test_model_receives_readable_code():
    provider = StubProvider([APPROVE])
    reviewer = CodeReviewer(provider=provider, model="stub-model")
    task = canonical_json(ReviewRequest(plan=PLAN_ARTIFACT, changes=FakeBackend().implement(0)))
    asyncio.run(reviewer.run(AgentInput(task=task)))
    sent = "\n".join(m.content for m in provider.requests[0])
    assert "row_count = sum(1 for _ in reader)" in sent
    assert "--- FILE: src/csv_inspector/main.py" in sent