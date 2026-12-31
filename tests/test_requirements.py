"""Offline tests for the Requirements Analyst.

Groups: models, IDs, acceptance criteria, artifact invariants, traceability,
agent integration. Run from the project root:
    pytest tests/test_requirements.py -v
"""

import asyncio
import json

import pytest
from pydantic import ValidationError

from app.agents import AgentInput
from app.agents.requirements import (
    AcceptanceCriterion,
    Ambiguity,
    Assumption,
    Constraint,
    Requirement,
    RequirementsAnalyst,
    RequirementsArtifact,
    verify_excerpts,
)
from app.providers.base import BaseProvider, ProviderResponse


# --- Helpers ---

def req(id="FR-1", statement="The app shows a login screen.", excerpt="shows a login screen"):
    return Requirement(id=id, statement=statement, source_excerpt=excerpt)


def ac(req_id="FR-1", criterion="A login screen is displayed on launch."):
    return AcceptanceCriterion(requirement_id=req_id, criterion=criterion)

def artifact(**over):
    base = dict(
        summary="Login feature.",
        functional_requirements=[req()],
        non_functional_requirements=[],
        constraints=[],
        assumptions=[],
        ambiguities=[],
        acceptance_criteria=[ac()],
    )
    base.update(over)
    return RequirementsArtifact(**base)

REQUEST = "The app shows a login screen on launch."


class FakeProvider(BaseProvider):
    def __init__(self, text, *, provider="fake"):
        self.text = text
        self.provider_name = provider
        self.calls = []

    async def generate(self, model, messages, *, response_schema=None,
                       max_tokens=1024, timeout=60.0):
        self.calls.append(dict(model=model, messages=messages,
                               response_schema=response_schema,
                               max_tokens=max_tokens))
        return ProviderResponse(provider=self.provider_name, model=model,
                                text=self.text, latency_s=0.1,
                                input_tokens=20, output_tokens=40,
                                finish_reason="stop", request_id="req-42")


def run(coro):
    return asyncio.run(coro)


# =========================================================
# Models
# =========================================================

def test_valid_artifact_passes():
    assert len(artifact().functional_requirements) == 1


def test_full_artifact_with_all_sections_passes():
    a = artifact(
        non_functional_requirements=[
            Requirement(id="NFR-1", statement="Login responds quickly.",
                        source_excerpt="responds quickly"),
        ],
        acceptance_criteria=[ac(), ac("NFR-1", "Login response time is recorded.")],
        constraints=[Constraint(statement="Must run on Android.",
                                source_excerpt="must run on Android")],
        assumptions=[Assumption(id="A-1", statement="Users have accounts.",
                                impact_if_wrong="Signup flow would be needed.")],
        ambiguities=[Ambiguity(question="Which login methods?",
                               why_it_matters="Determines auth integration.")],
    )
    assert a.non_functional_requirements[0].id == "NFR-1"


@pytest.mark.parametrize("field,value", [
    ("statement", "   "),
    ("source_excerpt", "   "),
])
def test_whitespace_only_requirement_fields_rejected(field, value):
    kwargs = dict(id="FR-1", statement="ok", source_excerpt="ok")
    kwargs[field] = value
    with pytest.raises(ValidationError):
        Requirement(**kwargs)


def test_whitespace_only_constraint_rejected():
    with pytest.raises(ValidationError):
        Constraint(statement="   ", source_excerpt="must")


def test_strings_are_stripped():
    r = Requirement(id=" FR-1 ", statement="  shows a screen  ", source_excerpt=" screen ")
    assert r.id == "FR-1"
    assert r.statement == "shows a screen"


# =========================================================
# IDs
# =========================================================

def test_invalid_fr_prefix_rejected():
    with pytest.raises(ValidationError, match="FR-1"):
        artifact(functional_requirements=[req(id="NFR-1")],
                 acceptance_criteria=[ac("NFR-1")])


def test_invalid_nfr_prefix_rejected():
    with pytest.raises(ValidationError, match="NFR-1"):
        artifact(non_functional_requirements=[req(id="FR-2")],
                 acceptance_criteria=[ac("FR-2")])


def test_invalid_assumption_prefix_rejected():
    with pytest.raises(ValidationError, match="A-1"):
        artifact(assumptions=[Assumption(id="X-1", statement="s", impact_if_wrong="i")])


def test_duplicate_requirement_ids_rejected():
    with pytest.raises(ValidationError, match="unique"):
        artifact(functional_requirements=[req(), req()])


def test_duplicate_assumption_ids_rejected():
    a = Assumption(id="A-1", statement="s", impact_if_wrong="i")
    with pytest.raises(ValidationError, match="unique"):
        artifact(assumptions=[a, a])


# =========================================================
# Acceptance criteria
# =========================================================

def test_criterion_referencing_unknown_requirement_rejected():
    with pytest.raises(ValidationError, match="unknown requirement"):
        artifact(acceptance_criteria=[ac(), ac("FR-9")])


def test_requirement_without_criterion_rejected():
    with pytest.raises(ValidationError, match="without acceptance criteria"):
        artifact(acceptance_criteria=[])


# =========================================================
# Artifact invariants
# =========================================================

def test_empty_artifact_rejected():
    with pytest.raises(
        ValidationError,
        match="requirement, constraint, or ambiguity",
    ):
        RequirementsArtifact(
            summary="Nothing stated.",
            functional_requirements=[],
            non_functional_requirements=[],
            constraints=[],
            assumptions=[],
            ambiguities=[],
            acceptance_criteria=[],
        )


def test_constraint_only_artifact_passes():
    a = RequirementsArtifact(
        summary="Offline constraint only.",
        functional_requirements=[],
        non_functional_requirements=[],
        constraints=[
            Constraint(
                statement="Must work offline.",
                source_excerpt="must work offline",
            )
        ],
        assumptions=[],
        ambiguities=[],
        acceptance_criteria=[],
    )

    assert a.functional_requirements == []
    assert a.constraints[0].statement == "Must work offline."

def test_ambiguity_only_artifact_passes():
    a = RequirementsArtifact(
        summary="Request was too vague.",
        functional_requirements=[],
        non_functional_requirements=[],
        constraints=[],
        assumptions=[],
        ambiguities=[
            Ambiguity(
                question="What should the app do?",
                why_it_matters="No requirements were stated.",
            )
        ],
        acceptance_criteria=[],
    )

    assert a.functional_requirements == []
    assert a.ambiguities[0].question == "What should the app do?"
    
# =========================================================
# Traceability
# =========================================================

def test_valid_excerpt_has_no_invalid_labels():
    assert verify_excerpts(artifact(), REQUEST) == []


def test_fabricated_excerpt_returns_invalid_label():
    assert verify_excerpts(artifact(), "Build an expense tracker.") == ["FR-1"]


def test_whitespace_and_line_breaks_are_normalized():
    request = "The app\nshows   a login\n\nscreen on launch."
    assert verify_excerpts(artifact(), request) == []


def test_partial_word_excerpt_is_rejected():
    # "app" occurs inside "application" and must not count as a match.
    a = artifact(functional_requirements=[req(excerpt="app")], acceptance_criteria=[ac()])
    assert verify_excerpts(a, "The application shows a login screen.") == ["FR-1"]


def test_whole_word_excerpt_at_boundary_is_accepted():
    a = artifact(functional_requirements=[req(excerpt="application must be secure")],
                 acceptance_criteria=[ac()])
    assert verify_excerpts(a, "The application must be secure.") == []


def test_matching_is_case_sensitive():
    a = artifact(functional_requirements=[req(excerpt="Shows a login screen")],
                 acceptance_criteria=[ac()])
    assert verify_excerpts(a, REQUEST) == ["FR-1"]


def test_invented_constraint_is_labelled_by_position():
    a = artifact(constraints=[Constraint(statement="Must use PostgreSQL.",
                                         source_excerpt="use PostgreSQL")])
    assert verify_excerpts(a, REQUEST) == ["constraint 1"]


def test_valid_constraint_not_flagged():
    a = artifact(constraints=[Constraint(statement="Must run on Android.",
                                         source_excerpt="must run on Android")])
    assert verify_excerpts(a, "The app shows a login screen. It must run on Android.") == []


# =========================================================
# Agent declaration and prompt
# =========================================================

def test_analyst_declaration():
    assert RequirementsAnalyst.name == "requirements_analyst"
    assert RequirementsAnalyst.artifact_model is RequirementsArtifact
    assert RequirementsAnalyst.max_tokens == 2048


def test_prompt_states_core_rules():
    prompt = RequirementsAnalyst.system_prompt
    assert "explicitly stated" in prompt
    assert "assumptions" in prompt
    assert "ambiguities" in prompt
    assert "acceptance criterion" in prompt
    assert "observable outcomes directly supported" in prompt
    assert "confirmation steps" in prompt
    assert "storage locations" in prompt


# =========================================================
# Agent integration
# =========================================================

def test_valid_output_passes_through():
    provider = FakeProvider(artifact().model_dump_json())
    out = run(RequirementsAnalyst(provider, model="m").run(AgentInput(task=REQUEST)))
    assert out.success is True
    assert out.artifact.functional_requirements[0].id == "FR-1"
    assert out.validation_errors == []


def test_fabricated_excerpt_is_rejected_with_metadata_preserved():
    provider = FakeProvider(artifact().model_dump_json())
    out = run(RequirementsAnalyst(provider, model="m")
              .run(AgentInput(task="Build an expense tracker.")))
    assert out.success is False
    assert out.artifact is None
    assert out.raw_response == artifact().model_dump_json()
    assert out.provider == "fake"
    assert out.model == "m"
    assert out.input_tokens == 20
    assert out.output_tokens == 40
    assert out.finish_reason == "stop"
    assert out.request_id == "req-42"
    assert len(out.validation_errors) == 1
    assert "FR-1" in out.validation_errors[0]


def test_excerpt_from_context_only_is_rejected():
    provider = FakeProvider(artifact().model_dump_json())
    out = run(RequirementsAnalyst(provider, model="m")
              .run(AgentInput(task="Build an expense tracker.", context=REQUEST)))
    assert out.success is False
    assert "FR-1" in out.validation_errors[0]


def test_base_failure_is_returned_unchanged():
    provider = FakeProvider("not json at all")
    out = run(RequirementsAnalyst(provider, model="m").run(AgentInput(task=REQUEST)))
    assert out.success is False
    assert out.artifact is None
    assert out.raw_response == "not json at all"
    assert out.validation_errors
    assert not any("source excerpt" in e for e in out.validation_errors)


def test_analyst_calls_provider_exactly_once():
    provider = FakeProvider(artifact().model_dump_json())
    run(RequirementsAnalyst(provider, model="m").run(AgentInput(task=REQUEST)))
    assert len(provider.calls) == 1


def test_analyst_sends_request_and_uses_analyst_limits():
    provider = FakeProvider(artifact().model_dump_json())
    run(RequirementsAnalyst(provider, model="m").run(AgentInput(task=REQUEST)))
    call = provider.calls[0]
    assert REQUEST in call["messages"][1].content
    assert call["max_tokens"] == 2048


def test_structural_violation_is_reported_as_validation_error():
    bad = json.loads(artifact().model_dump_json())
    bad["acceptance_criteria"] = []
    out = run(RequirementsAnalyst(FakeProvider(json.dumps(bad)), model="m")
              .run(AgentInput(task=REQUEST)))
    assert out.success is False
    assert any("without acceptance criteria" in e for e in out.validation_errors)
