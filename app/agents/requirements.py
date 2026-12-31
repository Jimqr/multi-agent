"""Requirements Analyst: turns a raw request into a structured requirements artifact.

Design rules:
  - Only what the user explicitly stated becomes a requirement or constraint.
    Each one carries a source_excerpt copied from the request.
  - Inferences go under assumptions. Unclear or missing details go under
    ambiguities as questions. The agent never invents requirements.
  - Acceptance criteria must not add unsupported thresholds or behaviors.

Three different checks, kept separate:
  1. Schema validity: Pydantic, enforced by the artifact models.
  2. Source traceability: verify_excerpts(), which needs the request text.
     RequirementsAnalyst.run() calls it and rejects fabricated excerpts.
  3. Semantic correctness: not checked here. Later agents and human approval.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.base import BaseAgent
from app.agents.schemas import AgentInput, AgentOutput

FUNCTIONAL_ID = re.compile(r"FR-[1-9]\d*")
NON_FUNCTIONAL_ID = re.compile(r"NFR-[1-9]\d*")
ASSUMPTION_ID = re.compile(r"A-[1-9]\d*")

class _ArtifactModel(BaseModel):
    """Base for all artifact parts. Strips surrounding whitespace from strings,
    so a whitespace-only value fails min_length=1."""

    model_config = ConfigDict(str_strip_whitespace=True)


class Requirement(_ArtifactModel):
    id: str = Field(description="FR-n for functional, NFR-n for non-functional")
    statement: str = Field(min_length=1, description="One testable requirement sentence")
    source_excerpt: str = Field(
        min_length=1,
        description="Words copied exactly from the user's request that support this requirement",
    )


class Constraint(_ArtifactModel):
    statement: str = Field(min_length=1, description="A limit the user stated explicitly")
    source_excerpt: str = Field(
        min_length=1,
        description="Words copied exactly from the user's request that state this constraint",
    )


class Assumption(_ArtifactModel):
    id: str = Field(description="A-n")
    statement: str = Field(min_length=1)
    impact_if_wrong: str = Field(min_length=1)


class Ambiguity(_ArtifactModel):
    question: str = Field(min_length=1, description="A specific question for the user")
    why_it_matters: str = Field(min_length=1)


class AcceptanceCriterion(_ArtifactModel):
    requirement_id: str
    criterion: str = Field(min_length=1, description="An observable, testable condition")
        
class RequirementsArtifact(_ArtifactModel):
    summary: str = Field(min_length=1)

    functional_requirements: list[Requirement]
    non_functional_requirements: list[Requirement]
    constraints: list[Constraint]
    assumptions: list[Assumption]
    ambiguities: list[Ambiguity]
    acceptance_criteria: list[AcceptanceCriterion]

    @model_validator(mode="after")
    def _check_structure(self) -> "RequirementsArtifact":
        for req in self.functional_requirements:
            if not FUNCTIONAL_ID.fullmatch(req.id):
                raise ValueError(f"functional requirement id must look like FR-1, got {req.id!r}")
        for req in self.non_functional_requirements:
            if not NON_FUNCTIONAL_ID.fullmatch(req.id):
                raise ValueError(f"non-functional requirement id must look like NFR-1, got {req.id!r}")
        for item in self.assumptions:
            if not ASSUMPTION_ID.fullmatch(item.id):
                raise ValueError(f"assumption id must look like A-1, got {item.id!r}")

        req_ids = [r.id for r in self.functional_requirements + self.non_functional_requirements]
        if len(req_ids) != len(set(req_ids)):
            raise ValueError("requirement ids must be unique")
        assumption_ids = [a.id for a in self.assumptions]
        if len(assumption_ids) != len(set(assumption_ids)):
            raise ValueError("assumption ids must be unique")

        known = set(req_ids)
        for ac in self.acceptance_criteria:
            if ac.requirement_id not in known:
                raise ValueError(f"acceptance criterion references unknown requirement {ac.requirement_id!r}")
        covered = {ac.requirement_id for ac in self.acceptance_criteria}
        uncovered = sorted(known - covered)
        if uncovered:
            raise ValueError(f"requirements without acceptance criteria: {uncovered}")

        if not (req_ids or self.constraints or self.ambiguities):
            raise ValueError(
                "artifact must contain at least one requirement, constraint, or ambiguity"
            )
        return self


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _contains_exact_excerpt(source: str, excerpt: str) -> bool:
    """True if excerpt occurs in source as a complete phrase.

    Whitespace is normalized and matching is case-sensitive. Word boundaries
    are enforced, so "app" does not match inside "application".
    """
    normalized_excerpt = _normalize(excerpt)
    if not normalized_excerpt:
        return False
    pattern = rf"(?<!\w){re.escape(normalized_excerpt)}(?!\w)"
    return re.search(pattern, _normalize(source)) is not None


def verify_excerpts(artifact: RequirementsArtifact, request_text: str) -> list[str]:
    """Return labels for every excerpt that does not occur in the request.

    Requirements are labelled by id (e.g. "FR-1"). Constraints are labelled
    by position (e.g. "constraint 2").

    Source excerpts must come from AgentInput.task only. AgentInput.context is
    supplementary and is not a valid source for requirements or constraints.
    """
    invalid = [
        r.id
        for r in artifact.functional_requirements + artifact.non_functional_requirements
        if not _contains_exact_excerpt(request_text, r.source_excerpt)
    ]
    invalid += [
        f"constraint {i}"
        for i, c in enumerate(artifact.constraints, start=1)
        if not _contains_exact_excerpt(request_text, c.source_excerpt)
    ]
    return invalid


class RequirementsAnalyst(BaseAgent[RequirementsArtifact]):
    name = "requirements_analyst"
    artifact_model = RequirementsArtifact
    max_tokens = 2048
    system_prompt = (
        "You are a Requirements Analyst in a software development pipeline. "
        "Read the user's request and produce a structured requirements artifact.\n\n"
        "Rules:\n"
        "1. Record as a requirement or constraint only what the user explicitly stated. "
        "Each requirement and each constraint must include source_excerpt, copied word "
        "for word from the request.\n"
        "2. Anything you infer but the user did not state goes under assumptions, "
        "with impact_if_wrong.\n"
        "3. Anything unclear or missing goes under ambiguities as a specific question. "
        "Do not guess the answer.\n"
        "4. Do not choose technologies, architectures, or features the user did not ask for.\n"
        "5. For EVERY functional and non-functional requirement, "
        "create at least one acceptance criterion. Each criterion's "
        "requirement_id must exactly match the corresponding requirement's "
        "id. Do not leave any requirement without a criterion.\n"
        "6. Use FR-1, FR-2 for functional requirements, NFR-1 for non-functional "
        "requirements, and A-1 for assumptions.\n"
        "7. If the request contains no requirements, leave the requirement lists empty "
        "and put the missing information under ambiguities.\n"
        "8. Acceptance criteria must describe only observable outcomes "
        "directly supported by the corresponding requirement. Do not "
        "introduce additional UI interactions, confirmation steps, "
        "storage locations, permissions, or behaviors that the user "
        "did not specify. If a requirement cannot be made sufficiently "
        "precise, record the missing detail as an ambiguity.\n"
        "9. Before returning the artifact, check that every requirement ID "
        "appears in acceptance_criteria at least once. Ensure there are no "
        "acceptance criteria referencing nonexistent requirements.\n"
    )

    async def run(self, agent_input: AgentInput) -> AgentOutput[RequirementsArtifact]:
        """Run the agent, then reject artifacts whose excerpts are not in the request.

        Excerpts are checked against AgentInput.task only. AgentInput.context
        is not a valid source, so a requirement citing only context fails here.

        A fabricated excerpt turns a successful parse into a failed output, so
        callers only see artifacts whose traceability checks passed. A base
        failure is returned unchanged.
        """
        output = await super().run(agent_input)
        if not output.success or output.artifact is None:
            return output

        invalid = verify_excerpts(output.artifact, agent_input.task)
        if not invalid:
            return output

        return AgentOutput[RequirementsArtifact](
            agent_name=output.agent_name,
            success=False,
            artifact=None,
            raw_response=output.raw_response,
            provider=output.provider,
            model=output.model,
            validation_errors=[
                "source excerpt not found verbatim in request: " + ", ".join(invalid)
            ],
            latency_s=output.latency_s,
            input_tokens=output.input_tokens,
            output_tokens=output.output_tokens,
            finish_reason=output.finish_reason,
            request_id=output.request_id,
        )
