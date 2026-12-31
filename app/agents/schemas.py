"""Input and output contracts for agents.

Provider errors (ProviderError and subclasses, including EmptyResponseError)
are NOT captured here. They propagate out of BaseAgent.run() so the
orchestrator and quota manager can retry, back off, or switch providers.
AgentOutput only describes what happened after a provider returned text:
either the artifact validated, or it did not and the reasons are recorded.
"""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

ArtifactT = TypeVar("ArtifactT", bound=BaseModel)


class AgentInput(BaseModel):
    """Everything an agent needs to attempt one task.

    The model is frozen, which prevents attribute reassignment. It is NOT
    deeply immutable: `metadata` is a plain dict and can still be mutated
    in place. Treat it as read-only by convention.
    """

    model_config = ConfigDict(frozen=True)

    task: str = Field(min_length=1)
    context: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentOutput(BaseModel, Generic[ArtifactT]):
    """Standardized result of one agent run that reached a provider.

    success=True  -> artifact is set, validation_errors is empty.
    success=False -> artifact is None, validation_errors explains why.
    raw_response always holds the provider's text, for debugging and audit.
    finish_reason and request_id are copied from the ProviderResponse for tracing.
    """

    agent_name: str
    success: bool
    artifact: ArtifactT | None = None
    raw_response: str
    provider: str
    model: str
    validation_errors: list[str] = Field(default_factory=list)
    latency_s: float = Field(ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    finish_reason: str | None = None
    request_id: str | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> "AgentOutput[ArtifactT]":
        if self.success:
            if self.artifact is None:
                raise ValueError("success=True requires an artifact")
            if self.validation_errors:
                raise ValueError("success=True must not carry validation_errors")
        else:
            if self.artifact is not None:
                raise ValueError("success=False must not carry an artifact")
            if not self.validation_errors:
                raise ValueError("success=False requires validation_errors")
        return self
