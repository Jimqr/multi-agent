"""Offline tests for BaseAgent, AgentInput and AgentOutput.

Uses a fake provider. No API keys or network needed.
Run from the project root: pytest tests/test_agent_base.py -v
"""

import asyncio

import pytest
from pydantic import BaseModel, ValidationError

from app.agents import AgentInput, AgentOutput, BaseAgent
from app.providers.base import (
    BaseProvider,
    EmptyResponseError,
    ProviderResponse,
)


class Artifact(BaseModel):
    summary: str
    score: int


class Other(BaseModel):
    value: int


class RateLimitError(Exception):
    pass


class FakeProvider(BaseProvider):
    def __init__(self, text="", *, raises=None):
        self.text = text
        self.raises = raises
        self.calls = []

    async def generate(self, model, messages, *, response_schema=None,
                       max_tokens=1024, timeout=60.0):
        self.calls.append(dict(model=model, messages=messages,
                               response_schema=response_schema,
                               max_tokens=max_tokens, timeout=timeout))
        if self.raises:
            raise self.raises
        return ProviderResponse(
            provider="fake", model="fake-model", text=self.text,
            latency_s=0.25, input_tokens=10, output_tokens=5,
            finish_reason="stop", request_id="req-1",
        )


class DemoAgent(BaseAgent[Artifact]):
    name = "demo"
    system_prompt = "You are a demo agent."
    artifact_model = Artifact


def run(coro):
    return asyncio.run(coro)


# --- AgentInput ---

def test_input_rejects_empty_task():
    with pytest.raises(ValidationError):
        AgentInput(task="")


def test_input_is_frozen():
    inp = AgentInput(task="x")
    with pytest.raises(ValidationError):
        inp.task = "y"


# --- AgentOutput consistency and constraints ---

def _base_kwargs(**over):
    kw = dict(agent_name="demo", raw_response="", provider="p", model="m",
              latency_s=0.0)
    kw.update(over)
    return kw


def test_output_success_requires_artifact():
    with pytest.raises(ValidationError):
        AgentOutput[Artifact](**_base_kwargs(success=True))


def test_output_failure_requires_errors():
    with pytest.raises(ValidationError):
        AgentOutput[Artifact](**_base_kwargs(success=False))


def test_output_failure_must_not_carry_artifact():
    with pytest.raises(ValidationError):
        AgentOutput[Artifact](**_base_kwargs(
            success=False, validation_errors=["x"],
            artifact=Artifact(summary="s", score=1)))


def test_output_rejects_negative_latency():
    with pytest.raises(ValidationError):
        AgentOutput[Artifact](**_base_kwargs(success=False,
                                             validation_errors=["x"],
                                             latency_s=-1))


def test_output_rejects_negative_input_tokens():
    with pytest.raises(ValidationError):
        AgentOutput[Artifact](**_base_kwargs(success=False,
                                             validation_errors=["x"],
                                             input_tokens=-1))


def test_output_rejects_negative_output_tokens():
    with pytest.raises(ValidationError):
        AgentOutput[Artifact](**_base_kwargs(success=False,
                                             validation_errors=["x"],
                                             output_tokens=-1))


# --- Agent configuration validation ---

def test_empty_name_rejected():
    with pytest.raises(TypeError, match="name"):
        class Bad(BaseAgent[Artifact]):
            name = "  "
            system_prompt = "p"
            artifact_model = Artifact


def test_empty_system_prompt_rejected():
    with pytest.raises(TypeError, match="system_prompt"):
        class Bad(BaseAgent[Artifact]):
            name = "bad"
            system_prompt = ""
            artifact_model = Artifact


def test_non_pydantic_artifact_model_rejected():
    with pytest.raises(TypeError, match="Pydantic"):
        class Bad(BaseAgent[Artifact]):
            name = "bad"
            system_prompt = "p"
            artifact_model = dict


def test_wrong_artifact_model_rejected_at_class_definition():
    with pytest.raises(TypeError, match="declares BaseAgent"):
        class Bad(BaseAgent[Artifact]):
            name = "bad"
            system_prompt = "p"
            artifact_model = Other


def test_empty_model_name_rejected():
    with pytest.raises(ValueError, match="model"):
        DemoAgent(FakeProvider(), model="   ")


# --- Prompt construction ---

def test_messages_contain_prompt_schema_and_task():
    agent = DemoAgent(FakeProvider(), model="m")
    msgs = agent.build_messages(AgentInput(task="Do it", context="Background"))
    assert [m.role for m in msgs] == ["system", "user"]
    assert "You are a demo agent." in msgs[0].content
    assert '"summary"' in msgs[0].content
    assert "Task:\nDo it" in msgs[1].content
    assert "Context:\nBackground" in msgs[1].content


def test_messages_omit_context_section_when_empty():
    agent = DemoAgent(FakeProvider(), model="m")
    msgs = agent.build_messages(AgentInput(task="Do it"))
    assert "Context:" not in msgs[1].content


# --- Provider invocation ---

def test_provider_receives_expected_arguments():
    provider = FakeProvider('{"summary": "ok", "score": 1}')
    agent = DemoAgent(provider, model="gemini-x")
    run(agent.run(AgentInput(task="t")))
    call = provider.calls[0]
    assert call["model"] == "gemini-x"
    assert call["max_tokens"] == DemoAgent.max_tokens
    assert call["timeout"] == DemoAgent.timeout
    assert call["response_schema"] == Artifact.model_json_schema()
    assert [m.role for m in call["messages"]] == ["system", "user"]


def test_provider_called_exactly_once_per_run():
    provider = FakeProvider('{"summary": "ok", "score": 1}')
    run(DemoAgent(provider, model="m").run(AgentInput(task="t")))
    assert len(provider.calls) == 1


def test_fake_provider_satisfies_base_provider_contract():
    assert isinstance(FakeProvider(), BaseProvider)


# --- Successful parsing and metadata propagation ---

def test_valid_response_produces_artifact_and_metadata():
    provider = FakeProvider('{"summary": "ok", "score": 7}')
    out = run(DemoAgent(provider, model="m").run(AgentInput(task="t")))
    assert out.success is True
    assert out.artifact == Artifact(summary="ok", score=7)
    assert out.validation_errors == []
    assert out.agent_name == "demo"
    assert out.provider == "fake"
    assert out.model == "fake-model"
    assert out.latency_s == 0.25
    assert out.input_tokens == 10
    assert out.output_tokens == 5
    assert out.finish_reason == "stop"
    assert out.request_id == "req-1"
    assert out.raw_response == '{"summary": "ok", "score": 7}'


def test_consecutive_runs_do_not_share_state():
    provider = FakeProvider('{"summary": "a", "score": 1}')
    agent = DemoAgent(provider, model="m")
    first = run(agent.run(AgentInput(task="t1")))
    provider.text = '{"summary": "b", "score": 2}'
    second = run(agent.run(AgentInput(task="t2")))
    assert first.artifact == Artifact(summary="a", score=1)
    assert second.artifact == Artifact(summary="b", score=2)
    assert first.raw_response != second.raw_response


# --- Invalid responses ---

def test_schema_mismatch_records_validation_errors():
    provider = FakeProvider('{"summary": "ok", "score": "not-a-number"}')
    out = run(DemoAgent(provider, model="m").run(AgentInput(task="t")))
    assert out.success is False
    assert out.artifact is None
    assert any("score" in e for e in out.validation_errors)
    assert out.raw_response == '{"summary": "ok", "score": "not-a-number"}'
    assert out.provider == "fake"


def test_non_json_text_records_validation_error():
    out = run(DemoAgent(FakeProvider("Sure! Here you go."), model="m")
              .run(AgentInput(task="t")))
    assert out.success is False
    assert out.validation_errors


def test_missing_field_reported_by_location():
    out = run(DemoAgent(FakeProvider('{"summary": "ok"}'), model="m")
              .run(AgentInput(task="t")))
    assert out.success is False
    assert any(e.startswith("score:") for e in out.validation_errors)


# --- Provider exceptions propagate ---

def test_empty_response_error_propagates():
    err = EmptyResponseError(
    provider="test",
    message="Provider returned empty text",
)
    agent = DemoAgent(FakeProvider(raises=err), model="m")
    with pytest.raises(EmptyResponseError) as info:
        run(agent.run(AgentInput(task="t")))
    assert info.value is err


def test_provider_exception_propagates_unchanged():
    err = RateLimitError("429")
    agent = DemoAgent(FakeProvider(raises=err), model="m")
    with pytest.raises(RateLimitError) as info:
        run(agent.run(AgentInput(task="t")))
    assert info.value is err


# --- Inheritance rules for the artifact declaration ---

def test_subclass_of_concrete_agent_inherits_declaration():
    class Child(DemoAgent):
        name = "child"

    assert Child.artifact_model is Artifact


def test_raw_base_without_parametrization_rejected():
    with pytest.raises(TypeError, match="must directly inherit"):
        class Raw(BaseAgent):
            name = "raw"
            system_prompt = "p"
            artifact_model = Artifact


def test_generic_intermediate_agent_rejected():
    from typing import Generic, TypeVar

    T = TypeVar("T", bound=BaseModel)
    with pytest.raises(TypeError, match="generic intermediate"):
        class Mid(BaseAgent[T], Generic[T]):
            name = "mid"
            system_prompt = "p"
            artifact_model = Artifact


def test_subclass_with_mismatched_model_rejected():
    with pytest.raises(TypeError, match="declares BaseAgent"):
        class Child(DemoAgent):
            name = "child"
            artifact_model = Other



# --- Declaration validation edge cases ---

from typing import Any


@pytest.mark.parametrize("bad", [Any, int, list[int]])
def test_non_model_parameter_rejected_with_type_error(bad):
    with pytest.raises(TypeError, match="concrete Pydantic model"):
        class Bad(BaseAgent[bad]):
            name = "bad"
            system_prompt = "p"
            artifact_model = Artifact


class ArtifactA(BaseModel):
    a: int


class ArtifactB(BaseModel):
    b: int


def test_multiple_parents_with_same_declaration_accepted():
    class P1(BaseAgent[Artifact]):
        name = "p1"
        system_prompt = "p"
        artifact_model = Artifact

    class P2(BaseAgent[Artifact]):
        name = "p2"
        system_prompt = "p"
        artifact_model = Artifact

    class Combined(P1, P2):
        name = "combined"

    assert Combined.artifact_model is Artifact


def test_multiple_parents_with_conflicting_declarations_rejected():
    class PA(BaseAgent[ArtifactA]):
        name = "pa"
        system_prompt = "p"
        artifact_model = ArtifactA

    class PB(BaseAgent[ArtifactB]):
        name = "pb"
        system_prompt = "p"
        artifact_model = ArtifactB

    with pytest.raises(TypeError, match="conflicting artifact declarations"):
        class Combined(PA, PB):
            name = "combined"
