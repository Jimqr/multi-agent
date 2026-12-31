"""BaseAgent: one task in, one validated artifact out.

An agent receives a BaseProvider by injection and never constructs one.
Each concrete agent declares:
  - name:            identifier recorded in AgentOutput
  - system_prompt:   role and rules for the model
  - artifact_model:  Pydantic model the JSON response must validate against

Inheritance contract (enforced at class definition, not at run time):
  - A concrete agent must directly inherit BaseAgent[ConcreteModel], where
    ConcreteModel is a Pydantic BaseModel subclass. Any other parameter
    (Any, int, list[int], a TypeVar) is rejected.
  - artifact_model must be exactly that ConcreteModel.
  - A subclass of a concrete agent inherits its declaration and may keep the
    same artifact_model, but may not change it.
  - Inheriting from several BaseAgent-derived classes is allowed only if they
    all declare the same artifact model.
  - Generic intermediate agents and bare BaseAgent inheritance are unsupported.

Empty provider text is the provider adapter's responsibility (it raises
EmptyResponseError). BaseAgent does not re-check it.
"""

from __future__ import annotations

import json
from typing import ClassVar, Generic, TypeVar, get_args, get_origin

from pydantic import BaseModel, ValidationError

from app.agents.schemas import AgentInput, AgentOutput, ArtifactT
from app.providers.base import BaseProvider, Message, ProviderResponse


def _is_pydantic_model(obj: object) -> bool:
    """True only for Pydantic BaseModel subclasses. Never raises."""
    try:
        return isinstance(obj, type) and issubclass(obj, BaseModel)
    except TypeError:
        return False


def _direct_declaration(cls: type) -> object | None:
    """Return X if cls directly lists BaseAgent[X] among its bases, else None."""
    for base in cls.__dict__.get("__orig_bases__", ()):
        if get_origin(base) is BaseAgent:
            args = get_args(base)
            return args[0] if args else None
    return None


class BaseAgent(Generic[ArtifactT]):
    name: ClassVar[str]
    system_prompt: ClassVar[str]
    artifact_model: ClassVar[type[BaseModel]]
    _declared_artifact: ClassVar[type[BaseModel]]
    max_tokens: ClassVar[int] = 1024
    timeout: ClassVar[float] = 60.0

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)

        name = getattr(cls, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise TypeError(f"{cls.__name__}.name must be a non-empty string")

        prompt = getattr(cls, "system_prompt", None)
        if not isinstance(prompt, str) or not prompt.strip():
            raise TypeError(f"{cls.__name__}.system_prompt must be a non-empty string")

        model = getattr(cls, "artifact_model", None)
        if not _is_pydantic_model(model):
            raise TypeError(f"{cls.__name__}.artifact_model must be a Pydantic model class")

        own = _direct_declaration(cls)
        if own is not None:
            if isinstance(own, TypeVar):
                raise TypeError(
                    f"{cls.__name__} is generic over {own}; generic intermediate "
                    "agents are not supported. Parametrize with a concrete model."
                )
            if not _is_pydantic_model(own):
                raise TypeError(
                    f"{cls.__name__} must declare BaseAgent with a concrete Pydantic model"
                )
            cls._declared_artifact = own
        else:
            # Inherit the validated declaration from BaseAgent-derived parents.
            parents = [
                b for b in cls.__bases__
                if b is not BaseAgent and issubclass(b, BaseAgent)
            ]
            if not parents:
                raise TypeError(
                    f"{cls.__name__} must directly inherit from BaseAgent[<ArtifactModel>]"
                )
            declared_types = {parent._declared_artifact for parent in parents}
            if len(declared_types) != 1:
                raise TypeError(
                    f"{cls.__name__} inherits conflicting artifact declarations: "
                    f"{sorted(t.__name__ for t in declared_types)}"
                )
            cls._declared_artifact = declared_types.pop()

        declared = cls._declared_artifact
        if model is not declared:
            raise TypeError(
                f"{cls.__name__} declares BaseAgent[{declared.__name__}] "
                f"but artifact_model is {model.__name__}"
            )

    def __init__(self, provider: BaseProvider, model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        self._provider = provider
        self._model = model

    def build_messages(self, agent_input: AgentInput) -> list[Message]:
        schema = json.dumps(self.artifact_model.model_json_schema(), indent=2)
        system = (
            f"{self.system_prompt}\n\n"
            "Respond with only a JSON object that matches this JSON schema. "
            "No prose and no markdown code fences.\n\n"
            f"Schema:\n{schema}"
        )
        user = f"Task:\n{agent_input.task}"
        if agent_input.context:
            user += f"\n\nContext:\n{agent_input.context}"
        return [
            Message(role="system", content=system),
            Message(role="user", content=user),
        ]

    async def run(self, agent_input: AgentInput) -> AgentOutput[ArtifactT]:
        """Call the provider exactly once and validate its output.

        ProviderError subclasses (including EmptyResponseError) propagate unchanged.
        """
        response = await self._provider.generate(
            model=self._model,
            messages=self.build_messages(agent_input),
            response_schema=self.artifact_model.model_json_schema(),
            max_tokens=self.max_tokens,
            timeout=self.timeout,
        )
        return self.parse_response(response)

    def parse_response(self, response: ProviderResponse) -> AgentOutput[ArtifactT]:
        try:
            artifact = self.artifact_model.model_validate_json(response.text)
        except ValidationError as exc:
            errors = [
                f"{'.'.join(str(p) for p in e['loc']) or '(root)'}: {e['msg']}"
                for e in exc.errors(include_url=False)
            ]
            return self._output(response, success=False, errors=errors)
        return self._output(response, success=True, artifact=artifact)

    def _output(
        self,
        response: ProviderResponse,
        *,
        success: bool,
        artifact: BaseModel | None = None,
        errors: list[str] | None = None,
    ) -> AgentOutput[ArtifactT]:
        return AgentOutput[ArtifactT](
            agent_name=self.name,
            success=success,
            artifact=artifact,
            raw_response=response.text,
            provider=response.provider,
            model=response.model,
            validation_errors=errors or [],
            latency_s=response.latency_s,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            finish_reason=response.finish_reason,
            request_id=response.request_id,
        )
