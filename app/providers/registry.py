"""Provider registry.

Maps a provider name to a configured adapter. API keys and model
choices are read from the environment (.env via python-dotenv) in
this one place. Agents receive a BaseProvider from here and never
construct adapters themselves.

The model is not a constructor argument. It is chosen per request and
passed to BaseProvider.generate(); model_for() reports the configured
model so callers such as BaseAgent can pass it on.

The registry only builds and caches providers. Request execution,
retries and fallbacks belong to the provider and orchestration layers.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

from app.providers.base import BaseProvider
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.openrouter import OpenRouterProvider

ProviderFactory = Callable[..., BaseProvider]


class UnknownProviderError(KeyError):
    """Raised when a provider name is not registered."""


class ProviderNotConfiguredError(RuntimeError):
    """Raised when a provider is registered but its API key is missing."""


@dataclass(frozen=True)
class ProviderSpec:
    """How to build one provider from the environment."""

    name: str
    api_key_env: str
    model_env: str
    default_model: str
    factory: ProviderFactory


DEFAULT_SPECS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="gemini",
        api_key_env="GEMINI_API_KEY",
        model_env="GEMINI_MODEL",
        default_model="gemini-3.5-flash-lite",
        factory=GeminiProvider,
    ),
    ProviderSpec(
        name="groq",
        api_key_env="GROQ_API_KEY",
        model_env="GROQ_MODEL",
        default_model="openai/gpt-oss-20b",
        factory=GroqProvider,
    ),
    ProviderSpec(
        name="openrouter",
        api_key_env="OPENROUTER_API_KEY",
        model_env="OPENROUTER_MODEL",
        default_model="openrouter/free",
        factory=OpenRouterProvider,
    ),
)


class ProviderRegistry:
    """Holds configured providers, keyed by name.

    Providers are built lazily on first request and then cached, so a
    provider with no key set does not block the others from loading.
    """

    def __init__(
        self,
        specs: tuple[ProviderSpec, ...] = DEFAULT_SPECS,
        env: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        names = [spec.name for spec in specs]
        if len(names) != len(set(names)):
            counts = Counter(names)
            duplicates = sorted(name for name, count in counts.items() if count > 1)
            raise ValueError(
                f"Duplicate provider names in registry specs: {duplicates}"
            )

        self._specs = {spec.name: spec for spec in specs}
        self._env = env if env is not None else dict(os.environ)
        self._transport = transport
        self._cache: dict[str, BaseProvider] = {}

    def names(self) -> list[str]:
        """Names of all registered providers, sorted."""
        return sorted(self._specs)

    def model_for(self, name: str) -> str:
        """Configured model for a provider: the environment override if
        non-blank, otherwise the spec default."""
        spec = self._specs.get(name)
        if spec is None:
            raise UnknownProviderError(
                f"Unknown provider {name!r}. Registered: {self.names()}"
            )
        return self._env.get(spec.model_env, "").strip() or spec.default_model

    def get(self, name: str) -> BaseProvider:
        """Return the configured adapter for `name`, building it once."""
        if name in self._cache:
            return self._cache[name]

        spec = self._specs.get(name)
        if spec is None:
            raise UnknownProviderError(
                f"Unknown provider {name!r}. Registered: {self.names()}"
            )

        api_key = self._env.get(spec.api_key_env, "").strip()
        if not api_key:
            raise ProviderNotConfiguredError(
                f"{spec.api_key_env} is not set. Add it to .env."
            )

        kwargs: dict[str, object] = {"api_key": api_key}
        if self._transport is not None:
            kwargs["transport"] = self._transport

        provider = spec.factory(**kwargs)
        self._cache[name] = provider
        return provider

    def available(self) -> list[str]:
        """Names of providers whose API key is set, sorted."""
        return [
            name
            for name in self.names()
            if self._env.get(self._specs[name].api_key_env, "").strip()
        ]


def load_registry(env_file: str = ".env") -> ProviderRegistry:
    """Load .env without overriding existing environment variables,
    then return a registry built from the environment."""
    load_dotenv(env_file, override=False)
    return ProviderRegistry()
