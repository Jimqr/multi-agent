"""Offline tests for the provider registry. No API keys or network needed.

Run from the project root: pytest tests/test_registry.py -v
"""

import httpx
import pytest

from app.providers.registry import (
    ProviderNotConfiguredError,
    ProviderRegistry,
    ProviderSpec,
    UnknownProviderError,
)


class FakeProvider:
    """Records the kwargs the registry passed to the factory."""

    def __init__(self, api_key, transport=None):
        self.api_key = api_key
        self.transport = transport


def make_specs(*names):
    return tuple(
        ProviderSpec(
            name=n,
            api_key_env=f"{n.upper()}_API_KEY",
            model_env=f"{n.upper()}_MODEL",
            default_model=f"{n}-default",
            factory=FakeProvider,
        )
        for n in names
    )


# --- Names and availability ---

def test_names_sorted():
    reg = ProviderRegistry(make_specs("zeta", "alpha", "mid"), env={})
    assert reg.names() == ["alpha", "mid", "zeta"]


def test_available_only_lists_configured_providers():
    env = {"ALPHA_API_KEY": "k1", "MID_API_KEY": ""}
    reg = ProviderRegistry(make_specs("alpha", "mid", "zeta"), env=env)
    assert reg.available() == ["alpha"]


def test_default_provider_names():
    from app.providers.registry import DEFAULT_SPECS

    reg = ProviderRegistry(env={})
    assert reg.names() == ["gemini", "groq", "openrouter"]
    assert len(DEFAULT_SPECS) == 3


# --- Lookup and key validation ---

def test_unknown_provider_raises():
    reg = ProviderRegistry(make_specs("alpha"), env={})
    with pytest.raises(UnknownProviderError):
        reg.get("nope")


def test_missing_api_key_raises():
    reg = ProviderRegistry(make_specs("alpha"), env={})
    with pytest.raises(ProviderNotConfiguredError, match="ALPHA_API_KEY"):
        reg.get("alpha")


def test_whitespace_api_key_treated_as_missing():
    reg = ProviderRegistry(make_specs("alpha"), env={"ALPHA_API_KEY": "   "})
    with pytest.raises(ProviderNotConfiguredError):
        reg.get("alpha")
    assert reg.available() == []


def test_failed_build_is_not_cached():
    reg = ProviderRegistry(make_specs("alpha"), env={})
    with pytest.raises(ProviderNotConfiguredError):
        reg.get("alpha")
    reg._env["ALPHA_API_KEY"] = "k"
    assert reg.get("alpha").api_key == "k"


# --- Caching and injection ---

def test_provider_cached_returns_same_instance():
    reg = ProviderRegistry(make_specs("alpha"), env={"ALPHA_API_KEY": "k"})
    assert reg.get("alpha") is reg.get("alpha")


def test_factory_receives_transport_when_given():
    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    reg = ProviderRegistry(
        make_specs("alpha"), env={"ALPHA_API_KEY": "k"}, transport=transport
    )
    assert reg.get("alpha").transport is transport


def test_factory_omits_transport_when_not_given():
    reg = ProviderRegistry(make_specs("alpha"), env={"ALPHA_API_KEY": "k"})
    assert reg.get("alpha").transport is None


def test_transport_lifecycle_not_owned_by_registry():
    # The registry never closes the transport it hands out; closing is the
    # adapter's or the test's responsibility.
    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    reg = ProviderRegistry(make_specs("alpha"), env={"ALPHA_API_KEY": "k"}, transport=transport)
    reg.get("alpha")
    assert not hasattr(reg, "close")


# --- Duplicate specs ---

def test_duplicate_provider_names_rejected():
    specs = make_specs("alpha") + make_specs("alpha")
    with pytest.raises(ValueError, match="alpha"):
        ProviderRegistry(specs, env={})


# --- Model selection ---

def test_default_model_used_when_no_override():
    reg = ProviderRegistry(make_specs("alpha"), env={"ALPHA_API_KEY": "k"})
    assert reg.model_for("alpha") == "alpha-default"


def test_custom_model_from_environment():
    env = {"ALPHA_API_KEY": "k", "ALPHA_MODEL": "  custom-model  "}
    reg = ProviderRegistry(make_specs("alpha"), env=env)
    assert reg.model_for("alpha") == "custom-model"


def test_blank_model_override_falls_back_to_default():
    env = {"ALPHA_API_KEY": "k", "ALPHA_MODEL": "   "}
    reg = ProviderRegistry(make_specs("alpha"), env=env)
    assert reg.model_for("alpha") == "alpha-default"


def test_model_for_does_not_require_api_key():
    reg = ProviderRegistry(make_specs("alpha"), env={})
    assert reg.model_for("alpha") == "alpha-default"


def test_model_for_unknown_provider_raises():
    reg = ProviderRegistry(make_specs("alpha"), env={})
    with pytest.raises(UnknownProviderError):
        reg.model_for("nope")
