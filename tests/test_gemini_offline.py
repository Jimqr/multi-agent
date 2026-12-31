import asyncio

import httpx
import pytest

from app.providers.base import (
    AuthError,
    EmptyResponseError,
    Message,
    ModelUnavailableError,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderTimeoutError,
    RateLimitError,
)
from app.providers.gemini import GeminiProvider
from app.providers.gemini import _inline_schema_refs
from app.providers.gemini import _strip_unsupported

MSG = [Message(role="user", content="hi")]


def test_property_named_title_is_kept():
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string", "title": "Title"}},
        "required": ["title"],
    }
    cleaned = _strip_unsupported(schema)
    assert "title" in cleaned["properties"]
    assert "title" not in cleaned["properties"]["title"]
    assert cleaned["required"] == ["title"]

def test_strip_unsupported_removes_additional_properties_recursively():
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "findings": {
                "type": "array",
                "items": {"type": "object", "additionalProperties": False,
                          "title": "Finding", "properties": {}},
            }
        },
    }
    cleaned = _strip_unsupported(schema)
    assert "additionalProperties" not in cleaned
    assert "additionalProperties" not in cleaned["properties"]["findings"]["items"]
    assert "title" not in cleaned["properties"]["findings"]["items"]

def test_schema_refs_are_inlined():
    schema = {
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"}
                },
                "required": ["name"],
            }
        },
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {"$ref": "#/$defs/Item"},
            }
        },
    }

    result = _inline_schema_refs(schema)

    assert "$defs" not in result
    assert "$ref" not in str(result)
    assert result["properties"]["items"]["items"]["type"] == "object"
    assert result["properties"]["items"]["items"]["properties"]["name"] == {
        "type": "string"
    }

    # Original schema must remain unchanged.
    assert "$defs" in schema
    
def make_provider(handler) -> GeminiProvider:
    return GeminiProvider("fake-key", transport=httpx.MockTransport(handler))


def run(handler, messages=MSG):
    return asyncio.run(make_provider(handler).generate("m", messages))


def test_normal_text_returns_response():
    def handler(request):
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "OK"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 1},
        })

    r = run(handler)
    assert r.text == "OK"
    assert r.finish_reason == "STOP"
    assert (r.input_tokens, r.output_tokens) == (4, 1)


def test_multiple_parts_are_concatenated():
    def handler(request):
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "Hel"}, {"text": "lo"}]}}]
        })

    assert run(handler).text == "Hello"


def test_empty_candidates_raises_empty():
    def handler(request):
        return httpx.Response(200, json={"candidates": []})

    with pytest.raises(EmptyResponseError):
        run(handler)


def test_blocked_prompt_reports_block_reason():
    def handler(request):
        return httpx.Response(200, json={
            "candidates": [],
            "promptFeedback": {"blockReason": "SAFETY"},
        })

    with pytest.raises(EmptyResponseError) as exc:
        run(handler)
    assert "block_reason=SAFETY" in str(exc.value)


@pytest.mark.parametrize("status, expected", [
    (400, ProviderHTTPError),
    (401, AuthError),
    (403, AuthError),
    (404, ModelUnavailableError),
    (500, ProviderHTTPError),
])
def test_http_errors_map_to_types(status, expected):
    def handler(request):
        return httpx.Response(status, json={"error": {"message": "nope"}})

    with pytest.raises(expected) as exc:
        run(handler)
    assert exc.value.status_code == status


def test_rate_limit_keeps_retry_after():
    def handler(request):
        return httpx.Response(429, headers={"retry-after": "7"},
                              json={"error": {"message": "slow down"}})

    with pytest.raises(RateLimitError) as exc:
        run(handler)
    assert exc.value.retry_after == 7.0


def test_non_dict_error_body_does_not_crash():
    def handler(request):
        return httpx.Response(500, json=["unexpected"])

    with pytest.raises(ProviderHTTPError):
        run(handler)


def test_malformed_nested_structure_is_reported_as_empty():
    def handler(request):
        return httpx.Response(200, json={"candidates": "not-a-list"})

    with pytest.raises(EmptyResponseError):
        run(handler)


def test_non_integer_usage_is_dropped_not_fatal():
    def handler(request):
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": "OK"}]}}],
            "usageMetadata": {"promptTokenCount": "many", "candidatesTokenCount": 3},
        })

    r = run(handler)
    assert r.input_tokens is None
    assert r.output_tokens == 3


def test_timeout_maps_to_provider_timeout():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ProviderTimeoutError):
        run(handler)


def test_connection_failure_maps_to_provider_connection_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ProviderConnectionError):
        run(handler)


def test_system_only_input_rejected_before_request():
    def handler(request):
        raise AssertionError("no request should be sent")

    with pytest.raises(ValueError):
        run(handler, [Message(role="system", content="x")])