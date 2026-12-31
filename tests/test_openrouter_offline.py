import asyncio
import json

import httpx
import pytest

from app.providers.base import (
    EmptyResponseError,
    Message,
    ProviderConnectionError,
    ProviderHTTPError,
    ProviderTimeoutError,
    RateLimitError,
)
from app.providers.openrouter import OpenRouterProvider

MSG = [Message(role="user", content="hi")]


def run(handler, messages=MSG):
    provider = OpenRouterProvider("fake-key", transport=httpx.MockTransport(handler))
    return asyncio.run(provider.generate("openrouter/free", messages))


def test_normal_text_returns_actual_upstream_model():
    def handler(request):
        return httpx.Response(200, json={
            "id": "gen_1",
            "model": "google/gemma-4-26b-a4b-it:free",
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        })

    r = run(handler)
    assert r.text == "OK"
    assert r.model == "google/gemma-4-26b-a4b-it:free"
    assert (r.input_tokens, r.output_tokens) == (5, 1)
    assert r.request_id == "gen_1"


def test_system_message_stays_in_messages_list():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    run(handler, [
        Message(role="system", content="be brief"),
        Message(role="user", content="hi"),
    ])
    assert [m["role"] for m in seen["body"]["messages"]] == ["system", "user"]
    assert seen["body"]["max_tokens"] == 1024


def test_rate_limit_includes_upstream_detail_and_retry_after():
    def handler(request):
        return httpx.Response(
            429,
            headers={"retry-after": "4"},
            json={"error": {
                "message": "Provider returned error",
                "code": 429,
                "metadata": {"raw": "z-ai/glm-5.3:free is temporarily rate-limited"},
            }},
        )

    with pytest.raises(RateLimitError) as exc:
        run(handler)
    assert "z-ai/glm-5.3:free" in exc.value.message
    assert exc.value.retry_after == 4.0


def test_top_level_error_on_200_is_classified_by_its_code():
    def handler(request):
        return httpx.Response(200, json={
            "error": {"message": "upstream failed", "code": 502}
        })

    with pytest.raises(ProviderHTTPError) as exc:
        run(handler)
    assert exc.value.status_code == 502
    assert "upstream failed" in exc.value.message


def test_embedded_429_on_200_becomes_rate_limit_error():
    def handler(request):
        return httpx.Response(200, json={
            "error": {"message": "busy", "code": 429,
                      "metadata": {"raw": "model is rate-limited"}}
        })

    with pytest.raises(RateLimitError) as exc:
        run(handler)
    assert "model is rate-limited" in exc.value.message


def test_choice_error_with_partial_content_is_not_returned_as_success():
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{
                "message": {"content": "partial output..."},
                "finish_reason": "error",
                "error": {"code": 502, "message": "Provider disconnected mid-stream"},
            }]
        })

    with pytest.raises(ProviderHTTPError) as exc:
        run(handler)
    assert "Provider disconnected mid-stream" in exc.value.message

def test_empty_content_raises_with_finish_reason():
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": ""}, "finish_reason": "length"}]
        })

    with pytest.raises(EmptyResponseError) as exc:
        run(handler)
    assert "finish_reason=length" in str(exc.value)


def test_malformed_choices_is_reported_as_empty():
    def handler(request):
        return httpx.Response(200, json={"choices": "nope"})

    with pytest.raises(EmptyResponseError):
        run(handler)


def test_non_integer_usage_is_dropped():
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": True, "completion_tokens": 2},
        })

    r = run(handler)
    assert r.input_tokens is None
    assert r.output_tokens == 2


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