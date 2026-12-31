import asyncio

import httpx
import pytest

from app.providers.base import (
    AuthError,
    EmptyResponseError,
    Message,
    ProviderConnectionError,
    ProviderTimeoutError,
    RateLimitError,
)
from app.providers.groq import GroqProvider

MSG = [Message(role="user", content="hi")]

def test_system_message_stays_in_messages_list():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    run(handler, [
        Message(role="system", content="be brief"),
        Message(role="user", content="hi"),
    ])
    roles = [m["role"] for m in seen["body"]["messages"]]
    assert roles == ["system", "user"]

def run(handler, messages=MSG):
    provider = GroqProvider("fake-key", transport=httpx.MockTransport(handler))
    return asyncio.run(provider.generate("m", messages))


def test_normal_text_returns_response():
    def handler(request):
        return httpx.Response(200, json={
            "id": "req_1",
            "model": "openai/gpt-oss-20b",
            "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
        })

    r = run(handler)
    assert r.text == "OK"
    assert r.model == "openai/gpt-oss-20b"
    assert r.finish_reason == "stop"
    assert (r.input_tokens, r.output_tokens) == (5, 1)
    assert r.request_id == "req_1"


def test_system_message_stays_in_messages_list():
    seen = {}

    def handler(request):
        seen["body"] = request.read()
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "OK"}}]
        })

    run(handler, [
        Message(role="system", content="be brief"),
        Message(role="user", content="hi"),
    ])
    assert b'"role":"system"' in seen["body"] or b'"role": "system"' in seen["body"]


def test_empty_content_raises_with_finish_reason():
    def handler(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": None}, "finish_reason": "length"}]
        })

    with pytest.raises(EmptyResponseError) as exc:
        run(handler)
    assert "finish_reason=length" in str(exc.value)


def test_malformed_choices_is_reported_as_empty():
    def handler(request):
        return httpx.Response(200, json={"choices": "nope"})

    with pytest.raises(EmptyResponseError):
        run(handler)


def test_rate_limit_keeps_retry_after():
    def handler(request):
        return httpx.Response(429, headers={"retry-after": "3"},
                              json={"error": {"message": "slow down"}})

    with pytest.raises(RateLimitError) as exc:
        run(handler)
    assert exc.value.retry_after == 3.0


def test_auth_error():
    def handler(request):
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    with pytest.raises(AuthError):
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