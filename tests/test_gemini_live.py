import json
import os

import pytest
from dotenv import load_dotenv

from app.providers.base import Message
from app.providers.gemini import GeminiProvider


pytestmark = pytest.mark.live


@pytest.fixture
def provider():
    load_dotenv()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        pytest.skip("GEMINI_API_KEY is not configured")

    return GeminiProvider(api_key)


@pytest.fixture
def model():
    load_dotenv()

    value = os.environ.get("GEMINI_MODEL")
    if not value:
        pytest.skip("GEMINI_MODEL is not configured")

    return value


@pytest.mark.asyncio
async def test_normal_generation(provider, model):
    response = await provider.generate(
        model,
        [
            Message(role="system", content="Answer in one word."),
            Message(role="user", content="Reply with exactly: OK"),
        ],
    )

    print(
        "normal:",
        response.text,
        f"{response.latency_s:.2f}s",
        response.input_tokens,
        response.output_tokens,
    )

    assert response.text.strip()


@pytest.mark.asyncio
async def test_structured_generation(provider, model):
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }

    response = await provider.generate(
        model,
        [Message(role="user", content='Return {"ok": true}.')],
        response_schema=schema,
        max_tokens=256,
    )

    result = json.loads(response.text)
    assert isinstance(result["ok"], bool)


@pytest.mark.asyncio
async def test_truncated_generation(provider, model):
    try:
        response = await provider.generate(
            model,
            [Message(role="user", content="Write a long essay.")],
            max_tokens=1,
        )

        print("truncated:", repr(response.text), response.finish_reason)

    except Exception as exc:
        print("truncated:", type(exc).__name__, exc)