# test_gemini_live.py
import asyncio
import json
import os

from dotenv import load_dotenv

from app.providers.base import Message
from app.providers.gemini import GeminiProvider
import pytest

pytestmark = pytest.mark.live
load_dotenv()
MODEL = os.environ.get["GEMINI_MODEL"]
provider = GeminiProvider(os.environ["GEMINI_API_KEY"])


async def normal():
    r = await provider.generate(MODEL, [
        Message(role="system", content="Answer in one word."),
        Message(role="user", content="Reply with exactly: OK"),
    ])
    print("normal:", r.text, f"{r.latency_s:.2f}s", r.input_tokens, r.output_tokens)


async def structured():
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
    }
    r = await provider.generate(
        MODEL,
        [Message(role="user", content='Return {"ok": true}.')],
        response_schema=schema,
        max_tokens=256,
    )
    print("structured:", json.loads(r.text))


async def truncated():
    try:
        r = await provider.generate(
            MODEL,
            [Message(role="user", content="Write a long essay.")],
            max_tokens=1,
        )
        print("truncated: returned text", repr(r.text), r.finish_reason)
    except Exception as exc:
        print("truncated:", type(exc).__name__, exc)


async def main():
    await normal()
    await structured()
    await truncated()


asyncio.run(main())