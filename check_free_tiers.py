
import os
import time
import json

import httpx
from dotenv import load_dotenv

load_dotenv()

PROMPT = "Reply with exactly one word: OK"
TIMEOUT = 30.0


def parse_json(response: httpx.Response) -> dict:
    try:
        return response.json()
    except ValueError:
        return {}


def check_gemini() -> tuple[int, str]:
    model = os.environ["GEMINI_MODEL"]
    key = os.environ["GEMINI_API_KEY"]

    url = (
        f"https://generativelanguage.googleapis.com/"
        f"v1beta/models/{model}:generateContent"
    )

    body = {
        "contents": [
            {"parts": [{"text": PROMPT}]}
        ],
        "generationConfig": {
            "maxOutputTokens": 256
        },
    }

    response = httpx.post(
        url,
        json=body,
        headers={"x-goog-api-key": key},
        timeout=TIMEOUT,
    )

    data = parse_json(response)

    if not response.is_success:
        return response.status_code, data.get(
            "error", {}
        ).get("message", response.text)

    candidates = data.get("candidates", [])

    if not candidates:
        return response.status_code, (
            f"EMPTY_RESPONSE: {json.dumps(data)[:300]}"
        )

    candidate = candidates[0]
    parts = candidate.get("content", {}).get("parts", [])

    text = "".join(
        part.get("text", "")
        for part in parts
    )

    if not text.strip():
        return response.status_code, (
            f"EMPTY_RESPONSE: finish_reason="
            f"{candidate.get('finishReason')}"
        )

    return response.status_code, text


def check_openai_compatible(
    url: str,
    key_var: str,
    model_var: str,
    token_param: str = "max_tokens",
) -> tuple[int, str]:

    body = {
        "model": os.environ[model_var],
        "messages": [
            {"role": "user", "content": PROMPT}
        ],
        token_param: 256,
    }

    headers = {
        "Authorization": f"Bearer {os.environ[key_var]}",
        "Content-Type": "application/json",
    }

    response = httpx.post(
        url,
        json=body,
        headers=headers,
        timeout=TIMEOUT,
    )

    data = parse_json(response)

    if not response.is_success:
        error = data.get("error", {})
        message = (
            error.get("message", response.text)
            if isinstance(error, dict)
            else str(error)
        )
        
        metadata = (
            error.get("metadata", {})
            if isinstance(error, dict)
            else {}
        )

        raw = metadata.get("raw")

        if raw:
            message = f"{message} | {raw}"
    
        return response.status_code, message[:300]

    choices = data.get("choices", [])

    if not choices:
        return response.status_code, (
            f"EMPTY_RESPONSE: {json.dumps(data)[:300]}"
        )

    choice = choices[0]
    message = choice.get("message", {})
    content = message.get("content")

    if not isinstance(content, str) or not content.strip():
        return response.status_code, (
            f"EMPTY_RESPONSE: "
            f"finish_reason={choice.get('finish_reason')}, "
            f"reasoning={str(message.get('reasoning', ''))[:100]}"
        )

    return response.status_code, content


CHECKS = {
    "gemini": check_gemini,

    "groq": lambda: check_openai_compatible(
        "https://api.groq.com/openai/v1/chat/completions",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        token_param="max_completion_tokens",
    ),

    "openrouter": lambda: check_openai_compatible(
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODEL",
    ),
}


for name, check in CHECKS.items():
    start = time.perf_counter()

    try:
        status, output = check()
        elapsed = time.perf_counter() - start

        if status == 200 and output.startswith("EMPTY_RESPONSE"):
            state = "EMPTY_RESPONSE"
        elif 200 <= status < 300:
            state = "AVAILABLE"
        elif status == 429:
            state = "RATE_LIMITED"
        elif status in (401, 403):
            state = "AUTH_ERROR"
        elif status == 404:
            state = "MODEL_UNAVAILABLE"
        else:
            state = "API_ERROR"

        print(
            f"[{name}] {state} | "
            f"HTTP {status} | "
            f"{elapsed:.2f}s | "
            f"{output[:200]!r}"
        )

    except httpx.TimeoutException:
        print(f"[{name}] TIMEOUT")

    except httpx.RequestError as exc:
        print(f"[{name}] NETWORK_ERROR: {exc}")

    except KeyError as exc:
        print(f"[{name}] CONFIG_ERROR: Missing {exc}")

    except Exception as exc:
        print(f"[{name}] UNEXPECTED_ERROR: {exc}")
