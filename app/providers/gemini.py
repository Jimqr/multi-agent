# app/providers/gemini.py
from __future__ import annotations
import time
from typing import Any
import httpx

from app.providers.base import (
    BaseProvider,
    EmptyResponseError,
    Message,
    ProviderConnectionError,
    ProviderResponse,
    ProviderTimeoutError,
    classify_http_error,
)

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

def _token_count(value: object) -> int | None:
    """Return the value only if it is a non-negative integer."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None

def _inline_schema_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Expand local $defs/$ref references into inline schema objects.

    Returns a new schema without modifying the original.
    Supports Pydantic's #/$defs/Name references.
    """

    definitions = schema.get("$defs", {})

    def resolve(
        node: Any,
        active_refs: frozenset[str] = frozenset(),
    ) -> Any:
        if isinstance(node, list):
            return [resolve(item, active_refs) for item in node]

        if not isinstance(node, dict):
            return node

        ref = node.get("$ref")

        if ref is not None:
            prefix = "#/$defs/"

            if not isinstance(ref, str) or not ref.startswith(prefix):
                raise ValueError(f"Unsupported schema reference: {ref!r}")

            name = ref[len(prefix):].replace("~1", "/").replace("~0", "~")

            if name not in definitions:
                raise ValueError(f"Unknown schema definition: {name!r}")

            if ref in active_refs:
                raise ValueError(f"Recursive schema reference: {ref!r}")

            expanded = resolve(
                definitions[name],
                active_refs | {ref},
            )

            # Preserve any additional keywords alongside $ref.
            siblings = {
                key: resolve(value, active_refs)
                for key, value in node.items()
                if key != "$ref"
            }

            if isinstance(expanded, dict):
                return {**expanded, **siblings}

            if siblings:
                raise ValueError(
                    f"Cannot merge reference siblings into {type(expanded).__name__}"
                )

            return expanded

        return {
            key: resolve(value, active_refs)
            for key, value in node.items()
            if key != "$defs"
        }
        
    return resolve(schema)

class GeminiProvider(BaseProvider):
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._api_key = api_key
        self._transport = transport  # None in production; MockTransport in tests

    @staticmethod
    def _build_body(
        messages: list[Message],
        response_schema: dict | None,
        max_tokens: int,
    ) -> dict:
        system_parts = [
            {"text": m.content} for m in messages if m.role == "system"
        ]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]

        generation_config: dict = {"maxOutputTokens": max_tokens}
        if response_schema is not None:
            generation_config["responseMimeType"] = "application/json"
            generation_config["responseSchema"] = _strip_unsupported(
                _inline_schema_refs(response_schema)
            )
    
        body: dict = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        return body

    async def generate(
        self,
        model: str,
        messages: list[Message],
        *,
        response_schema: dict | None = None,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> ProviderResponse:
        if not any(m.role != "system" for m in messages):
            raise ValueError("At least one non-system message is required.")

        url = f"{BASE_URL}/{model}:generateContent"
        body = self._build_body(messages, response_schema, max_tokens)
        headers = {"x-goog-api-key": self._api_key}

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=timeout, transport=self._transport
            ) as client:
                response = await client.post(url, json=body, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(self.name, str(exc), model=model) from exc
        except httpx.RequestError as exc:
            raise ProviderConnectionError(self.name, str(exc), model=model) from exc
        latency = time.perf_counter() - start

        try:
            data = response.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}

        if not response.is_success:
            error_data = data.get("error")
            message = (
                error_data.get("message", response.text)
                if isinstance(error_data, dict)
                else response.text
            )
            raise classify_http_error(self.name, response, message, model=model)

        candidates = data.get("candidates")
        if not isinstance(candidates, list):
            candidates = []
        candidate = (
            candidates[0]
            if candidates and isinstance(candidates[0], dict)
            else {}
        )

        content = candidate.get("content")
        if not isinstance(content, dict):
            content = {}
        parts = content.get("parts")
        if not isinstance(parts, list):
            parts = []

        text = "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )

        if not text.strip():
            prompt_feedback = data.get("promptFeedback")
            if not isinstance(prompt_feedback, dict):
                prompt_feedback = {}
            raise EmptyResponseError(
                self.name,
                f"no text returned, finish_reason={candidate.get('finishReason')}, "
                f"block_reason={prompt_feedback.get('blockReason')}",
                status_code=response.status_code,
                model=model,
            )

        usage = data.get("usageMetadata")
        if not isinstance(usage, dict):
            usage = {}

        actual_model = data.get("modelVersion")
        if not isinstance(actual_model, str) or not actual_model:
            actual_model = model

        response_id = data.get("responseId")
        if not isinstance(response_id, str) or not response_id:
            response_id = response.headers.get("x-request-id")

        finish_reason = candidate.get("finishReason")

        return ProviderResponse(
            provider=self.name,
            model=actual_model,
            text=text,
            latency_s=latency,
            input_tokens=_token_count(usage.get("promptTokenCount")),
            output_tokens=_token_count(usage.get("candidatesTokenCount")),
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            request_id=response_id,
        )
        
_GEMINI_UNSUPPORTED_KEYS = frozenset({
    "additionalProperties",
    "title",
    "default",
    "$schema",
})


def _strip_unsupported(node):
    """Remove JSON Schema keywords that Gemini's response_schema rejects.

    Keys inside a "properties" map are field names, not keywords, so they
    are kept even when they match a keyword (for example a field named "title").
    """
    if isinstance(node, dict):
        cleaned = {}
        for key, value in node.items():
            if key == "properties" and isinstance(value, dict):
                cleaned[key] = {
                    name: _strip_unsupported(sub) for name, sub in value.items()
                }
            elif key in _GEMINI_UNSUPPORTED_KEYS:
                continue
            else:
                cleaned[key] = _strip_unsupported(value)
        return cleaned
    if isinstance(node, list):
        return [_strip_unsupported(v) for v in node]
    return node