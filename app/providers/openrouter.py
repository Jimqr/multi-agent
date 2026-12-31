# app/providers/openrouter.py
from __future__ import annotations

import time

import httpx

from app.providers.base import (
    BaseProvider,
    EmptyResponseError,
    Message,
    ProviderConnectionError,
    ProviderError,
    ProviderResponse,
    ProviderTimeoutError,
    classify_http_error,
)

BASE_URL = "https://openrouter.ai/api/v1/chat/completions"


def _token_count(value: object) -> int | None:
    """Return the value only if it is a non-negative integer."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _format_error(error: dict, fallback: str) -> str:
    """Build a readable message, including the upstream detail when present."""
    message = error.get("message")
    if not isinstance(message, str) or not message:
        message = fallback

    metadata = error.get("metadata")
    if isinstance(metadata, dict):
        raw = metadata.get("raw")
        if isinstance(raw, str) and raw:
            message = f"{message} | upstream: {raw}"

    return message


def _embedded_status(error: dict, default: int) -> int:
    """Use the error's own HTTP-style code when it is a valid error status."""
    code = error.get("code")
    if isinstance(code, int) and not isinstance(code, bool) and 400 <= code <= 599:
        return code
    return default


class OpenRouterProvider(BaseProvider):
    name = "openrouter"

    def __init__(
        self,
        api_key: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._api_key = api_key
        self._transport = transport  # None in production; MockTransport in tests

    @staticmethod
    def _build_body(
        model: str,
        messages: list[Message],
        response_schema: dict | None,
        max_tokens: int,
    ) -> dict:
        body: dict = {
            "model": model,
            "messages": [
                {"role": m.role, "content": m.content} for m in messages
            ],
            "max_tokens": max_tokens,
        }
        if response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": response_schema},
            }
        return body

    def _embedded_error(self, status: int, message: str, model: str) -> ProviderError:
        """Classify an error reported inside a response body."""
        return classify_http_error(
            self.name, httpx.Response(status), message, model=model
        )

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

        body = self._build_body(model, messages, response_schema, max_tokens)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        start = time.perf_counter()
        try:
            async with httpx.AsyncClient(
                timeout=timeout, transport=self._transport
            ) as client:
                response = await client.post(BASE_URL, json=body, headers=headers)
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

        # 1. HTTP-level failures.
        if not response.is_success:
            error = data.get("error")
            error = error if isinstance(error, dict) else {}
            message = _format_error(error, response.text)
            raise classify_http_error(self.name, response, message, model=model)

        # 2. HTTP 200 carrying a top-level error envelope.
        top_error = data.get("error")
        if isinstance(top_error, dict):
            raise self._embedded_error(
                _embedded_status(top_error, 502),
                _format_error(top_error, "provider returned an error"),
                model,
            )

        # 3. Choice-level errors, checked before any content is read so that
        #    partial output from a failed generation is never returned.
        choices = data.get("choices")
        if not isinstance(choices, list):
            choices = []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}

        choice_error = choice.get("error")
        if isinstance(choice_error, dict) or choice.get("finish_reason") == "error":
            error = choice_error if isinstance(choice_error, dict) else {}
            raise self._embedded_error(
                _embedded_status(error, 502),
                _format_error(error, "generation failed mid-response"),
                model,
            )

        # 4. Content extraction.
        message_obj = choice.get("message")
        if not isinstance(message_obj, dict):
            message_obj = {}

        content = message_obj.get("content")
        text = content if isinstance(content, str) else ""

        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str):
            finish_reason = None

        if not text.strip():
            raise EmptyResponseError(
                self.name,
                f"no text returned, finish_reason={finish_reason}",
                status_code=response.status_code,
                model=model,
            )

        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}

        # openrouter/free routes each request to an upstream model, so this
        # field is the best available record of which model answered.
        actual_model = data.get("model")
        if not isinstance(actual_model, str) or not actual_model:
            actual_model = model

        response_id = data.get("id")
        if not isinstance(response_id, str) or not response_id:
            response_id = response.headers.get("x-request-id")

        return ProviderResponse(
            provider=self.name,
            model=actual_model,
            text=text,
            latency_s=latency,
            input_tokens=_token_count(usage.get("prompt_tokens")),
            output_tokens=_token_count(usage.get("completion_tokens")),
            finish_reason=finish_reason,
            request_id=response_id,
        )