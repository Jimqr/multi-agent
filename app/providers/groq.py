# app/providers/groq.py
from __future__ import annotations

import time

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

BASE_URL = "https://api.groq.com/openai/v1/chat/completions"


def _token_count(value: object) -> int | None:
    """Return the value only if it is a non-negative integer."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


class GroqProvider(BaseProvider):
    name = "groq"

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
            "max_completion_tokens": max_tokens,
        }
        if response_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": response_schema},
            }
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


        if not response.is_success:
            error_data = data.get("error")
            message = (
                error_data.get("message")
                if isinstance(error_data, dict)
                else None
            )
            if not isinstance(message, str) or not message:
                message = response.text
            raise classify_http_error(self.name, response, message, model=model)
            
        choices = data.get("choices")
        if not isinstance(choices, list):
            choices = []
        choice = choices[0] if choices and isinstance(choices[0], dict) else {}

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