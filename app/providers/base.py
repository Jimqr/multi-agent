
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import httpx
from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ProviderResponse(BaseModel):
    provider: str
    model: str
    text: str

    latency_s: float = Field(ge=0)

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)

    finish_reason: str | None = None
    request_id: str | None = None


class ProviderError(Exception):
    """Base class for all provider failures."""

    def __init__(
        self,
        provider: str,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
        model: str | None = None,
    ):
        super().__init__(f"[{provider}] {message}")

        self.provider = provider
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after
        self.model = model


class RateLimitError(ProviderError):
    """HTTP 429. Quota or upstream capacity exhausted."""


class AuthError(ProviderError):
    """HTTP 401/403. Bad key or no access."""


class ModelUnavailableError(ProviderError):
    """HTTP 404. Model ID wrong or no longer offered."""


class EmptyResponseError(ProviderError):
    """Request succeeded but produced no usable text."""


class ProviderHTTPError(ProviderError):
    """Any other non-success HTTP status."""


class ProviderTimeoutError(ProviderError):
    """Request exceeded its configured timeout."""


class ProviderConnectionError(ProviderError):
    """Network or connection failure."""


def classify_http_error(
    provider: str,
    response: httpx.Response,
    message: str,
    model: str | None = None,
) -> ProviderError:

    status = response.status_code
    retry_after = None

    if status == 429:
        header = response.headers.get("retry-after")

        if header is not None:
            try:
                retry_after = float(header)
            except ValueError:
                pass

    common = {
        "provider": provider,
        "message": message,
        "status_code": status,
        "retry_after": retry_after,
        "model": model,
    }

    if status == 429:
        return RateLimitError(**common)

    if status in (401, 403):
        return AuthError(**common)

    if status == 404:
        return ModelUnavailableError(**common)

    return ProviderHTTPError(**common)


class BaseProvider(ABC):
    """Common interface implemented by every provider adapter."""

    name: str

    @abstractmethod
    async def generate(
        self,
        model: str,
        messages: list[Message],
        *,
        response_schema: dict | None = None,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> ProviderResponse:
        """Generate a response using the selected model.

        Raises:
            ProviderError: On provider or generation failure.
            EmptyResponseError: If no usable text is returned.
        """
        raise NotImplementedError
