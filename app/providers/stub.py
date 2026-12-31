from __future__ import annotations

from app.providers.base import (
    BaseProvider,
    EmptyResponseError,
    Message,
    ProviderResponse,
)


class StubProvider(BaseProvider):
    """Returns scripted responses in order. Exceptions in the script are raised.

    Records the model and messages of every call. Offline only.
    """

    name = "stub"

    def __init__(self, script: list) -> None:
        self._script = list(script)
        self.calls: list[str] = []
        self.requests: list[list[Message]] = []

    async def generate(
        self,
        model: str,
        messages: list[Message],
        *,
        response_schema: dict | None = None,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> ProviderResponse:
        self.calls.append(model)
        self.requests.append(list(messages))
        if not self._script:
            raise AssertionError("stub provider has no scripted response left")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if not item.strip():
            raise EmptyResponseError(provider=self.name, message="empty text", model=model)
        return ProviderResponse(provider=self.name, model=model, text=item, latency_s=0.0)