import httpx
from app.providers.base import (
    classify_http_error, RateLimitError, AuthError,
    ModelUnavailableError, ProviderHTTPError,
)

cases = {429: RateLimitError, 401: AuthError, 403: AuthError,
         404: ModelUnavailableError, 500: ProviderHTTPError}

for status, expected in cases.items():
    resp = httpx.Response(status, headers={"retry-after": "5"})
    err = classify_http_error("test", resp, "msg", model="m")
    assert isinstance(err, expected), (status, type(err))
    assert err.status_code == status
    if status == 429:
        assert err.retry_after == 5.0


print("classify_http_error OK")