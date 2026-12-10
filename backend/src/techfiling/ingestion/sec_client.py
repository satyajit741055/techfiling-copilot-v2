"""HTTP client for SEC EDGAR: identifies itself, stays under the rate limit, retries politely."""

from __future__ import annotations

import random
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Any, Self

import httpx

RETRYABLE_STATUS = {429, 500, 502, 503, 504}
MAX_BACKOFF_SECONDS = 30.0


def backoff_seconds(attempt: int) -> float:
    return min(2.0**attempt, MAX_BACKOFF_SECONDS) + random.uniform(0, 1)


def retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    if value.strip().isdigit():
        return float(value)
    try:
        return max(
            0.0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        )
    except (TypeError, ValueError):
        return None


class SecClient:
    def __init__(
        self,
        user_agent: str,
        max_requests_per_second: float,
        max_retries: int = 3,
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            headers={"User-Agent": user_agent},
            timeout=timeout_seconds,
            follow_redirects=True,
            transport=transport,
        )
        self._min_interval = 1.0 / max_requests_per_second
        self._max_retries = max_retries
        self._last_request_at = float("-inf")

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._client.close()

    def _throttle(self) -> None:
        wait = self._last_request_at + self._min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.monotonic()

    def get(self, url: str) -> httpx.Response:
        for attempt in range(self._max_retries + 1):
            last_try = attempt == self._max_retries
            self._throttle()
            try:
                response = self._client.get(url)
            except httpx.TransportError:
                if last_try:
                    raise
                time.sleep(backoff_seconds(attempt))
                continue
            if response.status_code in RETRYABLE_STATUS and not last_try:
                time.sleep(retry_after_seconds(response) or backoff_seconds(attempt))
                continue
            response.raise_for_status()
            return response
        raise RuntimeError(
            f"unreachable: retry loop exited without a response for {url}"
        )

    def get_json(self, url: str) -> dict[str, Any]:
        return self.get(url).json()

    def get_bytes(self, url: str) -> bytes:
        return self.get(url).content
