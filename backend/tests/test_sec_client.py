from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from techfiling.ingestion import sec_client
from techfiling.ingestion.sec_client import (
    SecClient,
    backoff_seconds,
    retry_after_seconds,
)

URL = "https://data.sec.gov/submissions/CIK0000320193.json"


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    recorded: list[float] = []
    monkeypatch.setattr(sec_client.time, "sleep", recorded.append)
    return recorded


def make_client(
    responses: list[httpx.Response], seen: list[httpx.Request], **kwargs: float
) -> SecClient:
    queue = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return next(queue)

    return SecClient(
        "Test User test@example.com",
        max_requests_per_second=kwargs.pop("rate", 1000.0),
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


def test_sends_user_agent(sleeps: list[float]) -> None:
    seen: list[httpx.Request] = []
    with make_client([httpx.Response(200, json={"ok": True})], seen) as client:
        assert client.get_json(URL) == {"ok": True}
    assert seen[0].headers["User-Agent"] == "Test User test@example.com"


def test_429_waits_for_retry_after_then_succeeds(sleeps: list[float]) -> None:
    seen: list[httpx.Request] = []
    responses = [httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200)]
    with make_client(responses, seen) as client:
        assert client.get(URL).status_code == 200
    assert len(seen) == 2
    assert 7.0 in sleeps


def test_404_is_not_retried(sleeps: list[float]) -> None:
    seen: list[httpx.Request] = []
    with (
        make_client([httpx.Response(404)], seen) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        client.get(URL)
    assert len(seen) == 1


def test_gives_up_after_max_retries(sleeps: list[float]) -> None:
    seen: list[httpx.Request] = []
    responses = [httpx.Response(503)] * 3
    with (
        make_client(responses, seen, max_retries=2) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        client.get(URL)
    assert len(seen) == 3


def test_throttle_spaces_requests_by_rate(sleeps: list[float]) -> None:
    seen: list[httpx.Request] = []
    with make_client([httpx.Response(200)] * 2, seen, rate=5.0) as client:
        client.get(URL)
        client.get(URL)
    assert len(sleeps) == 1
    assert 0.15 < sleeps[0] <= 0.2


@pytest.mark.parametrize("attempt", [0, 1, 2, 3])
def test_backoff_grows_with_jitter(attempt: int) -> None:
    assert 2**attempt <= backoff_seconds(attempt) <= 2**attempt + 1


@pytest.mark.parametrize(
    ("header", "check"),
    [
        (None, lambda v: v is None),
        ("12", lambda v: v == 12.0),
        ("not-a-date", lambda v: v is None),
    ],
)
def test_retry_after_parsing(
    header: str | None, check: Callable[[float | None], bool]
) -> None:
    headers = {"Retry-After": header} if header is not None else {}
    assert check(retry_after_seconds(httpx.Response(429, headers=headers)))


def test_retry_after_http_date_is_seconds_from_now() -> None:
    header = format_datetime(datetime.now(UTC) + timedelta(seconds=30))

    seconds = retry_after_seconds(httpx.Response(429, headers={"Retry-After": header}))

    assert seconds is not None and 25 < seconds <= 30
