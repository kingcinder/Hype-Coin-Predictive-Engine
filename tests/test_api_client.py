from __future__ import annotations

from typing import Literal

import httpx
import pytest

import ui.api_client as api_client


class _FakeResponse:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code

    def json(self) -> dict[str, str]:
        return {"status": "ok"}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("GET", "http://api.test/")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("error", request=request, response=response)


class _CountingClient:
    """httpx.Client stand-in counting attempts; connect-fails by default."""

    attempts = 0
    fail_connect = True
    status_code = 200

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def __enter__(self) -> _CountingClient:
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        return False

    def _attempt(self, method: str, url: str) -> _FakeResponse:
        type(self).attempts += 1
        if type(self).fail_connect:
            raise httpx.ConnectError("refused", request=httpx.Request(method, url))
        return _FakeResponse(type(self).status_code)

    def get(self, url: str, **kwargs: object) -> _FakeResponse:
        return self._attempt("GET", url)

    def post(self, url: str, **kwargs: object) -> _FakeResponse:
        return self._attempt("POST", url)


@pytest.fixture(autouse=True)
def _reset_api_client(monkeypatch: pytest.MonkeyPatch) -> None:
    _CountingClient.attempts = 0
    _CountingClient.fail_connect = True
    _CountingClient.status_code = 200
    monkeypatch.setattr(api_client.httpx, "Client", _CountingClient)
    monkeypatch.setattr(api_client, "_api_down_until", 0.0)


def test_silent_get_short_circuits_after_connect_failure() -> None:
    assert api_client.api_get_silent("/engine/status") is None
    assert api_client.api_get_silent("/llm/health") is None

    assert _CountingClient.attempts == 1


def test_status_short_circuits_after_connect_failure() -> None:
    assert api_client.api_status() == ("down", "OFFLINE")
    assert api_client.api_status() == ("down", "OFFLINE")

    assert _CountingClient.attempts == 1


def test_api_get_short_circuits_after_connect_failure() -> None:
    assert api_client.api_get("/forecasts") is None
    assert api_client.api_get("/rpc/pool") is None

    assert _CountingClient.attempts == 1


def test_http_error_response_does_not_mark_api_down() -> None:
    _CountingClient.fail_connect = False
    _CountingClient.status_code = 500

    assert api_client.api_get_silent("/engine/status") is None
    assert api_client.api_get_silent("/engine/status") is None

    assert _CountingClient.attempts == 2


def test_reachable_response_clears_the_down_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert api_client.api_get_silent("/engine/status") is None
    assert _CountingClient.attempts == 1

    # Cooldown expired and the API is back: the next call attempts and,
    # by succeeding, leaves the client unmarked for the following call.
    monkeypatch.setattr(api_client, "_api_down_until", 0.0)
    _CountingClient.fail_connect = False
    assert api_client.api_get_silent("/engine/status") == {"status": "ok"}

    _CountingClient.fail_connect = True
    assert api_client.api_get_silent("/engine/status") is None
    assert _CountingClient.attempts == 3


def test_post_always_attempts_even_when_marked_down() -> None:
    assert api_client.api_get_silent("/engine/status") is None
    assert _CountingClient.attempts == 1

    assert api_client.api_post("/engine/start", json={}) is None
    assert _CountingClient.attempts == 2
