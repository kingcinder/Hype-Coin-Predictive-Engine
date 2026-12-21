"""Shared API client helpers for Streamlit UI views.

Avoids circular imports: every view imports api_get/api_post from here
instead of from ui.app directly.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
import streamlit as st

from common.config import get_settings, secret_value

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

# When the API is unreachable at the connect level, every view still fires
# its full set of sequential calls, and each one pays the full connect
# latency before failing — on hosts where a refused loopback connect takes
# seconds, an API-down page load burns a minute on doomed retries.
# Remember a connect failure briefly so the rest of the rerun fails fast.
# Any HTTP response (even an error status) proves the API is reachable
# and clears the mark; user-initiated POSTs always attempt.
_API_DOWN_COOLDOWN_SECONDS = 5.0
_api_down_until = 0.0


def _api_marked_down() -> bool:
    return time.monotonic() < _api_down_until


def _note_api_reachable() -> None:
    global _api_down_until
    _api_down_until = 0.0


def _note_api_unreachable() -> None:
    global _api_down_until
    _api_down_until = time.monotonic() + _API_DOWN_COOLDOWN_SECONDS


def api_auth_headers() -> dict[str, str]:
    """Return the configured bearer credential without exposing it in logs."""
    token = (secret_value(get_settings().engine_api_token) or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def api_get(path: str, *, params: dict[str, Any] | None = None) -> Any:
    if _api_marked_down():
        st.error(f"API request failed: {path}: API unreachable (retrying shortly)")
        return None
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(
                f"{API_BASE_URL}{path}", params=params, headers=api_auth_headers()
            )
            _note_api_reachable()
            response.raise_for_status()
            return response.json()
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        _note_api_unreachable()
        st.error(f"API request failed: {path}: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - visible operator state.
        st.error(f"API request failed: {path}: {exc}")
        return None


def api_post(path: str, *, json: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(f"{API_BASE_URL}{path}", json=json, headers=api_auth_headers())
            _note_api_reachable()
            response.raise_for_status()
            return response.json()
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        _note_api_unreachable()
        st.error(f"API request failed: {path}: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - visible operator state.
        st.error(f"API request failed: {path}: {exc}")
        return None


def api_get_silent(path: str, *, params: dict[str, Any] | None = None, timeout: float = 3.0) -> Any:
    """Like :func:`api_get` but never renders UI on failure.

    For chrome elements that probe on every rerun (the live engine banner and
    the system resource strip) a failed probe must stay silent — the caller
    falls back to the SSE snapshot instead of flashing an error.
    """
    if _api_marked_down():
        return None
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(
                f"{API_BASE_URL}{path}", params=params, headers=api_auth_headers()
            )
            _note_api_reachable()
            if response.status_code != 200:
                return None
            return response.json()
    except (httpx.ConnectError, httpx.ConnectTimeout):
        _note_api_unreachable()
        return None
    except Exception:
        return None


def api_status(timeout: float = 2.0) -> tuple[str, str]:
    """Silent health probe for chrome elements (sidebar footer etc.).

    Returns ``(state, label)`` where state is one of ``ok``/``yellow``/
    ``down`` and label is a short human-readable status. Never raises and
    never renders UI — safe to call on every rerun.
    """
    if _api_marked_down():
        return ("down", "OFFLINE")
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.get(f"{API_BASE_URL}/health", headers=api_auth_headers())
            _note_api_reachable()
            if response.status_code == 200:
                data = response.json()
                state = data.get("status", "ok")
                return (state, state.upper())
            return ("down", f"HTTP {response.status_code}")
    except (httpx.ConnectError, httpx.ConnectTimeout):
        _note_api_unreachable()
        return ("down", "OFFLINE")
    except Exception:
        return ("down", "OFFLINE")
