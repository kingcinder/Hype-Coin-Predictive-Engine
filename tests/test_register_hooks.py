"""Tests for deploy/oracle-vps/register-hooks.py.

The script lives in a hyphenated directory with a hyphenated filename, so it
is loaded by file path instead of imported. Its ``SessionLocal`` is swapped
for the test session so no test touches a real database.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
from sqlalchemy.orm import Session

from data_lake.webhooks import DEFAULT_EVENT_TYPES
from storage import models

# Literal public IP (example.com) — getaddrinfo needs no DNS for literals.
_PUBLIC_URL = "http://93.184.216.34/hook"


def _load_register_hooks() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "deploy" / "oracle-vps" / "register-hooks.py"
    spec = importlib.util.spec_from_file_location("register_hooks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _SessionCtx:
    """Context manager yielding the fixture session without closing it."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def __enter__(self) -> Session:
        return self._session

    def __exit__(self, *exc: object) -> None:
        return None


@pytest.fixture()
def register_hooks(session: Session, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load_register_hooks()
    monkeypatch.setattr(module, "SessionLocal", lambda: _SessionCtx(session))
    return module


def _run(module: ModuleType, monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["register-hooks.py", *args])
    return module.main()


def _rows(session: Session) -> list[models.WebhookConfig]:
    return session.query(models.WebhookConfig).all()


def test_registers_new_webhook_for_all_event_types(
    register_hooks: ModuleType, session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(register_hooks, monkeypatch, _PUBLIC_URL) == 0
    rows = _rows(session)
    assert len(rows) == 1
    assert rows[0].url == _PUBLIC_URL
    assert rows[0].event_types == list(DEFAULT_EVENT_TYPES)
    assert rows[0].enabled is True


def test_reregister_widens_existing_webhook(
    register_hooks: ModuleType, session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    session.add(
        models.WebhookConfig(
            url=_PUBLIC_URL, name="old", event_types=["ignition_detected"], enabled=False
        )
    )
    session.commit()

    assert _run(register_hooks, monkeypatch, _PUBLIC_URL) == 0
    rows = _rows(session)
    assert len(rows) == 1
    assert rows[0].event_types == list(DEFAULT_EVENT_TYPES)
    assert rows[0].enabled is True


def test_whitespace_variant_does_not_duplicate(
    register_hooks: ModuleType, session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(register_hooks, monkeypatch, _PUBLIC_URL) == 0
    # validate_webhook_url strips surrounding whitespace before storing, so a
    # re-run whose HOOK_URL carries stray spaces must find the existing row
    # instead of inserting a duplicate (webhook_configs.url is not unique).
    assert _run(register_hooks, monkeypatch, f"  {_PUBLIC_URL}  ") == 0
    assert len(_rows(session)) == 1


def test_invalid_url_fails_cleanly(
    register_hooks: ModuleType,
    session: Session,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # An SSRF-rejected URL must be a clean error + nonzero exit for the
    # install script, not an uncaught WebhookURLError traceback.
    assert _run(register_hooks, monkeypatch, "ftp://93.184.216.34/hook") == 1
    assert "http or https" in capsys.readouterr().err
    assert _rows(session) == []


def test_usage_error_without_url(
    register_hooks: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run(register_hooks, monkeypatch) == 2
