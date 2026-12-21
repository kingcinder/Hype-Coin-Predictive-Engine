"""DB connection establishment must be time-bounded.

Regression coverage for the ensemble weight-load hang: ``make_engine``
created Postgres engines with no ``connect_timeout``, so an unreachable
Postgres blocked callers for the OS TCP retransmit budget (minutes)
inside paths written as best-effort (``EnsembleEngine._load_from_db``
catches exceptions, but a hang raises nothing). The engine now passes
``connect_timeout`` for Postgres, bounded by
``Settings.database_connect_timeout_seconds``.
"""

from __future__ import annotations

import time

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from common.config import Settings
from storage import database
from storage.database import _connect_args_for_url, make_engine

POSTGRES_URL = "postgresql+psycopg://serpent:serpent@localhost:5432/serpent"


def test_postgres_connect_args_carry_bounded_timeout() -> None:
    settings = Settings(_env_file=None)
    args = _connect_args_for_url(POSTGRES_URL, settings)
    assert args == {"connect_timeout": settings.database_connect_timeout_seconds}
    assert settings.database_connect_timeout_seconds == 5


def test_postgres_connect_timeout_uses_configured_value() -> None:
    settings = Settings(_env_file=None, database_connect_timeout_seconds=11)
    assert _connect_args_for_url(POSTGRES_URL, settings) == {"connect_timeout": 11}


def test_url_connect_timeout_wins_over_settings() -> None:
    """An operator-pinned connect_timeout in the URL is not overridden."""
    settings = Settings(_env_file=None, database_connect_timeout_seconds=11)
    url = f"{POSTGRES_URL}?connect_timeout=9"
    assert _connect_args_for_url(url, settings) == {}


def test_sqlite_connect_args_unchanged() -> None:
    settings = Settings(_env_file=None)
    assert _connect_args_for_url("sqlite:////tmp/x.db", settings) == {"check_same_thread": False}


def test_make_engine_sqlite_still_connects(tmp_path) -> None:
    """The sqlite path through make_engine is unaffected by the timeout args."""
    engine = make_engine(f"sqlite:///{tmp_path / 'probe.db'}")
    try:
        with engine.connect() as conn:
            assert conn.scalar(text("SELECT 1")) == 1
    finally:
        engine.dispose()


def test_unreachable_postgres_fails_fast(monkeypatch) -> None:
    """A dead Postgres host raises within the timeout, never hangs.

    10.255.255.1 is unroutable; without connect_timeout this connect sits
    in TCP retransmits for minutes (the original hang). With a 2s bound
    it must surface as OperationalError in well under 15s.
    """
    settings = Settings(_env_file=None, database_connect_timeout_seconds=2)
    monkeypatch.setattr(database, "get_settings", lambda: settings)
    engine = make_engine("postgresql+psycopg://serpent:serpent@10.255.255.1:5432/serpent")
    started = time.monotonic()
    try:
        with pytest.raises(OperationalError):
            with engine.connect() as conn:
                conn.scalar(text("SELECT 1"))
    finally:
        engine.dispose()
    assert time.monotonic() - started < 15.0
