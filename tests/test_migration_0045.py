"""Migration 0045: add the remaining event-denominated columns to forecasts.

Renumbered at integration (authored as a rival 0044 on the S11
branch; the foundation's 0044_forecast_event_columns was already the
integrated head). The seeded table therefore starts at the
post-0044 state — ``p_event`` and ``expected_peak_gain_pct`` already
present — and this migration adds only its delta:
``p_collapse_event`` and ``event_cap_hours``, both nullable Float.
Pre-existing gbm-hist-v1 rows keep their data and read NULL in the
new columns; downgrade drops only the delta (0044's columns stay);
both directions are idempotent.
"""

from __future__ import annotations

import importlib
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine

REVISION = "0045_forecast_event_fields"
NEW_COLUMNS = {"p_collapse_event", "event_cap_hours"}
FOUNDATION_COLUMNS = {"p_event", "expected_peak_gain_pct"}


def _load_migration():
    return importlib.import_module(f"storage.migrations.versions.{REVISION}")


def _seeded_engine():
    metadata = sa.MetaData()
    sa.Table(
        "forecasts",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("asset_id", sa.Integer, nullable=False),
        sa.Column("decision_ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("p_ignition_24h", sa.Float, nullable=False),
        sa.Column("p_collapse_24h", sa.Float, nullable=False),
        sa.Column("expected_hours_to_peak", sa.Float, nullable=True),
        sa.Column("expected_hours_to_collapse", sa.Float, nullable=True),
        sa.Column("calibration_bucket", sa.String(32), nullable=True),
        sa.Column("calibrated", sa.Boolean, nullable=False),
        sa.Column("details", sa.JSON, nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
        # Post-0044 state: the foundation's event columns already exist.
        sa.Column("p_event", sa.Float, nullable=True),
        sa.Column("expected_peak_gain_pct", sa.Float, nullable=True),
    )
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO forecasts (id, asset_id, decision_ts, observed_at,"
                " p_ignition_24h, p_collapse_24h, expected_hours_to_peak,"
                " expected_hours_to_collapse, calibration_bucket, calibrated,"
                " details, model_version) VALUES (1, 7, :ts, :ts, 0.31, 0.12,"
                " 9.5, 20.0, '10-20%', 1, '{}', 'gbm-hist-v1')"
            ),
            {"ts": datetime(2026, 12, 1, tzinfo=UTC)},
        )
    return engine


def _run_with_context(engine, fn):
    conn = engine.connect()
    ctx = MigrationContext.configure(conn)
    with Operations.context(ctx):
        fn()
    return conn


def _columns(engine):
    with engine.connect() as conn:
        return {c["name"]: c for c in sa.inspect(conn).get_columns("forecasts")}


def test_migration_0045_adds_nullable_event_columns() -> None:
    migration = _load_migration()
    assert migration.revision == REVISION
    assert migration.down_revision == "0044_forecast_event_columns"
    engine = _seeded_engine()
    assert FOUNDATION_COLUMNS <= set(_columns(engine))
    assert not (NEW_COLUMNS & set(_columns(engine)))
    conn = _run_with_context(engine, migration.upgrade)
    conn.close()
    columns = _columns(engine)
    assert NEW_COLUMNS <= set(columns)
    for name in NEW_COLUMNS:
        assert columns[name]["nullable"] is True


def test_migration_0045_preserves_v1_rows() -> None:
    migration = _load_migration()
    engine = _seeded_engine()
    conn = _run_with_context(engine, migration.upgrade)
    conn.close()
    with engine.connect() as conn:
        row = conn.execute(
            sa.text(
                "SELECT p_ignition_24h, p_collapse_24h, model_version,"
                " p_event, p_collapse_event, expected_peak_gain_pct,"
                " event_cap_hours FROM forecasts WHERE id = 1"
            )
        ).one()
    assert row.p_ignition_24h == 0.31
    assert row.p_collapse_24h == 0.12
    assert row.model_version == "gbm-hist-v1"
    # Legacy rows are not event-denominated: every event field stays NULL.
    assert row.p_event is None
    assert row.p_collapse_event is None
    assert row.expected_peak_gain_pct is None
    assert row.event_cap_hours is None


def test_migration_0045_is_idempotent_and_reversible() -> None:
    migration = _load_migration()
    engine = _seeded_engine()
    conn = _run_with_context(engine, migration.upgrade)
    conn.close()
    conn = _run_with_context(engine, migration.upgrade)
    conn.close()
    assert NEW_COLUMNS <= set(_columns(engine))
    conn = _run_with_context(engine, migration.downgrade)
    conn.close()
    columns = _columns(engine)
    assert not (NEW_COLUMNS & set(columns))
    # Downgrade drops only 0045's delta — 0044's columns remain.
    assert FOUNDATION_COLUMNS <= set(columns)
    with engine.connect() as conn:
        count = conn.execute(sa.text("SELECT COUNT(*) FROM forecasts")).scalar_one()
    assert count == 1
