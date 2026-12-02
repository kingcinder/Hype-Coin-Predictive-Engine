"""Migration 0044: add event-based forecast columns to forecasts.

Upgrade adds nullable Float columns ``p_event`` and
``expected_peak_gain_pct``; downgrade drops them. Pure add-column
migration (batch_alter_table) with no backfill — pre-existing v1 rows
must survive upgrade untouched, with NULLs in the new columns, and
survive downgrade with the columns gone. Both directions guard on the
existing column set, so they are idempotent.

The scratch table mirrors ``storage.models.Forecast`` at the 0043
schema state: every column except the two 0044 additions.
"""

from __future__ import annotations

import importlib
from datetime import datetime, timezone

import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy import create_engine

REVISION = "0044_forecast_event_columns"
NEW_COLUMNS = ("p_event", "expected_peak_gain_pct")


def _load_migration():
    return importlib.import_module(f"storage.migrations.versions.{REVISION}")


def _seeded_engine():
    """Forecasts table at the 0043 state, with one v1 forecast row."""
    metadata = sa.MetaData()
    forecasts = sa.Table(
        "forecasts",
        metadata,
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("asset_id", sa.Integer, nullable=False),
        sa.Column("decision_ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("p_ignition_24h", sa.Float, nullable=False),
        sa.Column("p_collapse_24h", sa.Float, nullable=False),
        sa.Column("expected_hours_to_peak", sa.Float),
        sa.Column("expected_hours_to_collapse", sa.Float),
        sa.Column("calibration_bucket", sa.String(32)),
        sa.Column("calibrated", sa.Boolean, nullable=False),
        sa.Column("details", sa.JSON, nullable=False),
        sa.Column("model_version", sa.String(128), nullable=False),
    )
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            forecasts.insert().values(
                id=1,
                asset_id=42,
                decision_ts=datetime(2026, 12, 1, tzinfo=timezone.utc),
                observed_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
                p_ignition_24h=0.25,
                p_collapse_24h=0.1,
                expected_hours_to_peak=12.0,
                expected_hours_to_collapse=None,
                calibration_bucket="b1",
                calibrated=False,
                details={"source": "v1"},
                model_version="forecast_gbm-hist-v1",
            )
        )
    return engine


def _run_with_context(engine, fn):
    conn = engine.connect()
    ctx = MigrationContext.configure(conn)
    with Operations.context(ctx):
        fn()
    # Alembic's environment commits the per-migration transaction when a
    # migration finishes; mirror that here. Without the commit, closing
    # the connection rolls back the tail of the batch table-recreate
    # (its INSERT...SELECT copy opens a DML transaction) and a downgrade
    # silently reverts — an artifact of the harness, not the migration.
    conn.commit()
    return conn


def _columns(engine):
    with engine.connect() as conn:
        return {c["name"] for c in sa.inspect(conn).get_columns("forecasts")}


def _rows(engine):
    with engine.connect() as conn:
        return conn.execute(sa.text("SELECT * FROM forecasts")).mappings().all()


def test_migration_0044_revision_chain() -> None:
    migration = _load_migration()
    assert migration.revision == REVISION
    assert migration.revision.startswith("0044")
    assert migration.down_revision == "0043_features_retention_runs"


def test_migration_0044_upgrade_adds_columns_and_preserves_rows() -> None:
    migration = _load_migration()
    engine = _seeded_engine()
    for name in NEW_COLUMNS:
        assert name not in _columns(engine)

    conn = _run_with_context(engine, migration.upgrade)
    conn.close()

    columns = _columns(engine)
    for name in NEW_COLUMNS:
        assert name in columns
    with engine.connect() as conn:
        new_cols = {
            c["name"]: c
            for c in sa.inspect(conn).get_columns("forecasts")
            if c["name"] in NEW_COLUMNS
        }
    for name in NEW_COLUMNS:
        assert new_cols[name]["nullable"] is True

    rows = _rows(engine)
    assert len(rows) == 1
    row = rows[0]
    # Pre-existing v1 row intact, new columns NULL.
    assert row["id"] == 1
    assert row["asset_id"] == 42
    assert row["p_ignition_24h"] == 0.25
    assert row["p_collapse_24h"] == 0.1
    assert row["expected_hours_to_peak"] == 12.0
    assert row["calibration_bucket"] == "b1"
    assert row["model_version"] == "forecast_gbm-hist-v1"
    assert row["p_event"] is None
    assert row["expected_peak_gain_pct"] is None


def test_migration_0044_is_idempotent_and_reversible() -> None:
    migration = _load_migration()
    engine = _seeded_engine()

    conn = _run_with_context(engine, migration.upgrade)
    conn.close()
    conn = _run_with_context(engine, migration.upgrade)
    conn.close()
    for name in NEW_COLUMNS:
        assert name in _columns(engine)
    assert len(_rows(engine)) == 1

    conn = _run_with_context(engine, migration.downgrade)
    conn.close()
    for name in NEW_COLUMNS:
        assert name not in _columns(engine)

    rows = _rows(engine)
    assert len(rows) == 1
    assert rows[0]["model_version"] == "forecast_gbm-hist-v1"
    assert rows[0]["p_ignition_24h"] == 0.25

    # Downgrade is likewise guarded/idempotent.
    conn = _run_with_context(engine, migration.downgrade)
    conn.close()
    for name in NEW_COLUMNS:
        assert name not in _columns(engine)
    assert len(_rows(engine)) == 1
