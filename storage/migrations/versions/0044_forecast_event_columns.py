"""Add event-based forecast columns to forecasts.

The event-based forecaster (``forecast/event_engine.py``, model version
``gbm-hist-v2-event``) writes two outputs that have no v1 home:
``p_event`` (probability of a qualifying rise within the event cap) and
``expected_peak_gain_pct`` (the peak-gain regressor's output). Both are
nullable — v1 rows leave them NULL, and a v2 row leaves either NULL when
its sub-model was not trainable. Pure add-column migration with no data
backfill; downgrade drops the columns.

Revision ID: 0044_forecast_event_columns
Revises: 0043_features_retention_runs
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0044_forecast_event_columns"
down_revision = "0043_features_retention_runs"
branch_labels = None
depends_on = None

TABLE = "forecasts"
COLUMNS = ("p_event", "expected_peak_gain_pct")


def upgrade() -> None:
    bind = op.get_bind()
    existing = {column["name"] for column in sa.inspect(bind).get_columns(TABLE)}
    with op.batch_alter_table(TABLE) as batch_op:
        for name in COLUMNS:
            if name not in existing:
                batch_op.add_column(sa.Column(name, sa.Float(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    existing = {column["name"] for column in sa.inspect(bind).get_columns(TABLE)}
    with op.batch_alter_table(TABLE) as batch_op:
        for name in COLUMNS:
            if name in existing:
                batch_op.drop_column(name)
