"""Add event-denominated fields to forecasts (event-based redesign).

The event-based forecaster denominates its probabilities over a censoring
cap (1008h at design time) instead of the fixed 24h forward window. This
migration adds the additive, nullable columns those rows need --
``p_event`` and ``p_collapse_event`` (probabilities over the cap),
``expected_peak_gain_pct`` (predicted peak-gain magnitude), and
``event_cap_hours`` (the cap the row is denominated over, recorded per row
so rows stay self-describing if the cap changes). Legacy ``gbm-hist-v1``
rows are untouched: their new columns stay NULL and their
``p_ignition_24h`` / ``p_collapse_24h`` keep their 24h meaning, keyed off
``model_version``. Downgrade drops the four columns.

Revision ID: 0044_forecast_event_fields
Revises: 0043_features_retention_runs
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0044_forecast_event_fields"
down_revision = "0043_features_retention_runs"
branch_labels = None
depends_on = None

TABLE = "forecasts"
COLUMNS = ("p_event", "p_collapse_event", "expected_peak_gain_pct", "event_cap_hours")


def _existing_columns(bind) -> set[str]:
    return {column["name"] for column in sa.inspect(bind).get_columns(TABLE)}


def upgrade() -> None:
    bind = op.get_bind()
    if TABLE not in set(sa.inspect(bind).get_table_names()):
        return
    existing = _existing_columns(bind)
    for name in COLUMNS:
        if name not in existing:
            op.add_column(TABLE, sa.Column(name, sa.Float(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    if TABLE not in set(sa.inspect(bind).get_table_names()):
        return
    existing = _existing_columns(bind)
    for name in COLUMNS:
        if name in existing:
            op.drop_column(TABLE, name)
