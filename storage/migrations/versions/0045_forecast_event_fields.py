"""Add the remaining event-denominated fields to forecasts.

The event-based forecaster denominates its probabilities over a
censoring cap (1008h at design time) instead of the fixed 24h forward
window. Migration 0044_forecast_event_columns already added
``p_event`` and ``expected_peak_gain_pct``; this migration adds the
two columns that schema pass lacked -- ``p_collapse_event`` (the
cap-denominated collapse probability, previously carried only in
details / the mirrored legacy column) and ``event_cap_hours`` (the
cap the row is denominated over, recorded per row so rows stay
self-describing if the cap changes). Legacy ``gbm-hist-v1`` rows are
untouched: their new columns stay NULL and their
``p_ignition_24h`` / ``p_collapse_24h`` keep their 24h meaning, keyed
off ``model_version``. Downgrade drops the two columns added here
(0044's columns are 0044's own downgrade's business).

Revision ID: 0045_forecast_event_fields
Revises: 0044_forecast_event_columns

Integration note: this migration was authored as a rival 0044 on the
S11 branch and renumbered to 0045 at integration — the foundation's
0044 was already the integrated head, and field coverage showed
these two columns were the delta S11 carried beyond it.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0045_forecast_event_fields"
down_revision = "0044_forecast_event_columns"
branch_labels = None
depends_on = None

TABLE = "forecasts"
COLUMNS = ("p_collapse_event", "event_cap_hours")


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
