"""Pure-function tests for ``forecast.labels.event_peak_confirmed``.

The helper mirrors ``forecast.harvest._collapse_confirmed`` on the
spot-price series: the peak is the running forward maximum, confirmed
by the first subsequent fall of at least
``harvest_collapse_drawdown_fraction`` (default 0.50) from the peak
that is NOT followed, within 4h of the crossing, by a recovery to
within ``harvest_collapse_recovery_fraction`` (default 0.20) of the
peak. These tests pin the semantics — including both boundaries — so
a future refactor cannot silently change the rule.

One implementation fact the tests pin explicitly: the peak is the
GLOBAL maximum of the whole series (earliest argmax), exactly as in
``_collapse_confirmed``. A fall that is later superseded by a higher
price is therefore not the confirming fall at all; confirmation is
judged from the higher peak onward.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from common.config import Settings
from forecast.labels import event_peak_confirmed

T0 = datetime(2026, 5, 1, 0, 0, tzinfo=UTC)
SETTINGS = Settings()

# The defaults these tests are written against (common/config.py).
assert SETTINGS.harvest_collapse_drawdown_fraction == 0.50
assert SETTINGS.harvest_collapse_recovery_fraction == 0.20


def _points(spec: list[tuple[float, float]]) -> list[tuple[datetime, float]]:
    """(offset_hours, price) pairs -> timestamped points from T0."""
    return [(T0 + timedelta(hours=offset), price) for offset, price in spec]


def _at(offset_hours: float) -> datetime:
    return T0 + timedelta(hours=offset_hours)


def test_clean_rise_and_60pct_fall_confirms_at_true_peak():
    # Rise to 10 at +2h, then a 60% fall to 4 at +3h; prices stay far
    # below the recovery line (8.0) for well past 4h after the crossing.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 5.0), (2, 10.0), (3, 4.0), (4, 4.0), (10, 3.0)]),
        settings=SETTINGS,
    )
    assert result == (_at(2), 10.0)


def test_recovery_then_higher_peak_confirms_at_the_later_higher_peak():
    # Peak 10 at +1h; a 55% fall to 4.5 at +2h; a recovery to 9.0 at
    # +3h — within 10% of the peak, inside 4h of the crossing — negates
    # that fall. Price then exceeds the old peak, reaching 11 at +4h,
    # and a later 70% fall to 3.3 at +5h never recovers to within 20%
    # of 11 (8.8) within 4h.
    # PINNED: the returned peak is the LATER, HIGHER peak (+4h, 11),
    # not the original 10 — the helper's peak is the global maximum,
    # so the first fall is superseded, and confirmation is judged
    # from the 11 peak onward. This matches _collapse_confirmed.
    result = event_peak_confirmed(
        _points(
            [
                (0, 1.0),
                (1, 10.0),
                (2, 4.5),
                (3, 9.0),
                (4, 11.0),
                (5, 3.3),
                (6, 3.0),
                (11, 3.0),
            ]
        ),
        settings=SETTINGS,
    )
    assert result == (_at(4), 11.0)


def test_recovery_without_new_peak_negates_fall_later_fall_confirms_same_peak():
    # Same shape as above but the recovery (9.0 at +3h, within 4h of
    # the +2h crossing, above the 8.0 recovery line) never exceeds the
    # peak. The 55% fall is negated; a later fall to 3 at +5h with no
    # recovery inside 4h confirms the ORIGINAL peak.
    result = event_peak_confirmed(
        _points(
            [(0, 1.0), (1, 10.0), (2, 4.5), (3, 9.0), (5, 3.0), (6, 3.0), (11, 3.0)]
        ),
        settings=SETTINGS,
    )
    assert result == (_at(1), 10.0)


def test_fall_of_exactly_50pct_confirms_boundary_is_inclusive():
    # Fall to exactly 50% of the peak (5.0 from 10) IS a crossing:
    # the implementation skips only prices strictly above the cross
    # line, so equality crosses (>= drawdown threshold).
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 5.0), (3, 5.0), (10, 4.0)]),
        settings=SETTINGS,
    )
    assert result == (_at(1), 10.0)


def test_fall_of_49pct_never_confirms():
    # Deepest fall is to 5.1 — a 49% fall, strictly above the 50%
    # cross line (5.0) — so no crossing ever occurs.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 5.1), (3, 5.1), (10, 5.1)]),
        settings=SETTINGS,
    )
    assert result is None


def test_monotonically_rising_series_never_confirms():
    # The peak is the final point; nothing falls from it.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 2.0), (2, 3.0), (3, 4.0)]),
        settings=SETTINGS,
    )
    assert result is None


def test_recovery_exactly_at_4h_boundary_counts_as_recovery():
    # BOUNDARY PIN: the crossing is at +2h (fall to 4). The recovery
    # print sits at exactly crossing + 4h (+6h) and exactly on the
    # recovery line (8.0 = peak * (1 - 0.20)). The implementation's
    # window check is inclusive (later_ts <= crossing + 4h) and its
    # recovery check is inclusive (price >= recovery line), so this
    # recovery NEGATES the only crossing and nothing confirms.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 4.0), (6, 8.0)]),
        settings=SETTINGS,
    )
    assert result is None


def test_recovery_after_the_4h_window_does_not_negate():
    # Companion to the boundary pin: at exactly crossing + 4h the
    # price is 7.9, just below the 8.0 recovery line, and the full
    # recovery to 8.0 arrives at +7h — outside the window anchored at
    # the CROSSING time (+2h), not the peak time. The fall confirms.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 4.0), (6, 7.9), (7, 8.0)]),
        settings=SETTINGS,
    )
    assert result == (_at(1), 10.0)


def test_multiple_peaks_confirms_at_the_higher_peak():
    # Rise to 5, a small dip to 4.5 (10%, no crossing), a higher rise
    # to 12 at +3h, then a crash to 4 that never recovers to within
    # 20% of 12 (9.6). The confirmed peak is the higher one.
    result = event_peak_confirmed(
        _points(
            [(0, 1.0), (1, 5.0), (2, 4.5), (3, 12.0), (4, 4.0), (5, 4.0), (10, 4.0)]
        ),
        settings=SETTINGS,
    )
    assert result == (_at(3), 12.0)
