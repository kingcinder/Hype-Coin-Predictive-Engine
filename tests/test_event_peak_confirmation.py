"""Pure-function tests for ``forecast.labels.event_peak_confirmed``.

RE-DERIVED 2026-12-07 for the gain-relative confirmation rule
(amendment 3, Dither's ruling): the helper keeps the structure of
``forecast.harvest._collapse_confirmed`` on the spot-price series —
the peak is the GLOBAL forward maximum (earliest argmax) — but the
cross and recovery lines are measured on the peak's GAIN over the
entry price, not on the peak price: the peak confirms at the first
subsequent fall to or below ``entry + harvest_collapse_drawdown_fraction
* (peak - entry)`` (half the rise given back at the default 0.50)
that is NOT followed, within 4h of the crossing, by a recovery to
``entry + (1 - harvest_collapse_recovery_fraction) * (peak - entry)``.
Every series below enters at 1.0, so for a peak of 10.0 the lines are
cross 5.5 / recovery 8.2 (the old price-based lines were 5.0 / 8.0).
Expectations whose verdict changed under the new rule are marked
RE-DERIVED with the arithmetic; the rest pin unchanged verdicts under
the new lines.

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

ENTRY = 1.0  # every series below starts at the entry price


def _points(spec: list[tuple[float, float]]) -> list[tuple[datetime, float]]:
    """(offset_hours, price) pairs -> timestamped points from T0."""
    return [(T0 + timedelta(hours=offset), price) for offset, price in spec]


def _at(offset_hours: float) -> datetime:
    return T0 + timedelta(hours=offset_hours)


def test_clean_rise_and_60pct_fall_confirms_at_true_peak():
    # Rise to 10 at +2h, then a 60% fall to 4 at +3h — past the
    # gain-relative cross line (1 + 0.5 * 9 = 5.5); prices stay far
    # below the gain-relative recovery line (1 + 0.8 * 9 = 8.2) for
    # well past 4h after the crossing.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 5.0), (2, 10.0), (3, 4.0), (4, 4.0), (10, 3.0)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result == (_at(2), 10.0)


def test_recovery_then_higher_peak_confirms_at_the_later_higher_peak():
    # Peak 10 at +1h; a fall to 4.5 at +2h crosses its gain-relative
    # line (5.5); a recovery to 9.0 at +3h — above the gain-relative
    # recovery line (8.2), inside 4h of the crossing — negates that
    # fall. Price then exceeds the old peak, reaching 11 at +4h, and
    # a later fall to 3.3 at +5h crosses the new peak's line
    # (1 + 0.5 * 10 = 6.0) and never recovers to its recovery line
    # (1 + 0.8 * 10 = 9.0) within 4h.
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
        entry_price=ENTRY,
    )
    assert result == (_at(4), 11.0)


def test_recovery_without_new_peak_negates_fall_later_fall_confirms_same_peak():
    # Same shape as above but the recovery (9.0 at +3h, within 4h of
    # the +2h crossing, above the 8.2 gain-relative recovery line)
    # never exceeds the peak. The fall is negated; a later fall to 3
    # at +5h with no recovery inside 4h confirms the ORIGINAL peak.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 4.5), (3, 9.0), (5, 3.0), (6, 3.0), (11, 3.0)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result == (_at(1), 10.0)


def test_fall_to_exactly_half_the_gain_confirms_boundary_is_inclusive():
    # RE-DERIVED: the boundary is now half the GAIN, not half the
    # price. Peak 10 on entry 1.0 is a gain of 9; half of it is given
    # back at price 5.5. A fall to exactly 5.5 IS a crossing: the
    # implementation skips only prices strictly above the cross line,
    # so equality crosses (>= drawdown fraction of the gain).
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 5.5), (3, 5.5), (10, 4.0)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result == (_at(1), 10.0)


def test_fall_just_short_of_half_the_gain_never_confirms():
    # RE-DERIVED companion: a fall to 5.6 gives back (10 - 5.6) / 9 =
    # 48.9% of the gain — strictly above the 5.5 cross line — so no
    # crossing ever occurs. (Under the old price rule the boundary
    # sat at 5.0 and this test's predecessor pinned a fall to 5.1 as
    # the non-crossing case; 5.1 gives back 54.4% of the gain and now
    # crosses — see the next test.)
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 5.6), (3, 5.6), (10, 5.6)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result is None


def test_fall_of_49pct_of_price_confirms_because_it_gives_back_over_half_the_gain():
    # RE-DERIVED — VERDICT FLIPPED under the gain-relative rule. A
    # fall to 5.1 is only a 49% fall from the peak PRICE, so the old
    # price-based line (5.0) was never crossed and this series used
    # to return None. Measured on the gain, the fall gives back
    # (10 - 5.1) / (10 - 1) = 54.4% — past the half-gain line (5.5) —
    # so the peak now confirms. This is the amendment working as
    # specified: confirmation asks how much of the RISE was
    # surrendered, not how far the price fell from its top.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 5.1), (3, 5.1), (10, 5.1)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result == (_at(1), 10.0)


def test_monotonically_rising_series_never_confirms():
    # The peak is the final point; nothing falls from it.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 2.0), (2, 3.0), (3, 4.0)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result is None


def test_recovery_exactly_at_4h_boundary_counts_as_recovery():
    # BOUNDARY PIN: the crossing is at +2h (fall to 4, below the 5.5
    # cross line). The recovery print sits at exactly crossing + 4h
    # (+6h) and exactly on the gain-relative recovery line
    # (1 + 0.8 * 9 = 8.2). The implementation's window check is
    # inclusive (later_ts <= crossing + 4h) and its recovery check is
    # inclusive (price >= recovery line), so this recovery NEGATES
    # the only crossing and nothing confirms. (RE-DERIVED: the print
    # moved from 8.0 to 8.2 — 8.0 was the old price-based line and no
    # longer reaches the gain-relative one.)
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 4.0), (6, 8.2)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result is None


def test_recovery_after_the_4h_window_does_not_negate():
    # Companion to the boundary pin: at exactly crossing + 4h the
    # price is 7.9, below the 8.2 gain-relative recovery line, and
    # the full recovery to 8.5 arrives at +7h — outside the window
    # anchored at the CROSSING time (+2h), not the peak time. The
    # fall confirms. (RE-DERIVED: the late print moved from 8.0 to
    # 8.5 so it still clears the gain-relative recovery line; its
    # lateness, not its height, is what this test pins.)
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 10.0), (2, 4.0), (6, 7.9), (7, 8.5)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result == (_at(1), 10.0)


def test_multiple_peaks_confirms_at_the_higher_peak():
    # Rise to 5, a small dip to 4.5 (10%, no crossing of either peak's
    # line), a higher rise to 12 at +3h, then a crash to 4 that
    # crosses the 12 peak's gain-relative line (1 + 0.5 * 11 = 6.5)
    # and never recovers to its recovery line (1 + 0.8 * 11 = 9.8).
    # The confirmed peak is the higher one.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 5.0), (2, 4.5), (3, 12.0), (4, 4.0), (5, 4.0), (10, 4.0)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result == (_at(3), 12.0)


def test_pump_and_hold_confirms_under_gain_relative_rule():
    # THE AMENDMENT'S CASE: a +25% pump (peak 1.25 on entry 1.0) that
    # settles at 1.10 and holds — the classic pump-and-hold. The
    # price gives back (1.25 - 1.10) / 0.25 = 60% of the gain, past
    # the gain-relative cross line (1 + 0.5 * 0.25 = 1.125), and never
    # recovers to the recovery line (1 + 0.8 * 0.25 = 1.20): the peak
    # confirms. Under the old price-based rule the cross line was
    # 1.25 * 0.5 = 0.625 — below the ENTRY price — so this path could
    # never confirm and the point stayed censored past the cap.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 1.25), (2, 1.10), (3, 1.10), (10, 1.10), (30, 1.10)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result == (_at(1), 1.25)


def test_holding_more_than_half_the_gain_does_not_confirm():
    # The mirror case: the same +25% pump settles at 1.20, retaining
    # 0.20 of the 0.25 gain (80% — more than half). 1.20 never reaches
    # the 1.125 cross line, so no crossing occurs and the peak stays
    # unconfirmed: a rise that is still mostly intact has not ended.
    result = event_peak_confirmed(
        _points([(0, 1.0), (1, 1.25), (2, 1.20), (3, 1.20), (10, 1.20), (30, 1.20)]),
        settings=SETTINGS,
        entry_price=ENTRY,
    )
    assert result is None
