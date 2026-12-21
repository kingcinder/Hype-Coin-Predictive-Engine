"""ACCEPTANCE TESTS — event-based label generator (build stream S20).

These tests are the executable form of the event-based forecasting
design's fixture spec: six synthetic price paths (plus three variants)
with the EXACT label rows the event-based generator must emit for the
single decision point at t=0. They are the build's acceptance gate.

The criterion they encode (Dither, 2026-12-02): the prediction target
is an EVENT — a qualifying rise and its confirmed peak — on whatever
timescale it happens, 45 minutes to 4–5 weeks. There is no fixed
forward window. The 1008h (6-week) cap is a *censoring boundary*, not
a window: a point whose event is unresolved at generation time is
marked censored and emits NO outcome labels — never a fabricated
``ignition = "0"`` (a claim about a finished path) and never an
``ignition = "1"`` with invented peak values.

Constants pinned from the code (if any change, every expectation here
must be recomputed):

- ignition threshold ``forecast_ignition_threshold = 0.20`` (+20%
  forward max gain) — NOT the +100% figure from older fitness
  reporting, which was an analysis slice, not the label definition;
- collapse threshold ``forecast_collapse_threshold = -0.70`` vs entry;
- collapse confirmation (``forecast/harvest.py``): >= 50% give-back
  from the peak price, negated only by a recovery to >= 80% of peak
  inside 4h;
- harvest window theta 0.125 on the 10%-size executable value (EV);
- second leg: EV drawdown >= 30% arms a reference peak, a later EV
  strictly above 1.5x the reference flags it, and any EV rise above
  the reference (but not 1.5x) resets/replaces the reference;
- peak/trough ties break to the earliest timestamp.

INTEGRATION SEAM (landed): ``generate_event_labels`` below is the
only place that knows which writers produced the labels. It drives
two production writers under one verdict. The foundation event
generator (``forecast.labels.generate_event_labels``) runs at the
fixture's own generation time and decides the point's resolution —
completed event, completed no-event, or censored — under the event
cap. Its verdict IS the evidence gate for the outcome rows: the
legacy outcome writer (the production per-point primitives
``forward_path`` / ``harvest_path`` / ``exit_window_feasible``,
composed exactly as ``seed_labels_at_feature_timestamps`` composes
them) describes a point in the legacy vocabulary ONLY when the
event generator completed it, computed over the cap-horizon path —
the outcome math is horizon-free; the 24h window was a caller
setting, and the event build replaces it with the cap for this
acceptance purpose. A censored point carries NO outcome rows —
never a fabricated zero. Bookkeeping is translated at the seam:
the foundation writes ``event_censored`` only when censored and
``event_complete`` only when complete; the fixture vocabulary
carries both rows explicitly (``"1"``/``"0"``). One decision point
per fixture, so the 12k-snapshot fixtures stay O(path). No
expectation in this file was weakened to make the seam pass.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select

from common.config import get_settings
from common.time import ensure_utc
from forecast.harvest import exit_window_feasible, harvest_path
from forecast.labels import (
    LABEL_COLLAPSE,
    LABEL_IGNITION,
    aligned_exit_window_rows,
    aligned_harvest_rows,
    exit_window_label_specs,
    forward_label_specs,
    forward_path,
    harvest_label_specs,
    point_in_time_depth_series,
    upsert_label,
)
from forecast.labels import (
    generate_event_labels as _foundation_generate_event_labels,
)
from storage import models
from storage.repository import upsert_asset, upsert_pool_and_pair
from tests.conftest import seed_reference

pytestmark = pytest.mark.event_acceptance

T0 = datetime(2026, 5, 1, 0, 0)  # naive for SQLite compatibility
GRID_MINUTES = 5
ENTRY_PRICE = 1.0
DEPTH_USD = 100_000.0
VOLUME_USD = 50_000.0

LABEL_EVENT_COMPLETE = "event_complete"
LABEL_CENSORED = "censored"

OUTCOME_LABEL_TYPES = (
    "ignition",
    "collapse",
    "forward_max_gain_pct",
    "forward_max_drawdown_pct",
    "hours_to_peak",
    "hours_to_trough",
    "executable_peak_gain_s02",
    "executable_peak_gain_s10",
    "executable_peak_gain_s25",
    "harvest_window_start_hours",
    "collapse_confirmed",
    "second_leg",
    "exit_window_feasible_s02",
    "exit_window_feasible_s10",
    "exit_window_feasible_s25",
)


# ── the integration seam ────────────────────────────────────────────────────


def _labels_at(session, asset_id: int) -> dict[str, str]:
    rows = session.scalars(
        select(models.Label).where(
            models.Label.asset_id == asset_id,
            models.Label.ts == T0,
        )
    ).all()
    return {row.label_type: row.label_value for row in rows}


def _write_legacy_outcomes(
    session,
    *,
    asset_id: int,
    generation_ts: datetime,
    cap: timedelta,
) -> None:
    """The legacy outcome writer over the cap-horizon path.

    Composes the production per-point primitives exactly as
    ``seed_labels_at_feature_timestamps`` composes them (same entry
    convention, same spec writers, same label source), over the
    forward rows in ``(T0, T0 + cap]`` instead of the 24h window.
    Called only for points the event generator completed — its
    completion verdict replaces the window-era evidence gates (the
    foundation gates a no-event zero on ``event_evidence_sufficient``
    over the whole cap, and an event on peak confirmation; a point
    that passed either has earned its outcome rows).
    """
    settings = get_settings()
    entry_snap = session.scalar(
        select(models.MarketSnapshot)
        .join(models.Pair, models.Pair.id == models.MarketSnapshot.pair_id)
        .where(
            models.Pair.base_asset_id == asset_id,
            models.MarketSnapshot.ts <= T0,
            models.MarketSnapshot.observed_at <= generation_ts,
            models.MarketSnapshot.price_usd.is_not(None),
            models.MarketSnapshot.price_usd > 0,
        )
        .order_by(models.MarketSnapshot.ts.desc())
        .limit(1)
    )
    assert entry_snap is not None and entry_snap.price_usd is not None
    entry_price = float(entry_snap.price_usd)

    future_snaps = session.scalars(
        select(models.MarketSnapshot)
        .join(models.Pair, models.Pair.id == models.MarketSnapshot.pair_id)
        .where(
            models.Pair.base_asset_id == asset_id,
            models.MarketSnapshot.ts > T0,
            models.MarketSnapshot.ts <= T0 + cap,
            models.MarketSnapshot.observed_at <= generation_ts,
            models.MarketSnapshot.price_usd.is_not(None),
            models.MarketSnapshot.price_usd > 0,
        )
        .order_by(models.MarketSnapshot.ts)
    ).all()
    future_points = [
        (ensure_utc(snap.ts), float(snap.price_usd))
        for snap in future_snaps
        if snap.price_usd is not None
    ]
    path = forward_path(entry_price, ensure_utc(T0), future_points)
    assert path is not None, "completed point has no forward path"

    source = f"feature-aligned:{settings.forecast_model_version}"

    def write(label_type: str, label_value: str) -> None:
        upsert_label(
            session,
            asset_id=asset_id,
            ts=T0,
            label_type=label_type,
            label_value=label_value,
            decision_ts=generation_ts,
            source=source,
        )

    write(
        LABEL_IGNITION,
        "1" if path.max_gain_pct >= settings.forecast_ignition_threshold else "0",
    )
    for label_type, value, _count_key in forward_label_specs(path):
        write(label_type, f"{value:.6f}")
    depth_series = point_in_time_depth_series(session, asset_id=asset_id, observed_by=generation_ts)
    hpath = harvest_path(
        entry_price,
        ensure_utc(T0),
        aligned_harvest_rows(future_points, depth_series),
        settings=settings,
    )
    if hpath is not None:
        for label_type, label_value in harvest_label_specs(hpath):
            write(label_type, label_value)
    ewin = exit_window_feasible(
        aligned_exit_window_rows(
            [
                (ensure_utc(snap.ts), float(snap.price_usd), snap.volume_usd)
                for snap in future_snaps
                if snap.price_usd is not None
            ],
            depth_series,
        ),
        settings=settings,
    )
    if ewin is not None:
        for label_type, label_value in exit_window_label_specs(ewin):
            write(label_type, label_value)
    write(
        LABEL_COLLAPSE,
        "1" if path.max_drawdown_pct <= settings.forecast_collapse_threshold else "0",
    )
    session.flush()


def generate_event_labels(session, *, asset_id: int, generation_ts: datetime) -> dict[str, str]:
    """Run the generators and read back the labels at T0.

    THE SEAM: the foundation event generator decides the point's
    resolution at the fixture's own generation time; the legacy
    outcome writer describes the point only if it completed.
    Everything below this function (fixtures, expectations) is
    generator-agnostic.
    """
    settings = get_settings()
    cap = timedelta(hours=settings.forecast_event_cap_hours)
    counts = _foundation_generate_event_labels(session, decision_ts=generation_ts)
    session.commit()
    processed = counts["completed_events"] + counts["completed_no_events"] + counts["censored"]
    assert processed >= 1, "event generator never processed the fixture point"

    labels = _labels_at(session, asset_id)
    completed = labels.get(LABEL_EVENT_COMPLETE) == "1"
    if completed:
        _write_legacy_outcomes(session, asset_id=asset_id, generation_ts=generation_ts, cap=cap)
        session.commit()
        labels = _labels_at(session, asset_id)

    # Bookkeeping translation: the foundation writes event_censored
    # only when censored and event_complete only when complete; the
    # fixture vocabulary carries both rows explicitly.
    labels[LABEL_CENSORED] = "1" if labels.get("event_censored") == "1" else "0"
    labels[LABEL_EVENT_COMPLETE] = "1" if completed else "0"
    return labels


# ── fixture seeding ─────────────────────────────────────────────────────────


def _prices_from_anchors(anchors: list[tuple[int, float]], end_min: int) -> list[float]:
    """Sample the piecewise-linear anchor path on the 5-minute grid.

    Anchors are (minute, price) and land exactly on grid points, so
    anchor values are sampled exactly; between adjacent grid points
    there is no other sample.
    """
    times = [minute for minute, _ in anchors]
    prices: list[float] = []
    for t in range(0, end_min + 1, GRID_MINUTES):
        seg = bisect_right(times, t) - 1
        if seg >= len(anchors) - 1:
            prices.append(anchors[-1][1])
            continue
        (t0, p0), (t1, p1) = anchors[seg], anchors[seg + 1]
        prices.append(p0 if t == t0 else p0 + (p1 - p0) * (t - t0) / (t1 - t0))
    return prices


def _square_wave_prices(end_min: int) -> list[float]:
    """Fixture 4's path: 1.02 for the first 30 min of each hour, else 0.98."""
    prices: list[float] = []
    for t in range(0, end_min + 1, GRID_MINUTES):
        if t == 0:
            prices.append(ENTRY_PRICE)
        else:
            prices.append(1.02 if (t % 60) < 30 else 0.98)
    return prices


def _seed_fixture(
    session,
    *,
    symbol: str,
    prices: list[float],
    depth_overrides: dict[int, float] | None = None,
) -> int:
    """Seed one asset whose snapshots are ``prices`` on the 5-min grid,
    plus a single feature row at T0 (the decision point under test).

    Depth is a constant $100k at every snapshot (so ``EV_f = price /
    (1 + f)`` and EV peaks sit at the spot-peak row) unless a fixture
    overrides it per-minute; trailing volume is a constant $50k, which
    makes the exit-window legs pass at f=0.02/0.10 and fail at f=0.25
    (20% slippage > the 10% cap) in every non-censored fixture whose
    depth is constant — Fixture 5B's thin-depth override is the one
    exception, and its s02 verdict is pinned there deliberately.
    """
    chain, source = seed_reference(session)
    asset = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Addr{symbol}11111111111111111111111111111111",
        symbol=symbol,
        name=symbol,
        first_seen_at=T0,
    )
    quote = upsert_asset(
        session,
        chain_id=chain.id,
        address=f"Quote{symbol}1111111111111111111111111111111",
        symbol="USDC",
        name="USD Coin",
        first_seen_at=T0 - timedelta(days=365),
    )
    pool, pair = upsert_pool_and_pair(
        session,
        chain_id=chain.id,
        dex_id="raydium",
        pair_address=f"Pair{symbol}1111111111111111111111111111111111",
        base_asset_id=asset.id,
        quote_asset_id=quote.id,
        created_at_source=T0,
    )
    overrides = depth_overrides or {}
    snapshots: list[models.MarketSnapshot] = []
    liquidity: list[models.LiquiditySnapshot] = []
    for index, price in enumerate(prices):
        minute = index * GRID_MINUTES
        ts = T0 + timedelta(minutes=minute)
        snapshots.append(
            models.MarketSnapshot(
                pair_id=pair.id,
                source_id=source.id,
                ts=ts,
                observed_at=ts,
                price_usd=price,
                volume_usd=VOLUME_USD,
                buys=10,
                sells=5,
            )
        )
        liquidity.append(
            models.LiquiditySnapshot(
                pool_id=pool.id,
                source_id=source.id,
                ts=ts,
                observed_at=ts,
                reserve_usd=overrides.get(minute, DEPTH_USD),
            )
        )
    session.add_all(snapshots)
    session.add_all(liquidity)
    session.add(
        models.Feature(
            asset_id=asset.id,
            decision_ts=T0,
            observed_at=T0,
            feature_name="event_fixture",
            feature_value=1.0,
            source_count=1,
            freshness_score=1.0,
            missing_flag=False,
            source_refs={},
        )
    )
    session.commit()
    return asset.id


def _run_fixture(
    session,
    *,
    symbol: str,
    prices: list[float],
    generation_minutes: int,
    depth_overrides: dict[int, float] | None = None,
) -> dict[str, str]:
    asset_id = _seed_fixture(session, symbol=symbol, prices=prices, depth_overrides=depth_overrides)
    return generate_event_labels(
        session,
        asset_id=asset_id,
        generation_ts=T0 + timedelta(minutes=generation_minutes),
    )


# ── expectation assertion ───────────────────────────────────────────────────


def _assert_labels(
    labels: dict[str, str],
    *,
    present: dict[str, str | float],
    absent: tuple[str, ...] = (),
) -> None:
    for label_type, expected in present.items():
        assert label_type in labels, f"missing label {label_type!r}; got {sorted(labels)}"
        actual = labels[label_type]
        if isinstance(expected, float):
            assert float(actual) == pytest.approx(expected, abs=1e-6), (
                f"{label_type}: expected {expected}, got {actual}"
            )
        else:
            assert actual == expected, f"{label_type}: expected {expected!r}, got {actual!r}"
    for label_type in absent:
        assert label_type not in labels, (
            f"label {label_type!r} must be absent, got {labels[label_type]!r}"
        )


def _complete(outcomes: dict[str, str | float]) -> dict[str, str | float]:
    return {LABEL_EVENT_COMPLETE: "1", LABEL_CENSORED: "0", **outcomes}


def _assert_censored(labels: dict[str, str]) -> None:
    """The censoring contract: bookkeeping only, NO outcome rows at all.

    In particular no ``ignition = "0"`` — a zero is a claim about a
    finished path, and this path is not finished.
    """
    _assert_labels(
        labels,
        present={LABEL_EVENT_COMPLETE: "0", LABEL_CENSORED: "1"},
        absent=OUTCOME_LABEL_TYPES,
    )


# ── Fixture 1 — 45-minute ignition to a confirmed peak ─────────────────────


def test_fixture_1_forty_five_minute_ignition(session) -> None:
    # Peak 2.60 at 45 min (tied at 50 min; earliest wins), confirmed at
    # the 6.1667h crossing of the 1.30 give-back line, trough 0.85 at 8h.
    prices = _prices_from_anchors(
        [(0, 1.0), (45, 2.6), (50, 2.6), (480, 0.85), (1440, 0.85)],
        end_min=1440,
    )
    labels = _run_fixture(session, symbol="EVF1", prices=prices, generation_minutes=1440)
    _assert_labels(
        labels,
        present=_complete(
            {
                "ignition": "1",
                "forward_max_gain_pct": 1.600000,
                "hours_to_peak": 0.750000,
                "collapse_confirmed": "1",
                "collapse": "0",
                "forward_max_drawdown_pct": -0.150000,
                "hours_to_trough": 8.000000,
                "executable_peak_gain_s02": 1.549020,
                "executable_peak_gain_s10": 1.363636,
                "executable_peak_gain_s25": 1.080000,
                "harvest_window_start_hours": 0.666667,
                "second_leg": "0",
                "exit_window_feasible_s02": "1",
                "exit_window_feasible_s10": "1",
                "exit_window_feasible_s25": "0",
            }
        ),
    )


# ── Fixture 2 — 3-week slow build to peak and collapse ─────────────────────


def test_fixture_2_three_week_slow_build(session) -> None:
    # The legacy 24h window labeled this point 0 throughout (largest
    # 24h slice gain ~ +10.5% < 20%): the canonical window-blindness
    # regression case. Peak +220% at 504h, collapse to -76% at 552h.
    prices = _prices_from_anchors(
        [(0, 1.0), (30240, 3.2), (33120, 0.24), (36000, 0.24)],
        end_min=36000,
    )
    labels = _run_fixture(session, symbol="EVF2", prices=prices, generation_minutes=36000)
    _assert_labels(
        labels,
        present=_complete(
            {
                "ignition": "1",
                "forward_max_gain_pct": 2.200000,
                "hours_to_peak": 504.000000,
                "collapse_confirmed": "1",
                "collapse": "1",
                "forward_max_drawdown_pct": -0.760000,
                "hours_to_trough": 552.000000,
                "executable_peak_gain_s02": 2.137255,
                "executable_peak_gain_s10": 1.909091,
                "executable_peak_gain_s25": 1.560000,
                "harvest_window_start_hours": 412.416667,
                "second_leg": "0",
                "exit_window_feasible_s02": "1",
                "exit_window_feasible_s10": "1",
                "exit_window_feasible_s25": "0",
            }
        ),
    )


# ── Fixture 3 — still rising at the 1008h cap (censored) ───────────────────


def test_fixture_3_still_rising_at_cap_is_censored(session) -> None:
    # +45% observed on a monotone rise, never peaked, never confirmed.
    # Coverage is dense (12,096 snapshots) — this is censoring because
    # the EVENT is unresolved at the cap, not an evidence failure, and
    # the two must not be merged. No outcome labels at all: the
    # would-be argmax is the cap snapshot itself and may not be
    # emitted as an outcome.
    prices = _prices_from_anchors([(0, 1.0), (60480, 1.45)], end_min=60480)
    labels = _run_fixture(session, symbol="EVF3", prices=prices, generation_minutes=60480)
    _assert_censored(labels)


# ── Fixture 4 — flat / no event (label 0, complete) ────────────────────────


def test_fixture_4_flat_full_cap_earns_zero(session) -> None:
    # The only legitimate way to earn a zero: the full cap elapses
    # with dense evidence and no qualifying event. The harvest window
    # is relative to the path's own (tiny) peak and opens on the first
    # forward row — asserted deliberately, not expected absent.
    prices = _square_wave_prices(end_min=60480)
    labels = _run_fixture(session, symbol="EVF4", prices=prices, generation_minutes=60480)
    _assert_labels(
        labels,
        present=_complete(
            {
                "ignition": "0",
                "forward_max_gain_pct": 0.020000,
                "hours_to_peak": 0.083333,
                "collapse_confirmed": "0",
                "collapse": "0",
                "forward_max_drawdown_pct": -0.020000,
                "hours_to_trough": 0.500000,
                "executable_peak_gain_s02": 0.000000,
                "executable_peak_gain_s10": -0.072727,
                "executable_peak_gain_s25": -0.184000,
                "harvest_window_start_hours": 0.083333,
                "second_leg": "0",
                "exit_window_feasible_s02": "1",
                "exit_window_feasible_s10": "1",
                "exit_window_feasible_s25": "0",
            }
        ),
    )


def test_fixture_4b_flat_48h_cannot_earn_zero(session) -> None:
    # Same flat path, observed for only 48h: no confirmed event, and
    # the cap has not elapsed — a rise could still begin at hour 500.
    # A no-event zero is a claim about all 1008 hours; 48 hours of
    # flat data cannot make it.
    prices = _square_wave_prices(end_min=2880)
    labels = _run_fixture(session, symbol="EVF4B", prices=prices, generation_minutes=2880)
    _assert_censored(labels)


# ── Fixture 5 — fake-out: +100% spike, instant retrace ─────────────────────


def test_fixture_5_fake_out_spike_confirms_under_current_constants(session) -> None:
    # PINNED FALSE POSITIVE: the existing confirmation logic calls
    # this one-print spike a confirmed peak — a 50% give-back from a
    # 2.00 peak lands exactly on the entry price (the crossing test is
    # effectively <=, pinned deliberately by landing the retrace on
    # the line), and "no recovery to 80% of peak within 4h" is
    # trivially satisfied by a price that never comes back. This test
    # asserts current behavior; it does not bless it. Changing the
    # verdict requires changing the confirmation constants — a policy
    # decision outside this spec.
    #
    # Also pinned: `collapse` ("0" — price never trades below entry)
    # and `collapse_confirmed` ("1") diverge; neither may be "fixed"
    # against the other.
    prices = _prices_from_anchors(
        [(0, 1.0), (55, 1.0), (60, 2.0), (65, 1.0), (1440, 1.0)],
        end_min=1440,
    )
    labels = _run_fixture(session, symbol="EVF5", prices=prices, generation_minutes=1440)
    _assert_labels(
        labels,
        present=_complete(
            {
                "ignition": "1",
                "forward_max_gain_pct": 1.000000,
                "hours_to_peak": 1.000000,
                "collapse_confirmed": "1",
                "collapse": "0",
                "forward_max_drawdown_pct": 0.000000,
                "hours_to_trough": 0.083333,
                "executable_peak_gain_s02": 0.960784,
                "executable_peak_gain_s10": 0.818182,
                "executable_peak_gain_s25": 0.600000,
                "harvest_window_start_hours": 1.000000,
                "second_leg": "0",
                "exit_window_feasible_s02": "1",
                "exit_window_feasible_s10": "1",
                "exit_window_feasible_s25": "0",
            }
        ),
    )


def test_fixture_5b_thin_depth_spike_inverts_ev_labels(session) -> None:
    # Identical prices to Fixture 5, but the spike print carries only
    # $2k of depth: its EV_10 is 0.333 against a flat row's 0.909 — a
    # peak you cannot sell into is not a peak. Spot-derived labels
    # are unchanged (confirmation keys off all rows regardless of
    # depth); EV-derived labels invert.
    #
    # exit_window_feasible_s02 inverts too, and that is pinned
    # deliberately (integration ruling, STATE.md gates stage): the
    # exit window is judged at each size's executable-peak row, and
    # at f=0.02 the thin spike row still wins the argmax (fill 1.0
    # vs a flat row's 0.9804) — where the depth leg (D >= 50% of the
    # episode's peak depth) fails, $2k < $50k. At f=0.10 the spike's
    # fill (0.333) loses to the flat rows (0.909), the peak row is a
    # deep row, and the verdict stays "1". The original expectation
    # ("1" for s02) assumed the constant-depth leg claim in
    # _seed_fixture's docstring, which the depth override voids;
    # production (seed writer and seam alike) computes "0".
    prices = _prices_from_anchors(
        [(0, 1.0), (55, 1.0), (60, 2.0), (65, 1.0), (1440, 1.0)],
        end_min=1440,
    )
    labels = _run_fixture(
        session,
        symbol="EVF5B",
        prices=prices,
        generation_minutes=1440,
        depth_overrides={60: 2_000.0},
    )
    _assert_labels(
        labels,
        present=_complete(
            {
                "ignition": "1",
                "forward_max_gain_pct": 1.000000,
                "hours_to_peak": 1.000000,
                "collapse_confirmed": "1",
                "collapse": "0",
                "forward_max_drawdown_pct": 0.000000,
                "hours_to_trough": 0.083333,
                "executable_peak_gain_s02": 0.000000,
                "executable_peak_gain_s10": -0.090909,
                "executable_peak_gain_s25": -0.200000,
                "harvest_window_start_hours": 0.083333,
                "second_leg": "0",
                "exit_window_feasible_s02": "0",
                "exit_window_feasible_s10": "1",
                "exit_window_feasible_s25": "0",
            }
        ),
    )


# ── Fixture 6 — double peak: two qualifying rises, one forward path ────────


def test_fixture_6_double_peak_gap_second_leg(session) -> None:
    # The label takes Peak B (global argmax, +266% at 12.0833h): one
    # decision point produces one label set describing the episode's
    # maximum excursion. Peak A is NOT this point's peak and is not a
    # separate event either — it survives only in `second_leg`, which
    # fires ONLY because the second rise gaps through the 1.5x
    # reference in a single step (a rise that first crosses the
    # reference without exceeding 1.5x would reset it — Fixture 6B).
    prices = _prices_from_anchors(
        [(0, 1.0), (120, 2.4), (360, 1.3), (720, 2.3), (725, 3.66), (1080, 0.9), (1440, 0.9)],
        end_min=1440,
    )
    labels = _run_fixture(session, symbol="EVF6", prices=prices, generation_minutes=1440)
    _assert_labels(
        labels,
        present=_complete(
            {
                "ignition": "1",
                "forward_max_gain_pct": 2.660000,
                "hours_to_peak": 12.083333,
                "collapse_confirmed": "1",
                "collapse": "0",
                "forward_max_drawdown_pct": -0.100000,
                "hours_to_trough": 18.000000,
                "executable_peak_gain_s02": 2.588235,
                "executable_peak_gain_s10": 2.327273,
                "executable_peak_gain_s25": 1.928000,
                "harvest_window_start_hours": 12.083333,
                "second_leg": "1",
                "exit_window_feasible_s02": "1",
                "exit_window_feasible_s10": "1",
                "exit_window_feasible_s25": "0",
            }
        ),
    )


def test_fixture_6b_double_peak_smooth_rise_resets_second_leg(session) -> None:
    # Reset control for Fixture 6: the second rise is a continuous
    # ramp, so EV climbs through the armed reference without
    # exceeding 1.5x it and `_second_leg`'s reset branch fires —
    # the reference is replaced and disarmed. Together 6/6B assert
    # that `second_leg` under the current constants detects GAP
    # second legs only; a smooth re-ascent through the prior peak
    # can never flag, however high it ends.
    prices = _prices_from_anchors(
        [(0, 1.0), (120, 2.4), (360, 1.3), (840, 3.66), (1200, 0.9), (1440, 0.9)],
        end_min=1440,
    )
    labels = _run_fixture(session, symbol="EVF6B", prices=prices, generation_minutes=1440)
    _assert_labels(
        labels,
        present=_complete(
            {
                "ignition": "1",
                "forward_max_gain_pct": 2.660000,
                "hours_to_peak": 14.000000,
                "collapse_confirmed": "1",
                "collapse": "0",
                "forward_max_drawdown_pct": -0.100000,
                "hours_to_trough": 20.000000,
                "executable_peak_gain_s02": 2.588235,
                "executable_peak_gain_s10": 2.327273,
                "executable_peak_gain_s25": 1.928000,
                "harvest_window_start_hours": 12.500000,
                "second_leg": "0",
                "exit_window_feasible_s02": "1",
                "exit_window_feasible_s10": "1",
                "exit_window_feasible_s25": "0",
            }
        ),
    )
