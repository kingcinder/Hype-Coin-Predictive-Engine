from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy import select

from common.config import get_settings
from common.enums import RiskBand
from common.forecast_denomination import collapse_feature_value
from common.time import utc_now
from storage import models
from storage.repository import record_health

if TYPE_CHECKING:
    from sqlalchemy.orm import Session


@dataclass(frozen=True)
class RiskAssessment:
    band: RiskBand
    score: float
    reasons: list[str] = field(default_factory=list)
    hard_reject: bool = False
    # Names of features that hit their silent default inside assess_risk()
    # (missing key, None, or non-numeric value) - E1 feature-completeness.
    missing_features: list[str] = field(default_factory=list)


def _feature(
    features: dict[str, float],
    name: str,
    default: float = 0.0,
    *,
    defaulted: set[str] | None = None,
) -> float:
    """Look up a feature, falling back to ``default`` when absent/unparseable.

    When ``defaulted`` is provided, ``name`` is added to it every time the
    fallback path is taken (missing key, ``None`` value, or non-numeric
    value).  The returned value is identical with or without tracking, so
    existing scoring behavior is preserved while callers can learn which
    inputs were actually missing instead of silently reading 0.0.
    """
    if name not in features:
        if defaulted is not None:
            defaulted.add(name)
        return default
    value = features[name]
    try:
        return float(value)
    except (TypeError, ValueError):
        if defaulted is not None:
            defaulted.add(name)
        return default


def mask_unreliable_forecast(session, features: dict[str, float]) -> tuple[dict[str, float], bool]:
    """Remove the collapse forecast while calibration bias is red."""
    health = session.scalar(
        select(models.SystemHealth)
        .where(
            models.SystemHealth.component == "forecast_calibration",
        )
        .order_by(models.SystemHealth.ts.desc())
        .limit(1)
    )
    red = health is not None and health.state == "red"
    if not red:
        return features, False
    masked = dict(features)
    # Both denominations of the collapse forecast are masked (S19): the
    # event-denominated feature must not leak past a red calibration any
    # more than the legacy 24h one may.
    masked.pop("collapse_probability_24h", None)
    masked.pop("collapse_probability_event", None)
    # The event-form scoring inputs come from the same forecast rows: a
    # masked (uncalibrated) forecast must not drive the research_priority
    # event-form delegation either — with the keys gone, compute_scores
    # falls back to the v1 expression.
    masked.pop("p_event", None)
    masked.pop("expected_peak_gain_pct", None)
    masked.pop("expected_hours_to_peak", None)
    record_health(
        session,
        component="risk_forecast_fallback",
        state="yellow",
        message=(
            "collapse_probability_24h/collapse_probability_event and the "
            "event-form scoring inputs masked while forecast_calibration is red"
        ),
        ts=utc_now(),
    )
    return masked, True


def _apply_reason_weights(
    base_points: float,
    reason: str,
    weights: dict[str, float],
) -> float:
    """Apply adaptive weight to a risk reason's base point contribution.

    Reasons that historically predict collapses get amplified; reasons
    that rarely predict collapses get dampened.  The weight is applied
    as a multiplier centered on 1.0 (no change).
    """
    if not weights:
        return base_points
    # Match reason against weight keys (normalized prefix match)
    key = reason.split(":")[0].strip()[:60]
    weight = weights.get(key, 1.0)
    return base_points * weight


# Default collapse-probability band boundaries (0.0–1.0 scale).  These are
# the pre-calibration defaults; once adaptive calibration data exists, the
# calibrator learns ML-specific probability thresholds directly from ML
# scorer outcomes (RiskOutcome.details["ml_risk_band"]).
_DEFAULT_PROB_YELLOW = 0.10
_DEFAULT_PROB_ORANGE = 0.30
_DEFAULT_PROB_RED = 0.50
_DEFAULT_PROB_BLACK = 0.75

# Explicit point weights for confirmed Solana controls. Unknown RPC evidence is
# tracked as missing by _feature and contributes no points.
_SOLANA_SAFETY_RULES: tuple[tuple[str, float, str], ...] = (
    ("solana_mint_authority_active", 20.0, "Solana mint authority remains active"),
    ("solana_freeze_authority_active", 25.0, "Solana freeze authority remains active"),
    ("solana_transfer_fee_enabled", 12.0, "Token-2022 transfer fee is configured"),
    ("solana_permanent_delegate_enabled", 20.0, "Token-2022 permanent delegate is configured"),
    ("solana_non_transferable_enabled", 10.0, "Token-2022 mint is non-transferable"),
    ("solana_default_account_frozen", 12.0, "Token-2022 accounts default to frozen"),
    ("solana_lp_unlocked", 18.0, "Parsed pool evidence shows LP tokens are unlocked"),
)


def band_from_collapse_probability(
    probability: float,
    *,
    session: Session | None = None,
) -> RiskBand:
    """Map a raw ML collapse probability (0.0–1.0) to a risk band.

    When a session is provided and adaptive calibration data exists, the
    yellow/orange/red boundaries come from the calibrator's ML-specific
    probability thresholds, which are learned directly from ML scorer
    outcomes — the ML scorer calibrates independently of the rule engine
    instead of borrowing bridged rule-engine score thresholds.  Without a
    session (or before the first calibration), the hardcoded defaults apply.

    The BLACK boundary stays fixed at 0.75 — it represents
    structural/hard-reject danger that should not drift.

    This is the single source of truth for ML-probability-to-band
    conversion; both ``scoring.engine`` and ``risk_engine.outcomes`` should
    call this function rather than duplicating thresholds.
    """
    yellow, orange, red = _DEFAULT_PROB_YELLOW, _DEFAULT_PROB_ORANGE, _DEFAULT_PROB_RED
    if session is not None:
        try:
            from risk_engine.calibrator import get_current_ml_thresholds

            yellow, orange, red = get_current_ml_thresholds(session)
        except Exception:  # noqa: BLE001 - calibration lookup must not break banding.
            yellow, orange, red = _DEFAULT_PROB_YELLOW, _DEFAULT_PROB_ORANGE, _DEFAULT_PROB_RED

    # Defensive: keep the band chain strictly ordered
    # YELLOW < ORANGE < RED < BLACK so no band can become unreachable or
    # collapse into its neighbor, even if a stale calibration row drifted.
    red = min(red, _DEFAULT_PROB_BLACK - 0.01)
    orange = min(orange, red - 0.01)
    yellow = min(yellow, orange - 0.01)

    if probability >= _DEFAULT_PROB_BLACK:
        return RiskBand.BLACK
    if probability >= red:
        return RiskBand.RED
    if probability >= orange:
        return RiskBand.ORANGE
    if probability >= yellow:
        return RiskBand.YELLOW
    return RiskBand.GREEN


def assess_risk(
    features: dict[str, float],
    *,
    session: Session | None = None,
) -> RiskAssessment:
    """Assess risk using adaptive thresholds when calibration data exists.

    When a session is provided and calibration data is available, the band
    thresholds are learned from historical outcomes instead of using the
    hardcoded defaults.  The reason weights are also applied adaptively.
    """
    settings = get_settings()
    reasons: list[str] = []
    risk_points = 0.0
    hard_reject = False
    # E1: track which rule-engine inputs silently fell back to defaults.
    defaulted: set[str] = set()

    # Load adaptive thresholds and reason weights if session is available
    yellow_threshold = 25.0
    orange_threshold = 50.0
    red_threshold = 75.0
    reason_weights: dict[str, float] = {}
    if session is not None:
        try:
            from risk_engine.calibrator import get_current_thresholds, get_reason_weights

            yellow_threshold, orange_threshold, red_threshold = get_current_thresholds(session)
            reason_weights = get_reason_weights(session)
        except Exception:  # noqa: BLE001 - calibration lookup must not break scoring.
            pass

    liquidity = _feature(features, "liquidity_depth", defaulted=defaulted)
    suspicious_flags = _feature(features, "suspicious_contract_flags", defaulted=defaulted)
    concentration = _feature(features, "top_holder_concentration", defaulted=defaulted)
    pair_age = _feature(features, "pair_age_minutes", defaulted=defaulted)
    spread = _feature(features, "spread_estimate", defaulted=defaulted)
    buy_sell_ratio = _feature(features, "buy_sell_ratio", 1.0, defaulted=defaulted)
    holder_count = _feature(features, "holder_count", defaulted=defaulted)
    volatility = _feature(features, "volatility", defaulted=defaulted)
    withdrawal_signal = _feature(features, "liquidity_withdrawal_signal", defaulted=defaulted)
    lp_removal_signal = _feature(features, "lp_removal_signal", defaulted=defaulted)
    recidivism = _feature(features, "recidivism_score", defaulted=defaulted)
    # Denomination-aware (S19): the event-denominated feature supersedes
    # the legacy 24h one. Missing-reporting continuity: when neither is
    # usable, the legacy key is what lands in ``defaulted``, as before.
    _collapse_value, collapse_denomination = collapse_feature_value(features)
    if _collapse_value is None:
        defaulted.add("collapse_probability_24h")
        collapse_probability = 0.0
        collapse_denomination = "24h"
    else:
        collapse_probability = _collapse_value
    lifecycle_phase = _feature(features, "lifecycle_phase", 1.0, defaulted=defaulted)
    drawdown = _feature(features, "drawdown_from_24h_peak", defaulted=defaulted)

    for feature_name, points, reason in _SOLANA_SAFETY_RULES:
        # FeatureFactory owns applicability and missing tracking for these
        # chain-specific inputs; an absent key here is neutral for callers
        # that provide a non-Solana feature vector.
        if _feature(features, feature_name) >= 1.0:
            weighted_points = _apply_reason_weights(points, reason, reason_weights)
            risk_points += weighted_points
            reasons.append(f"{reason} (+{weighted_points:.1f} risk points)")

    if lifecycle_phase >= 4:
        pts = _apply_reason_weights(25.0, "Lifecycle collapse phase", reason_weights)
        risk_points += pts
        reasons.append("Lifecycle state machine reached collapse phase")
    elif lifecycle_phase >= 3:
        pts = _apply_reason_weights(10.0, "Lifecycle saturation phase", reason_weights)
        risk_points += pts
        reasons.append("Lifecycle state machine reached saturation phase")

    # PITFIX 2026-11-13: a missing liquidity_depth reads as 0.0 via _feature,
    # and 0.0 used to hard-reject every token with no liquidity evidence into
    # BLACK (4183/4224 outcomes were BLACK). Missing is unknown, not zero
    # liquidity: add a bounded unknown-liquidity penalty, do NOT hard-reject.
    # An explicitly-observed 0 / low liquidity still hard-rejects as before.
    if "liquidity_depth" in defaulted:
        pts = _apply_reason_weights(10.0, "Liquidity unknown", reason_weights)
        risk_points += pts
        reasons.append("Liquidity depth unknown (missing, not zero)")
    elif liquidity <= 0 or liquidity < settings.black_min_liquidity_usd:
        hard_reject = True
        # Proportional: 45 points at zero, ramping down toward the threshold
        liquidity_ratio = (
            min(1.0, liquidity / max(settings.black_min_liquidity_usd, 1.0))
            if liquidity > 0
            else 0.0
        )
        pts = _apply_reason_weights(
            45.0 * (1.0 - liquidity_ratio), "Pair liquidity below hard minimum", reason_weights
        )
        risk_points += pts
        reasons.append(f"Pair liquidity below hard minimum: ${liquidity:,.0f}")
    elif liquidity < settings.min_validated_liquidity_usd:
        # Proportional: 18 points at zero, linearly decreasing to 0 at threshold
        liquidity_ratio = liquidity / max(settings.min_validated_liquidity_usd, 1.0)
        pts = _apply_reason_weights(18.0 * (1.0 - liquidity_ratio), "Low liquidity", reason_weights)
        risk_points += pts
        reasons.append(f"Liquidity below validated speculative threshold: ${liquidity:,.0f}")

    if suspicious_flags >= 1:
        base = min(50, suspicious_flags * 20)
        pts = _apply_reason_weights(float(base), "Suspicious contract flags", reason_weights)
        risk_points += pts
        reasons.append(f"Suspicious contract/risk flags present: {suspicious_flags:.0f}")
    if suspicious_flags >= 3:
        hard_reject = True
        reasons.append("Multiple suspicious flags trigger hard reject")

    if withdrawal_signal >= 1:
        pts = _apply_reason_weights(25.0, "Liquidity withdrawal", reason_weights)
        risk_points += pts
        reasons.append(f"On-chain liquidity withdrawal detected: {withdrawal_signal:.0f} event(s)")
        if liquidity < settings.min_validated_liquidity_usd:
            hard_reject = True
            reasons.append("Liquidity withdrawal with a shallow book triggers hard reject")

    if lp_removal_signal >= 1:
        base = min(35.0, lp_removal_signal * 20.0)
        pts = _apply_reason_weights(base, "LP removal", reason_weights)
        risk_points += pts
        reasons.append(
            f"On-chain LP burn/withdrawal watcher detected {lp_removal_signal:.0f} "
            "fresh removal event(s)"
        )
        if liquidity < settings.min_validated_liquidity_usd:
            hard_reject = True
            reasons.append("Fresh LP removal with a shallow book triggers hard reject")

    if recidivism >= 60:
        pts = _apply_reason_weights(15.0, "Recidivism", reason_weights)
        risk_points += pts
        reasons.append(
            f"Launch wallets match known pump-and-dump clusters (recidivism {recidivism:.0f}/100)"
        )

    # The collapse-probability contribution graduates with the ML band:
    # an ORANGE band adds a smaller elevated-collapse amount, while RED and
    # BLACK add the full amount.  Using the shared band mapper keeps the rule
    # engine and the ML band mapping fully consistent instead of diverging on
    # a hardcoded threshold that matched no band boundary.
    collapse_band = band_from_collapse_probability(collapse_probability, session=session)
    # The reason text carries the probability's denomination (S19): an
    # event-denominated probability is not "within 24h".
    horizon_phrase = "over the event horizon" if collapse_denomination == "event" else "within 24h"
    if collapse_band.value in (RiskBand.RED.value, RiskBand.BLACK.value):
        pts = _apply_reason_weights(20.0, "Collapse probability", reason_weights)
        risk_points += pts
        reasons.append(
            f"Forecast model assigns {collapse_probability:.0%} collapse probability "
            f"{horizon_phrase}"
        )
    elif collapse_band.value == RiskBand.ORANGE.value:
        pts = _apply_reason_weights(10.0, "Collapse probability", reason_weights)
        risk_points += pts
        reasons.append(
            "Forecast model assigns elevated "
            f"{collapse_probability:.0%} collapse probability {horizon_phrase}"
        )

    # Ticket 1 step 3 (M4): price action itself is a risk input. A token
    # down hard from its 24h peak is collapsing by any trading definition
    # even when reported liquidity is intact and no lifecycle or
    # withdrawal event has fired yet.
    if drawdown >= 0.50:
        pts = _apply_reason_weights(25.0, "Price drawdown from 24h peak", reason_weights)
        risk_points += pts
        reasons.append(f"Price down {drawdown:.0%} from its 24h peak")
    elif drawdown >= 0.25:
        pts = _apply_reason_weights(10.0, "Price drawdown from 24h peak", reason_weights)
        risk_points += pts
        reasons.append(f"Price down {drawdown:.0%} from its 24h peak")

    if concentration >= 0.90:
        hard_reject = True
        # Proportional: 35 at 100%, decreasing to 0 at 90%
        conc_ratio = (concentration - 0.90) / 0.10  # 0.0 at 0.90, 1.0 at 1.00
        pts = _apply_reason_weights(
            35.0 * conc_ratio, "Extreme top-holder concentration", reason_weights
        )
        risk_points += pts
        reasons.append(f"Extreme top-holder concentration: {concentration:.2%}")
    elif concentration >= 0.60:
        # Proportional: 20 at 90%, decreasing to 0 at 60%
        conc_ratio = (concentration - 0.60) / 0.30  # 0.0 at 0.60, 1.0 at 0.90
        pts = _apply_reason_weights(20.0 * conc_ratio, "Holder concentration", reason_weights)
        risk_points += pts
        reasons.append(f"High top-holder concentration: {concentration:.2%}")

    # PITFIX 2026-11-13: same missing-vs-zero rule for pair_age. A missing
    # pair_age defaults to 0.0, which used to hard-reject with low liquidity.
    # Skip the rule entirely when pair_age is missing.
    if "pair_age_minutes" in defaulted:
        pass
    elif pair_age < 10 and liquidity < settings.min_validated_liquidity_usd:
        hard_reject = True
        # Proportional: 25 points at age=0, decreasing to 0 at age=10
        age_ratio = pair_age / 10.0
        pts = _apply_reason_weights(
            25.0 * (1.0 - age_ratio), "Pair too new with insufficient depth", reason_weights
        )
        risk_points += pts
        reasons.append("Pair too new with insufficient depth")

    if spread > 10:
        # Proportional: ramp from 0 at spread=10 to 12 at spread=25+
        spread_extra = min(15.0, spread - 10.0) / 15.0  # 0.0 at 10, 1.0 at 25+
        pts = _apply_reason_weights(12.0 * spread_extra, "Spread", reason_weights)
        risk_points += pts
        reasons.append(f"Estimated spread/liquidity friction is high: {spread:.2f}")

    if buy_sell_ratio < 0.25:
        # Proportional: 10 points at ratio=0, decreasing to 0 at ratio=0.25
        sell_ratio = buy_sell_ratio / 0.25
        pts = _apply_reason_weights(10.0 * (1.0 - sell_ratio), "Sell pressure", reason_weights)
        risk_points += pts
        reasons.append(f"Sell pressure dominates buy flow: buy/sell={buy_sell_ratio:.2f}")

    if holder_count and holder_count < 50 and liquidity < settings.min_validated_liquidity_usd:
        pts = _apply_reason_weights(15.0, "Low holder count", reason_weights)
        risk_points += pts
        reasons.append(f"Low holder count for promoted watch status: {holder_count:.0f}")

    if volatility > 30:
        # Proportional: ramp from 0 at vol=30 to 8 at vol=60+
        vol_extra = min(30.0, volatility - 30.0) / 30.0  # 0.0 at 30, 1.0 at 60+
        pts = _apply_reason_weights(8.0 * vol_extra, "Volatility", reason_weights)
        risk_points += pts
        reasons.append(f"Extreme short-window volatility: {volatility:.2f}")

    # PITFIX 2026-11-13, strengthened in R3 P1-2: insufficient evidence
    # cannot be GREEN. A token with many rule inputs missing was previously
    # scored GREEN (10 pts from the unknown-liquidity penalty alone) once the
    # missing-liquidity hard-reject was removed. The original +2 pts/input
    # capped at 20 did not guarantee that: 11 of 13 inputs missing with clean
    # present features scored 20.0, still GREEN. Use +3 pts per missing rule
    # input, capped at 30, so 9+ missing inputs on their own reach the YELLOW
    # threshold (25.0). The penalty stays continuous - no hard floor spiking
    # tokens at exactly 25.0 - and explicit evidence still drives the band
    # above this.
    if defaulted:
        missing_penalty = min(30.0, len(defaulted) * 3.0)
        risk_points += missing_penalty
        reasons.append(
            "Insufficient evidence: "
            f"{len(defaulted)} rule inputs missing"
            f" (+{missing_penalty:.0f} risk points)"
        )
    score = max(0.0, min(100.0, risk_points))
    if hard_reject:
        # Hard reject forces BLACK band. The score is floored at 40.0 so
        # downstream consumers (dashboards, alerts) never see a contradictory
        # low-risk score for a hard-rejected token — but the floor is well
        # below the old 90.0, preserving proportional variance.
        score = max(score, 40.0)
        return RiskAssessment(
            RiskBand.BLACK, score, reasons, True, missing_features=sorted(defaulted)
        )
    if score >= red_threshold:
        return RiskAssessment(RiskBand.RED, score, reasons, missing_features=sorted(defaulted))
    if score >= orange_threshold:
        return RiskAssessment(RiskBand.ORANGE, score, reasons, missing_features=sorted(defaulted))
    if score >= yellow_threshold:
        return RiskAssessment(RiskBand.YELLOW, score, reasons, missing_features=sorted(defaulted))
    return RiskAssessment(
        RiskBand.GREEN,
        score,
        reasons or ["No major structural danger detected"],
        missing_features=sorted(defaulted),
    )
