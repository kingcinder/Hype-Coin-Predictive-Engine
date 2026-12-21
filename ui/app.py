from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlencode

import pandas as pd
import plotly.express as px
import streamlit as st

from common.config import get_settings
from ui.api_client import (
    api_get,
    api_get_silent,
    api_post,
    api_status,  # noqa: F401
)
from ui.gmgn import gmgn_link_html, gmgn_token_url
from ui.live import engine_snapshot, start_engine_subscriber
from ui.theme import apply_dark_theme, inject_theme

try:
    NARRATIVE_DEV_ACTIVITY_REFRESH_SECONDS = max(
        5, int(os.getenv("NARRATIVE_DEV_ACTIVITY_REFRESH_SECONDS", "30"))
    )
except ValueError:
    NARRATIVE_DEV_ACTIVITY_REFRESH_SECONDS = 30

try:
    UI_REFRESH_SECONDS = max(5, int(os.getenv("UI_REFRESH_SECONDS", "30")))
except ValueError:
    UI_REFRESH_SECONDS = 30

VALIDATION_FIELD_REPORT_URL = (
    "https://github.com/kingcinder/Hype-Coin-Predictive-Engine/blob/main/"
    "docs/validation-field-report.md"
)


def _app_version() -> str:
    """Read the package version from pyproject.toml (single source of truth)."""
    try:
        import tomllib

        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(project_root, "pyproject.toml"), "rb") as handle:
            return tomllib.load(handle).get("project", {}).get("version", "0.0.0")
    except Exception:  # noqa: BLE001 - fall back to a static default.
        return "0.0.0"


APP_VERSION = _app_version()

# ── Sidebar navigation: grouped sections with icons ────────────────────────
NAV_SECTIONS: list[tuple[str, list[str]]] = [
    (
        "Overview",
        ["Command Center", "Engine Control", "Health & Diagnostics"],
    ),
    (
        "Intelligence",
        [
            "Top Hype Tokens",
            "Top Research Candidates",
            "Risk Console",
            "Forecast",
            "Confidence Dashboard",
            "Independent Market Analysis",
        ],
    ),
    (
        "Token Deep Dive",
        [
            "Token Detail Page",
            "Why It Ranked",
            "What Changed",
            "Historical Similar Setups",
        ],
    ),
    (
        "Radar",
        [
            "Ignition Radar",
            "Prelaunch Queue",
            "Narrative Radar",
            "Catalyst Timetable",
            "Syndicate Fingerprint",
            "Lifecycle Radar",
            "Narrative Dev-Activity",
        ],
    ),
    ("Crawlers", ["Night Crawlers"]),
    (
        "Operations",
        [
            "Data Lake",
            "Webhook Manager",
            "RPC Pool Status",
            "Archive & Retention",
            "Backtest & Drift",
            "Validation Integrity",
            "Feed Health",
            "Live Ops Console",
            "Trading",
            "Alerts",
        ],
    ),
]

VIEW_ICONS: dict[str, str] = {
    "Command Center": "🛰️",
    "Engine Control": "🎛️",
    "Health & Diagnostics": "🩺",
    "Top Hype Tokens": "🔥",
    "Top Research Candidates": "🎯",
    "Risk Console": "⚠️",
    "Forecast": "🔮",
    "Confidence Dashboard": "📈",
    "Independent Market Analysis": "📊",
    "Token Detail Page": "🔎",
    "Why It Ranked": "🧠",
    "What Changed": "🔄",
    "Historical Similar Setups": "🕰️",
    "Ignition Radar": "⚡",
    "Prelaunch Queue": "🚀",
    "Narrative Radar": "📡",
    "Catalyst Timetable": "🗓️",
    "Syndicate Fingerprint": "🕵️",
    "Lifecycle Radar": "♻️",
    "Narrative Dev-Activity": "👥",
    "Night Crawlers": "🕷️",
    "Data Lake": "🗄️",
    "Webhook Manager": "🔗",
    "RPC Pool Status": "🌐",
    "Archive & Retention": "📦",
    "Backtest & Drift": "🧪",
    "Validation Integrity": "🛡️",
    "Feed Health": "❤️",
    "Live Ops Console": "🖥️",
    "Trading": "💸",
    "Alerts": "🔔",
}

# ── Risk-band display badges ───────────────────────────────────────────────
BAND_EMOJI: dict[str, str] = {
    "BLACK": "⬛",
    "RED": "🟥",
    "ORANGE": "🟧",
    "YELLOW": "🟨",
    "GREEN": "🟩",
}


def _band_cell(band: Any) -> str:
    """Render a risk band as an emoji badge + label for table display."""
    emoji = BAND_EMOJI.get(str(band), "")
    return f"{emoji} {band}".strip() if emoji else str(band)


def _fmt_bytes(n: float) -> str:
    """Human-readable byte size for the system resource strip."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def _forecast_denominations(data: list[dict[str, Any]]) -> set[str]:
    """Denominations present in a /forecasts payload (S19).

    Rows written before the event-based redesign carry no denomination
    (or ``"24h"``): their probabilities and expected hours are 24h-window
    quantities. Event rows are denominated over the event span.
    """
    return {str(row.get("denomination") or "24h") for row in data}


def _forecasts_caption(data: list[dict[str, Any]]) -> str:
    """Caption for the forecasts table, honest about denomination (S19)."""
    denominations = _forecast_denominations(data)
    if denominations == {"event"}:
        return (
            "Experimental event-horizon phase-transition estimates: probabilities are "
            "denominated over each asset's event span (up to the 1008h cap), not a "
            "fixed 24h window. They are unvalidated and have not demonstrated "
            "out-of-sample edge; see the Validation view and field report."
        )
    if "event" in denominations:
        return (
            "Experimental phase-transition estimates with mixed denominations: rows "
            "marked 'event' are denominated over the event span (up to the 1008h "
            "cap); rows marked '24h' are legacy 24h-window estimates. They are "
            "unvalidated and have not demonstrated out-of-sample edge; see the "
            "Validation view and field report."
        )
    return (
        "Experimental 24h phase-transition estimates. They are unvalidated and have not "
        "demonstrated out-of-sample edge; see the Validation view and field report."
    )


def _forecast_option_label(row: dict[str, Any]) -> str:
    """Selectbox label for one forecast row, with its denomination (S19)."""
    basis = "event" if row.get("denomination") == "event" else "24h"
    return (
        f"{row.get('symbol')} | {row.get('chain')} | "
        f"collapse={float(row.get('p_collapse_24h') or 0.0):.1%} ({basis}) | id={row.get('id')}"
    )


def render_score_drift_badge() -> None:
    """Compact red-vs-ok badge for the score-drift alarm, for any view.

    Mirrors the full drift card on Health & Diagnostics in one line so a
    stale-score incident is visible from Feed Health / Live Ops Console
    without navigating. ``api_get_silent`` keeps it quiet pre-probe and
    while the API is down — the full card owns the explanatory copy.
    """
    latest = api_get_silent("/score-drift/latest")
    if latest is None:
        return
    state = latest.get("state") or "unknown"
    stamp = str(latest.get("ts") or "")[:16]
    palette = {"ok": "#00ff88", "yellow": "#eab308", "red": "#ff4444"}
    color = palette.get(state, "#8890a0")
    if state == "red":
        text = (
            "🚨 <b>STALE SCORES — won't match the live formula</b> · "
            "review movers with <code>make rescore-compare</code> · see "
            "<b>Health &amp; Diagnostics</b> for the drift card"
        )
    elif state == "yellow":
        text = (
            "⚠️ <b>Score drift: divergence trending</b> — run "
            "<code>make rescore-compare</code> before it crosses red"
        )
    elif state == "ok":
        text = "✅ Score drift: persisted risk matches the live formula"
    else:
        text = f"Score-drift state: {state}"
    if stamp:
        text += f" <span style='color:#6b7280;'>· {stamp}</span>"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;padding:6px 12px;'
        f"margin-bottom:10px;border:1px solid {color};border-left:4px solid {color};"
        f'border-radius:8px;background:rgba(0,0,0,0.25);font-size:0.82rem;">'
        f"<span style='color:{color};'>{text}</span>"
        "</div>",
        unsafe_allow_html=True,
    )


@st.fragment(run_every=3)
def render_engine_banner() -> None:
    """Persistent live engine-status banner at the top of every view.

    Reads the server-side SSE snapshot (``ui.live``) so the phase, iteration,
    and pulsing scan indicator update the instant the engine pushes a change
    — no polling round-trips and no iframe bridge.  Falls back to a silent
    ``/engine/status`` probe until the SSE connection warms up.
    """
    engine = engine_snapshot() or api_get_silent("/engine/status") or {}
    status = engine.get("status", "unknown")
    scan = engine.get("scan") or {}
    phase = scan.get("phase", "idle")
    iteration = scan.get("iteration", 0)
    phase_message = scan.get("phase_message", "")
    error = scan.get("error_message")
    uptime = engine.get("uptime_sec")

    phase_colors = {
        "idle": "#00ff88",
        "completed": "#00ff88",
        "scanning": "#00d4ff",
        "forecasting": "#00d4ff",
        "retention": "#00d4ff",
        "bootstrapping": "#ffaa00",
        "error": "#ff4444",
    }
    color = phase_colors.get(phase, "#8890a0")
    pulsing = phase in ("scanning", "forecasting", "retention", "bootstrapping")
    anim = "animation:glowPulse 1.2s ease-in-out infinite;" if pulsing else ""
    uptime_txt = f"{int(uptime // 3600)}h {int(uptime % 3600 // 60)}m" if uptime else "—"
    message = phase_message or error or ("idle — waiting for next scan" if phase == "idle" else "")
    pill_cls = "ok" if status not in ("error", "stopped") else "error"
    st.markdown(
        f'<div class="sc-banner" style="display:flex;align-items:center;gap:12px;'
        f"padding:8px 14px;margin-bottom:10px;border:1px solid {color};"
        f'border-radius:10px;background:rgba(0,0,0,0.25);">'
        f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{color};{anim}"></span>'
        f'<b style="color:{color};letter-spacing:0.08em;">{phase.upper()}</b>'
        f'<span style="color:#8890a0;font-size:0.8rem;">iter {iteration}</span>'
        f'<span style="color:#8890a0;font-size:0.8rem;">uptime {uptime_txt}</span>'
        f'<span style="color:#e0e0e0;font-size:0.8rem;flex:1;">{message}</span>'
        f'<span class="sc-pill sc-pill-{pill_cls}">{status.upper()}</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    # LIVE watchdog phase state from the SSE feed: show which phases are
    # currently wedged (a run was abandoned past its deadline and the loop is
    # skipping it) the moment it happens — no persisted alarm row required.
    watchdog = engine.get("watchdog") or {}
    wedged_phases = [
        p
        for p in (watchdog.get("phases") or [])
        if p.get("in_flight") or p.get("consecutive_skips", 0) > 0
    ]
    if wedged_phases:
        detail = ", ".join(
            f"{p.get('stage')} (skips {p.get('consecutive_skips', 0)})" for p in wedged_phases
        )
        st.warning(
            f"⏳ **Watchdog wedged: {detail}** — these phases exceeded their "
            "deadline and are still running in the background; iterations are "
            "being **skipped**. See **Feed Health > Watchdog alarms**."
        )

    # Surface a recent phase-watchdog timeout on EVERY view (not just Feed
    # Health / Archive & Retention), so a phase that was abandoned after its
    # deadline is obvious without opening logs. Rendered only while an alarm
    # exists; the full list lives in Feed Health > Watchdog alarms.
    alarms = api_get_silent("/watchdog/alarms", params={"limit": 1}, timeout=2.0)
    if alarms:
        latest = alarms[0]
        component = latest.get("component", "phase")
        ts = latest.get("ts") or ""
        st.warning(
            f"🚨 **{component} watchdog timeout** — a phase exceeded its deadline "
            f"and was abandoned in the background ({str(ts)[:16]}). See "
            "**Feed Health > Watchdog alarms**."
        )


@st.fragment(run_every=UI_REFRESH_SECONDS)
def render_system_strip() -> None:
    """Dark-themed persistent system resource strip shown across all views.

    Distinct from the engine banner: DB size, process memory/CPU, uptime,
    and LLM status — the resource health of the process serving the GUI.
    """
    import os

    import psutil

    process = psutil.Process()
    mem = process.memory_info()
    db_size = 0
    for candidate in ("serpent.db", "/app/data/serpent.db"):
        if os.path.exists(candidate):
            db_size = os.path.getsize(candidate)
            break
    llm = api_get_silent("/llm/health") or {}
    engine = engine_snapshot() or api_get_silent("/engine/status") or {}
    uptime = engine.get("uptime_sec")
    uptime_txt = f"{int(uptime // 3600)}h {int(uptime % 3600 // 60)}m" if uptime else "—"
    if llm.get("connected"):
        llm_txt = "CONNECTED"
    elif not llm.get("enabled", True):
        llm_txt = "DISABLED"
    else:
        llm_txt = "OFFLINE"
    cells = [
        ("DB", _fmt_bytes(db_size)),
        ("MEM", _fmt_bytes(mem.rss)),
        ("CPU", f"{process.cpu_percent(interval=None):.0f}%"),
        ("UPTIME", uptime_txt),
        ("LLM", llm_txt),
    ]
    html = (
        '<div style="display:flex;flex-wrap:wrap;gap:10px;padding:6px 14px;'
        "margin-bottom:14px;border:1px solid #2a3050;border-radius:10px;"
        'background:rgba(26,31,46,0.6);">'
    )
    for label, value in cells:
        html += (
            f'<span style="font-size:0.7rem;letter-spacing:0.1em;color:#8890a0;">'
            f"{label}&nbsp;<b style='color:#00ff88;'>{value}</b></span>"
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def score_frame(
    path: str,
    *,
    include_black: bool = False,
    limit: int = 25,
    order_by: str | None = None,
) -> pd.DataFrame:
    params: dict[str, object] = {"include_black": include_black, "limit": limit}
    if order_by:
        params["order_by"] = order_by
    data = api_get(path, params=params)
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)


def score_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("No score snapshot exists yet. Run ingestion and scoring, or seed fixture data.")
        return
    columns = [
        "asset_id",
        "chain",
        "symbol",
        "address",
        "hype",
        "risk_band",
        "risk",
        "liquidity_access",
        "confidence",
        "uncertainty",
        "research_priority",
    ]
    display = df[columns].copy()
    display["GMGN"] = [
        gmgn_token_url(chain, address)
        for chain, address in zip(display.chain, display.address, strict=True)
    ]
    if "risk_band" in display.columns:
        display["risk_band"] = display["risk_band"].map(_band_cell)
    unvalidated_help = (
        "This score family has no ground truth in the current evaluation. "
        f"[Read the validation field report]({VALIDATION_FIELD_REPORT_URL})."
    )
    column_config = {
        "address": st.column_config.TextColumn("CA", width="medium"),
        "GMGN": st.column_config.LinkColumn("GMGN", display_text="↗", help="Open token on GMGN"),
        "hype": st.column_config.NumberColumn("Hype · unvalidated", help=unvalidated_help),
        "liquidity_access": st.column_config.NumberColumn(
            "Liquidity · unvalidated", help=unvalidated_help
        ),
        "research_priority": st.column_config.NumberColumn(
            "Priority · unvalidated", help=unvalidated_help
        ),
    }
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config=column_config,
    )


def render_unvalidated_score_badge() -> None:
    """Show an accessible badge with a report link and hover explanation."""
    st.markdown(
        f'<a href="{VALIDATION_FIELD_REPORT_URL}" target="_blank" '
        'title="These six score families have no ground truth in the current evaluation. '
        'Open docs/validation-field-report.md for methodology." '
        'style="display:inline-block;padding:3px 8px;border:1px solid #e1a900;'
        "border-radius:999px;color:#ffd166;font-size:0.75rem;font-weight:700;"
        'text-decoration:none;">⚠ UNVALIDATED SCORE FAMILIES</a>',
        unsafe_allow_html=True,
    )


def heat_graph(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("Heat graph needs scored tokens. No nodes are available yet.")
        return
    plot_df = df.copy()
    plot_df["risk_size"] = plot_df["risk"].clip(lower=8)
    fig = px.scatter(
        plot_df,
        x="liquidity_access",
        y="research_priority",
        size="confidence",
        color="hype",
        symbol="risk_band",
        hover_name="symbol",
        hover_data=["chain", "asset_id", "risk", "uncertainty"],
        color_continuous_scale="Inferno",
        labels={
            "liquidity_access": "Liquidity access",
            "research_priority": "Research priority",
            "hype": "Hype heat",
            "confidence": "Confidence halo",
            "risk_band": "Risk border",
        },
    )
    fig.update_layout(height=460, margin=dict(l=20, r=20, t=30, b=20))
    apply_dark_theme(fig)
    st.plotly_chart(fig, width="stretch")


def token_selector(df: pd.DataFrame) -> int | None:
    if df.empty:
        return None
    options = {
        f"{row.symbol} | {row.chain} | {str(getattr(row, 'address', ''))[:12]}… | "
        f"id={row.asset_id} | risk={row.risk_band}": int(row.asset_id)
        for row in df.itertuples(index=False)
    }
    label = st.selectbox("Token", list(options.keys()))
    return options[label]


def _render_llm_narrative(result: dict[str, Any]) -> None:
    """Render a cached ``/llm/predict`` response as the LLM Narrative panel."""
    summary = (result.get("narrative_summary") or "").strip()
    risk = (result.get("risk_assessment") or "").strip()
    if not summary and not risk:
        st.info("The LLM returned no narrative for this token.")
        return
    if summary:
        st.markdown(f"**Narrative**  \n{summary}")
    if risk:
        st.markdown(f"**Risk assessment**  \n{risk}")
    factors = result.get("key_factors") or []
    if factors:
        st.markdown("**Key factors**")
        for factor in factors:
            st.write(f"- {factor}")
    deltas = [
        f"{label} {float(result[key]):+.1f}"
        for label, key in (
            ("hype", "hype_delta"),
            ("risk", "risk_delta"),
            ("confidence", "confidence_delta"),
        )
        if result.get(key) not in (None, 0, 0.0)
    ]
    meta: list[str] = []
    if result.get("llm_model"):
        meta.append(str(result["llm_model"]))
    if result.get("latency_ms") is not None:
        meta.append(f"{result['latency_ms']:.0f} ms")
    if result.get("cached"):
        meta.append("cached")
    if deltas:
        meta.append("deltas: " + ", ".join(deltas))
    if meta:
        st.caption(" · ".join(meta))


def _render_solana_safety(safety: dict[str, Any] | None) -> None:
    if not safety:
        return
    st.markdown("**Solana Safety Evidence**")
    st.caption(
        f"RPC status: {safety.get('status', 'unknown')} · "
        f"observed: {safety.get('observed_at', 'unknown')}"
    )
    evidence = safety.get("evidence") or {}

    def state(value: object, *, active_word: str = "Enabled") -> str:
        if value is None:
            return "Unknown"
        return active_word if value is True else "Disabled"

    rows = [
        {
            "Evidence": "Mint authority",
            "Value": state(evidence.get("mint_authority_active"), active_word="Active"),
        },
        {
            "Evidence": "Freeze authority",
            "Value": state(evidence.get("freeze_authority_active"), active_word="Active"),
        },
        {"Evidence": "Supply (raw units)", "Value": evidence.get("supply", "Unknown")},
        {"Evidence": "Decimals", "Value": evidence.get("decimals", "Unknown")},
        {"Evidence": "Transfer fee", "Value": state(evidence.get("transfer_fee_enabled"))},
        {
            "Evidence": "Permanent delegate",
            "Value": state(evidence.get("permanent_delegate_enabled")),
        },
        {"Evidence": "Non-transferable", "Value": state(evidence.get("non_transferable_enabled"))},
        {
            "Evidence": "Default account frozen",
            "Value": state(evidence.get("default_account_frozen")),
        },
        {"Evidence": "LP status", "Value": evidence.get("lp_status", "unknown")},
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_token_detail(asset_id: int | None) -> None:
    if asset_id is None:
        st.info("Select a scored token to inspect details.")
        return
    data = api_get(f"/tokens/{asset_id}")
    if not data:
        return
    score = data.get("latest_score")
    st.subheader(f"{data['symbol']} on {data['chain']}")
    st.markdown(gmgn_link_html(data["chain"], data["address"]), unsafe_allow_html=True)
    _render_solana_safety(data.get("solana_safety"))
    if not score:
        st.info("This token exists in the universe but has not been scored yet.")
        return

    cols = st.columns(5)
    cols[0].metric("Hype", f"{score['hype']:.1f}")
    cols[1].metric("Risk", f"{score['risk']:.1f}", score["risk_band"])
    cols[2].metric("Liquidity", f"{score['liquidity_access']:.1f}")
    cols[3].metric("Confidence", f"{score['confidence']:.1f}")
    cols[4].metric("Research", f"{score['research_priority']:.1f}")

    # ── LLM Narrative: on-demand call, cached per token in the session ──────
    st.markdown("**LLM Narrative**")
    llm_cache_key = f"llm_narrative_{asset_id}"
    llm_result = st.session_state.get(llm_cache_key)
    if llm_result is not None:
        _render_llm_narrative(llm_result)
        if st.button("Regenerate LLM narrative", key=f"llm_regen_{asset_id}"):
            st.session_state.pop(llm_cache_key, None)
            st.rerun()
    else:
        llm_health = api_get_silent("/llm/health") or {}
        if llm_health.get("connected") and llm_health.get("available"):
            if st.button("Generate LLM narrative", key=f"llm_gen_{asset_id}"):
                result = api_post(f"/llm/predict/{asset_id}")
                if result:
                    st.session_state[llm_cache_key] = result
                    st.rerun()
                else:
                    st.error("LLM prediction failed. Check the engine log for details.")
        else:
            st.caption("LLM offline — start Ollama to generate narratives.")

    explanation = data.get("explanation") or {}
    risk_reasons = explanation.get("risk_reasons") or []
    if risk_reasons:
        st.markdown("**Risk Evidence**")
        for reason in risk_reasons:
            st.write(f"- {reason}")
    else:
        st.info("No risk explanation has been generated for this score.")

    # E1 feature-completeness: surface which inputs silently defaulted so a
    # GREEN band on thin data reads as thin data, not as safety.
    missing = explanation.get("missing_features") or []
    if missing:
        st.markdown("**Missing Features**")
        st.caption(
            f"{len(missing)} input(s) fell back to defaults during scoring — "
            "confidence is discounted accordingly."
        )
        for name in missing:
            st.write(f"- {name}")

    drivers = explanation.get("drivers") or {}
    if drivers:
        st.markdown("**Why It Ranked**")
        st.bar_chart(
            pd.DataFrame(
                {"driver": list(drivers.keys()), "score": list(drivers.values())}
            ).set_index("driver")
        )

    features = pd.DataFrame(data.get("features") or [])
    st.markdown("**Feature Snapshot**")
    if features.empty:
        st.info("No feature snapshot exists for this token.")
    else:
        st.dataframe(features, width="stretch", hide_index=True)

    st.markdown("**What Changed**")
    changed = explanation.get("changed_features") or {}
    if changed:
        rows = [
            {
                "feature": name,
                "previous": values.get("previous"),
                "current": values.get("current"),
                "delta": values.get("delta"),
                "pct_delta": values.get("pct_delta"),
            }
            for name, values in changed.items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No previous comparable score snapshot exists yet.")


def _market_value(value: Any) -> str:
    try:
        return f"${float(value):,.6g}"
    except (TypeError, ValueError):
        return "Unavailable"


def _render_market_analysis(result: dict[str, Any]) -> None:
    st.subheader(f"{result.get('symbol') or 'Token'} · {result.get('chain') or 'unknown'}")
    st.markdown(
        gmgn_link_html(result.get("chain", ""), result.get("address", "")),
        unsafe_allow_html=True,
    )
    evidence = result.get("evidence") or {}
    live = evidence.get("live") or {}
    if not live:
        st.warning(
            "Live market data is unavailable. The report uses stored observations where available."
        )
    else:
        st.caption(
            f"Live source: {live.get('provider', 'unknown')} · "
            f"fetched {live.get('observed_at', 'unknown')} · "
            f"{live.get('dex') or 'venue unknown'} · provider values retrieved during this analysis"
        )
        cols = st.columns(4)
        cols[0].metric("Live price", _market_value(live.get("price_usd")))
        cols[1].metric("Liquidity", _market_value(live.get("liquidity_usd")))
        cols[2].metric("24h volume", _market_value((live.get("volume_usd") or {}).get("h24")))
        cols[3].metric(
            "Market cap", _market_value(live.get("market_cap_usd") or live.get("fdv_usd"))
        )

    history = evidence.get("history") or []
    st.markdown("**Stored market observations**")
    if history:
        st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
        st.caption(
            f"{len(history)} stored observations · latest observation "
            f"{history[0].get('observed_at') or 'unknown'} · "
            f"freshness: {history[0].get('freshness') or 'unknown'}"
        )
    else:
        st.info("No stored market history is available for this asset.")

    st.markdown("**Independent LLM narrative**")
    if result.get("narrative_status") == "generated":
        if result.get("narrative"):
            st.write(result["narrative"])
        if result.get("risk_assessment"):
            st.markdown("**Evidence and risk limits**")
            st.write(result["risk_assessment"])
        if result.get("llm_model"):
            st.caption(f"Model: {result['llm_model']}")
    else:
        st.info(
            "Narrative generation was unavailable for this run. "
            "This saved report does not use the engine score narrative."
        )
    st.caption(
        f"Analysis saved at {result.get('generated_at', 'unknown')} · "
        f"run #{result.get('run_id', '—')}"
    )


def independent_market_analysis() -> None:
    st.header("Independent Market Analysis")
    st.caption(
        "Combines live DexScreener market data with stored observations. "
        "The separate narrative does not use engine scores or forecasts."
    )
    with st.form("market_analysis_search_form"):
        query = st.text_input("Search by symbol, name, or contract address")
        submitted = st.form_submit_button("Search assets")
    if submitted:
        st.session_state["market_analysis_search_results"] = (
            api_get("/assets/search", params={"q": query.strip(), "limit": 20})
            if query.strip()
            else []
        )
        st.session_state.pop("market_analysis_result", None)

    results = st.session_state.get("market_analysis_search_results") or []
    selected: dict[str, Any] | None = None
    if results:
        labels = [
            f"{item.get('symbol') or 'UNKNOWN'} · {item.get('chain') or 'unknown'} · "
            f"{item.get('address') or ''}"
            + (
                f" · {item.get('dex') or 'DEX'} · "
                f"${float(item.get('liquidity_usd') or 0):,.0f} liquidity"
                if item.get("external")
                else ""
            )
            for item in results
        ]
        index = st.selectbox(
            "Choose an asset or market pair",
            range(len(results)),
            format_func=lambda idx: labels[idx],
            key="market_analysis_asset_choice",
        )
        selected = results[index]
        if st.button("Run independent analysis", type="primary"):
            payload = (
                {
                    "address": selected["address"],
                    "chain": selected["chain"],
                    "pair_address": selected.get("pair_address"),
                }
                if selected.get("external")
                else {"asset_id": selected["asset_id"]}
            )
            llm_settings = get_settings()
            timeout = max(
                30.0,
                llm_settings.llm_timeout_seconds * (llm_settings.llm_max_retries + 1) + 10,
            )
            with st.spinner("Fetching live market data and generating the analysis..."):
                result = api_post("/market-analysis/analyze", json=payload, timeout=timeout)
            if result:
                st.session_state["market_analysis_result"] = result

    result = st.session_state.get("market_analysis_result")
    if selected and selected.get("asset_id"):
        runs = (
            api_get(f"/market-analysis/{selected['asset_id']}/history", params={"limit": 50}) or []
        )
        if runs:
            labels = [f"{run['generated_at']} · run #{run['run_id']}" for run in runs]
            history_index = st.selectbox(
                "Saved analyses",
                range(len(runs)),
                format_func=lambda idx: labels[idx],
                key=f"market_analysis_history_{selected['asset_id']}",
            )
            if st.button("Open saved analysis"):
                result = api_get(f"/market-analysis/runs/{runs[history_index]['run_id']}")
                if result:
                    st.session_state["market_analysis_result"] = result
    if result:
        st.divider()
        _render_market_analysis(result)


def top_hype() -> pd.DataFrame:
    st.header("Top Hype Tokens")
    render_unvalidated_score_badge()
    order_label = st.selectbox(
        "Rank by",
        ["Confidence", "Risk", "Exit risk", "Uncertainty", "Hype (unvalidated)"],
        key="top_hype_rank_by",
    )
    order_by = {
        "Confidence": "confidence",
        "Risk": "risk",
        "Exit risk": "exit_risk",
        "Uncertainty": "uncertainty",
        "Hype (unvalidated)": "hype",
    }[order_label]
    df = score_frame("/tokens/hot", include_black=True, order_by=order_by)
    heat_graph(df)
    score_table(df)
    return df


def top_research() -> pd.DataFrame:
    st.header("Top Research Candidates")
    render_unvalidated_score_badge()
    order_label = st.selectbox(
        "Rank by",
        [
            "Confidence",
            "Risk",
            "Exit risk",
            "Uncertainty",
            "Research priority (unvalidated)",
        ],
        key="top_research_rank_by",
    )
    order_by = {
        "Confidence": "confidence",
        "Risk": "risk",
        "Exit risk": "exit_risk",
        "Uncertainty": "uncertainty",
        "Research priority (unvalidated)": "research_priority",
    }[order_label]
    df = score_frame("/scores/top", include_black=False, order_by=order_by)
    score_table(df)
    if not df.empty and (df["risk_band"] == "BLACK").any():
        st.error("Invariant failure: BLACK tokens appeared in research candidates.")
    return df


def risk_console() -> None:
    st.header("Risk Console")
    df = score_frame("/tokens/hot", include_black=True, limit=100)
    if df.empty:
        st.info("No risk rows exist yet. Run scoring to populate the console.")
        return
    risk_order = ["BLACK", "RED", "ORANGE", "YELLOW", "GREEN"]
    filtered = df[df["risk_band"].isin(risk_order)].copy()
    filtered["risk_band"] = pd.Categorical(
        filtered["risk_band"], categories=risk_order, ordered=True
    )
    filtered = filtered.sort_values(["risk_band", "risk"], ascending=[True, False])
    display = filtered.copy()
    display["risk_band"] = display["risk_band"].map(_band_cell)
    display["GMGN"] = [
        gmgn_token_url(chain, address)
        for chain, address in zip(display.chain, display.address, strict=True)
    ]
    st.dataframe(
        display[
            [
                "asset_id",
                "chain",
                "symbol",
                "address",
                "GMGN",
                "risk_band",
                "risk",
                "hype",
                "liquidity_access",
                "confidence",
            ]
        ],
        width="stretch",
        hide_index=True,
        column_config={
            "address": st.column_config.TextColumn("CA", width="medium"),
            "GMGN": st.column_config.LinkColumn("GMGN", display_text="↗"),
        },
    )
    asset_id = token_selector(filtered)
    if asset_id:
        risk = api_get(f"/risk/{asset_id}")
        if risk:
            st.markdown("**Risk Reasons**")
            for reason in risk.get("reasons") or []:
                st.write(f"- {reason}")


def alerts_view() -> None:
    st.header("Alerts")
    data = api_get("/alerts", params={"limit": 100})
    if not data:
        st.info("No alerts have fired yet.")
        return

    open_alerts = [alert for alert in data if alert.get("state") == "open"]
    st.subheader("Open Alerts")
    if not open_alerts:
        st.success("No open alerts. ACKed alerts stop repeat push notifications.")
    for alert in open_alerts:
        with st.container(border=True):
            cols = st.columns([1, 2, 2, 1, 1])
            cols[0].markdown(f"**{alert.get('symbol') or '?'}**")
            cols[1].markdown(alert.get("alert_type", "").replace("_", " ").title())
            cols[2].caption(alert.get("created_at", ""))
            if cols[3].button(
                "Snooze 4h",
                key=f"snooze_{alert['id']}",
                width="stretch",
            ):
                api_post(f"/alerts/{alert['id']}/snooze", json={"hours": 4})
                st.rerun()
            if cols[3].button(
                "✓ Useful",
                key=f"ack_useful_{alert['id']}",
                width="stretch",
            ):
                api_post(f"/alerts/{alert['id']}/ack", json={"quality": "useful"})
                st.rerun()
            if cols[4].button(
                "✗ Noise",
                key=f"ack_noise_{alert['id']}",
                width="stretch",
            ):
                api_post(f"/alerts/{alert['id']}/ack", json={"quality": "noise"})
                st.rerun()
            st.caption(alert.get("message", ""))

    st.subheader("All Alerts")
    st.dataframe(
        pd.DataFrame(data)[
            ["created_at", "alert_type", "symbol", "state", "ack_quality", "message"]
        ],
        width="stretch",
        hide_index=True,
    )

    st.subheader("Signal Quality Ledger")
    ledger = api_get("/alerts/quality")
    if not ledger:
        st.info("No alerts ACKed yet — rate open alerts above to build the ledger.")
        return
    m1, m2, m3 = st.columns(3)
    m1.metric("ACKed", ledger["total_acked"])
    m2.metric("Useful", ledger["useful"])
    m3.metric(
        "Useful rate",
        f"{ledger['useful_rate']:.0%}" if ledger.get("useful_rate") is not None else "—",
    )
    if ledger.get("recent"):
        st.dataframe(
            pd.DataFrame(ledger["recent"])[
                ["acked_at", "alert_type", "symbol", "ack_quality", "message"]
            ],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Weekly Signal Quality by Alert Type")
    st.caption(
        "Useful rate is useful ACKs divided by rated ACKs (useful + noise). "
        "Unrated ACKs remain visible in the counts but do not change the rate."
    )
    trend = api_get("/alerts/quality/trend", params={"weeks": 26})
    trend_rows = (trend or {}).get("weeks") if isinstance(trend, dict) else None
    if not trend_rows:
        st.info("No weekly quality history yet. ACK alerts over time to build the trend.")
    else:
        trend_df = pd.DataFrame(trend_rows)
        trend_df["week_start"] = pd.to_datetime(trend_df["week_start"])
        chart_df = trend_df.pivot(
            index="week_start", columns="alert_type", values="useful_rate"
        ).sort_index()
        st.line_chart(chart_df, width="stretch")
        st.dataframe(
            trend_df[
                [
                    "week_start",
                    "alert_type",
                    "useful_rate",
                    "useful",
                    "noise",
                    "unrated",
                    "total_acked",
                ]
            ].sort_values(["week_start", "alert_type"], ascending=[False, True]),
            width="stretch",
            hide_index=True,
        )


def live_ops_console() -> None:
    st.header("Live Ops Console")
    st.caption(
        "Last scan's pipeline stage counts, notifier health, and most recent "
        "pushed alerts with timestamps."
    )
    render_score_drift_badge()
    data = api_get("/ops/console")
    if not data:
        st.info("No ops data available yet. Run ingestion to populate the console.")
        return

    last_scan = data.get("last_scan")
    notifier_health = data.get("notifier_health")
    lake_budget = data.get("lake_budget")
    recent_alerts = data.get("recent_alerts") or []

    st.subheader("Last Scan")
    if last_scan:
        scan_state = last_scan["state"]
        if scan_state == "ok":
            st.success(f"Scan completed successfully at {last_scan['ts']}")
        elif scan_state == "yellow":
            st.warning(f"Scan completed with warnings at {last_scan['ts']}")
        else:
            error_msg = last_scan.get("error_message", "unknown error")
            st.error(f"Scan failed at {last_scan['ts']}: {error_msg}")

        duration = last_scan.get("duration_sec")
        if duration is not None:
            st.metric("Duration", f"{duration:.1f}s")

        pre_scan = last_scan.get("pre_scan_health", {}).get("lake", {})
        if pre_scan:
            st.markdown("**Pre-scan Lake Freshness**")
            if pre_scan.get("fresh", True):
                st.success("Lake was fresh before this scan")
            else:
                warning_state = (
                    "warning pushed" if pre_scan.get("warning_pushed", False) else "yellow only"
                )
                st.warning(
                    f"Lake stale for {pre_scan.get('stale_hours', 0):.1f}h ({warning_state})"
                )
        st.markdown("**Pipeline Stage Counts**")
        stage_cols = st.columns(4)
        stage_data = [
            ("Profiles", last_scan["profiles"]),
            ("Pairs", last_scan["pairs"]),
            ("Mempool", last_scan["mempool"]),
            ("LP Removals", last_scan["lp_removals"]),
            ("Prelaunch", last_scan["prelaunch"]),
            ("Narrative", last_scan["narrative"]),
            ("Catalysts", last_scan["catalysts"]),
            ("Ignitions", last_scan["ignition_events"]),
            ("Fingerprints", last_scan["fingerprints"]),
            ("Lifecycle", last_scan["lifecycle"]),
            ("Forecasts", last_scan["forecasts"]),
            ("Scores", last_scan["scores"]),
            ("Archive", last_scan["archive"]),
            ("NTFY Sent", last_scan["ntfy_sent"]),
            ("RPC Pool Notify", last_scan["rpc_pool_notifications"]),
            ("RPC Snapshots", last_scan["rpc_pool_snapshots"]),
        ]
        for i, (label, count) in enumerate(stage_data):
            col_idx = i % 4
            stage_cols[col_idx].metric(label, count)
    else:
        st.info("No scan has completed yet.")

    st.subheader("Notifier Health")
    if notifier_health:
        state = notifier_health["state"]
        if state == "ok":
            st.success(f"Notifier: {state}")
        elif state == "yellow":
            st.warning(f"Notifier: {state}")
        else:
            st.error(f"Notifier: {state}")
        st.caption(f"Last check: {notifier_health['ts']}")
        if notifier_health.get("message"):
            st.text(notifier_health["message"])
        if notifier_health.get("error_count", 0) > 0:
            st.metric("Errors", notifier_health["error_count"])
    else:
        st.info("Notifier health not yet recorded.")

    st.subheader("Lake Budget")
    if lake_budget:
        budget_state = lake_budget["state"]
        text = f"Lake budget: {budget_state}"
        if lake_budget.get("days_to_full") is not None:
            text += f" — {lake_budget['days_to_full']:.1f} days to full"
        if budget_state == "red":
            st.error(text)
        elif budget_state == "yellow":
            st.warning(text)
        else:
            st.success(text)
        if lake_budget.get("projected_full_at"):
            st.caption(f"Projected fill: {lake_budget['projected_full_at']}")
        if lake_budget.get("message"):
            st.caption(lake_budget["message"])
    else:
        st.info("Lake budget health not yet recorded.")

    st.subheader("Recent Pushed Alerts")
    if recent_alerts:
        alerts_df = pd.DataFrame(recent_alerts)
        st.dataframe(
            alerts_df[["created_at", "alert_type", "symbol", "state", "message"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No alerts have been pushed yet.")


def historical_setups() -> None:
    st.header("Historical Similar Setups")
    df = score_frame("/tokens/hot", include_black=True, limit=100)
    asset_id = token_selector(df)
    if asset_id is None:
        st.info("No scored token exists yet. Run ingestion and scoring first.")
        return
    data = api_get(f"/tokens/{asset_id}/similar", params={"limit": 20, "min_features": 6})
    if not data:
        st.info(
            "No comparable historical feature vectors exist yet. "
            "This view fills in as repeated scans accumulate."
        )
        return
    st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)


def ignition_radar() -> None:
    st.header("Ignition Radar")
    data = api_get("/radar/ignitions", params={"limit": 200})
    if not data:
        st.info("No ignition events yet. Radar runs after each ingestion scan.")
        return
    df = pd.DataFrame(data)
    st.caption(
        "t0 ignition signals: first liquidity injections, sniper bursts, and LP withdrawals."
    )
    st.dataframe(
        df[["ts", "event_type", "symbol", "chain", "confidence"]],
        width="stretch",
        hide_index=True,
    )
    if df.empty:
        return
    labels = {
        f"{row.ts} | {row.event_type} | {row.symbol} | id={row.asset_id}": int(row.id)
        for row in df.itertuples(index=False)
    }
    label = st.selectbox("Event", list(labels.keys()))
    event = next((row for row in data if row["id"] == labels[label]), None)
    if event:
        st.json(event.get("details"))


def syndicate_fingerprint() -> None:
    st.header("Syndicate Fingerprint")
    data = api_get("/fingerprint/top", params={"limit": 200})
    if not data:
        st.info(
            "No fingerprint assessments yet. Run ingestion so holder evidence can be "
            "clustered into syndicates."
        )
        return
    df = pd.DataFrame(data)
    st.caption(
        "Recidivism score: how much of a token's launch wallet set overlaps known "
        "pump-and-dump clusters. 60+ raises RiskScore; 70+ fires an alert."
    )
    st.dataframe(
        df[
            [
                "symbol",
                "chain",
                "recidivism_score",
                "matched_cluster_count",
                "matched_wallet_count",
                "matched_roles",
                "decision_ts",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    if not df.empty:
        labels = {
            f"{row.symbol} | recidivism={row.recidivism_score:.0f} | id={row.asset_id}": int(
                row.asset_id
            )
            for row in df.itertuples(index=False)
        }
        label = st.selectbox("Assessment detail", list(labels.keys()))
        detail = api_get(f"/fingerprint/{labels[label]}")
        if detail:
            st.json(detail)


def prelaunch_queue() -> None:
    st.header("Prelaunch Queue")
    data = api_get("/radar/prelaunch", params={"limit": 200})
    if not data:
        st.info(
            "No prelaunch candidates yet. Tokens with contracts or catalysts but no "
            "tradable pool get ranked here."
        )
        return
    df = pd.DataFrame(data)
    st.caption("Tokens ranked before their pool exists — the radar is already watching them at t0.")
    st.dataframe(
        df[["symbol", "chain", "priority_score", "decision_ts"]],
        width="stretch",
        hide_index=True,
    )
    if not df.empty:
        labels = {
            f"{row.symbol} | {row.priority_score:.0f} | id={row.asset_id}": int(row.id)
            for row in df.itertuples(index=False)
        }
        label = st.selectbox("Candidate", list(labels.keys()))
        candidate = next((row for row in data if row["id"] == labels[label]), None)
        if candidate:
            st.json(candidate.get("drivers"))


def narrative_radar() -> None:
    st.header("Narrative Radar")
    data = api_get("/narrative/clusters", params={"limit": 200})
    if not data:
        st.info("No narrative clusters yet. Crawlers run after each ingestion scan.")
        return
    df = pd.DataFrame(data)
    st.caption("Mention clusters grouped by shared vocabulary (hand-built minhash, offline).")
    st.dataframe(
        df[["last_seen_at", "mention_count", "seed_topic"]],
        width="stretch",
        hide_index=True,
    )


def catalyst_timetable() -> None:
    st.header("Catalyst Timetable")
    data = api_get("/catalysts", params={"limit": 200})
    if not data:
        st.info(
            "No scheduled catalysts yet. News items with TGE/airdrop/unlock/listing "
            "terms feed this."
        )
        return
    df = pd.DataFrame(data)
    st.dataframe(
        df[["symbol", "catalyst_type", "scheduled_at", "published_at", "confidence"]],
        width="stretch",
        hide_index=True,
    )


def forecast_view() -> None:
    st.header("Forecast")
    progress = api_get("/data/labels/progress")
    if progress:
        status = progress.get("forecast_status")
        if status:
            if progress.get("ready_to_train"):
                st.success(status)
            else:
                st.warning(status)
        st.warning(
            progress.get(
                "forecast_validation_note",
                "Forecasts are unvalidated until a time-ordered held-out evaluation "
                "beats a baseline.",
            )
        )
    data = api_get("/forecasts", params={"limit": 200})
    if not data:
        st.info(
            "No forecasts yet. The engine needs labeled history to train; "
            "it degrades honestly until then."
        )
        return
    df = pd.DataFrame(data)
    st.caption(_forecasts_caption(data))
    forecast_columns = ["symbol", "chain"]
    if "p_event" in df.columns:
        forecast_columns.append("p_event")
    forecast_columns += [
        "p_ignition_24h",
        "p_collapse_24h",
        "expected_hours_to_peak",
        "expected_hours_to_collapse",
        "calibration_bucket",
        "calibrated",
    ]
    if "denomination" in df.columns:
        forecast_columns.append("denomination")
    forecast_columns.append("decision_ts")
    st.dataframe(
        df[forecast_columns],
        width="stretch",
        hide_index=True,
    )

    options = {_forecast_option_label(row): int(row["id"]) for row in data}
    selected_label = st.selectbox("Prediction explanation", list(options.keys()))
    selected = next((row for row in data if row["id"] == options[selected_label]), None)
    details = (selected or {}).get("details") or {}
    contributions = details.get("feature_contributions") or {}
    if not contributions:
        st.info(
            "This forecast predates local feature explanations. The next scheduled "
            "training run will persist per-prediction feature impacts."
        )
        return

    rows: list[dict[str, Any]] = []
    for name, contribution in contributions.items():
        if not isinstance(contribution, dict):
            continue
        ignition_impact = float(contribution.get("p_ignition_delta") or 0.0) * 100.0
        collapse_impact = float(contribution.get("p_collapse_delta") or 0.0) * 100.0
        rows.append(
            {
                "feature": name.replace("_", " ").title(),
                "feature_key": name,
                "value": contribution.get("value"),
                "status": "missing baseline" if contribution.get("missing") else "observed",
                "ignition impact (pp)": round(ignition_impact, 2),
                "collapse impact (pp)": round(collapse_impact, 2),
                "absolute impact": max(abs(ignition_impact), abs(collapse_impact)),
            }
        )
    contribution_df = pd.DataFrame(rows).sort_values("absolute impact", ascending=False)
    if contribution_df.empty:
        st.info("No feature contribution rows were persisted for this forecast.")
        return

    st.subheader("What drove this prediction")
    st.caption(
        "Local impact versus a neutral/missing feature baseline, in probability points. "
        "Positive values increase a probability; negative values reduce it. These are "
        "row-level effects, not global model importances."
    )
    velocity_keys = {"kol_velocity", "github_star_velocity", "hf_download_velocity"}
    velocity_rows = contribution_df[contribution_df["feature_key"].isin(velocity_keys)]
    if not velocity_rows.empty:
        st.markdown("**Velocity feature contribution**")
        st.dataframe(
            velocity_rows[
                [
                    "feature",
                    "value",
                    "status",
                    "ignition impact (pp)",
                    "collapse impact (pp)",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    st.markdown("**Top feature impacts**")
    top = contribution_df.head(12)
    st.dataframe(
        top[
            [
                "feature",
                "value",
                "status",
                "ignition impact (pp)",
                "collapse impact (pp)",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    chart = top.set_index("feature")[["ignition impact (pp)", "collapse impact (pp)"]]
    st.bar_chart(chart, width="stretch")


def lifecycle_radar() -> None:
    st.header("Lifecycle Radar")
    data = api_get("/lifecycle/current", params={"limit": 200})
    if not data:
        st.info(
            "No lifecycle phases yet. The state machine runs after each ingestion "
            "scan and advances SEEDING -> IGNITION -> PARABOLIC -> SATURATION -> "
            "COLLAPSE (exits: DEAD, RUGGED, SURVIVOR)."
        )
        return
    df = pd.DataFrame(data)
    st.caption("Current hype-lifecycle phase per asset (monotonic state machine).")
    st.dataframe(
        df[["symbol", "chain", "phase", "ts", "confidence"]],
        width="stretch",
        hide_index=True,
    )
    events = api_get("/lifecycle/events", params={"limit": 100})
    if events:
        st.markdown("**Recent transitions**")
        st.dataframe(
            pd.DataFrame(events)[["ts", "symbol", "phase", "confidence"]],
            width="stretch",
            hide_index=True,
        )

    alerts = api_get("/lifecycle/alerts", params={"limit": 100})
    if alerts:
        st.markdown("**Terminal transition alerts**")
        st.caption(
            "COLLAPSE, RUGGED, and DEAD alerts include the exact phase evidence used by "
            "the state machine; SURVIVOR is intentionally not alerted."
        )
        for alert in alerts:
            st.error(
                f"{alert['symbol'] or 'UNKNOWN'} · {alert['chain']} · "
                f"{alert['phase'].upper()} · {alert['state']}"
            )
            st.caption(
                f"Alerted {alert['created_at']} · transition {alert['event_ts']} · "
                f"confidence={alert['confidence']:.2f}"
            )
            st.write(alert["message"])
            evidence = alert.get("evidence") or {}
            if evidence:
                evidence_rows = [
                    {"evidence": key, "value": value} for key, value in evidence.items()
                ]
                st.dataframe(
                    pd.DataFrame(evidence_rows),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No terminal-phase evidence was persisted for this alert.")


def backtest_results() -> None:
    st.header("Backtest & Drift")
    st.subheader("Run Backtest")
    with st.form("backtest_run_form"):
        source = st.selectbox(
            "Feature source",
            options=["sql", "lake"],
            format_func=lambda value: (
                "Live SQL tables" if value == "sql" else "Archived lake replay"
            ),
            help="Lake replay reads archived Parquet evidence instead of live feature tables.",
        )
        start = st.date_input("Start date")
        end = st.date_input("End date")
        top_k = st.number_input("Top K", min_value=1, max_value=200, value=10)
        forward_hours = st.number_input("Forward hours", min_value=1, max_value=168, value=24)
        submitted = st.form_submit_button("Start backtest")
    if submitted:
        start_ts = pd.Timestamp(start).tz_localize("UTC").isoformat()
        end_ts = pd.Timestamp(end).tz_localize("UTC").isoformat()
        result = api_post(
            "/backtest/run",
            json={
                "start": start_ts,
                "end": end_ts,
                "top_k": int(top_k),
                "forward_hours": int(forward_hours),
                "feature_source": source,
            },
        )
        if result:
            st.success(result.get("message", "Backtest started"))

    data = api_get("/backtest/results", params={"limit": 20})
    if not data:
        st.info(
            "No backtest runs yet. Run `python -m backtest.runner`, trigger one above, "
            "or let forecast training persist its metrics."
        )
        return

    # ── Headline cards for the latest run ────────────────────────────────
    latest = data[0]
    latest_metrics = latest.get("metrics") or {}
    if latest_metrics:
        st.subheader("Latest Run")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision@10", f"{latest_metrics.get('precision_at_10', 0):.1%}")
        c2.metric(
            "Median forward return",
            f"{latest_metrics.get('median_forward_return', 0):+.1%}",
        )
        c3.metric("Collapse rate", f"{latest_metrics.get('collapse_rate', 0):.1%}")
        c4.metric("Scam avoidance", f"{latest_metrics.get('scam_avoidance_rate', 0):.1%}")
        st.caption(
            f"run {latest['run_id']} · {latest['model_version']} · "
            f"started {str(latest['started_at'])[:19]} · status={latest['status']}"
        )

        # ── Precision & return trend across runs ─────────────────────────
        runs_with_metrics = [
            run for run in data if (run.get("metrics") or {}).get("precision_at_10") is not None
        ]
        if len(runs_with_metrics) >= 2:
            trend = pd.DataFrame(
                [
                    {
                        "started_at": run["started_at"],
                        "precision@10": run["metrics"].get("precision_at_10", 0),
                        "median fwd return": run["metrics"].get("median_forward_return", 0),
                    }
                    for run in runs_with_metrics
                ]
            ).sort_values("started_at")
            trend["started_at"] = pd.to_datetime(trend["started_at"])
            st.subheader("Precision Trend Across Runs")
            st.line_chart(trend.set_index("started_at"), width="stretch")

    st.divider()

    # ── Per-run detail ───────────────────────────────────────────────────
    for run in data:
        st.subheader(f"Run {run['run_id']} · {run['model_version']}")
        st.caption(f"status={run['status']} · started={run['started_at']}")
        metrics = run.get("metrics") or {}
        if metrics:
            st.dataframe(
                pd.DataFrame([{"metric": name, "value": value} for name, value in metrics.items()]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("This run has no metrics yet.")


def validation_integrity_view() -> None:
    st.header("Validation Integrity")
    st.warning(
        "Forecast, hazard, and ensemble outputs are unvalidated: current reports show "
        "insufficient samples or no held-out edge. RiskBand is worse than its always-GREEN "
        "baseline; no output is currently shown to beat noise."
    )
    report = api_get("/validation/latest")
    if not report:
        st.info("No validation report is available yet. Run `python -m validation --db <db>`. ")
        return
    st.caption(
        f"Generated {report.get('generated_at_utc', 'unknown')} · "
        f"model {report.get('model_version', 'unknown')} · "
        f"commit {report.get('git_sha', '')[:12]}"
    )
    if not report.get("leakage_crosscheck_ran"):
        st.warning(
            "The point-in-time leakage cross-check is absent. Near-perfect concordance "
            "values are suppressed by the API."
        )
    unresolved = int(report.get("unresolved_outcomes") or 0)
    if unresolved:
        st.warning(
            f"{unresolved} outcome label(s) are unresolved: past their observation window "
            "with no established outcome. They are withheld from every validation metric "
            "until the window is backfilled."
        )
    cells = report.get("cells") or []
    for cell in cells:
        if cell.get("status") == "suppressed_missing_crosscheck":
            st.warning(cell.get("guard_note") or "Concordance suppressed without leakage audit.")
        elif cell.get("status") in {"flagged_suspicious", "flagged_unverified_sources"}:
            st.warning(cell.get("guard_note") or "Concordance is flagged as suspicious.")
    if cells:
        st.dataframe(
            pd.DataFrame(cells)[["output", "metric", "regime", "n", "value", "status"]],
            width="stretch",
            hide_index=True,
        )
    suspicious = report.get("suspicious_results") or []
    if suspicious:
        st.subheader("Cross-check findings")
        st.dataframe(pd.DataFrame(suspicious), width="stretch", hide_index=True)


def render_latest_validation_verdict() -> None:
    """Show the current report's cell verdicts and leakage-guard status."""
    st.subheader("Latest Score Validation Verdict")
    report = api_get("/validation/latest")
    if not report:
        st.warning("No latest validation report is available.")
        return

    cells = report.get("cells") or []
    statuses = {cell.get("status") for cell in cells}
    if statuses & {"flagged_suspicious", "flagged_unverified_sources"}:
        st.warning("Latest report flags suspicious validation results; inspect the cell statuses.")
    elif "suppressed_missing_crosscheck" in statuses or not report.get("leakage_crosscheck_ran"):
        st.warning("Latest report has no completed point-in-time leakage cross-check.")
    elif cells:
        st.success("Latest validation report is available with its leakage cross-check.")
    else:
        st.info("Latest validation report contains no metric verdicts.")

    st.caption(
        f"Generated {report.get('generated_at_utc', 'unknown')} · "
        f"model {report.get('model_version', 'unknown')} · "
        f"leakage cross-check: {'ran' if report.get('leakage_crosscheck_ran') else 'missing'}"
    )
    if cells:
        st.dataframe(
            pd.DataFrame(cells)[["output", "metric", "regime", "n", "value", "verdict", "status"]],
            width="stretch",
            hide_index=True,
        )


def _lake_growth_frame(runs: list[dict[str, Any]], growth: dict[str, Any]) -> pd.DataFrame:
    """DataFrame for the lake-growth trendline: observed points, the linear
    extrapolation to the projected full timestamp, and the capacity cap line."""
    rows = sorted(runs, key=lambda r: r["ts"])
    observed = pd.DataFrame(
        {
            "ts": pd.to_datetime([r["ts"] for r in rows]),
            "byte_size": [float(r["byte_size"]) for r in rows],
        }
    )
    projected_full = growth.get("projected_full_at")
    if not projected_full:
        frame = observed.set_index("ts")
        frame["capacity"] = float(growth.get("max_bytes", 0))
        return frame
    horizon = pd.to_datetime(projected_full)
    last_ts = observed["ts"].iloc[-1]
    if horizon <= last_ts:
        return observed.set_index("ts")
    step = max((horizon - last_ts) / 24, pd.Timedelta(hours=1))
    steps = int((horizon - last_ts) / step) + 1
    proj_ts = [last_ts + index * step for index in range(1, steps)]
    rate = float(growth.get("growth_rate_bytes_per_hour", 0.0))
    last_bytes = float(observed["byte_size"].iloc[-1])
    proj = pd.DataFrame(
        {
            "ts": proj_ts,
            "byte_size": [
                last_bytes + rate * (ts - last_ts).total_seconds() / 3600.0 for ts in proj_ts
            ],
        }
    )
    frame = pd.concat([observed, proj], ignore_index=True).set_index("ts")
    frame["capacity"] = float(growth.get("max_bytes", 0))
    return frame


def archive_retention() -> None:
    st.header("Archive & Retention")
    st.caption(
        "Raw evidence is compacted into partitioned Parquet (source/year/month) after "
        "ARCHIVE_COMPACT_AFTER_HOURS and pruned from the hot DB after "
        "ARCHIVE_RETENTION_DAYS. The retention autopilot runs this on a cadence "
        "(RETENTION_CADENCE_HOURS) and reports lake growth in Feed Health as the "
        "`lake` component — a lake whose cadence has elapsed shows `lake` health "
        "as yellow, and a projected disk-full horizon within "
        "RETENTION_BUDGET_ALERT_DAYS fires a `lake_budget` ntfy warning. Run one "
        "pass by hand with `make retention`. Zero-container profile keeps the "
        "lake on local disk; the docker profile uses MinIO. Query the lake with "
        '`python -m ops.archive --query "SELECT ..."`.'
    )
    _watchdog_alarms_panel()
    growth = api_get("/retention/growth", params={"limit": 30})
    if growth and growth.get("runs"):
        runs = growth["runs"]
        latest = runs[0]
        st.metric("Lake bytes", f"{int(latest['byte_size']):,}")
        st.metric("Growth since last pass", f"{int(latest['growth_bytes']):,} B")
        st.metric(
            "Growth %",
            f"{latest['growth_pct']:.2f}%" if latest["growth_pct"] is not None else "—",
        )
        projected_full = growth.get("projected_full_at")
        st.metric(
            "Disk-full horizon",
            projected_full[:10] if projected_full else "—",
            help=(
                f"Capacity cap {int(growth['max_bytes']):,} B at "
                f"{float(growth['growth_rate_bytes_per_hour']):,.0f} B/h growth "
                "(ARCHIVE_LAKE_MAX_BYTES)"
            ),
        )
        st.metric(
            "Days to full",
            f"{float(growth['days_to_full']):.1f}"
            if growth.get("days_to_full") is not None
            else "—",
            delta=None,
            help=(
                f"Lake is {float(growth['pct_full']):.1f}% full; horizon projected "
                "from the linear trend of recent retention passes"
            ),
        )
        st.subheader("Lake growth trend")
        st.line_chart(
            _lake_growth_frame(runs, growth),
            width="stretch",
        )
        st.caption(
            "Lake bytes per retention pass, extended by the linear projection to "
            "the capacity cap (ARCHIVE_LAKE_MAX_BYTES)."
        )
        st.subheader("Retention passes")
        st.dataframe(
            pd.DataFrame(runs)[
                [
                    "ts",
                    "partitions",
                    "archived_rows",
                    "byte_size",
                    "growth_bytes",
                    "growth_pct",
                    "compacted",
                    "pruned",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    data = api_get("/archive/manifests", params={"limit": 200})
    if not data:
        st.info(
            "No archive manifests yet. Run ingestion so raw evidence accumulates, then "
            "`python -m ops.archive --once` (or let the retention autopilot compact "
            "on its cadence — the worker never touches the archive)."
        )
        return
    df = pd.DataFrame(data)
    st.metric("Parquet partitions", len(df))
    st.metric("Archived rows", int(df["row_count"].sum()))
    st.metric("Lake bytes", f"{int(df['byte_size'].sum()):,}")
    st.dataframe(
        df[
            [
                "source_name",
                "partition_year",
                "partition_month",
                "row_count",
                "byte_size",
                "last_observed_at",
                "object_key",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def _parity_panel() -> None:
    """Feed Health panel for the last lake-vs-SQL parity run."""
    st.subheader("Lake-vs-SQL Parity")
    st.caption(
        "The daily parity job compares the DuckDB lake read path against the live "
        "SQL path at a floored past decision hour (compare_hours_ago) and pages a "
        "mismatch via ntfy. State and counts come from the latest parity run."
    )
    latest = api_get("/parity/latest")
    if latest is None:
        st.info("No parity run recorded yet. The daily job will populate this panel.")
        return
    state = latest.get("state", "unknown")
    emoji = {"ok": "🟢", "yellow": "🟡", "red": "🔴"}.get(state, "⚪")
    cols = st.columns(4)
    cols[0].metric("State", f"{emoji} {state.upper()}")
    cols[1].metric("Mismatches", latest.get("mismatch_count", 0))
    cols[2].metric("Assets compared", latest.get("compared_assets", 0))
    cols[3].metric("Pass errors", latest.get("error_count", 0))
    decision = latest.get("decision_ts")
    st.markdown(
        f"**Decision time:** {decision or '—'}  ·  compare horizon: "
        f"{latest.get('compare_hours_ago', '—')}h  ·  tolerance: "
        f"{latest.get('tolerance', '—')}"
    )
    if latest.get("message"):
        st.code(latest["message"])
    mismatches = api_get("/parity/mismatches")
    with st.expander("Divergence history", expanded=state != "ok"):
        if not mismatches:
            st.info("No recorded mismatches yet.")
        else:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "run ts": row["run_ts"],
                            "decision ts": row["decision_ts"],
                            "symbol": row["symbol"] or "—",
                            "feature": row["feature_name"],
                            "sql": row["sql_value"],
                            "lake": row["lake_value"],
                            "sql missing": row["sql_missing"],
                            "lake missing": row["lake_missing"],
                        }
                        for row in mismatches
                    ]
                ),
                width="stretch",
                hide_index=True,
            )


def _watchdog_alarms_panel() -> None:
    """Surface recent engine phase-watchdog alarms prominently.

    These red ``system_health`` rows mean a blocking phase (retention /
    forecast / parity / nightcrawler / data-lake) exceeded its watchdog
    deadline and was abandoned in the background — the engine loop kept going,
    but an operator should investigate why. Hidden entirely when nothing has
    ever timed out. On top of the persisted history, a LIVE section shows which
    phases are currently wedged / being skipped, straight from the SSE feed.
    """
    # LIVE: which phases are currently wedged (an abandoned run still in
    # flight) and how many consecutive iterations have been skipped. This shows
    # the present stuck state, not just the last persisted alarm.
    watchdog = engine_snapshot().get("watchdog") or {}
    wedged = [
        p
        for p in (watchdog.get("phases") or [])
        if p.get("in_flight") or p.get("consecutive_skips", 0) > 0
    ]
    if wedged:
        st.error(
            "🟥 **Phases currently wedged:** "
            + ", ".join(
                f"`{p.get('stage')}` (skips {p.get('consecutive_skips', 0)})" for p in wedged
            )
            + " — these exceeded their watchdog deadline and the engine is "
            "**skipping** them until the abandoned run clears."
        )

    alarms = api_get("/watchdog/alarms", params={"limit": 20})
    if not alarms:
        return
    rows = pd.DataFrame(alarms)
    st.warning(
        f"🚨 **{len(rows)} recent engine phase-watchdog alarm(s):** a blocking phase "
        "exceeded its watchdog deadline and was abandoned in the background. "
        "The loop kept running, but investigate why it stalled."
    )
    st.dataframe(
        rows[["ts", "component", "state", "message"]],
        width="stretch",
        hide_index=True,
    )


def feed_health() -> None:
    st.header("Feed Health")
    render_score_drift_badge()
    _watchdog_alarms_panel()
    data = api_get("/health")
    if data:
        st.metric("API Status", data.get("status", "unknown"))
        components = pd.DataFrame(data.get("components") or [])
        if components.empty:
            st.info("No component health rows exist yet. Worker runs will populate this table.")
        else:
            _state_emoji = {
                "ok": "🟢 ok",
                "yellow": "🟡 yellow",
                "red": "🔴 red",
                "stale": "⚪ stale (no recent update)",
            }
            components["state"] = components["state"].map(
                lambda s: _state_emoji.get(str(s), str(s))
            )
            st.dataframe(components, width="stretch", hide_index=True)

    _parity_panel()

    pool_data = api_get("/rpc/pool")
    if not pool_data:
        st.info("No live RPC pool state is available in this API process yet.")
        return

    st.subheader("Live RPC Pool")
    st.caption(
        "Endpoint state comes from the latest persisted worker snapshot, with a local "
        "fallback before the first scan. Probe history records background and scan-time "
        "liveness checks; RPC requests and successes count JSON-RPC calls since pool "
        "initialization, separately from probes."
    )
    for chain in pool_data:
        st.markdown(f"**{chain['chain'].upper()} · {chain['state'].upper()}**")
        endpoint_rows = []
        history_rows = []
        for endpoint in chain.get("endpoints") or []:
            endpoint_rows.append(
                {
                    "endpoint": endpoint["url"],
                    "status": "DOWN" if endpoint["down"] else "up",
                    "health": f"{endpoint['health'] * 100:.0f}%",
                    "failures": endpoint["consecutive_failures"],
                    "last probe": endpoint["last_probe_at"] or "—",
                    "probe": (
                        "ok"
                        if endpoint["last_probe_ok"] is True
                        else "failed"
                        if endpoint["last_probe_ok"] is False
                        else "—"
                    ),
                    "probes": endpoint["probe_count"],
                    "RPC requests": endpoint["request_count"],
                    "RPC successes": endpoint["success_count"],
                }
            )
            for probe in endpoint.get("probe_history") or []:
                history_rows.append(
                    {
                        "endpoint": endpoint["url"],
                        "ts": probe["ts"],
                        "result": "ok" if probe["ok"] else "failed",
                    }
                )
        st.dataframe(pd.DataFrame(endpoint_rows), width="stretch", hide_index=True)
        with st.expander(f"{chain['chain'].upper()} probe history", expanded=False):
            if history_rows:
                st.dataframe(
                    pd.DataFrame(history_rows).sort_values("ts", ascending=False),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No probes recorded yet.")


def rpc_pool_status() -> None:
    st.header("RPC Pool Status")
    st.caption(
        "Live per-chain endpoint health: a failed request decays an endpoint's health, "
        "two consecutive failures take it down, and background probes recover it. "
        "The latest worker snapshot is persisted for cross-process API/UI reads; "
        "aggregate chain health also remains visible under Feed Health."
    )
    data = api_get("/rpc/pool")
    if not data:
        st.info("No RPC pool state available. The pool is initialized on first use.")
        return
    for chain in data:
        st.subheader(f"{chain['chain']} · {chain['state'].upper()}")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Endpoints", len(chain["endpoints"]))
        col_b.metric("Down", chain["down_count"])
        col_c.metric("Degraded", chain["degraded_count"])
        rows = []
        for endpoint in chain["endpoints"]:
            rows.append(
                {
                    "endpoint": endpoint["url"],
                    "health": f"{endpoint['health'] * 100:.0f}%",
                    "health_score": endpoint["health"],
                    "consecutive_failures": endpoint["consecutive_failures"],
                    "RPC requests": endpoint["request_count"],
                    "RPC successes": endpoint["success_count"],
                    "status": "DOWN" if endpoint["down"] else "up",
                }
            )
        df = pd.DataFrame(rows)
        st.dataframe(
            df[
                [
                    "endpoint",
                    "status",
                    "health",
                    "consecutive_failures",
                    "RPC requests",
                    "RPC successes",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
        st.progress(
            min(1.0, max(0.0, 1.0 - chain["down_count"] / max(1, len(chain["endpoints"])))),
            text="pool availability",
        )


@st.fragment(run_every=NARRATIVE_DEV_ACTIVITY_REFRESH_SECONDS)
def narrative_dev_activity() -> None:
    st.header("Narrative Dev-Activity")
    st.caption(
        "Live metrics refresh every "
        f"{NARRATIVE_DEV_ACTIVITY_REFRESH_SECONDS}s. Dev-activity proxies from the "
        "crawler metrics: kol_velocity (distinct KOL channels mentioning the token in "
        "24h), github_star_velocity and hf_download_velocity (per-day star/download "
        "growth from raw-evidence crawl history). Missing means the evidence base isn't "
        "there yet — never a fake zero."
    )
    data = api_get("/features/velocity", params={"limit": 200})
    if not data:
        st.info(
            "No velocity features yet. Run ingestion so the narrative crawlers persist "
            "mention metrics, then score the assets."
        )
        return
    df = pd.DataFrame(data)
    kol_values = df.loc[~df["kol_velocity_missing"], "kol_velocity"].dropna()
    star_values = df.loc[~df["github_star_velocity_missing"], "github_star_velocity"].dropna()
    metric_cols = st.columns(3)
    metric_cols[0].metric("Tokens tracked", len(df))
    metric_cols[1].metric(
        "Max KOL breadth",
        f"{kol_values.max():.1f}" if not kol_values.empty else "missing",
    )
    metric_cols[2].metric(
        "Max GitHub stars/day",
        f"{star_values.max():.1f}" if not star_values.empty else "missing",
    )
    latest_snapshot = df["decision_ts"].max() if "decision_ts" in df else None
    if latest_snapshot:
        st.caption(f"Latest feature snapshot: {latest_snapshot}")
    display = df.copy()
    display["kol"] = display.apply(
        lambda row: "missing" if row["kol_velocity_missing"] else f"{row['kol_velocity']:.1f}",
        axis=1,
    )
    display["stars/day"] = display.apply(
        lambda row: (
            "missing"
            if row["github_star_velocity_missing"]
            else f"{row['github_star_velocity']:.1f}"
        ),
        axis=1,
    )
    display["downloads/day"] = display.apply(
        lambda row: (
            "missing"
            if row["hf_download_velocity_missing"]
            else f"{row['hf_download_velocity']:.0f}"
        ),
        axis=1,
    )
    st.dataframe(
        display[["symbol", "chain", "kol", "stars/day", "downloads/day", "decision_ts"]],
        width="stretch",
        hide_index=True,
    )
    if df.empty:
        return
    chart = df[df["github_star_velocity_missing"] == False]  # noqa: E712 - pandas bool
    if not chart.empty:
        st.markdown("**GitHub star velocity (stars/day)**")
        st.bar_chart(
            chart.set_index("symbol")["github_star_velocity"],
            width="stretch",
        )
    else:
        st.info(
            "No star velocity yet — needs at least two crawls of a repo that mentions "
            "a tracked token (roughly two scans apart)."
        )


def engine_control() -> None:
    """Engine control panel: status, trigger actions, seed data."""
    st.header("Engine Control")
    st.caption(
        "Real-time engine status via SSE stream. Data updates instantly on phase "
        "changes — no 30-second polling delay."
    )

    # ── Live engine status ──────────────────────────────────────────────────
    engine = api_get("/engine/status")
    if engine:
        status = engine.get("status", "unknown")
        uptime = engine.get("uptime_sec")
        iterations = engine.get("total_iterations", 0)
        interval = engine.get("scan_interval_seconds", 0)
        scan = engine.get("scan", {})
        phase = scan.get("phase", "idle")

        st.subheader("Runtime Status")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Engine", status.upper())
        col2.metric("Phase", phase.upper())
        col3.metric("Iterations", iterations)
        col4.metric(
            "Uptime",
            f"{uptime:.0f}s" if uptime else "—",
            help=f"Scan interval: {interval}s",
        )

        if phase in ("scanning", "forecasting", "retention", "bootstrapping"):
            st.info(f"⏳ {scan.get('phase_message', 'Working...')}")
            dur = scan.get("duration_sec")
            if dur is not None:
                st.progress(
                    min(1.0, dur / max(1, interval)),
                    text=f"Scan duration: {dur:.1f}s",
                )
        elif phase == "error":
            st.error(f"❌ {scan.get('error_message', 'Unknown error')}")
        elif phase == "completed":
            st.success("✅ Last scan completed successfully")
        else:
            st.info("💤 Engine is idle — waiting for next scan cycle")

        # Pipeline stage counts from last scan
        stage_data = [
            ("Pairs", scan.get("pairs", 0)),
            ("Scores", scan.get("scores", 0)),
            ("Forecasts", scan.get("forecasts", 0)),
            ("Lifecycle", scan.get("lifecycle", 0)),
            ("Narrative", scan.get("narrative", 0)),
            ("Catalysts", scan.get("catalysts", 0)),
            ("Ignitions", scan.get("ignition_events", 0)),
            ("Fingerprints", scan.get("fingerprints", 0)),
            ("Archive", scan.get("archive", 0)),
            ("NTFY Sent", scan.get("ntfy_sent", 0)),
            ("RPC Snapshots", scan.get("rpc_pool_snapshots", 0)),
        ]
        if any(v > 0 for _, v in stage_data):
            st.subheader("Last Scan Pipeline")
            cols = st.columns(4)
            for i, (label, count) in enumerate(stage_data):
                cols[i % 4].metric(label, count)
    else:
        st.warning("Engine status unavailable — is the API running?")

    st.divider()

    # ── Trigger actions ──────────────────────────────────────────────────────
    st.subheader("Trigger Actions")
    st.caption("Manually trigger engine operations. These run in background threads.")

    act_cols = st.columns(3)
    with act_cols[0]:
        if st.button("🔄 Trigger Scan", type="primary", width="stretch"):
            result = api_post("/engine/scan")
            if result:
                if result.get("status") == "accepted":
                    st.success(f"✅ {result.get('message', 'Scan started')}")
                else:
                    st.warning(f"⚠️ {result.get('message', 'Rejected')}")
    with act_cols[1]:
        if st.button("🧠 Train Forecast", width="stretch"):
            result = api_post("/engine/forecast")
            if result:
                if result.get("status") == "accepted":
                    st.success(f"✅ {result.get('message', 'Forecast started')}")
                else:
                    st.warning(f"⚠️ {result.get('message', 'Rejected')}")
    with act_cols[2]:
        if st.button("📦 Run Retention", width="stretch"):
            result = api_post("/engine/retention")
            if result:
                if result.get("status") == "accepted":
                    st.success(f"✅ {result.get('message', 'Retention started')}")
                else:
                    st.warning(f"⚠️ {result.get('message', 'Rejected')}")

    st.divider()

    # ── Seed data ────────────────────────────────────────────────────────────
    st.subheader("First-Run Setup")
    st.caption(
        "Seed reference data (chains, sources, fixture tokens) into the database. "
        "Safe to run multiple times — idempotent."
    )
    if st.button("🌱 Seed Fixture Data", width="content"):
        with st.spinner("Seeding database..."):
            result = api_post("/engine/seed")
        if result:
            st.success(f"✅ {result.get('message', 'Done')}")


def data_lake_dashboard() -> None:
    """Data Lake dashboard: signal scoring, label progress, archive stats."""
    st.header("Data Lake Dashboard")
    st.caption(
        "Signal scoring sieves actionable data from noise. Label densification "
        "accelerates forecast training. Archive compacts raw evidence into Parquet."
    )

    # Label generation progress
    st.subheader("Label Generation Progress")
    progress = api_get("/data/labels/progress")
    if progress:
        cols = st.columns(4)
        cols[0].metric("Total Labels", progress.get("total_labels", 0))
        cols[1].metric("Required", progress.get("min_samples_required", 30))
        cols[2].metric("Progress", f"{progress.get('progress_pct', 0):.0f}%")
        cols[3].metric(
            "Ready to Train",
            "✅ Yes"
            if progress.get("ready_to_train")
            else f"❌ Short {progress.get('shortfall', 0)}",
        )
        label_cols = st.columns(5)
        label_cols[0].metric("Ignition +", progress.get("ignition_positive", 0))
        label_cols[1].metric("Ignition -", progress.get("ignition_negative", 0))
        label_cols[2].metric("Collapse +", progress.get("collapse_positive", 0))
        label_cols[3].metric("Collapse -", progress.get("collapse_negative", 0))
        label_cols[4].metric("Assets Labeled", progress.get("unique_assets_labeled", 0))

        # Progress bar
        st.progress(
            min(1.0, progress.get("progress_pct", 0) / 100.0),
            text=(
                f"{progress.get('total_labels', 0)} / "
                f"{progress.get('min_samples_required', 30)} labels"
            ),
        )
        if progress.get("forecast_status"):
            st.warning(progress["forecast_status"])

        if st.button("⚡ Densify Labels Now", width="content"):
            with st.spinner("Densifying labels from market snapshots..."):
                result = api_post("/data/densify-labels")
            if result:
                st.success(f"Generated labels: {result}")
                st.rerun()
    else:
        st.info("Label progress data unavailable.")

    st.divider()

    # Signal scoring
    st.subheader("Signal Scoring")
    if st.button("📊 Score Recent Signals", width="content"):
        with st.spinner("Scoring recent data points..."):
            signal_data = api_post("/data/signal/score")
        if signal_data:
            sig_cols = st.columns(4)
            sig_cols[0].metric("Total Scored", signal_data.get("total_scored", 0))
            sig_cols[1].metric("Actionable", signal_data.get("actionable_count", 0))
            sig_cols[2].metric("Noise", signal_data.get("noise_count", 0))
            sig_cols[3].metric("Avg Signal", f"{signal_data.get('avg_signal', 0):.3f}")

            top_signals = signal_data.get("top_signals") or []
            if top_signals:
                st.markdown("**Top Signals**")
                signal_df = pd.DataFrame(top_signals)
                st.dataframe(
                    signal_df[
                        [
                            "source_table",
                            "signal_score",
                            "novelty_score",
                            "magnitude_score",
                            "actionable",
                            "reasons",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )
    else:
        st.info("Click 'Score Recent Signals' to analyze recent data for signal strength.")

    st.divider()

    # Trigger data lake pass
    st.subheader("Data Lake Pass")
    st.caption(
        "Run a full data lake pass: signal scoring + label densification + webhook dispatch."
    )
    if st.button("🚀 Run Data Lake Pass", type="primary", width="content"):
        result = api_post("/engine/data-lake")
        if result:
            if result.get("status") == "accepted":
                st.success(f"✅ {result.get('message', 'Data lake pass started')}")
            else:
                st.warning(f"⚠️ {result.get('message', 'Rejected')}")


def webhook_manager() -> None:
    """Webhook Manager: register, list, delete webhooks and view dispatch history."""
    st.header("Webhook Manager")
    st.caption(
        "Register HTTP endpoints to receive real-time alerts when high-signal events "
        "are detected. Supports custom HTTP POST, Telegram bots, and Discord webhooks."
    )

    # Register new webhook
    st.subheader("Register Webhook")
    with st.form("register_webhook"):
        col1, col2 = st.columns(2)
        with col1:
            webhook_url = st.text_input(
                "Webhook URL", placeholder="https://hooks.example.com/alerts"
            )
            webhook_name = st.text_input("Name", placeholder="my-alerts")
        with col2:
            webhook_events = st.multiselect(
                "Event Types",
                [
                    "ignition_detected",
                    "liquidity_withdrawal_warning",
                    "syndicate_recidivism",
                    "lifecycle_transition",
                    "high_signal_scan",
                ],
                default=["ignition_detected", "lifecycle_transition"],
            )

        if st.form_submit_button("Register Webhook"):
            if webhook_url and webhook_name:
                events_str = ",".join(webhook_events)
                result = api_post(
                    "/webhooks/register?"
                    + urlencode(
                        {
                            "webhook_url": webhook_url,
                            "webhook_name": webhook_name,
                            "webhook_events": events_str,
                        }
                    )
                )
                if result and result.get("status") == "registered":
                    st.success(f"✅ Webhook registered: {result.get('name')}")
                    st.rerun()
                else:
                    st.error("Failed to register webhook")
            else:
                st.warning("URL and Name are required")

    st.divider()

    # List existing webhooks
    st.subheader("Registered Webhooks")
    webhooks = api_get("/webhooks")
    if webhooks:
        for wh in webhooks:
            with st.expander(
                f"{wh.get('name', 'unnamed')} — "
                f"{'✅ enabled' if wh.get('enabled') else '❌ disabled'}"
            ):
                st.write(f"**URL:** {wh.get('url', '')}")
                st.write(f"**Events:** {', '.join(wh.get('event_types', []))}")
                st.write(f"**Cooldown:** {wh.get('cooldown_seconds', 300)}s")
                st.write(f"**Last dispatched:** {wh.get('last_dispatched_at', 'never')}")
                if st.button(f"Delete webhook {wh.get('id')}", key=f"del_{wh.get('id')}"):
                    result = api_post(f"/webhooks/{wh.get('id')}/delete")
                    if result and result.get("status") == "deleted":
                        st.success(f"✅ Webhook {wh.get('id')} deleted")
                    st.rerun()
    else:
        st.info("No webhooks registered yet. Register one above.")

    st.divider()

    # Dispatch history
    st.subheader("Dispatch History")
    dispatches = api_get("/webhooks/dispatches?limit=30")
    if dispatches:
        df = pd.DataFrame(dispatches)
        st.dataframe(
            df[
                [
                    "dispatched_at",
                    "event_type",
                    "success",
                    "status_code",
                    "duration_ms",
                    "error_message",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No dispatches yet.")


def confidence_dashboard() -> None:
    """Confidence Dashboard: scoring formula breakdown, feature importance, scan history."""
    st.header("Confidence Dashboard")
    st.caption(
        "Understand WHY tokens are ranked the way they are. Scoring formula breakdown, "
        "feature importance for top-ranked tokens, and scan history over time."
    )
    render_unvalidated_score_badge()
    render_latest_validation_verdict()

    data = api_get("/data/confidence")
    if not data:
        st.info("Confidence dashboard data unavailable. Run ingestion first.")
        return

    # Label progress
    progress = data.get("label_progress", {})
    if progress:
        st.subheader("ML Model Readiness")
        ready = progress.get("ready_to_train", False)
        if ready:
            st.success(
                f"✅ Model ready to train — {progress.get('total_labels', 0)} labels available"
            )
        else:
            st.warning(
                f"⚠️ Need {progress.get('shortfall', 0)} more labels to train "
                f"({progress.get('total_labels', 0)}/{progress.get('min_samples_required', 30)})"
            )
        st.progress(
            min(1.0, progress.get("progress_pct", 0) / 100.0),
            text=f"{progress.get('progress_pct', 0):.0f}% complete",
        )

    calibration_health = data.get("forecast_calibration") or {}
    if calibration_health:
        state = calibration_health.get("state", "unknown")
        gap = calibration_health.get("gap")
        gap_text = f"{gap:+.3f}" if gap is not None else "n/a"
        status = (
            f"Forecast calibration: **{state.upper()}** · "
            f"latest real-only − blended gap: **{gap_text}**"
        )
        if state == "red":
            st.error(status)
        elif state == "yellow":
            st.warning(status)
        else:
            st.info(status)
        if calibration_health.get("ts"):
            st.caption(f"Last calibration check: {calibration_health['ts']}")

    # Forecast test metrics: blended (all test samples) vs real-only (test
    # samples whose labels were observed at real snapshots, excluding the
    # interpolated dense-labels source). Dense labels still train the model.
    forecast_metrics = data.get("forecast_metrics") or {}
    if forecast_metrics:
        st.subheader("Forecast Test Metrics")
        st.caption(
            "Test-set precision@10 / calibration error — blended (all test "
            "samples, including interpolated dense labels) vs real-only "
            "(observed labels only). Dense labels still train the model."
        )
        blended_precision = forecast_metrics.get("precision_at_10")
        blended_cal = forecast_metrics.get("calibration_error")
        real_precision = forecast_metrics.get("precision_at_10_real")
        real_cal = forecast_metrics.get("calibration_error_real")
        real_samples = forecast_metrics.get("real_test_samples")
        m_cols = st.columns(2)
        m_cols[0].metric(
            "Blended precision@10",
            f"{blended_precision:.3f}" if blended_precision is not None else "—",
            help="All test samples, including interpolated dense labels.",
        )
        m_cols[0].metric(
            "Blended calibration error",
            f"{blended_cal:.3f}" if blended_cal is not None else "—",
        )
        if real_samples:
            m_cols[1].metric(
                "Real-only precision@10",
                f"{real_precision:.3f}" if real_precision is not None else "—",
                help=(f"Test samples with observed labels only ({int(real_samples)} samples)."),
            )
            m_cols[1].metric(
                "Real-only calibration error",
                f"{real_cal:.3f}" if real_cal is not None else "—",
            )
        else:
            m_cols[1].metric(
                "Real-only precision@10",
                "n/a",
                help="No observed-label test samples in the latest run.",
            )
            m_cols[1].metric("Real-only calibration error", "n/a")

    st.divider()

    # Scoring breakdown
    st.subheader("Scoring Formula Breakdown")
    breakdown = data.get("scoring_breakdown") or []
    if breakdown:
        rows = []
        for item in breakdown:
            row = {
                "Symbol": item.get("symbol"),
                "Chain": item.get("chain"),
                "Hype · unvalidated": item.get("hype"),
                "Ethos · unvalidated": item.get("ethos"),
                "Risk": item.get("risk"),
                "Liquidity · unvalidated": item.get("liquidity_access"),
                "Confidence": item.get("confidence"),
                "Priority · unvalidated": item.get("research_priority"),
                "Band": item.get("risk_band"),
            }
            # Add top feature values
            features = item.get("feature_importance", {})
            for fname, fval in features.items():
                short = fname.replace("_", " ").title()[:20]
                row[short] = fval
            rows.append(row)
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

        # Feature importance chart for first token
        if breakdown:
            first = breakdown[0]
            features = first.get("feature_importance", {})
            if features:
                st.markdown(f"**Top Feature Values for {first.get('symbol', 'UNKNOWN')}**")
                feat_df = pd.DataFrame(
                    [
                        {"feature": k.replace("_", " ").title(), "value": v}
                        for k, v in features.items()
                    ]
                ).sort_values("value", ascending=False)
                st.bar_chart(feat_df.set_index("feature"), width="stretch")
    else:
        st.info("No scoring data available yet.")

    st.divider()

    # Scan history
    st.subheader("Scan History")
    scan_history = data.get("scan_history") or []
    if scan_history:
        df = pd.DataFrame(scan_history)
        st.dataframe(df, width="stretch", hide_index=True)
        if "duration_sec" in df.columns and df["duration_sec"].notna().any():
            st.line_chart(df.set_index("ts")[["duration_sec"]], width="stretch")
    else:
        st.info("No scan history yet.")


def command_center() -> None:
    """Compact live overview: engine status, top scores, forecasts, lifecycle, alerts."""
    st.header("Command Center")
    st.caption(
        f"Compact live overview — auto-refreshes every {UI_REFRESH_SECONDS}s. "
        "All dedicated views stay available in the sidebar."
    )

    health = api_get("/health")
    engine = api_get("/engine/status")
    ops = api_get("/ops/console")
    hot = score_frame("/tokens/hot", include_black=True, limit=100)
    research = score_frame("/scores/top", include_black=False, limit=100)
    forecasts = api_get("/forecasts", params={"limit": 100}) or []
    lifecycle = api_get("/lifecycle/current", params={"limit": 100}) or []
    pool = api_get("/rpc/pool") or []

    last_scan = (ops or {}).get("last_scan")
    pool_state = max((chain.get("state") for chain in pool), default="—")

    # ── Engine status banner ────────────────────────────────────────────────
    eng_status = (engine or {}).get("status", "unknown")
    scan_info = (engine or {}).get("scan", {})
    phase = scan_info.get("phase", "idle")
    uptime = engine.get("uptime_sec") if engine else None
    iterations = engine.get("total_iterations", 0) if engine else 0

    phase_colors = {
        "idle": "🟢",
        "completed": "🟢",
        "scanning": "🔵",
        "forecasting": "🔵",
        "retention": "🔵",
        "bootstrapping": "🟡",
        "error": "🔴",
    }
    phase_emoji = phase_colors.get(phase, "⚪")

    eng_cols = st.columns(4)
    eng_cols[0].metric(
        "Engine",
        eng_status.upper(),
        help=f"{phase_emoji} Phase: {phase} · Iterations: {iterations}"
        + (f" · Uptime: {uptime:.0f}s" if uptime else ""),
    )
    if phase in ("scanning", "forecasting", "retention", "bootstrapping"):
        eng_cols[1].metric("Phase", phase.upper(), help=scan_info.get("phase_message", ""))
        dur = scan_info.get("duration_sec")
        if dur is not None:
            eng_cols[2].metric("Scan Duration", f"{dur:.1f}s")
    elif phase == "error":
        eng_cols[1].metric("Phase", "ERROR", help=scan_info.get("error_message", ""))
    else:
        eng_cols[1].metric("Phase", phase.upper())
    eng_cols[2].metric("Iterations", iterations)
    next_scan = engine.get("scan_interval_seconds") if engine else None
    if next_scan:
        eng_cols[3].metric("Scan interval", f"{next_scan}s")

    status_cols = st.columns(5)
    status_cols[0].metric("API", (health or {}).get("status", "down"))
    if last_scan:
        duration = last_scan.get("duration_sec")
        help_text = f"{last_scan.get('ts')} · {duration:.1f}s" if duration is not None else "—"
        status_cols[1].metric("Last Scan", last_scan.get("state", "?"), help=help_text)
    else:
        status_cols[1].metric("Last Scan", "never")
    status_cols[2].metric("Tokens", len(hot))
    status_cols[3].metric("Forecasts", len(forecasts))
    status_cols[4].metric("RPC pool", pool_state)

    render_unvalidated_score_badge()
    left, right = st.columns(2)
    with left:
        st.markdown("**Top Hype**")
        if hot.empty:
            st.info("No scored tokens yet — run ingestion or seed fixtures.")
        else:
            hot_display = hot.head(6).copy()
            hot_display["GMGN"] = [
                gmgn_token_url(chain, address)
                for chain, address in zip(hot_display.chain, hot_display.address, strict=True)
            ]
            if "risk_band" in hot_display.columns:
                hot_display["risk_band"] = hot_display["risk_band"].map(_band_cell)
            st.dataframe(
                hot_display[
                    ["symbol", "chain", "address", "GMGN", "hype", "risk_band", "research_priority"]
                ],
                width="stretch",
                hide_index=True,
                height=220,
                column_config={
                    "address": st.column_config.TextColumn("CA", width="medium"),
                    "GMGN": st.column_config.LinkColumn("GMGN", display_text="↗"),
                },
            )
    with right:
        st.markdown("**Top Research**")
        if research.empty:
            st.info("No research candidates yet.")
        else:
            research_display = research.head(6).copy()
            research_display["GMGN"] = [
                gmgn_token_url(chain, address)
                for chain, address in zip(
                    research_display.chain, research_display.address, strict=True
                )
            ]
            if "risk_band" in research_display.columns:
                research_display["risk_band"] = research_display["risk_band"].map(_band_cell)
            st.dataframe(
                research_display[
                    ["symbol", "chain", "address", "GMGN", "research_priority", "risk_band", "hype"]
                ],
                width="stretch",
                hide_index=True,
                height=220,
                column_config={
                    "address": st.column_config.TextColumn("CA", width="medium"),
                    "GMGN": st.column_config.LinkColumn("GMGN", display_text="↗"),
                },
            )

    f_left, f_right = st.columns(2)
    with f_left:
        forecast_denominations = _forecast_denominations(forecasts)
        if forecast_denominations == {"event"}:
            st.markdown("**Forecasts · by P(collapse · event horizon)**")
        elif "event" in forecast_denominations:
            st.markdown("**Forecasts · by P(collapse · mixed 24h/event)**")
        else:
            st.markdown("**Forecasts · by P(collapse 24h)**")
        if not forecasts:
            st.info("No forecasts yet — needs labeled history to train.")
        else:
            raw_fdf = pd.DataFrame(forecasts)
            forecast_mini_columns = ["symbol", "chain"]
            if "p_event" in raw_fdf.columns:
                forecast_mini_columns.append("p_event")
            forecast_mini_columns += [
                "p_ignition_24h",
                "p_collapse_24h",
                "expected_hours_to_collapse",
            ]
            if "denomination" in raw_fdf.columns:
                forecast_mini_columns.append("denomination")
            fdf = raw_fdf[forecast_mini_columns].head(6)
            fdf = fdf.round(3)
            st.dataframe(fdf, width="stretch", hide_index=True, height=220)
    with f_right:
        st.markdown("**Lifecycle · current phase**")
        if not lifecycle:
            st.info("No lifecycle phases yet.")
        else:
            ldf = pd.DataFrame(lifecycle)[["symbol", "chain", "phase", "ts"]].head(8)
            st.dataframe(ldf, width="stretch", hide_index=True, height=220)

    st.markdown("**Last scan pipeline**")
    if not last_scan:
        st.info("No scan has completed yet — the worker loop starts one immediately.")
    else:
        stage_data = [
            ("Profiles", last_scan["profiles"]),
            ("Pairs", last_scan["pairs"]),
            ("Mempool", last_scan["mempool"]),
            ("LP Removals", last_scan["lp_removals"]),
            ("Prelaunch", last_scan["prelaunch"]),
            ("Narrative", last_scan["narrative"]),
            ("Catalysts", last_scan["catalysts"]),
            ("Ignitions", last_scan["ignition_events"]),
            ("Fingerprints", last_scan["fingerprints"]),
            ("Lifecycle", last_scan["lifecycle"]),
            ("Forecasts", last_scan["forecasts"]),
            ("Scores", last_scan["scores"]),
            ("Archive", last_scan["archive"]),
            ("NTFY", last_scan["ntfy_sent"]),
            ("RPC Notify", last_scan["rpc_pool_notifications"]),
            ("RPC Snapshots", last_scan["rpc_pool_snapshots"]),
        ]
        stage_cols = st.columns(8)
        for i, (label, count) in enumerate(stage_data):
            stage_cols[i % 8].metric(label, count)

    st.markdown("**Recent alerts**")
    recent = (ops or {}).get("recent_alerts") or []
    if recent:
        alerts_df = pd.DataFrame(recent)[["created_at", "alert_type", "symbol", "state"]].head(6)
        st.dataframe(alerts_df, width="stretch", hide_index=True, height=220)
    else:
        st.info("No alerts have been pushed yet.")


@st.fragment(run_every=UI_REFRESH_SECONDS)
def render_active_view(view: str) -> None:
    """Render the selected view; the whole active view re-runs on the refresh cadence.

    ``Narrative Dev-Activity`` is intentionally excluded: it is itself a
    ``run_every`` fragment, and Streamlit fragments cannot be nested.
    ``Engine Control`` is also excluded because it has interactive buttons.
    """
    if view == "Command Center":
        command_center()
    elif view == "Top Hype Tokens":
        top_hype()
    elif view == "Top Research Candidates":
        top_research()
    elif view == "Risk Console":
        risk_console()
    elif view == "Independent Market Analysis":
        independent_market_analysis()
    elif view in {"Token Detail Page", "Why It Ranked", "What Changed"}:
        hot_df = score_frame("/tokens/hot", include_black=True)
        render_token_detail(token_selector(hot_df))
    elif view == "Historical Similar Setups":
        historical_setups()
    elif view == "Ignition Radar":
        ignition_radar()
    elif view == "Prelaunch Queue":
        prelaunch_queue()
    elif view == "Narrative Radar":
        narrative_radar()
    elif view == "Catalyst Timetable":
        catalyst_timetable()
    elif view == "Forecast":
        forecast_view()
    elif view == "Syndicate Fingerprint":
        syndicate_fingerprint()
    elif view == "Lifecycle Radar":
        lifecycle_radar()
    elif view == "RPC Pool Status":
        rpc_pool_status()
    elif view == "Archive & Retention":
        archive_retention()
    elif view == "Backtest & Drift":
        backtest_results()
    elif view == "Validation Integrity":
        validation_integrity_view()
    elif view == "Feed Health":
        feed_health()
    elif view == "Live Ops Console":
        live_ops_console()
    elif view == "Trading":
        from ui.trading_view import trading_view

        trading_view()
    elif view == "Alerts":
        alerts_view()


def _sidebar_nav() -> str:
    """Render the grouped, branded sidebar navigation; return the selected view.

    Each section gets its own radio so the sidebar reads as an organized
    command center instead of one flat 28-item list. The active selection is
    tracked in ``st.session_state["nav_view"]`` and kept in sync across the
    per-section radios.
    """
    if "nav_view" not in st.session_state:
        st.session_state.nav_view = "Command Center"

    st.sidebar.markdown(
        '<div class="sc-sidebar-brand">'
        '<span class="sc-logo">🐍</span>'
        '<div><div class="sc-sidebar-brand-name">SERPENT CIRCLE</div>'
        '<div class="sc-sidebar-brand-tag">Hype-Coin Engine</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )

    view = st.session_state.nav_view
    for section, views in NAV_SECTIONS:
        st.sidebar.markdown(
            f'<div class="sc-nav-section">{section}</div>',
            unsafe_allow_html=True,
        )
        key = f"nav_{section}"
        current = view if view in views else None
        # Force exactly one selected item across all section radios: the
        # section holding the active view shows it selected; every other
        # section renders with no selection.
        if current is not None:
            st.session_state[key] = current
        elif key in st.session_state:
            del st.session_state[key]
        picked = st.sidebar.radio(
            section,
            views,
            key=key,
            index=views.index(current) if current else None,
            on_change=_select_nav_view,
            args=(key,),
            format_func=lambda name: f"{VIEW_ICONS.get(name, '')} {name}".strip(),
            label_visibility="collapsed",
        )
        if picked is not None and picked != view:
            st.session_state.nav_view = picked
            st.rerun()
    return st.session_state.nav_view


def _select_nav_view(widget_key: str) -> None:
    """Persist the selection and clear other section radios before rerendering."""
    selected = st.session_state.get(widget_key)
    if selected in {view for _, views in NAV_SECTIONS for view in views}:
        st.session_state.nav_view = selected
        for section, _ in NAV_SECTIONS:
            other_key = f"nav_{section}"
            if other_key != widget_key and other_key in st.session_state:
                st.session_state[other_key] = None


def _sidebar_footer() -> None:
    """Compact brand footer with version and a live API status pill."""
    state, label = api_status(timeout=1.0)
    cls = {"ok": "ok", "yellow": "warn"}.get(state, "error")
    st.sidebar.markdown(
        f'<div class="sc-sidebar-footer">'
        f'<span class="sc-sidebar-ver">v{APP_VERSION}</span>'
        f'<span class="sc-pill sc-pill-{cls}">● {label}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Serpent Circle Hype-Coin Engine",
        page_icon="🐍",
        # Phone-first instantiation: a single centered column with the
        # sidebar collapsed for the primary smartphone screen.
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    # ── Branding: inject dark-theme CSS + Serpent Circle palette ──────────
    # The theme already renders the branded hero header, so no duplicate
    # st.title here.
    inject_theme()

    # Server-side SSE subscriber replaces the deprecated iframe bridges: the
    # daemon thread keeps the live engine snapshot in memory so the banner
    # below updates instantly on phase changes — no localStorage, no polling.
    start_engine_subscriber()

    view = _sidebar_nav()

    # Persistent live engine-status banner + system resource strip on every view.
    render_engine_banner()
    render_system_strip()

    if view == "Narrative Dev-Activity":
        # Own run_every fragment; Streamlit cannot nest fragments, so it renders
        # outside the refresh wrapper.
        narrative_dev_activity()
    elif view == "Engine Control":
        engine_control()
    elif view == "Night Crawlers":
        from ui.nightcrawler_view import nightcrawler_view

        nightcrawler_view()
    elif view == "Health & Diagnostics":
        from ui.health_diagnostics_view import health_diagnostics_view

        health_diagnostics_view()
    elif view == "Data Lake":
        data_lake_dashboard()
    elif view == "Confidence Dashboard":
        confidence_dashboard()
    elif view == "Webhook Manager":
        webhook_manager()
    else:
        render_active_view(view)

    _sidebar_footer()


if __name__ == "__main__":
    main()
