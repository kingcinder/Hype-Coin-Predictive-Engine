"""Trading-facing summary of whether the mission signals are validated.

The engine's signals are research outputs, not validated predictors.
Anything that offers a trading decision must say so explicitly, so this
module derives two flags + reasons from the newest ``validation-*.json``
report and the API surfaces them verbatim: ``entry_validated`` for the
entry mission (catch new moons) and ``exit_validated`` for the exit
mission (reap the harvest). Since amendment 2026-12-07 it also derives
the EVENT mission's falsification-gate state from the same report's
F1–F6 block (``event_validation_status``) — reported beside the 24h
flags, never instead of them (validation-spec §6.2). Each keeps the old single gate's one
property worth keeping — a strict beat on the live stratum / held-out
episodes — applied to its own half of the mission. The retired
single-flag gate is gone, not kept as a third read: a retired gate
that still prints will still be read as a verdict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPORTS_DIR = Path(__file__).resolve().parents[1] / "reports"


def _find_cell(cells: list[dict[str, Any]], output: str, metric: str) -> dict[str, Any] | None:
    for cell in cells:
        if cell.get("output") == output and cell.get("metric") == metric:
            return cell
    return None


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return "n/a"


# Entry-mission gate (Task 6, spec §6). p_ignition calibration must
# merely clear its bar, but
# the live-stratum entry cells must *beat* their baselines outright — an
# entry ranking that only matches the live base hit rate has no edge.
_ENTRY_REQUIRED_CELLS: tuple[tuple[str, str, str], ...] = (
    ("p_ignition_24h", "calibration_error", "p_ignition calibration"),
    ("entry_priority:live", "precision_at_20", "entry precision@20 (live tokens)"),
    ("entry_priority:live", "gain_lift_top_decile", "entry gain lift (live tokens)"),
)

_ENTRY_STRICT_BEAT_OUTPUTS: frozenset[str] = frozenset({"entry_priority:live"})


def entry_validation_status(reports_dir: Path | None = None) -> dict[str, Any]:
    """Return ``entry_validated`` plus a reason taken from the newest report.

    The flag is ``True`` only when every required metric has
    enough samples and clears its baseline, with the live-stratum cells
    required to beat outright. A report carrying the forecast-freshness
    cell as ``insufficient_data`` fails immediately with the
    stale-forecasts reason, ahead of any per-cell problem list — stale
    forecasts are never read as a current entry signal.
    """
    directory = REPORTS_DIR if reports_dir is None else Path(reports_dir)
    reports = sorted(directory.glob("validation-*.json"))
    if not reports:
        return {
            "entry_validated": False,
            "entry_validation_report": None,
            "entry_validation_reason": "no validation report has been generated",
        }

    # The report's own timestamp, not the filename (hand-named reports
    # can be newer than the CLI's timestamped names).
    loaded: list[tuple[str, Path, dict[str, Any]]] = []
    unreadable: list[str] = []
    for path in reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            unreadable.append(path.name)
            continue
        if isinstance(report, dict):
            loaded.append((str(report.get("generated_at_utc") or ""), path, report))
    if not loaded:
        name = reports[-1].name
        return {
            "entry_validated": False,
            "entry_validation_report": name,
            "entry_validation_reason": f"latest validation report is unreadable ({name})",
        }
    _, report_path, report = max(loaded, key=lambda item: item[0])

    raw_cells = report.get("cells")
    cells = (
        [cell for cell in raw_cells if isinstance(cell, dict)]
        if isinstance(raw_cells, list)
        else []
    )

    # Freshness precondition (spec §3/§10) takes precedence over every
    # per-cell problem: this report's entry data was stale when generated.
    freshness = _find_cell(cells, "forecasts", "freshness")
    if freshness is not None and str(freshness.get("verdict") or "") == "insufficient_data":
        note = str(freshness.get("note") or "")
        reason = (
            note
            if note.startswith("stale forecasts")
            else (
                "stale forecasts: newest forecast decision_ts unknown is older "
                "than forecast_max_staleness_hours"
            )
        )
        return {
            "entry_validated": False,
            "entry_validation_report": report_path.name,
            "entry_validation_reason": reason,
        }

    problems: list[str] = []
    for output, metric, label in _ENTRY_REQUIRED_CELLS:
        cell = _find_cell(cells, output, metric)
        if cell is None:
            problems.append(f"{label}: missing")
            continue
        verdict = str(cell.get("verdict") or "unknown")
        if verdict in {"worse_than_baseline", "insufficient_data", "unknown"}:
            problems.append(
                f"{label} {_fmt(cell.get('value'))} "
                f"vs {_fmt(cell.get('baseline_value'))} ({verdict})"
            )
        elif output in _ENTRY_STRICT_BEAT_OUTPUTS and verdict not in {
            "beats_baseline",
            "better_than_baseline",
        }:
            problems.append(
                f"{label} {_fmt(cell.get('value'))} "
                f"vs {_fmt(cell.get('baseline_value'))} ({verdict})"
            )

    if problems:
        resolved = _find_cell(cells, "entry_priority:live", "precision_at_20")
        n = resolved.get("n") if resolved else "unknown"
        reason = (
            f"entry signals are not validated ({report_path.name}): "
            + "; ".join(problems)
            + f"; n={n} eval entry rows"
        )
        return {
            "entry_validated": False,
            "entry_validation_report": report_path.name,
            "entry_validation_reason": reason,
        }

    return {
        "entry_validated": True,
        "entry_validation_report": report_path.name,
        "entry_validation_reason": (
            f"all required entry metrics clear their baselines ({report_path.name})"
        ),
    }


# Exit-mission gate (Task 8, spec §6). Every required cell sits on the
# single exit_policy
# output and every one must *beat* the fixed-ladder baseline outright —
# the captured-fraction cell must strict-beat the ladder, and BOTH the
# median and the p25 captured-fraction cells must strict-beat theirs.
# A mean-only (or median-only) win does not open the gate: a policy
# that helps typical trades and hurts bad ones fails where the money
# is lost.
_EXIT_REQUIRED_CELLS: tuple[tuple[str, str, str], ...] = (
    ("exit_policy", "captured_fraction", "exit captured fraction vs ladder"),
    ("exit_policy", "median_captured_fraction", "exit median captured fraction vs ladder"),
    ("exit_policy", "p25_captured_fraction", "exit p25 captured fraction vs ladder"),
)

_EXIT_STRICT_BEAT_OUTPUTS: frozenset[str] = frozenset({"exit_policy"})


def exit_validation_status(reports_dir: Path | None = None) -> dict[str, Any]:
    """Return ``exit_validated`` plus a reason taken from the newest report.

    Structural copy of :func:`entry_validation_status` over the exit
    cells: the flag is ``True`` only when every required captured-
    fraction cell has enough samples and beats its fixed-ladder
    baseline outright — mean, median, AND p25. Until Task 9 wires real
    exit rows into the harness, reports carry no passing exit cells
    and the gate honestly reads ``False``.
    """
    directory = REPORTS_DIR if reports_dir is None else Path(reports_dir)
    reports = sorted(directory.glob("validation-*.json"))
    if not reports:
        return {
            "exit_validated": False,
            "exit_validation_report": None,
            "exit_validation_reason": "no validation report has been generated",
        }

    # The report's own timestamp, not the filename (hand-named reports
    # can be newer than the CLI's timestamped names).
    loaded: list[tuple[str, Path, dict[str, Any]]] = []
    unreadable: list[str] = []
    for path in reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            unreadable.append(path.name)
            continue
        if isinstance(report, dict):
            loaded.append((str(report.get("generated_at_utc") or ""), path, report))
    if not loaded:
        name = reports[-1].name
        return {
            "exit_validated": False,
            "exit_validation_report": name,
            "exit_validation_reason": f"latest validation report is unreadable ({name})",
        }
    _, report_path, report = max(loaded, key=lambda item: item[0])

    raw_cells = report.get("cells")
    cells = (
        [cell for cell in raw_cells if isinstance(cell, dict)]
        if isinstance(raw_cells, list)
        else []
    )
    problems: list[str] = []
    for output, metric, label in _EXIT_REQUIRED_CELLS:
        cell = _find_cell(cells, output, metric)
        if cell is None:
            problems.append(f"{label}: missing")
            continue
        verdict = str(cell.get("verdict") or "unknown")
        if verdict in {"worse_than_baseline", "insufficient_data", "unknown"}:
            problems.append(
                f"{label} {_fmt(cell.get('value'))} "
                f"vs {_fmt(cell.get('baseline_value'))} ({verdict})"
            )
        elif output in _EXIT_STRICT_BEAT_OUTPUTS and verdict not in {
            "beats_baseline",
            "better_than_baseline",
        }:
            problems.append(
                f"{label} {_fmt(cell.get('value'))} "
                f"vs {_fmt(cell.get('baseline_value'))} ({verdict})"
            )

    if problems:
        resolved = _find_cell(cells, "exit_policy", "captured_fraction")
        n = resolved.get("n") if resolved else "unknown"
        reason = (
            f"exit policy is not validated ({report_path.name}): "
            + "; ".join(problems)
            + f"; n={n} eval exit rows"
        )
        return {
            "exit_validated": False,
            "exit_validation_report": report_path.name,
            "exit_validation_reason": reason,
        }

    return {
        "exit_validated": True,
        "exit_validation_report": report_path.name,
        "exit_validation_reason": (
            f"all required exit metrics beat their ladder baselines ({report_path.name})"
        ),
    }


def _load_newest_report(
    reports_dir: Path | None,
) -> tuple[Path | None, dict[str, Any] | None, str | None]:
    """(path, report, problem) for the newest report by its own timestamp.

    Same selection rule as the entry/exit gates: the report's own
    ``generated_at_utc``, not the filename. ``problem`` is a
    human-readable reason when no usable report exists.
    """
    directory = REPORTS_DIR if reports_dir is None else Path(reports_dir)
    reports = sorted(directory.glob("validation-*.json"))
    if not reports:
        return None, None, "no validation report has been generated"
    loaded: list[tuple[str, Path, dict[str, Any]]] = []
    for path in reports:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(report, dict):
            loaded.append((str(report.get("generated_at_utc") or ""), path, report))
    if not loaded:
        name = reports[-1].name
        return None, None, f"latest validation report is unreadable ({name})"
    _, report_path, report = max(loaded, key=lambda item: item[0])
    return report_path, report, None


def event_validation_status(reports_dir: Path | None = None) -> dict[str, Any]:
    """Return the event mission's falsification-gate state (spec §6.2).

    The gate reads the newest report's ``falsification`` block — the
    S16 F1–F6 bars the harness now grades on every run (amendment
    2026-12-07: the bars are status gates, not report-only). States:

    - ``falsified``: at least one bar FAILED at or above its verdict
      floor. This is a verdict about the model, and it is the state
      the event forecast engine surfaces as its run status.
    - ``validated``: no bar failed and the §6.2 declaration holds
      (entry: F1+F2+F3 cleared; exit: F6 cleared).
    - ``not_yet_falsifiable``: no bar failed, but at least one is
      still short of its floor — the reason names each bar's numeric
      shortfall, per the spec's denominator rules (report n>=30,
      verdict n>=100; a block over the censoring-share limit reports
      its bars as not-yet, never as failed).
    - ``unreported``: no report, an unreadable newest report, or a
      report written before the gates were wired (no falsification
      block). Unreported is NOT a pass: both validated flags read
      False.

    The event booleans are reported BESIDE the 24h entry/exit flags,
    never instead of them (spec §6.2).
    """
    report_path, report, problem = _load_newest_report(reports_dir)
    if report is None or report_path is None:
        return {
            "event_entry_validated": False,
            "event_exit_validated": False,
            "event_validation_state": "unreported",
            "event_validation_report": None,
            "event_validation_reason": problem or "no validation report has been generated",
            "event_falsification": [],
            "event_better_than_v1_baseline": False,
            "event_declaration_note": "",
        }
    raw_bars = report.get("falsification")
    if not isinstance(raw_bars, list) or not raw_bars:
        return {
            "event_entry_validated": False,
            "event_exit_validated": False,
            "event_validation_state": "unreported",
            "event_validation_report": report_path.name,
            "event_validation_reason": (
                f"newest validation report ({report_path.name}) carries no "
                "falsification block — it predates the F1–F6 status gates"
            ),
            "event_falsification": [],
            "event_better_than_v1_baseline": False,
            "event_declaration_note": "",
        }
    bars = [bar for bar in raw_bars if isinstance(bar, dict)]
    entry_validated = bool(report.get("event_entry_validated"))
    exit_validated = bool(report.get("event_exit_validated"))
    better = bool(report.get("event_better_than_v1_baseline"))
    note = str(report.get("event_declaration_note") or "")
    failed = [bar for bar in bars if str(bar.get("status") or "") == "failed"]
    if failed:
        names = ", ".join(str(bar.get("bar") or "?") for bar in failed)
        details = "; ".join(
            f"{bar.get('bar')}: {bar.get('note') or bar.get('shortfall') or 'failed'}"
            for bar in failed
        )
        state = "falsified"
        reason = f"event model FALSIFIED by {names} ({report_path.name}): {details}"
    elif entry_validated and exit_validated:
        state = "validated"
        reason = note or f"event model validated ({report_path.name})"
    else:
        pending = [bar for bar in bars if str(bar.get("status") or "") != "cleared"]
        shortfalls = "; ".join(
            f"{bar.get('bar')}: {bar.get('shortfall') or bar.get('note') or 'not cleared'}"
            for bar in pending
        )
        state = "not_yet_falsifiable"
        reason = (
            f"event model not yet falsifiable ({report_path.name}): {shortfalls}"
            if shortfalls
            else f"event model not yet validated ({report_path.name})"
        )
    return {
        "event_entry_validated": entry_validated,
        "event_exit_validated": exit_validated,
        "event_validation_state": state,
        "event_validation_report": report_path.name,
        "event_validation_reason": reason,
        "event_falsification": bars,
        "event_better_than_v1_baseline": better,
        "event_declaration_note": note,
    }


def mission_validation_status(reports_dir: Path | None = None) -> dict[str, Any]:
    """Merge of entry_validation_status + exit_validation_status +
    event_validation_status.

    The retired single-flag keys are REMOVED, not renamed; consumers
    must read entry_validated / exit_validated and their
    *_validation_reason strings. The event keys are additive (spec
    §6.2: reported beside the 24h gates, never instead of them).
    """
    return {
        **entry_validation_status(reports_dir),
        **exit_validation_status(reports_dir),
        **event_validation_status(reports_dir),
    }
