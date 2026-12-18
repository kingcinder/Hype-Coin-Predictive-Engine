"""Versioned, structured report format for benchmark runs.

``ValidationReport`` is the canonical run-over-run artifact (design doc
§2.1.5): machine-readable JSON carrying partition metadata, per-cell metrics
with baselines and verdicts, and leakage flags. Console output is a derived
view, never the source of truth.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

REPORT_FORMAT_VERSION = 1


@dataclass
class MetricCell:
    """One metric for one output, in one regime window."""

    output: str  # e.g. risk_band, collapse_probability_24h, exit_risk
    metric: str  # brier / ece / precision@10 / concordance / ordinal_distance
    regime: str  # bull / bear / dead / mixed / unclassified
    n: int
    value: float
    ci_low: float
    ci_high: float
    baseline_value: float
    baseline_ci_low: float
    baseline_ci_high: float
    verdict: str  # better/indistinguishable/worse/insufficient_data
    leakage_suspected: bool = False
    note: str = ""
    # Number of independent assets behind an asset-bootstrapped cell. None for
    # row-level cells that do not use the asset-level verdict.
    n_assets: int | None = None

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        # B4 report key: the pre-registered schema calls the baseline "baseline"
        # while the original cell schema calls it "baseline_value". Emit both so
        # existing consumers and the pre-registration both read the same cell.
        data["baseline"] = self.baseline_value
        return data


@dataclass
class ValidationReport:
    report_format_version: int = REPORT_FORMAT_VERSION
    generated_at_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_sha: str = ""
    model_version: str = ""
    database_digest: dict[str, int] = field(default_factory=dict)
    partition: dict[str, object] = field(default_factory=dict)
    cells: list[MetricCell] = field(default_factory=list)
    suspicious_results: list[dict[str, object]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Outcome rows past their window that still have no established label.
    # They are withheld from every metric; the count makes the backlog visible.
    unresolved_outcomes: int = 0
    # Top-of-file label accounting (B4): confirmatory metrics are conditional
    # on resolved v3_bounded rows; censored rows with censored_at set are
    # reported separately from the unresolved backlog.
    resolved: int = 0
    censored: int = 0
    # v1_unbounded rows are retrospective/exploratory only and never enter the
    # confirmatory cells. This section carries their count and the explicit
    # "no confirmatory claim" text.
    retrospective_exploratory: dict[str, object] = field(default_factory=dict)
    # Event-mission falsification block (validation-spec §6/§8, wired as
    # STATUS GATES by amendment 2026-12-07): one row per F1–F6 bar
    # (status, deciding values + CIs, denominator, numeric shortfall),
    # the §6.2 declaration booleans, and the per-block denominator
    # summaries. ``validation.status.event_validation_status`` reads
    # these as the event mission's gate — beside the 24h entry/exit
    # gates, never instead of them. Reports written before the wiring
    # carry no block; the gate reads those as "unreported", not as a
    # pass.
    falsification: list[dict[str, object]] = field(default_factory=list)
    event_entry_validated: bool = False
    event_exit_validated: bool = False
    event_better_than_v1_baseline: bool = False
    event_declaration_note: str = ""
    event_entry_summary: dict[str, object] = field(default_factory=dict)
    event_exit_summary: dict[str, object] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {
                "report_format_version": self.report_format_version,
                "generated_at_utc": self.generated_at_utc,
                "git_sha": self.git_sha,
                "model_version": self.model_version,
                "database_digest": self.database_digest,
                "partition": self.partition,
                "cells": [cell.as_dict() for cell in self.cells],
                "suspicious_results": self.suspicious_results,
                "notes": self.notes,
                "unresolved_outcomes": self.unresolved_outcomes,
                "resolved": self.resolved,
                "censored": self.censored,
                "retrospective_exploratory": self.retrospective_exploratory,
                "falsification": self.falsification,
                "event_entry_validated": self.event_entry_validated,
                "event_exit_validated": self.event_exit_validated,
                "event_better_than_v1_baseline": self.event_better_than_v1_baseline,
                "event_declaration_note": self.event_declaration_note,
                "event_entry_summary": self.event_entry_summary,
                "event_exit_summary": self.event_exit_summary,
            },
            indent=2,
            default=str,
        )

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path
