"""Tests for scripts/coverage_history.py (README coverage trend).

The script runs in CI against coverage.xml and a history.json that may be
hand-edited or left over from an older format, so malformed history entries
or a malformed report must not crash it with a traceback (or leave
history.json updated while trend.svg stays stale).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "coverage_history.py"


def _load_module(tmp_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("coverage_history", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.COVERAGE_DIR = tmp_path / "coverage"
    module.HISTORY_PATH = module.COVERAGE_DIR / "history.json"
    module.TREND_PATH = module.COVERAGE_DIR / "trend.svg"
    module.XML_PATH = tmp_path / "coverage.xml"
    return module


def _write_xml(module: ModuleType, line_rate: str) -> None:
    module.XML_PATH.write_text(
        f'<?xml version="1.0"?><coverage line-rate="{line_rate}"></coverage>',
        encoding="utf-8",
    )


def _write_history(module: ModuleType, entries: object) -> None:
    module.COVERAGE_DIR.mkdir(parents=True, exist_ok=True)
    module.HISTORY_PATH.write_text(json.dumps(entries), encoding="utf-8")


def test_well_formed_history(tmp_path: Path) -> None:
    module = _load_module(tmp_path)
    _write_xml(module, "0.85")
    _write_history(module, [{"date": "2026-12-20", "pct": 90.0}])

    assert module.main() == 0

    history = json.loads(module.HISTORY_PATH.read_text(encoding="utf-8"))
    assert [h["pct"] for h in history] == [85.0, 90.0]
    assert "85.0%" in module.TREND_PATH.read_text(encoding="utf-8")


def test_malformed_history_entries_do_not_crash(tmp_path: Path) -> None:
    module = _load_module(tmp_path)
    _write_xml(module, "0.85")
    _write_history(
        module,
        [
            {"date": "2026-12-20", "pct": "not-a-number"},
            {"date": 123, "pct": None},
            {"date": "2026-12-19", "pct": float("nan")},
            {"pct": [1, 2]},
            "junk",
            42,
        ],
    )

    # Previous pct is unusable, so no drop verdict — but the run succeeds
    # and both outputs are written.
    assert module.main() == 0
    history = json.loads(module.HISTORY_PATH.read_text(encoding="utf-8"))
    assert history[0]["pct"] == 85.0
    svg = module.TREND_PATH.read_text(encoding="utf-8")
    assert "85.0%" in svg
    assert "nan" not in svg.lower()


def test_drop_detection_accepts_numeric_string_pct(tmp_path: Path) -> None:
    module = _load_module(tmp_path)
    _write_xml(module, "0.85")
    _write_history(module, [{"date": "2026-12-20", "pct": "99.0"}])

    assert module.main() == 2  # 99.0 -> 85.0 is a >10pp drop


def test_malformed_xml_exits_cleanly(tmp_path: Path) -> None:
    module = _load_module(tmp_path)
    module.XML_PATH.write_text("this is not xml", encoding="utf-8")

    with pytest.raises(SystemExit):
        module.main()
    assert not module.HISTORY_PATH.exists()


def test_non_numeric_line_rate_exits_cleanly(tmp_path: Path) -> None:
    module = _load_module(tmp_path)
    _write_xml(module, "abc")

    with pytest.raises(SystemExit):
        module.main()
    assert not module.HISTORY_PATH.exists()
