"""Direct test for scripts/plot/plot_cmor_partial_month_i2866.py (offline)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "scripts" / "plot" / "plot_cmor_partial_month_i2866.py")
_spec = importlib.util.spec_from_file_location("plot_i2866", _SCRIPT)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_measure_and_plot(tmp_path):
    rec = tmp_path / "after.json"
    mod.measure(rec, "after")
    rows = json.loads(rec.read_text())["rows"]
    # Each month written once, from a full calendar month of daily samples.
    assert [(r["link"], r["month"], r["samples"]) for r in rows] == [
        (1, 1, 31), (2, 2, 28)]
    png = tmp_path / "fig.png"
    mod.plot(rec, rec, png)
    assert png.stat().st_size > 0
