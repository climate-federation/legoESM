"""Direct tests of the #2850 Tiedtke budget probe and its plot script."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]


def _load(rel):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probe_budget_closes_on_oracle_columns():
    probe = _load("scripts/validate/tiedtke_water_budget.py")
    name, args = next(probe.oracle_cases())
    b = probe.budget(probe.scheme("code"), args)
    assert b["ldcum"].sum() >= 10
    # the fixture has near-inactive columns (scale ~1e-12): bound by the
    # largest column's int|dq_v| dp/g, not per column
    assert np.all(np.abs(b["resid"]) <= 1e-12 * b["scale"].max())
    assert np.all(np.isfinite(b["efroz"]))


def test_plot_script_writes_png(tmp_path, monkeypatch):
    plot = _load("scripts/plot/plot_tiedtke_water_budget.py")
    for lab in ("b", "f"):
        np.savez(tmp_path / f"{lab}.npz", git_sha="abc",
                 **{"issue_Ttop240/resid": np.ones(4), "issue_Ttop200/efroz": np.zeros(4),
                    "issue_cold_Tsfc272/efroz": np.ones(4)})
    out = tmp_path / "x.png"
    monkeypatch.setattr(sys, "argv", ["p", "--base", str(tmp_path / "b.npz"),
                                      "--fix", str(tmp_path / "f.npz"), "--out", str(out)])
    plot.main()
    assert out.stat().st_size > 0
