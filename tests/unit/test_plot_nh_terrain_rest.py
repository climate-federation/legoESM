"""Direct test of the #2821 rest-over-mountain plot script (plot mode)."""
import importlib.util
from pathlib import Path

import numpy as np

_P = Path(__file__).resolve().parents[2] / "scripts/plot/plot_nh_terrain_rest.py"
_spec = importlib.util.spec_from_file_location("plot_nh_terrain_rest", _P)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_plot_writes_png(tmp_path):
    t = 6.0 * np.arange(1, 4)
    for lab in ("main", "fix"):
        np.savez(tmp_path / f"{lab}.npz", t=t, umax=np.array([1e-3, 2e-3, 3e-3]),
                 wmax=np.array([1e-3, 1e-3, 1e-3]), rel_dmass=0.0, label=lab, sha="x")
    mod.plot(tmp_path)
    assert (tmp_path / "nh_terrain_rest.png").stat().st_size > 0
