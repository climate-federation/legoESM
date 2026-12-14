"""Smoke test for scripts/plot/plot_mpas_ice_tile_law_1320.py (#1320)."""
import runpy
from pathlib import Path

import numpy as np

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "scripts/plot/plot_mpas_ice_tile_law_1320.py")


def test_plot_runs_and_the_two_laws_differ(tmp_path):
    main = runpy.run_path(str(_SCRIPT))["main"]
    out = tmp_path / "ice_tile_law.png"
    T, res = main(str(out), n_sweep=2)
    assert out.stat().st_size > 0 and len(T) == 2
    for law in ("ocean", "tiled"):
        assert np.isfinite(res[law][0]).all() and np.isfinite(res[law][1]).all()
    assert not np.allclose(res["ocean"][0], res["tiled"][0], rtol=1e-6)
