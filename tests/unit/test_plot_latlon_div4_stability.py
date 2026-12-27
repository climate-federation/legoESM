"""Direct test of scripts/plot/plot_latlon_div4_stability.py (#2820)."""
import importlib.util
from pathlib import Path

_P = Path(__file__).resolve().parents[2] / "scripts/plot/plot_latlon_div4_stability.py"


def test_spectrum_vs_dt_runs_and_shape(float64):
    spec = importlib.util.spec_from_file_location("plot_div4", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = mod.spectrum_vs_dt(24, [900.0], ("ssp_rk3",))
    assert list(out) == ["ssp_rk3"] and len(out["ssp_rk3"]) == 1
    assert 0.0 < out["ssp_rk3"][0] <= 1.0 + 1e-9   # cmip_ocean_slab deck: stable
