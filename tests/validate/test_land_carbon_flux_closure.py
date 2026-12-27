"""Independent carbon closure validator: budget algebra + it catches a leak."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_P = Path(__file__).resolve().parents[2] / "scripts/validate/land_carbon_flux_closure.py"
_spec = importlib.util.spec_from_file_location("land_carbon_flux_closure", _P)
v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v)


def test_budget_counts_unmet_respiration_as_not_emitted():
    # GPP 10, R_auto demand 6 of which 1 unmet, R_het 2 -> +3 gC/m2/day
    np.testing.assert_allclose(v.flux_budget(10.0, 6.0, 2.0, 1.0, days=2.0), 6.0)


def test_closure_passes_balanced_and_flags_a_leak():
    budget = v.flux_budget(np.array([10.0, 8.0]), np.array([5.0, 4.0]),
                           np.array([3.0, 3.0]), np.zeros(2), days=365.0)
    _, rel = v.closure(budget, budget, np.array([3650.0, 2920.0]))
    assert rel.max() == 0.0
    leak = budget + np.array([0.0, 0.01])        # 10 mgC/m2 created in column 1
    _, rel = v.closure(leak, budget, np.array([3650.0, 2920.0]))
    assert rel[1] > 1e-6 and rel[0] == 0.0       # above the default gate


def test_closure_refuses_nan_column():
    with pytest.raises(ValueError, match="non-finite"):
        v.closure(np.array([1.0, np.nan]), np.zeros(2), np.ones(2))


@pytest.mark.parametrize("average, result", [("mean", 0), ("inst", None)])
def test_only_window_means_are_accepted(tmp_path, average, result):
    """One year, two columns, GPP 3 = +2 in wood and 1 respired; an instantaneous tape says nothing about a year."""
    import xarray as xr
    flux = {"c_gpp": 3.0, "c_r_auto": 1.0, "c_r_het": 0.0, "c_unmet_npp_deficit": 0.0}
    xr.Dataset({**{k: (("time", "ncol"), np.full((1, 2), x)) for k, x in flux.items()}, "land_fraction": ("ncol", np.ones(2))},
               attrs={"tape_average": average}).to_netcdf(tmp_path / "tape.nc")
    for name, day, wood in (("a", 0.0, 0.0), ("b", 365.0, 730.0)):
        np.savez(tmp_path / f"{name}.npz", t_end_s=day * 86400.0,
                 **{f"carbon_{q}": np.full(2, wood if q == "C_wood" else 1.0) for q in v.POOLS})
    argv = ["--tape", str(tmp_path / "tape.nc"), "--restart-start", str(tmp_path / "a.npz"), "--restart-end", str(tmp_path / "b.npz"), "--days", "365"]
    if result is None:
        with pytest.raises(SystemExit, match="window means"):
            v.main(argv)
    else:
        assert v.main(argv) == result
