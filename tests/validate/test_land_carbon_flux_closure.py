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


def test_burnt_carbon_is_a_loss():
    np.testing.assert_allclose(v.flux_budget(10.0, 6.0, 2.0, 1.0, days=2.0, fire=0.5), 5.0)


def test_what_the_products_of_cleared_plants_release_is_a_loss():
    np.testing.assert_allclose(v.flux_budget(10.0, 6.0, 2.0, 1.0, days=2.0, land_use=1.0), 4.0)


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


@pytest.mark.parametrize("change, message", [
    ({}, None), ({"f_luc": 0.5, "wood_end": 517.5, "products": (40.0, 70.0), "land_use_change": "clearing"}, None),      # 30 cleared, 182.5 released
    ({"products": (40.0, 70.0), "land_use_change": "clearing"}, "no f_luc"), ({"fire": 0.5, "wood_end": 547.5, "burned_area": "ba.nc"}, None), ({"burned_area": "ba.nc"}, "no c_fire"), ({"wood_end": np.nan}, "non-finite"), ({"tape_average": "inst"}, "whole year"), ({"tape_freq": "monthly"}, "whole year"), ({"year_label": "all"}, "whole year"),
    ({"n_steps": 4380.0}, "whole year"),                                                    # the run covered half of the year
    ({"year_label": "1903"}, "do not bound"), ({"start": 465.0}, "do not bound"), ({"end": 565.0}, "do not bound"),
    ({"end": 730.0 + 10.0 / 1440.0}, "do not bound")])                                       # ten minutes into the next year
def test_tape_and_restarts_must_cover_the_same_whole_year(tmp_path, change, message):
    """GPP 3, of which 1 respired and 2 into wood; the numbers alone would also pass for another year with the same growth."""
    import json
    import xarray as xr
    flux = {"c_gpp": 3.0, "c_r_auto": 1.0, "c_r_het": 0.0, "c_unmet_npp_deficit": 0.0}
    if "fire" in change:
        flux["c_fire"] = change["fire"]
    if "f_luc" in change:
        flux["f_luc"] = change["f_luc"]
    attrs = {k: change.get(k, d) for k, d in (("tape_freq", "annual"), ("tape_average", "mean"), ("year_label", "1902"), ("dt", 3600.0), ("burned_area", ""), ("land_use_change", "none"))}
    xr.Dataset({**{k: (("time", "ncol"), np.full((1, 2), x)) for k, x in flux.items()}, "land_fraction": ("ncol", np.ones(2)),
                "n_steps": ("time", [change.get("n_steps", 8760.0)])}, attrs=attrs).to_netcdf(tmp_path / "tape.nc")
    for name, day, wood in (("start", 365.0, 0.0), ("end", 730.0, change.get("wood_end", 730.0))):                   # days since January 1, 1901
        np.savez(tmp_path / f"{name}.npz", metadata_json=json.dumps({"year": 1901}), t_end_s=change.get(name, day) * 86400.0,
                 **{f"carbon_{q}": np.full(2, wood if q == "C_wood" else 1.0) for q in v.POOLS},
                 **({"cover_year": 1902, **{f"product_{q}": np.full(2, change["products"][name == "end"] / 3) for q in v.PRODUCTS}} if "products" in change else {}))
    argv = ["--tape", str(tmp_path / "tape.nc"), "--restart-start", str(tmp_path / "start.npz"), "--restart-end", str(tmp_path / "end.npz")]
    if message is None:
        assert v.main(argv) == 0
    else:
        with pytest.raises(SystemExit, match=message):
            v.main(argv)
