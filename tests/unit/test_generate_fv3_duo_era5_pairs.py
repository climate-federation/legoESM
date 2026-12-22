"""The dycore-only pair generator: start-time schedule and one sample."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest
import xarray as xr

from tests.atmosphere.nonhydrostatic.unit.test_fv3_duo_era5_nh_ic import DT, _build

_spec = importlib.util.spec_from_file_location(
    "generate_fv3_duo_era5_pairs",
    Path(__file__).resolve().parents[2] / "scripts/data/generate_fv3_duo_era5_pairs.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def test_start_times_rotate_the_hour_and_shards_partition_them():
    t = gen.start_times("1940-01-01T00", "1941-01-01T00", 78)
    assert t[0] == np.datetime64("1940-01-01T00") and t[-1] < np.datetime64("1941-01-01T00")
    assert np.all(np.diff(t) == np.timedelta64(78, "h"))
    hours = (t - t.astype("datetime64[D]")).astype(int)
    assert sorted(set(hours.tolist())) == [0, 6, 12, 18]
    parts = np.sort(np.concatenate([t[i::3] for i in range(3)]))
    assert np.array_equal(parts, t)


def test_at_pressure_is_np_interp_with_nan_outside():
    rng = np.random.default_rng(0)
    lnp = np.cumsum(rng.uniform(0.05, 0.3, (7, 9)), axis=1) + 5.0
    x = rng.normal(size=(7, 9))
    lnp[3] = np.log(np.linspace(200.0, 4000.0, 9))         # nodes hit exactly
    targets = np.concatenate([np.exp([4.0, 99.0]), [200.0, 2100.0, 4000.0],
                              np.exp(rng.uniform(5.0, 7.5, 6))])
    want = np.array([np.interp(np.log(targets), lnp[i], x[i], left=np.nan, right=np.nan)
                     for i in range(7)])
    got = gen.probe.at_pressure(x, lnp, targets)
    assert np.isnan(want).any() and np.isfinite(want).any()
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13, equal_nan=True)
    assert got[3, 2] == x[3, 0] and got[3, 4] == x[3, -1]       # exact end points
    # codex: lo + 1 * (hi - lo) is not hi in floating point
    tiny = gen.probe.at_pressure(np.array([[1.0, 1e-20]]), np.log([[100.0, 1000.0]]), [1000.0])
    assert tiny[0, 0] == 1e-20
    with pytest.raises(ValueError, match="ascending"):
        gen.probe.at_pressure(x, lnp[:, ::-1], targets)


def test_one_sample_holds_the_advanced_state_and_its_budgets(tmp_path):
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, ic = _build(u_solid=20.0)
    view = gen.probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    ps = float(np.asarray(gen.probe.pressure_levels(dyn, ic, view, [5.0e4])["ps"]).mean())
    plevs = [0.9 * ps, 2.0 * ps]                     # one inside, one below ground
    ds, attrs = gen.make_sample(dyn, view, ic, DT, 2, plevs)
    ref = dyn.step(dyn.step(ic, DT), DT)
    for k, v in ref["state"].items():
        assert ds[f"state_{k}"].dtype == np.float32
        assert np.array_equal(ds[f"state_{k}"].values, np.asarray(v, dtype=np.float32))
    assert np.array_equal(ds["state_q"].values, np.asarray(ref["q"][0], dtype=np.float32))
    for k, v in {**ic["state"], "q": ic["q"][0]}.items():
        assert ds[f"in_state_{k}"].dtype == np.float32
        assert np.array_equal(ds[f"in_state_{k}"].values, np.asarray(v, dtype=np.float32))
    assert not np.array_equal(ds["in_state_u"].values, ds["state_u"].values)
    want = gen.probe.pressure_levels(dyn, ref, view, plevs)
    for k in ("z", "t", "u", "v", "w", "q"):
        assert ds[f"out_{k}"].shape == (6 * dyn.grid.n ** 2, 2)
        assert np.isfinite(ds[f"out_{k}"].values[:, 0]).any()
        assert np.isnan(ds[f"out_{k}"].values[:, 1]).all()
        assert np.array_equal(ds[f"out_{k}"].values, want[k].astype(np.float32),
                              equal_nan=True)
    assert not np.array_equal(ds["in_u"].values, ds["out_u"].values, equal_nan=True)
    assert attrs["budgets_end"]["energy"] == gen.probe.budgets(dyn, ref, view)["energy"]
    assert attrs["budgets_start"]["dry_mass"] == gen.probe.budgets(dyn, ic, view)["dry_mass"]
    assert len(attrs["input_state_sha256_fp64"]) == 64
    ds.attrs["sample"] = json.dumps(attrs)
    ds.to_zarr(str(tmp_path / "s.zarr"))
    back = xr.open_zarr(str(tmp_path / "s.zarr"))
    assert json.loads(back.attrs["sample"])["budgets_end"] == attrs["budgets_end"]
    assert np.array_equal(back["out_t"].values, ds["out_t"].values, equal_nan=True)


def test_a_nonfinite_run_gives_no_sample():
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, ic = _build()
    view = gen.probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    bad = {**ic, "state": {**ic["state"],
                           "pt": jax.numpy.asarray(ic["state"]["pt"]) * np.nan}}
    assert gen.make_sample(dyn, view, bad, DT, 1, [5.0e4]) is None


def test_years_keep_only_those_start_times_and_the_1482_h_grid_is_the_old_shards():
    old = gen.start_times("1940-01-01T00", "2024-01-01T00", 78)
    old = np.sort(np.concatenate([old[i::152] for i in range(0, 152, 19)]))
    new = gen.start_times("1940-01-01T00", "2024-01-01T00", 1482)
    assert new.size == 497 and np.array_equal(new, old)
    val = gen.start_times("1940-01-01T00", "2024-01-01T00", 1482, [1958, 1978, 1998, 2018])
    years = val.astype("datetime64[Y]").astype(int) + 1970
    assert val.size == 23 and set(years.tolist()) == {1958, 1978, 1998, 2018}
    assert np.array_equal(val, new[np.isin(new.astype("datetime64[Y]").astype(int) + 1970,
                                           [1958, 1978, 1998, 2018])])
