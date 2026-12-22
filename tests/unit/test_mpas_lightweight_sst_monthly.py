"""MPAS lane recording: SST/sea-ice series and zonal monthly means.

``ModelDriver._run_column`` keeps its own lightweight series and never calls
the collector's ``save()``; before this, its ``sst``/``sic`` were written
all-NaN and the fed zonal monthly accumulator was discarded unless
``cmip_output`` was on and the run completed cleanly.
"""

from __future__ import annotations

import inspect
from pathlib import Path
import types

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")

from legoesm.diagnostics.monthly_means import MonthlyAccumulator
from legoesm.driver.model_driver import ModelDriver
from legoesm.grids.vertical import create_sigma_coordinate


def _stub(f_land, owned=None, area=None):
    drv = ModelDriver.__new__(ModelDriver)
    n = 4 if f_land is None and owned is None else len(
        owned if owned is not None else f_land)
    drv.grid = types.SimpleNamespace(
        areaCell=jnp.asarray(np.ones(n) if area is None else area))
    drv._f_land = None if f_land is None else jnp.asarray(f_land)
    drv._voronoi_layout = (None if owned is None else types.SimpleNamespace(
        owned_mask_cells=jnp.asarray(owned)))
    return drv


def test_sst_mean_excludes_land_and_weights_by_ocean_fraction():
    sst = np.array([300.0, 280.0, np.nan, 290.0])   # land cell holds NaN
    sic = np.array([0.0, 0.5, np.nan, 0.0])
    f_land = np.array([0.0, 0.0, 1.0, 0.5])
    sst_m, sic_m = _stub(f_land)._mpas_sst_sic_means(sst, sic)
    w = np.array([1.0, 1.0, 0.0, 0.5])
    assert sst_m == pytest.approx((300.0 + 280.0 + 0.5 * 290.0) / w.sum())
    assert sic_m == pytest.approx(0.5 / w.sum())


def test_sst_mean_is_area_weighted():
    """Variable-resolution mesh: a cell three times larger counts three times."""
    sst = np.array([300.0, 280.0])
    sst_m, sic_m = _stub(None, area=np.array([3.0, 1.0]))._mpas_sst_sic_means(
        sst, np.zeros(2))
    assert sst_m == pytest.approx((3.0 * 300.0 + 280.0) / 4.0)
    assert sic_m == 0.0


def test_sst_mean_owned_cells_only_under_partition():
    pytest.importorskip("mpi4py")
    sst = np.array([300.0, 280.0, 9999.0])          # halo sentinel
    owned = np.array([True, True, False])
    sst_m, _ = _stub(np.zeros(3), owned)._mpas_sst_sic_means(sst, np.zeros(3))
    assert sst_m == pytest.approx(290.0)


def test_sst_mean_nan_without_held_sst():
    assert all(np.isnan(_stub(None)._mpas_sst_sic_means(None, None)))


def _monthly_stub(tmp_path, monthly_means=True):
    acc = MonthlyAccumulator(nlev=3, n_lat_bins=4)
    lat = np.array([-60.0, -20.0, 20.0, 60.0])
    for doy in (1.0, 2.0, 3.0):
        acc.add_2d(doy, 1, {"tos": np.array([280.0, 300.0, 302.0, 282.0])}, lat)
    drv = ModelDriver.__new__(ModelDriver)
    drv.diagnostics = types.SimpleNamespace(
        monthly_accum=acc, monthly_means=monthly_means)
    drv._output_dir = Path(tmp_path)
    drv.sigma = create_sigma_coordinate(3)
    return drv


def test_monthly_means_written_at_checkpoint(tmp_path):
    _monthly_stub(tmp_path)._write_mpas_monthly_means(30.0, 11520)
    z = np.load(tmp_path / "monthly_means_day_0030.npz")
    assert list(z["month_nums"]) == [1]
    # #2900: the sampling events behind each mean, so a month split across
    # chain jobs is recognisable and recombinable
    assert z["count_zonal_tos"].shape == z["zonal_tos"].shape
    assert set(z["count_zonal_tos"][0].tolist()) <= {0, 3}
    zonal = [k for k in z.files if k.startswith("zonal_")]
    assert zonal, z.files
    assert np.nanmax(z[zonal[0]]) == pytest.approx(302.0)


def test_monthly_means_fractional_day_named_by_step(tmp_path):
    _monthly_stub(tmp_path)._write_mpas_monthly_means(30.5, 11712)
    assert (tmp_path / "monthly_means_day_0030_step11712.npz").exists()


def test_monthly_means_noop_when_off(tmp_path):
    _monthly_stub(tmp_path, monthly_means=False)._write_mpas_monthly_means(30.0, 1)
    assert not list(tmp_path.iterdir())


def test_short_run_fallback_row_keeps_sst_sic(tmp_path):
    """No diagnostic interval fired: the synthesised end-of-run row must carry
    the end-of-run SST/SIC means the loop passes in, not NaN."""
    drv = ModelDriver.__new__(ModelDriver)
    drv._output_dir = tmp_path
    drv.config = types.SimpleNamespace(
        days=1, distributed=False, radiation="rrtmg",
        grid=types.SimpleNamespace(grid_type="mpas", resolution=5, nlev=3),
        dycore=types.SimpleNamespace(dt=225.0))
    drv._save_lightweight_timeseries(
        {"days": [], "sst": [291.5], "sic": [0.25]}, "COMPLETED", 0.0)
    z = np.load(tmp_path / "timeseries.npz")
    assert z["sst"].tolist() == [291.5] and z["sic"].tolist() == [0.25]


def test_run_column_records_sst_and_writes_monthly_means():
    src = inspect.getsource(ModelDriver._run_column)
    assert '_ts["sst"].append' in src and '_ts["sic"].append' in src
    assert src.index('_ts["sst"], _ts["sic"] = ') < src.index(
        "self._save_lightweight_timeseries(_ts")
    assert src.count("self._write_mpas_monthly_means(") == 2
    # each write follows the checkpoint it belongs to (a failed diagnostic
    # write must never cost the restart file)
    periodic = src.index("_ckpt(start_step + step + 1, _ckpt_day)")
    assert src.index("self._write_mpas_monthly_means(_ckpt_day", periodic) > periodic
    final = src.index("_final_day)\n", src.index("or self.save_checkpoint)(start_step + n_steps_total"))
    assert src.index("self._write_mpas_monthly_means(\n", final) > final


def test_month_split_across_jobs_recombines_by_sample_counts(tmp_path):
    """#2900: a month split over two chain jobs (each with an empty
    accumulator) is two partial means; their saved per-field counts recombine
    them to the unbroken month's mean, also when state and flux fields are fed
    by separate calls (fluxes at their own day) and a profile is fed too."""
    lat = np.array([-60.0, -20.0, 20.0, 60.0])
    area = np.array([0.2, 0.7, 0.7, 0.2])  # fractional: integer counts lose it
    tos = {1.0: 280.0, 2.0: 290.0, 3.0: 330.0}
    hfls = {0.5: 10.0, 1.5: 30.0, 2.5: 80.0}

    def acc_for(state_days, flux_days, path):
        acc = MonthlyAccumulator(nlev=3, n_lat_bins=4)
        for doy in state_days:
            acc.add_2d(doy, 1, {"tos": np.full(4, tos[doy])}, lat, area=area)
            acc.add_3d(doy, 1, {"ta": np.full((4, 3), tos[doy])}, lat, area=area)
            acc.add_scalar(doy, 1, {"gm": tos[doy]})
        for doy in flux_days:
            acc.add_2d(doy, 1, {"hfls": np.full(4, hfls[doy])}, lat, area=area)
        acc.save(path)
        return np.load(path)

    full = acc_for((1.0, 2.0, 3.0), (0.5, 1.5, 2.5), tmp_path / "full.npz")
    a = acc_for((1.0, 2.0), (0.5,), tmp_path / "a.npz")
    b = acc_for((3.0,), (1.5, 2.5), tmp_path / "b.npz")
    for key in ("zonal_tos", "zonal_hfls", "profile_ta", "scalar_gm"):
        na, nb = a[f"count_{key}"], b[f"count_{key}"]
        if key.startswith("profile_"):
            na, nb = na[..., None], nb[..., None]
        comb = (na * a[key] + nb * b[key]) / (na + nb)
        np.testing.assert_allclose(comb, full[key], rtol=0, atol=1e-12, err_msg=key)
