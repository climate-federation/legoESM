"""Smoke test for the committed EC-site evaluation runner
(scripts/run/run_ec_site_evaluation.py).

Reuses the synthetic DifferBESS-style v2 driver from ``test_ec_site_run`` (so the
forcing construction is single-sourced), runs ``run_evaluation`` end to end
(read -> lax.scan multilayer land -> obs comparison -> NetCDF), and asserts the
runner writes exactly the variables the publication plotter reads, with finite,
physical fluxes on the valid steps.

The site "SYN-Test" is not in ``EC_SITE_PHYSICS``; ``ec_site_physics`` falls back
to its defaults, which is the path we assert here (no real-site coupling).
"""
from __future__ import annotations

import importlib.util
import pathlib

import jax.numpy as jnp
import numpy as np
import xarray as xr
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[3]
_RUNNER_PY = _REPO / "scripts" / "run" / "run_ec_site_evaluation.py"
_DRIVER_TEST_PY = pathlib.Path(__file__).with_name("test_ec_site_run.py")


def _load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Single-source the synthetic driver: reuse the sibling integration test's builder
# rather than re-deriving the forcing (CLAUDE.md: no duplicate numerics in tests).
_make_driver = _load("test_ec_site_run", _DRIVER_TEST_PY)._make_driver

# Every variable the publication plotter (plot_ec_site_combined.py) reads.
_PLOTTER_VARS = {
    "gpp_mod", "le_mod", "le_canopy", "le_soil", "h_mod", "theta_prof",
    "gpp_obs", "le_obs", "le_obs_corr", "h_obs", "h_obs_corr", "swc_obs",
    "lai", "valid",
}


def test_run_ec_site_evaluation_smoke(tmp_path):
    driver_dir = tmp_path
    _make_driver(str(driver_dir / "SYN-Test_driver_v2.nc"))
    run = _load("run_ec_site_evaluation", _RUNNER_PY)

    out_nc = str(tmp_path / "SYN-Test.nc")
    p = run.run_evaluation("SYN-Test", out_nc, str(driver_dir))
    assert pathlib.Path(p).exists()

    ds = xr.open_dataset(p)
    # the runner writes exactly what the plotter needs, plus site attrs
    assert _PLOTTER_VARS <= set(ds.data_vars)
    assert ds.attrs["site"] == "SYN-Test"
    for key in ("dt_s", "theta_sat", "theta_r", "theta_fc", "theta_wp"):
        assert np.isfinite(ds.attrs[key])

    v = ds.valid.values.astype(bool)
    assert v.any()
    gpp, le, h = ds.gpp_mod.values, ds.le_mod.values, ds.h_mod.values
    # modelled fluxes finite + physical on the valid steps
    for a in (gpp, le, h):
        assert np.all(np.isfinite(a[v]))

    # the NaN guard records reverted steps; clean synthetic forcing reverts none,
    # so the soil profile is fully finite (a reverted step masks its profile).
    assert "reverted" in ds.data_vars
    reverted = ds.reverted.values.astype(bool)
    assert not reverted.any()
    assert np.all(np.isfinite(ds.theta_prof.values))
    assert np.nanmax(gpp[v]) > 0.0                 # daytime photosynthesis > 0
    assert np.nanmax(le[v]) < 1000.0               # no latent-heat runaway
    # the canopy/soil latent-heat partition sums to the total (both finite)
    assert np.all(np.isfinite(ds.le_canopy.values[v]))
    assert np.all(np.isfinite(ds.le_soil.values[v]))
    part = ds.le_canopy.values[v] + ds.le_soil.values[v]
    assert np.nanmax(np.abs(part - le[v])) < 1.0   # W/m2 rounding slack


def test_run_ec_site_evaluation_two_stream(tmp_path):
    """--canopy-sw-scheme two_stream runs end to end, is recorded, and changes the fluxes."""
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"))
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    a = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "r.nc"), str(tmp_path)))
    b = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "t.nc"), str(tmp_path),
                                           sw_scheme="two_stream"))
    assert a.attrs["canopy_sw_scheme"] == "ryu" and b.attrs["canopy_sw_scheme"] == "two_stream"
    v = b.valid.values.astype(bool)
    for k in ("gpp_mod", "le_mod", "h_mod"):
        assert np.all(np.isfinite(b[k].values[v]))
    assert not b.reverted.values.astype(bool).any()
    assert np.nanmax(np.abs(a.h_mod.values[v] - b.h_mod.values[v])) > 0.1


def test_held_step_is_emitted_as_reverted(tmp_path, monkeypatch):
    """A step the land model HOLDS (unsolved canopy, fallback rejected) carries its
    rejected fluxes in the diagnostics; the runner must emit it as reverted, never
    as model output (US-Ton 2017-02-11 07:15 under two_stream: -2486 / +2558 W m-2)."""
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"))
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    real = run.step_multilayer_land_with_diagnostics
    sw = xr.open_dataset(tmp_path / "SYN-Test_driver_v2.nc")["SW_IN"].values.ravel()
    sw_peak = float(np.nanmax(sw))
    want = np.isclose(sw, sw_peak, rtol=0.0, atol=1e-6)

    def fake(state, f, *a, **kw):
        ns, r, c, out = real(state, f, *a, **kw)
        held = jnp.abs(jnp.asarray(f.sw_down).reshape(-1) - sw_peak) <= 1e-6
        return ns, r, c, out._replace(
            held=held, lhflx=jnp.where(held, -2486.0, out.lhflx),
            shflx=jnp.where(held, 2558.0, out.shflx))

    ds0 = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "a.nc"), str(tmp_path)))
    monkeypatch.setattr(run, "step_multilayer_land_with_diagnostics", fake)
    ds = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "b.nc"), str(tmp_path)))
    rev = ds.reverted.values.astype(bool)
    assert want.any() and not ds0.reverted.values.astype(bool).any()
    np.testing.assert_array_equal(rev, want)
    assert np.all(np.isnan(ds.le_mod.values[want])) and np.all(np.isnan(ds.h_mod.values[want]))
    assert np.nanmax(np.abs(ds.le_mod.values)) < 1000.0
    assert np.nanmax(np.abs(ds.h_mod.values)) < 1000.0


def test_run_ec_site_evaluation_rejects_empty_window(tmp_path):
    """A year window matching no step is a hard error, never a silent empty run."""
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"))
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    with pytest.raises(ValueError, match="no steps"):
        run.run_evaluation("SYN-Test", str(tmp_path / "o.nc"), str(tmp_path),
                           year_lo=1990, year_hi=1991)


def test_find_driver_missing_is_error(tmp_path):
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    with pytest.raises(FileNotFoundError, match="driver_v2"):
        run._find_driver(str(tmp_path), "ZZ-Nowhere")


def test_corrected_flux_range_mask_rejects_sentinels(tmp_path):
    """Fill sentinels / out-of-range values in the FLUXNET closure-corrected
    fields must never leak into the le_obs_corr / h_obs_corr band -- they are
    masked to NaN before the ratio gate (locks the range-mask fix, non-vacuous)."""
    p = str(tmp_path / "SYN-Test_driver_v2.nc")
    _make_driver(p, n=96)
    with xr.open_dataset(p) as _d:            # detach so we can rewrite the path
        ds = _d.load().copy(deep=True)
    n = ds.sizes["time"]
    et = np.full(n, 2.0)                       # finite ET so the ratio gate is clean
    etc = np.full(n, 2.2)
    hc = np.full(n, 50.0)
    etc[10] = -9999.0                          # fill sentinel  -> must mask
    etc[20] = 500.0                            # 500 mm/day > 100 -> must mask
    hc[10] = -9999.0                           # sentinel -> must mask
    ds["ET"] = ("time", et); ds["ET_CORR"] = ("time", etc); ds["H_CORR"] = ("time", hc)
    ds.to_netcdf(p)

    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    out = run.run_evaluation("SYN-Test", str(tmp_path / "o.nc"), str(tmp_path))
    r = xr.open_dataset(out)
    lec, hcorr = r.le_obs_corr.values, r.h_obs_corr.values
    assert np.isnan(lec[10]) and np.isnan(lec[20]) and np.isnan(hcorr[10])
    # no sentinel leaked: a -9999 mm/day would be ~ -2.9e8 W/m2; bands stay physical
    assert np.nanmax(np.abs(lec)) < 2000.0
    assert np.nanmax(np.abs(hcorr)) < 2000.0


def test_non_monotonic_time_axis_raises(tmp_path):
    """A non-strictly-increasing driver time axis is a hard error, not a silent
    slice across a jump (the prognostic scan needs a monotonic axis)."""
    p = str(tmp_path / "SYN-Test_driver_v2.nc")
    _make_driver(p, n=48)
    with xr.open_dataset(p) as _d:            # detach so we can rewrite the path
        ds = _d.load().copy(deep=True)
    tt = ds.time.values.copy()
    tt[10], tt[11] = tt[11], tt[10]            # swap two stamps -> non-monotonic
    ds = ds.assign_coords(time=tt)
    ds.to_netcdf(p)

    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    with pytest.raises(ValueError, match="strictly increasing"):
        run.run_evaluation("SYN-Test", str(tmp_path / "o.nc"), str(tmp_path))


def test_unknown_canopy_is_error(tmp_path):
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=48)
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    with pytest.raises(ValueError, match="not supported"):
        run.run_evaluation("SYN-Test", str(tmp_path / "o.nc"), str(tmp_path),
                           canopy="big_leaf")


def test_two_leaf_scales_are_noop_at_one_and_act_otherwise(tmp_path):
    """vcmax/slope scales of 1.0 reproduce the default run exactly; other values
    change GPP/LE and are recorded in the output attrs."""
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=96)
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    a = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "a.nc"), str(tmp_path)))
    b = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "b.nc"), str(tmp_path),
                                           vcmax_scale=1.0, slope_scale=1.0))
    c = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "c.nc"), str(tmp_path),
                                           vcmax_scale=1.5, slope_scale=0.6))
    for k in ("gpp_mod", "le_mod", "h_mod"):
        np.testing.assert_array_equal(a[k].values, b[k].values)
    v = a.valid.values.astype(bool)
    assert np.nanmax(np.abs(a.gpp_mod.values[v] - c.gpp_mod.values[v])) > 1e-3
    assert np.nanmax(np.abs(a.le_mod.values[v] - c.le_mod.values[v])) > 1e-3
    assert c.attrs["vcmax_scale"] == 1.5 and c.attrs["slope_scale"] == 0.6
    assert a.attrs["canopy"] == "two_leaf"


def test_clmml_site_tables_set_only_site_pft_and_never_compound():
    """Slope x scale and the site clumping/optics reach every by-value consumer
    of the CLM-ML tables, only for the site PFT, and the stock tables return."""
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import (
        MLLeafPhotosynthesisMod as photo, MLSolarRadiationMod as rad,
        MLCanopyNitrogenProfileMod as nit, MLpftconMod as pftmod)
    from legoesm.land.canopy.clm_ml_backend.clm_src_main import pftconMod as pcmod
    base, pc0 = pftmod.Init(), pcmod.Init()
    tab = dict(CI=0.55, leaf_rho_vis=0.11, leaf_tau_vis=0.06, leaf_rho_nir=0.41,
               leaf_tau_nir=0.21)
    try:
        run._install_clmml_site_tables(7, 2.0, tab)
        run._install_clmml_site_tables(7, 2.0, tab)       # must not compound to 4x
        for mod in (photo, rad, nit):
            got = mod.MLpftcon
            assert float(got.g1_BB[7]) == pytest.approx(2.0 * float(base.g1_BB[7]))
            assert float(got.clump_fac[7]) == 0.55
            np.testing.assert_array_equal(np.delete(np.asarray(got.g1_BB), 7),
                                          np.delete(np.asarray(base.g1_BB), 7))
            np.testing.assert_array_equal(np.delete(np.asarray(got.clump_fac), 7),
                                          np.delete(np.asarray(base.clump_fac), 7))
        assert [float(rad.pftcon.rhol[7, j]) for j in (1, 2)] == [0.11, 0.41]
        assert [float(rad.pftcon.taul[7, j]) for j in (1, 2)] == [0.06, 0.21]
        np.testing.assert_array_equal(np.delete(np.asarray(rad.pftcon.rhol), 7, axis=0),
                                      np.delete(np.asarray(pc0.rhol), 7, axis=0))
    finally:
        run._install_clmml_site_tables(7, 1.0, None)
    for mod in (photo, rad, nit):
        np.testing.assert_array_equal(np.asarray(mod.MLpftcon.g1_BB), np.asarray(base.g1_BB))
        np.testing.assert_array_equal(np.asarray(mod.MLpftcon.clump_fac),
                                      np.asarray(base.clump_fac))
    np.testing.assert_array_equal(np.asarray(rad.pftcon.rhol), np.asarray(pc0.rhol))


def test_window_selects_spinup_plus_scored_days(tmp_path):
    """``start``/``ndays``/``spinup_days`` slice spin-up + scored days and only the
    scored days are marked valid in the output."""
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=48 * 5)
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    ctx = run.prepare_site("SYN-Test", str(tmp_path), start="2015-06-03",
                           ndays=2, spinup_days=1, soil_spinup_days=1)
    assert ctx["n"] == 48 * 3 and ctx["score"].sum() == 48 * 2
    assert not ctx["score"][:48].any() and str(ctx["t"][48])[:10] == "2015-06-03"
    ds = xr.open_dataset(run.write_output(ctx, run.simulate(ctx), str(tmp_path / "w.nc")))
    assert not ds.valid.values[:48].any()
    with pytest.raises(ValueError, match="not inside the driver"):
        run.prepare_site("SYN-Test", str(tmp_path), start="2015-06-01", ndays=2,
                         spinup_days=1)


def test_window_soil_is_spun_up_and_the_same_for_both_schemes(tmp_path):
    """A window starts from the soil the default big-leaf lane reaches over the
    ``soil_spinup_days`` before it (forcing cycled forward when the driver does
    not reach back), identical for both schemes; 0 = sensor-uniform cold start."""
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=48 * 5, canopy_height=5.0)
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    kw = dict(start="2015-06-03", ndays=1, spinup_days=1, soil_spinup_days=1)
    tl = run.prepare_site("SYN-Test", str(tmp_path), **kw)["state0"]
    ml = run.prepare_site("SYN-Test", str(tmp_path), canopy="clmml", **kw)["state0"]
    for f in ("T_soil", "psi_soil", "theta_soil"):
        np.testing.assert_array_equal(np.asarray(getattr(tl, f)), np.asarray(getattr(ml, f)))
    # the spun-up soil is the state a plain 1-day big-leaf run of 2015-06-01 ends in
    day1 = run.prepare_site("SYN-Test", str(tmp_path), start="2015-06-01", ndays=1,
                            soil_spinup_days=0)
    np.testing.assert_allclose(run.simulate(day1)[6][-1], np.asarray(tl.theta_soil)[0],
                               rtol=0, atol=1e-14)
    # cycled: a window at the driver start takes the day after it, the same day here
    cyc = run.prepare_site("SYN-Test", str(tmp_path), start="2015-06-01", ndays=1,
                           soil_spinup_days=1)["state0"]
    np.testing.assert_array_equal(np.asarray(cyc.theta_soil), np.asarray(tl.theta_soil))
    cold = run.prepare_site("SYN-Test", str(tmp_path), soil_spinup_days=0,
                            **{k: v for k, v in kw.items() if k != "soil_spinup_days"})
    assert np.ptp(np.asarray(cold["state0"].theta_soil)) == 0.0
    assert np.ptp(np.asarray(tl.theta_soil)) > 0.0
    with pytest.raises(ValueError, match="do not fit"):
        run.prepare_site("SYN-Test", str(tmp_path), soil_spinup_days=10,
                         **{k: v for k, v in kw.items() if k != "soil_spinup_days"})


def test_soil_spinup_refuses_failed_or_ragged_steps_and_stale_cache(tmp_path, monkeypatch):
    """The spun-up soil starts both schemes, so it is never built from reverted or
    held steps (V32) or a non-uniform cadence (V33), and a replaced driver file is
    never answered from the cache (V34)."""
    nc = str(tmp_path / "SYN-Test_driver_v2.nc")
    _make_driver(nc, n=48 * 5)
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    kw = dict(start="2015-06-03", ndays=1, spinup_days=1, soil_spinup_days=1)
    run._spun_up_soil.cache_clear()
    run.prepare_site("SYN-Test", str(tmp_path), **kw)
    hits = run._spun_up_soil.cache_info()
    run.prepare_site("SYN-Test", str(tmp_path), **kw)
    assert run._spun_up_soil.cache_info().hits == hits.hits + 1
    st = __import__("os").stat(nc)
    __import__("os").utime(nc, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    run.prepare_site("SYN-Test", str(tmp_path), **kw)
    assert run._spun_up_soil.cache_info().misses == hits.misses + 1

    real = run.step_multilayer_land_with_diagnostics

    def fake(state, f, *a, **k):
        ns, r, c, out = real(state, f, *a, **k)
        return ns, r, c, out._replace(held=jnp.ones_like(jnp.asarray(out.lhflx), bool))
    monkeypatch.setattr(run, "step_multilayer_land_with_diagnostics", fake)
    run._spun_up_soil.cache_clear()
    with pytest.raises(FloatingPointError, match="reverted or held"):
        run.prepare_site("SYN-Test", str(tmp_path), **kw)
    monkeypatch.undo()

    ds = xr.open_dataset(nc).load()
    t = ds["time"].values.copy()
    with pytest.raises(ValueError, match="soil_spinup_days must be >= 0"):
        run.prepare_site("SYN-Test", str(tmp_path), **{**kw, "soil_spinup_days": -1})

    def ragged(i):
        """Shift steps ``i`` by 10 min (window = steps 48..143, spin-up = 0..47)."""
        ds = xr.open_dataset(nc).load()
        t = ds["time"].values.copy()
        t[i] = t[i] - np.timedelta64(10, "m")
        ds.close()
        ds.assign_coords(time=t).to_netcdf(nc + ".tmp")
        __import__("os").replace(nc + ".tmp", nc)  # the runner may still hold nc open
        run._spun_up_soil.cache_clear()
    _make_driver(nc + ".orig", n=48 * 5)
    # one step inside the spin-up; the whole spin-up earlier (only its gap to the
    # window start is off-cadence)
    for i in (slice(10, 11), slice(0, 48)):
        __import__("shutil").copyfile(nc + ".orig", nc)
        ragged(i)
        with pytest.raises(ValueError, match="spin-up steps .* uniform"):
            run.prepare_site("SYN-Test", str(tmp_path), **kw)


def test_run_ec_site_evaluation_clmml_smoke(tmp_path):
    """The CLM-ML lane runs through the same harness and writes the plotter schema
    with finite fluxes; its LE partition sums to the total."""
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=48, canopy_height=5.0)
    run = _load("run_ec_site_evaluation", _RUNNER_PY)
    ds = xr.open_dataset(run.run_evaluation("SYN-Test", str(tmp_path / "m.nc"),
                                            str(tmp_path), canopy="clmml"))
    assert _PLOTTER_VARS <= set(ds.data_vars)
    assert ds.attrs["canopy"] == "clmml"
    v = ds.valid.values.astype(bool) & ~ds.reverted.values.astype(bool)
    assert v.any()
    for k in ("gpp_mod", "le_mod", "h_mod", "le_canopy", "le_soil"):
        assert np.all(np.isfinite(ds[k].values[v])), k
    part = ds.le_canopy.values[v] + ds.le_soil.values[v]
    assert np.nanmax(np.abs(part - ds.le_mod.values[v])) < 1.0
