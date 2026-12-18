"""Tests for scripts/run/calibrate_ec_site_canopy.py (per-site canopy calibration).

Synthetic 21-day DifferBESS-style driver (single-sourced from ``test_ec_site_run``)
with day-to-day varying observations and closure-corrected LE/H, so the daily NSE
loss is defined.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest
import xarray as xr

_REPO = pathlib.Path(__file__).resolve().parents[3]
_CAL_PY = _REPO / "scripts" / "run" / "calibrate_ec_site_canopy.py"
_DRIVER_TEST_PY = pathlib.Path(__file__).with_name("test_ec_site_run.py")
_N_DAYS = 21
_WINS = ("2015-06-02", "2015-06-12")                 # 2 x 10 scored days, 1-day spin-up
_W = ["--windows", ",".join(_WINS), "--ndays", "10", "--spinup-days", "1"]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_make_driver = _load("test_ec_site_run", _DRIVER_TEST_PY)._make_driver


@pytest.fixture(scope="module")
def cal():
    sys.argv = [sys.argv[0], "/dev/null", "/dev/null"]   # plotter reads argv at import
    mod = _load("calibrate_ec_site_canopy", _CAL_PY)
    mod.E._SOIL_SPINUP_DAYS = 2           # the synthetic driver is 21 days long
    return mod


@pytest.fixture(scope="module")
def driver_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("drv")
    p = str(d / "SYN-Test_driver_v2.nc")
    _make_driver(p, n=48 * _N_DAYS)
    with xr.open_dataset(p) as ds0:
        ds = ds0.load().copy(deep=True)
    k = np.arange(ds.sizes["time"]) // 48
    f = 1.0 + 0.3 * np.sin(k)                       # day-to-day variability
    for v in ("GPP_DT", "ET", "H"):
        ds[v] = ("time", ds[v].values * f)
    ds["ET_CORR"] = ("time", 1.1 * ds["ET"].values)
    ds["H_CORR"] = ("time", 1.1 * ds["H"].values)
    ds.to_netcdf(p)
    return str(d)


def _ctxs(cal, driver_dir, canopy="two_leaf"):
    return [cal.E.prepare_site("SYN-Test", driver_dir, canopy=canopy, start=w,
                               ndays=10, spinup_days=1) for w in _WINS]


def test_jnp_loss_equals_plotter_metric(cal, driver_dir):
    ctxs = _ctxs(cal, driver_dir)
    loss, fwd, p0, pl = cal.make_ad_loss(ctxs)
    m = {k: np.asarray(v) for k, v in fwd(p0).items()}
    assert len(m["LE"]) == 2 * 10 * 48 == len(pl["valid"])     # scored days only
    ref = cal.score_np(m, pl)
    assert np.isfinite(ref["loss"])
    assert float(loss(p0)) == pytest.approx(ref["loss"], rel=1e-10, abs=1e-12)
    # and the scored model equals the plain evaluation runs (same forward)
    le = np.concatenate([cal.E.simulate(c)[1].ravel()[c["score"]] for c in ctxs])
    np.testing.assert_allclose(m["LE"], le, rtol=1e-12, atol=1e-12)


def test_ad_gradient_matches_finite_difference(cal, driver_dir):
    import jax
    loss, _f, p0, _pl = cal.make_ad_loss(_ctxs(cal, driver_dir))
    g = jax.grad(loss)(p0)
    for k in ("vcmax", "slope"):
        h = 1e-3 * abs(float(p0[k]))
        fd = (float(loss({**p0, k: p0[k] + h})) - float(loss({**p0, k: p0[k] - h}))) / (2 * h)
        assert float(g[k]) != 0.0
        assert float(g[k]) == pytest.approx(fd, rel=2e-2)


def test_grid_records_and_resumes(cal, driver_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "GRID", (1.0, 1.5))
    out = str(tmp_path / "g")
    argv = ["--mode", "grid", "--site", "SYN-Test", "--driver-dir", driver_dir,
            "--out", out] + _W
    # one (point, window) filled alone, as a parallel worker would
    cal.main(argv + ["--only-point", "1.5,1.0", "--only-window", _WINS[1]])
    assert not pathlib.Path(out + ".json").exists()            # workers do not score
    assert len(list(pathlib.Path(out + ".cache").iterdir())) == 1
    cal.main(argv)
    recs = json.load(open(out + ".json"))
    assert len(recs) == 4
    assert len(list(pathlib.Path(out + ".cache").iterdir())) == 4 * 2
    assert {(r["vcmax_scale"], r["slope_scale"]) for r in recs} == {
        (a, b) for a in (1.0, 1.5) for b in (1.0, 1.5)}
    assert len({round(r["loss"], 12) for r in recs}) == 4        # every point differs
    mt = [p.stat().st_mtime for p in pathlib.Path(out + ".cache").iterdir()]
    cal.main(argv)                                             # resume: nothing re-run
    assert [p.stat().st_mtime for p in pathlib.Path(out + ".cache").iterdir()] == mt
    # pooled grid score == the AD loss at the same point (one metric, two paths)
    loss, _f, p0, _pl = cal.make_ad_loss(_ctxs(cal, driver_dir))
    r11 = [r for r in recs if (r["vcmax_scale"], r["slope_scale"]) == (1.0, 1.0)][0]
    assert r11["loss"] == pytest.approx(float(loss(p0)), rel=1e-10)


def test_adam_checkpoint_resume_and_best(cal, driver_dir, tmp_path):
    out = str(tmp_path / "a")
    base = ["--mode", "adam", "--site", "SYN-Test", "--driver-dir", driver_dir,
            "--out", out] + _W
    cal.main(base + ["--iters", "1"])
    cal.main(base + ["--iters", "3"])                           # resumes at it=1
    recs = json.load(open(out + ".json"))
    assert [r["it"] for r in recs] == [0, 1, 2]
    best = json.load(open(out + ".best.json"))
    assert best["loss"] == min(r["loss"] for r in recs)
    assert recs[0]["vcmax_scale"] == pytest.approx(1.0)
    assert recs[2]["vcmax_scale"] != pytest.approx(1.0)        # it moved


def test_adam_refuses_clmml(cal, driver_dir, tmp_path):
    with pytest.raises(ValueError, match="two-leaf only"):
        cal.make_ad_loss([{"is_clmml": True}])
    for mode in ("adam", "fdcheck"):
        with pytest.raises(SystemExit, match="two-leaf only"):
            cal.main(["--mode", mode, "--canopy", "clmml", "--site", "SYN-Test",
                      "--driver-dir", driver_dir, "--out", str(tmp_path / "x")] + _W)


def test_loss_follows_model_failures_like_the_plotter(cal, driver_dir):
    """Steps the model fails on (NaN) drop out of the loss exactly as they drop
    out of the reported metric -- the mask is recomputed per forward pass."""
    import jax.numpy as jnp
    ctxs = _ctxs(cal, driver_dir)
    pl = cal.pool(ctxs)
    parts = [cal._model_dict(cal.E.simulate(c), c["score"]) for c in ctxs]
    m = {k: np.concatenate([np.array(p[k], dtype=float) for p in parts]) for k in parts[0]}
    for k in m:
        m[k][100:130] = np.nan                        # a failed stretch
        m[k][500] = np.nan
    ref = cal.score_np(m, pl)["loss"]
    got = float(cal.loss_jnp({k: jnp.asarray(v) for k, v in m.items()}, pl))
    assert np.isfinite(ref)
    assert got == pytest.approx(ref, rel=1e-10, abs=1e-12)


def test_resume_refuses_another_experiment(cal, driver_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "GRID", (1.0,))
    out = str(tmp_path / "g")
    base = ["--mode", "grid", "--site", "SYN-Test", "--driver-dir", driver_dir,
            "--out", out, "--windows", ",".join(_WINS), "--ndays", "10"]
    cal.main(base + ["--spinup-days", "1"])
    with pytest.raises(SystemExit, match="another experiment"):
        cal.main(base + ["--spinup-days", "0"])


def test_clmml_slope_is_installed_per_run_and_restored(cal, tmp_path, monkeypatch):
    """The CLM-ML slope table is set for the run being simulated (not whichever
    context was prepared last) and restored afterwards."""
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import (
        MLLeafPhotosynthesisMod as photo)
    E = cal.E
    driver_dir = str(tmp_path)
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=48, canopy_height=5.0)
    seen = []
    real_step = E.step_multilayer_land_with_diagnostics

    def spy(*a, **kw):
        seen.append(float(np.asarray(photo.MLpftcon.g1_BB)[ctx_a["clmml_pft"]]))
        return real_step(*a, **kw)
    ctx_a = E.prepare_site("SYN-Test", driver_dir, canopy="clmml", slope_scale=2.0)
    ctx_b = E.prepare_site("SYN-Test", driver_dir, canopy="clmml", slope_scale=0.5)
    base = float(np.asarray(photo.MLpftcon.g1_BB)[ctx_a["clmml_pft"]])
    n = 3
    ctx_a["n"] = n
    monkeypatch.setattr(E, "step_multilayer_land_with_diagnostics", spy)
    E.simulate(ctx_a)
    assert seen == [pytest.approx(2.0 * base)] * n
    assert float(np.asarray(photo.MLpftcon.g1_BB)[ctx_a["clmml_pft"]]) == base
    del ctx_b


def test_clmml_site_tables_change_the_run_and_do_not_leak(cal, tmp_path):
    """The big-leaf clumping / leaf optics given to CLM-ML change its fluxes, and
    a run with other tables afterwards does not inherit them (the jitted
    nitrogen-profile kernel is re-traced): on, off, on gives on == on != off."""
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    E = cal.E
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=48, canopy_height=5.0)

    def run(tables):
        ctx = E.prepare_site("SYN-Test", str(tmp_path), canopy="clmml",
                             site_tables=tables)
        ctx["n"] = 30                                  # through late morning
        return np.asarray(E.simulate(ctx)[1]).ravel()  # latent heat
    on1, off, on2 = run(True), run(False), run(True)
    np.testing.assert_array_equal(on1, on2)
    assert np.nanmax(np.abs(on1 - off)) > 1e-3


def test_best_skips_failed_and_unrequested_points(cal):
    r = lambda vs, ss, loss, nf=0: dict(vcmax_scale=vs, slope_scale=ss, loss=loss,
                                        n_reverted=nf)
    recs = [r(1.0, 1.0, 0.9), r(2.0, 1.0, 0.1, nf=1), r(0.5, 1.0, 0.05),
            r(1.0, 2.0, 0.5), r(1.0, 0.5, float("nan"))]
    pts = [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0), (1.0, 0.5)]   # 0.5,1 not requested now
    assert cal._best(recs, pts) == recs[3]
    assert cal._best(recs[1:2], pts) is None


def test_clmml_cache_clearing_does_not_change_the_run(cal, tmp_path, monkeypatch):
    """Dropping the compilation caches mid-run (map-limit guard) is invisible in
    the output: bit-identical to a run that never clears."""
    pytest.importorskip("legoesm.land.canopy.clm_ml_backend.multilayer_canopy")
    E = cal.E
    _make_driver(str(tmp_path / "SYN-Test_driver_v2.nc"), n=48, canopy_height=5.0)

    def run():
        ctx = E.prepare_site("SYN-Test", str(tmp_path), canopy="clmml")
        ctx["n"] = 8
        return E.simulate(ctx)
    ref = run()
    monkeypatch.setattr(E, "_CLMML_CLEAR_EVERY", 3)
    monkeypatch.setattr(E, "_CLMML_STEPS", [0])
    cleared = []
    real = E.jax.clear_caches
    monkeypatch.setattr(E.jax, "clear_caches", lambda: (cleared.append(1), real()))
    got = run()
    assert len(cleared) == 2                           # steps 3 and 6 of 8
    for a, b in zip(ref, got):
        np.testing.assert_array_equal(a, b)
    run()                                              # the count carries across runs
    assert len(cleared) == 5                           # steps 9, 12, 15 of 16
