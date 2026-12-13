"""Smoke tests for the big-leaf vs multi-layer canopy comparison plotters.

``scripts/plot/plot_ec_site_canopy_comparison.py`` (per-site) and
``..._summary.py`` (pooled) read two ``run_ec_site.py`` outputs for one site/
window plus the driver (for closure-corrected ET_CORR/H_CORR) and render a PNG.
These build tiny synthetic datasets — no model run — and assert a non-empty PNG
is produced, so a refactor that breaks the plotting contract fails fast.
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import xarray as xr
import pytest

matplotlib = pytest.importorskip("matplotlib")

_REPO = pathlib.Path(__file__).resolve().parents[3]
_PLOT = _REPO / "scripts" / "plot"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PLOT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_model_nc(path, n, seed):
    """Minimal run_ec_site-style output: mod/obs fluxes + score_valid."""
    rng = np.random.default_rng(seed)
    hour = (np.arange(n) * 0.5) % 24.0
    day = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)
    def series(scale):
        return ("time", scale * day + rng.normal(0, 0.05 * scale + 1e-3, n))
    ds = xr.Dataset(
        {
            "le_mod": series(200.0), "le_obs": series(180.0),
            "h_mod": series(120.0), "h_obs": series(100.0),
            "gpp_mod": series(15.0), "gpp_obs": series(14.0),
            "score_valid": ("time", np.ones(n, dtype="i1")),
        },
        coords={"time": np.arange(n)},
    )
    ds.to_netcdf(path)


def _make_driver_nc(path, n, with_corr=True):
    hour = (np.arange(n) * 0.5) % 24.0
    day = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)
    data = {"ET_CORR": ("time", (6.0 * day if with_corr else np.full(n, np.nan))),
            "H_CORR": ("time", (110.0 * day if with_corr else np.full(n, np.nan)))}
    ds = xr.Dataset(data, coords={"time": (np.datetime64("2015-07-01T00:00")
                                           + np.arange(n) * np.timedelta64(30, "m"))})
    ds.to_netcdf(path)


@pytest.mark.parametrize("with_corr", [True, False])
def test_per_site_comparison_writes_png(tmp_path, with_corr):
    n = 96
    big = str(tmp_path / "big.nc"); ml = str(tmp_path / "ml.nc")
    drv = str(tmp_path / "drv.nc"); out = str(tmp_path / "cmp.png")
    _make_model_nc(big, n, 1); _make_model_nc(ml, n, 2)
    _make_driver_nc(drv, n, with_corr)
    mod = _load("plot_ec_site_canopy_comparison")
    mod.main(big, ml, drv, 0, n, out, "SYN")
    assert pathlib.Path(out).stat().st_size > 0


def test_pooled_summary_writes_png(tmp_path):
    n = 96
    runs = []
    for i, site in enumerate(("A", "B")):
        big = str(tmp_path / f"{site}_big.nc"); ml = str(tmp_path / f"{site}_ml.nc")
        drv = str(tmp_path / f"{site}_drv.nc")
        _make_model_nc(big, n, i); _make_model_nc(ml, n, i + 10)
        _make_driver_nc(drv, n, True)
        runs.append([site, big, ml, drv, 0, n])
    out = str(tmp_path / "summary.png")
    mod = _load("plot_ec_site_canopy_summary")
    mod.main(runs, out)
    assert pathlib.Path(out).stat().st_size > 0


def test_comparison_rejects_mismatched_masks(tmp_path):
    """A controlled comparison requires identical scoring masks on both arms."""
    n = 48
    big = str(tmp_path / "big.nc"); ml = str(tmp_path / "ml.nc")
    drv = str(tmp_path / "drv.nc")
    _make_model_nc(big, n, 1); _make_model_nc(ml, n, 2)
    # corrupt the multi-layer arm's mask so it differs from big-leaf
    d = xr.open_dataset(ml); v = d["score_valid"].values.copy(); v[0] = 0
    d["score_valid"] = ("time", v); d.to_netcdf(ml + ".tmp")
    import os; os.replace(ml + ".tmp", ml)
    _make_driver_nc(drv, n, True)
    mod = _load("plot_ec_site_canopy_comparison")
    with pytest.raises(SystemExit, match="controlled"):
        mod.main(big, ml, drv, 0, n, str(tmp_path / "x.png"), "SYN")


def _cal_window_nc(path, start, seed, spinup=48, ndays=3):
    """One cached calibration-window run (run_ec_site_evaluation schema)."""
    rng = np.random.default_rng(seed)
    n = spinup + 48 * ndays
    t = np.datetime64(start) - np.timedelta64(30 * spinup, "m") \
        + np.arange(n) * np.timedelta64(30, "m")
    hour = (np.arange(n) * 0.5) % 24.0
    day = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)
    s = lambda sc: ("time", sc * day + rng.normal(0, 0.1 * sc + 1e-3, n))
    score = (np.arange(n) >= spinup).astype(float)
    xr.Dataset({"le_mod": s(200.0), "le_obs_corr": s(180.0), "h_mod": s(120.0),
                "h_obs_corr": s(90.0), "gpp_mod": s(20.0), "gpp_obs": s(18.0),
                "le_canopy": s(150.0), "le_soil": s(30.0),
                "theta_prof": (("time", "z"), np.full((n, 3), 0.3)),
                "swc_obs": ("time", np.full(n, 0.28)),
                # gap-filled drivers on every other step: scoring ignores the flag
                "valid": ("time", score * (np.arange(n) % 2)),
                "score": ("time", score)},
               coords={"time": t, "z": [0.05, 0.15, 0.5]},
               attrs={"dt_s": 1800.0}).to_netcdf(path)


def _daily_rmse(files, mv, ov):
    d = []
    for f in files:
        ds = xr.open_dataset(f).isel(time=slice(48, None))
        d.append(ds[mv].values.reshape(-1, 48).mean(1) - ds[ov].values.reshape(-1, 48).mean(1))
    return float(np.sqrt(np.mean(np.concatenate(d) ** 2)))


def test_calibration_figure_checks_its_rmse_against_the_scored_json(tmp_path):
    import json
    mod = _load("plot_ec_canopy_calibration")
    site = tmp_path / "US-MMS"
    site.mkdir()
    wins = ("2017-01-15", "2017-07-15")
    for s, (_c, held, best) in mod.RUNS.items():
        pt = (0.731234, 1.5) if s == "big" else (2.0, 0.5)
        json.dump({"vcmax_scale": pt[0] + 1e-9, "slope_scale": pt[1]},
                  open(site / best, "w"))
        recs = []
        for p in ((1.0, 1.0), pt):
            (site / f"{held}.cache").mkdir(exist_ok=True)
            fs = [site / f"{held}.cache" / f"vc{p[0]!r}_m{p[1]!r}_{w}.nc" for w in wins]
            for i, f in enumerate(fs):
                _cal_window_nc(f, wins[i], seed=hash((s, p, i)) % 1000)
            recs.append({"vcmax_scale": p[0], "slope_scale": p[1], **{
                k: {"rmse": _daily_rmse(fs, *mod.FLUX[k]), "nse": 0.5} for k in mod.FLUX}})
        json.dump(recs, open(site / f"{held}.json", "w"))
    out = tmp_path / "fig.png"
    assert mod.main(str(tmp_path), str(out)) == 0
    assert out.stat().st_size > 10_000
    recs[1]["LE"]["rmse"] *= 1.01                      # scored != plotted -> refuse
    json.dump(recs, open(site / f"{mod.RUNS['ml'][1]}.json", "w"))
    with pytest.raises(AssertionError, match="figure RMSE"):
        mod.main(str(tmp_path), str(out))
