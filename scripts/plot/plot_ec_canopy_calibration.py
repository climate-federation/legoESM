"""Big-leaf vs multilayer canopy, baseline and calibrated, on the short windows.

Reads the per-window evaluation NetCDFs that ``calibrate_ec_site_canopy.py
--mode grid`` caches (``<root>/<SITE>/<prefix>.cache/vc<a>_m<b>_<date>.nc``) and
draws one figure on the HELD-OUT windows:

  top row     pooled daily LE / H / GPP scatter (calibrated runs; titles give the
              daily RMSE big/ml, baseline -> calibrated) and midday Bowen ratio.
  site rows   diurnal LE and H, per-window (seasonal) LE / H, GPP per window,
              transpiration vs soil evaporation per window, soil moisture.

Calibrated = solid, baseline (scales 1, 1) = dashed.  Obs = closure-corrected
LE / H, raw GPP.  It also prints the baseline / calibrated RMSE and NSE table
(calibration and held-out windows) from the grid JSON records.

Usage:
    python scripts/plot/plot_ec_canopy_calibration.py <root> <out.png>
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_OBS, C_BIG, C_ML = "0.45", "#E69F00", "#0072B2"
SITES = ("US-MMS", "DE-Hai", "DE-Obe", "US-Ton")
SWC_SENSOR_CM = {"US-MMS": 15.0, "DE-Obe": 10.0, "US-Ton": 2.0, "DE-Hai": 8.0}
_MIDDAY = (10, 15)
_MF = 0.3                     # = plot_ec_site_combined._daily day-coverage floor
FLUX = {"LE": ("le_mod", "le_obs_corr"), "H": ("h_mod", "h_obs_corr"),
        "GPP": ("gpp_mod", "gpp_obs")}
# scheme -> (calibration prefix, held-out prefix, best-point json)
RUNS = {"big": ("tl_calbest", "tl_held", "tl_adam.best.json"),
        "ml": ("clmml_cal", "clmml_held", "clmml_cal.best.json")}


def best_point(root, site, scheme):
    """Calibrated point, as the campaign passed it to --points (6 significant
    digits; the Adam optimum is continuous)."""
    b = json.load(open(os.path.join(root, site, RUNS[scheme][2])))
    return tuple(float(f"{b[k]:.6g}") for k in ("vcmax_scale", "slope_scale"))


def _point_of(rec):
    return float(rec["vcmax_scale"]), float(rec["slope_scale"])


def window_runs(root, site, prefix, point):
    """Scored part of each cached window run at ``point``, in date order."""
    vs, ss = point
    fs = sorted(glob.glob(os.path.join(root, site, f"{prefix}.cache",
                                       f"vc{vs!r}_m{ss!r}_*.nc")))
    if not fs:
        raise FileNotFoundError(f"{site} {prefix}: no runs at {point}")
    out = []
    for f in fs:
        with xr.open_dataset(f) as ds:
            ds = ds.isel(time=ds.score.values > 0).load()
        out.append(ds)
    return out


def daily(ds, k, ok=None):
    """Co-sampled daily means (model, obs) of flux ``k`` (plotter convention);
    ``ok`` overrides the per-run pairing mask (shared mask across arms)."""
    m, o = (np.asarray(ds[v].values, float) for v in FLUX[k])
    if ok is None:
        ok = np.isfinite(m) & np.isfinite(o)    # option 2: no driver-validity mask
    spd = int(round(86400.0 / ds.attrs["dt_s"]))
    n = len(m) // spd * spd

    def d(a):
        a = np.where(ok, a, np.nan)[:n].reshape(-1, spd)
        return np.where(np.isfinite(a).mean(1) >= _MF, np.nanmean(a, 1), np.nan)
    return d(m), d(o)


def shared(arms, k):
    """Per-window mask shared by every displayed arm: obs and EVERY arm's model
    finite, so all curves / pooled numbers of one panel use the same samples."""
    out = []
    for w in zip(*arms):
        ok = np.isfinite(np.asarray(w[0][FLUX[k][1]].values, float))
        for r in w:
            ok &= np.isfinite(np.asarray(r[FLUX[k][0]].values, float))
        out.append(ok)
    return out


def rmse(runs, k):
    if not runs:
        return np.nan
    md, od = (np.concatenate(x) for x in zip(*[daily(r, k) for r in runs]))
    g = np.isfinite(md) & np.isfinite(od)
    return float(np.sqrt(np.mean((md[g] - od[g]) ** 2)))


def table(root):
    """Rows (site, scheme, windows, point label, flux, rmse, nse) from grid JSON."""
    rows = []
    for site in SITES:
        for sch, (pc, ph, _b) in RUNS.items():
            try:
                bp = best_point(root, site, sch)
            except FileNotFoundError:
                continue
            for win, pre in (("cal", pc), ("held", ph)):
                p = os.path.join(root, site, pre + ".json")
                if not os.path.exists(p):
                    continue
                recs = {_point_of(r): r for r in json.load(open(p))}
                for lab, pt in (("base", (1.0, 1.0)), ("calib", bp)):
                    r = recs.get(pt)
                    for k in FLUX:
                        rows.append((site, sch, win, lab, k,
                                     r[k]["rmse"] if r else np.nan,
                                     r[k]["nse"] if r else np.nan))
    return rows


def check(root, data):
    """Instrument check: the daily RMSE recomputed here from the cached runs must
    equal the one the calibration scored (grid JSON) for every plotted run."""
    for site, D in data.items():
        for (s, lab), runs in D.items():
            pt = (1.0, 1.0) if lab == "base" else best_point(root, site, s)
            recs = {_point_of(r): r for r in
                    json.load(open(os.path.join(root, site, RUNS[s][1] + ".json")))}
            for k in FLUX:
                want, got = recs[pt][k]["rmse"], rmse(runs, k)
                if not np.isclose(got, want, rtol=1e-9, atol=1e-12):
                    raise AssertionError(f"{site} {s} {lab} {k}: figure RMSE {got} "
                                         f"!= scored {want}")


def paired(ds, *vs):
    """Scored steps where every named variable is finite (one shared mask)."""
    ok = np.ones(ds.sizes["time"], dtype=bool)  # option 2: no driver-validity mask
    for v in vs:
        ok &= np.isfinite(np.asarray(ds[v].values, float))
    return ok


_BOWEN_VARS = ("h_mod", "le_mod", "h_obs_corr", "le_obs_corr")


def _mid(ds, var):
    """Midday mean of ``var`` on the steps where model AND obs H and LE all exist."""
    h = ds.time.dt.hour.values
    m = (h >= _MIDDAY[0]) & (h < _MIDDAY[1]) & paired(ds, *_BOWEN_VARS)
    return np.mean(np.asarray(ds[var].values, float)[m])


def main(root, out_png):
    data = {}
    for site in SITES:                 # a scheme still running is left out (pending)
        D = {}
        for s in RUNS:
            try:
                pt = best_point(root, site, s)
                runs = {lab: window_runs(root, site, RUNS[s][1], p)
                        for lab, p in (("base", (1.0, 1.0)), ("calib", pt))}
            except FileNotFoundError as e:
                print(f"PENDING {site} {s}: {e}")
                continue
            D.update({(s, lab): r for lab, r in runs.items()})
        if D:
            data[site] = D
    if not data:
        raise SystemExit(f"no site results under {root}")
    check(root, data)
    ns = len(data)
    fig = plt.figure(figsize=(19, 3.0 * (ns + 1)))
    gs = fig.add_gridspec(ns + 1, 6, hspace=0.55, wspace=0.35)
    units = {"LE": "W m$^{-2}$", "H": "W m$^{-2}$", "GPP": "µmol m$^{-2}$ s$^{-1}$"}

    # ---- top row: daily scatter (calibrated) on MATCHED samples: only sites with
    # both schemes, only days where obs and both models exist + midday Bowen ----
    both = [site for site in data if all((s, "calib") in data[site] for s in RUNS)]
    for j, k in enumerate(FLUX):
        a = fig.add_subplot(gs[0, 2 * j:2 * j + 2] if j < 2 else gs[0, 4])
        rb = {}
        for lab in ("base", "calib"):
            d = {s: [] for s in RUNS}
            for site in both:
                arms = [data[site][(s, lab)] for s in RUNS]
                for wi, ok in enumerate(shared(arms, k)):
                    for s in RUNS:
                        d[s].append(daily(data[site][(s, lab)][wi], k, ok))
            if not both:
                rb[lab] = (np.nan, np.nan)
                continue
            mb, od = (np.concatenate(x) for x in zip(*d["big"]))
            mm, _ = (np.concatenate(x) for x in zip(*d["ml"]))
            g = np.isfinite(mb) & np.isfinite(mm) & np.isfinite(od)
            rb[lab] = tuple(float(np.sqrt(np.mean((x[g] - od[g]) ** 2))) for x in (mb, mm))
            if lab == "calib":
                for x, c in ((mb, C_BIG), (mm, C_ML)):
                    a.scatter(od[g], x[g], s=6, color=c, alpha=0.6, lw=0)
                lim = [np.min([od[g], mb[g], mm[g]]), np.max([od[g], mb[g], mm[g]])]
                a.plot(lim, lim, color=C_OBS, lw=0.8)
                ndays = int(g.sum())
        a.set_title(f"{k}  RMSE big/ml, matched ({'+'.join(both)}, {ndays if both else 0} d)\n"
                    f"base {rb['base'][0]:.1f}/{rb['base'][1]:.1f}"
                    f"  calib {rb['calib'][0]:.1f}/{rb['calib'][1]:.1f}", fontsize=8)
        a.set_xlabel(f"obs daily {k} ({units[k]})", fontsize=8)
        a.set_ylabel(f"model ({units[k]})", fontsize=8)
    a = fig.add_subplot(gs[0, 5])
    x = np.arange(ns)
    for i, (lab, c) in enumerate((("obs", C_OBS), ("big", C_BIG), ("ml", C_ML))):
        bw = []
        for site in data:
            rs = data[site].get(("big" if lab == "obs" else lab, "calib"))
            if rs is None:
                bw.append(np.nan)
                continue
            if lab == "obs":
                bw.append(np.nanmean([_mid(r, "h_obs_corr") for r in rs])
                          / np.nanmean([_mid(r, "le_obs_corr") for r in rs]))
            else:
                bw.append(np.nanmean([_mid(r, "h_mod") for r in rs])
                          / np.nanmean([_mid(r, "le_mod") for r in rs]))
        a.bar(x + (i - 1) * 0.27, bw, 0.27, color=c, label=lab)
    a.set_xticks(x, list(data), fontsize=7)
    a.set_title("midday Bowen ratio (calib)", fontsize=9)
    a.legend(fontsize=7, frameon=False)

    # ---- one row per site ----
    for i, site in enumerate(data, start=1):
        D = data[site]
        ref = D.get(("big", "calib")) or D[("ml", "calib")]
        # window label + share of steps with gap-filled drivers (not all inputs observed)
        gf = [1.0 - float(np.mean(r.valid.values > 0)) for r in ref]
        wl = [f"{str(r.time.values[0])[2:10]}\n{g:.0%} gf" for r, g in zip(ref, gf)]
        print(f"GAPFILLED {site} " + " ".join(f"{str(r.time.values[0])[:10]}={g:.2f}"
                                               for r, g in zip(ref, gf)))
        nd = [int(np.isfinite(daily(r, "LE")[1]).sum()) for r in ref]
        obs_note = (f"LE/H obs {sum(nd)} d" + ("" if min(nd) > 0 else
                    ": " + ",".join(str(r.time.values[0])[:7] for r, x in zip(ref, nd) if x)
                    + " only"))
        for j, k in enumerate(("LE", "H")):               # diurnal
            a = fig.add_subplot(gs[i, j])
            m = np.concatenate(shared(list(D.values()), k))
            for (s, lab), rs in D.items():
                c, ls = (C_BIG if s == "big" else C_ML), ("-" if lab == "calib" else "--")
                cat = xr.concat(rs, "time")
                hr = cat.time.dt.hour.values
                a.plot(range(24), [np.nanmean(cat[FLUX[k][0]].values[m & (hr == h)])
                                   for h in range(24)], color=c, ls=ls, lw=1.2)
            cat = xr.concat(ref, "time")
            hr = cat.time.dt.hour.values
            a.plot(range(24), [np.nanmean(cat[FLUX[k][1]].values[m & (hr == h)])
                               for h in range(24)], color=C_OBS, lw=2)
            sr = "/".join(f"{rmse(D[(s, 'calib')], k):.1f}" if (s, "calib") in D else "-"
                          for s in RUNS)
            a.set_title(f"{site}  diurnal {k}  RMSE big/ml {sr}\n[{obs_note}]", fontsize=8)
            a.set_xlabel("hour", fontsize=7)
        for j, k in enumerate(("LE", "H", "GPP"), start=2):   # per window (season)
            a = fig.add_subplot(gs[i, j])
            sm = shared(list(D.values()), k)
            for (s, lab), rs in D.items():
                c, ls = (C_BIG if s == "big" else C_ML), ("-" if lab == "calib" else "--")
                a.plot(wl, [np.nanmean(daily(r, k, ok)[0]) for r, ok in zip(rs, sm)],
                       color=c, ls=ls, marker="o", ms=3)
            a.plot(wl, [np.nanmean(daily(r, k, ok)[1]) for r, ok in zip(ref, sm)],
                   color=C_OBS, lw=2, marker="s", ms=3)
            a.set_title(f"{site}  window-mean {k}", fontsize=8)
        a = fig.add_subplot(gs[i, 5])                     # T vs Es, soil moisture
        for s, c in (("big", C_BIG), ("ml", C_ML)):
            if (s, "calib") not in D:
                continue
            rs = D[(s, "calib")]
            a.plot(wl, [np.mean(r.le_canopy.values[paired(r, "le_canopy", "le_soil")])
                        for r in rs], color=c, marker="^",
                   label=f"{s} transp.")
            a.plot(wl, [np.mean(r.le_soil.values[paired(r, "le_canopy", "le_soil")])
                        for r in rs], color=c, ls=":",
                   marker="v", label=f"{s} soil evap.")
        a.set_ylabel("W m$^{-2}$", fontsize=7)
        b = a.twinx()
        k0 = int(np.argmin(np.abs(np.asarray(ref[0].z) * 100 - SWC_SENSOR_CM[site])))
        for s, c in (("big", C_BIG), ("ml", C_ML)):
            if (s, "calib") not in D:
                continue
            b.plot(wl, [np.mean(r.theta_prof.values[paired(r, "swc_obs"), k0])
                        for r in D[(s, "calib")]], color=c, lw=0.8, ls="-.")
        b.plot(wl, [np.mean(r.swc_obs.values[paired(r, "swc_obs")]) for r in ref],
               color=C_OBS, ls="-.")
        b.set_ylabel("soil moisture (-.)", fontsize=7)
        a.set_title(f"{site}  transp./soil evap. + SWC", fontsize=8)
        if i == 1:
            a.legend(fontsize=6, frameon=False)
    fig.suptitle("Held-out windows: big-leaf (orange) vs multilayer (blue); "
                 "solid = calibrated, dashed = baseline; grey = obs.  Scored on every "
                 "step with a finite flux observation; gf = share of steps with "
                 "gap-filled drivers", fontsize=10)
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"saved {out_png}")
    print("site scheme windows point flux rmse nse")
    for r in table(root):
        print(" ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
