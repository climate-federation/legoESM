"""Audit of the LandBench tower forcing (scripts/data/landbench/forcing_towers.py).

Per site: complete series and legal flags; clock alignment = shift (in 30-min steps) of the measured shortwave that
correlates best with ERA5, over the record and per year (0 expected); steps with vapour deficit above saturation; filled
versus measured level of every variable.  Writes a csv, prints the outliers, plots four towers.
Run (Slurm): check_tower_forcing.py --csv out.csv [--png out.png]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "data/landbench"))
import forcing_towers as ft  # noqa: E402

MAX_LAG = 6         # steps of 30 min searched on either side
MIN_LAG_STEPS = 2000  # measured steps needed to judge a clock


def best_step_lag(obs, ref, max_lag=MAX_LAG) -> tuple[int, float]:
    """(k, r): obs[t] correlates best with ref[t - k], i.e. obs runs k steps LATE.  NaN in obs = not measured."""
    best = (0, -np.inf)
    for k in range(-max_lag, max_lag + 1):
        o, r = obs[max(k, 0):len(obs) + min(k, 0)], ref[max(-k, 0):len(ref) - max(k, 0)]
        ok = np.isfinite(o)
        if ok.sum() < MIN_LAG_STEPS or o[ok].std() == 0:
            return 0, np.nan
        c = np.corrcoef(o[ok], r[ok])[0, 1]
        if c > best[1]:
            best = (k, c)
    return best[0], float(best[1])


def site_row(args) -> dict:
    i, site, offset, store, pot = args
    from legoesm import constants
    from legoesm.thermo import saturation_vapor_pressure
    g, parts = zarr.open_group(store, mode="r"), ft.fp.parts_dir(store)
    v, f = {k: g[k][i] for k in ft.MET}, {k: g[k + "_flag"][i] for k in ft.MET}
    time = pd.date_range(ft.bt.TIME_START, ft.bt.TIME_END, freq="30min")
    e = {k: np.load(f"{parts}/{k}.npy", mmap_mode="r")[i] for k in ft.ERA5_VARS}
    pot = ft.pot_climatology(np.where(np.isfinite(pot), pot, np.r_[np.nan, pot[:-1]]), time)
    era = ft.era5_steps(e, np.load(f"{parts}/rain.npy", mmap_mode="r")[i], offset, pot, len(time))
    row = {"site": site, "ok": all(np.isfinite(v[k]).all() and (f[k] <= ft.RAW).all() for k in ft.MET)}
    sw = np.where(f["SW_IN"] == ft.MEASURED, v["SW_IN"], np.nan)
    row["lag"], row["lag_r"] = best_step_lag(sw, era["SW_IN"])
    yearly = {y: best_step_lag(sw[time.year == y], era["SW_IN"][time.year == y]) for y in time.year.unique()}
    row["years_off"] = " ".join(f"{y}:{k:+d}" for y, (k, r) in yearly.items() if k != 0 and np.isfinite(r))
    es = np.asarray(saturation_vapor_pressure(v["TA"] + constants.T_freeze)) / 100
    row["vpd_above_es"] = float((v["VPD"] > es).mean())
    for k in ft.MET:
        m = f[k] == ft.MEASURED
        row[f"{k}_measured"] = float(m.mean())
        row[f"{k}_dmean"] = float(era[k][m].mean() - v[k][m].mean()) if m.sum() > 1000 else np.nan
        row[f"{k}_min"], row[f"{k}_max"] = float(v[k].min()), float(v[k].max())
    return row


def plot(png, store, sites):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = zarr.open_group(store, mode="r")
    names = list(g["site"][:])
    time = pd.date_range(ft.bt.TIME_START, ft.bt.TIME_END, freq="30min")
    fig, ax = plt.subplots(3, len(sites), figsize=(4.4 * len(sites), 7.2), layout="constrained", sharex="col", facecolor="white")
    for j, (s, start) in enumerate(sites):
        i, k = names.index(s), slice(time.get_loc(pd.Timestamp(start)), time.get_loc(pd.Timestamp(start)) + 48 * 14)
        for p, v in zip(ax[:, j], ("TA", "SW_IN", "VPD")):
            y, f = g[v][i, k], g[v + "_flag"][i, k]
            p.plot(time[k], np.where(f != ft.MEASURED, y, np.nan), color="#f47230", lw=2, label="filled from ERA5")
            p.plot(time[k], np.where(f == ft.MEASURED, y, np.nan), color="#257de0", lw=2, label="measured")
            p.spines[["top", "right"]].set_visible(False)
            p.spines[["left", "bottom"]].set_color("#c2c2c2")
            p.grid(axis="y", color="#e7e7e7", lw=0.6)
            p.tick_params(colors="#666666", labelsize=8)
            if j == 0:
                p.set_ylabel({"TA": "air temperature (°C)", "SW_IN": "sunlight (W m$^{-2}$)", "VPD": "vapour deficit (hPa)"}[v], color="#666666")
        ax[0, j].set_title(f"{s}, from {start}", loc="left", fontsize=11, color="#191919")
        ax[2, j].tick_params(axis="x", rotation=30)
    ax[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(png, dpi=130)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--store", default=ft.STORE)
    p.add_argument("--csv", required=True)
    p.add_argument("--png")
    p.add_argument("--plot-sites", default="US-Ha1:2006-07-01 DE-Tha:2008-06-01 AU-How:2010-01-10 US-SRM:2012-07-01")
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args(argv)
    s = pd.read_csv(ft.SITES_CSV, index_col="site")
    t = zarr.open_group(ft.TOWERS, mode="r")
    row = {x: i for i, x in enumerate(t["site"][:])}
    if list(zarr.open_group(a.store, mode="r")["site"][:]) != list(s.index):
        raise RuntimeError("sites differ")
    jobs = ((i, x, s.utc_offset_h.iloc[i], a.store, t["SW_IN_POT"][row[x]]) for i, x in enumerate(s.index))
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        d = pd.DataFrame(list(ex.map(site_row, jobs))).set_index("site")
    d.to_csv(a.csv)
    print(f"{len(d)} sites; complete with legal flags: {int(d.ok.sum())}")
    print("clock shift of the whole record [steps]:", d.lag[d.lag_r.notna()].value_counts().to_dict(), "| not judged:", int(d.lag_r.isna().sum()))
    print("shifted sites:", {k: (int(v.lag), round(v.lag_r, 3)) for k, v in d[d.lag != 0].iterrows()})
    print("sites with shifted years:", d.years_off[d.years_off != ""].to_dict())
    print("share of steps with VPD above saturation: median %.4f max %.4f (%s)" % (d.vpd_above_es.median(), d.vpd_above_es.max(), d.vpd_above_es.idxmax()))
    q = d[[c for c in d if c.endswith(("_measured", "_dmean", "_min", "_max"))]].astype(float)
    print(q.describe(percentiles=[0.01, 0.5, 0.99]).T[["min", "1%", "50%", "99%", "max"]].round(2).to_string())
    if a.png:
        plot(a.png, a.store, [x.split(":") for x in a.plot_sites.split()])


if __name__ == "__main__":
    main()
