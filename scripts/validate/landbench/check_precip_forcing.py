"""Audit of the LandBench precipitation forcing (scripts/data/landbench/forcing_precip.py) against its raw inputs.

  regrid   random land cells x days: MSWEP averaged over the 0.25 deg box by an explicit overlap loop vs the store
  time     ERA5 hour label (SSRD first-harmonic phase minus solar noon) and MSWEP day boundary (lag correlation of ERA5 day
           sums with MSWEP days, with a known +5 h control)
  replaced the list of replaced false extremes against the rule, the store and ERA5
  closure  hourly rain sums to the day total; land means by period; maps -> PNG
Run (Slurm): check_precip_forcing.py regrid|time|closure|replaced [--month 2010-01] [--png out.png]
"""
from __future__ import annotations

import argparse
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "data/landbench"))
import forcing_precip as fp  # noqa: E402

CONTROL_LAG_H = 5


def box_mean(field, lat, lon, la, lo):
    """Area mean of a (lat, lon) field over the 0.25 deg box centred on (la, lo), by looping over overlapping cells."""
    num = den = 0.0
    half = abs(lat[1] - lat[0]) / 2
    s, n = max(la - 0.125, -90.0), min(la + 0.125, 90.0)
    for i in np.flatnonzero((lat - half < n) & (lat + half > s)):
        a = np.sin(np.deg2rad(min(n, lat[i] + half))) - np.sin(np.deg2rad(max(s, lat[i] - half)))
        d = (lon - lo + 180) % 360 - 180  # source centre relative to the box centre, across any seam
        for j in np.flatnonzero(np.abs(d) < half + 0.125):
            b = min(d[j] + half, 0.125) - max(d[j] - half, -0.125)
            if a > 0 and b > 1e-9:
                num, den = num + a * b * field[i, j], den + a * b
    return num / den


def solar_label_offset(ssrd, lon, days):
    """Median over cells of (hour label of the SSRD first-harmonic peak) - (true solar noon, UTC) [h]."""
    dc, h = ssrd.reshape(len(days), 24, -1).mean(0), np.arange(24)
    phase = np.angle((dc * np.exp(2j * np.pi * h / 24)[:, None]).sum(0)) * 12 / np.pi
    b = 2 * np.pi * (days.dayofyear.values.mean() - 81) / 364
    eot = (9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)) / 60
    return float(np.median((phase - (12 - lon / 15 - eot) + 12) % 24 - 12))


def best_lag(hourly, target, lags=range(-12, 13)):
    """hourly (hour, cell) with label 0 at the start of day 0; target (day, cell).  Lag s [h] whose day sums over labels
    24 d + 1 + s .. 24 d + 24 + s correlate best with target, on the days where every lag fits; (lag, {lag: r})."""
    c = np.concatenate([np.zeros((1, hourly.shape[1])), np.cumsum(hourly, 0, dtype=np.float64)])
    d = np.arange(1, len(target) - 1)
    r = {}
    for s in lags:
        x, y = c[24 * d + 25 + s] - c[24 * d + 1 + s], np.asarray(target, np.float64)[d]
        ok = (x.std(0) > 0) & (y.std(0) > 0)
        x, y = x[:, ok] - x[:, ok].mean(0), y[:, ok] - y[:, ok].mean(0)
        r[s] = float(np.median((x * y).sum(0) / np.sqrt((x * x).sum(0) * (y * y).sum(0))))
    return max(r, key=r.get), r


def regrid(store, n_days=12, n_cells=400, seed=0):
    g, rng = zarr.open_group(store, mode="r"), np.random.default_rng(seed)
    la, lo, idx = g["lat"][:], g["lon"][:], g["cell_index"][:]
    if not (np.array_equal(la, fp.ERA5_LAT[idx // 1440]) and np.array_equal(lo, fp.ERA5_LON[idx % 1440])):
        raise RuntimeError("cell_index does not match lat / lon")
    worst, gone = 0.0, fp.replaced_list(store)
    for day in pd.to_datetime(sorted(rng.choice(pd.date_range(fp.PERIOD[0], fp.MSWEP_LAST), n_days, replace=False))):
        with netCDF4.Dataset(fp.mswep_path(fp.MSWEP, day)) as d:
            f, lat, lon = np.ma.filled(d["precipitation"][0], np.nan) * 86400.0, *(np.asarray(d[k][:], float).round(2) for k in ("lat", "lon"))
        p = g["precip"][(day - pd.Timestamp(fp.PERIOD[0])).days]
        wet = np.setdiff1d(np.flatnonzero(p > 1), gone.cell[gone.day == day])  # those hold ERA5 rain
        k = rng.choice(wet, n_cells, replace=False)
        ref = np.array([box_mean(f, lat, lon, la[i], lo[i]) for i in k])
        rel = np.abs(p[k] / ref - 1)
        if not np.isfinite(rel).all():
            raise RuntimeError(f"{day.date()}: no finite reference at {int((~np.isfinite(rel)).sum())} cells")
        worst = max(worst, float(rel.max()))
    print(f"regrid: {n_days} days x {n_cells} wet cells, largest relative difference {worst:.2e}")
    return worst


def time_check(store, month):
    days = pd.date_range(month, periods=pd.Timestamp(month).days_in_month)
    if not pd.Timestamp(fp.PERIOD[0]) <= days[0] <= days[-1] <= pd.Timestamp(fp.MSWEP_LAST):
        raise ValueError(f"{month}: not a whole month of MSWEP rain ({fp.PERIOD[0]} .. {fp.MSWEP_LAST}); later rain is ERA5 itself")
    e, g = zarr.open_group(fp.ERA5, mode="r"), zarr.open_group(store, mode="r")
    i0 = int((days[0] - pd.Timestamp(fp.PERIOD[0])) / pd.Timedelta(hours=1))
    la, lo = g["lat"][:], g["lon"][:]
    a = e["surface_solar_radiation_downwards"]
    k = np.flatnonzero(np.abs(la) < 50)
    sw = a[i0:i0 + 24 * len(days)][:, k[::40]] * a.attrs["scale_factor"] + a.attrs["add_offset"]
    print(f"{month} SSRD label minus solar noon: {solar_label_offset(sw, lo[k[::40]], days):+.3f} h (interval end = +0.5)")
    gone = fp.replaced_list(store)  # cells holding ERA5 rain in this month say nothing about the MSWEP day
    c = np.setdiff1d(np.arange(0, len(la), 20), gone.cell[gone.day.isin(days)])
    tp = (e["total_precipitation"][i0:i0 + 24 * len(days)][:, c].astype(np.int32) + 32760) * fp.UNIT_MM
    q = g["precip"][i0 // 24:i0 // 24 + len(days)][:, c]
    lag, r = best_lag(tp, q)
    c = np.cumsum(np.concatenate([np.zeros((1, tp.shape[1])), tp]), 0)
    top = np.minimum(24 * np.arange(len(days)) + 25 + CONTROL_LAG_H, len(tp))
    ctl, _ = best_lag(tp, c[top] - c[np.minimum(24 * np.arange(len(days)) + 1 + CONTROL_LAG_H, len(tp))])
    print(f"{month} MSWEP day vs ERA5: best lag {lag:+d} h, r({lag:+d}) {r[lag]:.4f}, r(0) {r[0]:.4f}, r(-6) {r[-6]:.3f}, r(+6) {r[6]:.3f}; "
          f"control +{CONTROL_LAG_H} h recovered as {ctl:+d} h")


def replaced(store):
    """The list of replaced cell-days = the rule applied to the raw MSWEP files; they hold ERA5's day total; no day of the
    store still has a spike the rule would replace."""
    g, x = zarr.open_group(store, mode="r"), fp.replaced_list(store)
    w, first, cells = dict(np.load(fp.parts_dir(store) / "weights.npz")), pd.Timestamp(fp.PERIOD[0]), g["cell_index"][:]
    if x.isna().any(axis=None) or len(x) != g.attrs["n_mswep_cell_days_replaced_by_era5"] or not (
            np.array_equal(x.lat, g["lat"][:][x.cell]) and np.array_equal(x.lon, g["lon"][:][x.cell])):
        raise RuntimeError("the list has gaps, another length than the store says, or wrong coordinates")

    def era5(day):
        e = fp.era5_units(pd.date_range(max(day - pd.Timedelta(days=1), first), day + pd.Timedelta(days=1))).sum(1) * fp.UNIT_MM
        return e if len(e) == 3 else np.vstack([e[:1], e])
    last = (pd.Timestamp(fp.MSWEP_LAST) - first).days + 1
    with ThreadPoolExecutor(8) as ex:
        top = np.array(list(ex.map(lambda i: g["precip"][i].max(), range(last))))
    raw_top = np.concatenate([np.load(fp.parts_dir(store) / f"{y}.npz")["raw_max"] for y in range(first.year, pd.Timestamp(fp.MSWEP_LAST).year + 1)])  # before any replacement
    if len(raw_top) != last or not np.isfinite(top).all():
        raise RuntimeError(f"{len(raw_top)} raw day maxima for {last} days, {(~np.isfinite(top)).sum()} days missing in the store")
    high = first + pd.to_timedelta(np.flatnonzero((top > fp.SPIKE_MM) | (raw_top > fp.SPIKE_MM)), "D")
    for day in sorted(set(x.day) | set(high)):
        e, p, k = era5(day), g["precip"][(day - first).days], x[x.day == day].sort_values("cell")
        raw = fp.mswep_day(day, w, fp.MSWEP)
        if not np.array_equal(np.flatnonzero(fp.false_rain(raw[None], e, cells)[0]), k.cell):
            raise RuntimeError(f"{day.date()}: the list is not what the rule gives on the MSWEP file")
        if not np.allclose(k.mswep_mm, raw[k.cell], rtol=1e-6) or not np.allclose(k.era5_mm, e[1][k.cell], rtol=1e-6):
            raise RuntimeError(f"{day.date()}: listed amounts are wrong")
        if fp.false_rain(p[None], e, cells).any():
            raise RuntimeError(f"{day.date()}: the store still has rain that the rule would replace")
        raw[k.cell] = e[1][k.cell]
        if not np.allclose(p, raw, rtol=1e-6):
            raise RuntimeError(f"{day.date()}: the store does not hold ERA5 rain in the listed cells and MSWEP elsewhere")
    print(f"replaced: {len(x)} cell-days on {x.day.nunique()} days, {(x.mswep_mm > fp.SPIKE_MM).sum()} spikes, MSWEP up to {x.mswep_mm.max():.0f} mm; "
          f"{(top > fp.SPIKE_MM).sum()} days keep rain above {fp.SPIKE_MM:.0f} mm, up to {top.max():.0f} mm")


def closure(store, png, seed=1):
    g, rng = zarr.open_group(store, mode="r"), np.random.default_rng(seed)
    if not (g["day_status"][:] == 1).all():
        raise RuntimeError("unwritten days")
    days, a = pd.date_range(*fp.PERIOD), np.cos(np.deg2rad(g["lat"][:]))
    for d in [*rng.choice(len(days), 4, replace=False), len(days) - 1]:
        day = days[d]
        _, h = fp.load_hourly(day, day, store=store)
        p = g["precip"][int(d)]
        print(f"closure {day.date()}: largest |sum(hourly) - day| {np.abs(h.sum(0, dtype=np.float64) - p).max():.1e} mm, "
              f"max hour {h.max():.1f} mm, max day {p.max():.1f} mm")
    parts = [np.load(fp.parts_dir(store) / f"{y}.npz") for y in range(2000, 2021)]
    q, e = (np.stack([x[k].sum(0) for x in parts]) for k in ("mswep", "era5"))
    gone = fp.replaced_list(store)  # left out of both sums, but ERA5 rain of the forcing all the same
    for a_sum in (q, e):
        np.add.at(a_sum, (gone.day.dt.year.values - 2000, gone.cell.values), gone.era5_mm.values)
    n, n21 = (days <= fp.MSWEP_LAST).sum(), (days < "2021-01-01").sum()
    late = np.stack([g["precip"][int(i):int(i) + 61].sum(0, dtype=np.float64) for i in range(n21, len(days), 61)]).sum(0)
    mean = {"forcing 2000-2020": q.sum(0) / n, "ERA5 2000-2020": e.sum(0) / n, "forcing 2021-2023": late / (len(days) - n21)}
    for k, v in mean.items():
        print(f"land mean {k}: {(v * a).sum() / a.sum():.3f} mm/day")
    if png:
        plot(png, g, mean)


def plot(png, g, mean):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
    ink, soft = "#191919", "#666666"
    seq = LinearSegmentedColormap.from_list("seq", ["#e8f2fe", "#9dc8f7", "#338ced", "#1757ac", "#0a2c5c"])
    div = LinearSegmentedColormap.from_list("div", ["#8f2a10", "#f47230", "#efefef", "#338ced", "#0e3d7e"])
    q, e, f = (mean[k] for k in ("forcing 2000-2020", "ERA5 2000-2020", "forcing 2021-2023"))
    ratio = np.where(e * 365.25 > 10, q / np.maximum(e, 1e-9), np.nan)
    rows = [("Rain forcing 2000-2020 (MSWEP)", q * 365.25, seq, [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 5000], "mm per year"),
            ("MSWEP / ERA5, 2000-2020 (grey: ERA5 below 10 mm per year)", ratio, div, [.4, .6, .8, .9, .95, 1.05, 1.1, 1.25, 1.67, 2.5], "ratio"),
            ("Rain forcing 2021-2023 (ERA5 x monthly ratio)", f * 365.25, seq, [0, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 5000], "mm per year"),
            ("2021-2023 minus 2000-2020", (f - q) * 365.25, div, [-800, -400, -200, -100, -50, 50, 100, 200, 400, 800], "mm per year")]
    fig, ax = plt.subplots(2, 2, figsize=(15, 7.6), layout="constrained", facecolor="white")
    x, y = np.arange(-180.125, 180, 0.25), np.arange(90.125, -90.2, -0.25)
    for p, (title, v, cmap, lev, unit) in zip(ax.flat, rows):
        m = np.full(721 * 1440, np.nan)
        m[g["cell_index"][:]] = v
        land = np.full(721 * 1440, np.nan)
        land[g["cell_index"][:]] = 1
        roll = lambda z: np.roll(z.reshape(721, 1440), 720, 1)  # noqa: E731
        p.pcolormesh(x, y, roll(land), cmap=LinearSegmentedColormap.from_list("g", ["#c2c2c2"] * 2), rasterized=True)
        im = p.pcolormesh(x, y, roll(m), cmap=cmap, norm=BoundaryNorm(lev, 256, extend="both" if lev[0] else "max"), rasterized=True)
        p.set(xlim=(-180, 180), ylim=(-60, 84), xticks=[], yticks=[], aspect="equal")
        p.set_title(title, color=ink, fontsize=12, loc="left")
        p.spines[:].set_visible(False)
        cb = fig.colorbar(im, ax=p, shrink=0.8, pad=0.01, ticks=lev)
        cb.set_label(unit, color=soft)
        cb.ax.tick_params(colors=soft, labelsize=8)
        cb.outline.set_visible(False)
    fig.savefig(png, dpi=130)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["regrid", "time", "closure", "replaced"])
    p.add_argument("--store", default=fp.STORE)
    p.add_argument("--month", default="2010-01")
    p.add_argument("--png")
    a = p.parse_args(argv)
    {"regrid": lambda: regrid(a.store), "time": lambda: time_check(a.store, a.month), "closure": lambda: closure(a.store, a.png),
     "replaced": lambda: replaced(a.store)}[a.cmd]()


if __name__ == "__main__":
    main()
