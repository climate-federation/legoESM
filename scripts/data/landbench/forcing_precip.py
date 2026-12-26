"""LandBench gridded precipitation forcing: DAILY totals on the ERA5 land cells, hourly on demand.

2000-01-01 .. 2020-12-30: MSWEP V2.80 (Past, daily 0.1 deg), conservative regrid to the 0.25 deg ERA5 cells.
2020-12-31 .. 2023-12-31: ERA5 day total x monthly climatological ratio sum(MSWEP) / sum(ERA5) over 2000-2020 (user
2026-12-13; no MSWEP on the cluster).  `source` (time,) says which: 1 MSWEP, 2 ERA5 x ratio.
Hourly rain is not stored: `load_hourly` = day total x ERA5's hourly fraction of that UTC day.

Time: ERA5 hours are labelled at the interval END (measured: SSRD phase +0.48 h), so UTC day D is labels D 01 .. D+1 00,
and every hour returned here is labelled by its interval START.  MSWEP days are UTC 00-24 (measured by lag correlation,
scripts/validate/landbench/check_precip_forcing.py).  The label 2024-01-01T00 lives in its own one-hour store (TAIL).

Detail votes (author + codex + GLM, 2026-12-25), unanimous unless noted: daily store + hourly function; uniform hours when
the ERA5 day total <= 0.05 mm; no cap on the daily ratio; 2020-12-31 by ratio; fetch the last hour (2:1); ratio of sums,
capped at 5 when applied; float32 (MSWEP reaches 2898 mm/d); init, a finished MSWEP year and the ratio refuse to run twice.

False extremes: MSWEP has spikes without any ERA5 counterpart (2898 mm in the Atacama on 2002-07-04, ERA5 11 mm), which look
like bad gauge corrections.  `false_rain` marks a cell-day above 600 mm and above 10 x the largest ERA5 day total of the
previous, same and next day, and the ring of cells around it above 50 mm and 10 x ERA5: 138 + 801 of 3.0e9 cell-days.  They
get ERA5's own day total, stay out of the ratio, and are listed in <store>.replaced.csv (2:1 for the spikes, unanimous for
the ring and the rest).  Real extremes stay: Taiwan 2009-08-08 has 787 mm, ERA5 737.

Run: forcing_precip.py init | mswep --year 2000..2020 | ratio | clim --year 2020..2023   (in that order).  To change an
input build a new store (minutes); an interrupted year is simply run again.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

import netCDF4
import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "download"))
import earthdata as ed  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
ERA5 = f"{ROOT}/raw/era5_land_hourly.zarr"
TAIL = f"{ROOT}/raw/era5_land_hourly_2024-01-01T00.zarr"
MSWEP = "/burg/glab/projects/ET_proj/MSWEP"
STORE = f"{ROOT}/forcing/precip_daily.zarr"
PERIOD = ("2000-01-01", "2023-12-31")
MSWEP_LAST = "2020-12-30"
ERA5_LAT, ERA5_LON = 90 - 0.25 * np.arange(721), 0.25 * np.arange(1440)
UNIT_MM = 0.005          # one int16 step of the ERA5 store's total_precipitation (checked against its attrs)
UNIFORM_BELOW_UNITS = 10  # 0.05 mm: at or below this ERA5 day total the hourly fractions are packing noise
SECONDS_PER_DAY = 86400.0
FROM_MSWEP, FROM_RATIO = 1, 2
# Applied ratio <= 5.  Desert months with almost no ERA5 rain reach 9724; ratios of 2000-2014 scored on 2015-2020 monthly
# totals give land RMSE 42.3 mm uncapped, 29.7 / 29.8 / 29.8 mm at 3 / 5 / 10 (raw ERA5 47.2).
RATIO_CAP = 5.0
REPLACED = ["day", "cell", "mswep_mm", "era5_mm"]
SPIKE_MM, RING_MM, SPIKE_FACTOR = 600.0, 50.0, 10.0  # see false_rain


def parts_dir(store) -> pathlib.Path:
    store = pathlib.Path(store)
    return store.with_name(store.name + ".parts")


def replaced_csv(store) -> pathlib.Path:
    store = pathlib.Path(store)
    return store.with_name(store.name + ".replaced.csv")


def replaced_list(store) -> pd.DataFrame:
    return pd.read_csv(replaced_csv(store)).astype({"day": "datetime64[ns]", "cell": int})  # also when the list is empty


def era5_units(days: pd.DatetimeIndex, cells=slice(None)) -> np.ndarray:
    """(day, 24, cell) int32 ERA5 rain in UNIT_MM for consecutive UTC days; hour h is the interval h .. h+1."""
    cells = cells if isinstance(cells, slice) else np.atleast_1d(cells)
    want = pd.date_range(days[0] + pd.Timedelta(hours=1), periods=24 * len(days), freq="h")
    out, got = [], []
    for path in (ERA5, TAIL):
        g = zarr.open_group(path, mode="r")
        a, at = g["total_precipitation"], g["total_precipitation"].attrs
        if not np.isclose(at["scale_factor"] * 1000, UNIT_MM, rtol=1e-9):
            raise ValueError(f"{path}: total_precipitation step {at['scale_factor']} m is not {UNIT_MM} mm")
        if a.fill_value != at["_FillValue"]:
            raise ValueError(f"{path}: a lost chunk would read as {a.fill_value}, not as missing")
        t = ed.store_times(g)
        have = want[(want >= t[0]) & (want <= t[-1])]
        if len(have):
            i = t.get_indexer(have)
            if (np.diff(i) != 1).any() or i[0] < 0:
                raise ValueError(f"{path}: time axis is not hourly over {have[0]} .. {have[-1]}")
            got += list(have)
            codes = a[i[0]:i[-1] + 1][:, cells] if isinstance(cells, slice) else a.oindex[slice(i[0], i[-1] + 1), cells]
            if (codes == at["_FillValue"]).any():
                raise ValueError(f"{path}: missing rain inside {have[0]} .. {have[-1]}")
            out.append(codes.astype(np.int32) + int(round(at["add_offset"] / at["scale_factor"])))
    if got != list(want):
        raise ValueError(f"ERA5 does not hold every hour of {days[0].date()} .. {days[-1].date()} exactly once")
    u = np.concatenate(out)
    if (u < 0).any():
        raise ValueError(f"negative ERA5 rain inside {days[0].date()} .. {days[-1].date()}")
    return u.reshape(len(days), 24, -1)


def hourly_precip(total_mm, units) -> np.ndarray:
    """(day, 24, cell) mm per hour: day total x ERA5 hourly fraction; total / 24 where ERA5 is (almost) dry."""
    s = units.sum(1, keepdims=True)
    dry = s <= UNIFORM_BELOW_UNITS
    return np.asarray(total_mm)[:, None] * np.where(dry, 1 / 24, units / np.where(dry, 1, s))


def load_hourly(first, last, cells=slice(None), store=STORE):
    """(interval-start hours, (hour, cell) float32 mm per hour) for UTC days first .. last: what a model reads."""
    cells = cells if isinstance(cells, slice) else np.atleast_1d(cells)
    days = pd.date_range(first, last)
    g = zarr.open_group(store, mode="r")
    i = ed.store_times(g).get_indexer(days)
    if (i < 0).any() or (g["day_status"][:][i] != 1).any():
        raise ValueError(f"{store}: days outside the store or not written in {first} .. {last}")
    total = g["precip"][i[0]:i[-1] + 1][:, cells]
    if not np.isfinite(total).all():  # an absent chunk reads back as NaN
        raise ValueError(f"{store}: missing day totals in {first} .. {last}")
    p = hourly_precip(total, era5_units(days, cells))
    return pd.date_range(days[0], periods=24 * len(days), freq="h"), p.reshape(24 * len(days), -1).astype(np.float32)


def mswep_weights(cell_index, root=MSWEP):
    """Source indices and weights (cell, k) of the conservative MSWEP -> ERA5 regrid, land cells only."""
    from legoesm.grids.regridding import conservative_latlon_regrid_weights
    with netCDF4.Dataset(mswep_path(root, pd.Timestamp(PERIOD[0]))) as d:
        lat, lon = (np.round(np.asarray(d[k][:], np.float64), 2) for k in ("lat", "lon"))
    r = conservative_latlon_regrid_weights(lat, lon, ERA5_LAT, ERA5_LON)
    return np.asarray(r.src_indices)[cell_index], np.asarray(r.weights)[cell_index], lat, lon


def mswep_path(root, day):
    return f"{root}/{day:%Y}/{day:%Y_%m_%d}.nc"


def mswep_day(day, w, root=MSWEP) -> np.ndarray:
    """MSWEP day total [mm] on the land cells; w = the arrays of `mswep_weights`."""
    path = mswep_path(root, day)
    with netCDF4.Dataset(path) as d:
        v, t = d["precipitation"], d["time"]
        if v.units != "mm s-1" or v.dimensions != ("time", "lat", "lon") or v.shape[0] != 1:
            raise ValueError(f"{path}: precipitation is {v.dimensions} [{v.units}]")
        if str(netCDF4.num2date(t[0], t.units, t.calendar))[:10] != f"{day:%Y-%m-%d}":
            raise ValueError(f"{path}: time stamp is not {day.date()}")
        for k, ref in (("lat", w["lat"]), ("lon", w["lon"])):
            if not np.array_equal(np.round(np.asarray(d[k][:], np.float64), 2), ref):
                raise ValueError(f"{path}: {k} differs from the grid the weights were built on")
        a = np.ma.filled(v[0], np.nan).ravel()
    q = (a[w["idx"]] * w["w"]).sum(-1) * SECONDS_PER_DAY
    if not (np.isfinite(q) & (q >= 0)).all():
        raise ValueError(f"{path}: missing or negative rain over land")
    return q


def false_rain(q, e, cell_index) -> np.ndarray:
    """(day, cell) bool: MSWEP spikes without ERA5 support and the connected ring around them on the same day.
    q: MSWEP day totals; e: ERA5 day totals [mm] of the same days plus one day on either side."""
    odd = (q > RING_MM) & (q > SPIKE_FACTOR * np.maximum(np.maximum(e[:-2], e[1:-1]), e[2:]))
    out, spike = np.zeros(q.shape, bool), odd & (q > SPIKE_MM)
    for k in np.flatnonzero(spike.any(1)):
        may, ring = np.zeros((721, 1440), bool), np.zeros((721, 1440), bool)
        may.flat[cell_index[odd[k]]], ring.flat[cell_index[spike[k]]] = True, True
        n = 0
        while n < (n := ring.sum()):  # grow by the 8 neighbours, around the globe, until nothing is added
            wide = ring.copy()
            wide[1:] |= ring[:-1]
            wide[:-1] |= ring[1:]
            ring = (wide | np.roll(wide, 1, 1) | np.roll(wide, -1, 1)) & may
        out[k] = ring.ravel()[cell_index]
    return out


def _write(g, days, mm) -> None:
    if not (np.isfinite(mm) & (mm >= 0)).all():
        raise ValueError(f"missing or negative day totals in {days[0].date()} .. {days[-1].date()}")
    i = ed.store_times(g).get_indexer(days)
    g["precip"][i[0]:i[-1] + 1] = mm.astype(np.float32)
    g["day_status"][i[0]:i[-1] + 1] = np.ones(len(days), np.uint8)  # after the data: a crash leaves the days redoable


def init(store) -> None:
    e = zarr.open_group(ERA5, mode="r")
    coords = {k: e[k][:] for k in ("lat", "lon", "cell_index")}
    if not np.array_equal(zarr.open_group(TAIL, mode="r")["cell_index"][:], coords["cell_index"]):
        raise ValueError(f"{TAIL}: land cells differ from {ERA5}")
    parts_dir(store).mkdir(parents=True)  # raises if any earlier build of this store exists
    days = pd.date_range(*PERIOD)
    idx, w, lat, lon = mswep_weights(coords["cell_index"], MSWEP)
    np.savez(parts_dir(store) / "weights.npz", idx=idx, w=w, lat=lat, lon=lon)
    attrs = {"title": "LandBench precipitation forcing, UTC day totals", "mswep": "V2.80 Past Daily", "mswep_last": MSWEP_LAST,
             "false_rain": f"MSWEP > {SPIKE_MM} mm and > {SPIKE_FACTOR} x the ERA5 maximum of 3 days, with its connected ring > {RING_MM} mm: "
                           "ERA5 day total instead, listed in <store>.replaced.csv",
             "source_flag": "1 MSWEP (or ERA5 where listed as replaced); 2 ERA5 day total x monthly 2000-2020 ratio", "era5": [ERA5, TAIL],
             "hourly": f"forcing_precip.load_hourly (uniform if the ERA5 day total <= {UNIFORM_BELOW_UNITS * UNIT_MM} mm)"}
    if not ed.publish_store(store, days, coords, attrs, {"precip": ("float32", np.nan, {"units": "mm d-1"})}):
        raise FileExistsError(store)
    g = zarr.open_group(store)
    g.create_array("source", data=np.where(days <= MSWEP_LAST, FROM_MSWEP, FROM_RATIO).astype(np.uint8),
                   dimension_names=("time",))


def run_mswep(store, year) -> None:
    """Write the MSWEP days of one year, its monthly MSWEP and ERA5 sums over the same cell-days, and the replaced ones.
    Files are read one at a time: netCDF4 / HDF5 is not thread-safe (threads returned wrong values here)."""
    part = parts_dir(store) / f"{year}.npz"
    if part.exists():
        raise FileExistsError(f"{part}: year already built; to change an input build a new store")
    g, w = zarr.open_group(store), dict(np.load(parts_dir(store) / "weights.npz"))
    days = pd.date_range(max(f"{year}-01-01", PERIOD[0]), min(f"{year}-12-31", MSWEP_LAST))
    cells, sums, replaced, raw_max = g["cell_index"][:], np.zeros((2, 12, g["precip"].shape[1])), [], []
    for m, d in days.groupby(days.month).items():
        q = np.stack([mswep_day(x, w, MSWEP) for x in d])
        raw_max += q.max(1).tolist()  # for the audit: which days had a spike, whatever became of it
        around = pd.date_range(max(d[0] - pd.Timedelta(days=1), pd.Timestamp(PERIOD[0])), d[-1] + pd.Timedelta(days=1))
        e = era5_units(around).sum(1) * UNIT_MM
        e = e if len(e) == len(d) + 2 else np.vstack([e[:1], e])  # the first day of the record has no previous day
        bad, e = false_rain(q, e, cells), e[1:-1]
        k, c = np.nonzero(bad)
        replaced += zip(d[k].strftime("%Y-%m-%d"), c, q[bad], e[bad])
        _write(g, d, np.where(bad, e, q))
        sums[0, m - 1], sums[1, m - 1] = np.where(bad, 0, q).sum(0), np.where(bad, 0, e).sum(0)
        print(f"{year}-{m:02d} {len(d)} days, max {np.where(bad, e, q).max():.1f} mm, {len(k)} cell-days replaced", flush=True)
    pd.DataFrame(replaced, columns=REPLACED).to_csv(parts_dir(store) / f"{year}.replaced.csv", index=False)
    tmp = parts_dir(store) / f"{year}.tmp.npz"
    np.savez(tmp, mswep=sums[0], era5=sums[1], raw_max=raw_max)
    os.replace(tmp, part)


def run_ratio(store) -> np.ndarray:
    """(month, cell) sum(MSWEP) / sum(ERA5) over every MSWEP day; 1 where ERA5 has no rain at all.  Raises if it exists.
    Also gathers the yearly lists of replaced cell-days into <store>.replaced.csv."""
    years = range(pd.Timestamp(PERIOD[0]).year, pd.Timestamp(MSWEP_LAST).year + 1)
    parts = [np.load(parts_dir(store) / f"{y}.npz") for y in years]  # a missing year raises
    q, e = (sum(p[k] for p in parts) for k in ("mswep", "era5"))
    r = np.where(e > 0, q / np.where(e > 0, e, 1), 1.0)
    g = zarr.open_group(store)
    if "ratio" in g:
        raise FileExistsError(f"{store}: ratio already built; to change an input build a new store")
    x = pd.concat([pd.read_csv(parts_dir(store) / f"{y}.replaced.csv") for y in years], ignore_index=True)
    x.insert(2, "lat", g["lat"][:][x.cell.astype(int)])
    x.insert(3, "lon", g["lon"][:][x.cell.astype(int)])
    x.to_csv(replaced_csv(store), index=False)
    g.attrs["n_mswep_cell_days_replaced_by_era5"] = len(x)
    g.create_array("ratio", data=r.astype(np.float32), dimension_names=("month", "cell"), fill_value=np.nan,  # last: marks the step as done
                   attributes={"long_name": "sum(MSWEP)/sum(ERA5), 2000-2020, before the cap", "cap_applied_after_mswep_last": RATIO_CAP,
                               "n_no_era5_rain": int((e == 0).sum()), "n_no_era5_rain_but_mswep": int(((e == 0) & (q > 0)).sum())})
    return r


def run_clim(store, year) -> None:
    """Write the days of one year after MSWEP_LAST: ERA5 day total x that month's ratio, capped."""
    g = zarr.open_group(store)
    r = np.minimum(g["ratio"][:], RATIO_CAP)
    first = pd.Timestamp(MSWEP_LAST) + pd.Timedelta(days=1)
    days = pd.date_range(max(pd.Timestamp(f"{year}-01-01"), first), min(f"{year}-12-31", PERIOD[1]))
    for m, d in days.groupby(days.month).items():
        _write(g, d, era5_units(d).sum(1) * UNIT_MM * r[m - 1])
        print(f"{year}-{m:02d} {len(d)} days", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["init", "mswep", "ratio", "clim"])
    p.add_argument("--store", default=STORE)
    p.add_argument("--year", type=int)
    a = p.parse_args(argv)
    if (a.year is None) != (a.cmd in ("init", "ratio")):
        p.error("mswep and clim need --year; init and ratio take none")
    {"init": init, "ratio": run_ratio}[a.cmd](a.store) if a.year is None else \
        {"mswep": run_mswep, "clim": run_clim}[a.cmd](a.store, a.year)


if __name__ == "__main__":
    main()
