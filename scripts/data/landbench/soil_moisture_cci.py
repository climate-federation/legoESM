"""LandBench soil moisture target: ESA-CCI COMBINED v09.2 (daily, 0.25 deg, not gap-filled) on the ERA5 land cells.

Product cells are shifted by half a cell, so every ERA5 cell touches four of them (two at a pole): area-weighted mean of the
valid ones, kept where at least half of them are valid (vote 2:1; GLM preferred the product's own grid).  Half is counted in
product cells: by area the two poleward ones are 49.9 % and would never be enough.  Valid = a value whose flag
is 0.  In a sample of 32 days the only other flag that came with a value was 64, "barren ground advisory" (2.6 % of the values):
left out (vote 3:0), because retrievals over dry bare ground are unreliable, so parts of the deserts have no target.
A file dated D covers noon of the day before to noon of day D, UTC.
Store: sm (time, cell) [m3 m-3], NaN = no measurement; cover (time, cell) [per cent of the cell with valid product cells].

Run: soil_moisture_cci.py init | year --year 2000..2023 | check
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import netCDF4
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "download"))
import earthdata as ed  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
RAW = f"{ROOT}/raw/esacci_sm"
CELLS = f"{ROOT}/raw/era5_land_hourly.zarr"
STORE = f"{ROOT}/targets/soil_moisture_cci.zarr"
PERIOD = ("2000-01-01", "2023-12-31")
NAME = "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{:%Y%m%d}000000-fv09.2.nc"
ATTRS = {"title": "LandBench soil moisture target", "source": "ESA-CCI soil moisture COMBINED v09.2, flag 0 only",
         "rule": "area-weighted mean of the valid product cells, at least half of those the cell touches",
         "day": "a day D holds measurements from noon of D-1 to noon of D, UTC"}
DTYPES = {"sm": "float32", "cover": "uint8"}
LAT, LON = 89.875 - 0.25 * np.arange(720), -179.875 + 0.25 * np.arange(1440)
ERA5_LAT, ERA5_LON = 90 - 0.25 * np.arange(721), 0.25 * np.arange(1440)


def weights(cell_index) -> tuple[np.ndarray, np.ndarray]:
    """Product cell numbers and area weights (cell, 4) of every ERA5 land cell."""
    from legoesm.grids.regridding import conservative_latlon_regrid_weights
    r = conservative_latlon_regrid_weights(LAT, LON, ERA5_LAT, ERA5_LON)
    return np.asarray(r.src_indices)[cell_index], np.asarray(r.weights, np.float64)[cell_index]


def read_day(day, raw=RAW) -> np.ndarray:
    """(720 x 1440,) soil moisture of one day, NaN where there is no unflagged value."""
    path = f"{raw}/{day:%Y}/{NAME.format(day)}"
    with netCDF4.Dataset(path) as d:
        s, t = d["sm"], d["time"]
        if s.units != "m3 m-3" or s.shape != (1, 720, 1440) or d["flag"].dimensions != s.dimensions or not (np.allclose(d["lat"][:], LAT) and np.allclose(d["lon"][:], LON)):
            raise ValueError(f"{path}: not the expected grid or units")
        if str(netCDF4.num2date(t[0], t.units, t.calendar))[:10] != f"{day:%Y-%m-%d}":
            raise ValueError(f"{path}: time stamp is not {day.date()}")
        d.set_auto_mask(False)  # it would turn values outside valid_range into gaps
        x, flag = s[0].astype(np.float64), d["flag"][0]
        x[x == s._FillValue] = np.nan
    x = np.where(flag == 0, x, np.nan).ravel()
    if not np.isfinite(x).any() or np.nanmin(x) < 0 or np.nanmax(x) > 1:
        raise ValueError(f"{path}: no valid value at all, or soil moisture outside 0 .. 1")
    return x


def to_cells(x, idx, w) -> tuple[np.ndarray, np.ndarray]:
    """(mean over the valid product cells, their share of the cell); NaN if fewer than half are valid."""
    v = x[idx]
    ok = np.isfinite(v)
    cover = np.where(ok, w, 0).sum(1)
    enough = 2 * (ok & (w > 0)).sum(1) >= (w > 0).sum(1)
    return np.where(enough, (np.where(ok, v, 0) * w).sum(1) / np.where(enough, cover, 1), np.nan), cover


def cells() -> tuple[dict, dict]:
    """(coordinates, provenance) of the ERA5 land cells."""
    idx, info = ed.era5_land(CELLS)
    return {"cell_index": idx, "lat": 90 - 0.25 * (idx // 1440), "lon": 0.25 * (idx % 1440)}, info


def open_store(store):
    """The store, after checking its cells and their order, days, rule and arrays."""
    coords, info = cells()
    return ed.validate_store(store, pd.date_range(*PERIOD), coords, {**ATTRS, **info}, DTYPES)


def init(store) -> None:
    pathlib.Path(store).parent.mkdir(exist_ok=True)
    coords, info = cells()
    if not ed.publish_store(store, pd.date_range(*PERIOD), coords, {**ATTRS, **info}, {
            "sm": (DTYPES["sm"], np.nan, {"units": "m3 m-3", "long_name": "surface soil moisture"}),
            "cover": (DTYPES["cover"], 0, {"units": "%", "long_name": "share of the cell with valid product cells"})}):
        raise FileExistsError(store)


def run_year(store, year) -> None:
    g = open_store(store)
    idx, w = weights(g["cell_index"][:])
    at = ed.store_times(g)
    if not (at.year == year).any():
        raise ValueError(f"{year} is outside {PERIOD}")
    for i in np.flatnonzero(at.year == year):  # one file at a time: netCDF4 is not thread-safe
        g["day_status"][i] = 0  # a run that dies here leaves the day unwritten
        sm, cover = to_cells(read_day(at[i]), idx, w)
        if not np.isfinite(sm).any():
            raise ValueError(f"{at[i].date()}: no land cell with a value")
        g["sm"][i], g["cover"][i] = sm.astype(np.float32), np.round(100 * cover).astype(np.uint8)
        g["day_status"][i] = 1
    print(year, "days", int((at.year == year).sum()), flush=True)


def check(store, n_days=12, n_cells=300, seed=0) -> None:
    """The store is the one asked for, every day is written; random cells (value and cover) against the four product cells written out by hand."""
    g, rng = open_store(store), np.random.default_rng(seed)
    at, lat, lon = ed.store_times(g), g["lat"][:].astype(float), g["lon"][:].astype(float)
    if not (g["day_status"][:] == 1).all():
        raise RuntimeError(f"{int((g['day_status'][:] != 1).sum())} days not written")
    n = empty = 0
    for i in np.sort(rng.choice(len(at), n_days, replace=False)):
        x, sm = read_day(at[i]).reshape(720, 1440), g["sm"][int(i)]
        share = g["cover"][int(i)]
        for c in np.r_[rng.choice(np.flatnonzero(np.isfinite(sm)), n_cells), rng.choice(len(lat), n_cells)]:
            num = den = area = 0.0
            valid = touched = 0
            for north in (1, 0):  # the half of the cell north and south of its centre
                row = int(round((90 - lat[c]) * 4)) - north
                if not 0 <= row < 720:
                    continue  # beyond the pole
                a = abs(np.sin(np.deg2rad(lat[c])) - np.sin(np.deg2rad(lat[c] + (0.125 if north else -0.125))))
                for col in (int(round((lon[c] + 180) * 4)) - 1, int(round((lon[c] + 180) * 4))):
                    v = x[row, col % 1440]
                    area, touched = area + a, touched + 1
                    if np.isfinite(v):
                        num, den, valid = num + a * v, den + a, valid + 1
            want = num / den if 2 * valid >= touched else np.nan
            if not np.isclose(sm[c], want, rtol=0, atol=1e-6, equal_nan=True) or abs(share[c] - 100 * den / area) > 0.51:
                raise RuntimeError(f"{at[i].date()} cell {c}: {sm[c]}, cover {share[c]} in the store; {want}, {100 * den / area} by hand")
            n, empty = n + 1, empty + int(np.isnan(want))
    print(f"check: {n} cell-days agree within 1e-6 m3 m-3 ({empty} without a value)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["init", "year", "check"])
    p.add_argument("--store", default=STORE)
    p.add_argument("--year", type=int)
    a = p.parse_args(argv)
    if (a.cmd == "year") != (a.year is not None):
        p.error("year needs --year; init and check take none")
    run_year(a.store, a.year) if a.cmd == "year" else {"init": init, "check": check}[a.cmd](a.store)


if __name__ == "__main__":
    main()
