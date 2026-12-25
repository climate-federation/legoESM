"""LandBench soil moisture target: ESA-CCI COMBINED v09.2 (daily, 0.25 deg, not gap-filled) on the ERA5 land cells.

Product cells are shifted by half a cell, so every ERA5 cell touches four of them: area-weighted mean of the valid ones, kept
where they cover at least MIN_COVER of the cell (vote 2:1; GLM preferred the product's own grid).  Valid = a value whose flag
is 0.  The only other flag that comes with a value is 64, "barren ground advisory" (2.6 % of the values on 32 days of 2010 and 2018): left out, because
retrievals over dry bare ground are unreliable.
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
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "download"))
import earthdata as ed  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
RAW = f"{ROOT}/raw/esacci_sm"
CELLS = f"{ROOT}/raw/era5_land_hourly.zarr"
STORE = f"{ROOT}/targets/soil_moisture_cci.zarr"
PERIOD = ("2000-01-01", "2023-12-31")
NAME = "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{:%Y%m%d}000000-fv09.2.nc"
MIN_COVER = 0.5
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
        if s.units != "m3 m-3" or s.shape != (1, 720, 1440) or not (np.allclose(d["lat"][:], LAT) and np.allclose(d["lon"][:], LON)):
            raise ValueError(f"{path}: not the expected grid or units")
        if str(netCDF4.num2date(t[0], t.units, t.calendar))[:10] != f"{day:%Y-%m-%d}":
            raise ValueError(f"{path}: time stamp is not {day.date()}")
        x, flag = np.ma.filled(s[0].astype(np.float64), np.nan), np.ma.filled(d["flag"][0], -1)
    if np.nanmin(x, initial=0) < 0 or np.nanmax(x, initial=0) > 1:
        raise ValueError(f"{path}: soil moisture outside 0 .. 1")
    return np.where(flag == 0, x, np.nan).ravel()


def to_cells(x, idx, w) -> tuple[np.ndarray, np.ndarray]:
    """(mean over the valid product cells, their share of the cell); NaN below MIN_COVER."""
    v = x[idx]
    ok = np.isfinite(v)
    cover = np.where(ok, w, 0).sum(1)
    enough = cover >= MIN_COVER - 1e-6  # weights are single precision
    return np.where(enough, (np.where(ok, v, 0) * w).sum(1) / np.where(enough, cover, 1), np.nan), cover


def init(store) -> None:
    e = zarr.open_group(CELLS, mode="r")
    pathlib.Path(store).parent.mkdir(exist_ok=True)
    attrs = {"title": "LandBench soil moisture target", "source": "ESA-CCI soil moisture COMBINED v09.2, flag 0 only", "min_cover": MIN_COVER}
    if not ed.publish_store(store, pd.date_range(*PERIOD), {k: e[k][:] for k in ("lat", "lon", "cell_index")}, attrs, {
            "sm": ("float32", np.nan, {"units": "m3 m-3", "long_name": "surface soil moisture"}),
            "cover": ("uint8", 0, {"units": "%", "long_name": "share of the cell with valid product cells"})}):
        raise FileExistsError(store)


def run_year(store, year) -> None:
    g = zarr.open_group(store, mode="r+")
    idx, w = weights(g["cell_index"][:])
    at = ed.store_times(g)
    for i in np.flatnonzero(at.year == year):  # one file at a time: netCDF4 is not thread-safe
        sm, cover = to_cells(read_day(at[i]), idx, w)
        g["sm"][i], g["cover"][i] = sm.astype(np.float32), np.round(100 * cover).astype(np.uint8)
        g["day_status"][i] = 1
    print(year, "days", int((at.year == year).sum()), flush=True)


def check(store, n_days=12, n_cells=300, seed=0) -> None:
    """Every day is written; random cells against a mean over the four product cells written out by hand."""
    g, rng = zarr.open_group(store, mode="r"), np.random.default_rng(seed)
    at, lat, lon = ed.store_times(g), g["lat"][:], g["lon"][:]
    if not (g["day_status"][:] == 1).all():
        raise RuntimeError(f"{int((g['day_status'][:] != 1).sum())} days not written")
    worst = n = empty = 0
    for i in np.sort(rng.choice(len(at), n_days, replace=False)):
        x, sm = read_day(at[i]).reshape(720, 1440), g["sm"][int(i)]
        for c in np.r_[rng.choice(np.flatnonzero(np.isfinite(sm)), n_cells), rng.choice(len(lat), n_cells)]:
            num = den = area = 0.0
            for north in (1, 0):  # the half of the cell north and south of its centre
                a = abs(np.sin(np.deg2rad(lat[c])) - np.sin(np.deg2rad(lat[c] + (0.125 if north else -0.125))))
                row = int(round((90 - lat[c]) * 4)) - north
                for col in (int(round((lon[c] + 180) * 4)) - 1, int(round((lon[c] + 180) * 4))):
                    v = x[row, col % 1440] if 0 <= row < 720 else np.nan
                    area += a
                    if np.isfinite(v):
                        num, den = num + a * v, den + a
            want = num / den if den >= MIN_COVER * area * (1 - 1e-6) else np.nan
            if np.isnan(want) != np.isnan(sm[c]):
                raise RuntimeError(f"{at[i].date()} cell {c}: {sm[c]} in the store, {want} by hand")
            n, empty = n + 1, empty + int(np.isnan(want))
            worst = max(worst, 0 if np.isnan(want) else abs(sm[c] - want))
    print(f"check: {n} cell-days ({empty} without a value), largest difference {worst:.1e} m3 m-3")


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
