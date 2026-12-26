"""LandBench snow water target: daily snow water equivalent of the SNOTEL stations (western US, Alaska), 2000-2023.

Kept: values flagged V (valid) or E (edited: corrected by hand, mostly drift of the empty pillow set to zero in summer; straight
sloping runs are as rare as among V, so not interpolated).  Left out: estimates (K) and the other flags, 0.03 % of the values.
A value holds at the start of the local day.  Only stations whose height is within MAX_DZ of the mean height of their ERA5 land
cell (vote 3:0): snow depends on height, and half of the stations stand more than 200 m above the cell.
Store: swe (time, cell) [mm], NaN = no measurement; one "cell" per station with cell_index = station number; land_cell = the ERA5
cell that holds it; area = 1 / number of stations in that cell, so that every cell counts once.

Run (build needs the network, for the ERA5 heights): swe_snotel.py build | check
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "download"))
import earthdata as ed  # noqa: E402
import era5_arco_land as el  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
STORE = f"{ROOT}/targets/swe_snotel.zarr"
DAYS = pd.date_range("2000-01-01", "2023-12-31")
FLAGS = ("V", "E")
MAX_DZ = 200.0     # m
FOOT = 0.3048      # m
G_ERA5 = 9.80665   # const-ok: ERA5 defines height as geopotential over this value


def cell_height() -> np.ndarray:
    """(721 x 1440,) mean height of the ERA5 cells [m]."""
    url = xr.open_zarr(f"{ROOT}/raw/era5_land_hourly.zarr", consolidated=False).attrs["source"]
    return xr.open_zarr(url, consolidated=True, chunks=None).geopotential_at_surface.sel(time=el.LSM_TIME).values.ravel() / G_ERA5


def values() -> pd.DataFrame:
    """(day, station) snow water equivalent [mm], accepted flags only."""
    d = pd.concat([pd.read_csv(f, usecols=["station", "element", "date", "value_mm", "qc_flag"]).query("element == 'WTEQ'") for f in sorted(glob.glob(f"{ROOT}/raw/snotel/snotel_daily_*.csv"))])
    d = d[d.qc_flag.isin(FLAGS) & d.value_mm.notna()]
    if (d.value_mm < 0).any():
        raise ValueError("negative snow water")
    return d.assign(date=pd.to_datetime(d.date)).pivot(index="date", columns="station", values="value_mm").reindex(DAYS).astype("float32")  # a day given twice is an error


def build(store) -> None:
    x = values()
    s = pd.DataFrame(json.loads(pathlib.Path(f"{ROOT}/raw/snotel/stations.json").read_text())).set_index("stationTriplet").loc[x.columns]
    row, col = np.rint((90 - s.latitude) * 4).astype(int), np.rint(s.longitude % 360 * 4).astype(int) % 1440
    s["cell"], s["height"] = row * 1440 + col, s.elevation * FOOT
    s["cell_height"] = cell_height()[s.cell]
    land, info = ed.era5_land(f"{ROOT}/raw/era5_land_hourly.zarr")
    keep = ((s.height - s.cell_height).abs() <= MAX_DZ) & s.cell.isin(land) & x.notna().any().values
    s, x = s[keep.values], x.loc[:, keep.values]
    xr.Dataset({"swe": (("time", "cell"), x.values, {"units": "mm"}), "land_cell": (("cell", "part"), s.cell.values[:, None]), "weight": (("cell", "part"), np.ones((len(s), 1))),
                "area": ("cell", 1 / s.groupby("cell").cell.transform("size").values), "lat": ("cell", s.latitude.values), "lon": ("cell", s.longitude.values),
                "height": ("cell", s.height.values, {"units": "m"}), "cell_height": ("cell", s.cell_height.values, {"units": "m"}), "station": ("cell", np.array(list(s.index)))},
               coords={"time": DAYS, "cell_index": ("cell", s.stationId.astype(int).values)},
               attrs={"title": "LandBench snow water target", "source": "SNOTEL, NRCS AWDB, element WTEQ, flags V and E", **info,
                      "git_sha": ed.git_sha(), "created_utc": ed.utcnow()}).chunk({"time": 366}).to_zarr(store, mode="w-", consolidated=False)
    print("stations with snow water", len(keep), "| within", MAX_DZ, "m of the cell height", len(s), "| cells", s.cell.nunique())


def check(store, n=20, seed=0) -> None:
    """Every value of n random stations against the files read line by line; every station lies in its cell."""
    g = xr.open_zarr(store, consolidated=False).load()
    i, j = np.divmod(g.land_cell.values[:, 0], 1440)
    if (abs(90 - i / 4 - g.lat) > 0.1251).any() or (abs((g.lon - j / 4 + 180) % 360 - 180) > 0.1251).any():
        raise RuntimeError("a station outside its cell")
    pick = np.random.default_rng(seed).permutation(g.sizes["cell"])[:n]
    want = {str(g.station.values[k]): np.full(len(DAYS), np.nan) for k in pick}
    for f in glob.glob(f"{ROOT}/raw/snotel/snotel_daily_*.csv"):
        with open(f, newline="") as h:
            for r in csv.DictReader(h):
                if r["station"] in want and r["element"] == "WTEQ" and r["qc_flag"] in FLAGS and r["value_in"]:
                    want[r["station"]][(np.datetime64(r["date"]) - DAYS.values[0].astype("M8[D]")).astype(int)] = 25.4 * float(r["value_in"])
    for k in pick:
        if not np.allclose(g.swe.values[:, k], want[str(g.station.values[k])], atol=1e-2, equal_nan=True):
            raise RuntimeError(f"station {g.station.values[k]} differs from the files")
    print(f"check: {len(pick)} stations agree with the files, all {g.sizes['cell']} lie in their cells")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "check"])
    p.add_argument("--store", default=STORE)
    a = p.parse_args(argv)
    {"build": build, "check": check}[a.cmd](a.store)


if __name__ == "__main__":
    main()
