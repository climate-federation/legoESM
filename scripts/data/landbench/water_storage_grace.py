"""LandBench water storage target: GRACE and GRACE-FO, JPL RL06.3 mascons with coastline filter (CRI), 2002-04 to 2023-12.

One value per 3-degree mascon and solution, as published: the scale factors of the product come from a land model and are not
used (vote 3:0).  Anomalies relative to 2004-2009, so only changes mean anything.  A solution covers 12 to 37 days, from
period_start up to the day before period_end; months without a solution are absent, not filled.
land_cell, weight (mascon, part): the ERA5 land cells inside the land pixels of a mascon and the land area each contributes, as a
share of the whole mascon; the shares add up to the land part of the mascon.  ERA5's land excludes the Caspian Sea and large
lakes, which the product counts as land.  Two coastal mascons hold two land values: the one with more pixels is taken.
glacier: glacier-covered share of the mascon's land in legoESM's surface data.
Store: tws, uncertainty (time, cell_index) [mm]; cell_index is the product's mascon number.

Run: water_storage_grace.py build | check
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "download"))
import earthdata as ed  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
RAW = "/burg/glab/users/jf3423/data/GRACE/GRCTellus.JPL.200204_202501.GLO.RL06.3M.MSCNv04CRI.nc"
SURFACE = "/burg-archive/glab/users/pg2328/legoESM/data/legoesm_surfdata_c260716.nc"
STORE = f"{ROOT}/targets/water_storage_grace.zarr"
END = "2023-12-31"
LAT, LON = -89.75 + 0.5 * np.arange(360), 0.25 + 0.5 * np.arange(720)
ERA5_LAT, ERA5_LON = 90 - 0.25 * np.arange(721), 0.25 * np.arange(1440)


def read(path) -> dict:
    """Mascon number and land mask (lat, lon), storage and uncertainty (time, lat, lon) [mm], time stamp, first and last day."""
    with netCDF4.Dataset(path) as d:
        if d["lwe_thickness"].units != "cm" or d["uncertainty"].units != "cm" or not (np.allclose(d["lat"][:], LAT) and np.allclose(d["lon"][:], LON)):
            raise ValueError(f"{path}: not the expected grid or units")
        x = {k: np.ma.filled(d[v][:].astype(np.float64), np.nan) for k, v in (("tws", "lwe_thickness"), ("uncertainty", "uncertainty"), ("mascon", "mascon_ID"), ("land", "land_mask"))}
        when = {k: pd.DatetimeIndex(netCDF4.num2date(d[v][:], d["time"].units, only_use_cftime_datetimes=False, only_use_python_datetimes=True).ravel()) for k, v in (("time", "time"), ("bounds", "time_bounds"))}
    if not (np.isfinite(x["tws"]).all() and np.isfinite(x["uncertainty"]).all()):
        raise ValueError(f"{path}: missing values")
    return {"tws": 10 * x["tws"], "uncertainty": 10 * x["uncertainty"], "mascon": x["mascon"].astype(int), "land": x["land"] == 1,
            "time": when["time"], "first": when["bounds"][::2].floor("D"), "last": when["bounds"][1::2].floor("D")}


def members(mascon, land, cell_index, land_fraction) -> pd.DataFrame:
    """Rows (mascon, land_cell, weight): land area of an ERA5 land cell inside the land pixels of a mascon, as a share of the mascon."""
    from legoesm.grids.regridding import conservative_latlon_regrid_weights
    r = conservative_latlon_regrid_weights(ERA5_LAT, ERA5_LON, LAT, LON)
    at = np.full(721 * 1440, -1)
    at[cell_index] = np.arange(len(cell_index))
    cell = at[np.asarray(r.src_indices)]
    edge = np.sin(np.deg2rad(np.linspace(-90, 90, 361)))
    area = np.repeat(np.diff(edge), 720)
    w = np.asarray(r.weights, np.float64) * area[:, None] * np.where(cell >= 0, land_fraction[cell], 0) * land.reshape(-1, 1)
    d = pd.DataFrame({"mascon": np.repeat(mascon.ravel(), w.shape[1]), "land_cell": cell.ravel(), "weight": w.ravel()})
    d = d[d.weight > 0].groupby(["mascon", "land_cell"], as_index=False).weight.sum()
    d["weight"] /= d.mascon.map(pd.Series(area).groupby(mascon.ravel()).sum())
    return d


def pick(x, mascon, land, ids, known) -> np.ndarray:
    """(time, id) the value on most land pixels of each mascon; which pixels belong together is read off the solutions known (training years)."""
    out = np.empty((len(x), len(ids)))
    for j, k in enumerate(ids):
        v = x[:, (mascon == k) & land]
        _, which, n = np.unique(v[known], axis=1, return_index=True, return_counts=True)
        out[:, j] = v[:, which[n.argmax()]]
    return out


def glacier_share(d, cell_index) -> pd.Series:
    """Per mascon: mean glacier fraction of its land, from the nearest cell of the surface data."""
    with xr.open_dataset(SURFACE) as s:
        g = s.f_glacier.isel(year=0)
        if g.attrs["units"] != "percent":
            raise ValueError(f"{SURFACE}: f_glacier is not in percent")
        lat, lon = 90 - 0.25 * (cell_index // 1440), 0.25 * (cell_index % 1440)
        g = g.isel(lon=np.r_[0:g.lon.size, 0]).assign_coords(lon=np.r_[g.lon.values, 360.0])  # 359.9 E is next to 0
        x = g.sel(lat=xr.DataArray(lat), lon=xr.DataArray(lon), method="nearest").values / 100
    if not np.isfinite(x[d.land_cell]).all():
        raise ValueError(f"{SURFACE}: no glacier fraction at some land cells")
    return (d.weight * x[d.land_cell]).groupby(d.mascon).sum() / d.groupby("mascon").weight.sum()


def build(store) -> None:
    cell, info = ed.era5_land(f"{ROOT}/raw/era5_land_hourly.zarr")
    f = xr.open_zarr(f"{ROOT}/targets/land_fraction.zarr", consolidated=False)
    if not np.array_equal(f.cell_index.values, cell):
        raise ValueError("land_fraction.zarr has other cells")
    x = read(RAW)
    d = members(x["mascon"], x["land"], cell, f.land_fraction.values.astype(float))
    ids = np.unique(d.mascon)
    keep = x["last"] <= END
    part = d.groupby("mascon").cumcount()
    land_cell, weight = np.full((len(ids), part.max() + 1), -1), np.zeros((len(ids), part.max() + 1))
    at = np.searchsorted(ids, d.mascon), part
    land_cell[at], weight[at] = cell[d.land_cell], d.weight
    row = np.sin(np.deg2rad(np.linspace(-90, 90, 361)))
    area = pd.DataFrame({"m": x["mascon"].ravel(), "a": np.repeat(np.diff(row), 720), "lat": np.repeat(LAT, 720)}).assign(al=lambda t: t.a * t.lat).groupby("m")[["a", "al"]].sum().loc[ids]
    dims, mm = ("time", "cell"), {"units": "mm"}
    xr.Dataset({**{k: (dims, pick(x[k][keep], x["mascon"], x["land"], ids, x["last"][keep] < "2015-01-01").astype(np.float32), mm) for k in ("tws", "uncertainty")},
                "land_cell": (("cell", "part"), land_cell), "weight": (("cell", "part"), weight), "area": ("cell", area.a.values),
                "lat": ("cell", (area.al / area.a).values), "glacier": ("cell", glacier_share(d, cell).loc[ids].values),
                "period_start": ("time", x["first"][keep]), "period_end": ("time", x["last"][keep] + pd.Timedelta(days=1))},
               coords={"time": x["time"][keep], "cell_index": ("cell", ids)},
               attrs={"title": "LandBench water storage target", "source": RAW, "sha256": hashlib.sha256(pathlib.Path(RAW).read_bytes()).hexdigest(), "surface": SURFACE, **info,
                      "git_sha": ed.git_sha(), "created_utc": ed.utcnow()}).to_zarr(store, mode="w-", consolidated=False)
    print("solutions", int(keep.sum()), "| mascons with land", len(ids), "| at least 80 % land", int((weight.sum(1) >= 0.8).sum()))


def check(store, n=40, seed=0) -> None:
    """Weights of random mascons from pieces of 0.125 degrees, each inside one ERA5 cell and one product pixel; all values against the file."""
    g, rng = xr.open_zarr(store, consolidated=False).load(), np.random.default_rng(seed)
    f = xr.open_zarr(f"{ROOT}/targets/land_fraction.zarr", consolidated=False).load()
    globe = np.zeros(721 * 1440)
    globe[f.cell_index.values] = f.land_fraction.values
    x = read(RAW)
    keep = x["last"] <= END
    for k, want in (("time", x["time"]), ("period_start", x["first"]), ("period_end", x["last"] + pd.Timedelta(days=1))):
        if not np.array_equal(g[k].values, want[keep].values):
            raise RuntimeError(f"{k}: not the solutions of the file up to {END}")
    band = lambda a, b: abs(np.sin(np.deg2rad(b)) - np.sin(np.deg2rad(a)))  # noqa: E731
    for j in rng.permutation(g.sizes["cell"])[:n]:
        k, want = int(g.cell_index[j]), {}
        rows, cols = np.nonzero((x["mascon"] == k) & x["land"])
        for r, c in zip(rows, cols):
            for q in range(4):
                for p in range(4):
                    la, lo = -90 + 0.5 * r + 0.125 * (q + 0.5), 0.5 * c + 0.125 * (p + 0.5)
                    i = int(round((90 - la) * 4)) * 1440 + int(round(lo * 4)) % 1440
                    want[i] = want.get(i, 0) + band(la - 0.0625, la + 0.0625) * globe[i]
        total = sum(4 * band(-90 + 0.5 * r, -89.5 + 0.5 * r) for r in np.nonzero(x["mascon"] == k)[0])
        got = {int(a): b for a, b in zip(g.land_cell.values[j], g.weight.values[j]) if b > 0}
        want = {a: b / total for a, b in want.items() if b > 0}
        if got.keys() != want.keys() or max(abs(got[a] - want[a]) for a in want) > 1e-6:
            raise RuntimeError(f"mascon {k}: weights differ from those by hand")
    for v in ("tws", "uncertainty"):
        value = x[v][keep]
        for j, k in enumerate(g.cell_index.values):
            if not np.isclose(value[:, (x["mascon"] == k) & x["land"]], g[v].values[:, [j]], rtol=1e-6, atol=1e-3).all(0).mean() > 0.5:
                raise RuntimeError(f"mascon {k}: {v} is not the value on most of its land pixels")
    print(f"check: weights of {min(n, g.sizes['cell'])} mascons and values of all {g.sizes['cell']} agree with the file")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "check"])
    p.add_argument("--store", default=STORE)
    a = p.parse_args(argv)
    {"build": build, "check": check}[a.cmd](a.store)


if __name__ == "__main__":
    main()
