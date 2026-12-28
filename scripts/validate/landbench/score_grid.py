"""LandBench gridded scores: a model against measured satellite values, relative to a climatology fitted on the training years.

A submission is a zarr store with dims (time, cell): every UTC day of the test years, the ERA5 land cells in their order
(cell_index), and its attribute day = "UTC".  Variables (absent = skill 0), as means over the UTC day:
  soil_moisture [m3 m-3] surface layer; snow_cover [%] of the cell; water_storage [mm] all water on and in the land (snow, canopy,
  soil, groundwater, rivers and lakes if modelled), any constant offset; runoff [mm d-1] all water leaving the cell to rivers, surface and below; swe [mm] snow water equivalent, cell mean; lai [m2 m-2]; fpar [1]; sif [mW m-2 sr-1 nm-1] at 740 nm;
  sw_up, sw_down, lw_up, net_radiation [W m-2], net positive downward;
  lst_1030, lst_1330, lst_2230, lst_0130 [K]: radiometric surface temperature at that local solar time (UTC + longitude / 15 h)
  within the UTC day.
A missing value at a scored cell and day is an error, never skipped; so is, on any day that is
compared, a value outside LIMITS at any cell, and an albedo outside 0 .. 1 at a scored one.

What is compared, per target (TARGETS): the model is averaged over the days a measurement stands for.  Soil moisture: the
days D-1 and D (a file holds noon to noon UTC).  Leaf area, FPAR: the days of the 8-day composites behind the
14-day value, equally weighted (the product pools their good pixels, whose number differs).  Albedo: reflected over incoming
shortwave of the 16-day retrieval window, against the mean of white-sky and black-sky albedo.  SIF (day-length corrected):
the 8-day period.  Radiation: the model's land cells averaged to the 1-degree cells of CERES.  Water storage: averaged
over the days of a GRACE solution and the land of a mascon.  Runoff: averaged over the land cells of a river basin and those days of
the month on which the gauge has a value that is not an estimate; no routing.  Snow water and soil moisture stations: the cell that
holds the station, on its local date; the stations report soil moisture at 5 cm in unfrozen soil only.
Groups: new_time = cells trained on, both = held-out cells, test years only.  Buffer, ice and, outside the held-out
regions, cells beside held-out towers are not scored; a 1-degree cell counts if all its land cells have one code and land
covers at least MIN_LAND of it; a mascon likewise with MIN_MASCON, and at most MAX_GLACIER of its land under glaciers; a basin as a mascon, and the basins of a box of BOX degrees weigh together at most as much as its land.
Skill per cell = 1 - rmse / rmse of the climatology on the same days (soil moisture, water storage: each error series minus its mean, because
layers and levels differ; the bias of soil moisture is reported).  Then the median over cells weighted by land area, the mean over HEADLINE's targets of
a unit, its units, and the three groups of variables.
Water storage only: mascons where the climatology errs by less than the product's own uncertainty are not scored; ceiling = 1 - uncertainty /
rmse of the climatology, about what a perfect model would reach; skill_detrended = the skill without the linear trend of each error series.
anom_corr: correlation of the differences from the climatology; 0 for a model whose differences vary less than FLAT times
the measured ones, as at the towers.  Runoff also: kge, the Kling-Gupta efficiency of the months scored, and kge_clim, that of the climatology.
Climatology: mean, annual and semi-annual harmonics per cell, fitted on its training years.  Where a cell is not trained on or has too
few values: one regression on all training values of its Koppen class (of all
cells if fewer than MIN_CLASS cells of the class have their own fit, or without a class), the south shifted by half a year.  Clipped to the range of
the values it was fitted on.  SIF has no training years: each year against a fit of the cell's other two, a retrospective
reference.

Snowmelt timing at the snow stations, in summary.csv beside the skill and never in the headline: half_melt and melt_out are the days on
which the snow has fallen to the share MELT of its own peak and stays there for the next BELOW measured days; between two
measured days the middle counts.  Water years (October to July) inside the test years, measured on MIN_YEAR of the days, with a
measured peak of MIN_PEAK mm; the model is read on the measured days.  Per station with MIN_MELTS such years: _mae and _bias in
days (positive = model late) over the years in which the model has a date, _failed = share of years in which it has none (no
snow, less than a tenth of the measured peak, or no end of it).  _clim: the same for the climatology.

Late test (--late): the stations of LATE in 2021-2023, for a submission that covers those years instead.  Same rules and the same
climatology of 2000-2014, at least MIN_LATE days; shown beside the headline, never part of it.

Run (Slurm): score_grid.py fit --out CLIMATOLOGY [--targets ...] | score_grid.py score MODEL.zarr --climatology CLIMATOLOGY --out DIR [--late]
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from typing import NamedTuple

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from legoesm import constants

_REPO = pathlib.Path(__file__).resolve().parents[3]
for _p in ("scripts/data/landbench", "scripts/data/landbench/download", "scripts/validate/landbench"):
    sys.path.insert(0, str(_REPO / _p))
import build_tower_store as bt  # noqa: E402
import earthdata as ed  # noqa: E402
import make_grid_split as gs  # noqa: E402
import modis_lai as ml  # noqa: E402
from score_towers import FLAT, harmonics  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
DOCS = _REPO / "docs/landbench"


class Target(NamedTuple):
    store: str
    arrays: tuple          # their mean is the target, unless net
    model: tuple           # variables of the submission
    window: tuple = (0, 0)  # days before and after the time stamp that the value stands for (LAI, FPAR: composites(); SIF, water storage: the store's periods)
    min_n: int = 60        # scored values per cell, in at least two years; also for a cell's own climatology
    share: float = 0.0     # smallest part of the largest number of pixels the cell reached in the training years
    count: int = 1         # smallest number of pixels
    floor: float = 0.0     # smallest rmse of the climatology for a cell to be scored
    demean: bool = False


_LST, _SNOW = ("raw/modis_cmg/{}11C1.zarr", "LST_{}_CMG"), ("raw/modis_cmg/{}10C1.zarr", ("Day_CMG_Snow_Cover",), ("snow_cover",))
_CERES, _LAI = "raw/ceres_syn1deg_day.zarr", "raw/modis_lai/MOD15A2H.zarr"
_GRACE, _SNOTEL, _SOIL = "targets/water_storage_grace.zarr", "targets/swe_snotel.zarr", "targets/soil_moisture_stations.zarr"
_RIVER = "targets/runoff_rivers.zarr"
PERIODS = ("sif", "water_storage", "runoff")  # their stores say which days a value stands for
NET = ("adj_all_sw_dn", "adj_all_sw_up", "adj_all_lw_dn", "adj_all_lw_up")
TARGETS = {
    "soil_moisture": Target("targets/soil_moisture_cci.zarr", ("sm",), ("soil_moisture",), (-1, 0), demean=True),
    **{f"snow_{k}": Target(_SNOW[0].format(p), *_SNOW[1:], share=0.5, floor=1.0) for k, p in (("terra", "MOD"), ("aqua", "MYD"))},
    **{v: Target(_LST[0].format(p), (_LST[1].format(n),), (v,), share=0.5)
       for v, p, n in (("lst_1030", "MOD", "Day"), ("lst_2230", "MOD", "Night"), ("lst_1330", "MYD", "Day"), ("lst_0130", "MYD", "Night"))},
    "albedo": Target("raw/modis_cmg/MCD43C3.zarr", ("Albedo_WSA_shortwave", "Albedo_BSA_shortwave"), ("sw_up", "sw_down"), (-8, 7), 24, 0.5),
    "sw_up": Target(_CERES, ("adj_all_sw_up",), ("sw_up",)),
    "lw_up": Target(_CERES, ("adj_all_lw_up",), ("lw_up",)),
    "net_radiation": Target(_CERES, NET, ("net_radiation",)),
    "lai": Target(_LAI, ("Lai_500m",), ("lai",), min_n=24, share=0.25),    # a period holds one or two composites, each counted
    "fpar": Target(_LAI, ("Fpar_500m",), ("fpar",), min_n=24, share=0.25),
    "sif": Target("raw/tropomi_sif/TROPOMI_SIF_caltech.zarr", ("dcSIF",), ("sif",), min_n=30, count=6),
    "water_storage": Target(_GRACE, ("tws",), ("water_storage",), min_n=48, demean=True),
    "swe_stations": Target(_SNOTEL, ("swe",), ("swe",), min_n=730, floor=10.0),
    "soil_stations": Target(_SOIL, ("sm",), ("soil_moisture",), min_n=730, floor=0.01, demean=True),
    "runoff": Target(_RIVER, ("runoff",), ("runoff",), min_n=36, floor=0.05),
}
HEADLINE = {"water": {"soil_moisture": ("soil_moisture", "soil_stations"), "snow": ("snow_terra", "snow_aqua", "swe_stations"), "storage": ("water_storage",), "runoff": ("runoff",)},
            "energy": {"radiation": ("sw_up", "lw_up", "net_radiation"), "albedo": ("albedo",),
                       "surface_temperature": ("lst_1030", "lst_1330", "lst_2230", "lst_0130")},
            "vegetation": {"canopy": ("lai", "fpar"), "sif": ("sif",)}}
UNITS = {"soil_moisture": "m3 m-3", "water_storage": "mm", "runoff": "mm d-1", "swe": "mm", "snow_cover": "%", "lai": "m2 m-2", "fpar": "1", "sif": "mW m-2 sr-1 nm-1",
         **dict.fromkeys(("sw_up", "sw_down", "lw_up", "net_radiation"), "W m-2"), **dict.fromkeys(("lst_1030", "lst_1330", "lst_2230", "lst_0130"), "K")}
# No daily mean on Earth lies outside: catches wrong units, and values so large that sums of squares lose their meaning.
LIMITS = {"soil_moisture": (0, 1), "water_storage": (-1e5, 1e5), "runoff": (-50, 2000), "swe": (0, 1e5), "snow_cover": (0, 100), "lai": (0, 20), "fpar": (0, 1), "sif": (-10, 20), "sw_up": (0, 700), "sw_down": (0, 700),
          "lw_up": (30, 1000), "net_radiation": (-500, 700), **dict.fromkeys(("lst_1030", "lst_1330", "lst_2230", "lst_0130"), (150, 400))}
GROUPS = {"new_time": 0, "both": gs.HELD_OUT}
MIN_LAND = 0.9      # land part of a scored 1-degree cell
MIN_MASCON = 0.8    # and of a scored mascon
MAX_GLACIER = 0.01  # glacier share of its land
BOX = 5             # degrees: the basins of a box weigh at most as much as its land
MIN_CLASS = 30      # training cells with their own fit for a class climatology, else all training cells
MIN_OTHER = 20      # SIF: values in the other two years
MELT = {"half_melt": 0.5, "melt_out": 0.1}
MIN_YEAR, MIN_PEAK, MIN_MELTS, BELOW = 0.9, 50, 3, 5
LATE = ("swe_stations", "soil_stations")
MIN_LATE = 365      # scored days per station in the late test
NO_COMPOSITE = ("2000-02-10", "2001-06-18", "2001-06-26", "2016-02-18", "2022-10-16")  # 8-day LAI composites that do not exist (download records)
SOUTH = np.array([1, -1, -1, 1, 1])  # half a year later: the annual terms change sign


def test_years(late=False) -> list[int]:
    return json.loads((DOCS / "splits_v2.json").read_text())["late_test_years" if late else "test_years"]


@functools.lru_cache(1)
def land() -> dict:
    """The ERA5 land cells: cell_index, lat, land fraction, land area, code of the grid split, Koppen class."""
    cell, _ = ed.era5_land(f"{ROOT}/raw/era5_land_hourly.zarr")
    g = zarr.open_group(f"{ROOT}/grid_split_v1.zarr", mode="r")
    code = g["code"][:]
    want = json.loads((DOCS / "grid_split_v1.json").read_text())["code_sha256"]
    if not np.array_equal(g["cell_index"][:], cell) or hashlib.sha256(code.tobytes()).hexdigest() != want:
        raise ValueError("grid_split_v1.zarr is not the one of docs/landbench/grid_split_v1.json on these cells")
    f = zarr.open_group(f"{ROOT}/targets/land_fraction.zarr", mode="r")
    if not np.array_equal(f["cell_index"][:], cell):
        raise ValueError("land_fraction.zarr has other cells")
    lat = 90 - 0.25 * (cell // 1440)
    land = f["land_fraction"][:].astype(float)
    return {"cell": cell, "lat": lat, "land": land, "area": np.cos(np.deg2rad(lat)) * land, "code": code, "koppen": gs.climate(lat, 0.25 * (cell % 1440)).astype(str)}


@functools.lru_cache(1)
def one_degree(cell_1deg: tuple) -> dict:
    """1-degree cells: lat, land area, code (255 = not scored), Koppen class with the largest area, and the land cells inside: idx, w (by land area)."""
    from legoesm.grids.regridding import conservative_latlon_regrid_weights
    at = np.asarray(cell_1deg)
    r = conservative_latlon_regrid_weights(90 - 0.25 * np.arange(721), 0.25 * np.arange(1440), 89.5 - np.arange(180), -179.5 + np.arange(360))
    src, w = np.asarray(r.src_indices)[at], np.asarray(r.weights, np.float64)[at]
    lat = 89.5 - at // 360
    return coarse(src, w, lat, np.cos(np.deg2rad(lat)), MIN_LAND)


@functools.lru_cache(4)
def listed(store) -> dict:
    """The mascons of GRACE, the snow or the soil stations, whose stores list their ERA5 cells; as one_degree()."""
    g = zarr.open_group(f"{ROOT}/{store}", mode="r")
    m = coarse(g["land_cell"][:], g["weight"][:], g["lat"][:], g["area"][:] if store in (_GRACE, _RIVER) else 1.0, MIN_MASCON, by_land=False)
    if store in (_GRACE, _RIVER):
        m["code"][g["glacier"][:] > MAX_GLACIER] = 255
    if store == _RIVER:
        c, box = land(), lambda lat, lon: ((90 - lat) // BOX * 360 + lon % 360 // BOX).astype(int)
        size = np.bincount(box(c["lat"], 0.25 * (c["cell"] % 1440)), c["area"], minlength=180 // BOX * 360 + 360) * (0.25 * np.deg2rad(1) * constants.R_earth / 1000) ** 2
        m["area"] = g["area"][:]  # all of it drains to the gauge
        m["box"] = box(m["lat"], g["lon"][:])
        m["box_area"] = size[m["box"]]
    return m


def coarse(src, w, lat, area, least, by_land=True) -> dict:
    """Large cells made of the ERA5 cells src (large cell, part) with the area weights w (0: empty place); by_land: w is still to be multiplied by the land fraction."""
    c = land()
    where = np.full(721 * 1440, -1)
    where[c["cell"]] = np.arange(len(c["cell"]))
    idx = where[src]
    w = np.where(idx >= 0, w * (c["land"][idx] if by_land else 1), 0)
    share = w.sum(1)
    inside, code, kop = w > 0, c["code"][idx], c["koppen"][idx]
    first = code[np.arange(len(w)), inside.argmax(1)]
    same = (np.where(inside, code, first[:, None]) == first[:, None]).all(1)
    names, k = np.unique(kop, return_inverse=True)
    by = np.stack([np.where(k.reshape(kop.shape) == i, w, 0).sum(1) * (names[i] != "") for i in range(len(names))], 1)
    return {"lat": lat, "area": area * share, "code": np.where(same & (share >= least), first, 255), "koppen": names[by.argmax(1)],
            "idx": np.where(inside, idx, 0), "w": w / np.where(share > 0, share, 1)[:, None]}


def weights(c, use) -> np.ndarray:
    """Area of the cells c; stations in one land cell share its weight among those in use, so that neither an unused one nor test years count."""
    if "box" in c:  # basins, many of them inside one another where gauges are dense
        return c["area"] * np.minimum(1, c["box_area"] / np.maximum(np.bincount(c["box"], c["area"] * use, minlength=c["box"].max() + 1)[c["box"]], 1e-9))
    if "w" not in c or c["w"].shape[1] > 1:
        return c["area"]
    at = c["idx"][:, 0]
    return c["area"] / np.maximum(np.bincount(at[use], minlength=at.max() + 1)[at], 1)


def cells_of(store, cell_index) -> dict:
    return one_degree(tuple(cell_index.tolist())) if store == _CERES else listed(store) if store in (_GRACE, _SNOTEL, _SOIL, _RIVER) else land()


def composites(times) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """First and last day of the 8-day composites whose midpoints lie in the 14-day periods with the middle days times."""
    a = pd.DatetimeIndex([x for y in range(times[0].year - 1, times[-1].year + 2) for x in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="8D")])
    a = a[~a.isin(pd.DatetimeIndex(NO_COMPOSITE))]
    b = pd.DatetimeIndex([min(x + pd.Timedelta(days=7), pd.Timestamp(x.year, 12, 31)) for x in a])
    p, q = [ml.period_index(x) for x in a], (times - pd.Timestamp(ml.PERIOD[0])) // ml.STEP
    return a[np.searchsorted(p, q)], b[np.searchsorted(p, q, "right") - 1]  # last < first: no composite at all


class Obs:
    """The measured values of one target: day (time stamp), first, last (days they stand for), read(k), and their cells."""

    def __init__(self, name):
        self.t, self.name = TARGETS[name], name
        g = zarr.open_group(f"{ROOT}/{self.t.store}", mode="r")
        status = g["day_status"][:] if "day_status" in g else np.ones(g["time"].shape[0])
        if (status == 0).any() or not np.isin(status, (1, 2)).all():  # 2: the product has no such day
            raise ValueError(f"{self.t.store}: {int((status == 0).sum())} days not written, status codes {np.unique(status)}")
        self.at = np.flatnonzero(status == 1)
        time = ed.store_times(g)
        if not (np.diff(time) > pd.Timedelta(0)).all():
            raise ValueError(f"{self.t.store}: days out of order or twice")
        a, b = (pd.Timedelta(days=x) for x in self.t.window)
        first, last = time + a, time + b
        if self.t.store == _LAI:
            first, last = composites(time)
        if name in PERIODS:
            end = pd.DatetimeIndex(xr.decode_cf(xr.Dataset({"e": ("time", g["period_end"][:], dict(g["period_end"].attrs))})).e.values)
            last = end - pd.Timedelta(days=1)  # the end is the first day after the period
        if name in ("water_storage", "runoff"):
            first = pd.DatetimeIndex(xr.decode_cf(xr.Dataset({"e": ("time", g["period_start"][:], dict(g["period_start"].attrs))})).e.values)
        self.day, self.first, self.last = (x[self.at] for x in (time, first, last))
        if name == "runoff":
            self.valid = pd.DataFrame(g["valid"][:] == 1, pd.DatetimeIndex(xr.decode_cf(xr.Dataset({"d": ("day", g["day"][:], dict(g["day"].attrs))})).d.values))
            self.valid = self.valid.reindex(pd.date_range(self.first[0], self.last[-1]), fill_value=False)
            n = np.stack([self.valid.loc[a:b].values.sum(0) for a, b in zip(self.first, self.last)])
            if not np.array_equal(n, g["days"][:][self.at]) or (np.isfinite(g["runoff"][:][self.at]) & (n == 0)).any():
                raise ValueError(f"{self.t.store}: months without the days behind their value")
        if (self.last < self.first).any():
            raise ValueError(f"{self.t.store}: a value without days")
        self.cells = cells_of(self.t.store, g["cell_index"][:])
        if "w" not in self.cells and not np.array_equal(g["cell_index"][:], self.cells["cell"]):
            raise ValueError(f"{self.t.store}: other cells than the ERA5 land cells")
        self.arrays = [g[x] for x in self.t.arrays]
        self.counts = [g[x] for x in ([f"{x}_count" for x in self.t.arrays] if self.t.share else ["count"] if self.t.count > 1 else [])]

    def pixels(self, k) -> np.ndarray:
        return np.minimum.reduce([c[int(self.at[k])] for c in self.counts])

    def read(self, k, full) -> np.ndarray:
        """(cell,) values of sample k, NaN where not measured or seen by too few pixels (full: most in the training years)."""
        x = []
        for a in self.arrays:
            v = a[int(self.at[k])]
            bad = v == a.fill_value if v.dtype.kind in "iu" else ~(np.abs(v) < 1e30) | (v == a.fill_value)
            x.append(np.where(bad, np.nan, v * a.attrs.get("scale_factor", 1.0) + a.attrs.get("add_offset", 0.0)))
        y = x[0] - x[1] + x[2] - x[3] if self.t.arrays == NET else sum(x) / len(x)
        if self.counts:
            y[self.pixels(k) < (self.t.count if not self.t.share else np.where(full > 0, self.t.share * full, np.inf))] = np.nan
        return y

    def noise(self, k) -> np.ndarray:
        """(cell,) root mean square of the product's own uncertainty over the samples k (GRACE solutions have no gaps, the builder refuses them)."""
        return np.sqrt((zarr.open_group(f"{ROOT}/{self.t.store}", mode="r")["uncertainty"][:][self.at[k]].astype(float) ** 2).mean(0))

    def within(self, y0, y1) -> np.ndarray:
        """Samples whose days all lie in the years y0..y1."""
        return np.flatnonzero((self.first >= f"{y0}-01-01") & (self.last <= f"{y1}-12-31"))


def batches(k, n):
    return [k[i:i + n] for i in range(0, len(k), n)]


def threads(f, items) -> np.ndarray:
    with ThreadPoolExecutor(8) as ex:
        return np.stack(list(ex.map(f, items)))


def solve(xx, xy, use) -> np.ndarray:
    """(cell, 5) least-squares coefficients from the sums x x' (25, cell) and x y (5, cell); NaN where not use."""
    c = np.full((xx.shape[1], 5), np.nan)
    c[use] = np.linalg.solve(xx.T[use].reshape(-1, 5, 5), xy.T[use][..., None])[..., 0]
    return c


def fit(name, out) -> None:
    """Coefficients of the climatology of one target: coef (set, cell, 5), lo and hi (set, cell); set = scored year for SIF."""
    o, test = Obs(name), test_years()
    n_cell, sif = len(o.cells["lat"]), name == "sif"
    k = o.within(1900, test[-1] if sif else test[0] - 1)
    full = np.zeros(n_cell)
    if o.t.share:
        for b in batches(k, 64):
            full = np.maximum(full, threads(o.pixels, b).max(0))
    years = np.unique(o.day[k].year)
    xx, xy = np.zeros((len(years), 25, n_cell)), np.zeros((len(years), 5, n_cell))
    lo, hi = np.full((len(years), n_cell), np.inf), np.full((len(years), n_cell), -np.inf)
    for j, y in enumerate(years):
        for b in batches(k[o.day[k].year == y], 64):
            v, x = threads(lambda i: o.read(i, full), b), harmonics(o.day[b])
            ok = np.isfinite(v)
            xx[j] += (x[:, :, None] * x[:, None, :]).reshape(len(b), 25).T @ ok
            xy[j] += x.T @ np.where(ok, v, 0)
            lo[j], hi[j] = np.minimum(lo[j], np.where(ok, v, np.inf).min(0)), np.maximum(hi[j], np.where(ok, v, -np.inf).max(0))
    n = xx[:, 0]  # values per year and cell
    if sif:
        rest = [np.arange(len(years)) != j for j in range(len(years))]
        use = [(n[r].sum(0) >= MIN_OTHER) & (n[r] > 0).all(0) for r in rest]
        coef = np.stack([solve(xx[r].sum(0), xy[r].sum(0), u) for r, u in zip(rest, use)])
        lo, hi, own = np.stack([lo[r].min(0) for r in rest]), np.stack([hi[r].max(0) for r in rest]), np.stack(use)
    else:
        xx, xy, lo, hi = xx.sum(0), xy.sum(0), lo.min(0), hi.max(0)
        trained = o.cells["code"] == GROUPS["new_time"]
        own = trained & (n.sum(0) >= o.t.min_n) & ((n > 0).sum(0) >= 2)
        coef = solve(xx, xy, own)
        s = np.where(o.cells["lat"][None] < 0, SOUTH[:, None], 1)  # (5, cell): the south in northern phase
        w = weights(o.cells, trained & (n.sum(0) > 0))
        gx, gy = xx * (s[:, None] * s[None]).reshape(25, -1) * w, xy * s * w
        for c in np.unique(o.cells["koppen"]):
            here = o.cells["koppen"] == c
            pool = trained & (n.sum(0) > 0) & (here if c and (own & here).sum() >= MIN_CLASS else True)
            m = np.linalg.solve(gx[:, pool].sum(1).reshape(5, 5), gy[:, pool].sum(1))
            fill = here & ~own
            coef[fill], lo[fill], hi[fill] = (m[:, None] * s[:, fill]).T, lo[pool].min(), hi[pool].max()
        coef, lo, hi, own, years = coef[None], lo[None], hi[None], own[None], np.zeros(0, int)
    np.savez(pathlib.Path(out) / f"{name}.npz", coef=coef, lo=lo, hi=hi, own=own, full=full, years=years, fitted_on=json.dumps(fitted_on(name)))
    print(name, "samples", len(k), "| cells with their own fit", int(own.any(0).sum()), "of", n_cell, flush=True)


def fitted_on(name) -> dict:
    """What the climatology depends on; a value changed in place, without a new store, is not noticed."""
    g = zarr.open_group(f"{ROOT}/{TARGETS[name].store}", mode="r")
    c = cells_of(TARGETS[name].store, g["cell_index"][:])
    axes = [g[k][:].tobytes() for k in ("time", "cell_index", "day_status", "period_start", "period_end") if k in g] + [c[k].tobytes() for k in ("area", "box", "box_area") if k in c] + ["|".join(c["koppen"]).encode(), c["code"].tobytes()]
    axes = hashlib.sha256(b"".join(axes) + "".join(map(inspect.getsource, (composites, Obs, solve, weights, fit))).encode()).hexdigest()
    return {"root": ROOT, "store": TARGETS[name].store, "created": str(g.attrs.get("created_utc", "")), "axes": axes, "rule": str(TARGETS[name]),
            "test_years": test_years(), "limits": [MIN_LAND, MIN_MASCON, MAX_GLACIER, MIN_CLASS, MIN_OTHER, *NO_COMPOSITE]}


class Climatology:
    def __init__(self, path, name):
        with np.load(pathlib.Path(path) / f"{name}.npz") as f:
            self.coef, self.lo, self.hi, self.full, self.years, on = (f[k] for k in ("coef", "lo", "hi", "full", "years", "fitted_on"))
        if json.loads(str(on)) != fitted_on(name):
            raise ValueError(f"{path}: {name} was fitted for another store, split or rule")

    def __call__(self, days) -> np.ndarray:
        """(day, cell)"""
        j = np.searchsorted(self.years, days.year) if len(self.years) else np.zeros(len(days), int)
        x = harmonics(days)
        return np.stack([np.clip(self.coef[i] @ d, self.lo[i], self.hi[i]) for i, d in zip(j, x)])


class Model:
    """Window means of a submission on the cells of a target."""

    def __init__(self, path, obs, late=False):
        g, self.o, y = xr.open_zarr(path, chunks=None), obs, test_years(late)
        self.days = pd.date_range(f"{y[0]}-01-01", f"{y[-1]}-12-31")
        self.vars = {v: g[v] for v in obs.t.model}
        for v, a in self.vars.items():
            if a.attrs.get("units") != UNITS[v] or a.dims != ("time", "cell") or a.shape != (len(self.days), len(land()["cell"])):
                raise ValueError(f"{path} {v}: units {a.attrs.get('units')!r}, dimensions {dict(a.sizes)}; expected {UNITS[v]!r}, (day, land cell)")

    def days_of(self, v, i, j) -> np.ndarray:
        x, (lo, hi) = self.vars[v][i:j].values.astype(np.float64), LIMITS[v]
        slack = 1e-3 * min(hi - lo, 1e3)
        if (bad := (x < lo - slack) | (x > hi + slack)).any():
            raise ValueError(f"{v}: {int(bad.sum())} values outside {lo} .. {hi} {UNITS[v]} between {self.days[i].date()} and {self.days[j - 1].date()}, such as {x[bad][0]}")
        return x

    def __call__(self, k) -> np.ndarray:
        a, b = (self.days.get_indexer(x[k]) for x in (self.o.first, self.o.last))
        x = [self.days_of(v, int(a.min()), int(b.max()) + 1) for v in self.vars]
        if self.o.name == "runoff":  # each basin over its own measured days
            c, ok = self.o.cells, self.o.valid.loc[self.days[a.min()]:self.days[b.max()]].values
            d = np.stack([np.where(c["w"] > 0, y[c["idx"]] * c["w"], 0).sum(1) for y in x[0]])
            return np.stack([np.where(ok[i:j], d[i:j], 0).sum(0) / np.maximum(ok[i:j].sum(0), 1) for i, j in zip(a - a.min(), b - a.min() + 1)])
        x = [np.stack([v[i - a.min():j - a.min() + 1].mean(0) for i, j in zip(a, b)]) for v in x]
        if self.o.name == "albedo":
            (up, down), slack = x, 1e-3
            ok = (down > 0) & (up >= -slack * down) & (up <= (1 + slack) * down)
            x = [np.where(ok, up / np.where(ok, down, 1), np.nan)]
        if "w" in (c := self.o.cells):
            return np.stack([np.where(c["w"] > 0, d[c["idx"]] * c["w"], 0).sum(1) for d in x[0]])
        return x[0]


def melt_day(t, z, left, floor=0.0) -> float:
    """Day on which z falls to the share left of its peak and stays there for the next BELOW values; NaN if never, or without a peak of at least floor."""
    p = int(np.argmax(z))
    low = z <= left * z[p] * (1 + 1e-6)  # gauges report in steps of 0.1 inch: exactly a tenth of the peak is common, and float32 and float64 must agree on it
    stays = [i for i in range(p + 1, len(z) - BELOW) if low[i:i + BELOW + 1].all()]
    return (t[stays[0] - 1] + t[stays[0]]) / 2 if stays and z[p] > 0 and z[p] >= floor * (1 - 1e-6) else np.nan


def melt_scores(o, model, clim, use, years) -> dict:
    """Snowmelt timing (see the top): score -> (cell,); model and clim: samples k, days -> (sample, cell)."""
    rows = []
    for y in years[1:]:
        season = pd.date_range(f"{y - 1}-10-01", f"{y}-07-31")
        k = np.flatnonzero(o.day.isin(season))
        z = threads(lambda i: o.read(i, 0), k)
        x, c, t = np.concatenate([model(b) for b in batches(k, 64)]), clim(o.day[k]), (o.day[k] - season[0]).days.values
        ok = np.isfinite(z)
        for j in np.flatnonzero(use & (ok.sum(0) >= MIN_YEAR * len(season)) & (np.where(ok, z, 0).max(0) >= MIN_PEAK)):
            i, peak = ok[:, j], z[ok[:, j], j].max()
            for name, left in MELT.items():
                if np.isfinite(a := melt_day(t[i], z[i, j], left)):
                    rows += [(j, f"{name}_{{}}{who}", melt_day(t[i], v[i, j], left, 0.1 * peak) - a) for who, v in (("", x), ("_clim", c))]
    out = {}
    for (name, j), e in pd.DataFrame(rows, columns=["cell", "name", "error"]).groupby(["name", "cell"]).error:
        if len(e) >= MIN_MELTS:
            for s, v in (("mae", e.abs().mean()), ("bias", e.mean()), ("failed", e.isna().mean())):
                out.setdefault(name.format(s), np.full(len(use), np.nan))[j] = v
    return out


def kge(y, x) -> np.ndarray:
    """(cell,) Kling-Gupta efficiency of x (sample, cell) against y, over the samples where y is finite; NaN for a constant y or a mean y of 0; a constant x has correlation 0."""
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        y, x = np.asarray(y, float), np.where(np.isfinite(y), np.asarray(x, float), np.nan)
        my, mx, sy, sx = np.nanmean(y, 0), np.nanmean(x, 0), np.nanstd(y, 0), np.nanstd(x, 0)
        flat_y, flat_x = (np.nanmax(z, 0) - np.nanmin(z, 0) <= 1e-12 * np.nanmax(np.abs(z), 0) for z in (y, x))  # rounding gives a constant some spread
        sy = np.where(flat_y, 0, sy)
        r = np.where(flat_x, 0, np.nanmean((y - my) * (x - mx), 0) / (sy * sx))
        k = 1 - np.sqrt((r - 1) ** 2 + (sx / sy - 1) ** 2 + (mx / my - 1) ** 2)
    return np.where(np.isfinite(k), k, np.nan)


def score_target(args) -> dict:
    """Per-cell scores of one target: n, bias, rmse, rmse_clim, skill (NaN where not scored) and anom_corr; water storage: ceiling, skill_detrended."""
    name, model, climatology, *late = args
    o, clim = Obs(name), Climatology(climatology, name)
    m, test, use = Model(model, o, *late), test_years(*late), np.isin(o.cells["code"], list(GROUPS.values()))
    k = o.within(test[0], test[-1])
    s, n, lost, kept = np.zeros((12, len(use))), np.zeros((len(test), len(use))), np.zeros(len(use), int), []
    for b in batches(k, max(1, 64 // int((o.last - o.first).days.max() + 1))):
        y, c, x = threads(lambda i: o.read(i, clim.full), b), clim(o.day[b]), m(b)
        ok = np.isfinite(y) & np.isfinite(c) & use
        lost += (ok & ~np.isfinite(x)).sum(0)
        x = np.where(np.isfinite(x), x, 0)
        if name == "runoff":
            kept.append((np.where(ok, y, np.nan), x, c))
        e, r, p, q, t = (np.where(ok, z, 0) for z in (x - y, c - y, y - c, x - c, ((o.day[b] - o.day[k[0]]) / pd.Timedelta(days=365.25)).values[:, None]))
        s += np.stack([z.sum(0) for z in (e, e * e, r, r * r, q, p * q, p * p, q * q, t, t * t, t * e, t * r)])
        for i, yr in enumerate(test):
            n[i] += ok[o.day[b].year == yr].sum(0)
    total = n.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e, ee, r, rr, q, pq, pp, qq, t, tt, te, tr = s / total
        p = -r  # y - c
        mse, ref = (ee - e ** 2, rr - r ** 2) if o.t.demean else (ee, rr)
        rmse, base = np.sqrt(np.maximum(mse, 0)), np.sqrt(np.maximum(ref, 0))
        vp, vq = pp - p ** 2, qq - q ** 2  # variances of the measured and the model's anomalies
        corr = np.where(vp <= 1e-9 * pp, np.nan, np.where(vq <= FLAT ** 2 * vp, 0.0, (pq - p * q) / np.sqrt(vp * vq)))
        noise = o.noise(k) if name == "water_storage" else np.zeros(len(use))
        free = [np.sqrt(np.maximum(v - (tz - t * z) ** 2 / (tt - t ** 2), 0)) for v, tz, z in ((mse, te, e), (ref, tr, r))]  # rmse without the trend
    scored = (total >= (MIN_LATE if any(late) else o.t.min_n)) & ((n > 0).sum(0) >= 2) & (base > 0) & (base >= np.maximum(o.t.floor, noise))
    if (lost[scored] > 0).any():
        raise ValueError(f"{name}: no valid model value at {int(lost[scored].sum())} measured days of {int((lost[scored] > 0).sum())} scored cells, first cell {np.flatnonzero(scored & (lost > 0))[0]}")
    if not np.isfinite(rmse[scored]).all():
        raise ValueError(f"{name}: errors too large to square at {int((~np.isfinite(rmse[scored])).sum())} cells")
    if empty := [g for g, c in GROUPS.items() if not (scored & (o.cells["code"] == c)).any()]:
        raise ValueError(f"{name}: no scored cell in {empty}")
    f = {"bias": e, "rmse": rmse, "rmse_clim": base, "skill": 1 - rmse / np.where(base > 0, base, 1), "anom_corr": corr}
    if name == "water_storage":
        f |= {"bias": np.full(len(use), np.nan), "ceiling": 1 - noise / np.where(base > 0, base, 1), "skill_detrended": 1 - free[0] / np.where(free[1] > 0, free[1], np.nan)}
    if name == "runoff":
        y, x, c = (np.concatenate(z) for z in zip(*kept))
        f |= {"kge": kge(y, x), "kge_clim": kge(y, c)}
    if name == "swe_stations":
        f |= melt_scores(o, m, clim, scored, test)
    f = {a: np.where(scored, b, np.nan) for a, b in f.items()}
    fewer = {f"area_{a}": weights(o.cells, np.isfinite(b)) for a, b in f.items() if not np.isfinite(b[scored]).all()}  # a score that some stations lack: the others share the cell
    return {"n": total, "code": o.cells["code"], "lat": o.cells["lat"], "area": weights(o.cells, scored), **fewer, **f}


def quantiles(x, w, q=(0.25, 0.5, 0.75)) -> np.ndarray:
    """Weighted quantiles: the smallest x at which the weights up to it reach the share q (three thirds count as one)."""
    i = np.argsort(x, kind="stable")
    c = np.cumsum(w[i])
    return x[i][np.minimum(np.searchsorted(c, np.asarray(q) * c[-1] * (1 - 1e-12)), len(x) - 1)]


def summary(cells: dict) -> pd.DataFrame:
    rows = []
    for name, r in cells.items():
        for g, code in GROUPS.items():
            for s in (x for x in ("skill", "rmse", "rmse_clim", "bias", "anom_corr", "ceiling", "skill_detrended", "kge", "kge_clim", *(x for x in r if x.startswith(tuple(MELT)))) if x in r):
                ok = (r["code"] == code) & np.isfinite(r[s])
                if ok.any():
                    rows.append((g, name, s, int(ok.sum()), *quantiles(r[s][ok], r.get(f"area_{s}", r["area"])[ok])))
    return pd.DataFrame(rows, columns=["group", "target", "score", "cells", "25%", "50%", "75%"])


def headline(table) -> pd.DataFrame:
    """Median skill per target, means per unit, per group of variables, and "all"; not submitted = 0."""
    skill = table[table.score == "skill"].pivot(index="target", columns="group", values="50%").reindex(index=list(TARGETS), columns=list(GROUPS)).fillna(0.0)
    out = {}
    for g, units in HEADLINE.items():
        u = {k: skill.loc[list(v)].mean() for k, v in units.items()}
        out |= {f"{g}/{k}": v for k, v in u.items()} | {g: pd.concat(u, axis=1).mean(axis=1)}
    out["all"] = pd.concat([out[g] for g in HEADLINE], axis=1).mean(axis=1)
    t = pd.concat([skill, pd.DataFrame(out).T])
    t["overall"] = t.mean(axis=1)
    return t.rename_axis("skill")


def pool():
    return ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), mp_context=get_context("spawn"))


def score(model, climatology, out, late=False) -> pd.DataFrame:
    g, out, y = xr.open_zarr(model, chunks=None), pathlib.Path(out), test_years(late)
    if g.attrs.get("day") != "UTC" or not g.indexes["time"].equals(pd.date_range(f"{y[0]}-01-01", f"{y[-1]}-12-31")):
        raise ValueError(f"{model}: needs every UTC day of {y[0]}-{y[-1]} and the attribute day = 'UTC'")
    if g["cell_index"].dims != ("cell",) or not np.array_equal(g["cell_index"].values, land()["cell"]):
        raise ValueError(f"{model}: cell_index along the dimension cell must be the ERA5 land cells in their order")
    names = [k for k, t in TARGETS.items() if all(v in g for v in t.model) and (k in LATE or not late)]
    if not names:
        raise ValueError(f"{model}: none of {sorted({v for k in LATE for v in TARGETS[k].model}) if late else list(UNITS)}")
    with pool() as ex:
        cells = dict(zip(names, ex.map(score_target, [(k, model, climatology, late) for k in names])))
    table = summary(cells)
    head = table[table.score == "skill"].pivot(index="target", columns="group", values="50%") if late else headline(table)
    run = json.dumps({"model": str(model), "climatology": str(climatology), "targets": names, "test_years": y, "git_sha": bt._git_sha()}, indent=1)
    out.mkdir(parents=True)
    for k, r in cells.items():
        np.savez_compressed(out / f"{k}.npz", **r)
    table.to_csv(out / "summary.csv", index=False, float_format="%.5g")
    head.to_csv(out / ("late_test.csv" if late else "headline.csv"), float_format="%.4f")
    (out / "run.json").write_text(run + "\n")
    return head


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("fit")
    q.add_argument("--out", required=True)
    q.add_argument("--targets", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    q = sub.add_parser("score")
    q.add_argument("model")
    q.add_argument("--climatology", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--late", action="store_true", help="the stations in the late test years, beside the headline")
    a = p.parse_args(argv)
    if a.cmd == "fit":
        pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
        for k in a.targets:
            fit(k, a.out)
    else:
        print(score(a.model, a.climatology, a.out, a.late).round(3).to_string())


if __name__ == "__main__":
    main()
