"""LandBench tower forcing: continuous 30-min meteorology 2000-2023 at every flux tower, measured where possible.

Per variable and step `<var>_flag`: 0 measured; 1 ERA5 with a site correction; 2 ERA5 as is, or gridded rain.
Measured = FLUXNET QC == 0 (TA, VPD, SW_IN, LW_IN), or the raw column inside RANGE (PA, WS, P have no quality flag).
Release choice per site-year and variable, units and time axis are those of towers_hh.zarr (local standard time, stamp =
interval start).  Hourly sites: both half-hours carry the hourly value, rain is halved.

Gaps: ERA5 at the nearest land cell.  TA, VPD, PA, WS are interpolated to the step centre; radiation is the hourly mean
(ERA5 label = interval END), shortwave split inside the hour by the site's potential radiation; rain is the corrected
gridded rain (forcing_precip), halved.  Site correction per calendar month, fitted on the measured steps: additive for TA,
LW_IN, PA, ratio of sums for SW_IN, VPD, WS; pooled over the year when a month has < MIN_FIT measured steps, none when the
site has < MIN_FIT in total.  Filled VPD never exceeds saturation at the step's final TA (held-out RMSE over 415 towers,
99th percentile: 6.7 hPa without the limit, 6.1 with it).  Up to 14 h at either end of the record lie outside ERA5 (UTC) and repeat the neighbouring day.
Forcing stays at the tower's sensor height.  Flux files' own *_ERA columns are not used (worse on held-out years, and the
AmeriFlux ones look shifted in time).  Votes 2026-12-25, author / codex / GLM unanimous.

`sites` needs coordinates: towers_hh.zarr, else AmeriFlux site list, else the Euroflux list; towers without any are left
out.  The UTC offset is the one for which the file's SW_IN_POT matches solar geometry; that also checks the latitude.  A longitude
error would show as a clock shift of measured against ERA5 sunlight (check_tower_forcing.py).

Run: forcing_towers.py sites | era5 --part 0..7 | rain | init | fill --part 0..N-1 --parts N
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import zarr

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import build_tower_store as bt  # noqa: E402
import forcing_precip as fp  # noqa: E402

TOWERS = f"{fp.ROOT}/towers_hh.zarr"
STORE = f"{fp.ROOT}/forcing/towers_met_hh.zarr"
SITES_CSV = _HERE.parents[2] / "docs/landbench/tower_sites.csv"
AMERIFLUX = f"{fp.ROOT}/raw/ameriflux_sites/site_display_2026-12-25.json"
EUROFLUX = "/burg-archive/glab/projects/canopy_scale_Vcmax25/data/Euroflux_SitesList.csv"
ERA5_VARS = ["2m_temperature", "2m_dewpoint_temperature", "surface_pressure", "10m_u_component_of_wind",
             "10m_v_component_of_wind", "surface_solar_radiation_downwards", "surface_thermal_radiation_downwards"]
# name: (FLUXNET column, QC column, correction, units)
MET = {"TA": ("TA_F_MDS", "TA_F_MDS_QC", "add", "degC"), "VPD": ("VPD_F_MDS", "VPD_F_MDS_QC", "ratio", "hPa"),
       "SW_IN": ("SW_IN_F_MDS", "SW_IN_F_MDS_QC", "ratio", "W m-2"), "LW_IN": ("LW_IN_F_MDS", "LW_IN_F_MDS_QC", "add", "W m-2"),
       "PA": ("PA", None, "add", "kPa"), "WS": ("WS", None, "ratio", "m s-1"), "P": ("P", None, None, "mm per 30 min")}
RANGE = {"PA": (40.0, 110.0), "WS": (0.0, 60.0), "P": (0.0, 100.0)}
MEASURED, CORRECTED, RAW, UNWRITTEN = 0, 1, 2, 255
MIN_FIT = 300       # measured half-hours needed to fit a correction
# Largest accepted RMS(SW_IN_POT - geometry) / mean(SW_IN_POT).  Measured on 453 towers: 0.067 .. 0.115 at the listed
# coordinates (circular orbit, no equation of time), median 0.18 with the latitude 5 deg off.
MAX_POT_MISFIT = 0.12
TIME_CHUNK = bt.TIME_CHUNK


# --- sites -----------------------------------------------------------------------------------------------------------
def utc_offset(pot, time, lat, lon) -> tuple[float, float]:
    """(UTC offset [h] of the stamps, relative RMS misfit) for which potential radiation matches solar geometry best.
    pot: SW_IN_POT at interval starts `time` (30-min axis; NaN allowed)."""
    from legoesm import constants
    from legoesm.core.solar import cos_zenith_angle
    k = np.flatnonzero(np.isfinite(pot))
    k = k[: 48 * 730][::7]  # up to two years, every 3.5 h
    doy, hour = time.dayofyear.values[k], time.hour.values[k] + time.minute.values[k] / 60
    half = np.where(np.isfinite(pot[np.minimum(k | 1, len(pot) - 1)]), 0.25, 0.5)  # centre of a 30- or 60-min interval
    off = np.arange(-12, 14.5, 0.5)
    cz = np.asarray(cos_zenith_angle(np.deg2rad(lat), np.deg2rad(lon), doy, hour + half - off[:, None]))
    mis = np.sqrt(np.mean((constants.S_0 * np.maximum(cz, 0) - pot[k]) ** 2, 1)) / np.mean(pot[k])
    if not mis.min() <= MAX_POT_MISFIT:  # NaN (no potential radiation at all) is a failure too
        raise ValueError(f"SW_IN_POT does not match lat {lat} lon {lon} at any UTC offset (misfit {mis.min():.3f})")
    return float(off[mis.argmin()]), float(mis.min())


def nearest_cell(lat, lon, cell_lat, cell_lon) -> tuple[np.ndarray, np.ndarray]:
    """(index of the nearest cell, distance [km]) of every point."""
    from legoesm import constants

    def xyz(a, b):
        a, b = np.deg2rad(np.asarray(a, float)), np.deg2rad(np.asarray(b, float))
        return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)
    s, c = xyz(lat, lon), xyz(cell_lat, cell_lon)
    i = np.array([np.argmax(c @ v) for v in s])
    return i, constants.R_earth / 1000 * 2 * np.arcsin(np.linalg.norm(s - c[i], axis=1) / 2)


def make_sites(out=SITES_CSV) -> pd.DataFrame:
    import xarray as xr
    t = xr.open_zarr(TOWERS)
    af = {d["SITE_ID"]: d["GRP_LOCATION"] for d in json.loads(pathlib.Path(AMERIFLUX).read_text()) if d.get("GRP_LOCATION")}
    eu = pd.read_csv(EUROFLUX, encoding="utf-8-sig").rename(columns=str.strip)
    eu = {r["Site Code"].strip(): (r["Site Latitude"], r["Site Longitude"]) for _, r in eu.iterrows()}
    time, pot, rows = pd.DatetimeIndex(t.time.values), t.SW_IN_POT, []
    for i, s in enumerate(t.site.values.astype(str)):
        la, lo, src = float(t.lat[i]), float(t.lon[i]), "towers_hh"
        if not np.isfinite([la, lo]).all() and s in af:
            la, lo, src = float(af[s]["LOCATION_LAT"]), float(af[s]["LOCATION_LONG"]), "ameriflux"
        if not np.isfinite([la, lo]).all() and s in eu:
            la, lo, src = float(eu[s][0]), float(eu[s][1]), "euroflux"
        if not np.isfinite([la, lo]).all():
            print(f"{s}: no coordinates, left out")
            continue
        off, mis = utc_offset(pot[i].values, time, la, lo)
        rows.append((s, la, lo, off, round(mis, 4), src))
    d = pd.DataFrame(rows, columns=["site", "lat", "lon", "utc_offset_h", "pot_misfit", "coord_source"]).set_index("site")
    e = zarr.open_group(fp.ERA5, mode="r")
    d["era5_cell"], km = nearest_cell(d.lat, d.lon, e["lat"][:], e["lon"][:])
    d["era5_km"] = km.round(1)
    d.to_csv(out)
    return d


# --- ERA5 at the towers ----------------------------------------------------------------------------------------------
def extract_era5(var, cells) -> np.ndarray:
    """(site, label hour 0 .. N) float64 in ARCO units: the main store plus the one-hour tail."""
    u, inv = np.unique(cells, return_inverse=True)
    groups = [zarr.open_group(p, mode="r") for p in (fp.ERA5, fp.TAIL)]
    t = np.concatenate([fp.ed.store_times(g).values for g in groups])
    if not np.array_equal(t, pd.date_range(fp.PERIOD[0], periods=len(t), freq="h").values):
        raise ValueError("ERA5 store + tail are not consecutive hours from the start of the period")
    out = []
    for g in groups:
        a = g[var]
        x = np.concatenate([a.oindex[:, u[i:i + 64]] for i in range(0, len(u), 64)], 1)
        y = x * a.attrs["scale_factor"] + a.attrs["add_offset"]
        y[x == a.attrs["_FillValue"]] = np.nan
        out.append(y)
    y = np.concatenate(out)[:, inv].T
    if np.isnan(y).any():
        raise ValueError(f"{var}: missing hours at a tower cell")
    return y


def extract_rain(cells) -> np.ndarray:
    """(site, interval hour) corrected gridded rain [mm per hour]."""
    u, inv = np.unique(cells, return_inverse=True)
    y0, y1 = (pd.Timestamp(x).year for x in fp.PERIOD)
    return np.concatenate([fp.load_hourly(f"{y}-01-01", f"{y}-12-31", u)[1] for y in range(y0, y1 + 1)])[:, inv].T


def saturation_hpa(t_c) -> np.ndarray:
    from legoesm import constants
    from legoesm.thermo import saturation_vapor_pressure
    return np.asarray(saturation_vapor_pressure(t_c + constants.T_freeze)) / 100


def era5_steps(e, rain, offset, pot, n) -> dict[str, np.ndarray]:
    """ERA5 on the site's 30-min axis (n steps from 2000-01-01 00:00 local standard time) in MET units.
    e: ERA5 variable -> (label hour,); rain (interval hour,); pot: SW_IN_POT climatology on the axis (NaN = unknown)."""
    from legoesm import constants
    x = np.arange(n) / 2 - offset          # UTC hours since 2000-01-01 00:00 at the interval start
    nh = len(rain)                         # interval hours 0 .. nh-1; labels 0 .. nh
    x = np.where(x < 0, x + 24, np.where(x >= nh, x - 24, x))
    h = np.floor(x).astype(int)
    lab = np.arange(nh + 1)
    t, d = (e[k] - constants.T_freeze for k in ("2m_temperature", "2m_dewpoint_temperature"))
    vpd = np.maximum(saturation_hpa(t) - saturation_hpa(d), 0)
    ws = np.hypot(e["10m_u_component_of_wind"], e["10m_v_component_of_wind"])
    inst = {"TA": t, "VPD": vpd, "PA": e["surface_pressure"] / 1000, "WS": ws}
    out = {k: np.interp(x + 0.25, lab, v) for k, v in inst.items()}
    out["LW_IN"] = e["surface_thermal_radiation_downwards"][h + 1] / 3600
    sw = e["surface_solar_radiation_downwards"][h + 1] / 3600
    g = np.cumsum(np.r_[0, np.diff(h) != 0])  # the one or two steps inside one ERA5 hour
    pm = (np.bincount(g, pot) / np.bincount(g))[g]
    ok = np.isfinite(pm) & (pm > 0)
    out["SW_IN"] = np.where(ok, sw * np.where(ok, pot, 0) / np.where(ok, pm, 1), sw)
    out["P"] = rain[h] / 2
    return out


# --- measured met and fill -------------------------------------------------------------------------------------------
def met_frame(fobj) -> pd.DataFrame:
    """One FULLSET csv -> measured met on a 30-min index (MET names); hourly files are repeated, rain halved."""
    head = pd.read_csv(fobj, nrows=0).columns
    fobj.seek(0)
    use = [c for v in MET.values() for c in v[:2] if c in head]
    raw = pd.read_csv(fobj, usecols=["TIMESTAMP_START", *use])
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.pop("TIMESTAMP_START").astype(str), format="%Y%m%d%H%M"), name="time")
    raw = raw[~raw.index.duplicated()]
    out = pd.DataFrame(np.nan, index=raw.index, columns=list(MET))
    for v, (c, qc, _, _) in MET.items():
        if c in raw and (qc is None or qc in raw):
            y = bt.clean_fluxnet(raw[c].to_numpy()) if qc is None else bt.measured_only(raw, c, qc)
            lo, hi = RANGE.get(v, (-np.inf, np.inf))
            out[v] = np.where(np.isfinite(y) & (y >= lo) & (y <= hi), y, np.nan)
    dt = np.unique(np.diff(out.index.values) / np.timedelta64(1, "m"))
    if len(dt) != 1 or dt[0] not in (30, 60):
        raise ValueError(f"file is not on one regular 30- or 60-min step: {dt[:5]} min")
    if dt[0] == 60:
        out["P"] /= 2
        late = out.copy()
        late.index = late.index + pd.Timedelta(minutes=30)
        out = pd.concat([out, late]).sort_index()
    return out


def measured(members, time) -> dict[str, np.ndarray]:
    """Measured met of one site on `time`, releases merged as in the target store."""
    frames = []
    for label, zp, m in members:
        with zipfile.ZipFile(zp) as z, z.open(m) as f:
            d = met_frame(f)
        d = d[(d.index >= time[0]) & (d.index <= time[-1])]
        if len(d):
            frames.append((label, d))
    df = bt.merge_releases(frames)
    pos = time.get_indexer(df.index)
    if (pos < 0).any():
        raise ValueError("timestamps off the 30-min axis")
    out = {}
    for v in MET:
        out[v] = np.full(len(time), np.nan)
        out[v][pos] = df[v].to_numpy(float)
    return out


def correct(obs, era, month, kind) -> tuple[np.ndarray, int]:
    """(ERA5 with the monthly site correction, flag).  kind: "add", "ratio" or None."""
    ok = np.isfinite(obs)

    def fit(k):
        """None if the steps k cannot give a correction."""
        if kind is None or k.sum() < MIN_FIT or (kind == "ratio" and era[k].sum() <= 0):
            return None
        return obs[k].mean() - era[k].mean() if kind == "add" else max(obs[k].sum() / era[k].sum(), 0.0)
    pooled, out = fit(ok), era.copy()
    if pooled is None:
        return era, RAW
    for m in range(1, 13):
        k = month == m
        c = fit(ok & k)
        c = pooled if c is None else c
        out[k] = era[k] + c if kind == "add" else era[k] * c
    return out, CORRECTED


def pot_climatology(pot, time) -> np.ndarray:
    """The site's SW_IN_POT averaged over years per calendar day and half-hour, on the whole axis."""
    return pd.Series(pot).groupby([time.month * 100 + time.day, time.hour * 60 + time.minute]).transform("mean").to_numpy()


def fill_site(args):
    """(site, {var: float32}, {var: uint8 flag}) for one site; runs in a worker process."""
    site, members, i, offset, pot, parts = args
    time = pd.date_range(bt.TIME_START, bt.TIME_END, freq="30min")
    pot = np.where(np.isfinite(pot), pot, np.r_[np.nan, pot[:-1]])  # hourly years: same value in both half-hours
    e = {v: np.load(f"{parts}/{v}.npy", mmap_mode="r")[i] for v in ERA5_VARS}
    era = era5_steps(e, np.load(f"{parts}/rain.npy", mmap_mode="r")[i], offset, pot_climatology(pot, time), len(time))
    obs, val, flag = measured(members, time), {}, {}
    for v, (_, _, kind, _) in MET.items():
        y, f = correct(obs[v], era[v], time.month.values, kind)
        ok = np.isfinite(obs[v])
        val[v] = np.where(ok, obs[v], y).astype(np.float32)
        flag[v] = np.where(ok, MEASURED, f).astype(np.uint8)
    val["VPD"] = np.where(flag["VPD"] == MEASURED, val["VPD"], np.minimum(val["VPD"], saturation_hpa(val["TA"])))
    return site, val, flag


def init(store) -> None:
    import xarray as xr
    s = pd.read_csv(SITES_CSV, index_col="site")
    time = pd.date_range(bt.TIME_START, bt.TIME_END, freq="30min")
    ds = xr.Dataset(coords={"site": s.index.values.astype(str), "time": time,
                            **{c: ("site", s[c].to_numpy(str if c == "coord_source" else None)) for c in s}})
    ds.attrs = {"title": "LandBench tower forcing", "time_convention": bt.TIME_CONVENTION, "git_sha": bt._git_sha(),
                "era5": [fp.ERA5, fp.TAIL], "rain": fp.STORE, "min_fit_steps": MIN_FIT}
    ds.to_zarr(store, mode="w-", consolidated=False)
    g = zarr.open_group(store)
    kw = {"shape": (len(s), len(time)), "chunks": (1, TIME_CHUNK), "dimension_names": ("site", "time")}
    for v, (c, qc, kind, unit) in MET.items():  # explicit fills: a step never written reads as NaN / 255, not as measured 0
        g.create_array(v, dtype="float32", fill_value=np.nan, **kw, attributes={
            "units": unit, "source_column": c, "qc_column": qc or f"none; range {RANGE[v]}", "correction": kind or "none"})
        g.create_array(v + "_flag", dtype="uint8", fill_value=UNWRITTEN, **kw, attributes={
            "flags": "0 measured, 1 ERA5 + site correction, 2 ERA5 as is or gridded rain, 255 unwritten"})


def site_table(g) -> pd.DataFrame:
    """The committed site table; raises unless the store g was created from exactly this table."""
    s = pd.read_csv(SITES_CSV, index_col="site")
    if list(g["site"][:]) != list(s.index) or not all(
            np.array_equal(g[c][:], s[c]) for c in ("lat", "lon", "utc_offset_h", "era5_cell")):
        raise ValueError(f"store was created from another version of {SITES_CSV}")
    return s


def fill(store, part, parts, workers=8) -> None:
    g, t = zarr.open_group(store, mode="r+"), zarr.open_group(TOWERS, mode="r")
    s = site_table(g)
    row = {x: i for i, x in enumerate(t["site"][:])}
    for v in [*ERA5_VARS, "rain"]:
        if not np.array_equal(np.load(fp.parts_dir(store) / f"{v}.cells.npy"), s.era5_cell):
            raise ValueError(f"{v}: extracted for other cells than {SITES_CSV} lists")
    members = bt.discover(log=lambda *a: None)
    jobs = [(x, members[x], i, s.utc_offset_h.iloc[i], t["SW_IN_POT"][row[x]], str(fp.parts_dir(store))) for i, x in enumerate(s.index) if i % parts == part]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        for x, val, flag in ex.map(fill_site, jobs):
            i = s.index.get_loc(x)
            for v in MET:
                if not np.isfinite(val[v]).all():
                    raise ValueError(f"{x} {v}: {int((~np.isfinite(val[v])).sum())} steps left empty")
                g[v][i] = val[v]
                g[v + "_flag"][i] = flag[v]
            print(x, " ".join(f"{v} {np.mean(flag[v] == MEASURED):.2f}" for v in MET), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["sites", "era5", "rain", "init", "fill"])
    p.add_argument("--store", default=STORE)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=8)
    a = p.parse_args(argv)
    if a.cmd == "sites":
        print(make_sites().describe())
    elif a.cmd == "init":
        init(a.store)
    elif a.cmd == "fill":
        fill(a.store, a.part, a.parts)
    else:
        cells = pd.read_csv(SITES_CSV).era5_cell.values
        out = fp.parts_dir(a.store)
        out.mkdir(parents=True, exist_ok=True)
        name, y = ("rain", extract_rain(cells)) if a.cmd == "rain" else (ERA5_VARS[a.part], extract_era5(ERA5_VARS[a.part], cells))
        (out / f"{name}.cells.npy").unlink(missing_ok=True)  # no identity while the data are being replaced
        np.save(out / f"{name}.npy", y)
        np.save(out / f"{name}.cells.npy", cells)
        print(name, y.shape, float(y.min()), float(y.mean()), float(y.max()))


if __name__ == "__main__":
    main()
