"""LandBench tower target store: MEASURED eddy-covariance values only (no gap-fill).

Reads FLUXNET2015 (many zips), AmeriFlux-2025 and ICOS-2025 (one zip each) half-hourly
FULLSET csv members and writes a (site, time) zarr on a common 30-min axis. A value is
kept only where its own *_QC == 0; GPP/RECO (partitioned from NEE) only where
NEE_VUT_REF_QC == 0; NETRAD (no QC column) only inside NETRAD_RANGE. Hourly (HR) sites keep
hourly stamps (NaN at the half hours) and dt_native=60.  Release overlap: per (site-year, VARIABLE)
the newest release wins unless it has zero kept values for that variable in that year, then the
next older one (never spliced inside one variable-year); the source is stored per site-year-variable
in attrs.  Timestamps stay FLUXNET local standard time (TIMESTAMP_START).
OzFlux (daily L6, gap-filled, no QC flags) is NOT ingested: no measured-only mask exists.

Needs PYTHONPATH with the repo packages/*/ and src (clean_fluxnet lives in a script that
imports legoesm).  Run: python build_tower_store.py OUT.zarr
  python build_tower_store.py --daily towers_hh.zarr towers_daily.zarr
"""
from __future__ import annotations

import datetime
import glob
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[2]


def _load(path, name):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


clean_fluxnet = _load(_REPO / "scripts/data/build_ec_gapfree_driver.py", "build_ec_gapfree_driver").clean_fluxnet
HOLDINGS = _load(_HERE / "holdings.py", "landbench_holdings").HOLDINGS

# (variable, QC column that must be 0).  GPP/RECO are partitioned from NEE -> NEE's QC.
QC_TARGETS = {
    "LE_F_MDS": "LE_F_MDS_QC", "H_F_MDS": "H_F_MDS_QC", "G_F_MDS": "G_F_MDS_QC",
    "NEE_VUT_REF": "NEE_VUT_REF_QC", "GPP_NT_VUT_REF": "NEE_VUT_REF_QC",
    "RECO_NT_VUT_REF": "NEE_VUT_REF_QC", "SWC_F_MDS_1": "SWC_F_MDS_1_QC", "TS_F_MDS_1": "TS_F_MDS_1_QC",
}
TARGETS = ["LE_F_MDS", "H_F_MDS", "NETRAD", "G_F_MDS", "NEE_VUT_REF", "GPP_NT_VUT_REF",
           "RECO_NT_VUT_REF", "SWC_F_MDS_1", "TS_F_MDS_1"]
ANCILLARY = "SW_IN_POT"  # potential radiation, no QC; for day/night split
VARS = TARGETS + [ANCILLARY]
# NETRAD has no QC column (never gap-filled); physical bounds [W m-2]: lower ~ clear-sky
# night longwave deficit with margin, upper ~ below the solar constant (1361) at the surface.
NETRAD_RANGE = (-300.0, 1100.0)
# Common 30-min axis (inclusive, LandBench benchmark period); rows outside are dropped and counted.
TIME_START, TIME_END = "2000-01-01 00:00", "2023-12-31 23:30"
TIME_CONVENTION = "TIMESTAMP_START, local standard time"
MIN_DAILY_COVERAGE = 0.8  # voted; day AND night native steps must each reach this measured fraction
DAILY_RULE = ("daily value = day/night-stratified mean (n_day_native*mean_day_measured + n_night_native*"
              "mean_night_measured)/(n_day_native+n_night_native), each part's mean over its measured native steps "
              "(a part that does not occur has weight 0); only if measured fraction >= MIN_DAILY_COVERAGE "
              "among daytime (SW_IN_POT>0) native steps AND among nighttime (SW_IN_POT<=0) native steps, each "
              "evaluated where it occurs; native steps = 48/day (30 min) or 24/day (60 min, per site-year "
              "dt_native_year); NaN if SW_IN_POT missing on any native step of the day or dt_native_year==0")
TIME_CHUNK = 35040  # 2 years of 30-min steps
SITE_META = ["/burg-archive/glab/users/jf3423/data/site_meta.csv",
             "/burg-archive/glab/users/jf3423/data/combined_meta_post_2010.csv"]
# Beck et al. 2018 present-day Koppen-Geiger class codes 1..30 (0 = no data)
KOPPEN = ["", "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc",
          "Cfa", "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd", "Dfa", "Dfb",
          "Dfc", "Dfd", "ET", "EF"]
_MEMBER = re.compile(r"^(?:FLX|AMF)_([A-Z]{2}-[A-Za-z0-9]+)_FLUXNET\w*?_FULLSET_(HH|HR)_")


def measured_only(df: pd.DataFrame, var: str, qc_var: str) -> np.ndarray:
    """var as float64 with FLUXNET sentinels and every sample whose qc_var != 0 set to NaN."""
    v = clean_fluxnet(df[var].to_numpy())
    v = np.where(np.isfinite(v), v, np.nan)  # +-inf is never a measurement
    return np.where(df[qc_var].to_numpy() == 0, v, np.nan)


def target_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw FULLSET frame (index = time) -> VARS columns, measured only. Missing columns -> NaN."""
    out = pd.DataFrame(np.nan, index=raw.index, columns=VARS)
    for v, qc in QC_TARGETS.items():
        if v in raw and qc in raw:
            out[v] = measured_only(raw, v, qc)
    if "NETRAD" in raw:
        nr = clean_fluxnet(raw["NETRAD"].to_numpy())
        out["NETRAD"] = np.where((nr >= NETRAD_RANGE[0]) & (nr <= NETRAD_RANGE[1]), nr, np.nan)
    if ANCILLARY in raw:
        sw = clean_fluxnet(raw[ANCILLARY].to_numpy())
        out[ANCILLARY] = np.where(np.isfinite(sw), sw, np.nan)
    return out


def merge_releases(frames: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """Per (year, variable): newest release wins unless it has no finite value for that variable in
    that year, then the next older one; whole variable-years are taken from ONE release (rows of
    other releases in that year are ignored, even where the chosen one has no row).  Adds
    `source_<var>` columns (release label, constant within a year).  `.attrs["n_fallback"]` counts
    variable-years served by an older release than the newest one present."""
    for _, df in frames:
        if not df.index.is_unique:
            raise ValueError("duplicate timestamps inside one release frame")
    cols = sorted(set().union(*[set(d.columns) for _, d in frames]))
    idx = frames[0][1].index
    for _, d in frames[1:]:
        idx = idx.union(d.index)
    out = pd.DataFrame(np.nan, index=idx, columns=cols)
    for c in cols:
        out["source_" + c] = None
    by_year = [{y: g.reindex(columns=cols) for y, g in d.groupby(d.index.year)} for _, d in frames]
    n_fallback = 0
    for y in idx.year.unique():
        avail = [i for i in range(len(frames)) if y in by_year[i]]  # oldest -> newest
        for c in cols:
            pick = next((i for i in reversed(avail) if by_year[i][y][c].notna().any()), avail[-1])
            n_fallback += pick != avail[-1]
            g = by_year[pick][y][c]
            out.loc[g.index, c] = g.to_numpy()
            out.loc[idx.year == y, "source_" + c] = frames[pick][0]
    out.attrs["n_fallback"] = int(n_fallback)
    return out


def dt_native_minutes(index: pd.DatetimeIndex) -> int:
    return int(round(np.median(np.diff(index.values)) / np.timedelta64(1, "m")))


def read_member(fobj) -> pd.DataFrame:
    head = pd.read_csv(fobj, nrows=0).columns
    fobj.seek(0)
    use = [c for c in ["TIMESTAMP_START", ANCILLARY, "NETRAD", *QC_TARGETS, *set(QC_TARGETS.values())] if c in head]
    raw = pd.read_csv(fobj, usecols=use)
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.pop("TIMESTAMP_START").astype(str), format="%Y%m%d%H%M"), name="time")
    return raw


def discover(holdings=HOLDINGS, log=print) -> dict[str, list[tuple[str, str, str]]]:
    """site -> [(label, zip path, member)] in release order (fluxnet2015 zips, ameriflux, icos); labels unique per member.
    Inside one product a site must have ONE archive: "beta" archives are dropped when a non-beta one exists, else ValueError."""
    sites: dict[str, list] = {}
    for prod in ("fluxnet2015", "ameriflux_2025", "icos_2025"):
        arch: dict[str, dict[str, list]] = {}  # site -> zip -> members
        for zp in sorted(glob.glob(holdings[prod]["glob"])):
            for m in sorted(zipfile.ZipFile(zp).namelist()):  # ties inside one zip (HH vs HR): member-name order
                hit = _MEMBER.match(m.rsplit("/", 1)[-1])
                if hit:
                    arch.setdefault(hit.group(1), {}).setdefault(zp, []).append(m)
        for s, zips in arch.items():
            if len(zips) > 1 and any("beta" not in pathlib.Path(z).name.lower() for z in zips):
                for z in [z for z in zips if "beta" in pathlib.Path(z).name.lower()]:
                    log(f"{s}: dropping beta archive {pathlib.Path(z).name} ({prod})")
                    del zips[z]
            if len(zips) > 1:
                raise ValueError(f"{s}: {len(zips)} archives in product {prod}: {sorted(map(str, zips))}")
            for zp, ms in zips.items():
                for m in ms:  # label unique per member (a zip can hold several members of one site)
                    sites.setdefault(s, []).append((f"{prod}:{pathlib.Path(zp).name}:{m.rsplit('/', 1)[-1]}", zp, m))
    return sites


def site_meta(paths=SITE_META) -> pd.DataFrame:
    """site -> lat, lon, igbp (first file listing the site wins)."""
    rows = {}
    for p, cols in zip(paths, [("SITE_ID", "LOCATION_LAT", "LOCATION_LONG", "IGBP"), ("site_id", "lat", "lon", "IGBP")]):
        d = pd.read_csv(p, encoding="utf-8-sig")[list(cols)]
        for r in d.itertuples(index=False):
            rows.setdefault(r[0], tuple(r[1:]))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["lat", "lon", "igbp"])


def koppen_of(img, lat: float, lon: float) -> str:
    """Nearest-pixel Koppen class from the (paletted) Beck GeoTIFF image, global lon/lat grid."""
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return ""
    w, h = img.size
    x = min(int((lon + 180.0) * w / 360.0), w - 1)
    y = min(int((90.0 - lat) * h / 180.0), h - 1)
    return KOPPEN[img.getpixel((x, y))]


def daily_from_measured(hh, min_frac: float = MIN_DAILY_COVERAGE, sw_in_pot=None, dt_minutes=30):
    """Daily mean of one site's measured steps (never filled). hh, sw_in_pot: DataArrays over a regular
    30-min `time` axis of whole days starting at 00:00. dt_minutes: int, or DataArray over `year`
    (0 = no data that year).  Returns a DataArray over the day with coords coverage_day / coverage_night
    (measured fraction of native day / night steps; NaN where that part does not occur or SW_IN_POT is
    missing on a native step of the day, in which case the value is NaN too)."""
    import xarray as xr
    n = hh.time.size
    assert n % 48 == 0 and (np.diff(hh.time.values) == np.timedelta64(30, "m")).all(), "need whole days of EVERY interval 30 min"
    assert pd.Timestamp(hh.time.values[0]).time() == datetime.time(0, 0), "time[0] must be 00:00"
    assert sw_in_pot.time.equals(hh.time), "sw_in_pot must have the same time axis as hh"
    days = hh.time.values[::48]
    years = pd.DatetimeIndex(days).year
    if isinstance(dt_minutes, xr.DataArray):
        dtd = dt_minutes.reindex(year=np.asarray(years), fill_value=0).values
    else:
        dtd = np.full(days.size, int(dt_minutes))
    h = hh.values.reshape(-1, 48).astype(float)
    sw = sw_in_pot.values.reshape(-1, 48).astype(float)
    on_hour = (np.arange(48) % 2 == 0)[None, :]
    native = (dtd[:, None] == 30) | ((dtd[:, None] == 60) & on_hour)
    sw_ok = np.isfinite(sw)[native.nonzero()[0], native.nonzero()[1]]
    sw_bad_day = np.bincount(native.nonzero()[0][~sw_ok], minlength=days.size) > 0
    meas = np.isfinite(h) & native
    day, night = native & (sw > 0), native & (sw <= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = {k: np.where(f.sum(1) > 0, (f & meas).sum(1) / f.sum(1), np.nan) for k, f in (("day", day), ("night", night))}
        part = lambda f: np.where(f.sum(1) > 0, f.sum(1) * np.where(f & meas, h, 0.0).sum(1) / (f & meas).sum(1), 0.0)
        mean = (part(day) + part(night)) / (day.sum(1) + night.sum(1))  # stratified; NaN where no native step
    ok = (day.sum(1) + night.sum(1) > 0) & ~sw_bad_day
    for c in cov.values():
        ok &= np.isnan(c) | (c >= min_frac)
    for c in cov.values():
        c[sw_bad_day] = np.nan
    out = xr.DataArray(np.where(ok, mean, np.nan), dims="time", coords={"time": days}, name=hh.name)
    out = out.assign_coords(coverage_day=("time", cov["day"]), coverage_night=("time", cov["night"]))
    out.attrs["n_sw_missing_days_with_data"] = int((sw_bad_day & (meas.sum(1) > 0)).sum())
    return out


def build_daily_store(src, out, min_frac=MIN_DAILY_COVERAGE, log=print):
    """towers_hh.zarr -> towers_daily.zarr: <var> (site, day) plus <var>_coverage_day / <var>_coverage_night."""
    import xarray as xr
    hh = xr.open_zarr(src)
    if "qc_rule" not in hh.attrs:
        raise ValueError(f"{src}: source store has no qc_rule attr; not a measured-only store")
    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    sw_all = hh[ANCILLARY].load()
    dtn = hh.dt_native_year.load()
    names = list(hh.site.values)
    res = {f"{v}{k}": [] for v in TARGETS for k in ("", "_coverage_day", "_coverage_night")}
    n_sw = dict.fromkeys(TARGETS, 0)
    for s in names:
        sw, dty = sw_all.sel(site=s), dtn.sel(site=s)
        for v in TARGETS:
            d = daily_from_measured(hh[v].sel(site=s).load(), min_frac, sw, dty)
            res[v].append(d.values.astype("float32"))
            res[v + "_coverage_day"].append(d.coverage_day.values.astype("float32"))
            res[v + "_coverage_night"].append(d.coverage_night.values.astype("float32"))
            n_sw[v] += d.attrs["n_sw_missing_days_with_data"]
        log(f"{s} done")
    days = pd.date_range(hh.time.values[0], periods=hh.time.size // 48, freq="D").values
    ds = xr.Dataset({k: (("site", "time"), np.array(a, "float32").reshape(len(names), days.size)) for k, a in res.items()},
                    coords={"site": names, "time": days, **{c: ("site", hh[c].values) for c in ("lat", "lon", "igbp", "koppen")}})
    n_val = {v: int(np.isfinite(ds[v].values).sum()) for v in TARGETS}
    ds.attrs.update({"git_sha": _git_sha(), "argv": " ".join(sys.argv), "run_start_utc": start,
                     "run_end_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                     "min_daily_coverage": min_frac, "rule": DAILY_RULE, "source_store": str(src),
                     "time_convention": hh.attrs.get("time_convention", TIME_CONVENTION) + "; day = local standard day",
                     "n_site_days_with_value": json.dumps(n_val),
                     "n_sw_missing_days_with_data": json.dumps(n_sw)})
    ds.to_zarr(out, mode="w")
    return n_val, ds.sizes["site"] * ds.sizes["time"]


def _git_sha() -> str:
    return subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _site_arrays(s, members, time, log):
    """Read + merge one site. {"drop": True, counts} if no row falls inside the axis, else a dict of results."""
    labels_here = [l for l, _, _ in members]
    if len(set(labels_here)) != len(labels_here):
        raise ValueError(f"{s}: duplicate member labels {labels_here}")
    frames, n_dup, n_out = [], 0, 0
    for label, zp, m in members:
        with zipfile.ZipFile(zp) as z, z.open(m) as f:
            raw = read_member(f)
        dup = raw.index.duplicated()  # keep first
        n_dup += int(dup.sum())
        tf = target_frame(raw[~dup])
        inside = (tf.index >= time[0]) & (tf.index <= time[-1])
        n_out += int((~inside).sum())
        if inside.any():
            frames.append((label, tf[inside]))
    if not frames:
        return {"drop": True, "n_dup": n_dup, "n_out": n_out}
    df = merge_releases(frames)
    pos = time.get_indexer(df.index)
    if (pos < 0).any():
        raise ValueError(f"{s}: timestamps off the 30-min axis")
    fr = dict(frames)
    used = set()
    for v in VARS:
        ok = df[v].notna().to_numpy()
        used |= set(zip(df["source_" + v][ok], df.index.year[ok]))
    dt_year = {}
    for y in sorted({y for _, y in used}):
        d = set()
        for l, yy in used:
            n = fr[l].index.year == y
            if yy == y and n.sum() > 1:
                d.add(dt_native_minutes(fr[l].index[n]))
        if len(d) > 1:
            raise ValueError(f"{s}: year {y}: contributing members have different native dt {sorted(d)} min")
        if d:
            dt_year[y] = d.pop()
    arrays = {}
    for v in VARS:
        a = np.full(time.size, np.nan, "float32")
        a[pos] = df[v].to_numpy()
        arrays[v] = a
    sy = {str(y): {v: grp["source_" + v].iloc[0] for v in VARS} for y, grp in df.groupby(df.index.year)}
    log(f"{s} rows={len(df)} dt_year={sorted(set(dt_year.values()))} fallbacks={df.attrs['n_fallback']}")
    return {"arrays": arrays, "rows": len(df), "kept": {v: int(df[v].notna().sum()) for v in VARS},
            "dt_year": dt_year, "sy": sy, "n_dup": n_dup, "n_out": n_out,
            "n_fallback": df.attrs["n_fallback"],
            "dt_fallback": dt_native_minutes(frames[-1][1].index)}


def build_store(sites, meta, beck_path, out, t0=TIME_START, t1=TIME_END, log=print):
    """Two phases: read+merge every site in memory (float32, ~1.7 MB/variable/site), drop sites with
    no row inside the axis, then create the zarr for the kept sites and write them."""
    import dask.array as da
    import xarray as xr
    import zarr
    from PIL import Image

    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    time = pd.date_range(t0, t1, freq="30min")
    res, dropped, n_dup, n_out = {}, [], 0, 0
    for s in sorted(sites):
        r = _site_arrays(s, sites[s], time, log)
        n_dup += r["n_dup"]
        n_out += r["n_out"]
        if r.get("drop"):
            dropped.append(s)
            log(f"{s} DROPPED: no rows inside {t0}..{t1}")
        else:
            res[s] = r
    names = sorted(res)
    Image.MAX_IMAGE_PIXELS = None
    img = Image.open(beck_path)
    lat = np.array([meta.lat.get(s, np.nan) for s in names], float)
    lon = np.array([meta.lon.get(s, np.nan) for s in names], float)
    igbp = np.array([str(meta.igbp.get(s, "")) if pd.notna(meta.igbp.get(s, np.nan)) else "" for s in names])
    kop = np.array([koppen_of(img, a, b) for a, b in zip(lat, lon)])
    nyear = time[-1].year - time[0].year + 1
    dt_year = np.zeros((len(names), nyear), "int32")
    for i, s in enumerate(names):
        for y, d in res[s]["dt_year"].items():
            dt_year[i, y - time[0].year] = d
    dt = np.array([dt_year[i][dt_year[i] > 0].min() if (dt_year[i] > 0).any() else res[s]["dt_fallback"]
                   for i, s in enumerate(names)], "int32")
    attrs = {"git_sha": _git_sha(), "argv": " ".join(sys.argv), "run_start_utc": start,
             "netrad_range": list(NETRAD_RANGE),
             "qc_rule": "value kept only where own QC==0; GPP/RECO by NEE_VUT_REF_QC",
             "time_convention": TIME_CONVENTION}
    empty = lambda dtype: da.full((len(names), time.size), np.nan, dtype=dtype, chunks=(1, TIME_CHUNK))
    ds = xr.Dataset({v: (("site", "time"), empty("float32")) for v in VARS},
                    coords={"site": names, "time": time, "lat": ("site", lat), "lon": ("site", lon),
                            "igbp": ("site", igbp), "koppen": ("site", kop), "dt_native": ("site", dt),
                            "year": np.arange(time[0].year, time[-1].year + 1)}, attrs=attrs)
    ds["dt_native_year"] = (("site", "year"), da.from_array(dt_year, chunks=dt_year.shape))
    ds.to_zarr(out, mode="w", compute=False)
    g = zarr.open_group(out, mode="r+")
    g["dt_native_year"][:] = dt_year
    g["dt_native"][:] = dt
    labels: list[str] = []
    src, tot, kept = {}, dict.fromkeys(VARS, 0), dict.fromkeys(VARS, 0)
    for i, s in enumerate(names):
        r = res[s]
        for v in VARS:
            g[v][i, :] = r["arrays"][v]
            tot[v] += r["rows"]
            kept[v] += r["kept"][v]
        for lab in {l for d in r["sy"].values() for l in d.values()}:
            if lab not in labels:
                labels.append(lab)
        src[s] = {y: {v: labels.index(l) for v, l in d.items()} for y, d in r["sy"].items()}
    g.attrs.update({"run_end_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    "time_range": [t0, t1], "release_labels": labels, "source_by_site_year_var": json.dumps(src),
                    "sites_dropped_no_rows_in_axis": dropped, "n_sites_dropped_no_rows_in_axis": len(dropped),
                    "n_duplicate_timestamps_dropped": n_dup,
                    "n_rows_outside_axis_dropped": n_out,
                    "n_site_year_var_older_release": sum(r["n_fallback"] for r in res.values()),
                    "fraction_kept_of_rows": json.dumps({v: kept[v] / max(tot[v], 1) for v in VARS})})
    zarr.consolidate_metadata(out)
    return kept, tot


def main(out):
    sites = discover()
    meta = site_meta()
    kept, tot = build_store(sites, meta, HOLDINGS["beck_koppen"]["glob"], out)
    for v in VARS:
        print(f"{v}: kept {kept[v]} / {tot[v]} = {kept[v] / max(tot[v], 1):.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "--daily":  # --daily SRC.zarr OUT.zarr
        n_val, n_all = build_daily_store(sys.argv[2], sys.argv[3])
        print(json.dumps({v: [n, n / n_all] for v, n in n_val.items()}))
    else:
        main(sys.argv[1])
