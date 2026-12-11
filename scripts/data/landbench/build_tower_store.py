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
        out[ANCILLARY] = clean_fluxnet(raw[ANCILLARY].to_numpy())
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


def discover(holdings=HOLDINGS) -> dict[str, list[tuple[str, str, str]]]:
    """site -> [(label, zip path, member)] in release order (fluxnet2015 zips, ameriflux, icos)."""
    sites: dict[str, list] = {}
    for prod in ("fluxnet2015", "ameriflux_2025", "icos_2025"):
        for zp in sorted(glob.glob(holdings[prod]["glob"])):
            for m in zipfile.ZipFile(zp).namelist():
                hit = _MEMBER.match(m.rsplit("/", 1)[-1])
                if hit:
                    sites.setdefault(hit.group(1), []).append((f"{prod}:{pathlib.Path(zp).name}", zp, m))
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


def _git_sha() -> str:
    return subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def build_store(sites, meta, beck_path, out, t0=TIME_START, t1=TIME_END, log=print):
    import dask.array as da
    import xarray as xr
    import zarr
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    img = Image.open(beck_path)
    time = pd.date_range(t0, t1, freq="30min")
    names = sorted(sites)
    lat = np.array([meta.lat.get(s, np.nan) for s in names], float)
    lon = np.array([meta.lon.get(s, np.nan) for s in names], float)
    igbp = np.array([str(meta.igbp.get(s, "")) if pd.notna(meta.igbp.get(s, np.nan)) else "" for s in names])
    kop = np.array([koppen_of(img, a, b) for a, b in zip(lat, lon)])
    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    attrs = {"git_sha": _git_sha(), "argv": " ".join(sys.argv), "run_start_utc": start,
             "netrad_range": list(NETRAD_RANGE), "qc_rule": "value kept only where own QC==0; GPP/RECO by NEE_VUT_REF_QC",
             "time_convention": TIME_CONVENTION}
    empty = lambda dt: da.full((len(names), time.size), np.nan, dtype=dt, chunks=(1, TIME_CHUNK))
    ds = xr.Dataset({v: (("site", "time"), empty("float32")) for v in VARS},
                    coords={"site": names, "time": time, "lat": ("site", lat), "lon": ("site", lon),
                            "igbp": ("site", igbp), "koppen": ("site", kop),
                            "dt_native": ("site", np.zeros(len(names), "int32"))}, attrs=attrs)
    years = np.arange(time[0].year, time[-1].year + 1)
    ds["dt_native_year"] = (("site", "year"), da.zeros((len(names), years.size), dtype="int32"))
    ds = ds.assign_coords(year=years)
    ds.to_zarr(out, mode="w", compute=False)
    g = zarr.open_group(out, mode="r+")
    dt = np.zeros(len(names), "int32")
    dt_year = np.zeros((len(names), time[-1].year - time[0].year + 1), "int32")
    mixed: list[str] = []
    labels: list[str] = []
    src, tot, kept = {}, dict.fromkeys(VARS, 0), dict.fromkeys(VARS, 0)
    n_dup = n_outside = n_fallback = 0
    for i, s in enumerate(names):
        frames = []
        for label, zp, m in sites[s]:
            with zipfile.ZipFile(zp) as z, z.open(m) as f:
                raw = read_member(f)
            dup = raw.index.duplicated()  # keep first
            n_dup += int(dup.sum())
            tf = target_frame(raw[~dup])
            inside = (tf.index >= time[0]) & (tf.index <= time[-1])
            n_outside += int((~inside).sum())
            if inside.any():
                frames.append((label, tf[inside]))
        if not frames:
            log(f"{i + 1}/{len(names)} {s} no rows inside the axis")
            continue
        df = merge_releases(frames)
        n_fallback += df.attrs["n_fallback"]
        pos = time.get_indexer(df.index)
        if (pos < 0).any():
            raise ValueError(f"{s}: timestamps off the 30-min axis")
        fr = dict(frames)
        labels.extend(l for l, _ in frames if l not in labels)
        used = set()
        for v in VARS:
            ok = df[v].notna().to_numpy()
            used |= set(zip(df["source_" + v][ok], df.index.year[ok]))
        by_year: dict[int, set] = {}
        for l, y in used:
            n = fr[l].index.year == y
            if n.sum() > 1:
                by_year.setdefault(y, set()).add(dt_native_minutes(fr[l].index[n]))
        for y, d in by_year.items():
            dt_year[i, y - time[0].year] = min(d)
            if len(d) > 1:
                mixed.append(f"{s}:{y}")
        dt[i] = dt_year[i][dt_year[i] > 0].min() if (dt_year[i] > 0).any() else dt_native_minutes(frames[-1][1].index)
        for v in VARS:
            a = np.full(time.size, np.nan, "float32")
            a[pos] = df[v].to_numpy()
            g[v][i, :] = a
            tot[v] += len(df)
            kept[v] += int(df[v].notna().sum())
        sy = {}
        for y, grp in df.groupby(df.index.year):
            sy[str(y)] = {v: labels.index(l) for v in VARS for l in [grp["source_" + v].iloc[0]]}
        src[s] = sy
        log(f"{i + 1}/{len(names)} {s} rows={len(df)} dt={dt[i]} fallbacks={df.attrs['n_fallback']}")
    g["dt_native"][:] = dt
    g["dt_native_year"][:] = dt_year
    g.attrs.update({"run_end_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                    "time_convention": TIME_CONVENTION, "time_range": [t0, t1],
                    "release_labels": labels, "source_by_site_year_var": json.dumps(src),
                    "site_years_mixed_dt_min_used": mixed, "n_duplicate_timestamps_dropped": n_dup, "n_rows_outside_axis_dropped": n_outside,
                    "n_site_year_var_older_release": n_fallback,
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
    main(sys.argv[1])
