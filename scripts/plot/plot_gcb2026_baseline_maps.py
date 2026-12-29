"""GCB2026 baseline: legoESM-land default-parameter carbon-flux maps vs references.

Model: monthly tapes ``<run-root>/seg<YYYY>/lmip_biophys.monthly*.nc`` (GPP, NBP,
reverted_carbon; gC m-2 day-1 per m2 of LAND).  Reco := GPP - NBP (no fire/LUC
in the model, so NBP is net ecosystem production, labelled "no fire/LUC").

References, conservatively remapped to the model grid with the coupler's
lat-lon remapper (``legoesm.coupler.grid_remap``):
  * TRENDY v15 S3 gpp, every readable model (ensemble mean + across-model SD);
  * FLUXCOM-X-BASE GPP (2016-2021, the common window with the model);
  * GCB2026 SLAND (S3-S4+S0) annual maps for NBP.

Votes (author/GLM/codex), 2026-12-08:
  1 carbon-held cells (held fraction > HELD_MASK) greyed in NBP and Reco maps,
    held-fraction map shown, held land-area share reported (A/A/A);
  2 Antarctica (lat < -60) excluded from maps and totals (A/A/A);
  3 DJF = Dec of the previous year + Jan-Feb; a season-year is used only when all
    three months lie inside the window (A/A/A);
  4 remap of value*valid and valid separately: mean over the reference's valid
    support (A/A/A);
  5 global totals on each product's native grid with its own convention
    (A/A/A); 6 compressed TRENDY files decompressed and included (A/A/A);
  7 ensemble spread = across-model SD (A/A/B); 8 every TRENDY model covering the
    window is included, count reported (A/A/A);
  9 days-in-month (noleap) weights for every product (A/A/A); 10 the DJF rule is
    identical for model and references (A/A/A); 11 one held mask from the annual
    mean, applied to every season (A/A/A); 12 references shown only on model land
    cells (A/A/A); 13 TRENDY gpp must be kg m-2 s-1, else excluded and listed
    (A/A/A); 14 a TRENDY model missing or duplicating a window month is excluded
    and listed (A/A/A); 15 NBP reference = SLAND S3-S4+S0 (A/A/A); 16 FLUXCOM
    native total uses its land_fraction (A/A/A); 17 CARDAMOM's unit-less month
    index is decoded as months from Jan 2003, as its Time long_name states
    (author B / GLM A / codex A); 18 SLAND cells exactly 0.0 over 2016-2023 (9% of
    the globe, ocean/ice fill) are no-data in the remap only, totals unchanged
    (author A / GLM A / codex B).
TRENDY land weighting, 2026-12-10 (author/GLM/codex): fluxes per m2 of LAND, each
model's own land fraction from its ancil file, models without one get fraction 1
on their gpp cells, flagged (A/A/A, also the fetch of those files).  T1 remap
weights = cell area x land fraction (A/A/A); T2 time-varying fractions averaged
over the window's records (A/B/B); T3 NaN = no land (A/A/A); T4 clip within
FRAC_TOL, raise beyond (A/A/A, tolerance from both reviewers); T5 fraction on
another grid -> model excluded (A/B/A); T6 fraction > 0 on < half of gpp cells ->
unusable, fallback (A/A/A); T7 priority land_fraction > sftlf > 1-oceanCoverFrac
> land_area (A/A/A); T8 full-cell 'area' files (LPX-Bern, IBIS) unused (A/A/A);
T9 ancil from S3 else S0 (A/A/A); T10 ORCHIDEE monthly spikes kept, counted
(A/A/A).

Grids: source latitude edges are the midpoints between centres, half-cell
extrapolated at the ends and clamped to +-90 deg, so Gaussian and pole-centred
TRENDY grids remap too; a regional latitude band gets one no-data (NaN) row out
to each pole.  Longitudes must be uniform.
"""

from __future__ import annotations

import argparse
import gzip
import re
import shutil
import tarfile
from pathlib import Path

import numpy as np

DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
DAYS_PER_YEAR = 365.0
SEASONS = {"ANN": tuple(range(1, 13)), "DJF": (12, 1, 2), "MAM": (3, 4, 5),
           "JJA": (6, 7, 8), "SON": (9, 10, 11)}
HELD_MASK = 0.01          # vote 1: carbon-held fraction above which NBP/Reco are greyed
LAT_MIN = -60.0           # vote 2: Antarctica excluded
TRENDY_WINDOW = (2016, 2023)
FLUXCOM_WINDOW = (2016, 2021)
KG_M2_S_TO_G_M2_D = 1e3 * 86400.0
FRAC_TOL = 1e-3           # vote T4: rounding excursion of a TRENDY land fraction clipped, larger raises
SPIKE_G_M2_D = 50.0       # vote T10: monthly TRENDY gpp above this is kept but counted in the summary


# --------------------------------------------------------------------------- time
def season_mean(monthly: np.ndarray, years: np.ndarray, season: str, window) -> np.ndarray:
    """Day-weighted mean over ``window`` of a (n_year, 12, ...) monthly array.

    A season-year counts only when all its months lie inside ``window``: DJF of
    year y = Dec(y-1), Jan(y), Feb(y), so the first window year has no DJF.
    """
    years = np.asarray(years)
    num, den = 0.0, 0.0
    for y in range(window[0], window[1] + 1):
        picks = [(y - 1 if (season == "DJF" and m == 12) else y, m) for m in SEASONS[season]]
        if any(not (window[0] <= yy <= window[1]) for yy, _ in picks):
            continue
        missing = [yy for yy, _ in picks if yy not in years]
        if missing:
            raise ValueError(f"year(s) {sorted(set(missing))} of window {window} missing from the data")
        for yy, m in picks:
            w = DAYS_IN_MONTH[m - 1]
            num = num + w * monthly[int(np.flatnonzero(years == yy)[0]), m - 1]
            den += w
    if den == 0.0:
        raise ValueError(f"no complete {season} season-year in {window} (years {years.min()}-{years.max()})")
    return num / den


# --------------------------------------------------------------------------- model
def load_model(run_root: Path, var_names=("GPP", "NBP", "reverted_carbon")):
    """Monthly tapes -> (years, {var: (n_year, 12, lat, lon)}, lat, lon, land_fraction)."""
    import xarray as xr

    by_year = {}
    for f in sorted(run_root.glob("seg*/lmip_biophys.monthly.[0-9][0-9][0-9][0-9].nc")):
        year = int(f.name.split(".")[-2])           # the per-year file; the combined one is skipped
        if year in by_year:
            raise ValueError(f"two monthly tapes for {year}: {by_year[year][0]} and {f}")
        ds = xr.open_dataset(f, decode_times=False)
        if ds.sizes["time"] != 12:
            raise ValueError(f"{f}: {ds.sizes['time']} monthly slots, expected 12 (one-year segment)")
        by_year[year] = (f, ds)
    if not by_year:
        raise FileNotFoundError(f"no seg*/lmip_biophys.monthly.<YYYY>.nc under {run_root}")
    years = np.array(sorted(by_year))
    first = by_year[years[0]][1]
    data = {v: np.stack([by_year[y][1][v].values for y in years]) for v in var_names}
    return (years, data, first.lat.values, first.lon.values, first.land_fraction.values)


# --------------------------------------------------------------------------- grids
def lat_edges(lat_asc_deg) -> np.ndarray:
    """Latitude edges [deg] from ascending centres: midpoints, half-cell ends, clamped to +-90."""
    lat = np.asarray(lat_asc_deg, float)
    mid = 0.5 * (lat[1:] + lat[:-1])
    e = np.concatenate([[2 * lat[0] - mid[0]], mid, [2 * lat[-1] - mid[-1]]])
    return np.clip(e, -90.0, 90.0)


def cell_area_m2(edges_deg, lon_deg) -> np.ndarray:
    """(n_lat, n_lon) cell areas on the sphere for uniform longitudes."""
    from legoesm import constants

    dlon = np.deg2rad(abs(float(lon_deg[1] - lon_deg[0])))
    band = np.diff(np.sin(np.deg2rad(np.asarray(edges_deg, float))))
    return np.repeat((constants.R_earth**2 * dlon * band)[:, None], len(lon_deg), axis=1)


def to_global_ascending(field, lat_deg, lon_deg):
    """Ascending lat, [0, 360) lon, latitude edges spanning the globe.

    Returns ``(field, lat_centres, lat_edges, lon)``.  Rows a regional reference
    lacks become one NaN (no-data) row out to each pole, never zero.
    """
    lat = np.asarray(lat_deg, float)
    lon = np.mod(np.asarray(lon_deg, float), 360.0)
    f = np.asarray(field, float)
    il, jl = np.argsort(lat), np.argsort(lon)
    lat, lon, f = lat[il], lon[jl], f[..., il, :][..., jl]
    dlon = np.diff(lon)[0]
    if not np.allclose(np.diff(lon), dlon, rtol=1e-4) or abs(lon.size * dlon - 360.0) > 1e-3 * dlon:
        raise ValueError("reference longitudes are not a uniform full circle")
    e = lat_edges(lat)
    pad = [(0, 0)] * (f.ndim - 2) + [(int(e[0] > -90.0), int(e[-1] < 90.0)), (0, 0)]
    if e[0] > -90.0:
        e, lat = np.concatenate([[-90.0], e]), np.concatenate([[0.5 * (e[0] - 90.0)], lat])
    if e[-1] < 90.0:
        e, lat = np.concatenate([e, [90.0]]), np.concatenate([lat, [0.5 * (e[-1] + 90.0)]])
    return np.pad(f, pad, constant_values=np.nan), lat, e, lon


def _remap_grid(edges_deg, lon_deg):
    """Duck-typed raw lat-lon grid for ``make_latlon_remapper`` (it reads lat_v, lon, n_lat, n_lon)."""
    from types import SimpleNamespace

    return SimpleNamespace(lat_v=np.deg2rad(edges_deg), lon=np.deg2rad(np.asarray(lon_deg, float)),
                           n_lat=len(edges_deg) - 1, n_lon=len(lon_deg))


def remap_valid_mean(field, src_lat, src_lon, dst_lat, dst_lon, land_fraction=None) -> np.ndarray:
    """Conservative remap giving the mean over the source's valid (finite) support (vote 4).

    ``land_fraction`` (source grid) makes it the mean per m2 of source LAND, for
    per-land-area fluxes (TRENDY, vote T1): each source cell weighs area x fraction.
    """
    from legoesm.coupler.grid_remap import make_latlon_remapper, remap_field

    f, _, e, lon = to_global_ascending(field, src_lat, src_lon)
    w = make_latlon_remapper(_remap_grid(e, lon), _remap_grid(lat_edges(dst_lat), dst_lon))
    valid = np.isfinite(f).astype(float)
    if land_fraction is not None:
        lf = to_global_ascending(land_fraction, src_lat, src_lon)[0]
        valid = valid * np.where(np.isfinite(lf), lf, 0.0)
    num = np.asarray(remap_field(np.where(valid > 0, f, 0.0) * valid, w))
    den = np.asarray(remap_field(valid, w))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def total_pgc_yr(map_g_m2_d, lat_deg, lon_deg, land_fraction=None) -> float:
    """Native-grid integral (vote 5) of a gC m-2 day-1 map in PgC/yr, lat < LAT_MIN excluded."""
    f = map_g_m2_d if land_fraction is None else map_g_m2_d * land_fraction
    f, lat, e, lon = to_global_ascending(f, lat_deg, lon_deg)
    f = np.where(lat[:, None] >= LAT_MIN, f, np.nan)
    return float(np.nansum(f * cell_area_m2(e, lon)) * DAYS_PER_YEAR / 1e15)


# --------------------------------------------------------------------------- references
def _open_nc(path: Path, cache: Path):
    """Open a TRENDY file undecoded, decompressing .gz / .tar.gz into ``cache`` first (vote 6)."""
    import xarray as xr

    if path.name.endswith(".tar.gz"):
        out = cache / path.parent.parent.name
        if not out.exists():
            with tarfile.open(path) as t:
                t.extractall(out, filter="data")
        hits = list(out.rglob("*.nc"))
        if len(hits) != 1:
            raise ValueError(f"{path}: {len(hits)} .nc files in the archive")
        path = hits[0]
    elif path.suffix == ".gz":
        out = cache / path.name[:-3]
        if not out.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with gzip.open(path) as src, open(str(out) + ".part", "wb") as dst:
                shutil.copyfileobj(src, dst)
            Path(str(out) + ".part").rename(out)
        path = out
    return xr.open_dataset(path, decode_times=False)


def month_keys(t, units: str, calendar):
    """(year, month) of each record of a raw time axis.

    Handles the TRENDY encodings cftime refuses: ``months since <ref>`` (any
    calendar) and VISIT's ``years since AD 0`` fractional years.
    """
    t = np.asarray(t, float)
    m = re.match(r"\s*months since\s+(-?\d+)-(\d+)", units)
    if m:
        k = int(m.group(2)) - 1 + np.floor(t + 1e-6).astype(int)
        return int(m.group(1)) + k // 12, k % 12 + 1
    if re.match(r"\s*years since\s+AD 0\b", units):
        y = np.floor(t).astype(int)
        return y, np.floor((t - y) * 12 + 1e-6).astype(int) + 1
    import cftime

    d = cftime.num2date(t, units, calendar or "standard")
    return np.array([x.year for x in d]), np.array([x.month for x in d])


def dataset_month_keys(ds, tdim: str = "time"):
    """(year, month) per record of ``ds``'s ``tdim`` axis.

    CARDAMOM (vote 17) carries a unit-less 1..N index; its months start at the
    date in a sibling variable's long_name "Monthly time step given in days since dd/mm/yyyy".
    """
    t = ds[tdim]
    if "since" in t.attrs.get("units", ""):
        return month_keys(t.values, t.attrs["units"], t.attrs.get("calendar"))
    for v in ds.variables:
        m = re.search(r"Monthly time step given in days since (\d+)/(\d+)/(\d{4})",
                      ds[v].attrs.get("long_name", ""))
        if ds[v].dims == (tdim,) and m:
            i = np.asarray(t.values).astype(int)
            if not np.array_equal(i, np.arange(1, i.size + 1)):
                raise ValueError(f"{tdim} is not a 1..N month index")
            k = int(m.group(2)) - 1 + i - 1
            return int(m.group(3)) + k // 12, k % 12 + 1
    raise ValueError(f"no decodable time axis on {tdim!r}")


def monthly_by_year(da, ds, window):
    """(time, lat, lon) DataArray of ``ds`` -> (years, (n_year, 12, lat, lon)) inside ``window``.

    A missing or duplicated month in the window raises (vote 14).
    """
    yr, mo = dataset_month_keys(ds, da.dims[0])
    years = np.arange(window[0], window[1] + 1)
    idx = []
    for y in years:
        for mth in range(1, 13):
            k = np.flatnonzero((yr == y) & (mo == mth))
            if k.size != 1:
                raise ValueError(f"{k.size} records for {y}-{mth:02d}")
            idx.append(int(k[0]))
    vals = np.asarray(da.isel(time=idx).values, float)
    return years, vals.reshape((years.size, 12) + vals.shape[1:])


def _axis(ds, dim: str, key: str) -> np.ndarray:
    """Geographic coordinate of ``dim``: the dim itself if float, else its one float ``*key*`` variable."""
    if dim in ds.variables and np.issubdtype(ds[dim].dtype, np.floating):
        return ds[dim].values
    c = [v for v in ds.variables if v != dim and ds[v].dims == (dim,) and key in v.lower()
         and np.issubdtype(ds[v].dtype, np.floating)]
    if len(c) != 1:
        raise ValueError(f"no unique float {key} coordinate for dim {dim!r}: {c}")
    return ds[c[0]].values


def _is_kg_m2_s(units: str) -> bool:
    return re.sub(r"[\s$^{}.*]", "", units).lower() in ("kgm-2s-1", "kg/m2/s", "kgcm-2s-1", "kgc/m2/s")


def trendy_land_fraction(model_dir: Path, lat, lon, support, window):
    """Land fraction of a TRENDY model on its gpp grid, from its own ancil file (votes T1-T3, T5-T9).

    TRENDY fluxes are per m2 of land.  Source, first found in ``<model>/ancil/``:
    ``land_fraction``; ``sftlf`` [%]; ``1 - oceanCoverFrac``; ``land_area`` [m2] /
    cell area.  Time-varying files are averaged over their records inside
    ``window`` (all records if none falls inside); NaN = no land; rounding
    excursions within FRAC_TOL clipped to [0, 1], larger ones raise.  A file on
    another grid raises (model excluded).  No
    file, or a file with land on under half of the gpp's valid cells (IBIS ships a
    constant 1 / NaN oceanCoverFrac), -> fraction 1 on the gpp's valid support,
    flagged.  Returns ``(fraction, source label)``.
    """
    import xarray as xr

    rules = (("land_fraction", lambda x: x), ("sftlf", lambda x: x / 100.0),
             ("oceanCoverFrac", lambda x: 1.0 - x), ("land_area", None))
    for var, conv in rules:
        for f in sorted((model_dir / "ancil").glob("*.nc")):
            ds = xr.open_dataset(f, decode_times=False)
            if var not in ds:
                continue
            da, note = ds[var], ""
            if da.ndim == 3 and da.shape[0] > 1:
                yr, _ = dataset_month_keys(ds, da.dims[0])
                inside = (yr >= window[0]) & (yr <= window[1])
                if inside.any():
                    da = da.isel({da.dims[0]: np.flatnonzero(inside)})
                else:
                    note = f", all {yr.size} records: none in {window}"
            flat = _axis(ds, da.dims[-2], "lat")
            flon = _axis(ds, da.dims[-1], "lon")
            if not (np.allclose(flat, lat) and np.allclose(np.mod(flon, 360), np.mod(lon, 360))):
                raise ValueError(f"{f.name} grid differs from the gpp grid")
            x = np.asarray(da.values, float)
            if conv is None:                                   # land area [m2] / cell area
                order = np.argsort(flat)
                cell = np.empty(x.shape[-2:])
                cell[order] = cell_area_m2(lat_edges(flat[order]), flon)
                x = x / cell
            else:
                x = conv(x)
            x = np.where(np.isfinite(x), x, 0.0)               # per record: NaN = no land
            if x.min() < -FRAC_TOL or x.max() > 1.0 + FRAC_TOL:
                raise ValueError(f"{f.name}: land fraction spans [{x.min():.4g}, {x.max():.4g}]")
            frac = np.clip(x, 0.0, 1.0)
            if frac.ndim == 3:
                frac = frac.mean(0)
            if np.mean(frac[support] > 0) < 0.5:
                return support.astype(float), f"fallback 1 (unusable {f.name})"
            return frac, f"{var} ({f.name}{note})"
    return support.astype(float), "fallback 1 (no land-fraction file)"


def load_trendy_gpp(root: Path, cache: Path, window, dst_lat, dst_lon):
    """{model: (seasonal maps on the model grid, native total PgC/yr, land source)}; skipped -> reason."""
    used, skipped = {}, {}
    for f in sorted(root.glob("*/*/*_gpp.nc*")):
        name = f.parent.parent.name
        try:
            ds = _open_nc(f, cache)
            da = ds["gpp"]
            if len(da.dims) != 3 or da.dims[0] != "time" or "lat" not in da.dims[1].lower():
                raise ValueError(f"gpp dims {da.dims}, expected (time, lat, lon)")
            if not _is_kg_m2_s(da.attrs.get("units", "")):
                raise ValueError(f"units {da.attrs.get('units')!r}")
            years, mon = monthly_by_year(da, ds, window)
            mon = mon * KG_M2_S_TO_G_M2_D
            lat, lon = _axis(ds, da.dims[1], "lat"), _axis(ds, da.dims[2], "lon")
            seas = {s: season_mean(mon, years, s, window) for s in SEASONS}
            lf, src = trendy_land_fraction(f.parent.parent, lat, lon, np.isfinite(seas["ANN"]), window)
            n_spike = int(np.sum(mon > SPIKE_G_M2_D))
            if n_spike:
                src += f"; {n_spike} cell-months > {SPIKE_G_M2_D:g} gC/m2/d kept"
            used[name] = ({s: remap_valid_mean(v, lat, lon, dst_lat, dst_lon, lf) for s, v in seas.items()},
                          total_pgc_yr(seas["ANN"], lat, lon, lf), src)
        except Exception as e:  # noqa: BLE001 -- every exclusion is reported by name
            skipped[name] = f"{type(e).__name__}: {e}"
    return used, skipped


# --------------------------------------------------------------------------- figures
def _panel(ax, lon, lat, f, title, cmap, vmin, vmax, held=None):
    import cartopy.crs as ccrs

    im = ax.pcolormesh(lon, lat, f, transform=ccrs.PlateCarree(), cmap=cmap, vmin=vmin, vmax=vmax,
                       shading="auto")
    if held is not None:
        ax.pcolormesh(lon, lat, np.where(held, 1.0, np.nan), transform=ccrs.PlateCarree(),
                      cmap="Greys", vmin=0, vmax=2, shading="auto")
    ax.coastlines(lw=0.4)
    ax.set_extent([-180, 180, LAT_MIN, 90], crs=ccrs.PlateCarree())
    ax.set_title(title, fontsize=8)
    return im


NEGATIVE_COLOUR = "#CC79A7"   # Okabe-Ito reddish purple: values below 0 on non-negative (abs) panels


def _grid_figure(rows, lat, lon, path, suptitle, units):
    """rows: list of [(title, field, kind, held_mask_or_None) or None]; kind abs (non-negative: sequential, negatives at the floor)/signed (zero-centred)/diff/spread/frac."""
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    nr, nc = len(rows), max(len(r) for r in rows)
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.4 * nr), squeeze=False,
                            subplot_kw={"projection": ccrs.Robinson()})
    for r, row in enumerate(rows):
        absf = [p[1] for p in row if p is not None and p[2] == "abs"]
        hi = float(np.nanpercentile(np.abs(np.stack(absf)), 98)) if absf else 1.0
        sgnf = [p[1] for p in row if p is not None and p[2] == "signed"]
        hs = float(np.nanpercentile(np.abs(np.stack(sgnf)), 98)) if sgnf else 1.0
        for c in range(nc):
            ax = axs[r, c]
            p = row[c] if c < len(row) else None
            if p is None:
                ax.set_visible(False)
                continue
            title, f, kind, held = p
            if kind == "diff":
                d = float(np.nanpercentile(np.abs(f), 98)) or 1.0
                im = _panel(ax, lon, lat, f, title, "PuOr", -d, d, held)
            elif kind in ("spread", "frac"):
                im = _panel(ax, lon, lat, f, title, "cividis", 0.0, float(np.nanpercentile(f, 98)) or 1.0)
            elif kind == "signed":
                im = _panel(ax, lon, lat, f, title, "PuOr", -(hs or 1.0), hs or 1.0, held)
            elif kind == "abs":
                seq = plt.get_cmap("viridis").copy()
                seq.set_under(NEGATIVE_COLOUR)          # negative GPP/Reco stays visible, not drawn as 0
                im = _panel(ax, lon, lat, f, title, seq, 0.0, hi or 1.0, held)
            else:
                raise ValueError(f"unknown panel kind {kind!r}")
            fig.colorbar(im, ax=ax, shrink=0.75, extend="neither" if kind == "frac" else "both",
                         label="fraction of steps" if kind == "frac" else units)
    fig.suptitle(suptitle, fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-root", type=Path, required=True, help="dir holding seg<YYYY>/ tapes")
    ap.add_argument("--gcb-root", type=Path, required=True, help="GCB2026 data root (refs/, trendy_gpp/)")
    ap.add_argument("--cache", type=Path, required=True, help="scratch dir for decompressed TRENDY files")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import xarray as xr

    a.out_dir.mkdir(parents=True, exist_ok=True)
    years, mod, lat, lon, landf = load_model(a.run_root)
    keep = lat[:, None] >= LAT_MIN
    gpp, nbp, held_m = mod["GPP"], mod["NBP"], mod["reverted_carbon"]
    reco = gpp - nbp

    def model_seas(x, window):
        return {s: np.where(keep, season_mean(x, years, s, window), np.nan) for s in SEASONS}

    lines = [f"legoESM-land default-parameter baseline, model years {years.min()}-{years.max()}",
             "totals PgC/yr, native grids, lat >= -60; model NBP has no fire/LUC"]
    held_ann = model_seas(held_m, TRENDY_WINDOW)["ANN"]
    held = held_ann > HELD_MASK
    area = cell_area_m2(lat_edges(lat), lon) * landf
    share = float(np.nansum(np.where(held, area, 0.0)) / np.nansum(np.where(np.isfinite(held_ann), area, 0.0)))
    lines.append(f"carbon-held cells (> {HELD_MASK:.0%} of steps, {TRENDY_WINDOW}): "
                 f"{share:.2%} of land area; NBP and Reco greyed there")

    # --- vs TRENDY S3 + SLAND, 2016-2023
    w = TRENDY_WINDOW
    mg, mn, mr = model_seas(gpp, w), model_seas(nbp, w), model_seas(reco, w)
    for k, v in (("GPP", mg), ("NBP", mn), ("Reco", mr)):
        lines.append(f"model {k} {w[0]}-{w[1]}: {total_pgc_yr(v['ANN'], lat, lon, landf):+.2f}")
    tr, skipped = load_trendy_gpp(a.gcb_root / "trendy_gpp", a.cache, w, lat, lon)
    if not tr:
        raise SystemExit(f"no readable TRENDY gpp: {skipped}")
    tr_mean = {s: np.nanmean(np.stack([m[0][s] for m in tr.values()]), 0) for s in SEASONS}
    tr_sd = {s: np.nanstd(np.stack([m[0][s] for m in tr.values()]), 0) for s in SEASONS}
    tot = np.array([m[1] for m in tr.values()])
    n_fb = sum(m[2].startswith("fallback") for m in tr.values())
    lines.append(f"TRENDY S3 GPP {w[0]}-{w[1]}: {tot.mean():.2f} +- {tot.std():.2f} ({len(tr)} models, "
                 f"per m2 of land; {n_fb} without a usable land fraction use 1 on their gpp cells)")
    lines += [f"  {k}: {m[1]:.2f}  [{m[2]}]" for k, m in tr.items()]
    lines += [f"  excluded {k}: {r}" for k, r in skipped.items()]

    an = xr.open_dataset(a.gcb_root / "refs" / "gcb2026_sland_2methods_1990-2025_maps.nc")
    sl = an["SLAND_S3mS4aS0"].sel(time=an.time.dt.year.isin(np.arange(w[0], w[1] + 1)))  # annual maps
    if sl.sizes["time"] != w[1] - w[0] + 1:
        raise SystemExit(f"SLAND maps miss years of {w}")
    sl_mean = sl.mean("time").values * KG_M2_S_TO_G_M2_D
    lines.append(f"GCB2026 SLAND (S3-S4+S0) {w[0]}-{w[1]}, sum of the maps, above the budget's total (plot_gcb2026_reference.py): "
                 f"{total_pgc_yr(sl_mean, an.lat.values, an.lon.values):+.2f}")
    sl_fill = np.where(sl_mean == 0.0, np.nan, sl_mean)                      # vote 18
    sl_m = np.where(keep, remap_valid_mean(sl_fill, an.lat.values, an.lon.values, lat, lon), np.nan)
    sl_m = np.where(np.isfinite(mn["ANN"]), sl_m, np.nan)

    u = "gC m$^{-2}$ d$^{-1}$"
    tm = {s: np.where(np.isfinite(mg[s]), tr_mean[s], np.nan) for s in SEASONS}
    ts = {s: np.where(np.isfinite(mg[s]), tr_sd[s], np.nan) for s in SEASONS}
    rows = [[("legoESM GPP", mg["ANN"], "abs", None), (f"TRENDY S3 mean ({len(tr)}; {n_fb} land frac=1)", tm["ANN"], "abs", None),
             ("legoESM - TRENDY", mg["ANN"] - tm["ANN"], "diff", None), ("TRENDY SD", ts["ANN"], "spread", None)],
            [("legoESM NBP (no fire/LUC)", mn["ANN"], "signed", held), ("GCB SLAND S3-S4+S0", sl_m, "signed", None),
             ("legoESM - SLAND", mn["ANN"] - sl_m, "diff", held), None],
            [("legoESM Reco = GPP - NBP", mr["ANN"], "abs", held),
             ("carbon-held fraction of steps", held_ann, "frac", None), None, None]]
    _grid_figure(rows, lat, lon, a.out_dir / "gcb2026_baseline_annual.png",
                 f"Annual mean {w[0]}-{w[1]}; grey = carbon-held > {HELD_MASK:.0%}", u)
    _grid_figure([[(f"legoESM GPP {s}", mg[s], "abs", None), (f"TRENDY S3 {s}", tm[s], "abs", None),
                   (f"legoESM - TRENDY {s}", mg[s] - tm[s], "diff", None), (f"TRENDY SD {s}", ts[s], "spread", None)]
                  for s in ("DJF", "MAM", "JJA", "SON")],
                 lat, lon, a.out_dir / "gcb2026_baseline_gpp_seasonal_trendy.png",
                 f"GPP by season {w[0]}-{w[1]} (DJF = Dec of previous year)", u)
    _grid_figure([[(f"legoESM NBP {s} (no fire/LUC)", mn[s], "signed", held), (f"legoESM Reco {s}", mr[s], "abs", held)]
                  for s in ("DJF", "MAM", "JJA", "SON")],
                 lat, lon, a.out_dir / "gcb2026_baseline_nbp_reco_seasonal.png",
                 f"NBP and Reco by season {w[0]}-{w[1]}; grey = carbon-held > {HELD_MASK:.0%}", u)

    # --- vs FLUXCOM-X-BASE, 2016-2021
    w = FLUXCOM_WINDOW
    fx_files = sorted((a.gcb_root / "refs" / "fluxcom_x").glob("GPP_*_050_monthly.nc"))
    fx = xr.concat([xr.open_dataset(f, decode_times=False) for f in fx_files], dim="time",
                   data_vars="minimal", coords="minimal", compat="override")
    if fx["GPP"].attrs.get("units", "").replace(" ", "") != "gCm-2d-1":
        raise SystemExit(f"FLUXCOM GPP units {fx['GPP'].attrs.get('units')!r}")
    fyears, fmon = monthly_by_year(fx["GPP"], fx, w)
    fseas = {s: season_mean(fmon, fyears, s, w) for s in SEASONS}
    lines.append(f"FLUXCOM-X-BASE GPP {w[0]}-{w[1]}: "
                 f"{total_pgc_yr(fseas['ANN'], fx.lat.values, fx.lon.values, fx.land_fraction.values):.2f}")
    mg2 = model_seas(gpp, w)
    lines.append(f"model GPP {w[0]}-{w[1]}: {total_pgc_yr(mg2['ANN'], lat, lon, landf):.2f}")
    fm = {s: np.where(np.isfinite(mg2[s]),
                      remap_valid_mean(fseas[s], fx.lat.values, fx.lon.values, lat, lon), np.nan) for s in SEASONS}
    _grid_figure([[(f"legoESM GPP {s}", mg2[s], "abs", None), (f"FLUXCOM-X-BASE {s}", fm[s], "abs", None),
                   (f"legoESM - FLUXCOM {s}", mg2[s] - fm[s], "diff", None)] for s in SEASONS],
                 lat, lon, a.out_dir / "gcb2026_baseline_gpp_fluxcom.png",
                 f"GPP vs FLUXCOM-X-BASE {w[0]}-{w[1]} (DJF = Dec of previous year)", u)

    summary = "\n".join(lines)
    (a.out_dir / "gcb2026_baseline_summary.txt").write_text(summary + "\n")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
