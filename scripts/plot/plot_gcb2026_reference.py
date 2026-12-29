"""GCB2026 land-carbon reference figures: the DGVM ensemble means (23 models).

Maps (2016-2025 mean): SLAND (S3-S4+S0), CO2- and climate-driven land flux,
bookkeeping land-use flux. Global and band totals (north > 30N, tropics,
south < 30S) per year 1990-2025 for both GCB SLAND definitions (S2, and
S3-S4+S0). legoESM-land output is compared against these means.

The sums of these maps are NOT the budget's totals. The map file notes that they do
not match because of the regridding, and that some models need their own land-sea mask,
which only the budget's numbers take into account. For 2016-2025 the S3-S4+S0 maps
add up to 3.05 PgC/yr. The workbook (Global_Carbon_Budget_v2026.xlsx, sheet
"Terrestrial Sink") has 2.38 for the mean of the models (spread 0.84), and 2.52 for the
budget's land sink, which is that mean after two adjustments. Use the maps for
patterns and the workbook for totals.

Instrument check: the decadal SLAND map's global total must equal the
2016-2025 mean of the annual SLAND (S3-S4+S0) maps' totals to TOTAL_TOL.

Votes (author/GLM/codex): 365.25 d per year (A/A/B, 2026-12-02); check
tolerance 1e-3 relative (A/A/A, 2026-12-03; measured 7.7e-5).

Sign: positive = carbon INTO the land, except the land-use flux, which is
positive = emission to the atmosphere (as in the source file).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SECONDS_PER_YEAR = 365.25 * 86400.0
KG_M2_S_TO_G_M2_YR = 1e3 * SECONDS_PER_YEAR
KG_TO_G = 1e3
TOTAL_TOL = 1e-3
WINDOW = (2016, 2025)
BANDS = {"North (>30N)": (30.0, 90.0), "Tropics": (-30.0, 30.0), "South (<30S)": (-90.0, -30.0)}
OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")


def cell_area_m2(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    from legoesm.grids.latlon import build_uniform_latlon_grid_from_axes

    dlat = float(np.deg2rad(abs(lat_deg[1] - lat_deg[0])))
    dlon = float(np.deg2rad(abs(lon_deg[1] - lon_deg[0])))
    g = build_uniform_latlon_grid_from_axes(np.deg2rad(lat_deg), np.deg2rad(lon_deg), dlat, dlon,
                                            dtype=np.float64)
    return np.asarray(g.area, dtype=np.float64)


def map_total_pgc(field_gc_m2_yr: np.ndarray, area: np.ndarray) -> float:
    """Area-integral of a gC/m2/yr map in PgC/yr; NaN (ocean) cells excluded."""
    return float(np.nansum(field_gc_m2_yr * area) / 1e15)


def band_totals_pgc(field_gc_m2_yr: np.ndarray, area: np.ndarray, lat_deg: np.ndarray) -> dict:
    """Totals per BANDS band; a cell belongs to the band holding its centre latitude."""
    out = {}
    for name, (lo, hi) in BANDS.items():
        rows = (lat_deg >= lo) & (lat_deg < hi) if hi < 90 else (lat_deg >= lo)
        out[name] = map_total_pgc(field_gc_m2_yr[..., rows, :], area[rows, :])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gcb-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    import xarray as xr

    refs = a.gcb_root / "refs"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    to_gc = KG_M2_S_TO_G_M2_YR

    sl = xr.open_dataset(refs / "gcb2026_sland_2016-2025_maps.nc")
    dr = xr.open_dataset(refs / "Land_carbon_uptake_DGVMs_drivers_gridded_GCB2026_2016-2025_mean.nc")
    lu = xr.open_dataset(refs / "Landuse_carbon_flux_gridded_GCB2026_2016-2025_mean.nc")
    an = xr.open_dataset(refs / "gcb2026_sland_2methods_1990-2025_maps.nc")
    maps = [  # (title, lat, lon, gC/m2/yr)
        ("SLAND (S3-S4+S0), uptake +", sl.lat.values, sl.lon.values, sl.SLAND.values * to_gc),
        ("CO2-driven land flux, uptake +", dr.lat.values, dr.lon.values, dr.Landflux_CO2.values),
        ("Climate-driven land flux, uptake +", dr.lat.values, dr.lon.values, dr.Landflux_CLIM.values),
        ("Land-use flux (bookkeeping), emission +", lu.lat.values, lu.lon.values,
         lu.Landuse_Cflux.values * KG_TO_G),
    ]
    totals = {t: map_total_pgc(f, cell_area_m2(la, lo)) for t, la, lo, f in maps}

    years = an.time.dt.year.values
    lat = an.lat.values
    area = cell_area_m2(lat, an.lon.values)
    series = {}
    for v, label in (("SLAND_S2", "S2"), ("SLAND_S3mS4aS0", "S3-S4+S0")):
        f = an[v].values * to_gc
        series[label] = {"Global": np.array([map_total_pgc(x, area) for x in f])}
        for b in BANDS:
            series[label][b] = np.array([band_totals_pgc(x, area, lat)[b] for x in f])
    win = (years >= WINDOW[0]) & (years <= WINDOW[1])
    if win.sum() != WINDOW[1] - WINDOW[0] + 1:
        raise SystemExit(f"FAIL: annual file covers {years.min()}-{years.max()}, window {WINDOW}")
    annual_mean = float(series["S3-S4+S0"]["Global"][win].mean())
    decadal = totals[maps[0][0]]
    rel = abs(decadal - annual_mean) / abs(decadal)

    lines = [f"GCB2026 DGVM ensemble mean, {WINDOW[0]}-{WINDOW[1]} mean, PgC/yr",
             "sums of the maps, not the budget's totals (see the script)"]
    lines += [f"  {t}: {v:+.3f}" for t, v in totals.items()]
    for label, s in series.items():
        lines.append(f"  SLAND {label}: " + ", ".join(f"{k} {v[win].mean():+.3f}" for k, v in s.items()))
    lines.append(f"check: decadal map {decadal:+.5f} vs mean of annual maps {annual_mean:+.5f} "
                 f"(rel {rel:.1e}, tolerance {TOTAL_TOL:.0e})")
    summary = "\n".join(lines)
    (a.out_dir / "gcb2026_reference_summary.txt").write_text(summary + "\n")
    print(summary)
    if rel > TOTAL_TOL:
        raise SystemExit(f"FAIL: decadal vs annual SLAND totals differ by {rel:.1e} > {TOTAL_TOL:.0e}")

    fig, axs = plt.subplots(2, 2, figsize=(14, 7.5), subplot_kw={"projection": ccrs.Robinson()})
    for ax, (t, la, lo, f) in zip(axs.flat, maps):
        vmax = float(np.nanpercentile(np.abs(f), 98))
        im = ax.pcolormesh(lo, la, f, transform=ccrs.PlateCarree(), cmap="RdBu_r" if "emission" in t else "RdBu",
                           vmin=-vmax, vmax=vmax, shading="auto")
        ax.coastlines(lw=0.4)
        ax.set_title(f"{t}\n{WINDOW[0]}-{WINDOW[1]} mean, sum of the map {totals[t]:+.2f} PgC/yr", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.7, label="gC m$^{-2}$ yr$^{-1}$")
    fig.suptitle("GCB2026 reference maps (DGVM ensemble mean; land use: BLUE/LUCE/OSCAR mean)")
    fig.savefig(a.out_dir / "gcb2026_reference_maps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, (label, s) in zip(axs, series.items()):
        for (k, v), c in zip(s.items(), OKABE_ITO):
            ax.plot(years, v, color=c, lw=2.2 if k == "Global" else 1.4, label=f"{k} ({v[win].mean():+.2f})")
        ax.axhline(0, color="k", lw=0.5)
        ax.axvspan(WINDOW[0] - 0.5, WINDOW[1] + 0.5, color="0.9", zorder=0)
        ax.set(title=f"Land sink, GCB2026 DGVM mean, SLAND = {label}, sums of the maps", xlabel="year", ylabel="PgC/yr (uptake +)")
        ax.legend(fontsize=8, title=f"{WINDOW[0]}-{WINDOW[1]} mean", title_fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(a.out_dir / "gcb2026_reference_global.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
