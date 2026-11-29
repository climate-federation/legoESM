"""Monthly climatologies of CESM2 (CMIP6 Omon) fields on the model grid.

Used to give the offline model the iron and light that CESM2's own MARBL saw:

    dfe     dissolved iron                 -> nudging target, nM
    fsfe    surface downward iron flux     -> umol Fe m-2 d-1
    rsntds  net shortwave into the ocean   -> W m-2

and, for evaluation, CESM2's own biogeochemistry on the same circulation.
Files are read from the archive the NumPy model already uses
(/work/ik1017/CMIP6/data/CMIP6/CMIP/NCAR/CESM2/historical/r1i1p1f1/Omon) and
cached in /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/.
"""
from __future__ import annotations

import os

import numpy as np

# variable -> (factor to model units, description)
UNITS = dict(
    dfe=(1.0e6, "nM"), fsfe=(1.0e6 * 86400.0, "umol Fe m-2 d-1"), rsntds=(1.0, "W m-2"),
    no3=(1.0e3, "mmol m-3"), po4=(1.0e3, "mmol m-3"), si=(1.0e3, "mmol m-3"), nh4=(1.0e3, "mmol m-3"),
    chl=(1.0e6, "mg m-3"), intpp=(1.0e3 * 86400.0, "mmol C m-2 d-1"), epc100=(1.0e3 * 86400.0, "mmol C m-2 d-1"),
    fgco2=(1.0e3 / 12.011e-3 * 86400.0 * 1.0e-3, "mol C m-2 d-1"), zooc=(1.0e3, "mmol C m-3"), phyc=(1.0e3, "mmol C m-3"),
    wo=(86400.0, "m/d"), dissic=(1.0e3, "mmol m-3"), talk=(1.0e3, "meq m-3"), o2=(1.0e3, "mmol m-3"),
    phypico=(1.0e3, "mmol C m-3"), phydiat=(1.0e3, "mmol C m-3"), phydiaz=(1.0e3, "mmol C m-3"),
    chlpico=(1.0e6, "mg m-3"), chldiat=(1.0e6, "mg m-3"), chldiaz=(1.0e6, "mg m-3"),
)

# CESM2 variable -> model tracer, for starting the model from CESM2's own state
STATE_MAP = (("no3", "NO3"), ("po4", "PO4"), ("si", "SiO3"), ("nh4", "NH4"), ("dfe", "Fe"), ("dissic", "DIC"),
             ("talk", "ALK"), ("phypico", "spC"), ("phydiat", "diatC"), ("phydiaz", "diazC"),
             ("chlpico", "spChl"), ("chldiat", "diatChl"), ("chldiaz", "diazChl"), ("zooc", "zooC"))


def snapshot(var, g, year, month, out_dir, root=None, verbose=True):
    """One monthly mean (month = 1..12; 0 = the annual file of that year) on the model grid, model units."""
    import marbl_cesm2 as c2
    import marbl_global as mg
    cache = os.path.join(out_dir, f"cesm2snap_{var}_{g.res:g}deg_nz{g.nz}_{year}-{month:02d}.npz")
    if os.path.exists(cache):
        return np.load(cache)["field"]
    ds = c2.open_var(var, root)
    da = ds[var].sel(time=slice(f"{year}-01-01", f"{year}-12-31"))
    arr = np.asarray(da.isel(time=max(month - 1, 0)).values, float)
    arr = np.where(np.abs(arr) < 1.0e19, arr, np.nan)
    slat, slon = np.asarray(ds["lat"].values, float), np.asarray(ds["lon"].values, float)
    if slat.ndim == 1:
        slon, slat = np.meshgrid(slon, slat)
    idx, w = c2.build_weights(slat, slon, g.lat_c, g.lon_c, verbose=False,
                              cache=os.path.join(out_dir, f"cesm2_w_{slat.shape[0]}x{slat.shape[1]}_{g.res:g}deg.npz"))
    hor = c2.apply_weights(arr, idx, w, (g.ny, g.nx))
    if "lev" in da.dims:
        lev = np.asarray(ds["lev"].values, float)
        lev = lev / 100.0 if lev.max() > 1.0e4 else lev
        hor = mg._interp_levels(lev, hor, g.zc)
    ds.close()
    field = (hor * UNITS.get(var, (1.0, ""))[0]).astype(np.float32)
    np.savez_compressed(cache, field=field)
    if verbose:
        print(f"    CESM2 {var} {year}-{month:02d}: mean {np.nanmean(field):.4g} {UNITS.get(var, (1.0, ''))[1]}", flush=True)
    return field


def climatology(var, g, year0, year1, out_dir, verbose=True):
    """(12, ny, nx) or (12, nz, ny, nx) monthly climatology of one variable, NaN where CESM2 has land."""
    import marbl_cesm2 as c2
    import marbl_global as mg
    cache = os.path.join(out_dir, f"cesm2clim_{var}_{g.res:g}deg_nz{g.nz}_{year0}-{year1}.npz")
    if os.path.exists(cache):
        return np.load(cache)["clim"]
    ds = c2.open_var(var)
    da = ds[var]
    slat, slon = np.asarray(ds["lat"].values, float), np.asarray(ds["lon"].values, float)
    if slat.ndim == 1:
        slon, slat = np.meshgrid(slon, slat)
    idx, w = c2.build_weights(slat, slon, g.lat_c, g.lon_c, verbose=False,
                              cache=os.path.join(out_dir, f"cesm2_w_{slat.shape[0]}x{slat.shape[1]}_{g.res:g}deg.npz"))
    three_d = "lev" in da.dims
    if three_d:
        lev = np.asarray(ds["lev"].values, float)
        lev = lev / 100.0 if lev.max() > 1.0e4 else lev
    acc, cnt = None, 0
    for y in range(year0, year1 + 1):
        arr = np.asarray(da.sel(time=slice(f"{y}-01-01", f"{y}-12-31")).values, float)
        if arr.shape[0] != 12:
            raise RuntimeError(f"CESM2 {var} {y}: {arr.shape[0]} months, expected 12")
        arr = np.where(np.abs(arr) < 1.0e19, arr, np.nan)
        hor = c2.apply_weights(arr, idx, w, (g.ny, g.nx))          # (12, [nlev,] ny, nx)
        if three_d:
            hor = np.stack([mg._interp_levels(lev, hor[m], g.zc) for m in range(12)])
        acc = hor if acc is None else acc + hor
        cnt += 1
        if verbose:
            print(f"    CESM2 {var} {y} read", flush=True)
    ds.close()
    clim = (acc / cnt * UNITS.get(var, (1.0, ""))[0]).astype(np.float32)
    np.savez_compressed(cache, clim=clim)
    if verbose:
        print(f"  CESM2 {var}: {clim.shape}, mean {np.nanmean(clim):.4g} {UNITS.get(var, (1.0, ''))[1]}, "
              f"range {np.nanmin(clim):.3g} to {np.nanmax(clim):.3g}  -> {cache}")
    return clim
