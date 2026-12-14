#!/usr/bin/env python
"""Add the CESM2.1 / MARBL interior Fe sources to the eORCA1 MARBL forcing file.

    fesedflux  [mmol Fe/m^2/s per layer] <- fesedflux_total_reduce_oxic_POP_gx1v7.c200618.nc : FESEDFLUXIN
                                           (micromol/m^2/d; total = oxic + reduced, as CESM2.1 uses it)
    feventflux [mmol Fe/m^2/s per layer] <- feventflux_gx1v6_5gmol_cesm1_97_2017.nc : FESEDFLUXIN
                                           (no units attribute; POP reads it with the same scale factor
                                           1.1574e-6 nmol/cm^2/s per umol/m^2/d, i.e. micromol/m^2/d;
                                           the global integral must come out at 5 Gmol Fe/yr -- checked)

Regridding (3-D, mass conserving): every POP source cell with a non-zero flux carries a mass
rate flux * TAREA.  That mass is deposited into the nearest *wet* eORCA1 T-column (unit-sphere
kd-tree), at the eORCA1 level whose [gdepw_1d(k), gdepw_1d(k+1)) bin contains the POP layer
centre z_t, clamped to that column's bottom wet level.  Mass is then divided by the eORCA1 cell
area (e1t*e2t) -> flux per layer.  The global integral is conserved exactly (printed).

The two fields are written as float32 (z, y, x) into a copy of the existing forcing file
(dust_flux, iron_flux, nox_flux, nhy_flux[, ifrac] are kept unchanged).

Usage (login node):
    /work/bb1596/b384036/b384036/envs/legoesm_main/bin/python \
        /work/bb1596/b384036/diffESM/legoesm_main_nov10/scripts/data/build_marbl_fesed_eorca1.py \
        --mesh /work/bb1596/b384036/diffESM/legoesm_main_nov10/data/grids/eORCA1.2_mesh_mask.nc \
        --src  /work/bb1596/b384036/data/bgc_obs/cesm_forcing \
        --base /work/bb1596/b384036/diffESM/data/bgc_init/marbl_forcing_eorca1_v2.nc \
        --out  /work/bb1596/b384036/diffESM/data/bgc_init/marbl_forcing_eorca1_v3.nc
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

SEC_PER_YEAR = 365.0 * 86400.0
UMOL_M2_D_TO_MMOL_M2_S = 1.0e-3 / 86400.0

SOURCES = {
    "fesedflux":  ("fesedflux_total_reduce_oxic_POP_gx1v7.c200618.nc", "FESEDFLUXIN"),
    "feventflux": ("feventflux_gx1v6_5gmol_cesm1_97_2017.nc", "FESEDFLUXIN"),
}


def _xyz(lat, lon):
    la, lo = np.deg2rad(np.asarray(lat, np.float64)), np.deg2rad(np.asarray(lon, np.float64))
    c = np.cos(la)
    return np.stack([c * np.cos(lo), c * np.sin(lo), np.sin(la)], -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--src", required=True, help="directory with the CESM forcing files")
    ap.add_argument("--base", required=True, help="existing marbl_forcing_eorca1*.nc (copied, fields added)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # ---------------------------------------------------------------- target grid
    mesh = xr.open_dataset(args.mesh, decode_times=False)
    lat2d = np.squeeze(np.asarray(mesh["nav_lat"].values))
    lon2d = np.squeeze(np.asarray(mesh["nav_lon"].values))
    tmask = np.squeeze(np.asarray(mesh["tmask"].values))            # (z, y, x)
    nz, ny, nx = tmask.shape
    kbot = tmask.sum(0).astype(int)                                  # wet levels per column (0 = land)
    wet = kbot > 0
    area = np.squeeze(np.asarray(mesh["e1t"].values)) * np.squeeze(np.asarray(mesh["e2t"].values))
    gdepw = np.squeeze(np.asarray(mesh["gdepw_1d"].values))         # (z,) layer-top depth [m]
    zbins = np.append(gdepw, 1.0e9)                                  # layer k covers [zbins[k], zbins[k+1])
    print(f"target grid (z,y,x)=({nz},{ny},{nx}), wet columns {wet.sum()}, "
          f"ocean area {area[wet].sum()*1e-12:.2f} e6 km^2")
    wet_idx = np.flatnonzero(wet.ravel())
    tree = cKDTree(_xyz(lat2d.ravel()[wet_idx], lon2d.ravel()[wet_idx]))

    # ---------------------------------------------------------------- source grid (POP gx1v6/v7)
    src_dir = Path(args.src)
    sed = xr.open_dataset(src_dir / SOURCES["fesedflux"][0], decode_times=False)
    tlat = np.asarray(sed["TLAT"].values, np.float64)
    tlon = np.asarray(sed["TLONG"].values, np.float64)
    tarea = np.asarray(sed["TAREA"].values, np.float64) * 1e-4      # cm^2 -> m^2
    z_t = np.asarray(sed["z_t"].values, np.float64) * 1e-2           # cm -> m
    kmt = np.asarray(sed["KMT"].values)
    # nearest wet eORCA1 column for every POP cell, and the eORCA1 level of every POP layer
    _, near = tree.query(_xyz(tlat.ravel(), tlon.ravel()), k=1)
    near_col = wet_idx[near].reshape(tlat.shape)                     # flat (y*x) index on eORCA1
    k_tgt = np.clip(np.searchsorted(zbins, z_t, side="right") - 1, 0, nz - 1)   # (60,)

    out = {}
    for name, (fname, var) in SOURCES.items():
        ds = xr.open_dataset(src_dir / fname, decode_times=False)
        a = np.asarray(ds[var].values, np.float64)                   # (60, 384, 320) umol/m^2/d
        a = np.where(np.isfinite(a) & (np.abs(a) < 1e30), a, 0.0)
        a = np.where(a > 0.0, a, 0.0)
        mass = a * tarea[None] * UMOL_M2_D_TO_MMOL_M2_S              # mmol/s per source cell
        src_tot = mass.sum() * SEC_PER_YEAR * 1e-12                  # Gmol/yr
        fld_mass = np.zeros((nz, ny * nx))
        kb_flat = kbot.ravel()
        for ks in range(a.shape[0]):
            sel = mass[ks] > 0.0
            if not sel.any():
                continue
            cols = near_col[sel]
            kk = np.minimum(k_tgt[ks], kb_flat[cols] - 1)             # clamp to the column's bottom cell
            np.add.at(fld_mass, (kk, cols), mass[ks][sel])
        fld = (fld_mass / area.ravel()[None]).reshape(nz, ny, nx)
        fld = np.where(tmask > 0.5, fld, 0.0)
        tgt_tot = (fld * area[None]).sum() * SEC_PER_YEAR * 1e-12
        nzc = int((fld.sum(0) > 0).sum())
        print(f"  {name:10s} <- {fname}:{var}  source {src_tot:7.3f} Gmol Fe/yr -> target {tgt_tot:7.3f} "
              f"Gmol Fe/yr (ratio {tgt_tot/src_tot:.5f}); non-zero columns {nzc}; "
              f"max {fld.max():.3e} mmol/m^2/s; depth of mass centre "
              f"{(fld*area[None]).sum((1,2)) @ np.squeeze(mesh['gdept_1d'].values) / (fld*area[None]).sum():.0f} m")
        out[name] = fld.astype(np.float32)

    # ---------------------------------------------------------------- write
    base = xr.open_dataset(args.base, decode_times=False).load()
    if (base.sizes["y"], base.sizes["x"]) != (ny, nx):
        raise ValueError(f"{args.base} is {base.sizes['y']}x{base.sizes['x']}, mesh is {ny}x{nx}")
    for name, fld in out.items():
        base[name] = xr.DataArray(fld, dims=("z", "y", "x"),
                                  attrs=dict(units="mmol Fe m-2 s-1",
                                             long_name={"fesedflux": "sedimentary Fe source per layer",
                                                        "feventflux": "hydrothermal Fe source per layer"}[name],
                                             coordinates="nav_lat nav_lon"))
    base["z"] = xr.DataArray(np.squeeze(mesh["gdept_1d"].values).astype(np.float32), dims=("z",),
                             attrs=dict(units="m", long_name="eORCA1 layer-centre depth (gdept_1d)"))
    base.attrs["fe_interior_sources"] = (
        "fesedflux <- fesedflux_total_reduce_oxic_POP_gx1v7.c200618.nc:FESEDFLUXIN (total); "
        "feventflux <- feventflux_gx1v6_5gmol_cesm1_97_2017.nc:FESEDFLUXIN; umol/m2/d -> mmol/m2/s; "
        "3-D mass-conserving nearest-wet-column deposit, level by gdepw_1d bins clamped to the column bottom")
    enc = {v: {"zlib": True, "complevel": 4} for v in base.data_vars}
    base.to_netcdf(args.out, encoding=enc)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
