"""Eddy-induced (bolus) transport from CESM2's archived overturning streamfunction.

CESM2 moves tracers with the resolved velocity plus the velocity of its
mesoscale eddy parameterisation. Only the resolved part is in `uo`, `vo`, `wo`;
the parameterised part is archived as a zonally integrated streamfunction,

    msftmzmpa(time, basin, lev, lat)   [kg s-1]   mesoscale (Gent-McWilliams)
    msftmzsmpa(...)                               submesoscale (mixed layer)

In the Southern Ocean the eddy-induced cell opposes the wind-driven upwelling,
so a model driven by the resolved flow alone brings up too much deep water.

psi(lat, z) is the northward transport between the surface and depth z, which
is also the upward transport through depth z summed over everything south of
that latitude. From it, on the model grid,

    northward transport through a latitude face, layer k :  psi[k+1] - psi[k]
    upward transport through interface k, latitude row j :  psi[k, j+1] - psi[k, j]

Both are spread evenly over the open faces (cells) of that latitude and level,
because the archive holds no zonal structure. The two satisfy continuity by
construction; the level-by-level flow correction (flowfix.LevelSolver) then
removes what the land mask leaves over.
"""
from __future__ import annotations

import os

import numpy as np

RHO0 = 1026.0          # kg m-3, the density CESM2 uses to convert Sv to kg s-1
SV = 1.0e6             # m3 s-1


def streamfunction(variables, g, year0, year1, out_dir, verbose=True):
    """(12, nz+1, ny+1) monthly climatology of the global streamfunction [m3 s-1] at model interfaces and latitude faces."""
    import marbl_cesm2 as c2
    tag = "+".join(variables)
    cache = os.path.join(out_dir, f"cesm2psi_{tag}_{g.res:g}deg_nz{g.nz}_{year0}-{year1}.npz")
    if os.path.exists(cache):
        return np.load(cache)["psi"]
    total = np.zeros((12, g.nz + 1, g.ny + 1))
    for var in variables:
        ds = c2.open_var(var)
        da = ds[var].isel(basin=2)                                   # 0 Atlantic-Arctic, 1 Indo-Pacific, 2 global
        lat = np.asarray(ds["lat"].values, float)
        lev = np.asarray(ds["lev"].values, float)
        lev = lev / 100.0 if lev.max() > 1.0e4 else lev              # CESM2 writes this axis in cm
        acc, cnt = np.zeros((12, lev.size, lat.size)), 0
        for y in range(year0, year1 + 1):
            arr = np.asarray(da.sel(time=slice(f"{y}-01-01", f"{y}-12-31")).values, float)
            if arr.shape[0] != 12:
                raise RuntimeError(f"CESM2 {var} {y}: {arr.shape[0]} months, expected 12")
            acc += np.where(np.abs(arr) < 1.0e19, arr, 0.0)           # zero in land and below the sea floor
            cnt += 1
        ds.close()
        src = acc / cnt / RHO0
        total += np.stack([to_model_grid(src[m], lev, lat, g) for m in range(12)])
        if verbose:
            print(f"    CESM2 {var} {year0}-{year1} read: {lev.size} levels to {lev.max():.0f} m, {lat.size} latitudes", flush=True)
    np.savez_compressed(cache, psi=total.astype(np.float32))
    return total


def to_model_grid(src, lev, lat, g):
    """(nlev, nlat) -> (nz+1, ny+1): linear in latitude, then in depth; zero outside the source."""
    a = np.stack([np.interp(g.lat_f, lat, src[k], left=0.0, right=0.0) for k in range(lev.size)])     # (nlev, ny+1)
    return np.stack([np.interp(g.zw, lev, a[:, j], left=0.0, right=0.0) for j in range(g.ny + 1)], axis=1)


def velocities(psi, g, masks):
    """Zonally uniform eddy-induced velocities and the streamfunction they realise.

    psi (12, nz+1, ny+1) [m3 s-1]. Returns
        vstar (12, nz, ny+1)   northward velocity on open v-faces        [m/d]
        wstar (12, nz+1, ny)   upward velocity on open interfaces        [m/d]
        psi_m (12, nz+1, ny+1) the streamfunction after closing it on the model's land mask [m3 s-1]

    At every latitude the net northward transport is removed in proportion to the open
    face area, as the walls at the northern and southern edges require; a domain that
    stops above the sea floor is closed in the same way.
    """
    Av = (np.asarray(g.Ay) * masks["v_open"]).sum(-1)                 # (nz, ny+1) open area of each latitude face
    Aw = (np.asarray(g.Ah)[None] * masks["w_open"]).sum(-1)           # (nz+1, ny) open area of each interface
    T = (psi[:, 1:] - psi[:, :-1]) * (Av > 0)[None]                   # (12, nz, ny+1) northward, m3 s-1
    tot = Av.sum(0)
    T = T - T.sum(1, keepdims=True) * (Av / np.where(tot > 0, tot, 1.0))[None]
    psi_m = np.zeros_like(psi, dtype=float)
    psi_m[:, 1:] = np.cumsum(T, axis=1)
    Wb = (psi_m[:, :, 1:] - psi_m[:, :, :-1]) * (Aw > 0)[None]        # (12, nz+1, ny) upward, m3 s-1
    vstar = T * 86400.0 / np.where(Av > 0, Av, 1.0)[None]
    wstar = Wb * 86400.0 / np.where(Aw > 0, Aw, 1.0)[None]
    return vstar, wstar, psi_m


def describe(psi_m, wstar, wo_interfaces, g, masks, depth=200.0, lat0=-65.0, lat1=-50.0):
    """One line for the log: the Southern Ocean eddy cell and what it does to the upwelling."""
    k = int(np.argmin(np.abs(g.zw - depth)))
    rows = (g.lat_c >= lat0) & (g.lat_c <= lat1)
    A = np.asarray(g.Ah) * masks["w_open"][k]
    eul = float((np.nan_to_num(wo_interfaces)[k] * A)[rows].sum() / 86400.0 / SV)
    edd = float((wstar.mean(0)[k][:, None] * A)[rows].sum() / 86400.0 / SV)
    so = (g.lat_f >= -65.0) & (g.lat_f <= -40.0)
    p = psi_m.mean(0)[:, so] / SV
    kk, jj = np.unravel_index(int(np.argmax(np.abs(p))), p.shape)
    return (f"  eddy-induced overturning: Southern Ocean extreme {p[kk, jj]:+.1f} Sv at {g.lat_f[so][jj]:.0f} deg, {g.zw[kk]:.0f} m "
            f"(negative opposes the wind-driven cell); upwelling through {g.zw[k]:.0f} m between {-lat0:.0f} and {-lat1:.0f} S: "
            f"{eul:+.1f} Sv resolved, {edd:+.1f} Sv eddy-induced, {eul + edd:+.1f} Sv together")


def synthetic_psi(g):
    """A stand-in cell (clockwise in the south, weaker and reversed in the north) to exercise the code without files."""
    y = np.asarray(g.lat_f, float)[None, :]
    z = np.asarray(g.zw, float)[:, None]
    H = float(g.zw[-1])
    shape = np.sin(np.pi * np.clip(z / H, 0.0, 1.0))
    cell = -12.0 * np.exp(-((y + 50.0) / 12.0) ** 2) + 3.0 * np.exp(-((y - 40.0) / 10.0) ** 2)
    return np.repeat((cell * shape * SV)[None], 12, 0)
