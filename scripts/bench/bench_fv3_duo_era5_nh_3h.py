"""Dynamics-only 3 h advance from one ERA5 state: wall time + fp64 budgets.

The FV3 duo cube, NON-hydrostatic, no physics: water vapour rides as a
passive tracer (zvir = 0).  One process, one device, six-face layout.

Reports, in one ``[ADVANCE]`` line meant to be shared with other dycore
arms (MPAS later): seconds of wall per simulated 3 h (compile timed
separately, by one discarded step from the IC), devices, precision,
cells, levels.  Then ``[BUDGET]`` lines, start -> end relative change:
dry-air mass, water-vapour mass, total energy (the NH branch of FV3
``compute_total_energy``, the conservation audit's validated
``fv3_nh_column_energy``) and axial angular momentum (FV3 ``compute_aam``
on its own ``c2l_ord2`` geographic winds). The optional consv_te NH
correction is recorded in the resolved config.
The energy formula lives in the core.
``[RATE]`` adds the per-sample reader and
state-build time, GPU-seconds and samples per GPU-hour; ``[WIND]`` the
maximum wind and advective CFL at t = 0 and at the end.

``--plot-dir`` writes maps (t = 0 and 3 h: surface pressure, 500 hPa
height + wind, 500 hPa w; the 3 h surface-pressure change) and the
budget time series.  A non-finite state exits 2 with no timing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np

BUDGET_KEYS = ("dry_mass", "vapour_mass", "energy", "aam")


def _script(rel):
    """A sibling script as a module (reuse, not a second implementation)."""
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / rel
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OKABE_ITO = ("#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7")


def make_view(dyn, amat6):
    """Jitted geographic A-grid winds of a face bundle's state:
    ``(ua4, va4, ua2)`` -- the duo column view (order-4 c2l, for maps) and
    the order-2 metric-weighted ``c2l_ord2`` FV3's ``compute_aam`` uses
    (``fv_dynamics.F90:1284``), east component only."""
    import jax
    from legoesm.core.fv3_native_physics_coupling import column_view_sixface_jax
    from legoesm.grids.fv3_duo_halos import c2l_ord2_face

    n, ng, km, tab = dyn.grid.n, dyn.grid.ng, dyn.config.km, dyn.sixface_halo_tables
    c2l2 = jax.vmap(lambda u, v: c2l_ord2_face(u, v, tab)[0], in_axes=(-1, -1), out_axes=-1)
    fn = jax.jit(
        lambda st, a: (
            column_view_sixface_jax(st, tab, a, n=n, ng=ng, km=km)[2:] + (c2l2(st["u"], st["v"]),)
        )
    )
    amat6 = tuple(jax.numpy.asarray(a) for a in amat6)
    return lambda st: fn(st, amat6)


def budgets(dyn, bundle, view):
    """fp64 global totals of a FACE bundle: dry-air and vapour mass [kg],
    total energy [J] (FV3 NH ``compute_total_energy``: c_v T + interface-mean
    geopotential + w^2/2 + D-grid KE) and axial angular momentum
    [kg m^2/s]; FV3 constants throughout."""
    import jax.numpy as jnp
    from legoesm.core.conservation import global_area_sum
    from legoesm.core.fv3_dynamics import (
        fv3_nh_column_energy,
        ke_column_jax,
        total_energy_2d_nonhydrostatic_jax,
    )
    from legoesm.diagnostics.angular_momentum import aam_column_from_layer_mass
    from legoesm.grids.fv3_native_gridstruct import (
        FV3_CP_AIR,
        FV3_GRAV,
        FV3_OMEGA,
        FV3_RADIUS_M,
        FV3_RDGAS,
    )

    n, ng, km = dyn.grid.n, dyn.grid.ng, dyn.config.km
    ci = slice(ng, ng + n)
    gs = dyn.grid.ctx_np["gs6"]
    area = np.stack([np.asarray(g["area"])[ci, ci] for g in gs])
    lat = np.stack([np.asarray(g["agrid_lat"])[ci, ci] for g in gs])
    cells = SimpleNamespace(area=jnp.asarray(area))
    delp = jnp.asarray(bundle["state"]["delp"])[:, ci, ci]
    q = jnp.asarray(bundle["q"][0])[:, ci, ci]
    ua2 = view(bundle["state"])[2]
    aam = aam_column_from_layer_mass(
        ua2[:, ci, ci], delp, lat, area, FV3_RADIUS_M, g=FV3_GRAV, omega=FV3_OMEGA
    )
    st = bundle["state"]
    stk = lambda k: jnp.stack([jnp.asarray(g[k]) for g in gs])  # noqa: E731
    hs6 = dyn.grid.ctx_np.get("hs6")
    hs = (
        jnp.zeros((6, n, n))
        if hs6 is None
        else jnp.asarray(np.stack([np.asarray(h)[ci, ci] for h in hs6]))
    )
    pt = jnp.asarray(st["pt"])[:, ci, ci]
    cv = FV3_CP_AIR - FV3_RDGAS

    def ke_col(cpt):
        return ke_column_jax(
            delp,
            st["u"],
            st["v"],
            stk("rsin2"),  # noqa: E731
            stk("cosa_s"),
            cp_times=cpt,
            n=n,
            ng=ng,
        )

    tot = lambda col: float(global_area_sum(col, cells)) / FV3_GRAV  # noqa: E731
    masses = {
        "dry_mass": float(global_area_sum(jnp.sum(delp * (1.0 - q), -1), cells)) / FV3_GRAV,
        "vapour_mass": float(global_area_sum(jnp.sum(delp * q, -1), cells)) / FV3_GRAV,
        "aam": float(jnp.sum(aam)),
    }
    if "delz" not in st:
        # hydrostatic arm: FV3's hydrostatic compute_total_energy; cp T plus
        # its boundary terms is the same cv T + geopotential integral as the
        # NH total (hypsometric column), so the two arms are comparable.  The
        # lid height is the routine's own hypsometric phiz at the top.
        from legoesm.core.fv3_dynamics import total_energy_2d_hydrostatic_jax

        hs_full = (
            jnp.zeros((6, n + 2 * ng, n + 2 * ng))
            if hs6 is None
            else jnp.asarray(np.stack([np.asarray(h) for h in hs6]))
        )
        te0 = total_energy_2d_hydrostatic_jax(
            jnp.asarray(st["pt"]),
            jnp.asarray(st["delp"]),
            st["u"],
            st["v"],
            jnp.asarray(bundle["press"]["pe"]),
            jnp.asarray(bundle["press"]["peln"]),
            hs_full,
            stk("rsin2"),
            stk("cosa_s"),
            cp=FV3_CP_AIR,
            rg=FV3_RDGAS,
            n=n,
            ng=ng,
            km=km,
        )
        peln = jnp.asarray(bundle["press"]["peln"])  # (6, n, km+1, n)
        dln = jnp.transpose(peln[:, :, 1:, :] - peln[:, :, :-1, :], (0, 1, 3, 2))
        lid = float(dyn._ak[0]) * (hs + FV3_RDGAS * jnp.sum(pt * dln, -1))
        return {
            "energy": tot(te0),
            "lid_pv": tot(lid),
            "internal_energy": tot(jnp.sum(delp * cv * pt, -1)),
            "kinetic_energy": tot(ke_col(0.0)),
            **masses,
        }
    w = jnp.asarray(st["w"])[:, ci, ci]
    delz = jnp.asarray(st["delz"])
    te2 = fv3_nh_column_energy(pt, delp, delz, w, hs, ke_col, cv=cv, grav=FV3_GRAV)
    # the lid is a constant-pressure surface: moving it up by dz costs the
    # column ptop*dz of work, so E + ptop * (volume under the lid) is the
    # closed total; g*z_top = hs - g*sum(delz), in te2's units (x area / g)
    lid = float(dyn._ak[0]) * (hs - FV3_GRAV * jnp.sum(delz, -1))
    # the same integral's parts (potential = energy - internal - kinetic)
    hs_full = jnp.zeros_like(st["pt"][..., 0]) if hs6 is None else jnp.asarray(np.stack(hs6))
    h2 = total_energy_2d_nonhydrostatic_jax(
        st["pt"],
        st["delp"],
        st["u"],
        st["v"],
        st["delz"],
        st["w"],
        hs_full,
        stk("rsin2"),
        stk("cosa_s"),
        cv=cv,
        grav=FV3_GRAV,
        ptop=dyn.ptop,
        n=n,
        ng=ng,
        include_lid=True,
    )
    return {
        "energy": tot(te2),
        "closed_energy": tot(h2),
        "lid_pv": tot(lid),
        "internal_energy": tot(jnp.sum(delp * cv * pt, -1)),
        "kinetic_energy": tot(ke_col(0.5 * w * w)),
        **masses,
    }


def pre_remap_bundle(dyn, bundle):
    """The NH state the step's last remap started from (``pre_remap_diag``), as
    a bundle ``budgets`` can integrate: the dycore carries theta there, so
    T = theta * pkz with FV3's NH pkz = (-(R/g) delp theta / delz)^(R/cv)
    (dry: this probe runs zvir = 0).  Tracers are the post-step ones, so
    only the energy keys of its budgets mean anything."""
    import jax.numpy as jnp
    from legoesm.core.fv3_dynamics import nh_pkz_log_arg
    from legoesm.grids.fv3_native_gridstruct import FV3_CP_AIR, FV3_GRAV, FV3_RDGAS

    if dyn.zvir != 0.0:
        raise SystemExit("the pre-remap energy is written for the dry arm")
    pre = {
        k: v
        for k, v in dyn.last_pre_remap.items()
        if k not in ("w_limiter_removed", "heat_limiter_removed", "heat_budget")
    }
    n, ng = dyn.grid.n, dyn.grid.ng
    ci = slice(ng, ng + n)
    theta = jnp.asarray(pre["pt"])[:, ci, ci]
    arg = nh_pkz_log_arg(
        -FV3_RDGAS / FV3_GRAV, jnp.asarray(pre["delp"])[:, ci, ci], theta, jnp.asarray(pre["delz"])
    )
    t = theta * jnp.exp(FV3_RDGAS / (FV3_CP_AIR - FV3_RDGAS) * jnp.log(arg))
    return {**bundle, "state": {**pre, "pt": jnp.asarray(pre["pt"]).at[:, ci, ci].set(t)}}


def max_wind_cfl(dyn, bundle, view, dt):
    """Maximum geographic wind speed [m/s] and the advective Courant number
    ``|V|max * dt / dx_min`` of the outer step (the compute window)."""
    n, ng = dyn.grid.n, dyn.grid.ng
    ci = slice(ng, ng + n)
    ua, va, _ = view(bundle["state"])
    vmax = float(np.sqrt(np.asarray(ua)[:, ci, ci] ** 2 + np.asarray(va)[:, ci, ci] ** 2).max())
    gs = dyn.grid.ctx_np["gs6"]
    dx_min = min(
        float(min(np.asarray(g["dx"])[ci, ci].min(), np.asarray(g["dy"])[ci, ci].min())) for g in gs
    )
    return vmax, vmax * dt / dx_min, dx_min


def health(dyn, bundle, view, dt, top_pa=200.0):
    """Stability samples: max wind and advective CFL, max |w|, and for the
    layers whose reference mid pressure (p_s = 1000 hPa) is above
    ``top_pa``: max wind and the temperature range."""
    n, ng = dyn.grid.n, dyn.grid.ng
    ci = slice(ng, ng + n)
    ua, va, _ = view(bundle["state"])
    speed = np.sqrt(np.asarray(ua)[:, ci, ci] ** 2 + np.asarray(va)[:, ci, ci] ** 2)
    ak, bk = np.asarray(dyn.ak), np.asarray(dyn.bk)
    pmid = 0.5 * (ak[:-1] + ak[1:]) + 0.5 * (bk[:-1] + bk[1:]) * 1.0e5
    top = pmid < top_pa
    t_top = np.asarray(bundle["state"]["pt"])[:, ci, ci][..., top]
    if not top.any():  # a low-top table has no such layer
        t_top = speed = np.full((1, 1), np.nan)
        top = np.array([True])
    vmax, cfl, _ = max_wind_cfl(dyn, bundle, view, dt)
    out = {
        "max_wind": vmax,
        "cfl": cfl,
        "max_w": (
            float(np.abs(np.asarray(bundle["state"]["w"])).max())
            if "delz" in bundle["state"]
            else 0.0
        ),
        "top_max_wind": float(speed[..., top].max()),
        "top_t_min": float(t_top.min()),
        "top_t_max": float(t_top.max()),
        "top_t_mean": float(t_top.mean()),
        # one spot or widespread: the 99th percentile next to the maximum
        "top_wind_p99": float(np.percentile(speed[..., top], 99.0)),
        "top_t_p99": float(np.percentile(t_top, 99.0)),
    }
    if "delz" in bundle["state"] and top.size == pmid.size:
        from legoesm.core.fv3_native_mapz import W_MAX_MAPZ, W_MIN_MAPZ

        gs = dyn.grid.ctx_np["gs6"]

        def deg(key):
            return np.rad2deg(
                np.stack(  # noqa: E731
                    [np.asarray(g[key])[ci, ci] for g in gs]
                )
            )

        lat, lon = deg("agrid_lat"), deg("agrid_lon")
        w = np.asarray(bundle["state"]["w"])[:, ci, ci]
        for tag, field in (("w", np.abs(w)), ("wind", speed)):
            f, i, j, k = np.unravel_index(int(np.argmax(field)), field.shape)
            out.update(
                {
                    f"{tag}_lat": float(lat[f, i, j]),
                    f"{tag}_lon": float(lon[f, i, j]),
                    f"{tag}_level": float(k),
                    f"{tag}_p_hpa": float(pmid[k] / 100.0),
                }
            )
        # cells sitting on a bound of FV3's remap w limiter (it leaves them there)
        out["w_cells_at_limiter"] = float(np.sum((w <= W_MIN_MAPZ) | (w >= W_MAX_MAPZ)))
    return out


def at_pressure(x, lnp, targets_pa):
    """Columns ``x`` (ncol, nk) at ascending ``lnp`` (ncol, nk) -> (ncol, nt)
    at ``targets_pa``, linear in ln p; NaN where a target is outside the
    column (below the surface or above the top)."""
    if not (np.diff(lnp, axis=1) > 0.0).all():
        raise ValueError("at_pressure needs strictly ascending pressure in every column")
    t = np.log(np.asarray(targets_pa, dtype=np.float64))
    hi = np.clip((lnp[:, :, None] < t).sum(1), 1, lnp.shape[1] - 1)
    take = lambda a, i: np.take_along_axis(a, i, 1)  # noqa: E731
    lo_p, hi_p = take(lnp, hi - 1), take(lnp, hi)
    a = (t - lo_p) / (hi_p - lo_p)
    out = take(x, hi - 1) + a * (take(x, hi) - take(x, hi - 1))
    out = np.where(a == 1.0, take(x, hi), out)  # the node itself, exactly
    return np.where((t >= lnp[:, :1]) & (t <= lnp[:, -1:]), out, np.nan)


def pressure_levels(dyn, bundle, view, plevs_pa):
    """The NH state on pressure levels, per cell (ncol = 6 n n, face-major):
    ``ps`` [Pa] and (ncol, nlev) ``z`` [m], ``t`` [K], ``u``/``v`` (geographic,
    cell centres) and ``w`` [m/s], ``q`` [kg/kg].  Heights from the NH
    ``delz`` up from the surface; everything linear in ln p of the
    hydrostatic (layer-mass) pressure (z: interfaces; the rest: layer
    centres), NaN outside the column."""
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV

    n, ng, km = dyn.grid.n, dyn.grid.ng, dyn.config.km
    ci = slice(ng, ng + n)
    zs = np.asarray(dyn.grid.ctx_np["hs6"])[:, ci, ci].reshape(-1) / FV3_GRAV
    st = bundle["state"]
    ua6, va6, _ = view(st)
    col = lambda a: np.asarray(a)[:, ci, ci].reshape(-1, km)  # noqa: E731
    delp = col(st["delp"])
    delz = np.asarray(st["delz"]).reshape(-1, km)
    pe = dyn.ptop + np.concatenate(
        [np.zeros((delp.shape[0], 1)), np.cumsum(delp, -1)], -1
    )  # top -> bottom
    ze = zs[:, None] + np.concatenate(
        [np.cumsum(-delz[:, ::-1], -1)[:, ::-1], np.zeros((delp.shape[0], 1))], -1
    )
    lnpe, lnpm = np.log(pe), np.log(0.5 * (pe[:, 1:] + pe[:, :-1]))
    mid = {"t": st["pt"], "u": ua6, "v": va6, "w": st["w"], "q": bundle["q"][0]}
    return {
        "ps": pe[:, -1],
        "z": at_pressure(ze, lnpe, plevs_pa),
        **{k: at_pressure(col(v), lnpm, plevs_pa) for k, v in mid.items()},
    }


def fields_500(dyn, bundle, view, p_pa=5.0e4):
    """Cell lon/lat [deg] and maps: p_s [Pa], z500 [m], u500/v500 [m/s],
    w500 [m/s] (``pressure_levels`` at one level).  ``p_pa`` is 500 hPa
    unless a test asks for another level."""
    n, ng = dyn.grid.n, dyn.grid.ng
    ci = slice(ng, ng + n)
    gs = dyn.grid.ctx_np["gs6"]
    lon = np.rad2deg(np.stack([np.asarray(g["agrid_lon"])[ci, ci] for g in gs])).ravel()
    lat = np.rad2deg(np.stack([np.asarray(g["agrid_lat"])[ci, ci] for g in gs])).ravel()
    f = pressure_levels(dyn, bundle, view, [p_pa])
    return {
        "lon": lon,
        "lat": lat,
        "ps": f["ps"],
        **{k + "500": f[k][:, 0] for k in ("z", "u", "v", "w")},
    }


def make_grid(era5, resolution, terrain_filter_iter):
    """The duo grid with ERA5's surface geopotential on it."""
    from legoesm.grids.factory import create_fv3_duo_grid
    from legoesm.grids.regridding import compute_latlon_to_voronoi_weights, regrid_scalar

    lat_s, lon_s, phis_s = np.asarray(era5.lat), np.asarray(era5.lon), np.asarray(era5.phis)

    def phis_fn(lon, lat):
        lon, lat = np.asarray(lon), np.asarray(lat)
        w = compute_latlon_to_voronoi_weights(lat_s, lon_s, lat.reshape(-1), lon.reshape(-1))
        return np.asarray(regrid_scalar(phis_s, w), dtype=np.float64).reshape(lon.shape)

    return create_fv3_duo_grid(resolution, phis_fn=phis_fn, phis_filter_iter=terrain_filter_iter)


def plot(out_dir, f0, f1, series):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    def cmap_map(ax, f, v, title, cmap, vlim=None):
        kw = {} if vlim is None else {"vmin": -vlim, "vmax": vlim}
        sc = ax.scatter(f["lon"], f["lat"], c=v, s=0.2, cmap=cmap, lw=0, **kw)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, 360)
        ax.set_ylim(-90, 90)
        plt.colorbar(sc, ax=ax, shrink=0.8)
        return sc

    fig, axs = plt.subplots(3, 2, figsize=(13, 11))
    for j, (f, tag) in enumerate(((f0, "t=0"), (f1, "t=3h"))):
        cmap_map(axs[0, j], f, f["ps"] / 100.0, f"surface pressure [hPa] {tag}", "cividis")
        cmap_map(axs[1, j], f, f["z500"], f"500 hPa height [m] + wind {tag}", "viridis")
        k = slice(None, None, max(1, f["lon"].size // 3000))
        axs[1, j].quiver(
            f["lon"][k],
            f["lat"][k],
            f["u500"][k],
            f["v500"][k],
            color=OKABE_ITO[0],
            scale=1500,
            width=0.001,
        )
        wl = float(np.nanpercentile(np.abs(f["w500"]), 99.5)) or 1.0
        cmap_map(axs[2, j], f, f["w500"], f"500 hPa w [m/s] {tag}", "PuOr", wl)
    fig.tight_layout()
    paths.append(os.path.join(out_dir, "maps_t0_t3h.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    d = (f1["ps"] - f0["ps"]) / 100.0
    cmap_map(
        ax,
        f0,
        d,
        "3 h surface-pressure change [hPa]",
        "PuOr",
        float(np.nanpercentile(np.abs(d), 99.5)) or 1.0,
    )
    paths.append(os.path.join(out_dir, "dps_3h.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    t_h = np.asarray(series["t_s"]) / 3600.0
    for c, key in zip(OKABE_ITO[1:], BUDGET_KEYS):
        x = np.asarray(series[key])
        ax.semilogy(t_h[1:], np.maximum(np.abs(x[1:] / x[0] - 1.0), 1e-17), color=c, label=key)
    ax.set_xlabel("hours")
    ax.set_ylabel("|relative change from t=0| (floor 1e-17)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    paths.append(os.path.join(out_dir, "budgets_3h.png"))
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)
    return paths


def _finite(bundle, jax):
    return all(bool(np.isfinite(np.asarray(a)).all()) for a in jax.tree_util.tree_leaves(bundle))


def _dump(path, hb):
    np.savez(path, **{k: np.asarray(v) for k, v in hb["state"].items()}, q0=np.asarray(hb["q"][0]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--era5-zarr", required=True)
    ap.add_argument("--date", default="2020-01-01T00", help="YYYY-MM-DDTHH")
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--eta", required=True)
    ap.add_argument("--km", type=int, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--k-split", type=int, required=True)
    ap.add_argument("--n-split", type=int, required=True)
    ap.add_argument("--terrain-filter-iter", type=int, required=True)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--plot-dir", default=None)
    ap.add_argument(
        "--devices",
        type=int,
        choices=(1, 6),
        default=1,
        help="6 = one cube face per GPU (srun, 6 processes with "
        "one GPU each); budgets and maps are computed from "
        "the gathered global state by the same code",
    )
    ap.add_argument(
        "--damping",
        choices=("production", "off"),
        default="production",
        help="off = divergence damping (d4_bg), vorticity damping "
        "(vtdm4) and the top del-2 sponge all zero: the arm "
        "that attributes the energy loss",
    )
    ap.add_argument(
        "--hydrostatic",
        action="store_true",
        help="attribution arm: the same deck and start state on the "
        "hydrostatic core (FV3 hydrostatic total energy; no maps)",
    )
    ap.add_argument(
        "--pre-remap-diag",
        action="store_true",
        help="budget the energy change of each step in two parts: "
        "before the vertical remap (acoustic loop, damping, "
        "tracer transport) and the remap itself",
    )
    ap.add_argument(
        "--hord-dyn",
        type=int,
        default=None,
        help="attribution arm: FV3 horizontal transport scheme of the "
        "dynamics (5, 6 = the deck, 8); unset = the deck",
    )
    ap.add_argument(
        "--w-limiter-diag",
        action="store_true",
        help="sum, every step, the kinetic energy and vertical momentum "
        "FV3's remap w limiter removes (works on six devices)",
    )
    ap.add_argument(
        "--d-con",
        type=float,
        default=0.0,
        help="FV3 dissipative heating (0 = off, the model default)",
    )
    ap.add_argument(
        "--d-con-nh-closure",
        choices=("fortran", "energy"),
        default=None,
        help="non-hydrostatic --d-con only, required there: 'fortran' = "
        "FV3's own line (deposits cp/cv times the heat), 'energy' = "
        "deposits exactly the heat",
    )
    ap.add_argument(
        "--dump-state", default=None, help="write the final global state (npz) for a parity diff"
    )
    ap.add_argument(
        "--budget-every",
        type=int,
        default=1,
        help="steps between budget samples (the last step always)",
    )
    ap.add_argument("--consv-te", type=float, choices=(0.0, 1.0), required=True)
    ap.add_argument("--consv-te-adiabatic", action=argparse.BooleanOptionalAction, required=True)
    ap.add_argument("--consv-te-include-lid", action=argparse.BooleanOptionalAction, required=True)
    args = ap.parse_args(argv)

    import jax

    sharded = args.devices == 6
    if sharded:
        jax.distributed.initialize(initialization_timeout=180)
    jax.config.update("jax_enable_x64", True)
    rank0 = jax.process_index() == 0
    if sharded and (
        jax.device_count() != 6 or jax.process_count() != 6 or jax.local_device_count() != 1
    ):
        raise SystemExit(
            f"--devices 6 needs 6 processes with one GPU each; got "
            f"device_count={jax.device_count()} process_count="
            f"{jax.process_count()} local={jax.local_device_count()}"
        )
    from jax.experimental import multihost_utils as mhu

    def say(*a, **k):  # one voice: every rank computes,
        if rank0:  # rank 0 reports
            print(*a, **k)

    def host(b):
        """The global bundle on this host (sharded: gathered from all)."""
        return mhu.process_allgather(b, tiled=True) if sharded else b

    def wall(sec):
        """Wall time of a step = the slowest rank."""
        return float(np.max(mhu.process_allgather(np.asarray(sec)))) if sharded else sec

    from pathlib import Path

    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig, FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.io.git_provenance import git_provenance
    from legoesm.training.era5_to_state import era5_to_fv3_duo_bundle, load_era5_ic, open_era5_zarr

    n_steps = round(args.hours * 3600.0 / args.dt)
    if abs(n_steps * args.dt - args.hours * 3600.0) > 1e-9:
        raise SystemExit(f"--dt {args.dt} does not divide {args.hours} h")
    y, mo, rest = args.date.split("-")
    d, h = rest.split("T")
    want = np.datetime64(f"{args.date}:00")
    if want not in open_era5_zarr(args.era5_zarr).time.values:
        raise SystemExit(
            f"{args.date} is not a time in {args.era5_zarr}; the "
            f"loader would silently take the nearest one"
        )
    t_read = time.perf_counter()
    era5 = load_era5_ic(args.era5_zarr, int(y), int(mo), int(d), int(h))
    read_s = time.perf_counter() - t_read
    say(
        f"[IC] {args.era5_zarr} time {want} (exact) "
        f"plev {np.asarray(era5.plev_Pa).size} lat {np.asarray(era5.lat).size}",
        flush=True,
    )

    grid = make_grid(era5, args.resolution, args.terrain_filter_iter)
    common = dict(km=args.km, eta=args.eta, k_split=args.k_split, n_split=args.n_split)
    if args.d_con:
        common.update(d_con=args.d_con, d_con_nh_closure=args.d_con_nh_closure)
    if args.hord_dyn is not None:
        common.update(hord_dyn=args.hord_dyn)
    if args.w_limiter_diag:
        if args.hydrostatic or args.k_split != 1:
            raise SystemExit("--w-limiter-diag is an NH arm with k_split 1")
        common.update(pre_remap_diag=True)
    # every NH heating run accounts for the heat its rate limiter withholds
    heat_diag = args.d_con > 1.0e-5 and not args.hydrostatic
    if heat_diag:
        common.update(pre_remap_diag=True)
    if args.pre_remap_diag:
        if sharded or args.hydrostatic or args.k_split != 1 or args.budget_every != 1:
            raise SystemExit(
                "--pre-remap-diag is a one-device NH arm with k_split 1 "
                "and a budget sample every step"
            )
        common.update(pre_remap_diag=True)
    if args.damping == "off":
        common.update(d4_bg=0.0, vtdm4=0.0, sponge_del2_top_layers=0)
    hydro = FV3DuoDynamicsModel(grid, FV3DuoConfig(hydrostatic=True, **common))
    if args.hydrostatic:
        if sharded or args.plot_dir is None:
            raise SystemExit(
                "--hydrostatic is a one-device arm and needs --plot-dir (for series.json)"
            )
        dyn = hydro
    else:
        dyn = FV3DuoDynamicsModel(
            grid,
            FV3DuoConfig(
                hydrostatic=False,
                consv_te=args.consv_te,
                consv_te_adiabatic=args.consv_te_adiabatic,
                consv_te_include_lid=args.consv_te_include_lid,
                conserve_energy=not args.consv_te,      # one or the other
                conserve_momentum=not args.consv_te,
                **common,
            ),
        )
    cfg = dyn.config
    t_ic = time.perf_counter()
    ic = era5_to_fv3_duo_bundle(era5, FV3DuoColumnModel(hydro), n_tracers=1)
    if not args.hydrostatic:
        ic = dyn.nh_from_hydrostatic_bundle(ic)
    jax.block_until_ready(ic)
    ic_s = time.perf_counter() - t_ic
    del hydro
    view = make_view(dyn, stack_held_suarez_metrics(grid.ctx_np)[0])
    stepper = dyn  # dyn itself stays the diagnostics model
    if sharded:
        from jax.sharding import Mesh, NamedSharding
        from jax.sharding import PartitionSpec as P

        mesh = Mesh(np.array(jax.devices()), ("face",))
        shard = NamedSharding(mesh, P("face"))
        stepper = FV3DuoDynamicsModel(
            grid, cfg, step_out_shardings=shard, step_spmd_mesh=mesh, step_face_batched=True
        )

        def _put(x):
            h = np.asarray(x)
            return jax.make_array_from_callback(h.shape, shard, lambda idx: h[idx])

        ic = jax.tree.map(_put, ic)
    face_sharded = _script("bench/bench_fv3_duo_spmd_scaling.py")._assert_face_sharded
    from legoesm.core import fv3_dynamics as core_dynamics

    prov = git_provenance(core_dynamics.__file__)
    script_prov = git_provenance(Path(__file__))
    if not prov.commit or prov.commit != script_prov.commit or prov.dirty:
        raise SystemExit("benchmark/core provenance is missing, mismatched or dirty")
    sha = prov.commit
    say(
        f"[CONFIG] sha={sha} {cfg} dt={args.dt} steps={n_steps} "
        f"terrain_filter_iter={args.terrain_filter_iter} "
        f"device={jax.devices()[0]} backend={jax.default_backend()}",
        flush=True,
    )

    t0 = time.perf_counter()
    warm = stepper.step(ic, args.dt)
    jax.block_until_ready(warm)
    compile_s = wall(time.perf_counter() - t0)
    if sharded:
        face_sharded(warm, shard, "after the compile step")
    del warm

    b = ic
    hb = host(b)
    sample = lambda h: {**budgets(dyn, h, view), **health(dyn, h, view, args.dt)}  # noqa: E731
    series = {"t_s": [0.0], **{k: [v] for k, v in sample(hb).items()}}
    if args.dump_state and rank0:
        _dump(args.dump_state + ".t0.npz", hb)
    maps = args.plot_dir and not args.hydrostatic
    f0 = fields_500(dyn, hb, view) if maps else None
    wind0 = max_wind_cfl(dyn, hb, view, args.dt)
    steps_s = []
    lim = {"ke_j": 0.0, "mom": 0.0, "steps": 0, "column_steps": 0, "worst": (0.0, -1)}
    if args.w_limiter_diag or heat_diag:
        from legoesm.grids.fv3_native_gridstruct import FV3_GRAV

        ci_ = slice(grid.ng, grid.ng + grid.n)
        area6 = np.stack([np.asarray(g["area"])[ci_, ci_] for g in grid.ctx_np["gs6"]])
    for i in range(n_steps):
        if sharded:
            mhu.sync_global_devices(f"step{i}")  # barrier before the clock
        t = time.perf_counter()
        b = stepper.step(b, args.dt)
        jax.block_until_ready(b)
        steps_s.append(wall(time.perf_counter() - t))
        if args.w_limiter_diag:
            rem = np.asarray(host(stepper.last_pre_remap["w_limiter_removed"]))
            ke = float(np.sum(rem[..., 0] * area6) / FV3_GRAV)
            lim["ke_j"] += ke
            lim["mom"] += float(np.sum(rem[..., 1] * area6) / FV3_GRAV)
            hit = int(np.count_nonzero(rem[..., 0]))
            lim["steps"] += hit > 0
            lim["column_steps"] += hit
            if abs(ke) > abs(lim["worst"][0]):
                lim["worst"] = (ke, i + 1)
        if heat_diag:
            cut = np.asarray(host(stepper.last_heat_withheld))
            heat = np.asarray(host(stepper.last_pre_remap["heat_budget"]))
            if not (np.isfinite(cut).all() and np.isfinite(heat).all()):
                raise SystemExit(f"non-finite withheld heat at step {i + 1}")
            for k, name in enumerate(("asked_j", "returned_j")):
                lim[name] = lim.get(name, 0.0) + float(np.sum(heat[..., k] * area6) / FV3_GRAV)
            lim["heat_j"] = lim.get("heat_j", 0.0) + float(np.sum(cut[..., 0] * area6) / FV3_GRAV)
            lim["heat_abs_j"] = lim.get("heat_abs_j", 0.0) + float(
                np.sum(cut[..., 1] * area6) / FV3_GRAV
            )
            lim["heat_cols"] = lim.get("heat_cols", 0) + int(np.count_nonzero(cut[..., 1]))
        if (i + 1) % args.budget_every and i + 1 != n_steps:
            continue
        hb = host(b)
        if not _finite(hb, jax):
            say(f"[ADVANCE] NONFINITE by step {i + 1}/{n_steps}", flush=True)
            return 2
        series["t_s"].append((i + 1) * args.dt)
        for k, v in sample(hb).items():
            series[k].append(v)
        if heat_diag:
            # cumulative, in the six-GPU parity check; the magnitudes only
            # (the net can cancel to round-off, which a relative check rejects)
            series.setdefault("heat_withheld_abs_j", [0.0]).append(lim["heat_abs_j"])
        if args.pre_remap_diag:
            pre = budgets(dyn, pre_remap_bundle(stepper, hb), view)
            for k in ("energy", "internal_energy", "kinetic_energy", "lid_pv"):
                series.setdefault(k + "_pre_remap", [series[k][0]]).append(pre[k])
    if sharded:
        face_sharded(b, shard, "after the last step")

    run_s = float(np.sum(steps_s))
    cells = 6 * args.resolution**2
    say(
        f"[ADVANCE] model=fv3_duo_{'hydro' if args.hydrostatic else 'nh'} "
        f"C{args.resolution} cells={cells} "
        f"levels={args.km} precision={cfg.storage_dtype} devices={args.devices} "
        f"({jax.devices()[0].device_kind}) dt={args.dt} steps={n_steps}: "
        f"{run_s:.2f} s wall per {args.hours:g} h simulated "
        f"(compile+first step {compile_s:.1f} s, excluded); per step p50 "
        f"{np.median(steps_s):.3f} max {np.max(steps_s):.3f} s",
        flush=True,
    )
    mem = jax.local_devices()[0].memory_stats() or {}
    say(
        f"[MEMORY] peak bytes in use per device (largest of {args.devices}) "
        f"{wall(mem.get('peak_bytes_in_use', float('nan'))) / 2**30:.2f} GiB "
        f"(jax allocator; NaN = backend reports none)",
        flush=True,
    )
    n_dev = args.devices
    per_sample = run_s + read_s + ic_s
    say(
        f"[RATE] reader {read_s:.1f} s + state build (remap to the cube, "
        f"vertical interpolation, NH start) {ic_s:.1f} s + advance "
        f"{run_s:.1f} s = {per_sample:.1f} s per sample on {n_dev} device(s): "
        f"{run_s * n_dev:.1f} GPU-s advance, "
        f"{3600.0 / (per_sample * n_dev):.1f} samples per GPU-hour "
        f"(reader and state build timed on one rank and including their "
        f"one-off compiles; NOT in the sum: step compile, grid and terrain "
        f"build, placement on the devices, budget gathers and diagnostics)",
        flush=True,
    )
    wind1 = max_wind_cfl(dyn, hb, view, args.dt)
    for tag, (vm, cfl, dxm) in (("t=0", wind0), ("t=end", wind1)):
        say(
            f"[WIND] {tag}: max |V| {vm:.1f} m/s, advective CFL {cfl:.3f} per "
            f"outer step ({cfl / (cfg.k_split * cfg.n_split):.4f} per dynamics "
            f"substep (dt / (k_split * n_split))), dx_min {dxm:.0f} m"
        )
    say(
        f"[HEALTH] maxima over the {len(series['t_s'])} samples (every "
        f"{args.budget_every} steps, not every step): max CFL {max(series['cfl']):.3f}, max |w| "
        f"{max(series['max_w']):.2f} m/s, max wind {max(series['max_wind']):.1f} m/s; "
        f"layers above 2 hPa: max wind {series['top_max_wind'][0]:.1f} -> "
        f"{series['top_max_wind'][-1]:.1f} m/s (peak {max(series['top_max_wind']):.1f}), "
        f"T range {series['top_t_min'][0]:.1f}..{series['top_t_max'][0]:.1f} -> "
        f"{series['top_t_min'][-1]:.1f}..{series['top_t_max'][-1]:.1f} K, mean "
        f"{series['top_t_mean'][0]:.2f} -> {series['top_t_mean'][-1]:.2f} K"
    )
    if "w_lat" in series:
        for i in sorted(
            {
                int(np.argmax(series["max_w"])),
                int(np.argmax(series["max_wind"])),
                len(series["t_s"]) - 1,
            }
        ):
            g = lambda k: series[k][i]  # noqa: E731
            say(
                f"[WHERE] t={g('t_s') / 3600.0:.2f} h: max |w| {g('max_w'):.2f} m/s at "
                f"lat {g('w_lat'):+.1f} lon {g('w_lon'):.1f} level {g('w_level'):.0f} "
                f"({g('w_p_hpa'):.2f} hPa reference), "
                f"cells at the w limiter {g('w_cells_at_limiter'):.0f}; "
                f"max wind {g('max_wind'):.1f} m/s at lat {g('wind_lat'):+.1f} lon "
                f"{g('wind_lon'):.1f} level {g('wind_level'):.0f} "
                f"({g('wind_p_hpa'):.2f} hPa reference); "
                f"above 2 hPa: wind 99th percentile {g('top_wind_p99'):.1f} m/s, "
                f"T 99th percentile {g('top_t_p99'):.1f} K, T max {g('top_t_max'):.1f} K"
            )
    for k in BUDGET_KEYS:
        x0, x1 = series[k][0], series[k][-1]
        say(f"[BUDGET] {k}: {x0:.12e} -> {x1:.12e} rel {x1 / x0 - 1.0:+.3e}")
    from legoesm.grids.fv3_native_gridstruct import FV3_RADIUS_M

    cell_s = 4.0 * np.pi * FV3_RADIUS_M**2 * args.hours * 3600.0
    de = {
        k: series[k][-1] - series[k][0]
        for k in ("energy", "internal_energy", "kinetic_energy", "lid_pv")
    }
    say(
        f"[ENERGY] mean rate over {args.hours:g} h, W/m2: total "
        f"{de['energy'] / cell_s:+.3f} = internal {de['internal_energy'] / cell_s:+.3f} "
        f"+ kinetic {de['kinetic_energy'] / cell_s:+.3f} + potential "
        f"{(de['energy'] - de['internal_energy'] - de['kinetic_energy']) / cell_s:+.3f}"
        f"; work on the constant-pressure lid {de['lid_pv'] / cell_s:+.3f}, "
        f"total + lid {(de['energy'] + de['lid_pv']) / cell_s:+.3f}"
    )
    if args.w_limiter_diag:
        say(
            f"[LIMITER] FV3 remap w limiter over {n_steps} steps: acted in {lim['steps']} "
            f"steps, {lim['column_steps']} column-steps; net kinetic energy of w removed "
            f"{lim['ke_j']:.3e} J = {lim['ke_j'] / cell_s:.2e} W/m2 mean "
            f"({'returned as heat' if cfg.w_limiter_heat_return else 'no heat returned'}); "
            f"vertical momentum removed {lim['mom']:.3e} kg m/s (non-zero only through "
            f"the top escape valve); largest single step {lim['worst'][0]:.3e} J at step "
            f"{lim['worst'][1]} (t = {lim['worst'][1] * args.dt / 3600.0:.2f} h)"
        )
    if heat_diag:
        say(
            f"[HEATLIM] dissipative-heating rate limiter over {n_steps} steps: acted in "
            f"{lim['heat_cols']} column-steps; net heat withheld {lim['heat_j']:.3e} J = "
            f"{lim['heat_j'] / cell_s:.2e} W/m2 mean, sum of magnitudes "
            f"{lim['heat_abs_j']:.3e} J = {lim['heat_abs_j'] / cell_s:.2e} W/m2 "
            f"(heat the damping removed and the limiter did not return)"
        )
        created = lim["returned_j"] - (lim["asked_j"] - lim["heat_j"])
        say(
            f"[HEATBUDGET] closure {args.d_con_nh_closure}: heat asked for "
            f"{lim['asked_j'] / cell_s:.4e} W/m2, returned {lim['returned_j'] / cell_s:.4e}, "
            f"withheld {lim['heat_j'] / cell_s:.2e}, created {created / cell_s:.2e}"
        )
    if args.pre_remap_diag:
        parts = {}
        for k in ("energy", "internal_energy", "kinetic_energy", "lid_pv"):
            end, pre = np.asarray(series[k]), np.asarray(series[k + "_pre_remap"])
            parts[k] = (
                float(np.sum(pre[1:] - end[:-1])) / cell_s,
                float(np.sum(end[1:] - pre[1:])) / cell_s,
            )
        for i, name in enumerate(
            ("before the remap (acoustic loop, damping, tracer transport)", "vertical remap")
        ):
            e, ie, ke, lid = (
                parts[k][i] for k in ("energy", "internal_energy", "kinetic_energy", "lid_pv")
            )
            say(
                f"[STAGES] {name}, W/m2: total {e:+.3f} = internal {ie:+.3f} "
                f"+ kinetic {ke:+.3f} + potential {e - ie - ke:+.3f}; lid {lid:+.3f}"
            )
    if not args.hydrostatic:
        rate = (series["closed_energy"][-1] - series["closed_energy"][0]) / cell_s
        say(f"[CLOSED_ENERGY] H=e+lid mean rate {rate:+.12e} W/m2")
    say(
        "[BUDGET] aam is not conserved here: mountain torque and the "
        "damping change it; dry_mass and vapour_mass are"
    )
    say(
        f"[BUDGET] consv_te={cfg.consv_te}, "
        f"adiabatic heating={cfg.consv_te_adiabatic}, include_lid={cfg.consv_te_include_lid}, "
        f"d_con={cfg.d_con}"
    )
    if args.d_con > 1.0e-5:  # the model's own activation threshold
        say(
            f"[BUDGET] dissipative heating ON (d_con={args.d_con}"
            f"{'' if args.hydrostatic else ', closure ' + str(args.d_con_nh_closure)}): "
            f"FV3's estimate of the energy its explicit damping removes is returned "
            f"as heat"
        )
    elif not cfg.consv_te:
        say("[BUDGET] fixers active: none; the energy change is the raw one")
    say(f"[W] max|w| t=0 {series['max_w'][0]:.3e} t=end {series['max_w'][-1]:.3e} m/s", flush=True)
    if args.dump_state and rank0:
        _dump(args.dump_state, hb)
    if args.plot_dir and rank0:
        import json

        Path(args.plot_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(args.plot_dir) / "resolved.json", "w") as fh:
            json.dump(
                {
                    "config": cfg._asdict(),
                    "args": vars(args),
                    "sha": sha,
                    "precision": "fp64",
                },
                fh,
                indent=2,
            )
        with open(Path(args.plot_dir) / "series.json", "w") as fh:
            json.dump(series, fh)
        for p in plot(args.plot_dir, f0, fields_500(dyn, hb, view), series) if maps else ():
            say(f"[PLOT] {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
