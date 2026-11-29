"""Offline global biogeochemistry in JAX: CESM2 circulation + legoESM MARBL.

    transport (flux-limited advection, Kh)      jax_offline/transport.py
 -> ecosystem (32 tracers, legoESM JAX MARBL)   marbl_interior_tendencies + marbl_surface_fluxes
 -> deep restoring, implicit vertical mixing

Grid, land mask, cached monthly forcing, initial state and iron deposition
are taken from the NumPy model in
/work/bb1596/b384036/b384036/CESM_1dcolumn/marbl_global.py, so both models
see exactly the same ocean. The state is kept in the NumPy model's layout
and units -- (tracer, z, y, x), mmol m-3, iron-like tracers in umol m-3,
time in days -- and converted to MARBL units only around the ecosystem call.

Every operation is a pure JAX function of (state, parameters), so the model
can be differentiated with respect to the MARBL parameters (MarblConfig).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import transport as tr

SECS = 86400.0
RHO_SW = 1026.0
GRAV = 9.80616
FE_LIKE = ("Fe", "Lig", "spFe", "diatFe", "diazFe")     # carried in umol m-3 by the NumPy model
DIAG_KEYS = ("chl_surf", "NO3_surf", "spC_surf", "diatC_surf", "zooC_surf", "spChl_surf",
             "diatChl_surf", "PO4_surf", "Fe_surf", "O2_surf", "SST", "mld", "NPP", "pco2",
             "fco2", "fo2", "NO3_100", "O2_200", "chl_int", "POC_100")


def _marbl():
    """legoESM MARBL, imported late so that sys.path can be set by the caller."""
    from legoesm.ocean.biogeochemistry.marbl import config as mc
    from legoesm.ocean.biogeochemistry.marbl.interface import marbl_interior_tendencies
    from legoesm.ocean.biogeochemistry.marbl.surface import marbl_surface_fluxes
    return mc, marbl_interior_tendencies, marbl_surface_fluxes


class Forcing(NamedTuple):
    """Monthly fields with one extra month at each end (14 time levels)."""
    t: jnp.ndarray        # (14,) mid-month day of year, extended
    T: jnp.ndarray        # (14, nz, ny, nx) degC
    S: jnp.ndarray
    U: jnp.ndarray        # (14, nz, ny, nx+1) m/d
    V: jnp.ndarray        # (14, nz, ny+1, nx) m/d
    W: jnp.ndarray        # (14, nz+1, ny, nx) m/d, positive up
    mld: jnp.ndarray      # (14, ny, nx) m
    ice: jnp.ndarray      # (14, ny, nx) sea-ice fraction (zeros if the cache has none)
    Fe: jnp.ndarray       # (14, nz, ny, nx) dissolved-iron target [nM]; (14, 1, 1, 1) zeros if unused
    iron: jnp.ndarray     # (14, ny, nx) soluble iron deposition [umol m-2 d-1]
    sw: jnp.ndarray       # (14, ny, nx) net shortwave into the ocean [W m-2]; (14, 1, 1) zeros if unused


class Static(NamedTuple):
    geo: tr.Geometry
    Ctar: jnp.ndarray         # (NT, nz, ny, nx) restoring target = observed initial state
    restore_w: jnp.ndarray    # (NT,) 1 = restored at depth, 0 = free (DIC, ALK)
    dust: jnp.ndarray         # (ny, nx) soluble Fe deposition [umol m-2 d-1]
    wetidx: jnp.ndarray       # (nwet,) flat indices of wet columns
    kmt: jnp.ndarray          # (nwet,) number of wet levels
    to_marbl: jnp.ndarray     # (NT,) unit factor state -> MARBL
    sponge: jnp.ndarray       # (ny,) relaxation rate [1/d] of all tracers near the northern and southern walls


class Settings(NamedTuple):
    """Numerical and physical settings that are not calibrated (plain Python)."""
    dt: float = 0.2               # [d] transport / mixing step
    nsub: int = 1                 # advection sub-steps per step (from the Courant number)
    nbgc: int = 4                 # ecosystem sub-steps per step (forward Euler); keep dt*24/nbgc <= 2.4 h
    Kh: float = 800.0 * SECS      # [m2/d]
    kz_ml: float = 8.64e2         # [m2/d]
    kz_bg: float = 8.64e-1
    z_relax: float = 400.0        # [m] restoring acts below this depth
    tau_relax: float = 730.0      # [d]
    dz_relax: float = 100.0
    u10: float = 7.0              # [m/s] wind speed for gas exchange (NumPy model default)
    transmissivity: float = 0.62  # bulk atmospheric transmissivity (GlobalForcing default)
    tau_ice: float = 0.06         # light transmitted through sea ice
    ice_gas: bool = False         # sea ice also blocks gas exchange (NumPy model: no)
    fe_sed: float = 2.0e-3        # [umol m-2 d-1] sediment Fe into the bottom cell
    dust_sol: float = 0.02        # soluble fraction used to turn Fe deposition into dust mass
    n_iter: int = 50              # pH solver iterations; fewer leaves 1e-5 ppm jumps in pCO2 (it converges like bisection)
    batch: int = 8192             # columns per ecosystem batch (memory on the GPU)
    alk_follow_no3: bool = True
    diurnal: bool = False         # True: the daily-mean shortwave is given a day-night cycle (same daily mean)
    fe_tau: float = 0.0           # [d] >0: dissolved iron nudged to the target in the forcing, whole column
    sw_forcing: bool = False      # True: shortwave from the forcing (CESM2 rsntds), else analytic insolation
    tracer_chunk: int = 0         # >0: transport and mixing in groups of this many tracers (less memory in reverse mode)
    positive: str = "patankar"    # 'clip': Euler then max(c, 0), as the NumPy model;
                                  # 'patankar': losses applied as c / (1 + dt*loss/c), positive and smooth
    doy0: float = 0.0


# --------------------------------------------------------------------------
# building the static part from the NumPy model
# --------------------------------------------------------------------------
def tracer_names():
    mc, _, _ = _marbl()
    return tuple(mc.TRACER_NAMES)


def make_static(g, masks, Ctar, dust, restore_w, sponge=None) -> Static:
    names = tracer_names()
    nz = g.nz
    wet = np.flatnonzero(np.asarray(masks["col"]).ravel())
    kmt = (np.asarray(masks["kbot"]).ravel()[wet] + 1).astype(np.int32)
    to_marbl = np.array([1.0e-3 if n in FE_LIKE else 1.0 for n in names])
    assert Ctar.shape[0] == len(names) and Ctar.shape[1] == nz
    return Static(
        geo=tr.geometry_from_numpy(g, masks),
        Ctar=jnp.asarray(Ctar, jnp.float64),
        restore_w=jnp.asarray(np.asarray(restore_w, float).reshape(-1), jnp.float64),
        dust=jnp.asarray(dust, jnp.float64),
        wetidx=jnp.asarray(wet), kmt=jnp.asarray(kmt), to_marbl=jnp.asarray(to_marbl),
        sponge=jnp.asarray(np.zeros(g.ny) if sponge is None else sponge, jnp.float64),
    )


def make_forcing(d, g, masks, cyclic=True, extra=None, dust=None, flow=None) -> Forcing:
    """From one cached year (dict with T, S, U, V, mld, t[, ice]) of the NumPy model."""
    import marbl_global as mg
    n = len(d["t"])
    idx = np.concatenate([[n - 1], np.arange(n), [0]]) if cyclic else \
        np.concatenate([[0], np.arange(n), [n - 1]])
    t = np.asarray(d["t"], float)
    text = np.concatenate([[t[-1] - 365.0], t, [t[0] + 365.0]])
    if flow is not None:                      # make U, V consistent with CESM2's own vertical velocity
        from . import flowfix as ff
        solver, wo = flow[0], flow[1]
        eddy = flow[2] if len(flow) > 2 else None             # (vstar, wstar): zonally uniform eddy-induced velocities
        U, V, W, before = [], [], [], []
        for i in range(n):
            before.append(mg.continuity_w(np.asarray(d["U"][i], float), np.asarray(d["V"][i], float), g, masks))
            Wt, V0 = ff.w_to_interfaces(wo[i], g), np.asarray(d["V"][i], float)
            if eddy is not None:
                Wt = Wt + eddy[1][i][:, :, None]
                V0 = V0 + eddy[0][i][:, :, None] * masks["v_open"]
            u, v = solver.correct(d["U"][i], V0, Wt)
            U.append(u.astype(np.float32)); V.append(v.astype(np.float32))
            W.append(mg.continuity_w(u, v, g, masks))
        k = int(np.argmin(np.abs(g.zw - 200.0)))
        rms = lambda a: float(np.sqrt(np.mean(np.square(np.stack(a)[:, k][:, masks["col"]]))))  # noqa: E731
        print(f"  vertical velocity at {g.zw[k]:.0f} m: rms {rms(before):.3f} m/d derived from U,V -> {rms(W):.3f} m/d "
              f"after matching CESM2 wo{' plus the eddy-induced flow' if eddy is not None else ''}; horizontal flow changed by "
              f"{float(np.sqrt(np.mean(np.square(np.stack(U) - np.asarray(d['U'], np.float32)))) / np.sqrt(np.mean(np.square(np.asarray(d['U'], np.float32))))):.3f} (rms, relative)")
        d = dict(d); d["U"], d["V"] = np.stack(U), np.stack(V)
        W = np.stack(W).astype(np.float32)
    else:
        W = np.stack([mg.continuity_w(np.asarray(d["U"][i], float), np.asarray(d["V"][i], float), g, masks)
                      for i in range(n)]).astype(np.float32)
    ice = np.asarray(d["ice"], np.float32) if "ice" in d else np.zeros_like(np.asarray(d["mld"], np.float32))
    f32 = lambda a: jnp.asarray(np.asarray(a, np.float32)[idx])  # noqa: E731
    extra = extra or {}
    ny, nx = np.asarray(d["mld"]).shape[1:]
    Fe = extra["Fe"] if "Fe" in extra else np.zeros((n, 1, 1, 1), np.float32)
    iron = extra["iron"] if "iron" in extra else np.broadcast_to(
        np.asarray(dust if dust is not None else np.zeros((ny, nx)), np.float32), (n, ny, nx))
    sw = extra["sw"] if "sw" in extra else np.zeros((n, 1, 1), np.float32)
    return Forcing(t=jnp.asarray(text), T=f32(d["T"]), S=f32(d["S"]), U=f32(d["U"]), V=f32(d["V"]),
                   W=f32(W), mld=f32(d["mld"]), ice=f32(ice), Fe=f32(Fe), iron=f32(iron), sw=f32(sw))


def courant_substeps(forc: Forcing, geo, dt, cfl=0.5):
    """Advection sub-steps needed for the worst month (interpolation cannot exceed it)."""
    cmax = max(float(tr.max_courant(forc.U[i].astype(jnp.float64), forc.V[i].astype(jnp.float64),
                                    forc.W[i].astype(jnp.float64), geo, dt))
               for i in range(1, forc.t.shape[0] - 1))
    return max(1, int(math.ceil(cmax / cfl))), cmax


# --------------------------------------------------------------------------
# forcing at time t
# --------------------------------------------------------------------------
def forcing_at(forc: Forcing, t):
    x = jnp.mod(t, 365.0)
    k = jnp.clip(jnp.searchsorted(forc.t, x) - 1, 0, forc.t.shape[0] - 2)
    w = (x - forc.t[k]) / (forc.t[k + 1] - forc.t[k])
    lerp = lambda a: ((1.0 - w) * a[k] + w * a[k + 1]).astype(jnp.float64)  # noqa: E731
    return {n: lerp(getattr(forc, n)) for n in ("T", "S", "U", "V", "W", "mld", "ice", "Fe", "iron", "sw")}


def daily_insolation(lat, doy, transmissivity, albedo=0.06, S0=1361.0):
    """Daily-mean net surface shortwave [W m-2] (marbl1d.daily_insolation)."""
    phi = jnp.deg2rad(lat)
    d = jnp.mod(doy, 365.25)
    theta = 2 * jnp.pi * d / 365.25
    dec = jnp.deg2rad(23.44) * jnp.sin(2 * jnp.pi * (d - 80.0) / 365.25)
    dfac = 1.0 + 0.033 * jnp.cos(theta)
    x = jnp.clip(-jnp.tan(phi) * jnp.tan(dec), -1.0, 1.0)
    H0 = jnp.arccos(x)
    Q = (S0 / jnp.pi) * dfac * (H0 * jnp.sin(phi) * jnp.sin(dec) + jnp.cos(phi) * jnp.cos(dec) * jnp.sin(H0))
    return jnp.maximum(Q, 0.0) * transmissivity * (1.0 - albedo)


# --------------------------------------------------------------------------
# ecosystem on the wet columns
# --------------------------------------------------------------------------
def _column_tendency(c, T, S, kmt, sw, ifrac, iron, xco2, geo_z, cfg, st: Settings):
    """Tendencies [MARBL units / s] of one column c (NT, nz), surface fluxes included."""
    mc, interior_tend, surface_fluxes = _marbl()
    dz, zt, zw = geo_z
    names = mc.TRACER_NAMES
    nz = dz.shape[0]
    bgc = mc.MarblTracers(**{n: c[i] for i, n in enumerate(names)})
    dust = iron * 55.847e-6 / (0.035 * st.dust_sol)            # kg m-2 s-1 of dust
    kb = kmt - 1
    fesed = jnp.zeros(nz, c.dtype).at[kb].set(st.fe_sed * 1.0e-3 / SECS)
    interior = mc.MarblInteriorForcing(
        potemp=T, salinity=S, pressure_bar=RHO_SW * GRAV * zt / 1.0e5,
        surf_shortwave=sw[None], PAR_col_frac=jnp.ones((1,), c.dtype),
        dust_flux=dust, fesedflux=fesed, feventflux=jnp.zeros(nz, c.dtype))
    tend, idiag = interior_tend(bgc, interior, dz, zt, zw, kmt, cfg, n_iter=st.n_iter)
    zero = jnp.zeros((), c.dtype)
    sforc = mc.MarblSurfaceForcing(
        sst=T[0], sss=S[0], u10_sqr=zero + st.u10 ** 2, atm_press=zero + 1.0, ifrac=ifrac,
        xco2=xco2, xco2_alt_co2=zero + 284.7, dust_flux=dust, iron_flux=iron,
        nox_flux=zero, nhy_flux=zero)
    top = mc.MarblTracers(**{n: c[i, 0] for i, n in enumerate(names)})
    sflux, sdiag = surface_fluxes(top, sforc, cfg, n_iter=st.n_iter)
    dc = jnp.stack([getattr(tend, n) for n in names])
    dc = dc.at[:, 0].add(jnp.stack([getattr(sflux, n) for n in names]) / dz[0])
    z_i = jnp.concatenate([jnp.zeros(1, zw.dtype), zw])
    f_i = jnp.concatenate([jnp.zeros(1, dz.dtype), idiag.POC_flux_out])
    live = jnp.arange(nz) < kmt
    diag = jnp.stack([jnp.sum(jnp.where(live, jnp.sum(idiag.photoC, axis=0) * dz, 0.0)),
                      jnp.interp(100.0, z_i, f_i), sdiag.flux_co2, sdiag.flux_o2, sdiag.pCO2surf])
    return jnp.where(live[None], dc, 0.0), diag


def diurnal_factor(lat, lon, t, phase):
    """Shortwave at day fraction `phase` relative to its daily mean, (ny, nx); 0 at night."""
    phi = jnp.deg2rad(lat)[:, None]
    dec = jnp.deg2rad(23.44) * jnp.sin(2 * jnp.pi * (jnp.mod(t, 365.25) - 80.0) / 365.25)
    h = 2 * jnp.pi * (phase - 0.5) + jnp.deg2rad(lon)[None, :]
    return jnp.maximum(jnp.sin(phi) * jnp.sin(dec) + jnp.cos(phi) * jnp.cos(dec) * jnp.cos(h), 0.0)


def ecosystem(C, f, sw, xco2, cfg, static: Static, st: Settings, t=0.0):
    """st.nbgc forward-Euler ecosystem steps over st.dt days. C in state units."""
    geo = static.geo
    NT, nz = C.shape[:2]
    shape = C.shape
    cols = lambda a: jnp.moveaxis(a.reshape(a.shape[:-2] + (-1,))[..., static.wetidx], -1, 0)  # noqa: E731
    c = cols(C) * static.to_marbl[None, :, None]              # (nwet, NT, nz)
    T, S = cols(f["T"]), cols(f["S"])
    ice = cols(f["ice"])
    xs_static = (T, S, static.kmt, cols(sw), ice if st.ice_gas else jnp.zeros_like(ice),
                 cols(f["iron"]) * 1.0e-3 / SECS)
    n_day = max(1, int(round(st.nbgc / st.dt)))             # ecosystem sub-steps per day
    if st.diurnal:
        norm = sum(diurnal_factor(geo.lat, geo.lon, t, (k + 0.5) / n_day) for k in range(n_day)) / n_day
        k0 = jnp.floor(jnp.mod(t, 1.0) * n_day + 1.0e-6)
    geo_z = (geo.dz, geo.zc, geo.zw[1:])
    dtb = st.dt * SECS / st.nbgc

    # Columns are processed in batches; each batch is rematerialised on the reverse
    # pass, so a gradient holds the tape of one batch instead of the whole ocean.
    n = c.shape[0]
    B = min(st.batch, n)
    nb = -(-n // B)
    pad = nb * B - n

    def split(a):
        if pad:
            a = jnp.concatenate([a, jnp.broadcast_to(a[:1], (pad,) + a.shape[1:])])
        return a.reshape((nb, B) + a.shape[1:])

    def join(a):
        return a.reshape((nb * B,) + a.shape[2:])[:n]

    @jax.checkpoint
    def batch_tendency(xb, cfg_, xco2_):
        return jax.vmap(lambda ci, Ti, Si, ki, swi, ifr, iron: _column_tendency(
            ci, Ti, Si, ki, swi, ifr, iron, xco2_, geo_z, cfg_, st))(*xb)

    xs_b = tuple(split(a) for a in xs_static)
    xco2 = jnp.asarray(xco2, c.dtype)
    diag = 0.0
    for i in range(st.nbgc):
        if st.diurnal:                                       # same daily mean, zero at night
            fac = diurnal_factor(geo.lat, geo.lon, t, (k0 + i + 0.5) / n_day) / jnp.maximum(norm, 1.0e-9)
            xs_b = xs_b[:3] + (split(cols(sw * fac)),) + xs_b[4:]
        dc, dg = jax.lax.map(lambda xb: batch_tendency(xb, cfg, xco2), (split(c),) + xs_b)
        dc, dg = join(dc), join(dg)
        if st.positive == "patankar":
            safe = jnp.maximum(c, 1e-30)
            c = jnp.where(dc < 0.0, c / (1.0 - dtb * jnp.minimum(dc, 0.0) / safe), c + dtb * dc)
        else:
            c = jnp.maximum(c + dtb * dc, 0.0)
        diag = diag + dg / st.nbgc
    c = jnp.moveaxis(c, 0, -1) / static.to_marbl[:, None, None]
    Cn = jnp.zeros((NT, nz, shape[2] * shape[3]), C.dtype).at[:, :, static.wetidx].set(c)
    d2 = jnp.zeros((diag.shape[1], shape[2] * shape[3]), C.dtype).at[:, static.wetidx].set(diag.T)
    return Cn.reshape(shape) * geo.wet3[None], d2.reshape((-1,) + shape[2:])


def restore(C, static: Static, st: Settings, names):
    """Relaxation to the observed state below z_relax (exact over one step)."""
    w = 0.5 * (1.0 + jnp.tanh((static.geo.zc - st.z_relax) / max(st.dz_relax, 1e-6)))
    fac = 1.0 - jnp.exp(-w * st.dt / st.tau_relax)            # (nz,)
    d = -(C - static.Ctar) * fac[None, :, None, None] * static.restore_w[:, None, None, None]
    if st.alk_follow_no3:                                     # transport conserves potential alkalinity
        i_no3 = names.index("NO3")
        for n in ("ALK", "ALK_ALT_CO2"):
            d = d.at[names.index(n)].set(-d[i_no3])
    C = C + d
    fs = 1.0 - jnp.exp(-st.dt * static.sponge)               # (ny,) lateral sponge, all tracers
    C = C - (C - static.Ctar) * fs[None, None, :, None]
    return C * static.geo.wet3[None]


def _map_tracers(fn, C, chunk, *args):
    """fn(C, *args) for all tracers at once, or group by group with rematerialisation."""
    nt = C.shape[0]
    if not chunk or chunk >= nt or nt % chunk:
        return fn(C, *args)
    ck = jax.checkpoint(fn)
    out = jax.lax.map(lambda c: ck(c, *args), C.reshape((nt // chunk, chunk) + C.shape[1:]))
    return out.reshape(C.shape)


# --------------------------------------------------------------------------
# one model step and the time loop
# --------------------------------------------------------------------------
def make_step(static: Static, st: Settings):
    names = tracer_names()
    geo = static.geo
    ix = {n: names.index(n) for n in names}
    k100 = int(np.argmin(np.abs(np.asarray(geo.zc) - 100.0)))
    k200 = int(np.argmin(np.abs(np.asarray(geo.zc) - 200.0)))

    def step(C, t, cfg, forc: Forcing, xco2):
        f = forcing_at(forc, t)
        sw = daily_insolation(geo.lat, st.doy0 + t, st.transmissivity)[:, None] * jnp.ones_like(f["mld"])
        sw = sw * ((1.0 - f["ice"]) + f["ice"] * st.tau_ice)
        if st.sw_forcing:
            sw = jnp.maximum(f["sw"], 0.0) * geo.col
        C = _map_tracers(lambda c, U, V, W: tr.advect(c, U, V, W, geo, st.dt, st.nsub, st.Kh),
                         C, st.tracer_chunk, f["U"], f["V"], f["W"])
        C, d2 = ecosystem(C, f, sw, xco2, cfg, static, st, t)
        C = restore(C, static, st, names)
        if st.fe_tau > 0.0:
            i_fe = ix["Fe"]
            C = C.at[i_fe].add(-(C[i_fe] - f["Fe"]) * (1.0 - math.exp(-st.dt / st.fe_tau)) * geo.wet3)
        Kz = tr.kz_global(geo, f["mld"], st.kz_ml, st.kz_bg)
        C = _map_tracers(lambda c, kz: jnp.maximum(tr.vertical_mixing(c, kz, geo, st.dt), 0.0),
                         C, st.tracer_chunk, Kz) * geo.wet3[None]
        chl = C[ix["spChl"]] + C[ix["diatChl"]] + C[ix["diazChl"]]
        diag = dict(
            chl_surf=chl[0], NO3_surf=C[ix["NO3"]][0], spC_surf=C[ix["spC"]][0],
            diatC_surf=C[ix["diatC"]][0], zooC_surf=C[ix["zooC"]][0], spChl_surf=C[ix["spChl"]][0],
            diatChl_surf=C[ix["diatChl"]][0], PO4_surf=C[ix["PO4"]][0], Fe_surf=C[ix["Fe"]][0],
            O2_surf=C[ix["O2"]][0], SST=f["T"][0], mld=f["mld"],
            NPP=d2[0] * SECS, POC_100=d2[1] * SECS, fco2=d2[2] * SECS, fo2=d2[3] * SECS, pco2=d2[4],
            NO3_100=C[ix["NO3"]][k100], O2_200=C[ix["O2"]][k200],
            chl_int=jnp.sum(chl * geo.dz[:, None, None], axis=0))
        return C, diag

    return step


def make_runner(static: Static, st: Settings, checkpoint=True):
    """run(C, cfg, forc, xco2, t0, n) -> (C after n steps, time-mean diagnostics).

    With checkpoint=True each step is rematerialised on the reverse pass, so
    the memory of a gradient is one stored state per step plus one step's
    tape, instead of the tape of every step.
    """
    step = make_step(static, st)

    def run(C, cfg, forc, xco2, t0, n: int):
        def body(carry, i):
            C, acc = carry
            C, d = step(C, t0 + i * st.dt, cfg, forc, xco2)
            return (C, {k: acc[k] + d[k] / n for k in acc}), None

        body_ = jax.checkpoint(body) if checkpoint else body
        ny, nx = C.shape[2:]
        acc0 = {k: jnp.zeros((ny, nx), C.dtype) for k in DIAG_KEYS}
        (C, acc), _ = jax.lax.scan(body_, (C, acc0), jnp.arange(n))
        return C, acc

    return run


def make_runner_nested(static: Static, st: Settings, inner: int):
    """Two-level checkpointing for long differentiable windows.

    n must be a multiple of `inner`. Reverse-mode memory is about
    (n / inner + inner) stored states plus one step's tape.
    """
    step = make_step(static, st)

    def run(C, cfg, forc, xco2, t0, n: int):
        assert n % inner == 0, "n must be a multiple of inner"

        @jax.checkpoint
        def one(carry, i):
            C, acc = carry
            C, d = step(C, t0 + i * st.dt, cfg, forc, xco2)
            return (C, {k: acc[k] + d[k] / n for k in acc}), None

        @jax.checkpoint
        def chunk(carry, j):
            carry, _ = jax.lax.scan(one, carry, j * inner + jnp.arange(inner))
            return carry, None

        ny, nx = C.shape[2:]
        acc0 = {k: jnp.zeros((ny, nx), C.dtype) for k in DIAG_KEYS}
        (C, acc), _ = jax.lax.scan(chunk, (C, acc0), jnp.arange(n // inner))
        return C, acc

    return run


# --------------------------------------------------------------------------
# parameters
# --------------------------------------------------------------------------
def with_params(cfg, theta: dict):
    """cfg with some entries replaced. Keys: 'name' or 'name:i' (i = sp, diat, diaz or 0, 1, 2)."""
    pft = {"sp": 0, "diat": 1, "diaz": 2}
    upd = {}
    for key, val in theta.items():
        if ":" in key:
            name, i = key.split(":")
            i = pft.get(i, None) if i in pft else int(i)
            cur = list(upd.get(name, getattr(cfg, name)))
            cur[i] = val
            upd[name] = tuple(cur)
        else:
            upd[key] = val
    return cfg._replace(**upd)


def get_param(cfg, key):
    pft = {"sp": 0, "diat": 1, "diaz": 2}
    if ":" in key:
        name, i = key.split(":")
        return float(getattr(cfg, name)[pft[i] if i in pft else int(i)])
    return float(getattr(cfg, key))
