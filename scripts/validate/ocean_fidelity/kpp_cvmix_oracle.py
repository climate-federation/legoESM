"""KPP boundary-layer structures (``legacy``, ``cvmix``) against compiled CVMix on ORAS5 columns.

1. Depth.  Every ice-free 1-degree ORAS5 column whose top ``--nlev`` levels are all wet, forced by
   ERA5 daily-mean stress, net heat and freshwater flux of the same day, goes through (a) the port at its
   default settings in both structures, (b) the port's cvmix structure at its hard limits (all smoothing
   off, unrounded similarity constants) and (c) the original CVMix Fortran (``kpp_cvmix_driver.F90``).
   The oracle inputs (surface-layer contrasts, N) are built here from the MOM6 definition with an explicit
   overlap matrix, not with the port's code.
   Arm (b) is the instrument check: the script stops unless it reproduces CVMix (``HARD_*`` below).
2. Column runs.  The same columns are integrated ``--days`` days with each structure and nothing else
   changed (KPP + penetrating shortwave + surface fluxes + implicit vertical diffusion; no advection, so
   only the paired difference between the arms is a KPP signal; ORAS5 at the end date is a rough reference).
   The script stops if the heat or salt budget of a run does not close.

ERA5 fluxes are positive downward.  The kernel only has the surface buoyancy flux (shortwave counted at the
surface), so CVMix gets the same value.  Build the driver from the pinned CVMix commit, e.g.
    git clone https://github.com/CVMix/CVMix-src && git -C CVMix-src checkout fce422195a
    for f in cvmix_kinds_and_types cvmix_math cvmix_utils cvmix_put_get cvmix_background cvmix_kpp; do
      gfortran -O2 -cpp -c CVMix-src/src/shared/$f.F90; done
    gfortran -O2 -cpp *.o kpp_cvmix_driver.F90 -o kpp_cvmix_driver
Run through SLURM: JAX_ENABLE_X64=1 python kpp_cvmix_oracle.py --driver ... --oras5 ... --era5 ...
    --dz-file ... --out ...
"""
from __future__ import annotations

import argparse
import datetime as dt_
import functools
import json
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.ocean.diagnostics import mixed_layer_depth
from legoesm.ocean.eos import wright_eos
from legoesm.ocean.physics.shortwave_penetration import shortwave_penetration_tendency
from legoesm.ocean.physics.vertical_mixing import build_dz_half, implicit_vertical_diffusion_ocean, kpp
from legoesm.ocean.physics.vertical_mixing._shared import surface_buoyancy_flux
from legoesm.ocean.physics.vertical_mixing.config import KPPConfig
from legoesm.ocean.vertical import create_z_star_from_thicknesses

LEGACY = KPPConfig(bld_structure="legacy")
CVMIX = KPPConfig(bld_structure="cvmix")
# CVMix derives the LMD94 similarity constants from zeta_m = -0.2 and zeta_s = -1; the port stores them rounded.
_EXACT = dict(c_m=12.0 * 4.2**-0.25, a_m=1.8 * 4.2**-0.25, c_s=24.0 * 17.0**0.5, a_s=-7.0 * 17.0**0.5)
HARD = CVMIX._replace(**_EXACT, crossing_sharpness=1e12, bl_min_depth_width_frac=0.0, min_vt2_width=0.0,
                      mo_limit_width_m=0.0, mo_stable_width_bf=0.0)
ARMS = {"legacy": LEGACY, "cvmix": CVMIX, "cvmix_hard": HARD}
BANDS = {"Southern Ocean (<35S)": (-90, -35), "tropics (20S-20N)": (-20, 20), "all": (-90, 90)}
# Instrument gate, every column: the port computes its own contrasts, N and w_s, so agreement tests those too.
# Set after the measurement (largest difference 2.8e-6 in 128,899 columns, median 1e-12): changing the density by
# one float64 ulp moves CVMix's own depth by up to 2.6e-6, so 1e-8 cannot be asked of every column.
HARD_REL, HARD_SHARE = 1e-5, 1.0
HEAT_TOL_W_M2, SALT_TOL_REL = 1e-6, 1e-12
RHO0, G, CP = constants.rho_ocean, constants.g, constants.c_sw
SECONDS_PER_DAY = 86400.0
ERA5 = {n: i for i, n in enumerate(("u10", "v10", "t2m", "d2m", "msl", "sp", "ssrd", "strd", "tp", "sf",
                                    "sshf", "slhf", "ssr", "str", "ewss", "nsss", "e"))}


def surface_layer_weights(dz, epsilon):
    """W[k, j]: share of cell j in the mean over [0, epsilon * max(centre_k, dz_0)] (MOM6
    KPP_compute_BLD thickness overlaps); rows sum to 1."""
    zb = np.cumsum(dz)
    zt = zb - dz
    sl = epsilon * np.maximum(zb - 0.5 * dz, dz[0])
    return np.clip(np.minimum(sl[:, None], zb[None]) - zt[None], 0.0, None) / sl[:, None]


def oracle_inputs(T, S, u, v, dz, epsilon):
    """(delta_buoy, delta_V2, N_iface) as MOM6 hands them to CVMix; density at each cell's
    top-interface pressure rho_0 g z, N from the interface below the cell, 0 at top and bottom."""
    W = surface_layer_weights(dz, epsilon)
    eos = lambda t, s, p: np.asarray(wright_eos(jnp.asarray(t), jnp.asarray(s), jnp.asarray(p)))
    p = np.broadcast_to(RHO0 * G * (np.cumsum(dz) - dz), T.shape)
    db = G / RHO0 * (eos(T, S, p) - eos(T @ W.T, S @ W.T, p))
    dv2 = (u - u @ W.T) ** 2 + (v - v @ W.T) ** 2
    n2 = G / RHO0 * (eos(T[:, 1:], S[:, 1:], p[:, 1:]) - eos(T[:, :-1], S[:, :-1], p[:, 1:])) / (
        0.5 * (dz[1:] + dz[:-1]))
    zero = np.zeros((T.shape[0], 1))
    return db, dv2, np.concatenate([zero, np.sqrt(np.maximum(n2, 0.0)), zero], axis=1)


def run_driver(driver, tmp, dz, ustar, bf_stable, db, dv2, n_iface):
    """CVMix depth [m] (with, without the Monin-Obukhov limit), then MOM6's top-cell floor."""
    fin, fout = tmp / "cvmix_in.bin", tmp / "cvmix_out.bin"
    with open(fin, "wb") as f:
        np.asarray([len(ustar), len(dz)], np.float64).tofile(f)
        np.asarray(dz, np.float64).tofile(f)
        np.concatenate([ustar[:, None], bf_stable[:, None], db, dv2, n_iface], 1).astype(np.float64).tofile(f)
    subprocess.run([str(driver), str(fin), str(fout)], check=True)
    h = np.fromfile(fout, np.float64).reshape(-1, 2)
    assert h.shape[0] == len(ustar) and np.isfinite(h).all()
    return np.maximum(h, dz[0])


def hard_limit_share(h_port, h_cvmix):
    """Share of columns where the port's hard limit gives the CVMix depth; stops below the gate."""
    share = float(np.mean(np.abs(h_port / h_cvmix - 1) <= HARD_REL))
    if share < HARD_SHARE:
        raise SystemExit(f"only {share:.4%} of the hard-limit depths match CVMix to {HARD_REL}; largest "
                         f"relative difference {np.abs(h_port / h_cvmix - 1).max():.2e}")
    return share


def load_day(args, day):
    o = np.load(args.oras5 / f"{day}.npy", mmap_mode="r")
    f = np.load(args.era5 / f"{day}.npy", mmap_mode="r")
    nz = (o.shape[0] - 4) // 4                              # T, S, u, v at nz levels + 4 surface fields
    q = {k: np.asarray(o[i * nz:i * nz + args.nlev], np.float64) for i, k in enumerate("TSuv")}
    q["ice"], q["mlotst"] = np.asarray(o[4 * nz + 2], np.float64), np.asarray(o[4 * nz + 1], np.float64)
    flux = {k: np.asarray(f[i], np.float64) for k, i in ERA5.items()}
    return q, flux


def surface_forcing(fl, sel, T0, S0):
    q = {k: jnp.asarray(fl[k][sel]) for k in ("ssr", "str", "sshf", "slhf", "ewss", "nsss", "tp", "e")}
    q_net = q["ssr"] + q["str"] + q["sshf"] + q["slhf"]
    fw = (q["tp"] + q["e"]) * constants.rho_water            # e is negative for evaporation
    B_f, QT, QS = surface_buoyancy_flux(q_net, fw, None, T0, S0, g=G, rho_0=RHO0, c_sw=CP,
                                        real_salt_in_qs=True, eos_fn=wright_eos)
    return dict(tx=q["ewss"], ty=q["nsss"], q_net=q_net, sw=q["ssr"], B_f=B_f, QT=QT, QS=QS)


@functools.partial(jax.jit, static_argnames=("cfg",))
def depth(cfg, T, S, u, v, tx, ty, B_f):
    zc = create_z_star_from_thicknesses(np.asarray(DZ))
    ust = jnp.sqrt(jnp.sqrt(tx**2 + ty**2 + kpp._EPS) / RHO0)
    rho = wright_eos(T, S, jnp.zeros_like(T))
    one = jnp.ones(T.shape[0])
    h = kpp._boundary_layer_depth(rho, T, S, u, v, zc, one, ust, B_f, cfg, G, eos_fn=wright_eos,
                                  N2=kpp._kpp_interface_n2(rho, T, S, 0 * one, zc, one, cfg, G, eos_fn=wright_eos))
    return h, ust


@functools.partial(jax.jit, static_argnames=("cfg", "n", "dt"))
def advance(cfg, n, dt, s, f, fcor, u0, v0):
    """``n`` steps of the column model with forcing ``f``; the initial velocity is taken as balanced,
    so rotation acts on the departure from it."""
    zc = create_z_star_from_thicknesses(np.asarray(DZ))
    dz, one = jnp.asarray(DZ), jnp.ones(fcor.shape[0])
    dzh = build_dz_half(dz)
    sw = shortwave_penetration_tendency(f["sw"], zc.dz_ref, zc.z_half_ref, one, rho_0=RHO0, c_sw=CP)

    def step(s, _):
        T, S, u, v = s
        B_f, QT, QS = surface_buoyancy_flux(f["q_net"], f["fw"], None, T[:, 0], S[:, 0], g=G, rho_0=RHO0,
                                            c_sw=CP, real_salt_in_qs=True, eos_fn=wright_eos)
        rho = wright_eos(T, S, RHO0 * G * (jnp.cumsum(dz) - 0.5 * dz))
        m = kpp.kpp_vertical_mixing(u, v, T, S, rho, 0 * one, zc, one, cfg, G, tau_x=f["tx"], tau_y=f["ty"],
                                    B_f=B_f, Q_sfc_T=QT, Q_sfc_S=QS, apply_diffusion=False, eos_fn=wright_eos)
        top = lambda x: jnp.zeros_like(T).at[:, 0].set(x / dz[0])
        T = T + dt * (m.dT_dt + sw + top((f["q_net"] - f["sw"]) / (RHO0 * CP)))
        S = S + dt * (m.dS_dt + top(QS))
        a = 0.5 * fcor[:, None] * dt
        du, dv = u - u0 + dt * top(f["tx"] / RHO0), v - v0 + dt * top(f["ty"] / RHO0)
        u = u0 + ((1 - a * a) * du + 2 * a * dv) / (1 + a * a)
        v = v0 + ((1 - a * a) * dv - 2 * a * du) / (1 + a * a)
        diff = lambda x, K: implicit_vertical_diffusion_ocean(x, K, dz, dzh, dt)
        return (diff(T, m.K_v), diff(S, m.K_v), diff(u, m.A_v), diff(v, m.A_v)), QS

    return jax.lax.scan(step, s, None, length=n)


def stats(x, w):
    """Area-weighted quantiles (0.05, 0.5, 0.95), mean and mean absolute value."""
    i = np.argsort(x)
    c = (np.cumsum(w[i]) - 0.5 * w[i]) / w.sum()
    p5, med, p95 = np.interp([0.05, 0.5, 0.95], c, x[i])
    return dict(p05=float(p5), median=float(med), p95=float(p95), mean=float(np.average(x, weights=w)),
                mean_abs=float(np.average(np.abs(x), weights=w)), max_abs=float(np.abs(x).max()), n=int(x.size))


def by_band(x, lat):
    w = np.cos(np.radians(lat))
    return {b: stats(x[m], w[m]) for b, (lo, hi) in BANDS.items() if (m := (lat >= lo) & (lat < hi)).any()}


def ice_free_columns(q, q_end):
    """Columns wet on every level and without ice at the start, and complete in
    the reference of the end date.  Unknown ice cover (NaN) does not count as
    ice-free."""
    wet = np.isfinite(np.stack([q[k] for k in "TSuv"])).all((0, 1))
    ref = np.isfinite(np.stack([q_end[k] for k in "TS"])).all((0, 1))
    return wet & ref & (q["ice"] < 0.01)


def main(argv=None):
    global DZ            # static column geometry of the jitted functions
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--oras5", type=Path, required=True)
    p.add_argument("--era5", type=Path, required=True)
    p.add_argument("--dz-file", type=Path, required=True, help="layer thicknesses [m], one per line")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dates", nargs="+", default=["2019-01-15", "2019-04-15", "2019-07-15", "2019-10-15"])
    p.add_argument("--nlev", type=int, default=46)
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--dt", type=float, default=1800.0)
    a = p.parse_args(argv)
    if not jax.config.jax_enable_x64:
        raise SystemExit("needs JAX_ENABLE_X64=1")
    if (0.5 * SECONDS_PER_DAY) % a.dt:
        raise SystemExit("--dt must divide 43200 s")
    set_policy(PrecisionPolicy.fp64())
    a.out.mkdir(parents=True, exist_ok=True)
    DZ = tuple(np.loadtxt(a.dz_file)[:a.nlev])
    dz = np.asarray(DZ)
    zc = np.cumsum(dz) - 0.5 * dz
    lat_g, _ = np.meshgrid(np.arange(-89.5, 90.0), np.arange(360.0), indexing="ij")
    keep = {}
    res = {"dates": a.dates, "nlev": a.nlev, "depth_m": float(dz.sum()), "dt_s": a.dt, "days": a.days,
           "git": subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                                 capture_output=True, text=True).stdout.strip(), "depth": {}, "run": {}}

    def add(k, x):
        keep.setdefault(k, []).append(np.asarray(x))

    for day in a.dates:
        q, fl = load_day(a, day)
        d0 = dt_.date.fromisoformat(day)
        qe, _ = load_day(a, d0 + dt_.timedelta(days=a.days))
        sel = ice_free_columns(q, qe)
        sel &= np.isfinite(np.stack([fl[k] for k in ("ssr", "ewss", "tp")])).all(0)
        T, S, u, v = (jnp.asarray(q[k][:, sel].T) for k in "TSuv")
        f = surface_forcing(fl, sel, T[:, 0], S[:, 0])
        add("lat", lat_g[sel])
        for name, cfg in ARMS.items():
            h, ust = depth(cfg, T, S, u, v, f["tx"], f["ty"], f["B_f"])
            add(f"h_{name}", h)
        db, dv2, n = oracle_inputs(*(np.asarray(x) for x in (T, S, u, v)), dz, CVMIX.epsilon_lmd)
        h = run_driver(a.driver, a.out, dz, np.asarray(ust), -np.asarray(f["B_f"]), db, dv2, n)
        add("h_oracle", h[:, 0])
        add("h_oracle_no_mo", h[:, 1])
        add("bf", f["B_f"])
        hard_limit_share(keep["h_cvmix_hard"][-1], h[:, 0])
        # --- paired column runs: half a day of day 0 forcing, full days, half a day of the last one
        fcor = 2 * constants.Omega * jnp.sin(jnp.radians(jnp.asarray(lat_g[sel])))
        ref = jnp.asarray(qe["T"][:, sel].T), jnp.asarray(qe["S"][:, sel].T)
        mld = lambda T, S: mixed_layer_depth(T, S, zc, bottom_depth=jnp.full(T.shape[0], dz.sum()))
        add("mld_start", mld(T, S)), add("mld_ref", mld(*ref)), add("sst_start", T[:, 0]), add("sst_ref", ref[0][:, 0])
        for name in ("legacy", "cvmix"):
            s, heat, salt = (T, S, u, v), 0.0, 0.0
            for i in range(a.days + 1):
                _, fi = load_day(a, d0 + dt_.timedelta(days=i))
                g = surface_forcing(fi, sel, T[:, 0], S[:, 0])
                g["fw"] = jnp.asarray((fi["tp"] + fi["e"])[sel] * constants.rho_water)
                n_st = int(round((0.5 if i in (0, a.days) else 1.0) * SECONDS_PER_DAY / a.dt))
                s, QS = advance(ARMS[name], n_st, a.dt, s, {k: g[k] for k in ("tx", "ty", "q_net", "sw", "fw")},
                                fcor, u, v)
                heat, salt = heat + n_st * a.dt * g["q_net"], salt + a.dt * QS.sum(0)
            assert all(bool(jnp.isfinite(x).all()) for x in s), (day, name, "non-finite")
            res_h = (RHO0 * CP * (s[0] - T) @ dz - heat) / (a.days * SECONDS_PER_DAY)
            res_s = ((s[1] - S) @ dz - salt) / jnp.sum(S * dz, 1)
            if not (jnp.abs(res_h).max() <= HEAT_TOL_W_M2 and jnp.abs(res_s).max() <= SALT_TOL_REL):
                raise SystemExit(f"{day} {name}: budget open, heat {jnp.abs(res_h).max()} W/m2, "
                                 f"salt {jnp.abs(res_s).max()} relative")
            add(f"heat_residual_{name}", res_h), add(f"salt_residual_{name}", res_s)
            add(f"mld_{name}", mld(s[0], s[1])), add(f"sst_{name}", s[0][:, 0])
        print(day, int(sel.sum()), "columns done", flush=True)

    k = {n: np.concatenate(v) for n, v in keep.items()}
    lat, ho = k["lat"], k["h_oracle"]
    hard_limit_share(k["h_cvmix_hard"], ho)
    res["depth"]["hard_limit_max_rel"] = float(np.abs(k["h_cvmix_hard"] / ho - 1).max())
    for name in ARMS:
        res["depth"][name] = {"rel_percent": by_band(100 * (k[f"h_{name}"] / ho - 1), lat),
                              "abs_m": by_band(k[f"h_{name}"] - ho, lat)}
    res["depth"]["oracle_m"] = by_band(ho, lat)
    res["depth"]["stable_share"] = float(np.average(k["bf"] < 0, weights=np.cos(np.radians(lat))))
    for v in ("mld", "sst"):
        res["run"][v] = {"cvmix_minus_legacy": by_band(k[f"{v}_cvmix"] - k[f"{v}_legacy"], lat),
                         **{f"{n}_minus_oras5": by_band(k[f"{v}_{n}"] - k[f"{v}_ref"], lat)
                            for n in ("legacy", "cvmix", "start")},
                         "oras5": by_band(k[f"{v}_ref"], lat)}
    for n in ("legacy", "cvmix"):
        res["run"][f"max_heat_residual_W_m2_{n}"] = float(np.abs(k[f"heat_residual_{n}"]).max())
        res["run"][f"max_salt_residual_rel_{n}"] = float(np.abs(k[f"salt_residual_{n}"]).max())
    (a.out / "kpp_cvmix_oracle.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(a.out / "kpp_cvmix_oracle.npz", **k)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
