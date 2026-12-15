"""Column water budget of WRF Tiedtke convection (issue #2850).

Residual per column: int (dq_v + dq_c + dq_i) dp/g + precip  [kg/m2/s];
zero when the scheme conserves water.  Runs ``tiedtke_wrf`` directly (fp64)
on idealized moist tropical columns (30 pure-sigma levels, sigma_top 0.02,
dt 600 s, low-level moisture convergence 3e-8 kg/kg/s) for two cloud-top
temperatures, on the #2850 report's fixture (two cloud-top and two cold
surface temperatures) and on the oracle fixture's 2 x 21 columns; every case
also runs the host adapter for the frozen moist-enthalpy residual.

``--variant noclip`` is an INSTRUMENT ONLY: it re-executes the module source
with the two surface-flux clips removed, so precipitation may go negative.
If that closes the budget, the clips are the whole source of the residual.

Writes ``<out>/tiedtke_water_budget_<label>.npz`` (stamped with git SHA; pass a
distinct ``--label`` per variant, the default ``code`` is overwritten).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import types
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from legoesm import constants as C
from legoesm.thermo import saturation_mixing_ratio
from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
import legoesm.atmosphere.physics.convection.tiedtke as tmod

NCOL, NLEV, SIGMA_TOP, DT = 32, 30, 0.02, 600.0
_CLIPS = ("    prfl = jnp.maximum(prfl, 0.0)\n", "    psfl = jnp.maximum(psfl, 0.0)\n")
_CORR = "    zdmfdp_c = jnp.where(evdd, fdd * zdmfdp, zdmfdp)\n"
_FIX = Path(__file__).resolve().parents[2] / "tests/atmosphere/oracle_fixtures/tiedtke_wrf.npz"


def scheme(variant):
    if variant == "code":
        return tmod
    src = Path(tmod.__file__).read_text()
    for c in _CLIPS:
        if c not in src:
            raise SystemExit(f"noclip: clip line not found: {c!r}")
        src = src.replace(c, "")
    # the #2850 downdraft-evaporation correction compensates the clip: off too
    if _CORR not in src:
        raise SystemExit(f"noclip: correction line not found: {_CORR!r}")
    src = src.replace(_CORR, "    zdmfdp_c = zdmfdp\n")
    m = types.ModuleType("tiedtke_noclip")
    exec(compile(src, tmod.__file__, "exec"), m.__dict__)
    return m


def idealized(T_top):
    rng = np.random.default_rng(0)
    sh = np.linspace(SIGMA_TOP, 1.0, NLEV + 1)          # float64 levels
    sf = 0.5 * (sh[1:] + sh[:-1])
    ps = 1.0e5 + rng.normal(0.0, 300.0, NCOL)
    ph, pf = sh[None] * ps[:, None], sf[None] * ps[:, None]
    Tp = T_top + (300.0 - T_top) * (sf - sf[0]) / (sf[-1] - sf[0])
    T = Tp[None] + rng.normal(0.0, 0.5, (NCOL, NLEV))
    rh = np.clip(0.9 - 0.4 * (1.0 - sf[None]) + rng.normal(0, 0.05, (NCOL, NLEV)), 0.1, 0.99)
    q = rh * np.asarray(saturation_mixing_ratio(jnp.asarray(T), jnp.asarray(pf)))
    dqdyn = np.where(sf[None] > 0.8, 3.0e-8, 0.0) * np.ones((NCOL, 1))
    T, q, ph, pf = map(jnp.asarray, (T, q, ph, pf))
    z, _ = compute_heights_from_sigma(T, ph, q)
    z0 = jnp.zeros((NCOL, NLEV))
    return dict(T=T, q_v=q, u=z0, v=z0, p_full=pf, p_half=ph, geopotential=C.g * z,
                omega=z0, dq_v_dt_dyn=jnp.asarray(dqdyn), dq_v_dt_pbl=z0,
                surface_moisture_flux=jnp.full(NCOL, 5.0e-5), land=jnp.zeros(NCOL),
                sigma=jnp.broadcast_to(jnp.asarray(sf), (NCOL, NLEV)), dt=DT)


def issue_fixture(T_top, T_sfc=300.0):
    """The #2850 report's fixture (32 columns, 30 levels, fp64 sigma levels)."""
    from legoesm.grids.vertical import create_sigma_coordinate
    sig = create_sigma_coordinate(NLEV, sigma_top=SIGMA_TOP, dtype=jnp.float64)
    rng = np.random.default_rng(0)
    s3 = (4, 8, NLEV)
    Tp = T_sfc - (T_sfc - T_top) * np.linspace(0, 1, NLEV)[::-1]
    T = np.broadcast_to(Tp, s3) + rng.normal(0, 0.3, s3)
    qp = 18e-3 * np.exp(-3 * np.linspace(0, 1, NLEV)[::-1])
    q = np.broadcast_to(qp, s3) * (1 + 0.05 * rng.normal(0, 1, s3))
    T, q = (jnp.asarray(a.reshape(NCOL, NLEV)) for a in (T, q))
    ps = jnp.full(NCOL, 1.0e5)
    ph = jnp.asarray(sig.sigma_half)[None] * ps[:, None]
    pf = jnp.asarray(sig.sigma_full)[None] * ps[:, None]
    z, _ = compute_heights_from_sigma(T, ph, q)
    z0 = jnp.zeros((NCOL, NLEV))
    dqdyn = jnp.where(jnp.arange(NLEV) >= NLEV - 4, 3.0e-8, 0.0) * jnp.ones((NCOL, 1))
    return dict(T=T, q_v=q, u=z0, v=z0, p_full=pf, p_half=ph, geopotential=C.g * z,
                omega=z0, dq_v_dt_dyn=dqdyn, dq_v_dt_pbl=z0,
                surface_moisture_flux=jnp.full(NCOL, 3.0e-5), land=jnp.zeros(NCOL),
                sigma=jnp.broadcast_to(jnp.asarray(sig.sigma_full), (NCOL, NLEV)), dt=DT)


def oracle_cases():
    import json
    fx = dict(np.load(_FIX))
    keys = ("T", "q_v", "u", "v", "p_full", "p_half", "geopotential", "omega",
            "dq_v_dt_dyn", "dq_v_dt_pbl", "surface_moisture_flux", "land", "sigma")
    dt = json.loads(str(fx["meta"]))["dt"]
    for fk in ("F1", "F2"):
        yield f"oracle_{fk}", {**{k: jnp.asarray(fx[f"{fk}/in/{k}"], jnp.float64) for k in keys}, "dt": dt}


def budget(mod, a):
    o = mod.tiedtke_wrf(**a)
    # host adapter (what every convection: tiedtke lane receives)
    h, _ = mod.tiedtke_convection(
        a["T"], a["q_v"], a["p_full"], a["p_half"], a["u"], a["v"], a["dt"],
        geopotential=a["geopotential"], omega=a["omega"], dq_v_dt_dyn=a["dq_v_dt_dyn"],
        dq_v_dt_pbl=a["dq_v_dt_pbl"], surface_moisture_flux=a["surface_moisture_flux"],
        land_frac=jnp.asarray(a["land"], a["T"].dtype), sigma=a["sigma"])
    dpg = (a["p_half"][:, 1:] - a["p_half"][:, :-1]) / C.g
    resid = jnp.sum((o.dq_v_dt + o.dq_c_dt + o.dq_i_dt) * dpg, -1) + o.precip
    scale = jnp.sum(jnp.abs(o.dq_v_dt) * dpg, -1)
    # scheme's own convention (water only, L_f = 0): c_pd T + L_v q_v
    energy = jnp.sum((C.c_pd * o.dT_dt + C.L_v * o.dq_v_dt) * dpg, -1)
    # host (frozen) convention c_pd T + L_v q_v - L_f q_i: the surface snow
    # leaving the column carries -L_f per kg, so d/dt int h = +L_f snow
    efroz = (jnp.sum((C.c_pd * h.dT_dt + C.L_v * h.dq_v_dt - C.L_f * h.dq_i_conv_dt) * dpg, -1)
             - C.L_f * h.precip_frozen_sfc)
    return {k: np.asarray(v) for k, v in dict(
        resid=resid, scale=scale, precip=o.precip, snow=o.precip_snow,
        ldcum=o.ldcum, energy=energy, efroz=efroz).items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=("code", "noclip"), default="code")
    p.add_argument("--label", default="code", help="tag for the output file")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    src = Path(tmod.__file__).resolve()
    sha = subprocess.run(["git", "-C", str(src.parent), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(src.parent), "status", "--porcelain", "--", str(src)],
                           capture_output=True, text=True).stdout
    print("scheme source", src, file=sys.stderr)
    fn = scheme(a.variant)
    cases = ([(f"Ttop{int(t)}", idealized(t)) for t in (240.0, 200.0)]
             + [(f"issue_Ttop{int(t)}", issue_fixture(t)) for t in (240.0, 200.0)]
             + [(f"issue_cold_Tsfc{t:g}", issue_fixture(200.0, t)) for t in (272.0, 274.5)]
             + list(oracle_cases()))
    res = {}
    for name, args in cases:
        b = budget(fn, args)
        for k, v in b.items():
            res[f"{name}/{k}"] = v
        i = int(np.argmax(np.abs(b["resid"])))
        print(f"{a.label} {name}: active {int(b['ldcum'].sum())}/{b['ldcum'].size} "
              f"max|resid|={abs(b['resid'][i]):.3e} kg/m2/s at col {i} (P={b['precip'][i]:.3e}, "
              f"resid/int|dqv|={b['resid'][i] / max(b['scale'][i], 1e-300):+.3e}) "
              f"min P={b['precip'].min():+.3e} max|E|={np.abs(b['energy']).max():.3e} "
              f"max|E_frozen|={np.abs(b['efroz']).max():.3e} W/m2 max snow={b['snow'].max():.3e} "
              f"mixed rain+snow cols={int(((b['snow'] > 0) & (b['precip'] > b['snow'])).sum())}",
              flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"tiedtke_water_budget_{a.label}.npz"
    np.savez(f, git_sha=sha, dirty=dirty, variant=a.variant, cases=[c for c, _ in cases], **res)
    print("wrote", f, "sha", sha, "dirty_atm:", repr(dirty), file=sys.stderr)


if __name__ == "__main__":
    main()
