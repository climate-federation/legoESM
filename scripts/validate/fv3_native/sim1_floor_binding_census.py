"""Census of the FV3-duo SIM1 non-hydrostatic pressure floor (issue #2769).

SIM1 (nh_utils.F90:1302-1319, ``fv3_nh_core.sim1_solver``) backs out the
layer thickness as ``dz = -dm*R*pt*p_eff**(kappa-1)`` with
``p_eff = max(p_fac*pm, p1+pm)``.  When the max picks ``p_fac*pm`` the
floor changes dz with no energy sink (RULE 0), so this probe counts how
often that happens in a real NH run.

Instrument: ``sim1_solver`` is wrapped (module global, looked up at trace
time by both the C- and D-stage Riemann solvers) and ``p_eff/pm`` is
inverted from the returned dz.  A cell is FLOORED when
``p_eff/pm <= p_fac*(1 + tol)``.  Per SIM1 call the wrapper emits the
minimum ratio, the floored-cell count and the p_fac the solver
was actually called with; they are aggregated per model
step.  ``--p-fac`` overrides the floor value for the positive control
(a value above every natural ratio must floor every cell, with min ratio
equal to p_fac).

Nothing here prints a verdict; numbers go to JSON with git SHA and every
effective flag.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np


def floor_ratio(dz, dm, pt, pm, rgas, kappa):
    """``p_eff/pm`` recovered from SIM1's dz back-out."""
    return jnp.exp(jnp.log(dz / (-dm * rgas * pt)) / (kappa - 1.0)) / pm


def make_wrapper(real, records, p_fac_override, tol):
    def wrapped(dt, rgas, gama, kappa, dm2, pm2, pem, w2, dz2, pt2, ws,
                p_fac):
        pf = p_fac if p_fac_override is None else p_fac_override
        pe, w_out, dz_out = real(dt, rgas, gama, kappa, dm2, pm2, pem, w2,
                                 dz2, pt2, ws, pf)
        r = floor_ratio(dz_out, dm2, pt2, pm2, rgas, kappa)
        n_floor = jnp.sum(r <= pf * (1.0 + tol))
        pf_seen = float(pf)  # static deck constant; a tracer raises here
        jax.debug.callback(
            lambda m, c, n, b: records.append((float(m), int(c), int(n),
                                               pf_seen, int(b))),
            jnp.min(r), n_floor, jnp.asarray(r.size),
            jnp.sum(~jnp.isfinite(r)))
        return pe, w_out, dz_out
    return wrapped


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--km", type=int, required=True)
    ap.add_argument("--eta", required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--p-fac", type=float, default=None,
                    help="override SIM1 p_fac (positive control only)")
    ap.add_argument("--tol", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import legoesm.core.fv3_nh_core as nc
    from legoesm.grids.factory import create_fv3_duo_grid
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, FV3DuoDynamicsModel)

    import legoesm
    print("legoesm.__path__", list(legoesm.__path__), "fv3_nh_core",
          nc.__file__, "x64", jax.config.jax_enable_x64, flush=True)
    records: list = []
    nc.sim1_solver = make_wrapper(nc.sim1_solver, records, a.p_fac, a.tol)
    grid = create_fv3_duo_grid(a.n)
    cfg = FV3DuoConfig(km=a.km, eta=a.eta, hydrostatic=False)
    model = FV3DuoDynamicsModel(grid, cfg)
    ic = {"case": "dcmip16_bc", "do_pert": True,
          "use_dcmip2016_perturbation": False, "terrain": "flat"}
    st = model.dcmip16_initial_state(
        do_pert=ic["do_pert"],
        use_dcmip2016_perturbation=ic["use_dcmip2016_perturbation"])

    rows = []
    t0 = time.time()
    for s in range(a.steps):
        records.clear()
        st = model.step(st, a.dt)
        jax.effects_barrier()
        w = np.asarray(st["state"]["w"])
        if not np.all(np.isfinite(w)):
            raise RuntimeError(f"non-finite w at step {s + 1}")
        rec = np.asarray(records, dtype=float)
        if not records or rec[:, 4].sum() > 0:
            # a NaN/inf ratio would count as "not floored"
            raise RuntimeError(f"no SIM1 calls or non-finite ratio at step {s + 1}")
        rows.append({"step": s + 1, "day": (s + 1) * a.dt / 86400.0,
                     "n_calls": len(records),
                     "p_fac_seen": sorted(set(rec[:, 3].tolist())),
                     "min_ratio": float(rec[:, 0].min()),
                     "n_floored": int(rec[:, 1].sum()),
                     "n_cells": int(rec[:, 2].sum()),
                     "max_abs_w": float(np.abs(w).max())})
        if (s + 1) % 24 == 0 or s == 0 or s + 1 == a.steps:
            print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
            # partial dump so a walltime kill still leaves the census so far
            out = {"git_sha": _git_sha(), "args": vars(a),
                   "x64": bool(jax.config.jax_enable_x64),
                   "fv3_nh_core_file": nc.__file__,
                   "config": cfg._asdict(), "ic": ic,
                   "complete": s + 1 == a.steps,
                   "rows": rows}
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1, default=str)
    print("WROTE", a.out, "total floored:",
          sum(r["n_floored"] for r in rows),
          "min ratio:", min(r["min_ratio"] for r in rows))


if __name__ == "__main__":
    main()
