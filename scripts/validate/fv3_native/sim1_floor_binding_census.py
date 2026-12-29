"""Census of the FV3-duo SIM1 non-hydrostatic pressure floor (issue #2769).

SIM1 (nh_utils.F90:1302-1319, ``fv3_nh_core.sim1_solver``) backs out the
layer thickness as ``dz = -dm*R*pt*p_eff**(kappa-1)`` with
``p_eff = max(p_fac*pm, p1+pm)``.  When the max picks ``p_fac*pm`` the
floor changes dz. The optional global fixer returns the net step error;
this diagnostic isolates the projection work separately and counts how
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

The paired unlimited solve additionally diagnoses signed and absolute work
in J/m2 per column sample, separated by C/D caller. These sample means are
not area-weighted global work, and scratch C-stage work is not accumulated
physical energy. Invalid unlimited EOS is fatal through the nonfinite check.

Nothing here prints a verdict; numbers go to JSON with git SHA and every
effective flag.
"""
from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
import os
from pathlib import Path
import json
import subprocess
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np


def floor_ratio(dz, dm, pt, pm, rgas, kappa):
    """``p_eff/pm`` recovered from SIM1's dz back-out."""
    return jnp.exp(jnp.log(dz / (-dm * rgas * pt)) / (kappa - 1.0)) / pm


def floor_work(dm, pt, dz_limited, dz_unlimited, rgas, kappa, ptop):
    """Signed floor-only H_L-H_U per column [J/m2], including the lid.

    This is a projection diagnostic, not C-stage accumulated physical work.
    Reuse the production NH quadrature on differences: PE is linear in dz,
    and fixed winds/terrain cancel. Undefined unlimited EOS yields NaN.
    """
    from legoesm.core.fv3_dynamics import fv3_nh_column_energy
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV

    def temperature(dz):
        p = jnp.exp(jnp.log(-dm * rgas * pt / dz) / (1.0 - kappa))
        return pt * p ** kappa

    dtemp = temperature(dz_limited) - temperature(dz_unlimited)
    ddz = dz_limited - dz_unlimited
    zero = jnp.zeros_like(dm)
    work = fv3_nh_column_energy(
        dtemp, dm * FV3_GRAV, ddz, zero, jnp.zeros(dm.shape[:-1]),
        lambda energy: jnp.sum(dm * FV3_GRAV * energy, axis=-1),
        cv=rgas * (1.0 - kappa) / kappa, grav=FV3_GRAV) / FV3_GRAV
    return work - ptop * jnp.sum(ddz, axis=-1)


def make_wrapper(real, records, p_fac_override, tol):
    def wrapped(dt, rgas, gama, kappa, dm2, pm2, pem, w2, dz2, pt2, ws,
                p_fac):
        pf = p_fac if p_fac_override is None else p_fac_override
        pe, w_out, dz_out = real(dt, rgas, gama, kappa, dm2, pm2, pem, w2,
                                 dz2, pt2, ws, pf)
        # p1/w do not read p_fac. The paired reconstruction isolates the
        # projection without changing a returned bit of the actual solve.
        _, _, dz_u = real(dt, rgas, gama, kappa, dm2, pm2, pem, w2,
                          dz2, pt2, ws, 0.0)
        work = floor_work(dm2, pt2, dz_out, dz_u, rgas, kappa, pem[:, 0])
        stage = sys._getframe(1).f_code.co_name  # static trace-time metadata
        r = floor_ratio(dz_out, dm2, pt2, pm2, rgas, kappa)
        n_floor = jnp.sum(r <= pf * (1.0 + tol))
        pf_seen = float(pf)  # static deck constant; a tracer raises here
        jax.debug.callback(
            lambda m, c, n, b, w, wa, nc: records.append(
                (float(m), int(c), int(n), pf_seen, int(b), float(w),
                 float(wa), int(nc), stage)),
            jnp.min(r), n_floor, jnp.asarray(r.size),
            jnp.sum(~jnp.isfinite(r)) + jnp.sum(~jnp.isfinite(work)),
            jnp.sum(work), jnp.sum(jnp.abs(work)), jnp.asarray(work.size))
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
    ap.add_argument("--case", choices=("flat", "mountain-wave"), default="flat")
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
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.atmosphere.idealized.topography import gaussian_mountain
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV, FV3_RADIUS_M
    set_policy(PrecisionPolicy.fp64())
    terrain = None
    if a.case == "mountain-wave":
        # np.array: the grid builder fills halos in place, JAX arrays are read-only.
        terrain = lambda lon, lat: np.array(FV3_GRAV * gaussian_mountain(  # noqa: E731
            lon, lat, FV3_RADIUS_M, h_0=3000.0, sigma=500000.0,
            lon_c=np.pi / 2, lat_c=np.pi / 6))
    grid = create_fv3_duo_grid(a.n, phis_fn=terrain)
    cfg = FV3DuoConfig(km=a.km, eta=a.eta, hydrostatic=False, moist=False,
                       n_split=8, k_split=1, consv_te=0.0,
                       consv_te_adiabatic=False, consv_te_include_lid=True,
                       p_fac=0.05)  # FV3's floor: the model's default has none
    model = FV3DuoDynamicsModel(grid, cfg)
    ic = {"case": "dcmip16_bc", "do_pert": True,
          "use_dcmip2016_perturbation": False, "terrain": a.case,
          "mountain": (dict(h_0_m=3000.0, sigma_m=500000.0,
                            lon_c_deg=90.0, lat_c_deg=30.0, filter_iter=0)
                       if terrain else None),
          "sampled_peak_m": float(np.max(np.asarray(grid.ctx_jax.hs6)) / FV3_GRAV)}
    st = model.dcmip16_initial_state(
        do_pert=ic["do_pert"],
        use_dcmip2016_perturbation=ic["use_dcmip2016_perturbation"])

    rows = []
    t0 = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    for s in range(a.steps):
        records.clear()
        st = model.step(st, a.dt)
        jax.effects_barrier()
        w = np.asarray(st["state"]["w"])
        if not np.all(np.isfinite(w)):
            raise RuntimeError(f"non-finite w at step {s + 1}")
        rec = np.asarray([r[:8] for r in records], dtype=float)
        if not records or rec[:, 4].sum() > 0:
            # a NaN/inf ratio would count as "not floored"
            raise RuntimeError(f"no SIM1 calls or non-finite ratio/work at step {s + 1}")
        rows.append({"step": s + 1, "day": (s + 1) * a.dt / 86400.0,
                     "n_calls": len(records),
                     "p_fac_seen": sorted(set(rec[:, 3].tolist())),
                     "min_ratio": float(rec[:, 0].min()),
                     "n_floored": int(rec[:, 1].sum()),
                     "n_cells": int(rec[:, 2].sum()),
                     "max_abs_w": float(np.abs(w).max()),
                     "work_by_stage": {stage: {
                         "signed_sum_J_m2": sum(r[5] for r in records if r[8] == stage),
                         "absolute_sum_J_m2": sum(r[6] for r in records if r[8] == stage),
                         "column_samples": sum(r[7] for r in records if r[8] == stage),
                         "signed_mean_J_m2": sum(r[5] for r in records if r[8] == stage)
                         / sum(r[7] for r in records if r[8] == stage),
                         "absolute_mean_J_m2": sum(r[6] for r in records if r[8] == stage)
                         / sum(r[7] for r in records if r[8] == stage),
                     } for stage in sorted({r[8] for r in records})}})
        if (s + 1) % 24 == 0 or s == 0 or s + 1 == a.steps:
            print(rows[-1], f"{time.time() - t0:.0f}s", flush=True)
            # partial dump so a walltime kill still leaves the census so far
            out = {"git_sha": _git_sha(), "args": vars(a),
                   "x64": bool(jax.config.jax_enable_x64),
                   "fv3_nh_core_file": nc.__file__,
                   "config": cfg._asdict(), "ic": ic,
                   "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "core_sha256": hashlib.sha256(Path(nc.__file__).read_bytes()).hexdigest(),
                   "job_id": os.environ.get("SLURM_JOB_ID"),
                   "started_utc": started_utc,
                   "platform": jax.default_backend(),
                   "precision_policy": repr(get_policy()),
                   "environment": {key: os.environ.get(key) for key in (
                       "JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS", "JAX_DEBUG_NANS",
                       "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "SLURM_CPUS_PER_TASK",
                       "SLURM_JOB_NODELIST")},
                   "complete": s + 1 == a.steps,
                   "rows": rows}
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1, default=str)
    print("WROTE", a.out, "total floored:",
          sum(r["n_floored"] for r in rows),
          "min ratio:", min(r["min_ratio"] for r in rows))


if __name__ == "__main__":
    main()
