#!/usr/bin/env python
"""Step-level adjoint growth of the calibration loss (diagnostic).

Same setup as ``scripts/run/train_amip_params_era5.py`` (run_amip launch,
eager prefix, 53 traced parameters, per-step forcing).  ONE forward over the
first ``max(horizons)`` production steps of the window records the state after
each horizon; the loss of every recorded state against the SAME ERA5 target
(the window-end snapshot passed with ``--target-hours``) is a vector, and one
VJP per entry gives ``dL_n/dz`` for every horizon ``n`` from one compiled
program.  Printed per horizon: loss, max |dL/dz| and |dL/dz|_2, with the
physics variant of every step (full radiation / no radiation / held).

A smooth geometric rise of the norm with n points to compounding of the
step Jacobians; a jump at one step names the step (and with it the physics
variant that ran there).  Not a test: prints ``GROWTHSTEP`` lines.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp

REPO = Path(__file__).resolve().parents[3]


def _trainer():
    spec = importlib.util.spec_from_file_location(
        "train_amip_params_era5", REPO / "scripts/run/train_amip_params_era5.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def runs_of(exp, step0, n):
    """Consecutive runs ``(offset, length, variant)`` of steps step0..step0+n-1
    sharing a physics variant (``mpas_cadence``, the run loop's rule)."""
    from legoesm.driver.mpas_diff_step import mpas_cadence
    kw = dict(subcycle_rad=exp["subcycle_rad"], rad_update_steps=exp["rad_update_steps"],
              hold_phys=exp["hold_phys"], phys_update_steps=exp["phys_update_steps"])
    var = [mpas_cadence(step0 + j, **kw) for j in range(n)]
    out, j0 = [], 0
    for j in range(1, n + 1):
        if j == n or var[j] != var[j0]:
            out.append((j0, j - j0, var[j0]))
            j0 = j
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-manifest", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--land-ic", required=True)
    ap.add_argument("--era5-dir", required=True)
    ap.add_argument("--prefix-steps", type=int, required=True)
    ap.add_argument("--horizons", type=int, nargs="+", required=True)
    ap.add_argument("--target-hours", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-amip-extra", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args(argv)
    T = _trainer()
    from legoesm.driver.mpas_diff_step import mpas_step
    from legoesm.training.amip_calib import (
        _dtype_like, _forcing_at, era5_state_loss, load_active_params, state_fields,
        window_forcing)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prod = load_active_params(a.members)
    era5 = Path(a.era5_dir) / a.date
    t0 = dt.datetime.fromisoformat(a.date)
    argv_run = T.launch_argv(a.run_manifest, ic_path=era5 / f"era5_{t0:%Y%m%d%H}.zarr",
                             land_ic=None if a.land_ic == "none" else a.land_ic,
                             start_day=T.start_day_of(a.date),
                             out=out / f"driver_{time.strftime('%Y%m%dT%H%M%S')}",
                             extra=a.run_amip_extra)
    drv, exp = T.capture(argv_run, a.prefix_steps)
    tp = T.trainable(prod, {k: v[0] for k, v in prod.items()})
    te = t0 + dt.timedelta(seconds=exp["step0"] * exp["dt"] + a.target_hours * 3600)
    td = T.target_data(exp, drv, T.mesh_target(era5 / f"era5_{te:%Y%m%d%H}.zarr", drv, era5))
    H = sorted(set(a.horizons))
    n = H[-1]
    static, per = window_forcing(exp, n)
    runs = runs_of(exp, exp["step0"], n)
    print("RUNS " + json.dumps([(o, ln, list(v)) for o, ln, v in runs]), flush=True)
    mesh = exp["model"].mesh
    tm = exp["model"].mass_target(exp["state"])

    def losses(raw):
        fns = T.physics_fns(exp, tp, raw)
        st, ps = exp["state"], exp["phys_state"]
        rec = []

        def step_fn(step_rep):
            def f(c, j):
                s, p = c
                s1, p1, _ = mpas_step(exp, s, p, _forcing_at(static, per, j),
                                      step_rep, tm, fns)
                return (_dtype_like(s1, s), _dtype_like(p1, p)), None
            return jax.checkpoint(f, prevent_cse=False)
        cuts = set(H)
        for o, ln, _v in runs:
            # split the run at the horizons so each recorded state is a carry
            pos = o
            while pos < o + ln:
                nxt = min([h for h in H if h > pos] + [o + ln])
                f = step_fn(exp["step0"] + o)
                (st, ps), _ = jax.lax.scan(f, (st, ps), jnp.arange(pos, nxt))
                pos = nxt
                if pos in cuts:
                    fl = state_fields(st.T.data, st.tracers["q_v"].data, st.u.data, mesh)
                    rec.append(era5_state_loss(fl, td["target"], td["w"], td["var"])[0])
        return jnp.stack(rec)

    raw = dict(tp.raw_values)

    @jax.jit
    def value_and_vjp(r, ct):
        y, f = jax.vjp(losses, r)
        return y, f(ct)[0]
    for i, h in enumerate(H):
        t1 = time.time()
        y, g = value_and_vjp(raw, jnp.zeros((len(H),)).at[i].set(1.0))
        gl = jnp.stack([jnp.abs(v) for v in g.values()])
        top = max(g, key=lambda k: float(jnp.abs(g[k])) if jnp.isfinite(g[k]) else 1e308)
        rec = {"steps": h, "loss": float(y[i]), "grad_max": float(jnp.max(gl)),
               "grad_l2": float(jnp.sqrt(jnp.sum(gl ** 2))), "argmax": top,
               "grad": {k: float(v) for k, v in g.items()}, "wall_s": time.time() - t1}
        with open(out / "step_growth.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"GROWTHSTEP n={h} L={rec['loss']:.6e} max|g|={rec['grad_max']:.4e} "
              f"|g|2={rec['grad_l2']:.4e} argmax={top} wall={rec['wall_s']:.0f}s",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
