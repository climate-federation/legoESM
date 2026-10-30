#!/usr/bin/env python
"""Where a physics module's large reverse-mode sensitivities sit (diagnostic).

Builds the production deck at a small mesh through production_ad_map's own
path, records each module's first call (its spies), and for the chosen
modules differentiates EACH output leaf separately (random-normal projection,
seed fixed) w.r.t. the input T and q_v: prints per output leaf
max|dL/dT|, max|dL/dq_v| with the (column, level) of the maximum, and for the
module's overall maximum the column's input state (T, p, q_v and every
hydrometeor / number tracer) at and around that level.  Not a test.

Usage: calib_jacobian_hotspots.py --modules microphysics convection
       --resolution 3 -- <run_amip path flags>
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[3]


def _pam():
    spec = importlib.util.spec_from_file_location(
        "production_ad_map", REPO / "scripts/validate/production_ad_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modules", nargs="+", required=True)
    ap.add_argument("--resolution", type=int, default=3)
    ap.add_argument("--n-steps", type=int, default=32)
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    rest = [x for x in a.rest if x != "--"]
    P = _pam()
    rec = {}
    P.install_spies(rec)
    drv = P.build_driver(rest, a.resolution, a.n_steps)
    exp = drv.export_mpas_step()
    f0 = dict(exp["forcing"])
    d, s = exp["calendar"](0)
    f0.update(day_of_year=jnp.asarray(d), seconds_of_day=jnp.asarray(s))
    exp["physics_fn"](exp["state"], exp["model"].mesh, exp["model"].sigma_coord,
                      phys_state=exp["phys_state"], forcing=f0)
    for short in a.modules:
        fn, fa, fk = rec[f"make_{short}_physics"]
        st = fa[0]
        x0 = P._state_x(st)
        out0 = fn(*fa, **fk)
        flat, tdef = jax.tree_util.tree_flatten_with_path(out0)
        idx = [i for i, (_, v) in enumerate(flat)
               if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jnp.inexact)]

        def f(x):
            return jax.tree_util.tree_leaves(fn(P._with_x(st, x), *fa[1:], **fk))
        _, vjp = jax.vjp(f, x0)
        vjp = jax.jit(vjp)
        leaves = jax.tree_util.tree_leaves(out0)
        key = jax.random.PRNGKey(0)
        best = None
        print(f"== {short}: {len(idx)} inexact output leaves", flush=True)
        for i in idx:
            ct = [jnp.zeros_like(jnp.asarray(v))
                  if jnp.issubdtype(jnp.asarray(v).dtype, jnp.inexact)
                  else np.zeros(np.shape(v), jax.dtypes.float0) for v in leaves]
            ct[i] = jax.random.normal(jax.random.fold_in(key, i), leaves[i].shape,
                                      leaves[i].dtype)
            g = vjp(ct)[0]
            name = jax.tree_util.keystr(flat[i][0])
            row = []
            for k in ("T", "q_v"):
                gk = np.asarray(g[k])
                if not gk.size:
                    continue
                j = np.unravel_index(np.nanargmax(np.abs(gk)), gk.shape)
                m = float(np.abs(gk[j]))
                row.append(f"max|dL/d{k}|={m:.3e} at col,lev={tuple(int(q) for q in j)}")
                if np.isfinite(m) and (best is None or m > best[0]):
                    best = (m, name, k, j)
            print(f"  {name:45s} " + "  ".join(row), flush=True)
        m, name, k, j = best
        c = int(j[0])
        lev = int(j[1]) if len(j) > 1 else -1
        print(f"HOTSPOT {short}: {m:.3e} output {name} input {k} col {c} lev {lev}",
              flush=True)
        p_full = exp["model"].sigma_coord.pressure_at_full(st.p_s.data[c])
        lo, hi = max(lev - 2, 0), min(lev + 3, st.T.data.shape[1])
        print(f"  p[hPa]={np.round(np.asarray(p_full[lo:hi]) / 100, 1)}", flush=True)
        print(f"  T={np.round(np.asarray(st.T.data[c, lo:hi]), 3)}", flush=True)
        for tn, tf in sorted(st.tracers.items()):
            print(f"  {tn}={np.asarray(tf.data[c, lo:hi])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
