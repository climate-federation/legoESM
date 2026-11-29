"""Gradients through the coupled model: automatic differentiation against centred finite differences.

    python experiments/bgc_marbl/gradcheck_coupled.py                          # small ocean, a minute on a laptop
    python experiments/bgc_marbl/gradcheck_coupled.py --blocks 24 --every 4    # a longer window
    python experiments/bgc_marbl/gradcheck_coupled.py --objectives chl,npp,o2

Differentiates window-mean diagnostics of the coupled run (ocean physics, flux-form advection, implicit
vertical mixing, MARBL sources and sinks; see coupled.py) with respect to the MARBL parameters, in
reverse mode, and compares every component with a centred finite difference of the same function.
Also reports what a gradient costs relative to a forward run, and a forward-mode (JVP) cross-check
where the core allows forward mode.

The default configuration is a wind- and light-forced lat-lon box of the production model class, so
the check runs anywhere.  The production grid enters through ``coupled.Coupled`` in the same way; see
README.md for the Levante job.

Writes <out>.npz and <out>.json (default: gradcheck_coupled in the current directory).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("JAX_ENABLE_X64", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from _checkout import use_this_checkout   # noqa: E402

use_this_checkout(verbose=True)

import jax                      # noqa: E402
import jax.numpy as jnp         # noqa: E402
import numpy as np              # noqa: E402

import coupled as C             # noqa: E402


def timed(f, *a):
    t = time.time()
    out = jax.block_until_ready(f(*a))
    return out, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolution", default="16x32")
    ap.add_argument("--nlev", type=int, default=10)
    ap.add_argument("--H-max", type=float, default=3000.0)
    ap.add_argument("--dt", type=float, default=1800.0, help="physics time step [s]")
    ap.add_argument("--every", type=int, default=2, help="MARBL source/sink every N physics steps")
    ap.add_argument("--blocks", type=int, default=6, help="window length in blocks of --every steps")
    ap.add_argument("--physics", default="minimal", choices=["minimal", "full"])
    ap.add_argument("--objectives", default="chl", help="comma-separated: chl, npp, export, o2, no3")
    ap.add_argument("--params", default="", help="comma-separated subset of the twelve (default: all)")
    ap.add_argument("--fd-step", type=float, default=1.0e-4, help="relative step of the finite difference")
    ap.add_argument("--tol", type=float, default=1.0e-3, help="relative error counted as agreement")
    ap.add_argument("--no-remat", action="store_true")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--out", default="gradcheck_coupled")
    a = ap.parse_args()

    print(f"JAX {jax.__version__} on {jax.devices()[0]}, x64={jax.config.jax_enable_x64}", flush=True)
    model, grid, z, state, sf = C.small_ocean(a.resolution, a.nlev, a.H_max, a.dt, a.physics)
    cp = C.Coupled(model, grid, z, state, dt=a.dt, every=a.every, remat=not a.no_remat, batch_size=a.batch_size)
    par = C.parameter_set([p for p in a.params.split(",") if p] or None)
    c0 = C.stack(C.seed_tracers(state, z))
    n_wet = int(jnp.sum(cp.tr.active_3d))
    hours = a.blocks * a.every * a.dt / 3600.0
    print(f"grid {state.T.data.shape}, {n_wet} wet cells, {state.T.data.dtype}; window {a.blocks} blocks x {a.every} steps "
          f"x {a.dt:.0f} s = {hours:.1f} h; {len(par.names)} parameters; max|u| {float(jnp.max(jnp.abs(state.u.data))):.3f} m/s",
          flush=True)

    results, th0 = {}, par.theta0
    for what in [w for w in a.objectives.split(",") if w]:
        f = jax.jit(lambda th, what=what: cp.objective(par, th, state, c0, sf, a.blocks, what))
        vg = jax.jit(jax.value_and_grad(lambda th, what=what: cp.objective(par, th, state, c0, sf, a.blocks, what)))
        _, t_fc = timed(f, th0)
        v0, t_f = timed(f, th0)
        _, t_gc = timed(vg, th0)
        (v1, g), t_g = timed(vg, th0)
        g = np.asarray(g)
        fd = np.zeros(len(par.names))
        for i in range(len(par.names)):
            h = a.fd_step * max(abs(float(th0[i])), 1e-12)
            e = jnp.zeros(len(par.names)).at[i].set(h)
            fd[i] = (float(f(th0 + e)) - float(f(th0 - e))) / (2.0 * h)
        # forward mode along a random direction, against the reverse-mode gradient
        d = jnp.asarray(np.random.default_rng(0).standard_normal(len(par.names))) * th0
        try:
            jv = float(jax.jit(lambda th: jax.jvp(
                lambda t_: cp.objective(par, t_, state, c0, sf, a.blocks, what), (th,), (d,))[1])(th0))
            fwd = f"{abs(jv - float(g @ np.asarray(d))) / max(abs(jv), 1e-300):.1e}"
        except TypeError as exc:            # the core's implicit vertical solver defines reverse mode only (custom_vjp)
            jv, fwd = float("nan"), f"not available ({str(exc).splitlines()[0][:70]})"
        scale = np.maximum(np.maximum(np.abs(g), np.abs(fd)), 1e-300)
        rel = np.abs(g - fd) / scale
        small = np.maximum(np.abs(g), np.abs(fd)) < 1e-12 * max(abs(float(v0)), 1e-300) / np.maximum(np.abs(np.asarray(th0)), 1e-12)
        ok = (rel <= a.tol) | small
        print(f"\nobjective {what}: value {float(v0):.8g}   forward {t_f:.2f} s, value+gradient {t_g:.2f} s "
              f"(ratio {t_g / max(t_f, 1e-9):.1f}; compile {t_fc:.0f} s and {t_gc:.0f} s)")
        print(f"{'parameter':<20s}{'theta0':>10s}{'AD':>16s}{'finite diff.':>16s}{'rel. error':>12s}")
        for i, n in enumerate(par.names):
            flag = "zero" if small[i] else ("" if ok[i] else "  <-- DISAGREES")
            print(f"{n:<20s}{float(th0[i]):>10.4g}{g[i]:>16.6e}{fd[i]:>16.6e}{rel[i]:>12.1e}  {flag}")
        nz = ~small
        print(f"agreement within {a.tol:g}: {int(ok.sum())} of {len(ok)}"
              + (f"; relative errors {rel[nz].min():.1e} .. {rel[nz].max():.1e}" if nz.any() else "")
              + f"; forward mode vs reverse mode along a random direction: {fwd}")
        results[what] = dict(value=float(v0), ad=g.tolist(), fd=fd.tolist(), rel=rel.tolist(), zero=small.tolist(),
                             agree=int(ok.sum()), n=len(ok), t_forward=t_f, t_grad=t_g, jvp=jv, vjp_dot=float(g @ np.asarray(d)))

    meta = dict(resolution=a.resolution, nlev=a.nlev, dt=a.dt, every=a.every, blocks=a.blocks, hours=hours,
                physics=a.physics, n_wet=n_wet, params=list(par.names), theta0=np.asarray(th0).tolist(),
                fd_step=a.fd_step, tol=a.tol, jax=jax.__version__, device=str(jax.devices()[0]))
    json.dump(dict(meta=meta, results=results), open(a.out + ".json", "w"), indent=1)
    np.savez(a.out + ".npz", params=np.array(par.names), theta0=np.asarray(th0),
             **{f"{w}_{k}": np.asarray(r[k]) for w, r in results.items() for k in ("ad", "fd", "rel")})
    print(f"\nwrote {os.path.abspath(a.out)}.json and .npz")
    bad = sum(r["n"] - r["agree"] for r in results.values())
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
