"""Offline replay of one dumped Morrison call (probe_wb_jvp_module_taps DUMP_*).

Picks the column with the largest output tangent, checks the replayed primal
and tangent against the dump, then prints the column Jacobian as a table of
dimensionless gains d(dt*tendency_j)/d(input_i) * scale_i / scale_j, where a
scale is the column maximum of the matching state field.

Usage: replay_morrison_dump.py DUMP_DIR SITE SEQ [COLUMN]
"""
import json
import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics


def load(d, kind, site, seq):
    z = np.load(f"{d}/{kind}_{site:03d}_{seq:02d}.npz")
    names = [str(n) for n in z["names"]]
    return names, [z[f"x{j}"] for j in range(len(names))], [z[f"t{j}"] for j in range(len(names))]


def main():
    d, site, seq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    names, xs, ts = load(d, "in", site, seq)
    onames, oxs, ots = load(d, "out", site, seq)
    ncol = xs[0].shape[0]
    colwise = [x.ndim >= 1 and x.shape[0] == ncol for x in xs]
    ocol = [x.ndim >= 1 and x.shape[0] == ncol for x in oxs]
    tmax = np.max(np.stack([np.abs(t).reshape(ncol, -1).max(1)
                            for t, c in zip(ots, ocol) if c]), 0)
    c = int(sys.argv[4]) if len(sys.argv) > 4 else int(np.argmax(tmax))
    print(f"site {site} seq {seq}: ncol {ncol}, column {c}, max out tangent there {tmax[c]:.3e} "
          f"(global max {tmax.max():.3e})")
    sl = lambda a, cw: jnp.asarray(a[c:c + 1] if cw else a)  # noqa: E731
    x1 = [sl(x, cw) for x, cw in zip(xs, colwise)]
    t1 = [sl(t, cw) for t, cw in zip(ts, colwise)]
    skel = pickle.load(open(f"{d}/in_{site:03d}_skel.pkl", "rb"))

    def call(arrs):
        a, kw = jax.tree.map(
            lambda s: arrs[int(s[7:])] if isinstance(s, str) and s.startswith("__ARR__") else s,
            skel)
        out = morrison_microphysics(*a, **kw)
        pl, _ = jax.tree_util.tree_flatten_with_path(out)
        return {jax.tree_util.keystr(p): v for p, v in pl
                if jnp.issubdtype(v.dtype, jnp.inexact)}

    out, tout = jax.jvp(call, (x1,), (t1,))
    # instrument check: the replay reproduces the dumped primal and tangent
    for n, ox, ot, cw in zip(onames, oxs, ots, ocol):
        if not cw:
            continue
        ep = float(np.max(np.abs(np.asarray(out[n])[0] - ox[c])) / (np.max(np.abs(ox[c])) + 1e-300))
        et = float(np.max(np.abs(np.asarray(tout[n])[0] - ot[c])) / (np.max(np.abs(ot[c])) + 1e-300))
        print(f"REPLAY {n:22s} primal rel err {ep:.1e}  tangent rel err {et:.1e}  "
              f"max|tan| {np.max(np.abs(ot[c])):.3e}  max|primal| {np.max(np.abs(ox[c])):.3e}")

    dt = [float(json.load(open(f"{d}/in_{site:03d}_static.json"))["static"].get(k, "nan"))
          for k in ("[0][7]",)][0]
    print("dt", dt)
    jac = jax.jacfwd(call)(x1)   # {out: [d out / d in_i]}
    # which input tangent makes the largest output tangent: terms J*t, ranked
    on, ko = max(((n, int(np.argmax(np.abs(np.asarray(tout[n])[0])))) for n in tout
                  if n.startswith(".d") and np.asarray(tout[n]).ndim == 2),
                 key=lambda r: abs(float(np.asarray(tout[r[0]])[0, r[1]])))
    print(f"CONTRIB to {on} level {ko}: tangent {float(np.asarray(tout[on])[0, ko]):.3e} "
          f"primal {float(np.asarray(out[on])[0, ko]):.3e}")
    terms = []
    for n, j, x, t in zip(names, jac[on], x1, t1):
        j = np.asarray(j)[0, ko].reshape(-1)
        xv, tv = np.asarray(x).reshape(-1), np.asarray(t).reshape(-1)
        for k in range(j.size):
            terms.append((abs(j[k] * tv[k]), j[k] * tv[k], n, k, j[k], xv[k], tv[k]))
    terms.sort(key=lambda r: -r[0])
    for _, jt, n, k, j, xv, tv in terms[:14]:
        print(f"  J*t {jt:11.3e}  <- {n:22s} level {k:2d}  J {j:11.3e}  x {xv:11.3e}  t {tv:11.3e}")
    scale = {n: float(np.max(np.abs(x))) for n, x, cw in zip(names, x1, colwise) if cw}
    rows = []
    for on, js in jac.items():
        if not on.startswith(".d") or not on.endswith("_dt"):
            continue
        tgt = on[2:-3]                       # dq_c_dt -> q_c ; dT_dt -> T
        tscale = [v for k, v in scale.items() if k.endswith("." + tgt)] or \
                 [scale.get("[0][0]" if tgt == "T" else "[0][1]")]
        for i, (n, j, cw) in enumerate(zip(names, js, colwise)):
            if not cw or scale[n] == 0 or not tscale[0]:
                continue
            g = np.abs(np.asarray(j)).reshape(j.shape[1], -1) * dt * scale[n] / tscale[0]
            ko, ki = np.unravel_index(int(np.argmax(g)), g.shape)
            rows.append((float(g.max()), on, n, int(ko), int(ki % x1[i].shape[1]) if x1[i].ndim > 1 else 0))
    rows.sort(reverse=True)
    for g, on, n, ko, ki in rows[:12]:
        print(f"GAIN {g:10.3e}  {on:14s} level {ko:2d}  <- {n:18s} level {ki:2d}")
    np.savez(f"{d}/replay_{site:03d}_{seq:02d}_col{c}.npz", names=np.array(names),
             **{f"x{j}": np.asarray(x) for j, x in enumerate(x1)},
             **{f"t{j}": np.asarray(t) for j, t in enumerate(t1)})


if __name__ == "__main__":
    main()
