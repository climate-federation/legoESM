"""Whole-field offline replay of dumped Morrison calls (probe_wb_jvp_module_taps
DUMP_*, DUMP_NLON=0) with the CURRENT code: forward-mode tangent of every
output against the dumped one, all columns.

Usage: replay_morrison_field.py DUMP_DIR SITE OUT.npz SEQ [SEQ ...]
"""
import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics
from replay_morrison_dump import load

CHUNK = 1536


def main():
    d, site, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    skel = pickle.load(open(f"{d}/in_{site:03d}_skel.pkl", "rb"))
    save = {}

    def call(arrs):
        a, kw = jax.tree.map(
            lambda s: arrs[int(s[7:])] if isinstance(s, str) and s.startswith("__ARR__") else s, skel)
        pl, _ = jax.tree_util.tree_flatten_with_path(morrison_microphysics(*a, **kw))
        return {jax.tree_util.keystr(p): v for p, v in pl if jnp.issubdtype(v.dtype, jnp.inexact)}

    fwd = jax.jit(lambda x, t: jax.jvp(call, (x,), (t,)))
    for seq in map(int, sys.argv[4:]):
        names, xs, ts = load(d, "in", site, seq)
        onames, oxs, ots = load(d, "out", site, seq)
        ncol = xs[0].shape[0]
        cw = [x.ndim >= 1 and x.shape[0] == ncol for x in xs]
        new_p, new_t = {}, {}
        for c0 in range(0, ncol, CHUNK):
            sl = lambda a, w: jnp.asarray(a[c0:c0 + CHUNK] if w else a)  # noqa: E731
            o, to = fwd([sl(x, w) for x, w in zip(xs, cw)], [sl(t, w) for t, w in zip(ts, cw)])
            for n in o:
                new_p.setdefault(n, []).append(np.asarray(o[n]))
                new_t.setdefault(n, []).append(np.asarray(to[n]))
        for n, ox, ot in zip(onames, oxs, ots):
            if not (ox.ndim >= 1 and ox.shape[0] == ncol) or n not in new_p:
                continue
            p, t = np.concatenate(new_p[n]), np.concatenate(new_t[n])
            if not (np.all(np.isfinite(t)) and np.all(np.isfinite(p))):
                raise SystemExit(f"NON-FINITE replay output {n} seq {seq}")
            ep = float(np.max(np.abs(p - ox)) / (np.max(np.abs(ox)) + 1e-300))
            a_old = np.abs(ot).reshape(ncol, -1).max(1)
            a_new = np.abs(t).reshape(ncol, -1).max(1)
            changed = int(np.sum(np.abs(t - ot).reshape(ncol, -1).max(1) > 1e-6 * (a_old + 1e-300)))
            print(f"FIELD seq {seq:2d} {n:16s} primal rel err {ep:.1e}  max|tangent| old {a_old.max():.3e} "
                  f"(col {int(a_old.argmax())})  new {a_new.max():.3e} (col {int(a_new.argmax())})  "
                  f"columns changed {changed}/{ncol}", flush=True)
            save[f"old_{seq}_{n}"] = a_old
            save[f"new_{seq}_{n}"] = a_new
            save[f"pscale_{seq}_{n}"] = np.abs(ox).reshape(ncol, -1).max(1)
    np.savez(outp, **save)


if __name__ == "__main__":
    main()
