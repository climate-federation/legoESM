"""Census of the gated-tangent limiter sites on dumped Morrison calls (whole
field, forward only, eager): cells where the gradient gate is CLOSED while the
limiter ACTS (ratio x/y < RMAX with a sink y > 1e-30), i.e. where a gated
factor drops its half of the sink x (stock/sink) cancellation.

Usage: replay_gate_census.py DUMP_DIR SITE SEQ [SEQ ...]
"""
import collections
import pickle
import sys
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics import _warm_rain as W
from legoesm.atmosphere.physics.microphysics import morrison as M
from replay_morrison_dump import load

RMAX = 1.2
CHUNK = 3072
real = W.div_gated_tangent
stats = collections.defaultdict(lambda: np.zeros(4))   # cells, gate closed, closed & acting, closed & acting & x > 0
worst = {}


def spy(x, y, live):
    fr = [f for f in traceback.extract_stack()[:-1] if "microphysics" in f.filename][-2:]
    site = " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(fr))
    xn, yn, ln = (np.broadcast_to(np.asarray(a), np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(live)))
                  for a in (x, y, live))
    with np.errstate(all="ignore"):
        r = xn / yn
    # y == 1.0 exactly is the callers' placeholder denominator where there is no sink
    act = (~ln) & (yn > 1.0e-30) & (yn != 1.0) & (r < RMAX)
    stats[site] += [ln.size, int((~ln).sum()), int(act.sum()), int((act & (xn > 0)).sum())]
    if act.any():
        k = np.argmax(np.where(act, yn, -1.0))
        if yn.flat[k] > worst.get(site, (0.0,))[0]:
            worst[site] = (float(yn.flat[k]), float(xn.flat[k]), float(r.flat[k]))
    return real(x, y, live)


def main():
    d, site = sys.argv[1], int(sys.argv[2])
    W.div_gated_tangent = spy
    M.div_gated_tangent = spy
    skel = pickle.load(open(f"{d}/in_{site:03d}_skel.pkl", "rb"))
    for seq in map(int, sys.argv[3:]):
        stats.clear(); worst.clear()
        names, xs, _ = load(d, "in", site, seq)
        ncol = xs[0].shape[0]
        cw = [x.ndim >= 1 and x.shape[0] == ncol for x in xs]
        for c0 in range(0, ncol, CHUNK):
            arrs = [jnp.asarray(x[c0:c0 + CHUNK] if w else x) for x, w in zip(xs, cw)]
            a, kw = jax.tree.map(
                lambda s: arrs[int(s[7:])] if isinstance(s, str) and s.startswith("__ARR__") else s, skel)
            M.morrison_microphysics(*a, **kw)
        for s, v in sorted(stats.items()):
            w = worst.get(s)
            print(f"CENSUS seq {seq:2d} {s:70s} cells {int(v[0]):8d} gate closed {int(v[1]):8d} "
                  f"closed+acting {int(v[2]):6d} (x>0: {int(v[3]):6d})"
                  + (f"  largest sink there {w[0]:.3e} x {w[1]:.3e} ratio {w[2]:.3e}" if w else ""), flush=True)


if __name__ == "__main__":
    main()
