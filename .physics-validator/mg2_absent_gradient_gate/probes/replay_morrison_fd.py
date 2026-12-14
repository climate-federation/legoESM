"""Finite-difference check of one dumped Morrison call at one column:
d(dN_i_dt[k0], dN_i_dt[k0+1]) / d(input[k0]) by central differences vs jvp.

Usage: replay_morrison_fd.py DUMP_DIR SITE SEQ COLUMN LEVEL
"""
import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics
from replay_morrison_dump import load

d, site, seq, c, k0 = sys.argv[1], *map(int, sys.argv[2:6])
names, xs, ts = load(d, "in", site, seq)
ncol = xs[0].shape[0]
cw = [x.ndim >= 1 and x.shape[0] == ncol for x in xs]
x1 = [jnp.asarray(x[c:c + 1] if w else x) for x, w in zip(xs, cw)]
skel = pickle.load(open(f"{d}/in_{site:03d}_skel.pkl", "rb"))


@jax.jit
def call(arrs):
    a, kw = jax.tree.map(
        lambda s: arrs[int(s[7:])] if isinstance(s, str) and s.startswith("__ARR__") else s, skel)
    o = morrison_microphysics(*a, **kw)
    return jnp.stack([o.dN_i_dt[0, k0], o.dN_i_dt[0, k0 + 1], o.dq_i_dt[0, k0], o.dq_s_dt[0, k0]])


base = np.asarray(call(x1))
print("base dN_i_dt[k0], dN_i_dt[k0+1], dq_i_dt[k0], dq_s_dt[k0]:", base)
for nm in ("[0][2].q_i", "[1]['cloud_fraction']", "[0][2].q_c", "[0][0]", "[0][2].N_i"):
    j = names.index(nm)
    e = jnp.zeros_like(x1[j]).at[0, k0].set(1.0)
    _, jv = jax.jvp(call, (x1,), ([e if i == j else jnp.zeros_like(x) for i, x in enumerate(x1)],))
    x0 = float(x1[j][0, k0])
    print(f"{nm:24s} x {x0:.4e}   AD {np.asarray(jv)[:2]}")
    for rel in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        h = rel * abs(x0) if x0 != 0 else rel
        xp = [x + h * e if i == j else x for i, x in enumerate(x1)]
        if x0 != 0:
            xm = [x - h * e if i == j else x for i, x in enumerate(x1)]
            fd = (np.asarray(call(xp)) - np.asarray(call(xm))) / (2 * h)
        else:
            fd = (np.asarray(call(xp)) - base) / h
        print(f"    h {h:9.2e}  FD {fd[:2]}")
