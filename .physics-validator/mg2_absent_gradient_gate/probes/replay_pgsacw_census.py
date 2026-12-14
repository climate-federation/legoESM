"""Why does snow_collect_eff carry no gradient?  Forward replay of dumped
Morrison calls with a spy on snow_to_graupel_pgsacw: in the cells where the
Rutledge-Hobbs gate (q_s >= 1e-4 & q_c >= 5e-4) is open, which branch of
min(psacws, rate) is taken (only `rate` depends on snow_collect_eff)?

Usage: replay_pgsacw_census.py DUMP_DIR SITE OUT.npy SEQ [SEQ ...]
(OUT.npy: one row per gate-open cell: seq, q_c, q_s, riming, rate, converted)
"""
import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics import morrison as M
from replay_morrison_dump import load

CHUNK = 3072
real = M.snow_to_graupel_pgsacw
rows = []


def spy(q_c, q_s, N_s, psacws, rho, config, dt):
    out = real(q_c, q_s, N_s, psacws, rho, config, dt)
    rate = np.asarray(real(q_c, q_s, N_s, jnp.full_like(q_c, jnp.inf), rho, config, dt))
    qc, qs, ps, o = (np.asarray(a) for a in (q_c, q_s, psacws, out))
    gate = (qs >= 1.0e-4) & (qc >= 5.0e-4)
    for i in zip(*np.nonzero(gate)):
        rows.append((qc[i], qs[i], ps[i], rate[i], o[i]))
    return out


def main():
    d, site = sys.argv[1], int(sys.argv[2])
    M.snow_to_graupel_pgsacw = spy
    skel = pickle.load(open(f"{d}/in_{site:03d}_skel.pkl", "rb"))
    keep = []
    for seq in map(int, sys.argv[4:]):
        rows.clear()
        names, xs, _ = load(d, "in", site, seq)
        ncol = xs[0].shape[0]
        cw = [x.ndim >= 1 and x.shape[0] == ncol for x in xs]
        for c0 in range(0, ncol, CHUNK):
            arrs = [jnp.asarray(x[c0:c0 + CHUNK] if w else x) for x, w in zip(xs, cw)]
            a, kw = jax.tree.map(
                lambda s: arrs[int(s[7:])] if isinstance(s, str) and s.startswith("__ARR__") else s, skel)
            M.morrison_microphysics(*a, **kw)
        r = np.array(rows).reshape(-1, 5)
        ps, rate, o = r[:, 2], r[:, 3], r[:, 4]
        keep.append(np.column_stack([np.full(len(r), seq), r]))
        print(f"PGSACW seq {seq:2d} gate-open cells {len(r)}: riming>0 {int((ps > 0).sum())}, "
              f"rate<riming (efficiency branch) {int(((rate < ps) & (ps > 0)).sum())}, converted>0 {int((o > 0).sum())}",
              flush=True)
        for row in r[np.argsort(-r[:, 2])][:3]:
            print("   q_c %.3e q_s %.3e riming %.3e rate %.3e converted %.3e rate/riming %.3e"
                  % (*row, row[3] / row[2] if row[2] > 0 else np.inf), flush=True)

    np.save(sys.argv[3], np.concatenate(keep))


if __name__ == "__main__":
    main()
