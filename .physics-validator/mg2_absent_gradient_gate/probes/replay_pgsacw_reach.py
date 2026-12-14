"""Would a SMOOTHED Rutledge-Hobbs threshold admit cells where snow_collect_eff
matters?  Forward replay of dumped Morrison calls; for every cell with riming
> 0 record the UNGATED efficiency-dependent rate (formula of
snow_to_graupel_pgsacw copied here and checked against the real function in the
gate-open cells, rtol 1e-12) and the shortfall from the threshold.

Usage: replay_pgsacw_reach.py DUMP_DIR SITE OUT.npy SEQ [SEQ ...]
(OUT.npy rows: seq, q_c, q_s, riming, ungated rate)
"""
import math
import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics import _warm_rain as W
from legoesm.atmosphere.physics.microphysics import morrison as M
from replay_morrison_dump import load

CHUNK = 3072
real = M.snow_to_graupel_pgsacw
rows = []
checked = [0]


def ungated_rate(q_c, q_s, N_s, rho, config, dt):
    qc, qs, ns = jnp.clip(q_c, 0.0), jnp.clip(q_s, 0.0), jnp.clip(N_s, 0.0)
    lams = W.safe_pow(config.rho_snow * jnp.pi * ns / jnp.maximum(qs, 1.0e-20), 1.0 / 3.0)
    lams = jnp.clip(lams, config.lams_min, config.lams_max)
    asn = config.fall_a_s * W.safe_pow(config.rho_su / jnp.clip(rho, W._RHO_FLOOR), W._FALL_RHO_EXPONENT)
    bs = config.fall_b_s
    cons17 = (3.0 * config.rho_su * jnp.pi * config.snow_collect_eff ** 2 * math.gamma(2.0 * bs + 2.0)
              / (config.rho_graupel - config.rho_snow))
    return (cons17 * dt * ns * lams * qc * qc * asn * asn
            / (jnp.clip(rho, W._RHO_FLOOR) * W.safe_pow(lams, 2.0 * bs + 2.0)))


def spy(q_c, q_s, N_s, psacws, rho, config, dt):
    out = real(q_c, q_s, N_s, psacws, rho, config, dt)
    ref = np.asarray(real(q_c, q_s, N_s, jnp.full_like(q_c, jnp.inf), rho, config, dt))
    rate = np.asarray(ungated_rate(q_c, q_s, N_s, rho, config, dt))
    qc, qs, ps = (np.asarray(a) for a in (q_c, q_s, psacws))
    gate = (qs >= 1.0e-4) & (qc >= 5.0e-4)
    np.testing.assert_allclose(rate[gate], ref[gate], rtol=1e-12)   # the copy IS the real rate where the gate is open
    assert np.isfinite(rate).all() and np.isfinite(ps).all()
    checked[0] += int(gate.sum())
    for i in zip(*np.nonzero(ps > 0)):
        rows.append((qc[i], qs[i], ps[i], rate[i]))
    return out


def main():
    d, site = sys.argv[1], int(sys.argv[2])
    M.snow_to_graupel_pgsacw = spy
    skel = pickle.load(open(f"{d}/in_{site:03d}_skel.pkl", "rb"))
    keep = []
    for seq in map(int, sys.argv[4:]):
        rows.clear(); checked[0] = 0
        names, xs, _ = load(d, "in", site, seq)
        ncol = xs[0].shape[0]
        cw = [x.ndim >= 1 and x.shape[0] == ncol for x in xs]
        ncell = 0
        for c0 in range(0, ncol, CHUNK):
            arrs = [jnp.asarray(x[c0:c0 + CHUNK] if w else x) for x, w in zip(xs, cw)]
            a, kw = jax.tree.map(
                lambda s: arrs[int(s[7:])] if isinstance(s, str) and s.startswith("__ARR__") else s, skel)
            M.morrison_microphysics(*a, **kw)
            ncell += arrs[0].size
        r = np.array(rows).reshape(-1, 4)
        qc, qs, ps, rate = r.T
        short = np.maximum(np.maximum(np.log10(1e-4 / np.maximum(qs, 1e-300)), np.log10(5e-4 / np.maximum(qc, 1e-300))), 0.0)
        eff = rate < ps
        print(f"REACH seq {seq:2d} cells {ncell} (copy checked on {checked[0]} gate-open cells) riming>0 {len(r)} "
              f"efficiency would matter (rate<riming) {int(eff.sum())}, ties {int((rate == ps).sum())}; of those within "
              f"0.1/0.3/1/2 decades of the threshold: "
              + "/".join(str(int((eff & (short < s)).sum())) for s in (0.1, 0.3, 1.0, 2.0))
              + (f"; closest such cell is {short[eff].min():.2f} decades below" if eff.any() else ""), flush=True)
        keep.append(np.column_stack([np.full(len(r), seq), r]))
    np.save(sys.argv[3], np.concatenate(keep))


if __name__ == "__main__":
    main()
