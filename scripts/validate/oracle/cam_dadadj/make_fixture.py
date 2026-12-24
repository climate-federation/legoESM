"""Write tests/atmosphere/oracle_fixtures/cam_dadadj.npz: CAM's dry adiabatic
adjustment (dadadj_calc) on 12 hand-built columns, from the JAX translation of
CESM 2.2.2 ``cesm_jax/cam/physics/dadadj.py`` run with THIS model's kappa.

    JAX_ENABLE_X64=1 python make_fixture.py <cesm-jax checkout> <out.npz>

Cases (pair = layers k, k+1, top first; excess = CAM's test, K):
0 stable; 1-3 one pair unstable (pair 0, 1, 2); 4 all three; 5-6 marginal
(+0.03, +0.08, inside the default 0.1 K ramp); 7 just stable (-0.05);
8 pair 3 unstable (below nlvdry: untouched); 9-11 random +-3 K on the top 5.
"""
import sys

import numpy as np

EPS0 = 2.0e-5  # dadadj.F90 zeps [K/Pa]


def columns():
    from legoesm import constants
    from legoesm.grids.vertical import make_cam6_l32_levels
    coord = make_cam6_l32_levels()
    rng = np.random.default_rng(20261205)
    ncol = 12
    p_s = np.linspace(6.0e4, 1.02e5, ncol)
    p_half = np.asarray(coord.pressure_at_half(p_s), np.float64)
    p_full = np.asarray(coord.pressure_at_full(p_s), np.float64)
    T = 215.0 + 60.0 * (p_full / p_s[:, None]) ** 0.6 + 25.0 * np.exp(-p_full / 800.0)
    q = rng.uniform(2.0e-6, 5.0e-6, T.shape) + 1.0e-2 * (p_full / p_s[:, None]) ** 3

    def set_excess(c, k, x):
        c1 = constants.kappa * 0.5 * (p_full[c, k + 1] - p_full[c, k]) / p_half[c, k + 1]
        T[c, k + 1] = (T[c, k] * (1.0 + c1) + EPS0 * (p_full[c, k + 1] - p_full[c, k]) + x) / (1.0 - c1)

    set_excess(1, 0, 10.0)
    set_excess(2, 1, 5.0)
    set_excess(3, 2, 3.0)
    for k, x in ((0, 6.0), (1, 4.0), (2, 2.0)):
        set_excess(4, k, x)
    set_excess(5, 0, 0.03)
    set_excess(6, 1, 0.08)
    set_excess(7, 0, -0.05)
    set_excess(8, 3, 5.0)
    T[9:, :5] += rng.uniform(-3.0, 3.0, (3, 5))
    for c in (9, 10, 11):
        set_excess(c, int(c - 9), float(rng.uniform(0.5, 4.0)))
    return dict(T=T, q_v=q, p_full=p_full, p_half=p_half, kappa=constants.kappa)


if __name__ == "__main__":
    ref, out = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from cesm_jax.cam.physics.dadadj import dadadj_calc  # before any JAX computation (its XLA flags)
    import jax
    import jax.numpy as jnp
    c = columns()
    assert jax.config.jax_enable_x64
    pdel = np.diff(c["p_half"], axis=1)
    t, q, _, err = dadadj_calc(jnp.asarray(c["p_full"]), jnp.asarray(c["p_half"]), jnp.asarray(pdel),
                               jnp.full(c["T"].shape, c["kappa"]), jnp.asarray(c["T"]), jnp.asarray(c["q_v"]), 3, 15)
    assert int(err) == 0, "reference did not converge"
    changed = np.abs(np.asarray(t) - c["T"]).max(1) > 0
    print("columns changed by the reference:", np.flatnonzero(changed))
    assert list(np.flatnonzero(changed)) == [1, 2, 3, 4, 5, 6, 9, 10, 11]
    np.savez(out, T_ref=np.asarray(t), q_ref=np.asarray(q), **c)
