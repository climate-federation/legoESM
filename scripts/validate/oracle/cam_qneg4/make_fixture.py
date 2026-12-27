"""Write tests/atmosphere/oracle_fixtures/cam_qneg4.npz: CAM's dew limiter
(qneg4) on 10 hand-built surface columns, from the JAX translation of CESM 2.2.2
``cesm_jax/cam/physics/qneg_module.py``, with THIS model's g and latent heat.

    JAX_ENABLE_X64=1 python make_fixture.py <cesm-jax checkout> <out.npz>

Cases (r = qflx / limit, limit < 0 unless noted):
0 evaporation; 1 dew, r 0.1; 2 r 2; 3 r 10; 4 q_bot = qmin, qflx 0 (limit 0);
5 q_bot < qmin, qflx 0 (limit > 0: CAM fills); 6 r 0.995 (inside the default
1 % band, above the limit); 7 r 1.003 (just past the limit); 8 r 0.98 (just
outside the band); 9 r 3 with a thin layer.
"""
import sys

import numpy as np

DT = 1800.0
QMIN = 1.0e-12


def columns():
    from legoesm import constants
    q_bot = np.array([8e-3, 5e-3, 1e-4, 2e-5, QMIN, 0.5 * QMIN, 3e-3, 3e-3, 3e-3, 1e-5])
    dp = np.array([2000.0, 2500.0, 1500.0, 1800.0, 2000.0, 2000.0, 2200.0, 2200.0, 2200.0, 300.0])
    limit = (QMIN - q_bot) * dp / (constants.g * DT)
    r = np.array([np.nan, 0.1, 2.0, 10.0, 0.0, 0.0, 0.995, 1.003, 0.98, 3.0])
    qflx = np.where(np.isnan(r), 4e-5, r * limit)
    qflx[[4, 5]] = 0.0
    lhflx = qflx * constants.L_v  # latent-ok: CAM6 qneg4 oracle constant
    shflx = np.linspace(-20.0, 60.0, q_bot.size)
    return dict(q_bot=q_bot, dp_bot=dp, qflx=qflx, lhflx=lhflx, shflx=shflx,
                dt=DT, qmin=QMIN, g=constants.g, L_v=constants.L_v)  # latent-ok: CAM6 qneg4 oracle constant


if __name__ == "__main__":
    ref, out = sys.argv[1], sys.argv[2]
    sys.path.insert(0, ref)
    from cesm_jax.cam.physics.qneg_module import qneg4
    from cesm_jax.shr_const import SHR_CONST_G, SHR_CONST_LATVAP
    import jax
    import jax.numpy as jnp
    assert jax.config.jax_enable_x64
    c = columns()
    assert (SHR_CONST_G, SHR_CONST_LATVAP) == (c["g"], c["L_v"]), "oracle constants differ"
    sh, lh, qf = qneg4(c["dt"], jnp.asarray(c["q_bot"])[:, None], 1.0 / jnp.asarray(c["dp_bot"]),
                       jnp.asarray(c["shflx"]), jnp.asarray(c["lhflx"]),
                       jnp.asarray(c["qflx"])[:, None], qmin=jnp.asarray([c["qmin"]]))
    qf = np.asarray(qf)[:, 0]
    changed = np.flatnonzero(qf != c["qflx"])
    print("columns limited by the reference:", changed)
    assert list(changed) == [2, 3, 5, 7, 9]
    np.savez(out, qflx_ref=qf, lhflx_ref=np.asarray(lh), shflx_ref=np.asarray(sh), **c)
