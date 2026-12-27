"""Water created in a fully dry column by the two ICON graupel options at their
defaults (repo saturation adjustment -> graupel -> repo adjustment), x64.
Measures and prints; asserts nothing.

Column: 20 levels, T 220-300 K, p 2e4-1e5 Pa (hydrostatic-ish rho = p/(R_d T)),
dz 500 m, every water species 0; repeated 60 s calls on the evolving state.
Also one dry cell (280 K, 1000 hPa) through the adjustment alone.

water created per column [kg/m^2] = sum_k rho dz (q_tot_out - q_tot_in) + precip dt.

    python dry_column_probe.py [N_CALLS]
"""
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
DT = 60.0
NLEV = 20
T0 = jnp.linspace(220.0, 300.0, NLEV)[None, :]
P = jnp.linspace(2.0e4, 1.0e5, NLEV)[None, :]
RHO = P / (constants.R_d * T0)
DZ = jnp.full_like(T0, 500.0)
Z = jnp.zeros_like(T0)

cfg = ig.IconGraupelConfig()
print("adjustment alone, dry cell 280 K 1000 hPa (default widths):",
      [float(x[0]) - b for x, b in zip(saturation_adjustment_gsam(
          jnp.array([280.0]), jnp.array([0.0]), jnp.array([0.0]), jnp.array([1.0e5]),
          excess_sharpness=cfg.gsam_satadj_excess_sharpness,
          qc_floor_sharpness=cfg.gsam_satadj_qc_floor_sharpness,
          p_min_width_pa=cfg.gsam_satadj_p_min_width_pa), (280.0, 0.0, 0.0))],
      "(dT, dq_v, dq_c)")


def run(name, fn, conf):
    @jax.jit
    def step(state):
        T, qv, h = state
        out = fn(T, qv, h, P, None, RHO, DZ, DT, conf)
        T1 = T + DT * out.dT_dt
        qv1 = qv + DT * out.dq_v_dt
        h1 = h._replace(q_c=h.q_c + DT * out.dq_c_dt, q_r=h.q_r + DT * out.dq_r_dt,
                        q_i=h.q_i + DT * out.dq_i_dt, q_s=h.q_s + DT * out.dq_s_dt,
                        q_g=h.q_g + DT * out.dq_g_dt)
        tot = lambda qv_, h_: jnp.sum(RHO * DZ * (qv_ + h_.q_c + h_.q_r + h_.q_i + h_.q_s + h_.q_g))
        created = tot(qv1, h1) - tot(qv, h) + DT * jnp.sum(out.precipitation)
        return (T1, qv1, h1), created, jnp.sum(out.precipitation), jnp.min(qv1)

    h = HydrometeorState(q_c=Z, q_r=Z, q_i=Z, q_s=Z, q_g=Z, N_c=Z, N_r=Z, N_i=Z)
    state, total, prec, qvmin = (T0, Z, h), 0.0, 0.0, 0.0
    for i in range(N):
        state, c, p, m = step(state)
        total += float(c)
        prec += float(p) * DT
        qvmin = min(qvmin, float(m))
        if i in (0, 9, N - 1):
            print(f"{name}: call {i + 1}: water created {total:.4e} kg/m^2, "
                  f"precip {prec:.3e}, min q_v {qvmin:.3e}, "
                  f"max|dT| {float(jnp.max(jnp.abs(state[0] - T0))):.3e} K")


run("icon_graupel", ig.icon_graupel_microphysics, ig.IconGraupelConfig())
run("icon_aes_graupel", ag.icon_aes_graupel_microphysics, ag.IconAesGraupelConfig())
