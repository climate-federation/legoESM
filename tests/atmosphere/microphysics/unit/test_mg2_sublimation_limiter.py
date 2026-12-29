"""MG2's limit on rain evaporation + snow and ice sublimation
(micro_mg2_0.F90:1805-1850) may only reduce those sinks: it runs after the
donor caps, so a larger sink would take more ice than the cell holds."""
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mg2_warm_rain_oracle import _production_morrison  # noqa: E402

from legoesm import constants as C  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import (  # noqa: E402
    mg2_precip_sublimation_limiter, saturation_specific_humidity_goff_gratch,
    saturation_specific_humidity_ice_goff_gratch)
from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402
from legoesm.thermo import CAM_QSAT_CAP_SHARPNESS as SMOOTH  # noqa: E402

DT, P = 300.0, 9.5e4


def _limit(T, rh, pre, prds, ice, cap=math.inf):
    q_v = rh * saturation_specific_humidity_goff_gratch(T, P, cap_sharpness=cap)
    z = jnp.zeros_like(T)
    return mg2_precip_sublimation_limiter(q_v, T, P, pre, prds, ice, z, z, DT,
                                          cap_sharpness=cap)


def _mg2(T, rh, pre, prds, ice):
    """MG2's own replacement (micro_mg2_0.F90:1805-1850) with its hard caps,
    no deposition or nucleation; ``on`` = where MG2 applies it."""
    qvl = saturation_specific_humidity_goff_gratch
    tot, q_v = pre + prds + ice, rh * qvl(T, P, cap_sharpness=math.inf)
    t_end = T + (pre * C.L_v + (prds + ice) * C.L_s) * DT / C.c_pd  # latent-ok: MG2 constants
    on = q_v - tot * DT > qvl(t_end, P, cap_sharpness=math.inf)
    def adjust(qs, L):
        return jnp.minimum((q_v - qs) / (1 + L**2 * qs / (C.c_pd * C.R_v * T**2)), 0.0) / DT
    liq = adjust(qvl(T, P, cap_sharpness=math.inf), C.L_v)  # latent-ok: MG2 constants
    frz = adjust(saturation_specific_humidity_ice_goff_gratch(T, P, cap_sharpness=math.inf), C.L_s)  # latent-ok: MG2 constants
    return on, (liq * pre / tot, frz * prds / tot, frz * ice / tot)


def _sweep():
    T, rh, f = jnp.meshgrid(C.T_freeze + jnp.linspace(-40.0, 25.0, 27),
                            jnp.linspace(0.8, 1.05, 26),
                            jnp.logspace(-14, -3, 12), indexing="ij")
    return T, rh, (-0.5 * f / DT, -0.3 * f / DT, -0.2 * f / DT)


@pytest.mark.parametrize("cap", [math.inf, SMOOTH])
def test_limit_never_enlarges_a_sink(cap):
    T, rh, old = _sweep()
    new = _limit(T, rh, *old, cap=cap)
    for o, n in zip(old, new, strict=True):
        assert bool(jnp.all((n >= o) & (n <= 0.0)))
    # the limit is live: it reduces sinks somewhere on both sides of freezing
    cut = np.asarray(new[2] > 0.9 * old[2])
    assert cut[np.asarray(T) < C.T_freeze].any() and cut[np.asarray(T) > C.T_freeze].any()


def test_hard_limit_is_mg2_wherever_mg2_reduces_the_sink():
    T, rh, old = _sweep()
    on, mg2 = _mg2(T, rh, *old)
    for o, n, m in zip(old, _limit(T, rh, *old), mg2, strict=True):
        want = jnp.where(on, jnp.maximum(m, o), o)
        np.testing.assert_allclose(np.asarray(n), np.asarray(want), rtol=1e-9, atol=1e-24)
    assert bool(jnp.any(on & (mg2[2] < old[2]))) and bool(jnp.any(on & (mg2[2] > old[2])))


# (T - T_freeze [K], RH, total sink [kg/kg/step], recorded default gap per rate:
# 1 - smooth/hard).  KNOWN DIFFERENCE, RULE 5.
GAPS = (
    (-30.0, 0.95, 1.547e-5, (0.0006480048477353062, 0.0, 0.0)),
    (-10.0, 0.9, 1.373e-4, (0.0005928449713927808, 0.0, 0.0)),
    (-10.0, 0.99, 2.747e-5, (0.0, 0.0, 0.0)),
    (0.2, 1.001, 1.53e-6, (0.0, 0.0006722194921335856, 0.0006722194921335856)),
    (0.2, 1.001, 3.06e-5, (0.0, 0.0, 0.0)),
    (5.0, 0.95, 1.434e-4, (0.00028633412030187877, 0.0, 0.0)),
    (5.0, 0.95, 2.427e-4, (0.0, 0.0006736027657456845, 0.0006736027657456845)),
    (5.0, 0.95, 2.865e-3, (0.0, 0.0, 0.0)),
)


@pytest.mark.parametrize("dT, rh, f, gap", GAPS)
def test_default_gap_is_the_recorded_one(dT, rh, f, gap):
    old = tuple(jnp.asarray(-w * f / DT) for w in (0.5, 0.3, 0.2))
    T = jnp.asarray(C.T_freeze + dT)
    hard, soft = _limit(T, rh, *old), _limit(T, rh, *old, cap=SMOOTH)
    got = [1.0 - float(s / h) if float(h) else 0.0 for s, h in zip(soft, hard, strict=True)]
    np.testing.assert_allclose(got, gap, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("rh", [1.001, 1.01])
def test_trace_ice_above_freezing_is_not_overdrawn(rh):
    """Scheme step, single-moment snow, T_freeze + 0.2 K, just supersaturated
    over liquid with 1e-10 of ice: q_i stays >= 0, and water and moist enthalpy
    close.  RH 1.001 is the regression (MG2's own replacement left -1.5e-6);
    RH 1.01 is above ice saturation too, a control without sublimation."""
    T, q_i, q_r = C.T_freeze + 0.2, 1.0e-10, 1.0e-5
    rho, dp = P / (C.R_d * T), 2.0e3
    one, z = jnp.ones((1, 1)), jnp.zeros((1, 1))
    q_v = rh * saturation_specific_humidity_goff_gratch(T, P, cap_sharpness=math.inf)
    hyd = HydrometeorState(q_c=z, q_r=q_r * one, q_i=q_i * one, q_s=z, q_g=z,
                           N_c=z, N_r=1.0e3 * one, N_i=10.0 * one)
    p_half = jnp.array([[P - 0.5 * dp, P + 0.5 * dp]])
    out = morrison_microphysics(T * one, q_v * one, hyd, P * one, p_half, rho * one,
                                dp / (C.g * rho) * one, DT, _production_morrison(),
                                cloud_fraction=z)
    assert q_i + DT * float(out.dq_i_dt[0, 0]) >= 0.0
    d = {k: float(getattr(out, f"dq_{k}_dt")[0, 0]) for k in "vcrisg"}
    fall, frozen = (float(x[0]) * C.g / dp for x in (out.precipitation, out.precip_frozen))
    assert abs(sum(d.values()) + fall) < 1e-12 * q_r / DT
    heat = (C.c_pd * float(out.dT_dt[0, 0]) + C.L_v * d["v"]  # latent-ok: scheme constants
            - C.L_f * (d["i"] + d["s"] + d["g"] + frozen))  # latent-ok: scheme constants
    assert abs(heat) < 1e-12 * C.L_v * q_r / DT  # latent-ok: scheme constants


# limited; ratio near 1 (the rounded corner); far above 1 (rate kept); idle
@pytest.mark.parametrize("dT, rh, f", [(-10.0, 0.99, 9e-4), (5.0, 0.95, 2.427e-4), (0.2, 1.001, 1e-7),
                                       (-10.0, 0.5, 1e-7)])
def test_default_is_differentiable(dT, rh, f):
    def rates(dT, rh, scale):
        sinks = (-w * f * scale / DT for w in (0.5, 0.3, 0.2))
        return jnp.stack(_limit(C.T_freeze + dT, rh, *sinks, cap=SMOOTH)) * DT / f
    args = (jnp.asarray(dT), jnp.asarray(rh), jnp.asarray(1.0))
    check_grads(rates, args, order=1, modes=("fwd", "rev"), rtol=1e-4, eps=1e-7)
    assert max(float(jnp.abs(d).max()) for d in jax.jacfwd(rates, (0, 1, 2))(*args)) > 1e-3
