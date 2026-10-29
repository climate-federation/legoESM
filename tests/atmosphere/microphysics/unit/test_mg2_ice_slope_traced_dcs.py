"""MG2 ice slope with a TRACED ice->snow size threshold (dcs).

The calibration traces ``MorrisonConfig.ice_snow_d_auto``; the smooth ice
slope clamp took ``math.log`` of the bound ``1/(2 dcs)``, which refuses a
tracer.  Pinned: (a) with Python-float dcs the result is BITWISE the
pre-change ``math.log`` form (production unchanged); (b) with dcs traced the
clamp differentiates and the derivative matches a central difference."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402
from legoesm.core.smooth import smooth_clamp  # noqa: E402

RHOI, DCS, WIDTH = 500.0, 5.0e-4, 0.01
Q = jnp.asarray([1e-6, 1e-5, 1e-4, 2e-7, 1e-5])
# the last three sit near the lower slope bound 1/(2 dcs) = 1000 1/m
N = jnp.asarray([1e2, 1e5, 60.0, 0.13, 6.0])


def _old_form(q, n, dcs):
    """The pre-change expression of the log-width branch, verbatim."""
    shape = RHOI * jnp.pi
    lam_min, lam_max = W.mg2_ice_lambda_bounds(dcs)
    active = q > W.MG2_QSMALL
    q_safe = jnp.where(active, q, 1.0)
    n = jnp.minimum(n, q_safe / W._MG2_MIN_MEAN_MASS_ICE)
    arg = shape * n / q_safe
    tiny = jnp.finfo(jnp.result_type(arg)).tiny
    ln_raw = jnp.log(jnp.where(arg > tiny, arg, tiny)) / 3.0
    return jnp.exp(smooth_clamp(ln_raw, math.log(lam_min), math.log(lam_max),
                                1.0 / WIDTH))


def test_python_float_dcs_is_bitwise_the_math_log_form():
    _, lam = W.mg2_ice_slope(Q, N, RHOI, DCS, log_width=WIDTH)
    old = _old_form(Q, N, DCS)
    act = Q > W.MG2_QSMALL
    np.testing.assert_array_equal(np.asarray(lam)[np.asarray(act)],
                                  np.asarray(old)[np.asarray(act)])


def test_traced_dcs_differentiates_and_matches_fd():
    def f(d):
        return jnp.sum(W.mg2_ice_slope(Q, N, RHOI, d, log_width=WIDTH)[1])
    g = float(jax.jit(jax.grad(f))(jnp.asarray(DCS)))
    # measured FD/AD - 1: -5.2e-5, -5.2e-7, -5.2e-9 at h/dcs = 1e-3, 1e-4,
    # 1e-5 (second-order truncation: a smooth map, not a severed gradient)
    h = 1e-5 * DCS
    fd = float((f(DCS + h) - f(DCS - h)) / (2 * h))
    assert np.isfinite(g) and g != 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-7)
