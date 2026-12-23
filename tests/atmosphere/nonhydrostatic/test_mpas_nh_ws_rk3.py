"""MPAS NH core: the MPAS-A (Wicker-Skamarock) time split, ``ws_rk3``.

With the horizontal acoustics in the substeps (#3028), the default SSP-RK3
split has an inviscid total-energy error of FIRST order in the large step
and independent of the substep count: the Shu-Osher blends are third order
only for forward-Euler stages, and the slow tendency is added once before
the substeps.  ``ws_rk3`` (stages from time n over dt/3, dt/2, dt, slow
tendency in every substep, as MPAS-A atm_srk3) removes it; on this deck
the error left falls with the substep length.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh

from tests.atmosphere.nonhydrostatic.test_mpas_nh_energy_closure import _change
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a


def _drift(integrator, n_sub, dt=6.0, t_end=120.0):
    """|E(t_end)/E(0) - 1|, flat, inviscid, no fixers (NumPy exact energy)."""
    model, state = _tc2a(3, 12, chain_h0=0.0, cfg={
        "outer_integrator": integrator, "n_acoustic_substeps": n_sub,
        "water_vapour_slot": None, "condensate_slots": ()})
    s = state
    for _ in range(round(t_end / dt)):
        s = model.step(s, dt)
    return abs(_change(model, state, s))


def test_ssp_rk3_energy_error_is_first_order_in_the_large_step():
    """The defect ws_rk3 removes: halving dt halves it, more substeps do not."""
    e = _drift("ssp_rk3", 12), _drift("ssp_rk3", 24), _drift("ssp_rk3", 12, dt=3.0)
    assert 0.9 < e[0] / e[1] < 1.1, e
    assert 1.8 < e[0] / e[2] < 2.2, e


def test_ws_rk3_energy_error_falls_with_the_substep():
    e = _drift("ws_rk3", 12), _drift("ws_rk3", 24), _drift("ws_rk3", 12, dt=3.0)
    assert 1.8 < e[0] / e[1] < 2.2, e            # O(dt / n_substeps)
    assert 1.8 < e[0] / e[2] < 2.2, e
    assert e[0] < 0.2 * _drift("ssp_rk3", 12), e


def test_ws_rk3_refuses_a_substep_count_that_is_not_a_multiple_of_6():
    model, state = _tc2a(2, 6, cfg={"outer_integrator": "ws_rk3",
                                    "n_acoustic_substeps": 10})
    with pytest.raises(ValueError, match="divisible by 6"):
        model.step(state, 6.0)


@pytest.mark.parametrize("n", [0, -6, 10])
def test_ws_rk3_refuses_non_positive_counts(n):
    model, state = _tc2a(2, 6, cfg={"outer_integrator": "ws_rk3",
                                    "n_acoustic_substeps": n})
    with pytest.raises(ValueError, match="divisible by 6"):
        model.step(state, 6.0)


def _one_substep(model, state, slow, in_loop):
    cfg = nh.SplitExplicitConfig(slow_in_acoustic=in_loop)
    s = state if in_loop else jax.tree.map(lambda x, d: x + 0.5 * d, state, slow)
    return nh.mpas_acoustic_substeps(
        s, slow, 0.5, 1, cfg, model._hc_dyn, model.terrain_metric,
        model.config, model.mesh, model._theta_coefs)


def test_slow_sources_enter_their_own_update():
    """MPAS-A: the wind is pushed by the OLD pressure; heating and a density
    source enter the backward update, so from rest one substep of
    nonuniform heating moves no wind, and rho*theta gains exactly
    rho s_theta + theta s_rho."""
    model, state = _tc2a(3, 12, u0=0.0, chain_h0=0.0)
    zero = jax.tree.map(jnp.zeros_like, state)
    rng = np.random.default_rng(2)
    heat = jnp.asarray(rng.standard_normal(state.theta_prime.data.shape))
    drho = 1e-4 * jnp.asarray(rng.standard_normal(state.rho_prime.data.shape))
    slow = zero._replace(theta_prime=zero.theta_prime.replace(data=heat),
                         rho_prime=zero.rho_prime.replace(data=drho))
    rest = _one_substep(model, state, zero, True)
    out = _one_substep(model, state, slow, True)
    assert float(jnp.max(jnp.abs(out.u.data - rest.u.data))) == 0.0
    # the front-loaded order does push the wind: the check can fail
    old = _one_substep(model, state, slow, False)
    assert float(jnp.max(jnp.abs(old.u.data - rest.u.data))) > 1e-6
    r0, t0 = model._hc_dyn.rho_ref, model._hc_dyn.theta_ref
    rt = lambda s: (r0 + s.rho_prime.data) * (t0 + s.theta_prime.data)  # noqa: E731
    np.testing.assert_allclose(
        rt(out) - rt(rest),
        0.5 * ((r0 + state.rho_prime.data) * heat
               + (t0 + state.theta_prime.data) * drho),
        rtol=1e-10, atol=1e-12)          # rho*theta ~ 400: a few ulps
