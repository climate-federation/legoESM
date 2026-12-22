"""Smooth upwind-side selection in vertical tracer advection (#2994, RULE 5)."""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.ocean.vertical import (
    VERTICAL_UPWIND_WIDTH_M_S,
    flux_form_vertical_tracer_advection,
    flux_form_vertical_tracer_advection_tvd,
)

jax.config.update("jax_enable_x64", True)

FIELD = jnp.array([20.0, 15.0, 10.0, 6.0, 4.0])
H = jnp.array([10.0, 20.0, 30.0, 40.0, 50.0])
DT = 3600.0
# interior interface velocities [m/s]; the band is |w| < 5e-9
CASES = {
    "mixed": [3e-9, -2e-9, 1e-6, -1e-6],
    "in_band": [4.9e-9, -4.9e-9, 0.0, 1e-9],
    "outside": [2e-6, -3e-7, 1e-8, -6e-9],
}
# max |div(default) - div(width=0)| per case, measured 2026-12-22 (x64)
GAPS = {
    ("upwind", "mixed"): 2.1599999999994847e-09,
    ("upwind", "in_band"): 7.04e-10,
    ("upwind", "outside"): 0.0,
    ("tvd", "mixed"): 7.800004211999951e-10,
    ("tvd", "in_band"): 2.346666244266672e-10,
    ("tvd", "outside"): 6.776263578034403e-21,
}


def _w(v):
    return jnp.concatenate([jnp.zeros(1), jnp.asarray(v), jnp.zeros(1)])


def _div(scheme, w, width=None, dt=DT):
    # width None: the function's own default, which the tests pin
    kw = {} if width is None else {"upwind_width": width}
    if scheme == "upwind":
        return flux_form_vertical_tracer_advection(FIELD, w, **kw)
    return flux_form_vertical_tracer_advection_tvd(FIELD, w, H, dt, **kw)


def test_default_width():
    assert VERTICAL_UPWIND_WIDTH_M_S == 1e-8


@pytest.mark.parametrize("case", sorted(CASES))
def test_hard_limit_is_upwind(case):
    w = _w(CASES[case])
    wi = w[1:-1]
    face = jnp.where(wi > 0, FIELD[1:], FIELD[:-1])
    F = jnp.concatenate([jnp.zeros(1), wi * face, jnp.zeros(1)])
    np.testing.assert_array_equal(_div("upwind", w, 0.0), F[:-1] - F[1:])


@pytest.mark.parametrize("scheme,case", sorted(GAPS))
def test_recorded_gap(scheme, case):
    w = _w(CASES[case])
    gap = float(jnp.max(jnp.abs(_div(scheme, w) - _div(scheme, w, 0.0))))
    want = GAPS[(scheme, case)]
    np.testing.assert_allclose(gap, want, rtol=1e-6, atol=1e-21)
    if (scheme, case) == ("upwind", "outside"):
        assert gap == 0.0                 # outside the band: the hard switch


@pytest.mark.parametrize("scheme", ["upwind", "tvd"])
@pytest.mark.parametrize("case", sorted(CASES))
def test_column_conserves(scheme, case):
    div = _div(scheme, _w(CASES[case]))
    assert abs(float(jnp.sum(div))) <= 1e-15 * float(jnp.sum(jnp.abs(div)) + 1e-30)


def _grad_jump(scheme, width, d=1e-3):
    # jump of df/da across a = 0, where every interface has w = a * base * 1e-9
    base = jnp.array([1.0, -2.0, 0.5, -1.5])

    def f(a):
        return jnp.sum(_div(scheme, _w(a * base * 1e-9), width) * jnp.arange(5.0))

    g = jax.grad(f)
    return abs(float(g(d) - g(-d))), f


@pytest.mark.parametrize("scheme", ["upwind", "tvd"])
def test_gradient_through_switch(scheme):
    smooth, f = _grad_jump(scheme, None)
    hard, _ = _grad_jump(scheme, 0.0)
    assert hard > 0.0                       # control: the hard switch has a kink
    assert smooth < 1e-2 * hard
    check_grads(f, (jnp.array(0.0),), order=2, modes=("fwd", "rev"), eps=1e-3)
    g = jax.grad(f)(jnp.array(0.0))
    assert np.isfinite(g) and g != 0.0


def test_tvd_second_derivative_is_continuous_at_rest():
    """A Courant number on |w| would leave a w|w| term: here 2.0 against 1.0."""
    def flux(x):
        w = jnp.array([0.0, x, 0.0, 0.0])
        return flux_form_vertical_tracer_advection_tvd(
            jnp.array([2.0, 1.0, 0.0]), w, jnp.ones(3), 1.0, upwind_width=1.0)[0]

    h = jax.grad(jax.grad(flux))
    np.testing.assert_allclose(h(1e-9), h(-1e-9), atol=1e-6)


# one step past the column min/max on the in_band case, measured 2026-12-22:
# the smooth switch is not bounded (the face partly takes the downstream
# cell); the hard switch is
OVERSHOOT_DT_1E8 = {"upwind": 0.0014108216432866527, "tvd": 0.0004679225116901442}


@pytest.mark.parametrize("scheme", ["upwind", "tvd"])
def test_recorded_overshoot(scheme):
    w = _w(CASES["in_band"])
    dt = 1e8
    # the fixture w converges, so divide by the new layer volume
    h_new = H - dt * flux_form_vertical_tracer_advection(jnp.ones(5), w)
    lo, hi = float(FIELD.min()), float(FIELD.max())

    def over(width):
        new = (H * FIELD - dt * _div(scheme, w, width, dt=dt)) / h_new
        return max(lo - float(new.min()), float(new.max()) - hi, 0.0)

    assert over(0.0) == 0.0
    np.testing.assert_allclose(over(None), OVERSHOOT_DT_1E8[scheme], rtol=1e-6, atol=1e-12)
