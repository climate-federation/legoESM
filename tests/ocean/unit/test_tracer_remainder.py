"""``legoesm.ocean.tracer_remainder``: slow warming that one step's fp32 cannot hold."""
from typing import NamedTuple

import warnings

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm.core.field import Field  # noqa: E402
from legoesm.ocean import tracer_remainder  # noqa: E402
from legoesm.ocean.physics.vertical_mixing import implicit_vertical_change  # noqa: E402
from legoesm.ocean.tracer_remainder import add, seeded, settle, step, whole  # noqa: E402


class State(NamedTuple):
    T: Field
    S: Field
    T_lo: Field | None = None
    S_lo: Field | None = None


#: thin layers over thick ones, 10 m to 1500 m
DZ = np.array([10.0, 20.0, 50.0, 120.0, 300.0, 700.0, 1500.0])
T0 = np.array([19.3, 18.1, 15.7, 11.9, 7.3, 3.7, 2.1])


def _column(dtype):
    T, S = jnp.asarray(T0, dtype), jnp.asarray(35.0 - 0.02 * T0, dtype)
    return seeded(State(Field(T, "T"), Field(S, "S")))


def _mix(state, n):
    """``n`` steps of 600 s with 1e-4 m2/s, the ocean cores' way."""
    dtype = state.T.data.dtype
    dz = jnp.asarray(DZ, dtype)
    half = 0.5 * (dz[1:] + dz[:-1])
    K = jnp.full(half.shape, 1e-4, dtype)

    def one(s, _):
        s = step(s, *(implicit_vertical_change(q.data, K, dz, half, 600.0)
                      for q in (s.T, s.S)))
        return settle(s, dtype), None
    return jax.lax.scan(one, state, None, length=n)[0]


def _tracer(state, x):
    lo = getattr(state, f"{x}_lo")
    return np.asarray(getattr(state, x).data, float) + (
        0.0 if lo is None else np.asarray(lo.data, float))


@pytest.mark.parametrize("x", ["T", "S"])
@pytest.mark.parametrize("x64", [True, False])
def test_single_precision_mixes_the_deep_layers_and_keeps_the_content(x, x64):
    n = 2000
    want = _tracer(_mix(_column(jnp.float64), n), x)
    start = _column(jnp.float32)
    with jax.enable_x64(x64):
        got = _mix(start, n)
        rounded = _mix(start._replace(T_lo=None, S_lo=None), n)
    # the fp64 answer to 1e-3 of what mixing did, and no content lost ...
    q0 = _tracer(start, x)
    did = np.abs(want - q0).max()
    assert np.abs(_tracer(got, x) - want).max() < 1e-3 * did
    scale = (np.abs(want - q0) * DZ).sum()
    lost = abs(((_tracer(got, x) - q0) * DZ).sum()) / scale
    assert lost < 1e-3, lost
    # ... where plain fp32 loses a good part of what was exchanged
    assert abs(((_tracer(rounded, x) - q0) * DZ).sum()) / scale > 0.01
    # the slot holds rounding, no more: half a unit in the last place
    assert np.all(np.abs(np.asarray(getattr(got, f"{x}_lo").data))
                  <= 0.51 * np.spacing(np.abs(np.asarray(getattr(got, x).data))))


def test_double_precision_has_no_slots_and_the_plain_sum():
    s = _column(jnp.float64)
    assert s.T_lo is None and s.S_lo is None and whole(s) is s
    d = 1e-9 * jnp.arange(7.0)
    out = settle(step(s, d, d), jnp.float64)
    np.testing.assert_array_equal(out.T.data, s.T.data + d)
    assert out.T_lo is None


def test_whole():
    s = step(_column(jnp.float32), jnp.full(7, 1e-7), jnp.full(7, 1e-7))
    assert np.any(np.asarray(s.T_lo.data) != 0.0)
    w = whole(s)
    assert w.T.data.dtype == jnp.float64 and not np.any(np.asarray(w.T_lo.data))
    np.testing.assert_allclose(w.T.data, _tracer(s, "T"), rtol=0.0)


def test_a_single_precision_state_without_slots_warns():
    s = _column(jnp.float32)._replace(T_lo=None, S_lo=None)
    with pytest.warns(UserWarning, match="without its T_lo slot"):
        settle(s, jnp.float32)


def test_the_gradient_is_that_of_the_unrounded_sum():
    """An increment that rounding drops altogether still has slope one."""
    q = jnp.asarray([15.0, 3.0], jnp.float32)

    def after(d):
        s = State(Field(q, "T"), Field(q, "S"), Field(0 * q, "T_lo"), Field(0 * q, "S_lo"))
        s = settle(step(s, d, 2.0 * d), jnp.float32)
        return jnp.sum(s.T.data + s.S.data)
    g = jax.grad(after)(jnp.full(2, 1e-9, jnp.float32))
    np.testing.assert_array_equal(g, 3.0)
    new, lo = add(q, jnp.full(2, 1e-9, jnp.float32), 0 * q)
    np.testing.assert_array_equal(new, q)
    np.testing.assert_allclose(lo, 1e-9, rtol=1e-6)


@pytest.mark.parametrize("wide", [jnp.float32, jnp.float64])
def test_the_sum_is_exact_when_the_change_is_the_larger(wide):
    """Salt entering nearly fresh water, and salt leaving almost whole: ``new - q``
    rounds as well.  The transport hands over its change in double precision.
    Compiled: there a GPU skips a rounding done by a plain cast."""
    q = jnp.asarray([2.0 ** -25, 3e-7, 2.0, 35.0], jnp.float32)
    d = jnp.asarray([1.0, 35.0, -2.0 + 2.0 ** -24, -35.0 + 1e-9], wide)
    new, lo = jax.jit(add)(q, d, 0 * q)
    np.testing.assert_array_equal(np.asarray(new, float) + np.asarray(lo, float),
                                  np.asarray(q, float) + np.asarray(d, float))


def test_a_stretched_layer_keeps_the_content_of_the_remainder():
    s = _column(jnp.float32)
    s = s._replace(T_lo=s.T_lo.replace(data=jnp.full(7, 1e-7, jnp.float32)))
    # nothing enters: content h (T + T_lo) stays, whatever h does
    h0, h1 = jnp.asarray(DZ), jnp.asarray(1.1 * DZ)
    change = [(h0 - h1) / h1 * q.data.astype(jnp.float64) for q in (s.T, s.S)]
    out = step(s, *change, h=(h0, h1))
    np.testing.assert_allclose(h1 * _tracer(out, "T"), h0 * _tracer(s, "T"), rtol=1e-14)


def test_settling_keeps_a_tracer_smaller_than_its_remainder():
    s = _column(jnp.float32)
    tiny, lo = jnp.full(7, 2.0 ** -50, jnp.float32), jnp.full(7, 2.0 ** -25, jnp.float32)
    s = s._replace(S=s.S.replace(data=tiny), S_lo=s.S_lo.replace(data=lo))
    np.testing.assert_array_equal(_tracer(settle(s, jnp.float32), "S"), _tracer(s, "S"))


def test_a_step_refuses_one_remainder_without_the_other():
    s = _column(jnp.float32)
    with pytest.raises(ValueError, match="one precision"):
        step(s._replace(S_lo=None), 0.0, 0.0)


def test_one_tracer_in_single_precision_is_settled_alone():
    s = _column(jnp.float32)
    s = s._replace(S_lo=None, T_lo=s.T_lo.replace(data=jnp.full(7, 1e-3, jnp.float32)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = settle(s, jnp.float32)
    assert np.all(np.asarray(out.T.data) != np.asarray(s.T.data))
    np.testing.assert_allclose(_tracer(out, "T"), _tracer(s, "T"), rtol=1e-14)


def test_every_ocean_state_has_the_slots():
    from legoesm.core.state import MPASOceanState
    from legoesm.ocean.state import (
        LatLonCGridOceanState, OceanState, SpectralOceanState)
    for cls in (MPASOceanState, OceanState, LatLonCGridOceanState):
        assert {f"{x}_lo" for x in tracer_remainder.TRACERS} <= set(cls._fields)
    assert {"T_hat_lo", "S_hat_lo"} <= set(SpectralOceanState._fields)
