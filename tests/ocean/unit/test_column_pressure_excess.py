"""The pressure force's work against the potential energy that water really releases.

Two columns exchange random volumes, level by level.  Water moves with the mean T and
S of the two cells (sideways) and of the two layers (up and down), the centred fluxes
the pressure force pairs with.  The energy is integrated exactly over each layer.
"""

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.ocean.dynamics.ocean_tendency_common import column_pressure_excess

RHO_0, G = float(constants.rho_ocean), constants.g
THICK = np.array([50.0, 100.0, 200.0, 400.0, 700.0, 900.0])


def _eos(compression):
    def eos(T, S, p, **_):
        return RHO_0 - 0.2 * (T - 10.0) + 0.8 * (S - 35.0) + compression * p / (RHO_0 * G)
    return eos


def _columns(floor, seed=0):
    rng = np.random.default_rng(seed)
    other = {"flat": THICK, "z-star": 0.6 * THICK, "cut": THICK * [1, 1, 1, 0.3, 0, 0],
             "one layer": THICK * [0.4, 0, 0, 0, 0, 0]}[floor]
    h = jnp.asarray(np.stack([THICK, other]))
    T = 10.0 + 3.0 * rng.standard_normal(h.shape)
    S = 35.0 + 0.3 * rng.standard_normal(h.shape)
    volume = rng.standard_normal(THICK.size) * np.all(np.asarray(h) > 0.0, axis=0)
    return h, jnp.asarray(T), jnp.asarray(S), jnp.asarray(volume)


def _released(h, T, S, volume, eos):
    """-dE/d(amount) when ``volume`` goes from column 0 to column 1."""
    nodes = list(zip(*np.polynomial.legendre.leggauss(4)))
    wet, depth, sign = h > 0.0, h.sum(-1), jnp.array([-1.0, 1.0])[:, None]

    def energy(amount):
        gain = sign * volume * amount
        h_new = h * (1.0 + gain.sum(-1, keepdims=True) / depth[:, None])      # z*
        up = jnp.cumsum(h_new - h - gain, -1)[:, :-1]           # through each floor
        q_new = []
        for q in (T, S):
            q = jnp.where(wet, q, 0.0)
            vertical = 0.5 * (q[:, 1:] + q[:, :-1]) * up
            content = (h * q + gain * 0.5 * (q[0] + q[1])
                       + jnp.pad(vertical, ((0, 0), (0, 1))) - jnp.pad(vertical, ((0, 0), (1, 0))))
            q_new.append(content / jnp.where(wet, h_new, 1.0))
        top, total = h_new.sum(-1)[:, None] - depth[:, None] - (jnp.cumsum(h_new, -1) - h_new), 0.0
        for x, a in nodes:             # over the layer, then from there to z = 0
            z = top - 0.5 * h_new * (1.0 - x)
            total += 0.5 * a * G * z * h_new * sum(0.5 * b * (
                eos(*q_new, -0.5 * RHO_0 * G * z * (1.0 - y)) - RHO_0) for y, b in nodes)
        return total.sum()

    return -float(jax.jvp(energy, (0.0,), (1.0,))[1])


def _work(h, T, S, volume, eos):
    rho, p = column_pressure_excess(T, S, h, eos, RHO_0, G, return_anomalies=True)
    centre = jnp.cumsum(h, -1) - 0.5 * h
    return jnp.sum(volume * (p[0] - p[1] + 0.5 * G * (rho[0] + rho[1]) * (centre[1] - centre[0])))


@pytest.mark.parametrize("floor", ["flat", "z-star", "cut", "one layer"])
@pytest.mark.parametrize("compression", [0.0, 4.5e-3], ids=["incompressible", "compressible"])
def test_work_on_any_volumes_is_the_energy_released(floor, compression):
    """Measured 1e-12.  Without the compression term 0.6 of it is wrong on z*."""
    eos = _eos(compression)
    for seed in range(5):
        columns = _columns(floor, seed)
        released = _released(*columns, eos)
        assert abs(released) > 10.0                                    # J: it acts
        assert abs(float(_work(*columns, eos)) - released) < 1e-10 * abs(released)


def test_excess_is_what_the_depth_mean_flow_gains():
    """``excess`` is the column's shift of the pressure, and zero without water."""
    h, T, S, _ = _columns("cut")
    h = jnp.concatenate([h, jnp.zeros((1, THICK.size))])               # land
    T, S = (jnp.concatenate([q, 0.0 * q[:1]]) for q in (T, S))
    eos = _eos(4.5e-3)
    excess = column_pressure_excess(T, S, h, eos, RHO_0, G)
    assert float(excess[2]) == 0.0 and float(jnp.min(jnp.abs(excess[:2]))) > 1.0     # Pa
    raised = column_pressure_excess(T, S, h, eos, RHO_0, G, return_anomalies=True)[1]
    from legoesm.ocean.dynamics.ocean_tendency_common import balanced_pressure_anomaly
    rho = eos(T, S, RHO_0 * G * (jnp.cumsum(h, -1) - 0.5 * h)) - RHO_0
    balanced = balanced_pressure_anomaly(jnp.where(h > 0.0, rho, 0.0), h, G, h > 0.0)
    np.testing.assert_allclose(balanced - raised, jnp.where(True, excess[:, None], 0.0) + 0.0 * h,
                               rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("floor", ["cut", "one layer"])
def test_rock_is_not_read_and_gradients_are_finite(floor):
    from legoesm.ocean.eos import make_eos_fn
    from jax.test_util import check_grads
    h, T, S, volume = _columns(floor)
    eos, wet = make_eos_fn("wright", None), h > 0.0

    def work(T, S):
        return _work(h, T, S, volume, eos)

    rock = jnp.where(wet, T, jnp.nan)
    assert float(work(rock, S)) == float(work(T, S))
    for g in jax.grad(work, argnums=(0, 1))(rock, S):
        assert bool(jnp.all(jnp.isfinite(g)))
        assert bool(jnp.all(jnp.where(wet, 0.0, g) == 0.0)) and float(jnp.max(jnp.abs(g))) > 0.0
    check_grads(work, (T, S), order=1, modes=("fwd", "rev"), rtol=1e-5)
