"""Cube ocean: heat and salt move in flux form with the solver's own volumes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.operators_cdgrid import cgrid_tracer_transport_step
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
from legoesm.grids.halo import pad_halo_4d, synchronize_cgrid_fluxes
from legoesm.ocean.dynamics.ocean_model import OceanModel
from legoesm.ocean.init import rest_state_ocean
from legoesm.ocean.state import OceanConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate,
)

pytestmark = pytest.mark.skipif(not jax.config.x64_enabled, reason="round-off budgets")

FIXERS_OFF = dict(use_conservation_fixer=False, fix_volume=False, fix_heat=False,
                  fix_salt=False)


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _case(n=8, nlev=4, land=False, partial=False, **cfg):
    """A 3 K / 0.6 psu wave on a rest ocean (its pressure drives the flow)."""
    grid = create_cubed_sphere(n, gnomonic="ed")
    z = create_ocean_z_star(nlev, H_max=4000.0)
    H = 1000.0 + 1500.0 * (1.0 + jnp.sin(2.0 * grid.lat))
    if partial:
        z = create_partial_cell_coordinate(z, H)
    s = rest_state_ocean(grid, z)
    if partial:
        s = s._replace(H_bathy=s.H_bathy.replace(data=H))
    if land:
        block = (jnp.abs(grid.lat - 0.3) < 0.35) & (jnp.abs(grid.lon - 1.2) < 0.5)
        s = s._replace(land_mask=s.land_mask.replace(
            data=jnp.where(block, 0.0, s.land_mask.data)))
    wave_T = 3.0 * jnp.cos(3.0 * grid.lat) * jnp.cos(2.0 * grid.lon)
    wave_S = 0.6 * jnp.sin(2.0 * grid.lon) * jnp.cos(grid.lat)
    s = s._replace(T=s.T.replace(data=s.T.data + wave_T[..., None]),
                   S=s.S.replace(data=s.S.data + wave_S[..., None]))
    model = OceanModel(grid, z, OceanConfig(
        barotropic_staggering="fv3_duo", **FIXERS_OFF, **cfg))
    return grid, z, s, model


def _content(s, q, z, grid):
    wet = s.land_mask.data[..., None]
    if hasattr(z, "is_active"):
        wet = wet * z.is_active
    h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
    return float(jnp.sum(q * h * wet * grid.area[..., None]))


def _relative_changes(n_steps=5, dt=600.0, **kw):
    grid, z, s0, model = _case(**kw)
    s = s0
    for _ in range(n_steps):
        s = model.step(s, dt)
    assert float(jnp.max(jnp.abs(s.u.data))) > 1e-3          # it moves
    return [_content(s, f(s), z, grid) / _content(s0, f(s0), z, grid) - 1.0
            for f in (lambda x: x.S.data, lambda x: x.T.data)]


@pytest.mark.parametrize("kw", [
    {}, {"land": True}, {"partial": True}, {"baroclinic_rk3": True}],
    ids=["open", "coast", "partial-cells", "rk3"])
def test_salt_is_conserved_to_round_off(kw):
    dS, dT = _relative_changes(**kw)
    assert abs(dS) < 1e-14
    # heat also gets the friction heat of the free-surface solve, on purpose
    assert 0.0 <= dT < 1e-8


def test_old_operator_does_not_conserve():
    dS, dT = _relative_changes(tracer_advection_constant_preserving=False)
    assert abs(dS) > 1e-10 and abs(dT) > 1e-8


def test_rest_state_takes_the_depth_of_its_coordinate():
    grid = create_cubed_sphere(4, gnomonic="ed")
    s = rest_state_ocean(grid, create_ocean_z_star(4, H_max=3000.0))
    np.testing.assert_array_equal(np.asarray(s.H_bathy.data), 3000.0)
    s = rest_state_ocean(grid, create_ocean_z_star(4, H_max=3000.0), H_max=2000.0)
    np.testing.assert_array_equal(np.asarray(s.H_bathy.data), 2000.0)


# --- the horizontal operator alone -------------------------------------------

@pytest.fixture(scope="module")
def operator_case():
    n, m = 8, 3
    grid = create_cubed_sphere(n, gnomonic="ed")
    cd = create_cubed_sphere_cdgrid(grid)
    rng = np.random.default_rng(0)
    wet = jnp.asarray(rng.random((6, n, n, m)) > 0.15, jnp.float64)
    p = pad_halo_4d(wet)
    ox, oy = p[:, :-1, 1:-1] * p[:, 1:, 1:-1], p[:, 1:-1, :-1] * p[:, 1:-1, 1:]
    h = 100.0 * (1.0 + rng.random((6, n, n, m))) * wet
    scale = 5.0 * jnp.mean(grid.area)        # up to 5 of >= 100 m per face
    vx, vy = synchronize_cgrid_fluxes(
        scale * ox * rng.uniform(-1, 1, ox.shape),
        scale * oy * rng.uniform(-1, 1, oy.shape), n)
    q = jnp.asarray(rng.random((6, n, n, m)))
    return grid, cd, q, h, vx, vy, ox, oy, wet


def test_operator_conserves_and_stays_in_bounds(operator_case):
    grid, cd, q, h, vx, vy, ox, oy, wet = operator_case
    q1, h1, gain = cgrid_tracer_transport_step(q, h, vx, vy, ox, oy, cd)
    np.testing.assert_allclose(h1 * q + gain, h1 * q1, rtol=1e-12)
    a = grid.area[..., None]
    for new, old in ((h1, h), (h1 * q1, h * q)):
        assert abs(float(jnp.sum(a * new) / jnp.sum(a * old)) - 1.0) < 1e-14
    assert bool(jnp.all(h1 * wet >= 0.0)) and float(jnp.max(jnp.abs(q1 - q))) > 1e-3
    # every cell inside the old range of itself and its open-face neighbours
    p = pad_halo_4d(q)
    nb = jnp.stack([q] + [jnp.where(o > 0, x, q) for o, x in (
        (ox[:, :-1], p[:, :-2, 1:-1]), (ox[:, 1:], p[:, 2:, 1:-1]),
        (oy[:, :, :-1], p[:, 1:-1, :-2]), (oy[:, :, 1:], p[:, 1:-1, 2:]))])
    assert bool(jnp.all(q1 <= nb.max(0) + 1e-14)) and bool(jnp.all(q1 >= nb.min(0) - 1e-14))
    np.testing.assert_array_equal(np.asarray(q1)[np.asarray(wet) == 0],
                                  np.asarray(q)[np.asarray(wet) == 0])


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_operator_when_layers_empty(operator_case, dtype):
    """Cells with net outflow are emptied exactly (h1 = 0) or overdrawn: what
    flowed in meanwhile is still there for the vertical transport that refills
    them, and the value handed to it stays in the range of the tracer (it was
    content / h1, here up to 1e18, or the content was lost)."""
    grid, cd, q, h, vx, vy, ox, oy, _ = operator_case
    area = grid.area[..., None].astype(dtype)
    q, h, vx, vy, ox, oy = (x.astype(dtype) for x in (q, h, vx, vy, ox, oy))
    cd = jax.tree.map(
        lambda x: x.astype(dtype) if getattr(x, "dtype", None) == jnp.float64 else x, cd)
    net = (vx[:, 1:] - vx[:, :-1] + vy[:, :, 1:] - vy[:, :, :-1]) / area
    for share in (1.0, 0.8):
        q1, h1, gain = cgrid_tracer_transport_step(
            q, jnp.where(net > 0.0, share * net, h), vx, vy, ox, oy, cd)
        a, c0, c1 = (np.asarray(x, np.float64) for x in (
            area, q * jnp.where(net > 0.0, share * net, h), h1 * q + gain))
        eps, total = float(jnp.finfo(dtype).eps), np.sum(a * c0)
        empty = np.asarray(net) > 0.0
        assert np.all(np.asarray(h1)[empty] <= eps * np.asarray(net)[empty])
        assert np.sum(np.abs(a * np.asarray(gain))[empty]) > 1e-3 * total
        assert abs(np.sum(a * c1) - total) < 20 * eps * total
        assert -20 * eps <= float(jnp.min(q1)) and float(jnp.max(q1)) <= 1.0 + 20 * eps


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_operator_keeps_a_uniform_tracer_bitwise(operator_case, dtype):
    _, cd, q, h, vx, vy, ox, oy, _ = operator_case
    q1, _, gain = cgrid_tracer_transport_step(
        jnp.full_like(q, 34.7).astype(dtype), h, vx, vy, ox, oy, cd)
    assert bool(jnp.all(q1.astype(dtype) == jnp.asarray(34.7, dtype)))
    assert bool(jnp.all(gain == 0.0))


def test_operator_gradient_matches_finite_difference(operator_case):
    _, cd, q, h, vx, vy, ox, oy, _ = operator_case

    def f(x):
        return jnp.sum(cgrid_tracer_transport_step(x, h, vx, vy, ox, oy, cd)[0] ** 2)
    d = jnp.asarray(np.random.default_rng(1).normal(size=q.shape))
    ad, eps = float(jnp.vdot(jax.grad(f)(q), d)), 1e-7
    fd = float(f(q + eps * d) - f(q - eps * d)) / (2 * eps)
    assert ad == pytest.approx(fd, rel=1e-5) and abs(ad) > 1.0


def test_operator_sees_only_differences(operator_case):
    """A 1e-3 psu anomaly on 35 psu moves like the anomaly alone (limiter
    bands relative to |q| flatten it), and the smooth limiter stays within
    1e-3 of the hard one."""
    _, cd, q, h, vx, vy, ox, oy, _ = operator_case

    def step(x, **kw):
        return np.asarray(cgrid_tracer_transport_step(x, h, vx, vy, ox, oy, cd, **kw)[0])
    alone = step(1e-3 * q)
    np.testing.assert_allclose(step(35.0 + 1e-3 * q) - 35.0, alone, atol=1e-13)
    np.testing.assert_allclose(step(q), step(q, width=0.0), atol=1e-3)
    assert np.any(step(q) != step(q, width=0.0))
