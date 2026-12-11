"""Tests for opt-in forward-only buffer donation (``donate_state=True``) on sharded step/segment runners.

Verifies:
1. ``make_sharded_ocean_step(..., donate_state=True)`` produces bit-identical
   output to ``donate_state=False`` over multiple steps on 2 devices, and
   non-vacuously donates the input state buffer (raising on reuse when
   ``donate_state=True`` while keeping the buffer live when ``donate_state=False``).
2. ``make_sharded_atm_latlon_segment(..., donate_state=True)`` (sharded on
   2 devices, and the serial compiled ``mesh=None`` segment) matches
   ``donate_state=False`` bit-for-bit in every state field and donates the input
   state buffer.
3. The single-device ``mesh=None`` steps are not compiled programs, so they
   refuse ``donate_state=True`` instead of silently ignoring it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonPrimitiveEquationConfig,
    CGridLatLonPrimitiveEquationModel,
    hydrostatic_to_cgrid,
)
from legoesm.atmosphere.dynamics.gcm.sharded_atm_latlon_step import (
    gather_state_atm_latlon,
    make_sharded_atm_latlon_segment,
    make_sharded_atm_latlon_step,
    make_sharded_atm_latlon_step_2d,
    shard_state_atm_latlon,
)
from legoesm.atmosphere.forcing.idealized.held_suarez import (
    held_suarez_init_latlon,
)
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.vertical import create_sigma_coordinate
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
from legoesm.ocean.dynamics.sharded_ocean_step import (
    gather_state_latlon,
    make_sharded_ocean_step,
    shard_state_latlon,
)
from legoesm.ocean.init_latlon_cgrid import (
    idealized_bathymetry_latlon_cgrid,
    rest_state_latlon_cgrid_ocean,
)
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import create_ocean_z_star


@pytest.fixture(autouse=True)
def _fp64_policy():
    prev = get_policy()
    prev_x64 = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev)
        jax.config.update("jax_enable_x64", prev_x64)


def _assert_trees_equal(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert jax.tree.structure(a) == jax.tree.structure(b) and la
    for x, y in zip(la, lb):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_sharded_ocean_step_donate_state_bit_identical_and_donates():
    devs = jax.devices()
    if len(devs) < 2:
        pytest.skip("requires >= 2 JAX devices")
    mesh = Mesh(np.array(devs[:2]), ("lat",))

    grid = create_latlon_grid(n_lat=8, n_lon=16)
    z = create_ocean_z_star(n_levels=4, H_max=4000.0)
    H_bathy, land_mask = idealized_bathymetry_latlon_cgrid(
        grid, H_max=4000.0, land_lat_threshold=90.0,
    )
    ocfg = LatLonCGridOceanConfig.from_flat(
        barotropic_solver="explicit_substep",
        n_barotropic_substeps=3,
        momentum_time_integrator="rk3",
        barotropic_slow_forcing_depth_evaluation="min_rule_live",
        pgf_scheme="smc03",
        implicit_vertical_mixing=True,
        A_h=1.0e4,
    )
    st0 = rest_state_latlon_cgrid_ocean(
        grid, z, T_water_init_C=18.0, T_deep=4.0, S_uniform=35.0,
        land_mask_override=land_mask, H_bathy_override=H_bathy,
    )
    om = LatLonCGridOceanModel(grid, z, ocfg)
    om.prime_step_caches(st0)
    om._ensure_vertex_mask(st0)

    step_keep = make_sharded_ocean_step(om, mesh, donate_state=False)
    step_donate = make_sharded_ocean_step(om, mesh, donate_state=True)

    s_keep_0 = shard_state_latlon(st0, mesh)
    s_don_0 = shard_state_latlon(st0, mesh)

    s_keep_1 = step_keep(s_keep_0, 150.0)
    s_keep_2 = step_keep(s_keep_1, 150.0)

    s_don_1 = step_donate(s_don_0, 150.0)
    # Non-vacuous control: donated input buffer is deleted while non-donated stays live
    assert s_don_0.T.data.is_deleted()
    assert not s_keep_0.T.data.is_deleted()

    s_don_2 = step_donate(s_don_1, 150.0)
    g_keep = gather_state_latlon(s_keep_2, mesh)
    g_don = gather_state_latlon(s_don_2, mesh)
    _assert_trees_equal(g_don, g_keep)


def test_sharded_atm_segment_donate_state_bit_identical_and_donates():
    devs = jax.devices()
    if len(devs) < 2:
        pytest.skip("requires >= 2 JAX devices")
    mesh = Mesh(np.array(devs[:2]), ("lat",))

    grid = create_latlon_grid(
        n_lat=8, n_lon=16, radius=constants.R_earth, omega=constants.Omega,
    )
    sigma = create_sigma_coordinate(n_levels=4)
    cfg = CGridLatLonPrimitiveEquationConfig(
        fix_mass=True, use_polar_filter=False, use_ppm_transport=True,
        time_integrator="ssp_rk3",
    )
    model = CGridLatLonPrimitiveEquationModel(grid, sigma, cfg)
    hs0 = held_suarez_init_latlon(grid, sigma)
    c0 = hydrostatic_to_cgrid(hs0, grid)

    seg_keep = make_sharded_atm_latlon_segment(model, mesh, n_steps=2, donate_state=False)
    seg_don = make_sharded_atm_latlon_segment(model, mesh, n_steps=2, donate_state=True)

    c_keep_0 = shard_state_atm_latlon(c0, mesh)
    c_don_0 = shard_state_atm_latlon(c0, mesh)

    c_keep_1, ok_keep = seg_keep(c_keep_0, 100.0)
    c_don_1, ok_don = seg_don(c_don_0, 100.0)

    assert bool(ok_keep) and bool(ok_don)
    assert c_don_0.T.is_deleted()
    assert not c_keep_0.T.is_deleted()

    g_keep = gather_state_atm_latlon(c_keep_1, mesh)
    g_don = gather_state_atm_latlon(c_don_1, mesh)
    _assert_trees_equal(g_don, g_keep)


def _small_atm():
    grid = create_latlon_grid(
        n_lat=8, n_lon=16, radius=constants.R_earth, omega=constants.Omega,
    )
    sigma = create_sigma_coordinate(n_levels=4)
    cfg = CGridLatLonPrimitiveEquationConfig(
        fix_mass=True, use_polar_filter=False, use_ppm_transport=True,
        time_integrator="ssp_rk3",
    )
    model = CGridLatLonPrimitiveEquationModel(grid, sigma, cfg)
    return model, hydrostatic_to_cgrid(held_suarez_init_latlon(grid, sigma), grid)


def test_serial_atm_segment_donate_state_bit_identical_and_donates():
    model, c0 = _small_atm()
    seg_keep = make_sharded_atm_latlon_segment(model, None, n_steps=2, donate_state=False)
    seg_don = make_sharded_atm_latlon_segment(model, None, n_steps=2, donate_state=True)
    c_keep_0 = jax.tree.map(jnp.array, c0)
    c_don_0 = jax.tree.map(jnp.array, c0)
    c_keep_1, ok_keep = seg_keep(c_keep_0, 100.0)
    c_don_1, ok_don = seg_don(c_don_0, 100.0)
    assert bool(ok_keep) and bool(ok_don)
    assert c_don_0.T.is_deleted()
    assert not c_keep_0.T.is_deleted()
    _assert_trees_equal(c_don_1, c_keep_1)


def test_single_device_steps_refuse_donation():
    model, _ = _small_atm()
    with pytest.raises(ValueError, match="needs a mesh"):
        make_sharded_atm_latlon_step(model, None, donate_state=True)
    with pytest.raises(ValueError, match="needs a mesh"):
        make_sharded_atm_latlon_step_2d(model, None, donate_state=True)
    grid = create_latlon_grid(n_lat=8, n_lon=16)
    z = create_ocean_z_star(n_levels=4, H_max=4000.0)
    om = LatLonCGridOceanModel(grid, z, LatLonCGridOceanConfig.from_flat())
    with pytest.raises(ValueError, match="needs a mesh"):
        make_sharded_ocean_step(om, None, donate_state=True)


def test_serial_atm_segment_donates_the_physics_carry_too():
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_latlon)

    def phys(hs, grid, sigma_coord, ps):
        return held_suarez_forcing_latlon(hs, grid, sigma_coord), {"n": ps["n"] + 1.0}
    phys._requires_phys_state = True

    model, c0 = _small_atm()
    n_col = model.grid.n_lat * model.grid.n_lon
    seg_keep = make_sharded_atm_latlon_segment(
        model, None, n_steps=2, physics_fn=phys, donate_state=False)
    seg_don = make_sharded_atm_latlon_segment(
        model, None, n_steps=2, physics_fn=phys, donate_state=True)
    ps_keep, ps_don = {"n": jnp.zeros(n_col)}, {"n": jnp.zeros(n_col)}
    c_keep, ok_keep, ps_keep_1 = seg_keep(jax.tree.map(jnp.array, c0), 100.0, phys_state=ps_keep)
    c_don, ok_don, ps_don_1 = seg_don(jax.tree.map(jnp.array, c0), 100.0, phys_state=ps_don)
    assert bool(ok_keep) and bool(ok_don)
    assert ps_don["n"].is_deleted()
    assert not ps_keep["n"].is_deleted()
    np.testing.assert_array_equal(np.asarray(ps_don_1["n"]), 2.0)
    _assert_trees_equal((c_don, ps_don_1), (c_keep, ps_keep_1))
