"""Latitude factors of the lateral viscosity at v-face rows must not depend on
the latitude-band split: a band's cut faces carry the interface latitude shared
with its neighbour, and only physical poles keep the end-cell clamp.

Run: ``XLA_FLAGS=--xla_force_host_platform_device_count=4 JAX_ENABLE_X64=1
pytest tests/parallel/test_latlon_viscosity_band_seams.py``
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
os.environ.setdefault("JAX_ENABLE_X64", "1")

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

N_DEV, N_LAT, N_LON = 4, 48, 16   # cuts at rows 12, 24 (equator), 36


def _factors(grid):
    from legoesm.ocean.dynamics.latlon_cgrid_operators import (
        biharmonic_scaling_factor,
        equatorial_boost_factor,
        laplacian_scaling_factor,
        polar_cap_boost_factor,
    )
    return (laplacian_scaling_factor(grid, power=1)[1],
            biharmonic_scaling_factor(grid)[1],
            equatorial_boost_factor(grid, 5.0, 4.0)[1],
            polar_cap_boost_factor(grid, 30.0, 3.0, 5.0)[1])


@pytest.mark.skipif(jax.device_count() < N_DEV,
                    reason=f"needs --xla_force_host_platform_device_count={N_DEV}")
def test_vface_viscosity_factors_match_serial_across_band_cuts():
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from legoesm.grids.latlon import create_latlon_geometry
    from legoesm.ocean.dynamics.sharded_ocean_step import build_band_grids
    from legoesm.parallel.latlon_spmd import activate_latlon_spmd_halo, deactivate_latlon_spmd_halo
    from legoesm.parallel.shard_map_compat import shard_map

    geo = create_latlon_geometry(N_LAT, N_LON, dtype=jnp.float64)
    serial = [np.asarray(x) for x in _factors(geo)]

    bands = build_band_grids(geo, N_DEV)
    template = bands[0]
    names = [n for n in template._fields
             if isinstance(getattr(template, n), (jax.Array, np.ndarray))]
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:N_DEV]), axis_names=("lat",))
    stacks = {n: jax.device_put(jnp.stack([jnp.asarray(getattr(b, n)) for b in bands]),
                                NamedSharding(mesh, P("lat")))
              for n in names}
    spec = {n: P("lat") for n in names}
    out_spec = tuple(P("lat") for _ in serial)

    activate_latlon_spmd_halo(mesh)
    try:
        @partial(shard_map, mesh=mesh, in_specs=(spec,), out_specs=out_spec,
                 check_vma=False)
        def body(st):
            g = template._replace(**{n: st[n][0] for n in names})
            return tuple(x[None] for x in _factors(g))
        banded = [np.asarray(x) for x in body(stacks)]   # (N_DEV, NL+1)
    finally:
        deactivate_latlon_spmd_halo()

    nl = N_LAT // N_DEV
    for name, s, b in zip(("cos", "cos4", "eq_boost", "cap"), serial, banded):
        for r in range(N_DEV):
            np.testing.assert_allclose(
                b[r], s[r * nl:(r + 1) * nl + 1], rtol=1e-12, atol=1e-14,
                err_msg=f"{name} factor, band {r}")


@pytest.mark.skipif(jax.device_count() < N_DEV,
                    reason=f"needs --xla_force_host_platform_device_count={N_DEV}")
@pytest.mark.parametrize("viscosity", [
    dict(A_h=1e6, A_h_lat_scaling=True, A_h_eq_boost=5.0, A_h_eq_sigma_deg=4.0),
    dict(A_h=1e6, A_h_lat_scaling=True, A_h_cap_boost=5.0, A_h_cap_lat_deg=45.0),
    dict(A_h=0.0, B_h=1e16)])
def test_step_with_latitude_scaled_viscosity_matches_one_device(viscosity):
    """One model step on 4 bands equals the step on one device to round-off.  The
    band's own end latitude at a cut row breaks this by far more than round-off."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.dynamics.sharded_ocean_step import (
        gather_state_latlon,
        make_sharded_ocean_step,
        shard_state_latlon,
    )
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    from legoesm.parallel.mesh import create_latlon_mesh

    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        grid = create_latlon_grid(n_lat=N_LAT, n_lon=32)
        z_coord = create_ocean_z_star(n_levels=4, H_max=4000.0)
        model = LatLonCGridOceanModel(
            grid, z_coord, LatLonCGridOceanConfig.from_flat(**viscosity))
        state = rest_state_latlon_cgrid_ocean(grid, z_coord, H_max=4000.0)
        rng = np.random.default_rng(0)
        state = state._replace(**{
            n: getattr(state, n).replace(data=jnp.asarray(
                0.02 * rng.standard_normal(getattr(state, n).data.shape)))
            for n in ("u", "v")})
        one = model.step(state, 600.0)
        model._ensure_vertex_mask(state)
        mesh = create_latlon_mesh(n_devices=N_DEV).mesh
        bands = gather_state_latlon(
            make_sharded_ocean_step(model, mesh)(shard_state_latlon(state, mesh), 600.0), mesh)
    finally:
        set_policy(previous)
    for name in ("u", "v", "eta", "T", "S"):
        np.testing.assert_allclose(
            np.asarray(getattr(bands, name).data), np.asarray(getattr(one, name).data),
            rtol=0.0, atol=1e-12, err_msg=name)


def test_meridionally_periodic_domain_keeps_its_end_rows():
    """There is no wall to find there; the end rows keep the cell latitude they had."""
    from legoesm.grids.halo_latlon import meridional_periodicity
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics import latlon_cgrid_operators as ops

    grid = create_latlon_grid(n_lat=N_LAT, n_lon=16)
    walls = ops._cos_lat_uv(grid)[1], ops._vface_lat(grid)
    with meridional_periodicity(True):
        periodic = ops._cos_lat_uv(grid)[1], ops._vface_lat(grid)
    for a, b in zip(walls, periodic):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
