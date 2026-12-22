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
        biharmonic_scaling_factor, equatorial_boost_factor,
        laplacian_scaling_factor, polar_cap_boost_factor)
    return (laplacian_scaling_factor(grid, power=1)[1],
            biharmonic_scaling_factor(grid)[1],
            equatorial_boost_factor(grid, 5.0, 4.0)[1],
            polar_cap_boost_factor(grid, 30.0, 3.0, 5.0)[1])


@pytest.mark.skipif(jax.device_count() < N_DEV,
                    reason=f"needs --xla_force_host_platform_device_count={N_DEV}")
def test_vface_viscosity_factors_match_serial_across_band_cuts():
    from jax.sharding import NamedSharding, PartitionSpec as P
    from legoesm.grids.latlon import create_latlon_geometry
    from legoesm.ocean.dynamics.sharded_ocean_step import build_band_grids
    from legoesm.parallel.latlon_spmd import (
        activate_latlon_spmd_halo, deactivate_latlon_spmd_halo)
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
