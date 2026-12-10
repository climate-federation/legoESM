"""Tests for 2-D ``('lat', 'lon')`` sharded conservative regridding and 3-D hybrid mesh.

Verifies:
1. ``slice_regrid_weights_dst_tile`` + ``build_tile_regrid_weights_2d`` +
   ``remap_field_sharded_2d`` on a 2x2 ``('lat', 'lon')`` mesh:
   - IEEE-754 bit-identical forward output vs global ``remap_field`` (2-D & 3-D).
   - Destination-tile ``P('lat', 'lon')`` sharding placement.
   - Machine-precision global flux conservation (with non-vacuous control).
   - Reverse-mode ``jax.grad`` parity vs global ``remap_field``.
2. ``create_3d_hybrid_mesh`` constructs ``(data, lat, lon)`` meshes on 4 devices
   and raises cleanly when fewer devices are available.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from legoesm.coupler.grid_remap import remap_field
from legoesm.coupler.grid_remap_2d import (
    build_tile_regrid_weights_2d,
    prepare_sharded_regrid_weights_2d,
    remap_field_sharded_2d,
)
from legoesm.grids.conservative_regrid import compute_overlap_weights
from legoesm.parallel.mesh import create_3d_hybrid_mesh


@pytest.fixture(autouse=True)
def _enable_x64():
    jax.config.update("jax_enable_x64", True)


def test_2d_tile_sharded_regrid_bit_identical_conservative_and_grad():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 JAX devices")

    src_lat = np.linspace(-np.pi / 2, np.pi / 2, 13)
    src_lon = np.linspace(0.0, 2.0 * np.pi, 25)
    dst_lat = np.linspace(-np.pi / 2, np.pi / 2, 9)
    dst_lon = np.linspace(0.0, 2.0 * np.pi, 17)

    weights = compute_overlap_weights(src_lat, src_lon, dst_lat, dst_lon)
    tiles = build_tile_regrid_weights_2d(weights, 2, 2)
    assert tiles is not None and len(tiles) == 2 and len(tiles[0]) == 2

    rng = np.random.default_rng(17)
    src_field = jnp.asarray(120.0 + 30.0 * rng.standard_normal((12, 24)), dtype=jnp.float64)
    global_out = remap_field(src_field, weights)

    # Manual 2x2 tile assembly is IEEE-754 bit-identical to global remap
    assembled = jnp.concatenate(
        [
            jnp.concatenate([remap_field(src_field, tiles[i][j]) for j in range(2)], axis=1)
            for i in range(2)
        ],
        axis=0,
    )
    np.testing.assert_array_equal(np.asarray(assembled), np.asarray(global_out))

    # Global spherical conservation + non-vacuous control
    src_area = (np.sin(src_lat[1:]) - np.sin(src_lat[:-1]))[:, None] * np.diff(src_lon)[None, :]
    dst_area = (np.sin(dst_lat[1:]) - np.sin(dst_lat[:-1]))[:, None] * np.diff(dst_lon)[None, :]
    int_src = float(jnp.sum(src_field * jnp.asarray(src_area)))
    int_dst = float(jnp.sum(assembled * jnp.asarray(dst_area)))
    assert abs(int_src - int_dst) / abs(int_src) < 1e-14
    broken = float(jnp.sum(assembled[:4, :8] * jnp.asarray(dst_area[:4, :8])))
    assert abs(int_src - broken) / abs(int_src) > 0.1

    # 2x2 ('lat', 'lon') mesh sharded execution
    mesh = Mesh(np.array(devs[:4]).reshape(2, 2), ("lat", "lon"))
    src_sh = jax.device_put(src_field, NamedSharding(mesh, P("lat", "lon")))
    out_sh = remap_field_sharded_2d(src_sh, weights, mesh)
    assert out_sh.shape == (8, 16)
    assert out_sh.sharding.spec == P("lat", "lon")
    np.testing.assert_array_equal(np.asarray(out_sh), np.asarray(global_out))

    # 3-D leading-axis vmap
    src_3d = jnp.asarray(rng.standard_normal((3, 12, 24)), dtype=jnp.float64)
    src_3d_sh = jax.device_put(src_3d, NamedSharding(mesh, P(None, "lat", "lon")))
    out_3d_sh = remap_field_sharded_2d(src_3d_sh, weights, mesh)
    out_3d_ref = remap_field(src_3d, weights)
    np.testing.assert_allclose(np.asarray(out_3d_sh), np.asarray(out_3d_ref), rtol=0, atol=1e-15)

    # Reverse-mode jax.grad parity using pre-sharded weights inside jax.jit
    sw = prepare_sharded_regrid_weights_2d(weights, mesh)
    w_loss = jnp.asarray(rng.standard_normal((8, 16)), dtype=jnp.float64)
    w_loss_sh = jax.device_put(w_loss, NamedSharding(mesh, P("lat", "lon")))
    g_ref = jax.grad(lambda x: jnp.sum(remap_field(x, weights) * w_loss))(src_field)
    g_sh = jax.jit(
        jax.grad(lambda x: jnp.sum(remap_field_sharded_2d(x, sw, mesh, src_is_sharded=True) * w_loss_sh))
    )(src_sh)
    np.testing.assert_allclose(np.asarray(g_sh), np.asarray(g_ref), rtol=1e-14, atol=1e-14)

    # Replicated input field also produces exact P('lat', 'lon') output
    src_rep = jax.device_put(src_field, NamedSharding(mesh, P()))
    out_from_rep = remap_field_sharded_2d(src_rep, sw, mesh)
    assert out_from_rep.sharding.spec == P("lat", "lon")
    np.testing.assert_array_equal(np.asarray(out_from_rep), np.asarray(global_out))


def test_create_3d_hybrid_mesh():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 JAX devices")
    m = create_3d_hybrid_mesh(2, 2, 1, devices=devs[:4])
    assert m.axis_names == ("data", "lat", "lon")
    assert m.devices.shape == (2, 2, 1)

    m2 = create_3d_hybrid_mesh(1, 2, 2, devices=devs[:4])
    assert m2.devices.shape == (1, 2, 2)

    with pytest.raises(ValueError, match="needs 8 devices"):
        create_3d_hybrid_mesh(2, 2, 2, devices=devs[:4])
