"""2-D ``('lat', 'lon')`` tile-sharded conservative regridding for multi-GPU / TPU pods.

Partitions 2-D destination conservative overlap weights into a ``(p_lat, p_lon)``
tile grid so each device evaluates ``segment_sum`` ONLY on its own
``(lat_tile, lon_tile)`` destination patch without materializing the full global
destination grid, producing a ``P(..., 'lat', 'lon')`` sharded output that is
IEEE-754 bit-identical to global :func:`remap_field` in both forward values and
reverse-mode ``jax.grad``.

For multi-host ``jax.jit`` / ``jax.grad`` paths, call
:func:`prepare_sharded_regrid_weights_2d` once outside the trace and pass the
returned :class:`ShardedRegridWeights2D` into :func:`remap_field_sharded_2d`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.coupler.grid_remap import remap_field
from legoesm.grids.conservative_regrid import (
    ConservativeRegridWeights,
    slice_regrid_weights_dst_tile,
)


@jax.tree_util.register_pytree_node_class
class ShardedRegridWeights2D:
    """Pre-sharded 2-D tile conservative regrid weights (safe as ``jax.jit`` arg).

    Only the three sharded device arrays are pytree children; grid shapes and
    cell counts are static aux_data so passing this object into ``jax.jit``
    never traces integer metadata.
    """

    def __init__(
        self,
        src_idx_sh: jax.Array,
        dst_idx_sh: jax.Array,
        w_sh: jax.Array,
        src_shape: tuple[int, ...],
        tile_dst_shape: tuple[int, int],
        n_dst_cells_tile: int,
    ):
        self.src_idx_sh = src_idx_sh
        self.dst_idx_sh = dst_idx_sh
        self.w_sh = w_sh
        self.src_shape = tuple(int(s) for s in src_shape)
        self.tile_dst_shape = (int(tile_dst_shape[0]), int(tile_dst_shape[1]))
        self.n_dst_cells_tile = int(n_dst_cells_tile)

    def tree_flatten(self):
        return (
            (self.src_idx_sh, self.dst_idx_sh, self.w_sh),
            (self.src_shape, self.tile_dst_shape, self.n_dst_cells_tile),
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        src_idx_sh, dst_idx_sh, w_sh = children
        src_shape, tile_dst_shape, n_dst_cells_tile = aux_data
        return cls(
            src_idx_sh, dst_idx_sh, w_sh,
            src_shape, tile_dst_shape, n_dst_cells_tile,
        )


def build_tile_regrid_weights_2d(
    weights: ConservativeRegridWeights | None,
    n_lat_tiles: int,
    n_lon_tiles: int,
) -> tuple[tuple[ConservativeRegridWeights, ...], ...] | None:
    """Partition 2-D destination ``weights`` into ``(n_lat_tiles, n_lon_tiles)`` equal tiles."""
    if weights is None:
        return None
    n_lt = int(n_lat_tiles)
    n_ln = int(n_lon_tiles)
    if n_lt < 1 or n_ln < 1:
        raise ValueError(
            f"n_lat_tiles and n_lon_tiles must be >= 1, got ({n_lat_tiles!r}, {n_lon_tiles!r})"
        )
    if len(weights.dst_shape) != 2:
        raise ValueError(
            "build_tile_regrid_weights_2d requires 2-D destination weights, got "
            f"dst_shape={weights.dst_shape!r}"
        )
    n_dst_lat, n_dst_lon = int(weights.dst_shape[0]), int(weights.dst_shape[1])
    if n_dst_lat % n_lt != 0 or n_dst_lon % n_ln != 0:
        raise ValueError(
            f"dst_shape ({n_dst_lat}, {n_dst_lon}) must be divisible by "
            f"({n_lt}, {n_ln})"
        )
    r_step = n_dst_lat // n_lt
    c_step = n_dst_lon // n_ln
    return tuple(
        tuple(
            slice_regrid_weights_dst_tile(
                weights,
                ti * r_step,
                (ti + 1) * r_step,
                tj * c_step,
                (tj + 1) * c_step,
            )
            for tj in range(n_ln)
        )
        for ti in range(n_lt)
    )


def prepare_sharded_regrid_weights_2d(
    weights: ConservativeRegridWeights,
    mesh,
) -> ShardedRegridWeights2D:
    """Pre-shard 2-D tile weights onto ``mesh`` outside ``jax.jit`` / ``jax.grad``."""
    if len(mesh.axis_names) != 2:
        raise ValueError(
            "prepare_sharded_regrid_weights_2d requires a 2-D (lat, lon) mesh, "
            f"got axis_names={mesh.axis_names!r}"
        )
    from jax.sharding import NamedSharding, PartitionSpec as P
    from legoesm.parallel.geometry_consistency import addressable_shard_put
    from legoesm.runtime.backend import supports_float64

    lat_ax, lon_ax = mesh.axis_names
    p_lat, p_lon = int(mesh.devices.shape[0]), int(mesh.devices.shape[1])
    tile_weights = build_tile_regrid_weights_2d(weights, p_lat, p_lon)
    assert tile_weights is not None

    tile_dst_shape = tile_weights[0][0].dst_shape
    n_dst_cells_tile = int(tile_weights[0][0].n_dst_cells)
    max_nnz = max(
        1,
        max(
            int(tile_weights[i][j].weights.shape[0])
            for i in range(p_lat)
            for j in range(p_lon)
        ),
    )
    w_dtype = jnp.float64 if supports_float64() else jnp.float32

    src_pad = np.zeros((p_lat, p_lon, max_nnz), dtype=np.int32)
    dst_pad = np.full((p_lat, p_lon, max_nnz), n_dst_cells_tile, dtype=np.int32)
    w_pad = np.zeros((p_lat, p_lon, max_nnz), dtype=np.float64)
    for i in range(p_lat):
        for j in range(p_lon):
            tw = tile_weights[i][j]
            k = int(tw.weights.shape[0])
            if k > 0:
                src_pad[i, j, :k] = np.asarray(tw.src_idx_flat, dtype=np.int32)
                dst_pad[i, j, :k] = np.asarray(tw.dst_idx_flat, dtype=np.int32)
                w_pad[i, j, :k] = np.asarray(tw.weights, dtype=np.float64)

    sh_tile = NamedSharding(mesh, P(lat_ax, lon_ax, None))
    return ShardedRegridWeights2D(
        src_idx_sh=addressable_shard_put(jnp.asarray(src_pad, dtype=jnp.int32), sh_tile),
        dst_idx_sh=addressable_shard_put(jnp.asarray(dst_pad, dtype=jnp.int32), sh_tile),
        w_sh=addressable_shard_put(jnp.asarray(w_pad, dtype=w_dtype), sh_tile),
        src_shape=tuple(weights.src_shape),
        tile_dst_shape=(int(tile_dst_shape[0]), int(tile_dst_shape[1])),
        n_dst_cells_tile=n_dst_cells_tile,
    )


def remap_field_sharded_2d(
    field,
    weights: ConservativeRegridWeights | ShardedRegridWeights2D | None,
    mesh,
    *,
    src_is_sharded: bool | None = None,
):
    """Apply conservative remap on a 2-D ``('lat', 'lon')`` mesh -> ``P(..., 'lat', 'lon')``."""
    if weights is None or mesh is None:
        return remap_field(field, weights)
    if len(mesh.axis_names) != 2:
        raise ValueError(
            "remap_field_sharded_2d requires a 2-D (lat, lon) mesh, got "
            f"axis_names={mesh.axis_names!r}"
        )
    from jax.sharding import NamedSharding, PartitionSpec as P

    lat_ax, lon_ax = mesh.axis_names
    p_lat, p_lon = int(mesh.devices.shape[0]), int(mesh.devices.shape[1])

    if isinstance(weights, ShardedRegridWeights2D):
        sw = weights
    else:
        sw = prepare_sharded_regrid_weights_2d(weights, mesh)

    nd = len(sw.src_shape)
    if tuple(field.shape[-nd:]) != tuple(sw.src_shape):
        raise ValueError(
            f"field trailing shape {field.shape[-nd:]} does not match "
            f"weights.src_shape {sw.src_shape}"
        )

    leading = field.shape[:-nd]
    divisible_2d = (
        nd == 2
        and int(sw.src_shape[0]) % p_lat == 0
        and int(sw.src_shape[1]) % p_lon == 0
    )
    if src_is_sharded is None:
        sh = getattr(field, "sharding", None)
        if isinstance(sh, NamedSharding):
            spec = tuple(sh.spec)
            trailing_spec = spec[-2:] if len(spec) >= 2 else ()
            src_2d_tileable = divisible_2d and trailing_spec == (lat_ax, lon_ax)
        else:
            src_2d_tileable = divisible_2d
    else:
        src_2d_tileable = bool(src_is_sharded) and divisible_2d

    if src_2d_tileable:
        in_field_spec = P(*([None] * len(leading)), lat_ax, lon_ax)
    else:
        in_field_spec = P(*([None] * field.ndim))
    out_spec = P(*([None] * len(leading)), lat_ax, lon_ax)

    def _apply_one_2d(src_2d, s_idx, d_idx, w_loc):
        src_flat = src_2d.reshape(-1)
        contrib = src_flat[s_idx] * w_loc
        seg = jax.ops.segment_sum(
            contrib, d_idx, num_segments=sw.n_dst_cells_tile + 1,
        )[:sw.n_dst_cells_tile]
        return seg.reshape(sw.tile_dst_shape)

    def _tile_body(f_part, s_idx_t, d_idx_t, w_t):
        if src_2d_tileable:
            f_lat = jax.lax.all_gather(
                f_part, lat_ax, axis=len(leading), tiled=True,
            )
            f_full = jax.lax.all_gather(
                f_lat, lon_ax, axis=len(leading) + 1, tiled=True,
            )
        else:
            f_full = f_part
        s_idx = s_idx_t[0, 0]
        d_idx = d_idx_t[0, 0]
        w_loc = w_t[0, 0]
        if len(leading) == 0:
            return _apply_one_2d(f_full, s_idx, d_idx, w_loc)
        flat = f_full.reshape((-1,) + tuple(sw.src_shape))
        out = jax.vmap(_apply_one_2d, in_axes=(0, None, None, None))(
            flat, s_idx, d_idx, w_loc,
        )
        return out.reshape(leading + tuple(sw.tile_dst_shape))

    return jax.shard_map(
        _tile_body,
        mesh=mesh,
        in_specs=(
            in_field_spec,
            P(lat_ax, lon_ax, None),
            P(lat_ax, lon_ax, None),
            P(lat_ax, lon_ax, None),
        ),
        out_specs=out_spec,
        check_vma=False,
    )(field, sw.src_idx_sh, sw.dst_idx_sh, sw.w_sh)
