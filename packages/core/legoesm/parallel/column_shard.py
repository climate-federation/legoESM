"""Horizontal column sharding for per-column physics.

Issue #273 follow-up to the level-parallel cubed-sphere fallback in
``legoesm.parallel.mesh``: level sharding is the *wrong* axis for the
column-wise radiation, convection, and turbulence schemes that drive
the AMIP throughput gap.  Each column is independent of every other
column, so flattening the horizontal axis (face × i × j → flat) and
sharding *that* axis across devices yields embarrassingly-parallel
execution at arbitrary device counts — no face-divisibility
constraint, no inter-device halo exchange for the radiation step.

The helpers in this module are deliberately small:

* ``create_column_mesh(n_devices)`` returns a ``Mesh`` with a single
  ``'col'`` axis.  Works for any positive ``n_devices``.
* ``shard_columns(field, mesh)`` places a column-major array (leading
  axis = column index) with the column axis sharded.
* ``replicate(field, mesh)`` places a scalar-or-config field
  replicated across the mesh.
* ``pad_to_shardable(ncol, n_devices)`` returns ``(padded_ncol,
  pad_amount)`` — JAX sharding requires the axis size to be divisible
  by the device count along that axis, so callers pad the column
  arrays before sharding and slice back to ``ncol`` after gathering.

The dycore stays on whatever cubed-sphere face mesh it was already
using.  Only the per-column physics step is wrapped — radiation
becomes ``shard_columns → vmap-over-cols (already in the column
function) → unshard``, with the heavy compute distributed across
all devices on the node regardless of face-sharding divisibility.

Status: Phase 3 follow-up scaffolding for issue #273.  Operates
independently of the cubed-sphere face mesh; intended caller is
the radiation integration layer (see
``atmosphere.physics.radiation.integration``).  Full driver
integration — radiation step wrapped to call ``shard_columns``
before dispatch and to gather after — is the next step.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


__all__ = (
    "create_column_mesh",
    "shard_columns",
    "shard_columns_axis",
    "replicate",
    "pad_to_shardable",
    "pad_columns_repeat",
    "pad_columns_repeat_axis",
    "unpad_columns",
    "unpad_columns_axis",
)


def create_column_mesh(
    n_devices: int | str = "auto",
    backend: str | None = None,
    devices: Sequence | None = None,
) -> Mesh:
    """Create a single-axis ``Mesh`` for horizontal-column sharding.

    Parameters
    ----------
    n_devices : int or ``"auto"``
        Number of devices.  ``"auto"`` uses all available.
    backend : str or None
        JAX backend.  ``None`` = auto.
    devices : sequence or None
        Optional explicit device list.

    Returns
    -------
    jax.sharding.Mesh
        Single axis ``'col'``.  Suitable for any positive
        ``n_devices`` — there is no divisibility constraint on the
        device count itself; the *array* axis size must be padded
        to a multiple of ``n_devices`` before sharding (see
        ``pad_to_shardable``).
    """
    if devices is not None:
        devices = list(devices)
    elif backend is not None:
        try:
            devices = jax.devices(backend)
        except RuntimeError:
            devices = jax.devices()
    else:
        devices = jax.devices()

    all_count = len(devices)
    if n_devices == "auto":
        n_dev = all_count
    else:
        n_dev = min(int(n_devices), all_count)

    if n_dev < 1:
        raise ValueError(f"n_devices must be >= 1, got {n_dev}")
    selected = devices[:n_dev]
    return Mesh(selected, axis_names=("col",))


def pad_to_shardable(ncol: int, n_devices: int) -> tuple[int, int]:
    """Return ``(padded_ncol, pad_amount)`` such that ``padded_ncol``
    is the smallest multiple of ``n_devices`` that is ``>= ncol``.

    JAX sharding requires axis size divisibility; padding by zero
    values + slicing the result back to ``ncol`` lets a sharded
    per-column physics step run on arbitrary ``(ncol, n_devices)``
    combinations.  The padded entries carry zero physical signal
    and are discarded on gather.
    """
    if n_devices < 1:
        raise ValueError(f"n_devices must be >= 1, got {n_devices}")
    if ncol < 0:
        raise ValueError(f"ncol must be >= 0, got {ncol}")
    rem = ncol % n_devices
    if rem == 0:
        return ncol, 0
    pad = n_devices - rem
    return ncol + pad, pad


def shard_columns(field: jax.Array, mesh: Mesh) -> jax.Array:
    """Place ``field`` with leading axis sharded across ALL axes of ``mesh``
    (the 1-D ``'col'`` mesh, or a dycore's own step mesh such as the FV3 duo
    ``'face'`` / 3-D window mesh, so a compiled step keeps one mesh).

    The leading axis is treated as the column index.  Trailing axes
    (vertical levels, bands, etc.) are replicated on each device.

    The caller is responsible for ensuring ``field.shape[0]`` is divisible
    by ``mesh.size`` — use ``pad_to_shardable`` first if not.
    """
    return shard_columns_axis(field, mesh, axis=0)


def shard_columns_axis(field: jax.Array, mesh: Mesh, axis: int = 0) -> jax.Array:
    """Place ``field`` with ``axis`` sharded across ALL axes of ``mesh`` and
    every other axis replicated (e.g. ``axis=1`` for ``(n_steps, ncol, ...)``
    forcing stacks or ``(n_slots, ncol)`` tape accumulators).

    Safe for both concrete arrays (uses ``multiprocess_safe_device_put``) and
    traced arrays inside ``jax.jit`` (uses ``jax.lax.with_sharding_constraint``).
    """
    from legoesm.parallel.mesh import multiprocess_safe_device_put
    if field.ndim == 0:
        sharding = NamedSharding(mesh, P())
        if isinstance(field, jax.core.Tracer):
            return jax.lax.with_sharding_constraint(field, sharding)
        return multiprocess_safe_device_put(field, sharding)
    if axis < 0 or axis >= field.ndim:
        raise ValueError(
            f"shard_columns_axis: axis={axis} out of range for field with ndim={field.ndim}"
        )
    names = mesh.axis_names
    mesh_ax = names[0] if len(names) == 1 else tuple(names)
    spec = [None] * field.ndim
    spec[axis] = mesh_ax
    sharding = NamedSharding(mesh, P(*spec))
    if isinstance(field, jax.core.Tracer):
        return jax.lax.with_sharding_constraint(field, sharding)
    return multiprocess_safe_device_put(field, sharding)


def replicate(field: jax.Array, mesh: Mesh) -> jax.Array:
    """Place ``field`` replicated across every device in ``mesh``."""
    from legoesm.parallel.mesh import multiprocess_safe_device_put
    return multiprocess_safe_device_put(field, NamedSharding(mesh, P()))


def pad_columns_repeat_axis(tree, ncol: int, n_devices: int, axis: int = 0):
    """Pad array leaves whose ``axis`` has length ``ncol`` to a multiple of
    ``n_devices`` by repeating slice ``ncol - 1`` along ``axis``.

    Returns ``(padded_tree, pad, padded_mask)``; pass ``padded_mask`` to
    :func:`unpad_columns_axis` so unrelated leaves whose original extent along
    ``axis`` equals ``ncol + pad`` are never truncated.
    """
    import jax.numpy as jnp

    if axis < 0:
        raise ValueError(f"pad_columns_repeat_axis requires axis >= 0, got {axis}")
    _padded_ncol, pad = pad_to_shardable(ncol, n_devices)
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    if pad == 0:
        mask = jax.tree_util.tree_unflatten(treedef, [False] * len(leaves))
        return tree, 0, mask
    if ncol < 1:
        raise ValueError(
            f"pad_columns_repeat_axis requires ncol >= 1 when padding is needed; got ncol={ncol}"
        )

    out_leaves = []
    mask_leaves = []
    for x in leaves:
        is_col = (
            hasattr(x, "shape")
            and getattr(x, "ndim", 0) > axis
            and int(x.shape[axis]) == ncol
        )
        if is_col:
            last_slice = jax.lax.slice_in_dim(x, ncol - 1, ncol, axis=axis)
            tail = jnp.repeat(last_slice, pad, axis=axis)
            out_leaves.append(jnp.concatenate([x, tail], axis=axis))
            mask_leaves.append(True)
        else:
            out_leaves.append(x)
            mask_leaves.append(False)

    return (
        jax.tree_util.tree_unflatten(treedef, out_leaves),
        pad,
        jax.tree_util.tree_unflatten(treedef, mask_leaves),
    )


def pad_columns_repeat(tree, ncol: int, n_devices: int):
    """Pad leading-``ncol`` array leaves to a multiple of ``n_devices`` by
    repeating the last real column (``ncol - 1``).  Axis-0 specialization of
    :func:`pad_columns_repeat_axis`."""
    return pad_columns_repeat_axis(tree, ncol, n_devices, axis=0)


def unpad_columns_axis(tree, ncol: int, pad: int, padded_mask=None, axis: int = 0):
    """Inverse of :func:`pad_columns_repeat_axis`: strip ``pad`` trailing
    entries along ``axis`` on leaves marked ``True`` in ``padded_mask``."""
    if axis < 0:
        raise ValueError(f"unpad_columns_axis requires axis >= 0, got {axis}")
    if pad < 0:
        raise ValueError(f"unpad_columns_axis requires pad >= 0, got {pad}")
    if pad == 0:
        return tree
    if padded_mask is None:
        raise ValueError(
            "unpad_columns_axis requires padded_mask (from pad_columns_repeat_axis) "
            "whenever pad > 0"
        )
    expected = ncol + pad

    return jax.tree_util.tree_map(
        lambda x, was_padded: (
            jax.lax.slice_in_dim(x, 0, ncol, axis=axis)
            if (
                was_padded
                and hasattr(x, "shape")
                and getattr(x, "ndim", 0) > axis
                and int(x.shape[axis]) == expected
            )
            else x
        ),
        tree,
        padded_mask,
    )


def unpad_columns(tree, ncol: int, pad: int, padded_mask=None):
    """Inverse of :func:`pad_columns_repeat`: strip ``pad`` trailing rows.
    Axis-0 specialization of :func:`unpad_columns_axis`."""
    return unpad_columns_axis(tree, ncol, pad, padded_mask=padded_mask, axis=0)
