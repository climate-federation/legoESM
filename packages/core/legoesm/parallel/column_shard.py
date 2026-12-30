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
* ``on_each_device(fn, mesh, axes, out_axes)`` runs ``fn`` on every device
  with its own columns and its own loops.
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
    "on_each_device",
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


def on_each_device(fn, mesh: Mesh, axes, out_axes):
    """``fn`` compiled so that every device of ``mesh`` runs it on its own columns.

    ``axes`` is the tuple of ``fn``'s arguments (trees of arrays), or a prefix of
    that tree, with the axis of the columns in every leaf and -1 for what all
    devices share; ``out_axes`` is the same for the result, where a shared leaf
    must come out equal on every device.

    Under a plain ``jit`` with sharded arrays one loop serves all devices, so
    each pass of a solver waits for the slowest column of all.  Here every
    device loops for itself, and they meet at the end of ``fn``.

    The arguments are laid out before the call, and their number types fixed:
    ``jit`` would compile once more when a result comes back as an argument,
    laid out already and never of a weak type.
    """
    from legoesm.parallel.shard_map_compat import shard_map
    name, = mesh.axis_names
    specs = lambda tree: jax.tree.map(lambda axis: P(*(None,) * axis, name) if axis >= 0 else P(), tree)  # noqa: E731
    layout = jax.tree.map(lambda axis: NamedSharding(mesh, specs(axis)), axes)
    # check_vma off: loops start from shared zeros and end with columns of their own
    run = jax.jit(shard_map(fn, mesh=mesh, in_specs=specs(axes), out_specs=specs(out_axes), check_vma=False))
    fixed = lambda a: jax.numpy.asarray(a, a.dtype) if getattr(a, "weak_type", False) else a  # noqa: E731
    return lambda *args: run(*jax.device_put(jax.tree.map(fixed, args), layout))
