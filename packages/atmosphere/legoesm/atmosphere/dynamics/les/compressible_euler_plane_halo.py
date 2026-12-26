"""Slow tendency of the plane NH dycore on one rank's slab.

:func:`plane_compressible_euler_slow_tendencies_halo` pads the slab with one
packed halo exchange, runs the serial
:func:`compressible_euler_plane.plane_compressible_euler_slow_tendencies` on it
and drops the ring. There is one implementation of the physics, so ranks and
the single process cannot drift apart; ``SLAB_HALO`` covers the widest stencil,
and what the periodic rolls wrap wrongly at the edge of the padded slab stays
inside the dropped ring.

``mpi4jax`` exchanges trace under ``jax.jit`` on Linux/MPICH;
``PlaneCompressibleEulerModel.step_halo`` jits the whole step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    CompressibleEulerConfig,
)
from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
    horizontal_advection_halo_width,
    padded_plane_grid,
    plane_compressible_euler_slow_tendencies,
)
from legoesm.core.state import (
    PlaneNonHydrostaticState,
    PlaneNonHydrostaticTendencies,
)
from legoesm.grids.plane import PlaneGrid
from legoesm.grids.vertical import HeightCoordinate, TerrainMetric
from legoesm.parallel.plane_mpi import (
    PlanePencilLayout,
    packed_exchange_halo_plane_yxz,
)

#: Ring around the slab [cells]: WENO5 momentum faces (3) and the average of
#: what they dissipate to the cell centres (1).
SLAB_HALO = 4


def precompute_coriolis_halo(
    grid: PlaneGrid, layout: PlanePencilLayout,
) -> jax.Array:
    """``grid.f_y`` with its ``SLAB_HALO`` ring, ``(ny, nx, 1)``. Static:
    compute once and pass as ``f_pad_cached`` to save one MPI round per call.
    """
    f_pad, = packed_exchange_halo_plane_yxz(
        grid.f_y[:, :, None], layout=layout._replace(halo=SLAB_HALO))
    return f_pad


def _global_hmean_plane(f_int: jax.Array, layout: PlanePencilLayout):
    """Global horizontal mean of an interior ``(ny, nx, nlev)`` field.

    Returns a ``(1, 1, nlev)`` profile that broadcasts against the
    interior field.  Used for the moist-buoyancy perturbation
    (:func:`moisture_buoyancy_w_half`) which subtracts the SAM ``qv0``
    base state = horizontal mean.

    ``n_ranks == 1`` takes the LOCAL ``jnp.sum`` path (no MPI stack
    required, so single-process pytest works and the result is bit-
    identical to the serial ``jnp.mean``); ``n_ranks > 1`` allreduces the
    rank-local sum via the AD-safe ``global_sum_mpi`` (full VJP) so the
    mean is the true global domain mean.  The Python branch on the static
    ``layout.n_ranks`` is a compile-time constant (no traced control flow).
    """
    local_sum = jnp.sum(f_int, axis=(0, 1))                     # (nlev,)
    n_global = layout.ny_global * layout.nx_global
    if layout.n_ranks > 1:
        from legoesm.parallel.reductions import global_sum_mpi
        total = global_sum_mpi(local_sum)
    else:
        total = local_sum
    return (total / n_global)[None, None, :]


def _require_single_rank_closure(closure: str) -> None:
    """Raise if ``closure`` is a single-rank-only SGS closure on a halo path.

    Vreman and AMD use A-grid centred (roll-±1) gradients that would need a
    halo-2 stencil; like the dynamic Smagorinsky closure they are untested on
    several ranks.  Called at ENTRY, before any halo exchange.
    """
    if closure in ("vreman", "amd"):
        raise NotImplementedError(
            f"turbulence_closure={closure!r} is single-rank only (no MPI-halo "
            "kernel; the dynamic closures are likewise serial-only). Run on one "
            "rank, or use turbulence_closure='smagorinsky' under MPI.")


def plane_compressible_euler_slow_tendencies_halo(
    state: PlaneNonHydrostaticState,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
    config: CompressibleEulerConfig,
    layout: PlanePencilLayout,
    f_pad_cached: jax.Array | None = None,
    conservative_tracers: bool = False,
) -> PlaneNonHydrostaticTendencies:
    """:func:`plane_compressible_euler_slow_tendencies` of the global plane on
    this rank's slab: rank-local state in, rank-local tendencies out, one
    packed MPI round (and one for ``f_y`` unless ``f_pad_cached``, from
    :func:`precompute_coriolis_halo`, is given).

    ``layout.halo`` is the ring of the acoustic loop and the tracer stage; it
    must cover the advection stencil (:func:`horizontal_advection_halo_width`).
    """
    closure = getattr(config, "turbulence_closure", "smagorinsky")
    _require_single_rank_closure(closure)
    # The dynamic (Germano / LASD) C_s(z) averages over the plane, which a
    # rank cannot do alone.
    if (closure == "smagorinsky" and config.smagorinsky_cs > 0.0
            and getattr(config, "smagorinsky_dynamic", False)):
        raise NotImplementedError(
            "smagorinsky_dynamic=True is single-rank only (its C_s needs "
            "averages over the global plane).")
    needed = horizontal_advection_halo_width(config)
    if layout.halo < needed:
        raise ValueError(
            f"horizontal_advection_scheme={config.horizontal_advection_scheme!r}"
            " / horizontal_momentum_advection_scheme="
            f"{config.horizontal_momentum_advection_scheme!r} require "
            f"layout.halo >= {needed}; got halo={layout.halo}. Construct the "
            "layout with make_plane_pencil_layout(..., "
            "halo=horizontal_advection_halo_width(config)).")
    h = SLAB_HALO
    if layout.n_ranks > 1 and min(layout.ny_local, layout.nx_local) < h:
        raise ValueError(
            f"a rank needs at least {h} cells each way, got "
            f"{layout.ny_local} x {layout.nx_local}: use fewer ranks.")
    if config.use_coriolis and f_pad_cached is None:
        f_pad_cached = precompute_coriolis_halo(grid, layout)

    # One message round: every field side by side along the vertical axis.
    names = ("u", "v", "w", "theta_prime", "rho_prime", "tracers")
    fields = [getattr(state, n).data for n in names]
    lead = fields[0].shape[:2]
    flat = [f.reshape(lead + (-1,)) for f in fields]
    padded, = packed_exchange_halo_plane_yxz(
        jnp.concatenate(flat, axis=-1), layout=layout._replace(halo=h))
    ends = [0]
    for f in flat:
        ends.append(ends[-1] + f.shape[-1])
    slab = state._replace(**{
        n: getattr(state, n).replace(data=padded[..., a:b].reshape(
            padded.shape[:2] + f.shape[2:]).astype(f.dtype))
        for n, f, a, b in zip(names, fields, ends, ends[1:])})
    pgrid = padded_plane_grid(grid, h)
    if config.use_coriolis:
        pgrid = pgrid._replace(f_y=f_pad_cached[..., 0])

    def crop(a):
        return a[h:-h, h:-h]

    tend = plane_compressible_euler_slow_tendencies(
        slab, pgrid, height_coord,
        # flat terrain (asserted by the model): any ring of J = 1 will do
        terrain_metric._replace(jacobian=jnp.pad(
            terrain_metric.jacobian, h, mode="wrap")),
        config, conservative_tracers=conservative_tracers,
        horizontal_mean=lambda f: _global_hmean_plane(crop(f), layout))
    phis = tend.dphis_dt               # static surface: no tendency
    return jax.tree.map(crop, tend._replace(dphis_dt=None))._replace(
        dphis_dt=phis.replace(data=jnp.zeros_like(state.phis.data)))
