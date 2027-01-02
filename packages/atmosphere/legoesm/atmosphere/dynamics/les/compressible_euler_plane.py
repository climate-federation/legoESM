"""Doubly-periodic plane non-hydrostatic compressible Euler — building blocks.

Staged-not-integrated (CRM rollout, PR2a):

* PR2a (this file) ships the *building blocks* needed by the future
  plane non-hydrostatic dycore: vertical-last operator wrappers around
  the PR1 plane stencils, a flat terrain-metric constructor, the
  dry-mass integral, and a uniform-additive mass fixer. None of these
  are wired into any factory dispatch.
* PR2b will add the full ``PlaneCompressibleEulerModel`` class, slow
  tendency, ``plane_acoustic_substeps`` (a thin wrapper around the
  shared :func:`compressible_euler.acoustic_column_kernel`), and the
  dry-validation harness (rising thermal + Straka).

State convention
----------------
All plane prognostic arrays are vertical-LAST (matches
:class:`legoesm.core.state.PlaneNonHydrostaticState` and the existing
cubed-sphere / MPAS convention) so that the shared acoustic column
kernel slices the same axis. PR1 plane operators in
:mod:`legoesm.atmosphere.dynamics.les.plane_operators` expect
``(..., ny, nx)`` (vertical-trailing-horizontal). The vlast wrappers
here use :func:`jax.numpy.moveaxis` to bridge the two conventions
without modifying PR1 operators.

Field unwrap policy
-------------------
The dycore exchanges :class:`legoesm.core.field.Field` objects with
its caller through :class:`PlaneNonHydrostaticState`. Inside this
module, helpers operate on raw ``jax.Array`` data (via ``Field.data``)
and the public entry points wrap the result back into ``Field``
objects via ``.replace(data=...)`` so metadata (units, dims,
staggering) is preserved. No public helper here returns a bare array.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from legoesm.core.conservation import apply_packed_option_positivity

from legoesm.atmosphere.dynamics.les import plane_operators as _plane_ops
from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    CompressibleEulerConfig,
    acoustic_column_kernel,
    compute_exner_perturbation,
    flux_form_si_bands,
    interface_mean,
    semi_implicit_acoustic_column_kernel,
)
from legoesm.atmosphere.dynamics.shared.cfl_diagnostic import acoustic_substep_courant
from legoesm.core.sponge import sponge_profile, w_sponge_rate, w_sponge_step
from legoesm.atmosphere.physics.thermodynamics import sanitize_theta_rho
from legoesm.atmosphere.physics.turbulence.lasd_core import lasd_cs2 as _lasd_cs2
from legoesm.atmosphere.physics.turbulence.lasd_core import safe_sqrt_strain
from legoesm.atmosphere.physics.turbulence.vreman import (
    VREMAN_BBETA_GUARD_WIDTH, vreman_nu_t as _vreman_nu_t_core)
from legoesm.atmosphere.physics.turbulence.amd import (
    AMD_DENOM_FLOOR_WIDTH, AMD_FLOOR_WIDTH, amd_nu_t as _amd_nu_t_core)
from legoesm.core.conservation import CONDENSATE_SLOTS
from legoesm.core.field import Field
from legoesm.core.precision import round_to
from legoesm.core.state import (
    PlaneNonHydrostaticState,
    PlaneNonHydrostaticTendencies,
)
from legoesm.grids.plane import PlaneGrid
from legoesm.grids.vertical import HeightCoordinate, TerrainMetric
from legoesm.timestepping.split_explicit import (
    SplitExplicitConfig,
    TracerMassHooks,
    split_explicit_step,
)
from legoesm.timestepping.integration import (
    refuse_unthreaded_stateful_physics,
)


# --------------------------------------------------------------------- #
# Vertical-last operator wrappers                                       #
# --------------------------------------------------------------------- #


def _move_vertical_to_front(field_yxz: jax.Array) -> jax.Array:
    """``(ny, nx, nlev) -> (nlev, ny, nx)`` view for a PR1 operator call."""
    return jnp.moveaxis(field_yxz, -1, 0)


def _move_vertical_to_back(field_zyx: jax.Array) -> jax.Array:
    """``(nlev, ny, nx) -> (ny, nx, nlev)`` inverse of
    :func:`_move_vertical_to_front`."""
    return jnp.moveaxis(field_zyx, 0, -1)


def _check_vlast_horizontal_shape(arr: jax.Array, grid: PlaneGrid, name: str) -> None:
    """Validate ``ndim >= 3`` and leading ``(ny, nx)`` axes matching ``plane_operators``."""
    if arr.ndim < 3:
        raise ValueError(
            f"{name} must have ndim >= 3 (ny, nx, ...); got ndim={arr.ndim}, "
            f"shape={arr.shape}"
        )
    if arr.shape[:2] != (grid.ny, grid.nx):
        raise ValueError(
            f"{name} leading axes must be (ny={grid.ny}, nx={grid.nx}); "
            f"got shape {arr.shape}"
        )


def grad_x_vlast(phi_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """``grad_x`` on a vertical-last ``(ny, nx, nlev)`` scalar."""
    _check_vlast_horizontal_shape(phi_yxz, grid, "phi")
    return (phi_yxz - jnp.roll(phi_yxz, 1, axis=1)) / grid.dx


def grad_y_vlast(phi_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """``grad_y`` on a vertical-last scalar."""
    _check_vlast_horizontal_shape(phi_yxz, grid, "phi")
    return (phi_yxz - jnp.roll(phi_yxz, 1, axis=0)) / grid.dy


def divergence_vlast(
    u_yxz: jax.Array, v_yxz: jax.Array, grid: PlaneGrid
) -> jax.Array:
    """``divergence`` of an Arakawa-C face vector field, vertical-last."""
    _check_vlast_horizontal_shape(u_yxz, grid, "u")
    _check_vlast_horizontal_shape(v_yxz, grid, "v")
    if u_yxz.shape != v_yxz.shape:
        raise ValueError(
            f"u and v must have equal shape; got {u_yxz.shape} and {v_yxz.shape}"
        )
    du_dx = (jnp.roll(u_yxz, -1, axis=1) - u_yxz) / grid.dx
    dv_dy = (jnp.roll(v_yxz, -1, axis=0) - v_yxz) / grid.dy
    return du_dx + dv_dy


def curl_vlast(
    u_yxz: jax.Array, v_yxz: jax.Array, grid: PlaneGrid
) -> jax.Array:
    """``curl`` at SW corners, vertical-last."""
    _check_vlast_horizontal_shape(u_yxz, grid, "u")
    _check_vlast_horizontal_shape(v_yxz, grid, "v")
    if u_yxz.shape != v_yxz.shape:
        raise ValueError(
            f"u and v must have equal shape; got {u_yxz.shape} and {v_yxz.shape}"
        )
    dv_dx = (v_yxz - jnp.roll(v_yxz, 1, axis=1)) / grid.dx
    du_dy = (u_yxz - jnp.roll(u_yxz, 1, axis=0)) / grid.dy
    return dv_dx - du_dy


def laplacian_vlast(phi_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """5-point scalar Laplacian, vertical-last."""
    _check_vlast_horizontal_shape(phi_yxz, grid, "phi")
    return _plane_ops.horizontal_laplacian(
        phi_yxz, grid.dx, grid.dy, x_axis=1, y_axis=0,
    )


# --------------------------------------------------------------------- #
# Two-point centered face/cell interpolations (vertical-last).          #
# Re-added after main merge dropped them; required by                   #
# plane_compressible_euler_slow_tendencies (non-halo path).             #
# Periodic in both horizontal axes (jnp.roll wrap).                     #
# --------------------------------------------------------------------- #


def interp_cell_to_xface_vlast(phi_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """Cell-centre → x-face: average phi[i,j] with phi[i-1,j] (axis=1)."""
    return 0.5 * (phi_yxz + jnp.roll(phi_yxz, 1, axis=1))


def interp_cell_to_yface_vlast(phi_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """Cell-centre → y-face: average phi[i,j] with phi[i,j-1] (axis=0)."""
    return 0.5 * (phi_yxz + jnp.roll(phi_yxz, 1, axis=0))


def interp_xface_to_cell_vlast(u_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """x-face → cell-centre: average u[i,j] with u[i+1,j]."""
    return 0.5 * (u_yxz + jnp.roll(u_yxz, -1, axis=1))


def interp_yface_to_cell_vlast(v_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """y-face → cell-centre: average v[i,j] with v[i,j+1]."""
    return 0.5 * (v_yxz + jnp.roll(v_yxz, -1, axis=0))


def interp_yface_to_xface_vlast(v_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """y-face → x-face (4-point corner average)."""
    v_cell = interp_yface_to_cell_vlast(v_yxz, grid)
    return interp_cell_to_xface_vlast(v_cell, grid)


def interp_xface_to_yface_vlast(u_yxz: jax.Array, grid: PlaneGrid) -> jax.Array:
    """x-face → y-face (4-point corner average)."""
    u_cell = interp_xface_to_cell_vlast(u_yxz, grid)
    return interp_cell_to_yface_vlast(u_cell, grid)


# --------------------------------------------------------------------- #
# Flat terrain metric for a plane                                       #
# --------------------------------------------------------------------- #


def make_flat_plane_terrain_metric(
    grid: PlaneGrid, height_coord: HeightCoordinate
) -> TerrainMetric:
    """Construct a ``TerrainMetric`` for a flat-surface plane.

    On a flat plane the surface elevation ``z_s`` is zero, so the
    Jacobian ``J = (H - z_s) / H`` is identically ``1`` and the
    physical-z arrays equal the z-star arrays at every horizontal
    cell.

    Parameters
    ----------
    grid : PlaneGrid
        Provides ``ny``, ``nx``, ``area_T.dtype``.
    height_coord : HeightCoordinate
        Supplies ``z_full``, ``z_half``, ``n_levels``.

    Returns
    -------
    TerrainMetric
        ``z_s = 0``, ``jacobian = 1`` (shape ``(ny, nx)``), and
        broadcast 3D arrays at full and half levels.
    """
    dtype = grid.area_T.dtype
    z_s = jnp.zeros((grid.ny, grid.nx), dtype=dtype)
    jacobian = jnp.ones((grid.ny, grid.nx), dtype=dtype)
    z_full_3d = (
        jnp.ones((grid.ny, grid.nx, 1), dtype=dtype)
        * height_coord.z_full.astype(dtype)
    )
    z_half_3d = (
        jnp.ones((grid.ny, grid.nx, 1), dtype=dtype)
        * height_coord.z_half.astype(dtype)
    )
    return TerrainMetric(
        z_s=z_s,
        jacobian=jacobian,
        z_full_3d=z_full_3d,
        z_half_3d=z_half_3d,
    )


def _assert_flat_terrain(
    terrain_metric: TerrainMetric, tol: float = 1.0e-10
) -> None:
    """Raise ``ValueError`` if ``terrain_metric`` is not flat.

    Host-only check: converts the Jacobian to a NumPy scalar so the
    boolean test happens on the host, never under JIT tracing. PR2a
    only supports flat terrain on the plane; sloped terrain support
    lands in a follow-up PR together with the metric-consistent mass
    integral.
    """
    import numpy as np
    j = np.asarray(terrain_metric.jacobian)
    z_s = np.asarray(terrain_metric.z_s)
    if not np.allclose(j, 1.0, atol=tol):
        raise ValueError(
            "Plane PR2a requires flat terrain (Jacobian == 1 everywhere); "
            f"got max|J - 1| = {float(np.max(np.abs(j - 1.0)))}"
        )
    if not np.allclose(z_s, 0.0, atol=tol):
        raise ValueError(
            "Plane PR2a requires flat terrain (z_s == 0 everywhere); "
            f"got max|z_s| = {float(np.max(np.abs(z_s)))}"
        )


# --------------------------------------------------------------------- #
# Dry-air mass integral + uniform-additive mass fixer                   #
# --------------------------------------------------------------------- #


def _plane_horizontal_weight(
    grid: PlaneGrid,
    terrain_metric: TerrainMetric,
) -> jax.Array:
    """Shared fixer weight ``(J * area_T)[:, :, None]`` of shape
    ``(ny, nx, 1)``.

    Single source of the mass-fixer weight expression so every mass
    integral below multiplies bit-identical factors in the same order.
    """
    return (terrain_metric.jacobian * grid.area_T)[:, :, None]


def _plane_weighted_mass_sum(
    rho_like: jax.Array,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
) -> jax.Array:
    """``sum(rho_like * J * area_T * dz)`` — the mass-fixer integral.

    ``rho_like`` broadcasts against ``(ny, nx, 1)``; either ``(nlev,)``
    (a reference profile) or ``(ny, nx, nlev)`` (a density field).
    The products associate left-to-right (``(rho_like * w_h) * dz``)
    and the final ``jnp.sum`` reduces one ``(ny, nx, nlev)`` array, so
    every caller — :func:`compute_dry_mass_plane`,
    :func:`_plane_background_mass`, and the anomaly sum in
    :func:`fix_mass_nonhydrostatic_plane` — accumulates in exactly the
    same order. The mass fixer's rest-state bit-exactness relies on
    this shared op order (see :func:`_plane_background_mass`).
    """
    weight_horizontal = _plane_horizontal_weight(grid, terrain_metric)
    return jnp.sum(rho_like * weight_horizontal * height_coord.dz)


def compute_dry_mass_plane(
    state: PlaneNonHydrostaticState,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
) -> jax.Array:
    """Discrete dry-air mass on the plane.

    ``M = sum_{j,i,k} (rho_ref[k] + rho_prime[j,i,k]) * J[j,i] *
    area_T[j,i] * dz[k]``

    The terrain Jacobian ``J`` is uniformly ``1`` for a flat plane,
    but the formula is written generically so the mass fixer remains
    correct when sloped terrain support is added in a future PR.

    Parameters
    ----------
    state : PlaneNonHydrostaticState
        Provides ``rho_prime.data`` of shape ``(ny, nx, nlev)``.
    grid : PlaneGrid
        Provides ``area_T`` of shape ``(ny, nx)``.
    height_coord : HeightCoordinate
        Provides ``rho_ref`` of shape ``(nlev,)`` and ``dz`` of shape
        ``(nlev,)``.
    terrain_metric : TerrainMetric
        Provides ``jacobian`` of shape ``(ny, nx)``.

    Returns
    -------
    jax.Array
        Scalar total dry-air mass in the natural model units
        (``rho`` * ``area`` * ``dz``).
    """
    rho_p = state.rho_prime.data
    rho_total = height_coord.rho_ref + rho_p   # broadcast (nlev,) → (ny,nx,nlev)
    return _plane_weighted_mass_sum(
        rho_total, grid, height_coord, terrain_metric,
    )


def _plane_volume_weight(
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
) -> jax.Array:
    """Total weighted volume ``sum(J * area_T * dz)`` used by the fixer."""
    weight_horizontal = _plane_horizontal_weight(grid, terrain_metric)
    return jnp.sum(weight_horizontal * height_coord.dz)


def _plane_background_mass(
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
) -> jax.Array:
    """State-independent part of :func:`compute_dry_mass_plane`:
    ``sum(rho_ref * J * area_T * dz)``.

    Bit-match invariant: this must equal
    ``compute_dry_mass_plane(state, ...)`` BIT-EXACTLY when
    ``state.rho_prime`` is identically zero and both are evaluated
    eagerly. That holds because ``rho_ref + 0.0 == rho_ref`` exactly
    and both route through the SAME :func:`_plane_weighted_mass_sum`
    (same broadcast shapes, same left-to-right association, same
    final ``jnp.sum`` over ``(ny, nx, nlev)``, same cached
    executable). The mass fixer's rest-state exactness
    (``test_one_step_at_rest_with_mass_fixer``) relies on it.
    """
    return _plane_weighted_mass_sum(
        height_coord.rho_ref, grid, height_coord, terrain_metric,
    )


def _cast_like(tree, like):
    """Cast each array leaf of ``tree`` to the dtype of the matching leaf of ``like``."""
    return jax.tree.map(
        lambda a, b: a if a.dtype == b.dtype else a.astype(b.dtype), tree, like)


def _to_fp64(tree):
    """Float leaves of ``tree`` in fp64 (mixed-precision mode needs x64 on)."""
    return jax.tree.map(
        lambda a: a.astype(jnp.float64)
        if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating) else a, tree)


def _acoustic_fp64(acoustic_update_fn):
    """Mixed precision: acoustic substeps on fp64 copies of the state and slow
    tendency, result stored back in the state's dtypes. fp32 acoustics miss the
    1 h RCEMIP1 acceptance (w 4.6e-3, rho' 1.7e-4 vs fp64); fp64 passes."""
    def wrapped(state, slow_tend, *rest, **kw):
        out = acoustic_update_fn(
            _to_fp64(state), _to_fp64(slow_tend), *rest, **_to_fp64(kw))
        if isinstance(out, PlaneNonHydrostaticState):
            return _cast_like(out, state)
        # (state, (Fx, Fy)): the time-integrated mass fluxes stay fp64, they
        # carry the tracers in the conservative stage update.
        return _cast_like(out[0], state), out[1]
    return wrapped


def _fix_mass_fp64(fixer):
    """Run a dry-mass fixer on fp64 copies of the state and target; return the
    state in its own storage dtypes. The global sums are the fp32 weak point:
    an fp32 total carries ~1e-6 relative error, re-injected every step."""
    def wrapped(state, target, *rest, **kw):
        # geometry too, so the volume and background sums accumulate in fp64
        return _cast_like(fixer(_to_fp64(state), _to_fp64(target),
                                *_to_fp64(rest), **kw), state)
    return wrapped


def fix_mass_nonhydrostatic_plane(
    state: PlaneNonHydrostaticState,
    target_mass: jax.Array,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
    background_mass: jax.Array | None = None,
) -> PlaneNonHydrostaticState:
    """Restore dry mass to ``target_mass`` via a uniform additive
    correction to ``rho_prime``.

    The correction is computed in ANOMALY form, cancelling the
    state-independent background integral ``B = sum(rho_ref * J *
    area_T * dz)`` analytically instead of numerically:

        delta = ((target_mass - B) - sum(rho' * J * area_T * dz))
                / sum(J * area_T * dz)
        rho_prime' = rho_prime + delta

    This is algebraically identical to the naive
    ``(target_mass - current_mass) / V`` (``current_mass = B +
    anomaly``) but avoids subtracting two ~1e11-scale totals whose
    true difference is near zero. The naive form is NOT exact at rest:
    the traced ``current_mass`` reduce gets fused into the step graph
    by XLA and can land 1 ulp away from the eagerly computed
    ``target_mass``, injecting a spurious ``ulp(M)/V`` (~1e-16 kg/m³)
    uniform shift into a bit-zero ``rho_prime`` every step (caught by
    ``test_one_step_at_rest_with_mass_fixer``). In anomaly form the
    only traced reduction sums ``rho' * w`` — exactly zero in any
    fusion/reduction order when ``rho'`` is bit-zero — while
    ``target_mass - B`` subtracts two eagerly computed scalars that
    are bit-identical at rest (see :func:`_plane_background_mass`).
    For ``B/2 <= target_mass <= 2B`` (always, since |rho'| << rho_ref)
    the subtraction is exact by Sterbenz's lemma, so the anomaly form
    is also strictly more accurate off rest. This refines the MPAS
    pattern in
    :func:`compressible_euler_mpas.fix_mass_nonhydrostatic_mpas`.

    ``background_mass`` lets the caller pass an EAGERLY precomputed
    ``B`` (``PlaneCompressibleEulerModel`` computes it once in
    ``__init__`` and threads it through ``_step_jit``). This matters
    under ``jax.jit``: omnistaging stages even the all-constant
    ``B`` reduce into the graph, and XLA's constant folding
    (HloEvaluator) can accumulate in a different order than the eager
    executable — measured 6 ulps of ``M`` on the 4x4x6 rest test —
    reintroducing a spurious shift. An eagerly computed ``B`` is
    embedded as a literal constant with its bits preserved. When
    ``background_mass`` is ``None`` (eager utility callers, e.g. the
    single-rank MPI short-circuit and unit tests), it is computed
    inline, which is bit-safe outside a trace.

    Sign convention: mass deficit (``current < target``) gives
    ``delta > 0`` → ``rho'`` increases → mass increases by
    ``delta * V = target - current``; the budget closes exactly.

    Differentiability
    -----------------
    The fixer is a pure additive correction with no ``jnp.where`` /
    clip / branch, so ``jax.grad`` flows through cleanly. The anomaly
    sum carries the same linear dependence on ``rho_prime`` as the
    total-mass form (``d delta / d rho'[j,i,k] = -J*area_T*dz/V``),
    so gradients are unchanged.

    Parameters
    ----------
    state : PlaneNonHydrostaticState
        State whose ``rho_prime`` is to be corrected.
    target_mass : jax.Array
        Scalar target total dry-air mass.
    grid, height_coord, terrain_metric : as in
        :func:`compute_dry_mass_plane`.

    Returns
    -------
    PlaneNonHydrostaticState
        Same state with ``rho_prime`` shifted by ``delta`` everywhere.
    """
    # Static feature-gate style Python branch on a non-traced value
    # (background_mass is either None or a concrete array — never a
    # tracer in any caller).
    if background_mass is None:
        background_mass = _plane_background_mass(
            grid, height_coord, terrain_metric,
        )
    anomaly = _plane_weighted_mass_sum(
        state.rho_prime.data, grid, height_coord, terrain_metric,
    )
    weighted_volume = _plane_volume_weight(grid, height_coord, terrain_metric)
    delta = ((target_mass - background_mass) - anomaly) / weighted_volume
    rho_p_new = state.rho_prime.data + delta
    return PlaneNonHydrostaticState(
        u=state.u,
        v=state.v,
        w=state.w,
        theta_prime=state.theta_prime,
        rho_prime=state.rho_prime.replace(data=rho_p_new),
        phis=state.phis,
        tracers=state.tracers,
    )


# --------------------------------------------------------------------- #
# Convenience: rest state on the plane                                  #
# --------------------------------------------------------------------- #


def make_rest_state(
    grid: PlaneGrid, height_coord: HeightCoordinate, dtype=None
) -> PlaneNonHydrostaticState:
    """Build a hydrostatically balanced rest state on the plane.

    All perturbations and velocities are zero. Useful as the starting
    point for rest-state preservation tests in PR2a and as the
    background state for benchmark initial conditions in PR2b.
    """
    if dtype is None:
        dtype = grid.area_T.dtype
    ny, nx = grid.ny, grid.nx
    nlev = height_coord.n_levels
    zeros_3d = jnp.zeros((ny, nx, nlev), dtype=dtype)
    zeros_w = jnp.zeros((ny, nx, nlev + 1), dtype=dtype)
    zeros_2d = jnp.zeros((ny, nx), dtype=dtype)
    zeros_tracers = jnp.zeros((ny, nx, nlev, 0), dtype=dtype)
    return PlaneNonHydrostaticState(
        u=Field(zeros_3d, name="u", dims=("y", "x", "z"), units="m/s",
                staggering="edge"),
        v=Field(zeros_3d, name="v", dims=("y", "x", "z"), units="m/s",
                staggering="edge"),
        w=Field(zeros_w, name="w", dims=("y", "x", "z_half"),
                units="m/s", staggering="cell"),
        theta_prime=Field(
            zeros_3d, name="theta_prime", dims=("y", "x", "z"),
            units="K", staggering="cell",
        ),
        rho_prime=Field(
            zeros_3d, name="rho_prime", dims=("y", "x", "z"),
            units="kg/m^3", staggering="cell",
        ),
        phis=Field(zeros_2d, name="phis", dims=("y", "x"),
                   units="m^2/s^2", staggering="cell"),
        tracers=Field(
            zeros_tracers, name="tracers",
            dims=("y", "x", "z", "tracer"), units="kg/kg",
            staggering="cell",
        ),
    )


# --------------------------------------------------------------------- #
# Horizontal advection scheme registry — single source of truth for     #
# valid scheme names + their halo-width requirements. iter-186 added    #
# this map after Codex flagged that --use-dd + --advection van_leer     #
# crashed because the driver constructed a halo-1 layout while the     #
# halo dispatch requires halo>=2 for van_leer (and >=3 for weno5).     #
# Both the production driver (run_rce_mpi_long.py) and the halo       #
# dispatch (compressible_euler_plane_halo.py) consult this so the      #
# minimum-halo contract cannot drift between caller and callee.        #
#                                                                       #
# Stencil widths:                                                       #
#   upwind1  — 2-cell (i-1, i+1) → halo 1.                              #
#   van_leer — 4-cell (i-1, i, i+1, i+2) for i+1/2 face; halo 2.        #
#   weno5    — 6-cell (i-2..i+3) for i+1/2; halo 3.                     #
# --------------------------------------------------------------------- #
HORIZONTAL_ADVECTION_HALO_REQUIREMENT: dict[str, int] = {
    "upwind1": 1,
    "centered": 1,    # 2nd-order centred (gSAM advect2_mom); momentum-leg only
    "van_leer": 2,
    "weno5": 3,
}


def horizontal_advection_halo_width(config) -> int:
    """Halo width the MPI path needs for ``config``: the wider of the scalar
    scheme and the momentum scheme (ADV-SPLIT; ``None`` = scalar scheme)."""
    scheme = getattr(config, "horizontal_advection_scheme", "upwind1")
    mscheme = getattr(
        config, "horizontal_momentum_advection_scheme", None) or scheme
    for s in (scheme, mscheme):
        if s not in HORIZONTAL_ADVECTION_HALO_REQUIREMENT:
            raise ValueError(
                f"Unknown horizontal advection scheme: {s!r}. Expected one of "
                f"{sorted(HORIZONTAL_ADVECTION_HALO_REQUIREMENT)}.")
    return max(HORIZONTAL_ADVECTION_HALO_REQUIREMENT[scheme],
               HORIZONTAL_ADVECTION_HALO_REQUIREMENT[mscheme])


# --------------------------------------------------------------------- #
# First-order upwind on the Arakawa-C grid                              #
# --------------------------------------------------------------------- #


def _upwind_advection_x(field_yxz: jax.Array, u_at_field: jax.Array,
                        dx: float) -> jax.Array:
    """First-order upwind contribution to ``-u df/dx``.

    ``field`` and ``u_at_field`` must live at the SAME horizontal
    location (a Arakawa-C-grid invariant). For each point pick the
    one-sided difference on the side the local advector flows from::

        out = -max(u, 0) * (f[i] - f[i-1]) / dx
              - min(u, 0) * (f[i+1] - f[i]) / dx

    Periodic neighbours via ``jnp.roll`` (axis=1 = x for the
    ``(ny, nx, nlev)`` vlast layout). Upwind biasing damps the
    2-Δx dispersive mode triggered by sharp plume gradients.

    Differentiability
    -----------------
    ``jnp.maximum`` / ``jnp.minimum`` against ``0.0`` introduce a
    kink at ``u = 0``. JAX returns a finite subgradient at the kink,
    so ``jax.grad`` flows cleanly even through zero-velocity cells.
    """
    f_backward = (field_yxz - jnp.roll(field_yxz, 1, axis=1)) / dx
    f_forward = (jnp.roll(field_yxz, -1, axis=1) - field_yxz) / dx
    u_pos = jnp.maximum(u_at_field, 0.0)
    u_neg = jnp.minimum(u_at_field, 0.0)
    return -(u_pos * f_backward + u_neg * f_forward)


def _upwind_advection_y(field_yxz: jax.Array, v_at_field: jax.Array,
                        dy: float) -> jax.Array:
    """First-order upwind contribution to ``-v df/dy``. Same convention
    as :func:`_upwind_advection_x`: ``field`` and ``v_at_field`` must
    co-locate."""
    f_backward = (field_yxz - jnp.roll(field_yxz, 1, axis=0)) / dy
    f_forward = (jnp.roll(field_yxz, -1, axis=0) - field_yxz) / dy
    v_pos = jnp.maximum(v_at_field, 0.0)
    v_neg = jnp.minimum(v_at_field, 0.0)
    return -(v_pos * f_backward + v_neg * f_forward)


# --------------------------------------------------------------------- #
# Van Leer TVD flux-form advection (2nd-order, monotone, bounded).      #
# Drop-in replacement for _upwind_advection_x/y with the same           #
# co-located (field, velocity) convention. Cheaper than WENO5 (stencil  #
# width 4 vs 6) but still 2nd-order accurate in smooth regions; falls   #
# back to 1st-order upwind at extrema. Less numerical diffusion than    #
# upwind1 → relaxes the advective CFL bound and lets larger dt run      #
# stably (iter-178 motivation).                                         #
# --------------------------------------------------------------------- #


def _van_leer_advection(
    field_yxz: jax.Array, u_at_field: jax.Array, dx: float, axis: int,
) -> jax.Array:
    """2nd-order Van Leer TVD upwind contribution to ``-u df/dx`` (``axis=1``;
    ``axis=0`` gives ``-v df/dy``).

    Reconstruct field at face i+1/2 from a 4-cell stencil
    [f[i-1], f[i], f[i+1], f[i+2]] using a slope-limited 2nd-order
    extrapolation. Upwind side selected by face velocity sign.
    Convert flux-form divergence to advective form via the
    ``-d(uf)/dx + f·du/dx`` identity (same trick as WENO5).

    Face velocity is the 2-point centred average of ``u_at_field``
    (consistent with the WENO5 path).

    Differentiability: Van Leer's analytic ``(r+|r|)/(1+|r|)`` is
    smooth everywhere except a single subgradient kink at ``r=0``
    (an extremum). ``jnp.where`` for sign selection contributes a
    second well-behaved subgradient. ``jax.grad`` flows cleanly.
    """
    from legoesm.core.flux_limiters import van_leer_face_values
    f = field_yxz
    # Face i+1/2 reconstruction (HD-1-correct r sign) via the shared helper —
    # stencil [f[i-1], f[i], f[i+1], f[i+2]].
    phi_pos, phi_neg = van_leer_face_values(
        jnp.roll(f, 1, axis=axis), f, jnp.roll(f, -1, axis=axis), jnp.roll(f, -2, axis=axis))
    # Face velocity: 2-point centred average of co-located cell velocities.
    u_face_R = 0.5 * (u_at_field + jnp.roll(u_at_field, -1, axis=axis))
    phi_R = jnp.where(u_face_R >= 0.0, phi_pos, phi_neg)
    flux_R = u_face_R * phi_R
    flux_L = jnp.roll(flux_R, 1, axis=axis)
    u_face_L = jnp.roll(u_face_R, 1, axis=axis)
    return -(flux_R - flux_L) / dx + f * (u_face_R - u_face_L) / dx


_van_leer_advection_x = functools.partial(_van_leer_advection, axis=1)
_van_leer_advection_y = functools.partial(_van_leer_advection, axis=0)


def centered_advection(
    field_yxz: jax.Array, u_at_field: jax.Array, dx: float, axis: int,
) -> jax.Array:
    """2nd-order CENTERED flux-form advection ``-u df/dx`` = gSAM `advect2_mom`
    (``axis=1``; ``axis=0`` gives ``-v df/dy``).

    ADV-SPLIT #86 (codex iter-68): a 2nd-order CENTERED, NON-diffusive momentum
    scheme matching SAM's face reconstruction (``advect2_mom_xy.f90:27``:
    ``flux=0.25·(c_face)·(φ_face)`` — no upwind bias, no flux limiter). The TVD
    van_leer default adds limiter diffusion that SUPPRESSES convective updraft
    cores / w-variance tails (CONFIRMED: identical-IC max|w| caps ~2.6 m/s vs
    low-diffusion ~5-15; centered restores ~5 in a gray burst). For SAM-faithful
    convective EXTREMES the momentum legs (u/v/w) use this scheme; the SCALAR legs
    keep van_leer (monotone ≈ MPDATA, positivity). NOTE (codex iter-68 [S1]): this
    uses the ADVECTIVE form ``−d(uf)/dx + f·du/dx`` (same identity as van_leer/
    weno5 — preserves a constant f under divergent flow), which is NOT proven
    discretely KE-conserving like SAM's pure-flux ``advect2_mom`` — call it
    "centered non-diffusive matching SAM's face reconstruction", not "energy-
    conserving". DISPERSIVE (2Δ modes) — relies on the ∇⁴ hyperdiff + Smagorinsky
    SGS to control grid-scale noise (as SAM relies on SGS + monotone scalars).
    **Stability validated only to ~5 m/s (gray burst); high-k KE growth at a
    10-15 m/s RRTM burst is UNPROVEN (codex [S2]) ⇒ OPT-IN, not a default yet.**
    Face value = centred 2-pt avg; stencil [i-1, i, i+1] ⇒ halo 1 (≤ van_leer's 2).
    """
    f = field_yxz
    phi_R = 0.5 * (f + jnp.roll(f, -1, axis=axis))         # centred face i+1/2
    u_face_R = 0.5 * (u_at_field + jnp.roll(u_at_field, -1, axis=axis))
    flux_R = u_face_R * phi_R
    flux_L = jnp.roll(flux_R, 1, axis=axis)
    u_face_L = jnp.roll(u_face_R, 1, axis=axis)
    return -(flux_R - flux_L) / dx + f * (u_face_R - u_face_L) / dx


centered_advection_x = functools.partial(centered_advection, axis=1)
centered_advection_y = functools.partial(centered_advection, axis=0)


# --------------------------------------------------------------------- #
# WENO5-Z flux-form upwind advection (5th-order; NOT monotone /         #
# NOT positivity-preserving — a positive 6-cell stencil can still       #
# reconstruct a negative face value. Safe for signed fields (θ′,        #
# momentum); positive-definite tracers are guarded onto van_leer at     #
# the dispatch below).                                                  #
# Drop-in replacements for _upwind_advection_x/y with the same          #
# co-located (field, velocity) convention. Periodic in both axes        #
# via jnp.roll. Stencil width 6; needs only single-rank periodic        #
# wrap (no halo exchange on a doubly-periodic plane).                   #
# --------------------------------------------------------------------- #


def _weno5_advection(
    field_yxz: jax.Array, u_at_field: jax.Array, dx: float, axis: int,
) -> jax.Array:
    """5th-order WENO-Z upwind contribution to ``-u df/dx`` (``axis=1``;
    ``axis=0`` gives ``-v df/dy``).

    Computes the face flux ``F_{i+1/2} = u_face · phi_face`` where
    ``phi_face`` is the WENO5-Z left-/right-biased reconstruction
    selected by the sign of the face velocity. The conservative flux
    divergence is corrected by ``phi * div(u)`` so the returned tendency
    is advective form ``-u dphi/dx``, matching
    :func:`_upwind_advection_x`.

    Face velocity uses a 2-point centred average of ``u_at_field``
    (consistent with the co-located upwind it replaces). At any face
    where ``u_face = 0`` the average of the two reconstructions is
    used so the scheme stays smooth across zero crossings.
    """
    from legoesm.core.weno import weno5_z
    f = field_yxz
    # Stencil for face i+1/2: [f[i-2], f[i-1], f[i], f[i+1], f[i+2], f[i+3]]
    stencil_R = [
        jnp.roll(f,  2, axis=axis),
        jnp.roll(f,  1, axis=axis),
        f,
        jnp.roll(f, -1, axis=axis),
        jnp.roll(f, -2, axis=axis),
        jnp.roll(f, -3, axis=axis),
    ]
    fR_plus, fR_minus = weno5_z(stencil_R)  # at face i+1/2
    # Face velocity = arithmetic average of co-located cell velocities.
    u_face_R = 0.5 * (u_at_field + jnp.roll(u_at_field, -1, axis=axis))
    # Upwind selection.
    phi_R = jnp.where(u_face_R >= 0.0, fR_plus, fR_minus)
    flux_R = u_face_R * phi_R
    # Face i-1/2 is just the rolled face i+1/2 of the previous cell.
    flux_L = jnp.roll(flux_R, 1, axis=axis)
    u_face_L = jnp.roll(u_face_R, 1, axis=axis)
    return -(flux_R - flux_L) / dx + f * (u_face_R - u_face_L) / dx


_weno5_advection_x = functools.partial(_weno5_advection, axis=1)
_weno5_advection_y = functools.partial(_weno5_advection, axis=0)


# --------------------------------------------------------------------- #
# Transport on continuity's own mass flux                               #
# --------------------------------------------------------------------- #


def _face_value(f, flux, axis, scheme, *, f_im1=None):
    """Value on the faces between points ``i-1`` and ``i`` along ``axis``
    (periodic), upwinded by the sign of the transporting ``flux``."""
    if f_im1 is None:
        f_im1 = jnp.roll(f, 1, axis=axis)
    if scheme == "centered":
        return 0.5 * (f_im1 + f)
    if scheme == "upwind1":
        return jnp.where(flux >= 0.0, f_im1, f)
    if scheme == "van_leer":
        from legoesm.core.flux_limiters import van_leer_face_values
        phi_pos, phi_neg = van_leer_face_values(
            jnp.roll(f, 2, axis=axis), f_im1, f, jnp.roll(f, -1, axis=axis))
    elif scheme == "weno5":
        from legoesm.core.weno import weno5_z
        phi_pos, phi_neg = weno5_z(
            [jnp.roll(f, k, axis=axis) for k in (3, 2, 1, 0, -1, -2)])
    else:
        raise ValueError(
            f"Unknown horizontal advection scheme: {scheme!r}. Expected one of "
            f"{sorted(HORIZONTAL_ADVECTION_HALO_REQUIREMENT)}.")
    return jnp.where(flux >= 0.0, phi_pos, phi_neg)


def _flux_transport(f, flux_x, flux_y, grid, scheme):
    """Horizontal transport of ``f`` by mass fluxes on the faces of its own
    control volumes (index ``i``: between points ``i-1`` and ``i``).

    Returns ``(gain, lost_x, lost_y)``. ``gain`` is
    ``-(div(F f_face) - f div F)``: with a mass ``m`` that obeys
    ``dm/dt = -div F``, ``df/dt = gain/m`` conserves ``sum(m f)`` for any face
    value. ``lost_*`` is the kinetic energy each face takes out of
    ``sum(m f**2/2)`` [per volume and second]: zero for centred faces,
    positive for upwind ones. It has to come back as heat.
    """
    gain, lost = 0.0, []
    for axis, flux, d in ((1, flux_x, grid.dx), (0, flux_y, grid.dy)):
        low = jnp.roll(f, 1, axis=axis)
        face = _face_value(f, flux, axis, scheme, f_im1=low)
        # what cell i gains and what cell i-1 loses through their common face
        gain = gain + (flux * (face - f)
                       - jnp.roll(flux * (face - low), -1, axis=axis)) / d
        lost.append(flux * (low - f) * (face - 0.5 * (low + f)) / d)
    return gain, *lost


def _chord_excess(exner, axis):
    """``x`` such that ``c_p mean(rho theta) (1 + x) dpi`` IS the pressure
    difference of the points ``i-1`` and ``i``. ``rho theta ~ pi**n`` with
    ``n = c_v/R_d``; ``x`` is the ratio of the integral mean of ``pi**n`` to
    the two-point mean, to 6th order in ``h = dpi / (2 pi)`` (1e-13 for a
    pressure jump of a tenth). Without it the pressure force pushes the domain
    as a whole wherever the pressure field is not symmetric."""
    from legoesm import constants
    low = jnp.roll(exner, 1, axis=axis)
    n = constants.c_vd / constants.R_d
    a = n * (n - 1.0)
    h2 = ((exner - low) / (exner + low)) ** 2
    return -h2 * (a / 3.0 - h2 * a * (a / 6.0 - (n - 2.0) * (n - 3.0) / 30.0))


def _internal_energy_curvature(drt_drt, rt, exner):
    """``e'' drt**2 / 2`` [J/m^3], the second-order change of the internal
    energy ``e ~ (rho theta)**gamma`` at ``rt = rho theta``; the first-order
    one is ``c_p pi drt``."""
    from legoesm import constants
    return 0.5 * constants.c_pd * constants.R_d / constants.c_vd * (
        exner * drt_drt / rt)


def _theta_faces(theta_p, theta_0, rho, exner, axis):
    """theta' on the faces between points ``i-1`` and ``i``: the exact
    ``rho theta`` of the pressure difference (:func:`_chord_excess`) over the
    mean of ``rho``. The pressure force ``-c_p theta grad(pi')`` times that
    mean density is then ``-grad(p)`` and moves no net momentum, and as the
    theta of the mass flux it takes from the internal energy exactly the work
    of that force."""
    def mean(a):
        return 0.5 * (jnp.roll(a, 1, axis=axis) + a)
    centred = mean(rho * theta_p) / mean(rho)
    return centred + (theta_0 + centred) * _chord_excess(exner, axis)


def _theta_departures(theta_p, axis, scheme):
    """What the advection scheme adds to the centred theta of a face, for a
    flux towards ``+`` and towards ``-``: mixing, to be moved as heat."""
    if scheme == "centered":
        return (0.0, 0.0)
    centred = 0.5 * (jnp.roll(theta_p, 1, axis=axis) + theta_p)
    return tuple(_face_value(theta_p, side, axis, scheme) - centred
                 for side in (1.0, -1.0))


def _upwind_flux(flux, departures):
    """``flux`` times the departure of its own upwind side: continuous where
    the flux turns."""
    return (jnp.maximum(flux, 0.0) * departures[0]
            + jnp.minimum(flux, 0.0) * departures[1])


def _enthalpy_flux_gain(dev_x, dev_y, exner, grid):
    """``rho dtheta/dt`` in cells from ``dev`` = mass flux times theta
    deviation on the faces, moved as enthalpy ``c_p pi dev``: no wind has paid
    for the work a theta flux does against the pressure difference."""
    return -divergence_vlast(
        dev_x * interp_cell_to_xface_vlast(exner, grid),
        dev_y * interp_cell_to_yface_vlast(exner, grid), grid) / exner


def _vertical_flux_transport(f, flux_up, dz):
    """The same for the vertical with centred values: ``f`` at ``n`` levels
    (index 0 = top), upward mass flux at the ``n - 1`` levels between them,
    layer thickness ``dz``. Loses no kinetic energy."""
    half = 0.5 * flux_up * (f[..., 1:] - f[..., :-1])
    pad = ((0, 0),) * (f.ndim - 1)
    return (jnp.pad(half, (*pad, (1, 0))) + jnp.pad(half, (*pad, (0, 1)))) / dz


def _interface_to_full(a, height_coord):
    """Amount per volume at the inner interfaces -> full levels, half to each
    neighbour: ``sum(a dz_half)`` is kept."""
    half = 0.5 * a * height_coord.dz_half
    pad = ((0, 0),) * (a.ndim - 1)
    return (jnp.pad(half, (*pad, (1, 0)))
            + jnp.pad(half, (*pad, (0, 1)))) / height_coord.dz


def _variable_K_diffusion_core(
    field: jax.Array, K_yxz: jax.Array, grid: PlaneGrid,
    return_dissipation: bool = False,
) -> jax.Array:
    """Shared conservative horizontal variable-K stencil for 3D ``(ny, nx, nz)``
    or 4D ``(ny, nx, nz, n_tr)`` fields sharing ``K_yxz``.

    Reuses the +1/2 face flux via ``roll(1)`` for the -1/2 face (bit-identical by
    commutativity of ``K_i + K_{i+1}``, halving roll/multiply work).
    """
    K_xface_plus = 0.5 * (K_yxz + jnp.roll(K_yxz, -1, axis=1))
    K_yface_plus = 0.5 * (K_yxz + jnp.roll(K_yxz, -1, axis=0))
    if field.ndim == K_yxz.ndim + 1:
        K_xface_plus = K_xface_plus[..., None]
        K_yface_plus = K_yface_plus[..., None]

    df_xp = jnp.roll(field, -1, axis=1) - field
    df_yp = jnp.roll(field, -1, axis=0) - field
    flux_xp = K_xface_plus * df_xp
    flux_yp = K_yface_plus * df_yp
    flux_xm = jnp.roll(flux_xp, 1, axis=1)
    flux_ym = jnp.roll(flux_yp, 1, axis=0)

    tend = (flux_xp - flux_xm) / (grid.dx ** 2) + (
        flux_yp - flux_ym
    ) / (grid.dy ** 2)
    if not return_dissipation:
        return tend
    lost_xp = flux_xp * df_xp
    lost_yp = flux_yp * df_yp
    return tend, 0.5 * (
        (jnp.roll(lost_xp, 1, axis=1) + lost_xp) / grid.dx ** 2
        + (jnp.roll(lost_yp, 1, axis=0) + lost_yp) / grid.dy ** 2)


def _variable_K_diffusion_vlast(
    field_yxz: jax.Array, K_yxz: jax.Array, grid: PlaneGrid,
    return_dissipation: bool = False,
) -> jax.Array:
    """Conservative variable-coefficient diffusion ``∇·(K ∇field)``.

    Discrete flux-form on a uniform doubly-periodic plane:

        ∂_x(K ∂_x f)|_i ≈ (K_{i+1/2}(f_{i+1}-f_i) - K_{i-1/2}(f_i-f_{i-1})) / dx²

    where ``K_{i±1/2} = 0.5(K_i + K_{i±1})`` is the K average to the
    face. The same in y, summed. Conservative: ``sum(out * area) =
    0`` under periodic BC. Dissipative: ``sum(f * out * area) ≤ 0``
    when ``K ≥ 0`` (because the form is ``-sum_faces K |grad f|²`` via
    discrete integration by parts — verified in
    :func:`tests/unit/test_plane_nh_smagorinsky.py::test_smag_tendency_is_dissipative`).

    Replaces the naive ``K * laplacian(f)`` which is not conservative
    when ``K`` is spatially variable.

    Parameters
    ----------
    field_yxz : jax.Array
        The diffused field. Any shape ``(ny, nx, *)`` works.
    K_yxz : jax.Array
        Diffusion coefficient. **Must match ``field_yxz.shape``** —
        the caller is responsible for interpolating K to the right
        vertical layout (e.g. half-level K for half-level w).
    return_dissipation : bool
        Also return the rate at which this takes ``field**2 / 2`` away, half
        of every face's ``K (df/dx)**2`` to each side: its sum is exactly
        ``-sum(field * tendency)``.
    """
    if K_yxz.shape != field_yxz.shape:
        raise ValueError(
            f"K_yxz shape {K_yxz.shape} must equal field_yxz shape "
            f"{field_yxz.shape}; pre-interpolate K to the right "
            "vertical layout (full level vs half level)."
        )
    return _variable_K_diffusion_core(
        field_yxz, K_yxz, grid, return_dissipation=return_dissipation,
    )


def _variable_K_diffusion_vlast_tracers(
    tracers_yxzt: jax.Array, K_yxz: jax.Array, grid: PlaneGrid,
) -> jax.Array:
    """Batched conservative variable-K diffusion across all tracers sharing ``K_yxz``.

    Precomputes ``K_xface_plus`` and ``K_yface_plus`` once instead of once per
    tracer slot (exact match to ``vmap(_variable_K_diffusion_vlast)``).
    """
    if tracers_yxzt.ndim != 4 or K_yxz.shape != tracers_yxzt.shape[:-1]:
        raise ValueError(
            f"K_yxz shape {K_yxz.shape} must equal tracers spatial shape "
            f"{tracers_yxzt.shape[:-1]} (4D tracers (ny, nx, nlev, n_tr))."
        )
    return _variable_K_diffusion_core(
        tracers_yxzt, K_yxz, grid, return_dissipation=False,
    )


def vertical_K_diffusion_full(
    field_yxz: jax.Array, K_yxz: jax.Array, height_coord: HeightCoordinate,
    return_dissipation: bool = False,
) -> jax.Array:
    """Conservative vertical SGS flux ``∂_z(K ∂_z field)`` for FULL-level fields.

    SGS-VERT (#81): SAM's SGS is fully 3D — ``diffuse_scalar``/``diffuse_mom``
    add the VERTICAL flux on top of the horizontal one. The plane CRM previously
    applied the horizontal flux (:func:`_variable_K_diffusion_vlast`) ONLY,
    under-mixing the vertical sub-grid transport of u/v/θ'/tracers
    (entrainment-detrainment, BL mixing).

    MASS-WEIGHTED flux-form (codex iter-64 [HIGH] — confirmed against gSAM
    ``diffuse_scalar_z.f90:56`` / ``diffuse_mom3D.f90:113,169``: SAM weights the
    vertical flux by the reference density, ``∂_t φ = (1/ρ)·∂_z(ρ_w·K·∂_z φ)``,
    NOT the plain ``∂_z(K ∂_z φ)``). Vertical — unlike horizontal — cannot hide
    the ``ρ(z)`` factor, so it must be carried explicitly::

        F_{k+1/2} = ρ_w[k+1/2] · K_{k+1/2} · (f_{k+1} − f_k) / dz_half[k]
        tend_k    = (F_{k+1/2} − F_{k-1/2}) / (ρ_ref[k] · dz_full[k])

    with full-level K averaged to the interface ``K_{k+1/2}=0.5(K_k+K_{k+1})``,
    ``ρ_w`` the interface reference density (``rho_ref_half``) and ``ρ_ref`` the
    cell density. NO-FLUX domain boundaries (``F=0`` at top+surface) — interior
    SGS only; surface/top fluxes are injected SEPARATELY by the surface scheme,
    matching SAM where ``diffuse_scalar`` adds ``fluxb``/``fluxt`` to the
    boundary cell (``diffuse_scalar_z.f90:61``) rather than through the interior
    stencil — so a no-flux interior stencil avoids double-counting.

    Conservative in the MASS measure: ``Σ_k tend_k·ρ_ref[k]·dz_full[k] = F_top −
    F_bot = 0``. Dissipative: ``Σ_k f_k·tend_k·ρ_ref[k]·dz_full[k] = −Σ ρ_w·K·
    (f_{k+1}−f_k)²/dz_half ≤ 0`` for K≥0. (Uses the anelastic reference density
    ρ₀(z) like SAM; the ρ' part is second-order and absent from SAM's anelastic
    SGS.) ``K_yxz`` is full-level ``(ny, nx, nlev)``; ``field_yxz`` is either
    the same shape or carries extra TRAILING axes after ``nlev`` (e.g. the
    tracer stack ``(ny, nx, nlev, n_tracers)``), all diffused with the same K.
    Calling once on the stack replaces a ``vmap`` over the trailing axis, which
    XLA compiled into a slow, materialised padded copy.

    ``return_dissipation=True`` also returns the rate at which this takes
    ``field**2 / 2`` away (same mass measure, half of every interface's
    ``K (df/dz)**2`` to each side); fields without trailing axes only.
    """
    n_extra = field_yxz.ndim - K_yxz.ndim
    if n_extra < 0 or field_yxz.shape[:K_yxz.ndim] != K_yxz.shape:
        raise ValueError(
            f"field_yxz.shape={field_yxz.shape} must start with "
            f"K_yxz.shape={K_yxz.shape}")
    vert = K_yxz.ndim - 1                           # vertical axis of field

    def col(a):  # (nlev or nlev-1,) profile -> broadcast over trailing axes
        return a.reshape(a.shape + (1,) * n_extra)

    def lev(a, sl):  # slice the vertical axis of field
        return a[(slice(None),) * vert + (sl,)]

    dz_full = col(height_coord.dz)                  # (nlev,) cell thickness
    dz_half = col(height_coord.dz_half)             # (nlev-1,) full→full dist
    rho_full = col(height_coord.rho_ref)            # (nlev,) cell ρ₀
    # interior interfaces sit at z_half[1..nlev-1] ⇒ rho_ref_half[1:-1].
    rho_iface = col(height_coord.rho_ref_half[1:-1])  # (nlev-1,) interface ρ₀
    # K at the nlev-1 interior interfaces (average adjacent full-level K).
    K_iface = 0.5 * (K_yxz[..., :-1] + K_yxz[..., 1:])          # (..., nlev-1)
    K_iface = K_iface.reshape(K_iface.shape + (1,) * n_extra)
    flux = rho_iface * K_iface * (
        lev(field_yxz, slice(1, None)) - lev(field_yxz, slice(None, -1))
    ) / dz_half
    # No-flux at the top + bottom domain interfaces: the divergence of the
    # zero-padded flux, written without materialising the padded array
    # (0 - F and F - 0 are exact, so the boundary levels equal the padded
    # form in value; signed zeros may differ).
    div = jnp.concatenate([
        lev(flux, slice(None, 1)),
        lev(flux, slice(1, None)) - lev(flux, slice(None, -1)),
        -lev(flux, slice(-1, None)),
    ], axis=vert)                                               # nlev levels
    tend = div / (rho_full * dz_full)
    if not return_dissipation:
        return tend
    lost = flux * (field_yxz[..., 1:] - field_yxz[..., :-1]) / dz_half
    return tend, _interface_to_full(lost, height_coord) / rho_full


def vertical_K_diffusion_w(
    w_yxz: jax.Array, K_full: jax.Array, height_coord: HeightCoordinate,
    return_dissipation: bool = False,
) -> jax.Array:
    """Vertical SGS flux ``∂_z(K ∂_z w)`` for the HALF-level ``w`` (SGS-VERT #81).

    Dual-grid counterpart of :func:`vertical_K_diffusion_full`: ``w`` lives at
    the ``nlev+1`` interfaces (``z_half``), ``K_m`` at the ``nlev`` cell centres
    (``z_full``). The vertical w-gradient and its flux therefore live at the
    CELL CENTRES, and the flux divergence returns to the interfaces. MASS-WEIGHTED
    like SAM ``diffuse_mom3D.f90:112,179`` — the w leg weights the cell-centre
    flux by the CELL density ρ_ref and normalises the interface divergence by the
    INTERFACE density ρ_w (the mirror of the scalar/u/v weighting)::

        F_k          = ρ_ref[k] · K_k · (w_{k+1} − w_k) / dz_full[k]   (centre k)
        tend_{k+1/2} = (F_{k+1} − F_k) / (ρ_w[k+1/2] · dz_half[k])      (iface)

    The rigid top/bottom boundaries (``w=0`` there) are preserved by padding the
    interior-interface tendency with zeros — the boundary w is held by the BC,
    not diffused. Dissipative for the resolved KE in the mass measure
    (``Σ w·tend·ρ_w·dz_half ≤ 0``); ``return_dissipation=True`` also returns
    that loss per reference mass at the cell centres, ``K (dw/dz)**2``.
    """
    dz_full = height_coord.dz                       # (nlev,) cell thickness
    dz_half = height_coord.dz_half                  # (nlev-1,) full→full dist
    rho_full = height_coord.rho_ref                 # (nlev,) cell ρ₀
    rho_iface = height_coord.rho_ref_half[1:-1]     # (nlev-1,) interior iface ρ₀
    # ρ-weighted SGS flux F = ρ_ref · K · ∂_z w at cell centres.
    flux_full = rho_full * K_full * (
        w_yxz[..., 1:] - w_yxz[..., :-1]) / dz_full       # (..., nlev)
    # Divergence back to the nlev-1 INTERIOR interfaces, normalised by the
    # interface density; the two rigid boundary interfaces (w=0) get zero.
    tend_interior = (
        flux_full[..., 1:] - flux_full[..., :-1]) / (rho_iface * dz_half)
    pad_axes = ((0, 0),) * (tend_interior.ndim - 1)
    tend = jnp.pad(tend_interior, (*pad_axes, (1, 1)))         # (..., nlev+1)
    if not return_dissipation:
        return tend
    return tend, K_full * ((w_yxz[..., 1:] - w_yxz[..., :-1]) / dz_full) ** 2


def sgs_brunt_vaisala_sq(
    theta_total: jax.Array,
    tracers: jax.Array,
    height_coord: HeightCoordinate,
    phase_blend_width_K: float = 20.0,
    sat_blend_rel_width: float = 0.02,
    *,
    hail_slot: int | None = None,
    condensate_slots: tuple = CONDENSATE_SLOTS,
) -> jax.Array:
    """Sub-grid Brunt–Väisälä frequency ``N²`` for the SAM ``dosmagor``
    stratification correction, switching between a CLEAR (virtual-θ) and a
    SATURATED (moist-adiabatic) formula per grid point.

    SAM faithfulness (``SGS_TKE/tke_full.f90``)
    -------------------------------------------
    SAM forms ``buoy_sgs`` at each interface in two regimes and feeds it
    to ``tk = (Cs·Δ)²·sqrt(max(0, def2 − Pr·buoy_sgs))`` (line 298):

    - **Unsaturated** (``tke_full.f90:154-159``): virtual-temperature
      buoyancy gradient with vapour + condensate loading.  In potential-
      temperature form, ``N²_dry = (g/θ_v)·∂θ_v/∂z`` with
      ``θ_v = θ·(1 + ε_v·q_v − Σq_cond)``, ``ε_v = 1/ε − 1 ≈ 0.61``.
    - **Saturated** (``tke_full.f90:198-226``): when the interface total
      water exceeds saturation, SAM switches to the moist (cloudy)
      buoyancy that accounts for latent-heat release on adiabatic ascent.
      SAM's ``lstarn``/``dqsat`` algebra is the discretised Durran–Klemp
      (1982, JAS 39, Eq. 36) saturated ``N²``:

          N²_moist = g·[ A·(∂lnθ/∂z + (L/(c_pd·T))·∂q_s/∂z) − ∂q_w/∂z ]
          A = (1 + L·q_s/(R_d·T)) / (1 + ε·L²·q_s/(c_pd·R_d·T²))

      ``L`` = latent heat, ``q_s`` the saturation mixing ratio, ``q_w``
      total water.  The saturated ``N²`` is SMALLER (often negative) than
      the dry value, so the ``dosmagor`` shutoff lets the LES MIX inside
      cloud (conditional instability) while still damping the clear,
      stable environment.  Without this switch the closure over-damps
      cloudy interfaces exactly where the CRM is meant to resolve
      convective overturning.

    Deliberate departures from SAM (differentiability + robustness)
    ---------------------------------------------------------------
    legoESM is end-to-end differentiable, so three SAM choices that are
    fine in a forward-only Fortran model are replaced by smooth,
    AD-safe surrogates (Codex adversarial-review iter-2):

    - **Phase split is TEMPERATURE-based**, not SAM's condensate ratio
      ``ω = q_c/(q_c+q_i)``.  ``ω(q_c,q_i)`` has an unbounded adjoint as
      ``q_c+q_i → 0`` and injects a spurious ``(q_sw−q_si)·∂ω/∂z``
      hydrometeor-phase term into ``∂q_s/∂z``.  We use the shared
      :func:`legoesm.thermo.saturation_mixing_ratio_blend` (``w_liq(T)``
      ramp) so ``q_s`` and ``L`` are smooth functions of ``T`` and
      ``∂q_s/∂z`` is a clean thermodynamic gradient on the moist adiabat.
    - **Clear↔moist transition is a SMOOTH sigmoid** in fractional
      supersaturation ``(q_nonprecip − q_s)/q_s`` (width
      ``sat_blend_rel_width``), not SAM's hard ``qtot > qsat`` branch
      (``tke_full.f90:198``).  A hard ``where`` branch-selects the
      gradient at cloud edges; the narrow ramp tracks SAM's sharp switch
      in the forward pass while keeping adjoints finite and smooth.

    Known faithfulness caveats (logged, acceptable):
    - The switch is evaluated at CELL CENTRES (legoESM stores ``N²`` at
      centres) whereas SAM tests at INTERFACES — the transition can sit
      within half a level of SAM's, where ``dosmagor`` is sensitive.
    - ``T``/``p`` come from the REFERENCE Exner profile
      (``T = θ·Π_ref``, ``p = p_ref·Π_ref^(1/κ)``; SAM uses base-state
      ``presi``).  This ignores pressure perturbations, so ``q_s`` and
      the switch can bias in strong cold pools / compressed regions.

    ``q_s`` uses the shared :mod:`legoesm.thermo` saturation routines
    (CLAUDE.md — no re-implemented Clausius–Clapeyron).  ``N²_moist``
    needs only ``q_s`` and its vertical gradient, NOT ``dq_s/dT`` — the
    Durran–Klemp ``A`` factor is algebraic in ``(L, q_s, T)``.

    Parameters
    ----------
    theta_total : jax.Array
        Dry potential temperature ``θ = θ_ref + θ'`` at cell centres,
        shape ``(ny, nx, nlev)``.
    tracers : jax.Array
        Tracer array ``(ny, nx, nlev, n_tracers)``; slot 0 = ``q_v``,
        slots 1.. = condensate mass (q_c, q_r, q_i, q_s, q_g) then number
        concentrations.  Robust to ``n_tracers < 6`` (warm-rain layouts):
        absent ice/precip slots are treated as zero.
    height_coord : HeightCoordinate
        Reference Exner (``exner_ref``) for T/p and ``dz_half`` for the
        vertical gradients (via :func:`full_level_centred_d_dz`).
    phase_blend_width_K : float
        Width [K] of the temperature ramp that splits liquid/ice for the
        mixed-phase ``q_s`` and ``L`` (``w_liq = 1`` above
        ``T_freeze``, ``0`` below ``T_freeze − width``).  Matches the
        :func:`legoesm.thermo.saturation_mixing_ratio_blend` default so
        ``q_s`` and ``L_eff`` use one consistent ramp.
    sat_blend_rel_width : float
        Fractional-supersaturation width of the smooth clear↔moist
        sigmoid: ``f_moist = σ((q_nonprecip − q_s)/(width·q_s))``.
        Small (default 2 %) so the forward transition stays close to
        SAM's hard switch while the adjoint stays finite.

    Returns
    -------
    jax.Array
        ``N²_sgs`` at cell centres ``(ny, nx, nlev)`` [1/s²].
    """
    from legoesm import constants
    from legoesm.atmosphere.physics._shared import virtual_temperature
    from legoesm.thermo import saturation_mixing_ratio_blend

    # ``full_level_centred_d_dz`` returns the LEVEL-INDEX derivative =
    # −∂/∂z_physical under top-down storage, so every N² carries a leading
    # minus to recover the physical-z stratification (matches the dry term
    # the SMAG-1 commit introduced and the kernel docstring).
    n_tr = tracers.shape[-1]
    if n_tr == 0:
        dtheta_dlev = full_level_centred_d_dz(theta_total, height_coord)
        return -(constants.g / jnp.clip(theta_total, 1.0, None)) * dtheta_dlev

    q_v = tracers[..., 0]
    # condensate-MASS slots the state carries (the scheme's declaration)
    _cs = [k for k in condensate_slots if k < n_tr]
    if _cs == list(range(1, len(_cs) + 1)) and _cs:   # contiguous: a slice
        q_cond = jnp.sum(tracers[..., 1:1 + len(_cs)], axis=-1)
    elif _cs:
        q_cond = jnp.sum(tracers[..., jnp.asarray(_cs)], axis=-1)
    else:
        q_cond = jnp.zeros_like(q_v)
    if hail_slot is not None:
        q_cond = q_cond + tracers[..., hail_slot]
    q_w = q_v + q_cond                         # total water mixing ratio

    # Cloud condensate (cloud water slot 1, cloud ice slot 3) sets the
    # non-precip total water for the saturation switch; precip slots
    # (2,4,5) load buoyancy via q_w but do not by themselves saturate.
    q_c = tracers[..., 1] if n_tr > 1 else jnp.zeros_like(q_v)
    q_i = tracers[..., 3] if n_tr > 3 else jnp.zeros_like(q_v)

    exner = height_coord.exner_ref                             # (nlev,)
    T = theta_total * exner                                    # (ny,nx,nlev)
    p = constants.p_ref * exner ** (1.0 / constants.kappa)     # (nlev,)

    # Clear-air virtual-θ N² (SAM unsaturated branch).
    theta_v = virtual_temperature(theta_total, q_v) - theta_total * q_cond
    n2_dry = -(constants.g / jnp.clip(theta_v, 1.0, None)) * (
        full_level_centred_d_dz(theta_v, height_coord)
    )

    # Saturated moist-adiabatic N² (Durran–Klemp 1982).  TEMPERATURE-based
    # mixed phase (w_liq ramp) keeps q_s / L smooth + differentiable and
    # makes ∂q_s/∂z thermodynamic (no q_cloud-in-denominator blow-up, no
    # hydrometeor-phase ∂ω/∂z artifact — Codex iter-2).
    q_sat = saturation_mixing_ratio_blend(
        T, p, T_blend_width=phase_blend_width_K,
    )
    w_liq = jnp.clip(
        (T - (constants.T_freeze - phase_blend_width_K)) / phase_blend_width_K,
        0.0, 1.0,
    )
    L_eff = w_liq * constants.L_v + (1.0 - w_liq) * constants.L_s
    A_moist = (
        1.0 + L_eff * q_sat / (constants.R_d * T)
    ) / (
        1.0
        + constants.epsilon * L_eff ** 2 * q_sat
        / (constants.c_pd * constants.R_d * T ** 2)
    )
    ln_theta = jnp.log(jnp.clip(theta_total, 1.0, None))
    n2_moist = -constants.g * (
        A_moist * (
            full_level_centred_d_dz(ln_theta, height_coord)
            + (L_eff / (constants.c_pd * T))
            * full_level_centred_d_dz(q_sat, height_coord)
        )
        - full_level_centred_d_dz(q_w, height_coord)
    )

    # Smooth clear↔moist blend (differentiable surrogate for SAM's hard
    # qtot>qsat switch, tke_full.f90:198).  σ in fractional supersaturation
    # so adjoints stay finite across cloud edges; narrow ramp tracks the
    # sharp forward switch.  q_nonprecip = q_v + cloud (SAM non-precip).
    q_nonprecip = q_v + q_c + q_i
    q_sat_safe = jnp.clip(q_sat, 1.0e-12, None)
    f_moist = jax.nn.sigmoid(
        (q_nonprecip - q_sat) / (sat_blend_rel_width * q_sat_safe)
    )
    return f_moist * n2_moist + (1.0 - f_moist) * n2_dry


def _compute_smagorinsky_K_m_plane(
    u_yxz: jax.Array,
    v_yxz: jax.Array,
    w_yxz_half: jax.Array,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    c_s: float,
    n2_sgs: jax.Array | None = None,
    prandtl: float = 1.0,
    wall_damping: bool = True,
    delta_max: float = 1.0e30,
    stability_length: bool = False,
) -> jax.Array:
    """Full 3D Smagorinsky-Lilly eddy viscosity on the C-grid plane.

    ``K_m = (C_s · Δ)² · sqrt(max(0, |S|² − Pr · N²))`` with isotropic
    mixing length ``Δ = (dx · dy · dz)^(1/3)`` and FULL strain-rate
    magnitude ``|S|² = 2 S_ij S_ij`` including vertical-shear components
    ``S_13``, ``S_23``, ``S_33``. Returned at cell centres.

    Stratification (Lilly) correction — SAM faithfulness
    ----------------------------------------------------
    SAM's ``dosmagor`` closure forms ``tk = (Cs·Δ)² · sqrt(max(0,
    def2 − Pr·buoy_sgs))`` (``SGS_TKE/tke_full.f90:298``), subtracting
    the sub-grid buoyancy frequency ``N² = buoy_sgs`` inside the sqrt so
    that mixing SHUTS OFF in stably-stratified layers (trade inversion,
    cloud tops, free troposphere, tropopause) and is ENHANCED where the
    column is statically unstable.  ``def2`` in SAM is ``2 S_ij S_ij``
    — the SAME convention as ``strain_mag_sq`` here.  Pass the precomputed
    sub-grid ``N²`` (clear-vs-moist switched) from
    :func:`sgs_brunt_vaisala_sq` as ``n2_sgs`` to activate the term;
    ``n2_sgs=None`` reduces the closure to the pure-strain form (used by
    the dry-strain unit tests).  Keeping ``N²`` in a single shared helper
    (rather than inline here AND in the halo kernel) prevents serial/MPI
    divergence.  Without it the closure over-mixes every stratified layer,
    which directly corrupts the domain-mean ``θ``/``q`` profiles this CRM
    is validated against.

    Energy-consistent C-grid evaluation
    -----------------------------------
    Each strain component is evaluated at its NATURAL Arakawa-C
    location, then ``S_ij²`` is interpolated to cell centres so the
    aggregated ``|S|²`` lives where ``K_m`` does:

    * ``S11 = ∂u/∂x`` at cell centre (u face-difference along x).
    * ``S22 = ∂v/∂y`` at cell centre.
    * ``S33 = ∂w/∂z`` at cell centre (w half-level difference).
    * ``S12 = 0.5(∂u/∂y + ∂v/∂x)`` at SW corner via the existing
      :func:`plane_operators.curl_3d`-style stencil, then averaged
      to cell centre.
    * ``S13 = 0.5(∂u/∂z + ∂w/∂x)`` at x-face / vertical full level;
      averaged to cell centre.
    * ``S23 = 0.5(∂v/∂z + ∂w/∂y)`` at y-face / vertical full level;
      averaged to cell centre.

    No A-grid simplification anywhere — every gradient uses the
    proper face-difference on the Arakawa-C state, replacing the
    horizontal-only pilot whose ``K_m`` was identically zero under
    pure vertical shear (Codex review request 2026-05-24).

    Parameters
    ----------
    u_yxz : jax.Array
        x-face zonal wind, shape ``(ny, nx, nlev)``.
    v_yxz : jax.Array
        y-face meridional wind, shape ``(ny, nx, nlev)``.
    w_yxz_half : jax.Array
        Half-level vertical velocity, shape ``(ny, nx, nlev+1)``.
    grid : PlaneGrid
    height_coord : HeightCoordinate
        Provides ``dz`` (per-level full-level thickness, shape
        ``(nlev,)``) and ``dz_half`` (interface-to-interface
        spacing, shape ``(nlev-1,)``) for the vertical gradients.
    c_s : float
    n2_sgs : jax.Array | None
        Precomputed sub-grid Brunt–Väisälä frequency ``N²`` at cell
        centres, shape ``(ny, nx, nlev)`` (from
        :func:`sgs_brunt_vaisala_sq`, which switches between clear and
        saturated stratification).  When provided, the SAM correction
        ``− Pr · N²`` is subtracted inside the strain sqrt.  ``None``
        (default) recovers the pure-strain Smagorinsky form.
    prandtl : float
        Turbulent Prandtl number ``Pr`` multiplying ``N²`` in the
        stratification term — matches SAM's ``def2 − Pr·buoy_sgs``
        (``Pr = 1`` in SAM ``dosmagor``).

    Returns
    -------
    K_m : jax.Array
        Eddy viscosity at cell centres, shape ``(ny, nx, nlev)``.
    """
    u_yxz.shape[-1]

    # --- Horizontal C-grid gradients ---
    # u at x-face → ∂u/∂x = (u[..., j, i+1] - u[..., j, i]) / dx at cell centre.
    du_dx_center = (jnp.roll(u_yxz, -1, axis=1) - u_yxz) / grid.dx
    # v at y-face → ∂v/∂y = (v[..., j+1, i] - v[..., j, i]) / dy at cell centre.
    dv_dy_center = (jnp.roll(v_yxz, -1, axis=0) - v_yxz) / grid.dy

    # --- S12 at SW corner ---
    # ∂u/∂y at corner = (u[..., j, i] - u[..., j-1, i]) / dy
    du_dy_corner = (u_yxz - jnp.roll(u_yxz, 1, axis=0)) / grid.dy
    # ∂v/∂x at corner = (v[..., j, i] - v[..., j, i-1]) / dx
    dv_dx_corner = (v_yxz - jnp.roll(v_yxz, 1, axis=1)) / grid.dx
    S12_corner = 0.5 * (du_dy_corner + dv_dx_corner)
    # Corner→centre average (SW + SE + NW + NE).
    S12_sq_center = 0.25 * (
        S12_corner ** 2
        + jnp.roll(S12_corner, -1, axis=1) ** 2
        + jnp.roll(S12_corner, -1, axis=0) ** 2
        + jnp.roll(jnp.roll(S12_corner, -1, axis=0), -1, axis=1) ** 2
    )

    # --- Vertical gradients (w at half levels, u/v at full levels) ---
    # ∂w/∂z = (w_half[k+1] - w_half[k]) / dz_full[k] at full level (cell centre).
    # (Level-index difference = −∂w/∂z_physical under top-down storage; S33
    # enters |S|² only SQUARED, so the sign is inert HERE — do not reuse this
    # value where a signed ∂w/∂z_physical is required.)
    dz_full = height_coord.dz                          # (nlev,)
    dw_dz_center = (
        w_yxz_half[..., 1:] - w_yxz_half[..., :-1]
    ) / dz_full
    S33_center = dw_dz_center

    # ∂u/∂z at x-face, vertical full-level: needs interior centred
    # difference of u between full levels k+1, k-1 (centred). Edges
    # use one-sided one-level differences.
    # Sign convention: z is positive UP, level index k runs TOP→DOWN, so
    # full_level_centred_d_dz returns −∂/∂z_physical. Negate to the physical
    # sign: S13/S23 MIX these with the already-physical ∂w/∂x, ∂w/∂y, so the
    # sign does NOT square out — the 2·(∂u/∂z)(∂w/∂x) cross term in S13² flips.
    du_dz = -full_level_centred_d_dz(u_yxz, height_coord)  # +∂u/∂z_phys, x-face
    dv_dz = -full_level_centred_d_dz(v_yxz, height_coord)  # +∂v/∂z_phys, y-face

    # ∂w/∂x at x-face (cell-centre w_full needed first), ∂w/∂y at y-face.
    # Build w at full level (vertical midpoint of half-level pair) then
    # take face-difference along x / y → result lives at x-face/y-face.
    w_full = 0.5 * (w_yxz_half[..., :-1] + w_yxz_half[..., 1:])  # cell centre
    dw_dx_xface = (w_full - jnp.roll(w_full, 1, axis=1)) / grid.dx
    dw_dy_yface = (w_full - jnp.roll(w_full, 1, axis=0)) / grid.dy

    S13_xface = 0.5 * (du_dz + dw_dx_xface)            # at x-face
    S23_yface = 0.5 * (dv_dz + dw_dy_yface)            # at y-face

    # Face → centre via simple two-point average on the appropriate axis.
    S13_sq_center = 0.5 * (
        S13_xface ** 2 + jnp.roll(S13_xface, -1, axis=1) ** 2
    )
    S23_sq_center = 0.5 * (
        S23_yface ** 2 + jnp.roll(S23_yface, -1, axis=0) ** 2
    )

    # --- Aggregate strain magnitude at cell centre ---
    # |S|² = 2 S_ij S_ij = 2 (S11² + S22² + S33² + 2 S12² + 2 S13² + 2 S23²)
    strain_mag_sq = 2.0 * (
        du_dx_center ** 2
        + dv_dy_center ** 2
        + S33_center ** 2
        + 2.0 * S12_sq_center
        + 2.0 * S13_sq_center
        + 2.0 * S23_sq_center
    )
    # ``strain_mag`` (the sqrt) is deferred to AFTER the optional
    # stratification subtraction below so the SAM ``max(0, def2 −
    # Pr·N²)`` shutoff lives inside a single AD-safe ``_safe_sqrt``.

    # LES boundary-layer mixing length:
    #   l_m = min(c_s · Δ, κ · z)
    # — caps the Smagorinsky length-scale at the von Kármán
    # wall-distance scaling so K_m → 0 at the surface and the
    # log-layer mean velocity profile is recovered under uniform
    # shear (Mason 1989, Pope 2000 §10.4). Without this cap, ``K_m``
    # at the first cell ≈ (c_s · Δ)² · |S|, which gives a SHEAR
    # STRESS far too large at the surface and a quartic-in-z
    # spurious near-wall acceleration. ``z_full`` is positive
    # height above the surface (``z_half[-1] = 0`` so
    # ``z_full[nlev-1] = 0.5 · dz_sfc`` at the lowest centre).
    # ``κ`` is the von Kármán constant from
    # :mod:`legoesm.constants` so callers wanting a different
    # convention (e.g. 0.41) update the central definition once.
    from legoesm import constants
    # SAM-faithful cap on the horizontal grid spacing in the mixing length
    # (SGS_TKE/tke_full.f90:42 coef=min(delta_max,dx·mu)·min(delta_max,dy·ady),
    # delta_max=1000 m): without it the isotropic Δ over-grows on coarse grids
    # (dx>1 km) and the SGS over-mixes the resolved convective variance.
    dx_eff = jnp.minimum(delta_max, grid.dx)
    dy_eff = jnp.minimum(delta_max, grid.dy)
    delta = (dx_eff * dy_eff * dz_full) ** (1.0 / 3.0)     # (nlev,)
    l_smag = c_s * delta                                   # (nlev,)
    # ``wall_damping`` (static config bool) caps the length at the von Kármán
    # wall scaling (Mason 1989). SAM's ``dosmagor`` does NOT (``smix=grd``; the
    # ``tke_full.f90`` wall correction is commented out) — so the SAM-faithful
    # CRM runs set ``smagorinsky_wall_damping=False`` ⇒ ``l_m = c_s·Δ`` at every
    # level (the cap is active only in the lowest cell where ``κz < c_s·Δ``).
    if wall_damping:
        l_wall = constants.kappa_von_karman * height_coord.z_full   # (nlev,)
        l_m = jnp.minimum(l_smag, l_wall)
    else:
        l_m = l_smag
    l_m_sq = l_m ** 2                                      # (nlev,)

    # --- SAM dosmagor stratification (Lilly) correction ---
    # K_m = (Cs·Δ)² · sqrt(max(0, |S|² − Pr·N²)).  ``safe_sqrt_strain``
    # applies the ``max(0, ·)`` shutoff AND keeps ``d/dx sqrt(0) = 0``,
    # so a strongly-stable column (N² ≫ |S|²) yields K_m = 0 exactly,
    # matching SAM ``tke_full.f90:298``.  N² is precomputed by the shared
    # ``sgs_brunt_vaisala_sq`` helper (clear↔moist switched) so the serial
    # and halo kernels stay bit-identical.
    if n2_sgs is not None:
        strain_arg = strain_mag_sq - prandtl * n2_sgs
    else:
        strain_arg = strain_mag_sq
    strain_mag = safe_sqrt_strain(strain_arg)
    if stability_length and n2_sgs is not None:
        # SAM dosmagor stable-layer Deardorff mixing-length limit
        # (SGS_TKE/tke_full.f90:285-298): in STABLE layers (N²>0) shrink the
        # mixing length smix=min(grd, max(0.1·grd, √(0.76·tk/(Ck·√N²)))) and
        # vary Cee=Ce1+Ce2·(smix/grd); the eddy viscosity becomes
        # tk=√(Ck³/Cee·(|S|²−Pr·N²))·smix² (Ck=0.1, Ce=Ck³/Cs⁴,
        # Ce1=Ce/0.7·0.19, Ce2=Ce/0.7·0.51). SAM lags tk across the step; the
        # diagnostic plane uses the same-step smix=grd estimate (predictor).
        # In UNSTABLE layers (N²≤0) smix=grd ⇒ reduces EXACTLY to the default
        # (Cs·grd)²·|S| form. Use with wall_damping=False (SAM dosmagor caps
        # neither length); grd is the isotropic delta (delta_max-capped).
        Ck = 0.1
        Ce = Ck ** 3 / c_s ** 4
        tk_grd = c_s ** 2 * delta ** 2 * strain_mag        # smix=grd estimate
        n2_pos = jnp.maximum(n2_sgs, 1.0e-10)
        smix_stable = jnp.minimum(delta, jnp.maximum(
            0.1 * delta,
            safe_sqrt_strain(0.76 * tk_grd / (Ck * jnp.sqrt(n2_pos)))))
        smix = jnp.where(n2_sgs > 0.0, smix_stable, delta)
        ratio = smix / jnp.clip(delta, 1.0e-12, None)
        Cee = Ce / 0.7 * (0.19 + 0.51 * ratio)
        return jnp.sqrt(Ck ** 3 / Cee) * smix ** 2 * strain_mag
    return l_m_sq * strain_mag


def _horizontal_box_filter_plane(field_yxz: jax.Array) -> jax.Array:
    """Separable 3-point top-hat TEST filter over the periodic horizontal
    (y, x) directions — the Germano dynamic-Smagorinsky test filter at width
    ratio α=2 relative to the grid filter. Vertical is left UNfiltered (the
    LES is homogeneous only in the horizontal, so the dynamic average + test
    filter act in (x, y) — standard for atmospheric boundary-layer LES)."""
    fx = (jnp.roll(field_yxz, 1, axis=1) + field_yxz
          + jnp.roll(field_yxz, -1, axis=1)) / 3.0
    return (jnp.roll(fx, 1, axis=0) + fx + jnp.roll(fx, -1, axis=0)) / 3.0


def _centre_velocities_and_strain_plane(
    u_yxz: jax.Array,
    v_yxz: jax.Array,
    w_yxz_half: jax.Array,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
):
    """A-grid cell-centre velocities + full resolved strain tensor ``S_ij``.

    Shared by BOTH dynamic-Smagorinsky paths (standard Germano
    :func:`_compute_dynamic_smag_cs_plane` and scale-dependent
    :func:`_compute_scale_dependent_dynamic_smag_cs_plane`) so the two closures
    diagnose ``C_s`` from byte-identical resolved strain. Centred A-grid
    differences in the horizontal; the existing full-level centred operator in
    the vertical. ``Smag = √(2 S_ij S_ij)`` (the SAM/jax-alfa convention)."""
    (uc, vc, wc, dudx, dudy, dudz, dvdx, dvdy, dvdz,
     dwdx, dwdy, dwdz) = _velocity_gradients_plane(
        u_yxz, v_yxz, w_yxz_half, grid, height_coord)
    S11, S22, S33 = dudx, dvdy, dwdz
    S12 = 0.5 * (dudy + dvdx)
    S13 = 0.5 * (dudz + dwdx)
    S23 = 0.5 * (dvdz + dwdy)
    Smag = jnp.sqrt(jnp.maximum(
        2.0 * (S11 ** 2 + S22 ** 2 + S33 ** 2
               + 2.0 * (S12 ** 2 + S13 ** 2 + S23 ** 2)),
        1.0e-30))
    return uc, vc, wc, S11, S22, S33, S12, S13, S23, Smag


def _velocity_gradients_plane(u_yxz, v_yxz, w_yxz_half, grid, height_coord):
    """A-grid cell-centre velocities + the NINE resolved velocity gradients
    ``a_cd = ∂u_c/∂x_d`` at cell centres (centred ``jnp.roll`` differences in the
    horizontal, the full-level centred operator in the vertical). Shared by
    :func:`_centre_velocities_and_strain_plane` (which symmetrises to S_ij) and the
    Vreman closure (which needs the asymmetric tensor)."""
    uc = 0.5 * (u_yxz + jnp.roll(u_yxz, -1, axis=1))
    vc = 0.5 * (v_yxz + jnp.roll(v_yxz, -1, axis=0))
    wc = 0.5 * (w_yxz_half[..., :-1] + w_yxz_half[..., 1:])
    dudx = (jnp.roll(uc, -1, axis=1) - jnp.roll(uc, 1, axis=1)) / (2.0 * grid.dx)
    dvdx = (jnp.roll(vc, -1, axis=1) - jnp.roll(vc, 1, axis=1)) / (2.0 * grid.dx)
    dwdx = (jnp.roll(wc, -1, axis=1) - jnp.roll(wc, 1, axis=1)) / (2.0 * grid.dx)
    dudy = (jnp.roll(uc, -1, axis=0) - jnp.roll(uc, 1, axis=0)) / (2.0 * grid.dy)
    dvdy = (jnp.roll(vc, -1, axis=0) - jnp.roll(vc, 1, axis=0)) / (2.0 * grid.dy)
    dwdy = (jnp.roll(wc, -1, axis=0) - jnp.roll(wc, 1, axis=0)) / (2.0 * grid.dy)
    # z is positive UP, level index k runs TOP→DOWN ⇒ full_level_centred_d_dz
    # returns −∂/∂z_physical. Negate so this helper honours its contract
    # (physically-signed a_cd = ∂u_c/∂x_d): the mixed strains S13/S23 and the
    # Vreman/AMD/Germano gradient PRODUCTS are odd in these entries, so the
    # sign does not square out downstream.
    dudz = -full_level_centred_d_dz(uc, height_coord)   # +∂u/∂z_phys
    dvdz = -full_level_centred_d_dz(vc, height_coord)   # +∂v/∂z_phys
    dwdz = -full_level_centred_d_dz(wc, height_coord)   # +∂w/∂z_phys
    return uc, vc, wc, dudx, dudy, dudz, dvdx, dvdy, dvdz, dwdx, dwdy, dwdz


def _compute_vreman_K_m_plane(u_yxz, v_yxz, w_yxz_half, grid, height_coord,
                              c_vreman,
                              bbeta_guard_width=VREMAN_BBETA_GUARD_WIDTH):
    """Vreman (2004) eddy viscosity ``K_m`` at cell centres for the plane CRM —
    OPTIONAL alternative to :func:`_compute_smagorinsky_K_m_plane` (the SAM-faithful
    default). Computes the nine A-grid velocity gradients and defers the algebra to
    the shared :func:`legoesm.atmosphere.physics.turbulence.vreman.vreman_nu_t`
    (the SAME core the spectral LES uses). Per-direction filter widths
    (Δx, Δy, Δz(z)) make it well-behaved on anisotropic grids; it is purely local
    (no plane average) so it is MPI-safe. No N² cutoff / wall cap (Vreman already
    vanishes in laminar/near-wall 1-D shear)."""
    (uc, vc, wc, dudx, dudy, dudz, dvdx, dvdy, dvdz,
     dwdx, dwdy, dwdz) = _velocity_gradients_plane(
        u_yxz, v_yxz, w_yxz_half, grid, height_coord)
    # a_cd = ∂u_c/∂x_d ; dz per-level (nlev,) broadcasts on the trailing axis.
    return _vreman_nu_t_core(
        dudx, dudy, dudz, dvdx, dvdy, dvdz, dwdx, dwdy, dwdz,
        grid.dx, grid.dy, height_coord.dz, c_vreman,
        bbeta_guard_width=bbeta_guard_width)


def _compute_amd_K_m_plane(u_yxz, v_yxz, w_yxz_half, grid, height_coord,
                           c_amd, floor_width=AMD_FLOOR_WIDTH,
                           denom_floor_width=AMD_DENOM_FLOOR_WIDTH):
    """Anisotropic Minimum-Dissipation eddy viscosity ``K_m`` at cell centres —
    OPTIONAL alternative to :func:`_compute_smagorinsky_K_m_plane`. Computes the
    nine A-grid velocity gradients (the SAME helper Vreman uses) and defers the
    algebra to the shared
    :func:`legoesm.atmosphere.physics.turbulence.amd.amd_nu_t`. Per-direction
    filter widths handle Δx≠Δz; purely local (no plane average) ⇒ MPI-safe
    algebra. The minimum-dissipation ``max(N,0)`` already gives zero K_m in
    resolved laminar/1-D shear, so no N² cutoff / wall cap is needed."""
    (uc, vc, wc, dudx, dudy, dudz, dvdx, dvdy, dvdz,
     dwdx, dwdy, dwdz) = _velocity_gradients_plane(
        u_yxz, v_yxz, w_yxz_half, grid, height_coord)
    return _amd_nu_t_core(
        dudx, dudy, dudz, dvdx, dvdy, dvdz, dwdx, dwdy, dwdz,
        grid.dx, grid.dy, height_coord.dz, c_amd, floor_width=floor_width,
        denom_floor_width=denom_floor_width)


def _compute_dynamic_smag_cs_plane(
    u_yxz: jax.Array,
    v_yxz: jax.Array,
    w_yxz_half: jax.Array,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    cs_max: float = 0.4,
) -> jax.Array:
    """Dynamic Smagorinsky coefficient ``C_s(z)`` (Germano 1991; Lilly 1992).

    Returns a per-LEVEL coefficient (shape ``(nlev,)``) computed from the
    resolved field by a horizontal test filter + the Germano identity, then
    plane-averaged over the homogeneous ``(x, y)`` directions:

        L_ij = F(u_i u_j) − F(u_i) F(u_j)                       (Leonard stress)
        M_ij = 2 Δ² [ F(|S| S_ij) − α² |F(S)| F(S_ij) ]          (α = 2)
        C_s² = ⟨L_ij^d M_ij⟩_xy / ⟨M_ij M_ij⟩_xy ,  clipped to [0, cs_max²]

    where ``F`` is the 3-point top-hat test filter, ``Δ=(dx·dy·dz)^⅓`` the grid
    filter width, and ``L^d`` the deviatoric Leonard stress (trace removed so a
    weakly-compressible ``S_kk≠0`` does not bias the contraction). The plane
    average is the standard stabilisation for horizontally-homogeneous LES
    (GABLS1, Wangara): it removes the well-known ill-conditioning of the pointwise
    Germano ratio. ``C_s(z)`` then feeds the SAME ``(C_s·Δ)²·|S|`` operator as the
    static path, so wall-damping / stratification cutoff / diffusion are unchanged.

    Single-rank plane average: ``jnp.mean`` is over the LOCAL (y, x) tile, so
    under a horizontal MPI decomposition this is a per-rank average (an
    approximation). The dynamic path is intended for single-rank (GPU) LES;
    MPI runs use the static closure (validated serial=MPI). AD/JIT-safe.
    """
    u_yxz.shape[-1]
    uc, vc, wc, S11, S22, S33, S12, S13, S23, Smag = (
        _centre_velocities_and_strain_plane(
            u_yxz, v_yxz, w_yxz_half, grid, height_coord))

    F = _horizontal_box_filter_plane
    alpha2 = 4.0  # (test/grid filter-width ratio)² = 2²

    # --- Leonard stress L_ij = F(u_i u_j) − F(u_i)F(u_j) (deviatoric) ---
    Fu, Fv, Fw = F(uc), F(vc), F(wc)
    L11 = F(uc * uc) - Fu * Fu
    L22 = F(vc * vc) - Fv * Fv
    L33 = F(wc * wc) - Fw * Fw
    L12 = F(uc * vc) - Fu * Fv
    L13 = F(uc * wc) - Fu * Fw
    L23 = F(vc * wc) - Fv * Fw
    Ltr = (L11 + L22 + L33) / 3.0
    L11d, L22d, L33d = L11 - Ltr, L22 - Ltr, L33 - Ltr

    # --- M_ij = 2 Δ² [ F(|S| S_ij) − α² |F(S)| F(S_ij) ] ---
    dz_full = height_coord.dz
    delta = (grid.dx * grid.dy * dz_full) ** (1.0 / 3.0)   # (nlev,)
    two_d2 = 2.0 * delta ** 2                              # (nlev,)
    # |F(S)| from the test-filtered strain components.
    FS11, FS22, FS33 = F(S11), F(S22), F(S33)
    FS12, FS13, FS23 = F(S12), F(S13), F(S23)
    FSmag = jnp.sqrt(jnp.maximum(
        2.0 * (FS11 ** 2 + FS22 ** 2 + FS33 ** 2
               + 2.0 * (FS12 ** 2 + FS13 ** 2 + FS23 ** 2)),
        1.0e-30))

    def m_comp(Sij, FSij):
        return two_d2 * (F(Smag * Sij) - alpha2 * FSmag * FSij)
    M11 = m_comp(S11, FS11)
    M22 = m_comp(S22, FS22)
    M33 = m_comp(S33, FS33)
    M12 = m_comp(S12, FS12)
    M13 = m_comp(S13, FS13)
    M23 = m_comp(S23, FS23)

    # --- Contractions L_ij M_ij and M_ij M_ij (off-diagonals ×2) ---
    LM = (L11d * M11 + L22d * M22 + L33d * M33
          + 2.0 * (L12 * M12 + L13 * M13 + L23 * M23))
    MM = (M11 ** 2 + M22 ** 2 + M33 ** 2
          + 2.0 * (M12 ** 2 + M13 ** 2 + M23 ** 2))

    # --- Plane-average per level, C_s² = ⟨LM⟩/⟨MM⟩, clip to [0, cs_max²] ---
    LM_z = jnp.mean(LM, axis=(0, 1))                       # (nlev,)
    MM_z = jnp.mean(MM, axis=(0, 1))
    cs_sq = LM_z / jnp.maximum(MM_z, 1.0e-30)
    # Clip backscatter (LM<0) + the ill-conditioned ratio to [0, cs_max²]. The
    # tiny positive floor (1e-24) keeps ``d/dx √(cs_sq)`` FINITE at the clip-to-
    # zero boundary (√(0) has an infinite derivative ⇒ a 0·∞ NaN under AD);
    # √1e-24 = 1e-12 is a negligible C_s floor.
    cs_sq = jnp.clip(cs_sq, 1.0e-24, cs_max ** 2)
    return jnp.sqrt(cs_sq)                                 # C_s(z), (nlev,)


def _compute_scale_dependent_dynamic_smag_cs_plane(
    u_yxz: jax.Array,
    v_yxz: jax.Array,
    w_yxz_half: jax.Array,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    cs_max: float = 1.0,
) -> jax.Array:
    """Scale-dependent dynamic Smagorinsky ``C_s`` (Bou-Zeid–Meneveau–Parlange
    2005, the LASD closure of the jax-alfa LES oracle).

    Faithful port of ``DynamicSGS_LASDD_SM.LASDD``. The standard Germano
    procedure (:func:`_compute_dynamic_smag_cs_plane`) assumes ``C_s`` is
    SCALE-INVARIANT — ``β = C_s²(2Δ)/C_s²(Δ) = 1`` — which over-dissipates near
    the wall where ``Δ`` is no longer ≪ the integral scale. LASD relaxes this by
    adding a SECOND test filter at ``4Δ`` and solving the Germano identity at
    both ratios for ``β`` per level, then forms

        M_ij = 2Δ²·F̂(|S|S_ij) − 2(2Δ)²·β·|Ŝ|·Ŝ_ij
        C_s²(x,y,z) = Imfilter(L_ij^d M_ij) / Imfilter(M_ij M_ij)

    with ``L_ij`` the resolved (Leonard) stress at ``2Δ`` and ``F̂`` the sharp
    spectral test filter. The β polynomial coefficients are plane-averaged (per
    level), exactly as the oracle; the final ``C_s²`` is LOCALLY averaged
    (3×3 Imfilter) and returned as a 3D field — the operator
    :func:`_compute_smagorinsky_K_m_plane` broadcasts a 3D ``c_s`` over ``Δ``.

    Returns ``C_s`` (NOT squared), shape ``(ny, nx, nlev)``. Single-rank/GPU LES
    (plane-mean β + spectral filter over the LOCAL tile); MPI uses the static
    closure, like the Germano path.
    """
    u_yxz.shape[-1]
    uc, vc, wc, S11, S22, S33, S12, S13, S23, S = (
        _centre_velocities_and_strain_plane(
            u_yxz, v_yxz, w_yxz_half, grid, height_coord))
    delta = (grid.dx * grid.dy * height_coord.dz) ** (1.0 / 3.0)   # (nlev,)
    cs2 = _lasd_cs2(uc, vc, wc, S11, S22, S33, S12, S13, S23, S,
                    delta, cs_max=cs_max)
    # Tiny floor so d/dx √(cs2) stays finite at the clip boundary (AD-safe).
    return jnp.sqrt(jnp.maximum(cs2, 1.0e-24))                    # C_s (ny,nx,nz)


def full_level_centred_d_dz(
    field_yxz: jax.Array, height_coord: HeightCoordinate
) -> jax.Array:
    """Vertical derivative ``∂f/∂(level index)`` at full level.

    Uses :attr:`HeightCoordinate.dz_half` which IS the
    full-level-to-full-level distance (``dz_half[k] =
    z_full[k] - z_full[k+1]``), positive under the top-to-bottom
    storage order. The denominator for the interior centred
    difference is therefore ``dz_half[k-1] + dz_half[k] =
    z_full[k-1] - z_full[k+1]``, the total distance between
    ``f[k-1]`` and ``f[k+1]``.

    Top-down convention
    -------------------
    ``z_full`` decreases with level index ``k`` (index 0 = model
    top, index ``nlev-1`` = surface), so the returned value is
    ``+(f[k+1] - f[k-1]) / (z[k-1] - z[k+1])``, i.e. the derivative
    with respect to LEVEL INDEX = ``−∂f/∂z_physical``. The sign does
    NOT "drop out when squared" for MIXED strain components —
    ``S_13² = (0.5(∂u/∂z + ∂w/∂x))²`` carries an odd
    ``(∂u/∂z)(∂w/∂x)`` cross term — nor in gradient products
    (Vreman/AMD/Germano ``M_ij``) or in N². EVERY consumer needing a
    signed ``∂f/∂z_physical`` must negate the raw return value; all
    current call sites do (leading minus at the N² sites, negation at
    the strain/gradient sites).

    Interior uses the 2-level centred difference; boundaries fall
    back to one-sided one-step differences (top: ``(f[0] - f[1]) /
    dz_half[0]`` written in level-index direction; bottom analogous).
    Result has the same shape as the input.
    """
    nlev = field_yxz.shape[-1]
    if nlev < 2:
        return jnp.zeros_like(field_yxz)
    dz_half = height_coord.dz_half                          # (nlev-1,)
    interior = (
        field_yxz[..., 2:] - field_yxz[..., :-2]
    ) / (dz_half[:-1] + dz_half[1:])
    bottom = (field_yxz[..., 1:2] - field_yxz[..., 0:1]) / dz_half[0]
    top = (field_yxz[..., -1:] - field_yxz[..., -2:-1]) / dz_half[-1]
    return jnp.concatenate([bottom, interior, top], axis=-1)


def _vertical_advection_plane(
    field_yxz: jax.Array,
    w_yxz_half: jax.Array,
    height_coord: HeightCoordinate,
    J: jax.Array,
) -> jax.Array:
    """``-(w/J) df/dz`` at cell centres, periodic over the horizontal axes.

    Parameters
    ----------
    field_yxz : jax.Array
        Prognostic at full levels, shape ``(ny, nx, nlev)``.
    w_yxz_half : jax.Array
        Vertical velocity at interface levels, shape ``(ny, nx, nlev+1)``.
        ``w[..., 0]`` and ``w[..., -1]`` are the rigid boundaries.
    height_coord : HeightCoordinate
        Provides ``dz_half`` for the centred vertical gradient.
    J : jax.Array
        Jacobian of shape ``(ny, nx)`` (broadcasts over the level axis).

    Returns
    -------
    jax.Array
        Vertical advection tendency, shape ``(ny, nx, nlev)``.

    Notes
    -----
    Mirrors :func:`compressible_euler_mpas._vertical_advection_height_1d`
    but works on the ``(ny, nx, nlev)`` plane layout without a flatten
    / reshape pair.
    """
    dz_half = height_coord.dz_half  # (nlev-1,)
    nlev = field_yxz.shape[-1]
    w_full = 0.5 * (w_yxz_half[..., :-1] + w_yxz_half[..., 1:])  # (ny, nx, nlev)

    if nlev > 2:
        inner = (field_yxz[..., :-2] - field_yxz[..., 2:]) / (
            dz_half[:-1] + dz_half[1:]
        )
        pad_axes = ((0, 0),) * (field_yxz.ndim - 1)
        df_dz = jnp.pad(inner, (*pad_axes, (1, 1)))
    else:
        df_dz = jnp.zeros_like(field_yxz)

    return -w_full / J[:, :, None] * df_dz


def vertical_advection_van_leer_plane(
    field_yxz: jax.Array,
    w_yxz_half: jax.Array,
    height_coord: HeightCoordinate,
    J: jax.Array,
) -> jax.Array:
    """Monotone (van-Leer TVD) ``-(w/J) df/dz`` at cell centres — for SCALARS.

    Drop-in monotone replacement for :func:`_vertical_advection_plane` for the
    TRACER vertical transport (D5). The centred scheme overshoots into negative
    tracer values at the sharp vertical gradients of a convective updraft (then
    clipped on the microphysics read → mass loss + distorted profiles); the
    van-Leer flux limiter forbids new extrema, so a positive tracer stays
    positive. SAM advects scalars with a monotone scheme (ULTIMATE-MACHO /
    MPDATA) and momentum with a centred one — so this is wired for tracers
    only, leaving u/v on the centred scheme.

    Numerics — the SAME advective form as the horizontal
    :func:`_van_leer_advection_x` (flux→advective identity
    ``-w·∂q/∂z = -∂(wq)/∂z + q·∂w/∂z``), so the horizontal + vertical operators
    combine to the advective ``-u·∇q`` (not a flux/advective mix). The flux
    reconstruction lives on the ``w`` INTERFACE grid where ``w`` natively sits
    (no half→full averaging): at interface ``j`` (between cell ``j-1`` above and
    cell ``j`` below) the face value ``q_face[j]`` is the slope-limited 2nd-order
    upwind value chosen by ``sign(w[j])``, ``F[j]=w[j]·q_face[j]``, and the cell
    tendency is ``(F[k+1]-F[k])/dz[k] + q[k]·(w[k]-w[k+1])/dz[k]``, all ``/J``.
    Rigid boundaries (``w[...,0]=w[...,-1]=0``) ⇒ zero flux through the
    top/surface; the field is edge-padded (zero-gradient) so the 4-cell stencil
    degrades to 1st-order upwind at the boundary-adjacent interfaces (standard
    TVD boundary behaviour). Reduces to the centred scheme for a smooth field
    with uniform ``w``. AD: van-Leer's ``(r+|r|)/(1+|r|)`` is smooth except a
    single subgradient kink at ``r=0``; the ``where``-guarded denominators flow
    cleanly through ``jax.grad`` (same construction as ``_van_leer_advection_x``).
    """
    from legoesm.core.flux_limiters import van_leer_face_values
    nlev = field_yxz.shape[-1]
    if nlev <= 2:
        # too few cells for the 4-point stencil — fall back to centred.
        return _vertical_advection_plane(field_yxz, w_yxz_half, height_coord, J)
    f = field_yxz                                   # (ny, nx, nlev)
    w = w_yxz_half                                  # (ny, nx, nlev+1)
    dz = height_coord.dz                            # (nlev,)
    # Edge-pad the field by 2 cells each end so every interface j=0..nlev has
    # its [j-2, j-1, j, j+1] stencil (zero-gradient ghosts at the rigid lids).
    pad_axes = ((0, 0),) * (f.ndim - 1)
    fp = jnp.pad(f, (*pad_axes, (2, 2)), mode="edge")   # (ny, nx, nlev+4)
    f_jm2 = fp[..., 0:nlev + 1]                     # cell j-2 at interface j
    f_jm1 = fp[..., 1:nlev + 2]                     # cell j-1 (above the face)
    f_j = fp[..., 2:nlev + 3]                       # cell j   (below the face)
    f_jp1 = fp[..., 3:nlev + 4]                     # cell j+1
    # Face reconstruction at interface j (the i+1/2 face with left cell j-1,
    # right cell j) via the shared HD-1-correct helper. Velocity along
    # increasing-k is -w, so phi_pos (face-vel>0) is downward flow (w<=0,
    # upwind cell j-1 above) and phi_neg (face-vel<0) is upward (w>0, cell j).
    phi_pos, phi_neg = van_leer_face_values(f_jm2, f_jm1, f_j, f_jp1)
    q_face = jnp.where(w <= 0.0, phi_pos, phi_neg)  # (ny, nx, nlev+1)
    flux = w * q_face                               # F[j] at interfaces
    # Rigid lids: explicitly enforce NO flux through the top/surface interfaces
    # (``w`` is already 0 there by construction; this is defensive so a future
    # non-zero-lid w cannot leak tracer mass — codex iter-44 C).
    flux = flux.at[..., 0].set(0.0).at[..., -1].set(0.0)
    # Advective tendency = -∂(wq)/∂z + q·∂w/∂z, both per cell thickness dz[k].
    flux_div = (flux[..., 1:] - flux[..., :-1]) / dz       # (F[k+1]-F[k])/dz
    dwdz = f * (w[..., :-1] - w[..., 1:]) / dz             # q·(w[k]-w[k+1])/dz
    return (flux_div + dwdz) / J[:, :, None]


# --------------------------------------------------------------------- #
# Slow tendencies                                                       #
# --------------------------------------------------------------------- #


def _fast_hmean(f: jax.Array) -> jax.Array:
    """Horizontal mean over ``(y, x)`` with GPU barriers preventing slow XLA GPU
    ``kCustom`` column-reduction fusion across large upstream/downstream graphs.

    Preserves exact identity semantics and exact forward/reverse AD (JVP/VJP).
    """
    if jax.default_backend() == "cpu":
        return jnp.mean(f, axis=(0, 1), keepdims=True)
    return jax.lax.optimization_barrier(
        jnp.mean(jax.lax.optimization_barrier(f), axis=(0, 1), keepdims=True)
    )


def moisture_buoyancy_w_half(
    tracers: jax.Array,
    theta_prime: jax.Array,
    height_coord: HeightCoordinate,
    hmean_fn,
    *,
    hail_slot: int | None = None,
    condensate_slots: tuple = CONDENSATE_SLOTS,
) -> jax.Array:
    """SAM moist buoyancy on ``w`` at half levels (``buoyancy.f90``).

    The dry θ'-buoyancy in the acoustic substep
    (``compressible_euler._acoustic_substep``) carries only the LEADING
    ``g·θ'/θ₀`` (the ``×1`` thermal coefficient).  SAM's full buoyancy
    (``buoyancy.f90:35-46``), with ``bet = g/T₀`` factored out, is

        buo = g·(ε_v·q_v′ − q_cond′)                       # vapour + load
            + g·(T′/T₀)·(1 + ε_v·q̄_v − q̄_cond)            # moist thermal

    where ``′`` = deviation from the HORIZONTAL MEAN (SAM's evolving
    ``qv0``/``qn0``/``qp0``/``tabs0`` base state) and ``ε_v = 1/ε − 1 ≈
    0.61``.  The acoustic substep supplies the ``g·(T′/T₀)·1`` piece;
    this helper supplies the rest:

        B_moist = g·[ ε_v·q_v′ − q_cond′
                      + (θ′−⟨θ′⟩)/θ₀ · (ε_v·q̄_v − q̄_cond) ]

    — the first-order vapour-virtual + condensate loading PLUS the moist
    modification of the thermal coefficient (``ε_v·q̄_v − q̄_cond``).  The
    thermal correction multiplies ``θ′−⟨θ′⟩`` (deviation from the
    horizontal mean = SAM's ``T′`` relative to ``tabs0``), so the whole
    term has ZERO horizontal mean and adds NO spurious mean updraft
    against legoESM's DRY reference (full ``q_v`` would inject
    ``g·ε_v·⟨q_v⟩ ≈ 0.07 m/s²`` of unbalanced mean buoyancy in RCE).
    Dry-substep + ``B_moist`` then reproduce SAM's full ``buoyancy.f90``
    expression (up to the uniform-grid half-level average noted below).

    Moisture is frozen across the acoustic substeps, so this is evaluated
    ONCE per RK stage and added to the slow ``dw/dt`` (SAM likewise adds
    buoyancy once per Adams–Bashforth step), unlike the dry θ'-buoyancy
    re-evaluated every substep for the acoustic / gravity-wave coupling.

    Faithfulness caveats (logged):
    - Full→half interpolation is a uniform ``0.5·(b[k]+b[k+1])``, matching
      the dry ``theta_p_half`` convention; SAM uses ``adz``-weighted
      ``betu``/``betd`` — a parity gap only on STRETCHED vertical grids,
      shared by the dry buoyancy (fix both together if it matters).
    - No SAM energy-compensation term (``factor=coef·buo·w`` on the
      prognostic ``t``); legoESM's dry buoyancy likewise omits it (that
      correction is specific to SAM's anelastic liquid-static-energy
      formulation — legoESM's compressible θ/ρ thermodynamics handle the
      buoyancy work via the pressure/continuity coupling instead).

    Parameters
    ----------
    tracers : jax.Array
        ``(ny, nx, nlev, n_tracers)`` interior cell-centre tracers.  Slot
        0 = ``q_v``; slots 1..min(5) = condensate mass (q_c, q_r, q_i,
        q_s, q_g).  Robust to ``n_tracers < 6`` and ``== 0``.
    theta_prime : jax.Array
        ``(ny, nx, nlev)`` potential-temperature perturbation θ − θ_ref
        (cell centres).  Only its deviation from the horizontal mean is
        used (the moist thermal-coefficient correction).
    height_coord : HeightCoordinate
        Provides ``theta_ref`` (θ₀) and ``z_half`` (interface count).
    hmean_fn : Callable[[jax.Array], jax.Array]
        Horizontal-mean reduction of a ``(ny, nx, nlev)`` field to a
        broadcastable mean profile.  Serial passes
        ``lambda f: jnp.mean(f, axis=(0, 1), keepdims=True)``; the MPI
        halo path passes a GLOBAL mean (``global_sum_mpi`` over interior /
        global point count) — bit-identical at ``n_ranks == 1`` and
        physically correct for ``n_ranks > 1``.

    Returns
    -------
    jax.Array
        ``B_moist`` at half levels ``(ny, nx, nlev+1)`` with rigid (zero)
        top + bottom interfaces, ready to add to the slow ``dw/dt``.
    """
    from legoesm import constants

    nlev_half = height_coord.z_half.shape[-1]
    n_tr = tracers.shape[-1]
    if n_tr == 0:
        ny, nx = tracers.shape[0], tracers.shape[1]
        return jnp.zeros((ny, nx, nlev_half), dtype=tracers.dtype)

    q_v = tracers[..., 0]
    # condensate-MASS slots the state carries (the scheme's declaration)
    _cs = [k for k in condensate_slots if k < n_tr]
    if _cs == list(range(1, len(_cs) + 1)) and _cs:   # contiguous: a slice
        q_cond = jnp.sum(tracers[..., 1:1 + len(_cs)], axis=-1)
    elif _cs:
        q_cond = jnp.sum(tracers[..., jnp.asarray(_cs)], axis=-1)
    else:
        q_cond = jnp.zeros_like(q_v)
    if hail_slot is not None:
        q_cond = q_cond + tracers[..., hail_slot]

    eps_v = 1.0 / constants.epsilon - 1.0
    if hmean_fn is _fast_hmean and q_v.dtype == q_cond.dtype == theta_prime.dtype:
        nlev = q_v.shape[-1]
        means = _fast_hmean(jnp.concatenate([q_v, q_cond, theta_prime], axis=-1))
        qv_bar = means[..., :nlev]
        qcond_bar = means[..., nlev:2 * nlev]
        theta_bar = means[..., 2 * nlev:]
        theta_dev = theta_prime - theta_bar
    else:
        qv_bar = hmean_fn(q_v)                     # (1,1,nlev) — SAM qv0
        qcond_bar = hmean_fn(q_cond)               # (1,1,nlev) — SAM qn0+qp0
        theta_dev = theta_prime - hmean_fn(theta_prime)
    thermal_coef = eps_v * qv_bar - qcond_bar
    b_full = constants.g * (
        eps_v * (q_v - qv_bar) - (q_cond - qcond_bar)
        + (theta_dev / height_coord.theta_ref) * thermal_coef
    )                                          # (ny, nx, nlev)

    # Full levels -> interior interfaces (two-point average); rigid (zero)
    # top + bottom to match the w BC of the horizontal-advection dw/dt.
    pad_axes = ((0, 0),) * (b_full.ndim - 1)
    return jnp.pad(
        0.5 * (b_full[..., :-1] + b_full[..., 1:]),
        (*pad_axes, (1, 1)),
    )


def _acoustic_moist_buoyancy_w(state, height_coord, euler_config, layout=None):
    """Frozen SAM moist buoyancy on the w half-levels for the ACOUSTIC loop.

    Returns ``B_moist`` (vapour-virtual + condensate loading, :func:`
    moisture_buoyancy_w_half`) evaluated ONCE from the stage-initial state, to be
    added to w EACH acoustic substep — so the condensate-loading drag acts at the
    SAME frequency as the dry θ' buoyancy in the substep loop. Applying it only once
    per RK stage (the old ``slow``-tendency path) let latent-heated updrafts feel
    the full dry warming 6×/step but the moist drag 1×/step → runaway convection
    (max|w|→40 m/s). Returns None when moist/acoustic-moist buoyancy is off.

    MPI note: the perturbation mean is a LOCAL ``jnp.mean`` (= the true domain mean
    at n_ranks==1, so serial==halo parity holds + the halo parity tests pass). Under
    a horizontal decomposition (n_ranks>1) it is a rank-local mean — a small
    approximation, the same convention the dynamic-Smagorinsky plane average uses;
    the serial / single-GPU path (the RCE driver) is exact."""
    if not (getattr(euler_config, "moist_buoyancy", False)
            and getattr(euler_config, "acoustic_moist_buoyancy", True)):
        return None
    # Horizontal-mean function for the SAM perturbation.  Default = rank-local
    # ``jnp.mean`` (zero comm; exact at n_ranks==1).  Opt-in exact GLOBAL mean
    # (one allreduce/field) when ``acoustic_moist_global_mean`` is set AND we
    # are actually decomposed — the global cell count is known from the layout
    # (``ny_global*nx_global``), so only the per-level SUM needs an allreduce,
    # which ``global_sum_mpi`` carries with an AD-safe VJP.
    if (getattr(euler_config, "acoustic_moist_global_mean", False)
            and layout is not None and layout.n_ranks > 1):
        from legoesm.parallel.reductions import global_sum_mpi
        _gn = float(layout.ny_global * layout.nx_global)

        def _hmean(f):
            return global_sum_mpi(
                jnp.sum(f, axis=(0, 1), keepdims=True)) / _gn
    else:
        _hmean = _fast_hmean
    return moisture_buoyancy_w_half(
        state.tracers.data, state.theta_prime.data, height_coord, _hmean,
        condensate_slots=euler_config.condensate_slots,
        hail_slot=getattr(euler_config, "hail_slot", None))


# Valid SGS turbulence closures — single source shared by validate_plane_config()
# (fail-early, at model __init__) and the slow_tendencies hot-path guard below, so
# the two allowlists cannot drift.  A direct slow_tendencies caller (tests, the
# public dynamics registry) bypasses the __init__ validator, so both guards exist.
_VALID_TURBULENCE_CLOSURES = ("smagorinsky", "molecular", "none", "vreman", "amd")


def plane_all_field_sponge(tendencies, fields, height_coord, config):
    """``(du, dv, dw, dtheta', drho')`` with the ``sponge_w_only=False`` top
    sponge added: it relaxes ``(u, v, w, theta', rho')`` to zero, a sink of mass,
    momentum and heat.  Column-local: the serial and halo paths share it.  The
    default w-only sponge is applied after the RK step (``_split_step``).  The
    CRM run scripts use ``sponge_width = 0.4 H`` (SAM ``nub=0.6``).
    """
    if config.sponge_w_only:
        return tendencies
    rate_full, rate_half = (
        sponge_profile(z, height_coord.H, config.sponge_width,
                       config.sponge_coeff, shape=config.sponge_profile_shape)
        for z in (height_coord.z_full, height_coord.z_half))
    return tuple(t - (rate_half if k == 2 else rate_full) * f
                 for k, (t, f) in enumerate(zip(tendencies, fields, strict=True)))


def plane_compressible_euler_slow_tendencies(
    state: PlaneNonHydrostaticState,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
    config: CompressibleEulerConfig,
    conservative_tracers: bool = False,
    horizontal_mean=None,
) -> PlaneNonHydrostaticTendencies:
    """Slow (advective + PG + Coriolis) tendencies for the plane NH dycore.

    Conservation
    ------------
    ``u``, ``v`` and ``w`` ride continuity's own mass flux, averaged to their
    control volumes (:func:`_flux_transport`): with ``m`` the mass of a
    control volume, ``m df/dt = -(div(F f_face) - f div F)`` conserves
    momentum for any face value and kinetic energy for centred ones.  What an
    upwind face, an eddy viscosity or a hyperdiffusion takes out of the
    kinetic energy is known face by face and returns as heat
    ``c_p pi rho dtheta`` in the cells next to it.  Eddy viscosities and
    hyperdiffusion are scaled by ``rho_ref / rho``, so that they conserve the
    momentum the state has; those of ``theta'`` move enthalpy
    (``c_p pi rho dtheta``), not theta, because a theta flux through a
    pressure difference does work that no wind has paid for.  The Coriolis
    force is the same product ``rho f u v`` in both wind equations.  The
    exceptions are external by design: ``sponge_w_only=False`` pulls every
    field to the reference state, and a geostrophic wind drives the flow.

    With ``substep_horizontal_acoustic`` (default) theta is moved in the
    acoustic loop, on the mass flux of every substep.

    ``conservative_tracers=True`` (the model step, #2641): tracer advection
    is left to :func:`plane_conservative_stage`, and the SGS tracer
    tendency is returned as ``rho_ref*tend/rho`` so that multiplying by the
    stage density gives the SGS operator's own conserved mass flux.

    Evaluated once per outer SSP-RK3 stage and held constant for the
    acoustic substeps. See the module docstring for the equations
    being solved.

    Energy-consistent C-grid pairing
    --------------------------------
    All horizontal differential operators consume ``u`` at the
    x-face (between cells ``i-1`` and ``i``), ``v`` at the y-face,
    and scalars at cell centres — the Arakawa-C convention encoded
    by :mod:`plane_operators`. The PG / divergence pairing is the
    discrete adjoint pair documented in that module's
    "Inner-product weights and adjoint pairing" docstring:
    ``sum(phi · div(u, v)) == -sum(u · grad_x(phi)) -
    sum(v · grad_y(phi))`` to machine epsilon under periodic BC,
    which is the discrete condition for energy-consistent
    pressure-gradient / divergence coupling. No A-grid
    simplification anywhere in the body (replaces the PR2b
    centred-difference shortcut).

    Parameters
    ----------
    state : PlaneNonHydrostaticState
        Prognostic state at the start of the RK stage.
    grid : PlaneGrid
        Provides ``dx``, ``dy``, ``f_y`` (Coriolis field), ``area_T``.
    height_coord : HeightCoordinate
        Reference profile + vertical metric.
    terrain_metric : TerrainMetric
        Jacobian (always ``1`` on a flat plane).
    config : CompressibleEulerConfig
    horizontal_mean : callable, optional
        ``(ny, nx, nlev) -> (1, 1, nlev)`` domain mean of the moist buoyancy
        (default: the mean of the arrays; a rank passes the global one).

    Returns
    -------
    PlaneNonHydrostaticTendencies
    """
    u = state.u.data           # x-face zonal wind, (ny, nx, nlev)
    v = state.v.data           # y-face meridional wind, (ny, nx, nlev)
    w = state.w.data           # half-level vertical wind, (ny, nx, nlev+1)
    theta_p = state.theta_prime.data
    rho_p = state.rho_prime.data

    c_p = jnp.asarray(0.0, dtype=u.dtype) + _c_pd_constant()
    theta_0 = height_coord.theta_ref            # (nlev,)
    rho_0 = height_coord.rho_ref                # (nlev,)
    J = terrain_metric.jacobian                 # (ny, nx)

    theta_total, rho_total = sanitize_theta_rho(
        theta_0 + theta_p, rho_0 + rho_p,
    )

    # 1. Exner perturbation (column-local; reused from shared module).
    pi_p = compute_exner_perturbation(rho_p, theta_p, height_coord)
    exner = height_coord.exner_ref + pi_p
    dz = height_coord.dz

    scheme = getattr(config, "horizontal_advection_scheme", "upwind1")
    # ADV-SPLIT (#86): the winds may use their own scheme (e.g. "centered" =
    # SAM's non-diffusive advect2_mom) while scalars keep the monotone
    # van_leer. None ⇒ the scalar scheme.
    mscheme = getattr(
        config, "horizontal_momentum_advection_scheme", None) or scheme
    horizontal_advection_halo_width(config)      # raises on an unknown scheme

    # 2. Mass fluxes on the C-grid faces; ``rho_xface`` is also the mass of
    #    the u control volume (half of each neighbour cell).
    rho_xface = interp_cell_to_xface_vlast(rho_total, grid)
    rho_yface = interp_cell_to_yface_vlast(rho_total, grid)
    flux_x = rho_xface * u
    flux_y = rho_yface * v

    # 3. Pressure gradient, continuity and theta transport. With
    #    substep_horizontal_acoustic all three are in the acoustic substep
    #    (full Skamarock-Klemp split): nothing here, or they would count
    #    twice and run at the unstable outer-dt CFL.
    du_dt = dv_dt = 0.0
    dtheta_p_dt = jnp.zeros_like(theta_p)
    drho_p_dt = jnp.zeros_like(rho_p)
    if not getattr(config, "substep_horizontal_acoustic", False):
        # One theta per face for the force and the flux: the work the
        # pressure does on the wind is what the internal energy loses.
        theta_x, theta_y = (
            _theta_faces(theta_p, theta_0, rho_total, exner, axis)
            for axis in (1, 0))
        du_dt = -c_p * (theta_0 + theta_x) * grad_x_vlast(pi_p, grid)
        dv_dt = -c_p * (theta_0 + theta_y) * grad_y_vlast(pi_p, grid)
        div = divergence_vlast(flux_x, flux_y, grid)
        drho_p_dt = -div
        dtheta_p_dt = (
            theta_p * div
            - divergence_vlast(flux_x * theta_x, flux_y * theta_y, grid)
            + _enthalpy_flux_gain(
                _upwind_flux(flux_x, _theta_departures(theta_p, 1, scheme)),
                _upwind_flux(flux_y, _theta_departures(theta_p, 0, scheme)),
                exner, grid)
        ) / rho_total

    # Kinetic energy taken out of the resolved flow [W/m^3] at cell centres;
    # step 12 returns it as heat.
    heat = jnp.zeros_like(theta_p)

    # 4. rho' hyperdiffusion as a mass flux, F = K grad(lap rho'), whose
    #    divergence is the usual -K lap(lap rho'). The winds and theta ride it
    #    like any other mass flux, and the work it does through the pressure
    #    difference comes out of the heat.
    if config.hyperdiff_rho_coeff > 0.0:
        lap_rho = laplacian_vlast(rho_p, grid)
        diff_x = config.hyperdiff_rho_coeff * grad_x_vlast(lap_rho, grid)
        diff_y = config.hyperdiff_rho_coeff * grad_y_vlast(lap_rho, grid)
        drho_p_dt = drho_p_dt - divergence_vlast(diff_x, diff_y, grid)
        dtheta_p_dt = dtheta_p_dt + _flux_transport(
            theta_p, diff_x, diff_y, grid, "centered")[0] / rho_total
        heat = heat - c_p * (
            interp_xface_to_cell_vlast(
                diff_x * interp_cell_to_xface_vlast(theta_total, grid)
                * grad_x_vlast(pi_p, grid), grid)
            + interp_yface_to_cell_vlast(
                diff_y * interp_cell_to_yface_vlast(theta_total, grid)
                * grad_y_vlast(pi_p, grid), grid))
        flux_x, flux_y = flux_x + diff_x, flux_y + diff_y

    # 5. Coriolis (optional): both winds feel the same rho f u v of a cell, so
    #    the force does no work. SAM coriolis.f90: f acts on the DEPARTURE
    #    from the geostrophic reference wind (ug0(k), vg0(k)) — otherwise the
    #    large-scale balanced mean wind is spuriously spun up by an inertial
    #    oscillation. ug0/vg0 are (nlev,) base-state profiles on
    #    height_coord; None ⇒ zero (RCE / no-mean-wind).
    u_center = interp_xface_to_cell_vlast(u, grid)
    v_center = interp_yface_to_cell_vlast(v, grid)
    if config.use_coriolis:
        rho_f = rho_total * grid.f_y[:, :, None]
        v_ref = (0.0 if height_coord.v_geo0 is None
                 else height_coord.v_geo0[None, None, :])
        u_ref = (0.0 if height_coord.u_geo0 is None
                 else height_coord.u_geo0[None, None, :])
        du_dt = du_dt + interp_cell_to_xface_vlast(
            rho_f * (v_center - v_ref), grid) / rho_xface
        dv_dt = dv_dt - interp_cell_to_yface_vlast(
            rho_f * (u_center - u_ref), grid) / rho_yface

    # 6. Momentum transport by the mass fluxes averaged to the control volumes
    #    of u and v (between two u: a cell centre in x, a corner in y) and of
    #    w (half of the layer above, half of the layer below).
    w_inner = w[..., 1:-1]
    rho_half = interface_mean(rho_total, dz)
    pad_w = ((0, 0),) * (w.ndim - 1) + ((1, 1),)
    flux_z = rho_half * w_inner                   # upward, inner interfaces
    gain_u, lost_ux, lost_uy = _flux_transport(
        u, interp_cell_to_xface_vlast(flux_x, grid),
        interp_cell_to_xface_vlast(flux_y, grid), grid, mscheme)
    gain_v, lost_vx, lost_vy = _flux_transport(
        v, interp_cell_to_yface_vlast(flux_x, grid),
        interp_cell_to_yface_vlast(flux_y, grid), grid, mscheme)
    gain_w, lost_wx, lost_wy = _flux_transport(
        w_inner, interface_mean(flux_x, dz), interface_mean(flux_y, dz),
        grid, mscheme)
    flux_zz = jnp.pad(flux_z, pad_w)              # rigid lids
    du_dt = du_dt + (gain_u + _vertical_flux_transport(
        u, interp_cell_to_xface_vlast(flux_z, grid), dz)) / rho_xface
    dv_dt = dv_dt + (gain_v + _vertical_flux_transport(
        v, interp_cell_to_yface_vlast(flux_z, grid), dz)) / rho_yface
    # The lids hold w = 0, so their half layers need no equation.
    dw_inner = (gain_w + _vertical_flux_transport(
        w, 0.5 * (flux_zz[..., :-1] + flux_zz[..., 1:]), 1.0,
    )[..., 1:-1] / height_coord.dz_half) / rho_half
    if mscheme != "centered":
        corner = lost_uy + lost_vx                # at the corner (i-1/2, j-1/2)
        heat = heat + (
            jnp.roll(lost_ux, -1, axis=1) + jnp.roll(lost_vy, -1, axis=0)
            + interp_xface_to_cell_vlast(
                interp_yface_to_cell_vlast(corner, grid), grid)
            + _interface_to_full(
                interp_xface_to_cell_vlast(lost_wx, grid)
                + interp_yface_to_cell_vlast(lost_wy, grid), height_coord))
    dw_dt = jnp.pad(dw_inner, pad_w)

    # 8b. SAM moist buoyancy on w (vapour-virtual + condensate loading),
    #     frozen for this RK stage. The dry θ' buoyancy lives in the
    #     acoustic substep; this adds the moist part SAM's buoyancy.f90
    #     carries. Apply it here (once per RK stage) ONLY when the acoustic
    #     loop does NOT carry it. With acoustic_moist_buoyancy=True (default)
    #     it is added INSIDE the acoustic substeps instead (consistent
    #     frequency with the dry θ' buoyancy), which fixes the
    #     convective-updraft runaway.
    if config.moist_buoyancy and not getattr(
            config, "acoustic_moist_buoyancy", True):
        dw_dt = dw_dt + moisture_buoyancy_w_half(
            state.tracers.data, theta_p, height_coord,
            horizontal_mean or _fast_hmean,
            condensate_slots=config.condensate_slots,
            hail_slot=getattr(config, "hail_slot", None),
        )

    # 9. All-field Rayleigh sponge (``sponge_w_only=False``).
    du_dt, dv_dt, dw_dt, dtheta_p_dt, drho_p_dt = plane_all_field_sponge(
        (du_dt, dv_dt, dw_dt, dtheta_p_dt, drho_p_dt),
        (u, v, w, theta_p, rho_p), height_coord, config)

    # 10. Biharmonic hyperdiffusion. ``-coeff * ∇⁴f`` with the
    #     discrete 5-point laplacian applied twice; biharmonic damping
    #     is monotone over all nonzero wavenumbers but the eigenvalue
    #     grows as ``sin⁴(π k/nx)``, so for the discrete stencil
    #     2-Δx modes are damped ``(sin(π/2)/sin(π/8))⁴ ≈ 47×`` faster
    #     than 8-Δx modes (preferential grid-scale damping while
    #     leaving long wavelengths nearly untouched in CRM-relevant
    #     timescales). Zero coefficients (default
    #     ``CompressibleEulerConfig`` values) reproduce the PR2d
    #     no-hyperdiff behaviour exactly. Explicit-Euler biharmonic
    #     CFL on a 5-point stencil is ``dt * K * (4/dx² + 4/dy²)² <
    #     2`` for SSP-RK3 stability; callers exceed this at their own
    #     risk and the dycore does not guard at runtime (the cost of
    #     the check inside JIT outweighs the rare benefit; the same
    #     convention as the cubed-sphere / MPAS NH dycores). The
    #     hyperdiff CFL bound is documented at the module docstring
    #     level for users that want to set coefficients near the
    #     stability limit.
    # Reference over actual mass (u, v and w control volumes) and enthalpy:
    # with these factors an operator that conserves the reference-weighted sum
    # conserves momentum and enthalpy.
    ref_x, ref_y = rho_0 / rho_xface, rho_0 / rho_yface
    rho_0_half = height_coord.rho_ref_half
    ref_w = jnp.pad(rho_0_half[1:-1] / rho_half, pad_w)
    ref_h = rho_0 / (rho_total * exner)
    if config.hyperdiff_coeff > 0.0:
        nu = config.hyperdiff_coeff
        lap_u = laplacian_vlast(u, grid)
        lap_v = laplacian_vlast(v, grid)
        du_dt = du_dt - nu * ref_x * laplacian_vlast(lap_u, grid)
        dv_dt = dv_dt - nu * ref_y * laplacian_vlast(lap_v, grid)
        heat = heat + nu * rho_0 * (
            interp_xface_to_cell_vlast(lap_u ** 2, grid)
            + interp_yface_to_cell_vlast(lap_v ** 2, grid))
        dtheta_p_dt = dtheta_p_dt - (
            nu * height_coord.exner_ref * ref_h * laplacian_vlast(
                laplacian_vlast(theta_p, grid), grid))
    # Explicit vertical diffusion of theta', the no-flux operator of the SGS.
    # Damps the buoyancy/PG feedback loop that blows up the dycore at
    # dt > 0.5 s on dx ~ 2 km coarse-vertical grids.
    if getattr(config, "vertical_theta_diffusion", 0.0) > 0.0:
        dtheta_p_dt = dtheta_p_dt + ref_h * vertical_K_diffusion_full(
            theta_p, jnp.broadcast_to(
                config.vertical_theta_diffusion * height_coord.exner_ref,
                theta_p.shape), height_coord)

    if config.hyperdiff_w_coeff > 0.0:
        # ``w`` lives on half levels; the laplacian wrapper applies in
        # the horizontal only (last two axes via ``moveaxis``), so the
        # half-level layout is preserved end-to-end. The rigid w
        # boundary values at ``[..., 0]`` and ``[..., -1]`` stay at
        # zero because laplacian of a uniformly-zero boundary plane is
        # zero.
        lap_w = laplacian_vlast(w, grid)
        dw_dt = dw_dt - config.hyperdiff_w_coeff * ref_w * laplacian_vlast(
            lap_w, grid)
        heat = heat + _interface_to_full(
            (config.hyperdiff_w_coeff * rho_0_half * lap_w ** 2)[..., 1:-1],
            height_coord)

    # 11. Smagorinsky-Lilly LES eddy viscosity (PR3c). Adds
    #     ``K_m * Lap(u/v)`` to horizontal momentum, ``K_m / Pr *
    #     Lap(theta')`` to potential temperature, and
    #     ``K_m_half * Lap(w)`` to vertical momentum (``K_m`` averaged
    #     from full to half levels). ``c_s = 0`` skips the branch
    #     entirely (cheap Python on/off gate).
    tracer_sgs_tend = None     # SGS-SCALAR: K_h diffusion on tracers (set below)
    # Turbulence-closure mode (DNS-LES, iter-177). Both branches build a
    # cell-centre eddy/molecular viscosity K_m + a Prandtl number; the
    # diffusion operators below are SHARED, so LES and DNS reuse the CRM
    # machinery unchanged — only K_m differs.
    _closure = getattr(config, "turbulence_closure", "smagorinsky")
    if _closure not in _VALID_TURBULENCE_CLOSURES:
        raise ValueError(
            f"unknown turbulence_closure {_closure!r}; must be one of "
            "'smagorinsky', 'molecular', 'none', 'vreman', 'amd' — a typo "
            "would otherwise silently disable ALL SGS turbulence "
            "(indistinguishable from the intentional 'none' inviscid mode)")
    _use_smag = _closure == "smagorinsky" and config.smagorinsky_cs > 0.0
    _use_mol = (_closure == "molecular"
                and getattr(config, "molecular_viscosity", 0.0) > 0.0)
    _use_vreman = _closure == "vreman" and config.vreman_c > 0.0
    _use_amd = _closure == "amd" and getattr(config, "amd_c", 0.0) > 0.0
    if _use_smag or _use_mol or _use_vreman or _use_amd:
        if _use_mol:
            # DNS: CONSTANT molecular kinematic viscosity ν everywhere — no
            # eddy model, no stratification cutoff. K_h = ν / Pr for the heat
            # + scalar legs. Needs sgs_vertical_diffusion=True for the full
            # 3-D ν∇²; dx must resolve ~the Kolmogorov scale.
            K_m = jnp.full(u.shape, config.molecular_viscosity, dtype=u.dtype)
            sgs_prandtl = config.molecular_prandtl
        elif _use_vreman:
            # Vreman (2004) EDDY viscosity — an OPTIONAL alternative to
            # Smagorinsky (NOT the SAM-faithful default). It vanishes for
            # well-resolved laminar/2-D shear and uses per-direction filter
            # widths, so it behaves on anisotropic Δx≠Δz grids. Purely local
            # (no plane average) ⇒ MPI-safe. K_h = K_m / Pr (same Prandtl).
            K_m = _compute_vreman_K_m_plane(
                u, v, w, grid, height_coord, config.vreman_c,
                config.vreman_bbeta_guard_width)
            sgs_prandtl = config.smagorinsky_prandtl
        elif _use_amd:
            # Anisotropic Minimum-Dissipation (Rozema 2015 / Abkar-Bae-Moin
            # 2016) EDDY viscosity — an OPTIONAL alternative to Smagorinsky.
            # Gives ZERO SGS viscosity where the resolved flow needs none
            # (minimum dissipation) and never negative, with per-direction
            # filter widths for anisotropic Δx≠Δz grids. Purely local (no plane
            # average) ⇒ MPI-safe. K_h = K_m / Pr (same Prandtl).
            K_m = _compute_amd_K_m_plane(
                u, v, w, grid, height_coord, config.amd_c,
                config.amd_floor_width, config.amd_denom_floor_width)
            sgs_prandtl = config.smagorinsky_prandtl
        else:
            # CRM/LES: Smagorinsky-Lilly EDDY viscosity. Full 3D strain (takes
            # half-level w so the vertical-shear components S13, S23, S33
            # contribute to |S|). Sub-grid N² (clear↔moist switched) applies
            # the SAM dosmagor stratification cutoff (tke_full.f90:154-226).
            # K_m at cell centres; shared with the halo kernel so serial/MPI
            # stay bit-identical.
            n2_sgs = sgs_brunt_vaisala_sq(
                theta_total, state.tracers.data, height_coord,
                condensate_slots=config.condensate_slots,
                hail_slot=getattr(config, "hail_slot", None),
            )
            # DYNAMIC Smagorinsky (Germano/Lilly): replace the fixed
            # config.smagorinsky_cs with a plane-averaged C_s(z) diagnosed from
            # the resolved field each step. Falls back to the static scalar when
            # the flag is off (byte-identical). The dynamic C_s(z) array then
            # feeds the SAME (C_s·Δ)²·|S| operator (c_s broadcasts per-level).
            if getattr(config, "smagorinsky_dynamic", False):
                cs_max = getattr(config, "smagorinsky_dynamic_cs_max", 0.4)
                if getattr(config, "smagorinsky_scale_dependent", False):
                    # Bou-Zeid et al. (2005) scale-dependent dynamic (LASD) —
                    # adds a 4Δ test filter + per-level β solve; returns a 3D
                    # C_s field (broadcasts over Δ in the K_m operator).
                    c_s_arg = _compute_scale_dependent_dynamic_smag_cs_plane(
                        u, v, w, grid, height_coord, cs_max=cs_max,
                    )
                else:
                    c_s_arg = _compute_dynamic_smag_cs_plane(
                        u, v, w, grid, height_coord, cs_max=cs_max,
                    )
            else:
                c_s_arg = config.smagorinsky_cs
            K_m = _compute_smagorinsky_K_m_plane(
                u, v, w, grid, height_coord, c_s_arg,
                n2_sgs=n2_sgs, prandtl=config.smagorinsky_prandtl,
                wall_damping=getattr(config, "smagorinsky_wall_damping", True),
                delta_max=config.smagorinsky_delta_max,
                stability_length=getattr(
                    config, "smagorinsky_stability_length", False),
            )
            sgs_prandtl = config.smagorinsky_prandtl
        # u at x-face, v at y-face on the Arakawa-C grid →
        # interpolate K_m to each face before the flux-form
        # diffusion so the operand and diffusivity co-locate.
        K_m_xface = interp_cell_to_xface_vlast(K_m, grid)
        K_m_yface = interp_cell_to_yface_vlast(K_m, grid)
        K_h = K_m / sgs_prandtl
        K_enthalpy = K_h * height_coord.exner_ref

        # SGS-VERT (#81): with sgs_vertical_diffusion the closure is fully 3D
        # like SAM (gated; default off). u/v use their face-co-located K (same
        # diffusivity as the horizontal leg); θ'/tracers use K_h; w uses the
        # cell-centre K_m. The no-flux scalar BC + rigid-w BC live inside the
        # helpers (surface fluxes are applied separately by the surface
        # scheme).
        def sgs(f, K):
            tend, lost = _variable_K_diffusion_vlast(f, K, grid, True)
            if config.sgs_vertical_diffusion:
                tend_z, lost_z = vertical_K_diffusion_full(
                    f, K, height_coord, True)
                tend, lost = tend + tend_z, lost + lost_z
            return tend, lost

        sgs_u, lost_u = sgs(u, K_m_xface)
        sgs_v, lost_v = sgs(v, K_m_yface)
        du_dt = du_dt + ref_x * sgs_u
        dv_dt = dv_dt + ref_y * sgs_v
        heat = heat + rho_0 * (interp_xface_to_cell_vlast(lost_u, grid)
                               + interp_yface_to_cell_vlast(lost_v, grid))
        dtheta_p_dt = dtheta_p_dt + ref_h * sgs(theta_p, K_enthalpy)[0]
        # SGS-SCALAR (iter-60): SAM `sgs.f90:664-675` SGS-diffuses EVERY scalar
        # (`do k=1,nmicro_fields: call diffuse_scalar(micro_field(:,:,:,k),tkh)`)
        # — q_v + all hydrometeor mass + number fields — with the same eddy
        # conductivity as `t` (SAM Pr=1 ⇒ tkh=tk=K_m). legoESM previously diffused
        # θ' ONLY, leaving moisture/condensate under-mixed (wrong cloud-edge
        # dilution, q'²). Apply the SAME K_h to EVERY tracer slot — matching both
        # the θ' treatment above AND the tracer ADVECTION below (which also vmaps
        # all slots), so no slot is advected-but-not-diffused. SAM `flag_advect=1`
        # for all M2005 fields with docloud+doprecip on ⇒ diffuse-all is faithful
        # (a non-advected/padded slot, if ever added, would need masking in BOTH
        # advection and this diffusion together). The VERTICAL leg is added below
        # when sgs_vertical_diffusion is on (SGS-VERT #81 — now wired, was a gap).
        if state.tracers.data.shape[-1] > 0:
            tracer_sgs_tend = _variable_K_diffusion_vlast_tracers(
                state.tracers.data, K_h, grid,
            )
            if config.sgs_vertical_diffusion:
                tracer_sgs_tend = tracer_sgs_tend + vertical_K_diffusion_full(
                    state.tracers.data, K_h, height_coord,
                )
        # ``K_m`` at full levels; interpolate to half levels for w
        # (rigid boundary K stays zero — no spurious tendency at top
        # / bottom interfaces).
        K_m_half_interior = 0.5 * (K_m[..., :-1] + K_m[..., 1:])
        pad_axes = ((0, 0),) * (K_m_half_interior.ndim - 1)
        K_m_half = jnp.pad(
            K_m_half_interior, (*pad_axes, (1, 1)),
        )
        sgs_w, lost_w = _variable_K_diffusion_vlast(w, K_m_half, grid, True)
        heat = heat + _interface_to_full(
            (rho_0_half * lost_w)[..., 1:-1], height_coord)
        if config.sgs_vertical_diffusion:
            sgs_wz, lost_wz = vertical_K_diffusion_w(
                w, K_m, height_coord, True)
            sgs_w = sgs_w + sgs_wz
            heat = heat + rho_0 * lost_wz
        dw_dt = dw_dt + ref_w * sgs_w

    # 12. The lost kinetic energy as heat at fixed density.
    dtheta_p_dt = dtheta_p_dt + heat / (c_p * exner * rho_total)

    # 13. Tracer advection. Advective form via upwind on cell-centre
    #     velocities (face-averaged from ``u``, ``v`` — the C-grid
    #     pairing for cell-centred scalars). vmap over the trailing
    #     tracer axis. The VERTICAL scheme is config-selected (D5):
    #     "centered" (default) or monotone "van_leer" (positive-definite,
    #     SAM-faithful for scalars). u/v momentum stay centred regardless.
    vert_tracer_scheme = getattr(
        config, "vertical_tracer_advection", "centered")
    if vert_tracer_scheme == "van_leer":
        _vertical_tracer_adv = vertical_advection_van_leer_plane
    elif vert_tracer_scheme == "centered":
        _vertical_tracer_adv = _vertical_advection_plane
    else:
        raise ValueError(
            f"Unknown vertical_tracer_advection: {vert_tracer_scheme!r}. "
            f"Expected 'centered' or 'van_leer'."
        )
    _ADV_PAIRS = {
        "weno5": (_weno5_advection_x, _weno5_advection_y),
        "van_leer": (_van_leer_advection_x, _van_leer_advection_y),
        "centered": (centered_advection_x, centered_advection_y),
        "upwind1": (_upwind_advection_x, _upwind_advection_y),
    }
    # POSITIVITY GUARD (codex CRM-dycore review): the CRM tracers
    # (q_v, q_c, q_r, q_i, q_s, q_g, N_c, N_r, N_i, …) are all
    # positive-definite. WENO5-Z is 5th-order but NOT positivity-
    # preserving, so it drives q<0 that then feeds microphysics as a
    # spurious source. Advect TRACERS with the monotone van_leer
    # limiter when weno5 is selected; θ′ (signed) keeps weno5 for its
    # low tropopause dispersion.
    tadv_x, tadv_y = _ADV_PAIRS["van_leer" if scheme == "weno5" else scheme]
    tracers = state.tracers.data
    if conservative_tracers:
        dtracers_dt = jnp.zeros_like(tracers)
        if tracer_sgs_tend is not None:
            # Both SGS operators conserve sum(rho_ref * tend * dV).
            # The density the stage update multiplies back by (fp64 in
            # mixed precision), so the SGS mass flux cancels exactly.
            rho_raw = plane_total_density(state, height_coord)[..., None]
            tracer_sgs_tend = tracer_sgs_tend * rho_0[:, None] / rho_raw
    elif tracers.shape[-1] > 0:
        def _tracer_tend_one(q):
            # tadv_* = van_leer under weno5 (positivity guard above);
            # == adv_* for every monotone scheme.
            return (
                tadv_x(q, u_center, grid.dx)
                + tadv_y(q, v_center, grid.dy)
                + _vertical_tracer_adv(q, w, height_coord, J)
            )
        dtracers_dt = jax.vmap(_tracer_tend_one, in_axes=-1, out_axes=-1)(
            tracers,
        )
    else:
        dtracers_dt = jnp.zeros_like(tracers)
    # SGS-SCALAR (iter-60): add the horizontal SGS eddy diffusion of every tracer
    # (computed with K_h in the Smagorinsky block above) — SAM diffuses all
    # micro_field scalars, not just θ'. Conservative flux-form ⇒ tracer mass
    # preserved under periodic BC.
    if tracer_sgs_tend is not None:
        dtracers_dt = dtracers_dt + tracer_sgs_tend
    zero_phis = jnp.zeros_like(state.phis.data)

    return PlaneNonHydrostaticTendencies(
        du_dt=state.u.replace(data=du_dt),
        dv_dt=state.v.replace(data=dv_dt),
        dw_dt=state.w.replace(data=dw_dt),
        dtheta_prime_dt=state.theta_prime.replace(data=dtheta_p_dt),
        drho_prime_dt=state.rho_prime.replace(data=drho_p_dt),
        dphis_dt=state.phis.replace(data=zero_phis),
        dtracers_dt=state.tracers.replace(data=dtracers_dt),
    )


def _c_pd_constant() -> float:
    """Local accessor for the dry-air specific heat at constant pressure.

    Lifted out of the slow tendency so the function body stays
    Python-pure; the actual value lives in
    :mod:`legoesm.constants`.
    """
    from legoesm import constants
    return constants.c_pd


# --------------------------------------------------------------------- #
# Acoustic substep wrapper                                              #
# --------------------------------------------------------------------- #


def _halo_pad(layout, width=None):
    """``(pad, crop)`` for stencils written with periodic rolls.

    One process (``layout=None``) needs neither: the rolls wrap over the whole
    plane. A rank pads its slab from its neighbours, runs the same rolls and
    drops the ring; what the rolls wrap wrongly never leaves the ring when
    ``width`` (default ``layout.halo``) covers the stencil.
    """
    if layout is None:
        return (lambda *a: list(a)), (lambda a: a)
    from legoesm.parallel.plane_mpi import packed_exchange_halo_plane_yxz
    if width is not None:
        layout = layout._replace(halo=width)
    h = layout.halo
    return (functools.partial(packed_exchange_halo_plane_yxz, layout=layout),
            lambda a: a[h:-h, h:-h])


def padded_plane_grid(grid: PlaneGrid, halo: int) -> PlaneGrid:
    """``grid`` with the shape of a slab padded by ``halo`` on every side
    (same spacing; ``f_y`` and the coordinates stay those of the interior)."""
    return grid._replace(nx=grid.nx + 2 * halo, ny=grid.ny + 2 * halo)


def plane_acoustic_substeps(
    state: PlaneNonHydrostaticState,
    dt_s: float,
    n_substeps: int,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
    euler_config: CompressibleEulerConfig,
    grid: PlaneGrid,
    layout=None,
    eval_state: PlaneNonHydrostaticState | None = None,
    return_mass_flux: bool = False,
    slow_tend: PlaneNonHydrostaticState | None = None,
):
    """``n_substeps`` forward-backward acoustic substeps of ``dt_s`` seconds.

    Per substep:

      1. pi' from (rho', theta') via the EOS perturbation.
      2. u, v forward by the horizontal pressure gradient
         ``-c_p * theta_face * grad(pi')``.
      3. w forward and the vertical mass flux by the shared column kernel, on
         the old pressure (explicit) or on the one the horizontal flow of 2
         leaves (implicit): vertically implicit (tridiagonal; CM1 ``psolver=3`` / WRF) with
         ``semi_implicit_acoustic=True``, explicit forward-backward
         (Klemp-Wilhelmson 1978; CM1 ``psolver=2``) with ``False``. The
         explicit leg's stability bound is the COMBINED substep Courant number
         ``c_s dt_s sqrt(dx^-2 + dy^-2 + dz^-2) sqrt(1 + 2 beta) < 1``, the
         implicit one's the same without ``dz``
         (:func:`~legoesm.atmosphere.dynamics.shared.cfl_diagnostic.acoustic_substep_courant`;
         ``step`` warns above it).
      4. rho' backward with the divergence of the new winds' mass flux.
      5. rho*theta backward with that same mass flux, so ``sum(rho theta)``
         changes only by rounding and a uniform theta stays uniform.

    The pressure force and the theta flux use one theta per face, so what the
    pressure force gives the wind is exactly what the internal energy loses.
    Horizontally it is that of :func:`_theta_faces`, taken once from
    ``eval_state`` (the state the slow tendency was evaluated at; default
    ``state``) and held over the substeps; at the interfaces it is the 2-point
    mean of the current theta. What an upwind scheme adds to the centred value
    (``acoustic_theta_advection="van_leer"`` in the vertical) moves as a flux
    of enthalpy, not of theta: no wind has paid for the work a theta flux does
    against the pressure difference.

    ``substep_horizontal_acoustic=False`` leaves 2 and the horizontal parts
    of 4 and 5 to the slow tendency (grid-scale modes with both horizontal and
    vertical structure then grow at every dt tested, #82).

    ``acoustic_off_centering`` = beta damps sound waves (WRF ``smdiv``): the
    pressure force sees ``pi' + beta (pi' - pi' of the last substep)``.
    Horizontal, and vertical in the explicit leg (the implicit one is backward
    Euler, which damps by itself). The energy all damping takes, and the
    second-order error of the forward-backward step, return as heat: a substep
    keeps the total energy to third order in ``dt_s``. Continuity keeps the wind's own mass flux: scaling it by
    ``1 + beta`` instead moves mass faster than the wind.

    ``slow_tend`` (per second, laid out like the state) is added in every
    substep, as in WRF and MPAS-A. In one lump before the loop it leaves an
    energy error of first order in the time step.

    ``layout`` (multi-rank): two packed halo rounds per substep, (theta',
    rho') and the mass fluxes; the column part is local.

    ``return_mass_flux=True`` also returns, for
    :func:`plane_conservative_stage`, the time integrals of the horizontal mass
    fluxes ``Fx, Fy`` [kg/m^2/s] the continuity update applied and of the
    pressure force per volume ``-dp/dx, -dp/dy`` [N/m^3].
    """
    g = euler_config.g
    J = terrain_metric.jacobian
    beta = euler_config.acoustic_off_centering
    horizontal = getattr(euler_config, "substep_horizontal_acoustic", False)
    van_leer = (getattr(euler_config, "acoustic_theta_advection", "centered")
                == "van_leer")
    c_p = _c_pd_constant()
    dz = height_coord.dz
    theta_0 = height_coord.theta_ref
    rho_0 = height_coord.rho_ref

    u, v, w, theta_p, rho_p = (f.data for f in (
        state.u, state.v, state.w, state.theta_prime, state.rho_prime))
    implicit = euler_config.semi_implicit_acoustic
    if implicit:
        kernel = functools.partial(
            semi_implicit_acoustic_column_kernel,
            # loop-invariant bands, built once
            precomputed_tridiag=flux_form_si_bands(
                *sanitize_theta_rho(theta_0 + theta_p, rho_0 + rho_p),
                height_coord, J, dt_s, g, euler_config.implicit_buoyancy),
            si_w_vertical_filter_nu=float(getattr(
                euler_config, "si_w_vertical_filter_nu", 0.0)))
    else:
        kernel = acoustic_column_kernel
    # Frozen SAM moist buoyancy (vapour-virtual + condensate loading), applied
    # EACH substep so the condensate-loading drag balances the dry θ' buoyancy
    # at the same frequency (fixes the updraft runaway).
    ev = state if eval_state is None else eval_state
    w_force = _acoustic_moist_buoyancy_w(
        ev, height_coord, euler_config, layout)
    slow_u = slow_v = slow_theta = slow_rho = 0.0
    if slow_tend is not None:
        slow_u, slow_v, slow_theta, slow_rho = (f.data for f in (
            slow_tend.u, slow_tend.v, slow_tend.theta_prime,
            slow_tend.rho_prime))
        w_force = slow_tend.w.data + (0.0 if w_force is None else w_force)

    pad, crop = _halo_pad(layout)
    pgrid = grid if layout is None else padded_plane_grid(grid, layout.halo)
    if horizontal:
        scheme = getattr(euler_config, "horizontal_advection_scheme", "upwind1")
        theta_e, rho_e = pad(ev.theta_prime.data, ev.rho_prime.data)
        exner_e = height_coord.exner_ref + compute_exner_perturbation(
            rho_e, theta_e, height_coord)
        theta_x, theta_y = (
            _theta_faces(theta_e, theta_0, rho_0 + rho_e, exner_e, axis)
            for axis in (1, 0))
        dev_x, dev_y = (_theta_departures(theta_e, axis, scheme)
                        for axis in (1, 0))

    # what a face needs of the slow force on its wind
    slow_x, slow_y = (pad(slow_u, slow_v) if horizontal and slow_tend is not None
                      else (0.0, 0.0))
    n_sub = int(n_substeps)
    sums = tuple(jnp.zeros_like(u) for _ in range(4)) if return_mass_flux else ()
    local = crop if horizontal else (lambda a: a)

    def _one_substep(carry, *, use_pi_last: bool):
        u_c, v_c, w_c, theta_p_c, rho_p_c, pi_last_c, sums_c = carry
        theta_p_pad, rho_p_pad = (
            pad(theta_p_c, rho_p_c) if horizontal else (theta_p_c, rho_p_c))
        pi_p = compute_exner_perturbation(rho_p_pad, theta_p_pad, height_coord)
        exner = height_coord.exner_ref + local(pi_p)
        pi_damp = (None if beta == 0.0 or not use_pi_last
                   else beta * (pi_p - pi_last_c))
        # rho * (theta_new - theta) = -dt (div(F theta_face) - theta div F):
        # the increment, so that fp32 keeps it.
        div, gain, dtheta = -slow_rho, 0.0, slow_theta
        theta, rho = theta_0 + theta_p_c, rho_0 + rho_p_c
        slow_rt = dt_s * (slow_rho * theta + rho * slow_theta)
        heat = 0.0
        if horizontal:
            rho_pad = sanitize_theta_rho(
                theta_0 + theta_p_pad, rho_0 + rho_p_pad)[1]
            rho_x = interp_cell_to_xface_vlast(rho_pad, pgrid)
            rho_y = interp_cell_to_yface_vlast(rho_pad, pgrid)
            dpi_x = grad_x_vlast(pi_p, pgrid)
            dpi_y = grad_y_vlast(pi_p, pgrid)
            du = -c_p * (theta_0 + theta_x) * dpi_x
            dv = -c_p * (theta_0 + theta_y) * dpi_y
            exner_pad = exner if layout is None else (height_coord.exner_ref + pi_p)
            need_dp_dpi = return_mass_flux or (pi_damp is not None)
            if need_dp_dpi:
                # c_p rho theta: dp = c_p rho theta dpi
                dp_dpi = c_p * rho_pad * (theta_0 + theta_p_pad)
            if return_mass_flux:
                push_x = -dpi_x * interp_cell_to_xface_vlast(dp_dpi, pgrid) * (
                    1.0 + _chord_excess(exner_pad, 1))
                push_y = -dpi_y * interp_cell_to_yface_vlast(dp_dpi, pgrid) * (
                    1.0 + _chord_excess(exner_pad, 0))
            damp_x = damp_y = 0.0
            if pi_damp is not None:
                damp_x = -grad_x_vlast(dp_dpi * pi_damp, pgrid)
                damp_y = -grad_y_vlast(dp_dpi * pi_damp, pgrid)
                if return_mass_flux:
                    push_x, push_y = push_x + damp_x, push_y + damp_y
                damp_x, damp_y = damp_x / rho_x, damp_y / rho_y
                du, dv = du + damp_x, dv + damp_y
            u_c = u_c + dt_s * (crop(du) + slow_u)
            v_c = v_c + dt_s * (crop(dv) + slow_v)
            # backward: density at the start of the substep, new winds
            fx = crop(rho_x) * u_c
            fy = crop(rho_y) * v_c
            fx_pad, fy_pad = pad(fx, fy)
            div_flux = crop(divergence_vlast(fx_pad, fy_pad, pgrid))
            div = div + div_flux
            gain = theta_p_c * div_flux - crop(divergence_vlast(
                fx_pad * theta_x, fy_pad * theta_y, pgrid))
            if scheme != "centered":
                gain = gain + crop(_enthalpy_flux_gain(
                    _upwind_flux(fx_pad, dev_x), _upwind_flux(fy_pad, dev_y),
                    exner_pad, pgrid))
            # Energy [J/m^3] the substep would lose. The pressure force p takes
            # rho u_new p from the internal energy and gives the wind
            # rho (u_old + u_new) p / 2, the share of p in the kinetic energy;
            # damping takes its work. rho theta: see the end of the substep.
            lost_x = 0.5 * dt_s * rho_x * du * (du + slow_x) - fx_pad * damp_x
            lost_y = 0.5 * dt_s * rho_y * dv * (dv + slow_y) - fy_pad * damp_y
            heat = dt_s * crop(interp_xface_to_cell_vlast(lost_x, pgrid)
                               + interp_yface_to_cell_vlast(lost_y, pgrid))
            if return_mass_flux:
                sums_c = tuple(
                    a + dt_s * b for a, b in zip(
                        sums_c, (fx, fy, crop(push_x), crop(push_y)),
                    )
                )
        else:
            u_c, v_c = u_c + dt_s * slow_u, v_c + dt_s * slow_v
        if implicit:
            # The implicit w answers the pressure AFTER the horizontal flow
            # (WRF, MPAS-A, ICON). Solved on the old pressure it fights a
            # vertical convergence the horizontal flow has already carried
            # off: a vertical viscosity of c_s^2 dt_s on every updraft.
            moved_rt = dt_s * (gain - (div + slow_rho) * theta)
            rho_p_c = rho_p_c - dt_s * div
            theta_p_c = theta_p_c + dt_s * (gain / (rho_0 + rho_p_c) + dtheta)
            div, gain, dtheta = 0.0, 0.0, 0.0
            theta, rho = theta_0 + theta_p_c, rho_0 + rho_p_c
        if w_force is not None:     # before the kernel: the mass flux feels it
            w_c = (w_c + dt_s * w_force).at[..., 0].set(0.0).at[..., -1].set(0.0)
        w_slow = w_c
        explicit_damp = ({} if pi_damp is None or implicit
                         else {"pi_damp": local(pi_damp)})
        w_c, rho_w, rho_p_new, lost = kernel(
            w_c, theta_p_c, rho_p_c, height_coord, J, dt_s, 0.0, g,
            flux_form=True, **explicit_damp)
        rho_p_new = rho_p_new - dt_s * div
        gain = gain + _vertical_flux_transport(
            theta, rho_w[..., 1:-1], dz) / J[..., None]
        if w_force is not None:
            lost = lost + 0.5 * dt_s * (
                interface_mean(rho, dz) * (w_c - w_slow)[..., 1:-1]
                * w_force[..., 1:-1])
        heat = heat + _interface_to_full(lost, height_coord)
        if van_leer:
            departure = rho_w[..., 1:-1] * (
                tracer_vertical_face_value(
                    theta[..., None], rho_w[..., None], "van_leer")[..., 1:-1, 0]
                - 0.5 * (theta[..., :-1] + theta[..., 1:]))
            enthalpy = jnp.pad(
                departure * 0.5 * (exner[..., :-1] + exner[..., 1:]),
                ((0, 0),) * (w_c.ndim - 1) + ((1, 1),))
            gain = gain + (enthalpy[..., 1:] - enthalpy[..., :-1]) / (
                exner * dz * J[..., None])
        # A flux takes c_p pi drt at the pressure its force is taken at: the
        # old one, for the implicit w the new one, for a slow source the mean.
        # The internal energy changes by the curve between the two.
        drt = (rho_p_new - rho_p_c) * theta + dt_s * (gain + rho * dtheta)
        total, old_less_new = (
            (moved_rt + slow_rt + drt, moved_rt - drt) if implicit
            else (drt, drt - slow_rt))
        heat = heat - _internal_energy_curvature(
            total * old_less_new, rho * theta, exner)
        theta_p_c = theta_p_c + (dt_s * gain + heat / (c_p * exner)) / (
            rho_0 + rho_p_new) + dt_s * dtheta
        return (u_c, v_c, w_c, theta_p_c, rho_p_new, pi_p, sums_c)

    if n_sub > 0:
        # Peel substep 0 (where pi_last is None / damping inactive) so
        # subsequent substeps carry uniform shapes/dtypes inside lax.fori_loop
        # (cutting compile time & generated code size on serial runs; multi-rank
        # keeps the Python loop for mpi4jax token threading, and mixed-dtype
        # states whose carry dtypes can promote on later substeps fall back to
        # the Python loop safely).
        carry = _one_substep(
            (u, v, w, theta_p, rho_p, None, sums), use_pi_last=False,
        )
        if n_sub > 1:
            carry_leaves = jax.tree.leaves(carry)
            dt0 = carry_leaves[0].dtype
            uniform_carry = all(a.dtype == dt0 for a in carry_leaves)
            if uniform_carry:
                inv_refs = [
                    theta_0, rho_0, height_coord.exner_ref, J, dt_s, beta,
                    c_p, g, dz,
                    slow_u, slow_v, slow_theta, slow_rho, w_force,
                ]
                if horizontal:
                    inv_refs.extend([pgrid.dx, pgrid.dy, theta_x, theta_y, slow_x, slow_y])
                    inv_refs.extend(dev_x)
                    inv_refs.extend(dev_y)
                for ref in inv_refs:
                    # Pass ``ref`` (not ``ref.dtype``) so JAX weak-typed scalars
                    # (e.g. a dynamic Python float dt under x64 with an fp32
                    # state) do not falsely force fallback, while strong NumPy /
                    # JAX fp64 scalars (e.g. np.float64 damping beta) do.
                    if hasattr(ref, "dtype") and jnp.result_type(dt0, ref) != dt0:
                        uniform_carry = False
                        break
            if layout is None and uniform_carry:
                carry = jax.lax.fori_loop(
                    1, n_sub,
                    lambda _i, c: _one_substep(c, use_pi_last=True),
                    carry,
                )
            else:
                for _ in range(1, n_sub):
                    carry = _one_substep(carry, use_pi_last=True)
        u, v, w, theta_p, rho_p, _pi_last, sums = carry

    out = state._replace(
        u=state.u.replace(data=u),
        v=state.v.replace(data=v),
        w=state.w.replace(data=w),
        theta_prime=state.theta_prime.replace(data=theta_p),
        rho_prime=state.rho_prime.replace(data=rho_p),
    )
    return (out, tuple(sums)) if return_mass_flux else out


def tracer_vertical_face_value(f, flux, scheme):
    """Tracer value at the ``nlev+1`` interfaces (index 0 = top). ``flux`` is
    the upward mass flux; its sign picks the donor cell. Lid values are unused
    (zero flux there)."""
    nlev = f.shape[-2]
    pad = ((0, 0),) * (f.ndim - 2) + ((2, 2), (0, 0))
    fp = jnp.pad(f, pad, mode="edge")
    f_above, f_below = fp[..., 1:nlev + 2, :], fp[..., 2:nlev + 3, :]
    if scheme == "centered":
        return 0.5 * (f_above + f_below)
    from legoesm.core.flux_limiters import van_leer_face_values
    # Increasing index is downward, so downward flow (flux <= 0) is the
    # positive-velocity branch of the shared reconstruction.
    phi_pos, phi_neg = van_leer_face_values(
        fp[..., 0:nlev + 1, :], f_above, f_below, fp[..., 3:nlev + 4, :])
    return jnp.where(flux <= 0.0, phi_pos, phi_neg)


def plane_conservative_stage(
    base: PlaneNonHydrostaticState,
    eval_state: PlaneNonHydrostaticState,
    state_slow: PlaneNonHydrostaticState,
    acoustic_out,
    slow_tend: PlaneNonHydrostaticState,
    dt_eff: float,
    grid: PlaneGrid,
    height_coord: HeightCoordinate,
    config: CompressibleEulerConfig,
    layout=None,
    transport_steps: int = 1,
) -> PlaneNonHydrostaticState:
    """Mass-conserving end of one split-explicit RK stage: tracers (#2641) and
    horizontal momentum.

    The slow tendency moved the winds with the mass flux of the evaluation
    state, the acoustic loop moved the air with its own.
    :func:`_wind_on_stage_flux` settles the difference, so that ``sum(rho u)``
    changes by the slow forces alone, to rounding.

    MPAS-A / WRF: tracers ride the mass flux continuity used over the stage,
    reconstructed from the evaluation state, in flux form::

        (rho q)_out = rho_base q_base - div_h(F_h q_f)
                      + [G q_f]_below - [G q_f]_above + dt_eff rho_eval dq_slow

    ``F_h`` is ``dt_eff * rho_face * u`` at the evaluation state (the slow
    continuity flux), or the acoustic accumulation ``Fx, Fy`` returned
    with the state when the horizontal is substepped; ``G`` is the
    time-integrated upward mass flux, recovered exactly from the acoustic
    density change because vertical acoustic continuity is a pure flux
    divergence between rigid lids. ``dq_slow`` carries SGS and physics.
    Tracer mass ``sum(rho q dV)`` is conserved to round-off; a uniform ``q``
    stays uniform unless a non-flux term (sponge, physics, mass fixer)
    changes ``rho``. Flat terrain only (J = 1, asserted at model
    construction). ``layout`` (multi-rank) pads with the packed halo
    exchange; serial pads periodically.

    A cell cannot send out more tracer than it has when the fluxes carry the
    ``q`` of the state they are taken from: ``eval_state`` is ``base``, or
    (Shu-Osher) a part of it. ``ws_rk3`` steps from ``base`` with the fluxes
    of a later state, so there the caller passes the tracers of ``base`` and,
    for the last stage, ``transport_steps=3``: SSP-RK3 over the stage on its
    frozen mass flux, third order in ``q`` and as positive as one step.
    """
    pad, crop = _halo_pad(layout)
    h = 2 if layout is None else layout.halo
    pgrid = grid if layout is None else padded_plane_grid(grid, h)
    rho_0 = height_coord.rho_ref
    dz = height_coord.dz
    if isinstance(acoustic_out, PlaneNonHydrostaticState):
        out, flux, push = acoustic_out, None, None
        _, rho_e_flux = sanitize_theta_rho(
            height_coord.theta_ref + eval_state.theta_prime.data,
            rho_0 + eval_state.rho_prime.data,
        )
        rho_pad, u_pad, v_pad = pad(
            rho_e_flux, eval_state.u.data, eval_state.v.data)
        fx_pad = dt_eff * interp_cell_to_xface_vlast(rho_pad, pgrid) * u_pad
        fy_pad = dt_eff * interp_cell_to_yface_vlast(rho_pad, pgrid) * v_pad
        # The slow horizontal flux already reached rho via the slow tendency.
        drho_vert = out.rho_prime.data - state_slow.rho_prime.data
    else:
        out, (*flux, push_x, push_y) = acoustic_out
        push = push_x, push_y
        fx_pad, fy_pad = pad(*flux)
        drho_vert = (out.rho_prime.data - state_slow.rho_prime.data
                     + crop(divergence_vlast(fx_pad, fy_pad, pgrid)))
    # Upward mass through interface j (0 = top) = column gain above it.
    g_inner = jnp.cumsum(drho_vert * dz, axis=-1)[..., :-1]
    out = _wind_on_stage_flux(
        base, eval_state, state_slow, out, flux, g_inner, push, slow_tend,
        dt_eff, grid, height_coord, layout)

    ny, nx, nlev, n_tr = base.tracers.data.shape
    if n_tr == 0:
        return out
    if config.hyperdiff_rho_coeff > 0.0:
        # The air rho' hyperdiffusion moved brings its tracers along.
        pad2, crop2 = _halo_pad(layout, 2)
        grid2 = grid if layout is None else padded_plane_grid(grid, 2)
        lap_rho = laplacian_vlast(pad2(eval_state.rho_prime.data)[0], grid2)
        diff_x, diff_y = pad(*(
            dt_eff * config.hyperdiff_rho_coeff * crop2(grad(lap_rho, grid2))
            for grad in (grad_x_vlast, grad_y_vlast)))
        fx_pad, fy_pad = fx_pad + diff_x, fy_pad + diff_y
    pad_w = ((0, 0),) * (g_inner.ndim - 1) + ((1, 1),)
    g_flux = jnp.pad(g_inner, pad_w)[..., None]          # (ny, nx, nlev+1, 1)
    fx, fy = fx_pad[..., None], fy_pad[..., None]

    scheme = getattr(config, "horizontal_advection_scheme", "upwind1")
    h_scheme = "van_leer" if scheme == "weno5" else scheme
    v_scheme = getattr(config, "vertical_tracer_advection", "centered")
    if h_scheme == "van_leer" and h < 2:
        # A narrower halo would give the two ranks of a seam face different
        # face values, and tracer mass would leak at rank boundaries.
        raise ValueError(
            f"van_leer tracer faces need a halo of 2; layout.halo={h}.")
    rho_b, rho_e, rho_o = (
        plane_total_density(x, height_coord)[..., None]
        for x in (base, eval_state, out))
    source = dt_eff * rho_e * slow_tend.tracers.data

    def moved(q):
        """Tracer mass the stage brings into each cell when ``q`` rides it."""
        # The packed exchange needs equal-shape slabs: tracers go separately.
        q_pad = pad(q.reshape(ny, nx, nlev * n_tr))[0]
        q_pad = q_pad.reshape(q_pad.shape[:2] + (nlev, n_tr))
        # Roll-based faces on the padded slab: only the outer ring wraps
        # wrongly, and the interior divergence never reads it.
        tx = fx * _face_value(q_pad, fx, 1, h_scheme)
        ty = fy * _face_value(q_pad, fy, 0, h_scheme)
        div_h = crop(
            (jnp.roll(tx, -1, axis=1) - tx) / pgrid.dx
            + (jnp.roll(ty, -1, axis=0) - ty) / pgrid.dy
        )
        gq = g_flux * tracer_vertical_face_value(q, g_flux, v_scheme)
        return (gq[..., 1:, :] - gq[..., :-1, :]) / dz[:, None] - div_h + source

    mq_b = rho_b * base.tracers.data
    mq = mq_b + moved(eval_state.tracers.data)
    if transport_steps == 3:
        # each step starts with the tracers and the air of the one before
        mq = mq_b + 0.25 * (mq + moved(mq / rho_o) - mq_b)
        mq = mq_b + 2.0 / 3.0 * (mq + moved(mq / (0.5 * (rho_b + rho_o))) - mq_b)
    elif transport_steps != 1:
        raise ValueError(f"transport_steps={transport_steps}: 1 or 3")
    return out._replace(tracers=out.tracers.replace(data=mq / rho_o))


def _wind_on_stage_flux(base, eval_state, state_slow, out, flux, flux_z, push,
                        slow_tend, dt_eff, grid, height_coord, layout):
    """``u`` and ``v`` of ``out`` with their momentum in flux form.

    Wanted, with ``m`` the mass of a wind's control volume, ``F`` the stage's
    time-integrated mass flux (``flux = (Fx, Fy)`` of the acoustic loop, or
    ``None`` when the slow tendency moved the air horizontally; ``flux_z``
    upward at the inner interfaces), ``S`` the slow forces and ``push`` the
    time-integrated pressure force of the acoustic loop::

        m_out u_out = m_base u_base - div(F u_face) + dt S + push

    The slow tendency ``du`` gave ``dt du`` with the flux ``F_e`` and mass
    ``m_e`` of the evaluation state. The rest, all of it from quantities a
    stage apart (second order in dt), is::

        m_out du_rest = (u_base - u_e) (m_base - m_out)
                        - [div(dF u_e) - u_e div dF] + dt (m_e - m_out) du,

    ``dF = F - dt F_e``, with centred face values; the loop pushed the wind
    ``u_loop`` from ``u_slow`` with the density and theta of other moments, so
    ``push - m_out (u_loop - u_slow)`` comes on top.
    """
    dz = height_coord.dz
    pad, crop = _halo_pad(layout, 2)
    pgrid = grid if layout is None else padded_plane_grid(grid, 2)
    (rho_b, rho_e, rho_o, u_b, u_e, du, v_b, v_e, dv) = pad(
        *(plane_total_density(s, height_coord) for s in (base, eval_state, out)),
        base.u.data, eval_state.u.data, slow_tend.u.data,
        base.v.data, eval_state.v.data, slow_tend.v.data)
    # one level less than the rest: its own exchange
    dflux_z, = pad(flux_z - dt_eff * interface_mean(
        plane_total_density(eval_state, height_coord), dz)
        * eval_state.w.data[..., 1:-1])
    dflux_x = dflux_y = jnp.zeros_like(u_e)
    if flux is not None:
        dflux_x, dflux_y = pad(*flux)
        dflux_x = dflux_x - dt_eff * interp_cell_to_xface_vlast(
            rho_e, pgrid) * u_e
        dflux_y = dflux_y - dt_eff * interp_cell_to_yface_vlast(
            rho_e, pgrid) * v_e

    def rest(to_face, f_b, f_e, df, push=None, pushed=None):
        moved = _flux_transport(
            f_e, to_face(dflux_x, pgrid), to_face(dflux_y, pgrid), pgrid,
            "centered")[0] + _vertical_flux_transport(
                f_e, to_face(dflux_z, pgrid), dz)
        m_out = to_face(rho_o, pgrid)
        settled = crop(((f_b - f_e) * (to_face(rho_b, pgrid) - m_out) + moved
                        + dt_eff * (to_face(rho_e, pgrid) - m_out) * df)
                       / m_out)
        if push is None:
            return settled
        return settled + (push / crop(m_out) - pushed)

    x_push = y_push = ()
    if push is not None:
        x_push = push[0], out.u.data - state_slow.u.data
        y_push = push[1], out.v.data - state_slow.v.data
    return out._replace(
        u=out.u.replace(data=out.u.data + rest(
            interp_cell_to_xface_vlast, u_b, u_e, du, *x_push)),
        v=out.v.replace(data=out.v.data + rest(
            interp_cell_to_yface_vlast, v_b, v_e, dv, *y_push)))


def _blend_momentum(x, y, b, out, grid, height_coord, layout):
    """Runge-Kutta blend ``out = (1 - b) x + b y`` with its winds blended as
    momentum, ``m_out u_out = (1 - b) m_x u_x + b m_y u_y``. The kinetic energy
    a blend takes stays out: it cancels what the forward-Euler stages gain."""
    pad, crop = _halo_pad(layout, 1)
    pgrid = grid if layout is None else padded_plane_grid(grid, 1)
    rho_y, rho_o = (plane_total_density(s, height_coord) for s in (y, out))
    padded = pad(rho_y, rho_o)

    def blend(name, m_y, m_o):
        field = getattr(out, name)
        a = getattr(x, name).data
        return {name: field.replace(data=(
            a + b * m_y / m_o * (getattr(y, name).data - a)
            ).astype(field.data.dtype))}

    ends = ((0, 0),) * (rho_o.ndim - 1) + ((1, 1),)     # w = 0 at the lids
    return out._replace(
        **blend("u", *(crop(interp_cell_to_xface_vlast(r, pgrid))
                       for r in padded)),
        **blend("v", *(crop(interp_cell_to_yface_vlast(r, pgrid))
                       for r in padded)),
        **blend("w", *(jnp.pad(interface_mean(r, height_coord.dz), ends,
                               constant_values=1.0) for r in (rho_y, rho_o))))


def plane_total_density(state, height_coord):
    """``rho_ref + rho'`` summed in the widest of the two and the tracers'
    dtype: mixed precision (fp32 storage, fp64 tracers inside the step) gets
    the fp64 density that ``rho*q`` is measured with; otherwise this is
    exactly the plain sum."""
    rho_p = state.rho_prime.data
    dt = jnp.result_type(height_coord.rho_ref, rho_p, state.tracers.data)
    return height_coord.rho_ref.astype(dt) + rho_p.astype(dt)


def _hold_scalar_mass(state, rho_before, height_coord):
    """Rescale theta and ``q`` so a density-only mass fix leaves ``rho*theta``
    and ``rho*q`` unchanged."""
    ratio = rho_before / plane_total_density(state, height_coord)
    theta_p = state.theta_prime.data
    # theta_ref (ratio - 1) last: exactly theta' when nothing was fixed
    return state._replace(
        theta_prime=state.theta_prime.replace(
            data=(theta_p * ratio + height_coord.theta_ref * (ratio - 1.0)
                  ).astype(theta_p.dtype)),
        tracers=state.tracers.replace(
            data=state.tracers.data * ratio[..., None]))


def validate_plane_config(config: CompressibleEulerConfig) -> None:
    """Reject ``CompressibleEulerConfig`` flags unsupported in PR2b.

    Raises :class:`NotImplementedError` with a clear pointer to which
    later PR enables the flag, so users see a single source of truth
    instead of obscure runtime errors deep in the dycore.

    Supported in PR2b:
    - ``g``, ``n_acoustic_substeps``, ``small_earth_factor``
    - ``use_coriolis``
    - ``acoustic_off_centering``
    - ``fix_mass``, ``anchor_mass_to_initial``
    - ``outer_integrator`` (``ws_rk3``, ``ssp_rk3``, ``ssp_rk34``)

    Unsupported in PR2b (raise):
    - ``semi_implicit_acoustic`` — needs tridiagonal column solve in
      the plane wrapper (lands in PR3 alongside hyperdiffusion).
    - ``sponge_coeff > 0`` — sponge layer lands with PR2c validation
      benchmarks (rising-thermal / Straka use a top sponge).
    - ``hyperdiff_coeff / hyperdiff_rho_coeff / hyperdiff_w_coeff > 0``
      — biharmonic damping lands in PR3.
    """
    # semi_implicit_acoustic now supported via
    # plane_acoustic_substeps (per-column Thomas solve
    # using the shared semi_implicit_acoustic_column_kernel).
    # ``sponge_coeff > 0``: the top sponge acts on ``w`` after the RK step
    # (``_split_step``), or with ``sponge_w_only=False`` on all fields inside
    # the slow tendency; both use the shared ``sponge_profile`` taper.
    # ``hyperdiff_coeff`` and friends are now supported (PR3a) — the
    # biharmonic ``-coeff * Lap(Lap(field))`` term is added to the
    # slow tendency in
    # :func:`plane_compressible_euler_slow_tendencies`. Setting all
    # three to zero (the ``CompressibleEulerConfig`` default for
    # plane-friendly setups) reproduces the PR2b behaviour exactly.
    # Negative coefficients would invert the damping sign and produce
    # exponential growth — almost certainly a user error — so reject
    # them up front rather than silently treating them as off.
    # substep_horizontal_acoustic moves the horizontal PG + continuity
    # OUT of the slow tendency into the full-split acoustic substep
    # (plane_acoustic_substeps), whose vertical leg is
    # implicit (semi_implicit_acoustic=True) or explicit forward-backward
    # (False, Klemp-Wilhelmson / CM1 psolver=2). Both combinations are
    # supported; the step dispatch routes every substep_horizontal_acoustic
    # config there, so the horizontal PG is never dropped.
    for name, value in (
        ("hyperdiff_coeff", config.hyperdiff_coeff),
        ("hyperdiff_rho_coeff", config.hyperdiff_rho_coeff),
        ("hyperdiff_w_coeff", config.hyperdiff_w_coeff),
    ):
        if value < 0.0:
            raise ValueError(
                f"{name}={value!r} must be non-negative; biharmonic "
                "hyperdiffusion damps only with a positive coefficient. "
                "Pass 0.0 to disable."
            )
    if config.smagorinsky_cs < 0.0:
        raise ValueError(
            f"smagorinsky_cs={config.smagorinsky_cs!r} must be "
            "non-negative; Smagorinsky-Lilly K_m = (C_s Δ)^2 |S| "
            "only damps for C_s >= 0. Pass 0.0 to disable."
        )
    if config.smagorinsky_cs > 0.0 and config.smagorinsky_prandtl <= 0.0:
        raise ValueError(
            f"smagorinsky_prandtl={config.smagorinsky_prandtl!r} must "
            "be > 0 when smagorinsky_cs > 0; K_h = K_m / Pr inverts "
            "or NaNs for Pr <= 0."
        )
    closure = getattr(config, "turbulence_closure", "smagorinsky")
    if closure not in _VALID_TURBULENCE_CLOSURES:
        raise ValueError(
            f"turbulence_closure={closure!r} invalid; use 'smagorinsky' "
            "(CRM/LES eddy viscosity, SAM-faithful default), 'vreman' (optional "
            "Vreman-2004 eddy viscosity), 'amd' (optional Anisotropic "
            "Minimum-Dissipation eddy viscosity), 'molecular' (DNS molecular "
            "viscosity), or 'none' (inviscid)."
        )
    if closure == "amd":
        if getattr(config, "amd_c", 0.0) <= 0.0:
            raise ValueError(
                f"amd_c={getattr(config, 'amd_c', 0.0)!r} must be > 0 for "
                "turbulence_closure='amd' (modified Poincaré const, e.g. 0.3)."
            )
        if getattr(config, "smagorinsky_dynamic", False):
            raise ValueError(
                "turbulence_closure='amd' is incompatible with "
                "smagorinsky_dynamic=True (AMD is an inherently static, "
                "self-contained closure — there is no dynamic-coefficient path)."
            )
        if config.smagorinsky_prandtl <= 0.0:
            raise ValueError(
                f"smagorinsky_prandtl={config.smagorinsky_prandtl!r} must be > 0 "
                "for turbulence_closure='amd' (K_h = K_m / Pr)."
            )
    if closure == "vreman":
        if config.vreman_c <= 0.0:
            raise ValueError(
                f"vreman_c={config.vreman_c!r} must be > 0 for "
                "turbulence_closure='vreman' (e.g. 0.07 ≈ 2.5·C_s²)."
            )
        if getattr(config, "smagorinsky_dynamic", False):
            raise ValueError(
                "turbulence_closure='vreman' is incompatible with "
                "smagorinsky_dynamic=True (Vreman is an inherently static, "
                "self-contained closure — there is no dynamic-coefficient path)."
            )
        if config.smagorinsky_prandtl <= 0.0:
            raise ValueError(
                f"smagorinsky_prandtl={config.smagorinsky_prandtl!r} must be > 0 "
                "for turbulence_closure='vreman' (K_h = K_m / Pr)."
            )
    if closure == "molecular":
        if getattr(config, "molecular_viscosity", 0.0) <= 0.0:
            raise ValueError(
                f"molecular_viscosity={getattr(config, 'molecular_viscosity', 0.0)!r}"
                " must be > 0 for turbulence_closure='molecular' (DNS); set e.g."
                " constants.nu_air = 1.5e-5 m^2/s."
            )
        if getattr(config, "molecular_prandtl", 0.0) <= 0.0:
            raise ValueError(
                f"molecular_prandtl={getattr(config, 'molecular_prandtl', 0.0)!r} "
                "must be > 0; the DNS heat/scalar diffusivity K_h = nu / Pr "
                "inverts or NaNs for Pr <= 0."
            )
        if not getattr(config, "sgs_vertical_diffusion", False):
            import warnings
            warnings.warn(
                "turbulence_closure='molecular' (DNS) with "
                "sgs_vertical_diffusion=False applies the molecular viscosity in "
                "the HORIZONTAL only; the vertical nu d^2/dz^2 leg is OFF, so this "
                "is NOT a full 3-D DNS. Set sgs_vertical_diffusion=True for the "
                "complete molecular operator (1/rho) d_z(rho nu d_z phi).",
                stacklevel=2,
            )


# --------------------------------------------------------------------- #
# Driver class                                                          #
# --------------------------------------------------------------------- #


class PlaneCompressibleEulerModel:
    """Outer driver for the doubly-periodic plane NH compressible Euler dycore.

    PR2b MVP. The dycore is reachable only by direct construction
    (no public-config grid literal yet — that lands in PR2c). Tracer
    transport, sponge, hyperdiffusion, semi-implicit acoustic, and
    sloped terrain are explicitly rejected at construction time so
    users see a single source of truth for the supported feature set.

    Parameters
    ----------
    grid : PlaneGrid
    height_coord : HeightCoordinate
    terrain_metric : TerrainMetric
        Must be flat — ``J == 1`` and ``z_s == 0`` everywhere.
    config : CompressibleEulerConfig, optional
        Defaults to a permissive setup; the constructor enforces every
        PR2b restriction explicitly via :func:`validate_plane_config`.

    Examples
    --------
    >>> grid = create_plane_grid(nx=16, ny=16, nlev=10,
    ...                          dx=1.0e3, dy=1.0e3)
    >>> height_coord = create_height_coordinate(grid.nlev, H=20.0e3)
    >>> terrain = make_flat_plane_terrain_metric(grid, height_coord)
    >>> model = PlaneCompressibleEulerModel(grid, height_coord, terrain)
    >>> state = make_rest_state(grid, height_coord)
    >>> next_state = model.step(state, dt=1.0)
    """

    def __init__(
        self,
        grid: PlaneGrid,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
        config: CompressibleEulerConfig | None = None,
    ):
        if not isinstance(grid, PlaneGrid):
            raise TypeError(
                f"PlaneCompressibleEulerModel expects a PlaneGrid; "
                f"got {type(grid).__name__}"
            )
        _assert_flat_terrain(terrain_metric)
        if config is None:
            config = CompressibleEulerConfig()
        validate_plane_config(config)
        if config.mixed_precision and not jax.config.jax_enable_x64:
            raise ValueError("mixed_precision needs jax_enable_x64=True: its fp64 "
                             "acoustic substeps and fixer sums would silently run fp32")
        self.grid = grid
        self.height_coord = height_coord
        self.terrain_metric = terrain_metric
        self.config = config
        self._sound_dt_checked: float | None = None
        self._target_mass: jax.Array | None = None
        # Eagerly precomputed state-independent mass integral
        # sum(rho_ref * J * area_T * dz). Computed HERE (outside any
        # trace) so its bits match the eagerly computed target mass at
        # rest; inside _step_jit it is embedded as a literal constant
        # (an in-trace recompute would be const-folded by XLA with a
        # different accumulation order — see
        # fix_mass_nonhydrostatic_plane). Constant for the model's
        # lifetime, so no reset needed (unlike _target_mass). Only the
        # fix_mass branch of _step_jit reads it, so skip the device
        # reduction when the fixer is off (static config value —
        # feature-gate Python `if`, not jnp.where). The fixer itself
        # tolerates None (computes inline), so this never traps.
        self._background_mass: jax.Array | None = (
            _plane_weighted_mass_sum(
                height_coord.rho_ref.astype(jnp.float64), grid, height_coord,
                terrain_metric)
            if config.fix_mass and config.mixed_precision
            else _plane_background_mass(grid, height_coord, terrain_metric)
            if config.fix_mass else None
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def precompute_target_mass(
        self,
        state: PlaneNonHydrostaticState,
    ) -> None:
        """Cache target dry mass from ``state`` for fix_mass use under JIT.

        ``step()`` lazily caches ``_target_mass`` from its first input,
        which leaks the traced array when called inside ``jax.lax.scan``
        with ``fix_mass=True``. Calling this method BEFORE the scan
        pre-populates the cache with a concrete (non-traced) array, so
        the scan body sees a closed-over constant.

        Usage::

            model._target_mass = None  # if already set
            model.precompute_target_mass(initial_state)
            out = jax.lax.scan(lambda s,_: (model.step(s, dt), None),
                               initial_state, None, length=N)[0]

        Required when fix_mass=True + anchor_mass_to_initial=True is
        combined with lax.scan-based time integration.
        """
        if self.config.fix_mass:
            self._target_mass = compute_dry_mass_plane(
                _to_fp64(state) if self.config.mixed_precision else state,
                self.grid, self.height_coord, self.terrain_metric,
            )
            self._cache_target_anomaly(
                _to_fp64(state) if self.config.mixed_precision else state)

    def _warn_unstable_sound_step(self, dt) -> None:
        """Warn, once per concrete ``dt``, when a sound substep is above its
        limit for the reference column.  A traced ``dt`` is not checked."""
        if isinstance(dt, jax.core.Tracer) or dt == self._sound_dt_checked:
            return
        self._sound_dt_checked = dt
        cfg = self.config
        with jax.ensure_compile_time_eval():
            courant = acoustic_substep_courant(
                self.height_coord, self.grid, dt, cfg.n_acoustic_substeps,
                horizontal=cfg.substep_horizontal_acoustic,
                vertical=not cfg.semi_implicit_acoustic,
                off_centering=cfg.acoustic_off_centering)
        if not isinstance(courant, jax.core.Tracer) and float(courant) > 1.0:
            import warnings
            warnings.warn(
                f"sound Courant number {float(courant):.2f} > 1 at dt={dt} s with "
                f"n_acoustic_substeps={cfg.n_acoustic_substeps}: the step is "
                f"unstable; take dt <= {0.95 * float(dt) / float(courant):.3g} s or at "
                f"least {math.ceil(cfg.n_acoustic_substeps * float(courant) / 0.95)} "
                "substeps.", RuntimeWarning, stacklevel=3)

    def _cache_target_anomaly(self, state) -> None:
        """Cache the anchor's rho' integral next to the total it belongs to.

        The fixer works in anomaly form; handing it ``target - B`` instead
        carries the rounding of the ~1e14 total (float32: 2e-6 kg/m3 off,
        a one-time ~6e-6 relative dry-mass jump at the first fixer call).
        """
        self._target_anomaly = (self._target_mass, _plane_weighted_mass_sum(
            state.rho_prime.data, self.grid, self.height_coord,
            self.terrain_metric,
        ))

    def _fixer_target(self, target, state):
        """Anomaly-form fixer target for the total ``target``: the cached
        anchor anomaly when it belongs to ``target``; the pre-step anomaly of
        ``state`` when no target is set (``None``: hold the pre-step mass);
        else (a caller-set total, anchored or not) ``target - B``."""
        cached = getattr(self, "_target_anomaly", None)
        if cached is not None and cached[0] is target:
            return cached[1]
        if target is None:
            return _plane_weighted_mass_sum(
                state.rho_prime.data, self.grid, self.height_coord,
                self.terrain_metric,
            )
        return target - self._background_mass

    def step(
        self,
        state: PlaneNonHydrostaticState,
        dt: float,
        physics_fn=None,
    ) -> PlaneNonHydrostaticState:
        """Advance the dycore by ``dt`` seconds.

        Calls the shared split-explicit driver (``config.outer_integrator``)
        under the hood.  Warns when the sound substep is too long.

        Parameters
        ----------
        state : PlaneNonHydrostaticState
            Current prognostic state.
        dt : float
            Outer time step in seconds.
        physics_fn : callable, optional
            Physics tendency callable (PR3d). Signature
            ``physics_fn(state, grid, height_coord, terrain_metric) ->
            PlaneNonHydrostaticTendencies``. Added to the slow
            tendency once per outer RK stage (matches MPAS / cubed-
            sphere convention). ``None`` (default) skips the call.

        Returns
        -------
        PlaneNonHydrostaticState
            State after one full step with acoustic substeps.
        """
        # NH plane does not thread a PhysicsState carry — refuse a stateful
        # make_physics fn rather than silently reseed (#405/#413).
        refuse_unthreaded_stateful_physics(
            physics_fn, None, where="NH plane step()")
        self._warn_unstable_sound_step(dt)
        mass_state = _to_fp64(state) if self.config.mixed_precision else state
        if self.config.fix_mass and self.config.anchor_mass_to_initial:
            if self._target_mass is None:
                self._target_mass = compute_dry_mass_plane(
                    mass_state, self.grid, self.height_coord, self.terrain_metric,
                )
                self._cache_target_anomaly(mass_state)
        target = None
        if self.config.fix_mass:
            target = self._fixer_target(self._target_mass, mass_state)
        return self._step_jit(state, dt, target, physics_fn)

    def step_halo(
        self,
        state_local: PlaneNonHydrostaticState,
        dt: float,
        layout,
        f_pad_cached: jax.Array | None = None,
        owned_mask: jax.Array | None = None,
    ) -> PlaneNonHydrostaticState:
        """Domain-decomposed step using halo-aware slow tendency.

        Each rank owns a local slab. Halo exchange via
        :func:`packed_exchange_halo_plane_yxz` per slow-tendency call.
        Acoustic substeps are vertical-only (column-local, no MPI)
        unless ``substep_horizontal_acoustic=True``: then
        :func:`plane_acoustic_substeps` makes two packed halo rounds per
        substep.

        Multi-rank runs a cached jit'd split-explicit core (mpi4jax
        sendrecv traces inside ``jax.jit`` — one token chain per
        exchange; see the jit-cache block). Single-rank gets jit speedup
        via the existing :meth:`step` path.

        Mass fixer is SKIPPED on multi-rank (compute_dry_mass_plane
        is a global reduction — separate MPI variant needed). Single
        rank with ``fix_mass=True`` falls back to :meth:`step`.

        Smagorinsky LES + vertical-θ diffusion now supported on the
        halo path (R4/R5 — see ``compressible_euler_plane_halo``).
        Mass fixer R7: pass ``owned_mask`` (rank-local 0/1 mask of
        cells the rank owns) to use the MPI-aware dry-mass fixer
        :func:`legoesm.atmosphere.dynamics.crm.rce_mpi.fix_mass_nonhydrostatic_plane_mpi`.
        Without ``owned_mask`` the multi-rank fix_mass branch is
        skipped (mass not anchored to target) — single-rank still
        uses the serial fixer via ``step``.
        """
        from legoesm.atmosphere.dynamics.les.compressible_euler_plane_halo import (
            plane_compressible_euler_slow_tendencies_halo,
        )
        from legoesm.timestepping.split_explicit import (
            split_explicit_step, SplitExplicitConfig,
        )

        if layout.n_ranks == 1:
            # Single-rank: halo path is bit-identical to the standard
            # jit'd step (proven by test_halo_equiv_*) — route to it
            # for the JIT speedup. Skips packed exchange overhead +
            # gives ~14x faster per-step on small grids. The standard
            # step() honours substep_horizontal_acoustic.
            return self.step(state_local, dt)
        self._warn_unstable_sound_step(dt)

        # With the full Skamarock-Klemp split every acoustic substep exchanges
        # (θ', ρ') + the mass fluxes (two packed rounds/substep) and the halo
        # slow tendency drops the horizontal PG + continuity so nothing is
        # double-counted.
        substep_horiz = getattr(
            self.config, "substep_horizontal_acoustic", False,
        )

        # Multi-rank correctness gate (Codex 2026-05 review): silently
        # skipping the mass fixer when fix_mass=True but no owned_mask
        # is provided lets dry mass drift unbounded across a long
        # production run while reporting "fix_mass=True". Surface
        # immediately so callers wire owned_mask explicitly.
        if self.config.fix_mass and owned_mask is None:
            raise ValueError(
                "step_halo on multi-rank with config.fix_mass=True "
                "requires owned_mask (shape (ny_local, nx_local), "
                "1.0 on owned cells, 0.0 on duplicated halo rows). "
                "Compute it once from layout.iy_start/iy_end + "
                "layout.ix_start/ix_end and pass it via the "
                "owned_mask kwarg, or set config.fix_mass=False to "
                "opt out of mass anchoring on this multi-rank path."
            )

        se_config = SplitExplicitConfig(
            n_substeps=self.config.n_acoustic_substeps,
            outer_integrator=self.config.outer_integrator,
            slow_in_acoustic=True,
        )

        conservative = state_local.tracers.data.shape[-1] > 0

        def slow_tendency_fn(s):
            tend = plane_compressible_euler_slow_tendencies_halo(
                s, self.grid, self.height_coord, self.terrain_metric,
                self.config, layout, f_pad_cached=f_pad_cached,
                conservative_tracers=conservative,
            )
            # Wrap as state for split_explicit_step (same pytree shape).
            return PlaneNonHydrostaticState(
                u=s.u.replace(data=tend.du_dt.data),
                v=s.v.replace(data=tend.dv_dt.data),
                w=s.w.replace(data=tend.dw_dt.data),
                theta_prime=s.theta_prime.replace(
                    data=tend.dtheta_prime_dt.data),
                rho_prime=s.rho_prime.replace(
                    data=tend.drho_prime_dt.data),
                phis=s.phis.replace(data=tend.dphis_dt.data),
                tracers=s.tracers.replace(data=tend.dtracers_dt.data),
            )

        def acoustic_update_fn(s, slow_tend, dt_s, n_sub, cfg, eval_state):
            return plane_acoustic_substeps(
                s, dt_s, n_sub, self.height_coord, self.terrain_metric,
                self.config, self.grid, layout=layout, eval_state=eval_state,
                return_mass_flux=substep_horiz, slow_tend=slow_tend)

        # Build + cache a JIT'd split-explicit core.  The eager multi-rank
        # path host-syncs on every op and every mpi4jax halo ``sendrecv``,
        # making it ~100x slower than np=1 (measured: np2 7135 ms vs np1
        # 68.6 ms/step).  The docstring's "mpi4jax not jit-safe on macOS
        # shared-mem" caveat does NOT hold on Linux/MPICH — ``voronoi_mpi``
        # runs mpi4jax collectives inside ``@jax.jit`` at scale.  JIT-ing the
        # slow-tendency (incl. its halo exchange) + acoustic substeps as one
        # fused executable collapses the eager dispatch/host-sync overhead.
        # The mass fixer stays eager below (cheap — one allreduce/step — and
        # it mutates the ``self._target_mass`` anchor, which a jit can't trace).
        # Cache keyed on the trace-invariant statics so we build the jit once;
        # ``dt`` is closed in (static), so a changed dt rebuilds.
        # The FULL layout NamedTuple (all-int, hashable) is part of the
        # key: the compiled closure bakes in rank, neighbour ranks, halo
        # width and start offsets via the captured halo exchanges — a
        # same-shaped but different layout (repartition, halo 1→3, rank
        # remap in tests) must NOT reuse the stale compiled graph.
        _jit_key = (
            layout,
            float(dt), self.config.n_acoustic_substeps,
            bool(self.config.semi_implicit_acoustic),
            bool(substep_horiz), id(f_pad_cached), conservative,
            bool(self.config.mixed_precision),
        )
        tracer_mass = self._mass_hooks(layout)
        if (getattr(self, "_jit_halo_core", None) is None
                or getattr(self, "_jit_halo_key", None) != _jit_key):
            def _halo_core(s):
                return self._split_step(
                    s, slow_tendency_fn, acoustic_update_fn, dt, se_config,
                    tracer_mass)
            self._jit_halo_core = jax.jit(_halo_core)
            self._jit_halo_key = _jit_key
        stepped = self._jit_halo_core(state_local)

        # MPI-aware dry-mass fixer (R7). Only fires when the user
        # passes an owned_mask + config.fix_mass is True. Without the
        # mask we can't compute a non-double-counted global mass.
        if self.config.fix_mass and owned_mask is not None:
            from legoesm.atmosphere.dynamics.crm.rce_mpi import (
                compute_dry_mass_plane_mpi,
                compute_rho_prime_mass_plane_mpi,
                fix_mass_nonhydrostatic_plane_mpi,
            )
            mass_state = (_to_fp64(state_local) if self.config.mixed_precision
                          else state_local)
            mass_args = (self.grid, self.height_coord, self.terrain_metric,
                         layout, owned_mask)
            if self.config.anchor_mass_to_initial:
                if self._target_mass is None:
                    # Initial reduction across all ranks so every rank
                    # captures the same anchor (total + its rho' anomaly).
                    self._target_mass = compute_dry_mass_plane_mpi(
                        mass_state, *mass_args)
                    self._target_anomaly = (
                        self._target_mass,
                        compute_rho_prime_mass_plane_mpi(mass_state, *mass_args))
            target = self._target_mass
            # Anomaly-form target, as in ``_fixer_target`` (serial): no
            # target holds the pre-step mass; a caller-replaced
            # ``_target_mass`` total (anchored or not) is converted once by
            # subtracting the global background (carries that total's
            # rounding, as the serial fallback does).
            cached = getattr(self, "_target_anomaly", None)
            if target is None:
                target = compute_rho_prime_mass_plane_mpi(
                    mass_state, *mass_args)
            elif cached is not None and cached[0] is target:
                target = cached[1]
            else:
                rest = mass_state._replace(rho_prime=mass_state.rho_prime.replace(
                    data=jnp.zeros_like(mass_state.rho_prime.data)))
                total = target
                target = total - compute_dry_mass_plane_mpi(rest, *mass_args)
                if not isinstance(target, jax.core.Tracer):
                    self._target_anomaly = (total, target)  # convert once
            mpi_fixer = (_fix_mass_fp64(fix_mass_nonhydrostatic_plane_mpi)
                         if self.config.mixed_precision
                         else fix_mass_nonhydrostatic_plane_mpi)
            rho_before = plane_total_density(stepped, self.height_coord)
            stepped = mpi_fixer(
                stepped, target, self.grid, self.height_coord,
                self.terrain_metric, layout, owned_mask,
            )
            stepped = _hold_scalar_mass(stepped, rho_before, self.height_coord)
        # Mixed precision: the step carried tracers in fp64; store them (and
        # every other leaf) in the state's own dtypes once, here.
        return _cast_like(stepped, state_local)

    def _split_step(self, state, slow_tendency_fn, acoustic_update_fn, dt,
                    se_config, tracer_mass):
        """``split_explicit_step``, then the w-only top sponge (SAM
        ``damping.f90``, MPAS-A, WRF damp_opt=3, ICON), which returns the
        kinetic energy it takes as heat (those models drop it).

        Mixed precision runs the step with the tracers promoted to fp64 (all RK
        stages, conservative transport and blends), fp64 acoustic substeps, and
        slow tendencies stored in the state's dtypes. The caller casts the
        result back to the storage dtypes after the dry-mass fixer, so tracers
        are rounded to fp32 once per step."""
        if self.config.mixed_precision:
            state = state._replace(tracers=state.tracers.replace(
                data=state.tracers.data.astype(jnp.float64)))
            slow, acoustic_update_fn = (
                slow_tendency_fn, _acoustic_fp64(acoustic_update_fn))

            def slow_tendency_fn(x):
                return _cast_like(slow(x), x)
        out = split_explicit_step(
            state, slow_tendency_fn, acoustic_update_fn, dt, se_config,
            tracer_mass=tracer_mass)
        cfg, hc = self.config, self.height_coord
        if not cfg.sponge_w_only or cfg.sponge_coeff <= 0.0:
            return out
        # in the dtype it is stored in: only what that wind loses heats
        w = round_to(out.w.data, state.w.data.dtype)
        theta_p = out.theta_prime.data
        theta = hc.theta_ref + theta_p
        decay, dtheta = w_sponge_step(
            w, theta, theta * (hc.exner_ref + compute_exner_perturbation(
                out.rho_prime.data, theta_p, hc)),
            w_sponge_rate(hc.z_half, hc.H, cfg.sponge_width, cfg.sponge_coeff,
                          cfg.sponge_profile_shape), dt)
        return out._replace(
            w=out.w.replace(data=w * decay),
            theta_prime=out.theta_prime.replace(data=theta_p + dtheta))

    def _mass_hooks(self, layout=None) -> TracerMassHooks:
        """RK blends act on ``rho*theta`` and ``rho*q`` (#2641), so both keep
        their sums; theta' rides as the last slot of the tracer array. The
        blended rho is the same blend, so blending ``rho*theta'`` is blending
        ``rho*theta``, and a resting state stays at rest exactly."""
        def scalars(s):
            return jnp.concatenate(
                [s.tracers.data, s.theta_prime.data[..., None]], axis=-1)

        def with_scalars(s, q):
            return s._replace(
                tracers=s.tracers.replace(data=q[..., :-1]),
                theta_prime=s.theta_prime.replace(
                    data=q[..., -1].astype(s.theta_prime.data.dtype)))

        from_base = self.config.outer_integrator.lower() == "ws_rk3"

        def finish_stage(base, eval_state, *stage, transport_steps=1):
            if from_base:
                eval_state = eval_state._replace(tracers=base.tracers)
            return plane_conservative_stage(
                base, eval_state, *stage, grid=self.grid,
                height_coord=self.height_coord, config=self.config,
                layout=layout, transport_steps=transport_steps)

        return TracerMassHooks(
            density=lambda s: plane_total_density(s, self.height_coord),
            tracers=scalars, with_tracers=with_scalars,
            finish_stage=finish_stage, acoustic_eval_state=True,
            finish_last_stage=functools.partial(
                finish_stage, transport_steps=3),
            finish_blend=functools.partial(
                _blend_momentum, grid=self.grid,
                height_coord=self.height_coord, layout=layout))

    # ------------------------------------------------------------------
    # JIT boundary
    # ------------------------------------------------------------------

    @functools.partial(jax.jit, static_argnums=(0, 4))
    def _step_jit(
        self,
        state: PlaneNonHydrostaticState,
        dt: float,
        target_mass: jax.Array | None,
        physics_fn=None,
    ) -> PlaneNonHydrostaticState:
        options = getattr(physics_fn, "option_tracer_slots", {})
        config = self.config
        if "q_h" in options:
            config = config._replace(hail_slot=options["q_h"])
        se_config = SplitExplicitConfig(
            n_substeps=self.config.n_acoustic_substeps,
            outer_integrator=self.config.outer_integrator,
            slow_in_acoustic=True,
        )
        conservative = state.tracers.data.shape[-1] > 0

        def slow_tendency_fn(s: PlaneNonHydrostaticState):
            tend = plane_compressible_euler_slow_tendencies(
                s, self.grid, self.height_coord, self.terrain_metric,
                config, conservative_tracers=conservative,
            )
            if physics_fn is not None:
                phys = physics_fn(
                    s, self.grid, self.height_coord, self.terrain_metric,
                )
                # Add physics tendencies to dycore slow tendency.
                tend = PlaneNonHydrostaticTendencies(
                    du_dt=tend.du_dt.replace(
                        data=tend.du_dt.data + phys.du_dt.data),
                    dv_dt=tend.dv_dt.replace(
                        data=tend.dv_dt.data + phys.dv_dt.data),
                    dw_dt=tend.dw_dt.replace(
                        data=tend.dw_dt.data + phys.dw_dt.data),
                    dtheta_prime_dt=tend.dtheta_prime_dt.replace(
                        data=tend.dtheta_prime_dt.data
                        + phys.dtheta_prime_dt.data),
                    drho_prime_dt=tend.drho_prime_dt.replace(
                        data=tend.drho_prime_dt.data
                        + phys.drho_prime_dt.data),
                    dphis_dt=tend.dphis_dt,
                    dtracers_dt=tend.dtracers_dt.replace(
                        data=tend.dtracers_dt.data
                        + phys.dtracers_dt.data),
                )
            # Rewrap as ``PlaneNonHydrostaticState`` so the shared
            # ``pytree_axpy`` inside ``split_explicit_step`` can align
            # the leaves — it requires matching NamedTuple types
            # between state and tendency. Same pattern as the MPAS NH
            # dycore. ``phis`` tendency is zero (static surface);
            # ``tracers`` tendency is a zero array of the right shape
            # (PR2b only supports ``n_tracers == 0`` so this is just
            # the empty-trailing-axis array).
            return PlaneNonHydrostaticState(
                u=s.u.replace(data=tend.du_dt.data),
                v=s.v.replace(data=tend.dv_dt.data),
                w=s.w.replace(data=tend.dw_dt.data),
                theta_prime=s.theta_prime.replace(
                    data=tend.dtheta_prime_dt.data),
                rho_prime=s.rho_prime.replace(
                    data=tend.drho_prime_dt.data),
                phis=s.phis.replace(data=tend.dphis_dt.data),
                tracers=s.tracers.replace(data=tend.dtracers_dt.data),
            )

        def acoustic_update_fn(s, slow_tend, dt_s, n_sub, cfg, eval_state):
            return plane_acoustic_substeps(
                s, dt_s, n_sub, self.height_coord, self.terrain_metric, config,
                self.grid, eval_state=eval_state,
                return_mass_flux=getattr(
                    config, "substep_horizontal_acoustic", False),
                slow_tend=slow_tend)

        state_new = self._split_step(
            state, slow_tendency_fn, acoustic_update_fn, dt, se_config,
            self._mass_hooks())

        if self.config.fix_mass and target_mass is not None:
            # ``target_mass`` is already the anomaly target (see
            # ``_fixer_target``): delta = (target - sum(rho' w)) / V.
            fixer = (_fix_mass_fp64(fix_mass_nonhydrostatic_plane)
                     if self.config.mixed_precision
                     else fix_mass_nonhydrostatic_plane)
            rho_before = plane_total_density(state_new, self.height_coord)
            state_new = fixer(
                state_new, target_mass, self.grid, self.height_coord,
                self.terrain_metric,
                background_mass=jnp.zeros((), target_mass.dtype),
            )
            state_new = _hold_scalar_mass(
                state_new, rho_before, self.height_coord)
        centered = (config.horizontal_advection_scheme == "centered"
                    or config.vertical_tracer_advection == "centered")
        if options and ("q_h" in options or centered):
            mass = plane_total_density(state_new, self.height_coord) * self.height_coord.dz
            tracers = apply_packed_option_positivity(
                state_new.tracers.data, options, mass,
                width_rel=(physics_fn.icon_2mom_lwf_bound_width_rel
                           if "qgl" in options or "qhl" in options else None))
            state_new = state_new._replace(tracers=state_new.tracers.replace(data=tracers))
        # fp64 coordinates promote an fp32 state inside the step
        return _cast_like(state_new, state)
