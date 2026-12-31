"""Sea ice tracer advection.

Advects ice tracers (thickness, concentration, temperature) by the ice
velocity field using **conservative monotone PPM** flux-form transport
on the cubed sphere (Colella–Woodward piecewise-parabolic with the
Colella–Woodward monotonicity limiter).  Volume ``h*a`` and area ``a``
remain in [0, ∞) and [0, 1] respectively without post-step clipping,
and enthalpy ``T*h*a`` is advected in flux form (conserving total
enthalpy to machine precision); the recovered ``T = enth/vol`` is clamped
only to a wide non-binding safety range so the energy-conserving transport
is never undone by a hard physical clip (see finding #2).

The previous centered scheme was non-monotone — it produced negative
thickness, concentration > 1, and out-of-range temperatures, which the
post-step clamps masked at the cost of conservation.  Codex
adversarial review finding #10.

All functions are JAX-compatible (differentiable, JIT-friendly).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax import lax
from legoesm.core.operators_fv import fv_flux_divergence
from legoesm.core.operators_fv_latlon import fv_flux_divergence_latlon
from legoesm.core.smooth import max_c1, min_c1, positive_part_c1, smoothstep_cubic
from legoesm.core.source_rounding import nemo_source_round
from legoesm.core.operators_voronoi import (
    divergence_cell,
)
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.latlon import LatLonGrid
from legoesm.grids.voronoi import VoronoiMesh

from legoesm import constants

# Numerical-stability bounds for the temperature/enthalpy channel.  These
# MIRROR ``SeaIceConfig.T_ice_min`` / ``SeaIceConfig.T_melt_surface`` (both
# documented in config.py as numerics-only bounds, NOT physical conservation
# limits) so the signature defaults reference a Name, not a bare literal.
_T_ICE_MIN_DEFAULT: float = 180.0  # == SeaIceConfig.T_ice_min [K]
# Concentration floor used when recovering an intensive tracer ratio
# (h = vol/conc).  Floors the DENOMINATOR so the h = vol/conc spike is bounded.
_CONC_FLOOR: float = 1e-12  # [dimensionless area fraction]
# Volume floor [m of ice per m^2 of grid cell] deciding whether a cell still
# holds ice for the recovery branch.  Distinct from ``_CONC_FLOOR`` (a
# concentration) — they share the 1e-12 numeric value (the same threshold the
# thermo/lead-freeze recovery in sea_ice.py uses, ``V_after > 1e-12``) but
# carry DIFFERENT units, so name them separately.  A cell with 0 < vol <= this
# carries <1e-9 kg/m^2 of ice and is treated as ice-free.
_VOL_FLOOR: float = 1e-12  # [m of ice per m^2 grid cell]
# Wide, NON-BINDING numerical-safety clamp for the recovered temperature.
# Rationale (identical to the salinity channel in sea_ice.py): a monotone-PPM
# ratio can overshoot the donor min/max by a hair at CFL<=1, and under CFL>1
# (limiter monotonicity not guaranteed) it can overshoot grossly.  A HARD clamp
# at the physical melt point deletes/creates enthalpy with NO accounting (the
# flux-form enthalpy transport already conserves total energy to machine
# precision), so we clamp only to a wide range that catches NaN/absurd values
# for downstream stability while leaving the physical melt point to the
# conservative thermodynamics.  At the supported CFL<=1 (enforce with
# SeaIceConfig.transport_subcycles>1) this clamp is non-binding and energy is
# conserved exactly.
_T_SAFETY_MARGIN_K: float = 50.0  # widen [T_ice_min, T_max] by this on each side

# SI3's Prather program carries these five 2-D polynomial moments for every
# transported extensive tracer.  The order is the restart order used by
# icedyn_adv_pra.F90:1397-1497.  Keeping one packed array per moment makes the
# carry a five-array pytree regardless of the number of transported tracers.
SI3PratherMoments = tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]
SI3_PRATHER_MOMENT_NAMES = ("sx", "sy", "sxx", "syy", "sxy")

# Fixed coefficients in the shipped SI3 Prather program.  These are named
# here, rather than hidden at arithmetic sites, so the source contract is
# reviewable by the repository physics-coefficient ratchet.
_SI3_PRA_SLOPE_CAP_FACTOR = 1.5  # icedyn_adv_pra.F90:553
_SI3_PRA_SECOND_MOMENT_MERGE_FACTOR = 5.0  # icedyn_adv_pra.F90:681,702
_SI3_PRA_SECOND_MOMENT_FACTOR = 2.0  # icedyn_adv_pra.F90:555,778
_SI3_PRA_FLUX_MOMENT_FACTOR = 3.0  # icedyn_adv_pra.F90:584,679,807,903
_SI3_PRA_ONE = 1.0  # icedyn_adv_pra.F90:547,575,770,798
_SI3_PRA_ZERO = 0.0  # icedyn_adv_pra.F90:549,563-567,772,786-790
_SI3_PRA_THREE = 3.0  # icedyn_adv_pra.F90:534
_SI3_PRA_AREA_FLOOR = 1.0e-20  # icedyn_adv_pra.F90:547,770; epsi20
_SI3_PRA_ICE_PRESENCE = 1.0e-10  # icedyn_adv_pra.F90:170,175; epsi10
# Smooth Prather limiter (user rule: every limit differentiable; coordinator
# ruling 2026-11-08; votes SW W0/W4).  Band width = scale / limit_sharpness_scale
# on one side of each limit, bitwise NEMO outside it; ``math.inf`` = NEMO hard.
# Scales: content floor and active gate epsi20 (absolute); slope / second /
# cross-moment clamps the local cap + epsi20 (relative, finite at cap = 0);
# sweep-area floor epsi20.
SI3_PRA_DEFAULT_LIMIT_SHARPNESS_SCALE = 100.0
_SI3_PRA_CFL_TWO_CYCLE_THRESHOLD = 0.5  # icedyn_adv_pra.F90:124-126


def si3_prather_pack_intensives(
    intensives: jnp.ndarray,
    cell_area: jnp.ndarray,
) -> jnp.ndarray:
    """Form SI3's extensive Prather work arrays in NEMO statement order.

    NEMO holds category fields as intensives between outer steps and evaluates
    each ``z0* = p* * e1e2t`` assignment at
    ``icedyn_adv_pra.F90:218-245`` only on entry to Prather advection.
    """

    if intensives.ndim != 3 or cell_area.shape != intensives.shape[:2]:
        raise ValueError("SI3 Prather intensive/area shapes disagree")
    return nemo_source_round(intensives * cell_area[..., None])


def si3_prather_unpack_intensives(
    contents: jnp.ndarray,
    cell_area: jnp.ndarray,
    wet: jnp.ndarray,
) -> jnp.ndarray:
    """Recover SI3 intensives as ``z0 * r1_e1e2t * tmask``.

    The reciprocal and the two left-to-right products reproduce
    ``icedyn_adv_pra.F90:355-381``.  Source rounding prevents XLA from
    contracting the written operations into a different bridge.
    """

    if contents.ndim != 3 or cell_area.shape != contents.shape[:2]:
        raise ValueError("SI3 Prather content/area shapes disagree")
    if wet.shape != contents.shape[:2]:
        raise ValueError("SI3 Prather content/mask shapes disagree")
    reciprocal_area = nemo_source_round(jnp.reciprocal(cell_area))
    intensives = nemo_source_round(contents * reciprocal_area[..., None])
    return nemo_source_round(intensives * wet[..., None])
_SI3_PRA_CFL_THREE_CYCLE_THRESHOLD = 1.5  # icedyn_adv_pra.F90:124-126
# Smooth width of NEMO's open-water MAX(0, .) (icedyn_adv_pra.F90:426):
# 1e-7 = 0.01 * (1 - rn_amax) with ORCA1 rn_amax = 0.99999 (namelist_ice_ref),
# so the C1 ramp sits two decades below the smallest physical open water.  The
# repo-default width 0.01 would under-report open water in the 3,556 of 64,915
# wet ORCA1 cells whose value lies in (0, 0.01).  Voted (D2 V1 b).
SI3_PRA_OPEN_WATER_FLOOR_SHARPNESS = 1.0e7  # [1/area fraction]
_SI3_PRA_HBIG_CONCENTRATION_THRESHOLD = 0.15  # icedyn_adv_pra.F90:1000
_SI3_PRA_HBIG_MAX_THICKNESS_M = 99.0  # namelist_ice_ref:46; ORCA1 does not override


def _is_latlon_grid(grid) -> bool:
    return isinstance(grid, LatLonGrid)


def _is_voronoi_mesh(grid) -> bool:
    return isinstance(grid, VoronoiMesh)


def _is_latlon_cgrid(grid) -> bool:
    from legoesm.grids.latlon import LatLonCGridGeometry

    return isinstance(grid, LatLonCGridGeometry)


def _cell_velocity_to_edge_normal(
    u_cell: jnp.ndarray,
    v_cell: jnp.ndarray,
    mesh: VoronoiMesh,
) -> jnp.ndarray:
    """Project cell-centered (u_east, v_north) onto edge-normal direction.

    Cell-to-edge interpolation: average the two cells adjacent to
    each edge (boundary edges get the single valid cell repeated).
    Then dot with the edge-normal (cos(angleEdge), sin(angleEdge)).

    Parameters
    ----------
    u_cell, v_cell : array ``(nCells,)``
        Cell-centered east-north velocity components [m/s].
    mesh : VoronoiMesh

    Returns
    -------
    u_edge_normal : array ``(nEdges,)``
        Normal component of velocity at each edge [m/s].
    """
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    # Boundary edges have c2 = -1; clamp + use c1 only via mask.
    c1_safe = jnp.maximum(c1, 0)
    c2_safe = jnp.maximum(c2, 0)
    interior = c2 >= 0
    u_e_x = jnp.where(
        interior,
        0.5 * (u_cell[c1_safe] + u_cell[c2_safe]),
        u_cell[c1_safe],
    )
    v_e_y = jnp.where(
        interior,
        0.5 * (v_cell[c1_safe] + v_cell[c2_safe]),
        v_cell[c1_safe],
    )
    cos_a = jnp.cos(mesh.angleEdge)
    sin_a = jnp.sin(mesh.angleEdge)
    return u_e_x * cos_a + v_e_y * sin_a


def _per_sea_area(div: jnp.ndarray, wet: jnp.ndarray) -> jnp.ndarray:
    """A divergence per cell area as one per sea area; a dry cell has none."""
    return div / jnp.where(wet > 0, wet, 1.0)


def fv_flux_divergence_voronoi(
    q: jnp.ndarray,
    u: jnp.ndarray,
    v: jnp.ndarray,
    mesh: VoronoiMesh,
    wet: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Cell-centered flux divergence on a Voronoi mesh.

    Returns ``dq/dt = -div(q · v)`` so the caller integrates as
    ``q_new = q + dt · tendency`` — matching the cubed-sphere and
    lat-lon dispatchers.

    Edge scalar reconstruction is computed locally here (not via
    the shared ``thickness_flux``) so boundary edges where
    ``cellsOnEdge[1] == −1`` correctly fall back to the one valid
    cell.  No-flux closure is also applied at boundary edges
    (``u_edge_normal = 0``) to prevent spurious mass leaks on
    regional meshes.

    Parameters
    ----------
    q : array ``(nCells,)``
        Conservative scalar at cell centers (e.g. ice volume per cell).
    u, v : array ``(nCells,)``
        Cell-centered east-north velocity components [m/s].
    mesh : VoronoiMesh
    wet : array ``(nCells,)`` or None
        Sea part of each cell, see :func:`advect_ice_tracers`.

    Returns
    -------
    tendency : array ``(nCells,)``
        Time tendency of ``q`` from flux-form transport.
    """
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    interior_edge = c2 >= 0
    c1_safe = jnp.maximum(c1, 0)
    c2_safe = jnp.maximum(c2, 0)

    u_edge_normal = _cell_velocity_to_edge_normal(u, v, mesh)
    # No-flux closure at boundary edges.
    u_edge_normal = jnp.where(interior_edge, u_edge_normal, 0.0)

    # Boundary-safe FIRST-ORDER UPWIND edge reconstruction of the transported
    # scalar.  The MPAS edge normal points c1 -> c2, so a positive normal
    # velocity makes c1 the upstream donor.  Centered 0.5*(q1+q2) is dispersive
    # on unstructured meshes and drives q negative / conc>1, which the
    # downstream jnp.maximum(vol,0)/clip(conc,0,1) silently turn into a mass
    # SOURCE (audit finding #1); upwind is monotone and positivity-preserving.
    # ponytail: first-order upwind; add a slope-limited (van Leer) edge value if
    # the numerical diffusion is too strong for MPAS sea-ice production.
    q_upwind = jnp.where(u_edge_normal >= 0.0, q[c1_safe], q[c2_safe])
    q_edge = jnp.where(interior_edge, q_upwind, q[c1_safe])
    flux_edge = q_edge * u_edge_normal
    if wet is not None:
        flux_edge = flux_edge * jnp.minimum(wet[c1_safe], wet[c2_safe])

    div = divergence_cell(flux_edge, mesh)
    return -div if wet is None else -_per_sea_area(div, wet)


def fv_flux_divergence_latlon_cgrid(
    q: jnp.ndarray,
    u: jnp.ndarray,
    v: jnp.ndarray,
    grid,
    wet: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Donor-cell (first-order upwind) flux-divergence tendency on the
    curvilinear lat-lon C-grid (tripole eORCA geometry).

    ``u, v`` are the ice model's CELL-CENTRED **geographic east/north**
    velocity components (A-grid convention, same as the other dispatch
    branches).  They are interpolated to the C-grid faces and rotated into
    grid-relative face-normal components with the LOCAL face angles — the
    same E-N -> face transform the OMIP wind-stress applicator uses.
    Geographic components are frame-independent scalars across the tripolar
    north fold (the partner cell holds the SAME physical vector), so the
    fold row folds with scalar (+1) parity and the i/j orientation flip
    across the seam is carried entirely by the local rotation angles; the
    transported scalar is reconstructed at faces by the fold-aware
    donor-cell upwind, and :func:`divergence_cgrid` closes the budget —
    global ``sum(q * area_T)`` is conserved to round-off.

    First-order upwind (monotone, diffusive) rather than PPM: the ice-edge
    is a moving front where monotonicity matters more than order, and the
    donor-cell scheme needs no curvilinear PPM machinery.  ``wet``: the sea
    part of each cell, see :func:`advect_ice_tracers`; without it ice drifts
    onto land.

    Sign convention: returns ``dq/dt`` (``q_new = q + dt * tendency``).
    """
    from legoesm.grids.operators_latlon_cgrid import (
        divergence_cgrid,
        fold_is_local,
        interp_cell_to_uface,
        interp_cell_to_vface,
        north_fold_mask,
        pad_lon_cgrid,
        upwind_cell_to_uface,
        upwind_cell_to_vface,
    )
    from legoesm.grids.halo_latlon import pad_with_pole_bc_lat

    u_face = interp_cell_to_uface(u) * grid.cos_alpha_u + interp_cell_to_uface(v) * grid.sin_alpha_u
    v_face = (
        -interp_cell_to_vface(u, grid) * grid.sin_alpha_v
        + interp_cell_to_vface(v, grid) * grid.cos_alpha_v
    )
    q_u = upwind_cell_to_uface(q, u_face)
    q_v = upwind_cell_to_vface(q, v_face, grid)
    flux_u = u_face * q_u
    flux_v = v_face * q_v
    # SEAM FLUX: one SHARED upwind flux per fold pair (codex r1+r2).  On the
    # real eORCA1.2 mesh the fold-paired cells are distinct geographic
    # locations, so the E-N interp/rotation gives each side of the seam an
    # independent flux estimate that does not pair-cancel (a global
    # conservation leak of O(1e-4)); and a bare flux antisymmetrization
    # F <- (F(i)-F(perm(i)))/2 restores the global sum but breaks the upwind
    # donor logic (it can extract ice from an EMPTY partner cell — a local
    # positivity/inventory violation, codex r2 #1).  Instead build the seam
    # from first principles: antisymmetrize the face VELOCITY (the pair share
    # ONE physical face, so v_pair(i) = (v(i) - v(perm(i)))/2 with
    # v(perm(i)) == -v(i) up to the two estimates), then select ONE shared
    # donor cell for the pair — top-row cell i when the flow leaves cell i
    # northward, else the partner cell perm(i).  At the partner index the
    # velocity is exactly negated and the where() selects the SAME donor, so
    # F(perm(i)) == -F(i) identically: exact pair cancellation AND true
    # donor-cell upwind (no flux out of an empty cell).  Gating mirrors
    # upwind_cell_to_vface: serial/MPI seam owner via fold_is_local, lat-band
    # SPMD via the traced north_fold_mask (fold.is_active alone is True on
    # EVERY band and would corrupt interior partition-top faces, codex r2 #2).
    fold = getattr(grid, "fold", None)
    nmask = north_fold_mask(grid)
    if fold_is_local(grid) or nmask is not None:
        # Build the shared velocity from FIRST PRINCIPLES rather than from
        # v_face's fold row: pad_ns_scalar writes the PARTNER-side estimate
        # into the seam row (side-swapped), so differencing v_face rows flips
        # the sign of the shared velocity.  Instead project the LAST CELL
        # ROW's geographic (u, v) onto the seam-face normal locally,
        #     L(j) = -uE[-1,j]*sin(a_v[-1,j]) + vN[-1,j]*cos(a_v[-1,j]),
        # and fold in the partner's projection with the orientation flip
        # (vector parity: the same physical face seen from the other side),
        #     v_pair(j) = (L(j) - L(perm_v(j))) / 2.
        # Under a uniform geographic flow across a real fold L(perm(j)) is
        # ~ -L(j), so v_pair recovers the FULL local projection.
        sin_av = jnp.asarray(grid.sin_alpha_v)[-1]
        cos_av = jnp.asarray(grid.cos_alpha_v)[-1]
        L = -u[-1] * sin_av + v[-1] * cos_av
        v_pair = 0.5 * (L - L[fold.perm_v])
        q_top = q[-1]
        q_donor = jnp.where(v_pair > 0, q_top, q_top[fold.perm_T])
        seam_flux = v_pair * q_donor
        if nmask is not None and not fold_is_local(grid):
            seam_flux = jnp.where(nmask, seam_flux, flux_v[-1])
        flux_v = flux_v.at[-1].set(seam_flux)
    if wet is not None:
        # The seam row's other cell is the fold partner, not the pole ghost.
        w = pad_lon_cgrid(wet, halo=1)
        flux_u = flux_u * jnp.minimum(w[:, :-1], w[:, 1:])
        w = pad_with_pole_bc_lat(wet, halo=1, south_value=0.0, north_value=0.0)
        open_v = jnp.minimum(w[:-1], w[1:])
        if fold_is_local(grid) or nmask is not None:
            seam = jnp.minimum(wet[-1], wet[-1][fold.perm_T])
            if nmask is not None and not fold_is_local(grid):
                seam = jnp.where(nmask, seam, open_v[-1])
            open_v = open_v.at[-1].set(seam)
        return -_per_sea_area(divergence_cgrid(flux_u, flux_v * open_v, grid), wet)
    return -divergence_cgrid(flux_u, flux_v, grid)


def _ppm_tendency_2d(
    q: jnp.ndarray,
    u: jnp.ndarray,
    v: jnp.ndarray,
    grid,
    dt: float | None = None,
    wet: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """PPM flux-divergence tendency for a single-category scalar.

    Dispatches on grid type:
      * ``CubedSphereGrid``: ``fv_flux_divergence`` (shape ``(6, n, n)``).
      * ``LatLonGrid``: ``fv_flux_divergence_latlon`` (shape
        ``(n_lat, n_lon)``).
      * ``LatLonCGridGeometry`` (tripole): donor-cell upwind
        ``fv_flux_divergence_latlon_cgrid``.

    Sign convention: ``q_new = q + dt · tendency``.  On the cube and
    the lat-lon grid ``dt`` limits the outflow of a cell to what it holds, so
    ``q_new >= 0``.
    """
    if _is_latlon_grid(grid):
        return fv_flux_divergence_latlon(q, u, v, grid, limiter=True, dt=dt, wet=wet)
    if _is_voronoi_mesh(grid):
        return fv_flux_divergence_voronoi(q, u, v, grid, wet)
    if _is_latlon_cgrid(grid):
        return fv_flux_divergence_latlon_cgrid(q, u, v, grid, wet)
    if isinstance(grid, CubedSphereGrid):
        return fv_flux_divergence(q, u, v, grid, limiter=True, dt=dt, wet=wet)
    raise TypeError(f"unsupported grid {type(grid).__name__} for _ppm_tendency_2d")


def _ppm_one_substep(
    vol: jnp.ndarray,
    conc: jnp.ndarray,
    enth: jnp.ndarray,
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    grid,
    dt_sub: float,
    is_multicat: bool,
    wet: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """One PPM substep of the conservation-form transport."""

    def tendency(q):
        return _ppm_tendency_2d(q, u_ice, v_ice, grid, dt_sub, wet)

    if is_multicat:
        tendency = jax.vmap(tendency, in_axes=-1, out_axes=-1)
    vol_new = vol + dt_sub * tendency(vol)
    conc_new = conc + dt_sub * tendency(conc)
    enth_new = enth + dt_sub * tendency(enth)
    # The cut at zero is for round-off only.  Cover above one is ridging: the
    # cut keeps the volume, so the ice gets thicker.
    return (
        jnp.maximum(vol_new, 0.0),
        jnp.clip(conc_new, 0.0, 1.0),
        enth_new,
    )


def advect_ice_tracers(
    h_ice: jnp.ndarray,
    concentration: jnp.ndarray,
    T_ice: jnp.ndarray,
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    grid,
    dt: float,
    T_ice_min: float = _T_ICE_MIN_DEFAULT,
    T_freeze_ocean: float = constants.T_freeze_ocean,
    T_max: float = constants.T_freeze,
    n_subcycles: int = 1,
    wet: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Advect ice tracers by the ice velocity field.

    Uses conservative monotone PPM (Colella–Woodward with limiter)
    flux-form transport from ``core.operators_fv``.  Volume ``h*a``,
    concentration ``a``, and enthalpy ``T*h*a`` are each advected as
    independent conserved scalars.  The PPM scheme is monotone *within*
    its CFL-1 bound — if ``|u·dt/dx| > 1`` the limiter cannot guarantee
    monotonicity.  ``n_subcycles`` partitions the step into
    ``n_subcycles`` substeps of length ``dt/n_subcycles`` (executed
    with ``lax.scan``) so callers in storm conditions can force CFL
    safety by setting ``SeaIceConfig.transport_subcycles > 1``.

    Accepts both single-category 2D inputs ``(6, n, n)`` and
    multi-category 3D inputs ``(6, n, n, n_cat)``.

    Parameters
    ----------
    h_ice, concentration, T_ice : arrays (6, n, n) or (6, n, n, n_cat)
        Ice tracer fields.
    u_ice, v_ice : arrays (6, n, n)
        Ice velocity [m/s] — same wind across all categories.
    grid : CubedSphereGrid
    dt : float
        Timestep [s].
    T_ice_min, T_max : float
        Numerical-stability bounds [K] for the recovered intensive ratio
        (temperature, or salinity when this channel transports salt).  They
        are widened by ``_T_SAFETY_MARGIN_K`` into a NON-BINDING safety clamp
        (see finding #2) — the physical melt point is enforced conservatively
        by the downstream thermodynamics, not deleted here.
    T_freeze_ocean : float
        Ice-free fill value [K] for cells with no ice volume.
    n_subcycles : int, default 1
        Number of PPM substeps inside the step.  Static (treated as a
        Python int, not a traced value), so changing it triggers a
        recompile.
    wet : array ``(6, n, n)``, optional
        Sea part of each cell (0 = land).  The ice fields are per sea area; a
        face is as open as the smaller sea part of its two cells, so no ice
        crosses the coast and ``sum(area * wet * h * a)`` is kept.  Without it
        ice drifts onto land.

    Returns
    -------
    h_new, conc_new, T_new : arrays
        Updated tracer fields with the same shape as the inputs.
    """
    n_subcycles = int(max(n_subcycles, 1))

    # Conservation-form auxiliary fields.
    vol = h_ice * concentration  # m of ice per m² of grid
    enth = T_ice * vol  # K · m
    conc = concentration

    # Multi-category detection: base ndim depends on grid layout.
    # MPAS Voronoi: ``(nCells,)`` (1D); lat-lon / tripole C-grid:
    # ``(n_lat, n_lon)`` (2D); cubed-sphere: ``(6, n, n)`` (3D).  Trailing
    # category axis adds one rank.
    if _is_voronoi_mesh(grid):
        base_ndim = 1
    elif _is_latlon_grid(grid) or _is_latlon_cgrid(grid):
        base_ndim = 2
    else:
        base_ndim = 3
    is_multicat = h_ice.ndim == (base_ndim + 1)
    dt_sub = dt / n_subcycles

    if n_subcycles == 1:
        vol_new, conc_new, enth_new = _ppm_one_substep(
            vol,
            conc,
            enth,
            u_ice,
            v_ice,
            grid,
            dt_sub,
            is_multicat,
            wet,
        )
    else:

        def _body(carry, _):
            v, c, e = carry
            return _ppm_one_substep(
                v,
                c,
                e,
                u_ice,
                v_ice,
                grid,
                dt_sub,
                is_multicat,
                wet,
            ), None

        (vol_new, conc_new, enth_new), _ = lax.scan(
            _body,
            (vol, conc, enth),
            xs=None,
            length=n_subcycles,
        )

    # --- Recover thickness from the CONSERVED volume (finding #3) ----------
    # Mass-conservation convention: the advected, conserved quantity is the
    # ice VOLUME ``vol = h*conc`` (and enthalpy ``enth = T*vol``); ``h`` and
    # ``T`` are intensive ratios reconstructed AFTER transport.  Volume
    # retention MUST therefore be keyed off ``vol_new``, not ``conc_new``:
    # ``vol`` and ``conc`` are advected as INDEPENDENT PPM scalars (their
    # limiters can disagree), so a margin cell can end the step with
    # ``vol_new > 0`` while ``conc_new`` has limited to ~0.  Returning
    # ``h_new = 0`` there (the old ``has_ice = conc_new > 0`` test) would make
    # ``h_new*conc_new = 0 != vol_new`` and VANISH the volume — a mass sink.
    # Instead: where volume exists, floor the concentration at ``_CONC_FLOOR``
    # and set ``h = vol/conc_floored`` so the returned (h, conc) reconstruct
    # the conserved volume exactly (``h_new*conc_out == vol_new``); the floor
    # bounds the ``h = vol/conc`` spike at ``vol/_CONC_FLOOR``.  We do NOT
    # re-derive conc from a capped h here: this SAME helper transports the snow
    # and pond inventories (in the h-slot) and the salinity (in the T-slot),
    # and those callers pair the returned THICKNESS with the ICE concentration,
    # so altering ``conc_out`` (or capping h) would break their inventory
    # (codex R4-1).  The bare floor matches the model's existing recovery
    # convention (sea_ice.py ``vol/max(conc, 1e-12)``); the rare absurd-h margin
    # cell is bounded by ``vol/_CONC_FLOOR`` and handled by the same downstream
    # thermo that already consumes that pattern.
    # AD-safe: substitute a benign placeholder into the denominator BEFORE
    # dividing so the true-branch arithmetic is finite at every cotangent.
    has_vol = vol_new > _VOL_FLOOR
    conc_out = jnp.where(has_vol, jnp.maximum(conc_new, _CONC_FLOOR), 0.0)
    conc_safe = jnp.where(has_vol, conc_out, 1.0)
    h_new = jnp.where(has_vol, vol_new / conc_safe, 0.0)
    vol_safe = jnp.where(has_vol, vol_new, 1.0)
    # Empty (ice-free) cells are filled at the basal/ocean freezing point
    # T_freeze_ocean (271.35 K) — there is no ice surface there.
    T_new = jnp.where(has_vol, enth_new / vol_safe, T_freeze_ocean)

    # --- Energy-conserving temperature treatment (finding #2) -------------
    # ``enth`` is advected in flux form, which conserves total enthalpy to
    # machine precision; the conserved energy is then carried by ``T*vol``.
    # The PREVIOUS hard clip ``clip(T_new, T_ice_min, T_max)`` deleted/created
    # energy whenever it fired: under CFL>1 the independent vol/enth limiters
    # let ``T = enth/vol`` overshoot (verified up to ~700 K), and clamping T
    # to the melt point silently removed that enthalpy with no flux to credit
    # it -> energy non-conservation.  We instead clamp ONLY to a wide,
    # non-binding numerical-safety range (cf. the salinity channel in
    # sea_ice.py, which makes the identical choice for the same reason): this
    # catches NaN/absurd values for downstream stability without touching the
    # physical melt point.  At the supported CFL<=1 (force with
    # transport_subcycles>1) PPM is monotone, this clamp is non-binding, and
    # energy is conserved exactly across the step.
    T_lo = T_ice_min - _T_SAFETY_MARGIN_K
    T_hi = T_max + _T_SAFETY_MARGIN_K
    T_new = jnp.clip(T_new, T_lo, T_hi)

    return h_new, conc_out, T_new


def zero_si3_prather_moments(contents: jnp.ndarray) -> SI3PratherMoments:
    """Cold-start SI3's five prognostic moments as dtype-identical zero arrays.

    This is the ``ln_rstart = .FALSE.`` arm at
    ``icedyn_adv_pra.F90:1361-1370``.  ``contents`` is a packed collection of
    extensive tracers with shape ``(x_with_halo, y_with_halo, n_tracer)``.
    """

    zero = jnp.zeros_like(contents)
    return zero, zero, zero, zero, zero


def _si3_prather_limit_smooth(
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    wet: jnp.ndarray,
    limit_sharpness_scale: float,
    along_x: bool,
) -> tuple[jnp.ndarray, SI3PratherMoments]:
    """C1 form of the SI3 x/y limiter (``icedyn_adv_pra.F90:534-568,757-791``).

    Same statement order as the hard limiter; every ``MAX``/``MIN``/``ABS`` and
    the ``content > 0`` gate is a one-sided C1 limit (``core.smooth``), bitwise
    NEMO outside its band.  ``|s|`` is ``ramp(s) + ramp(-s)``: exact for
    ``|s| >= w``, never above ``|s|``, zero at zero.
    """

    sr = nemo_source_round
    s = limit_sharpness_scale
    sx, sy, sxx, syy, sxy = moments
    slope, second = (sx, sxx) if along_x else (sy, syy)
    one_third = sr(_SI3_PRA_ONE / _SI3_PRA_THREE)
    content = sr(positive_part_c1(content, s / _SI3_PRA_AREA_FLOOR))
    slope_cap = sr(_SI3_PRA_SLOPE_CAP_FACTOR * content)
    # Band widths relative to the local cap are numerical constants for AD (stop_gradient): their own
    # derivative is a smoothing artefact, and at zero content it overflows in fp32 (s / epsi20 = 1e22,
    # squared) into NaN cotangents (codex SW rev1 HIGH).
    s_cap = lax.stop_gradient(s / (slope_cap + _SI3_PRA_AREA_FLOOR))
    s_content = lax.stop_gradient(s / (content + _SI3_PRA_AREA_FLOOR))
    slope = sr(min_c1(sr(max_c1(slope, -slope_cap, s_cap)), slope_cap, s_cap))
    abs_slope = sr(positive_part_c1(slope, s_cap) + positive_part_c1(-slope, s_cap))
    second_upper = sr(
        sr(_SI3_PRA_SECOND_MOMENT_FACTOR * content) - sr(one_third * abs_slope)
    )
    second_lower = sr(max_c1(second, sr(abs_slope - content), s_content))
    second = sr(min_c1(second_lower, second_upper, s_content))
    sxy = sr(min_c1(sr(max_c1(sxy, -content, s_content)), content, s_content))
    if along_x:
        sx, sxx = slope, second
    else:
        sy, syy = slope, second
    wet3 = wet[..., None].astype(content.dtype)
    active3 = smoothstep_cubic(content * (s / _SI3_PRA_AREA_FLOOR))
    return content, tuple(
        sr(sr(value * wet3) * active3) for value in (sx, sy, sxx, syy, sxy)
    )


def _si3_prather_limit_x(
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    wet: jnp.ndarray,
    limit_sharpness_scale: float = math.inf,
) -> tuple[jnp.ndarray, SI3PratherMoments]:
    """SI3 x-sweep limiter, ``icedyn_adv_pra.F90:534-568``."""

    if limit_sharpness_scale != math.inf:
        return _si3_prather_limit_smooth(
            content, moments, wet, limit_sharpness_scale, along_x=True
        )
    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    one_third = sr(_SI3_PRA_ONE / _SI3_PRA_THREE)
    content = sr(jnp.maximum(_SI3_PRA_ZERO, content))
    slope_cap = sr(_SI3_PRA_SLOPE_CAP_FACTOR * content)
    negative_slope_cap = sr(-slope_cap)
    sx = sr(jnp.minimum(slope_cap, sr(jnp.maximum(negative_slope_cap, sx))))
    abs_sx = sr(jnp.abs(sx))
    second_upper = sr(
        sr(_SI3_PRA_SECOND_MOMENT_FACTOR * content) - sr(one_third * abs_sx)
    )
    second_lower = sr(jnp.maximum(sr(abs_sx - content), sxx))
    sxx = sr(jnp.minimum(second_upper, second_lower))
    negative_content = sr(-content)
    sxy = sr(jnp.minimum(content, sr(jnp.maximum(negative_content, sxy))))
    wet3 = wet[..., None].astype(content.dtype)
    active3 = content > _SI3_PRA_ZERO
    return content, (
        sr(jnp.where(active3, sr(sx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(syy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxy * wet3), _SI3_PRA_ZERO)),
    )


def _si3_prather_limit_y(
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    wet: jnp.ndarray,
    limit_sharpness_scale: float = math.inf,
) -> tuple[jnp.ndarray, SI3PratherMoments]:
    """SI3 y-sweep limiter, ``icedyn_adv_pra.F90:757-791``."""

    if limit_sharpness_scale != math.inf:
        return _si3_prather_limit_smooth(
            content, moments, wet, limit_sharpness_scale, along_x=False
        )
    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    one_third = sr(_SI3_PRA_ONE / _SI3_PRA_THREE)
    content = sr(jnp.maximum(_SI3_PRA_ZERO, content))
    slope_cap = sr(_SI3_PRA_SLOPE_CAP_FACTOR * content)
    negative_slope_cap = sr(-slope_cap)
    sy = sr(jnp.minimum(slope_cap, sr(jnp.maximum(negative_slope_cap, sy))))
    abs_sy = sr(jnp.abs(sy))
    second_upper = sr(
        sr(_SI3_PRA_SECOND_MOMENT_FACTOR * content) - sr(one_third * abs_sy)
    )
    second_lower = sr(jnp.maximum(sr(abs_sy - content), syy))
    syy = sr(jnp.minimum(second_upper, second_lower))
    negative_content = sr(-content)
    sxy = sr(jnp.minimum(content, sr(jnp.maximum(negative_content, sxy))))
    wet3 = wet[..., None].astype(content.dtype)
    active3 = content > _SI3_PRA_ZERO
    return content, (
        sr(jnp.where(active3, sr(sx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(syy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxy * wet3), _SI3_PRA_ZERO)),
    )


def si3_lane_prather_limit_x(
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    wet: jnp.ndarray,
) -> tuple[jnp.ndarray, SI3PratherMoments]:
    """SI3 lane x limiter with gfortran ``MAXSD`` tie operand order."""

    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    one_third = sr(_SI3_PRA_ONE / _SI3_PRA_THREE)
    content = sr(jnp.maximum(_SI3_PRA_ZERO, content))
    slope_cap = sr(_SI3_PRA_SLOPE_CAP_FACTOR * content)
    negative_slope_cap = sr(-slope_cap)
    sx = sr(jnp.minimum(slope_cap, sr(jnp.maximum(negative_slope_cap, sx))))
    abs_sx = sr(jnp.abs(sx))
    second_upper = sr(
        sr(_SI3_PRA_SECOND_MOMENT_FACTOR * content) - sr(one_third * abs_sx)
    )
    excess_x = sr(abs_sx - content)
    second_lower = sr(jnp.where(excess_x > sxx, excess_x, sxx))
    sxx = sr(jnp.minimum(second_upper, second_lower))
    negative_content = sr(-content)
    sxy = sr(jnp.minimum(content, sr(jnp.maximum(negative_content, sxy))))
    wet3 = wet[..., None].astype(content.dtype)
    active3 = content > _SI3_PRA_ZERO
    return content, (
        sr(jnp.where(active3, sr(sx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(syy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxy * wet3), _SI3_PRA_ZERO)),
    )


def si3_lane_prather_limit_y(
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    wet: jnp.ndarray,
) -> tuple[jnp.ndarray, SI3PratherMoments]:
    """SI3 lane y limiter with gfortran ``MAXSD`` tie operand order."""

    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    one_third = sr(_SI3_PRA_ONE / _SI3_PRA_THREE)
    content = sr(jnp.maximum(_SI3_PRA_ZERO, content))
    slope_cap = sr(_SI3_PRA_SLOPE_CAP_FACTOR * content)
    negative_slope_cap = sr(-slope_cap)
    sy = sr(jnp.minimum(slope_cap, sr(jnp.maximum(negative_slope_cap, sy))))
    abs_sy = sr(jnp.abs(sy))
    second_upper = sr(
        sr(_SI3_PRA_SECOND_MOMENT_FACTOR * content) - sr(one_third * abs_sy)
    )
    excess_y = sr(abs_sy - content)
    second_lower = sr(jnp.where(excess_y > syy, excess_y, syy))
    syy = sr(jnp.minimum(second_upper, second_lower))
    negative_content = sr(-content)
    sxy = sr(jnp.minimum(content, sr(jnp.maximum(negative_content, sxy))))
    wet3 = wet[..., None].astype(content.dtype)
    active3 = content > _SI3_PRA_ZERO
    return content, (
        sr(jnp.where(active3, sr(sx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxx * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(syy * wet3), _SI3_PRA_ZERO)),
        sr(jnp.where(active3, sr(sxy * wet3), _SI3_PRA_ZERO)),
    )


def _si3_prather_merge_from_left(
    area: jnp.ndarray,
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    flux_area: jnp.ndarray,
    flux_content: jnp.ndarray,
    flux_moments: SI3PratherMoments,
) -> tuple[jnp.ndarray, jnp.ndarray, SI3PratherMoments]:
    """Apply SI3's positive-U receiver program (Fortran lines 667-686)."""

    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    fx, fy, fxx, fyy, fxy = flux_moments
    area = sr(area + flux_area)
    alpha = sr(flux_area / area)
    one = sr(_SI3_PRA_ONE - alpha)
    alpha2 = sr(alpha * alpha)
    one2 = sr(one * one)
    content = sr(content + flux_content)
    displacement = sr(
        sr(alpha[..., None] * content) - sr(one[..., None] * flux_content)
    )
    sx = sr(
        sr(sr(alpha[..., None] * fx) + sr(one[..., None] * sx))
        + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * displacement)
    )
    first = sr(sr(alpha2[..., None] * fxx) + sr(one2[..., None] * sxx))
    alpha_one = sr(alpha * one)
    first_correction = sr(alpha_one[..., None] * sr(sx - fx))
    second_correction = sr(sr(one - alpha)[..., None] * displacement)
    correction = sr(
        _SI3_PRA_SECOND_MOMENT_MERGE_FACTOR
        * sr(first_correction - second_correction)
    )
    sxx = sr(first + correction)
    cross_base = sr(sr(alpha[..., None] * fxy) + sr(one[..., None] * sxy))
    negative_one = sr(-one)
    cross_pair = sr(
        sr(negative_one[..., None] * fy) + sr(alpha[..., None] * sy)
    )
    sxy = sr(cross_base + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * cross_pair))
    sy = sr(sy + fy)
    syy = sr(syy + fyy)
    return area, content, (sx, sy, sxx, syy, sxy)


def _si3_prather_merge_from_right(
    area: jnp.ndarray,
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    flux_area: jnp.ndarray,
    flux_content: jnp.ndarray,
    flux_moments: SI3PratherMoments,
) -> tuple[jnp.ndarray, jnp.ndarray, SI3PratherMoments]:
    """Apply SI3's negative-U receiver program (Fortran lines 688-707)."""

    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    fx, fy, fxx, fyy, fxy = flux_moments
    area = sr(area + flux_area)
    alpha = sr(flux_area / area)
    one = sr(_SI3_PRA_ONE - alpha)
    alpha2 = sr(alpha * alpha)
    one2 = sr(one * one)
    content = sr(content + flux_content)
    negative_alpha = sr(-alpha)
    displacement = sr(
        sr(negative_alpha[..., None] * content)
        + sr(one[..., None] * flux_content)
    )
    sx = sr(
        sr(sr(alpha[..., None] * fx) + sr(one[..., None] * sx))
        + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * displacement)
    )
    first = sr(sr(alpha2[..., None] * fxx) + sr(one2[..., None] * sxx))
    alpha_one = sr(alpha * one)
    negative_sx = sr(-sx)
    first_correction = sr(alpha_one[..., None] * sr(negative_sx + fx))
    second_correction = sr(sr(one - alpha)[..., None] * displacement)
    correction = sr(
        _SI3_PRA_SECOND_MOMENT_MERGE_FACTOR
        * sr(first_correction + second_correction)
    )
    sxx = sr(first + correction)
    cross_base = sr(sr(alpha[..., None] * fxy) + sr(one[..., None] * sxy))
    cross_pair = sr(sr(one[..., None] * fy) - sr(alpha[..., None] * sy))
    sxy = sr(cross_base + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * cross_pair))
    sy = sr(sy + fy)
    syy = sr(syy + fyy)
    return area, content, (sx, sy, sxx, syy, sxy)


def _si3_prather_merge_from_below(
    area: jnp.ndarray,
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    flux_area: jnp.ndarray,
    flux_content: jnp.ndarray,
    flux_moments: SI3PratherMoments,
) -> tuple[jnp.ndarray, jnp.ndarray, SI3PratherMoments]:
    """Apply SI3's positive-V receiver program (Fortran lines 891-910)."""

    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    fx, fy, fxx, fyy, fxy = flux_moments
    area = sr(area + flux_area)
    alpha = sr(flux_area / area)
    one = sr(_SI3_PRA_ONE - alpha)
    alpha2 = sr(alpha * alpha)
    one2 = sr(one * one)
    content = sr(content + flux_content)
    displacement = sr(
        sr(alpha[..., None] * content) - sr(one[..., None] * flux_content)
    )
    sy = sr(
        sr(sr(alpha[..., None] * fy) + sr(one[..., None] * sy))
        + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * displacement)
    )
    first = sr(sr(alpha2[..., None] * fyy) + sr(one2[..., None] * syy))
    alpha_one = sr(alpha * one)
    first_correction = sr(alpha_one[..., None] * sr(sy - fy))
    second_correction = sr(sr(one - alpha)[..., None] * displacement)
    correction = sr(
        _SI3_PRA_SECOND_MOMENT_MERGE_FACTOR
        * sr(first_correction - second_correction)
    )
    syy = sr(first + correction)
    cross_base = sr(sr(alpha[..., None] * fxy) + sr(one[..., None] * sxy))
    negative_one = sr(-one)
    cross_pair = sr(
        sr(negative_one[..., None] * fx) + sr(alpha[..., None] * sx)
    )
    sxy = sr(cross_base + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * cross_pair))
    sx = sr(sx + fx)
    sxx = sr(sxx + fxx)
    return area, content, (sx, sy, sxx, syy, sxy)


def _si3_prather_merge_from_above(
    area: jnp.ndarray,
    content: jnp.ndarray,
    moments: SI3PratherMoments,
    flux_area: jnp.ndarray,
    flux_content: jnp.ndarray,
    flux_moments: SI3PratherMoments,
) -> tuple[jnp.ndarray, jnp.ndarray, SI3PratherMoments]:
    """Apply SI3's negative-V receiver program (Fortran lines 912-930)."""

    sr = nemo_source_round
    sx, sy, sxx, syy, sxy = moments
    fx, fy, fxx, fyy, fxy = flux_moments
    area = sr(area + flux_area)
    alpha = sr(flux_area / area)
    one = sr(_SI3_PRA_ONE - alpha)
    alpha2 = sr(alpha * alpha)
    one2 = sr(one * one)
    content = sr(content + flux_content)
    negative_alpha = sr(-alpha)
    displacement = sr(
        sr(negative_alpha[..., None] * content)
        + sr(one[..., None] * flux_content)
    )
    sy = sr(
        sr(sr(alpha[..., None] * fy) + sr(one[..., None] * sy))
        + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * displacement)
    )
    first = sr(sr(alpha2[..., None] * fyy) + sr(one2[..., None] * syy))
    alpha_one = sr(alpha * one)
    negative_sy = sr(-sy)
    first_correction = sr(alpha_one[..., None] * sr(negative_sy + fy))
    second_correction = sr(sr(one - alpha)[..., None] * displacement)
    correction = sr(
        _SI3_PRA_SECOND_MOMENT_MERGE_FACTOR
        * sr(first_correction + second_correction)
    )
    syy = sr(first + correction)
    cross_base = sr(sr(alpha[..., None] * fxy) + sr(one[..., None] * sxy))
    cross_pair = sr(sr(one[..., None] * fx) - sr(alpha[..., None] * sx))
    sxy = sr(cross_base + sr(_SI3_PRA_FLUX_MOMENT_FACTOR * cross_pair))
    sx = sr(sx + fx)
    sxx = sr(sxx + fxx)
    return area, content, (sx, sy, sxx, syy, sxy)


def _si3_prather_x_substep(
    contents: jnp.ndarray,
    moments: SI3PratherMoments,
    u_transport: jnp.ndarray,
    cell_area: jnp.ndarray,
    wet: jnp.ndarray,
    dt: float | jnp.ndarray,
    *,
    initial_area: jnp.ndarray,
    first_sweep: bool,
    halo_width: int,
    subcycle_index: int = 1,
    subcycles: int = 1,
    ihls: int | None = None,
    pcrh: float | jnp.ndarray | None = None,
    strict_loop_domains: bool = False,
    _plant_omit_donor_readjust: bool = False,
    _plant_symmetric_neg_zfx: bool = False,
    _plant_corrupt_receiver_flux: bool = False,
    limit_sharpness_scale: float = math.inf,
) -> tuple[jnp.ndarray, SI3PratherMoments, jnp.ndarray]:
    """One x sweep of SI3 ``adv_x`` (``icedyn_adv_pra.f90:513-733``)."""

    n_x = contents.shape[0]
    ihls_val = (
        (0 if subcycles == 1 else max(0, halo_width - subcycle_index))
        if ihls is None
        else ihls
    )
    first_flag = (1 if first_sweep else 0) if pcrh is None else int(round(float(pcrh)))
    ji0 = 1 + ihls_val
    jj0 = first_flag + ihls_val
    index = jnp.arange(n_x)
    index_y = jnp.arange(contents.shape[1])
    limit_mask = (index >= halo_width - ji0) & (index < n_x - halo_width + ji0)
    cross_mask = (index_y >= halo_width - jj0) & (index_y < contents.shape[1] - halo_width + jj0)
    receiver_width = ji0 - 1
    receiver_mask = (index >= halo_width - receiver_width) & (
        index < n_x - halo_width + receiver_width
    )
    face_mask = (index >= halo_width - ji0) & (index < n_x - halo_width + receiver_width)
    limit_mask_xy = limit_mask[:, None] & cross_mask[None, :]
    receiver_mask_xy = receiver_mask[:, None] & cross_mask[None, :]
    face_mask_xy = face_mask[:, None] & cross_mask[None, :]
    sr = nemo_source_round
    if pcrh is None:
        pcrh_val = _SI3_PRA_ONE if first_sweep else _SI3_PRA_ZERO
    else:
        pcrh_val = jnp.asarray(pcrh, dtype=contents.dtype)
    one_minus_pcrh = sr(_SI3_PRA_ONE - pcrh_val)
    if limit_sharpness_scale == math.inf:
        zpsm_init = sr(
            jnp.maximum(
                sr(sr(pcrh_val * cell_area) + sr(one_minus_pcrh * initial_area)),
                _SI3_PRA_AREA_FLOOR,
            )
        )
    else:  # C1 epsi20 area floor (band epsi20 / limit_sharpness_scale)
        zpsm_init = sr(
            max_c1(
                sr(sr(pcrh_val * cell_area) + sr(one_minus_pcrh * initial_area)),
                _SI3_PRA_AREA_FLOOR,
                limit_sharpness_scale / _SI3_PRA_AREA_FLOOR,
            )
        )
    sweep_area = (
        sr(jnp.where(limit_mask_xy, zpsm_init, initial_area))
        if strict_loop_domains
        else zpsm_init
    )

    if strict_loop_domains:
        limited_content, limited_moments = si3_lane_prather_limit_x(
            contents, moments, wet
        )
    else:
        limited_content, limited_moments = _si3_prather_limit_x(
            contents, moments, wet, limit_sharpness_scale
        )
    content = sr(jnp.where(limit_mask_xy[..., None], limited_content, contents))
    moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(limit_mask_xy[..., None], new, old))
            for new, old in zip(limited_moments, moments, strict=True)
        ),
    )
    sx, sy, sxx, syy, sxy = moments

    positive = (u_transport >= 0.0) & (limit_mask_xy if strict_loop_domains else face_mask_xy)
    negative = (u_transport < 0.0) & face_mask_xy
    dt_val = jnp.asarray(dt, dtype=contents.dtype) if strict_loop_domains else dt

    # NEMO first computes and removes every right-going slab
    # (icedyn_adv_pra.F90:570-616).  The negative-face flux loop then reads
    # those already-updated donor boxes at i+1 (:618-637).  Preserving that
    # ordering matters when one cell exports through both faces.
    sweep_area_denom = (
        jnp.where(positive, sweep_area, _SI3_PRA_ONE)
        if strict_loop_domains
        else sweep_area
    )
    positive_alpha = sr(
        jnp.where(
            positive,
            sr(sr(u_transport * dt_val) / sweep_area_denom),
            _SI3_PRA_ZERO,
        )
    )
    positive_one = sr(_SI3_PRA_ONE - positive_alpha)
    positive_alpha2 = sr(positive_alpha * positive_alpha)
    positive_alpha3 = sr(positive_alpha2 * positive_alpha)
    # Keep SI3's written operation order: zalf is formed first and zfm is
    # reconstructed as zalf*zpsm (icedyn_adv_pra.F90:570-582).  Cancelling
    # this product algebraically changes receiver fractions at fp64.
    positive_flux_area = sr(
        jnp.where(
            positive, sr(positive_alpha * sweep_area), _SI3_PRA_ZERO
        )
    )
    positive_delta = sr(positive_one - positive_alpha)
    positive_flux_content = sr(
        positive_alpha[..., None]
        * sr(
            content
            + sr(
                positive_one[..., None]
                * sr(sx + sr(positive_delta[..., None] * sxx))
            )
        )
    )
    positive_flux_content = sr(
        jnp.where(positive[..., None], positive_flux_content, _SI3_PRA_ZERO)
    )
    positive_flux_x = sr(
        jnp.where(
            positive[..., None],
            sr(
                positive_alpha2[..., None]
                * sr(
                    sx
                    + sr(
                        sr(_SI3_PRA_FLUX_MOMENT_FACTOR * positive_one)[..., None]
                        * sxx
                    )
                )
            ),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_xx = sr(
        jnp.where(
            positive[..., None],
            sr(positive_alpha3[..., None] * sxx),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_y = sr(
        jnp.where(
            positive[..., None],
            sr(
                positive_alpha[..., None]
                * sr(sy + sr(positive_one[..., None] * sxy))
            ),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_yy = sr(
        jnp.where(
            positive[..., None],
            sr(positive_alpha[..., None] * syy),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_xy = sr(
        jnp.where(
            positive[..., None],
            sr(positive_alpha2[..., None] * sxy),
            _SI3_PRA_ZERO,
        )
    )

    positive_one2 = sr(positive_one * positive_one)
    positive_one3 = sr(positive_one2 * positive_one)
    area_after_right_expr = sr(sweep_area - positive_flux_area)
    content_after_right_expr = sr(content - positive_flux_content)
    sx_after_right_expr = sr(
        positive_one2[..., None]
        * sr(
            sx
            - sr(
                sr(_SI3_PRA_FLUX_MOMENT_FACTOR * positive_alpha)[..., None]
                * sxx
            )
        )
    )
    sxx_after_right_expr = sr(positive_one3[..., None] * sxx)
    sy_after_right_expr = sr(sy - positive_flux_y)
    syy_after_right_expr = sr(syy - positive_flux_yy)
    sxy_after_right_expr = sr(positive_one2[..., None] * sxy)
    if strict_loop_domains:
        area_after_right = jnp.where(positive, area_after_right_expr, sweep_area)
        if _plant_omit_donor_readjust:
            content_after_right = content
            sx_after_right = sx
            sxx_after_right = sxx
            sy_after_right = sy
            syy_after_right = syy
            sxy_after_right = sxy
        else:
            content_after_right = jnp.where(
                positive[..., None], content_after_right_expr, content
            )
            sx_after_right = jnp.where(positive[..., None], sx_after_right_expr, sx)
            sxx_after_right = jnp.where(positive[..., None], sxx_after_right_expr, sxx)
            sy_after_right = jnp.where(positive[..., None], sy_after_right_expr, sy)
            syy_after_right = jnp.where(positive[..., None], syy_after_right_expr, syy)
            sxy_after_right = jnp.where(positive[..., None], sxy_after_right_expr, sxy)
    else:
        area_after_right = area_after_right_expr
        content_after_right = content_after_right_expr
        sx_after_right = sx_after_right_expr
        sxx_after_right = sxx_after_right_expr
        sy_after_right = sy_after_right_expr
        syy_after_right = syy_after_right_expr
        sxy_after_right = sxy_after_right_expr

    # Negative fluxes use the post-positive residual of donor i+1 exactly as
    # NEMO does at icedyn_adv_pra.F90:618-664, rather than independently
    # extracting both slabs from the step-entry polynomial.
    negative_donor_area = jnp.roll(area_after_right, -1, axis=0)
    negative_donor_content = jnp.roll(content_after_right, -1, axis=0)
    negative_donor_sx = jnp.roll(sx_after_right, -1, axis=0)
    negative_donor_sy = jnp.roll(sy_after_right, -1, axis=0)
    negative_donor_sxx = jnp.roll(sxx_after_right, -1, axis=0)
    negative_donor_syy = jnp.roll(syy_after_right, -1, axis=0)
    negative_donor_sxy = jnp.roll(sxy_after_right, -1, axis=0)
    negative_velocity = sr(-u_transport)
    negative_donor_area_denom = (
        jnp.where(negative, negative_donor_area, _SI3_PRA_ONE)
        if strict_loop_domains
        else negative_donor_area
    )
    negative_alpha = sr(
        jnp.where(
            negative,
            sr(sr(negative_velocity * dt_val) / negative_donor_area_denom),
            _SI3_PRA_ZERO,
        )
    )
    negative_one = sr(_SI3_PRA_ONE - negative_alpha)
    negative_alpha2 = sr(negative_alpha * negative_alpha)
    negative_alpha3 = sr(negative_alpha2 * negative_alpha)
    negative_flux_area = sr(
        jnp.where(
            negative,
            sr(negative_alpha * negative_donor_area),
            _SI3_PRA_ZERO,
        )
    )
    negative_delta = sr(negative_one - negative_alpha)
    negative_flux_content = sr(
        negative_alpha[..., None]
        * sr(
            negative_donor_content
            - sr(
                negative_one[..., None]
                * sr(
                    negative_donor_sx
                    - sr(negative_delta[..., None] * negative_donor_sxx)
                )
            )
        )
    )
    negative_flux_content = sr(
        jnp.where(negative[..., None], negative_flux_content, _SI3_PRA_ZERO)
    )
    if _plant_symmetric_neg_zfx:
        negative_flux_x = sr(
            jnp.where(
                negative[..., None],
                sr(
                    negative_alpha2[..., None]
                    * sr(
                        negative_donor_sx
                        - sr(
                            sr(_SI3_PRA_FLUX_MOMENT_FACTOR * negative_one)[..., None]
                            * negative_donor_sxx
                        )
                    )
                ),
                _SI3_PRA_ZERO,
            )
        )
    else:
        negative_flux_x = jnp.zeros_like(negative_flux_content)
    negative_flux_xx = sr(
        jnp.where(
            negative[..., None],
            sr(negative_alpha3[..., None] * negative_donor_sxx),
            _SI3_PRA_ZERO,
        )
    )
    negative_flux_y = sr(
        jnp.where(
            negative[..., None],
            sr(
                negative_alpha[..., None]
                * sr(
                    negative_donor_sy
                    - sr(negative_one[..., None] * negative_donor_sxy)
                )
            ),
            _SI3_PRA_ZERO,
        )
    )
    negative_flux_yy = sr(
        jnp.where(
            negative[..., None],
            sr(negative_alpha[..., None] * negative_donor_syy),
            _SI3_PRA_ZERO,
        )
    )
    negative_flux_xy = sr(
        jnp.where(
            negative[..., None],
            sr(negative_alpha2[..., None] * negative_donor_sxy),
            _SI3_PRA_ZERO,
        )
    )

    out_left = (
        (receiver_mask_xy & jnp.roll(negative, 1, axis=0))
        if strict_loop_domains
        else jnp.roll(negative, 1, axis=0)
    )
    left_velocity = jnp.roll(u_transport, 1, axis=0)
    area_after_right_denom = (
        jnp.where(out_left, area_after_right, _SI3_PRA_ONE)
        if strict_loop_domains
        else area_after_right
    )
    left_alpha = sr(
        jnp.where(
            out_left,
            sr(sr(sr(-left_velocity) * dt_val) / area_after_right_denom),
            _SI3_PRA_ZERO,
        )
    )
    left_one = sr(_SI3_PRA_ONE - left_alpha)
    left_one2 = sr(left_one * left_one)
    left_one3 = sr(left_one2 * left_one)
    left_flux_area = sr(
        jnp.where(
            out_left,
            jnp.roll(negative_flux_area, 1, axis=0),
            _SI3_PRA_ZERO,
        )
    )
    left_flux_content = sr(
        jnp.where(
            out_left[..., None],
            jnp.roll(negative_flux_content, 1, axis=0),
            _SI3_PRA_ZERO,
        )
    )
    area_expr = sr(area_after_right - left_flux_area)
    content_expr = sr(content_after_right - left_flux_content)
    sx_expr = sr(
        left_one2[..., None]
        * sr(
            sx_after_right
            + sr(
                sr(_SI3_PRA_FLUX_MOMENT_FACTOR * left_alpha)[..., None]
                * sxx_after_right
            )
        )
    )
    sxx_expr = sr(left_one3[..., None] * sxx_after_right)
    left_flux_y = sr(
        jnp.where(
            out_left[..., None],
            jnp.roll(negative_flux_y, 1, axis=0),
            _SI3_PRA_ZERO,
        )
    )
    left_flux_yy = sr(
        jnp.where(
            out_left[..., None],
            jnp.roll(negative_flux_yy, 1, axis=0),
            _SI3_PRA_ZERO,
        )
    )
    sy_expr = sr(sy_after_right - left_flux_y)
    syy_expr = sr(syy_after_right - left_flux_yy)
    sxy_expr = sr(left_one2[..., None] * sxy_after_right)
    if strict_loop_domains:
        area = jnp.where(out_left, area_expr, area_after_right)
        if _plant_omit_donor_readjust:
            content = content_after_right
            sx = sx_after_right
            sxx = sxx_after_right
            sy = sy_after_right
            syy = syy_after_right
            sxy = sxy_after_right
        else:
            content = jnp.where(out_left[..., None], content_expr, content_after_right)
            sx = jnp.where(out_left[..., None], sx_expr, sx_after_right)
            sxx = jnp.where(out_left[..., None], sxx_expr, sxx_after_right)
            sy = jnp.where(out_left[..., None], sy_expr, sy_after_right)
            syy = jnp.where(out_left[..., None], syy_expr, syy_after_right)
            sxy = jnp.where(out_left[..., None], sxy_expr, sxy_after_right)
    else:
        area = area_expr
        content = content_expr
        sx = sx_expr
        sxx = sxx_expr
        sy = sy_expr
        syy = syy_expr
        sxy = sxy_expr
    moments = sx, sy, sxx, syy, sxy

    flux_area = sr(positive_flux_area + negative_flux_area)
    flux_content = sr(positive_flux_content + negative_flux_content)
    if _plant_corrupt_receiver_flux:
        flux_content = sr(flux_content * _SI3_PRA_PLANT_CORRUPT_FACTOR)
    flux_moments = (
        sr(positive_flux_x + negative_flux_x),
        sr(positive_flux_y + negative_flux_y),
        sr(positive_flux_xx + negative_flux_xx),
        sr(positive_flux_yy + negative_flux_yy),
        sr(positive_flux_xy + negative_flux_xy),
    )

    incoming_left = receiver_mask_xy & jnp.roll(positive, 1, axis=0)
    left_area = sr(
        jnp.where(
            incoming_left, jnp.roll(flux_area, 1, axis=0), _SI3_PRA_ZERO
        )
    )
    left_content = sr(
        jnp.where(
            incoming_left[..., None],
            jnp.roll(flux_content, 1, axis=0),
            _SI3_PRA_ZERO,
        )
    )
    left_moments = cast(
        SI3PratherMoments,
        tuple(
            sr(
                jnp.where(
                    incoming_left[..., None],
                    jnp.roll(value, 1, axis=0),
                    _SI3_PRA_ZERO,
                )
            )
            for value in flux_moments
        ),
    )
    area_for_left = (
        jnp.where(incoming_left, area, _SI3_PRA_ONE)
        if strict_loop_domains
        else area
    )
    merged_area, merged_content, merged_moments = _si3_prather_merge_from_left(
        area_for_left, content, moments, left_area, left_content, left_moments
    )
    area = sr(jnp.where(incoming_left, merged_area, area))
    content = sr(jnp.where(incoming_left[..., None], merged_content, content))
    moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(incoming_left[..., None], new, old))
            for new, old in zip(merged_moments, moments, strict=True)
        ),
    )

    incoming_right = receiver_mask_xy & negative
    right_area = sr(jnp.where(incoming_right, flux_area, _SI3_PRA_ZERO))
    right_content = sr(
        jnp.where(incoming_right[..., None], flux_content, _SI3_PRA_ZERO)
    )
    right_moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(incoming_right[..., None], value, _SI3_PRA_ZERO))
            for value in flux_moments
        ),
    )
    area_for_right = (
        jnp.where(incoming_right, area, _SI3_PRA_ONE)
        if strict_loop_domains
        else area
    )
    merged_area, merged_content, merged_moments = _si3_prather_merge_from_right(
        area_for_right, content, moments, right_area, right_content, right_moments
    )
    area = sr(jnp.where(incoming_right, merged_area, area))
    content = sr(jnp.where(incoming_right[..., None], merged_content, content))
    moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(incoming_right[..., None], new, old))
            for new, old in zip(merged_moments, moments, strict=True)
        ),
    )
    return content, moments, area


def _si3_prather_y_substep(
    contents: jnp.ndarray,
    moments: SI3PratherMoments,
    v_transport: jnp.ndarray,
    cell_area: jnp.ndarray,
    wet: jnp.ndarray,
    dt: float | jnp.ndarray,
    *,
    initial_area: jnp.ndarray,
    first_sweep: bool,
    halo_width: int,
    subcycle_index: int = 1,
    subcycles: int = 1,
    ihls: int | None = None,
    pcrh: float | jnp.ndarray | None = None,
    strict_loop_domains: bool = False,
    _plant_omit_donor_readjust: bool = False,
    _plant_corrupt_receiver_flux: bool = False,
    limit_sharpness_scale: float = math.inf,
) -> tuple[jnp.ndarray, SI3PratherMoments, jnp.ndarray]:
    """One y sweep of SI3 ``adv_y`` (``icedyn_adv_pra.f90:736-957``)."""

    ihls_val = (
        (0 if subcycles == 1 else max(0, halo_width - subcycle_index))
        if ihls is None
        else ihls
    )
    first_flag = (1 if first_sweep else 0) if pcrh is None else int(round(float(pcrh)))
    ji0 = first_flag + ihls_val
    jj0 = 1 + ihls_val
    index_x = jnp.arange(contents.shape[0])
    index_y = jnp.arange(contents.shape[1])
    cross_mask = (index_x >= halo_width - ji0) & (index_x < contents.shape[0] - halo_width + ji0)
    limit_mask = (index_y >= halo_width - jj0) & (index_y < contents.shape[1] - halo_width + jj0)
    receiver_width = jj0 - 1
    receiver_mask = (index_y >= halo_width - receiver_width) & (
        index_y < contents.shape[1] - halo_width + receiver_width
    )
    face_mask = (index_y >= halo_width - jj0) & (
        index_y < contents.shape[1] - halo_width + receiver_width
    )
    limit_mask_xy = cross_mask[:, None] & limit_mask[None, :]
    receiver_mask_xy = cross_mask[:, None] & receiver_mask[None, :]
    face_mask_xy = cross_mask[:, None] & face_mask[None, :]
    sr = nemo_source_round
    if pcrh is None:
        pcrh_val = _SI3_PRA_ONE if first_sweep else _SI3_PRA_ZERO
    else:
        pcrh_val = jnp.asarray(pcrh, dtype=contents.dtype)
    one_minus_pcrh = sr(_SI3_PRA_ONE - pcrh_val)
    if limit_sharpness_scale == math.inf:
        zpsm_init = sr(
            jnp.maximum(
                sr(sr(pcrh_val * cell_area) + sr(one_minus_pcrh * initial_area)),
                _SI3_PRA_AREA_FLOOR,
            )
        )
    else:  # C1 epsi20 area floor (band epsi20 / limit_sharpness_scale)
        zpsm_init = sr(
            max_c1(
                sr(sr(pcrh_val * cell_area) + sr(one_minus_pcrh * initial_area)),
                _SI3_PRA_AREA_FLOOR,
                limit_sharpness_scale / _SI3_PRA_AREA_FLOOR,
            )
        )
    sweep_area = (
        sr(jnp.where(limit_mask_xy, zpsm_init, initial_area))
        if strict_loop_domains
        else zpsm_init
    )

    if strict_loop_domains:
        limited_content, limited_moments = si3_lane_prather_limit_y(
            contents, moments, wet
        )
    else:
        limited_content, limited_moments = _si3_prather_limit_y(
            contents, moments, wet, limit_sharpness_scale
        )
    content = sr(jnp.where(limit_mask_xy[..., None], limited_content, contents))
    moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(limit_mask_xy[..., None], new, old))
            for new, old in zip(limited_moments, moments, strict=True)
        ),
    )
    sx, sy, sxx, syy, sxy = moments
    positive = (v_transport >= 0.0) & (limit_mask_xy if strict_loop_domains else face_mask_xy)
    negative = (v_transport < 0.0) & face_mask_xy
    dt_val = jnp.asarray(dt, dtype=contents.dtype) if strict_loop_domains else dt

    sweep_area_denom = (
        jnp.where(positive, sweep_area, _SI3_PRA_ONE)
        if strict_loop_domains
        else sweep_area
    )
    positive_alpha = sr(
        jnp.where(
            positive,
            sr(sr(v_transport * dt_val) / sweep_area_denom),
            _SI3_PRA_ZERO,
        )
    )
    positive_one = sr(_SI3_PRA_ONE - positive_alpha)
    positive_alpha2 = sr(positive_alpha * positive_alpha)
    positive_alpha3 = sr(positive_alpha2 * positive_alpha)
    # Preserve zalf*zpsm exactly as written at icedyn_adv_pra.F90:793-805.
    positive_flux_area = sr(
        jnp.where(
            positive, sr(positive_alpha * sweep_area), _SI3_PRA_ZERO
        )
    )
    positive_delta = sr(positive_one - positive_alpha)
    positive_flux_content = sr(
        positive_alpha[..., None]
        * sr(
            content
            + sr(
                positive_one[..., None]
                * sr(sy + sr(positive_delta[..., None] * syy))
            )
        )
    )
    positive_flux_content = sr(
        jnp.where(positive[..., None], positive_flux_content, _SI3_PRA_ZERO)
    )
    positive_flux_y = sr(
        jnp.where(
            positive[..., None],
            sr(
                positive_alpha2[..., None]
                * sr(
                    sy
                    + sr(
                        sr(_SI3_PRA_FLUX_MOMENT_FACTOR * positive_one)[..., None]
                        * syy
                    )
                )
            ),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_yy = sr(
        jnp.where(
            positive[..., None],
            sr(positive_alpha3[..., None] * syy),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_x = sr(
        jnp.where(
            positive[..., None],
            sr(
                positive_alpha[..., None]
                * sr(sx + sr(positive_one[..., None] * sxy))
            ),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_xx = sr(
        jnp.where(
            positive[..., None],
            sr(positive_alpha[..., None] * sxx),
            _SI3_PRA_ZERO,
        )
    )
    positive_flux_xy = sr(
        jnp.where(
            positive[..., None],
            sr(positive_alpha2[..., None] * sxy),
            _SI3_PRA_ZERO,
        )
    )

    positive_one2 = sr(positive_one * positive_one)
    positive_one3 = sr(positive_one2 * positive_one)
    area_after_up_expr = sr(sweep_area - positive_flux_area)
    content_after_up_expr = sr(content - positive_flux_content)
    sy_after_up_expr = sr(
        positive_one2[..., None]
        * sr(
            sy
            - sr(
                sr(_SI3_PRA_FLUX_MOMENT_FACTOR * positive_alpha)[..., None]
                * syy
            )
        )
    )
    syy_after_up_expr = sr(positive_one3[..., None] * syy)
    sx_after_up_expr = sr(sx - positive_flux_x)
    sxx_after_up_expr = sr(sxx - positive_flux_xx)
    sxy_after_up_expr = sr(positive_one2[..., None] * sxy)
    if strict_loop_domains:
        area_after_up = jnp.where(positive, area_after_up_expr, sweep_area)
        if _plant_omit_donor_readjust:
            content_after_up = content
            sy_after_up = sy
            syy_after_up = syy
            sx_after_up = sx
            sxx_after_up = sxx
            sxy_after_up = sxy
        else:
            content_after_up = jnp.where(
                positive[..., None], content_after_up_expr, content
            )
            sy_after_up = jnp.where(positive[..., None], sy_after_up_expr, sy)
            syy_after_up = jnp.where(positive[..., None], syy_after_up_expr, syy)
            sx_after_up = jnp.where(positive[..., None], sx_after_up_expr, sx)
            sxx_after_up = jnp.where(positive[..., None], sxx_after_up_expr, sxx)
            sxy_after_up = jnp.where(positive[..., None], sxy_after_up_expr, sxy)
    else:
        area_after_up = area_after_up_expr
        content_after_up = content_after_up_expr
        sy_after_up = sy_after_up_expr
        syy_after_up = syy_after_up_expr
        sx_after_up = sx_after_up_expr
        sxx_after_up = sxx_after_up_expr
        sxy_after_up = sxy_after_up_expr

    negative_donor_area = jnp.roll(area_after_up, -1, axis=1)
    negative_donor_content = jnp.roll(content_after_up, -1, axis=1)
    negative_donor_sx = jnp.roll(sx_after_up, -1, axis=1)
    negative_donor_sy = jnp.roll(sy_after_up, -1, axis=1)
    negative_donor_sxx = jnp.roll(sxx_after_up, -1, axis=1)
    negative_donor_syy = jnp.roll(syy_after_up, -1, axis=1)
    negative_donor_sxy = jnp.roll(sxy_after_up, -1, axis=1)
    negative_velocity = sr(-v_transport)
    negative_donor_area_denom = (
        jnp.where(negative, negative_donor_area, _SI3_PRA_ONE)
        if strict_loop_domains
        else negative_donor_area
    )
    negative_alpha = sr(
        jnp.where(
            negative,
            sr(sr(negative_velocity * dt_val) / negative_donor_area_denom),
            _SI3_PRA_ZERO,
        )
    )
    negative_one = sr(_SI3_PRA_ONE - negative_alpha)
    negative_alpha2 = sr(negative_alpha * negative_alpha)
    negative_alpha3 = sr(negative_alpha2 * negative_alpha)
    negative_flux_area = sr(
        jnp.where(
            negative,
            sr(negative_alpha * negative_donor_area),
            _SI3_PRA_ZERO,
        )
    )
    negative_delta = sr(negative_one - negative_alpha)
    negative_flux_content = sr(
        negative_alpha[..., None]
        * sr(
            negative_donor_content
            - sr(
                negative_one[..., None]
                * sr(
                    negative_donor_sy
                    - sr(negative_delta[..., None] * negative_donor_syy)
                )
            )
        )
    )
    negative_flux_content = sr(
        jnp.where(negative[..., None], negative_flux_content, _SI3_PRA_ZERO)
    )
    negative_flux_y = sr(
        jnp.where(
            negative[..., None],
            sr(
                negative_alpha2[..., None]
                * sr(
                    negative_donor_sy
                    - sr(
                        sr(_SI3_PRA_FLUX_MOMENT_FACTOR * negative_one)[..., None]
                        * negative_donor_syy
                    )
                )
            ),
            _SI3_PRA_ZERO,
        )
    )
    negative_flux_yy = sr(
        jnp.where(
            negative[..., None],
            sr(negative_alpha3[..., None] * negative_donor_syy),
            _SI3_PRA_ZERO,
        )
    )
    negative_flux_x = sr(
        jnp.where(
            negative[..., None],
            sr(
                negative_alpha[..., None]
                * sr(
                    negative_donor_sx
                    - sr(negative_one[..., None] * negative_donor_sxy)
                )
            ),
            _SI3_PRA_ZERO,
        )
    )
    negative_flux_xx = sr(
        jnp.where(
            negative[..., None],
            sr(negative_alpha[..., None] * negative_donor_sxx),
            _SI3_PRA_ZERO,
        )
    )
    negative_flux_xy = sr(
        jnp.where(
            negative[..., None],
            sr(negative_alpha2[..., None] * negative_donor_sxy),
            _SI3_PRA_ZERO,
        )
    )

    out_down = (
        (receiver_mask_xy & jnp.roll(negative, 1, axis=1))
        if strict_loop_domains
        else jnp.roll(negative, 1, axis=1)
    )
    down_velocity = jnp.roll(v_transport, 1, axis=1)
    area_after_up_denom = (
        jnp.where(out_down, area_after_up, _SI3_PRA_ONE)
        if strict_loop_domains
        else area_after_up
    )
    down_alpha = sr(
        jnp.where(
            out_down,
            sr(sr(sr(-down_velocity) * dt_val) / area_after_up_denom),
            _SI3_PRA_ZERO,
        )
    )
    down_one = sr(_SI3_PRA_ONE - down_alpha)
    down_one2 = sr(down_one * down_one)
    down_one3 = sr(down_one2 * down_one)
    down_flux_area = sr(
        jnp.where(
            out_down,
            jnp.roll(negative_flux_area, 1, axis=1),
            _SI3_PRA_ZERO,
        )
    )
    down_flux_content = sr(
        jnp.where(
            out_down[..., None],
            jnp.roll(negative_flux_content, 1, axis=1),
            _SI3_PRA_ZERO,
        )
    )
    area_expr = sr(area_after_up - down_flux_area)
    content_expr = sr(content_after_up - down_flux_content)
    sy_expr = sr(
        down_one2[..., None]
        * sr(
            sy_after_up
            + sr(
                sr(_SI3_PRA_FLUX_MOMENT_FACTOR * down_alpha)[..., None]
                * syy_after_up
            )
        )
    )
    syy_expr = sr(down_one3[..., None] * syy_after_up)
    down_flux_x = sr(
        jnp.where(
            out_down[..., None],
            jnp.roll(negative_flux_x, 1, axis=1),
            _SI3_PRA_ZERO,
        )
    )
    down_flux_xx = sr(
        jnp.where(
            out_down[..., None],
            jnp.roll(negative_flux_xx, 1, axis=1),
            _SI3_PRA_ZERO,
        )
    )
    sx_expr = sr(sx_after_up - down_flux_x)
    sxx_expr = sr(sxx_after_up - down_flux_xx)
    sxy_expr = sr(down_one2[..., None] * sxy_after_up)
    if strict_loop_domains:
        area = jnp.where(out_down, area_expr, area_after_up)
        if _plant_omit_donor_readjust:
            content = content_after_up
            sy = sy_after_up
            syy = syy_after_up
            sx = sx_after_up
            sxx = sxx_after_up
            sxy = sxy_after_up
        else:
            content = jnp.where(out_down[..., None], content_expr, content_after_up)
            sy = jnp.where(out_down[..., None], sy_expr, sy_after_up)
            syy = jnp.where(out_down[..., None], syy_expr, syy_after_up)
            sx = jnp.where(out_down[..., None], sx_expr, sx_after_up)
            sxx = jnp.where(out_down[..., None], sxx_expr, sxx_after_up)
            sxy = jnp.where(out_down[..., None], sxy_expr, sxy_after_up)
    else:
        area = area_expr
        content = content_expr
        sy = sy_expr
        syy = syy_expr
        sx = sx_expr
        sxx = sxx_expr
        sxy = sxy_expr
    moments = sx, sy, sxx, syy, sxy

    flux_area = sr(positive_flux_area + negative_flux_area)
    flux_content = sr(positive_flux_content + negative_flux_content)
    if _plant_corrupt_receiver_flux:
        flux_content = sr(flux_content * _SI3_PRA_PLANT_CORRUPT_FACTOR)
    flux_moments = (
        sr(positive_flux_x + negative_flux_x),
        sr(positive_flux_y + negative_flux_y),
        sr(positive_flux_xx + negative_flux_xx),
        sr(positive_flux_yy + negative_flux_yy),
        sr(positive_flux_xy + negative_flux_xy),
    )
    incoming_below = receiver_mask_xy & jnp.roll(positive, 1, axis=1)
    below_area = sr(
        jnp.where(
            incoming_below, jnp.roll(flux_area, 1, axis=1), _SI3_PRA_ZERO
        )
    )
    below_content = sr(
        jnp.where(
            incoming_below[..., None],
            jnp.roll(flux_content, 1, axis=1),
            _SI3_PRA_ZERO,
        )
    )
    below_moments = cast(
        SI3PratherMoments,
        tuple(
            sr(
                jnp.where(
                    incoming_below[..., None],
                    jnp.roll(value, 1, axis=1),
                    _SI3_PRA_ZERO,
                )
            )
            for value in flux_moments
        ),
    )
    area_for_below = (
        jnp.where(incoming_below, area, _SI3_PRA_ONE)
        if strict_loop_domains
        else area
    )
    merged_area, merged_content, merged_moments = _si3_prather_merge_from_below(
        area_for_below, content, moments, below_area, below_content, below_moments
    )
    area = sr(jnp.where(incoming_below, merged_area, area))
    content = sr(jnp.where(incoming_below[..., None], merged_content, content))
    moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(incoming_below[..., None], new, old))
            for new, old in zip(merged_moments, moments, strict=True)
        ),
    )
    incoming_above = receiver_mask_xy & negative
    above_area = sr(jnp.where(incoming_above, flux_area, _SI3_PRA_ZERO))
    above_content = sr(
        jnp.where(incoming_above[..., None], flux_content, _SI3_PRA_ZERO)
    )
    above_moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(incoming_above[..., None], value, _SI3_PRA_ZERO))
            for value in flux_moments
        ),
    )
    area_for_above = (
        jnp.where(incoming_above, area, _SI3_PRA_ONE)
        if strict_loop_domains
        else area
    )
    merged_area, merged_content, merged_moments = _si3_prather_merge_from_above(
        area_for_above, content, moments, above_area, above_content, above_moments
    )
    area = sr(jnp.where(incoming_above, merged_area, area))
    content = sr(jnp.where(incoming_above[..., None], merged_content, content))
    moments = cast(
        SI3PratherMoments,
        tuple(
            sr(jnp.where(incoming_above[..., None], new, old))
            for new, old in zip(merged_moments, moments, strict=True)
        ),
    )
    return content, moments, area


# lbc_lnk signs of the five Prather moments (sx, sy, sxx, syy, sxy), icedyn_adv_pra.F90:438-520:
# first moments change sign across the north fold, second moments do not.
_SI3_PRA_MOMENT_LBC_SIGNS = (-1.0, -1.0, 1.0, 1.0, 1.0)


def _si3_periodic_halo_xy(value: jnp.ndarray, halo_width: int) -> jnp.ndarray:
    """Apply ICE_ADV2D's bi-periodic T-point halo (`usrdef_nam.F90:99`)."""

    interior = value[halo_width:-halo_width, halo_width:-halo_width, ...]
    padding = ((halo_width, halo_width), (halo_width, halo_width)) + ((0, 0),) * (value.ndim - 2)
    return nemo_source_round(jnp.pad(interior, padding, mode="wrap"))


def _validate_si3_prather_spacings(dx, dy, shape, subcycles) -> None:
    """Refuse spacing layouts the CFL selector cannot honour.

    The kernels use ``dy`` as the U-face length (``zudy = u * e2u``) and ``dx``
    as the V-face length (``zvdx = v * e1v``, ``icedyn_adv_pra.F90:135-136``).
    A scalar pair is a uniform Cartesian card, where the same numbers are also
    the CFL lengths.  Array spacings carry ``e1v``/``e2u``, but NEMO's CFL
    divides by ``e1u``/``e2v`` (:119-120) and is a delayed global maximum
    (``mpp_max cdelay='cflice'``, :122), so with arrays the caller must pass
    NEMO's resolved ``subcycles``; the in-kernel estimate is refused.
    """

    for name, value in (("dx", dx), ("dy", dy)):
        if jnp.ndim(value) == 0:
            continue
        if jnp.shape(value) != tuple(shape):
            raise ValueError(
                f"si3_prather array {name} shape {jnp.shape(value)} != velocity shape {tuple(shape)}"
            )
        if subcycles is None:
            raise ValueError(
                f"si3_prather array {name} (e1v/e2u face lengths) cannot select the CFL "
                "cycle count; pass NEMO's resolved subcycles"
            )


def advect_si3_prather_1d(
    contents: jnp.ndarray,
    moments: SI3PratherMoments,
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    cell_area: jnp.ndarray,
    wet: jnp.ndarray,
    dt: float,
    *,
    dx: float | jnp.ndarray,
    dy: float | jnp.ndarray,
    halo_width: int = 2,
    ice_volume_index: int | None = None,
    concentration_index: int | None = None,
    subcycles: int | None = None,
    limit_sharpness_scale: float = SI3_PRA_DEFAULT_LIMIT_SHARPNESS_SCALE,
) -> tuple[jnp.ndarray, SI3PratherMoments, int]:
    """Selectable SI3 Prather transport for the certified 1-D ice rung.

    ``contents`` packs extensive quantities (SI3 `z0*` arrays) on a Cartesian
    C-grid including halos.  A caller must validate that V is identically zero:
    the 2-D alternating-sweep program is rung 3.2, not an implicit extension of
    this rung.  The returned integer is SI3's resolved CFL cycle count from
    ``icedyn_adv_pra.F90:116-132``.  Pass that integer as the static
    ``subcycles`` argument when enclosing the kernel in ``jax.jit``.
    """

    if not limit_sharpness_scale > _SI3_PRA_ZERO:
        raise ValueError("si3_prather limit_sharpness_scale must be > 0 (math.inf = hard NEMO)")
    if contents.ndim != 3:
        raise ValueError("si3_prather requires (x, y, tracer) packed contents")
    if any(moment.shape != contents.shape for moment in moments):
        raise ValueError("si3_prather moment shapes must match packed contents")
    if u_ice.shape != contents.shape[:2] or v_ice.shape != u_ice.shape:
        raise ValueError("si3_prather velocity/contents shapes disagree")
    if cell_area.shape != u_ice.shape or wet.shape != u_ice.shape:
        raise ValueError("si3_prather metric/mask shapes disagree")
    if ice_volume_index is None and concentration_index is None:
        raise ValueError("si3_prather requires volume and concentration indices for Hbig")
    if ice_volume_index is None or concentration_index is None:
        raise ValueError("si3_prather Hbig requires both volume and concentration indices")
    _validate_si3_prather_spacings(dx, dy, u_ice.shape, subcycles)
    if subcycles is None:
        cfl = float(jnp.max(jnp.abs(u_ice)) * dt / dx)
        subcycles = (
            3
            if cfl > _SI3_PRA_CFL_THREE_CYCLE_THRESHOLD
            else 2
            if cfl > _SI3_PRA_CFL_TWO_CYCLE_THRESHOLD
            else 1
        )
    if subcycles not in (1, 2, 3):
        raise ValueError(f"si3_prather subcycles must be 1, 2, or 3; got {subcycles}")
    out = contents
    out_moments = moments
    sr = nemo_source_round
    u_transport = sr(u_ice * dy)
    # SI3 records `ph_i` at the start of every subcycle, but `ph_i` is an
    # intensive work field not refreshed until ice_var_glo2eqv after the
    # entire dynamics call.  Therefore both subcycles see this same
    # step-entry thickness (icedyn_adv_pra.F90:142-160,355-367).
    volume = sr(out[..., ice_volume_index] / cell_area)
    concentration = sr(out[..., concentration_index] / cell_area)
    has_ice = concentration > _SI3_PRA_ICE_PRESENCE
    safe_concentration = sr(
        jnp.where(has_ice, concentration, _SI3_PRA_ONE)
    )
    thickness = sr(
        jnp.where(
            has_ice,
            sr(volume / safe_concentration),
            _SI3_PRA_ZERO,
        )
    )
    neighbors = [
        jnp.roll(jnp.roll(thickness, di, axis=0), dj, axis=1)
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
    ]
    h_max_all = sr(
        jnp.maximum(
            _SI3_PRA_AREA_FLOOR, jnp.max(jnp.stack(neighbors), axis=0)
        )
    )
    subcycle_dt = sr(dt / float(subcycles))
    for subcycle_index in range(1, subcycles + 1):
        ihls = 0 if subcycles == 1 else max(0, halo_width - subcycle_index)
        out, out_moments, _ = _si3_prather_x_substep(
            out,
            out_moments,
            u_transport,
            cell_area,
            wet,
            subcycle_dt,
            initial_area=cell_area,
            first_sweep=True,
            halo_width=halo_width,
            subcycle_index=subcycle_index,
            subcycles=subcycles,
            limit_sharpness_scale=limit_sharpness_scale,
        )
        # Hbig_pra.F90:946-1002: if transport creates ice thicker than the
        # pre-subcycle 9-point maximum at low concentration, increase only
        # concentration.  SI3 intentionally does not modify its moments here.
        volume = sr(out[..., ice_volume_index] / cell_area)
        concentration = sr(out[..., concentration_index] / cell_area)
        has_ice = concentration > _SI3_PRA_ZERO
        safe_concentration = sr(
            jnp.where(has_ice, concentration, _SI3_PRA_ONE)
        )
        thickness = sr(
            jnp.where(
                has_ice,
                sr(volume / safe_concentration),
                _SI3_PRA_ZERO,
            )
        )
        active = jnp.arange(out.shape[0])
        active = (active >= halo_width - ihls) & (active < out.shape[0] - halo_width + ihls)
        correct = (
            active[:, None]
            & (volume > _SI3_PRA_ZERO)
            & (concentration > _SI3_PRA_ZERO)
            & (thickness > h_max_all)
            & (concentration < _SI3_PRA_HBIG_CONCENTRATION_THRESHOLD)
        )
        corrected_concentration = sr(
            volume
            / sr(jnp.minimum(h_max_all, _SI3_PRA_HBIG_MAX_THICKNESS_M))
        )
        corrected_content = sr(corrected_concentration * cell_area)
        out = out.at[..., concentration_index].set(
            sr(
                jnp.where(
                    correct,
                    corrected_content,
                    out[..., concentration_index],
                )
            )
        )
    return out, out_moments, subcycles


def advect_si3_prather_2d(
    contents: jnp.ndarray,
    moments: SI3PratherMoments,
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    cell_area: jnp.ndarray,
    wet: jnp.ndarray,
    dt: float,
    *,
    dx: float | jnp.ndarray,
    dy: float | jnp.ndarray,
    ice_step_index: int,
    nn_fsbc: int = 1,
    halo_width: int = 2,
    ice_volume_index: int | None = None,
    concentration_index: int | None = None,
    subcycles: int | None = None,
    north_fold: str = "none",
    limit_sharpness_scale: float = SI3_PRA_DEFAULT_LIMIT_SHARPNESS_SCALE,
    cycle_hook: Callable[..., tuple[jnp.ndarray, Any]] | None = None,
    cycle_carry: Any = None,
) -> tuple[jnp.ndarray, SI3PratherMoments, int] | tuple[jnp.ndarray, SI3PratherMoments, int, Any]:
    """SI3 Prather x/y split for the shipped single-category ICE_ADV2D card.

    ``cycle_hook`` (optional) runs NEMO's per-cycle corrections INSIDE each
    advection cycle ``jt``, after the advection and the ice-thickness Hbig and
    before the halo refresh, as NEMO 5.0.1 orders them within ``DO jt = 1, icycle``
    (``icedyn_adv_pra.F90:142,405-411,421,424-429,435``).  It is called as
    ``cycle_hook(cycle_entry, transported, carry, subcycle_index=jt,
    subcycle_dt=rDt_ice/icycle, ihls=ihls)`` with the packed contents at the start
    and end of the cycle and must return ``(contents, carry)``; with a hook the
    function returns ``(contents, moments, subcycles, carry)``.  ``None`` (default)
    keeps the previous behaviour and return arity.

    ``north_fold`` selects the halo refresh after each ``jt``: ``"none"`` = the bi-periodic
    ICE_ADV2D halo; ``"orca_f_pivot"`` = NEMO 5.0.1 ``lbc_lnk`` on an ORCA F-pivot grid (E-W
    cyclic, closed south, north fold; ``halo_width == 2``), the shared aEVP lbc
    (``dynamics.si3_orca_f_pivot_halo``) with NEMO's signs: +1 for contents, -1 for the
    first moments ``sx``/``sy``, +1 for ``sxx``/``syy``/``sxy`` (icedyn_adv_pra.F90:438-520).

    Odd ice steps start with x and even ice steps start with y; when CFL
    subcycling is active, the first direction alternates again with ``jt``.
    This is the exact selector at ``icedyn_adv_pra.F90:253-351``.
    """

    if not limit_sharpness_scale > _SI3_PRA_ZERO:
        raise ValueError("si3_prather limit_sharpness_scale must be > 0 (math.inf = hard NEMO)")
    if contents.ndim != 3:
        raise ValueError("si3_prather requires (x, y, tracer) packed contents")
    if any(moment.shape != contents.shape for moment in moments):
        raise ValueError("si3_prather moment shapes must match packed contents")
    if u_ice.shape != contents.shape[:2] or v_ice.shape != u_ice.shape:
        raise ValueError("si3_prather velocity/contents shapes disagree")
    if cell_area.shape != u_ice.shape or wet.shape != u_ice.shape:
        raise ValueError("si3_prather metric/mask shapes disagree")
    if ice_volume_index is None or concentration_index is None:
        raise ValueError("si3_prather requires volume and concentration indices for Hbig")
    if ice_step_index < 1 or nn_fsbc < 1:
        raise ValueError("si3_prather requires positive ice_step_index and nn_fsbc")
    _validate_si3_prather_spacings(dx, dy, u_ice.shape, subcycles)
    from legoesm.ice.dynamics import SI3_NORTH_FOLD_CHOICES, si3_orca_f_pivot_halo
    if north_fold not in SI3_NORTH_FOLD_CHOICES:
        raise ValueError(
            f"si3_prather north_fold must be one of {SI3_NORTH_FOLD_CHOICES}; got {north_fold!r}")
    if north_fold == "orca_f_pivot" and halo_width != 2:
        raise ValueError("si3_prather north_fold='orca_f_pivot' needs halo_width == 2 (NEMO nn_hls)")
    if subcycles is None:
        cfl = max(
            float(jnp.max(jnp.abs(u_ice)) * dt / dx),
            float(jnp.max(jnp.abs(v_ice)) * dt / dy),
        )
        subcycles = (
            3
            if cfl > _SI3_PRA_CFL_THREE_CYCLE_THRESHOLD
            else 2
            if cfl > _SI3_PRA_CFL_TWO_CYCLE_THRESHOLD
            else 1
        )
    if subcycles not in (1, 2, 3):
        raise ValueError(f"si3_prather subcycles must be 1, 2, or 3; got {subcycles}")

    out = contents
    out_moments = moments
    sr = nemo_source_round
    u_transport = sr(u_ice * dy)
    v_transport = sr(v_ice * dx)
    volume = sr(out[..., ice_volume_index] / cell_area)
    concentration = sr(out[..., concentration_index] / cell_area)
    has_ice = concentration > _SI3_PRA_ICE_PRESENCE
    safe_concentration = sr(
        jnp.where(has_ice, concentration, _SI3_PRA_ONE)
    )
    thickness = sr(
        jnp.where(
            has_ice,
            sr(volume / safe_concentration),
            _SI3_PRA_ZERO,
        )
    )
    neighbors = [
        jnp.roll(jnp.roll(thickness, di, axis=0), dj, axis=1)
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
    ]
    h_max_all = sr(
        jnp.maximum(
            _SI3_PRA_AREA_FLOOR, jnp.max(jnp.stack(neighbors), axis=0)
        )
    )
    subcycle_dt = sr(dt / float(subcycles))

    for subcycle_index in range(1, subcycles + 1):
        area = cell_area
        cycle_entry = out
        x_first = ((ice_step_index - 1) // nn_fsbc) % 2 == ((subcycle_index - 1) % 2)
        if x_first:
            out, out_moments, area = _si3_prather_x_substep(
                out,
                out_moments,
                u_transport,
                cell_area,
                wet,
                subcycle_dt,
                initial_area=area,
                first_sweep=True,
                halo_width=halo_width,
                subcycle_index=subcycle_index,
                subcycles=subcycles,
                limit_sharpness_scale=limit_sharpness_scale,
            )
            out, out_moments, area = _si3_prather_y_substep(
                out,
                out_moments,
                v_transport,
                cell_area,
                wet,
                subcycle_dt,
                initial_area=area,
                first_sweep=False,
                halo_width=halo_width,
                subcycle_index=subcycle_index,
                subcycles=subcycles,
                limit_sharpness_scale=limit_sharpness_scale,
            )
        else:
            out, out_moments, area = _si3_prather_y_substep(
                out,
                out_moments,
                v_transport,
                cell_area,
                wet,
                subcycle_dt,
                initial_area=area,
                first_sweep=True,
                halo_width=halo_width,
                subcycle_index=subcycle_index,
                subcycles=subcycles,
                limit_sharpness_scale=limit_sharpness_scale,
            )
            out, out_moments, area = _si3_prather_x_substep(
                out,
                out_moments,
                u_transport,
                cell_area,
                wet,
                subcycle_dt,
                initial_area=area,
                first_sweep=False,
                halo_width=halo_width,
                subcycle_index=subcycle_index,
                subcycles=subcycles,
                limit_sharpness_scale=limit_sharpness_scale,
            )

        volume = sr(out[..., ice_volume_index] / cell_area)
        concentration = sr(out[..., concentration_index] / cell_area)
        has_ice = concentration > _SI3_PRA_ZERO
        safe_concentration = sr(
            jnp.where(has_ice, concentration, _SI3_PRA_ONE)
        )
        thickness = sr(
            jnp.where(
                has_ice,
                sr(volume / safe_concentration),
                _SI3_PRA_ZERO,
            )
        )
        ihls = 0 if subcycles == 1 else max(0, halo_width - subcycle_index)
        active_x = jnp.arange(out.shape[0])
        active_x = (active_x >= halo_width - ihls) & (active_x < out.shape[0] - halo_width + ihls)
        active_y = jnp.arange(out.shape[1])
        active_y = (active_y >= halo_width - ihls) & (active_y < out.shape[1] - halo_width + ihls)
        correct = (
            active_x[:, None]
            & active_y[None, :]
            & (volume > _SI3_PRA_ZERO)
            & (concentration > _SI3_PRA_ZERO)
            & (thickness > h_max_all)
            & (concentration < _SI3_PRA_HBIG_CONCENTRATION_THRESHOLD)
        )
        corrected_concentration = sr(
            volume
            / sr(jnp.minimum(h_max_all, _SI3_PRA_HBIG_MAX_THICKNESS_M))
        )
        corrected_content = sr(corrected_concentration * cell_area)
        out = out.at[..., concentration_index].set(
            sr(
                jnp.where(
                    correct,
                    corrected_content,
                    out[..., concentration_index],
                )
            )
        )
        if cycle_hook is not None:
            # icedyn_adv_pra.F90:405-411 (Hbig_pra, Hsnow_pra), :421 (ice_var_zapneg) and
            # :424-429 (open water) all sit inside DO jt = 1, icycle (:142), before the
            # lbc_lnk at :435.
            out, cycle_carry = cycle_hook(
                cycle_entry, out, cycle_carry,
                subcycle_index=subcycle_index, subcycle_dt=subcycle_dt, ihls=ihls,
            )
        # The shipped root ICE_ADV2D domain is bi-periodic.  NEMO refreshes
        # contents and all five moments after every `jt` at
        # icedyn_adv_pra.F90:432-479.
        if north_fold == "orca_f_pivot":
            # NEMO's cadence (icedyn_adv_pra.F90:435-525): no exchange while ihls > 0 (jt=1 of a
            # multi-cycle step ran on the extended halo); every field when ihls == 0 and jt < icycle;
            # the moments only at jt == icycle.  Contents are folded at the end instead of in
            # icedyn.F90 (the lbc only overwrites halo rows, so the interior is the same).
            if ihls == 0 or subcycle_index == subcycles:
                out = si3_orca_f_pivot_halo(out, "T", 1.0)
                out_moments = cast(
                    SI3PratherMoments,
                    tuple(
                        si3_orca_f_pivot_halo(value, "T", sign)
                        for value, sign in zip(out_moments, _SI3_PRA_MOMENT_LBC_SIGNS)
                    ),
                )
        else:
            out = _si3_periodic_halo_xy(out, halo_width)
            out_moments = cast(
                SI3PratherMoments,
                tuple(_si3_periodic_halo_xy(value, halo_width) for value in out_moments),
            )
    if cycle_hook is not None:
        return out, out_moments, subcycles, cycle_carry
    return out, out_moments, subcycles


# =======================================================================# Rung O4: Full-state ORCA2 SI3 Prather advection elemental kernels
# (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icedyn_adv_pra.f90:513-1156,1519-1588`,
# `ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icevar.f90:615-853`).
# ==============================================================================

_SI3_PRA_HBIG_PLANT_CONCENTRATION_THRESHOLD = 0.01
_SI3_PRA_PLANT_CORRUPT_FACTOR = 1.000001


def si3_active_mask_2d(
    jpi: int,
    jpj: int,
    nn_hls: int,
    ihls: int,
) -> jnp.ndarray:
    """Boolean mask for NEMO `DO_2D( ihls, ihls, ihls, ihls )` (`A2D(ihls)`)."""
    idx_x = jnp.arange(jpi)
    idx_y = jnp.arange(jpj)
    mask_x = (idx_x >= nn_hls - ihls) & (idx_x < jpi - nn_hls + ihls)
    mask_y = (idx_y >= nn_hls - ihls) & (idx_y < jpj - nn_hls + ihls)
    return mask_x[:, None] & mask_y[None, :]


_si3_active_mask_2d = si3_active_mask_2d


def _si3_pack_tracer_axis(
    field: jnp.ndarray,
    moments: SI3PratherMoments,
) -> tuple[jnp.ndarray, SI3PratherMoments, tuple[int, ...]]:
    """Reshape `(jpi, jpj)`, `(jpi, jpj, K)`, or `(jpi, jpj, L, K)` into `(jpi, jpj, N)`."""
    orig_shape = field.shape
    if field.ndim == 2:
        f3 = field[..., None]
        m3 = cast(SI3PratherMoments, tuple(m[..., None] for m in moments))
        return f3, m3, orig_shape
    if field.ndim == 3:
        return field, moments, orig_shape
    if field.ndim == 4:
        jpi, jpj, nlay, jpl = orig_shape
        f3 = field.reshape((jpi, jpj, nlay * jpl))
        m3 = cast(
            SI3PratherMoments,
            tuple(m.reshape((jpi, jpj, nlay * jpl)) for m in moments),
        )
        return f3, m3, orig_shape
    raise ValueError(f"Unsupported SI3 Prather field rank {field.ndim}: {orig_shape}")


def _si3_unpack_tracer_axis(
    field_3d: jnp.ndarray,
    moments_3d: SI3PratherMoments,
    orig_shape: tuple[int, ...],
) -> tuple[jnp.ndarray, SI3PratherMoments]:
    """Restore `(jpi, jpj, N)` back to `orig_shape`."""
    if len(orig_shape) == 2:
        f_out = field_3d[..., 0]
        m_out = cast(SI3PratherMoments, tuple(m[..., 0] for m in moments_3d))
        return f_out, m_out
    if len(orig_shape) == 3:
        return field_3d, moments_3d
    f_out = field_3d.reshape(orig_shape)
    m_out = cast(SI3PratherMoments, tuple(m.reshape(orig_shape) for m in moments_3d))
    return f_out, m_out


def si3_adv_x(
    ihls: int,
    pdt: float | jnp.ndarray,
    put: jnp.ndarray,
    pcrh: float,
    psm: jnp.ndarray,
    ps0: jnp.ndarray,
    moments: SI3PratherMoments,
    *,
    e1e2t: jnp.ndarray,
    tmask: jnp.ndarray,
    nn_hls: int,
    _plant_omit_donor_readjust: bool = False,
    _plant_symmetric_neg_zfx: bool = False,
    _plant_corrupt_receiver_flux: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, SI3PratherMoments]:
    """Execute NEMO SI3 `adv_x` (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icedyn_adv_pra.f90:513-733`).

    Thin wrapper around the generalized `_si3_prather_x_substep` kernel with
    `strict_loop_domains=True` (`DO_2D( ji0, ji0, jj0, jj0 )` for Loop 1,
    `ji in [ntsi-ji0, ntei+ji0-1]` for Loop 2, `DO_2D( ji0-1, ji0-1, jj0, jj0 )`
    for Loop 3).
    """
    ps0_3d, moments_3d, orig_shape = _si3_pack_tracer_axis(ps0, moments)
    content, moments_3d, area = _si3_prather_x_substep(
        ps0_3d,
        moments_3d,
        put,
        e1e2t,
        tmask,
        pdt,
        initial_area=psm,
        first_sweep=bool(round(float(pcrh))),
        halo_width=nn_hls,
        ihls=ihls,
        pcrh=pcrh,
        strict_loop_domains=True,
        _plant_omit_donor_readjust=_plant_omit_donor_readjust,
        _plant_symmetric_neg_zfx=_plant_symmetric_neg_zfx,
        _plant_corrupt_receiver_flux=_plant_corrupt_receiver_flux,
    )
    content_out, moments_out = _si3_unpack_tracer_axis(content, moments_3d, orig_shape)
    return area, content_out, moments_out


def si3_adv_y(
    ihls: int,
    pdt: float | jnp.ndarray,
    pvt: jnp.ndarray,
    pcrh: float,
    psm: jnp.ndarray,
    ps0: jnp.ndarray,
    moments: SI3PratherMoments,
    *,
    e1e2t: jnp.ndarray,
    tmask: jnp.ndarray,
    nn_hls: int,
    _plant_omit_donor_readjust: bool = False,
    _plant_corrupt_receiver_flux: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, SI3PratherMoments]:
    """Execute NEMO SI3 `adv_y` (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icedyn_adv_pra.f90:736-957`).

    Thin wrapper around the generalized `_si3_prather_y_substep` kernel with
    `strict_loop_domains=True` (`DO_2D( ji0, ji0, jj0, jj0 )` for Loop 1,
    `jj in [ntsj-jj0, ntej+jj0-1]` for Loop 2, `DO_2D( ji0, ji0, jj0-1, jj0-1 )`
    for Loop 3).
    """
    ps0_3d, moments_3d, orig_shape = _si3_pack_tracer_axis(ps0, moments)
    content, moments_3d, area = _si3_prather_y_substep(
        ps0_3d,
        moments_3d,
        pvt,
        e1e2t,
        tmask,
        pdt,
        initial_area=psm,
        first_sweep=bool(round(float(pcrh))),
        halo_width=nn_hls,
        ihls=ihls,
        pcrh=pcrh,
        strict_loop_domains=True,
        _plant_omit_donor_readjust=_plant_omit_donor_readjust,
        _plant_corrupt_receiver_flux=_plant_corrupt_receiver_flux,
    )
    content_out, moments_out = _si3_unpack_tracer_axis(content, moments_3d, orig_shape)
    return area, content_out, moments_out


def si3_icemax2d_pra(
    ihls: int,
    pice: jnp.ndarray,
    *,
    nn_hls: int,
    mask_inactive: bool,
) -> jnp.ndarray:
    """Compute 9-point neighborhood maximum (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icedyn_adv_pra.f90:1519-1550`).

    Evaluates `zmax1` (`jj - 1`), `zmax2` (`jj`), `zmax3` (`jj + 1`) across
    `(ji - 1, ji, ji + 1)` with floor `epsi20` on `A2D(ihls)`.
    Supports `(jpi, jpj)` or trailing category/layer axes.
    """
    epsi20 = jnp.asarray(_SI3_PRA_AREA_FLOOR, dtype=pice.dtype)
    p_xm1 = jnp.roll(pice, 1, axis=0)
    p_xp1 = jnp.roll(pice, -1, axis=0)
    row_max = jnp.maximum(
        jnp.maximum(epsi20, pice),
        jnp.maximum(p_xm1, p_xp1),
    )
    zmax1 = jnp.roll(row_max, 1, axis=1)
    zmax2 = row_max
    zmax3 = jnp.roll(row_max, -1, axis=1)
    pmax = jnp.maximum(
        jnp.maximum(epsi20, zmax1),
        jnp.maximum(zmax2, zmax3),
    )
    if not mask_inactive:
        return pmax
    jpi, jpj = pice.shape[:2]
    active = _si3_active_mask_2d(jpi, jpj, nn_hls, ihls)
    for _ in range(pice.ndim - 2):
        active = active[..., None]
    return jnp.where(active, pmax, _SI3_PRA_ZERO)


def si3_icemax3d_pra(
    ihls: int,
    pice: jnp.ndarray,
    *,
    nn_hls: int,
    mask_inactive: bool,
) -> jnp.ndarray:
    """Compute 3-D 9-point neighborhood maximum (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icedyn_adv_pra.f90:1552-1588`)."""
    return si3_icemax2d_pra(ihls, pice, nn_hls=nn_hls, mask_inactive=mask_inactive)


def si3_hbig_pra(
    ihls: int,
    pdt: float | jnp.ndarray,
    phi_max: jnp.ndarray,
    phs_max: jnp.ndarray,
    phip_max: jnp.ndarray,
    psi_max: jnp.ndarray,
    pes_max: jnp.ndarray,
    pei_max: jnp.ndarray,
    pszi_max: jnp.ndarray,
    pv_i: jnp.ndarray,
    pv_s: jnp.ndarray,
    pa_i: jnp.ndarray,
    pa_ip: jnp.ndarray,
    pv_ip: jnp.ndarray,
    psv_i: jnp.ndarray,
    pe_s: jnp.ndarray,
    pe_i: jnp.ndarray,
    pszv_i: jnp.ndarray,
    wfx_res: jnp.ndarray,
    hfx_res: jnp.ndarray,
    sfx_res: jnp.ndarray,
    *,
    nn_hls: int,
    nn_icesal: int,
    ln_pnd_LEV: bool,
    ln_pnd_TOPO: bool,
    hi_max_top: float | jnp.ndarray | None,
    rhoi: float,
    rhos: float,
    apply_hi_cap: bool,
    multiply_before_divide: bool,
    extensive_area: float | jnp.ndarray | None,
    _plant_perturb_hbig_cap: bool = False,
    _return_cat_residuals: bool = False,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Execute NEMO SI3 `Hbig_pra` (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icedyn_adv_pra.f90:960-1093`).

    Supports single-category slices (`pv_i` of shape `(jpi, jpj)`, `pe_i` of shape
    `(jpi, jpj, nlay_i)`) or full multi-category arrays (`pv_i` of shape `(jpi, jpj, jpl)`).
    """
    from legoesm.ice.si3_orca2_state import fortran_sum_categories  # cycle: imports transport

    sr = nemo_source_round
    single_cat = pv_i.ndim == 2
    if single_cat:
        phi_max = phi_max[..., None]
        phs_max = phs_max[..., None]
        phip_max = phip_max[..., None]
        psi_max = psi_max[..., None]
        pes_max = pes_max[..., None]
        pei_max = pei_max[..., None]
        pszi_max = pszi_max[..., None]
        pv_i = pv_i[..., None]
        pv_s = pv_s[..., None]
        pa_i = pa_i[..., None]
        pa_ip = pa_ip[..., None]
        pv_ip = pv_ip[..., None]
        psv_i = psv_i[..., None]
        pe_s = pe_s[..., None]
        pe_i = pe_i[..., None]
        pszv_i = pszv_i[..., None]

    jpi, jpj, jpl = pv_i.shape
    nlay_i = pe_i.shape[2]
    nlay_s = pe_s.shape[2]
    dtype = pv_i.dtype
    active_2d = _si3_active_mask_2d(jpi, jpj, nn_hls, ihls)
    interior_2d = _si3_active_mask_2d(jpi, jpj, nn_hls, 0)
    z1_dt = _SI3_PRA_ONE / jnp.asarray(pdt, dtype=dtype)
    conc_thresh = (
        _SI3_PRA_HBIG_PLANT_CONCENTRATION_THRESHOLD
        if _plant_perturb_hbig_cap
        else _SI3_PRA_HBIG_CONCENTRATION_THRESHOLD
    )
    if apply_hi_cap == (hi_max_top is None):
        raise ValueError("si3_hbig_pra needs hi_max_top exactly when apply_hi_cap is True")
    rhoi_f = jnp.asarray(rhoi, dtype=dtype)
    rhos_f = jnp.asarray(rhos, dtype=dtype)
    epsi20 = jnp.asarray(_SI3_PRA_AREA_FLOOR, dtype=dtype)
    use_ext = extensive_area is not None
    ext_area_f = jnp.asarray(extensive_area if use_ext else _SI3_PRA_ONE, dtype=dtype)
    if use_ext and ext_area_f.ndim == 2:
        ext_3d = ext_area_f[:, :, None]
        ext_4d = ext_area_f[:, :, None, None]
    else:
        ext_3d = ext_area_f
        ext_4d = ext_area_f

    def _to_int3(arr: jnp.ndarray) -> jnp.ndarray:
        return arr / ext_3d if use_ext else arr

    def _to_ext3(arr: jnp.ndarray) -> jnp.ndarray:
        return arr * ext_3d if use_ext else arr

    def _to_int4(arr: jnp.ndarray) -> jnp.ndarray:
        return arr / ext_4d if use_ext else arr

    def _to_ext4(arr: jnp.ndarray) -> jnp.ndarray:
        return arr * ext_4d if use_ext else arr

    active_3d = active_2d[:, :, None]

    v_i_cat = _to_int3(pv_i)
    v_s_cat = _to_int3(pv_s)
    a_i_cat = _to_int3(pa_i)
    a_ip_cat = _to_int3(pa_ip)
    v_ip_cat = _to_int3(pv_ip)

    has_ice = active_3d & (v_i_cat > _SI3_PRA_ZERO) & (a_i_cat > _SI3_PRA_ZERO)

    # -- check h_ip (`icedyn_adv_pra.f90:1004-1009`) --
    pnd_cond = has_ice & (
        bool(ln_pnd_LEV) | (bool(ln_pnd_TOPO) & (v_ip_cat > _SI3_PRA_ZERO))
    )
    denom_ap = jnp.maximum(epsi20, a_ip_cat)
    zhip = v_ip_cat / denom_ap
    cond_hip = pnd_cond & (zhip > phip_max) & (a_ip_cat < conc_thresh)
    phip_safe = jnp.where(cond_hip, phip_max, _SI3_PRA_ONE)
    corr_aip = jnp.where(cond_hip, v_ip_cat / phip_safe, _SI3_PRA_ZERO)
    pa_ip = jnp.where(cond_hip, _to_ext3(corr_aip), pa_ip)

    # -- check h_i (`icedyn_adv_pra.f90:1013-1016`) --
    if apply_hi_cap:
        a_i_safe = jnp.where(has_ice, a_i_cat, _SI3_PRA_ONE)
        zhi = jnp.where(has_ice, v_i_cat / a_i_safe, _SI3_PRA_ZERO)
        cond_hi = has_ice & (zhi > phi_max) & (a_i_cat < conc_thresh)
        phi_cap = jnp.minimum(phi_max, jnp.asarray(hi_max_top, dtype=dtype))
        phi_cap_safe = jnp.where(cond_hi, phi_cap, _SI3_PRA_ONE)
        corr_ai = jnp.where(cond_hi, v_i_cat / phi_cap_safe, _SI3_PRA_ZERO)
        pa_i = jnp.where(cond_hi, _to_ext3(corr_ai), pa_i)
    a_i_cat = _to_int3(pa_i)

    # -- check h_s (`icedyn_adv_pra.f90:1020-1029`) --
    has_a_i = active_3d & (a_i_cat > _SI3_PRA_ZERO)
    a_i_safe2 = jnp.where(has_a_i, a_i_cat, _SI3_PRA_ONE)
    zhs = jnp.where(has_a_i, v_s_cat / a_i_safe2, _SI3_PRA_ZERO)
    cond_hs = (
        (has_a_i if not apply_hi_cap else has_ice)
        & (v_s_cat > _SI3_PRA_ZERO)
        & (zhs > phs_max)
        & (a_i_cat < conc_thresh)
    )
    zfra_hs = jnp.where(
        cond_hs,
        phs_max / jnp.maximum(zhs, epsi20),
        _SI3_PRA_ONE,
    )
    v_s_target = sr(a_i_cat * phs_max)
    wfx_hs = sr(sr(sr(v_s_cat - v_s_target) * rhos_f) * z1_dt)
    e_s_int = _to_int4(pe_s)
    sum_es = fortran_sum_categories(e_s_int, axis=2)
    hfx_hs = sr(sr(sum_es * sr(_SI3_PRA_ONE - zfra_hs)) * z1_dt)
    zwfx_all = jnp.where(cond_hs, wfx_hs, _SI3_PRA_ZERO)
    zhfx_all = jnp.where(cond_hs, -hfx_hs, _SI3_PRA_ZERO)
    zsfx_all = jnp.zeros((jpi, jpj, jpl), dtype=dtype)
    pv_s = jnp.where(cond_hs, _to_ext3(v_s_target), pv_s)
    v_s_cat = _to_int3(pv_s)
    pe_s = jnp.where(
        cond_hs[:, :, None, :],
        _to_ext4(e_s_int * zfra_hs[:, :, None, :]),
        pe_s,
    )

    # -- check s_i (`icedyn_adv_pra.f90:1035-1060`) --
    has_ice_post = active_3d & (v_i_cat > _SI3_PRA_ZERO) & (a_i_cat > _SI3_PRA_ZERO)
    v_i_safe = jnp.where(has_ice_post, v_i_cat, _SI3_PRA_ONE)
    if nn_icesal == 4:
        szv_int = _to_int4(pszv_i)
        zsi = jnp.where(
            has_ice_post[:, :, None, :],
            szv_int / v_i_safe[:, :, None, :],
            _SI3_PRA_ZERO,
        )
        cond_si = (
            has_ice_post[:, :, None, :]
            & (zsi > pszi_max)
            & (a_i_cat < conc_thresh)[:, :, None, :]
        )
        zsi_safe = jnp.where(cond_si, zsi, _SI3_PRA_ONE)
        zfra_si = pszi_max / zsi_safe
        sfx_inc = jnp.where(
            cond_si,
            sr(sr(sr(szv_int * sr(_SI3_PRA_ONE - zfra_si)) * rhoi_f) * z1_dt),
            _SI3_PRA_ZERO,
        )
        for jk in range(nlay_i):
            zsfx_all = zsfx_all + sfx_inc[:, :, jk, :]
        if multiply_before_divide:
            corr_szv = jnp.where(
                cond_si,
                (szv_int * pszi_max) / zsi_safe,
                _SI3_PRA_ZERO,
            )
        else:
            corr_szv = szv_int * zfra_si
        pszv_i = jnp.where(cond_si, _to_ext4(corr_szv), pszv_i)
    else:
        sv_i_cat = _to_int3(psv_i)
        zsi = jnp.where(has_ice_post, sv_i_cat / v_i_safe, _SI3_PRA_ZERO)
        cond_si = (
            has_ice_post
            & (zsi > psi_max)
            & (a_i_cat < conc_thresh)
        )
        zsi_safe = jnp.where(cond_si, zsi, _SI3_PRA_ONE)
        zfra_si = psi_max / zsi_safe
        sfx_inc = sr(sr(sr(sv_i_cat * sr(_SI3_PRA_ONE - zfra_si)) * rhoi_f) * z1_dt)
        zsfx_all = jnp.where(cond_si, zsfx_all + sfx_inc, zsfx_all)
        corr_sv = (
            jnp.where(
                cond_si,
                (sv_i_cat * psi_max) / zsi_safe,
                _SI3_PRA_ZERO,
            )
            if multiply_before_divide
            else sv_i_cat * zfra_si
        )
        psv_i = jnp.where(cond_si, _to_ext3(corr_sv), psv_i)

    # -- check e_i/v_i (`icedyn_adv_pra.f90:1062-1072`) --
    ei_int = _to_int4(pe_i)
    zei = jnp.where(
        has_ice_post[:, :, None, :],
        ei_int / v_i_safe[:, :, None, :],
        _SI3_PRA_ZERO,
    )
    cond_ei = (
        has_ice_post[:, :, None, :]
        & (zei > pei_max)
        & (a_i_cat < conc_thresh)[:, :, None, :]
    )
    zei_safe = jnp.where(cond_ei, zei, _SI3_PRA_ONE)
    zfra_ei = pei_max / zei_safe
    hfx_ei_inc = jnp.where(
        cond_ei,
        sr(sr(ei_int * sr(_SI3_PRA_ONE - zfra_ei)) * z1_dt),
        _SI3_PRA_ZERO,
    )
    for jk in range(nlay_i):
        zhfx_all = zhfx_all - hfx_ei_inc[:, :, jk, :]
    if multiply_before_divide:
        corr_ei = jnp.where(
            cond_ei,
            (ei_int * pei_max) / zei_safe,
            _SI3_PRA_ZERO,
        )
    else:
        corr_ei = ei_int * zfra_ei
    pe_i = jnp.where(cond_ei, _to_ext4(corr_ei), pe_i)

    # -- check e_s/v_s (`icedyn_adv_pra.f90:1074-1084`) --
    has_snw_post = active_3d & (v_s_cat > _SI3_PRA_ZERO) & (a_i_cat > _SI3_PRA_ZERO)
    v_s_safe = jnp.where(has_snw_post, v_s_cat, _SI3_PRA_ONE)
    es_int2 = _to_int4(pe_s)
    zes = jnp.where(
        has_snw_post[:, :, None, :],
        es_int2 / v_s_safe[:, :, None, :],
        _SI3_PRA_ZERO,
    )
    cond_es = (
        has_snw_post[:, :, None, :]
        & (zes > pes_max)
        & (a_i_cat < conc_thresh)[:, :, None, :]
    )
    zes_safe = jnp.where(cond_es, zes, _SI3_PRA_ONE)
    zfra_es = pes_max / zes_safe
    hfx_es_inc = jnp.where(
        cond_es,
        sr(sr(es_int2 * sr(_SI3_PRA_ONE - zfra_es)) * z1_dt),
        _SI3_PRA_ZERO,
    )
    for jk in range(nlay_s):
        zhfx_all = zhfx_all - hfx_es_inc[:, :, jk, :]
    if multiply_before_divide:
        corr_es = jnp.where(
            cond_es,
            (es_int2 * pes_max) / zes_safe,
            _SI3_PRA_ZERO,
        )
    else:
        corr_es = es_int2 * zfra_es
    pe_s = jnp.where(cond_es, _to_ext4(corr_es), pe_s)

    if _return_cat_residuals:
        return (
            pv_i,
            pv_s,
            pa_i,
            pa_ip,
            pv_ip,
            psv_i,
            pe_s,
            pe_i,
            pszv_i,
            zwfx_all,
            zhfx_all,
            zsfx_all,
        )

    for jl in range(jpl):
        wfx_res = jnp.where(interior_2d, wfx_res + zwfx_all[:, :, jl], wfx_res)
        hfx_res = jnp.where(interior_2d, hfx_res + zhfx_all[:, :, jl], hfx_res)
        sfx_res = jnp.where(interior_2d, sfx_res + zsfx_all[:, :, jl], sfx_res)

    if single_cat:
        return (
            pv_i[..., 0],
            pv_s[..., 0],
            pa_i[..., 0],
            pa_ip[..., 0],
            pv_ip[..., 0],
            psv_i[..., 0],
            pe_s[..., 0],
            pe_i[..., 0],
            pszv_i[..., 0],
            wfx_res,
            hfx_res,
            sfx_res,
        )
    return (
        pv_i,
        pv_s,
        pa_i,
        pa_ip,
        pv_ip,
        psv_i,
        pe_s,
        pe_i,
        pszv_i,
        wfx_res,
        hfx_res,
        sfx_res,
    )


def si3_hsnow_pra(
    ihls: int,
    pdt: float | jnp.ndarray,
    pv_i: jnp.ndarray,
    pv_s: jnp.ndarray,
    pa_i: jnp.ndarray,
    pa_ip: jnp.ndarray,
    pe_s: jnp.ndarray,
    wfx_res: jnp.ndarray,
    hfx_res: jnp.ndarray,
    *,
    nn_hls: int,
    rho0: float,
    rhoi: float,
    rhos: float,
    use_reciprocal_rhos: bool,
    extensive_area: float | jnp.ndarray | None,
    _return_cat_residuals: bool = False,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Execute NEMO SI3 `Hsnow_pra` (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icedyn_adv_pra.f90:1096-1156`)."""
    from legoesm.ice.si3_orca2_state import fortran_sum_categories  # cycle: imports transport

    sr = nemo_source_round
    single_cat = pv_i.ndim == 2
    if single_cat:
        pv_i = pv_i[..., None]
        pv_s = pv_s[..., None]
        pa_i = pa_i[..., None]
        pa_ip = pa_ip[..., None]
        pe_s = pe_s[..., None]

    jpi, jpj, jpl = pv_i.shape
    dtype = pv_i.dtype
    active_2d = _si3_active_mask_2d(jpi, jpj, nn_hls, ihls)
    interior_2d = _si3_active_mask_2d(jpi, jpj, nn_hls, 0)
    z1_dt = _SI3_PRA_ONE / jnp.asarray(pdt, dtype=dtype)
    rho0_f = jnp.asarray(rho0, dtype=dtype)
    rhoi_f = jnp.asarray(rhoi, dtype=dtype)
    rhos_f = jnp.asarray(rhos, dtype=dtype)
    r1_rhos = _SI3_PRA_ONE / rhos_f
    drho = rho0_f - rhoi_f
    epsi20 = jnp.asarray(_SI3_PRA_AREA_FLOOR, dtype=dtype)
    use_ext = extensive_area is not None
    ext_area_f = jnp.asarray(extensive_area if use_ext else _SI3_PRA_ONE, dtype=dtype)
    if use_ext and ext_area_f.ndim == 2:
        ext_3d = ext_area_f[:, :, None]
        ext_4d = ext_area_f[:, :, None, None]
    else:
        ext_3d = ext_area_f
        ext_4d = ext_area_f

    def _to_int3(arr: jnp.ndarray) -> jnp.ndarray:
        return arr / ext_3d if use_ext else arr

    def _to_ext3(arr: jnp.ndarray) -> jnp.ndarray:
        return arr * ext_3d if use_ext else arr

    def _to_int4(arr: jnp.ndarray) -> jnp.ndarray:
        return arr / ext_4d if use_ext else arr

    def _to_ext4(arr: jnp.ndarray) -> jnp.ndarray:
        return arr * ext_4d if use_ext else arr

    active_3d = active_2d[:, :, None]
    v_i_cat = _to_int3(pv_i)
    v_s_cat = _to_int3(pv_s)
    a_i_cat = _to_int3(pa_i)

    has_ice = active_3d & (v_i_cat > _SI3_PRA_ZERO)
    buoy_cap = (
        sr(sr(v_i_cat * drho) * r1_rhos)
        if use_reciprocal_rhos
        else (v_i_cat * drho) / rhos_f
    )
    zvs_excess = jnp.where(
        has_ice,
        jnp.maximum(_SI3_PRA_ZERO, v_s_cat - buoy_cap),
        _SI3_PRA_ZERO,
    )
    cond_excess = has_ice & (zvs_excess > _SI3_PRA_ZERO)
    v_s_rem = v_s_cat - zvs_excess
    if use_reciprocal_rhos:
        zfra = v_s_rem / jnp.maximum(v_s_cat, epsi20)
    else:
        v_s_pos = v_s_cat > _SI3_PRA_ZERO
        v_s_safe = jnp.where(v_s_pos, v_s_cat, _SI3_PRA_ONE)
        zfra = jnp.where(v_s_pos, v_s_rem / v_s_safe, _SI3_PRA_ONE)
    wfx_inc = sr(sr(zvs_excess * rhos_f) * z1_dt)
    e_s_int = _to_int4(pe_s)
    sum_es = fortran_sum_categories(e_s_int, axis=2)
    hfx_inc = sr(sr(sum_es * sr(_SI3_PRA_ONE - zfra)) * z1_dt)
    zwfx_all = jnp.where(cond_excess, wfx_inc, _SI3_PRA_ZERO)
    zhfx_all = jnp.where(cond_excess, -hfx_inc, _SI3_PRA_ZERO)
    pv_s = jnp.where(cond_excess, _to_ext3(v_s_rem), pv_s)
    pe_s = jnp.where(
        cond_excess[:, :, None, :],
        _to_ext4(e_s_int * zfra[:, :, None, :]),
        pe_s,
    )
    a_ip_cat = _to_int3(pa_ip)
    if use_ext:
        pa_ip = jnp.where(
            active_3d & (a_ip_cat > a_i_cat),
            pa_i,
            pa_ip,
        )
    else:
        pa_ip = jnp.where(
            active_3d,
            jnp.where(a_ip_cat < a_i_cat, a_ip_cat, a_i_cat),  # MINSD: tie keeps pa_i
            pa_ip,
        )

    if _return_cat_residuals:
        return (
            pv_i,
            pv_s,
            pa_i,
            pa_ip,
            pe_s,
            zwfx_all,
            zhfx_all,
        )

    for jl in range(jpl):
        wfx_res = jnp.where(interior_2d, wfx_res + zwfx_all[:, :, jl], wfx_res)
        hfx_res = jnp.where(interior_2d, hfx_res + zhfx_all[:, :, jl], hfx_res)

    if single_cat:
        return (
            pv_i[..., 0],
            pv_s[..., 0],
            pa_i[..., 0],
            pa_ip[..., 0],
            pe_s[..., 0],
            wfx_res,
            hfx_res,
        )
    return (
        pv_i,
        pv_s,
        pa_i,
        pa_ip,
        pe_s,
        wfx_res,
        hfx_res,
    )


def si3_var_zapneg(
    ihls: int,
    pdt: float | jnp.ndarray,
    pv_i: jnp.ndarray,
    pv_s: jnp.ndarray,
    psv_i: jnp.ndarray,
    poa_i: jnp.ndarray,
    pa_i: jnp.ndarray,
    pa_ip: jnp.ndarray,
    pv_ip: jnp.ndarray,
    pv_il: jnp.ndarray,
    pe_s: jnp.ndarray,
    pe_i: jnp.ndarray,
    pszv_i: jnp.ndarray,
    wfx_res: jnp.ndarray,
    hfx_res: jnp.ndarray,
    sfx_res: jnp.ndarray,
    *,
    nn_hls: int,
    nn_icesal: int,
    rhoi: float,
    rhos: float,
    rhow: float,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Execute NEMO SI3 `ice_var_zapneg` (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icevar.f90:740-853`)."""
    sr = nemo_source_round
    single_cat = pv_i.ndim == 2
    if single_cat:
        pv_i = pv_i[..., None]
        pv_s = pv_s[..., None]
        psv_i = psv_i[..., None]
        poa_i = poa_i[..., None]
        pa_i = pa_i[..., None]
        pa_ip = pa_ip[..., None]
        pv_ip = pv_ip[..., None]
        pv_il = pv_il[..., None]
        pe_s = pe_s[..., None]
        pe_i = pe_i[..., None]
        pszv_i = pszv_i[..., None]

    jpi, jpj, jpl = pv_i.shape
    nlay_i = pe_i.shape[2]
    nlay_s = pe_s.shape[2]
    dtype = pv_i.dtype
    active_2d = _si3_active_mask_2d(jpi, jpj, nn_hls, ihls)
    interior_2d = _si3_active_mask_2d(jpi, jpj, nn_hls, 0)
    z1_dt = _SI3_PRA_ONE / jnp.asarray(pdt, dtype=dtype)
    rhoi_f = jnp.asarray(rhoi, dtype=dtype)
    rhos_f = jnp.asarray(rhos, dtype=dtype)
    rhow_f = jnp.asarray(rhow, dtype=dtype)

    zwfx_res = jnp.zeros((jpi, jpj), dtype=dtype)
    zhfx_res = jnp.zeros((jpi, jpj), dtype=dtype)
    zsfx_res = jnp.zeros((jpi, jpj), dtype=dtype)

    # `WHERE( pv_i(:,:,:) <= 0._wp ) pa_i(:,:,:) = 0._wp` (`icevar.f90:774`)
    pa_i = jnp.where(pv_i <= _SI3_PRA_ZERO, _SI3_PRA_ZERO, pa_i)

    # 1. Salt zapping (`icevar.f90:779-797`)
    if nn_icesal == 4:
        zap_salt = active_2d[:, :, None, None] & (
            (pszv_i < _SI3_PRA_ZERO)
            | (pa_i[:, :, None, :] <= _SI3_PRA_ZERO)
            | (pv_i[:, :, None, :] <= _SI3_PRA_ZERO)
        )
        sfx_inc_all = jnp.where(
            zap_salt, sr(sr(pszv_i * rhoi_f) * z1_dt), _SI3_PRA_ZERO
        )
        for jl in range(jpl):
            for jk in range(nlay_i):
                zsfx_res = zsfx_res + sfx_inc_all[:, :, jk, jl]
        pszv_i = jnp.where(zap_salt, _SI3_PRA_ZERO, pszv_i)
    else:
        zap_salt = active_2d[:, :, None] & (
            (psv_i < _SI3_PRA_ZERO)
            | (pa_i <= _SI3_PRA_ZERO)
            | (pv_i <= _SI3_PRA_ZERO)
        )
        sfx_inc_all = jnp.where(
            zap_salt, sr(sr(psv_i * rhoi_f) * z1_dt), _SI3_PRA_ZERO
        )
        for jl in range(jpl):
            zsfx_res = zsfx_res + sfx_inc_all[:, :, jl]
        psv_i = jnp.where(zap_salt, _SI3_PRA_ZERO, psv_i)

    # 2. Energy zapping (`icevar.f90:802-816`: per category `jl`, `pe_i` then `pe_s`)
    zap_ei = active_2d[:, :, None, None] & (
        (pe_i < _SI3_PRA_ZERO)
        | (pa_i[:, :, None, :] <= _SI3_PRA_ZERO)
        | (pv_i[:, :, None, :] <= _SI3_PRA_ZERO)
    )
    hfx_ei_all = jnp.where(zap_ei, sr(pe_i * z1_dt), _SI3_PRA_ZERO)
    zap_es = active_2d[:, :, None, None] & (
        (pe_s < _SI3_PRA_ZERO)
        | (pa_i[:, :, None, :] <= _SI3_PRA_ZERO)
        | (pv_s[:, :, None, :] <= _SI3_PRA_ZERO)
    )
    hfx_es_all = jnp.where(zap_es, sr(pe_s * z1_dt), _SI3_PRA_ZERO)
    for jl in range(jpl):
        for jk in range(nlay_i):
            zhfx_res = zhfx_res - hfx_ei_all[:, :, jk, jl]
        for jk in range(nlay_s):
            zhfx_res = zhfx_res - hfx_es_all[:, :, jk, jl]
    pe_i = jnp.where(zap_ei, _SI3_PRA_ZERO, pe_i)
    pe_s = jnp.where(zap_es, _SI3_PRA_ZERO, pe_s)

    # 3. Volume zapping (`icevar.f90:821-840`: `pv_il` tested before `pv_ip` is zeroed)
    zap_vi = active_2d[:, :, None] & (
        (pv_i < _SI3_PRA_ZERO) | (pa_i <= _SI3_PRA_ZERO)
    )
    zap_vs = active_2d[:, :, None] & (
        (pv_s < _SI3_PRA_ZERO) | (pa_i <= _SI3_PRA_ZERO)
    )
    zap_vil = active_2d[:, :, None] & (
        (pv_ip < _SI3_PRA_ZERO)
        | (pv_il < _SI3_PRA_ZERO)
        | (pa_ip <= _SI3_PRA_ZERO)
    )
    zap_vip = active_2d[:, :, None] & (
        (pv_ip < _SI3_PRA_ZERO) | (pa_ip <= _SI3_PRA_ZERO)
    )
    wfx_vi_all = jnp.where(zap_vi, sr(sr(pv_i * rhoi_f) * z1_dt), _SI3_PRA_ZERO)
    wfx_vs_all = jnp.where(zap_vs, sr(sr(pv_s * rhos_f) * z1_dt), _SI3_PRA_ZERO)
    wfx_vil_all = jnp.where(zap_vil, sr(sr(pv_il * rhow_f) * z1_dt), _SI3_PRA_ZERO)
    wfx_vip_all = jnp.where(zap_vip, sr(sr(pv_ip * rhow_f) * z1_dt), _SI3_PRA_ZERO)
    for jl in range(jpl):
        zwfx_res = zwfx_res + wfx_vi_all[:, :, jl]
        zwfx_res = zwfx_res + wfx_vs_all[:, :, jl]
        zwfx_res = zwfx_res + wfx_vil_all[:, :, jl]
        zwfx_res = zwfx_res + wfx_vip_all[:, :, jl]
    pv_i = jnp.where(zap_vi, _SI3_PRA_ZERO, pv_i)
    pv_s = jnp.where(zap_vs, _SI3_PRA_ZERO, pv_s)
    pv_il = jnp.where(zap_vil, _SI3_PRA_ZERO, pv_il)
    pv_ip = jnp.where(zap_vip, _SI3_PRA_ZERO, pv_ip)

    wfx_res = jnp.where(interior_2d, wfx_res + zwfx_res, wfx_res)
    hfx_res = jnp.where(interior_2d, hfx_res + zhfx_res, hfx_res)
    sfx_res = jnp.where(interior_2d, sfx_res + zsfx_res, sfx_res)

    poa_i = jnp.where(poa_i < _SI3_PRA_ZERO, _SI3_PRA_ZERO, poa_i)
    pa_i = jnp.where(pa_i < _SI3_PRA_ZERO, _SI3_PRA_ZERO, pa_i)
    pa_ip = jnp.where(pa_ip < _SI3_PRA_ZERO, _SI3_PRA_ZERO, pa_ip)

    if single_cat:
        return (
            pv_i[..., 0],
            pv_s[..., 0],
            psv_i[..., 0],
            poa_i[..., 0],
            pa_i[..., 0],
            pa_ip[..., 0],
            pv_ip[..., 0],
            pv_il[..., 0],
            pe_s[..., 0],
            pe_i[..., 0],
            pszv_i[..., 0],
            wfx_res,
            hfx_res,
            sfx_res,
        )
    return (
        pv_i,
        pv_s,
        psv_i,
        poa_i,
        pa_i,
        pa_ip,
        pv_ip,
        pv_il,
        pe_s,
        pe_i,
        pszv_i,
        wfx_res,
        hfx_res,
        sfx_res,
    )


def si3_zapsmall_mask(
    v_i: jnp.ndarray,
    a_i: jnp.ndarray,
    *,
    nn_hls: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute SI3's `zsmall < epsi10` mask and recovered `h_i` (`icevar.f90:625-631`)."""
    sr = nemo_source_round
    epsi10 = jnp.asarray(_SI3_PRA_ICE_PRESENCE, dtype=v_i.dtype)
    a_gt_eps = a_i > epsi10
    a_safe = jnp.where(a_gt_eps, a_i, _SI3_PRA_ONE)
    h_i_int = jnp.where(a_gt_eps, sr(v_i / a_safe), _SI3_PRA_ZERO)
    zsmall = jnp.minimum(jnp.minimum(a_i, v_i), h_i_int)
    zap_mask = zsmall < epsi10
    if nn_hls > 0:
        jpi, jpj = v_i.shape[:2]
        interior = _si3_active_mask_2d(jpi, jpj, nn_hls, 0)
        for _ in range(v_i.ndim - 2):
            interior = interior[..., None]
        zap_mask = interior & zap_mask
    return zap_mask, h_i_int


def si3_var_zapsmall(
    v_i: jnp.ndarray,
    v_s: jnp.ndarray,
    sv_i: jnp.ndarray,
    oa_i: jnp.ndarray,
    a_i: jnp.ndarray,
    a_ip: jnp.ndarray,
    v_ip: jnp.ndarray,
    v_il: jnp.ndarray,
    t_su: jnp.ndarray,
    h_i: jnp.ndarray,
    h_s: jnp.ndarray,
    h_ip: jnp.ndarray,
    h_il: jnp.ndarray,
    e_s: jnp.ndarray,
    e_i: jnp.ndarray,
    szv_i: jnp.ndarray,
    sz_i: jnp.ndarray,
    t_i: jnp.ndarray,
    t_s: jnp.ndarray,
    at_i: jnp.ndarray,
    vt_i: jnp.ndarray,
    ato_i: jnp.ndarray,
    wfx_res: jnp.ndarray,
    hfx_res: jnp.ndarray,
    sfx_res: jnp.ndarray,
    *,
    rDt_ice: float | jnp.ndarray,
    sss_m: jnp.ndarray | float,
    sst_m: jnp.ndarray | float,
    nn_hls: int,
    nn_icesal: int,
    rn_simin: float,
    rn_sinew: float,
    rt0: float,
    rhoi: float,
    rhos: float,
    rhow: float,
) -> tuple[
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
    jnp.ndarray,
]:
    """Execute NEMO SI3 `ice_var_zapsmall` (`ORCA2_SAS_ICE_O1_REF/BLD/ppsrc/nemo/icevar.f90:615-737`)."""
    from legoesm.ice.si3_orca2_state import fortran_sum_categories  # cycle: imports transport

    if sss_m is None:
        raise ValueError("si3_var_zapsmall requires explicit sss_m (None is not permitted)")
    if sst_m is None:
        raise ValueError("si3_var_zapsmall requires explicit sst_m (None is not permitted)")
    sr = nemo_source_round
    jpi, jpj, jpl = v_i.shape
    nlay_i = e_i.shape[2]
    nlay_s = e_s.shape[2]
    dtype = v_i.dtype
    interior_2d = _si3_active_mask_2d(jpi, jpj, nn_hls, 0)
    interior_3d = interior_2d[..., None]
    r1_Dt_ice = sr(_SI3_PRA_ONE / jnp.asarray(rDt_ice, dtype=dtype))
    rhoi_f = jnp.asarray(rhoi, dtype=dtype)
    rhos_f = jnp.asarray(rhos, dtype=dtype)
    rhow_f = jnp.asarray(rhow, dtype=dtype)
    rt0_f = jnp.asarray(rt0, dtype=dtype)
    sss_2d = jnp.broadcast_to(jnp.asarray(sss_m, dtype=dtype), (jpi, jpj))
    sst_2d = jnp.broadcast_to(jnp.asarray(sst_m, dtype=dtype), (jpi, jpj))
    s_new_ice = jnp.minimum(
        jnp.asarray(rn_simin, dtype=dtype),
        sr(jnp.asarray(rn_sinew, dtype=dtype) * sss_2d),
    )

    # `WHERE( a_i(A2D(0),:) > epsi10 ) h_i = v_i / a_i ELSEWHERE h_i = 0._wp` (`icevar.f90:625-627`)
    zap_mask, h_i_int = si3_zapsmall_mask(v_i, a_i, nn_hls=nn_hls)
    h_i = jnp.where(interior_3d, h_i_int, h_i)

    zap_mask_4d = zap_mask[:, :, None, :]

    # 1. Zap salt (`icevar.f90:632-659`)
    if nn_icesal == 4:
        sfx_inc_all = jnp.where(
            zap_mask_4d, sr(sr(szv_i * rhoi_f) * r1_Dt_ice), _SI3_PRA_ZERO
        )
        for jl in range(jpl):
            for jk in range(nlay_i):
                sfx_res = sfx_res + sfx_inc_all[:, :, jk, jl]
        szv_i = jnp.where(zap_mask_4d, _SI3_PRA_ZERO, szv_i)
        sz_i = jnp.where(zap_mask_4d, s_new_ice[:, :, None, None], sz_i)
    else:
        sfx_inc_all = jnp.where(
            zap_mask, sr(sr(sv_i * rhoi_f) * r1_Dt_ice), _SI3_PRA_ZERO
        )
        for jl in range(jpl):
            sfx_res = sfx_res + sfx_inc_all[:, :, jl]
        sv_i = jnp.where(zap_mask, _SI3_PRA_ZERO, sv_i)

    # 2. Zap ice energy (`icevar.f90:664-676`)
    hfx_ei_all = jnp.where(zap_mask_4d, sr(e_i * r1_Dt_ice), _SI3_PRA_ZERO)
    for jl in range(jpl):
        for jk in range(nlay_i):
            hfx_res = hfx_res - hfx_ei_all[:, :, jk, jl]
    e_i = jnp.where(zap_mask_4d, _SI3_PRA_ZERO, e_i)
    t_i = jnp.where(zap_mask_4d, rt0_f, t_i)

    # 3. Zap snow energy (`icevar.f90:678-690`)
    hfx_es_all = jnp.where(zap_mask_4d, sr(e_s * r1_Dt_ice), _SI3_PRA_ZERO)
    for jl in range(jpl):
        for jk in range(nlay_s):
            hfx_res = hfx_res - hfx_es_all[:, :, jk, jl]
    e_s = jnp.where(zap_mask_4d, _SI3_PRA_ZERO, e_s)
    t_s = jnp.where(zap_mask_4d, rt0_f, t_s)

    # 4. Zap ice/snow/pond volumes (`icevar.f90:695-722`)
    t_su_zap = sr(sst_2d + rt0_f)
    wfx_1_all = sr(sr(v_i * rhoi_f) * r1_Dt_ice)
    wfx_2_all = sr(sr(v_s * rhos_f) * r1_Dt_ice)
    wfx_3_all = sr(sr(sr(v_ip + v_il) * rhow_f) * r1_Dt_ice)
    for jl in range(jpl):
        zap_cat = zap_mask[:, :, jl]
        wfx_upd = (
            sr(sr(wfx_res + wfx_1_all[:, :, jl]) + wfx_2_all[:, :, jl])
            + wfx_3_all[:, :, jl]
        )
        wfx_res = jnp.where(zap_cat, wfx_upd, wfx_res)

    a_i = jnp.where(zap_mask, _SI3_PRA_ZERO, a_i)
    v_i = jnp.where(zap_mask, _SI3_PRA_ZERO, v_i)
    v_s = jnp.where(zap_mask, _SI3_PRA_ZERO, v_s)
    t_su = jnp.where(zap_mask, t_su_zap[:, :, None], t_su)
    oa_i = jnp.where(zap_mask, _SI3_PRA_ZERO, oa_i)
    h_i = jnp.where(zap_mask, _SI3_PRA_ZERO, h_i)
    h_s = jnp.where(zap_mask, _SI3_PRA_ZERO, h_s)
    a_ip = jnp.where(zap_mask, _SI3_PRA_ZERO, a_ip)
    v_ip = jnp.where(zap_mask, _SI3_PRA_ZERO, v_ip)
    v_il = jnp.where(zap_mask, _SI3_PRA_ZERO, v_il)
    h_ip = jnp.where(zap_mask, _SI3_PRA_ZERO, h_ip)
    h_il = jnp.where(zap_mask, _SI3_PRA_ZERO, h_il)

    # `at_i(A2D(0)) = SUM(a_i, dim=3)` ; `vt_i(A2D(0)) = SUM(v_i, dim=3)` (`icevar.f90:725-726`)
    at_i_int = fortran_sum_categories(a_i, axis=2)
    vt_i_int = fortran_sum_categories(v_i, axis=2)
    at_i = jnp.where(interior_2d, at_i_int, at_i)
    vt_i = jnp.where(interior_2d, vt_i_int, vt_i)
    ato_i = jnp.where(interior_2d & (at_i == _SI3_PRA_ZERO), _SI3_PRA_ONE, ato_i)

    return (
        v_i,
        v_s,
        sv_i,
        oa_i,
        a_i,
        a_ip,
        v_ip,
        v_il,
        t_su,
        h_i,
        h_s,
        h_ip,
        h_il,
        e_s,
        e_i,
        szv_i,
        sz_i,
        t_i,
        t_s,
        at_i,
        vt_i,
        ato_i,
        wfx_res,
        hfx_res,
        sfx_res,
    )

def si3_prather_open_water(
    open_water: jnp.ndarray,
    concentration_before: jnp.ndarray,
    concentration_after: jnp.ndarray,
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    *,
    dy_u: jnp.ndarray | float,
    dx_v: jnp.ndarray | float,
    cell_area: jnp.ndarray,
    dt: float,
    floor_sharpness: float = SI3_PRA_OPEN_WATER_FLOOR_SHARPNESS,
) -> jnp.ndarray:
    """SI3 Prather open-water update, ``icedyn_adv_pra.F90:423-428`` (5.0.1).

    ``ato_i <- MAX(0, ato_i - (A_after - A_before)
    - ((u e2u - (u e2u)_{i-1}) + (v e1v - (v e1v)_{j-1})) / e1e2t * dt)``:
    the total (ice + open water) fraction is advected as a unit field, so the
    open water absorbs the transport divergence minus the ice-area change.
    ``concentration_before`` is the category-summed area at the start of the
    advection cycle, ``concentration_after`` after Hbig/Hsnow/zapneg; ``dt`` is
    the cycle step ``rDt_ice / icycle``.  Same-index NEMO layout: u at the
    east face (i, i-1 = roll +1 on axis 0), v at the north face (axis 1).

    The ``MAX(0, .)`` is the C1 positive part (exactly 0 for a non-positive
    argument, exact above ``1/floor_sharpness``); ``floor_sharpness=inf`` is
    NEMO's hard MAX.  Halo cells are computed by the same periodic rolls and
    are not meaningful (NEMO never reads open water in the halo, :429).
    """

    sr = nemo_source_round
    u_transport = sr(u_ice * dy_u)
    v_transport = sr(v_ice * dx_v)
    divergence = sr(
        sr(u_transport - jnp.roll(u_transport, 1, axis=0))
        + sr(v_transport - jnp.roll(v_transport, 1, axis=1))
    )
    area_change = sr(concentration_after - concentration_before)
    transport = sr(sr(divergence * sr(_SI3_PRA_ONE / cell_area)) * dt)
    unclamped = sr(sr(open_water - area_change) - transport)
    return sr(positive_part_c1(unclamped, floor_sharpness))
