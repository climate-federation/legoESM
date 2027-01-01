"""Boussinesq Hydrostatic Primitive Equations on the lat-lon C-grid (FV).

C-grid staggering:
  u at lon interfaces  (n_lat, n_lon+1, nlev)
  v at lat interfaces  (n_lat+1, n_lon, nlev)
  eta, T, S at cell centers (n_lat, n_lon [, nlev])

Key advantages over the A-grid formulation (ocean_pe_latlon.py):
- Pressure gradient uses compact 1-cell stencil -> no 2*dx null space
- Divergence sums actual face fluxes -> no checkerboard mode
- Coriolis coupling is on face-averaged velocities (forward-backward
  Matsuno step in the step function, not in this tendency)

Boundary conditions:
- Longitude: periodic (u wraps at j=0 and j=n_lon)
- Latitude: solid wall at poles (v=0 at i=0 and i=n_lat)

Vector-invariant momentum advection (issue #160, fixed)
-------------------------------------------------------
The nonlinear momentum advection uses TOTAL velocity throughout:
  KE = 0.5*(u² + v²)   (total velocity, section 6)
  q  = ζ(u_total) / h  (potential vorticity at vertices, section 7b)
  PV flux = q̄ · F      (Sadourny EC: PV times mass flux)
Planetary Coriolis (f × u) is handled separately in the step function
via forward-backward (Matsuno) stepping. The depth-mean of the full
nonlinear tendency enters the barotropic solver as F_slow; the
perturbation (full − depth-mean) is applied to 3D velocity. This is
the MOM6-style slow-forcing split that closes issue #160.

References
----------
- Griffies (2004): Fundamentals of Ocean Climate Models (MOM framework)
- Arakawa & Lamb (1977): Computational Design of the Basic Dynamical
  Processes of the UCLA GCM
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.core.field import Field
from legoesm.core.param_overrides import is_active
from legoesm.core.source_rounding import nemo_source_round, nemo_source_store
from legoesm.core.weno import (
    point_to_cellavg_bounded,
    point_to_cellavg_periodic,
    weno_reconstruct_split,
    weno_reconstruct_split2,
    weno_upwind,
)
from legoesm.grids.halo_latlon import (
    refuse_split_latitude,
    get_meridionally_flat,
    pad_with_pole_bc_lat,
    pad_with_pole_bc_lat_multi,
    zero_polar_lat_ends,
)
from legoesm.grids.latlon import LatLonGrid, ensure_geometry
from legoesm.grids.operator_adapters import latlon_sw_grid_operators
from legoesm.grids.operators_latlon_cgrid import (
    fold_ghost_source_T,
    fold_perm_f,
    fold_perm_u,
    fold_row,
    kinetic_energy_cgrid,
    lat_ends_are_poles,
    pad_lon_cgrid,
)
from legoesm.grids.operators_latlon_cgrid import fold_ghost_source_T as _fgsT
from legoesm.grids.operators_latlon_cgrid import fold_perm_u as _fpu

# Donor-cell upwind face reconstructions: PROMOTED to the core substrate so
# the sea-ice C-grid transport can share them without an ice->ocean layering
# break (components-independence contract).  Re-imported under the historical
# ocean names so every existing consumer import path keeps working.
from legoesm.grids.operators_latlon_cgrid import upwind_cell_to_uface as upwind_to_u_points  # noqa: F401
from legoesm.grids.operators_latlon_cgrid import upwind_cell_to_vface as upwind_to_v_points
from legoesm.ocean.advection import (
    flux_form_vertical_tracer_advection_weno5,
    flux_form_vertical_tracer_advection_weno7,
)
from legoesm.ocean.dynamics.latlon_cgrid_operators import (
    apply_north_fold,
    biharmonic_scaling_factor,
    compute_face_masks_3d,
    compute_vertex_mask,
    coriolis_cgrid,
    curl_vertex_cgrid,
    density_jacobian_pgf_smc03_x,
    density_jacobian_pgf_smc03_y,
    divergence_cgrid,
    equatorial_boost_factor,
    flux_divergence_bilaplacian_cgrid,
    flux_divergence_viscosity_cgrid,
    fold_is_local,
    gradient_x_cgrid,
    gradient_y_cgrid,
    interp_cell_to_uface,
    interp_cell_to_vface,
    is_tripolar,
    laplacian_scaling_factor,
    leith_biharmonic_tendency_cgrid,
    min_cell_to_uface,
    min_cell_to_vertex,
    min_cell_to_vface,
    nemo_een_ene_vertex_coriolis,
    nemo_hpg_sco_literal_cgrid,
    nemo_lateral_viscosity_coefficients,
    nemo_ldf_lap_viscosity_cgrid,
    nemo_ldf_lap_viscosity_e3_cgrid,
    nemo_shlat_vertex_mask,
    nemo_smagorinsky_bilaplacian_coefficients_cgrid,
    nemo_smagorinsky_bilaplacian_tendency_e3_cgrid,
    nemo_vor_ene_vorticity_cgrid,
    no_slip_sidedrag_cgrid,
    north_fold_mask,
    om4_resolution_function,
    om4p25_lateral_friction_tendency_cgrid,
    pad_ns_zero,
    partial_cell_pgf_correction_x,
    partial_cell_pgf_correction_y,
    per_level_viscosity_masks,
    polar_cap_boost_factor,
    pv_flux_al81_partial_cell,
    pv_flux_ene,
    pv_flux_ens,
    qg_leith_viscosity_tendency_cgrid,
    slope_foot_enhancement_3d,
    smagorinsky_biharmonic_tendency_cgrid,
    smagorinsky_viscosity_cgrid,
    smagorinsky_viscosity_q_cgrid,
    strain_rate_cgrid,
    vector_bilaplacian_cgrid,
    vector_laplacian_cgrid,
    vector_laplacian_dissipation_cgrid,
    vertex_coriolis,
    vface_zonal_cos_lat,
    viscous_tendency_cgrid,
    wkb_first_baroclinic_wave_speed,
)
from legoesm.ocean.dynamics.narrow_row_mixing import explicit_row_weight
from legoesm.ocean.dynamics.ocean_pe_generic import (
    OceanPECoeffs,
    OceanPEOperators,
    ocean_baroclinic_tendencies,
    thickness_weighted_laplacian,
)
from legoesm.ocean.dynamics.ocean_tendency_common import (
    apply_sponge_tracer_relaxation,
    bbl_distributed_drag_face_column,
    depth_mean,
    iterate_eos_and_pressure_anomaly,
    nemo_effective_bottom_drag_r,
    validate_bottom_drag_scheme,
)
from legoesm.ocean.eos import c_sw as _c_sw
from legoesm.ocean.eos import (
    make_eos_fn,
    nemo_bn2_depth_ladders,
    nemo_bn2_live_ladders,
    nemo_r3t_stretch,
    nemo_roquet_density_anomaly_ratio,
    nemo_teos10_density_anomaly_ratio,
)
from legoesm.ocean.freshwater import salt_flux_salinity_tendency
from legoesm.ocean.frictional_heat import add_shares, resolve_frictional_heating
from legoesm.ocean.physics.combined import make_ocean_physics
from legoesm.ocean.physics.vertical_mixing.implicit_solver import (
    nemo_e3w0_reference,
)
from legoesm.ocean.state import (
    LatLonCGridOceanConfig,
    LatLonCGridOceanState,
    LatLonCGridOceanTendencies,
    MomentumTendencyDiagnostics,
    OMp25Config,
    SurfaceTracerForcing,
)
from legoesm.ocean.vertical import (
    OceanPartialCellCoordinate,
    OceanZStarCoordinate,
    compute_centroid_depth,
    compute_layer_thickness,
    compute_ocean_jacobian,
    rest_depth_anomaly,
    nemo_qco_live_face_geometry_from_operands,
    nemo_qco_r1_area_f,
    nemo_qco_resolved_mesh_operands,
    nemo_t_fold_f_owned,
    step_sea_level,
)
from legoesm.ocean.vertical import diagnose_w_from_flux_div as _diagnose_w_from_flux_div
from legoesm.ocean.vertical import (
    flux_form_vertical_momentum_advection as _flux_form_vertical_momentum_advection,
)
from legoesm.ocean.vertical import (
    flux_form_vertical_momentum_advection_centered as _flux_form_vertical_momentum_advection_centered,
)
from legoesm.ocean.vertical import (
    nemo_advective_vertical_momentum_advection as _nemo_advective_vertical_momentum_advection,
)
from legoesm.ocean.vertical import (
    nemo_up3_vertical_momentum_advection as _nemo_up3_vertical_momentum_advection,
)
from legoesm.ocean.vertical import (
    upwind_advective_vertical_momentum_advection as _upwind_advective_vertical_momentum_advection,
    upwind_vertical_momentum_friction,
)
from legoesm.parallel.latlon_spmd import spmd_pole_end_masks

from legoesm import constants

# interp_cell_to_uface is imported from latlon_cgrid_operators (shared).

# Single source of truth for the lat-lon C-grid horizontal momentum-advection
# dispatch literals (dispatch discipline: validated at config construction;
# unknown -> ValueError, never a silent fallthrough to vector-invariant).
VALID_MOMENTUM_ADVECTION = frozenset(
    {"vector_invariant", "weno5", "weno7", "weno9", "flux_form"}
)
# Tracer-advection literals (config.tracer_advection).  Single source for the
# fail-fast membership check in LatLonCGridOceanModel._validate_config; mirrors
# the flux-form tendency dispatch (its else-raise) plus the SOM special case
# handled in step().  Keep in sync if a tracer scheme is added.
VALID_TRACER_ADVECTION = frozenset(
    {"upwind", "centered", "tvd", "superbee", "ppm", "ppm_fct", "fct2",
     "dst3", "dst3_multidim", "weno5", "weno7", "som", "none"}
)
# WENO vector-invariant momentum-advection literals (Silvestri et al. 2024).
# vorticity-flux Z and divergence-flux D use this order; vertical C is capped
# at WENO5 for order 9 (paper Table 2: C is WENO5 in W9V, "minimal impact").
VALID_WENO_MOMENTUM = frozenset({"weno5", "weno7", "weno9"})
# WENO smoothness-measure family (Silvestri et al. 2024): "split" = W*V
# (velocity / full-divergence smoothness, Eqs 43+45), "standard" = W*D
# (self-smoothness, Eqs 37+44). See config.weno_smoothness.
VALID_WENO_SMOOTHNESS = frozenset({"split", "standard"})
# Reconstruction schemes for the advected velocity in the flux-form path
# (config.momentum_flux_scheme; only used when momentum_advection="flux_form").
#
# The two 3rd-order upwind-biased ("UP3") arms are the SAME kappa=1/3
# reconstruction with DIFFERENT upwind selectors for the T-point (same-
# direction) fluxes, because their reference models differ there.  They are
# separate scheme names so a card NAMES the reference it claims instead of
# inheriting one from its time integrator:
#
#   "nemo_up3"          NEMO 5.0.2 dynadv_up3.F90.  The T-point along-flow
#                       fluxes select the upwind curvature by the sign of the
#                       ADVECTED-VELOCITY pair -- ``zui = puu(ji,jj,jk,Kmm) +
#                       puu(ji+1,jj,jk,Kmm)`` (:166), used at :169-170 (and
#                       ``zvj`` at :172) -- while the flux MAGNITUDE is the
#                       transport pair (:176).  The F-point cross fluxes
#                       (:179-187, zFuj/zFvi) and the vertical flux (:294-295,
#                       zFwi) select by the TRANSPORT pair.  Same routine, and
#                       so the same name, as the vertical arm
#                       ``vertical_momentum_scheme="nemo_up3"``: one
#                       dynadv_up3 program.
#   "oceananigans_up3"  Oceananigans ``UpwindBiased(order=3)``, the "UP3" of
#                       Silvestri et al. (2024).
#                       ``upwind_biased_advective_fluxes.jl:18-24`` forms
#                       ``u~ = symmetric_interpolate(Ax_q, U)`` -- the
#                       TRANSPORT -- and upwind-biases the product by its
#                       sign, so EVERY flux family (T-point included) selects
#                       by the transport pair.
#
# There is deliberately no bare "upwind3": with ``Q = h u L`` the transport
# pair and the velocity pair disagree wherever a thickness, a face length or
# a mask flips a near-zero pair sum, so an unqualified name would be a hidden
# choice of reference.  A caller that passes one fails validation.
#   "none"              NEMO ln_dynadv_OFF (n_dynadv = np_LIN_dyn,
#                       dynadv.f90:185): dyn_adv's SELECT has no case for it,
#                       so no momentum advection is added.  Pairs only with
#                       ``vertical_momentum_scheme="none"``.
VALID_MOMENTUM_FLUX_SCHEME = frozenset(
    {"upwind", "centered", "nemo_up3", "oceananigans_up3", "none"})
# T-point (same-direction) UP3 upwind selector per reference arm; see above.
UP3_REFERENCE_SELECTOR = {
    "nemo_up3": "velocity",
    "oceananigans_up3": "transport",
}
# Stage-8 VERTICAL momentum-advection scheme (config.vertical_momentum_scheme),
# independent of the HORIZONTAL momentum_advection dispatch above:
#   "upwind_perturbation" (default) — 1st-order interface upwind of the
#     BAROCLINIC PERTURBATION u' = u - U_bar, in the form that belongs to the
#     horizontal terms: -w*du'/dz next to momentum_advection="vector_invariant",
#     the flux -d/dz(w*u') next to "flux_form".  Carries an implicit vertical
#     viscosity ~|w|*dz/2 that damps baroclinic shear; the flux form also omits
#     the depth-integral-zero -d/dz(w*U_bar) redistribution term.
#   "centered_full" (Veros-faithful) — 2nd-order CENTERED (energy-conserving,
#     unlimited, dispersive) flux of the FULL velocity u, including the
#     w*U_bar barotropic-redistribution part.  Stability rests on dt_mom +
#     A_v/TKE friction like Veros (no limiter, no implicit viscosity).
#   "nemo_advective" (NEMO-faithful, #1226) — transcription of dynzad.F90's
#     ADVECTIVE form w*du/dz (a centered difference of u weighted by an
#     e1e2t-area-weighted-interpolated w), NOT the flux-divergence form
#     d(w*u)/dz that "centered_full" computes.  The two differ by u*dw/dz at
#     every interior level — the #1226 stage-chain audit measured this as
#     the WHOLE dyn_zad mismatch (predicted-vs-observed residual corr
#     -0.9992, ratio 0.998).  See nemo_advective_vertical_momentum_advection.
#   "nemo_up3" — the live flux-form ln_dynadv_up3 vertical flux from
#     dynadv_up3.F90:239-365; UP3 correction on full velocity.
#   "none" — NEMO ln_dynadv_OFF (dynadv.f90:185): no vertical momentum
#     advection; pairs only with ``momentum_flux_scheme="none"``.
# The WENO momentum paths (momentum_advection in {weno5,weno7}) own their own
# vertical reconstruction and ignore this field.
VALID_VERTICAL_MOMENTUM_SCHEME = frozenset(
    {"upwind_perturbation", "centered_full", "nemo_advective", "nemo_up3",
     "none"}
)
# Lateral (harmonic) momentum-viscosity operator form (config.lateral_viscosity_operator):
# the default VECTOR Laplacian grad(div)−k×grad(curl), or Veros's component-wise
# FLUX-DIVERGENCE harmonic friction ∇·(A_h∇u). Validated at config construction;
# unknown -> ValueError (dispatch discipline).
VALID_LATERAL_VISCOSITY_OPERATOR = frozenset(
    {"vector_laplacian", "flux_divergence", "nemo_div_curl"})
# e3 (layer-thickness) weighting selector for the "nemo_div_curl" operator's
# div/curl (config.lateral_viscosity_e3_weighting; #1455). "off" (default,
# bit-identical) = the documented divergence_cgrid/curl_vertex_cgrid
# horizontal-metrics-only simplification; "nemo_e3" = NEMO's e3u/e3v/e3f
# weighting restored (nemo_ldf_lap_viscosity_e3_cgrid). Only valid when
# lateral_viscosity_operator="nemo_div_curl" (validated at construction).
VALID_LATERAL_VISCOSITY_E3_WEIGHTING = frozenset({"off", "nemo_e3"})
# WHERE the "nemo_div_curl" coefficient comes from, mirroring NEMO's
# namdyn_ldf nn_ahm_ijk_t: "nemo_ldf_c2d" (default, bit-identical) is the
# nn_ahm_ijk_t=20 metric formula; "nemo_constant" is nn_ahm_ijk_t=0 direct;
# "nemo_ahm_3d_file" is nn_ahm_ijk_t=-30, the whole 3-D field READ from
# eddy_viscosity_3D.nc and carried by the card (ldfdyn.f90:311-322,348-353).
VALID_LATERAL_VISCOSITY_COEFFICIENT_SOURCE = frozenset(
    {"nemo_ldf_c2d", "nemo_constant", "nemo_ahm_3d_file", "nemo_smag_blp"})
# Coastal closure of the "nemo_ahm_3d_file" coefficient
# (config.lateral_viscosity_file_coastal): "four_cell" (default) or
# "nemo_fmask" (ahmf carries NEMO's rn_shlat fmask; per-level face masks and
# NEMO e3f_0 at coastal F points).
VALID_LATERAL_VISCOSITY_FILE_COASTAL = frozenset({"four_cell", "nemo_fmask"})
# Lateral side BC (config.lateral_side_bc): free-slip (default; viscous flux zeroed
# at walls), MITgcm no_slip_sides (adds the -(2/Δ)·A_h·u_tangential wall
# side-drag), or NEMO's rn_shlat ("nemo_shlat": coastal vorticity points take the
# value config.lateral_shlat, dommsk.F90:209-215; 2 = no-slip).
VALID_LATERAL_SIDE_BC = frozenset({"free_slip", "no_slip", "nemo_shlat"})
# Which land masks the "vector_laplacian" viscosity/biharmonic applies at each
# level (config.lateral_viscosity_mask_levels): "surface"
# broadcasts the 2-D surface u/v/vertex masks to every level;
# "per_level" (default) builds them per level from the partial-cell is_active, as
# NEMO uses its 3-D umask/vmask/fmask in dynldf_lev (dommsk.F90:148-153).
VALID_LATERAL_VISCOSITY_MASK_LEVELS = frozenset({"surface", "per_level"})
# Lateral-friction CLOSURE selector (config.lateral_friction_scheme): "none"
# (the A_h/B_h/C_smag/C_leith knobs apply) or "om4p25" (Silvestri 2024 SM2 —
# GFDL OM4p25 Laplacian+biharmonic max(Smag,static) closure).
VALID_LATERAL_FRICTION_SCHEME = frozenset({"none", "om4p25", "qg_leith"})
# Coriolis time-stepping placement (config.coriolis_scheme):
#   "matsuno_split" (default, bit-identical) — Coriolis is a sequential
#     forward-backward (Matsuno) rotation sub-step on the FE-advanced state and
#     du_dt EXCLUDES Coriolis; the barotropic solver adds its own f×u_bt.
#   "explicit_ab2" (Veros-faithful) — the plain f×u (full velocity) is an explicit
#     tendency ENTERING du_dt/dv_dt (so the outer AB2 extrapolates it and its
#     depth-mean feeds the barotropic slow forcing); the Matsuno sub-step is
#     skipped and the barotropic solver's own Coriolis addition is gated off.
# Validated at config construction (ocean_model_latlon_cgrid.py); unknown ->
# ValueError. The "explicit_ab2" path additionally requires outer_integrator="ab2"
# and barotropic_solver="rigid_lid" (rejected otherwise).
VALID_CORIOLIS_SCHEME = frozenset({"matsuno_split", "explicit_ab2"})
# AB2 extrapolation scope (config.ab2_scope):
#   "total" (default, bit-identical) — the AB2 outer integrator extrapolates the
#     FULL explicit increment, including the dissipative tendencies.
#   "advective" (Veros-faithful) — the DISSIPATIVE momentum tendencies (lateral
#     friction + bottom drag) and tracer tendencies (lateral diffusion + GM/Redi)
#     are WITHHELD from du_dt/dv_dt/dT_dt/dS_dt (exposed on du_diss/dv_diss/
#     dT_diss/dS_diss) so the AB2 extrapolates ONLY the advective part; the model
#     step applies the dissipative part at weight 1.0 (Veros solve_stream.py /
#     thermodynamics.py). Validated at config construction
#     (ocean_model_latlon_cgrid.py); unknown -> ValueError. "advective"
#     additionally requires outer_integrator="ab2" (rejected otherwise).
VALID_AB2_SCOPE = frozenset({"total", "advective"})


def interp_to_v_points(
    f: jnp.ndarray, grid=None, *, nemo_source_sum: bool = False,
) -> jnp.ndarray:
    """Interpolate cell-center field to v-points (lat interfaces).

    Parameters
    ----------
    f : array, shape (n_lat, n_lon, ...) at cell centers.
    grid : optional LatLonGrid or LatLonCGridGeometry.
        When provided, ``pad_ns_zero`` is used (MPI-aware halo exchange
        fills neighbor rows at partition cuts), and the fold correction
        is applied on the northernmost rank via ``fold_is_local()``.

    Returns
    -------
    f_v : array, shape (n_lat+1, n_lon, ...) at v-points.
    """
    f_padded = pad_ns_zero(f)
    return _finish_interp_to_v(
        f, f_padded, grid,
        source_round=nemo_source_sum, return_sum=nemo_source_sum,
    )


def _finish_interp_to_v(
    f: jnp.ndarray, f_padded: jnp.ndarray, grid, *, source_round=False,
    return_sum=False,
) -> jnp.ndarray:
    """Midpoint + pole/fold post-processing shared by the single and
    batched ``interp_to_v_points`` variants (one numeric source)."""
    if source_round:
        neighbour_sum = nemo_source_round(f_padded[:-1] + f_padded[1:])
        f_v = (neighbour_sum if return_sum
               else nemo_source_round(0.5 * neighbour_sum))
    else:
        f_v = 0.5 * (f_padded[:-1] + f_padded[1:])
    f_v = zero_polar_lat_ends(f_v)
    fold = getattr(grid, "fold", None) if grid is not None else None
    nmask = north_fold_mask(grid)
    if fold_is_local(grid) or nmask is not None:
        n_cols = f_v.shape[1]
        n_lon = fold.perm_T.shape[0]
        if return_sum:
            last_interior_vface = nemo_source_round(f[-2:-1] + f[-1:])
        else:
            last_interior_vface = 0.5 * (f[-2:-1] + f[-1:])
        if n_cols == n_lon:
            north = last_interior_vface[:, fold.perm_T]
        else:
            core = last_interior_vface[:, :n_lon][:, fold.perm_T]
            north = jnp.concatenate([core, core[:, 0:1]], axis=1)
        f_v = apply_north_fold(f_v, north, grid, north_mask=nmask)
    return f_v


def interp_to_v_points_multi(
    fields, grid=None, *, source_round=False,
) -> tuple:
    """Batched :func:`interp_to_v_points` for independent cell fields.

    Value-identical to ``tuple(interp_to_v_points(f, grid) for f in
    fields)``; under the MPI band backend the cell pads ride ONE fused
    sendrecv pair per cut (audit lever O4) instead of one per field.
    """
    fields = tuple(fields)
    padded = pad_with_pole_bc_lat_multi(fields, halo=1)
    return tuple(
        _finish_interp_to_v(f, f_p, grid, source_round=source_round)
        for f, f_p in zip(fields, padded)
    )


# Canonical Van Leer limiter from core (redundancy audit), aliased to the local
# private name so call sites are unchanged.
from legoesm.core.flux_limiters import (
    grad_safe_ratio,
    ratio_grad_floor,
)
from legoesm.core.flux_limiters import van_leer_limiter as _van_leer_limiter


def tvd_to_u_points(
    f: jnp.ndarray,
    mass_flux_u: jnp.ndarray,
    limiter_fn=_van_leer_limiter,
) -> jnp.ndarray:
    """TVD interpolation to u-points. Second-order, monotonic (#170).

    ``limiter_fn`` selects the flux limiter family; defaults to Van Leer
    (used by ``tracer_advection="tvd"``). Pass
    :func:`legoesm.ocean.dynamics._flux_limiters.sweby_limiter` for
    Veros-compatible superbee (``tracer_advection="superbee"``).
    """
    eps = 1e-30
    t_grad = ratio_grad_floor(f.dtype)
    f_left = jnp.roll(f, 1, axis=1)
    f_right = f
    f_left2 = jnp.roll(f, 2, axis=1)
    f_right2 = jnp.roll(f, -1, axis=1)
    delta_pos = f_right - f_left
    r_pos = grad_safe_ratio(
        f_left - f_left2,
        jnp.where(jnp.abs(delta_pos) > eps, delta_pos, eps),
        jnp.abs(delta_pos) > t_grad,
    )
    delta_neg = f_left - f_right
    r_neg = grad_safe_ratio(
        f_right - f_right2,
        jnp.where(jnp.abs(delta_neg) > eps, delta_neg, eps),
        jnp.abs(delta_neg) > t_grad,
    )
    f_pos = f_left + 0.5 * limiter_fn(r_pos) * delta_pos
    f_neg = f_right + 0.5 * limiter_fn(r_neg) * delta_neg
    n_lon = f.shape[1]
    mf = mass_flux_u[:, :n_lon]
    f_tvd = jnp.where(mf > 0, f_pos, f_neg)
    if f.ndim >= 3:
        return jnp.concatenate([f_tvd, f_tvd[:, 0:1, :]], axis=1)
    return jnp.concatenate([f_tvd, f_tvd[:, 0:1]], axis=1)


def tvd_to_v_points(
    f: jnp.ndarray,
    mass_flux_v: jnp.ndarray,
    grid=None,
    limiter_fn=_van_leer_limiter,
) -> jnp.ndarray:
    """TVD interpolation to v-points. Solid wall at poles (#170).

    ``limiter_fn`` selects the flux limiter; see :func:`tvd_to_u_points`.

    Cell-pad-first (PR357 Bug-2 pattern; codex P2 review)
    -----------------------------------------------------
    The cell-centred field is padded by TWO latitude rows through the
    backend-dispatched
    :func:`legoesm.grids.halo_latlon.pad_with_pole_bc_lat` (local
    ``jnp.pad`` fallback / ``pad_with_pole_bc_lat_mpi`` sendrecv at
    interior partition cuts — the AD-safe ``_sendrecv_vjp`` path)
    BEFORE any neighbour shift is formed.  All ``n_lat+1`` local
    v-faces — including the duplicated partition-cut faces — are then
    computed from true cell data, so neighbouring ranks produce
    bit-identical TVD values at a shared cut face and the result
    matches the serial reconstruction there.

    Previously ``f_south2``/``f_north2`` (the second-neighbour limiter
    ratios) were built from rank-local rows only and the two end faces
    were filled afterwards by exchanging the neighbour's *face* rows —
    one face row off at a cut — silently corrupting partition-cut
    faces while the global flux divergence still telescoped at
    symmetric cuts (invisible to the np=2 conservation gate).

    Serial bit-identity (local backend)
    -----------------------------------
    Interior faces use exactly the previous shifts (identical floats,
    identical arithmetic order).  The two historical edge conventions
    are restored explicitly at PHYSICAL poles only:

    * first interior face: ``f_south2 := f_south`` (the old
      ``concatenate([f[:1], f[:-2]])`` clamp → ``r_pos = 0`` → first
      order at the wall);
    * last interior face: ``f_north2 := f_north`` (old
      ``concatenate([f[2:], f[-1:]])``) or the tripolar fold-partner
      row (old ``f[-1:, fold.perm_T]``);
    * pole faces: zero (old ``pad_ns_zero`` ends) with the tripolar
      north face row fold-overwritten (old ``pad_ns_scalar``).

    One halo=2 cell pad (2 sendrecvs/rank) replaces the previous
    end-of-function halo=1 face pad (also 2 sendrecvs/rank): no extra
    MPI message, and every rank calls it unconditionally (uniform
    collective schedule — no deadlock).
    """
    eps = 1e-30

    n_lat = f.shape[0]
    # (1) Pad cells by 2 rows: f_pad[k] holds global cell row j0-2+k at
    #     an interior cut; pole-touching ends get constant ghosts whose
    #     values never reach the output (every ghost-touching face is
    #     overridden by the clamp restore / pole-face BC below).
    f_pad = pad_with_pole_bc_lat(
        f, halo=2, south_value=0.0, north_value=0.0,
    )
    # (2) ALL n_lat+1 local v-faces; face i sits between cells i-1 and i.
    f_south = f_pad[1:n_lat + 2]     # f[i-1]
    f_north = f_pad[2:n_lat + 3]     # f[i]
    f_south2 = f_pad[0:n_lat + 1]    # f[i-2]
    f_north2 = f_pad[3:n_lat + 4]    # f[i+1]
    # (3) Historical second-neighbour edge clamps at PHYSICAL poles only
    #     (static at trace time; MPI cut ends keep the true neighbour
    #     rows delivered by the pad).
    # Restore the historical 2nd-neighbour edge clamp at PHYSICAL poles only.
    # Under SPMD ``lat_ends_are_poles()`` is (True, True) on every band, so the
    # static ``if`` would clamp every band's INTERIOR cut (SPMD-blind) — select
    # the clamp DATA-dependently per band via ``axis_index``.
    _spmd_pm = spmd_pole_end_masks()
    if _spmd_pm is not None:
        south_mask, north_mask = _spmd_pm
        f_south2 = jnp.where(
            south_mask, f_south2.at[1].set(f_south[1]), f_south2)
        # North 2nd-neighbour clamp: the fold PARTNER on a tripole (the SPMD
        # band preserves perm_T), the f_north edge clamp on a regular grid.
        # fold_is_local is False under SPMD, so key off north_fold_mask (tripole
        # + SPMD armed) — else this would edge-clamp the tripole fold seam.
        if fold_is_local(grid) or north_fold_mask(grid) is not None:
            # Pivot-layout meshes (eORCA025): the J+1 ghost is the row BELOW
            # the pivot permuted (J+k <- J-k); permuting the stored pivot row
            # itself reads the land mirror twins (codex fold-fix RED 5).
            _src = (f[-2] if bool(getattr(grid.fold, "pivot_row_stored",
                                          False)) else f[-1])
            _fn = f_north2.at[n_lat - 1].set(_src[grid.fold.perm_T])
        else:
            _fn = f_north2.at[n_lat - 1].set(f_north[n_lat - 1])
        f_north2 = jnp.where(north_mask, _fn, f_north2)
    else:
        south_is_pole, north_is_pole = lat_ends_are_poles()
        if south_is_pole:
            f_south2 = f_south2.at[1].set(f_south[1])
        if north_is_pole:
            if fold_is_local(grid):
                _src = (f[-2] if bool(getattr(grid.fold, "pivot_row_stored",
                                              False)) else f[-1])
                f_north2 = f_north2.at[n_lat - 1].set(_src[grid.fold.perm_T])
            else:
                f_north2 = f_north2.at[n_lat - 1].set(f_north[n_lat - 1])
    t_grad = ratio_grad_floor(f.dtype)
    delta_pos = f_north - f_south
    r_pos = grad_safe_ratio(
        f_south - f_south2,
        jnp.where(jnp.abs(delta_pos) > eps, delta_pos, eps),
        jnp.abs(delta_pos) > t_grad,
    )
    delta_neg = f_south - f_north
    r_neg = grad_safe_ratio(
        f_north - f_north2,
        jnp.where(jnp.abs(delta_neg) > eps, delta_neg, eps),
        jnp.abs(delta_neg) > t_grad,
    )
    f_pos = f_south + 0.5 * limiter_fn(r_pos) * delta_pos
    f_neg = f_north + 0.5 * limiter_fn(r_neg) * delta_neg
    f_tvd = jnp.where(mass_flux_v > 0, f_pos, f_neg)
    # (4) Wall BC at the physical pole faces only (matches the previous
    #     pad_ns_zero zero ends; backend-aware so interior cut faces
    #     keep their computed values), then the tripolar north fold row
    #     exactly as pad_ns_scalar produced it (perm_T of the last
    #     interior face row).
    f_tvd = zero_polar_lat_ends(f_tvd)
    nmask = north_fold_mask(grid)
    if fold_is_local(grid) or nmask is not None:
        north = f_tvd[-2:-1][:, grid.fold.perm_T]
        f_tvd = apply_north_fold(f_tvd, north, grid, north_mask=nmask)
    return f_tvd


# (upwind_to_u_points / upwind_to_v_points were defined here; PROMOTED to
# legoesm.grids.operators_latlon_cgrid — see the re-import in the top import
# block.  The numerics live in ONE place; every historical consumer import
# path through this module keeps working.)


def neumann_fill_cgrid(
    f: jnp.ndarray,
    mask: jnp.ndarray,
    grid=None,
) -> jnp.ndarray:
    """Fill land cells with nearest ocean-neighbor (Neumann BC).

    Same algorithm as latlon_operators.neumann_fill_latlon.

    Parameters
    ----------
    f : (n_lat, n_lon, ...) field at cell centers.
    mask : (n_lat, n_lon) ocean mask (1 = wet, 0 = land), OR a per-level
        (n_lat, n_lon, nlev) / (n_lat, n_lon, 1) mask matching the field rank
        (e.g. ``is_active`` for partial-cell topography). A lower-rank mask is
        broadcast over the level axis (the historical 2D behaviour); a
        rank-matching mask is applied per level (fills topographic-step dead
        cells, not just lateral walls).
    grid : optional LatLonGrid or LatLonCGridGeometry.
        When provided and a tripolar fold is active, the north neighbor
        of the fold row uses the fold-partner cell instead of repeating
        the last row.
    """
    fold = getattr(grid, "fold", None) if grid is not None else None
    # is_active (not fold_j>=0): the SPMD branch below selects the fold on the
    # north band via where(north_mask) and the serial/MPI branch gates it on
    # north_is_pole, so use_fold need only mark "this is a tripole" — keying on
    # fold_j>=0 (fold-local) would skip the fold on every SPMD band (fold_j=-1).
    use_fold = fold is not None and bool(fold.is_active)

    south_is_pole, north_is_pole = lat_ends_are_poles()
    # Under SPMD the static (south/north)_is_pole are (True, True) on every band,
    # so the per-pass Neumann edge-clamp below would fire at every band's INTERIOR
    # cut (SPMD-blind) — select it DATA-dependently per band via ``axis_index``.
    _spmd_pm = spmd_pole_end_masks()

    filled = f
    # Cast the mask to the FIELD dtype so the fused (field, mask) lat
    # halo packs as ONE message per cut instead of two: a float64
    # derived field + a float32 mask are distinct dtype groups, and the
    # multi-pad issues one sendrecv pair PER dtype group (halo census
    # 8474554 showed neumann_fill at 2 groups × 3 passes = 6 exchanges/
    # site).  Cross-node halo is latency-bound (clock 8473330), so
    # collapsing 2 messages → 1 per pass halves the count.  For the
    # supported BINARY ocean mask (1=wet/0=land, the documented
    # contract — 0/1 are exact in both float32 and float64) the up-cast
    # is lossless and the fill arithmetic (m_s·f_s, m<0.5,
    # where(...,1.0,m)) is bit-identical; a fractional out-of-contract
    # land_mask_override would differ at round-off, as the f32 path
    # already did.
    m = mask.astype(f.dtype)
    for _ in range(3):
        # N/S neighbours.  Cell rows partition WITHOUT overlap across
        # MPI bands, so one backend-dispatched halo=1 pad per array
        # delivers the true neighbour rows (j0-1 / j1+1) at interior
        # cuts; the historical edge conventions — Neumann clamp at the
        # poles, fold-permuted partner row at the tripolar seam — are
        # restored at PHYSICAL band ends only (codex round-5 MAJOR:
        # the previous rank-local clamp filled land cells at a cut
        # from the band edge instead of the neighbour rank).  Interior
        # entries keep the EXACT historical local shifts; only the two
        # end entries are spliced from the pad ghosts — bit-identical
        # on the local backend.  Pads are unconditional on every rank
        # (uniform collective schedule); the rank-dependent branches
        # below only concatenate local arrays.
        # Fused: one sendrecv pair per cut for field + mask per pass
        # (audit lever O4; ``m`` is updated each pass).
        f_pad, m_pad = pad_with_pole_bc_lat_multi((filled, m), halo=1)
        f_s = jnp.concatenate([f_pad[0:1], filled[:-1]], axis=0)
        m_s = jnp.concatenate([m_pad[0:1], m[:-1]], axis=0)
        f_n = jnp.concatenate([filled[1:], f_pad[-1:]], axis=0)
        m_n = jnp.concatenate([m[1:], m_pad[-1:]], axis=0)
        if _spmd_pm is not None:
            south_mask, north_mask = _spmd_pm
            f_s = jnp.where(south_mask,
                            jnp.concatenate([filled[0:1], f_s[1:]], axis=0), f_s)
            m_s = jnp.where(south_mask,
                            jnp.concatenate([m[0:1], m_s[1:]], axis=0), m_s)
            if use_fold:
                _fn = jnp.concatenate(
                    [f_n[:-1], filled[-1:, fold.perm_T]], axis=0)
                _mn = jnp.concatenate([m_n[:-1], m[-1:, fold.perm_T]], axis=0)
            else:
                _fn = jnp.concatenate([f_n[:-1], filled[-1:]], axis=0)
                _mn = jnp.concatenate([m_n[:-1], m[-1:]], axis=0)
            f_n = jnp.where(north_mask, _fn, f_n)
            m_n = jnp.where(north_mask, _mn, m_n)
        else:
            if south_is_pole:
                f_s = jnp.concatenate([filled[0:1], f_s[1:]], axis=0)
                m_s = jnp.concatenate([m[0:1], m_s[1:]], axis=0)
            if north_is_pole:
                if use_fold:
                    f_n = jnp.concatenate(
                        [f_n[:-1], filled[-1:, fold.perm_T]], axis=0)
                    m_n = jnp.concatenate(
                        [m_n[:-1], m[-1:, fold.perm_T]], axis=0)
                else:
                    f_n = jnp.concatenate([f_n[:-1], filled[-1:]], axis=0)
                    m_n = jnp.concatenate([m_n[:-1], m[-1:]], axis=0)
        f_w = jnp.roll(filled, 1, axis=1)
        m_w = jnp.roll(m, 1, axis=1)
        f_e = jnp.roll(filled, -1, axis=1)
        m_e = jnp.roll(m, -1, axis=1)

        # Broadcast a LOWER-rank (2D) mask up to the field's level axis. A mask
        # whose rank already MATCHES the field (a 3D per-level ``is_active`` /
        # partial-cell mask, possibly with a singleton level axis) is used as-is
        # and broadcasts elementwise — this lets the fill clean dead cells at
        # TOPOGRAPHIC STEPS, not just lateral walls (#480 partial-cell coverage).
        ext = ((lambda a: a[..., jnp.newaxis]) if f.ndim > 2 and m.ndim < f.ndim
               else (lambda a: a))

        def mask_terms(m, m_s, m_n, m_w, m_e):
            is_land = m < 0.5
            nbr_count = ext(m_s) + ext(m_n) + ext(m_w) + ext(m_e)
            has_any_nbr = (m_s + m_n + m_w + m_e) > 0.0
            return (jnp.maximum(nbr_count, 1.0),
                    ext(is_land) & ext(has_any_nbr),
                    jnp.where(is_land & has_any_nbr, 1.0, m))

        # Stored once per pass: otherwise XLA CPU re-evaluates these mask-only
        # terms inside every consumer kernel, per level when the mask is 2-D
        # (a compile-time-constant mask folds them, and the store with them).
        den, fill, m = nemo_source_store(mask_terms, m, m_s, m_n, m_w, m_e)
        nbr_sum = (f_s * ext(m_s) + f_n * ext(m_n) + f_w * ext(m_w)
                   + f_e * ext(m_e))
        filled = jnp.where(fill, nbr_sum / den, filled)

    return filled


# Note: ``_neumann_fill_vertex`` was promoted to a public
# ``neumann_fill_vertex`` helper in ``latlon_cgrid_operators`` so it
# can be shared with the AL81 PV-flux scheme there.  Keep an alias
# for backward compatibility within this module.
from legoesm.ocean.dynamics.latlon_cgrid_operators import (
    neumann_fill_vertex as _neumann_fill_vertex,
)


# =============================================================================
# WENO momentum advection helpers (Phase 2b, Silvestri et al. 2024)
# =============================================================================

def _weno_zeta_at_u(
    phi: jnp.ndarray,
    v_smooth: jnp.ndarray,
    v_at_u: jnp.ndarray,
    order: int = 5,
    u_smooth: jnp.ndarray | None = None,
    smoothness: str = "split",
    convert_to_cellavg: bool = True,
    beta_average: bool = False,
) -> jnp.ndarray:
    """WENO reconstruction of a vertex field to u-faces (meridional).

    Uses Silvestri et al. (2024) Eq. 43 smoothness-optimised stencil:
    ``{ζ; u} = ({ζ; ⟨v⟩_i} + {ζ; ⟨u⟩_j}) / 2`` — average of two WENO
    reconstructions, one with ⟨v⟩_i smoothness and one with ⟨u⟩_j
    smoothness.  This makes the scheme less sensitive to noise in any
    single velocity component.  If *u_smooth* is None, falls back to
    the single ⟨v⟩_i reconstruction.

    Parameters
    ----------
    phi : (n_lat+1, n_lon+1, nlev) field at vertices to reconstruct.
    v_smooth : (n_lat+1, n_lon, nlev) at v-faces (⟨v⟩_i smoothness).
    v_at_u : (n_lat, n_lon+1, nlev) at u-faces (upwinding velocity).
    order : {5, 7, 9}
    u_smooth : (n_lat, n_lon+1, nlev) or None
        u at u-faces for the ⟨u⟩_j smoothness path.

    Returns
    -------
    phi_at_u : (n_lat, n_lon+1, nlev)
    """
    hw = {5: 3, 7: 4, 9: 5}[order]
    n_lat = phi.shape[0] - 1  # n_lat+1 vertices → n_lat u-faces
    nlev = phi.shape[2]

    # ⟨v⟩_i: v averaged in longitude to vertex positions.
    v_w = jnp.roll(v_smooth, 1, axis=1)
    v_at_vtx = 0.5 * (v_w + v_smooth)
    v_at_vtx = jnp.concatenate(
        [v_at_vtx, v_at_vtx[:, 0:1, :]], axis=1)  # (n_lat+1, n_lon+1, nlev)

    # Convert point values to cell averages along the meridional
    # reconstruction axis before WENO.  Faithful Oceananigans path
    # (convert_to_cellavg=False): feed the vertex grid values DIRECTLY to the
    # finite-volume WENO reconstruction (Oceananigans, a FV code, reconstructs
    # nodal grid values directly with no point->cellavg pre-filter; that
    # pre-filter is a mild grid-scale low-pass that suppresses the WENO's
    # nonlinear ENO dissipation — see _weno_cell_to_uface).
    conv_order = {5: 6, 7: 8, 9: 8}[order]
    if convert_to_cellavg:
        from legoesm.core.weno import point_to_cellavg_bounded
    else:
        def point_to_cellavg_bounded(a, axis=0, order=0):
            return a
    phi_avg = point_to_cellavg_bounded(phi, axis=0, order=conv_order)
    v_at_vtx_avg = point_to_cellavg_bounded(v_at_vtx, axis=0, order=conv_order)

    # Ghost cells (Neumann BC) along axis 0 for the meridional stencil
    phi_ext = jnp.concatenate(
        [phi_avg[:1, :, :]] * hw + [phi_avg] + [phi_avg[-1:, :, :]] * hw, axis=0)
    v_ext = jnp.concatenate(
        [v_at_vtx_avg[:1, :, :]] * hw + [v_at_vtx_avg] + [v_at_vtx_avg[-1:, :, :]] * hw,
        axis=0)

    phi_stencil = [phi_ext[1 + j: n_lat + 1 + j, :, :]
                   for j in range(2 * hw)]

    if smoothness == "standard":
        # W*D: self-smoothness {ζ;ζ} (Silvestri Eq 37). Reconstruct phi using
        # its OWN smoothness — standard WENO-Z, more dissipative than {ζ;u}.
        # NOTE: u_smooth/v_smooth are INERT in this branch (the velocity
        # smoothness fields are only used by the "split" path).
        phi_plus, phi_minus = weno_reconstruct_split(
            phi_stencil, phi_stencil, order=order)
        return weno_upwind(phi_plus, phi_minus, v_at_u)

    psi_v_stencil = [v_ext[1 + j: n_lat + 1 + j, :, :]
                     for j in range(2 * hw)]

    if u_smooth is None:
        phi_plus_v, phi_minus_v = weno_reconstruct_split(
            phi_stencil, psi_v_stencil, order=order)
        return weno_upwind(phi_plus_v, phi_minus_v, v_at_u)

    # ⟨u⟩_j: u averaged in latitude to vertex positions.
    n_lon_u = u_smooth.shape[1]  # n_lon+1
    zero_u = jnp.zeros((1, n_lon_u, nlev), dtype=u_smooth.dtype)
    u_ext_lat = jnp.concatenate([zero_u, u_smooth, zero_u], axis=0)
    u_at_vtx = 0.5 * (u_ext_lat[:-1, :, :] + u_ext_lat[1:, :, :])

    u_at_vtx_avg = point_to_cellavg_bounded(u_at_vtx, axis=0, order=conv_order)
    u_ext = jnp.concatenate(
        [u_at_vtx_avg[:1, :, :]] * hw + [u_at_vtx_avg] + [u_at_vtx_avg[-1:, :, :]] * hw,
        axis=0)
    psi_u_stencil = [u_ext[1 + j: n_lat + 1 + j, :, :]
                     for j in range(2 * hw)]

    if beta_average:
        # Faithful Oceananigans VelocityStencil: average the smoothness betas
        # of ⟨v⟩ and ⟨u⟩ per sub-stencil, then ONE reconstruction (NOT an
        # average of two independent reconstructions, which under-dissipates).
        phi_plus, phi_minus = weno_reconstruct_split2(
            phi_stencil, psi_v_stencil, psi_u_stencil, order=order)
        return weno_upwind(phi_plus, phi_minus, v_at_u)

    phi_plus_v, phi_minus_v = weno_reconstruct_split(
        phi_stencil, psi_v_stencil, order=order)
    result_v = weno_upwind(phi_plus_v, phi_minus_v, v_at_u)
    phi_plus_u, phi_minus_u = weno_reconstruct_split(
        phi_stencil, psi_u_stencil, order=order)
    result_u = weno_upwind(phi_plus_u, phi_minus_u, v_at_u)

    return 0.5 * (result_v + result_u)


def _weno_zeta_at_v(
    phi: jnp.ndarray,
    u_smooth: jnp.ndarray,
    u_at_v: jnp.ndarray,
    order: int = 5,
    v_smooth: jnp.ndarray | None = None,
    smoothness: str = "split",
    convert_to_cellavg: bool = True,
    beta_average: bool = False,
) -> jnp.ndarray:
    """WENO reconstruction of a vertex field to v-faces (zonal).

    Uses Silvestri et al. (2024) Eq. 43 smoothness-optimised stencil:
    ``{ζ; u} = ({ζ; ⟨u⟩_j} + {ζ; ⟨v⟩_i}) / 2`` — average of two WENO
    reconstructions.  If *v_smooth* is None, falls back to the single
    ⟨u⟩_j reconstruction.

    Periodic in longitude.

    Parameters
    ----------
    phi : (n_lat+1, n_lon+1, nlev) field at vertices to reconstruct.
    u_smooth : (n_lat, n_lon+1, nlev) at u-faces (⟨u⟩_j smoothness).
    u_at_v : (n_lat+1, n_lon, nlev) at v-faces (upwinding velocity).
    order : {5, 7, 9}
    v_smooth : (n_lat+1, n_lon, nlev) or None
        v at v-faces for the ⟨v⟩_i smoothness path.

    Returns
    -------
    phi_at_v : (n_lat+1, n_lon, nlev)
    """
    hw = {5: 3, 7: 4, 9: 5}[order]
    n_lon = phi.shape[1] - 1
    nlev = phi.shape[2]

    # ⟨u⟩_j: u averaged in latitude to vertex positions.
    n_lon_u = u_smooth.shape[1]  # n_lon+1
    zero_u = jnp.zeros((1, n_lon_u, nlev), dtype=u_smooth.dtype)
    u_ext_lat = jnp.concatenate(
        [zero_u, u_smooth, zero_u], axis=0)
    u_at_vtx = 0.5 * (u_ext_lat[:-1, :, :] + u_ext_lat[1:, :, :])

    # Convert point values to cell averages along zonal axis (periodic).
    # Faithful Oceananigans path (convert_to_cellavg=False): see _weno_zeta_at_u.
    conv_order = {5: 6, 7: 8, 9: 8}[order]
    if convert_to_cellavg:
        from legoesm.core.weno import point_to_cellavg_periodic
    else:
        def point_to_cellavg_periodic(a, axis=1, order=0):
            return a

    phi_core = phi[:, :n_lon, :]
    u_core = u_at_vtx[:, :n_lon, :]

    phi_core_avg = point_to_cellavg_periodic(phi_core, axis=1, order=conv_order)
    u_core_avg = point_to_cellavg_periodic(u_core, axis=1, order=conv_order)

    phi_stencil = [jnp.roll(phi_core_avg, hw - 1 - j, axis=1)
                   for j in range(2 * hw)]

    if smoothness == "standard":
        # W*D: self-smoothness {ζ;ζ} (Silvestri Eq 37). u_smooth/v_smooth
        # are INERT here (only the "split" path uses velocity smoothness).
        phi_plus, phi_minus = weno_reconstruct_split(
            phi_stencil, phi_stencil, order=order)
        return weno_upwind(phi_plus, phi_minus, u_at_v)

    psi_u_stencil = [jnp.roll(u_core_avg, hw - 1 - j, axis=1)
                     for j in range(2 * hw)]

    if v_smooth is None:
        phi_plus_u, phi_minus_u = weno_reconstruct_split(
            phi_stencil, psi_u_stencil, order=order)
        return weno_upwind(phi_plus_u, phi_minus_u, u_at_v)

    # ⟨v⟩_i: v averaged in longitude to vertex positions.
    v_w = jnp.roll(v_smooth, 1, axis=1)
    v_at_vtx = 0.5 * (v_w + v_smooth)
    v_at_vtx = jnp.concatenate(
        [v_at_vtx, v_at_vtx[:, 0:1, :]], axis=1)

    v_core = v_at_vtx[:, :n_lon, :]
    v_core_avg = point_to_cellavg_periodic(v_core, axis=1, order=conv_order)
    psi_v_stencil = [jnp.roll(v_core_avg, hw - 1 - j, axis=1)
                     for j in range(2 * hw)]

    if beta_average:
        # Faithful Oceananigans VelocityStencil (see _weno_zeta_at_u).
        phi_plus, phi_minus = weno_reconstruct_split2(
            phi_stencil, psi_u_stencil, psi_v_stencil, order=order)
        return weno_upwind(phi_plus, phi_minus, u_at_v)

    phi_plus_u, phi_minus_u = weno_reconstruct_split(
        phi_stencil, psi_u_stencil, order=order)
    result_u = weno_upwind(phi_plus_u, phi_minus_u, u_at_v)
    phi_plus_v, phi_minus_v = weno_reconstruct_split(
        phi_stencil, psi_v_stencil, order=order)
    result_v = weno_upwind(phi_plus_v, phi_minus_v, u_at_v)

    return 0.5 * (result_u + result_v)


def _flux_form_vertical_momentum_advection_weno(
    u: jnp.ndarray,
    w_half: jnp.ndarray,
    h_u: jnp.ndarray,
    order: int = 5,
) -> jnp.ndarray:
    """WENO vertical momentum advection as a per-thickness tendency.

    Same interface as ``flux_form_vertical_momentum_advection`` from
    ``vertical.py``, but uses WENO-Z reconstruction at vertical
    interfaces instead of first-order upwind.

    WARNING: WENO removes the implicit viscosity (~|w|*dz/2) that
    first-order upwind provides.  This may require compensating
    vertical viscosity (e.g. KPP, Richardson-dependent A_v).
    See issue #204.

    Parameters
    ----------
    u : (..., nlev)  velocity at momentum points.
    w_half : (..., nlev+1)  vertical velocity on interfaces.
    h_u : (..., nlev)  layer thickness at momentum points.
    order : {5, 7}

    Returns
    -------
    tendency : (..., nlev)
        ``-(F_top - F_bot) / h_u``
    """
    if order == 5:
        vert_flux_div = flux_form_vertical_tracer_advection_weno5(
            u, w_half, h_u, dt=0.0)
    elif order == 7:
        vert_flux_div = flux_form_vertical_tracer_advection_weno7(
            u, w_half, h_u, dt=0.0)
    else:
        raise ValueError(
            f"Unsupported WENO order {order} for vertical momentum")
    h_u_safe = jnp.maximum(h_u, 1.0e-10)
    return -vert_flux_div / h_u_safe


# =============================================================================
# WENO D-term (divergence flux) and K-term (KE) helpers — Phase 4b
# =============================================================================

def flux_form_vface_zonal_length(grid) -> jnp.ndarray:
    """Canonical v-face zonal length ``dx_v = R·cos(lat_v)·dlon`` (#516).

    Single source for the meridional volume-transport face length used
    by the flux-form momentum advection, the velocity-divergence split
    and the conservative cell divergence on a regular/Mercator lat-lon
    grid.  Routes through :func:`vface_zonal_cos_lat` so it bit-matches
    the canonical ``divergence_cgrid`` metric — guaranteeing that the
    ``v·dx_v`` transport summed by the momentum advection equals the
    transport continuity uses (no mass leak between continuity and
    momentum advection on a non-uniform-dlat grid).

    Returns
    -------
    dx_v : (n_lat+1,)
        Zonal length of each v-face; interior cos-of-interface, the two
        polar walls exactly ``0`` (no flux through the pole).
    """
    return grid.radius * vface_zonal_cos_lat(grid) * grid.dlon


def _split_velocity_divergence(
    u: jnp.ndarray,
    v: jnp.ndarray,
    grid,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Split velocity divergence into zonal and meridional components at cells.

    Returns the two cell-centered components of ∇·u separately:
      ``dU_di = (u[east] - u[west]) * face_dy / area``  (1/s)
      ``dV_dj = (v[north]*face_dx_n - v[south]*face_dx_s) / area``  (1/s)

    Used by the WENO D-term, which requires the matching-direction
    component to be WENO-upwinded and the cross-direction component to
    stay centered (Silvestri et al. 2024 Eqs. 31-32, Appendix C).

    Parameters
    ----------
    u : (n_lat, n_lon+1, nlev) zonal velocity at u-faces.
    v : (n_lat+1, n_lon, nlev) meridional velocity at v-faces.
    grid : LatLonGrid

    Returns
    -------
    dU_di_cell : (n_lat, n_lon, nlev)  zonal divergence component at cells.
    dV_dj_cell : (n_lat, n_lon, nlev)  meridional divergence component.
    """
    if is_tripolar(grid):
        # Tripolar: use full 2D metrics — column-0 extraction is NOT
        # valid on the bipolar cap where dy_u varies in longitude.
        face_dy = grid.dy_u                              # (n_lat, n_lon+1)
        _is_2d_dy = True
        face_dx = grid.dx_v                              # (n_lat+1, n_lon)
        fd = face_dx[:, :, jnp.newaxis]
    else:
        # Regular or Mercator: variable-dy safe.
        _is_2d_dy = False
        face_dy = (grid.dy * 0.5)[:, jnp.newaxis, jnp.newaxis]  # (n_lat,1,1)
        # #516: single-source v-face zonal length so the meridional
        # ``v·dx_v`` transport the w-/horizontal divergence splits is
        # bit-identical to the continuity / flux-form-advection metric.
        face_dx = flux_form_vface_zonal_length(grid)    # (n_lat+1,)
        fd = face_dx[:, jnp.newaxis, jnp.newaxis]

    # Zonal flux divergence at cells.
    if _is_2d_dy:
        # Per-face dy: each u-face has its own meridional extent.
        face_dy_e = face_dy[:, 1:, jnp.newaxis]         # (n_lat, n_lon, 1)
        face_dy_w = face_dy[:, :-1, jnp.newaxis]        # (n_lat, n_lon, 1)
        net_zonal = u[:, 1:, :] * face_dy_e - u[:, :-1, :] * face_dy_w
    else:
        net_zonal = (u[:, 1:, :] - u[:, :-1, :]) * face_dy

    # Meridional flux divergence at cells.
    net_merid = v[1:, :, :] * fd[1:] - v[:-1, :, :] * fd[:-1]

    area = grid.area[..., jnp.newaxis]                  # (n_lat, n_lon, 1)
    return net_zonal / area, net_merid / area


def centered_cell_to_uface(
    phi: jnp.ndarray, *, nemo_source_sum: bool = False,
) -> jnp.ndarray:
    """Centered cell→u-face interpolation, periodic in longitude."""
    phi_west = jnp.roll(phi, 1, axis=1)
    phi_sum = (nemo_source_round(phi_west + phi) if nemo_source_sum
               else phi_west + phi)
    phi_at_uface_core = (phi_sum if nemo_source_sum else 0.5 * phi_sum)
    return jnp.concatenate([phi_at_uface_core, phi_at_uface_core[:, 0:1, :]], axis=1)


def _centered_cell_to_vface(phi: jnp.ndarray) -> jnp.ndarray:
    """Centered cell→v-face interpolation with wall BC (v=0 at poles)."""
    interior = 0.5 * (phi[:-1, :, :] + phi[1:, :, :])
    n_lon = phi.shape[1]
    nlev = phi.shape[2]
    zero = jnp.zeros((1, n_lon, nlev), dtype=phi.dtype)
    return jnp.concatenate([zero, interior, zero], axis=0)


def _weno_cell_to_uface(
    phi: jnp.ndarray,
    psi: jnp.ndarray,
    u_upwind: jnp.ndarray,
    order: int = 5,
    convert_to_cellavg: bool = True,
) -> jnp.ndarray:
    """WENO reconstruction of a cell-center field to u-faces (zonal, periodic).

    Reconstructs *phi* from cell centers (n_lat, n_lon, nlev) to u-faces
    (n_lat, n_lon+1, nlev) using the {phi; psi} smoothness-optimised stencil.

    Used for the D term: divergence at cells → divergence at u-faces.

    Parameters
    ----------
    phi : (n_lat, n_lon, nlev)  field at cell centers to reconstruct.
    psi : (n_lat, n_lon, nlev)  field at cell centers for smoothness.
    u_upwind : (n_lat, n_lon+1, nlev)  velocity at u-faces (upwind sign).
    order : {5, 7, 9}

    Returns
    -------
    phi_at_u : (n_lat, n_lon+1, nlev)
    """
    hw = {5: 3, 7: 4, 9: 5}[order]
    n_lon = phi.shape[1]

    # Convert point values to cell averages before WENO reconstruction.
    if convert_to_cellavg:
        conv_order = {5: 6, 7: 8, 9: 8}[order]
        phi_avg = point_to_cellavg_periodic(phi, axis=1, order=conv_order)
        psi_avg = point_to_cellavg_periodic(psi, axis=1, order=conv_order)
    else:
        # Faithful Oceananigans path: the grid values are fed DIRECTLY to the
        # finite-volume WENO reconstruction.  Oceananigans is a finite-volume
        # code and reconstructs the nodal grid values directly with the same
        # Balsara-Shu cell-avg->face coefficients; it has NO point->cellavg
        # pre-filter.  legoESM's point_to_cellavg is a mild grid-scale low-pass
        # (measured Nyquist gain ~0.79) that pre-smooths the field the WENO
        # smoothness indicators see -> weights stay nearer optimal -> the
        # nonlinear ENO dissipation is SUPPRESSED at the grid scale.  Removing
        # it restores the standard FV-WENO operator (verified more dissipative
        # on the 2Δx mode), matching the oracle.
        phi_avg = phi
        psi_avg = psi

    # Periodic stencil along axis 1 (longitude).
    # U-face j is between cell j-1 and cell j.  WENO at the face between
    # cells (j-1) and j needs cells j-hw, ..., j+hw-1.
    # Roll offset for stencil position s: hw - s places cell j-hw+s at
    # position j.
    phi_stencil = [jnp.roll(phi_avg, hw - s, axis=1)
                   for s in range(2 * hw)]
    psi_stencil = [jnp.roll(psi_avg, hw - s, axis=1)
                   for s in range(2 * hw)]

    phi_plus, phi_minus = weno_reconstruct_split(
        phi_stencil, psi_stencil, order=order)

    # Upwind selection: u > 0 => flow from west => left-biased (f_plus)
    # n_lon output values (one per periodic u-face), then append wrap.
    phi_at_u_core = weno_upwind(
        phi_plus, phi_minus, u_upwind[:, :n_lon, :])
    return jnp.concatenate(
        [phi_at_u_core, phi_at_u_core[:, 0:1, :]], axis=1)


def _weno_cell_to_vface(
    phi: jnp.ndarray,
    psi: jnp.ndarray,
    v_upwind: jnp.ndarray,
    order: int = 5,
    convert_to_cellavg: bool = True,
) -> jnp.ndarray:
    """WENO reconstruction of a cell-center field to v-faces (meridional, wall BC).

    Reconstructs *phi* from cell centers (n_lat, n_lon, nlev) to v-faces
    (n_lat+1, n_lon, nlev) using the {phi; psi} smoothness-optimised stencil.
    Boundary v-faces (south/north poles) are set to zero (wall BC: v=0).

    Used for the D term: divergence at cells → divergence at v-faces.

    Parameters
    ----------
    phi : (n_lat, n_lon, nlev)  field at cell centers to reconstruct.
    psi : (n_lat, n_lon, nlev)  field at cell centers for smoothness.
    v_upwind : (n_lat+1, n_lon, nlev)  velocity at v-faces (upwind sign).
    order : {5, 7, 9}

    Returns
    -------
    phi_at_v : (n_lat+1, n_lon, nlev)
    """
    hw = {5: 3, 7: 4, 9: 5}[order]
    n_lat = phi.shape[0]
    nlev = phi.shape[2]
    n_lon = phi.shape[1]

    # Convert point values to cell averages before WENO reconstruction.
    if convert_to_cellavg:
        conv_order = {5: 6, 7: 8, 9: 8}[order]
        phi_avg = point_to_cellavg_bounded(phi, axis=0, order=conv_order)
        psi_avg = point_to_cellavg_bounded(psi, axis=0, order=conv_order)
    else:
        # Faithful Oceananigans path (see _weno_cell_to_uface).
        phi_avg = phi
        psi_avg = psi

    # Ghost cells (Neumann BC) along axis 0 for meridional stencil.
    phi_ext = jnp.concatenate(
        [phi_avg[:1, :, :]] * hw + [phi_avg] + [phi_avg[-1:, :, :]] * hw, axis=0)
    psi_ext = jnp.concatenate(
        [psi_avg[:1, :, :]] * hw + [psi_avg] + [psi_avg[-1:, :, :]] * hw, axis=0)

    # V-face i (i=1,...,n_lat-1) sits between cell i-1 and cell i.
    # WENO needs cells i-hw, ..., i+hw-1.
    # In extended array: cell c maps to ext[hw+c], so cell i-hw maps
    # to ext[i].  For all n_lat-1 interior faces (i=1,...,n_lat-1),
    # output index m = i-1, so stencil[s][m] = ext[m+1+s].
    phi_stencil = [phi_ext[1 + s: n_lat + s, :, :]
                   for s in range(2 * hw)]
    psi_stencil = [psi_ext[1 + s: n_lat + s, :, :]
                   for s in range(2 * hw)]

    phi_plus, phi_minus = weno_reconstruct_split(
        phi_stencil, psi_stencil, order=order)

    # Upwind: v > 0 => flow from south => left-biased (f_plus).
    # Interior faces only (n_lat-1 values).
    phi_at_v_interior = weno_upwind(
        phi_plus, phi_minus, v_upwind[1:-1, :, :])

    # Boundary v-faces = 0 (wall BC: v=0 at poles, so D*v=0 regardless).
    zero = jnp.zeros((1, n_lon, nlev), dtype=phi.dtype)
    return jnp.concatenate([zero, phi_at_v_interior, zero], axis=0)


def laplacian_smag_cfl_cap(grid, dt: float, safety: float):
    """Per-cell upper-bound (ceiling) on the Laplacian-Smagorinsky coefficient.

    Returns ``(cap_h, cap_q)`` = ``safety * area * cos^2(lat) / dt`` at cell
    centres and vertices -- the maximum STABILISING viscosity supplied to the
    under-resolved western-boundary-current jets during the cold start.

    This is a TUNED per-cell viscosity ceiling, deliberately NOT the strict
    rectangular explicit-diffusion CFL limit ``safety/(dt*(1/dx^2+1/dy^2))``.
    EMPIRICAL EVIDENCE (eORCA025 WOA cold-start): the rectangular/metric form is
    too conservative -- it STARVES the marginally-resolved WBC of the viscosity
    it needs and blew up by day 0.25 (job 8126978); ``area*cos^2(lat)/dt`` runs
    stably (the energy-stable stress-tensor operator tolerates this larger
    coefficient, which is ~20% above the rectangular limit at the WBC and more
    at high latitude). So the cold start needs the LARGER ceiling, not the
    smaller "correct" CFL bound. ``cos^2(lat)`` (floored at 0.04, ~78.5 deg)
    tapers the ceiling toward the poles so the small, metrically distorted
    high-latitude coastal cells keep the lighter default viscosity.

    Grid dispatch: ``LatLonCGridGeometry`` (tripole/Mercator) exposes
    ``area_T``/``lat_T``; the simpler ``LatLonGrid`` exposes ``area``/``lat2d``.
    ``cap_q`` replicates the centre ceiling onto the (n_lat+1, n_lon+1) vertex
    field, edge-padded in latitude and PERIODIC in longitude (append column 0 --
    the SAME cyclic wrap the q-point Laplacian uses), so the seam is continuous:
    ``cap_q[:, -1] == cap_q[:, 0]`` (no edge-replication discontinuity).
    """
    # The ocean model converts EVERY grid to LatLonCGridGeometry at construction
    # (ensure_geometry), so lat_T/area_T are always present; the regular vs
    # tripole distinction is the scalar dlon (>0 for a regular lat-lon grid, the
    # 0.0 sentinel for a tripole/curvilinear grid).
    lat2d = getattr(grid, "lat_T", None)
    if lat2d is None:
        lat2d = grid.lat2d
    area_h = getattr(grid, "area_T", None)
    if area_h is None:
        area_h = grid.area
    cos2 = jnp.maximum(jnp.cos(lat2d) ** 2, 0.04)            # poleward floor
    cap_h = safety * area_h * cos2 / dt                      # (n_lat, n_lon)
    _dlon = float(getattr(grid, "dlon", 0.0) or 0.0)
    if _dlon > 0.0:
        # POLAR-ROW CFL CORRECTION (regular lat-lon only; dlon>0). The tuned
        # ``area*cos^2/dt`` ceiling is deliberately ~20% above the rectangular CFL
        # to feed the marginally-resolved WBC, but the cos^2 floor (0.04, ~78.5 deg)
        # stops it shrinking with cos(lat) while ``dx = R*dlon*cos(lat)`` keeps
        # shrinking, so at the SINGULAR pole it runs ~9x ABOVE the true explicit-
        # Laplacian-diffusion bound: at lat 89.75 (½ deg, dx~243 m) the ceiling
        # gives ``A*dt/dx^2 ~ 1.14 > 0.5`` -> the Smagorinsky viscosity self-CFL-
        # violates and amplifies the cold-start cold blowup at lat 89.75 lev59
        # (codex root-cause; opdiscrim: removing Smag SLOWS it, removing vert-adv
        # does not). Tighten to the strict rectangular 2-D bound
        # ``safety/(dt*(1/dx^2+1/dy^2))`` ONLY poleward of |lat|>89.5 deg (a no-op
        # equatorward of it), so the mid-latitude WBC keeps the larger tuned
        # ceiling (the strict bound STARVES the WBC -- eORCA025 blew at day 0.25,
        # job 8126978). The tripole carries the dlon=0 sentinel, so it is excluded
        # (no singular pole -- it uses the north fold).
        _cosl = jnp.maximum(jnp.cos(lat2d), 1.0e-12)
        _dx = grid.radius * _dlon * _cosl                   # zonal cell width [m]
        _dy = grid.radius * float(grid.dlat)                 # meridional cell [m]
        cap_strict = safety / (dt * (_dx ** -2 + _dy ** -2))
        _polar = jnp.abs(lat2d) > jnp.deg2rad(89.5)          # singular-pole rows
        cap_h = jnp.where(_polar, jnp.minimum(cap_h, cap_strict), cap_h)
    # Vertex ceiling: pad to (n_lat+1, n_lon+1) -- edge in lat, periodic in lon.
    cap_q = jnp.pad(cap_h, ((0, 1), (0, 0)), mode="edge")    # (n_lat+1, n_lon)
    cap_q = jnp.concatenate([cap_q, cap_q[:, :1]], axis=1)   # (n_lat+1, n_lon+1)
    return cap_h, cap_q


def _bc_geometry_and_density(
    eta_safe, H_bathy, z_coord, config, T, S, mask, grid, rho_0, g_val, nemo_stage_r3t_stretch=None,
):
    """Stages 1-3 of the baroclinic tendencies: layer thickness + Jacobian,
    density from the EOS, and the baroclinic pressure anomaly (filled).

    Pure substage extracted verbatim from
    ``latlon_cgrid_ocean_baroclinic_tendencies`` (Q8 decomposition; same
    operators + order -> bit-identical). Returns ``(J, h_k, rho_prime,
    p_prime_filled, nemo_hpg_rhd)``; the last value is the source-associated
    EOS80 ratio for NEMO's literal HPG consumer and ``None`` otherwise.  The
    in-situ ``rho`` and unfilled ``p_prime`` are not consumed downstream.
    """
    # --- 1. Layer thickness and Jacobian ---
    J = compute_ocean_jacobian(
        eta_safe, H_bathy, z_coord,
        min_water_column_m=config.min_water_column_m,
    )
    h_k = compute_layer_thickness(
        eta_safe, H_bathy, z_coord,
        min_water_column_m=config.min_water_column_m,
    )

    # --- 2. Density from EOS + 3. Baroclinic pressure anomaly ---
    # Reference Jacobian (J=1, eta=0): the barotropic solver handles
    # the free-surface gradient g*grad(eta) and using actual J here
    # would double-count it (would also create a spatially-varying
    # pressure even for uniform T/S).
    #
    # Partial-cell extension: when z_coord is an
    # OceanPartialCellCoordinate, pass z_coord.h_partial as h_actual so
    # the cumsum integrates to each cell's actual centroid depth,
    # accounting for the partial bottom cell.  Cells below the
    # seafloor have h_partial=0 and contribute zero pressure increment.
    #
    # z-star: integrate the hydrostatic pressure on the PHYSICAL
    # compressed thickness (η=0: dz_ref·H_bathy/H_max) so a pressure-dependent
    # EOS (Wright) sees the correct in-situ pressure — CONSISTENT with the
    # physical depths the smc03 density-Jacobian reconstructs against.  With
    # h_actual=None (dz_ref) the pressure is reference-coordinate; for a curved
    # ρ(p) that mismatch with smc03's compressed geometry produces a spurious
    # rest-state PGF that blows up a tall-seamount z-star column (the tier-1
    # Wright seamount), and p' itself is wrong by H_max/H_bathy (the force of a
    # 2000 m column on a 4000 m coordinate was twice too large).
    if isinstance(z_coord, OceanPartialCellCoordinate):
        _h_actual_pprime = z_coord.h_partial
    else:
        _h_actual_pprime = compute_layer_thickness(
            jnp.zeros_like(eta_safe), H_bathy, z_coord,
        )
    _eos_depth = getattr(config, "eos_depth", "insitu")
    # Geometric-depth NEMO-fidelity path: build the EOS with rho0=config.rho_0
    # so its zh depth term is consistent with p=rho_0·g·gdept (value cancels,
    # exact gdept).  Default "insitu" -> no rho0 kwarg -> byte-identical.
    _eos_mk_kw = {"rho0": rho_0} if _eos_depth == "geometric" else {}
    eos_fn = make_eos_fn(config.eos, getattr(config, 'eos_linear', None),
                         eos_nemo_seos=getattr(config, 'eos_nemo_seos', None),
                         **_eos_mk_kw)
    _pgf_quadrature = getattr(config, "pgf_quadrature", "trapezoid")
    _eos_geometric_depth = (
        (jnp.abs(z_coord.z_full_ref)
         if getattr(z_coord, "t_depth_ref", None) is None
         else _nemo_eos_gdept(config, z_coord, eta_safe, H_bathy, nemo_stage_r3t_stretch))
        if _eos_depth == "geometric" else None
    )
    _nemo_tmask3 = (
        jnp.asarray(z_coord.is_active, dtype=T.dtype)
        if isinstance(z_coord, OceanPartialCellCoordinate)
        else jnp.broadcast_to(jnp.asarray(mask, dtype=T.dtype)[..., None], T.shape)
    )
    _carry_nemo_hpg_rhd = (
        config.eos == "nemo_eos80" and _eos_depth == "geometric")
    _density_result = iterate_eos_and_pressure_anomaly(
        T, S, mask,
        lambda field: neumann_fill_cgrid(field, mask, grid=grid),
        eos_fn, z_coord.dz_ref, rho_0, g_val,
        n_iter=2,
        hi_precision_pressure=True,
        h_actual=_h_actual_pprime,
        allow_baroclinic_f32=True,   # opt-in f32-EOS lever (LEGOESM_BAROCLINIC_F32)
        # NEMO dynhpg trapezoid vs legacy cell-integral p' (DINO L1
        # exactness; "cell_integral" default is bit-identical).  The
        # seafloor ρ' mask matters only for the trapezoid rule.
        quadrature=_pgf_quadrature,
        is_active_3d=(z_coord.is_active
                      if (isinstance(z_coord, OceanPartialCellCoordinate)
                          and _pgf_quadrature != "cell_integral")
                      else None),
        # NEMO depth_to_e3 w-spacings from the coordinate's own t-depth
        # ladder.  Prefer the EXACT external-model T-depths when the
        # coordinate carries them (``t_depth_ref``, e.g. NEMO ``gdept_1d``
        # ≠ interface midpoint) — this makes e3w(1)=2·gdept(1),
        # e3w(k)=gdept(k)−gdept(k−1) reproduce NEMO ``hpg_zco`` to
        # roundoff.  Fall back to |z_full_ref| (midpoint) otherwise.
        # A z* column shallower than the coordinate squeezes the ladder too.
        trapezoid_t_depth_1d=(
            _rest_t_depth(z_coord, H_bathy)
            if _pgf_quadrature == "nemo_trapezoid" else None),
        # the energy-conserving quadrature needs the energy's own density
        eos_depth=("boussinesq" if (_eos_depth, _pgf_quadrature) == ("insitu", "trapezoid")
                   else _eos_depth),
        # Geometric gdept ladder for the "geometric" EOS depth (NEMO gdept_1d).
        # #1226 blocker 1: NEMO's eos_insitu/S-EOS (eosbn2.F90:1166) reads the
        # LIVE gdept(Kmm) = gdept_0*(1+r3t), not the static gdept_0 -- same
        # macro expansion as eos.nemo_bn2_live_ladders (already used for the
        # bn2/eos_rab consumers). Apply the SAME live stretch here so the PGF's
        # own density iteration sees the identical depth NEMO's rab_3d_t does.
        # Bit-identical when t_depth_ref is None (no fidelity ladder carried,
        # the pre-existing behaviour for every non-NEMO-bridged recipe).
        eos_geometric_depth_1d=_eos_geometric_depth,
        density_anomaly_ratio_fn=(
            (lambda t, s, p, **_kw: nemo_source_store(lambda t, s: (
                nemo_teos10_density_anomaly_ratio
                if config.eos == "nemo_teos10"
                else nemo_roquet_density_anomaly_ratio
            )(
                t, s, p, rho0=rho_0,
                geometric_depth_m=_eos_geometric_depth, tmask=_nemo_tmask3), t, s))
            if (config.eos in ("nemo_eos80", "nemo_teos10")
                and _eos_depth == "geometric")
            else None
        ),
        return_density_anomaly_ratio=_carry_nemo_hpg_rhd,
    )
    if _carry_nemo_hpg_rhd:
        rho, rho_prime, p_prime, nemo_hpg_rhd = _density_result
    else:
        rho, rho_prime, p_prime = _density_result
        nemo_hpg_rhd = None

    p_prime_filled = neumann_fill_cgrid(p_prime, mask, grid=grid)
    return J, h_k, rho_prime, p_prime_filled, nemo_hpg_rhd


def compute_frozen_geom_density(state, grid, z_coord, config, nemo_stage_r3t_stretch=None):
    """``(J, h_k, rho_prime, p_prime_filled, nemo_hpg_rhd)`` from eta/T/S.

    The eta_safe derivation (mirrors :func:`latlon_cgrid_ocean_baroclinic_
    tendencies` stages 1-3 verbatim) + :func:`_bc_geometry_and_density`.  These
    outputs depend ONLY on eta, T, S (and static geometry), so they are
    INVARIANT across the RK3 momentum sub-stages (which freeze eta/T/S and vary
    only u/v) — compute once and pass as ``precomputed_geom_density`` to skip
    the EOS + pressure-anomaly recompute in each ``_mom_pert`` call (#25).
    Bit-identical to the inline path by construction (same derivation + same
    pure ``_bc_geometry_and_density``); pinned by the parity gate."""
    import jax.numpy as _jnp
    T = state.T.data
    S = state.S.data
    eta = state.eta.data
    H_bathy = state.H_bathy.data
    mask = state.land_mask.data
    g_val = config.g
    rho_0 = config.rho_0
    min_water_col = _jnp.asarray(config.min_water_column_m, dtype=eta.dtype)
    eta_floor = min_water_col - H_bathy
    eta_safe = _jnp.maximum(eta, eta_floor) * mask
    return _bc_geometry_and_density(
        eta_safe, H_bathy, z_coord, config, T, S, mask, grid, rho_0, g_val, nemo_stage_r3t_stretch,
    )


def _bc_vertical_and_depthmean_velocity(
    h_k, u, v, u_mask_3d, v_mask_3d, grid, z_coord, u_mask, v_mask,
):
    """Stages 4-4b: vertical velocity from the FV flux divergence + the
    depth-mean velocity, returning the perturbation velocities.

    Pure verbatim extraction (Q8). Returns ``(h_u, h_v, flux_div_k, w,
    u_prime, v_prime)``; ``U_bar``/``V_bar`` are local to the reduction.
    HORIZONTAL viscosity (stage 10) operates on TOTAL velocity (u, v); the
    perturbation ``u_prime``/``v_prime`` feed vertical momentum advection
    (stage 8) and the explicit ``A_v`` viscous block (stage 10).
    """
    # --- 4. Vertical velocity from FV flux divergence ---
    # Divergence needs face fluxes: h*u at u-points, h*v at v-points.
    # Uses FULL velocity (barotropic + baroclinic) for mass transport.
    # Min-rule (MOM6/MITgcm hFacW = min(hFacC_L, hFacC_R) convention,
    # Adcroft-Hill-Marshall 1997 eq. 11-13): the face's effective wet
    # thickness equals the shallower side's thickness.  For full cells
    # with same h, this reduces to the cell value (bit-exact unchanged
    # backwards-compat).  Consistency: same convention is used in the
    # barotropic Helmholtz solver, the slow-forcing depth-average, and
    # the tracer mass flux — required for the H&A 2009 column-sum
    # invariant to hold.
    h_u = min_cell_to_uface(h_k)
    h_v = min_cell_to_vface(h_k, grid)
    flux_div_k = divergence_cgrid(
        h_u * u * u_mask_3d, h_v * v * v_mask_3d, grid,
    )
    w = _diagnose_w_from_flux_div(flux_div_k, z_coord, thickness_weighted=True)

    # --- 4b. Depth-mean velocity (for diagnostics / KE gradient) ---
    # Fuse num/denom reductions per face — both share their h_u/h_v
    # weight on the level axis.
    # NOTE (#517 item 1): deliberately LEFT INLINE, not routed through the
    # shared ``depth_average_to_faces``.  This face depth-mean feeds the
    # large compiled ``latlon_cgrid_ocean_baroclinic_tendencies`` and the
    # ``u_prime``/``v_prime`` below; moving the identical arithmetic behind
    # a function-call boundary shifts XLA's fusion of the surrounding ops
    # and perturbs the tendency at ~1e-12 (caught by the strict
    # ``test_baroclinic_decomposition_bit_identical`` golden gate) — the
    # same reduction-topology sensitivity that keeps the MPAS depth-average
    # sites verbatim.  Bit-identity here outranks the dedup.
    _u_pair = jnp.sum(jnp.stack([u * h_u, h_u], axis=-1), axis=-2)
    U_bar = _u_pair[..., 0] / jnp.maximum(_u_pair[..., 1], 1e-10) * u_mask  # (n_lat, n_lon+1)
    _v_pair = jnp.sum(jnp.stack([v * h_v, h_v], axis=-1), axis=-2)
    V_bar = _v_pair[..., 0] / jnp.maximum(_v_pair[..., 1], 1e-10) * v_mask  # (n_lat+1, n_lon)
    u_prime = u - U_bar[..., jnp.newaxis]
    v_prime = v - V_bar[..., jnp.newaxis]
    return h_u, h_v, flux_div_k, w, u_prime, v_prime


def nemo_qco_kmm_velocity_cycle(
    eta_now, u, v, un_adv, vn_adv, z_coord, u_mask_3d, v_mask_3d, grid=None,
    barotropic_velocity_override=None,
):
    """Execute and undo DINO's transient Kmm barotropic rewrite.

    ``dynspg_ts.F90:1170-1174`` installs the transport-weighted barotropic
    velocity before tracer advection.  Centered MLF then removes that exact
    increment at ``stpmlf.F90:781-789`` before ``dyn_atf_qco``.  The two
    operations cancel algebraically but not bitwise; round 52 measured the
    skipped cycle at the pointwise bar.  Return both the tracer-entry
    ``corrected`` values and the post-removal ``restored`` values.
    """
    if not isinstance(z_coord, OceanPartialCellCoordinate):
        raise ValueError(
            "literal Kmm velocity cycle requires an "
            "OceanPartialCellCoordinate carrying the raw NEMO QCO mesh")
    nlev = u.shape[-1]
    ops = nemo_qco_resolved_mesh_operands(
        z_coord, grid, u_mask_3d, v_mask_3d, eta_now.dtype, nlev)
    hu0, hv0 = ops.hu_0, ops.hv_0
    raw_umask, raw_vmask = ops.umask3, ops.vmask3
    geom = nemo_qco_live_face_geometry_from_operands(
        eta_now, ops.e3u_0, ops.e3v_0, raw_umask, raw_vmask,
        hu0, hv0, ops.area_t, ops.area_u, ops.area_v)
    un_adv = jnp.asarray(un_adv, dtype=eta_now.dtype)
    vn_adv = jnp.asarray(vn_adv, dtype=eta_now.dtype)
    if un_adv.shape != u.shape[:2] or vn_adv.shape != v.shape[:2]:
        raise ValueError(
            "Kmm transport shapes must match the redundant U/V layouts; "
            f"got {un_adv.shape}/{vn_adv.shape} versus "
            f"{u.shape[:2]}/{v.shape[:2]}")

    b = jax.lax.optimization_barrier
    u_native = u[:, 1:, :]
    v_native = v[1:, :, :]
    if barotropic_velocity_override is None:
        puu_b = jnp.zeros_like(eta_now)
        pvv_b = jnp.zeros_like(eta_now)
        for jk in range(nlev):
            puu_b = b(
                puu_b + geom.e3u[..., jk] * u_native[..., jk]
                * raw_umask[..., jk])
            pvv_b = b(
                pvv_b + geom.e3v[..., jk] * v_native[..., jk]
                * raw_vmask[..., jk])
        wet_u = (hu0 > 0.0).astype(eta_now.dtype)
        wet_v = (hv0 > 0.0).astype(eta_now.dtype)
        puu_b = b(puu_b * geom.r1_hu) * wet_u
        pvv_b = b(pvv_b * geom.r1_hv) * wet_v
    else:
        puu_b = jnp.asarray(
            barotropic_velocity_override[0], dtype=eta_now.dtype)[:, 1:]
        pvv_b = jnp.asarray(
            barotropic_velocity_override[1], dtype=eta_now.dtype)[1:, :]
    target_u = b(un_adv[:, 1:] * geom.r1_hu)
    target_v = b(vn_adv[1:, :] * geom.r1_hv)
    corrected_u_native = b(
        b(u_native + target_u[..., None]) - puu_b[..., None]) * raw_umask
    corrected_v_native = b(
        b(v_native + target_v[..., None]) - pvv_b[..., None]) * raw_vmask
    restored_u_native = b(
        b(corrected_u_native - target_u[..., None])
        + puu_b[..., None]) * raw_umask
    restored_v_native = b(
        b(corrected_v_native - target_v[..., None])
        + pvv_b[..., None]) * raw_vmask

    def u_layout(native):
        return jnp.concatenate([native[:, -1:, :], native], axis=1)

    def v_layout(native):
        return jnp.concatenate([jnp.zeros_like(native[:1]), native], axis=0)

    return (u_layout(corrected_u_native), v_layout(corrected_v_native),
            u_layout(restored_u_native), v_layout(restored_v_native))


def nemo_transport_wzv_divergence_level(
    flux_u, flux_u_west, flux_v, flux_v_south, r1_area_t, live_e3t,
    tmask, *, runoff_mass_flux=None, r1_rho0=None,
):
    """NEMO ``div_hor(np_transport)`` for one tracer level.

    This is the shared, source-associated block executed at
    ``divhor.F90:116-126,140-141``.  ``runoff_mass_flux`` is NEMO ``rnf`` in
    kg m-2 s-1 and is supplied only for the surface level, matching the
    resolved ``ln_rnf_depth=F`` arm at ``sbcrnf.F90:253-260``.  Explicit
    neighbor operands make the same implementation usable both on the global
    card and on a rank-subdomain oracle stencil without inventing a boundary
    condition in the comparison.
    """
    zonal = jax.lax.optimization_barrier(flux_u - flux_u_west)
    meridional = jax.lax.optimization_barrier(flux_v - flux_v_south)
    numerator = jax.lax.optimization_barrier(zonal + meridional)
    transport_div = jax.lax.optimization_barrier(
        numerator * r1_area_t) * tmask
    safe_e3t = jnp.where(tmask > 0.5, live_e3t, 1.0)
    hdiv = jax.lax.optimization_barrier(transport_div / safe_e3t)
    if runoff_mass_flux is not None:
        if r1_rho0 is None:
            r1_rho0 = jax.lax.optimization_barrier(
                jnp.asarray(1.0, dtype=live_e3t.dtype)
                / jnp.asarray(constants.rho_ocean_nemo, dtype=live_e3t.dtype))
        runoff_div = jax.lax.optimization_barrier(
            jax.lax.optimization_barrier(runoff_mass_flux * r1_rho0)
            / safe_e3t)
        hdiv = jax.lax.optimization_barrier(hdiv - runoff_div)
    return jax.lax.optimization_barrier(live_e3t * hdiv) * tmask


def nemo_qco_wzv_recurrence(
    flux_div, e3t0, r3_before, r3_after, tmask, dt, stored_r3_ratios=False,
):
    """NEMO QCO bottom-up W recurrence (``sshwzv.F90:330-336``)."""
    r3_delta = jax.lax.optimization_barrier(r3_after - r3_before)
    r1_dt = jax.lax.optimization_barrier(
        jnp.asarray(1.0, dtype=flux_div.dtype) / dt)
    stretch_rate = jax.lax.optimization_barrier(
        (r1_dt * e3t0) * r3_delta[..., None])
    if stored_r3_ratios:
        # r1_Dt*e3t_3d*(r3t(Kaa)-r3t(Kbb)) is rounded before the add
        # (sshwzv.f90:297-298); the barrier alone lets XLA contract it.
        stretch_rate = nemo_source_round(stretch_rate)
    carry = jnp.zeros_like(r3_before)
    levels = [None] * flux_div.shape[-1]
    for jk in range(flux_div.shape[-1] - 1, -1, -1):
        bracket = jax.lax.optimization_barrier(
            flux_div[..., jk] + stretch_rate[..., jk])
        carry = jax.lax.optimization_barrier(
            carry - bracket * tmask[..., jk])
        levels[jk] = carry
    return jnp.stack(levels + [jnp.zeros_like(carry)], axis=-1)


# The after-SSH forms NEMO's first ``wzv`` call can be handed.  One tuple, read
# by the model's own raise, by the carried-slot predicate below and by every
# card test and measurement arm -- a census computed from a re-derived
# condition instead of this one is how a gate came to disagree with the code it
# gated (operator note AR finding 2).
NEMO_FIRST_WZV_AFTER_SSH_FORMS = (
    "rk3_extrapolated",
    "rk3_extrapolated_carried",
    "leapfrog_continuity",
)


def nemo_rk3_after_ssh_is_carried(config) -> bool:
    """Does this card CARRY NEMO's ``ssha`` after-SSH slot across steps?

    True only for a card that both reaches NEMO's own first ``wzv`` call and
    states the carried RK3 form.  The step writes the slot exactly when this
    is true and the ``wzv`` call reads it exactly when this is true, so the
    two can never disagree.
    """
    return (getattr(config, "zad_qco_evaluation", "generic") == "nemo_literal"
            and getattr(config, "nemo_first_wzv_after_ssh", "")
            == "rk3_extrapolated_carried")


def _carried_rk3_after_ssh(state):
    """The carried ``ssha`` array, or ``None`` when the step has no previous
    one (NEMO's ``rst_read_ssh`` fallback, restart.F90:370)."""
    slot = getattr(state, "eta_rk3_after", None)
    if slot is None:
        return None
    return getattr(slot, "data", slot)


def nemo_stage_ratio(kmm, before, after):
    """NEMO's stored thickness ratio at N+1/3 (``kmm`` 1) or N+1/2 (2).

    ``r2_3 * r3(Kbb) + r1_3 * r3a`` (stprk3_stg.f90:171-173, :218) and
    ``r1_2 * ( r3(Kbb) + r3a )`` (:215-217, :239): each product and sum
    rounded once, in the written order.
    """
    sr = nemo_source_round
    if kmm == 1:
        return sr(sr((2.0 / 3.0) * before) + sr((1.0 / 3.0) * after))
    if kmm == 2:
        return sr(0.5 * sr(before + after))
    raise ValueError(f"stage ratio level must be 1 or 2, got {kmm!r}")


def nemo_qco_wzv_operands(
    eta_now, eta_before, u, v, grid, z_coord, u_mask_3d, v_mask_3d,
    mask_3d, dt, freshwater_eta_tendency=None, eta_after_override=None,
    transport_after_override=None, barotropic_velocity_override=None,
    volume_transport_override=None, runoff_mass_flux=None,
    after_ssh_form="", eta_after_carried=None, fold_exchange_ratios=False,
    stored_r3_ratios=False, half_step_after_ratio=False, stored_kmm_level=0,
    stage_after_level=0,
):
    """Coupled QCO ``ww`` + live Kmm face thickness for either WZV call.

    Transcribes the active DINO QCO path at ``sshwzv.F90:111-128`` and
    ``:218-227``.  Without ``eta_after_override``, the horizontal transports
    and Kaa SSH prediction use the same live Kmm ``e3u/e3v`` returned to
    dynzad (call 1).  With an override, the same source-ordered second hdiv is
    paired inseparably with the actual barotropic Kaa SSH (call 2).  For call
    2, ``transport_after_override=(un_adv, vn_adv)`` also performs NEMO's
    in-place Kmm velocity rewrite at ``dynspg_ts.F90:1170-1174`` before the
    second divergence. Splitting either pair is deliberately unsupported:
    rounds 39 and 42 measured both corresponding half-states as worsening
    planted violations.
    """
    if not isinstance(z_coord, OceanPartialCellCoordinate):
        raise ValueError(
            "zad_qco_evaluation='nemo_literal' requires an "
            "OceanPartialCellCoordinate carrying the raw NEMO QCO mesh")
    nlev = u.shape[-1]
    # NEMO's own mesh when the card carries it (DINO/GYRE: byte-identical to
    # the raw statement this replaced), otherwise the identical operands
    # rebuilt from the card's grid + reference ladder -- so LOCK_EXCHANGE,
    # OVERFLOW and ORCA1 can select this arm by config like every other card.
    ops = nemo_qco_resolved_mesh_operands(
        z_coord, grid, u_mask_3d, v_mask_3d, eta_now.dtype, nlev)
    e3t0, area_t = ops.e3t_0, ops.area_t
    raw_umask, raw_vmask = ops.umask3, ops.vmask3
    _r3uv_kmm = None
    if stored_kmm_level:
        # RK3 stages 2/3: Kmm's r3u/r3v are the ratios STORED by the previous
        # stage, r2_3*r3u(Kbb) + r1_3*r3ua (N+1/3) or r1_2*(r3u(Kbb) + r3ua)
        # (N+1/2), stprk3_stg.f90:172-173 / :216-217 -- not the ratio of the
        # interpolated stage sea level (last place on rare faces).
        if eta_after_override is None or not stored_r3_ratios:
            raise ValueError("stored_kmm_level needs eta_after_override and "
                             "stored_r3_ratios")
        _t0 = jnp.asarray(mask_3d, dtype=eta_now.dtype)[..., 0]
        _gb, _ga = (nemo_qco_live_face_geometry_from_operands(
            jnp.asarray(e, dtype=eta_now.dtype), ops.e3u_0, ops.e3v_0,
            raw_umask, raw_vmask, ops.hu_0, ops.hv_0, area_t, ops.area_u,
            ops.area_v, grid=grid,
            fold_exchange_ratios=fold_exchange_ratios)
            for e in (eta_before, jnp.asarray(eta_after_override, dtype=eta_now.dtype) * _t0))
        _r3uv_kmm = (nemo_stage_ratio(stored_kmm_level, _gb.r3u, _ga.r3u),
                     nemo_stage_ratio(stored_kmm_level, _gb.r3v, _ga.r3v))
    live_u_raw, live_v_raw = nemo_qco_live_face_geometry_from_operands(
        eta_now, ops.e3u_0, ops.e3v_0, raw_umask, raw_vmask,
        ops.hu_0, ops.hv_0, area_t, ops.area_u, ops.area_v,
        r3_native=_r3uv_kmm, grid=grid,
        fold_exchange_ratios=fold_exchange_ratios)[:2]

    if volume_transport_override is not None:
        if transport_after_override is not None:
            raise ValueError(
                "volume_transport_override and transport_after_override "
                "are mutually exclusive WZV input forms")
        volume_u = jnp.asarray(
            volume_transport_override[0], dtype=eta_now.dtype)[:, 1:, :]
        volume_v = jnp.asarray(
            volume_transport_override[1], dtype=eta_now.dtype)[1:, :, :]
    elif transport_after_override is not None:
        if eta_after_override is None:
            raise ValueError(
                "transport_after_override is a WZV call-2 operand and "
                "requires eta_after_override")
        u, v, _, _ = nemo_qco_kmm_velocity_cycle(
            eta_now, u, v, *transport_after_override, z_coord,
            u_mask_3d, v_mask_3d, grid,
            barotropic_velocity_override=barotropic_velocity_override)

    # NEMO native U/V arrays store the east/north face of each T cell.  Map
    # once to legoESM's redundant west/south face layout for dynzad.
    live_u = jnp.concatenate([live_u_raw[:, -1:, :], live_u_raw], axis=1)
    live_v = jnp.concatenate(
        [jnp.zeros_like(live_v_raw[:1]), live_v_raw], axis=0)

    # divhor.F90:180-184 materializes the two native face fluxes before their
    # differences, then divides by live e3t.  Do not route this through the
    # barotropic column-continuity helper: that helper intentionally collapses
    # e3t*hdiv and loses the divide/multiply boundary required by wzv.
    tmask = jnp.asarray(mask_3d, dtype=eta_now.dtype)
    h0 = jnp.zeros_like(eta_now)
    for jk in range(nlev):
        h0 = jax.lax.optimization_barrier(
            h0 + e3t0[..., jk] * tmask[..., jk])
    h0_safe = jnp.where(h0 > 0.0, h0, 1.0)
    r1_h0 = jax.lax.optimization_barrier(1.0 / h0_safe)
    r3_now = jax.lax.optimization_barrier(eta_now * r1_h0)
    if stored_kmm_level:
        # r3t(Kmm), the same stored blend (stprk3_stg.f90:171 / :215)
        _eta_a = jnp.asarray(eta_after_override, dtype=eta_now.dtype) * tmask[..., 0]
        r3_now = nemo_stage_ratio(stored_kmm_level,
                                  nemo_source_round(eta_before * r1_h0),
                                  nemo_source_round(_eta_a * r1_h0))
    live_t = e3t0 * (1.0 + r3_now[..., None] * tmask) * tmask
    e2u, e1v = ops.e2u, ops.e1v
    r1_area_t = jax.lax.optimization_barrier(1.0 / area_t)
    flux_levels = []
    barotropic_div = jnp.zeros_like(eta_now)
    for jk in range(nlev):
        if volume_transport_override is None:
            flux_u = jax.lax.optimization_barrier(
                jax.lax.optimization_barrier(e2u * live_u_raw[..., jk])
                * u[:, 1:, jk]) * raw_umask[..., jk]
            flux_v = jax.lax.optimization_barrier(
                jax.lax.optimization_barrier(e1v * live_v_raw[..., jk])
                * v[1:, :, jk]) * raw_vmask[..., jk]
        else:
            # traadv.F90:220-226 passes the already materialized pFu/pFv
            # from stprk3_stg.F90:276-278 into wzv(np_transport).  Consume
            # that exact pair; rebuilding it from velocity creates a second,
            # independently rounded transport that NEMO never executes.
            flux_u = volume_u[..., jk]
            flux_v = volume_v[..., jk]
        west = jnp.roll(flux_u, 1, axis=1)
        south = jnp.concatenate(
            [jnp.zeros_like(flux_v[:1]), flux_v[:-1]], axis=0)
        level = nemo_transport_wzv_divergence_level(
            flux_u, west, flux_v, south, r1_area_t, live_t[..., jk],
            tmask[..., jk],
            runoff_mass_flux=(runoff_mass_flux if jk == 0 else None),
        )
        flux_levels.append(level)
        barotropic_div = jax.lax.optimization_barrier(barotropic_div + level)
    flux_div = jnp.stack(flux_levels, axis=-1)

    fw = (jnp.zeros_like(eta_now) if freshwater_eta_tendency is None
          else jnp.asarray(freshwater_eta_tendency, dtype=eta_now.dtype))
    if eta_after_override is None:
        if after_ssh_form == "rk3_extrapolated":
            # NEMO's RK3 program does NOT predict the "after" SSH from
            # continuity before the first wzv call.  It reuses the LINEAR
            # EXTRAPOLATION the previous step left in the after slot,
            # ``ssh(:,:,Naa) = 2*ssh(:,:,Nbb) - ssh(:,:,Naa)``
            # (stprk3.F90:217 of NEMO's RAW SOURCE tree, src/OCE -- not the
            # preprocessed build, whose line numbers the receipts cite;
            # commented there "linear extrapolation of
            # ssh to compute ww at the beginning of the next time-step"),
            # which ``stp_2D`` turns into
            # ``r3t(:,:,Kaa) = ssh(:,:,Kaa) * r1_ht_0`` (stp2d.F90:149-153,
            # raw source) immediately before ``CALL wzv`` (stp2d.F90:155, raw
            # source; the compiled build's own lines are in the receipt).  In
            # this array
            # convention that guess is ``2*eta_now - eta_before``; at the
            # first step the extrapolation has never run, ``eta_before`` is
            # ``eta_now``, and the scale-factor term is exactly zero -- which
            # is what NEMO's own recorded ``ww`` shows on the VORTEX
            # vector-invariant card.
            # NEMO's extrapolation is arithmetic on two heights and carries
            # NO freshwater term: stprk3.F90:217 (raw) is the whole one.  The
            # leapfrog branch below folds emp in because ``ssh_nxt`` does.
            eta_after = jax.lax.optimization_barrier(
                2.0 * eta_now - eta_before)
        elif after_ssh_form == "rk3_extrapolated_carried":
            # The SAME NEMO statement as above, but reading the slot the
            # PREVIOUS step actually left rather than falling back to the
            # step-entry height.  NEMO writes that slot at the end of every
            # step, after the Nbb<==>Naa rotation:
            #   ssh(:,:,Naa) = 2*ssh(:,:,Nbb) - ssh(:,:,Naa)
            # (stprk3.F90:225 == 2*end-of-step - step-entry), carries it in
            # its own restart file as 'ssha' (restart.F90:184), and reads it
            # back here through r3t(:,:,Kaa) (stp2d.F90:149 -> :153).
            # ``None`` is NEMO's own no-previous-step case: rst_read_ssh sets
            # ssh(:,:,Kaa) = ssh(:,:,Kbb) when the archive carries no 'ssha'
            # (restart.F90:370, "no ssh variation in ww computation"), and a
            # from-rest run initialises all three slots from the user state.
            eta_after = jax.lax.optimization_barrier(
                eta_now if eta_after_carried is None
                else jnp.asarray(eta_after_carried, dtype=eta_now.dtype))
        elif after_ssh_form == "leapfrog_continuity":
            # NEMO's modified-leapfrog program fills the after slot from the
            # barotropic continuity in ``ssh_nxt`` BEFORE ``wzv_MLF`` reads
            # ``r3t(:,:,Kaa)`` (sshwzv.F90:205-209), so there the prediction
            # IS the statement.  DINO's round 39 measured this pair.
            eta_after = jax.lax.optimization_barrier(
                eta_before - jax.lax.optimization_barrier(dt * barotropic_div))
            eta_after = jax.lax.optimization_barrier(
                eta_after + jax.lax.optimization_barrier(dt * fw))
        else:
            raise ValueError(
                "nemo_first_wzv_after_ssh must be one of "
                f"{list(NEMO_FIRST_WZV_AFTER_SSH_FORMS)} -- it names the "
                "NEMO time-stepping scheme whose after-SSH slot this call "
                "reads, and a card that resolves this branch states it "
                f"rather than having it inferred; got {after_ssh_form!r}")
        eta_after = eta_after * tmask[..., 0]
    else:
        eta_after = jax.lax.optimization_barrier(
            jnp.asarray(eta_after_override, dtype=eta_now.dtype)) * tmask[..., 0]
    r3_after = jax.lax.optimization_barrier(eta_after * r1_h0)
    r3_before = jax.lax.optimization_barrier(eta_before * r1_h0)
    if stored_r3_ratios:
        # r3t(Kaa)/r3t(Kbb) are stored arrays (stp2d.f90:152, domqco.f90:257);
        # without this XLA computes (eta_after - eta_before)*r1_h0 instead.
        r3_after = nemo_source_round(r3_after)
        r3_before = nemo_source_round(r3_before)
    if half_step_after_ratio:
        # stage 2: r3t(Kaa) = r1_2*(r3t(Kbb) + r3ta), stored
        # (stprk3_stg.f90:221); the caller passes rDt = rn_Dt/2.
        if not stored_r3_ratios:
            raise ValueError("half_step_after_ratio needs stored_r3_ratios")
        r3_after = nemo_source_round(0.5 * (r3_before + r3_after))
    if stage_after_level:
        # RK3 stage 1/2: r3t(Kaa) is the stored blend of the stored r3t(Kbb)
        # and r3ta (stprk3_stg.f90:177, :221); the caller passes that stage's
        # rDt (:134, :188).  Real-equal to the N+1 ratio over rn_Dt.
        r3_before = nemo_source_round(r3_before)
        r3_after = nemo_stage_ratio(
            stage_after_level, r3_before, nemo_source_round(r3_after))
    ww = nemo_qco_wzv_recurrence(
        flux_div, e3t0, r3_before, r3_after, tmask, dt,
        stored_r3_ratios=stored_r3_ratios)
    return ww, live_u, live_v


# Compatibility name for the already-certified call-1/ZAD consumer and its
# committed probes.  New callers should use the operation's call-neutral name.
_nemo_qco_zad_operands = nemo_qco_wzv_operands


def hollingsworth_kinetic_energy(u, v, grid):
    """NEMO nkeg_HW kinetic energy at T-points (dynkeg.F90, nn_dynkeg=1).

    u: (n_lat, n_lon+1, nlev); v: (n_lat+1, n_lon, nlev). Tripole-fold aware.
    """
    # u shape (n_lat, n_lon+1, nlev) — u(i-1,j) = u[:, :-1, :], u(i,j) = u[:, 1:, :]
    u_l = u[:, :-1, :]                                  # (n_lat, n_lon, nlev)
    u_r = u[:, 1:, :]
    # j±1 with Neumann (edge) BC at south/north walls
    u_l_jm1 = jnp.concatenate([u_l[:1], u_l[:-1]], axis=0)
    u_l_jp1 = jnp.concatenate([u_l[1:], u_l[-1:]], axis=0)
    u_r_jm1 = jnp.concatenate([u_r[:1], u_r[:-1]], axis=0)
    u_r_jp1 = jnp.concatenate([u_r[1:], u_r[-1:]], axis=0)
    # Tripole: the row above the top row is the u-sign-flipped fold
    # partner (NEMO lbc_lnk 'U',-1), not a repeat of the top row.
    _nmask_hw = north_fold_mask(grid)
    if fold_is_local(grid) or _nmask_hw is not None:
        _f = grid.fold
        _u_ghost = fold_row(
            fold_ghost_source_T(u, _f), fold_perm_u(_f),
            _f.vector_sign_u, _f.perm_T.shape[0])      # (1, n_lon+1, nlev)
        _u_jp1 = apply_north_fold(
            jnp.concatenate([u[1:], u[-1:]], axis=0), _u_ghost, grid,
            north_mask=_nmask_hw)
        u_l_jp1 = _u_jp1[:, :-1, :]
        u_r_jp1 = _u_jp1[:, 1:, :]
    # v shape (n_lat+1, n_lon, nlev) — v(i,j-1) = v[:-1, :, :], v(i,j) = v[1:, :, :]
    v_s = v[:-1, :, :]                                  # (n_lat, n_lon, nlev)
    v_n = v[1:, :, :]
    # i±1 periodic in longitude (jnp.roll matches existing convention)
    v_s_im1 = jnp.roll(v_s, shift=+1, axis=1)
    v_s_ip1 = jnp.roll(v_s, shift=-1, axis=1)
    v_n_im1 = jnp.roll(v_n, shift=+1, axis=1)
    v_n_ip1 = jnp.roll(v_n, shift=-1, axis=1)
    zu = 8.0 * (u_l ** 2 + u_r ** 2) \
         + (u_l_jm1 + u_l_jp1) ** 2 \
         + (u_r_jm1 + u_r_jp1) ** 2
    zv = 8.0 * (v_s ** 2 + v_n ** 2) \
         + (v_s_im1 + v_s_ip1) ** 2 \
         + (v_n_im1 + v_n_ip1) ** 2
    return (zu + zv) / 48.0


def _nemo_qco_gdept_z0(t_depth, stretch, eta):
    """NEMO ``gdept_z0 = gdept_0*(1+r3t) - ssh`` source association.

    ``domzgr_substitute.h90:139,145`` expands this as two statements, so the
    multiply is a rounded fp64 value before the subtraction reads it.  The
    oracle cannot fuse them: ``arch/arch-conda-scalarmath.fcm`` passes no
    ``-march``, ``-mfma``, ``-mavx2`` or ``-ffast-math``, and the scalar-math
    GYRE binary contains zero ``vfmadd``/``vfmsub``/``vfnmadd``/``vfnmsub``
    instructions in its 1868261 disassembled instructions.  XLA, by contrast,
    will contract ``a*b - c`` into one fused multiply-subtract and change the
    low bit; ``test_nemo_qco_gdept_z0_oracle_bit_pattern`` pins the two
    outcomes (0x404E5DBFCAF8A971 here, 0x404E5DBFCAF8A972 fused).
    """
    return nemo_source_round(
        nemo_source_round(t_depth * stretch) - eta[..., jnp.newaxis])


def _bc_ke_and_pressure_gradients(
    u, v, p_prime_filled, rho_prime, grid, config, z_coord,
    eta_safe, H_bathy, g_val, mask, legacy_hpg_algebraic=False,
    nemo_hpg_rhd=None, nemo_stage_r3t_stretch=None,
):
    """Stages 6 / 6-7 / 6b: kinetic-energy gradient (centered, Hollingsworth,
    or WENO), baroclinic pressure gradient (batched with KE), and the
    Adcroft-Campin / SMC03 partial-cell PGF face correction.

    Pure verbatim extraction (Q8). Returns ``(dKE_dx, dp_dx, dKE_dy,
    dp_dy, direct_hpg_u, direct_hpg_v)``.  The final pair is non-``None``
    only for ``nemo_sco``: that operator natively produces acceleration and
    must not be converted to pressure and divided back before Krhs insertion.
    """
    direct_hpg_u = direct_hpg_v = None
    # --- 6. Kinetic energy gradient (from TOTAL velocity, #160) ---
    # MOM6-style: KE from total u, not perturbation u'. The depth-mean
    # contribution enters F_slow for the barotropic solver; the
    # perturbation is applied to 3D velocity in the step function.
    #
    # WENO K-term (Silvestri et al. 2024 Eq. 33): the substitution
    # ``<δ_i u²>_i ↦ {δ_i u²; <u>_i}_i`` applies ONLY to the matching-
    # direction component of the KE gradient.  For ∂K/∂x at u-faces:
    #   - u² part: WENO upwind reconstruction of cell-centered δ_i u²
    #     (small magnitude, smooth) back to u-faces with <u>_i smoothness
    #   - v² part: stays centered (the cross-direction term).
    # Symmetrically for ∂K/∂y at v-faces.  Reconstructing cell-centered
    # *differences* (small) is fundamentally less dissipative than
    # reconstructing u² (large): keeps WENO weights closer to optimal
    # in smooth regions, matching paper's design intent.
    _mom_adv = config.momentum_advection
    n_lat_g, n_lon_g, nlev_g = p_prime_filled.shape
    if _mom_adv in ("weno5", "weno7", "weno9"):
        # u² at faces and cell-centered fields needed by Eq. 33.
        u_sq_face = u ** 2                                  # (n_lat, n_lon+1, nlev)
        v_sq_face = v ** 2                                  # (n_lat+1, n_lon, nlev)
        # δ_i u² at cell j = u²[face j+1] - u²[face j]      (small in smooth regions)
        delta_u_sq_cell = u_sq_face[:, 1:, :] - u_sq_face[:, :-1, :]   # (n_lat, n_lon, nlev)
        # δ_j v² at cell i = v²[face i+1] - v²[face i]
        delta_v_sq_cell = v_sq_face[1:, :, :] - v_sq_face[:-1, :, :]   # (n_lat, n_lon, nlev)
        # <u>_i, <v>_j at cells (smoothness fields per Eq. 41-42).
        u_avg_cell = 0.5 * (u[:, :-1, :] + u[:, 1:, :])               # (n_lat, n_lon, nlev)
        v_avg_cell = 0.5 * (v[:-1, :, :] + v[1:, :, :])               # (n_lat, n_lon, nlev)
        # <u²>_i, <v²>_j at cells (centered, used for cross terms in K).
        u_sq_cell_centered = 0.5 * (u_sq_face[:, :-1, :] + u_sq_face[:, 1:, :])
        v_sq_cell_centered = 0.5 * (v_sq_face[:-1, :, :] + v_sq_face[1:, :, :])

        # Fill land cells before WENO stencils so masked zeros don't
        # create false discontinuities near walls (Neumann extrapolation).
        delta_u_sq_cell = neumann_fill_cgrid(delta_u_sq_cell, mask, grid=grid)
        u_avg_cell = neumann_fill_cgrid(u_avg_cell, mask, grid=grid)
        delta_v_sq_cell = neumann_fill_cgrid(delta_v_sq_cell, mask, grid=grid)
        v_avg_cell = neumann_fill_cgrid(v_avg_cell, mask, grid=grid)

        # Faithful Oceananigans FV-WENO: feed the cell-centred δu²/δv² grid
        # values DIRECTLY to the finite-volume WENO reconstruction
        # (convert_to_cellavg=False).  Oceananigans (a finite-volume code)
        # reconstructs the grid values directly with the same Balsara-Shu FV
        # coefficients and has NO point->cellavg pre-filter.  legoESM's
        # point_to_cellavg is a mild grid-scale low-pass (Nyquist gain ~0.79)
        # that pre-smooths the field, so the WENO smoothness indicators see a
        # smoother field and keep near-optimal weights — suppressing the
        # nonlinear ENO dissipation at the grid scale.  Removing it restores the
        # standard, more-dissipative FV-WENO operator (verified on the 2Δx mode).
        # WENO upwind of δ_i u² to u-faces (gradient times dx_u_at_face).
        delta_u_sq_at_uface = _weno_cell_to_uface(
            delta_u_sq_cell, u_avg_cell, u, order=5,
            convert_to_cellavg=False)                       # (n_lat, n_lon+1, nlev)
        # WENO upwind of δ_j v² to v-faces.
        delta_v_sq_at_vface = _weno_cell_to_vface(
            delta_v_sq_cell, v_avg_cell, v, order=5,
            convert_to_cellavg=False)                       # (n_lat+1, n_lon, nlev)

        # Convert "δ across one cell" → "gradient at face" by dividing
        # by dx_u (cell width at u-face latitude) and dy_v (distance
        # between adjacent cell-centre latitudes at the v-face row).
        if is_tripolar(grid):
            # Tripolar: full 2D metrics.
            dx_u_at_face = grid.dx_u[:, :, jnp.newaxis]      # (n_lat, n_lon+1, 1)
            dy_v = grid.dy_v[1, 0]                            # scalar (interior row)
        else:
            # Regular or Mercator: variable-dy safe.
            R = grid.radius
            dx_u_at_face = (R * grid.dlon * grid.cos_lat)[:, jnp.newaxis, jnp.newaxis]  # (n_lat,1,1)
            dy_h_arr = grid.dy * 0.5                                          # (n_lat,)
            dy_v_int = 0.5 * (dy_h_arr[1:] + dy_h_arr[:-1])                    # (n_lat-1,)
            dy_v = jnp.pad(dy_v_int, (1, 1), mode='edge')[:, jnp.newaxis, jnp.newaxis]  # (n_lat+1,1,1)
        # Gradient of <u²>_i at u-face (WENO upwind version).
        dKE_u2_dx_at_uface = 0.5 * delta_u_sq_at_uface / dx_u_at_face
        # Gradient of <v²>_j at v-face (WENO upwind version).
        dKE_v2_dy_at_vface = 0.5 * delta_v_sq_at_vface / dy_v

        # Centered cross terms (v² for x-gradient, u² for y-gradient)
        # batched with pressure gradient: stack each cross-term with
        # p_prime_filled along trailing axis, fold into level dim, and
        # call each gradient operator once.  4 calls → 2.
        _vp_x_stack = jnp.stack([v_sq_cell_centered, p_prime_filled], axis=-1)
        _vp_x_flat = _vp_x_stack.reshape(n_lat_g, n_lon_g, nlev_g * 2)
        _dvp_dx_flat = gradient_x_cgrid(_vp_x_flat, grid)   # (n_lat, n_lon+1, nlev*2)
        _dvp_dx = _dvp_dx_flat.reshape(
            _dvp_dx_flat.shape[0], _dvp_dx_flat.shape[1], nlev_g, 2,
        )
        dvsq_dx = _dvp_dx[..., 0]                           # (n_lat, n_lon+1, nlev)
        dp_dx = _dvp_dx[..., 1]                              # (n_lat, n_lon+1, nlev)

        _up_y_stack = jnp.stack([u_sq_cell_centered, p_prime_filled], axis=-1)
        _up_y_flat = _up_y_stack.reshape(n_lat_g, n_lon_g, nlev_g * 2)
        _dup_dy_flat = gradient_y_cgrid(_up_y_flat, grid)    # (n_lat+1, n_lon, nlev*2)
        _dup_dy = _dup_dy_flat.reshape(
            _dup_dy_flat.shape[0], _dup_dy_flat.shape[1], nlev_g, 2,
        )
        dusq_dy = _dup_dy[..., 0]                            # (n_lat+1, n_lon, nlev)
        dp_dy = _dup_dy[..., 1]                               # (n_lat+1, n_lon, nlev)

        # Assemble: K_u = 0.5 * (WENO_upwind ∂_x <u²>_i + centered ∂_x <v²>_j)
        dKE_dx = dKE_u2_dx_at_uface + 0.5 * dvsq_dx
        # K_v = 0.5 * (centered ∂_y <u²>_i + WENO_upwind ∂_y <v²>_j)
        dKE_dy = 0.5 * dusq_dy + dKE_v2_dy_at_vface
    else:
        # --- 6/7. KE + pressure gradients (batched) ---
        #
        # The KE form is selected by ``config.ke_gradient_scheme``:
        #
        # ``"centered"`` (default, legacy):
        #   KE = 0.5 * ((<u>_i)² + (<v>_j)²)
        #   Standard C-grid centered KE. Has the Hollingsworth-Kallberg
        #   instability over stratified flow on sloping bathymetry.
        #
        # ``"hollingsworth"`` (NEMO ``nkeg_HW``, Hollingsworth-Kållberg-
        # Renner 1983 / Arakawa-Hsu 1990):
        #   K(i,j) = ( zu + zv ) / 48
        #     zu = 8*(u(i-1,j)² + u(i,j)²)
        #        + (u(i-1,j-1)+u(i-1,j+1))²
        #        + (u(i,  j-1)+u(i,  j+1))²
        #     zv = 8*(v(i,j-1)² + v(i,j)²)
        #        + (v(i-1,j-1)+v(i+1,j-1))²
        #        + (v(i-1,j)  +v(i+1,j))²
        #   3-row stencil widens the K computation, removing spurious
        #   vortex stretching from the geopotential coordinate's KE
        #   gradient near sloping bathymetry. Required for stable
        #   stratified flow on Mercator grids over realistic topography.
        if config.ke_gradient_scheme == "hollingsworth":
            KE = hollingsworth_kinetic_energy(u, v, grid)
        elif config.ke_gradient_scheme == "centered":
            u_cell = 0.5 * (u[:, :-1, :] + u[:, 1:, :])
            v_cell = 0.5 * (v[:-1, :, :] + v[1:, :, :])
            KE = 0.5 * (u_cell ** 2 + v_cell ** 2)
        elif config.ke_gradient_scheme == "c2":
            # NEMO nkeg_C2 (nn_dynkeg=0), the GYRE default. dynkeg.F90:
            #   zu = u(i-1,j)² + u(i,j)² ; zv = v(i,j-1)² + v(i,j)²
            #   zhke(T) = 0.25 * (zu + zv)
            # MEAN-of-squares of the surrounding faces (vs "centered"'s
            # square-of-mean).  Preserve NEMO's three stored statements:
            # separately round the U pair and V pair before adding them
            # (compiled GYRE dynkeg.f90:121-125).
            # u(i-1,j)=u[:, :-1], u(i,j)=u[:, 1:]; v(i,j-1)=v[:-1], v(i,j)=v[1:].
            KE = nemo_c2_kinetic_energy(u, v)
            # Keep the statement-level implementation in the named helper so
            # its stored NEMO-derived regression vector can exercise it
            # directly.  These lines intentionally retain the established
            # source-line positions cited by the mechanically audited receipt;
            # moving unrelated receipt anchors would obscure the one changed
            # association that this round is meant to test.
        else:
            raise ValueError(
                f"Unknown ke_gradient_scheme: {config.ke_gradient_scheme!r}. "
                f"Must be 'centered', 'c2', or 'hollingsworth'."
            )
        _Kp_stack = jnp.stack([KE, p_prime_filled], axis=-1)
        _Kp_flat = _Kp_stack.reshape(n_lat_g, n_lon_g, nlev_g * 2)
        _dKp_dx_flat = gradient_x_cgrid(_Kp_flat, grid)  # (n_lat, n_lon+1, nlev*2)
        _dKp_dy_flat = gradient_y_cgrid(_Kp_flat, grid)  # (n_lat+1, n_lon, nlev*2)
        _dKp_dx = _dKp_dx_flat.reshape(
            _dKp_dx_flat.shape[0], _dKp_dx_flat.shape[1], nlev_g, 2,
        )
        _dKp_dy = _dKp_dy_flat.reshape(
            _dKp_dy_flat.shape[0], _dKp_dy_flat.shape[1], nlev_g, 2,
        )
        dKE_dx = _dKp_dx[..., 0]
        dp_dx = _dKp_dx[..., 1]
        dKE_dy = _dKp_dy[..., 0]
        dp_dy = _dKp_dy[..., 1]

    # --- 6b. Adcroft-Campin partial-cell PGF face correction ---
    # When using OceanPartialCellCoordinate, the partial bottom cells
    # at one column are at a shallower geometric depth than the same
    # level k at a deeper-bathymetry neighbour.  The standard
    # gradient_*_cgrid compares pressures at different depths,
    # producing a residual PGF error that drives spurious flow.
    #
    # Adcroft & Campin (2004) shift each cell's pressure to a common
    # face-reference depth (the shallower of the two centroids) before
    # differencing.  Implemented here as an additive correction to
    # dp_dx, dp_dy.  For pure z\\* coord (legacy adcroft), all centroids align
    # within a column so the correction is identically zero — bit-exact
    # backwards-compat preserved; ``pgf_scheme="smc03"`` instead applies the
    # density-Jacobian PGF and ``pgf_scheme="nemo_sco"`` the NEMO dynhpg
    # hpg_sco transcription (elif branches below).  ``pgf_scheme`` is validated
    # against {"adcroft","smc03","nemo_sco"} at model construction
    # (_validate_config).
    if isinstance(z_coord, OceanPartialCellCoordinate):
        pgf_scheme = getattr(config, "pgf_scheme", "adcroft")
        if pgf_scheme == "smc03":
            # Replace (centered-diff p_prime gradient) + (Adcroft face
            # correction) with the density-Jacobian PGF evaluated at a
            # smooth-in-k face-reference depth.  Same ``rho_prime`` and
            # eta=0 reference as the Adcroft path, so AD pytree shape
            # is unchanged.
            dp_dx_smc = density_jacobian_pgf_smc03_x(
                rho_prime, z_coord.h_partial, z_coord.is_active,
                grid, g_val,
            )
            dp_dy_smc = density_jacobian_pgf_smc03_y(
                rho_prime, z_coord.h_partial, z_coord.is_active,
                grid, g_val,
            )
            # Match dtype to the existing dp_dx/dp_dy (which inherit
            # from p_prime — float32 in the standard config).
            dp_dx = dp_dx_smc.astype(dp_dx.dtype)
            dp_dy = dp_dy_smc.astype(dp_dy.dtype)
        elif pgf_scheme == "nemo_sco":
            # NEMO ``hpg_sco`` (NEMO 5.0.2 dynhpg.F90:340-390; selected by
            # ln_hpg_sco through dynhpg.F90:117-123, distinct from hpg_djc)
            # transcribed for the full-step staircase under qco.
            # Conventions: depth positive DOWN, ``p' = +g·∫ρ' dz``; the u-trend
            # applied downstream is ``-(1/ρ0)·dp_dx`` (KE_PGF assembly), so
            # NEMO's trend = zhpi + zuap maps to
            #   dp_dx = δ_i[(1+r3t)·p'] − (g/2)·(ρ'_W+ρ'_E)·δ_i[gdept_z0]
            # (each δ carries the metric 1/e1u via gradient_*_cgrid):
            #   * zhpi (dynhpg.F90:345-347, 370-375): the along-level integral
            #     uses the qco-stretched ``e3w = E3w_0·(1+r3t)`` (domzgr_
            #     substitute.h90:131).  r3t is depth-independent per column, so
            #     the stretched integral is EXACTLY ``(1+r3t)·p'`` with ``p'``
            #     the η=0 nemo_trapezoid recurrence computed upstream.
            #   * zuap (dynhpg.F90:352-355, 377-380): the s-coordinate slope
            #     correction ``+g/2·(rhd_W+rhd_E)·δ[gdept_z0]/e1u`` with
            #     ``gdept_z0 = gdept_0·(1+r3t) − ssh`` (domzgr_substitute.h90:
            #     139,145) and ``r3t = ssh/ht_0`` (domqco.F90:160), ht_0 the
            #     staircase column depth.  Sign: the −(g/2)(…)δ[gdept_z0] here
            #     becomes +zuap after the −1/ρ0 (NEMO rhd = ρ'/ρ0).
            # Both terms vanish IDENTICALLY at η=0 (stretch ≡ 1, δ[gdept_z0] ≡
            # δ of a 1-D ladder ≡ 0), so the staircase rest state is untouched.
            # For uniform ρ' + tilted η the two terms telescope (e3w(1)=
            # 2·gdept(1), e3w(k)=gdept(k)−gdept(k−1) ⇒ ½e3w(1)+Σe3w = gdept(k))
            # to the exact −g·(ρ'/ρ0)·∂η/∂x at EVERY wet face of a step of any
            # depth — the discrete topographic form stress the η=0 gradient
            # alone cannot transmit (issue #1226 wall-face sign flip).
            if getattr(config, "pgf_quadrature", "trapezoid") != \
                    "nemo_trapezoid":
                raise ValueError(
                    'pgf_scheme="nemo_sco" requires pgf_quadrature='
                    '"nemo_trapezoid": the zuap/stretch terms telescope '
                    "against the dynhpg trapezoid p' on the SAME gdept "
                    "ladder; the cell_integral midpoint rule would leave an "
                    "O(gdept−z_mid) spurious rest-η PGF at steps.")
            # Same ladder selection as the p' quadrature in
            # _bc_geometry_and_density (exact NEMO gdept_1d when carried).
            if getattr(z_coord, "t_depth_ref", None) is None:
                raise ValueError(
                    'pgf_scheme="nemo_sco" requires an explicit '
                    "t_depth_ref; an arithmetic-midpoint fallback does not "
                    "reproduce NEMO gdept on a stretched external grid"
                )
            t_depth = jnp.asarray(z_coord.t_depth_ref)
            # r3t = ssh/ht_0 with ht_0 = Σ_k e3t_0·tmask (the staircase
            # depth).  Land columns (ht_0 = 0): eta_safe is already masked
            # to 0 there; the floor only guards the division (faces touching
            # land are zeroed by u_mask_3d downstream).
            # domqco.F90:160 multiplies ssh by the reciprocal column depth
            # stored at domain.F90:158.  The helper returns the complete
            # ``1+r3t`` stretch, not r3t itself.
            stretch = (nemo_r3t_stretch(
                z_coord,
                eta_safe,
                H_bathy,
                evaluation="nemo_reciprocal",  # a handed stretch is NEMO's stored stage ratio (stprk3_stg.f90:215)
            ) if nemo_stage_r3t_stretch is None else nemo_stage_r3t_stretch)[..., jnp.newaxis]
            # domzgr_substitute.h90:145 (key_qco): the gdept_z0 operand read
            # by dynhpg is formed as two source statements' operations,
            # ``gdept_0 * (1+r3t) - ssh``.  Materialise the multiply before
            # the subtraction; XLA otherwise reassociates it into a fused
            # multiply-subtract even when the supplied ssh and reference
            # ladder match.  The bit patterns are pinned by
            # test_nemo_qco_gdept_z0_oracle_bit_pattern.
            gdept_z0 = _nemo_qco_gdept_z0(
                t_depth[jnp.newaxis, jnp.newaxis, :], stretch, eta_safe)
            # NEMO's rhd is masked below the seafloor (eosbn2 tmask); wet
            # faces never read those cells, dry faces are masked downstream.
            rho_m = jnp.where(z_coord.is_active, rho_prime,
                              jnp.zeros_like(rho_prime))
            if legacy_hpg_algebraic:
                p_hat = p_prime_filled * stretch
                dp_dx_sco = (
                    gradient_x_cgrid(p_hat, grid)
                    - g_val * interp_cell_to_uface(rho_m)
                    * gradient_x_cgrid(gdept_z0, grid)
                )
                dp_dy_sco = (
                    gradient_y_cgrid(p_hat, grid)
                    - g_val * interp_cell_to_vface(rho_m, grid)
                    * gradient_y_cgrid(gdept_z0, grid)
                )
            else:
                # dynhpg.F90:340-390 evaluates the dimensionless ``rhd``
                # recurrence directly, then stores the resulting acceleration
                # in Krhs.  Preserve that association; the former collapsed
                # pressure-gradient identity magnified roundoff through the
                # long vertical sum on GYRE's rotating stage-2 state.
                rhd = (nemo_hpg_rhd if nemo_hpg_rhd is not None
                       else rho_m / config.rho_0)
                e3w0 = nemo_e3w0_reference(z_coord)
                if e3w0 is None:
                    raise ValueError(
                        'pgf_scheme="nemo_sco" requires the raw NEMO '
                        "nemo_e3w_0 mesh field; midpoint reconstruction on "
                        "domain geometry is forbidden")
                e3w_live = jnp.asarray(e3w0) * stretch
                hpg_u, hpg_v = nemo_hpg_sco_literal_cgrid(
                    rhd, e3w_live, gdept_z0, grid, g_val,
                    fold_north_geometry=bool(
                        config.nemo_hpg_sco_fold_geometry))
                direct_hpg_u, direct_hpg_v = hpg_u, hpg_v
                # This arm has no pressure-gradient intermediate in NEMO:
                # dynhpg writes acceleration straight into Krhs.  A synthetic
                # ``-rho0*hpg`` value left in the graph lets XLA rediscover
                # the algebraic pressure interface and lose the source bit at
                # the consumer even when Python selects ``direct_hpg``.
                dp_dx_sco = jnp.zeros_like(hpg_u)
                dp_dy_sco = jnp.zeros_like(hpg_v)
            dp_dx = dp_dx_sco.astype(dp_dx.dtype)
            dp_dy = dp_dy_sco.astype(dp_dy.dtype)
        elif getattr(config, "pgf_quadrature", "trapezoid") == "trapezoid":
            slope_x, slope_y = slope_pressure_gradient(
                rho_prime, H_bathy, z_coord, mask, grid, g_val)
            dp_dx = dp_dx + slope_x.astype(dp_dx.dtype)
            dp_dy = dp_dy + slope_y.astype(dp_dy.dtype)
        else:
            # Use eta=0 reference for centroid: rho_prime / p_prime above
            # are computed at the J=1, eta=0 reference (line 802 comment).
            # Using live eta here would make the Adcroft correction time-
            # dependent through eta — small effect at rest (eta=0) but
            # breaks the "rest-state machine-zero" claim once eta evolves.
            centroid_depth = compute_centroid_depth(
                jnp.zeros_like(eta_safe), H_bathy, z_coord,
            )
            dp_dx = dp_dx + partial_cell_pgf_correction_x(
                centroid_depth, rho_prime, grid, g_val,
            )
            dp_dy = dp_dy + partial_cell_pgf_correction_y(
                centroid_depth, rho_prime, grid, g_val,
            )
    elif isinstance(z_coord, OceanZStarCoordinate):
        # Pure z-star (terrain-following) PGF.  The raw ``gradient_*_cgrid(p')``
        # differences cells at the SAME reference level k but DIFFERENT physical
        # depth wherever the coordinate compresses over sloping bathymetry
        # (H_bathy < H_max).  Default ("adcroft"): the slope term
        # ``-g rho'_face grad(depth)``, the partner of p' in
        # the discrete energy exchange (0 on a flat floor).  Until 2026-12-27 it
        # was missing (≈1.8 m/s spurious flow from rest over a ridge in the
        # seamount-at-rest check).  ``pgf_scheme="smc03"``
        # generalizes the density-Jacobian PGF (proven exact at rest on partial
        # cells) to z-star: reconstruct ρ(z_physical) per column from the η=0
        # physical thickness ``dz_ref·H_bathy/H_max`` (= ``compute_layer_thickness``
        # at η=0, matching the η=0 reference the rest of the baroclinic path
        # uses) and difference at a common physical depth — which vanishes at
        # rest for a horizontally-uniform-in-z stratification.  All z-star cells
        # are active (no below-seafloor cells).
        if getattr(config, "pgf_scheme", "adcroft") == "nemo_sco":
            # The hpg_sco transcription is defined on the masked/partial-cell
            # staircase (r3t = η/ht_0 with ht_0 the staircase depth, gdept_z0
            # from the fixed gdept ladder).  On the pure z* terrain-following
            # coordinate those geometry identities do not hold — falling
            # through to the raw gradient would silently drop the scheme.
            raise ValueError(
                'pgf_scheme="nemo_sco" requires a partial-cell/masked-zco '
                "coordinate (OceanPartialCellCoordinate); got a pure z* "
                "OceanZStarCoordinate.")
        if getattr(config, "pgf_scheme", "adcroft") == "adcroft":
            slope_x, slope_y = slope_pressure_gradient(
                rho_prime, H_bathy, z_coord, mask, grid, g_val,
                getattr(config, "pgf_quadrature", "trapezoid"))
            dp_dx = dp_dx + slope_x.astype(dp_dx.dtype)
            dp_dy = dp_dy + slope_y.astype(dp_dy.dtype)
        if getattr(config, "pgf_scheme", "adcroft") == "smc03":
            # ``min_water_column_m`` intentionally omitted (mirrors the partial-
            # cell smc03 branch, which uses the unfloored static ``h_partial``):
            # smc03 re-integrates pressure from THIS ``h_zstar`` and discards the
            # upstream dz_ref-based ``p'``, so the centroid + pressure stay self-
            # consistent (the well-balancedness requirement).  The floor only
            # matters at sub-floor wet/dry-margin columns, which are masked out
            # downstream by ``u_mask_3d``.
            h_zstar = compute_layer_thickness(
                jnp.zeros_like(eta_safe), H_bathy, z_coord,
            )
            is_active_zstar = jnp.ones(rho_prime.shape, dtype=bool)
            # ``bottom_slope_2nd_order=True``: z-star divides the column into N
            # compressed cells, so over a tall seamount the bottom cells become
            # very thin and the ONE-SIDED bottom harmonic slope's O(Δz) curvature
            # bias — under a pressure-dependent EOS where ρ(z) is curved even for
            # uniform T,S — is amplified into a spurious rest-state PGF that blows
            # up (the tier-1 z-star Wright-EOS seamount). The 3-point backward
            # slope evaluates dρ/dz AT the bottom centroid (exact for linear AND
            # quadratic ρ), removing the bias. Partial cells keep the default
            # (False) — full-thickness column above the partial bottom, proven
            # path bit-identical.
            dp_dx = density_jacobian_pgf_smc03_x(
                rho_prime, h_zstar, is_active_zstar, grid, g_val,
                bottom_slope_2nd_order=True,
            ).astype(dp_dx.dtype)
            dp_dy = density_jacobian_pgf_smc03_y(
                rho_prime, h_zstar, is_active_zstar, grid, g_val,
                bottom_slope_2nd_order=True,
            ).astype(dp_dy.dtype)

    return dKE_dx, dp_dx, dKE_dy, dp_dy, direct_hpg_u, direct_hpg_v


def _rest_t_depth(z_coord, H_bathy):
    """T-point depth ladder at eta = 0: the reference ladder on partial cells,
    squeezed by ``H_bathy / H_max`` per column on z*."""
    ladder = getattr(z_coord, "t_depth_ref", None)
    ladder = jnp.abs(z_coord.z_full_ref) if ladder is None else jnp.asarray(ladder)
    if isinstance(z_coord, OceanPartialCellCoordinate):
        return ladder
    return ladder * (H_bathy / z_coord.H_max)[..., None]


def slope_pressure_gradient(rho_prime, H_bathy, z_coord, mask, grid, g,
                            quadrature="trapezoid"):
    """``-g rho'_face grad(depth)`` [Pa/m] on the (u, v) faces: turns the gradient
    of ``p'`` along a level into the gradient at constant height, where z* levels
    follow the floor or cells are cut.  The two-cell mean density makes it the
    partner of centred tracer fluxes in the discrete energy exchange.  Depths at
    eta = 0, as ``p'``; 0 on a flat floor."""
    depth = neumann_fill_cgrid(
        _rest_t_depth(z_coord, H_bathy - z_coord.H_max) if quadrature == "nemo_trapezoid"
        else rest_depth_anomaly(H_bathy, z_coord),
        mask, grid=grid)
    g_rho = g * neumann_fill_cgrid(rho_prime, mask, grid=grid)
    return (-interp_cell_to_uface(g_rho) * gradient_x_cgrid(depth, grid),
            -interp_to_v_points(g_rho, grid=grid) * gradient_y_cgrid(depth, grid))


def _nemo_hpg_tendency_from_pressure_or_direct(
    pressure_gradient, rho_0, direct_hpg,
):
    """Keep hpg_sco's source-native acceleration at the Krhs boundary.

    ``dynhpg.F90:340-390`` accumulates ``zhpi + zuap`` directly into the
    momentum RHS.  Multiplying that acceleration by ``-rho0`` merely to fit a
    pressure-gradient interface, then dividing by ``rho0`` at the caller, is
    algebraically neutral but not bitwise.  Other PGF schemes retain their
    historical pressure-gradient route.
    """
    if direct_hpg is not None:
        return direct_hpg
    return -pressure_gradient / rho_0


def _bc_tracer_tendencies(T, S, config, grid, mask, J, z_coord, h_k, face_masks_2d, dt,
                          row_weight=None):
    """Stage 9: horizontal (Laplacian / biharmonic) + explicit vertical tracer
    diffusion for T and S, the lateral part as fluxes between layers of
    thickness ``h_k`` (without it cut cells leaked heat). Returns ``(dT_dt,
    dS_dt, mixing)`` (advection + physics are added by the caller / step
    function); ``mixing``: the first two, None when no diffusion is on."""
    # --- 9. Tracer tendencies (diffusion + physics only) ---
    # Horizontal AND vertical tracer advection are handled in the step()
    # function using barotropic-averaged transport (Hallberg 1997, #102).
    # Vertical velocity w is diagnosed from the barotropic-averaged
    # per-layer divergence, ensuring 3D transport consistency.
    #
    # The tendency here includes only: diffusion and physics.
    # Stack T, S along a trailing tracer axis and fold it into the level
    # axis so the Laplacian runs ONCE on the thicker
    # ``(n_lat, n_lon, nlev*2)`` field — the prior vmap-over-(T,S)
    # pattern issued separate halo pads + 5-point stencils per tracer.
    # Vertical diffusion stays per-tracer because it hard-codes the
    # vertical axis at -1.
    tracer_stack = jnp.stack([T, S], axis=-1)  # (n_lat, n_lon, nlev, 2)
    n_lat_t, n_lon_t, nlev_t, n_tracers = tracer_stack.shape
    tracer_flat = tracer_stack.reshape(n_lat_t, n_lon_t, nlev_t * n_tracers)

    horiz_flat = jnp.zeros_like(tracer_flat)
    if is_active(config.K_h) or is_active(config.K_bih):
        # Flux form, thickness-weighted: div(h_face * mask_face * grad q) / h, so
        # sum(area * h * tendency) telescopes to zero.  The thickness is that of the
        # water: 0 on land and below the sea floor, so the min-rule face thickness, which
        # sees the neighbours across the seam and a band cut, closes every face next to
        # rock.  ``face_masks_2d`` (the state's) add the walls between two wet cells and
        # keep the tripolar fold closed, as for the currents and in the shared core.
        # Budget: in - out - d(storage) = 0 for sum(area * h * T) and sum(area * h * S).
        def _rep(a):  # flat column index is n_tracers * k + tracer
            return a if a.shape[-1] == 1 else jnp.repeat(a, n_tracers, axis=-1)

        _gops = latlon_sw_grid_operators(grid)
        _wet = mask[..., jnp.newaxis] * getattr(z_coord, "is_active", 1.0)
        _h = _rep(h_k * _wet)
        _hf = (min_cell_to_uface(_h), min_cell_to_vface(_h, grid))
        _open = explicit_row_weight(config, grid, dt) if row_weight is None else row_weight
        if _open is not None:       # narrow polar rows mix implicitly after the step
            _hf = (_hf[0] * _open[:, jnp.newaxis, jnp.newaxis], _hf[1])
        _fm, _cm = tuple(m[..., jnp.newaxis] for m in face_masks_2d), _rep(_wet)

        def _lap(q):
            return thickness_weighted_laplacian(q, _gops, _hf, _fm, _h, _cm)

        _lap_tr = _lap(tracer_flat)
        if is_active(config.K_h):
            horiz_flat = horiz_flat + config.K_h * _lap_tr
        if is_active(config.K_bih):
            horiz_flat = horiz_flat - config.K_bih * _lap(_lap_tr)
    horiz_stack = horiz_flat.reshape(n_lat_t, n_lon_t, nlev_t, n_tracers)

    # Vertical tracer diffusion (per-tracer; axis -1 of ``tr`` is nlev).
    # Always applied regardless of physics pipeline state — the physics
    # pipeline's vertical_mixing module is a separate concept (e.g.,
    # KPP).  Baseline K_v diffusion should always be active when K_v > 0.
    # (Fixes #150.)
    #
    # Skipped when ``implicit_vertical_mixing`` is enabled — the
    # K_v floor is folded into the implicit K profile in the model step.
    if (is_active(config.K_v) and nlev_t >= 2
            and not getattr(config, "implicit_vertical_mixing", False)):
        jac_v = jnp.maximum(J[..., jnp.newaxis], 1e-10)  # (n_lat, n_lon, 1)
        dz_actual_loc = z_coord.dz_ref * jac_v           # (n_lat, n_lon, nlev)

        def _vdiff(tr):
            dtr_dz_half = (tr[..., :-1] - tr[..., 1:]) / (
                z_coord.dz_half_ref * jac_v
            )
            flux = config.K_v * dtr_dz_half
            _pad_axes_tr = ((0, 0),) * (flux.ndim - 1)
            flux_full = jnp.pad(flux, (*_pad_axes_tr, (1, 1)))
            return (flux_full[..., :-1] - flux_full[..., 1:]) / dz_actual_loc

        vdiff_stack = jax.vmap(_vdiff, in_axes=-1, out_axes=-1)(tracer_stack)
        tracer_tend_stack = horiz_stack + vdiff_stack
        diffuses = True
    else:
        tracer_tend_stack = horiz_stack
        diffuses = is_active(config.K_h) or is_active(config.K_bih)

    dT_dt = tracer_tend_stack[..., 0]
    dS_dt = tracer_tend_stack[..., 1]
    return dT_dt, dS_dt, (dT_dt, dS_dt) if diffuses else None


def een_e3f_h_vtx(h_k, Fu, u, grid, een_e3f_scheme, dz_ref=None):
    """EEN F-point (vertex) thickness ``h_vtx``, plus the Fu/u fields padded
    over latitude in the SAME fused halo exchange (MPI audit lever O4).

    Single production code path for the three ``een_e3f_scheme`` rules —
    factored out of ``_bc_pv_flux`` (#1226 item 10 adversarial-review finding:
    a test re-deriving this formula inline let a mutated divisor guard
    (``maximum(wet_count, 1.0)`` -> ``maximum(wet_count, 4.0)``) pass
    undetected). See the rule description in ``_bc_pv_flux``'s docstring
    comment for the NEMO ``vor_een``/MITgcm ``hFacZ`` derivation.

    Parameters
    ----------
    dz_ref : array, shape (nlev,), or None
        Per-level reference thickness [m] (``z_coord.dz_ref``).  The
        ``"nemo_avg"`` branch consults it at FULLY-DRY vertices
        (``wet_count == 0``) — see NEMO ``dynvor.F90`` lines quoted below —
        and ``None`` there reproduces the legacy ``BIG_H``-everywhere
        dry-vertex behaviour.  The ``"nemo_avg4"`` branch REQUIRES it (it is
        the frozen reference sum's own operand) and raises without it.  The
        ``"min"`` branch is dz_ref-independent and always bit-identical.

    Returns ``(h_vtx, Fu_ext, u_ext)`` — ``h_vtx`` is
    ``(n_lat+1, n_lon+1, nlev)``; ``Fu_ext``/``u_ext`` are the same
    halo-padded fields ``_bc_pv_flux`` uses downstream to build ``Fu_at_v``.

    ``Fu``/``u`` may both be ``None`` for a thickness-only caller (the
    barotropic ``_build_een_barotropic_inputs``, which needs the SAME two
    ``een_e3f_scheme`` rules but no padded velocity); the returned
    ``Fu_ext``/``u_ext`` are then ``None`` and they are left out of the
    fused pad entirely, so no extra halo traffic is exchanged.  The
    ``h_vtx`` result is bit-identical either way (the pad is per-field).
    """
    if (Fu is None) != (u is None):
        raise ValueError(
            "een_e3f_h_vtx: Fu and u must both be arrays or both be None "
            f"(got Fu={type(Fu).__name__}, u={type(u).__name__}).")
    _extra = () if Fu is None else (Fu, u)
    _extra_fill = () if Fu is None else (0.0, 0.0)
    _n_extra = len(_extra)
    BIG_H = 1.0e30
    h_sw = jnp.roll(h_k, 1, axis=1)
    h_k_active = jnp.where(h_k > 0.0, h_k, BIG_H)
    h_sw_active = jnp.where(h_sw > 0.0, h_sw, BIG_H)
    t_k = (h_k > 0.0).astype(h_k.dtype)
    t_sw = (h_sw > 0.0).astype(h_sw.dtype)
    if een_e3f_scheme in ("nemo_avg", "nemo_avg4"):
        _p = pad_with_pole_bc_lat_multi(
            (h_k_active, h_sw_active) + _extra + (h_k, h_sw, t_k, t_sw), halo=1,
            south_values=(BIG_H, BIG_H) + _extra_fill + (0.0, 0.0, 0.0, 0.0),
            north_values=(BIG_H, BIG_H) + _extra_fill + (0.0, 0.0, 0.0, 0.0),
        )
        h_k_pad, h_sw_pad = _p[0], _p[1]
        Fu_ext, u_ext = (_p[2], _p[3]) if _n_extra else (None, None)
        h_k_sum_pad, h_sw_sum_pad, t_k_pad, t_sw_pad = _p[2 + _n_extra:]
        e3f_sum = h_k_sum_pad[:-1] + h_k_sum_pad[1:] + h_sw_sum_pad[:-1] + h_sw_sum_pad[1:]
        wet_count = t_k_pad[:-1] + t_k_pad[1:] + t_sw_pad[:-1] + t_sw_pad[1:]
        # Fully-dry vertex (wet_count == 0) fallback.  NEMO's compiled path
        # (key_qco, DINO's key_vco_3d — NOT key_vco_1d) does NOT leave
        # ``e3f_0vor`` at zero here: dynvor.F90 dyn_vor_init overwrites it
        # with the reference thickness e3f_0 (dynvor.F90:986,
        # ``WHERE( e3f_0vor(:,:,:) == 0._wp )   e3f_0vor(:,:,:) = e3f_0(:,:,:)``;
        # under key_vco_1d, line 983, it would instead be
        # ``e3f_0vor(:,:,jk) = e3f_0(:,:,jk)`` per level — same value, since
        # e3f_0 is spatially uniform per level in DINO, see below). e3f_0 is
        # a per-level-uniform field (domzgr_substitute.h90:100
        # ``#define e3f_0(i,j,k) e3f_3d(i,j,k)`` for key_vco_3d; verified
        # against DINO's own mesh_mask.nc e3f_0: every level has zero
        # horizontal spread, e.g. k=33 -> 462.65859311661916 m everywhere).
        # That per-level reference IS legoESM's ``z_coord.dz_ref`` for the
        # full-step-z DINO bridge (``effective_vertical_scale_factors``
        # builds dz_ref from the per-level mean of NEMO's own e3t_0, and a
        # full-step wet cell is exactly dz_ref[k], no per-column stretch).
        # So at a fully-dry vertex use dz_ref[k] instead of the BIG_H
        # sentinel; q = zeta/h_vtx stays 0 there anyway (zeta's face masks
        # are already zero), matching NEMO's e3f_0vor -> finite z1_e3f=0 exit.
        if dz_ref is not None:
            _dz_ref_bc = jnp.asarray(dz_ref, dtype=h_k.dtype).reshape(
                (1,) * (e3f_sum.ndim - 1) + (-1,)
            )
            dry_fallback = jnp.broadcast_to(_dz_ref_bc, e3f_sum.shape)
        else:
            dry_fallback = BIG_H
        if een_e3f_scheme == "nemo_avg4":
            # NEMO ``nn_e3f_typ=0`` under key_qco is a two-part rule, not
            # merely the live four-cell average.  ``dyn_vor_init`` first
            # freezes e3f_0vor as the masked reference sum divided by FOUR
            # (dynvor.F90:918-950); ``e3f_vor`` then applies live r3f only
            # where fe3mask/fmask says all four cells are wet
            # (domzgr_substitute.h90:130, dommsk.F90:198).  GYRE is zco, so
            # dz_ref is its exact reference e3t_0 ladder: retain that frozen
            # coastal value and use the live sum only on a fully-wet F slab.
            if dz_ref is None:
                raise ValueError("nemo_avg4 needs dz_ref for e3f_0vor")
            dz = jnp.asarray(dz_ref, dtype=h_k.dtype).reshape(
                (1,) * (h_k.ndim - 1) + (-1,))
            ref_k = t_k * dz
            ref_sw = t_sw * dz
            ref_k_pad, ref_sw_pad = pad_with_pole_bc_lat_multi(
                (ref_k, ref_sw), halo=1, south_values=(0.0, 0.0),
                north_values=(0.0, 0.0))
            ref_sum = (
                (ref_k_pad[:-1] + ref_k_pad[1:])
                + (ref_sw_pad[:-1] + ref_sw_pad[1:]))
            all_wet = wet_count == 4.0
            e3f_0vor = 0.25 * ref_sum
            live_e3f = 0.25 * e3f_sum
            h_vtx = jnp.where(all_wet, live_e3f, e3f_0vor)
            h_vtx = jnp.where(e3f_0vor > 0.0, h_vtx, dry_fallback)
        else:
            h_vtx = jnp.where(
                wet_count > 0.0,
                e3f_sum / jnp.maximum(wet_count, 1.0),
                dry_fallback,
            )
    else:  # "min" (validated at caller entry)
        _p = pad_with_pole_bc_lat_multi(
            (h_k_active, h_sw_active) + _extra, halo=1,
            south_values=(BIG_H, BIG_H) + _extra_fill,
            north_values=(BIG_H, BIG_H) + _extra_fill,
        )
        h_k_pad, h_sw_pad = _p[0], _p[1]
        Fu_ext, u_ext = (_p[2], _p[3]) if _n_extra else (None, None)
        h_vtx = jnp.minimum(
            jnp.minimum(h_k_pad[:-1], h_k_pad[1:]),
            jnp.minimum(h_sw_pad[:-1], h_sw_pad[1:]),
        )                                              # (n_lat+1, n_lon, nlev)
    # At the fold, the vertex connects 4 cells: two local (fold row) and two
    # fold-partner cells.  Overwrite the north row only on the owning rank.
    nmask = north_fold_mask(grid)
    if fold_is_local(grid) or nmask is not None:
        fold = grid.fold
        pivot_row_stored = bool(getattr(fold, "pivot_row_stored", False))
        h_vtx_north = None
        if een_e3f_scheme == "nemo_avg4":
            # The GYRE lane refused this scheme on EVERY tripolar fold, because
            # its fold row was not built there and main had just added a second
            # fold branch that would have bypassed the refusal.  The ORCA2 lane
            # has since transcribed that row from NEMO, below, and measured it
            # against NEMO's own ten-step ORCA2 record, so the refusal is
            # RETIRED rather than narrowed: ORCA2's mesh classifies as
            # stored-pivot under the exact classifier main brought with it
            # (its perm_f is exactly the reversed index this transcription
            # uses), so a pivot-keyed refusal would fire on the one card the
            # transcription was written for.  main's pivot-row branch keeps its
            # precedence for every OTHER scheme, below.
            #
            # NEMO gives the fold row NO formula of its own.  ``dyn_vor_init``
            # evaluates the same masked four-cell average over the owned
            # domain (dynvor.F90:913-919) and then completes the field with
            # the ORDINARY F-point north-fold exchange, sign +1
            # (dynvor.F90:935), before the zero -> reference-thickness
            # substitution (dynvor.F90:937).  Under a T pivot that exchange
            # rewrites the LAST OWNED row from the row immediately below it
            # at the mirrored longitude (lbcnfd.F90:722-746: the row loop
            # ends at ``ipj - ihls``, its source row at ``ipj - ihls - 1``,
            # and the longitude loop pairs ``ii1 + ii2 = ipi + 1``).
            #
            # That exchange is already written ONCE, for the live vorticity
            # thickness (``ocean.vertical.nemo_t_fold_f_owned``); reuse it
            # rather than re-derive the permutation here.  It reads NEMO's
            # native F layout, whose column ``i`` is this vertex array's
            # column ``i + 1``, so shift into that layout and back -- both
            # are exact index moves that touch no arithmetic.
            h_vtx = jnp.roll(
                nemo_t_fold_f_owned(jnp.roll(h_vtx, -1, axis=1), grid),
                1, axis=1,
            )
        elif pivot_row_stored:
            # Pivot layout (eORCA025): the top F/vertex row is the MIRROR of
            # the vertex row below (measured: F row J = perm_f(F row J-1)),
            # so the completed row below permuted with the F map IS the top
            # row -- no partner-cell construction from the (half-land) stored
            # pivot T row (codex fold-fix RED 6).
            h_vtx_north = h_vtx[-2:-1][:, fold_perm_f(fold), :]
        elif een_e3f_scheme == "nemo_avg":
            h_k_partner = h_k[-1:, fold.perm_T, :]
            h_sw_partner = h_sw[-1:, fold.perm_T, :]
            t_k_partner = t_k[-1:, fold.perm_T, :]
            t_sw_partner = t_sw[-1:, fold.perm_T, :]
            e3f_sum_north = h_k[-1:] + h_sw[-1:] + h_k_partner + h_sw_partner
            wet_count_north = t_k[-1:] + t_sw[-1:] + t_k_partner + t_sw_partner
            # Same fully-dry-vertex fallback as the interior branch above
            # (dry_fallback: dz_ref[k] when available, else legacy BIG_H).
            h_vtx_north = jnp.where(
                wet_count_north > 0.0,
                e3f_sum_north / jnp.maximum(wet_count_north, 1.0),
                dry_fallback[-1:] if dz_ref is not None else BIG_H,
            )
        else:
            h_k_partner = h_k_active[-1:, fold.perm_T, :]
            h_sw_partner = h_sw_active[-1:, fold.perm_T, :]
            h_vtx_north = jnp.minimum(
                jnp.minimum(h_k_active[-1:], h_sw_active[-1:]),
                jnp.minimum(h_k_partner, h_sw_partner),
            )
        if h_vtx_north is not None:
            h_vtx = apply_north_fold(
                h_vtx, h_vtx_north, grid, north_mask=nmask)
    h_vtx = jnp.concatenate(
        [h_vtx, h_vtx[:, 0:1, :]], axis=1,
    )  # (n_lat+1, n_lon+1, nlev)
    return h_vtx, Fu_ext, u_ext


def _bc_pv_flux(
    du_dt, dv_dt, u, v, h_u, h_v, h_k, u_mask_3d, v_mask_3d, mask, grid, _mom_adv,
    weno_smoothness="split",
    vertex_mask=None,
    enstrophy_metric=False,
    reconstruct_zeta=False,
    vorticity_scheme="al81",
    een_q_boundary="neumann_fill", een_fold_image_v=False,
    een_fold_halo_v=False, een_written_order=False,
    een_e3f_scheme="min",
    een_metric_weighting="off",
    een_nemo_zeta=False,
    een_nemo_top_f_u_halo=False,
    nemo_f_area=None,
    dz_ref=None,
    h_vtx_override=None,
    f_vtx_override=None,
    metric_reciprocals=None,
    ln_dynvor_msk=None,
    potential_vorticity_override=None,
    metric_transport_override=None,
    return_ene_operands=False,
):
    """Stage 7b: vector-invariant potential-vorticity (vorticity) flux
    (Sadourny EC / Arakawa-Lamb-81 triad, or WENO-Z when momentum_advection is
    weno5/weno7/weno9). Pure verbatim extraction (Q8). Threads the momentum
    accumulators; returns ``(du_dt, dv_dt, diag_vortcor_u, diag_vortcor_v)``.

    ``dz_ref`` : array, shape (nlev,), or None
        Per-level reference thickness (``z_coord.dz_ref``), forwarded to
        ``een_e3f_h_vtx`` for the ``"nemo_avg"`` fully-dry-vertex fallback
        (#1226 item 10, final piece). ``None`` (default) keeps the legacy
        ``BIG_H``-everywhere dry-vertex behaviour bit-identical.
    """
    # Fail-early on an unknown vorticity scheme (static config value) so a typo
    # raises even on the WENO path where the al81/ene branch is not reached.
    if vorticity_scheme not in (
            "al81", "ene", "ene_total", "ens_total", "een_total", "een_planetary"):
        raise ValueError(
            f"unknown vorticity_scheme {vorticity_scheme!r}; expected "
            f"'al81', 'ene', 'ene_total', 'ens_total', 'een_total', or 'een_planetary'"
        )
    if vorticity_scheme == "ens_total" and type(ln_dynvor_msk) is not bool:
        raise ValueError(
            "ens_total requires explicit boolean ln_dynvor_msk; "
            f"got {ln_dynvor_msk!r}")
    if vorticity_scheme != "ens_total" and ln_dynvor_msk is not None:
        raise ValueError(
            "ln_dynvor_msk is implemented only for ens_total; "
            f"got vorticity_scheme={vorticity_scheme!r}")
    if (potential_vorticity_override is not None
            and vorticity_scheme != "ene_total"):
        raise ValueError(
            "potential_vorticity_override is implemented only for "
            f"ene_total; got vorticity_scheme={vorticity_scheme!r}")
    if (metric_transport_override is not None
            and vorticity_scheme != "ene_total"):
        raise ValueError(
            "metric_transport_override is implemented only for ene_total; "
            f"got vorticity_scheme={vorticity_scheme!r}")
    # Fail-early on an unknown EEN vertex-thickness (e3f) scheme (static
    # config value) — see the h_vtx construction below for the two rules.
    if een_e3f_scheme not in ("min", "nemo_avg", "nemo_avg4"):
        raise ValueError(
            f"unknown een_e3f_scheme {een_e3f_scheme!r}; expected "
            f"'min', 'nemo_avg', or 'nemo_avg4'"
        )
    # Fail-early on an unknown EEN transport metric weighting (static config
    # value). "off" is the per-unit-width form this operator has always used;
    # "nemo" supplies dyn_vor's e1v/e1u (and e2u/e2v) scale factors.
    if een_metric_weighting not in ("off", "nemo"):
        raise ValueError(
            f"unknown een_metric_weighting {een_metric_weighting!r}; expected "
            f"'off' or 'nemo'"
        )
    if een_nemo_zeta and een_metric_weighting != "nemo":
        raise ValueError(
            "een_nemo_relative_vorticity requires een_metric_weighting='nemo'"
        )
    if een_nemo_top_f_u_halo and not een_nemo_zeta:
        raise ValueError(
            "een_nemo_top_f_u_halo requires een_nemo_relative_vorticity"
        )
    # --- 7b. Potential vorticity flux (#160, Sadourny EC) ---
    # Vector-invariant advection: (u·∇)u = ∇(KE) + (f+ζ) × u.
    # Coriolis (f × u) handled in step function; here only ζ × u.
    #
    # MOM6-style total-velocity Sadourny EC scheme:
    #   ζ  = curl(u_total, v_total)    — total velocity vorticity
    #   q  = ζ / h_vertex              — potential vorticity at vertices
    #   Fv = h·v at v-faces            — thickness-weighted mass flux
    #   du/dt += q̄ · Fv_at_u           — PV times mass flux at u-faces
    #   dv/dt -= q̄ · Fu_at_v           — PV times mass flux at v-faces
    # Energy conserving (Sadourny 1975) and uses total velocity, fixing
    # the perturbation-only cross-term errors from issue #160.
    #
    # When momentum_advection == "weno5"/"weno7", the 2-point q average
    # is replaced by WENO-Z reconstruction (Silvestri et al. 2024).

    # Vorticity from TOTAL velocity (not perturbation u')
    if vorticity_scheme == "een_planetary":
        # NEMO dyn_vor's FLUX-FORM arm (dynvor.F90:891-893) selects
        # ntot = np_CME, and vor_een's np_CME branch (dynvor.F90:780-783)
        # forms zwz from ff_f PLUS a metric term built out of
        # di_e2v_2e1e2f / dj_e1u_2e1e2f (dynvor.F90:905-908).  Those two
        # gradients are differences of the grid's own scale factors, so on a
        # Cartesian mesh whose e1/e2 are a single repeated constant they are
        # EXACTLY zero and np_CME collapses onto np_COR (dynvor.F90:750-752):
        # the triad carries the planetary vorticity alone.  The model config
        # validator refuses this scheme on any grid where that is not true, so
        # no relative vorticity is dropped silently here.
        zeta = jnp.zeros_like(curl_vertex_cgrid(u, v, grid))
    elif (een_metric_weighting == "nemo"
            and (vorticity_scheme in ("ene", "ene_total", "ens_total")
                 or (een_nemo_zeta and vorticity_scheme == "een_total"))):
        zeta = nemo_vor_ene_vorticity_cgrid(
            u, v,
            grid if nemo_f_area is None else grid._replace(area_q=nemo_f_area),
            north_fold_u=bool(een_nemo_top_f_u_halo),
        )
    else:
        zeta = curl_vertex_cgrid(u, v, grid)  # (n_lat+1, n_lon+1, nlev)

    # Layer thickness at vertices.  Use the min-rule (Adcroft-Hill-
    # Marshall 1997 / Pacanowski-Gnanadesikan 1998 / MITgcm convention)
    # rather than a 4-cell arithmetic mean, so the PV thickness is
    # consistent with the face-flux thickness ``h_u = min(h_W, h_E)``
    # used in the same momentum equation.  At a step vertex where the
    # 4 surrounding cells have different ``bot_level``, the
    # circulation integral that defines ζ at that vertex has an
    # effective wet thickness bounded by ``min(h_4)`` (you can only
    # circulate through wet faces).  Dividing ζ by a 4-cell *mean*
    # overstates the wet thickness by 2-17× at step vertices on real
    # ETOPO bathymetry, undervaluing the potential vorticity
    # ``q = ζ / h_vtx`` and the Coriolis advection of momentum it
    # drives — a known root cause of slow rest-state drift on
    # stratified seamounts (Pacanowski & Gnanadesikan 1998).
    # ``min`` must be taken over ACTIVE cells only — inactive cells
    # (below the partial seafloor) have ``h = 0`` and including them
    # in the raw min sends ``h_vtx → 0`` at every step vertex with
    # any inactive neighbour, then ``q = ζ / h_vtx`` blows up.  We
    # mask inactive cells with ``+∞`` (large but not so large as to
    # overflow when later combined with eps protection); then min
    # picks the smallest *active* thickness.  If all 4 surrounding
    # cells are inactive (deep vertex below all seafloors), the
    # final result is ``+∞`` and the downstream ``maximum(h_vtx,
    # 1e-10)`` floor doesn't matter because the surrounding face
    # masks already zero ``ζ`` there.  Mirrors MITgcm's
    # ``hFacZ = min over active hFacC`` convention.
    #
    # ``een_e3f_scheme`` (static config string) selects the F-point vertex
    # thickness rule:
    #   "min" (default, bit-identical legacy) — the MITgcm hFacZ convention
    #     above.
    #   "nemo_avg" — NEMO ``nn_e3f_typ=1`` (dynvor.F90 ``vor_een``,
    #     src/OCE/DYN/dynvor.F90:733-745):
    #       ze3f = ( e3t(ji,jj+1,jk)*tmask(ji,jj+1,jk) + e3t(ji+1,jj+1,jk)*tmask(ji+1,jj+1,jk) )
    #            + ( e3t(ji,jj  ,jk)*tmask(ji,jj  ,jk) + e3t(ji+1,jj  ,jk)*tmask(ji+1,jj  ,jk) )
    #       zmsk = tmask(ji,jj+1,jk) + tmask(ji+1,jj+1,jk) + tmask(ji,jj,jk) + tmask(ji+1,jj,jk)
    #       IF (ze3f /= 0) THEN ; z1_e3f(ji,jj) = zmsk / ze3f ; ELSE ; z1_e3f(ji,jj) = 0 ; ENDIF
    #     i.e. e3f = (masked sum of the 4 surrounding e3t) / (count of wet
    #     surrounding cells) — the masked AVERAGE, not the min.  The two
    #     coincide on a uniform-depth interior (all 4 e3t equal); at a step
    #     vertex the min-rule is smaller (biased low, MITgcm hFacZ intent),
    #     the average-rule is larger (NEMO intent) — see #1226 item 10.
    #     ``z1_e3f = 0`` at a fully-dry vertex (``zmsk == 0``, division
    #     skipped) is what NEMO computes in ``e3f_0vor`` -- but NEMO does NOT
    #     leave it at zero: dyn_vor_init (dynvor.F90:986, key_qco+key_vco_3d,
    #     the DINO build) overwrites the zero with the reference thickness
    #     ``e3f_0`` (``WHERE( e3f_0vor(:,:,:) == 0._wp ) e3f_0vor(:,:,:) =
    #     e3f_0(:,:,:)``), so ``q = zeta/e3f_0vor`` is FINITE, not zero, there
    #     (the surrounding face masks already zero ``zeta`` at those points,
    #     so this never changes the tendency where NEMO integrates from —
    #     only how the intermediate q is computed). ``een_e3f_h_vtx``
    #     reproduces this with ``dz_ref[k]`` (== NEMO's per-level-uniform
    #     ``e3f_0``, see that helper's docstring) instead of the plain
    #     ``BIG_H`` sentinel when ``dz_ref`` is supplied; ``dz_ref=None``
    #     (default) keeps the legacy BIG_H-only behaviour for both rules.
    # Thickness-weighted mass fluxes at faces — computed BEFORE the pad so
    # the Fu / u lat pads ride the SAME fused exchange as the h_vtx-building
    # active-thickness pads (audit lever O4: fused pads -> 1 sendrecv pair
    # per cut; all fields are independent inputs at this point).
    Fv = h_v * v * v_mask_3d  # (n_lat+1, n_lon, nlev)
    Fu = h_u * u * u_mask_3d  # (n_lat, n_lon+1, nlev)
    # h_vtx construction (both een_e3f_scheme rules + fold overwrite) and the
    # matching fused Fu/u halo pad live in the single shared helper
    # ``een_e3f_h_vtx`` — the production code path, also called directly by
    # the ground-truth test (test_al81_budget.py) so no formula is
    # re-derived in the test.
    h_vtx_built, Fu_ext, u_ext = een_e3f_h_vtx(
        h_k, Fu, u, grid, een_e3f_scheme, dz_ref=dz_ref)
    h_vtx = h_vtx_built if h_vtx_override is None else h_vtx_override

    # Potential vorticity q = ζ / h at vertices
    q = zeta / jnp.maximum(h_vtx, 1e-10)

    # (Fv / Fu computed above, before the fused pad.)

    # Average Fv to u-points (4-point, periodic in lon).  enstrophy_metric selects the
    # Sadourny Δx-WEIGHTED transport v̂ = 0.25·Σ(Δx_v·Fv)/Δx_u matching Oceananigans'
    # WENOVectorInvariant (ℑxᶠᵃᵃ(ℑyᵃᶜᵃ,Δx_q·v)·Δx⁻¹), which conserves enstrophy at
    # FINITE amplitude.  The plain average (default) is identical on uniform-metric
    # grids (Δx_v ≡ Δx_u) — the cos-lat weighting is the finite-amplitude lever.
    Fv_west = jnp.roll(Fv, 1, axis=1)
    if enstrophy_metric:
        _dxv = grid.dx_v[:, :, None]                       # (n_lat+1, n_lon, 1)
        _dxv_w = jnp.roll(_dxv, 1, axis=1)
        _dxu_u = grid.dx_u[:, :Fv.shape[1], None]          # (n_lat, n_lon, 1)
        Fv_at_u_core = (0.25 * (_dxv[:-1] * Fv[:-1] + _dxv[1:] * Fv[1:]
                                + _dxv_w[:-1] * Fv_west[:-1]
                                + _dxv_w[1:] * Fv_west[1:])) / _dxu_u
    else:
        Fv_at_u_core = 0.25 * (Fv[:-1] + Fv[1:]
                                + Fv_west[:-1] + Fv_west[1:])  # (n_lat, n_lon, nlev)
    Fv_at_u = jnp.concatenate(
        [Fv_at_u_core, Fv_at_u_core[:, 0:1, :]], axis=1,
    )  # (n_lat, n_lon+1, nlev)

    # Average Fu to v-points (4-point; halo-aware over latitude, fold-
    # reflected with u-sign at the north seam on the owning rank).
    # Cell-pad-first / consistent MPI call count (PR357 review): every rank
    # calls pad_ns_zero (halo at partition cuts, zero at the physical pole);
    # only the rank owning the fold overwrites the north row with the
    # u-sign-flipped fold partner.  The previous fold branch called
    # pad_ns_vector_u (an MPI pad) while the else branch did a plain concat,
    # which deadlocked across ranks under the fold-active-everywhere invariant.
    nmask = north_fold_mask(grid)
    # Fu_ext padded in the fused exchange above; (n_lat+2, n_lon+1, nlev).
    if fold_is_local(grid) or nmask is not None:
        _f = grid.fold
        Fu_fold_row = fold_row(
            fold_ghost_source_T(Fu, _f), fold_perm_u(_f),
            _f.vector_sign_u, _f.perm_T.shape[0])
        Fu_ext = apply_north_fold(Fu_ext, Fu_fold_row, grid, north_mask=nmask)
    Fu_at_v = 0.25 * (Fu_ext[:-1, :-1, :] + Fu_ext[:-1, 1:, :]
                       + Fu_ext[1:, :-1, :] + Fu_ext[1:, 1:, :])  # (n_lat+1, n_lon, nlev)

    # Total velocity at u faces (sets the WENO upwinding DIRECTION).  Same Sadourny
    # Δx-weighting as Fv_at_u under enstrophy_metric, so the upwind side is chosen by
    # the metric-consistent transport v̂ (matches Oceananigans bias(v̂)).
    v_west_total = jnp.roll(v, 1, axis=1)
    if enstrophy_metric:
        _dxv = grid.dx_v[:, :, None]
        _dxv_w = jnp.roll(_dxv, 1, axis=1)
        _dxu_u = grid.dx_u[:, :v.shape[1], None]
        v_at_u_core = (0.25 * (_dxv[:-1] * v[:-1] + _dxv[1:] * v[1:]
                               + _dxv_w[:-1] * v_west_total[:-1]
                               + _dxv_w[1:] * v_west_total[1:])) / _dxu_u
    else:
        v_at_u_core = 0.25 * (v[:-1] + v[1:]
                               + v_west_total[:-1] + v_west_total[1:])
    v_at_u = jnp.concatenate(
        [v_at_u_core, v_at_u_core[:, 0:1, :]], axis=1,
    )  # (n_lat, n_lon+1, nlev)

    # Average total u to v-points (4-point average; fold-reflected at north
    # on tripolar).  Uses total velocity for consistency with total-velocity
    # Sadourny EC PV flux and WENO upwinding (#160).
    # u_ext padded in the fused exchange above (halo at cuts, zero pole).
    # (``nmask`` computed at the Fu fold block above — same grid, same scope.)
    if fold_is_local(grid) or nmask is not None:
        _f = grid.fold
        u_fold_row = fold_row(
            _fgsT(u, _f), _fpu(_f), _f.vector_sign_u, _f.perm_T.shape[0])
        u_ext = apply_north_fold(u_ext, u_fold_row, grid, north_mask=nmask)
    u_at_v = 0.25 * (u_ext[:-1, :-1, :] + u_ext[:-1, 1:, :]
                      + u_ext[1:, :-1, :] + u_ext[1:, 1:, :])  # (n_lat+1, n_lon, nlev)

    # Reconstruct q-flux at velocity points.
    #
    # WENO5/7: WENO-Z reconstruction of q at u/v-faces, multiplied by
    # the centred mass flux average.  Used when the caller explicitly
    # opts into ``momentum_advection="weno5"|"weno7"``.
    #
    # Default ("vector_invariant"): production-grade Arakawa-Lamb 1981
    # 12-point triad PV flux (``pv_flux_al81_partial_cell``).  Uses a
    # 9-vertex stencil around each face with weights chosen so that
    # discrete energy AND discrete potential enstrophy are both
    # conserved on partial-cell topography (Le Sommer et al. 2009;
    # Stewart & Dellar 2016).  Replaces the simple 2-point Sadourny
    # enstrophy form ``q_at_u = ½(q_S + q_N)`` which generates a grid-
    # scale q-noise mode at step vertices that drives a day-19 NaN on
    # real ETOPO under live-T integration.  Same Neumann fill of q at
    # land-adjacent vertices as WENO5 (for the centred-q part of the
    # triad).
    ene_operands = None
    if _mom_adv in ("weno5", "weno7", "weno9"):
        _weno_order = {"weno5": 5, "weno7": 7, "weno9": 9}[_mom_adv]
        # Fill PV at land-adjacent vertices so WENO stencils see smooth
        # Neumann extrapolation instead of masked-zero discontinuities.
        vtx_mask = (vertex_mask if vertex_mask is not None
                    else compute_vertex_mask(mask, grid=grid))
        # reconstruct_zeta: Oceananigans WENOVectorInvariant form — reconstruct the
        # RELATIVE VORTICITY ζ directly and multiply by the transport velocity v̂
        # (flux = v̂·ζᴿ; h NOT in the vorticity flux). Default: the POTENTIAL-vorticity
        # form (reconstruct q=ζ/h, ×mass flux h·v), which conserves potential enstrophy
        # on partial-cell topography. Identical when h is uniform (η≈0); they diverge
        # at finite amplitude (the nonlinear WENO over the h-varying stencil).
        _recon = zeta if reconstruct_zeta else q
        # Faithful Oceananigans FV-WENO (see the KE-gradient note): reconstruct the
        # vertex grid values directly (convert_to_cellavg=False) with the VelocityStencil
        # beta-average form (beta_average=True) — average the smoothness betas of ⟨u⟩ and
        # ⟨v⟩ per sub-stencil and reconstruct ONCE (matches weno_interpolants.jl::beta_sum).
        _filled = _neumann_fill_vertex(_recon, vtx_mask)
        rec_at_u = _weno_zeta_at_u(
            _filled, v, v_at_u, order=_weno_order, u_smooth=u,
            smoothness=weno_smoothness, convert_to_cellavg=False,
            beta_average=True)
        rec_at_v = _weno_zeta_at_v(
            _filled, u, u_at_v, order=_weno_order, v_smooth=v,
            smoothness=weno_smoothness, convert_to_cellavg=False,
            beta_average=True)
        if reconstruct_zeta:
            diag_vortcor_u = rec_at_u * v_at_u            # ζᴿ·v̂ (Oceananigans form)
            diag_vortcor_v = -(rec_at_v * u_at_v)
        else:
            diag_vortcor_u = rec_at_u * Fv_at_u           # qᴿ·(h·v) PV flux
            diag_vortcor_v = -(rec_at_v * Fu_at_v)
    else:
        vtx_mask_va = (vertex_mask if vertex_mask is not None
                       else compute_vertex_mask(mask, grid=grid))
        # Vector-invariant vorticity flux dispatch (membership already
        # validated at function entry — 'al81' or 'ene').
        _mw = None
        if een_metric_weighting == "nemo":
            _g = ensure_geometry(grid)
            _mw = (_g.dx_u, _g.dx_v, _g.dy_u, _g.dy_v)
        if vorticity_scheme in ("al81", "een_total", "een_planetary"):
            # "een_total" = NEMO ln_dynvor_een (dyn_vor EEN, kvor=total): the
            # planetary Coriolis f rides the SAME 12-point Arakawa-Lamb-81 / EEN
            # triad as the relative vorticity, so the RHS carries the ABSOLUTE
            # vorticity q = (f + zeta)/e3f through one enstrophy-and-energy-
            # conserving operator (NEMO's actual DINO form — key_qco, EEN). The
            # separate face-f planetary add (stage 7b') is gated off for this
            # scheme (below), and the Matsuno rotation is skipped
            # (coriolis_scheme="explicit_ab2"), so f is applied exactly once.
            # "al81" (f_vtx=None) stays relative-only (planetary Coriolis handled
            # in the matsuno_split / explicit_ab2 face-f path).
            _f_vtx_al = None
            if vorticity_scheme in ("een_total", "een_planetary"):
                _f_vtx_al = (
                    nemo_een_ene_vertex_coriolis(grid)
                    if f_vtx_override is None else f_vtx_override
                )
            # NEMO vor_een weights the transport by the neighbour face width
            # and normalises by the local one (dynvor.F90:791-792, :804-806).
            # The same weighting the barotropic EEN Coriolis already applies
            # under barotropic_coriolis="een_metric"
            # (barotropic_latlon_cgrid.een_barotropic_coriolis); this is the
            # baroclinic path's selector for it. "off" is bit-identical.
            diag_vortcor_u, diag_vortcor_v = pv_flux_al81_partial_cell(
                zeta, h_vtx, *_een_fold_image_v_row(
                    een_fold_image_v, grid, h_v, v, h_u, u,
                    u_mask_3d, v_mask_3d), vtx_mask_va,
                written_order=een_written_order,
                f_vtx=_f_vtx_al,
                q_boundary=een_q_boundary,
                metric_widths=_mw,
                north_fold_grid=(grid if een_fold_halo_v else None),
            )
        else:  # "ene", "ene_total", or "ens_total"
            # NEMO vor_ene Sadourny 2-point.  f_vtx=None → relative-only
            # (rvo trend); the planetary Coriolis stays in its own path
            # (matsuno_split / explicit_ab2), matching the NEMO utrd_rvo /
            # utrd_pvo diagnostic split.
            # "ene_total" = NEMO np_CRV (dynvor.F90 vor_ene, kvor=total):
            # q = (f + zeta)/e3f at the F-point with VERTEX f (ff_f) — the
            # planetary Coriolis rides the SAME 4-pt Sadourny transport flux
            # as the relative vorticity (one operator, NEMO's actual GYRE
            # form). The separate face-f planetary add (stage 7b') is gated
            # off for this scheme. "ene" stays relative-only.
            _f_vtx = (
                (nemo_een_ene_vertex_coriolis(grid) if f_vtx_override is None
                 else f_vtx_override)
                if vorticity_scheme in ("ene_total", "ens_total") else None)
            _pv_result = (pv_flux_ens if vorticity_scheme == "ens_total" else pv_flux_ene)(
                zeta, h_vtx, h_v, v, h_u, u,
                u_mask_3d, v_mask_3d, vtx_mask_va,
                f_vtx=_f_vtx,
                q_boundary=een_q_boundary,
                metric_widths=_mw,
                metric_reciprocals=metric_reciprocals,
                **({"return_operands": True}
                   if return_ene_operands and vorticity_scheme == "ene_total"
                   else {}),
                **({"potential_vorticity_override":
                    potential_vorticity_override}
                   if vorticity_scheme == "ene_total" else {}),
                **({"metric_transport_override": metric_transport_override}
                   if vorticity_scheme == "ene_total" else {}),
                **({"ln_dynvor_msk": ln_dynvor_msk}
                   if vorticity_scheme == "ens_total" else {}),
            )
            if return_ene_operands and vorticity_scheme == "ene_total":
                diag_vortcor_u, diag_vortcor_v, ene_operands = _pv_result
            else:
                diag_vortcor_u, diag_vortcor_v = _pv_result

    # Capture PV-flux advection contribution as the `vortcor` diagnostic
    # (per-step closure: Σ components == total to machine precision; see
    # `tests/ocean/unit/test_momentum_diagnostics_closure.py`).
    du_dt = du_dt + diag_vortcor_u
    dv_dt = dv_dt + diag_vortcor_v
    if return_ene_operands:
        return du_dt, dv_dt, diag_vortcor_u, diag_vortcor_v, ene_operands
    return du_dt, dv_dt, diag_vortcor_u, diag_vortcor_v


def _bc_dterm(du_dt, dv_dt, u, v, u_mask_3d, v_mask_3d, mask, grid, config, _mom_adv,
              _weno_order=5):
    """Stage 7c: WENO divergence (D-term) momentum dissipation (Silvestri et al.
    2024 Eqs. 31-32). Active only for weno5/weno7 momentum advection with
    config.weno_d_term; otherwise the diagnostics are zero. Pure verbatim
    extraction (Q8). Returns ``(du_dt, dv_dt, diag_Dterm_u, diag_Dterm_v)``."""
    diag_Dterm_u = jnp.zeros_like(du_dt)
    diag_Dterm_v = jnp.zeros_like(dv_dt)
    # --- 7c. Divergence flux (D term, Silvestri et al. 2024 Eqs. 31-32) ---
    # The two components of ∇·u are treated asymmetrically:
    #
    #   {D}_at_u = {δ_i U; δ_i U}_i  +  ⟨δ_j V⟩_i
    #              \________WENO____/    \__centered__/
    #              matching direction    cross direction
    #
    # The cross-direction component must stay centered: WENO-upwinding
    # the FULL divergence (which embeds δ_j V at u-faces) produces a
    # non-energy-dissipative term `u|u|·δ_i δ_j V` that injects energy
    # at the grid scale (Silvestri Appendix C, Eq. C7).  Symmetric for
    # D_at_v.  Sign per Silvestri Eq. 25 evolution form: ``du/dt -= D·u``
    # (D=∇·u, contribution from flux-form decomposition).
    #
    # Gated by config.weno_d_term so the effect can be isolated; default
    # True (paper-faithful) once the split is in place.
    if _mom_adv in ("weno5", "weno7", "weno9") and config.weno_d_term:
        dU_di_cell, dV_dj_cell = _split_velocity_divergence(
            u * u_mask_3d, v * v_mask_3d, grid)
        # Fill land cells before WENO stencils (Neumann extrapolation).
        dU_di_filled = neumann_fill_cgrid(dU_di_cell, mask, grid=grid)
        dV_dj_filled = neumann_fill_cgrid(dV_dj_cell, mask, grid=grid)
        # Smoothness measure for the matching-direction WENO reconstruction:
        #   "split"    (W*V) → {δU; D}: smoothness from the FULL divergence
        #              D = δU + δV (Silvestri Eq 45, Oceananigans
        #              CrossAndSelfUpwinding). The paper notes this "has a large
        #              impact on the solution".
        #   "standard" (W*D) → {δU; δU}: self-smoothness (Eq 44, Oceananigans
        #              OnlySelfUpwinding — the WENOVectorInvariant DEFAULT).
        # DECOUPLED from the vorticity smoothness: Oceananigans' default mixes
        # VelocityStencil vorticity (Eq 43, "split") with OnlySelfUpwinding
        # divergence (Eq 44, "standard"); ``weno_divergence_smoothness`` selects the
        # divergence family independently (None → follow ``weno_smoothness``).
        _div_smooth = config.weno_divergence_smoothness or config.weno_smoothness
        if _div_smooth == "split":
            D_full_filled = neumann_fill_cgrid(
                dU_di_cell + dV_dj_cell, mask, grid=grid)
            psi_u, psi_v = D_full_filled, D_full_filled
        else:
            psi_u, psi_v = dU_di_filled, dV_dj_filled
        # Matching direction (WENO upwind), cross direction (centered).
        # D-flux WENO order follows the momentum order Z (Silvestri Table 2:
        # W9V has D=WENO9, paired with the order-9 vorticity flux).
        # Faithful Oceananigans FV-WENO (see the KE-gradient note): the
        # divergence-flux grid values are reconstructed directly
        # (convert_to_cellavg=False), no point->cellavg deconvolution.
        D_at_u = (_weno_cell_to_uface(dU_di_filled, psi_u, u, order=_weno_order,
                                      convert_to_cellavg=False)
                  + centered_cell_to_uface(dV_dj_cell))
        D_at_v = (_centered_cell_to_vface(dU_di_cell)
                  + _weno_cell_to_vface(dV_dj_filled, psi_v, v, order=_weno_order,
                                        convert_to_cellavg=False))
        diag_Dterm_u = -(D_at_u * u * u_mask_3d)
        diag_Dterm_v = -(D_at_v * v * v_mask_3d)
        du_dt = du_dt + diag_Dterm_u
        dv_dt = dv_dt + diag_Dterm_v
    return du_dt, dv_dt, diag_Dterm_u, diag_Dterm_v


_WALL_FILTER_ROWS = 8   # GH #480: width of the N/S wall band the filter acts on.


def _bc_wall_grid_filter(du_dt, dv_dt, u, v, u_mask_3d, v_mask_3d, rate_s, _mom_adv):
    """GH #480: N/S free-slip-wall 2dx-in-lon grid-mode filter (Stage 8b).

    At a free-slip N/S wall the vector-invariant WENO momentum advection grows a
    2dx-in-lon, v-dominant, ROTATIONAL grid mode that is UN-DISSIPATABLE by the
    scheme: the mode has ~zero zonal velocity, so meridional upwinding (large v)
    only damps lat structure and the vorticity flux that would damp the lon mode
    is multiplied by an x-mass-flux ≈ 0. It grows ONLY in the first/last
    ``_WALL_FILTER_ROWS`` rows (interior stays clean) and NaNs ~day 11.

    This adds a BOUNDARY-LOCALISED 2dx-in-lon Shapiro filter ``-rate·hp_lon(·)``
    on those wall rows only — identically zero in the interior, so it is NOT a
    domain viscosity/closure. ``rate_s`` is ``config.wall_grid_filter_rate_s``
    [1/s]; ``rate_s <= 0`` (the default) is a no-op (bit-identical), so production
    paths are unaffected unless the run explicitly enables it (eddy-permitting
    channel jets with free-slip walls, e.g. Silvestri §5).

    SPMD/MPI-correct: the wall band is applied only at the TRUE domain south/north
    ends, NOT at every rank's array ends (which under lat-band sharding are real
    interior cuts). Serial/MPI use the static ``lat_ends_are_poles()``; the SPMD
    ``shard_map`` selects the edge bands data-dependently via
    ``spmd_pole_end_masks()`` (same pattern as ``neumann_fill_cgrid``).

    Returns ``(du_dt, dv_dt)``.
    """
    if rate_s <= 0.0 or _mom_adv not in ("weno5", "weno7", "weno9"):
        return du_dt, dv_dt
    nw = _WALL_FILTER_ROWS
    south_end, north_end = lat_ends_are_poles()        # static: serial=(T,T), MPI=per-rank
    _spmd = spmd_pole_end_masks()                       # (s_mask,n_mask) under SPMD else None
    s_gate = _spmd[0] if _spmd is not None else True    # traced under SPMD, else Python True
    n_gate = _spmd[1] if _spmd is not None else True

    def _hp_lon(f):  # 2dx-in-lon high-pass (periodic in longitude)
        return (2.0 * f - jnp.roll(f, 1, axis=1) - jnp.roll(f, -1, axis=1)) * 0.25

    def _wall_band(n):
        # South/north bands are set only on rows that are TRUE domain ends
        # (static gate), then masked data-dependently for SPMD (s_gate/n_gate).
        south = jnp.zeros((n,), dtype=du_dt.dtype)
        north = jnp.zeros((n,), dtype=du_dt.dtype)
        if south_end:
            south = south.at[:nw].set(1.0)
        if north_end:
            north = north.at[n - nw:].set(1.0)
        return (south[:, None, None] * s_gate) + (north[:, None, None] * n_gate)

    du_dt = du_dt - rate_s * _wall_band(du_dt.shape[0]) * _hp_lon(u) * u_mask_3d
    dv_dt = dv_dt - rate_s * _wall_band(dv_dt.shape[0]) * _hp_lon(v) * v_mask_3d
    return du_dt, dv_dt


def refuse_weno_with_nemo_stage(config) -> None:
    """The adaptive stage leaves the depth mean of ``"nemo_advective"`` to the
    barotropic solver; the WENO tendency has no such term to hand over."""
    if (getattr(config, "adaptive_implicit_vertadv", False)
            and getattr(config, "vertical_momentum_scheme",
                        "upwind_perturbation") == "nemo_advective"
            and config.momentum_advection.startswith("weno")):
        raise ValueError(
            "vertical_momentum_scheme='nemo_advective' with "
            "adaptive_implicit_vertadv=True needs momentum_advection="
            "'vector_invariant' or 'flux_form': the WENO tendency builds its "
            "own vertical term, so the depth mean the adaptive stage leaves "
            "to the barotropic solver would be lost.")


def _bc_vertical_momentum_advection(
    du_dt, dv_dt, u_prime, v_prime, w, h_u, h_v, u_mask_3d, v_mask_3d,
    grid, _mom_adv, _weno_order, config, diagnose_momentum=False,
    u_full=None, v_full=None,
):
    """Stage 8: vertical advection of momentum (WENO when momentum_advection is
    weno5/weno7/weno9). Returns ``(du_dt, dv_dt, diag_vertadv_u,
    diag_vertadv_v)``.

    ``config.vertical_momentum_scheme`` selects the (non-WENO) explicit
    vertical-advection variant:

    - ``"upwind_perturbation"`` (default) — 1st-order interface upwind of the
      PERTURBATION velocity ``u_prime``/``v_prime``: ``-w*du/dz`` next to the
      vector-invariant horizontal terms, a flux next to the flux-form ones.
    - ``"centered_full"`` (Veros-faithful) — 2nd-order centered,
      energy-conserving FLUX of the FULL velocity ``u_full``/``v_full``
      (restoring the ``-d/dz(w*U_bar)`` barotropic-redistribution term and
      removing the upwind implicit vertical viscosity).  Requires
      ``u_full``/``v_full`` to be passed.
    - ``"nemo_advective"`` (NEMO-faithful, #1226) — the ADVECTIVE form
      ``w*du/dz`` transcribed from ``dynzad.F90``, with ``w``
      e1e2t-area-weighted-interpolated to BOTH the u- and v-face (NEMO's
      own interpolation; ``centered_full``'s FLUX form and the plain
      unweighted face interpolation differ from this by ``u*dw/dz`` at
      every level — the whole #1226 dyn_zad mismatch).  Also requires
      ``u_full``/``v_full``.
    The WENO momentum paths ignore this field (they have their own
    vertical reconstruction).

    The ``adaptive_implicit_vertadv`` gate (Shchepetkin 2015 / NEMO
    ln_zad_Aimp) is applied here: when ``config.adaptive_implicit_vertadv``
    is True only the depth mean of the advective forms (``-w*du/dz``) is
    added to ``du_dt``; the rest is applied as a separate operator-split
    stage at the step level on the barotropic-consistent ``w``.  The whole
    term is still returned as the start-of-step diagnostic estimate when
    ``diagnose_momentum`` is True."""
    # --- 8. Vertical advection of u, v (perturbation velocity) ---
    # Issue #171 Level-1 fix: use interface-upwind flux-form momentum
    # advection instead of the cell-centered upwind gradient form.
    # The flux-form helper returns -(F_top - F_bot) / h_u with
    # F = w_half * u_upwind_at_interface and F = 0 at top/bottom by
    # construction, eliminating the hard-zero gradient pathology at
    # k=0 / k=nlev-1 and matching the tracer-path interface upwind.
    # Full flux-form momentum update (Level 2) still requires step-
    # function restructuring; tracked on #171.
    # Use the partial-cell-aware face thicknesses already computed for
    # the mass-flux divergence (lines 832-833).  For pure z* these
    # equal dz_ref * J_u / J_v; for partial cells, h_k is zero below
    # the seafloor so divisions inside the flux-form vertical advection
    # do not pull thickness from inactive levels.
    #
    # Adaptive-implicit gate (Shchepetkin 2015 / NEMO ln_zad_Aimp): when
    # ``config.adaptive_implicit_vertadv`` is set, the shear part of the
    # explicit vertical momentum advection here is NOT added to ``du_dt``: a
    # separate operator-split stage at the step level
    # (``ocean_model_latlon_cgrid._step_impl``) applies it on the
    # barotropic-consistent ``w``.  The stage runs after the barotropic solve
    # and cannot apply the depth mean of ``-w*du/dz`` (a flux has none), so
    # ``du_dt`` keeps that part for the slow forcing, as NEMO's stp2d does
    # with dyn_zad on the whole ``ww``.  When diagnosing, the whole explicit
    # tendency is returned in ``diag_vertadv_{u,v}`` as the start-of-step
    # estimate, so the momentum budget reports the term being stabilised
    # rather than a silent zero (the O(dt) start-of-step semantics documented
    # on ``tendencies_with_diagnostics``).
    #
    # Closure contract:
    #   - flag OFF: Σ(terms) == du_dt.
    #   - flag ON : Σ(terms) == du_dt + (vertadv - its depth mean).
    refuse_weno_with_nemo_stage(config)
    _aimp_vertadv = getattr(config, "adaptive_implicit_vertadv", False)
    _vert_mom_scheme = getattr(
        config, "vertical_momentum_scheme", "upwind_perturbation")
    _mean_to_slow = _aimp_vertadv and (
        _vert_mom_scheme == "nemo_advective"
        or (_vert_mom_scheme == "upwind_perturbation"
            and _mom_adv == "vector_invariant"))
    # Default the diagnostics to zero so the (Q8-decomposed) helper's
    # ``(du_dt, dv_dt, diag_vertadv_u, diag_vertadv_v)`` return contract
    # holds even on the flag-on / not-diagnosing fast path where the
    # explicit tendency is never built.
    diag_vertadv_u = jnp.zeros_like(du_dt)
    diag_vertadv_v = jnp.zeros_like(dv_dt)
    if _vert_mom_scheme == "none":
        return du_dt, dv_dt, diag_vertadv_u, diag_vertadv_v
    # Compute the explicit vertadv tendency when it is (a) part of the slow
    # forcing (flag off), (b) needed for its depth mean (flag on, advective
    # forms), or (c) needed for the momentum budget (diagnosing).  Otherwise
    # skip it so the hot step path adds no extra graph nodes.  These are
    # Python ``if`` on static (compile-time) flags -- the feature-gating
    # exception, not ``jnp.where``.
    if (not _aimp_vertadv) or diagnose_momentum or _mean_to_slow:
        h_u_old = h_u
        h_v_old = h_v
        w_u = interp_cell_to_uface(w)
        w_v = interp_to_v_points(w, grid=grid)
        if _mom_adv in ("weno5", "weno7", "weno9"):
            # WENO vertical momentum advection removes the implicit
            # viscosity (~|w|*dz/2) that first-order upwind provides.
            # Requires compensating vertical viscosity (KPP / Richardson-
            # A_v, #204).
            # The vertical (conservative-advection C) WENO order is capped at
            # 5 for momentum order 9: Silvestri Table 2 keeps C at WENO5 in
            # W9V ("order has minimal impact"), and the vertical tracer kernel
            # is only defined for orders 5 and 7.
            _vert_order = _weno_order if _weno_order <= 7 else 5
            # config.weno_vertadv_full_velocity: advect the FULL velocity (Oceananigans-
            # faithful) vs the default baroclinic perturbation u' (omits −∂(w·U_bar)/∂z).
            _vfull = getattr(config, "weno_vertadv_full_velocity", False)
            if _vfull and (u_full is None or v_full is None):
                raise ValueError(
                    "weno_vertadv_full_velocity=True requires u_full and v_full to be "
                    "passed to _bc_vertical_momentum_advection (match centered_full).")
            _u_va = u_full if _vfull else u_prime
            _v_va = v_full if _vfull else v_prime
            diag_vertadv_u = _flux_form_vertical_momentum_advection_weno(
                _u_va, w_u, h_u_old, order=_vert_order)
            diag_vertadv_v = _flux_form_vertical_momentum_advection_weno(
                _v_va, w_v, h_v_old, order=_vert_order)
        else:
            # Non-WENO explicit vertical momentum advection.  Pass u/v
            # face-activity masks so the vertical momentum flux is exactly
            # zero at faces below the seafloor — otherwise float-precision
            # noise in w_u/w_v drives spurious tendencies inside the rock
            # (and poorly-conditions adjoints).  ``u_mask_3d`` may be shape
            # ``(..., 1)`` for pure z* (2D-broadcast) or ``(..., nlev)`` for
            # partial; broadcast to the velocity shape so the helper's
            # per-level slicing along the last axis works.
            #
            # Python ``if`` on the static (compile-time) config literal —
            # the feature-gating exception, not ``jnp.where``.
            if _vert_mom_scheme == "centered_full":
                # Veros-faithful: 2nd-order centered, energy-conserving
                # flux of the FULL velocity (barotropic + baroclinic).
                # Restores the -d/dz(w*U_bar) redistribution and removes the
                # upwind implicit vertical viscosity.  ``u_full``/``v_full``
                # MUST be supplied (the caller passes the same full u, v that
                # feed mass transport).  Stability rests on dt_mom + A_v/TKE
                # friction (no limiter / no implicit viscosity here).
                if u_full is None or v_full is None:
                    raise ValueError(
                        "vertical_momentum_scheme='centered_full' requires "
                        "u_full and v_full to be passed to "
                        "_bc_vertical_momentum_advection.",
                    )
                u_face_active = jnp.broadcast_to(u_mask_3d, u_full.shape)
                v_face_active = jnp.broadcast_to(v_mask_3d, v_full.shape)
                diag_vertadv_u = _flux_form_vertical_momentum_advection_centered(
                    u_full, w_u, h_u_old, face_active=u_face_active)
                diag_vertadv_v = _flux_form_vertical_momentum_advection_centered(
                    v_full, w_v, h_v_old, face_active=v_face_active)
            elif _vert_mom_scheme == "nemo_up3":
                # Live NEMO flux-form arm: dynadv.F90:87-89 dispatches
                # ln_dynadv_up3 to dynadv_up3; its vertical UP3 flux is
                # dynadv_up3.F90:239-365. It advects FULL velocity.
                if u_full is None or v_full is None:
                    raise ValueError(
                        "vertical_momentum_scheme='nemo_up3' requires "
                        "u_full and v_full")
                u_face_active = jnp.broadcast_to(u_mask_3d, u_full.shape)
                v_face_active = jnp.broadcast_to(v_mask_3d, v_full.shape)
                diag_vertadv_u = _nemo_up3_vertical_momentum_advection(
                    u_full, w_u, h_u_old, face_active=u_face_active)
                diag_vertadv_v = _nemo_up3_vertical_momentum_advection(
                    v_full, w_v, h_v_old, face_active=v_face_active)
            elif _vert_mom_scheme == "nemo_advective":
                # NEMO-faithful (#1226): dynzad.F90's ADVECTIVE form w*du/dz
                # on the FULL velocity, with w e1e2t-AREA-WEIGHTED-
                # interpolated to the u/v face (dynzad.F90:89-98) at BOTH
                # faces — not the plain (unweighted) ``w_u``/``w_v`` the
                # other branches use.  ``u_full``/``v_full`` MUST be
                # supplied (same contract as ``centered_full``).
                if u_full is None or v_full is None:
                    raise ValueError(
                        "vertical_momentum_scheme='nemo_advective' requires "
                        "u_full and v_full to be passed to "
                        "_bc_vertical_momentum_advection.",
                    )
                _zad_written = bool(getattr(
                    config, "nemo_zad_written_association", False))
                area_w = jax.lax.optimization_barrier(
                    grid.area_T[..., jnp.newaxis] * w)
                if _zad_written:
                    # zWf = e1e2t*ww is a rounded product (dynzad.f90:112-114)
                    area_w = nemo_source_round(area_w)
                w_area_u = jax.lax.optimization_barrier(
                    interp_cell_to_uface(area_w))
                w_area_v = jax.lax.optimization_barrier(
                    interp_cell_to_vface(area_w, grid=grid))
                face_area_u = jax.lax.optimization_barrier(grid.dx_u * grid.dy_u)
                face_area_v = jax.lax.optimization_barrier(grid.dx_v * grid.dy_v)
                u_face_active = jnp.broadcast_to(u_mask_3d, u_full.shape)
                v_face_active = jnp.broadcast_to(v_mask_3d, v_full.shape)
                # #1226 level-29-onset fix: which bottom/straddling-face mask
                # convention nemo_advective_vertical_momentum_advection uses.
                # Default "min_rule" is bit-identical; "nemo_faithful" is the
                # dynzad.F90/dynzdf.F90:121 transcription (see
                # VALID_ZAD_BOTTOM_FACE_MASK, legoesm.ocean.vertical).
                _zad_mask_mode = getattr(config, "zad_bottom_face_mask", "min_rule")
                diag_vertadv_u = _nemo_advective_vertical_momentum_advection(
                    u_full, w_area_u, h_u_old, face_area_u[..., jnp.newaxis],
                    face_active=u_face_active,
                    bottom_face_mask_mode=_zad_mask_mode,
                    nemo_written_association=_zad_written)
                diag_vertadv_v = _nemo_advective_vertical_momentum_advection(
                    v_full, w_area_v, h_v_old, face_area_v[..., jnp.newaxis],
                    face_active=v_face_active,
                    bottom_face_mask_mode=_zad_mask_mode,
                    nemo_written_association=_zad_written)
                if getattr(config, "zad_qco_evaluation", "generic") == "nemo_literal":
                    diag_vertadv_u = jax.lax.optimization_barrier(diag_vertadv_u)
                    diag_vertadv_v = jax.lax.optimization_barrier(diag_vertadv_v)
            else:
                # Default: 1st-order upwind of the PERTURBATION velocity in the
                # form of the horizontal terms (a flux next to the
                # vector-invariant ones would add u' * div_h(h v) / h).
                # The implicit viscosity (~|w|*dz/2) damps baroclinic shear
                # that explicit A_v=1e-5 cannot.
                _upwind = (_upwind_advective_vertical_momentum_advection
                           if _mom_adv == "vector_invariant"
                           else _flux_form_vertical_momentum_advection)
                u_face_active = jnp.broadcast_to(u_mask_3d, u_prime.shape)
                v_face_active = jnp.broadcast_to(v_mask_3d, v_prime.shape)
                diag_vertadv_u = _upwind(
                    u_prime, w_u, h_u_old, face_active=u_face_active)
                diag_vertadv_v = _upwind(
                    v_prime, w_v, h_v_old, face_active=v_face_active)
        if not _aimp_vertadv:
            # Explicit path: vertadv is part of the slow baroclinic forcing.
            du_dt = du_dt + diag_vertadv_u
            dv_dt = dv_dt + diag_vertadv_v
        elif _mean_to_slow:
            du_dt = du_dt + u_face_active * depth_mean(
                diag_vertadv_u, h_u_old * u_face_active, 1e-10, keepdims=True)
            dv_dt = dv_dt + v_face_active * depth_mean(
                diag_vertadv_v, h_v_old * v_face_active, 1e-10, keepdims=True)
    return du_dt, dv_dt, diag_vertadv_u, diag_vertadv_v


def _bc_horizontal_viscosity(
    du_dt, dv_dt, u, v, grid, mask, u_mask, v_mask, config, z_coord, H_bathy, dt,
    rho_prime=None, h_k=None, ldf_thickness_operands=None,
    ldf_metric_reciprocal_operands=None,
    nemo_smagorinsky_coefficient_override=None,
    vertex_mask=None,
    T=None,
    S=None,
    sponge_visc2=None,
):
    """Stages 10 + 10b: horizontal viscosity (A_h Laplacian + B_h biharmonic +
    Smagorinsky + Leith, with cos(lat) / equatorial / polar-cap scaling and the
    slope-foot enhancement) plus the meridional-only Laplacian viscosity. Kept
    together because the meridional block reuses the slope-foot helper/fields
    defined in stage 10. Pure verbatim extraction (Q8). Returns the momentum
    accumulators plus the per-term viscosity diagnostics."""
    if sponge_visc2 is not None and config.lateral_friction_scheme != "om4p25":
        raise ValueError("SpongeForcing.visc2 (sponge viscosity) is applied by the om4p25 lateral "
                         f"friction only, got lateral_friction_scheme={config.lateral_friction_scheme!r}")
    diag_Ah_lap_u = jnp.zeros_like(du_dt)
    diag_Ah_lap_v = jnp.zeros_like(dv_dt)
    # Cell-centre A_h coefficient field [m²/s] used to build the FAITHFUL
    # positive-definite K_diss_h EKE source (Veros analogue) — captured ONLY when
    # the prognostic-EKE ``source_kdiss_h`` + ``kdiss_h_flux_form`` options are on
    # (the ACC recipe).  It is the SAME ``A_h × scale`` (cos-power / eq-boost /
    # cap-boost / slope-foot) field applied to the u vector-Laplacian tendency, so
    # the dissipation it weights is exactly the energy that tendency removes.
    # ``None`` otherwise (default), keeping every existing path bit-identical.
    _eke_for_kdiss = (config.gm_redi.eke if config.gm_redi is not None
                      and getattr(config.gm_redi, "eke", None) is not None else None)
    _want_kdiss_flux = bool(
        _eke_for_kdiss is not None
        and getattr(_eke_for_kdiss, "source_kdiss_h", False)
        and getattr(_eke_for_kdiss, "kdiss_h_flux_form", False))
    _ah_scale_center = None   # (n_lat,) latitudinal A_h×scale at cell centres
    _slope_E_center = None    # 3-D slope-foot enhancement at cell centres (or None)
    diag_Bh_bilap_u = jnp.zeros_like(du_dt)
    diag_Bh_bilap_v = jnp.zeros_like(dv_dt)
    diag_Cs_smag_u = jnp.zeros_like(du_dt)
    diag_Cs_smag_v = jnp.zeros_like(dv_dt)
    diag_Cl_leith_u = jnp.zeros_like(du_dt)
    diag_Cl_leith_v = jnp.zeros_like(dv_dt)
    # --- 10. Mixing (viscosity on perturbation velocity) ---
    # Uses the proper vector Laplacian grad(div) - k×grad(curl) directly
    # on face velocities, avoiding the lossy cell-center detour.
    # See issue #105 for details.

    # Slope-foot enhancement (MOM6 OM4 KH_BG_2D analog): multiplicative
    # 3D factor (≥1) that boosts viscosity in the bottom-N levels over
    # steep slopes. Targets f≈0 + steep-bathymetry instabilities
    # (African shelf, ITF). When alpha=0, factor is identically 1
    # (no-op, bit-exact backward compat).
    _slope_foot_alpha = config.slope_foot_alpha
    if _slope_foot_alpha > 0.0:
        _is_active = z_coord.is_active if isinstance(z_coord, OceanPartialCellCoordinate) else None
        _slope_E = slope_foot_enhancement_3d(
            H_bathy, mask, grid,
            n_levels_from_bottom=config.slope_foot_n_levels,
            alpha=_slope_foot_alpha,
            threshold=config.slope_foot_threshold,
            is_active=_is_active,
            nlev=u.shape[-1],
        )
        if _want_kdiss_flux:
            # Cell-centre slope-foot factor for the K_diss_h coefficient field.
            _slope_E_center = _slope_E
        # Interpolate cell-centred enhancement to u-faces, v-faces (min-rule
        # for safety: the more conservative neighbour wins, so the boost
        # acts on the steeper of the two adjacent columns).
        _slope_E_u = jnp.minimum(_slope_E, jnp.roll(_slope_E, 1, axis=1))
        _slope_E_u = jnp.concatenate([_slope_E_u, _slope_E_u[:, 0:1, :]], axis=1)
        _slope_E_v_int = jnp.minimum(_slope_E[:-1], _slope_E[1:])
        _slope_E_v = jnp.pad(_slope_E_v_int, ((1, 1), (0, 0), (0, 0)),
                             constant_values=1.0)
    else:
        _slope_E_u = 1.0
        _slope_E_v = 1.0

    def _apply_slope_foot(t_u, t_v):
        # No-op when slope_foot_alpha = 0 (factors are 1.0 scalars).
        return t_u * _slope_E_u, t_v * _slope_E_v

    _lv_prof = config.lateral_viscosity.A_h_lat_profile
    if _lv_prof is not None:
        if config.lateral_viscosity.A_h_eq_boost != 1.0:
            raise ValueError(
                "A_h_lat_profile and A_h_eq_boost are both equatorial "
                "shapings of A_h and would silently multiply; set exactly "
                "one.")
        _prof_u = jnp.asarray(_lv_prof, dtype=grid.lat.dtype)
        if _prof_u.shape[0] != grid.lat.shape[0]:
            raise ValueError(
                f"A_h_lat_profile has {_prof_u.shape[0]} entries but the "
                f"grid has {grid.lat.shape[0]} latitude rows.")
        # #1666: the SPMD wrapper injects the exact band v-face profile
        # (band-sliced from the GLOBAL v-profile, so interior band seams carry
        # the neighbour-averaged value, not the band-local wall copy).  Use it
        # when present; otherwise derive band-locally (serial / single device,
        # bit-identical to before).
        _lv_prof_v = config.lateral_viscosity.A_h_lat_profile_v
        if _lv_prof_v is not None:
            _prof_v = jnp.asarray(_lv_prof_v, dtype=grid.lat.dtype)
            if _prof_v.shape[0] != grid.lat.shape[0] + 1:
                raise ValueError(
                    f"A_h_lat_profile_v has {_prof_v.shape[0]} entries but the "
                    f"grid has {grid.lat.shape[0] + 1} v-face rows.")
        else:
            _prof_v = jnp.concatenate([
                _prof_u[:1], 0.5 * (_prof_u[:-1] + _prof_u[1:]), _prof_u[-1:]])
    else:
        _prof_u = _prof_v = None

    def _floor_after_reduction(s_u, s_v):
        # codex 9430935 MAJOR-2: an equatorial REDUCTION (A_h_eq_boost < 1)
        # must not undercut the documented minimum effective viscosity
        # (A_h_floor).  Applied ONLY in the boost<1 regime so every
        # historical (boost>=1) config stays bit-identical -- there the
        # composed scale already sits above the floored cos scaling.
        _lv = config.lateral_viscosity
        _has_reduction = (_lv.A_h_eq_boost < 1.0
                          or _lv.A_h_lat_profile is not None)
        if _has_reduction and _lv.A_h_floor > 0.0 and _lv.A_h > 0:
            _fr = _lv.A_h_floor / _lv.A_h
            return jnp.maximum(s_u, _fr), jnp.maximum(s_v, _fr)
        return s_u, s_v

    # Lateral A_h-viscosity OPERATOR dispatch (dispatch discipline: unknown ->
    # ValueError). "flux_divergence" = Veros's component-wise harmonic friction
    # ∇·(A_h∇u); "vector_laplacian" (default) = the grad(div)−k×grad(curl) form
    # below (bit-identical to the historical path).
    _visc_op = getattr(config, "lateral_viscosity_operator", "vector_laplacian")
    if getattr(config.lateral_viscosity, "B_h_gamma0", 0.0) > 0:
        _validate_biharmonic_gamma0(config.lateral_viscosity, grid)
    if _visc_op not in ("vector_laplacian", "flux_divergence", "nemo_div_curl"):
        raise ValueError(
            "lateral_viscosity_operator must be 'vector_laplacian', "
            f"'flux_divergence', or 'nemo_div_curl', got {_visc_op!r}"
        )
    # #1455: e3-weighting selector dispatch (same defense-in-depth as
    # _visc_op above — also validated at LatLonCGridOceanModel construction,
    # ocean_model_latlon_cgrid.py, but this function is called directly by
    # unit tests / other call sites too, so it re-checks at fn entry).
    _e3_weighting = getattr(config, "lateral_viscosity_e3_weighting", "off")
    if _e3_weighting not in ("off", "nemo_e3"):
        raise ValueError(
            "lateral_viscosity_e3_weighting (e3-weighting variant) must be "
            f"one of 'off', 'nemo_e3', got {_e3_weighting!r}"
        )
    if _e3_weighting != "off" and _visc_op != "nemo_div_curl":
        raise ValueError(
            "lateral_viscosity_e3_weighting != 'off' requires "
            "lateral_viscosity_operator='nemo_div_curl' (it selects the "
            f"e3-weighting of THAT operator's div/curl); got "
            f"lateral_viscosity_operator={_visc_op!r}"
        )
    # Mirrors NEMO's nn_ahm_ijk_t.  Same defense-in-depth as the two selectors
    # above: also validated at LatLonCGridOceanModel construction, but this
    # function is called directly by unit tests and other call sites.
    _ahm_source = getattr(
        config, "lateral_viscosity_coefficient_source", "nemo_ldf_c2d")
    if _ahm_source not in VALID_LATERAL_VISCOSITY_COEFFICIENT_SOURCE:
        raise ValueError(
            "lateral_viscosity_coefficient_source must be one of "
            f"{sorted(VALID_LATERAL_VISCOSITY_COEFFICIENT_SOURCE)}, "
            f"got {_ahm_source!r}"
        )
    if _ahm_source != "nemo_ldf_c2d" and _visc_op != "nemo_div_curl":
        raise ValueError(
            "lateral_viscosity_coefficient_source != 'nemo_ldf_c2d' requires "
            "lateral_viscosity_operator='nemo_div_curl' (it selects where THAT "
            f"operator's ahmt/ahmf come from); got "
            f"lateral_viscosity_operator={_visc_op!r}"
        )
    if (nemo_smagorinsky_coefficient_override is not None
            and _ahm_source != "nemo_smag_blp"):
        raise ValueError(
            "NEMO Smagorinsky coefficient override requires "
            "lateral_viscosity_coefficient_source='nemo_smag_blp'")
    _file_coastal = getattr(config, "lateral_viscosity_file_coastal", "four_cell")
    if _file_coastal not in VALID_LATERAL_VISCOSITY_FILE_COASTAL:
        raise ValueError(
            "lateral_viscosity_file_coastal must be one of "
            f"{sorted(VALID_LATERAL_VISCOSITY_FILE_COASTAL)}, got {_file_coastal!r}")
    if _file_coastal != "four_cell" and _ahm_source != "nemo_ahm_3d_file":
        raise ValueError(
            "lateral_viscosity_file_coastal != 'four_cell' requires "
            "lateral_viscosity_coefficient_source='nemo_ahm_3d_file'; got "
            f"{_ahm_source!r}")
    _file_nemo_fmask = _file_coastal == "nemo_fmask"
    if (_file_nemo_fmask
            and getattr(config, "lateral_side_bc", "free_slip") == "nemo_shlat"):
        # Both carry NEMO's rn_shlat f-mask (read ahmf x fmask, and the
        # vorticity vertex mask); together they would apply it twice.
        raise ValueError(
            "lateral_viscosity_file_coastal='nemo_fmask' and "
            "lateral_side_bc='nemo_shlat' both apply NEMO's rn_shlat f-mask; "
            "select one.")
    if (getattr(z_coord, "nemo_ldf_ahmt", None) is not None
            and _ahm_source != "nemo_ahm_3d_file"):
        raise ValueError(
            "the coordinate carries NEMO's read eddy_viscosity_3D coefficient "
            "(z_coord.nemo_ldf_ahmt) but lateral_viscosity_coefficient_source="
            f"{_ahm_source!r} would ignore it; select 'nemo_ahm_3d_file'.")
    _use_flux_div = _visc_op == "flux_divergence"
    _use_nemo_div_curl = _visc_op == "nemo_div_curl"
    # Land masks of the vector Laplacian / biharmonic sites below.  "per_level"
    # (default) uses each level's own wet cells, faces and vertices, as NEMO's
    # dynldf_lev reads 3-D tmask/umask/vmask/fmask.  "surface" keeps the 2-D
    # surface masks at every level: a face or vertex closed at depth by a
    # topographic step stays open.
    _mask_levels = getattr(config, "lateral_viscosity_mask_levels", "per_level")
    if _mask_levels not in VALID_LATERAL_VISCOSITY_MASK_LEVELS:
        raise ValueError(
            "lateral_viscosity_mask_levels must be one of "
            f"{sorted(VALID_LATERAL_VISCOSITY_MASK_LEVELS)}, got "
            f"{_mask_levels!r}")
    if _mask_levels == "per_level" and _visc_op != "vector_laplacian":
        raise ValueError(
            "lateral_viscosity_mask_levels='per_level' selects the masks of "
            "the 'vector_laplacian' operator; got "
            f"lateral_viscosity_operator={_visc_op!r}")
    _vl_mask, _vl_u_mask, _vl_v_mask, _vl_vertex_mask = (
        mask, u_mask, v_mask, vertex_mask)
    if (_mask_levels == "per_level"
            and getattr(z_coord, "is_active", None) is not None):
        _vl_mask, _vl_u_mask, _vl_v_mask, _vl_vertex_mask = (
            per_level_viscosity_masks(
                z_coord.is_active, grid, mask, u_mask, v_mask, vertex_mask,
                u.dtype))
    # NEMO's lateral momentum BC (rn_shlat) lives in the VALUE of its f-mask:
    # a coastal vorticity point with any wet adjacent face takes rn_shlat
    # (dommsk.F90:209-215; 2 = no-slip), applied once to the vorticity.  It
    # needs NEMO's per-level masks and replaces the MITgcm side drag.
    if getattr(config, "lateral_side_bc", "free_slip") == "nemo_shlat":
        if _mask_levels != "per_level":
            raise ValueError(
                "lateral_side_bc='nemo_shlat' requires "
                "lateral_viscosity_mask_levels='per_level' (NEMO's f-mask "
                f"is built per level); got {_mask_levels!r}")
        _shlat = float(getattr(config, "lateral_shlat", 2.0))
        if not _shlat >= 0.0:
            raise ValueError(
                f"lateral_shlat must be >= 0 (NEMO dom_msk stops), got {_shlat!r}")
        if _vl_vertex_mask is None:
            _vl_vertex_mask = compute_vertex_mask(_vl_mask, grid=grid)
        _vl_vertex_mask = nemo_shlat_vertex_mask(
            _vl_vertex_mask, _vl_u_mask, _vl_v_mask, _shlat, grid=grid)
    _kdiss_fluxdiv_cell = None  # set by the flux-div A_h branch when _want_kdiss_flux

    def _biharmonic_op(uu, vv):
        """∇⁴ operator matched to the lateral-viscosity family: the component
        ``flux_divergence`` biharmonic (MITgcm-faithful per-component del4, stable)
        when ``lateral_viscosity_operator="flux_divergence"``, else the vector
        ``grad(div)−curl(curl)`` biharmonic."""
        if _use_flux_div:
            return flux_divergence_bilaplacian_cgrid(
                uu, vv, grid, mask=mask, u_mask=u_mask, v_mask=v_mask)
        # Thread the precomputed ``vertex_mask`` so the vector biharmonic reuses the
        # cached vertex mask instead of recomputing it (a per-step
        # ``compute_vertex_mask`` + N-S pole-BC halo) every call.
        return vector_bilaplacian_cgrid(
            uu, vv, grid, mask=_vl_mask, u_mask=_vl_u_mask,
            v_mask=_vl_v_mask, vertex_mask=_vl_vertex_mask)

    # lateral_viscosity_file_coastal="nemo_fmask": the read coefficient IS the
    # Laplacian magnitude with the boundary condition in its fmask, so A_h
    # must be 0 (it would otherwise also drive the scalar no-slip side drag).
    if _file_nemo_fmask and config.lateral_viscosity.A_h != 0.0:
        raise ValueError(
            "lateral_viscosity_file_coastal='nemo_fmask' takes the Laplacian "
            "magnitude and wall condition from the read ahmt/ahmf, so "
            "lateral_viscosity.A_h must be 0 (got "
            f"A_h={config.lateral_viscosity.A_h!r}).")
    if _use_nemo_div_curl and _ahm_source == "nemo_smag_blp":
        lv = config.lateral_viscosity
        if (lv.A_h != 0.0 or lv.B_h != 0.0 or lv.C_smag <= 0.0
                or lv.C_smag_lap != 0.0 or lv.C_leith != 0.0):
            raise ValueError(
                "lateral_viscosity_coefficient_source='nemo_smag_blp' "
                "requires A_h=B_h=C_smag_lap=C_leith=0 and C_smag>0")
        if _e3_weighting != "nemo_e3":
            raise ValueError(
                "lateral_viscosity_coefficient_source='nemo_smag_blp' "
                "requires lateral_viscosity_e3_weighting='nemo_e3'")
        if h_k is None:
            raise ValueError("NEMO Smagorinsky bilaplacian requires h_k")
        if _want_kdiss_flux:
            raise ValueError(
                "NEMO Smagorinsky bilaplacian K_diss_h is not implemented")
        _cell3 = getattr(z_coord, "is_active", None)
        if _cell3 is None:
            _cell3 = mask
        elif mask is not None:
            _cell3 = _cell3.astype(u.dtype) * mask[..., jnp.newaxis]
        _visc_vmask = vertex_mask
        if _cell3 is not None and _cell3.ndim == 3:
            _visc_vmask = jax.vmap(
                lambda m2: compute_vertex_mask(m2, grid=grid),
                in_axes=-1, out_axes=-1)(_cell3)
            if vertex_mask is not None:
                _visc_vmask = _visc_vmask * vertex_mask[..., jnp.newaxis]
        if nemo_smagorinsky_coefficient_override is None:
            _ahmt, _ahmf = nemo_smagorinsky_bilaplacian_coefficients_cgrid(
                u, v, grid, lv.C_smag, dt,
                minfac=1.0, maxfac=1.0, mask=mask, cell_mask=_cell3,
                u_mask=u_mask, v_mask=v_mask, vertex_mask=_visc_vmask)
        else:
            if (not isinstance(nemo_smagorinsky_coefficient_override, tuple)
                    or len(nemo_smagorinsky_coefficient_override) != 2):
                raise ValueError(
                    "NEMO Smagorinsky coefficient override must be an "
                    "(ahmt, ahmf) tuple")
            _ahmt, _ahmf = (
                jnp.asarray(value)
                for value in nemo_smagorinsky_coefficient_override)
            expected = (_cell3.shape, _visc_vmask.shape)
            if (_ahmt.shape, _ahmf.shape) != expected:
                raise ValueError(
                    "NEMO Smagorinsky coefficient override shapes differ: "
                    f"{(_ahmt.shape, _ahmf.shape)} != {expected}")
        diag_Cs_smag_u, diag_Cs_smag_v = (
            nemo_smagorinsky_bilaplacian_tendency_e3_cgrid(
                u, v, grid, _ahmt, _ahmf, h_k,
                mask=mask, u_mask=u_mask, v_mask=v_mask,
                vertex_mask=_visc_vmask,
                thickness_operands=ldf_thickness_operands,
                metric_reciprocal_operands=ldf_metric_reciprocal_operands))
        diag_Cs_smag_u, diag_Cs_smag_v = _apply_slope_foot(
            diag_Cs_smag_u, diag_Cs_smag_v)
        du_dt = du_dt + diag_Cs_smag_u
        dv_dt = dv_dt + diag_Cs_smag_v
    elif _use_nemo_div_curl and (_file_nemo_fmask
                                 or config.lateral_viscosity.A_h > 0):
        # NEMO dyn_ldf_lev_lap: coefficient ahmt(T)/ahmf(F) = ½·rn_Uv·MAX(e1,e2)
        # EMBEDDED inside div/curl (node 14). ``A_h`` here is NEMO's A_h_base =
        # ½·rn_Uv·R·Δλ (the DINO builder), so ½·rn_Uv = A_h / (R·Δλ). This branch
        # does its OWN latitude structure via MAX(e1,e2), so A_h_lat_scaling is
        # DELIBERATELY IGNORED here (NEMO owns the cos φ shape through MAX(e1,e2));
        # eq-boost / cap-boost / floor / B_h instead RAISE below (they would silently
        # double-scale or be silently dropped — vector-Laplacian extensions, not NEMO's).
        if (config.lateral_viscosity.A_h_eq_boost != 1.0
                or config.lateral_viscosity.A_h_lat_profile is not None
                or config.lateral_viscosity.A_h_cap_boost > 1.0
                or config.lateral_viscosity.A_h_floor > 0.0):
            raise ValueError(
                "lateral_viscosity_operator='nemo_div_curl' embeds NEMO's "
                "ahmt/ahmf = ½·rn_Uv·MAX(e1,e2) coefficient and does not support "
                "A_h_eq_boost / A_h_cap_boost / A_h_floor (vector-Laplacian "
                "extensions). Set them to their defaults."
            )
        if config.lateral_viscosity.B_h > 0:
            raise ValueError(
                "lateral_viscosity_operator='nemo_div_curl' implements only the "
                "harmonic Laplacian (NEMO ln_dynldf_lap); B_h biharmonic is not "
                "wired for this operator (DINO uses Laplacian only)."
            )
        if _ahm_source == "nemo_ahm_3d_file" and _want_kdiss_flux:
            raise ValueError(
                "lateral_viscosity_coefficient_source='nemo_ahm_3d_file' "
                "supplies a full (lat, lon, lev) coefficient; the flux-form "
                "K_diss_h diagnostic consumes a LATITUDE profile and would "
                "silently broadcast it. Not wired."
            )
        if (_ahm_source == "nemo_ahm_3d_file" and not _file_nemo_fmask
                and getattr(config, "lateral_side_bc", "free_slip") != "free_slip"):
            raise ValueError(
                "lateral_viscosity_coefficient_source='nemo_ahm_3d_file' "
                "cannot be combined with lateral_side_bc='no_slip': the side "
                "drag reads the SCALAR lateral_viscosity.A_h, which this "
                "source does not define (NEMO carries its lateral momentum "
                "boundary condition inside the read coefficient's fmask)."
            )
        if _ahm_source == "nemo_ahm_3d_file":
            # NEMO nn_ahm_ijk_t=-30 (ldfdyn.f90:348-353): no coefficient is
            # computed.  ahmt/ahmf are READ from eddy_viscosity_3D.nc, lateral-
            # boundary-exchanged by the read path and then masked, and the card
            # carries that result here.  rn_Uv is inert in NEMO's own -30 arm
            # (zah0, ldfdyn.f90:314, is never referenced inside it), so A_h's
            # MAGNITUDE is unused by this operator and only its positivity,
            # tested above, still selects the operator.  The no-slip side drag
            # does read the scalar A_h, which is why that combination is
            # refused above rather than silently taking a stale number.
            _ahmt = getattr(z_coord, "nemo_ldf_ahmt", None)
            _ahmf = getattr(z_coord, "nemo_ldf_ahmf", None)
            if _ahmt is None or _ahmf is None:
                raise ValueError(
                    "lateral_viscosity_coefficient_source='nemo_ahm_3d_file' "
                    "requires the card to carry NEMO's read coefficient on the "
                    "vertical coordinate (z_coord.nemo_ldf_ahmt / nemo_ldf_ahmf)."
                )
            _ahmt = jnp.asarray(_ahmt)
            _ahmf = jnp.asarray(_ahmf)
        else:
            if not (getattr(grid, "dlon", 0.0) and grid.dlon > 0.0):
                raise ValueError(
                    "lateral_viscosity_operator='nemo_div_curl' needs a lat-lon grid "
                    "with a scalar dlon (got dlon<=0; tripolar unsupported)."
                )
            _half_UM = (
                config.lateral_viscosity.A_h if _ahm_source == "nemo_constant"
                else config.lateral_viscosity.A_h / (grid.radius * grid.dlon))
            _ahmt, _ahmf = nemo_lateral_viscosity_coefficients(
                grid, _half_UM, constant=_ahm_source == "nemo_constant")
        # A 2-D surface vertex mask would leave zeta live at submerged walls.
        # Build per level from is_active; plain z-star coords
        # (no is_active) keep the 2-D mask bit-identically.
        # THIS MASK IS NOT NEMO's fmask.  It is the four-T-cell product, 0 or
        # 1.  NEMO's fmask carries the lateral momentum boundary condition in
        # its VALUE (rn_shlat, and a per-strait override: 0, 0.5, 1 or 2), and
        # ldf_dyn_init multiplies it into ahmf ONCE while dyn_ldf_lev then
        # reads ahmf as stored.  Under the read-file coefficient source that
        # boundary condition is therefore already inside ``_ahmf`` and this
        # second masking is a documented, MEASURED deviation, not a match --
        # see the round-9 receipt's OPEN item on downstream vertex masking.
        _visc_vmask = vertex_mask
        _act3 = getattr(z_coord, "is_active", None)
        if _act3 is not None:
            _cell3 = _act3.astype(u.dtype)
            if mask is not None:
                _cell3 = _cell3 * mask[..., jnp.newaxis]
            _vm3 = jax.vmap(
                lambda m2: compute_vertex_mask(m2, grid=grid),
                in_axes=-1, out_axes=-1)(_cell3)
            if vertex_mask is not None:
                _vm3 = _vm3 * vertex_mask[..., jnp.newaxis]
            _visc_vmask = _vm3
        # #1455: e3-weighting selector (already validated above: "off"
        # (default) keeps the existing horizontal-metrics-only div/curl
        # BIT-IDENTICAL; "nemo_e3" restores NEMO's e3u/e3v/e3f weighting,
        # dynldf_lev_rot_scheme.h90:22-29,41,51).
        _nl_umask, _nl_vmask, _nl_hvtx = u_mask, v_mask, None
        _nl_thickness_operands = ldf_thickness_operands
        if _file_nemo_fmask:
            # NEMO: ahmf already * fmask (0 land / 1 wet / rn_shlat coast), so
            # the vertex mask must not zero the coastal F points; per-level
            # face masks stand in for umask/vmask(jk) inside div/curl.
            _visc_vmask = (_ahmf > 0.0).astype(u.dtype)
            _fm3u, _fm3v = compute_face_masks_3d(z_coord.is_active, grid)
            _nl_umask = _fm3u.astype(u.dtype)
            _nl_vmask = _fm3v.astype(v.dtype)
        if _e3_weighting == "nemo_e3":
            if h_k is None:
                raise ValueError(
                    "lateral_viscosity_e3_weighting='nemo_e3' requires the "
                    "cell-centre layer thickness h_k to be passed to "
                    "_bc_horizontal_viscosity."
                )
            _r1_e1e2f = None
            if config.nemo_ldf_stored_f_area:
                # domhgr.f90:156 r1_e1e2f, read at dynldf_lev.f90:123.  NEMO's
                # F(j, i) is vertex [j+1, i+1]; vertex column 0 is F(:, n_lon-1)
                # and the south vertex row (a wall, ahmf = 0) repeats row 0.
                _raw = getattr(z_coord, "nemo_een_barotropic", None)
                if getattr(_raw, "e1f", None) is None or getattr(_raw, "e2f", None) is None:
                    raise ValueError(
                        "nemo_ldf_stored_f_area needs the card's raw e1f/e2f "
                        "(z_coord.nemo_een_barotropic)")
                _r1f = nemo_qco_r1_area_f(_raw, grid, u.dtype)
                _r1f = jnp.concatenate([_r1f[:1], _r1f], axis=0)
                _r1_e1e2f = jnp.concatenate([_r1f[:, -1:], _r1f], axis=1)
            if _file_nemo_fmask:
                # interior F: min-rule (== e3f_0 at all 3660598 wet F points of
                # domain_cfg); coastal F: NEMO's static e3f_0. ponytail: the
                # coastal value skips the z-star stretch (|eta|/H <~ 1e-3).
                _e3f0 = getattr(z_coord, "nemo_e3f_0", None)
                if _e3f0 is None:
                    raise ValueError(
                        "NEMO eddy_viscosity_3D path with nemo_e3 weighting "
                        "needs z_coord.nemo_e3f_0 for the coastal zcur.")
                _e3f_coast = _e3f0.astype(h_k.dtype)
                if ldf_thickness_operands is None:
                    _nl_hvtx = jnp.where(_vm3 > 0.0,
                                         min_cell_to_vertex(h_k, grid),
                                         _e3f_coast)
                else:
                    # The stage bundle already carries e3f (slot 3); put the
                    # coastal e3f_0 into that slot instead of a second h_vtx.
                    _ops = list(ldf_thickness_operands)
                    _ops[3] = jnp.where(_vm3 > 0.0, _ops[3], _e3f_coast)
                    _nl_thickness_operands = tuple(_ops)
            diag_Ah_lap_u, diag_Ah_lap_v = nemo_ldf_lap_viscosity_e3_cgrid(
                u, v, grid, _ahmt, _ahmf, h_k,
                mask=mask, u_mask=_nl_umask, v_mask=_nl_vmask,
                vertex_mask=_visc_vmask, h_vtx=_nl_hvtx,
                thickness_operands=_nl_thickness_operands,
                metric_reciprocal_operands=ldf_metric_reciprocal_operands,
                # nemo_fmask keeps the where-style zeta*(ahmf>0) mask
                # (vertex mask set above), exactly as the OMIP path ran.
                coefficient_fmask_already_applied=(
                    _ahm_source == "nemo_ahm_3d_file" and not _file_nemo_fmask),
                stored_r1_e1e2f=_r1_e1e2f,
                nemo_fold_rows=config.nemo_ldf_fold_rows)
        else:
            diag_Ah_lap_u, diag_Ah_lap_v = nemo_ldf_lap_viscosity_cgrid(
                u, v, grid, _ahmt, _ahmf,
                mask=mask, u_mask=_nl_umask, v_mask=_nl_vmask,
                vertex_mask=_visc_vmask)
        diag_Ah_lap_u, diag_Ah_lap_v = _apply_slope_foot(diag_Ah_lap_u, diag_Ah_lap_v)
        if _want_kdiss_flux:
            # cell-centre ahmt for the K_diss_h coefficient field. APPROXIMATION:
            # ``vector_laplacian_dissipation_cgrid`` credits ahmt·(div²+ζ²) whereas
            # this operator dissipates ahmt·div² + ahmf·ζ² (distinct T/F coeffs). On
            # the Mercator grid ahmf≈ahmt (adjacent rows, e1≈e2) so the ζ²-source is
            # mis-scaled by <~1% at high lat — diagnostic only (never du_dt/dv_dt),
            # and dormant unless kdiss_h_flux_form is on (NOT the DINO card).
            _ah_scale_center = _ahmt
        du_dt = du_dt + diag_Ah_lap_u
        dv_dt = dv_dt + diag_Ah_lap_v
    elif _use_flux_div and config.lateral_viscosity.A_h > 0:
        # Veros component-wise harmonic friction (``flux_divergence_viscosity_cgrid``)
        # applies the cos(lat) A_h scaling INSIDE the flux (Veros
        # ``enable_hor_friction_cos_scaling`` / ``hor_friction_cosPower``).  The
        # legoESM-specific A_h boosts (eq / polar-cap) and the A_h_floor are NOT part
        # of Veros's harmonic friction, so reject those combinations rather than
        # silently ignoring them (they would change answers without effect here).
        if config.lateral_viscosity.A_h_eq_boost != 1.0 or config.lateral_viscosity.A_h_lat_profile is not None or config.lateral_viscosity.A_h_cap_boost > 1.0 or config.lateral_viscosity.A_h_floor > 0.0:
            raise ValueError(
                "lateral_viscosity_operator='flux_divergence' (Veros harmonic "
                "friction) does not support A_h_eq_boost / A_h_cap_boost / A_h_floor "
                "(those are legoESM vector-Laplacian extensions, not part of Veros's "
                "operator). Set them to their defaults, or use "
                "lateral_viscosity_operator='vector_laplacian'."
            )
        _cos_p = config.lateral_viscosity.A_h_cos_power if config.lateral_viscosity.A_h_lat_scaling else 0
        # PER-LEVEL face masks (variable bathymetry): with only the 2-D
        # u_mask/v_mask the operator computes a flux across faces that are
        # CLOSED at depth at topographic steps — a spurious no-slip wall
        # stress (momentum leak into rock) whose dissipation the K_diss_h
        # diagnostic then credits to EKE (global_4deg yr-3 state: +6.7e12 W
        # = 37% of the production-path EKE source; probe_kdiss_3dmask.py).
        # Veros multiplies every flux by the per-level maskU/maskV
        # (friction.py:390-403) — free-slip at steps, zero credit.  Pass the
        # 3-D face masks (and per-level-masked velocities) instead.  Pure
        # z-star / flat bottom: masks are all-ones ⇒ bit-identical.
        if isinstance(z_coord, OceanPartialCellCoordinate):
            _fd_um3, _fd_vm3 = compute_face_masks_3d(z_coord.is_active, grid)
            _fd_um = _fd_um3.astype(u.dtype)
            _fd_vm = _fd_vm3.astype(v.dtype)
            _fd_u = u * _fd_um
            _fd_v = v * _fd_vm
        else:
            _fd_um, _fd_vm = u_mask, v_mask
            _fd_u, _fd_v = u, v
        diag_Ah_lap_u, diag_Ah_lap_v, _kdiss_fluxdiv_cell = (
            flux_divergence_viscosity_cgrid(
                _fd_u, _fd_v, grid, config.lateral_viscosity.A_h, cos_power=_cos_p,
                mask=mask, u_mask=_fd_um, v_mask=_fd_vm,
                want_dissipation=_want_kdiss_flux,
            )
        )
        diag_Ah_lap_u, diag_Ah_lap_v = _apply_slope_foot(diag_Ah_lap_u, diag_Ah_lap_v)
        du_dt = du_dt + diag_Ah_lap_u
        dv_dt = dv_dt + diag_Ah_lap_v
        if config.lateral_viscosity.B_h > 0:
            # Biharmonic matched to the operator family (component for
            # flux_divergence — MITgcm-faithful + stable; vector otherwise).
            bilap_u, bilap_v = _biharmonic_op(u, v)
            if config.lateral_viscosity.B_h_lat_scaling:
                scale_u, scale_v = biharmonic_scaling_factor(grid)
                diag_Bh_bilap_u = -config.lateral_viscosity.B_h * scale_u[:, None, None] * bilap_u
                diag_Bh_bilap_v = -config.lateral_viscosity.B_h * scale_v[:, None, None] * bilap_v
            else:
                diag_Bh_bilap_u = -config.lateral_viscosity.B_h * bilap_u
                diag_Bh_bilap_v = -config.lateral_viscosity.B_h * bilap_v
            diag_Bh_bilap_u, diag_Bh_bilap_v = _apply_slope_foot(
                diag_Bh_bilap_u, diag_Bh_bilap_v)
            du_dt = du_dt + diag_Bh_bilap_u
            dv_dt = dv_dt + diag_Bh_bilap_v
    elif config.lateral_viscosity.A_h > 0 and config.lateral_viscosity.B_h > 0:
        # Both A_h Laplacian and B_h biharmonic active: the biharmonic's
        # *inner* vector Laplacian is identical to the explicit A_h
        # vector Laplacian, so compute ∇²(u, v) ONCE and feed it to
        # both branches.  Saves one full vector_laplacian_cgrid call
        # (1 div + 1 curl + 2 gradients + 2 gradient_curl_to_*) per
        # RHS evaluation.
        # NOTE: uses total velocity u, v (not u_prime) so the depth-
        # averaged viscous tendency damps the barotropic mode via F_slow.
        _vlap_u, _vlap_v = vector_laplacian_cgrid(
            u, v, grid,
            mask=_vl_mask, u_mask=_vl_u_mask, v_mask=_vl_v_mask,
            vertex_mask=_vl_vertex_mask)
        if config.lateral_viscosity.A_h_lat_scaling:
            _floor = config.lateral_viscosity.A_h_floor / config.lateral_viscosity.A_h if config.lateral_viscosity.A_h_floor > 0 else 0.0
            lap_scale_u, lap_scale_v = laplacian_scaling_factor(
                grid, power=config.lateral_viscosity.A_h_cos_power, floor=_floor)
            if config.lateral_viscosity.A_h_eq_boost != 1.0:
                eb_u, eb_v = equatorial_boost_factor(
                    grid, config.lateral_viscosity.A_h_eq_sigma_deg, config.lateral_viscosity.A_h_eq_boost)
                lap_scale_u = lap_scale_u * eb_u
                lap_scale_v = lap_scale_v * eb_v
            if _prof_u is not None:
                lap_scale_u = lap_scale_u * _prof_u
                lap_scale_v = lap_scale_v * _prof_v
            if config.lateral_viscosity.A_h_cap_boost > 1.0:
                cap_u, cap_v = polar_cap_boost_factor(
                    grid, config.lateral_viscosity.A_h_cap_lat_deg,
                    config.lateral_viscosity.A_h_cap_boost, config.lateral_viscosity.A_h_cap_width_deg)
                lap_scale_u = lap_scale_u * cap_u
                lap_scale_v = lap_scale_v * cap_v
            lap_scale_u, lap_scale_v = _floor_after_reduction(lap_scale_u, lap_scale_v)
            diag_Ah_lap_u = config.lateral_viscosity.A_h * lap_scale_u[:, None, None] * _vlap_u
            diag_Ah_lap_v = config.lateral_viscosity.A_h * lap_scale_v[:, None, None] * _vlap_v
            if _want_kdiss_flux:
                _ah_scale_center = config.lateral_viscosity.A_h * lap_scale_u
        elif (config.lateral_viscosity.A_h_eq_boost != 1.0
              or config.lateral_viscosity.A_h_lat_profile is not None
              or config.lateral_viscosity.A_h_cap_boost > 1.0):
            scale_u = jnp.ones((grid.lat.shape[0],), dtype=grid.lat.dtype)
            scale_v = jnp.ones((grid.lat.shape[0] + 1,), dtype=grid.lat.dtype)
            if config.lateral_viscosity.A_h_eq_boost != 1.0:
                eb_u, eb_v = equatorial_boost_factor(
                    grid, config.lateral_viscosity.A_h_eq_sigma_deg, config.lateral_viscosity.A_h_eq_boost)
                scale_u = scale_u * eb_u
                scale_v = scale_v * eb_v
            if _prof_u is not None:
                scale_u = scale_u * _prof_u
                scale_v = scale_v * _prof_v
            if config.lateral_viscosity.A_h_cap_boost > 1.0:
                cap_u, cap_v = polar_cap_boost_factor(
                    grid, config.lateral_viscosity.A_h_cap_lat_deg,
                    config.lateral_viscosity.A_h_cap_boost, config.lateral_viscosity.A_h_cap_width_deg)
                scale_u = scale_u * cap_u
                scale_v = scale_v * cap_v
            scale_u, scale_v = _floor_after_reduction(scale_u, scale_v)
            diag_Ah_lap_u = config.lateral_viscosity.A_h * scale_u[:, None, None] * _vlap_u
            diag_Ah_lap_v = config.lateral_viscosity.A_h * scale_v[:, None, None] * _vlap_v
            if _want_kdiss_flux:
                _ah_scale_center = config.lateral_viscosity.A_h * scale_u
        else:
            diag_Ah_lap_u = config.lateral_viscosity.A_h * _vlap_u
            diag_Ah_lap_v = config.lateral_viscosity.A_h * _vlap_v
            if _want_kdiss_flux:
                _ah_scale_center = config.lateral_viscosity.A_h * jnp.ones(
                    (grid.lat.shape[0],), dtype=grid.lat.dtype)
        diag_Ah_lap_u, diag_Ah_lap_v = _apply_slope_foot(diag_Ah_lap_u, diag_Ah_lap_v)
        du_dt = du_dt + diag_Ah_lap_u
        dv_dt = dv_dt + diag_Ah_lap_v
        bilap_u, bilap_v = vector_laplacian_cgrid(
            _vlap_u, _vlap_v, grid,
            mask=_vl_mask, u_mask=_vl_u_mask, v_mask=_vl_v_mask,
            vertex_mask=_vl_vertex_mask)
        if config.lateral_viscosity.B_h_lat_scaling:
            scale_u, scale_v = biharmonic_scaling_factor(grid)
            diag_Bh_bilap_u = -config.lateral_viscosity.B_h * scale_u[:, None, None] * bilap_u
            diag_Bh_bilap_v = -config.lateral_viscosity.B_h * scale_v[:, None, None] * bilap_v
        else:
            diag_Bh_bilap_u = -config.lateral_viscosity.B_h * bilap_u
            diag_Bh_bilap_v = -config.lateral_viscosity.B_h * bilap_v
        diag_Bh_bilap_u, diag_Bh_bilap_v = _apply_slope_foot(diag_Bh_bilap_u, diag_Bh_bilap_v)
        du_dt = du_dt + diag_Bh_bilap_u
        dv_dt = dv_dt + diag_Bh_bilap_v
    elif config.lateral_viscosity.A_h > 0:
        vlap_u, vlap_v = vector_laplacian_cgrid(
            u, v, grid,
            mask=_vl_mask, u_mask=_vl_u_mask, v_mask=_vl_v_mask,
            vertex_mask=_vl_vertex_mask)
        if config.lateral_viscosity.A_h_lat_scaling:
            _floor = config.lateral_viscosity.A_h_floor / config.lateral_viscosity.A_h if config.lateral_viscosity.A_h_floor > 0 else 0.0
            lap_scale_u, lap_scale_v = laplacian_scaling_factor(
                grid, power=config.lateral_viscosity.A_h_cos_power, floor=_floor)
            if config.lateral_viscosity.A_h_eq_boost != 1.0:
                eb_u, eb_v = equatorial_boost_factor(
                    grid, config.lateral_viscosity.A_h_eq_sigma_deg, config.lateral_viscosity.A_h_eq_boost)
                lap_scale_u = lap_scale_u * eb_u
                lap_scale_v = lap_scale_v * eb_v
            if _prof_u is not None:
                lap_scale_u = lap_scale_u * _prof_u
                lap_scale_v = lap_scale_v * _prof_v
            if config.lateral_viscosity.A_h_cap_boost > 1.0:
                cap_u, cap_v = polar_cap_boost_factor(
                    grid, config.lateral_viscosity.A_h_cap_lat_deg,
                    config.lateral_viscosity.A_h_cap_boost, config.lateral_viscosity.A_h_cap_width_deg)
                lap_scale_u = lap_scale_u * cap_u
                lap_scale_v = lap_scale_v * cap_v
            lap_scale_u, lap_scale_v = _floor_after_reduction(lap_scale_u, lap_scale_v)
            diag_Ah_lap_u = config.lateral_viscosity.A_h * lap_scale_u[:, None, None] * vlap_u
            diag_Ah_lap_v = config.lateral_viscosity.A_h * lap_scale_v[:, None, None] * vlap_v
            if _want_kdiss_flux:
                _ah_scale_center = config.lateral_viscosity.A_h * lap_scale_u
        elif (config.lateral_viscosity.A_h_eq_boost != 1.0
              or config.lateral_viscosity.A_h_lat_profile is not None
              or config.lateral_viscosity.A_h_cap_boost > 1.0):
            scale_u = jnp.ones((grid.lat.shape[0],), dtype=grid.lat.dtype)
            scale_v = jnp.ones((grid.lat.shape[0] + 1,), dtype=grid.lat.dtype)
            if config.lateral_viscosity.A_h_eq_boost != 1.0:
                eb_u, eb_v = equatorial_boost_factor(
                    grid, config.lateral_viscosity.A_h_eq_sigma_deg, config.lateral_viscosity.A_h_eq_boost)
                scale_u = scale_u * eb_u
                scale_v = scale_v * eb_v
            if _prof_u is not None:
                scale_u = scale_u * _prof_u
                scale_v = scale_v * _prof_v
            if config.lateral_viscosity.A_h_cap_boost > 1.0:
                cap_u, cap_v = polar_cap_boost_factor(
                    grid, config.lateral_viscosity.A_h_cap_lat_deg,
                    config.lateral_viscosity.A_h_cap_boost, config.lateral_viscosity.A_h_cap_width_deg)
                scale_u = scale_u * cap_u
                scale_v = scale_v * cap_v
            scale_u, scale_v = _floor_after_reduction(scale_u, scale_v)
            diag_Ah_lap_u = config.lateral_viscosity.A_h * scale_u[:, None, None] * vlap_u
            diag_Ah_lap_v = config.lateral_viscosity.A_h * scale_v[:, None, None] * vlap_v
            if _want_kdiss_flux:
                _ah_scale_center = config.lateral_viscosity.A_h * scale_u
        else:
            diag_Ah_lap_u = config.lateral_viscosity.A_h * vlap_u
            diag_Ah_lap_v = config.lateral_viscosity.A_h * vlap_v
            if _want_kdiss_flux:
                _ah_scale_center = config.lateral_viscosity.A_h * jnp.ones(
                    (grid.lat.shape[0],), dtype=grid.lat.dtype)
        diag_Ah_lap_u, diag_Ah_lap_v = _apply_slope_foot(diag_Ah_lap_u, diag_Ah_lap_v)
        du_dt = du_dt + diag_Ah_lap_u
        dv_dt = dv_dt + diag_Ah_lap_v
    elif (config.lateral_viscosity.B_h > 0
          or getattr(config.lateral_viscosity, "B_h_gamma0", 0.0) > 0):
        _validate_biharmonic_gamma0(config.lateral_viscosity, grid)
        if getattr(config.lateral_viscosity, "B_h_gamma0", 0.0) > 0:
            # FESOM2 gamma0*h^3 on the LOCAL face size (2-D metrics), in the
            # CONSERVATIVE two-stage form -nabla^2( B(x) nabla^2 (u, v) ): the
            # coefficient sits between the two vector Laplacians as in FESOM's
            # coefficient-weighted stages, so the term is dissipative
            # (integral of u . tendency = -integral of B |nabla^2 u|^2 <= 0);
            # B(x) times the completed bilaplacian is not (codex batch-2 P1).
            coef_u, coef_v = biharmonic_gamma0_coefficients(
                grid, config.lateral_viscosity.B_h_gamma0)
            vlap_u, vlap_v = vector_laplacian_cgrid(
                u, v, grid, mask=_vl_mask, u_mask=_vl_u_mask, v_mask=_vl_v_mask,
                vertex_mask=_vl_vertex_mask)
            coef_u = coef_u.astype(vlap_u.dtype)
            coef_v = coef_v.astype(vlap_v.dtype)
            if vlap_u.ndim != 2:
                coef_u = coef_u[:, :, None]
                coef_v = coef_v[:, :, None]
            bilap_u, bilap_v = vector_laplacian_cgrid(
                coef_u * vlap_u, coef_v * vlap_v, grid,
                mask=_vl_mask, u_mask=_vl_u_mask, v_mask=_vl_v_mask,
                vertex_mask=_vl_vertex_mask)
            diag_Bh_bilap_u = -bilap_u
            diag_Bh_bilap_v = -bilap_v
        elif config.lateral_viscosity.B_h_lat_scaling:
            bilap_u, bilap_v = _biharmonic_op(u, v)
            # Scale biharmonic coefficient with (cos(lat)/cos_max)^4 to prevent
            # CFL violation near poles where dx shrinks (MOM6 convention).
            scale_u, scale_v = biharmonic_scaling_factor(grid)
            diag_Bh_bilap_u = -config.lateral_viscosity.B_h * scale_u[:, None, None] * bilap_u
            diag_Bh_bilap_v = -config.lateral_viscosity.B_h * scale_v[:, None, None] * bilap_v
        else:
            bilap_u, bilap_v = _biharmonic_op(u, v)
            diag_Bh_bilap_u = -config.lateral_viscosity.B_h * bilap_u
            diag_Bh_bilap_v = -config.lateral_viscosity.B_h * bilap_v
        diag_Bh_bilap_u, diag_Bh_bilap_v = _apply_slope_foot(diag_Bh_bilap_u, diag_Bh_bilap_v)
        du_dt = du_dt + diag_Bh_bilap_u
        dv_dt = dv_dt + diag_Bh_bilap_v

    # No-slip lateral walls (MITgcm no_slip_sides): ADD the wall side-drag on top
    # of the (free-slip) harmonic flux operator, exactly as MITgcm adds
    # MOM_U_SIDEDRAG on top of MOM_U_DEL2U. Free-slip (the default) adds nothing.
    _side_bc = getattr(config, "lateral_side_bc", "free_slip")
    if _side_bc not in VALID_LATERAL_SIDE_BC:
        raise ValueError(
            f"lateral_side_bc must be one of {sorted(VALID_LATERAL_SIDE_BC)}, "
            f"got {_side_bc!r}"
        )
    if _side_bc == "no_slip" and config.lateral_viscosity.A_h > 0:
        if config.lateral_viscosity.A_h_eq_boost != 1.0:
            # codex 9430935 MAJOR-3: the side-drag takes a SCALAR A_h and
            # would silently ignore the equatorial shaping -- refuse rather
            # than run two different viscosities under one name.  (The
            # pre-existing lat-scaling inconsistency of this term is
            # documented above; the new shaping must not extend it.)
            raise ValueError(
                'lateral_side_bc="no_slip" does not support A_h_eq_boost '
                "!= 1 (the wall side-drag would keep the unshaped A_h); "
                "use free_slip or leave the equatorial shaping off.")
        du_drag, dv_drag = no_slip_sidedrag_cgrid(
            u, v, grid, config.lateral_viscosity.A_h, u_mask=u_mask, v_mask=v_mask, mask=mask)
        du_drag, dv_drag = _apply_slope_foot(du_drag, dv_drag)
        du_dt = du_dt + du_drag
        dv_dt = dv_dt + dv_drag

    if (config.lateral_viscosity.C_smag > 0
            and _ahm_source != "nemo_smag_blp"):
        smag_u, smag_v = smagorinsky_biharmonic_tendency_cgrid(
            u, v, grid, config.lateral_viscosity.C_smag,
            mask=mask, u_mask=u_mask, v_mask=v_mask)
        diag_Cs_smag_u = -smag_u
        diag_Cs_smag_v = -smag_v
        diag_Cs_smag_u, diag_Cs_smag_v = _apply_slope_foot(diag_Cs_smag_u, diag_Cs_smag_v)
        du_dt = du_dt + diag_Cs_smag_u
        dv_dt = dv_dt + diag_Cs_smag_v

    if config.lateral_viscosity.C_smag_lap > 0:  # #501: nested LateralViscosityConfig
        # Laplacian Smagorinsky: flow-adaptive viscosity via the
        # energy-stable stress-tensor operator.  A_smag = (C·dx)²·|D|
        # at both h-points (cell centers) and q-points (vertices).
        # Uses viscous_tendency_cgrid which is the exact discrete
        # adjoint of the strain rate — guarantees energy dissipation
        # for any non-negative spatially varying coefficient.
        D_T, D_S = strain_rate_cgrid(u, v, grid,
                                      mask=mask, u_mask=u_mask, v_mask=v_mask)
        A_smag_h = smagorinsky_viscosity_cgrid(
            u, v, grid, config.lateral_viscosity.C_smag_lap,
            mask=mask, u_mask=u_mask, v_mask=v_mask)
        A_smag_q = smagorinsky_viscosity_q_cgrid(
            D_T, D_S, grid, config.lateral_viscosity.C_smag_lap, mask=mask)
        # Per-cell viscosity ceiling on the Laplacian-Smagorinsky coefficient.
        # A_smag = (C*dx)^2 * |D| grows without bound at sharp jets (|D| large)
        # and self-CFL-violates there -- the western-boundary-current cold-start
        # blowup. Cap A_smag at ``safety * area * cos^2(lat) / dt`` (see
        # ``laplacian_smag_cfl_cap``) -- a TUNED ceiling that supplies the
        # MAXIMUM stabilising viscosity to the under-resolved WBC jets while
        # leaving the quiescent interior untouched (the resolution-appropriate
        # analogue of NEMO's WBC-enhanced eddy_viscosity_3D). NOTE: the stricter
        # rectangular CFL bound safety/(dt*(1/dx^2+1/dy^2)) STARVES the WBC and
        # blew up the eORCA025 cold-start (job 8126978) -- the larger area*cos^2
        # ceiling is what the cold start needs (empirically validated).
        if config.lateral_viscosity.smag_cfl_safety > 0.0:
            _cap_h, _cap_q = laplacian_smag_cfl_cap(
                grid, dt, config.lateral_viscosity.smag_cfl_safety)
            A_smag_h = jnp.minimum(
                A_smag_h, _cap_h[..., None] if A_smag_h.ndim == 3 else _cap_h)
            A_smag_q = jnp.minimum(
                A_smag_q, _cap_q[..., None] if A_smag_q.ndim == 3 else _cap_q)
        _smag_lap_u, _smag_lap_v = viscous_tendency_cgrid(
            u, v, grid, A_smag_h, A_smag_q,
            mask=mask, u_mask=u_mask, v_mask=v_mask)
        _smag_lap_u, _smag_lap_v = _apply_slope_foot(_smag_lap_u, _smag_lap_v)
        du_dt = du_dt + _smag_lap_u
        dv_dt = dv_dt + _smag_lap_v
        # Accumulate into the Smagorinsky diagnostic bucket
        diag_Cs_smag_u = diag_Cs_smag_u + _smag_lap_u
        diag_Cs_smag_v = diag_Cs_smag_v + _smag_lap_v

    if config.lateral_viscosity.C_leith > 0:
        leith_u, leith_v = leith_biharmonic_tendency_cgrid(
            u, v, grid, config.lateral_viscosity.C_leith,
            modified=config.lateral_viscosity.C_leith_modified,
            mask=mask, u_mask=u_mask, v_mask=v_mask)
        diag_Cl_leith_u = -leith_u
        diag_Cl_leith_v = -leith_v
        diag_Cl_leith_u, diag_Cl_leith_v = _apply_slope_foot(diag_Cl_leith_u, diag_Cl_leith_v)
        du_dt = du_dt + diag_Cl_leith_u
        dv_dt = dv_dt + diag_Cl_leith_v

    # --- 10a'. OM4p25 lateral-friction closure (Silvestri 2024 "SM2"). ---
    # A self-contained Laplacian+biharmonic max(Smag,static) closure; when
    # selected it is the SOLE lateral friction (the recipe zeros A_h/B_h/
    # C_smag/C_leith). Returns the combined tendency (already Laplacian +
    # (−biharmonic)); accumulated into the Smagorinsky diagnostic bucket.
    if config.lateral_friction_scheme == "om4p25":
        _om = config.omp25 if config.omp25 is not None else OMp25Config()
        _res_fn = None
        if getattr(_om, "resolution_function", "taper") == "mom6_step_wkb":
            if T is None or S is None or h_k is None:
                raise ValueError('resolution_function="mom6_step_wkb" needs T, S and h_k')
            _eos = make_eos_fn(config.eos, getattr(config, "eos_linear", None),
                               eos_nemo_seos=getattr(config, "eos_nemo_seos", None))
            _wet = h_k > 0.0 if mask is None else (h_k > 0.0) & (mask[..., jnp.newaxis] > 0.5)
            _c1 = wkb_first_baroclinic_wave_speed(T, S, h_k, _wet, _eos,
                                                  config.rho_0, config.g,
                                                  width=_om.smooth_width)
            _res_fn = om4_resolution_function(_c1, grid, mask=mask, coef=_om.res_coef,
                                              gill_equatorial=_om.gill_equatorial_ld,
                                              width=_om.smooth_width)
        elif getattr(_om, "resolution_function", "taper") != "taper":
            raise ValueError(f"omp25.resolution_function must be 'taper' or 'mom6_step_wkb', "
                             f"got {_om.resolution_function!r}")
        om_u, om_v = om4p25_lateral_friction_tendency_cgrid(
            u, v, grid, C2=_om.C2, Cu2=_om.Cu2, C4=_om.C4, Cu4=_om.Cu4,
            deformation_radius=_om.deformation_radius_m,
            mask=mask, u_mask=u_mask, v_mask=v_mask,
            Kh_sin_lat=getattr(_om, "Kh_sin_lat", 0.0), Kh_sin_power=getattr(_om, "Kh_sin_power", 4.0),
            bound_coriolis_vel=getattr(_om, "bound_coriolis_vel", 0.0), resolution_fn=_res_fn,
            bound_coef=getattr(_om, "bound_coef", 0.0), dt=dt, nu2_sponge_h=sponge_visc2,
            smooth_width=_om.smooth_width)
        om_u, om_v = _apply_slope_foot(om_u, om_v)
        du_dt = du_dt + om_u
        dv_dt = dv_dt + om_v
        diag_Cs_smag_u = diag_Cs_smag_u + om_u
        diag_Cs_smag_v = diag_Cs_smag_v + om_v

    # --- 10a''. QG-Leith harmonic viscosity (Silvestri 2024 "QG2"). ---
    # Sole lateral friction when selected (recipe zeros A_h/B_h/C_smag/C_leith);
    # accumulated into the Leith diagnostic bucket.
    if config.lateral_friction_scheme == "qg_leith":
        # Full QG2 (B5b): pass the buoyancy (from the density anomaly) + layer
        # thicknesses so the operator adds the baroclinic stretching term. Gated
        # by config.qg_leith_stretching (default barotropic, backward-compatible).
        _b = None
        if getattr(config, "qg_leith_stretching", False) and rho_prime is not None:
            # Buoyancy b = -g·ρ'/ρ₀ (the g/ρ₀ factor cancels in f·∇b/N², but the
            # SIGN sets N²=∂b/∂z > 0 for a stable column, which the N² floor needs).
            _b = -(config.g / config.rho_0) * rho_prime
        qgl_u, qgl_v = qg_leith_viscosity_tendency_cgrid(
            u, v, grid, C_qgleith=config.qg_leith_coeff,
            buoyancy=_b, h_k=(h_k if _b is not None else None),
            deformation_radius=config.qg_leith_deformation_radius_m,
            mask=mask, u_mask=u_mask, v_mask=v_mask)
        qgl_u, qgl_v = _apply_slope_foot(qgl_u, qgl_v)
        du_dt = du_dt + qgl_u
        dv_dt = dv_dt + qgl_v
        diag_Cl_leith_u = diag_Cl_leith_u + qgl_u
        diag_Cl_leith_v = diag_Cl_leith_v + qgl_v

    # --- 10b. Meridional-only Laplacian viscosity ---
    # Scalar d²/dy² applied directly at faces, targeting the 2Δy mode
    # without damping zonal flow.  Useful on lat-lon grids with large
    # dx/dy anisotropy where isotropic A_h over-damps zonal structure.
    # Acts on total velocity (like the main viscosity block above).
    _A_h_merid = config.lateral_viscosity.A_h_merid
    if _A_h_merid > 0:
        _dy = grid.radius * (grid.lat[1] - grid.lat[0])  # constant
        _inv_dy2 = 1.0 / (_dy * _dy)
        # u: d²u/dy² at u-faces (u has shape n_lat, n_lon+1, nlev)
        # Mask u at land faces before differencing to avoid reading
        # land zeros as no-slip boundary (free-slip: land neighbors
        # should not contribute to the stencil).
        _u_masked = u * u_mask[:, :, jnp.newaxis]
        _u_pad = jnp.pad(_u_masked, ((1, 1), (0, 0), (0, 0)))
        _d2u_dy2 = (_u_pad[2:, :, :] - 2.0 * _u_pad[1:-1, :, :] +
                    _u_pad[:-2, :, :]) * _inv_dy2
        _merid_u, _ = _apply_slope_foot(_A_h_merid * _d2u_dy2,
                                         jnp.zeros_like(_d2u_dy2))
        du_dt = du_dt + _merid_u * u_mask[:, :, jnp.newaxis]
        # v: d²v/dy² at v-faces (v has shape n_lat+1, n_lon, nlev)
        _v_masked = v * v_mask[:, :, jnp.newaxis]
        _v_pad = jnp.pad(_v_masked, ((1, 1), (0, 0), (0, 0)))
        _d2v_dy2 = (_v_pad[2:, :, :] - 2.0 * _v_pad[1:-1, :, :] +
                    _v_pad[:-2, :, :]) * _inv_dy2
        _, _merid_v = _apply_slope_foot(jnp.zeros_like(_d2v_dy2),
                                         _A_h_merid * _d2v_dy2)
        dv_dt = dv_dt + _merid_v * v_mask[:, :, jnp.newaxis]

    # FAITHFUL positive-definite K_diss_h dissipation density [m²/s³] at cell
    # centres (Veros analogue), built ONLY when source_kdiss_h + kdiss_h_flux_form
    # are on AND the A_h Laplacian is active (the EKE source covers the A_h lateral
    # friction, mirroring Veros's K_diss_h from harmonic_friction; B_h/Smag/Leith
    # are not part of Veros's ACC K_diss_h).  The dissipation form is PAIRED to the
    # operator (consistency with #41):
    #   - "flux_divergence": the component-wise A_h·|∇u|² = 0.5·Σ(Δu·flux)
    #     (Veros ``calc_diss_u``/``calc_diss_v``), built from the SAME face fluxes the
    #     flux-div operator forms (``_kdiss_fluxdiv_cell`` above) — so selecting the
    #     operator gives Veros's EXACT friction AND its EXACT EKE source.
    #   - "vector_laplacian" (default): the Helmholtz A_h·(div²+ζ²)
    #     (``vector_laplacian_dissipation_cgrid``), using the SAME cell-centre A_h×scale
    #     field (cos-power / eq-boost / cap-boost / slope-foot) applied to the vector
    #     tendency.  ``None`` otherwise → the dynamical (clamped) source path is used.
    kdiss_h_cell = None
    if _want_kdiss_flux and _use_flux_div:
        # Component-wise dissipation already built by the flux-div operator from its
        # own face fluxes (None if the A_h Laplacian was inactive).  Slope-foot: the
        # ACC recipe (the only flux-form-K_diss_h path) has slope_foot_alpha=0, so no
        # slope-foot rescaling is needed; with slope-foot on the boosted dissipation
        # would be a localized approximation (same caveat as the vector path).
        kdiss_h_cell = _kdiss_fluxdiv_cell
    elif _want_kdiss_flux and _ah_scale_center is not None:
        _A_h_center = _ah_scale_center
        if _slope_E_center is not None:
            # Cell-centre slope-foot enhancement (3-D); broadcast the lat profile.
            # NB: the applied viscous tendency uses the face-interpolated slope-foot
            # factor (_slope_E_u/_slope_E_v), so this cell-centre form is exact for
            # the energy only where slope-foot is inactive (factor==1) — the ACC
            # recipe (the only oracle path using the flux form) has slope_foot_alpha
            # =0, so it is exact there; with slope-foot on it is a localized
            # bottom-cell approximation of the boosted dissipation.
            _A_h_center = _A_h_center[:, jnp.newaxis, jnp.newaxis] * _slope_E_center
        # Same masks as the vector-Laplacian tendency it credits (per level
        # under lateral_viscosity_mask_levels="per_level").
        kdiss_h_cell = vector_laplacian_dissipation_cgrid(
            u, v, grid, _A_h_center,
            mask=_vl_mask, u_mask=_vl_u_mask, v_mask=_vl_v_mask)
    return (du_dt, dv_dt, diag_Ah_lap_u, diag_Ah_lap_v, diag_Bh_bilap_u,
            diag_Bh_bilap_v, diag_Cs_smag_u, diag_Cs_smag_v, diag_Cl_leith_u,
            diag_Cl_leith_v, kdiss_h_cell)


def nemo_ice_ocean_top_drag_coeff_faces(rCdU_ice, grid, *, dtype=None,
                                        rCdU_bot=None):
    """SI3's recorded ``rCdU_ice`` mapped to NEMO U/V coefficients.

    ``rCdU_ice`` is NEMO's non-positive T-point coefficient [m/s].  The
    returned arrays retain NEMO's non-positive sign and statement boundaries:
    round the T-point value, round each neighbour sum, add the bottom pair,
    then multiply by one half (``dynspg_ts.f90:1431-1432``).  Without
    ``rCdU_bot`` (G5: ln_drg_OFF) the bottom pair is an explicit zero, which
    is load-bearing for NEMO's positive signed zeros.  With it (NEMO's
    non-positive T-point ``rCdU_bot``, G7) the bottom pair is formed by the
    same maps.  The V map applies the scalar T-pivot fold exchange before the
    northern face.  ``sum_u``/``sum_v`` and ``r_cdu`` stay the top pair alone.
    """

    def pairs(field):
        field = nemo_source_round(jnp.asarray(field, dtype=dtype))
        if field.ndim != 2:
            raise ValueError(
                "top/bottom drag coefficients must be 2-D T-point fields; "
                f"got shape {field.shape}")
        lon = pad_lon_cgrid(field, halo=1)
        return (field, nemo_source_round(lon[:, :-1] + lon[:, 1:]),
                interp_to_v_points(field, grid, nemo_source_sum=True))

    r_cdu, sum_u, sum_v = pairs(rCdU_ice)
    if rCdU_bot is None:
        # pCdU = .5*((rCdU_bot pair) + (rCdU_top pair)); rCdU_bot is +0 on G5.
        # XLA may eliminate ``+ 0`` under jit and retain the top pair's ``-0``.
        # Materialize NEMO's positive zero explicitly before the final multiply.
        sum_u = jnp.where(sum_u == 0.0, jnp.abs(sum_u), sum_u)
        sum_v = jnp.where(sum_v == 0.0, jnp.abs(sum_v), sum_v)
        bot_u, bot_v = jnp.zeros_like(sum_u), jnp.zeros_like(sum_v)
    else:
        _, bot_u, bot_v = pairs(rCdU_bot)
    coeff_u = nemo_source_round(
        0.5 * nemo_source_round(bot_u + sum_u))
    coeff_v = nemo_source_round(
        0.5 * nemo_source_round(bot_v + sum_v))
    return coeff_u, coeff_v, sum_u, sum_v, r_cdu


def nemo_drg_residual_increment(r1_h, cdu, u_k, u_b):
    """dyn_drg_init's increment (dynspg_ts.f90:1462-1463, :1487-1488):
    ``(r1_hu_0/(1+r3u)) * r1_2*(pair) * (puu(k,Kmm) - puu_b(Kmm))`` with
    NEMO's statement roundings; ``cdu`` is the halved pair, ``u_b`` the
    carried barotropic velocity."""
    return nemo_source_round(
        nemo_source_round(r1_h * cdu) * nemo_source_round(u_k - u_b))


def nemo_dynzdf_drag_rhs(zdt_2, pair_sum, u_b, e3):
    """dyn_zdf's barotropic drag RHS term as written (dynzdf.f90:166-169,
    :175-178): ``zDt_2 * (rCdU(ji+1)+rCdU(ji)) * uu_b(Kaa) / e3u(iku)``;
    ``pair_sum`` is 2-D, ``u_b`` and ``e3`` carry the level axis."""
    return nemo_source_round(nemo_source_round(
        nemo_source_round(zdt_2 * pair_sum)[..., None] * u_b) / e3)


def nemo_bottom_drag_rate_faces(
    u, v, h_k, z_coord, config, grid, *, return_cell_rate=False,
):
    """NEMO zdfdrg non-linear/log-layer bottom-drag rate at u/v faces,
    PLUS the partial-cell bottom-level indicator mask at those faces.

    Factored out of :func:`_bc_bottom_drag` (#1226) so the implicit
    vertical-mixing stage (``ocean_model_latlon_cgrid._apply_implicit_vertical_mixing``,
    ``zdf_drag_in_matrix``) can reuse the IDENTICAL NEMO ``rCdU_bot``-at-faces
    transcription instead of re-deriving it — the two sites would otherwise
    silently drift apart (CLAUDE.md "no duplicate numerics").

    Transcribes zdfdrg.F90 zdf_drg_nonlin (rCdU_bot at t-points) + dynzdf.F90
    "zCdu = 0.5*(rCdU_bot(ji+1,jj)+rCdU_bot(ji,jj))" (t-point -> u/v face
    2-point average).  Requires ``z_coord`` to be an
    :class:`OceanPartialCellCoordinate` (DINO's ``masked_zco`` always is) —
    the non-partial flat-bottom case is not needed by any drag-in-matrix
    caller today and is intentionally NOT covered here (``_bc_bottom_drag``
    keeps its own flat-bottom ``[..., -1]`` branch for that case).

    Returns
    -------
    r_eff_u, r_eff_v : jax.Array, shape (n_lat, n_lon+1) / (n_lat+1, n_lon)
        NEMO's ``+Cd·|U|`` bottom-drag rate [m/s] at u/v faces (2-D, no
        level axis — the caller broadcasts/selects the bottom level).
    is_bot_u_3d, is_bot_v_3d : jax.Array, shape (..., nlev)
        1.0 at each face-column's partial-cell bottom level, 0 elsewhere.
    r_t : jax.Array, shape (n_lat, n_lon), optional
        Returned only when the private diagnostic flag ``return_cell_rate`` is
        true. This is the exact tracer-point rate consumed by both face
        averages; production callers retain the historical four-value result.
    """
    if not isinstance(z_coord, OceanPartialCellCoordinate):
        raise ValueError(
            "nemo_bottom_drag_rate_faces requires an OceanPartialCellCoordinate "
            "(the flat-bottom case is not covered by this helper)."
        )
    _scheme = validate_bottom_drag_scheme(
        str(getattr(config.bottom_drag, "bottom_drag_scheme", "legacy")))
    if _scheme == "legacy":
        raise ValueError(
            "nemo_bottom_drag_rate_faces requires a NEMO bottom_drag_scheme "
            "('nemo_quadratic' or 'nemo_loglayer'), got 'legacy'."
        )
    if h_k is None:
        raise ValueError(
            "nemo_bottom_drag_rate_faces requires the cell-centre layer "
            "thickness h_k (NEMO e3t).")
    # zdfdrg.F90:174,186 sums uu(ji)+uu(ji-1) at the bottom level with no
    # mask of its own because NEMO's uu is umask'ed at every level
    # (stprk3_stg.F90:367,375: uu(Kaa) = (...)*umask(ji,jj,jk)).  legoESM's
    # prognostic u carries only the 2-D column mask, so a face below the
    # shallower neighbour's seafloor can hold a non-zero velocity: apply the
    # 3-D face masks (same helper as the TKE bottom BC) so the rate reads
    # NEMO's operand.  No-op wherever u is already zero on dry faces.  The
    # helper closes the north-fold v face; there the face keeps its state
    # value (unmasked, as before this change) because a fold card's NEMO
    # vmask can be wet.  Only the physical fold row: serial/MPI north rank
    # (fold_is_local) or the SPMD north band (north_fold_mask); interior
    # band cuts keep the helper's 3-D masks.
    _um3, _vm3 = compute_face_masks_3d(z_coord.is_active, grid)
    _nmask = north_fold_mask(grid)
    if fold_is_local(grid):
        _vm3 = _vm3.at[-1].set(1.0)
    elif _nmask is not None:
        _vm3 = _vm3.at[-1].set(jnp.where(_nmask, 1.0, _vm3[-1]))
    u_m = u * _um3.astype(u.dtype)
    v_m = v * _vm3.astype(v.dtype)
    u_c = 0.5 * (u_m[:, :-1, :] + u_m[:, 1:, :])   # (n_lat, n_lon, nlev)
    v_c = 0.5 * (v_m[:-1, :, :] + v_m[1:, :, :])
    _bl = jnp.maximum(z_coord.bottom_level, 0)   # -1 (land) -> 0
    _bl_idx = _bl[..., jnp.newaxis]
    u_bot = jnp.take_along_axis(u_c, _bl_idx, axis=-1)[..., 0]
    v_bot = jnp.take_along_axis(v_c, _bl_idx, axis=-1)[..., 0]
    h_bot = jnp.take_along_axis(h_k, _bl_idx, axis=-1)[..., 0]
    # The compiled NEMO program stores rCdU_bot before its separate U/V-face
    # averaging loops. Preserve that binary64 boundary in the shared path.
    r_t = nemo_source_round(nemo_effective_bottom_drag_r(
        u_bot, v_bot, h_bot,
        scheme=_scheme,
        cd0=config.bottom_drag.bottom_drag_cd0,
        cd_max=config.bottom_drag.bottom_drag_cdmax,
        z0=config.bottom_drag.bottom_drag_z0,
        ke0=config.bottom_drag.bottom_drag_ke0,
        uc0=config.bottom_drag.bottom_drag_uc0,
        von_karman=constants.kappa_von_karman,
    ))
    # rCd0_bot = rn_Cd0*ssmask (zdfdrg.F90:465,497): the rate is 0 on land
    # columns, not Cd0*sqrt(ke0).  It feeds the face averages below, so a
    # land-adjacent face carries 0.5*rate(wet cell) as in dynzdf.
    r_t = jnp.where(z_coord.bottom_level >= 0, r_t, jnp.zeros_like(r_t))
    # t-point -> face 2-point averages (NEMO dynzdf:
    # zCdu = 0.5*(rCdU(ji+1,jj)+rCdU(ji,jj))).  u-faces are lon-periodic
    # (face l couples cells l-1, l; face n_lon repeats face 0, mirroring
    # the bot_lev_u construction below); v walls take the adjacent
    # interior value (v=0 there, so the coefficient is inert).
    r_u_inner = 0.5 * (jnp.roll(r_t, 1, axis=1) + r_t)
    r_eff_u = jnp.concatenate([r_u_inner, r_u_inner[:, 0:1]], axis=1)
    r_v_int = 0.5 * (r_t[:-1, :] + r_t[1:, :])
    r_eff_v = jnp.pad(r_v_int, ((1, 1), (0, 0)), mode="edge")

    # Partial-cell bottom-level indicator at u/v faces (face's bottom level
    # is the SHALLOWER of the two adjacent columns — see _bc_bottom_drag).
    n_lev = u.shape[-1]
    level_idx = jnp.arange(n_lev)
    bot_lev_cell = z_coord.bottom_level
    bot_lev_u_inner = jnp.minimum(jnp.roll(bot_lev_cell, 1, axis=1), bot_lev_cell)
    bot_lev_u = jnp.concatenate(
        [bot_lev_u_inner, bot_lev_u_inner[:, 0:1]], axis=1)
    bot_lev_v_int = jnp.minimum(bot_lev_cell[:-1], bot_lev_cell[1:])
    bot_lev_v = jnp.pad(bot_lev_v_int, ((1, 1), (0, 0)), constant_values=0)
    is_bot_u_3d = (level_idx[jnp.newaxis, jnp.newaxis, :]
                    == bot_lev_u[..., jnp.newaxis]).astype(u.dtype)
    is_bot_v_3d = (level_idx[jnp.newaxis, jnp.newaxis, :]
                    == bot_lev_v[..., jnp.newaxis]).astype(v.dtype)
    result = (r_eff_u, r_eff_v, is_bot_u_3d, is_bot_v_3d)
    return (*result, r_t) if return_cell_rate else result


def _bc_bottom_drag(du_dt, dv_dt, u, v, h_u, h_v, J, z_coord, config, grid,
                    h_k=None, dt=None):
    """Bottom drag: linear or quadratic-with-floor (DRAG_BG_VEL), NEMO
    zdfdrg drag laws (``bottom_drag_scheme`` = "nemo_quadratic" /
    "nemo_loglayer"), distributed over a BBL thickness or applied at the
    partial-cell seafloor / deepest level. Pure verbatim extraction (Q8) +
    the NEMO branch. ``h_k`` is the cell-centre actual layer thickness
    (NEMO e3t) required by the NEMO schemes. ``dt`` is the momentum step: the
    distributed form uses the backward-Euler rate over it (None: explicit). Returns ``(du_dt, dv_dt,
    diag_botdrag_u, diag_botdrag_v)``."""
    diag_botdrag_u = jnp.zeros_like(du_dt)
    diag_botdrag_v = jnp.zeros_like(dv_dt)
    _scheme = validate_bottom_drag_scheme(
        str(getattr(config.bottom_drag, "bottom_drag_scheme", "legacy")))
    _nemo_drag = _scheme != "legacy"
    u_bg = getattr(config.bottom_drag, "bottom_drag_bg_velocity", 0.0)
    if is_active(config.bottom_drag.bottom_drag_r) or _nemo_drag:
        # Drag acts on the full velocity (not perturbation) — the ocean
        # floor sees the total flow.  Consistent with MPAS and MOM6.
        # r is in [m/s]: du/dt = -r * u / dz_bottom  (resolution-independent stress).
        H_BBL = getattr(config.bottom_drag, "bottom_drag_bbl_thickness", 0.0)
        if _nemo_drag:
            # NEMO zdfdrg drag law (np_non_lin / np_loglayer): r = Cd·|U|
            # from the BOTTOM-cell velocity at the tracer point, then a
            # 2-point average of r back to the u/v faces — exactly NEMO's
            # rCdU_bot at t-points averaged in dynzdf.  |U| uses the FULL
            # speed √(ū²+v̄²+ke0); Cd is constant (nemo_quadratic) or the
            # log-layer clip((κ/ln(½e3t_bot/z0))², cd0, cdmax) from the
            # ACTUAL (partial, η-stretched) bottom-cell thickness h_k.
            if h_k is None:
                raise ValueError(
                    "bottom_drag_scheme='nemo_*' requires the cell-centre "
                    "layer thickness h_k to be passed to _bc_bottom_drag.")
            if isinstance(z_coord, OceanPartialCellCoordinate):
                # Shared NEMO transcription (#1226 dedup) — see
                # nemo_bottom_drag_rate_faces docstring.
                r_u, r_v, _, _ = nemo_bottom_drag_rate_faces(
                    u, v, h_k, z_coord, config, grid)
            else:
                u_c = 0.5 * (u[:, :-1, :] + u[:, 1:, :])   # (n_lat, n_lon, nlev)
                v_c = 0.5 * (v[:-1, :, :] + v[1:, :, :])
                u_bot = u_c[..., -1]
                v_bot = v_c[..., -1]
                h_bot = h_k[..., -1]
                r_t = nemo_effective_bottom_drag_r(
                    u_bot, v_bot, h_bot,
                    scheme=_scheme,
                    cd0=config.bottom_drag.bottom_drag_cd0,
                    cd_max=config.bottom_drag.bottom_drag_cdmax,
                    z0=config.bottom_drag.bottom_drag_z0,
                    ke0=config.bottom_drag.bottom_drag_ke0,
                    uc0=config.bottom_drag.bottom_drag_uc0,
                    von_karman=constants.kappa_von_karman,
                )
                r_u_inner = 0.5 * (jnp.roll(r_t, 1, axis=1) + r_t)
                r_u = jnp.concatenate([r_u_inner, r_u_inner[:, 0:1]], axis=1)
                r_v_int = 0.5 * (r_t[:-1, :] + r_t[1:, :])
                r_v = jnp.pad(r_v_int, ((1, 1), (0, 0)), mode="edge")
            # Broadcast over the level axis: the coefficient is a
            # bottom-speed property (NEMO applies it to the bottom cell;
            # the H_BBL>0 branch spreads the same stress over the K&E99
            # band).
            r_eff_u = r_u[..., jnp.newaxis]
            r_eff_v = r_v[..., jnp.newaxis]
        # MOM6-style background-velocity floor (DRAG_BG_VEL).  When >0,
        # the linear-in-u drag is upgraded to quadratic-with-floor:
        #   r_eff = (bottom_drag_r / u_bg) · √(u² + u_bg²)
        # which (a) recovers linear ``bottom_drag_r`` at |u| → 0 (so
        # legacy weak-flow behaviour is preserved) and (b) scales as
        # quadratic Cd · |u| at |u| ≫ u_bg (production-equivalent
        # to MOM6 OM4's `BOTTOMDRAGLAW="quadratic"` with `DRAG_BG_VEL`).
        # u_bg=0 → exactly the legacy linear formula (bit-exact path).
        elif is_active(u_bg):
            Cd_eq = config.bottom_drag.bottom_drag_r / u_bg
            r_eff_u = Cd_eq * jnp.sqrt(u * u + u_bg * u_bg)
            r_eff_v = Cd_eq * jnp.sqrt(v * v + u_bg * u_bg)
        else:
            r_eff_u = config.bottom_drag.bottom_drag_r
            r_eff_v = config.bottom_drag.bottom_drag_r
        if is_active(H_BBL):
            # Distributed BBL drag (Killworth & Edwards 1999, MOM6 BBL_thick_min):
            # spread drag over a fixed Ekman thickness ``H_BBL`` near the
            # seafloor instead of applying ``r*u/h_partial_bot`` to a single
            # (possibly very thin) partial cell.  Drag tendency at level k:
            #   ∂u/∂t |_drag = -r * u(k) * (overlap_k / h_u_k) / H_BBL
            # where overlap_k is the cell's geometric overlap with the
            # band [z_seafloor, z_seafloor + H_BBL].
            #
            # Limits:
            #   - If h_u_bot >= H_BBL: BBL fits in the bottom cell.
            #     Bottom-cell overlap = H_BBL → drag = -r*u/h_u_bot
            #     (recovers legacy single-cell drag).  No effect on cells
            #     above (overlap = 0).
            #   - If h_u_bot < H_BBL: BBL spans multiple cells.  Bottom
            #     cell drag = -r*u/H_BBL (much weaker than legacy
            #     -r*u/h_u_bot, fixing the audit-flagged "drag in 5m
            #     partial cell is 100x stronger than deep ocean" issue).
            #     Cells above bottom_level get partial-overlap drag.
            #
            # Build z interfaces at u/v faces from the cumulative thickness
            # along the level axis.  For the seafloor, ``z_seafloor =
            # -sum(h_u, axis=-1)`` (face's wet depth = sum of per-level
            # face thickness, partial-aware via min h).
            # #517: distributed BBL drag is the shared canonical helper
            # (Killworth & Edwards 1999 / MOM6) — route through it instead
            # of re-deriving the cumsum/overlap/h_bbl_eff math (was
            # bit-identical to the helper).
            diag_botdrag_u = bbl_distributed_drag_face_column(
                u, h_u, r_eff_u, H_BBL, dt=dt)
            diag_botdrag_v = bbl_distributed_drag_face_column(
                v, h_v, r_eff_v, H_BBL, dt=dt)
        elif isinstance(z_coord, OceanPartialCellCoordinate):
            # Partial cells: apply drag at each column's actual seafloor
            # (the lowest active level, ``bottom_level[i,j]``), using the
            # partial-cell thickness h_partial there.  Without this, drag
            # would only act at the deepest reference level (``nlev-1``)
            # in deep columns and not damp the bottom-trapped spurious
            # flow on shallower seamount slopes.
            n_lev = u.shape[-1]
            level_idx = jnp.arange(n_lev)
            # is_bottom_3d at u-faces / v-faces: 1.0 at the partial
            # bottom for that face's COLUMN.  We use the cell-center
            # bottom_level interpolated to faces (face's bottom level
            # is the SHALLOWER of the two adjacent columns — already
            # the only active level there since the deeper column's
            # cell at that level may be active too).
            bot_lev_cell = z_coord.bottom_level
            # u-face bottom_level: min of west/east cell (shallower wins).
            bot_lev_u_inner = jnp.minimum(
                jnp.roll(bot_lev_cell, 1, axis=1), bot_lev_cell,
            )
            bot_lev_u = jnp.concatenate(
                [bot_lev_u_inner, bot_lev_u_inner[:, 0:1]], axis=1,
            )
            # v-face bottom_level: min of south/north cell.
            bot_lev_v_int = jnp.minimum(bot_lev_cell[:-1], bot_lev_cell[1:])
            bot_lev_v = jnp.pad(bot_lev_v_int, ((1, 1), (0, 0)),
                                 constant_values=0)
            is_bot_u_3d = (level_idx[jnp.newaxis, jnp.newaxis, :]
                            == bot_lev_u[..., jnp.newaxis]).astype(u.dtype)
            is_bot_v_3d = (level_idx[jnp.newaxis, jnp.newaxis, :]
                            == bot_lev_v[..., jnp.newaxis]).astype(v.dtype)
            # Partial-cell h at faces (already partial-aware via h_k dispatch).
            h_u_drag = jnp.maximum(h_u, 1e-10)
            h_v_drag = jnp.maximum(h_v, 1e-10)
            diag_botdrag_u = (
                -r_eff_u * u / h_u_drag * is_bot_u_3d
            )
            diag_botdrag_v = (
                -r_eff_v * v / h_v_drag * is_bot_v_3d
            )
        else:
            dz_bot_u = z_coord.dz_ref[-1] * jnp.maximum(interp_cell_to_uface(J), 1e-10)
            dz_bot_v = z_coord.dz_ref[-1] * jnp.maximum(interp_to_v_points(J, grid=grid), 1e-10)
            # Capture only at the bottom level; zeros elsewhere.
            _r_is_3d = is_active(u_bg) or _nemo_drag
            r_eff_u_bot = r_eff_u[..., -1] if _r_is_3d else r_eff_u
            r_eff_v_bot = r_eff_v[..., -1] if _r_is_3d else r_eff_v
            diag_botdrag_u = diag_botdrag_u.at[..., -1].set(
                -r_eff_u_bot * u[..., -1] / dz_bot_u)
            diag_botdrag_v = diag_botdrag_v.at[..., -1].set(
                -r_eff_v_bot * v[..., -1] / dz_bot_v)
        du_dt = du_dt + diag_botdrag_u
        dv_dt = dv_dt + diag_botdrag_v
    return du_dt, dv_dt, diag_botdrag_u, diag_botdrag_v


def _bc_explicit_vertical_viscosity(du_dt, dv_dt, u_prime, v_prime, u, J, z_coord, config, grid):
    """Explicit background vertical viscosity A_v on the perturbation velocity
    (skipped when implicit_vertical_mixing is enabled). Pure verbatim extraction
    (Q8). Returns ``(du_dt, dv_dt, diag_Av_vert_u, diag_Av_vert_v)``."""
    diag_Av_vert_u = jnp.zeros_like(du_dt)
    diag_Av_vert_v = jnp.zeros_like(dv_dt)
    # Skip the explicit background vertical viscosity when the host
    # dynamics requested an implicit (backward-Euler) vertical solve —
    # the LatLonCGridOceanConfig.A_v floor is folded into the implicit
    # K profile downstream and applied unconditionally-stable.  The
    # KPP / Richardson / Constant scheme branches above are already
    # ``apply_diffusion=False`` in that mode.
    if (is_active(config.A_v)
            and u.shape[-1] >= 2
            and not getattr(config, "implicit_vertical_mixing", False)):
        jac_v_u = jnp.maximum(interp_cell_to_uface(J)[..., jnp.newaxis], 1e-10)
        jac_v_v = jnp.maximum(interp_to_v_points(J, grid=grid)[..., jnp.newaxis], 1e-10)
        for vel, jac, is_u in [(u_prime, jac_v_u, True), (v_prime, jac_v_v, False)]:
            dv_dz_half = (vel[..., :-1] - vel[..., 1:]) / (
                z_coord.dz_half_ref * jac
            )
            flux = config.A_v * dv_dz_half
            # Pad along trailing axis instead of allocating a fresh
            # ``(..., 1)`` zero buffer + 3-array concatenate.
            _pad_axes = ((0, 0),) * (flux.ndim - 1)
            flux_full = jnp.pad(flux, (*_pad_axes, (1, 1)))
            vdiff = (flux_full[..., :-1] - flux_full[..., 1:]) / (
                z_coord.dz_ref * jac
            )
            if is_u:
                diag_Av_vert_u = vdiff
                du_dt = du_dt + vdiff
            else:
                diag_Av_vert_v = vdiff
                dv_dt = dv_dt + vdiff
    return du_dt, dv_dt, diag_Av_vert_u, diag_Av_vert_v


def _bc_physics_tendencies(du_dt, dv_dt, dT_dt, dS_dt, physics_fn, state, grid, z_coord,
                           surface_forcing, u, v, min_water_column_m):
    """Stage 10b: the physics-pipeline tendencies (KPP/TKE vertical mixing,
    convection, etc.) applied via a cell-centre proxy state, interpolated to
    faces. Returns the captured K_v/A_v profiles for the implicit solve. Pure
    verbatim extraction (Q8)."""
    diag_phys_u = jnp.zeros_like(du_dt)
    diag_phys_v = jnp.zeros_like(dv_dt)
    # --- 10b. Physics tendencies (surface forcing, bottom drag, etc.) ---
    # The physics pipeline expects cell-center u/v shapes (shared with
    # A-grid and cubed-sphere).  Create a cell-center proxy state so
    # the physics functions produce (n_lat, n_lon, nlev) output, then
    # interpolate momentum tendencies to C-grid face points.
    phys_K_v = None
    phys_A_v = None
    friction = None      # its part that is not surface stress, at faces
    mixing = None        # share of (dT_dt, dS_dt) exchanged within the ocean
    if physics_fn is not None:
        u_cell = 0.5 * (u[:, :-1, :] + u[:, 1:, :])  # (n_lat, n_lon, nlev)
        v_cell = 0.5 * (v[:-1, :, :] + v[1:, :, :])   # (n_lat, n_lon, nlev)
        cc_state = state._replace(
            u=state.u.replace(data=u_cell),
            v=state.v.replace(data=v_cell),
            eta=state.eta.replace(data=step_sea_level(
                state.eta.data, state.H_bathy.data, state.land_mask.data,
                min_water_column_m)),
        )
        phys = physics_fn(cc_state, grid, z_coord, surface_forcing)
        diag_phys_u = interp_cell_to_uface(phys.du_dt.data)
        diag_phys_v = interp_to_v_points(phys.dv_dt.data, grid=grid)
        du_dt = du_dt + diag_phys_u
        dv_dt = dv_dt + diag_phys_v
        dT_dt = dT_dt + phys.dT_dt.data
        dS_dt = dS_dt + phys.dS_dt.data
        # Capture K profiles for implicit vertical mixing (avoids
        # recomputing KPP in the model step).
        phys_K_v = getattr(phys, "K_v", None)
        phys_A_v = getattr(phys, "A_v", None)
        if getattr(phys, "du_friction", None) is not None:
            friction = (interp_cell_to_uface(phys.du_friction.data),
                        interp_to_v_points(phys.dv_friction.data, grid=grid))
        mixing = (getattr(phys, "dT_mixing", None), getattr(phys, "dS_mixing", None))
    return (du_dt, dv_dt, dT_dt, dS_dt, phys_K_v, phys_A_v, diag_phys_u, diag_phys_v,
            friction, mixing)


def surface_stress_faces(
    surface_forcing, u_dtype, z_coord, J, grid, *,
    nemo_literal_association=False, use_native=True,
    cell_mask=None, u_mask=None, v_mask=None, nemo_fold_vector_sign=False,
):
    """Wind stress at u/v faces + the top-cell thicknesses (single owner of
    the tau sign/interp/rotation chain — used by the explicit stage-10b'
    deposition, the implicit surface-stress BC, and the F_slow barotropic
    wind term; CLAUDE.md no-duplicate-numerics).

    ``cell_mask``/``u_mask``/``v_mask`` are supplied together by the NEMO
    identity.  They apply ``sbcmod.F90:543-546``'s coastal unmasking after
    interpolation: ``(2-umask)*MAX(tmask_w,tmask_e)`` (and its V analogue).
    Omitting all three retains the generic non-NEMO handoff.

    ``nemo_fold_vector_sign`` (native stress, T-pivot fold with the pivot row
    stored): the pivot-row V face reads the halo NEMO's ``lbc_lnk`` gives
    ``vtau`` as a vector, ``-vtau(pivot-1)`` mirrored (``sbcmod.F90:548-551``
    then ``:559``); otherwise the face is the scalar mirror of the one below.

    Returns ``(tau_i_u, tau_j_v, dz_0_u, dz_0_v)`` (ocean-reaction sign,
    grid-aligned) or ``None`` when the forcing carries no stress."""
    masks = (cell_mask, u_mask, v_mask)
    if any(value is None for value in masks) and not all(
            value is None for value in masks):
        raise ValueError("cell_mask, u_mask and v_mask must be supplied together")

    def _apply_nemo_coastal_factors(tau_i_u, tau_j_v):
        if cell_mask is None:
            return tau_i_u, tau_j_v

        tmask = jnp.asarray(cell_mask, dtype=u_dtype)
        umask = jnp.asarray(u_mask, dtype=u_dtype)
        vmask = jnp.asarray(v_mask, dtype=u_dtype)
        t_lon = pad_lon_cgrid(tmask, halo=1)
        tmask_u = jnp.maximum(t_lon[:, :-1], t_lon[:, 1:])
        t_lat = pad_ns_zero(tmask)
        tmask_v = jnp.maximum(t_lat[:-1], t_lat[1:])
        two = jnp.asarray(2.0, dtype=u_dtype)
        tau_i_u = nemo_source_round(
            nemo_source_round(tau_i_u * nemo_source_round(two - umask))
            * tmask_u)
        tau_j_v = nemo_source_round(
            nemo_source_round(tau_j_v * nemo_source_round(two - vmask))
            * tmask_v)
        return tau_i_u, tau_j_v
    _sf_tau_x = getattr(surface_forcing, "tau_x", None)
    _sf_tau_y = getattr(surface_forcing, "tau_y", None)
    _native_u = getattr(surface_forcing, "utau_u_native", None)
    _native_v = getattr(surface_forcing, "vtau_v_native", None)
    if (_native_u is None) != (_native_v is None):
        raise ValueError("utau_u_native and vtau_v_native must be supplied together")
    _native_i = getattr(surface_forcing, "tau_i_native", None)
    _native_j = getattr(surface_forcing, "tau_j_native", None)
    if (_native_i is None) != (_native_j is None):
        raise ValueError("tau_i_native and tau_j_native must be supplied together")
    _face_u = getattr(surface_forcing, "tau_u_face", None)
    _face_v = getattr(surface_forcing, "tau_v_face", None)
    if (_face_u is None) != (_face_v is None):
        raise ValueError("tau_u_face and tau_v_face must be supplied together")
    if _face_u is not None:
        if (_native_i is not None or _native_u is not None or cell_mask is not None
                or nemo_fold_vector_sign):
            raise ValueError("tau_u_face/tau_v_face cannot be combined with "
                             "the native T-point stress or the NEMO identities")
        dz_0_T = jnp.asarray(z_coord.dz_ref[0], dtype=u_dtype) * J
        dz_0_u = interp_cell_to_uface(dz_0_T)
        (dz_0_v,) = interp_to_v_points_multi((dz_0_T,), grid=grid, source_round=True)
        if (jnp.shape(_face_u) != jnp.shape(dz_0_u)
                or jnp.shape(_face_v) != jnp.shape(dz_0_v)):
            raise ValueError("tau_u_face/tau_v_face must match the u/v face shapes")
        return (jnp.asarray(_face_u, dtype=u_dtype),
                jnp.asarray(_face_v, dtype=u_dtype), dz_0_u, dz_0_v)
    if _native_u is not None and _native_i is not None:
        raise ValueError(
            "utau_u_native/vtau_v_native and tau_i_native/tau_j_native "
            "are mutually exclusive")
    if _native_u is not None and use_native:
        utau_u = jnp.asarray(_native_u, dtype=u_dtype)
        vtau_v = jnp.asarray(_native_v, dtype=u_dtype)
        dz_0_T = jnp.asarray(z_coord.dz_ref[0], dtype=u_dtype) * J
        if utau_u.shape != dz_0_T.shape or vtau_v.shape != dz_0_T.shape:
            raise ValueError(
                "utau_u_native and vtau_v_native must match cell-field shape")
        tau_i_u = jnp.concatenate([utau_u[:, -1:], utau_u], axis=1)
        tau_j_v = jnp.concatenate(
            [jnp.zeros_like(vtau_v[:1, :]), vtau_v], axis=0)
        dz_0_u = interp_cell_to_uface(dz_0_T)
        dz_0_v = interp_to_v_points_multi(
            (dz_0_T,), grid=grid, source_round=True)[0]
        return tau_i_u, tau_j_v, dz_0_u, dz_0_v
    if _native_i is not None and use_native:
        tau_i_T = jnp.asarray(_native_i, dtype=u_dtype)
        tau_j_T = jnp.asarray(_native_j, dtype=u_dtype)
        tau_i_u = interp_cell_to_uface(tau_i_T, source_round=True)
        tau_j_v, dz_0_v = interp_to_v_points_multi(
            (tau_j_T, jnp.asarray(z_coord.dz_ref[0], dtype=u_dtype) * J),
            grid=grid, source_round=True)
        if nemo_fold_vector_sign:
            fold = getattr(grid, "fold", None)
            if not (fold_is_local(grid)
                    and bool(getattr(fold, "pivot_row_stored", False))):
                raise ValueError(
                    "nemo_fold_vector_sign needs a local T-pivot north fold "
                    "with its pivot row stored")
        dz_0_u = interp_cell_to_uface(
            jnp.asarray(z_coord.dz_ref[0], dtype=u_dtype) * J)
        tau_i_u, tau_j_v = _apply_nemo_coastal_factors(tau_i_u, tau_j_v)
        if nemo_fold_vector_sign:
            # the pivot-row V face, all of sbcmod.F90:559-560 on NEMO's folded
            # rows: vtau's halo is -vtau(pivot-1) mirrored, and vmask/tmask
            # there are the scalar mirrors (the card stores this row as wall)
            if cell_mask is None:
                raise ValueError("nemo_fold_vector_sign needs the NEMO masks")
            halo = -fold_ghost_source_T(tau_j_T, fold)[0][fold.perm_T]
            tm = jnp.asarray(cell_mask, dtype=u_dtype)
            vm_top = jnp.asarray(v_mask, dtype=u_dtype)[-2][fold.perm_v]
            tm_halo = fold_ghost_source_T(tm, fold)[0][fold.perm_T]
            top = nemo_source_round(0.5 * nemo_source_round(tau_j_T[-1] + halo))
            top = nemo_source_round(
                nemo_source_round(top * nemo_source_round(2.0 - vm_top))
                * jnp.maximum(tm[-1], tm_halo))
            tau_j_v = tau_j_v.at[-1].set(top)
        return tau_i_u, tau_j_v, dz_0_u, dz_0_v
    if nemo_fold_vector_sign and (
            _sf_tau_x is not None or _sf_tau_y is not None
            or _native_i is not None) and (
            _native_i is None or not use_native):
        raise ValueError(
            "nemo_fold_vector_sign needs the on-grid tau_i_native/tau_j_native "
            "path; geographic tau_x/tau_y would skip the fold sign")
    if surface_forcing is None or _sf_tau_x is None or _sf_tau_y is None:
        return None
    tau_e_T = -jnp.asarray(_sf_tau_x, dtype=u_dtype)
    tau_n_T = -jnp.asarray(_sf_tau_y, dtype=u_dtype)
    tau_e_u_face = interp_cell_to_uface(
        tau_e_T, source_round=nemo_literal_association)
    tau_n_u_face = interp_cell_to_uface(
        tau_n_T, source_round=nemo_literal_association)
    dz_0_T = jnp.asarray(z_coord.dz_ref[0], dtype=u_dtype) * J
    tau_e_v_face, tau_n_v_face, dz_0_v = interp_to_v_points_multi(
        (tau_e_T, tau_n_T, dz_0_T), grid=grid,
        source_round=nemo_literal_association)
    cos_a_u = getattr(grid, "cos_alpha_u", None)
    sin_a_u = getattr(grid, "sin_alpha_u", None)
    cos_a_v = getattr(grid, "cos_alpha_v", None)
    sin_a_v = getattr(grid, "sin_alpha_v", None)
    if cos_a_u is not None and sin_a_u is not None:
        ca_u = jnp.asarray(cos_a_u, dtype=u_dtype)
        sa_u = jnp.asarray(sin_a_u, dtype=u_dtype)
        tau_i_u = tau_e_u_face * ca_u + tau_n_u_face * sa_u
    else:
        tau_i_u = tau_e_u_face
    if cos_a_v is not None and sin_a_v is not None:
        ca_v = jnp.asarray(cos_a_v, dtype=u_dtype)
        sa_v = jnp.asarray(sin_a_v, dtype=u_dtype)
        tau_j_v = -tau_e_v_face * sa_v + tau_n_v_face * ca_v
    else:
        tau_j_v = tau_n_v_face
    if nemo_literal_association:
        tau_i_u = nemo_source_round(tau_i_u)
        tau_j_v = nemo_source_round(tau_j_v)
    tau_i_u, tau_j_v = _apply_nemo_coastal_factors(tau_i_u, tau_j_v)
    dz_0_u = interp_cell_to_uface(dz_0_T)
    return tau_i_u, tau_j_v, dz_0_u, dz_0_v


def _shortwave_surface_composition(sw_down, scheme, dtype):
    """Flux handed to the selected penetrative kernel before qns removal."""
    fraction = 1.0 if scheme == "nemo_qsr_2bd" else 0.94
    return sw_down * jnp.asarray(fraction, dtype=dtype)


def biharmonic_gamma0_coefficients(grid, gamma0):
    """FESOM2 resolution-scaled biharmonic coefficients B(x) = gamma0 * h(x)^3.

    ``h = sqrt(dx*dy)`` at each face from the 2-D face metrics [m]
    (fesom_jax momentum.py: coef ~ gamma0 * len^3, gamma0 = 0.003
    dimensionless).  Returns ``(coef_u (n_lat, n_lon+1), coef_v (n_lat+1,
    n_lon))`` in m^4/s.
    """
    coef_u = gamma0 * (grid.dx_u * grid.dy_u) ** 1.5
    coef_v = gamma0 * (grid.dx_v * grid.dy_v) ** 1.5
    return coef_u, coef_v


def _validate_biharmonic_gamma0(config, grid):
    """Static checks for the ``B_h_gamma0`` biharmonic path (accepts the
    model config or a ``LateralViscosityConfig``): B_h and B_h_gamma0 are
    mutually exclusive, gamma0 excludes ``B_h_lat_scaling`` (it already
    scales with the local face size), and it needs the 2-D face metrics."""
    lv = getattr(config, "lateral_viscosity", config)
    b_h = getattr(lv, "B_h", 0.0) or 0.0
    gamma0 = getattr(lv, "B_h_gamma0", 0.0) or 0.0
    lat_scaling = bool(getattr(lv, "B_h_lat_scaling", False))
    a_h = getattr(lv, "A_h", 0.0) or 0.0
    if a_h > 0.0 and gamma0 > 0.0:
        raise ValueError(
            "LateralViscosityConfig: B_h_gamma0 > 0 requires A_h = 0 (FESOM2 has no "
            "Laplacian; the A_h branches would silently ignore gamma0).")
    if b_h > 0.0 and gamma0 > 0.0:
        raise ValueError(
            "LateralViscosityConfig: B_h and B_h_gamma0 are mutually exclusive "
            "(B_h is a scalar coefficient, B_h_gamma0 the FESOM2 gamma0*h^3 form); "
            "set B_h = 0 when B_h_gamma0 > 0.")
    if gamma0 > 0.0 and lat_scaling:
        raise ValueError(
            "LateralViscosityConfig: B_h_gamma0 already scales with the LOCAL face "
            "size as gamma0*h^3; set B_h_lat_scaling = False when B_h_gamma0 > 0.")
    if gamma0 > 0.0 and not hasattr(grid, "dx_u"):
        raise ValueError(
            "LateralViscosityConfig: B_h_gamma0 > 0 requires 2-D face metrics "
            "grid.dx_u/dy_u/dx_v/dy_v in metres (curvilinear/tripolar grids); "
            "this grid has no dx_u.")


def _bc_external_surface_forcing(
    du_dt, dv_dt, dT_dt, dS_dt, surface_forcing, u, v, T, S, h_k,
    z_coord, J, grid, rho_0, mask, mask_3d, *, route_heat_to_implicit=False,
    withhold_stress=False, shortwave_scheme="auto", shortwave_water_type="II",
    shortwave_time_step_s=None, c_sw=None, shortwave_skin_fraction=None,
):
    """Stage 10b': external surface forcing (wind stress tau_x/tau_y, net heat
    q_net, penetrating shortwave) from a coupled / OMIP OceanSurfaceForcing,
    with tripolar east-north -> grid-aligned rotation. Pure verbatim extraction
    (Q8).

    WIND STRESS (tau_x/tau_y → du_dt/dv_dt[...,0]) is ALWAYS applied explicitly
    (matching Veros's AB2'd ``tend_tauxyf``).  The HEAT forcing (non-solar q_net
    surface term + penetrating-shortwave column) is normally added to ``dT_dt``
    (explicit).  When ``route_heat_to_implicit=True`` (the
    ``surface_forcing_implicit`` config path) it is instead accumulated into a
    SEPARATE ``dT_surf`` array and WITHHELD from ``dT_dt`` so the model step can
    add it (× dt_tracer) inside the backward-Euler vertical-mixing solve at
    weight 1.0 (Veros's implicit surface-forcing placement).

    Returns ``(du_dt, dv_dt, dT_dt, dS_dt, dT_surf,
    diag_surface_stress_u, diag_surface_stress_v)`` where ``dT_surf`` is a
    full-column zero array unless ``route_heat_to_implicit`` AND a q_net forcing
    were both present.  The two stress diagnostics are the exact arrays added
    to the momentum tendencies, not a reconstructed copy."""
    dT_surf = jnp.zeros_like(dT_dt)
    diag_surface_stress_u = jnp.zeros_like(du_dt)
    diag_surface_stress_v = jnp.zeros_like(dv_dt)
    # --- 10b'. External surface forcing (e.g. from JRA55 bulk fluxes) ---
    # When the caller passes an OceanSurfaceForcing carrying tau_x /
    # tau_y / q_net / sw_down, apply them here.  Mirrors
    # mpas_physics.py:183-245 so MPAS and the lat-lon C-grid behave
    # identically under coupled / OMIP forcing.  The bulk-flux solver
    # returns tau in atmospheric (eastward / northward) convention; the
    # ocean needs the reaction force, hence the sign flip.  On tripolar
    # geometries, geographic east/north is rotated to grid-aligned
    # (i, j) components via geom.cos_alpha_u / sin_alpha_u (identity
    # outside the bipolar cap, so regular lat-lon C-grids are
    # bit-exact unchanged).
    if surface_forcing is not None:
        _sf_tau_x = getattr(surface_forcing, "tau_x", None)
        _sf_tau_y = getattr(surface_forcing, "tau_y", None)
        _sf_q_net = getattr(surface_forcing, "q_net", None)
        _sf_sw = getattr(surface_forcing, "sw_down", None)
        _sf_salt = getattr(surface_forcing, "salt_flux", None)
        _sf_chl = getattr(surface_forcing, "chl", None)

        if _sf_tau_x is not None and _sf_tau_y is not None and not withhold_stress:
            # Atmosphere convention (opposes wind) -> ocean reaction; sign,
            # interp + rotation and the fused v-face exchange live in the
            # single-owner helper ``surface_stress_faces``.  When
            # ``withhold_stress`` (config.surface_stress_implicit) the kick is
            # NOT applied here: the model step deposits the stress inside the
            # implicit vertical solve (NEMO dynzdf surface BC) and adds the
            # depth-mean tau/(rho0 H) to F_slow (NEMO stp2d), with the
            # barotropic mean re-imposed after the solve
            # (nemo_stage_mean_imposition = the stprk3_stg:440 zub step).
            tau_i_u, tau_j_v, dz_0_u, dz_0_v = surface_stress_faces(
                surface_forcing, u.dtype, z_coord, J, grid)
            rho_0_dt = jnp.asarray(rho_0, dtype=u.dtype)
            inv_rho_dz_u = 1.0 / (rho_0_dt * jnp.maximum(dz_0_u, 1e-10))
            inv_rho_dz_v = 1.0 / (rho_0_dt * jnp.maximum(dz_0_v, 1e-10))

            stress_u = tau_i_u * inv_rho_dz_u
            stress_v = tau_j_v * inv_rho_dz_v
            diag_surface_stress_u = diag_surface_stress_u.at[..., 0].set(stress_u)
            diag_surface_stress_v = diag_surface_stress_v.at[..., 0].set(stress_v)
            # Preserve the production update expression byte-for-byte; the
            # diagnostic is a second consumer of the already-built value.
            du_dt = du_dt.at[..., 0].add(stress_u)
            dv_dt = dv_dt.at[..., 0].add(stress_v)

        if _sf_q_net is not None:
            _heat_capacity = _c_sw if c_sw is None else c_sw
            # Live top thickness (partial top cells included): the same
            # geometry the shortwave kernels deposit on, so the column closes.
            dz_0_T_q = jnp.asarray(h_k[..., 0], dtype=T.dtype)
            inv_rho_csw_dz = 1.0 / (
                jnp.asarray(rho_0, dtype=T.dtype)
                * jnp.asarray(_heat_capacity, dtype=T.dtype)
                * jnp.maximum(dz_0_T_q, 1e-10)
            )
            q_net_T = jnp.asarray(_sf_q_net, dtype=T.dtype)
            # The heat forcing lands on the EXPLICIT ``dT_dt`` (default) or, when
            # ``route_heat_to_implicit``, the SEPARATE ``dT_surf`` accumulator.
            # Bind ``dT_target`` to the recipient array so the explicit branch
            # uses the SAME scatter-add/add sequence as before (bit-identical
            # default-off path); the implicit branch starts from zeros.
            dT_target = dT_surf if route_heat_to_implicit else dT_dt
            if shortwave_scheme not in (
                "auto", "jerlov_2band", "sweeney_2band", "ohlmann_2003",
                "nemo_qsr_2bd", "nemo_qsr_rgb",
            ):
                raise ValueError(
                    f"unknown surface_forcing.shortwave_scheme {shortwave_scheme!r}; "
                    "expected 'auto', 'jerlov_2band', 'sweeney_2band', 'ohlmann_2003', "
                    "'nemo_qsr_2bd' or 'nemo_qsr_rgb'")
            if shortwave_scheme == "ohlmann_2003" and _sf_sw is not None:
                # Ohlmann (2003) chlorophyll double exponential (Table 1a, transmission relative to the net
                # shortwave just beneath the surface): the whole net shortwave goes through the profile, the
                # non-solar flux heats the surface cell; column total stays q_net.
                if _sf_chl is None:
                    raise ValueError(
                        "surface_forcing.shortwave_scheme='ohlmann_2003' requires "
                        "OceanSurfaceForcing.chl; got None")
                from legoesm.ocean.physics.shortwave_penetration import (
                    shortwave_penetration_ohlmann_tendency,
                )
                sw_T = jnp.asarray(_sf_sw, dtype=T.dtype)
                q_nonsolar = q_net_T - sw_T
                # the model's heat capacity (as the jerlov branch), so the column gains exactly q_net under any
                # constants preset
                _inv_rho_csw_h0 = 1.0 / (
                    jnp.asarray(rho_0, dtype=T.dtype)
                    * jnp.asarray(_heat_capacity, dtype=T.dtype)
                    * jnp.maximum(jnp.asarray(h_k[..., 0], dtype=T.dtype), 1e-10))
                dT_target = dT_target.at[..., 0].add(
                    q_nonsolar * _inv_rho_csw_h0 * mask
                )
                wet_cell = jnp.asarray(h_k > 0.0, dtype=T.dtype)
                sw_tend = shortwave_penetration_ohlmann_tendency(
                    sw_T, jnp.asarray(_sf_chl, dtype=T.dtype), dz_live=h_k, wet_cell=wet_cell,
                    rho_0=float(rho_0), c_sw=_heat_capacity,
                )
                dT_target = dT_target + sw_tend * mask_3d
            elif shortwave_scheme == "sweeney_2band" and _sf_sw is not None:
                # FESOM2 chlorophyll two-band: the visible fraction of the net
                # shortwave penetrates on the live partial-cell thickness, the
                # rest heats the surface cell; column total stays q_net.
                if _sf_chl is None:
                    raise ValueError(
                        "surface_forcing.shortwave_scheme='sweeney_2band' requires "
                        "OceanSurfaceForcing.chl; got None")
                from legoesm.ocean.physics.shortwave_penetration import (
                    apply_shortwave_penetration,
                    ShortwavePenetrationConfig,
                    penetrating_fraction,
                )
                _sw_cfg = ShortwavePenetrationConfig(scheme="sweeney_2band")
                sw_T = jnp.asarray(_sf_sw, dtype=T.dtype)
                sw_absorbed = sw_T * jnp.asarray(penetrating_fraction(_sw_cfg), dtype=T.dtype)
                q_nonsolar = q_net_T - sw_absorbed
                # Surface deposit on the LIVE top thickness (partial top
                # cells), so the column integrates to q_net.
                _inv_rho_csw_h0 = 1.0 / (
                    jnp.asarray(rho_0, dtype=T.dtype)
                    * jnp.asarray(_heat_capacity, dtype=T.dtype)
                    * jnp.maximum(jnp.asarray(h_k[..., 0], dtype=T.dtype), 1e-10))
                dT_target = dT_target.at[..., 0].add(
                    q_nonsolar * _inv_rho_csw_h0 * mask
                )
                wet_cell = jnp.asarray(h_k > 0.0, dtype=T.dtype)
                sw_tend = apply_shortwave_penetration(
                    _sw_cfg, sw_absorbed,
                    chl=jnp.asarray(_sf_chl, dtype=T.dtype),
                    dz_live=h_k, wet_cell=wet_cell, rho_0=float(rho_0), c_sw=_heat_capacity,
                )
                dT_target = dT_target + sw_tend * mask_3d
            elif shortwave_scheme == "jerlov_2band" and _sf_sw is not None:
                # Two-band Jerlov with the configured water type (routes the
                # run_omip --water-type flag; "auto" keeps the kernel default).
                from legoesm.ocean.physics.shortwave_penetration import (
                    shortwave_penetration_tendency,
                    ShortwavePenetrationConfig,
                    penetrating_fraction,
                )
                _sw_cfg = ShortwavePenetrationConfig(
                    scheme="jerlov_2band", water_type=shortwave_water_type)
                sw_T = jnp.asarray(_sf_sw, dtype=T.dtype)
                _pen = (penetrating_fraction(_sw_cfg) if shortwave_skin_fraction is None
                        else 1.0 - float(shortwave_skin_fraction))
                sw_absorbed = sw_T * jnp.asarray(_pen, dtype=T.dtype)
                q_nonsolar = q_net_T - sw_absorbed
                dT_target = dT_target.at[..., 0].add(
                    q_nonsolar * inv_rho_csw_dz * mask
                )
                # Live geometry: no light in below-seabed partial cells, the
                # seabed remainder goes to the deepest wet cell.
                sw_tend = shortwave_penetration_tendency(
                    sw_absorbed, z_coord.dz_ref, z_coord.z_half_ref, J, _sw_cfg,
                    rho_0=float(rho_0), c_sw=_heat_capacity, dz_live=h_k,
                )
                dT_target = dT_target + sw_tend * mask_3d
            elif _sf_sw is not None and _sf_chl is not None:
                # NEMO RGB chlorophyll penetration (ln_qsr_rgb).  NEMO
                # partitions 100% of net SW across IR + R/G/B bands, so NO
                # 0.94 "skin" pre-split here: the full sw is the penetrating
                # qsr and the non-solar surface flux is q_net - sw.
                sw_T = jnp.asarray(_sf_sw, dtype=T.dtype)
                q_nonsolar = q_net_T - sw_T
                dT_target = dT_target.at[..., 0].add(
                    q_nonsolar * inv_rho_csw_dz * mask
                )
                if shortwave_scheme != "nemo_qsr_rgb":
                    from legoesm.ocean.physics.shortwave_penetration import (
                        apply_shortwave_penetration,
                        ShortwavePenetrationConfig,
                    )
                    # ``h_k`` is the live (z*/partial-cell) thickness; a dry
                    # cell carries h_k = 0, which is both the wet mask and the
                    # safe denominator guard inside the RGB kernel.
                    wet_cell = jnp.asarray(h_k > 0.0, dtype=T.dtype)
                    sw_tend = apply_shortwave_penetration(
                        ShortwavePenetrationConfig(
                            scheme="rgb_chl",
                            nemo_time_step_s=shortwave_time_step_s,
                        ),
                        sw_T,
                        chl=jnp.asarray(_sf_chl, dtype=T.dtype),
                        dz_live=h_k,
                        wet_cell=wet_cell,
                        gdepw_bottom_live=(
                            -jnp.asarray(z_coord.z_half_ref[1:], dtype=T.dtype)
                            * J[..., jnp.newaxis]
                        ),
                        gdepw_ref=-jnp.asarray(
                            z_coord.z_half_ref, dtype=T.dtype),
                        e3t_ref=jnp.asarray(z_coord.dz_ref, dtype=T.dtype),
                        rho_0=float(rho_0), c_sw=_heat_capacity,
                    )
                    dT_target = dT_target + sw_tend * mask_3d
                # On the NEMO RGB selector the shared physics pipeline owns
                # the one and only qsr deposit, exactly as it owns the
                # two-band one below: NEMO calls ``tra_qsr`` once per step
                # (traqsr.f90:213).  Repeating the kernel here would
                # double-count qsr while the column-integrated heat budget
                # stayed misleadingly close through the qns subtraction.
            elif _sf_sw is not None:
                # NEMO qsr_2BD consumes the complete qsr after sbcmod removes
                # that same complete flux from qns (traqsr.F90:665-712;
                # trasbc.F90:299-315).  The historical legoESM convention
                # instead retains a 6% skin component.  This is one kernel
                # with a reference-arm selector, not a second implementation.
                sw_T = jnp.asarray(_sf_sw, dtype=T.dtype)
                _nemo_qsr_2bd = shortwave_scheme == "nemo_qsr_2bd"
                sw_absorbed = _shortwave_surface_composition(
                    sw_T, shortwave_scheme, T.dtype)
                q_nonsolar = q_net_T - sw_absorbed
                dT_target = dT_target.at[..., 0].add(
                    q_nonsolar * inv_rho_csw_dz * mask
                )
                if not _nemo_qsr_2bd:
                    from legoesm.ocean.physics.shortwave_penetration import (
                        shortwave_penetration_tendency,
                    )
                    sw_tend = shortwave_penetration_tendency(
                        sw_absorbed,
                        z_coord.dz_ref,
                        z_coord.z_half_ref,
                        J,
                        rho_0=float(rho_0), c_sw=_heat_capacity,
                        dz_live=h_k,
                    )
                    dT_target = dT_target + sw_tend * mask_3d
                # On the NEMO selector the shared physics pipeline owns the
                # one and only qsr_2BD deposit.  Repeating that kernel here
                # double-counted qsr while the column-integrated heat budget
                # misleadingly remained close through the qns subtraction.
            else:
                dT_target = dT_target.at[..., 0].add(
                    q_net_T * inv_rho_csw_dz * mask
                )
            if route_heat_to_implicit:
                dT_surf = dT_target
            else:
                dT_dt = dT_target

        # Real salt-mass flux (e.g. sea-ice brine rejection) -> top-layer S.
        # Distinct from the freshwater virtual-salt path (which the freshwater=
        # argument applies); this is the explicit salt-mass channel (#F11).
        if _sf_salt is not None:
            # Use the ACTUAL partial-cell-aware top-layer thickness h_k[...,0]
            # (the tracer cell that carries the salinity mass), NOT
            # dz_ref[0]*J, so the real salt source is mass-conservative on
            # shallow top-partial columns (codex).
            dz_0_T_s = jnp.asarray(h_k[..., 0], dtype=S.dtype)
            dS_salt = salt_flux_salinity_tendency(
                jnp.asarray(_sf_salt, dtype=S.dtype), dz_0_T_s, float(rho_0))
            dS_dt = dS_dt.at[..., 0].add(dS_salt * mask)
    return (du_dt, dv_dt, dT_dt, dS_dt, dT_surf,
            diag_surface_stress_u, diag_surface_stress_v)


def latlon_cgrid_explicit_tracer_sources(state, grid, z_coord, config,
                                        surface_forcing=None, sponge=None, *, geometry=None):
    """External tracer rates, using the same kernels and routing as the RHS.

    Interior mixing is excluded; shortwave includes only the deposited light.
    Withheld surface and sponge rates belong to the implicit solve instead.
    """
    T, S = state.T.data, state.S.data
    mask = state.land_mask.data
    if geometry is None:
        h = compute_layer_thickness(state.eta.data, state.H_bathy.data, z_coord,
                                    min_water_column_m=config.min_water_column_m)
        J = compute_ocean_jacobian(state.eta.data, state.H_bathy.data, z_coord,
                                   min_water_column_m=config.min_water_column_m)
    else:
        J, h = geometry
    dT, dS = jnp.zeros_like(T), jnp.zeros_like(S)
    zu, zv = jnp.zeros_like(state.u.data), jnp.zeros_like(state.v.data)
    if config.physics is not None:
        phys = config.physics
        if config.surface_forcing_implicit:
            phys = phys._replace(
                surface_forcing=phys.surface_forcing._replace(scheme="none"))
        _, _, dT, dS, *_ = _bc_physics_tendencies(
            zu, zv, dT, dS,
            make_ocean_physics(phys, surface_only=True, apply_vertical_diffusion=False),
            state, grid, z_coord, surface_forcing, state.u.data, state.v.data,
            config.min_water_column_m)
    _, _, dT, dS, _, _, _, _ = _bc_surface_forcing_stage(
        zu, zv, dT, dS, surface_forcing, state.u.data, state.v.data,
        T, S, h, z_coord, J, grid, config.rho_0, mask, mask[..., None], config)
    active = (z_coord.is_active.astype(T.dtype)
              if isinstance(z_coord, OceanPartialCellCoordinate) else None)
    _, _, dT, dS, _, _ = _bc_sponge_relaxation(
        zu, zv, dT, dS, T, S, state.u.data, state.v.data, sponge, grid,
        include_tracers=not config.sponge_forcing_implicit, active=active)
    return dT * mask[..., None], dS * mask[..., None]


def _bc_sponge_relaxation(du_dt, dv_dt, dT_dt, dS_dt, T, S, u, v, sponge, grid,
                          *, include_tracers=True, active=None):
    """Stage 10c: sponge-layer relaxation of T/S (and optionally u/v) toward
    reference fields. Pure verbatim extraction (Q8). Returns ``(du_dt, dv_dt,
    dT_dt, dS_dt, diag_sponge_u, diag_sponge_v)``.

    ``include_tracers=False`` (static Python bool) skips the T/S relaxation —
    used by the ``sponge_forcing_implicit`` placement (EXT-N2), which WITHHOLDS
    the tracer sponge rates from the explicit tendency and routes them through
    the weight-1.0 implicit-vmix seam instead (Veros ``tempsalt_sources``
    placement).  The momentum sponge (``u_ref``/``v_ref``) is ALWAYS explicit
    (Veros has no momentum sponge; tempsalt_sources is tracer-only).
    """
    diag_sponge_u = jnp.zeros_like(du_dt)
    diag_sponge_v = jnp.zeros_like(dv_dt)
    # --- 10c. Sponge layer relaxation ---
    # Cast sponge arrays to state dtype to prevent float64 promotion when
    # the precision policy stores state in float32 (crashes barotropic scan).
    if sponge is not None:
        # EXT-N1 guard: a full-rank (3-D) per-cell gamma is defined for the
        # TRACER relaxation only — the momentum sponge below interpolates
        # gamma to u/v faces with the 2-D helpers and then broadcasts over
        # the vertical, which is ill-defined for a z-varying rate.  Static
        # shapes ⇒ trace-time error, never a silently wrong broadcast.
        if sponge.gamma.ndim == T.ndim and (
                sponge.u_ref is not None or sponge.v_ref is not None):
            raise ValueError(
                "3-D (full-rank per-cell) SpongeForcing.gamma supports "
                "tracer relaxation only; u_ref/v_ref require a 2-D "
                "horizontal gamma (the momentum sponge interpolates gamma "
                "to velocity faces).")
        if include_tracers and active is None:
            dT_dt, dS_dt = apply_sponge_tracer_relaxation(
                dT_dt, dS_dt, T, S, sponge, mask=None, expand_gamma_axis=-1,
            )
        elif include_tracers:
            # partial cells: relax wet cells only.  With the 2-D land mask
            # alone the sponge filled the cells below the seafloor with
            # target values, which other operators may read as water.
            _sT, _sS = apply_sponge_tracer_relaxation(
                jnp.zeros_like(dT_dt), jnp.zeros_like(dS_dt), T, S, sponge,
                mask=None, expand_gamma_axis=-1,
            )
            dT_dt = dT_dt + _sT * active
            dS_dt = dS_dt + _sS * active
        _dt = T.dtype
        if sponge.u_ref is not None:
            gamma_u = interp_cell_to_uface(sponge.gamma.astype(_dt))[..., jnp.newaxis]
            diag_sponge_u = gamma_u * (sponge.u_ref.astype(_dt) - u)
            du_dt = du_dt + diag_sponge_u
        if sponge.v_ref is not None:
            gamma_v = interp_to_v_points(sponge.gamma.astype(_dt), grid=grid)[..., jnp.newaxis]
            diag_sponge_v = gamma_v * (sponge.v_ref.astype(_dt) - v)
            dv_dt = dv_dt + diag_sponge_v
    return du_dt, dv_dt, dT_dt, dS_dt, diag_sponge_u, diag_sponge_v


def _up3_reconstruct(far_pos, adv_pos, adv_neg, far_neg, selector):
    """3rd-order upwind-biased face reconstruction (NEMO/ROMS UP3, kappa=1/3).

    For a face straddled by cells (``adv_pos``, ``adv_neg``) with the next
    cells outward (``far_pos`` beyond ``adv_pos``, ``far_neg`` beyond
    ``adv_neg``), returns the upwind-biased face value selected by the sign of
    ``selector`` (the face transport, or -- NEMO dynadv_up3.F90:166-170 for
    the T-point fluxes -- the advected-velocity pair ``adv_pos + adv_neg``):

        selector > 0:  (-far_pos + 5·adv_pos + 2·adv_neg) / 6
        selector <= 0: ( 2·adv_pos + 5·adv_neg - far_neg) / 6

    Reconstructs constants and linears exactly; the upstream bias supplies a
    3rd-derivative (biharmonic-like) implicit dissipation.  WHICH quantity is
    handed in as ``selector`` is the reference arm's own choice, not a free
    parameter -- see ``UP3_REFERENCE_SELECTOR`` next to
    ``VALID_MOMENTUM_FLUX_SCHEME`` for the NEMO / Oceananigans citations.
    """
    pos = (-far_pos + 5.0 * adv_pos + 2.0 * adv_neg) / 6.0
    neg = (2.0 * adv_pos + 5.0 * adv_neg - far_neg) / 6.0
    return jnp.where(selector > 0.0, pos, neg)


def _bc_horizontal_momentum_advection_flux_form(
    du_dt, dv_dt, u, v, h_u, h_v, u_mask_3d, v_mask_3d, mask, grid, config,
    transport_velocity=None,
    up3_upwind_selector=None,
):
    """Flux-form horizontal momentum advection (alternative to the
    vector-invariant PV flux, `_bc_pv_flux`) — the Veros/MOM6/MITgcm form
    -div(transport (x) velocity), selected by ``momentum_advection="flux_form"``.

    Conservative FV discretization mirroring ``divergence_cgrid``'s metric
    (u-face meridional length ``dy*0.5``, v-face zonal length ``R·cos(lat_v)·dlon``,
    cell ``area``). Momentum is conserved by flux telescoping: the cross-face
    fluxes cancel in the domain sum (periodic in lon, v=0 wall at the poles).
    The advected velocity is reconstructed by ``config.momentum_flux_scheme``
    ("upwind" 1st-order / "centered" 2nd-order).

    Returns ``(du_dt, dv_dt, diag_hadv_u, diag_hadv_v)`` — the horizontal-
    advection contribution fills the same diagnostic slot the PV flux would
    (so the orchestrator + momentum-diagnostics closure are unchanged).
    """
    if config.momentum_flux_scheme == "none":
        return du_dt, dv_dt, jnp.zeros_like(du_dt), jnp.zeros_like(dv_dt)
    if is_tripolar(grid):
        raise ValueError(
            "momentum_advection='flux_form' is not yet implemented on tripolar "
            "grids (the vertex-metric handling needs the 2D dx_v/dy_u fields). "
            "Use 'vector_invariant' on tripolar, or extend this substage."
        )
    scheme = config.momentum_flux_scheme
    # Fail-fast on an unknown reconstruction rather than falling through to the
    # 1st-order upwind ``else`` below (dispatch hardening).  This also catches
    # a stale bare ``"upwind3"``, which would otherwise silently become a
    # 1st-order scheme on any path that skips the model's config validator.
    if scheme not in VALID_MOMENTUM_FLUX_SCHEME:
        raise ValueError(
            f"momentum_flux_scheme must be one of "
            f"{sorted(VALID_MOMENTUM_FLUX_SCHEME)}, got {scheme!r}")
    # UP3 T-point upwind SELECTOR, keyed by the REFERENCE the scheme name
    # claims (``UP3_REFERENCE_SELECTOR``, cited at its definition):
    # ``nemo_up3`` -> the advected-velocity pair, ``oceananigans_up3`` -> the
    # transport pair.  Both arms keep the transport pair for the F-point cross
    # fluxes, which is what NEMO does too (dynadv_up3.F90:179-187).
    #
    # The two rules genuinely differ: with ``Q = h u L`` the transport pair
    # sum is thickness- and face-length-weighted, so its sign flips relative to
    # the plain velocity pair wherever a near-zero pair sum is re-weighted
    # (partial cells, latitude-varying v-face length, a masked neighbour), and
    # under WS-RK3 the stage transport additionally carries ``zub``
    # (stprk3_stg.F90:273) -- OVERFLOW kt=1 stage 3, front face, top two
    # levels.
    #
    # ``up3_upwind_selector`` is a PRIVATE override for the fidelity harness's
    # one-variable ablation arm only (no card sets it); ``None`` = use the
    # scheme's own reference rule.  The ``.get`` fallback is reached ONLY by
    # "upwind"/"centered", which never consult the selector -- ``scheme`` is
    # already checked against the closed set above, so no UP3 arm can fall
    # through to an unnamed reference.
    if up3_upwind_selector is None:
        up3_upwind_selector = UP3_REFERENCE_SELECTOR.get(scheme, "transport")
    if up3_upwind_selector not in ("velocity", "transport"):
        raise ValueError(
            "up3_upwind_selector must be 'velocity' or 'transport', got "
            f"{up3_upwind_selector!r}")

    def _recon(adv_pos, adv_neg, transport, far_pos=None, far_neg=None,
               *, same_direction=False):
        """Reconstruct the advected velocity at a face.

        ``adv_pos``/``adv_neg`` are the two cells straddling the face (upstream
        side for transport>0 is ``adv_pos``). ``far_pos``/``far_neg`` are the
        next cells outward (only used by the UP3 arms): ``far_pos`` is beyond
        ``adv_pos`` on the +flow upstream side, ``far_neg`` beyond ``adv_neg``.
        ``same_direction`` marks the T-point fluxes (u advected in x, v in y),
        whose UP3 branch NEMO selects by the advected-velocity pair.
        """
        if scheme == "centered":
            return 0.5 * (adv_pos + adv_neg)
        if scheme in UP3_REFERENCE_SELECTOR:
            # NEMO stprk3_stg.F90:316,326-331 passes Kmm as BOTH dyn_adv
            # velocity levels, so dynadv_up3.F90:141-191 evaluates the face
            # value and curvature from the same live WS-stage velocity.
            selector = (
                adv_pos + adv_neg
                if (same_direction and up3_upwind_selector == "velocity")
                else transport)
            return _up3_reconstruct(far_pos, adv_pos, adv_neg, far_neg, selector)
        # 1st-order upwind (default).
        return jnp.where(transport > 0.0, adv_pos, adv_neg)

    # --- FV metrics (mirror divergence_cgrid) ---
    dy_u = (grid.dy * 0.5)[:, jnp.newaxis, jnp.newaxis]            # (n_lat,1,1)
    # #516: single-source v-face zonal length — bit-identical to the
    # continuity / divergence metric so the ``v·dx_v`` transport this
    # advection sums equals the transport continuity uses (no mass leak).
    face_dx_v = flux_form_vface_zonal_length(grid)[:, jnp.newaxis, jnp.newaxis]  # (n_lat+1,1,1)
    area = grid.area[..., jnp.newaxis]                            # (n_lat,n_lon,1)

    # Volume transports through faces [m^3/s] (h-weighted velocity x face
    # length).  NEMO WS-RK3 supplies zFu/zFv separately: stprk3_stg.F90:
    # 257-274 replaces the Kmm velocity's barotropic mean by un_adv/hu before
    # dynadv_up3 consumes the transport at :326-331.  The advected face value
    # remains the unmodified Kmm ``u``/``v`` argument.
    transport_u, transport_v = (
        (u, v) if transport_velocity is None else transport_velocity)
    Q_u = h_u * transport_u * u_mask_3d * dy_u   # (n_lat, n_lon+1, nlev)
    Q_v = h_v * transport_v * v_mask_3d * face_dx_v  # (n_lat+1,n_lon,nlev)

    def _upwind(adv_pos, adv_neg, transport):
        # Upstream value: take adv_pos where transport > 0 (flow from that side).
        if scheme == "centered":
            return 0.5 * (adv_pos + adv_neg)
        return jnp.where(transport > 0.0, adv_pos, adv_neg)

    # ============ u-momentum at u-points (n_lat, n_lon+1) ============
    # x-flux at cell centres: transport_x_centre * u_advected_centre.
    Qx_c = 0.5 * (Q_u[:, :-1, :] + Q_u[:, 1:, :])                 # (n_lat,n_lon,nlev)
    # u advected to cell centre; periodic-lon 4-pt stencil for the UP3 arms. Build
    # the far cells from the DISTINCT core u[:, :-1] (faces 0..n_lon-1) via
    # rolls so the reconstruction does not depend on the periodic wrap column
    # u[:, n_lon] (matches the wrap-robust style of the v-momentum x-part).
    u_core = u[:, :-1, :]
    u_c = _recon(u_core, u[:, 1:, :], Qx_c,
                 far_pos=jnp.roll(u_core, 1, axis=1),       # face c-1
                 far_neg=jnp.roll(u_core, -2, axis=1),      # face c+2; west when Qx>0
                 same_direction=True)
    Fx_uu = Qx_c * u_c                                           # (n_lat,n_lon,nlev)
    # divergence to u-points (periodic in lon): flux[centre J] - flux[centre J-1].
    _dx = Fx_uu - jnp.roll(Fx_uu, 1, axis=1)
    net_zonal_u = jnp.concatenate([_dx, _dx[:, 0:1, :]], axis=1)  # (n_lat,n_lon+1,nlev)

    # y-flux at vertices: transport_y_vertex * u_advected_vertex.
    Qv_west = jnp.roll(Q_v, 1, axis=1)
    Qy_vtx_core = 0.5 * (Q_v + Qv_west)                          # (n_lat+1,n_lon,nlev) at lon-centres? -> lon-faces
    Qy_vtx = jnp.concatenate([Qy_vtx_core, Qy_vtx_core[:, 0:1, :]], axis=1)  # (n_lat+1,n_lon+1,nlev)
    # u to lat-faces (vertices): interior avg of adjacent u rows; poles unused (Qy=0 there).
    u_south = u[:-1, :, :]
    u_north = u[1:, :, :]
    # Edge-padded (Neumann) 4-pt meridional stencil for the UP3 arms. Boundary
    # vertices where the stencil is incomplete are damped by Qy→0 at the poles.
    u_pad = jnp.concatenate([u[:1, :, :], u, u[-1:, :, :]], axis=0)  # (n_lat+2,...)
    n_lat_u = u.shape[0]
    u_vtx_int = _recon(
        u_south, u_north, Qy_vtx[1:-1, :, :],
        far_pos=u_pad[0:n_lat_u - 1, :, :],
        far_neg=u_pad[3:n_lat_u + 2, :, :])                     # (n_lat-1,n_lon+1,nlev)
    zero_row = jnp.zeros_like(u[:1, :, :])
    u_vtx = jnp.concatenate([zero_row, u_vtx_int, zero_row], axis=0)  # (n_lat+1,n_lon+1,nlev)
    Fy_vu = Qy_vtx * u_vtx                                       # (n_lat+1,n_lon+1,nlev)
    net_merid_u = Fy_vu[1:, :, :] - Fy_vu[:-1, :, :]            # (n_lat,n_lon+1,nlev)
    # Oceananigans `Flat`-y: δy(meridional u-momentum flux) ≡ 0.
    if get_meridionally_flat():
        net_merid_u = jnp.zeros_like(net_merid_u)

    # u-cell area at u-faces (avg of adjacent cell areas, periodic).
    a_uc = 0.5 * (area[:, :, 0] + jnp.roll(area[:, :, 0], 1, axis=1))   # (n_lat,n_lon)
    A_u = jnp.concatenate([a_uc, a_uc[:, 0:1]], axis=1)[..., jnp.newaxis]  # (n_lat,n_lon+1,1)
    inv_Ah_u = u_mask_3d / jnp.maximum(A_u * h_u, 1.0e-12)
    diag_hadv_u = -(net_zonal_u + net_merid_u) * inv_Ah_u

    # ============ v-momentum at v-points (n_lat+1, n_lon) ============
    # y-flux at cell centres: transport_y_centre * v_advected_centre.
    Qy_c = 0.5 * (Q_v[:-1, :, :] + Q_v[1:, :, :])               # (n_lat,n_lon,nlev)
    v_pad = jnp.concatenate([v[:1, :, :], v, v[-1:, :, :]], axis=0)  # (n_lat+3,...)
    n_v = v.shape[0]                                            # n_lat+1
    v_c = _recon(v[:-1, :, :], v[1:, :, :], Qy_c,
                 far_pos=v_pad[0:n_v - 1, :, :],
                 far_neg=v_pad[3:n_v + 2, :, :],                # south when Qy>0
                 same_direction=True)
    Fy_vv = Qy_c * v_c                                          # (n_lat,n_lon,nlev)
    # divergence to v-points (interior lat-faces; poles are walls -> 0).
    net_merid_v_int = Fy_vv[1:, :, :] - Fy_vv[:-1, :, :]       # (n_lat-1,n_lon,nlev)
    zero_lon = jnp.zeros_like(v[:1, :, :])
    net_merid_v = jnp.concatenate([zero_lon, net_merid_v_int, zero_lon], axis=0)
    # Oceananigans `Flat`-y: δy(meridional v-momentum flux) ≡ 0.
    if get_meridionally_flat():
        net_merid_v = jnp.zeros_like(net_merid_v)

    # x-flux at vertices (lon-faces). Use roll-based periodicity in lon (drop
    # the u wrap column) so the divergence telescopes EXACTLY regardless of
    # whether the input enforces u[:, n_lon] == u[:, 0] — mirrors the
    # u-momentum x-part above.
    Q_u_core = Q_u[:, :-1, :]                                   # (n_lat,n_lon,nlev) distinct lon-faces
    Qx_vtx_int = 0.5 * (Q_u_core[:-1, :, :] + Q_u_core[1:, :, :])  # (n_lat-1,n_lon,nlev)
    zero_vtx = jnp.zeros_like(Q_u_core[:1, :, :])
    Qx_vtx = jnp.concatenate([zero_vtx, Qx_vtx_int, zero_vtx], axis=0)  # (n_lat+1,n_lon,nlev) at lon-faces
    # v to lon-faces (vertices), periodic: west/east centres are v[:, j-1], v[:, j].
    v_west = jnp.roll(v, 1, axis=1)
    v_vtx = _recon(v_west, v, Qx_vtx,
                   far_pos=jnp.roll(v, 2, axis=1),
                   far_neg=jnp.roll(v, -1, axis=1))            # (n_lat+1,n_lon,nlev) west when Qx>0
    Fx_uv = Qx_vtx * v_vtx                                     # at lon-faces 0..n_lon-1
    # v-cell (centre j) E face = vertex j+1, W face = vertex j (periodic).
    net_zonal_v = jnp.roll(Fx_uv, -1, axis=1) - Fx_uv          # (n_lat+1,n_lon,nlev)

    # v-cell area at v-faces (avg of adjacent cell areas; poles padded edge).
    a_vc = 0.5 * (area[:-1, :, 0] + area[1:, :, 0])           # (n_lat-1,n_lon)
    A_v = jnp.concatenate([a_vc[:1], a_vc, a_vc[-1:]], axis=0)[..., jnp.newaxis]  # (n_lat+1,n_lon,1)
    inv_Ah_v = v_mask_3d / jnp.maximum(A_v * h_v, 1.0e-12)
    diag_hadv_v = -(net_zonal_v + net_merid_v) * inv_Ah_v

    du_dt = du_dt + diag_hadv_u
    dv_dt = dv_dt + diag_hadv_v
    return du_dt, dv_dt, diag_hadv_u, diag_hadv_v


def _nemo_keg_accumulate(accumulator, kinetic_energy_gradient):
    """Apply NEMO dyn_keg's product, then its Krhs subtraction."""
    return accumulator + nemo_source_round(-kinetic_energy_gradient)



def _bc_surface_forcing_stage(du_dt, dv_dt, dT_dt, dS_dt, surface_forcing, u, v, T, S,
                              h_k, z_coord, J, grid, rho_0, mask, mask_3d, config):
    """Stage 10b': surface-forcing input checks + the external surface forcing
    (wind stress / heat / shortwave).  Pure move from
    :func:`latlon_cgrid_ocean_baroclinic_tendencies`.  Returns ``(du_dt, dv_dt,
    dT_dt, dS_dt, dT_surf_heat, diag_surface_stress_u, diag_surface_stress_v,
    surface_forcing_implicit)``."""
    _sf_cfg = getattr(getattr(config, "physics", None), "surface_forcing", None)
    if (
        _sf_cfg is not None
        and getattr(_sf_cfg, "scheme", "none") == "flux_feedback"
        and surface_forcing is not None
        and getattr(surface_forcing, "q_net", None) is not None
        and getattr(surface_forcing, "q_prescribed", None) is not None
    ):
        raise ValueError(
            "flux_feedback surface forcing consumes q_prescribed; passing "
            "q_net simultaneously would double-count the surface heat flux. "
            "Leave q_net=None (route all prescribed heat via q_prescribed)."
        )
    # Same hardening for the penetrative-solar channel: q_solar is consumed
    # ONLY by the flux_feedback scheme (full-column Jerlov deposit).  Under
    # any other scheme it would be silently ignored; combined with sw_down it
    # would mix two solar conventions (this stage's q_net/sw_down split vs
    # the scheme's q_prescribed/q_solar contract) and double-count the solar
    # heat.  None-ness is static pytree structure ⇒ trace-time raise.
    if (
        surface_forcing is not None
        and getattr(surface_forcing, "q_solar", None) is not None
    ):
        _scheme = getattr(_sf_cfg, "scheme", "none") if _sf_cfg is not None else "none"
        if _scheme != "flux_feedback":
            raise ValueError(
                "OceanSurfaceForcing.q_solar is consumed only by the "
                "'flux_feedback' surface-forcing scheme (got scheme="
                f"{_scheme!r}); it would be silently ignored. Use "
                "scheme='flux_feedback' with penetrative_shortwave=True, or "
                "route solar through the q_net/sw_down channels."
            )
        if getattr(surface_forcing, "sw_down", None) is not None:
            raise ValueError(
                "flux_feedback penetrative shortwave consumes q_solar; "
                "passing sw_down simultaneously would mix two solar "
                "conventions and double-count the solar heat. Leave "
                "sw_down=None (route the solar component via q_solar)."
            )
    _sf_implicit = bool(getattr(config, "surface_forcing_implicit", False))
    _stress_implicit = bool(getattr(config, "surface_stress_implicit", False))
    if (getattr(config, "surface_stress_nemo_fold_vector_sign", False)
            and not _stress_implicit):
        # The explicit stage-10b' deposit never reads the fold sign.
        raise ValueError(
            "surface_stress_nemo_fold_vector_sign requires "
            "surface_stress_implicit=True")
    # Two selectors reach the external-forcing shortwave path: the NEMO qsr
    # identities live on physics.shortwave_penetration.scheme (the shared
    # pipeline consumes the same field), every other choice on
    # surface_forcing.shortwave_scheme.  Both set = refuse, never a silent
    # precedence.
    _sw_pen_scheme = getattr(
        getattr(getattr(config, "physics", None), "shortwave_penetration", None),
        "scheme", None)
    _sw_scheme = getattr(_sf_cfg, "shortwave_scheme", "auto")
    if _sw_pen_scheme in ("nemo_qsr_2bd", "nemo_qsr_rgb"):
        if _sw_scheme != "auto":
            raise ValueError(
                f"physics.shortwave_penetration.scheme={_sw_pen_scheme!r} and "
                f"surface_forcing.shortwave_scheme={_sw_scheme!r} both select the "
                "external-forcing shortwave path; leave "
                "surface_forcing.shortwave_scheme='auto' on a NEMO qsr card.")
        _sw_scheme = _sw_pen_scheme
    elif (_sw_pen_scheme is not None
          and surface_forcing is not None
          and getattr(surface_forcing, "sw_down", None) is not None
          and getattr(surface_forcing, "q_net", None) is not None):
        # One owner for the shortwave deposit: with q_net and sw_down the
        # external stage below removes sw_down from q_net and puts it down its
        # own profile, and the shared physics pipeline would deposit 100% of the
        # same sw_down again (column gains q_net + sw).
        raise ValueError(
            f"physics.shortwave_penetration.scheme={_sw_pen_scheme!r} and the "
            "external surface forcing (q_net and sw_down given) would both deposit the "
            "shortwave. Set physics.shortwave_penetration=None and choose the "
            "profile with surface_forcing.shortwave_scheme / "
            "shortwave_water_type / shortwave_skin_fraction.")
    (du_dt, dv_dt, dT_dt, dS_dt, dT_surf_heat,
     diag_surface_stress_u, diag_surface_stress_v) = (
        _bc_external_surface_forcing(
            du_dt, dv_dt, dT_dt, dS_dt, surface_forcing, u, v, T, S,
            h_k, z_coord, J, grid, rho_0, mask, mask_3d,
            route_heat_to_implicit=_sf_implicit,
            withhold_stress=_stress_implicit,
            shortwave_scheme=_sw_scheme,
            shortwave_water_type=getattr(_sf_cfg, "shortwave_water_type", "II"),
            shortwave_skin_fraction=getattr(_sf_cfg, "shortwave_skin_fraction", None),
            shortwave_time_step_s=getattr(
                getattr(getattr(config, "physics", None),
                        "shortwave_penetration", None),
                "nemo_time_step_s", None),
            c_sw=getattr(
                getattr(getattr(config, "physics", None), "constants", None),
                "c_sw", None),
        )
    )
    return (du_dt, dv_dt, dT_dt, dS_dt, dT_surf_heat, diag_surface_stress_u,
            diag_surface_stress_v, _sf_implicit)

def latlon_cgrid_ocean_baroclinic_tendencies(
    state: LatLonCGridOceanState,
    grid: LatLonGrid,
    z_coord: OceanZStarCoordinate,
    config: LatLonCGridOceanConfig = LatLonCGridOceanConfig.from_flat(),
    physics_fn=None,
    surface_forcing=None,
    sponge=None,
    dt: float = 300.0,
    diagnose_momentum: bool = False,
    surface_tracer_forcing_fn=None,
    vertex_mask=None,
    momentum_only: bool = False,
    precomputed_geom_density=None,
    skip_lateral_viscosity: bool = False,
    ldf_state=None,
    zad_continuity_dt=None,
    zad_freshwater_eta_tendency=None,
    momentum_flux_transport_velocity=None,
    up3_upwind_selector=None,
    momentum_flux_face_thickness=None,
    ldf_thickness_operands=None,
    ldf_metric_reciprocal_operands=None,
    nemo_smagorinsky_coefficient_override=None,
    ene_metric_reciprocals=None,
    ene_generic_f_vtx=False,
    legacy_hpg_algebraic=False,
    nemo_operator_association: bool = False,
    nemo_stage1_ldf_source_order: bool = False,
    return_nemo_operator_components: bool = False,
    nemo_stage_zad_operands=None,
    nemo_stage_zad_operand_observer=None,
    nemo_stage_zad_eta_after_override=None,
    nemo_vorticity_q_override=None,
    nemo_vorticity_transport_override=None,
    nemo_literal_hpg_vmask=None, nemo_stage_r3f=None, nemo_stage_r3t_stretch=None,
    tracer_row_weight=None,
):
    """Compute 3D baroclinic tendencies on a C-grid lat-lon grid.

    z* calls on the default path run on the shared core
    (:func:`latlon_ocean_pe_tendencies`, thickness-weighted lateral tracer
    diffusion).  Everything else -- partial cells, NEMO options and hooks,
    ``diagnose_momentum``, WENO / flux-form momentum, non-linear drag, implicit
    surface or sponge placement -- runs the original code
    (:func:`_latlon_tendencies_outside_core`; see its docstring for the
    arguments) with the same lateral tracer diffusion; routing the NEMO lanes
    through the shared core needs the NEMO reference data, which lives on
    another machine.

    ``z_coord``: land must be inactive in it.  The model hands it over that way; whoever
    calls this function directly with a bathymetry that gives land a depth passes
    ``vertical.land_is_rock(z_coord, state.land_mask.data)`` (#3479).
    """
    extra = {k: v for k, v in locals().items()
             if k not in ("state", "grid", "z_coord", "config")}
    if _outside_shared_core(z_coord, config, extra) is None:
        return latlon_ocean_pe_tendencies(
            state, grid, z_coord, config, sponge=sponge, dt=dt, physics_fn=physics_fn,
            surface_forcing=surface_forcing, vertex_mask=vertex_mask,
            momentum_only=momentum_only, skip_lateral_viscosity=skip_lateral_viscosity,
            precomputed_geom_density=precomputed_geom_density,
            tracer_row_weight=tracer_row_weight)
    return _latlon_tendencies_outside_core(state, grid, z_coord, config, **extra)


def _latlon_tendencies_outside_core(
    state: LatLonCGridOceanState,
    grid: LatLonGrid,
    z_coord: OceanZStarCoordinate,
    config: LatLonCGridOceanConfig = LatLonCGridOceanConfig.from_flat(),
    physics_fn=None,
    surface_forcing=None,
    sponge=None,
    dt: float = 300.0,
    diagnose_momentum: bool = False,
    surface_tracer_forcing_fn=None,
    vertex_mask=None,
    momentum_only: bool = False,
    precomputed_geom_density=None,
    skip_lateral_viscosity: bool = False,
    ldf_state=None,
    zad_continuity_dt=None,
    zad_freshwater_eta_tendency=None,
    momentum_flux_transport_velocity=None,
    up3_upwind_selector=None,
    momentum_flux_face_thickness=None,
    ldf_thickness_operands=None,
    ldf_metric_reciprocal_operands=None,
    nemo_smagorinsky_coefficient_override=None,
    ene_metric_reciprocals=None,
    ene_generic_f_vtx=False,
    legacy_hpg_algebraic=False,
    nemo_operator_association: bool = False,
    nemo_stage1_ldf_source_order: bool = False,
    return_nemo_operator_components: bool = False,
    nemo_stage_zad_operands=None,
    nemo_stage_zad_operand_observer=None,
    nemo_stage_zad_eta_after_override=None,
    nemo_vorticity_q_override=None,
    nemo_vorticity_transport_override=None,
    nemo_literal_hpg_vmask=None, nemo_stage_r3f=None, nemo_stage_r3t_stretch=None,
    tracer_row_weight=None,
):
    """Compute 3D baroclinic tendencies on a C-grid lat-lon grid.

    Parameters
    ----------
    state : LatLonCGridOceanState
    grid : LatLonGrid
    z_coord : OceanZStarCoordinate
    config : LatLonCGridOceanConfig
    physics_fn : callable, optional
    surface_forcing : optional
    sponge : SpongeForcing, optional
        Sponge layer relaxation fields (gamma, T_ref, S_ref, u_ref, v_ref).
    diagnose_momentum : bool
        If ``True``, capture each momentum-tendency component at its
        point of computation and return a
        ``(tendencies, MomentumTendencyDiagnostics)`` tuple instead of
        just ``tendencies``.  Used by the budget-closure infrastructure;
        adds memory but no recompilation.  Default ``False`` (existing
        behavior).
    surface_tracer_forcing_fn : callable, optional
        Surface-restoring physics function (``make_surface_forcing_physics``)
        used ONLY when ``config.surface_forcing_implicit`` is True.  In that
        mode ``physics_fn`` is built with ``surface_forcing.scheme="none"`` (so
        the restoring is NOT summed into ``dT_dt``); this function instead
        supplies the restoring RATE which — together with the prescribed
        q_net / shortwave heat (also withheld from ``dT_dt``) — is returned on
        ``tendencies.surface_tracer_forcing`` for the implicit (backward-Euler)
        application in the model step.  ``None`` (default) ⇒ surface forcing is
        applied explicitly (bit-identical legacy path).
    ldf_state : (T_ldf, S_ldf, u_ldf, v_ldf) tuple, optional
        Private, ``nemo_mlf`` single-pass transcription only (#1226 P1;
        ``stpmlf.F90:275`` ``dyn_ldf(Kbb,Kmm,...)`` / ``:437`` ``tra_ldf(Kbb,
        Kmm,...)``): when given, ONLY the lateral-friction (``dyn_ldf`` /
        ``_bc_horizontal_viscosity``) and lateral tracer-diffusion (``tra_ldf``
        / ``_bc_tracer_tendencies``) calls read these arrays instead of the
        step's own ``u, v, T, S`` — every OTHER term in this function
        (advection, vorticity, HPG, GM/Redi bolus, physics, forcing) keeps
        reading the step's own state.  This is the ONE local-argument swap
        NEMO's single tendency pass performs; nothing else may be widened to
        read this tuple (Rule 1d: reading Nbb for MORE terms than dyn_ldf/
        tra_ldf silently changes other terms' time level).  ``None`` (default,
        every existing caller) ⇒ ``u_ldf=u``/``T_ldf=T`` etc. ⇒ bit-identical.

    Returns
    -------
    LatLonCGridOceanTendencies
        When ``diagnose_momentum`` is ``False``.
    (LatLonCGridOceanTendencies, MomentumTendencyDiagnostics)
        When ``diagnose_momentum`` is ``True``.  The diagnostics satisfy
        ``Σ components == du_dt`` (and v) to machine precision.
    """
    u = state.u.data       # (n_lat, n_lon+1, nlev)
    v = state.v.data       # (n_lat+1, n_lon, nlev)
    T = state.T.data       # (n_lat, n_lon, nlev)
    S = state.S.data
    eta = state.eta.data   # (n_lat, n_lon)
    H_bathy = state.H_bathy.data
    mask = state.land_mask.data
    u_mask = state.u_mask.data
    v_mask = state.v_mask.data
    mask_3d = mask[..., jnp.newaxis]
    # 3D face masks: when partial coord is active, faces are wet only
    # where BOTH adjacent cells are wet AT THAT LEVEL — handles columns
    # with different ``bottom_level`` correctly (the active-vs-inactive
    # face case from Phase 3b).  For pure z\\* coord (legacy) and for
    # partial cells with all columns having the same bottom_level,
    # this produces identical results to broadcasting the 2D mask.
    if isinstance(z_coord, OceanPartialCellCoordinate):
        u_mask_3d, v_mask_3d = compute_face_masks_3d(z_coord.is_active, grid)
    else:
        u_mask_3d = u_mask[..., jnp.newaxis]
        v_mask_3d = v_mask[..., jnp.newaxis]

    g_val = config.g
    rho_0 = config.rho_0
    min_water_col = jnp.asarray(config.min_water_column_m, dtype=eta.dtype)
    eta_floor = min_water_col - H_bathy
    eta_safe = jnp.maximum(eta, eta_floor) * mask


    # --- Stages 1-3: geometry (J, h_k) + density (rho_prime) + baroclinic
    # pressure anomaly (p_prime_filled). ---
    # These depend only on eta/T/S (frozen across RK3 momentum sub-stages), so
    # _mom_pert passes them precomputed to skip the EOS + pressure-anomaly
    # recompute (#25).  Bit-identical: same pure _bc_geometry_and_density on the
    # same frozen inputs (compute_frozen_geom_density mirrors the eta_safe
    # derivation above).
    if precomputed_geom_density is not None:
        if len(precomputed_geom_density) == 5:
            J, h_k, rho_prime, p_prime_filled, nemo_hpg_rhd = (
                precomputed_geom_density)
        else:
            J, h_k, rho_prime, p_prime_filled = precomputed_geom_density
            nemo_hpg_rhd = None
    else:
        J, h_k, rho_prime, p_prime_filled, nemo_hpg_rhd = (
            _bc_geometry_and_density(
                eta_safe, H_bathy, z_coord, config, T, S, mask, grid,
                rho_0, g_val, nemo_stage_r3t_stretch,
            ))

    # --- Stages 4-4b: vertical velocity (w), face thicknesses (h_u, h_v),
    # per-layer flux divergence, and perturbation velocities. ---
    h_u, h_v, flux_div_k, w, u_prime, v_prime = (
        _bc_vertical_and_depthmean_velocity(
            h_k, u, v, u_mask_3d, v_mask_3d, grid, z_coord, u_mask, v_mask,
        )
    )
    zad_w, zad_h_u, zad_h_v = w, h_u, h_v
    qco_dt = dt if zad_continuity_dt is None else zad_continuity_dt
    if getattr(config, "zad_qco_evaluation", "generic") == "nemo_literal":
        eta_before_field = getattr(state, "eta_before", None)
        eta_before = (eta if eta_before_field is None
                      else eta_before_field.data)
        qco_tmask_3d = (
            z_coord.is_active.astype(eta.dtype)
            if isinstance(z_coord, OceanPartialCellCoordinate)
            else mask_3d)
        zad_w, zad_h_u, zad_h_v = _nemo_qco_zad_operands(
            eta, eta_before, u, v, grid, z_coord, u_mask_3d, v_mask_3d,
            qco_tmask_3d, qco_dt,
            freshwater_eta_tendency=zad_freshwater_eta_tendency,
            eta_after_override=nemo_stage_zad_eta_after_override,
            # Which NEMO time-stepping program the card runs decides what is
            # sitting in the after-SSH slot when the FIRST wzv call reads it:
            # the RK3 program's own linear extrapolation (stprk3.F90:225 ->
            # stp2d.F90:149 -> stp2d.F90:153) or the leapfrog's ssh_nxt
            # continuity prediction.  This is NEMO's own relationship between
            # the two sources, not an inference across unrelated choices, and
            # it is read from the field the card already states.
            # STATED by the card, never inferred from a sibling selector
            # (decision 75).  Unset on a card that resolves this branch is a
            # hard error, not a guess -- same contract as
            # nemo_stage_momentum_wzv_split.
            after_ssh_form=getattr(config, "nemo_first_wzv_after_ssh", ""),
            # NEMO's 'ssha' slot, carried by the step that wrote it.  Only the
            # carried form reads it; every other form ignores it, so the two
            # existing arms are byte-identical whether or not it is present.
            eta_after_carried=_carried_rk3_after_ssh(state), fold_exchange_ratios=bool(config.rk3_vector_raw_vmask),
            stored_r3_ratios=bool(config.nemo_wzv_stored_r3_ratios),
        )
        # The W/H pair is a materialized NEMO stage boundary.  Without these
        # barriers XLA fuses the full tendency graph back through continuity;
        # the standalone dynzad kernel then differs at every active point even
        # though its captured operands are bit-exact (round 40).
        zad_w = jax.lax.optimization_barrier(zad_w)
        zad_h_u = jax.lax.optimization_barrier(zad_h_u)
        zad_h_v = jax.lax.optimization_barrier(zad_h_v)
    _zad_pre = {"w": zad_w, "h_u": zad_h_u, "h_v": zad_h_v}
    if nemo_stage_zad_operands is not None:
        # None preserves a live operand; Round 121 substitutes W alone.
        _ow, _ohu, _ohv = nemo_stage_zad_operands
        zad_w = zad_w if _ow is None else jnp.asarray(_ow, dtype=zad_w.dtype)
        zad_h_u = zad_h_u if _ohu is None else jnp.asarray(_ohu, dtype=zad_h_u.dtype)
        zad_h_v = zad_h_v if _ohv is None else jnp.asarray(_ohv, dtype=zad_h_v.dtype)
        zad_w, zad_h_u, zad_h_v = jax.tree.map(jax.lax.optimization_barrier, (zad_w, zad_h_u, zad_h_v))
    if callable(nemo_stage_zad_operand_observer):
        # WRITE-only.  "w"/"h_u"/"h_v" are the operands before substitution;
        # the *_consumed triple is what dyn_zad actually reads.  The callback
        # cannot feed a value back into the compiled computation.
        jax.debug.callback(nemo_stage_zad_operand_observer,
                           {**_zad_pre, "u": u, "v": v, "w_consumed": zad_w,
                            "h_u_consumed": zad_h_u, "h_v_consumed": zad_h_v},
                           ordered=False)

    # --- 5. Coriolis ---
    # Coriolis is NOT included in the returned momentum tendencies.
    # It is applied as a forward-backward (Matsuno) step in the step
    # function (ocean_model_latlon_cgrid.py), which is unconditionally
    # stable for inertial oscillations.  Forward Euler Coriolis amplifies
    # by sqrt(1 + (f*dt)^2) per step and blows up within ~1 day at
    # high latitudes.

    # --- Stages 6 / 6-7 / 6b: KE gradient + pressure gradient + Adcroft
    # partial-cell PGF correction. ---
    _mom_adv = config.momentum_advection
    # WENO order, used only inside the WENO branches of the vertical-advection
    # stage (None otherwise -> never dereferenced). The PV-flux stage computes
    # its own copy internally.
    _weno_order = {"weno5": 5, "weno7": 7, "weno9": 9}.get(_mom_adv)
    (dKE_dx, dp_dx, dKE_dy, dp_dy,
     direct_hpg_u, direct_hpg_v) = _bc_ke_and_pressure_gradients(
        u, v, p_prime_filled, rho_prime, grid, config, z_coord,
        eta_safe, H_bathy, g_val, mask,
        legacy_hpg_algebraic=legacy_hpg_algebraic,
        nemo_hpg_rhd=nemo_hpg_rhd, nemo_stage_r3t_stretch=nemo_stage_r3t_stretch,
    )
    # Flux-form momentum advection (stage 7b below) provides the FULL horizontal
    # advection -div(transport(x)u), which already includes the kinetic-energy
    # gradient. The vector-invariant form instead splits advection into the KE
    # gradient (here) + the PV flux (stage 7b). So under flux_form, drop the KE
    # gradient here to avoid double-counting; KE_PGF then carries only the
    # pressure gradient.
    if _mom_adv == "flux_form":
        dKE_dx = jnp.zeros_like(dKE_dx)
        dKE_dy = jnp.zeros_like(dKE_dy)

    # --- 7. Momentum tendencies (non-Coriolis only) ---
    # Capture each term as a named local so the same expression feeds
    # both the integration and the optional diagnostics path.
    hpg_tendency_u = _nemo_hpg_tendency_from_pressure_or_direct(
        dp_dx, rho_0, direct_hpg_u)
    hpg_tendency_v = _nemo_hpg_tendency_from_pressure_or_direct(
        dp_dy, rho_0, direct_hpg_v)
    _nemo_stage1_hook = (
        isinstance(nemo_operator_association, tuple)
        and len(nemo_operator_association) >= 2
        and nemo_operator_association[0] == "stage1-source-order")
    _nemo_stage1_source_order = (
        _nemo_stage1_hook or bool(nemo_stage1_ldf_source_order))
    if _nemo_stage1_hook:
        _nemo_stage1_keg_arm = (
            nemo_operator_association[2]
            if len(nemo_operator_association) >= 3 else "baseline")
    elif config.rk3_vector_rhs_nemo_order:
        # NEMO runs both: stp_2D's stage-1 order and dyn_keg's subtraction.
        _nemo_stage1_keg_arm = "nemo-keg-guard"
    else:
        _nemo_stage1_keg_arm = "baseline"
    if _nemo_stage1_hook and nemo_operator_association[1] is not None:
        # Production-closure ULP plant only.  The private model hook supplies a
        # complete HPG pair; no public configuration can reach this branch.
        hpg_tendency_u, hpg_tendency_v = nemo_operator_association[1]
    KE_PGF_u = -dKE_dx + hpg_tendency_u
    KE_PGF_v = -dKE_dy + hpg_tendency_v
    _nemo_vector_order = (
        bool(nemo_operator_association) and _mom_adv != "flux_form")
    if _nemo_vector_order:
        # NEMO stprk3_stg calls dyn_hpg, dyn_vor, then dyn_adv; the vector
        # dyn_adv calls dyn_keg before dyn_zad.  Keep those routine boundaries
        # visible to XLA so the shared Krhs accumulator has NEMO's association.
        # Diagnostics retain their historical combined KE_PGF bucket below.
        du_dt = jax.lax.optimization_barrier(hpg_tendency_u)
        dv_dt = jax.lax.optimization_barrier(hpg_tendency_v)
        _nemo_after_hpg_u = du_dt
        _nemo_after_hpg_v = dv_dt
    else:
        du_dt = KE_PGF_u
        dv_dt = KE_PGF_v
        _nemo_after_hpg_u = du_dt
        _nemo_after_hpg_v = dv_dt
    # Diagnostics scaffolding: zero arrays for terms that may be
    # inactive in this config; overwritten below where active.
    _diag_zero_u = jnp.zeros_like(du_dt)
    _diag_zero_v = jnp.zeros_like(dv_dt)
    diag_vortcor_u = _diag_zero_u
    diag_vortcor_v = _diag_zero_v
    # The flux-form horizontal advection shares ``diag_vortcor`` with the
    # rotation terms (stage 7b writes it, the een_planetary / face-f branches
    # then add Coriolis into the same slot), so the published decomposition
    # cannot otherwise separate NEMO's ``dyn_vor`` from its ``dyn_adv`` on a
    # flux-form card.  Kept here as its own array for the operator-component
    # bundle only; nothing reads it in the tendency.
    _flux_hadv_u = _diag_zero_u
    _flux_hadv_v = _diag_zero_v
    diag_Dterm_u = _diag_zero_u    # WENO momentum-advection D-term;
    diag_Dterm_v = _diag_zero_v    # zero unless WENO + weno_d_term active.
    diag_vertadv_u = _diag_zero_u
    diag_vertadv_v = _diag_zero_v
    diag_Ah_lap_u = _diag_zero_u
    diag_Ah_lap_v = _diag_zero_v
    diag_Bh_bilap_u = _diag_zero_u
    diag_Bh_bilap_v = _diag_zero_v
    diag_Cs_smag_u = _diag_zero_u
    diag_Cs_smag_v = _diag_zero_v
    diag_Cl_leith_u = _diag_zero_u
    diag_Cl_leith_v = _diag_zero_v
    diag_botdrag_u = _diag_zero_u
    diag_botdrag_v = _diag_zero_v
    diag_Av_vert_u = _diag_zero_u
    diag_Av_vert_v = _diag_zero_v
    diag_phys_u = _diag_zero_u
    diag_phys_v = _diag_zero_v
    diag_sponge_u = _diag_zero_u
    diag_sponge_v = _diag_zero_v

    # --- Stage 7b: horizontal momentum advection. Flux-form (-div(transport(x)u),
    # Veros/MOM6 style) or the default vector-invariant PV flux. Both fill the
    # same diagnostic slot. ---
    _vorticity_selection = getattr(config, "vorticity_scheme", "al81")
    _vorticity_scheme = getattr(
        _vorticity_selection, "scheme", _vorticity_selection)
    _nemo_ene_operands = None
    if getattr(config, "een_nemo_relative_vorticity", False) and (
            _mom_adv != "vector_invariant" or _vorticity_scheme != "een_total"):
        # Only the vector-invariant een_total triad (NEMO's vor_een) reads
        # np_CRV's relative vorticity; flux form ignores the switch and WENO
        # would apply it outside the NEMO triad.
        raise ValueError(
            "een_nemo_relative_vorticity requires vector-form "
            "vorticity_scheme='een_total'; got "
            f"momentum_advection={_mom_adv!r}, "
            f"vorticity_scheme={_vorticity_scheme!r}")
    if _mom_adv == "flux_form":
        # NEMO dynadv_up3 consumes ONE face thickness -- e3u(Kmm) =
        # e3u_0*(1+r3u(Kmm)) (domzgr_substitute.h90:127; domqco.F90:219-220)
        # -- in the transport zFu (stprk3_stg.F90:273) and as the divisor of
        # the flux divergence (dynadv_up3.F90:205-207).  The WS-RK3 stage
        # program hands that pair in (built once by _nemo_ws_qco_stage_faces,
        # the same kernel the tracer transport and the vertical UP3 use);
        # every other caller keeps this function's own min-rule h_u/h_v,
        # bit-identical.  The min of the two STRETCHED T thicknesses is first
        # order wrong in the ssh difference across the face (measured: the
        # whole OVERFLOW-zps kt=2 stage-3 u remainder and the slow_u debt).
        _h_u_adv, _h_v_adv = (
            (h_u, h_v) if momentum_flux_face_thickness is None
            else momentum_flux_face_thickness)
        _h_u_momentum = _h_u_adv
        _h_v_momentum = _h_v_adv
        _h_vtx_operand = None
        du_dt, dv_dt, diag_vortcor_u, diag_vortcor_v = (
            _bc_horizontal_momentum_advection_flux_form(
                du_dt, dv_dt, u, v, _h_u_adv, _h_v_adv, u_mask_3d, v_mask_3d,
                mask, grid, config,
                transport_velocity=momentum_flux_transport_velocity,
                up3_upwind_selector=up3_upwind_selector,
            )
        )
        # Captured BEFORE the rotation branches below add Coriolis into the
        # same diagnostic slot.
        _flux_hadv_u = diag_vortcor_u
        _flux_hadv_v = diag_vortcor_v
        if _vorticity_scheme == "een_planetary":
            # NEMO runs dyn_vor and dyn_adv as two separate subroutines even in
            # flux form: the energy-and-enstrophy triad supplies the ROTATION
            # (dynvor.F90:711-814 under ln_dynvor_een), and dynadv_up3 supplies
            # the advection.  legoESM's flux-form arm has only ever had the
            # 4-point C-grid average for rotation; this branch gives it NEMO's
            # operator instead.  The triad is the SAME one the vector-invariant
            # cards already run -- it is fed a zero relative vorticity (see
            # _bc_pv_flux) so what it transports is ff_f/e3f alone.  Stage 7b'
            # below is gated off for this scheme, so f enters exactly once.
            _h_vtx_ov = None
            _f_vtx_ov = None
            if config.een_e3f_scheme == "nemo_avg4":
                from legoesm.ocean.vertical import (
                    nemo_qco_live_vorticity_e3f_cgrid,
                )
                _h_vtx_ov = nemo_qco_live_vorticity_e3f_cgrid(
                    state.eta.data, z_coord, h_k.dtype, nn_e3f_typ=0, grid=grid, r3f_native=nemo_stage_r3f)
                _f_vtx_ov = (
                    vertex_coriolis(grid) if ene_generic_f_vtx
                    else nemo_een_ene_vertex_coriolis(grid)
                )
            _h_vtx_operand = _h_vtx_ov
            du_dt, dv_dt, _cor_u, _cor_v = _bc_pv_flux(
                du_dt, dv_dt, u, v, _h_u_adv, _h_v_adv, h_k,
                u_mask_3d, v_mask_3d, mask, grid, "vector_invariant",
                config.weno_smoothness,
                vertex_mask=vertex_mask,
                enstrophy_metric=config.vortcor_enstrophy_metric,
                reconstruct_zeta=config.vortcor_reconstruct_zeta,
                vorticity_scheme="een_planetary",
                een_q_boundary=getattr(config, "een_q_boundary", "neumann_fill"),
                een_fold_image_v=getattr(
                    config, "een_fold_image_v_row", False),
                een_fold_halo_v=bool(config.rk3_vector_raw_vmask),
                een_written_order=getattr(config, "een_vorticity_written_order", False),  # noqa: E501
                een_e3f_scheme=config.een_e3f_scheme,
                een_metric_weighting=getattr(
                    config, "een_metric_weighting", "off"),
                dz_ref=z_coord.dz_ref,
                h_vtx_override=_h_vtx_ov,
                f_vtx_override=_f_vtx_ov,
                metric_reciprocals=ene_metric_reciprocals,
            )
            diag_vortcor_u = diag_vortcor_u + _cor_u
            diag_vortcor_v = diag_vortcor_v + _cor_v
    else:
        # NEMO's vector-invariant ENE/EEN operators multiply velocity by the
        # same e3u/e3v(Kmm) face thickness as the stage transport
        # (dynvor.F90).  WS-RK3 supplies that canonical QCO pair; callers
        # without one retain this routine's historical min-rule pair.
        _h_u_vor, _h_v_vor = (
            (h_u, h_v) if momentum_flux_face_thickness is None
            else momentum_flux_face_thickness)
        _h_u_momentum = _h_u_vor
        _h_v_momentum = _h_v_vor
        _h_vtx_override = None
        _f_vtx_override = None
        if config.een_e3f_scheme == "nemo_avg4":
            from legoesm.ocean.vertical import nemo_qco_live_vorticity_e3f_cgrid
            _h_vtx_override = nemo_qco_live_vorticity_e3f_cgrid(
                state.eta.data, z_coord, h_k.dtype, nn_e3f_typ=0, grid=grid, r3f_native=nemo_stage_r3f)
            _f_vtx_override = (
                vertex_coriolis(grid) if ene_generic_f_vtx
                else nemo_een_ene_vertex_coriolis(grid)
            )
        _h_vtx_operand = _h_vtx_override
        _pv_result = _bc_pv_flux(
            du_dt, dv_dt, u, v, _h_u_vor, _h_v_vor, h_k,
            u_mask_3d, v_mask_3d, mask, grid, _mom_adv,
            config.weno_smoothness,
            vertex_mask=vertex_mask,
            enstrophy_metric=config.vortcor_enstrophy_metric,
            reconstruct_zeta=config.vortcor_reconstruct_zeta,
            vorticity_scheme=_vorticity_scheme,
            een_q_boundary=getattr(config, "een_q_boundary", "neumann_fill"),
            een_fold_image_v=getattr(
                config, "een_fold_image_v_row", False),
            # This newly added north-triad/U-transport halo is part of G6's
            # raw-V-support program.  Earlier ORCA2G cards retain the existing
            # fold-image V operands but must not enter this G6-only extension.
            een_fold_halo_v=bool(config.rk3_vector_raw_vmask),
            een_written_order=getattr(config, "een_vorticity_written_order", False),  # noqa: E501
            een_e3f_scheme=config.een_e3f_scheme,
            een_metric_weighting=getattr(
                config, "een_metric_weighting", "off"),
            een_nemo_zeta=config.een_nemo_relative_vorticity,
            een_nemo_top_f_u_halo=config.een_nemo_top_f_u_halo,
            nemo_f_area=(_nemo_f_vertex_area(grid, z_coord)
                         if config.een_nemo_relative_vorticity else None),
            dz_ref=z_coord.dz_ref,
            h_vtx_override=_h_vtx_override,
            f_vtx_override=_f_vtx_override,
            metric_reciprocals=ene_metric_reciprocals,
            ln_dynvor_msk=getattr(
                _vorticity_selection, "ln_dynvor_msk", None),
            potential_vorticity_override=nemo_vorticity_q_override,
            metric_transport_override=nemo_vorticity_transport_override,
            return_ene_operands=return_nemo_operator_components,
        )
        if return_nemo_operator_components:
            (du_dt, dv_dt, diag_vortcor_u, diag_vortcor_v,
             _nemo_ene_operands) = _pv_result
        else:
            du_dt, dv_dt, diag_vortcor_u, diag_vortcor_v = _pv_result

    # --- Stage 7b': PLANETARY Coriolis as an explicit tendency (Veros-faithful).
    # When config.coriolis_scheme == "explicit_ab2", the plain f×u of the FULL
    # velocity (Veros core/momentum.py tend_coriolisf) ENTERS du_dt/dv_dt here,
    # so (a) its depth-mean reaches the barotropic slow forcing F_slow in the
    # model step (= Veros solve_stream.py uloc/vloc = depth-integral of du
    # INCLUDING Coriolis), and (b) its perturbation reaches the 3-D du_dt_pert,
    # both then AB2-extrapolated with the 1.5/0.6 weights. The model step skips
    # the Matsuno sub-step and gates the barotropic solver's own Coriolis
    # addition OFF (no double count). Reuses the shared ``coriolis_cgrid`` C-grid
    # operator (the 0.25 4-point average of f·v→u, −f·u→v with f_u/f_v two-point
    # face averages) — IDENTICAL stencil to the Matsuno split, so no new numerics.
    # Folded into the ``vortcor`` diagnostic slot (which then carries (f+ζ)×u,
    # mirroring Veros where Coriolis and relative-vorticity advection are sibling
    # momentum-advection terms) so the Σ-components-==-du_dt closure is preserved
    # with no MomentumTendencyDiagnostics field change. Static Python branch on
    # the config string ⇒ default ("matsuno_split") is bit-identical: this block
    # is not traced at all.
    if (getattr(config, "coriolis_scheme", "matsuno_split") == "explicit_ab2"
            and _vorticity_scheme
            not in ("ene_total", "ens_total", "een_total", "een_planetary")):
        # (ene_total / een_total carry the planetary term INSIDE the vorticity
        # flux — NEMO np_CRV (ENE) / ln_dynvor_een (EEN) — so the separate
        # face-f add would double-count f.)
        # Pass u_mask=None so the operator does not apply its 2-D mask; we apply
        # the 3-D face mask here (= the partial-cell-aware u_mask_3d/v_mask_3d
        # computed above, which the rest of the tendency uses), so the explicit
        # Coriolis is wet exactly where every other momentum term is.
        cor_u, cor_v = coriolis_cgrid(u, v, grid, u_mask=None, v_mask=None)
        cor_u = cor_u * u_mask_3d
        cor_v = cor_v * v_mask_3d
        du_dt = du_dt + cor_u
        dv_dt = dv_dt + cor_v
        diag_vortcor_u = diag_vortcor_u + cor_u
        diag_vortcor_v = diag_vortcor_v + cor_v

    _nemo_after_vor_u = du_dt
    _nemo_after_vor_v = dv_dt
    # On the ordinary combined HPG+KEG path this is the first boundary after
    # both terms have entered; the explicit association arms overwrite it at
    # their separate KEG addition.
    _nemo_after_keg_u = du_dt
    _nemo_after_keg_v = dv_dt
    if _nemo_vector_order:
        # End dyn_vor; then dyn_keg is the first subroutine of dyn_adv.
        du_dt = jax.lax.optimization_barrier(du_dt)
        dv_dt = jax.lax.optimization_barrier(dv_dt)
        _nemo_after_vor_u = du_dt
        _nemo_after_vor_v = dv_dt
        # dynkeg.f90:128-130 evaluates the metric-scaled KE-gradient product
        # inside the Krhs subtraction.  ``optimization_barrier`` disappears
        # from optimized HLO and lets XLA contract that product into the add;
        # G1b's public source-order selector materializes the product only.
        if config.rk3_vector_rhs_nemo_order:
            du_dt = _nemo_keg_accumulate(du_dt, dKE_dx)
            dv_dt = _nemo_keg_accumulate(dv_dt, dKE_dy)
        else:
            # Preserve private measurement arms exactly as they ran before
            # G1b selected the contraction guard.
            du_dt = jax.lax.optimization_barrier(du_dt + (-dKE_dx))
            dv_dt = jax.lax.optimization_barrier(dv_dt + (-dKE_dy))
        _nemo_after_keg_u = du_dt
        _nemo_after_keg_v = dv_dt

    # --- Stage 7c: WENO divergence (D-term) dissipation. ---
    du_dt, dv_dt, diag_Dterm_u, diag_Dterm_v = _bc_dterm(
        du_dt, dv_dt, u, v, u_mask_3d, v_mask_3d, mask, grid, config, _mom_adv,
        _weno_order if _weno_order is not None else 5,
    )

    # --- Stage 8: vertical momentum advection. ---
    # ``u``/``v`` (FULL velocity) are passed as ``u_full``/``v_full`` for the
    # Veros-faithful ``centered_full`` scheme; the default
    # ``upwind_perturbation`` scheme ignores them and advects ``u_prime``.
    # dyn_zad updates the pivot V row too (dynzad.f90:118-119); the compact
    # mask is dry there, NEMO's raw vmask is not.
    du_dt, dv_dt, diag_vertadv_u, diag_vertadv_v = _bc_vertical_momentum_advection(
        du_dt, dv_dt, u_prime, v_prime, zad_w, zad_h_u, zad_h_v,
        u_mask_3d, (jnp.asarray(nemo_literal_hpg_vmask, dtype=dv_dt.dtype)
                    if (nemo_literal_hpg_vmask is not None
                        and bool(config.rk3_vector_raw_vmask)) else v_mask_3d),
        grid, _mom_adv, _weno_order, config, diagnose_momentum,
        u_full=u, v_full=v,
    )
    _nemo_zad_term_u = diag_Dterm_u + diag_vertadv_u
    _nemo_zad_term_v = diag_Dterm_v + diag_vertadv_v
    _nemo_after_adv_u = du_dt
    _nemo_after_adv_v = dv_dt
    if _nemo_vector_order:
        # End dyn_zad / dyn_adv before any following tendency routine.
        du_dt = jax.lax.optimization_barrier(du_dt)
        dv_dt = jax.lax.optimization_barrier(dv_dt)
        _nemo_after_adv_u = du_dt
        _nemo_after_adv_v = dv_dt

    # --- Stage 8b: GH #480 N/S free-slip-wall grid-mode filter. ---
    # At a free-slip N/S wall the 2dx-in-lon, v-dominant, ROTATIONAL grid mode
    # (which has ~zero zonal velocity) is UN-DISSIPATABLE by the vector-invariant
    # WENO advection — meridional upwinding (large v) only damps lat structure,
    # the vorticity flux that would damp the lon mode is x mass-flux≈0. It grows
    # ONLY in the first/last few wall rows (interior is clean) and NaNs day 11.
    # This is a BOUNDARY-LOCALISED 2dx Shapiro filter on the wall rows only (NOT a
    # domain viscosity / closure): identically zero in the interior. Validated:
    # §5 W9V no-closure survives 16 d at the Oceananigans-oracle amplitude (~0.06).
    _before_friction = (du_dt, dv_dt)
    du_dt, dv_dt = _bc_wall_grid_filter(
        du_dt, dv_dt, u, v, u_mask_3d, v_mask_3d,
        config.wall_grid_filter_rate_s, _mom_adv,
    )

    # --- Stage 9: tracer diffusion tendencies (dT_dt, dS_dt). ---
    _mixing = None
    if momentum_only:
        # RK3 momentum sub-stages freeze T/S, so this tracer-diffusion
        # tendency is recomputed identically and DISCARDED by the caller
        # (_mom_pert reads only du_dt/dv_dt).  Skip it => bit-identical
        # momentum (the momentum stages never read dT_dt/dS_dt), saving the
        # laplacian/biharmonic + vertical-diffusion compute AND its lat-halos
        # per RK sub-stage (codex halo-hunt #3).  The physics/forcing/sponge
        # blocks below still run (they also produce momentum tendencies); their
        # tracer additions land on this zero and are discarded by the caller.
        dT_dt = jnp.zeros_like(T)
        dS_dt = jnp.zeros_like(S)
    else:
        # ``ldf_state`` (nemo_mlf row 28 ``tra_ldf(Kbb)``): the lateral
        # tracer-diffusion tendency ALONE reads the swapped-in tracers; every
        # other consumer of ``T``/``S`` in this function is untouched. ``None``
        # -> T_ldf_local is T -> bit-identical.
        _T_ldf_local = T if ldf_state is None else ldf_state[0]
        _S_ldf_local = S if ldf_state is None else ldf_state[1]
        dT_dt, dS_dt, _mixing = _bc_tracer_tendencies(
            _T_ldf_local, _S_ldf_local, config, grid, mask, J, z_coord, h_k,
            (u_mask, v_mask), dt, tracer_row_weight)
    # AB2 "advective" scope: snapshot the LATERAL tracer-diffusion tendency
    # (computed from the pre-step tracer T^n/S^n, exactly Veros's
    # ``tr[tau]``-evaluated ``hor_diffusion``) BEFORE surface forcing / sponge /
    # physics are summed in below, so it can be split into the weight-1.0
    # dissipative bucket. ``None`` under the default "total" scope ⇒ no extra
    # arrays, bit-identical. The GM/Redi isoneutral+skew part is added to this
    # bucket in the model step (where GM/Redi is computed).
    _ab2_advective = getattr(config, "ab2_scope", "total") == "advective"
    if _ab2_advective:
        dT_diss_lat = dT_dt
        dS_diss_lat = dS_dt
        # Remove the lateral diffusion from the AB2-extrapolated tracer
        # tendency; the advective tracer update (model step) then runs on a
        # dT_dt that carries only the NON-dissipative sources added below
        # (physics / surface forcing / sponge). The lateral diffusion is
        # re-applied at weight 1.0 in the model step.
        dT_dt = jnp.zeros_like(dT_dt)
        dS_dt = jnp.zeros_like(dS_dt)
    else:
        dT_diss_lat = None
        dS_diss_lat = None

    # --- Stages 10 + 10b: horizontal + meridional viscosity. ---
    # The raw LDF velocity operand is defined even on the non-executed stage-2
    # arm so the live trace can state the operator's absence without an
    # unbound diagnostic value.
    _heats = resolve_frictional_heating(config)
    _u_ldf_local = u if ldf_state is None else ldf_state[2]
    _v_ldf_local = v if ldf_state is None else ldf_state[3]
    if skip_lateral_viscosity:
        # NEMO WS-RK3 stage 2 (stprk3_stg:318-334): eos+hpg+vor+adv ONLY —
        # dyn_ldf is applied at stages 1 and 3, not 2. Static bool; the zero
        # diagnostics keep the per-step closure identity.
        _zu = jnp.zeros_like(du_dt)
        _zv = jnp.zeros_like(dv_dt)
        (diag_Ah_lap_u, diag_Ah_lap_v, diag_Bh_bilap_u, diag_Bh_bilap_v,
         diag_Cs_smag_u, diag_Cs_smag_v, diag_Cl_leith_u, diag_Cl_leith_v) = (
            _zu, _zv, _zu, _zv, _zu, _zv, _zu, _zv)
        kdiss_h_cell = None
    else:
        # ``ldf_state`` (nemo_mlf row 17 ``dyn_ldf(Kbb)``): the lateral-friction
        # tendency ALONE reads the swapped-in velocity; ``du_dt``/``dv_dt``
        # (the accumulator this ADDS to) and every other consumer of ``u``/
        # ``v`` in this function stay on the step's own state. ``None`` ->
        # u_ldf_local is u -> bit-identical.
        (du_dt, dv_dt, diag_Ah_lap_u, diag_Ah_lap_v, diag_Bh_bilap_u,
         diag_Bh_bilap_v, diag_Cs_smag_u, diag_Cs_smag_v, diag_Cl_leith_u,
         diag_Cl_leith_v, kdiss_h_cell) = _bc_horizontal_viscosity(
            du_dt, dv_dt, _u_ldf_local, _v_ldf_local, grid, mask, u_mask,
            v_mask, config, z_coord, H_bathy, dt,
            rho_prime=rho_prime, h_k=h_k,
            ldf_thickness_operands=ldf_thickness_operands,
            ldf_metric_reciprocal_operands=ldf_metric_reciprocal_operands,
            nemo_smagorinsky_coefficient_override=(
                nemo_smagorinsky_coefficient_override),
            vertex_mask=vertex_mask,
            T=T, S=S,
            sponge_visc2=getattr(sponge, "visc2", None),
        )
    _nemo_after_ldf_u = du_dt
    _nemo_after_ldf_v = dv_dt
    _nemo_ldf_term_u = (diag_Ah_lap_u + diag_Bh_bilap_u
                        + diag_Cs_smag_u + diag_Cl_leith_u)
    _nemo_ldf_term_v = (diag_Ah_lap_v + diag_Bh_bilap_v
                        + diag_Cs_smag_v + diag_Cl_leith_v)
    if _nemo_stage1_source_order:
        # stp2d's stage-1 Krhs is one shared in-place accumulator:
        # dyn_hpg -> dyn_ldf -> dyn_vor -> dyn_keg -> dyn_zad.  Reassociate only
        # the already-computed production terms, then let the ordinary full step
        # consume the result.  Barriers preserve the compiled routine boundaries.
        _nemo_after_hpg_u = jax.lax.optimization_barrier(hpg_tendency_u)
        _nemo_after_hpg_v = jax.lax.optimization_barrier(hpg_tendency_v)
        _nemo_after_ldf_u = jax.lax.optimization_barrier(
            _nemo_after_hpg_u + _nemo_ldf_term_u)
        _nemo_after_ldf_v = jax.lax.optimization_barrier(
            _nemo_after_hpg_v + _nemo_ldf_term_v)
        _nemo_after_vor_u = jax.lax.optimization_barrier(
            _nemo_after_ldf_u + diag_vortcor_u)
        _nemo_after_vor_v = jax.lax.optimization_barrier(
            _nemo_after_ldf_v + diag_vortcor_v)
        if _nemo_stage1_keg_arm == "baseline":
            _nemo_after_keg_u = jax.lax.optimization_barrier(
                _nemo_after_vor_u + (-dKE_dx))
            _nemo_after_keg_v = jax.lax.optimization_barrier(
                _nemo_after_vor_v + (-dKE_dy))
        elif _nemo_stage1_keg_arm == "nemo-keg-guard":
            # dynkeg.f90:129-130, as G1b's vector-order branch above.
            _nemo_after_keg_u = jax.lax.optimization_barrier(
                _nemo_keg_accumulate(_nemo_after_vor_u, dKE_dx))
            _nemo_after_keg_v = jax.lax.optimization_barrier(
                _nemo_keg_accumulate(_nemo_after_vor_v, dKE_dy))
        elif _nemo_stage1_keg_arm == "unmasked-materialized":
            _nemo_keg_addend_u = jax.lax.optimization_barrier(-dKE_dx)
            _nemo_keg_addend_v = jax.lax.optimization_barrier(-dKE_dy)
            _nemo_after_keg_u = jax.lax.optimization_barrier(
                _nemo_after_vor_u + _nemo_keg_addend_u)
            _nemo_after_keg_v = jax.lax.optimization_barrier(
                _nemo_after_vor_v + _nemo_keg_addend_v)
        elif _nemo_stage1_keg_arm == "masked-materialized":
            _nemo_keg_addend_u = jax.lax.optimization_barrier(
                (-dKE_dx) * u_mask_3d)
            _nemo_keg_addend_v = jax.lax.optimization_barrier(
                (-dKE_dy) * v_mask_3d)
            _nemo_after_keg_u = jax.lax.optimization_barrier(
                _nemo_after_vor_u + _nemo_keg_addend_u)
            _nemo_after_keg_v = jax.lax.optimization_barrier(
                _nemo_after_vor_v + _nemo_keg_addend_v)
        elif _nemo_stage1_keg_arm == "literal-subtract":
            _nemo_after_keg_u = jax.lax.optimization_barrier(
                _nemo_after_vor_u - dKE_dx)
            _nemo_after_keg_v = jax.lax.optimization_barrier(
                _nemo_after_vor_v - dKE_dy)
        elif _nemo_stage1_keg_arm == "override-materialized":
            if len(nemo_operator_association) != 4:
                raise ValueError(
                    "override-materialized requires one complete KEG pair")
            _nemo_keg_addend_u, _nemo_keg_addend_v = (
                nemo_operator_association[3])
            _nemo_keg_addend_u = jax.lax.optimization_barrier(
                _nemo_keg_addend_u)
            _nemo_keg_addend_v = jax.lax.optimization_barrier(
                _nemo_keg_addend_v)
            _nemo_after_keg_u = jax.lax.optimization_barrier(
                _nemo_after_vor_u + _nemo_keg_addend_u)
            _nemo_after_keg_v = jax.lax.optimization_barrier(
                _nemo_after_vor_v + _nemo_keg_addend_v)
        else:
            raise ValueError(
                f"unknown private stage-1 KEG arm {_nemo_stage1_keg_arm!r}")
        _nemo_after_adv_u = jax.lax.optimization_barrier(
            _nemo_after_keg_u + _nemo_zad_term_u)
        _nemo_after_adv_v = jax.lax.optimization_barrier(
            _nemo_after_keg_v + _nemo_zad_term_v)
        du_dt, dv_dt = _nemo_after_adv_u, _nemo_after_adv_v

    # --- Energy backscatter (post-viscosity; lateral-friction family). ---
    # Jansen-Held (2014) energy backscatter (diagnostic-E, no
    # carry; default OFF => bit-identical). A CFL-bounded NEGATIVE Laplacian
    # ``-nu_bs*grad^2(u)`` that RE-INJECTS resolved KE, sourced from the resolved
    # scale-selective (biharmonic + Leith) dissipation the lateral closure just
    # removed -- the Jansen-Held energetic-consistency + stability pairing (see
    # lateral_mixing/backscatter.py). ``nu_bs`` is bounded by BOTH ``E_max`` and
    # the per-cell Laplacian viscous-CFL ceiling (``laplacian_smag_cfl_cap`` --
    # the SAME cap the Smagorinsky closure uses), enforced EXACTLY at BOTH the
    # h- and q-point coefficients. Feature-gated on the STATIC
    # config (Python ``if`` on a compile-time bool, NOT ``jnp.where``): the whole
    # block is skipped when off. ``diag_Bh_bilap``/``diag_Cl_leith`` are the
    # APPLIED biharmonic + Leith tendencies returned above (no recompute); the
    # harmonic ``A_h`` is deliberately EXCLUDED (a same-order harmonic sink does
    # NOT stabilise a negative Laplacian -- module docstring).
    _bs_u = None
    _bs_v = None
    _bscfg = getattr(config, "backscatter", None)
    if _bscfg is not None and _bscfg.enabled:
        from legoesm.ocean.physics.lateral_mixing.backscatter import (
            diagnostic_backscatter_cgrid,
        )
        # The backscatter increment is applied to MOMENTUM, which steps with
        # dt_mom = dt / dt_mom_ratio (model step; also the AB2 weight-1.0
        # dissipative bucket) -- so the viscous-CFL ceiling must be built
        # from dt_mom, NOT the tracer ``dt`` this function receives (codex
        # MED-4 r2). Default dt_mom_ratio=1.0 => dt_mom == dt, bit-identical.
        # Both the h- AND q-point ceilings are threaded so the independently
        # interpolated vertex coefficient is capped too.
        _bs_dt_mom = dt / config.dt_mom_ratio
        _bs_nu_max_h, _bs_nu_max_q = laplacian_smag_cfl_cap(
            grid, _bs_dt_mom, _bscfg.nu_bs_cfl_safety)
        _bs_u, _bs_v, _ = diagnostic_backscatter_cgrid(
            u, v,
            diag_Bh_bilap_u + diag_Cl_leith_u,
            diag_Bh_bilap_v + diag_Cl_leith_v,
            _bs_nu_max_h, _bs_nu_max_q, grid, _bscfg,
            mask=mask, u_mask=u_mask, v_mask=v_mask, dz=h_k,
        )
        du_dt = du_dt + _bs_u
        dv_dt = dv_dt + _bs_v

    # --- Bottom drag. ---
    # Single-owner guard (#1226 zdf_drag_in_matrix): when the implicit
    # vertical-mixing stage adds NEMO's semi-implicit bottom friction
    # directly into the tridiagonal diagonal (dynzdf.F90 ln_drgimp), this
    # EXPLICIT-RHS application (NEMO's zdf_drg_exp, the ln_drgimp=.false.
    # path) must be SKIPPED — applying both would double the intended drag.
    # Default False -> this call is unconditional -> BIT-IDENTICAL.
    if getattr(config, "zdf_drag_in_matrix", False):
        diag_botdrag_u = jnp.zeros_like(du_dt)
        diag_botdrag_v = jnp.zeros_like(dv_dt)
    else:
        du_dt, dv_dt, diag_botdrag_u, diag_botdrag_v = _bc_bottom_drag(
            du_dt, dv_dt, u, v, h_u, h_v, J, z_coord, config, grid, h_k=h_k,
            dt=dt / config.dt_mom_ratio,
        )

    # --- Explicit background vertical viscosity (A_v). ---
    du_dt, dv_dt, diag_Av_vert_u, diag_Av_vert_v = _bc_explicit_vertical_viscosity(
        du_dt, dv_dt, u_prime, v_prime, u, J, z_coord, config, grid,
    )

    # Friction = all that was added since the lateral viscosity, plus the upwind
    # part of the vertical momentum transport; the physics' share joins below.
    _friction = None
    if _heats:
        _up = _vertical_upwind_friction(u_prime, v_prime, w, h_u, h_v, u_mask_3d,
                                        v_mask_3d, grid, config, _mom_adv)
        _friction = (du_dt - _before_friction[0] + _up[0],
                     dv_dt - _before_friction[1] + _up[1])

    # AB2 "advective" scope: split the DISSIPATIVE momentum tendencies (lateral
    # friction — whichever ``lateral_viscosity_operator`` — + bottom drag) out
    # of du_dt/dv_dt into the weight-1.0 bucket (Veros solve_stream.py adds
    # ``du_mix`` unextrapolated). Built from the diagnostic accumulators
    # populated above (no recompute / no duplicate numerics): Ah∇²u, the
    # biharmonic / Smagorinsky / Leith hyperviscosities, and bottom drag. The
    # explicit background A_v vertical friction (diag_Av_vert) is EXCLUDED — it
    # is the implicit-vertical-friction term whose placement is owned by
    # ``momentum_friction_additive`` (and is zero under
    # ``implicit_vertical_mixing=True``). ``None`` under "total" ⇒ bit-identical.
    if _ab2_advective:
        du_diss_raw = (diag_Ah_lap_u + diag_Bh_bilap_u + diag_Cs_smag_u
                       + diag_Cl_leith_u + diag_botdrag_u)
        dv_diss_raw = (diag_Ah_lap_v + diag_Bh_bilap_v + diag_Cs_smag_v
                       + diag_Cl_leith_v + diag_botdrag_v)
        if _bs_u is not None:
            # Backscatter rides with the lateral-friction family (weight-1.0,
            # un-extrapolated) under AB2, like the dissipative closures it is
            # the anti-diffusive sibling of. ``None`` when off => bit-identical.
            du_diss_raw = du_diss_raw + _bs_u
            dv_diss_raw = dv_diss_raw + _bs_v
        du_dt = du_dt - du_diss_raw
        dv_dt = dv_dt - dv_diss_raw
    else:
        du_diss_raw = None
        dv_diss_raw = None

    # --- Stage 10b: physics-pipeline tendencies. ---
    _tbud = bool(getattr(config, "store_tracer_budget", False))
    _tb_snap = [dT_dt] if _tbud else None
    (du_dt, dv_dt, dT_dt, dS_dt, phys_K_v, phys_A_v, diag_phys_u,
     diag_phys_v, _phys_friction, _phys_mixing) = _bc_physics_tendencies(
        du_dt, dv_dt, dT_dt, dS_dt, physics_fn, state, grid, z_coord,
        surface_forcing, u, v, config.min_water_column_m,
    )

    if _tbud:
        _tb_snap.append(dT_dt)
    # --- Stage 10b': external surface forcing (wind stress / heat / shortwave). ---
    # ``surface_forcing_implicit`` (the ACC recipe): WITHHOLD the surface TRACER
    # heat (q_net + penetrating shortwave) from the explicit ``dT_dt`` and route
    # it into ``dT_surf`` for the implicit (backward-Euler) application; WIND
    # STRESS stays explicit either way (it is AB2'd in both legoESM and Veros).
    # Dispatch hardening: under the ``flux_feedback`` scheme the heat flux is
    # ``q_prescribed`` (consumed by the scheme); a simultaneous ``q_net`` would
    # ALSO be routed here by ``_bc_external_surface_forcing`` and double-count
    # the heat.  None-ness is static pytree structure, so this raises at trace
    # time (no runtime cost).
    (du_dt, dv_dt, dT_dt, dS_dt, dT_surf_heat, diag_surface_stress_u,
     diag_surface_stress_v, _sf_implicit) = _bc_surface_forcing_stage(
        du_dt, dv_dt, dT_dt, dS_dt, surface_forcing, u, v, T, S, h_k, z_coord, J,
        grid, rho_0, mask, mask_3d, config)

    # --- Stage 10b'': surface TRACER restoring (T*/S*) routed for IMPLICIT
    # application when ``surface_forcing_implicit`` is on.  In that mode
    # ``physics_fn`` carries no restoring (its surface_forcing.scheme is "none"),
    # so the restoring RATE is computed here via ``surface_tracer_forcing_fn``
    # and combined with the withheld q_net/shortwave heat into
    # ``surface_tracer_forcing``.  When OFF, this block is skipped entirely and
    # ``surface_tracer_forcing`` stays ``None`` (bit-identical legacy path). ---
    surface_tracer_forcing = None
    if _sf_implicit:
        dT_surf = dT_surf_heat
        dS_surf = jnp.zeros_like(dS_dt)
        if surface_tracer_forcing_fn is not None:
            _sf_phys = surface_tracer_forcing_fn(state, grid, z_coord, surface_forcing)
            dT_surf = dT_surf + _sf_phys.dT_dt.data
            dS_surf = dS_surf + _sf_phys.dS_dt.data
        # Mask consistently with the explicit tracer tendencies (applied below).
        dT_surf = dT_surf * mask_3d
        dS_surf = dS_surf * mask_3d
        surface_tracer_forcing = SurfaceTracerForcing(
            dT_dt=Field(data=dT_surf, name="dT_surf_rate",
                        dims=("lat", "lon", "level"), units="degC/s"),
            dS_dt=Field(data=dS_surf, name="dS_surf_rate",
                        dims=("lat", "lon", "level"), units="PSU/s"),
        )

    if _tbud:
        _tb_snap.append(dT_dt)
    # --- Stage 10c: sponge-layer relaxation. ---
    # ``sponge_forcing_implicit`` (EXT-N2, Veros tempsalt_sources placement):
    # the TRACER sponge rates are WITHHELD from the explicit (AB2'd)
    # dT_dt/dS_dt and routed — masked, full-column, weight 1.0 — onto
    # ``tendencies.tracer_source`` for the implicit-vmix seam (Veros
    # thermodynamics.py:419 → diffusion.py:132-141: forward-Euler at taup1
    # BEFORE the implicit solve, NOT AB2'd).  The momentum sponge stays
    # explicit either way.  Static config bool ⇒ default path untouched.
    _sponge_implicit = (sponge is not None
                        and bool(getattr(config, "sponge_forcing_implicit",
                                         False)))
    _sponge_stage3_damping = (
        sponge is not None
        and bool(getattr(
            config, "rk3_stage3_damping_after_geothermal_nemo_order", False)))
    _sponge_active = (z_coord.is_active.astype(T.dtype)
                      if isinstance(z_coord, OceanPartialCellCoordinate) else None)
    du_dt, dv_dt, dT_dt, dS_dt, diag_sponge_u, diag_sponge_v = _bc_sponge_relaxation(
        du_dt, dv_dt, dT_dt, dS_dt, T, S, u, v, sponge, grid,
        include_tracers=not (_sponge_implicit or _sponge_stage3_damping),
        active=_sponge_active,
    )
    if _tbud:
        _tb_snap.append(dT_dt)
    tracer_source = None
    if _sponge_implicit:
        # Same kernel as the explicit path (rate evaluated on the PRE-STEP
        # tracers, like Veros's set_forcing at tau), masked like stage 11
        # masks the explicit tendencies (Veros multiplies temp_source by
        # maskT, diffusion.py:140-141).
        _sp_dT, _sp_dS = apply_sponge_tracer_relaxation(
            jnp.zeros_like(dT_dt), jnp.zeros_like(dS_dt), T, S, sponge,
            mask=None, expand_gamma_axis=-1,
        )
        if _sponge_active is not None:
            _sp_dT = _sp_dT * _sponge_active
            _sp_dS = _sp_dS * _sponge_active
        tracer_source = SurfaceTracerForcing(
            dT_dt=Field(data=_sp_dT * mask_3d, name="dT_source_rate",
                        dims=("lat", "lon", "level"), units="degC/s"),
            dS_dt=Field(data=_sp_dS * mask_3d, name="dS_source_rate",
                        dims=("lat", "lon", "level"), units="PSU/s"),
        )

    # --- 11. Land masking ---
    du_dt = du_dt * u_mask_3d
    if nemo_literal_hpg_vmask is None:
        dv_dt = dv_dt * v_mask_3d
    else:
        # Private fidelity arm for NEMO's vector-form source order. NEMO
        # stores literal HPG without this compact mask and applies its raw
        # vmask only in the later depth integral (stp2d.f90:203-209).
        _literal_vmask = jnp.asarray(nemo_literal_hpg_vmask, dtype=dv_dt.dtype)
        if _literal_vmask.shape != dv_dt.shape:
            raise ValueError(
                "nemo_literal_hpg_vmask must match the V tendency shape; "
                f"got {_literal_vmask.shape} versus {dv_dt.shape}")
        if bool(config.rk3_vector_raw_vmask):
            # hpg_sco stores its source-native acceleration without a V mask
            # (dynhpg.f90:400,425).  The vector stage applies vmask later in
            # stprk3_stg.f90:470; masking the completed Krhs here erases the
            # sign that this later product must retain on dry fold sources.
            pass
        else:
            _restore_hpg = (_literal_vmask != 0.0) & (v_mask_3d == 0.0)
            dv_dt = jnp.where(_restore_hpg, hpg_tendency_v, dv_dt * v_mask_3d)
    dT_dt = dT_dt * mask_3d
    dS_dt = dS_dt * mask_3d
    dT_budget = None
    if _tbud:
        dT_budget = {
            "pre": _tb_snap[0] * mask_3d,
            "physics": (_tb_snap[1] - _tb_snap[0]) * mask_3d,
            "surface": (_tb_snap[2] - _tb_snap[1]) * mask_3d,
            "sponge": (_tb_snap[3] - _tb_snap[2]) * mask_3d,
        }

    # --- 12. Free-surface tendency ---
    deta_dt = -jnp.sum(flux_div_k, axis=-1) * mask

    dims_u = ("lat", "lon_u", "level")
    dims_v = ("lat_v", "lon", "level")
    dims_3d = ("lat", "lon", "level")
    dims_2d = ("lat", "lon")

    # Harmonic LATERAL-viscosity tendencies for the EKE K_diss_h source — exposed
    # ONLY when the prognostic-EKE ``source_kdiss_h`` option is on (the ACC recipe;
    # otherwise None, so the tendency pytree + every existing path is bit-identical).
    # diag_Ah_lap_u/v are the A_h∇²(u,v) tendencies computed ONCE in
    # _bc_horizontal_viscosity (no recompute / no duplicate numerics); face-mask them
    # consistently with the applied du_dt (du_dt = Σ components × u_mask_3d).
    _eke_cfg = getattr(config.gm_redi, "eke", None) if config.gm_redi is not None else None
    if _eke_cfg is not None and getattr(_eke_cfg, "source_kdiss_h", False):
        Ah_visc_u = Field(data=diag_Ah_lap_u * u_mask_3d, name="Ah_visc_u",
                          dims=dims_u, units="m/s^2")
        Ah_visc_v = Field(data=diag_Ah_lap_v * v_mask_3d, name="Ah_visc_v",
                          dims=dims_v, units="m/s^2")
    else:
        Ah_visc_u = None
        Ah_visc_v = None
    # FAITHFUL positive-definite K_diss_h dissipation density [m²/s³] at cell
    # centres — populated ONLY when source_kdiss_h + kdiss_h_flux_form are on (the
    # ACC recipe); ``None`` otherwise so the dynamical (clamped) source path runs.
    if kdiss_h_cell is not None:
        Ah_kediss_cell = Field(data=kdiss_h_cell * mask_3d, name="Ah_kediss_cell",
                               dims=dims_3d, units="m^2/s^3")
    else:
        Ah_kediss_cell = None

    # Bottom-drag KE-extraction dissipation density K_diss_bot [m²/s³] at the
    # interior interfaces (W-grid) — exposed ONLY when the prognostic-TKE
    # ``source_bottom_drag_diss`` option is on (the ACC recipe), so the prognostic
    # TKE source can recycle the bottom-drag KE extraction (Veros integrate_tke
    # ``forc += K_diss_bot``). Built from the bottom-drag MOMENTUM tendencies
    # ``diag_botdrag_u/v`` (= -r·u/dz_bot, already face-masked) via the shared
    # KE-removal→W-grid mapping. ≥ 0 by construction (drag opposes flow). ``None``
    # otherwise (default), keeping the tendency pytree + every existing path
    # bit-identical.
    _vmix = getattr(config, "physics", None)
    _vmix = getattr(_vmix, "vertical_mixing", None) if _vmix is not None else None
    _tke_botdrag = (
        _vmix is not None and getattr(_vmix, "scheme", None) == "tke"
        and bool(getattr(_vmix.tke, "prognostic", False))
        and bool(getattr(_vmix.tke, "source_bottom_drag_diss", False))
    )
    if _tke_botdrag:
        from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
            bottom_drag_kediss_tke_source,
        )
        K_diss_bot_w = bottom_drag_kediss_tke_source(
            diag_botdrag_u * u_mask_3d, diag_botdrag_v * v_mask_3d,
            u, v, mask,
        )
        K_diss_bot = Field(data=K_diss_bot_w, name="K_diss_bot",
                           dims=dims_3d, units="m^2/s^3")
    else:
        K_diss_bot = None

    # AB2 "advective"-scope dissipative tendency channel (Veros-faithful
    # weight-1.0 placement). Face-/cell-masked CONSISTENTLY with the applied
    # du_dt/dT_dt (which are masked at stage 11 above), so the dissipative
    # increment is wet exactly where the advective increment is. ``None`` under
    # the default "total" scope ⇒ no extra fields, bit-identical pytree.
    if _ab2_advective:
        du_diss = Field(data=du_diss_raw * u_mask_3d, name="du_diss",
                        dims=dims_u, units="m/s^2")
        dv_diss = Field(data=dv_diss_raw * v_mask_3d, name="dv_diss",
                        dims=dims_v, units="m/s^2")
        dT_diss = Field(data=dT_diss_lat * mask_3d, name="dT_diss",
                        dims=dims_3d, units="degC/s")
        dS_diss = Field(data=dS_diss_lat * mask_3d, name="dS_diss",
                        dims=dims_3d, units="PSU/s")
    else:
        du_diss = None
        dv_diss = None
        dT_diss = None
        dS_diss = None

    du_friction = dv_friction = du_pressure = dv_pressure = _mixing_out = None
    if _heats:
        _mixing_out = add_shares(_mixing, _phys_mixing)
        if _phys_friction is not None:
            _friction = tuple(f + p for f, p in zip(_friction, _phys_friction))
        du_friction = Field(data=_friction[0] * u_mask_3d, name="du_friction",
                            dims=dims_u, units="m/s^2")
        dv_friction = Field(data=_friction[1] * v_mask_3d, name="dv_friction",
                            dims=dims_v, units="m/s^2")
        du_pressure = Field(data=hpg_tendency_u * u_mask_3d, name="du_pressure",
                            dims=dims_u, units="m/s^2")
        dv_pressure = Field(data=hpg_tendency_v * v_mask_3d, name="dv_pressure",
                            dims=dims_v, units="m/s^2")

    tendencies = LatLonCGridOceanTendencies(
        du_dt=Field(data=du_dt, name="du_dt", dims=dims_u, units="m/s^2"),
        dv_dt=Field(data=dv_dt, name="dv_dt", dims=dims_v, units="m/s^2"),
        dT_dt=Field(data=dT_dt, name="dT_dt", dims=dims_3d, units="degC/s"),
        dS_dt=Field(data=dS_dt, name="dS_dt", dims=dims_3d, units="PSU/s"),
        deta_dt=Field(data=deta_dt, name="deta_dt", dims=dims_2d, units="m/s"),
        dH_bathy_dt=Field(
            data=jnp.zeros_like(H_bathy), name="dH_bathy_dt",
            dims=dims_2d, units="m/s",
        ),
        dland_mask_dt=Field(
            data=jnp.zeros_like(mask), name="dland_mask_dt",
            dims=dims_2d, units="1/s",
        ),
        K_v=phys_K_v,
        A_v=phys_A_v,
        Ah_visc_u=Ah_visc_u,
        Ah_visc_v=Ah_visc_v,
        Ah_kediss_cell=Ah_kediss_cell,
        surface_tracer_forcing=surface_tracer_forcing,
        K_diss_bot=K_diss_bot,
        du_diss=du_diss,
        dv_diss=dv_diss,
        dT_diss=dT_diss,
        dS_diss=dS_diss,
        tracer_source=tracer_source,
        dT_budget=dT_budget,
        du_friction=du_friction,
        dv_friction=dv_friction,
        du_pressure=du_pressure,
        dv_pressure=dv_pressure,
        dT_mixing=None if _mixing_out is None else _mixing_out[0],
        dS_mixing=None if _mixing_out is None else _mixing_out[1],
    )

    if not diagnose_momentum:
        if return_nemo_operator_components:
            raise ValueError(
                "return_nemo_operator_components requires diagnose_momentum=True")
        return tendencies

    # Apply the same land mask to every diagnostic component.  Because
    # the final masking is `du_dt = du_dt * u_mask_3d` and × distributes
    # over +, applying the mask uniformly to all components preserves
    # ``Σ components == total`` exactly (flag off).  With
    # ``adaptive_implicit_vertadv`` on, ``total`` / ``du_dt`` holds only the
    # depth mean of ``vertadv_{u,v}`` (see MomentumTendencyDiagnostics).
    def _mu(x):
        return Field(data=x * u_mask_3d, name="diag_u", dims=dims_u, units="m/s^2")
    def _mv(x):
        mask = (_literal_vmask if (
            nemo_literal_hpg_vmask is not None
            and bool(config.rk3_vector_raw_vmask)) else v_mask_3d)
        return Field(data=x * mask, name="diag_v", dims=dims_v, units="m/s^2")

    # Under ab2_scope="advective" the dissipative terms were subtracted from
    # du_dt/dv_dt (withheld for the weight-1.0 bucket). For the momentum-budget
    # closure ``Σ components == total`` to hold, restore them into the
    # diagnostic ``total`` (the per-term diagnostics below still report the full
    # lateral-friction / bottom-drag components). Face-masked like every other
    # term: ``du_dt`` was masked at stage 11 and the per-term diagnostics are
    # masked via ``_mu``/``_mv``, so the restored diss must be masked too or
    # ``total_u/v`` picks up dry-cell values and the closure breaks under land.
    # No-op under "total".
    diag_du_total = du_dt if du_diss_raw is None else du_dt + du_diss_raw * u_mask_3d
    diag_dv_total = dv_dt if dv_diss_raw is None else dv_dt + dv_diss_raw * v_mask_3d

    diagnostics = MomentumTendencyDiagnostics(
        KE_PGF_u=_mu(KE_PGF_u),         KE_PGF_v=_mv(KE_PGF_v),
        vortcor_u=_mu(diag_vortcor_u),  vortcor_v=_mv(diag_vortcor_v),
        Dterm_u=_mu(diag_Dterm_u),      Dterm_v=_mv(diag_Dterm_v),
        vertadv_u=_mu(diag_vertadv_u),  vertadv_v=_mv(diag_vertadv_v),
        Ah_lap_u=_mu(diag_Ah_lap_u),    Ah_lap_v=_mv(diag_Ah_lap_v),
        Bh_bilap_u=_mu(diag_Bh_bilap_u),Bh_bilap_v=_mv(diag_Bh_bilap_v),
        Cs_smag_u=_mu(diag_Cs_smag_u),  Cs_smag_v=_mv(diag_Cs_smag_v),
        Cl_leith_u=_mu(diag_Cl_leith_u),Cl_leith_v=_mv(diag_Cl_leith_v),
        botdrag_u=_mu(diag_botdrag_u),  botdrag_v=_mv(diag_botdrag_v),
        Av_vert_u=_mu(diag_Av_vert_u),  Av_vert_v=_mv(diag_Av_vert_v),
        phys_u=_mu(diag_phys_u),        phys_v=_mv(diag_phys_v),
        surface_stress_u=_mu(diag_surface_stress_u),
        surface_stress_v=_mv(diag_surface_stress_v),
        sponge_u=_mu(diag_sponge_u),    sponge_v=_mv(diag_sponge_v),
        # total_u/v are the actually-applied masked tendencies — must
        # equal Σ of the components above to machine precision.
        total_u=Field(data=diag_du_total, name="total_u", dims=dims_u, units="m/s^2"),
        total_v=Field(data=diag_dv_total, name="total_v", dims=dims_v, units="m/s^2"),
    )
    if return_nemo_operator_components:
        # Private fidelity seam for NEMO's vector-invariant source order:
        # dyn_hpg -> dyn_vor -> dyn_adv (stprk3_stg.F90:321-334).  These are
        # the already-computed production arrays, not re-evaluated numerics.
        _nemo_operator_components = {
            # Already-materialized operands consumed by this exact tendency
            # evaluation.  These raw arrays are private WRITE-only fidelity
            # output: the live stage trace returns them after the compiled
            # production step completes, never feeding them back into a term.
            "operand_velocity_u": u,
            "operand_velocity_v": v,
            "operand_ldf_velocity_u": _u_ldf_local,
            "operand_ldf_velocity_v": _v_ldf_local,
            "operand_J": J,
            "operand_h_k": h_k,
            "operand_rho_prime": rho_prime,
            "operand_p_prime": p_prime_filled,
            "operand_momentum_h_u": _h_u_momentum,
            "operand_momentum_h_v": _h_v_momentum,
            "operand_vorticity_h_vtx": _h_vtx_operand,
            "operand_zad_w": zad_w,
            "operand_zad_h_u": zad_h_u,
            "operand_zad_h_v": zad_h_v,
            "operand_zad_continuity_dt": qco_dt,
            "hpg_u": _mu(hpg_tendency_u),
            "hpg_v": _mv(hpg_tendency_v),
            "vorticity_u": _mu(diag_vortcor_u),
            "vorticity_v": _mv(diag_vortcor_v),
            # In vector-invariant form NEMO dyn_adv owns KEG + ZAD.
            "advection_u": _mu(-dKE_dx + diag_Dterm_u + diag_vertadv_u),
            "advection_v": _mv(-dKE_dy + diag_Dterm_v + diag_vertadv_v),
            # Flux form only: the -div(transport (x) velocity) horizontal
            # trend NEMO's dyn_adv owns.  ``advection_u`` above cannot carry
            # it because stage 7b writes it into the rotation slot, and the
            # KE gradient it would otherwise hold is zeroed in flux form.
            # Zero on every vector-invariant / WENO card.
            "flux_form_hadv_u": _mu(_flux_hadv_u),
            "flux_form_hadv_v": _mv(_flux_hadv_v),
            # Actual accumulator values at the production routine barriers.
            # The GYRE gate uses these directly for stages 2/3, whose compiled
            # order is HPG -> VOR -> ADV -> (stage-3 LDF).
            "after_hpg_u": _mu(_nemo_after_hpg_u),
            "after_hpg_v": _mv(_nemo_after_hpg_v),
            "after_vor_u": _mu(_nemo_after_vor_u),
            "after_vor_v": _mv(_nemo_after_vor_v),
            "after_keg_u": _mu(_nemo_after_keg_u),
            "after_keg_v": _mv(_nemo_after_keg_v),
            "after_adv_u": _mu(_nemo_after_adv_u),
            "after_adv_v": _mv(_nemo_after_adv_v),
            "after_ldf_u": _mu(_nemo_after_ldf_u),
            "after_ldf_v": _mv(_nemo_after_ldf_v),
            # Isolated production terms needed to reconstruct stage 1, where
            # compiled stp2d puts LDF between HPG and VOR.
            "keg_u": _mu(-dKE_dx),
            "keg_v": _mv(-dKE_dy),
            "zad_u": _mu(_nemo_zad_term_u),
            "zad_v": _mv(_nemo_zad_term_v),
            "ldf_u": _mu(_nemo_ldf_term_u),
            "ldf_v": _mv(_nemo_ldf_term_v),
        }
        if _nemo_ene_operands is not None:
            (_nemo_ene_q, _nemo_ene_fu, _nemo_ene_fv) = _nemo_ene_operands
            _nemo_operator_components.update({
                "operand_vorticity_q": _nemo_ene_q,
                "operand_vorticity_Fu": _nemo_ene_fu,
                "operand_vorticity_Fv": _nemo_ene_fv,
            })
        if (_nemo_stage1_source_order
                and _nemo_stage1_keg_arm in (
                    "unmasked-materialized", "masked-materialized",
                    "override-materialized")):
            # The arm has already materialized this exact operand before its
            # live Krhs addition.  Publishing that existing boundary cannot
            # create the boundary; it only makes its bits available to the
            # Round-120 gate after the production step completes.
            _nemo_operator_components["applied_keg_addend_u"] = Field(
                data=_nemo_keg_addend_u, name="applied_keg_addend_u",
                dims=dims_u, units="m/s^2")
            _nemo_operator_components["applied_keg_addend_v"] = Field(
                data=_nemo_keg_addend_v, name="applied_keg_addend_v",
                dims=dims_v, units="m/s^2")
        return tendencies, diagnostics, _nemo_operator_components
    return tendencies, diagnostics


def nemo_c2_kinetic_energy(u, v):
    """NEMO ``nkeg_C2`` kinetic energy with compiled source association.

    The GYRE build evaluates four products, two pair sums, then the final
    quarter-scaled sum (``dynkeg.f90:121-125``).  The explicit barriers retain
    those fp64 statement boundaries under production JIT.
    """
    u_w_sq = nemo_source_round(u[:, :-1, :] * u[:, :-1, :])
    u_e_sq = nemo_source_round(u[:, 1:, :] * u[:, 1:, :])
    v_s_sq = nemo_source_round(v[:-1, :, :] * v[:-1, :, :])
    v_n_sq = nemo_source_round(v[1:, :, :] * v[1:, :, :])
    zu = nemo_source_round(u_w_sq + u_e_sq)
    zv = nemo_source_round(v_s_sq + v_n_sq)
    return nemo_source_round(0.25 * nemo_source_round(zv + zu))


def _een_fold_image_v_row(
    enabled, grid, h_v, v, h_u, u, u_mask_3d, v_mask_3d,
):
    """Give NEMO ``vor_een`` its T-pivot fold-image V row.

    ``zwy`` is built from ``vv``, ``e3v`` and ``vmask`` on that row
    (dynvor.f90:767) and is consumed by the two northern triads on the pivot
    T row (dynvor.f90:779-780). The image carries the V-vector fold sign;
    thickness and wet mask do not. Disabled is the unchanged legacy path.
    """
    if not enabled:
        return h_v, v, h_u, u, u_mask_3d, v_mask_3d
    refuse_split_latitude("een_fold_image_v_row=True")
    fold = getattr(grid, "fold", None)
    if fold is None or not bool(fold.is_active):
        raise ValueError(
            "een_fold_image_v_row=True needs an active north fold")
    perm = fold.perm_v
    wet = v_mask_3d[-2][perm]
    v = v.at[-1].set(fold.vector_sign_v * v[-2][perm] * wet.astype(v.dtype))
    h_v = h_v.at[-1].set(h_v[-2][perm])
    v_mask_3d = v_mask_3d.at[-1].set(wet)
    return h_v, v, h_u, u, u_mask_3d, v_mask_3d


def _nemo_eos_gdept(config, z_coord, eta, H_bathy, stage_stretch=None):
    """NEMO's ``gdept(Kmm)`` as the density reads it: a rounded product.

    ``zh = ((gdept_1d(jk))*(1._wp+r3t(ji,jj,Knn))) * r1_Z0`` (eosbn2.f90:324,
    :559): the stretched depth is formed first, then scaled.  Left bare, the
    compiled graph folds the two constant factors into one and scales the
    stretch by it, which rounds differently (3,474 cells of 15,000 at one
    stage of the G1 record, one of which changes the density anomaly).
    ``nemo_eos_gdept_rounded_product`` keeps the first product.
    ``stage_stretch`` is NEMO's stored ``1 + r3t`` for the stage when the
    caller holds it (``rk3_stage_r3t_nemo_literal``); None takes the ratio of
    the sea level passed in.
    """
    if stage_stretch is None or getattr(z_coord, "linear_free_surface", False):
        depth = nemo_bn2_live_ladders(z_coord, eta, H_bathy)[0]
    else:
        depth = nemo_bn2_depth_ladders(z_coord)[0] * stage_stretch[..., jnp.newaxis]
    if getattr(config, "nemo_eos_gdept_rounded_product", False):
        depth = nemo_source_round(depth)
    return depth


def _nemo_f_vertex_area(grid, z_coord):
    """``area_q`` with NEMO's F-cell area ``e1e2f = e1f*e2f`` (domhgr.f90:156)
    on the native F points (vertex ``[1:, 1:]``, the west column its cyclic
    image), the area np_CRV's relative vorticity divides by
    (dynvor.f90:762-766).  The south wall row keeps the grid's own."""
    raw = getattr(z_coord, "nemo_een_barotropic", None)
    if raw is None:
        raise ValueError(
            "een_nemo_relative_vorticity reads NEMO's e1f and e2f; the card must "
            "carry them as z_coord.nemo_een_barotropic")
    area = jnp.asarray(grid.area_q)
    e1e2f = jnp.asarray(raw.e1f, area.dtype) * jnp.asarray(raw.e2f, area.dtype)
    return area.at[1:, 1:].set(e1e2f).at[1:, 0].set(e1e2f[:, -1])


# ============================================================================
# Shared-core plug-ins (see ocean_pe_generic)
# ============================================================================

# Options handled inline in the original tendency (not in a stage helper the
# plug-ins call): any non-default value keeps the original code.
_CORE_DEFAULT_ONLY = (
    "een_nemo_relative_vorticity", "een_e3f_scheme", "coriolis_scheme",
    "rk3_vector_rhs_nemo_order", "rk3_vector_raw_vmask", "ab2_scope", "backscatter",
    "zdf_drag_in_matrix", "surface_forcing_implicit", "surface_stress_implicit",
    "sponge_forcing_implicit", "rk3_stage3_damping_after_geothermal_nemo_order",
    "zad_qco_evaluation", "surface_stress_nemo_fold_vector_sign",
)
# Keyword arguments of latlon_cgrid_ocean_baroclinic_tendencies the shared core
# serves; every other keyword must be None / False (NEMO hooks, diagnostics).
_CORE_KWARGS = frozenset({
    "physics_fn", "surface_forcing", "sponge", "dt", "surface_tracer_forcing_fn",
    "vertex_mask", "momentum_only", "skip_lateral_viscosity",
    "precomputed_geom_density", "zad_continuity_dt", "tracer_row_weight",
})


def _vertical_upwind_friction(u_prime, v_prime, w, h_u, h_v, u_mask_3d, v_mask_3d,
                              grid, config, mom_adv):
    """First-order upwind minus centred vertical momentum transport: a diffusive
    momentum flux, so friction.  Zero for the other schemes (the centred ones
    have none; WENO and UP3 dissipation is not separated) and when the implicit
    stage of ``adaptive_implicit_vertadv`` owns the term."""
    if (mom_adv != "vector_invariant" or config.adaptive_implicit_vertadv
            or config.vertical_momentum_scheme != "upwind_perturbation"):
        return 0.0, 0.0
    w_u, w_v = interp_cell_to_uface(w), interp_to_v_points(w, grid=grid)      # as the transport

    def part(q, w_f, h, m):
        return upwind_vertical_momentum_friction(
            q, w_f, h, face_active=jnp.broadcast_to(m, q.shape))
    return part(u_prime, w_u, h_u, u_mask_3d), part(v_prime, w_v, h_v, v_mask_3d)


def _outside_shared_core(z_coord, config, kwargs=None) -> str | None:
    """Why this call does not run on the shared core (None if it does)."""
    if not isinstance(z_coord, OceanZStarCoordinate):
        return f"coordinate {type(z_coord).__name__} (z* only)"
    default = LatLonCGridOceanConfig.from_flat()
    for name in _CORE_DEFAULT_ONLY:
        if getattr(config, name) != getattr(default, name):
            return f"{name}={getattr(config, name)!r}"
    if config.momentum_advection != "vector_invariant":
        return f"momentum_advection={config.momentum_advection!r}"
    if config.ke_gradient_scheme not in ("centered", "c2"):
        return f"ke_gradient_scheme={config.ke_gradient_scheme!r}"
    if config.pgf_scheme != "adcroft":
        return f"pgf_scheme={config.pgf_scheme!r}"
    bd = config.bottom_drag
    if validate_bottom_drag_scheme(str(bd.bottom_drag_scheme)) != "legacy" or (
            is_active(bd.bottom_drag_r) and (is_active(bd.bottom_drag_bbl_thickness)
                                             or is_active(bd.bottom_drag_bg_velocity))):
        return "bottom drag other than linear bottom-level drag"
    eke = getattr(config.gm_redi, "eke", None) if config.gm_redi is not None else None
    if eke is not None and getattr(eke, "source_kdiss_h", False):
        return "gm_redi.eke.source_kdiss_h"
    vmix = getattr(getattr(config, "physics", None), "vertical_mixing", None)
    if (vmix is not None and getattr(vmix, "scheme", None) == "tke"
            and getattr(vmix.tke, "prognostic", False)
            and getattr(vmix.tke, "source_bottom_drag_diss", False)):
        return "TKE bottom-drag dissipation source"
    for name, value in (kwargs or {}).items():
        if name not in _CORE_KWARGS and value is not None and value is not False:
            return f"{name}"
    pgd = (kwargs or {}).get("precomputed_geom_density")
    if pgd is not None and len(pgd) == 5 and pgd[4] is not None:
        return "precomputed NEMO density ratio"
    return None


def latlon_ocean_pe_operators(state, grid, z_coord, config=None, dt: float = 300.0, *,
                              physics_fn=None, surface_forcing=None, vertex_mask=None,
                              skip_lateral_viscosity: bool = False,
                              precomputed_geom_density=None, tracer_row_weight=None):
    """Lat-lon C-grid plug-ins of :func:`.ocean_pe_generic.ocean_baroclinic_tendencies`.

    The Coriolis / PV-flux, D-term, vertical momentum advection, wall filter,
    lateral viscosity, physics pipeline and surface forcing are the model's own
    stage helpers, called with the arguments the original code passes."""
    if config is None:
        config = LatLonCGridOceanConfig.from_flat()
    reason = _outside_shared_core(z_coord, config)
    if reason is not None:
        raise ValueError(f"latlon_ocean_pe_operators: {reason} is not on the shared core")
    mask = state.land_mask.data
    mask_3d = mask[..., None]
    u_mask, v_mask = state.u_mask.data, state.v_mask.data
    u_mask_3d, v_mask_3d = u_mask[..., None], v_mask[..., None]
    H_bathy = state.H_bathy.data
    eta_floor = jnp.asarray(config.min_water_column_m, dtype=state.eta.data.dtype) - H_bathy
    eta_safe = jnp.maximum(state.eta.data, eta_floor) * mask
    mom_adv = config.momentum_advection
    vort_sel = config.vorticity_scheme
    captured = {}

    def geometry_density():
        if precomputed_geom_density is not None:
            return tuple(precomputed_geom_density[:4])
        J, h_k, rho_prime, p_prime, _ = _bc_geometry_and_density(
            eta_safe, H_bathy, z_coord, config, state.T.data, state.S.data, mask, grid,
            config.rho_0, config.g)
        return J, h_k, rho_prime, p_prime

    def pgf_correction(grad, ctx):
        slope = slope_pressure_gradient(
            ctx.rho_prime, H_bathy, z_coord, mask, grid, config.g, config.pgf_quadrature)
        return tuple(a + (b / config.rho_0).astype(a.dtype) for a, b in zip(grad, slope))

    def face_thickness(h_k, vel):
        h = (min_cell_to_uface(h_k), min_cell_to_vface(h_k, grid))
        return h, h

    def kinetic_energy(vel):
        if config.ke_gradient_scheme == "c2":
            return nemo_c2_kinetic_energy(*vel)
        return kinetic_energy_cgrid(*vel)

    def momentum_terms(dvel, ctx):
        (u, v), (u_p, v_p), (h_u, h_v) = ctx.vel, ctx.vel_prime, ctx.h_face
        du, dv, _, _ = _bc_pv_flux(
            dvel[0], dvel[1], u, v, h_u, h_v, ctx.h_k, u_mask_3d, v_mask_3d, mask, grid,
            mom_adv, config.weno_smoothness,
            vertex_mask=vertex_mask,
            enstrophy_metric=config.vortcor_enstrophy_metric,
            reconstruct_zeta=config.vortcor_reconstruct_zeta,
            vorticity_scheme=getattr(vort_sel, "scheme", vort_sel),
            een_q_boundary=config.een_q_boundary,
            een_fold_image_v=config.een_fold_image_v_row,
            een_written_order=config.een_vorticity_written_order,
            een_e3f_scheme=config.een_e3f_scheme,
            een_metric_weighting=config.een_metric_weighting,
            een_nemo_top_f_u_halo=config.een_nemo_top_f_u_halo,
            dz_ref=z_coord.dz_ref,
            ln_dynvor_msk=getattr(vort_sel, "ln_dynvor_msk", None),
        )
        du, dv, _, _ = _bc_dterm(du, dv, u, v, u_mask_3d, v_mask_3d, mask, grid, config,
                                 mom_adv, 5)
        du, dv, _, _ = _bc_vertical_momentum_advection(
            du, dv, u_p, v_p, ctx.w, h_u, h_v, u_mask_3d, v_mask_3d, grid, mom_adv, None,
            config, False, u_full=u, v_full=v)
        upwind = _vertical_upwind_friction(
            u_p, v_p, ctx.w, h_u, h_v, u_mask_3d, v_mask_3d, grid, config, mom_adv)
        du0, dv0 = du, dv      # what follows is friction
        du, dv = _bc_wall_grid_filter(du, dv, u, v, u_mask_3d, v_mask_3d,
                                      config.wall_grid_filter_rate_s, mom_adv)
        if not skip_lateral_viscosity:
            out = _bc_horizontal_viscosity(
                du, dv, u, v, grid, mask, u_mask, v_mask, config, z_coord, H_bathy, dt,
                rho_prime=ctx.rho_prime, h_k=ctx.h_k, vertex_mask=vertex_mask)
            du, dv = out[:2]
            captured["kdiss_h_cell"] = out[-1]
        return (du, dv), (du - du0 + upwind[0], dv - dv0 + upwind[1])

    def sources(dvel, dT, dS, ctx):
        (u, v) = ctx.vel
        du, dv, dT, dS, K_v, A_v, _, _, phys_friction, phys_mixing = _bc_physics_tendencies(
            dvel[0], dvel[1], dT, dS, physics_fn, state, grid, z_coord, surface_forcing, u, v,
            config.min_water_column_m)
        du, dv, dT, dS, _, _, _, _ = _bc_surface_forcing_stage(
            du, dv, dT, dS, surface_forcing, u, v, state.T.data, state.S.data, ctx.h_k,
            z_coord, ctx.jacobian, grid, config.rho_0, mask, mask_3d, config)
        return (du, dv), dT, dS, (K_v, A_v, captured.get("kdiss_h_cell"), phys_friction,
                                  phys_mixing)

    bd = config.bottom_drag
    coeffs = OceanPECoeffs(config.rho_0, config.K_h, config.K_bih, config.K_v, config.A_v,
                           config.implicit_vertical_mixing, bd.bottom_drag_r)
    return OceanPEOperators(
        grid_ops=latlon_sw_grid_operators(grid),
        coeffs=coeffs,
        dz_ref=z_coord.dz_ref,
        dz_half_ref=z_coord.dz_half_ref,
        z_coord=z_coord,
        cell_mask=mask,
        face_masks=(u_mask_3d, v_mask_3d),
        face_masks_2d=(u_mask, v_mask),
        geometry_density=geometry_density,
        tracer_row_weight=(explicit_row_weight(config, grid, dt) if tracer_row_weight is None
                           else tracer_row_weight),
        face_thickness=face_thickness,
        depth_mean_divisor=lambda h_sum: jnp.maximum(h_sum, 1e-10),
        cell_to_face=lambda f: (interp_cell_to_uface(f), interp_to_v_points(f, grid=grid)),
        kinetic_energy=kinetic_energy,
        pgf_correction=pgf_correction,
        momentum_terms=momentum_terms,
        finalize=lambda dvel, ctx: (dvel, None),
        sources=sources,
    )


def latlon_ocean_pe_tendencies(state, grid, z_coord, config=None, sponge=None,
                               dt: float = 300.0, *, physics_fn=None, surface_forcing=None,
                               vertex_mask=None, momentum_only: bool = False,
                               skip_lateral_viscosity: bool = False,
                               precomputed_geom_density=None, tracer_row_weight=None):
    """Lat-lon ocean baroclinic tendencies on the shared core."""
    ops = latlon_ocean_pe_operators(
        state, grid, z_coord, config, dt, physics_fn=physics_fn,
        surface_forcing=surface_forcing, vertex_mask=vertex_mask,
        skip_lateral_viscosity=skip_lateral_viscosity,
        precomputed_geom_density=precomputed_geom_density, tracer_row_weight=tracer_row_weight)
    vel_ref = None if sponge is None else (sponge.u_ref, sponge.v_ref)
    t = ocean_baroclinic_tendencies((state.u.data, state.v.data), state.T.data,
                                    state.S.data, ops, sponge=sponge, sponge_vel_ref=vel_ref,
                                    tracers=not momentum_only)
    K_v, A_v, kdiss, phys_friction, phys_mixing = t.sources_info
    mixing = add_shares(t.mixing, phys_mixing)
    heats = resolve_frictional_heating(
        LatLonCGridOceanConfig.from_flat() if config is None else config)
    friction = t.friction
    if phys_friction is not None:
        friction = tuple(f + p * m[..., None] for f, p, m in zip(
            friction, phys_friction, (state.u_mask.data, state.v_mask.data)))
    mask_3d = state.land_mask.data[..., None]
    H = state.H_bathy.data
    dims_3d = ("lat", "lon", "level")
    return LatLonCGridOceanTendencies(
        du_dt=Field(data=t.dvel[0], name="du_dt", dims=("lat", "lon_u", "level"), units="m/s^2"),
        dv_dt=Field(data=t.dvel[1], name="dv_dt", dims=("lat_v", "lon", "level"), units="m/s^2"),
        dT_dt=Field(data=t.dT, name="dT_dt", dims=dims_3d, units="degC/s"),
        dS_dt=Field(data=t.dS, name="dS_dt", dims=dims_3d, units="PSU/s"),
        deta_dt=Field(data=t.deta, name="deta_dt", dims=("lat", "lon"), units="m/s"),
        dH_bathy_dt=Field(data=jnp.zeros_like(H), name="dH_bathy_dt", dims=("lat", "lon"),
                          units="m/s"),
        dland_mask_dt=Field(data=jnp.zeros_like(state.land_mask.data), name="dland_mask_dt",
                            dims=("lat", "lon"), units="1/s"),
        du_friction=None if not heats else Field(
            data=friction[0], name="du_friction", dims=("lat", "lon_u", "level"), units="m/s^2"),
        dv_friction=None if not heats else Field(
            data=friction[1], name="dv_friction", dims=("lat_v", "lon", "level"), units="m/s^2"),
        du_pressure=None if not heats else Field(
            data=t.pressure[0], name="du_pressure", dims=("lat", "lon_u", "level"), units="m/s^2"),
        dv_pressure=None if not heats else Field(
            data=t.pressure[1], name="dv_pressure", dims=("lat_v", "lon", "level"), units="m/s^2"),
        dT_mixing=None if mixing is None or not heats else mixing[0],
        dS_mixing=None if mixing is None or not heats else mixing[1],
        K_v=K_v,
        A_v=A_v,
        Ah_kediss_cell=(None if kdiss is None else Field(
            data=kdiss * mask_3d, name="Ah_kediss_cell", dims=dims_3d, units="m^2/s^3")),
    )
