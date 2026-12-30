"""Spectral Non-Hydrostatic Compressible Euler Model.

Solves the fully compressible Euler equations on the sphere using
pseudospectral (SH transform) horizontal operators and height-based
terrain-following (z*) coordinates with reference-state subtraction.

Prognostic variables (spectral):
    vor_hat         : Spectral relative vorticity, (n_sh, nlev)
    div_hat         : Spectral divergence, (n_sh, nlev)
    w_hat           : Spectral vertical velocity, (n_sh, nlev+1)
    theta_prime_hat : Spectral pot. temp. perturbation, (n_sh, nlev)
    jrho_prime_hat  : Spectral J*rho' (Jacobian-weighted density
                      perturbation) [kg/m^3], (n_sh, nlev)
    tracers_hat     : Spectral JACOBIAN-WEIGHTED tracer density
                      J*rho*q [kg/m^3], (n_sh, nlev, n_tracers)

J*rho' (not rho') is the prognostic density (#2682) and the tracers are the
J-weighted densities J*rho*q, so their global integrals,
``sum (J rho_ref + J rho') dz dA`` and ``sum (J rho q) dz dA``, are the
UNWEIGHTED integrals of spectral fields.  Both are advanced by the same
operators: minus the spectral horizontal flux divergence (no grid 1/J round
trip; the n=0 mode of a spectral divergence vanishes) and, vertically, the
analysis of the substep-integrated acoustic mass-flux divergence (tracers:
that flux times the donor-cell q).  Dry and tracer mass therefore close to
round-off over terrain too (Rule 0), and a uniform mixing ratio stays
uniform.  Grid rho' and rho*q are recovered by dividing by J; for flat
terrain (J = 1) the weighting is the identity.

The terrain is band-limited to the de-aliased band (the model refuses an
off-band Jacobian; build it with :func:`band_limited_orography`), so J*rho_ref*q0
is representable and a uniform q0 over terrain is held to round-off
(TC2a T21: 1.8e-13 at t = 0).  KNOWN DIFFERENCE vs main's paired-mass path
(which accepted any terrain and recovered q against P(J*rho)): terrain off
the active band is refused rather than admitted, and with
``dealiasing_fraction = 0`` (band check off) a Jacobian outside the native SH
span represents a uniform q0 only as q0 * P(J)/J.  Mass stays conserved
either way.

Time integration: split-explicit RK3.
    Slow mode  : spectral horizontal operators
    Fast mode  : forward-backward acoustic substeps in grid space; by default
                 (``substep_horizontal_acoustic=True``) the horizontal pressure
                 force and mass divergence are stepped there with the vertical
                 terms.  This costs spherical-harmonic transforms in every
                 substep, and horizontal sound waves limit the substep too.
    ``substep_horizontal_acoustic=False`` (columns only in the fast mode, for
    measurement) holds them over an RK stage, where they act as NEGATIVE
    horizontal diffusion, about 0.36 c_s^2 dt (-2.2e5 m^2/s at dt = 5 s;
    linearised step at rest, T42 L30, growth rate ~ n(n+1), 0.38 per day at
    n = 28; #2823).
    ``outer_integrator`` (#2823):
    "ssp_rk3" (default) adds the slow tendency once per stage, before its
    substeps.  KNOWN FIRST-ORDER ERROR: the stage blends damp sound and a
    balanced 20 m/s flow gains 0.013 W/m^2 more in one step of 5 s than with
    the stage-held columns (no energy fixer in this core).
    "ws_rk3" (split_explicit, MPAS-A's split) puts it into every substep, no
    blends: at dt = 5 s it is already at the small-step solution of the default
    (T10, 600 s), in about 0.7 of the time, but it damps no sound, so start-up
    sound waves last longer.  Needs ``n_acoustic_substeps`` a multiple of 6.
    ``sound_damping`` adds the MPAS core's filter of sound waves to the sound
    loop (off by default).  It takes acoustic energy and this core returns
    none (RULE 0: a known sink; balanced flow, T10: 0.12 W/m^2 at 10 min,
    0.02 W/m^2 at 2 h).  The substep limit is refused for a concrete dt only.
    Without it ws_rk3 over steep ground grows w alternating from level to level
    (our mountain gap, T42, explicit vertical: blow-up after 6.75 h against
    9.5 h for ssp_rk3, 11.75 h with the filter at 0.1; none of them is a clean
    12 h run).  The filter costs balanced-flow accuracy at coarse resolution
    (wind error at 10 min: +80 % at T10, +25 % at T21; under 1 % at 2 h).

Tracer mass (#2641, RULE 0): conserved by construction, no fixer.  Measured
with ``test_spectral_nh_tracer_mass_conservation.py`` (T21, 10 levels,
0.2 K theta perturbation, dt 5 s, fp64, flat terrain).

References
----------
- Skamarock & Klemp (2008): Time-Split Nonhydrostatic Model.
- Bourke (1972): Spectral transform method.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    NH_CONDENSATE_SLOTS,
    NH_VAPOUR_SLOT,
    compute_exner_perturbation,
    moist_theta_factors,
    precompute_si_tridiag_bands,
)
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (
    TC1_PARAMS,
    LEGOESM_TC2_PARAMS,
    TC3_PARAMS,
    isothermal_theta_ref,
    piecewise_lapse_theta_ref,
    tc3_balanced_perturbations,
)
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (
    squall_line_qv as _squall_line_qv,
    squall_line_sounding as _squall_line_sounding,
)
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (
    squall_line_theta_fn as _squall_line_theta_fn,
)
from legoesm.atmosphere.dynamics.shared.sound_filter import (
    reference_sound_speed,
    sound_filter_w,
)
from legoesm.atmosphere.physics.thermodynamics import sanitize_theta_rho
from legoesm.atmosphere.physics._shared import buoyancy_coefficient, half_to_full
from legoesm.core.conservation import (
    column_angular_momentum,
    conservation_accumulator,
    planet_rotation,
    return_angular_momentum,
)
from legoesm.core.field import Field
from legoesm.core.operators_3d import (
    vertical_advection_height,
    vertical_transport_mass_flux,
)
from legoesm.core.precision import match_leaf_dtypes
from legoesm.core.sponge import sponge_profile, w_sponge_rate, w_sponge_step
from legoesm.grids.gaussian import (
    GaussianGrid,
    create_gaussian_grid,
    dealiasing_mask,
    sh_analysis,
    sh_analysis_3d,
    sh_analysis_dmu_3d,
    sh_analysis_oc2_3d,
    sh_synthesis,
    sh_synthesis_3d,
    sh_synthesis_H_3d,
    spectral_gradient_3d,
    spectral_hyperdiffusion_3d,
    uv_from_vordiv_3d,
)
from legoesm.grids.vertical import (
    HeightCoordinate,
    TerrainMetric,
    compute_base_state_3d,
    compute_terrain_metric,
    create_height_coordinate,
    has_terrain,
    height_interface_interpolation,
    height_surface_extrapolation,
)
from legoesm.parallel.metal import place_spectral_grid
from legoesm.thermo import saturation_mixing_ratio
from legoesm.timestepping.integration import refuse_unthreaded_stateful_physics
from legoesm.timestepping.split_explicit import (
    STAGE_WEIGHTS,
    SplitExplicitConfig,
    TracerMassHooks,
    split_explicit_step,
)
from legoesm.timestepping.tridiagonal import thomas_solve_batched

from legoesm import constants

_COS_LAT_MIN = 1.0e-6


# =============================================================================
# State and config
# =============================================================================

class SpectralNHState(NamedTuple):
    """State for the spectral non-hydrostatic compressible Euler equations.

    3D spectral full-level: (n_sh, nlev) complex128
    3D spectral half-level: (n_sh, nlev+1) complex128  (for w)
    2D spectral:            (n_sh,) complex128
    Tracers:                (n_sh, nlev, n_tracers) complex128,
                            J-weighted tracer density J*rho*q [kg/m^3]
    ``jrho_prime_hat`` holds J*rho' (#2682): grid rho' = synth / J.
    """
    vor_hat: Field
    div_hat: Field
    w_hat: Field
    theta_prime_hat: Field
    jrho_prime_hat: Field
    phis_hat: Field
    tracers_hat: Field

    # Read by legoesm.io.state_checkpoint: refuse pre-#2682 checkpoints.
    checkpoint_legacy_fields = {
        "rho_prime_hat": "replaced by jrho_prime_hat = J*rho' (#2682); "
                         "converting needs the terrain Jacobian, regenerate "
                         "the checkpoint",
    }
    # Read by legoesm.io.state_checkpoint: the tracer array of a mixing-ratio
    # (q) checkpoint has the same key and shape as J*rho*q, so the saved
    # Field.name must be the J-weighted marker (values = _JRHO_NAME /
    # _JRQ_NAME below; a file without its metadata sidecar is refused).
    checkpoint_field_encodings = {
        "jrho_prime_hat": "jrho_prime_hat",
        "tracers_hat": "J_rho_q_hat",
    }


class SpectralNHConfig(NamedTuple):
    """Configuration for spectral non-hydrostatic model."""
    g: float = constants.g
    hyperdiff_coeff: float = 0.0
    hyperdiff_order: int = 2
    sponge_width: float = 10000.0
    sponge_coeff: float = 0.05
    n_acoustic_substeps: int = 6
    small_earth_factor: float = 1.0
    semi_implicit_acoustic: bool = False  # Use tridiagonal solve for acoustics
    # Orszag 2/3-rule de-aliasing of the quadratic/cubic nonlinear slow
    # tendencies (vorticity/divergence advection, theta & rho flux form,
    # tracer transport).  These products spread aliased power across the
    # whole SH spectrum; without truncation the upper band folds back and
    # drives grid-scale instability.  This is the PRIMARY stabiliser for
    # the spectral NH core, which is why ``hyperdiff_coeff`` defaults to
    # 0.0 (a fixed nonzero hyperdiffusion would be resolution-dependent
    # and belongs in the experiment config; the matrix runner sets a
    # resolution-correct nu explicitly).  Default 2/3 (Orszag 1971);
    # 0.0 disables (exact rest-state tendency tests).  Only the upper
    # 1 - fraction of wavenumbers is removed, so resolved fields are
    # unchanged.  See ``grids.gaussian.dealiasing_mask``.
    dealiasing_fraction: float = 0.667
    # iter-9: opt-in anchored dry-mass fixer.  Mirrors the spectral PE
    # iter-3 mechanism (rescale the (n=0,m=0) coefficient of the
    # prognostic variable so the global integral returns to the
    # initial snapshot).  Disabled by default to preserve bit-for-bit
    # baseline for drift-measurement tests.
    fix_mass: bool = False
    anchor_mass_to_initial: bool = False
    rotating: bool = True
        # False => Coriolis identically zero on the small planet.  The
        # small-earth branch below scales ``grid.f`` by the reduction factor
        # (Rossby-preserving, the DCMIP-2025 convention used by TC2); DCMIP
        # TC3 (squall line) specifies NO Coriolis, which the cube and MPAS
        # arms already honour.  Without this the spectral TC3 arm ran at
        # f*60 while its cube/MPAS siblings ran at f=0 (codex r3 P1).
    # Water slots of the tracer array (moisture in the EOS / PGF / buoyancy,
    # total-density theta_rho EOS): the microphysics layout by
    # default; a run whose tracers are passive dyes sets water_vapour_slot=None.
    water_vapour_slot: int | None = NH_VAPOUR_SLOT
    condensate_slots: tuple = NH_CONDENSATE_SLOTS
    # True: the horizontal pressure force and mass divergence are stepped in
    # the acoustic loop with the vertical terms (as in the MPAS core and the
    # plane core's switch of the same name).  False holds them over each RK
    # stage, which AMPLIFIES a resting atmosphere (#2823).
    # What True costs: the wind turns with the planet at the stage's velocity, the
    # air moves at the substeps', so a balanced 20 m/s flow gains 1e-5 of its
    # axial angular momentum in 100 steps of 6 s (T21), and a steady one 0.010
    # W/m^2 more than with False.  ``conserve_momentum`` and ``conserve_energy``
    # return both.
    substep_horizontal_acoustic: bool = True
    # Vertical transport of the horizontal wind.  "mass_flux": on the mass flux
    # of continuity (the MPAS core's form), whose tendency conserves column
    # momentum and kinetic energy on the grid; its truncation to the active band
    # leaves a small residual.  "upwind": first-order advective form, which
    # conserves neither and CREATES energy: it ends the undamped #2823 run at
    # day 3.2.
    vertical_momentum_form: str = "mass_flux"
    # True: the top sponge damps w only, once after the RK step, and returns its
    # kinetic energy as heat (no mass, horizontal momentum or energy removed).
    # False: also relaxes vorticity, divergence and theta' to zero, a momentum
    # and energy sink.
    sponge_w_only: bool = True
    # Every cell keeps its total-energy budget in flux form over the step
    # (``_close_budgets``): what the wind equation, averaging, damping, truncation
    # and time stepping do not pay back becomes heat there.  Exact for each level;
    # within a level the heat is as local as the active band holds.  Included is the
    # reference column's own imbalance, second order in the level spacing: heat
    # linear in w worth 0.1 % of the stratification at 20 levels.
    conserve_energy: bool = True
    # The angular momentum about the planet's axis that the step lost or made
    # beyond the torques of the mountains and the physics comes back as a uniform
    # rotation, its kinetic energy (with ``conserve_energy``) out of the heat of
    # the same cells (``core.conservation.return_angular_momentum``).
    conserve_momentum: bool = True
    # "ssp_rk3": the slow tendency once per stage.  "ws_rk3": in every acoustic
    # substep (module header; needs the sound-loop split and
    # n_acoustic_substeps a multiple of 6).
    outer_integrator: str = "ssp_rk3"
    # Sound-wave filter of the sound loop (``dynamics.shared.sound_filter``,
    # as in the MPAS core), dimensionless; 0 = no filter.  Along the levels it
    # is a viscosity sound_damping * c_s * width with width = pi a / n_t, the
    # half wavelength of the shortest retained wave; it acts on w only with
    # explicit vertical acoustics (the implicit column damps itself, as MPAS-A
    # off-centres its own).  Needs the sound-loop split.
    sound_damping: float = 0.0


# =============================================================================
# Spectral gradient helper
# =============================================================================

# The geographic spectral gradient is the shared
# ``legoesm.grids.gaussian.spectral_gradient_3d`` (promoted iter 90 so the
# column-forcing geostrophic diagnostic reuses the SAME operator — no parallel copy).


# =============================================================================
# Slow tendency computation
# =============================================================================

def _terrain_gradient(grid, terrain_metric):
    """``grad(h)`` (east, north) of the ground, single trailing level."""
    return spectral_gradient_3d(
        grid, sh_analysis_3d(grid, terrain_metric.z_s[..., None]))


def _terrain_terms(u, v, grid, height_coord, terrain_metric, grad_h=None):
    """Level slopes and u.grad(z) at interfaces, using spectral derivatives.

    Physical z, zstar and w are positive UPWARD; array indices run downward.
    z = h + J*zstar, so s = (1-zstar/H)*grad(h) has a POSITIVE sign.
    MPAS-A interface interpolation and ground extrapolation are shared.
    """
    dhdx, dhdy = (_terrain_gradient(grid, terrain_metric)
                  if grad_h is None else grad_h)
    full_factor = 1.0 - height_coord.z_full / height_coord.H
    half_factor = 1.0 - height_coord.z_half / height_coord.H
    sx, sy = dhdx * full_factor, dhdy * full_factor
    u_half = jnp.concatenate([
        jnp.zeros_like(u[..., :1]), height_interface_interpolation(u, height_coord.dz),
        height_surface_extrapolation(u, height_coord.dz)[..., None]], axis=-1)
    v_half = jnp.concatenate([
        jnp.zeros_like(v[..., :1]), height_interface_interpolation(v, height_coord.dz),
        height_surface_extrapolation(v, height_coord.dz)[..., None]], axis=-1)
    projection = half_factor * (dhdx * u_half + dhdy * v_half)
    return sx, sy, projection


def _slope_pressure_force(pi_p, theta_pgf, height_coord, terrain_metric, g):
    """Vertical pressure term that the slopes ``(sx, sy)`` multiply.

    z and w positive UPWARD, top-to-bottom indices. The reference is
    pi0(zstar), NOT pi0(z): cp*theta0*d_star(pi0) = -g. Thus the
    acceleration gains +s*cp*theta/J*d_star(pi') - s*g*theta/(J*theta0).
    The force is SUBTRACTED by the callers, hence the opposite signs there.
    Retain the nonhydrostatic derivative; replacing it by buoyancy loses
    -s*a_w.
    """
    dpi_inner = (pi_p[..., :-1] - pi_p[..., 1:]) / height_coord.dz_half
    dpi_full = half_to_full(
        dpi_inner.reshape(-1, dpi_inner.shape[-1])).reshape(pi_p.shape)
    return (constants.c_pd * theta_pgf * dpi_full
            - buoyancy_coefficient(height_coord.theta_ref, gravity=g)
            * theta_pgf) / terrain_metric.jacobian[..., None]


def _with_ground_w(state, grid, height_coord, terrain_metric, mask=None):
    """Diagnose the representable kinematic boundary after an RK blend."""
    if not has_terrain(terrain_metric):
        return state
    uc, vc = uv_from_vordiv_3d(grid, state.vor_hat.data, state.div_hat.data)
    cos_lat = jnp.clip(grid.cos_lat[:, None, None], _COS_LAT_MIN, None)
    _, _, projection = _terrain_terms(
        uc / cos_lat, vc / cos_lat, grid, height_coord, terrain_metric)
    # z,w positive UPWARD: ground w = +u.grad(h). Only its active-band
    # projection is representable; the acoustic MASS flux has Omega=0 exactly.
    ground_hat = sh_analysis(grid, projection[..., -1])
    if mask is not None:
        ground_hat = ground_hat * mask
    return state._replace(w_hat=state.w_hat.replace(
        data=state.w_hat.data.at[:, 0].set(0.0).at[:, -1].set(ground_hat)))


def spectral_nh_slow_tendencies(
    state: SpectralNHState,
    grid: GaussianGrid,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
    config: SpectralNHConfig,
    physics_tendency: SpectralNHState | None = None,
    return_energy_parts: bool = False,
) -> SpectralNHState:
    """Compute slow tendencies for the spectral NH model.

    Horizontal operations use spectral transforms; vertical operations
    are done in grid space. Returns tendencies in the same pytree
    structure as state.  ``state.jrho_prime_hat`` / ``state.tracers_hat``
    are the J-weighted J*rho' / J*rho*q (units ``kg/m^3``); so are the
    returned tendencies.  ``return_energy_parts=True`` also returns the grid
    fields :func:`_stage_energy_outflow` needs: ``(J rho u cos, J rho v cos,
    c_p theta_rho, Exner, u^2/2 + w^2/2)``.
    """
    _require_tracer_density(state)
    a = grid.radius
    c_p = constants.c_pd

    dz = height_coord.dz
    dz_half = height_coord.dz_half
    theta_0 = height_coord.theta_ref
    rho_0 = height_coord.rho_ref
    H = height_coord.z_half[0]
    J = terrain_metric.jacobian   # (n_lat, n_lon)

    # --- 1. Transform to grid ---
    # Batch the four (n_sh, nlev) syntheses into one — vor, div,
    # theta_p, rho_p all share shape and the inverse SH transform
    # treats the trailing axis as a passive batch (segment_sum runs
    # along n_sh, IRFFT runs along longitude).  ``w_hat`` has
    # (n_sh, nlev+1) — concatenate it onto the trailing axis of the
    # (vor, div, theta_p, rho_p) batch so that a *single* SH synthesis
    # serves all five fields.  Total trailing axis = ``4*nlev + (nlev+1)``.
    # 5 SH-syntheses → 1 (Loop 180 — same exploit as Loop 179 for the
    # acoustic update path).
    n_sh, nlev_t = state.vor_hat.data.shape
    _vdtr_stack = jnp.stack(
        [
            state.vor_hat.data,
            state.div_hat.data,
            state.theta_prime_hat.data,
            state.jrho_prime_hat.data,
        ],
        axis=-1,
    )  # (n_sh, nlev, 4)
    _vdtr_flat = _vdtr_stack.reshape(n_sh, nlev_t * 4)
    _vdtrw_flat = jnp.concatenate(
        [_vdtr_flat, state.w_hat.data], axis=-1,
    )  # (n_sh, 4*nlev + (nlev+1))
    _vdtrw_grid_flat = sh_synthesis_3d(grid, _vdtrw_flat)
    _vdtr_grid_flat = _vdtrw_grid_flat[..., : nlev_t * 4]
    _vdtr_grid = _vdtr_grid_flat.reshape(grid.n_lat, grid.n_lon, nlev_t, 4)
    vor = _vdtr_grid[..., 0]
    div = _vdtr_grid[..., 1]
    theta_p = _vdtr_grid[..., 2]
    rho_p = _vdtr_grid[..., 3] / J[..., None]     # prognostic is J*rho'
    w = _vdtrw_grid_flat[..., nlev_t * 4:]              # (n_lat, n_lon, nlev+1)

    n_tracers = state.tracers_hat.data.shape[-1] if state.tracers_hat.data.ndim >= 3 else 0

    # --- 2. Velocities ---
    u_cos, v_cos = uv_from_vordiv_3d(
        grid, state.vor_hat.data, state.div_hat.data,
    )
    cos_lat_3d = jnp.clip(grid.cos_lat[:, None, None], _COS_LAT_MIN, None)
    u = u_cos / cos_lat_3d
    v = v_cos / cos_lat_3d

    # --- 3. Derived fields ---
    theta_total, rho_total = sanitize_theta_rho(
        theta_0 + theta_p,
        rho_0 + rho_p,
    )

    # --- 4. Exner perturbation ---
    # Moisture enters the EOS and the PGF.  This core's rho is the TOTAL
    # (moist) density -- its moist ICs weight the tracers J rho q with the
    # total rho -- so q = (J rho q)/(J rho) are mass fractions and the moist
    # EOS is p = rho R_d T_rho: pi from rho theta_rho, PGF -c_p theta_rho
    # grad pi, theta_rho = theta (1 + (R_v/R_d - 1) q_v - q_cond).
    rq_grid_flat = None
    _moist = None
    if n_tracers > 0:
        n_sh_t = state.tracers_hat.data.shape[0]
        nlev_tr = state.tracers_hat.data.shape[-2]
        rq_grid_flat = (sh_synthesis_3d(
            grid, state.tracers_hat.data.reshape(n_sh_t, nlev_tr * n_tracers))
            / J[..., None])                                 # rho*q
        _q = (rq_grid_flat.reshape(grid.n_lat, grid.n_lon, nlev_tr, n_tracers)
              / rho_total[..., None])
        _moist = moist_theta_factors(theta_total, _q, config.water_vapour_slot,
                                     config.condensate_slots, density="total")
    if _moist is None:
        pi_p = compute_exner_perturbation(rho_p, theta_p, height_coord)
        theta_pgf = theta_total
    else:
        pi_p = compute_exner_perturbation(rho_p, theta_p + _moist[0], height_coord)
        theta_pgf = _moist[1]

    # --- 5. Spectral gradient of Exner perturbation ---
    pi_p_hat = sh_analysis_3d(grid, pi_p)
    dpi_dx, dpi_dy = spectral_gradient_3d(grid, pi_p_hat)

    # PGF vectors
    pgf_x = c_p * theta_pgf * dpi_dx
    pgf_y = c_p * theta_pgf * dpi_dy

    omega = w
    if has_terrain(terrain_metric):
        sx, sy, projection = _terrain_terms(u, v, grid, height_coord, terrain_metric)
        pressure_z = _slope_pressure_force(
            pi_p, theta_pgf, height_coord, terrain_metric, config.g)
        pgf_x = pgf_x - sx * pressure_z
        pgf_y = pgf_y - sy * pressure_z
        # Omega = w - u.grad(z), positive UPWARD through zstar surfaces.
        # Rigid boundaries carry ZERO cross-surface flux, even where ground w != 0.
        omega = (w - projection).at[..., (0, -1)].set(0.0)
    if config.substep_horizontal_acoustic:      # applied in the acoustic loop
        pgf_x = jnp.zeros_like(pgf_x)
        pgf_y = jnp.zeros_like(pgf_y)

    # --- 6. Kinetic energy (pole-safe via oc2 transform) ---
    # KE·cos²φ avoids the 1/cos² singularity at the poles; the factor
    # is absorbed by sh_analysis_oc2_3d below.
    KE_cos2 = 0.5 * (u_cos * u_cos + v_cos * v_cos)  # KE·cos²φ

    # --- 7. Absolute vorticity ---
    abs_vor = vor + grid.f[..., None]

    # --- 8. Spectral operators ---
    im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype) / a
    one_over_a = 1.0 / a

    # Vorticity fluxes
    A_vor = abs_vor * u_cos
    B_vor = abs_vor * v_cos

    # PGF cos-weighted for spectral div/curl
    pgf_u_cos = pgf_x * grid.cos_lat[:, None, None]
    pgf_v_cos = pgf_y * grid.cos_lat[:, None, None]

    # --- 9-10. Vorticity + divergence tendencies (batched SH analyses) ---
    # The vor/div tendencies need oc2 of {A_vor, B_vor, pgf_u_cos,
    # pgf_v_cos, KE_cos2} (5 calls) and dmu of {A_vor, B_vor, pgf_u_cos,
    # pgf_v_cos} (4 calls).  Stack each variant's inputs along the
    # trailing axis and fold into the level dim — 9 sequential SH
    # analyses collapse to 2.  Same trailing-axis-as-passive-batch
    # property as Loops 95 and 96 for spectral PE.
    n_lat_v, n_lon_v, nlev_v = A_vor.shape
    _oc2_stack = jnp.stack(
        [A_vor, B_vor, pgf_u_cos, pgf_v_cos, KE_cos2], axis=-1,
    )  # (..., nlev, 5)
    _dmu_stack = jnp.stack(
        [A_vor, B_vor, pgf_u_cos, pgf_v_cos], axis=-1,
    )  # (..., nlev, 4)
    _oc2_flat = sh_analysis_oc2_3d(
        grid, _oc2_stack.reshape(n_lat_v, n_lon_v, nlev_v * 5),
    ).reshape(-1, nlev_v, 5)
    _dmu_flat = sh_analysis_dmu_3d(
        grid, _dmu_stack.reshape(n_lat_v, n_lon_v, nlev_v * 4),
    ).reshape(-1, nlev_v, 4)
    A_oc2, B_oc2, pgf_u_oc2, pgf_v_oc2, K_hat = (
        _oc2_flat[..., 0], _oc2_flat[..., 1], _oc2_flat[..., 2],
        _oc2_flat[..., 3], _oc2_flat[..., 4],
    )
    A_dmu, B_dmu, pgf_u_dmu, pgf_v_dmu = (
        _dmu_flat[..., 0], _dmu_flat[..., 1], _dmu_flat[..., 2],
        _dmu_flat[..., 3],
    )

    # dvor/dt = -div(abs_vor * v) - curl(PGF)
    flux_vor_div = im_over_a[:, None] * A_oc2 - one_over_a * B_dmu
    pgf_curl = im_over_a[:, None] * pgf_v_oc2 + one_over_a * pgf_u_dmu
    dvor_hat = -flux_vor_div - pgf_curl

    # ddiv/dt = curl(abs_vor * v) - lap(K) - div(PGF)
    flux_vor_curl = im_over_a[:, None] * B_oc2 + one_over_a * A_dmu
    pgf_div = im_over_a[:, None] * pgf_u_oc2 - one_over_a * pgf_v_dmu
    ddiv_hat = flux_vor_curl - grid.lap[:, None] * K_hat - pgf_div

    # --- 11-13. Vertical advection + theta + rho horizontal fluxes (batched) ---
    # All four flux contributions (vert_adv_u/v on momentum, theta on
    # heat, rho on continuity) end up needing oc2(F_u_cos) and
    # dmu(F_v_cos) for the spectral div/curl operators.  Compute the
    # eight grid-space inputs first, then run a single batched oc2
    # call and a single batched dmu call instead of 4+4 = 8 sequential
    # SH analyses.
    if config.vertical_momentum_form == "mass_flux":
        # Upward flux rho_half * Omega at the start of the stage; the acoustic loop
        # moves rho with the same expression, averaged over its substeps.
        flux = 0.5 * (rho_total[..., :-1] + rho_total[..., 1:]) * omega[..., 1:-1]
        layer_mass = J[..., None] * rho_total * dz
        vert_adv_u = vertical_transport_mass_flux(u, flux, layer_mass)
        vert_adv_v = vertical_transport_mass_flux(v, flux, layer_mass)
    elif config.vertical_momentum_form == "upwind":
        vert_adv_u = vertical_advection_height(u, omega, dz, dz_half, J)
        vert_adv_v = vertical_advection_height(v, omega, dz, dz_half, J)
    else:
        raise ValueError(
            f"Unknown vertical_momentum_form {config.vertical_momentum_form!r}; "
            "expected one of: 'upwind', 'mass_flux'.")
    vu_cos = vert_adv_u * grid.cos_lat[:, None, None]
    vv_cos = vert_adv_v * grid.cos_lat[:, None, None]
    theta_u_cos = theta_total * u_cos
    theta_v_cos = theta_total * v_cos
    rho_u_cos = rho_total * u_cos * J[..., None]
    rho_v_cos = rho_total * v_cos * J[..., None]

    n_lat_f, n_lon_f, nlev_f = vu_cos.shape
    _flux_oc2_stack = jnp.stack(
        [vu_cos, vv_cos, theta_u_cos, rho_u_cos], axis=-1,
    )  # (..., nlev, 4)
    _flux_dmu_stack = jnp.stack(
        [vu_cos, vv_cos, theta_v_cos, rho_v_cos], axis=-1,
    )
    _flux_oc2 = sh_analysis_oc2_3d(
        grid, _flux_oc2_stack.reshape(n_lat_f, n_lon_f, nlev_f * 4),
    ).reshape(-1, nlev_f, 4)
    _flux_dmu = sh_analysis_dmu_3d(
        grid, _flux_dmu_stack.reshape(n_lat_f, n_lon_f, nlev_f * 4),
    ).reshape(-1, nlev_f, 4)
    vu_oc2, vv_oc2, theta_u_oc2, rho_u_oc2 = (
        _flux_oc2[..., 0], _flux_oc2[..., 1], _flux_oc2[..., 2], _flux_oc2[..., 3],
    )
    vu_dmu, vv_dmu, theta_v_dmu, rho_v_dmu = (
        _flux_dmu[..., 0], _flux_dmu[..., 1], _flux_dmu[..., 2], _flux_dmu[..., 3],
    )

    # Vorticity / divergence: vertical-advection contributions
    vert_vor = im_over_a[:, None] * vv_oc2 + one_over_a * vu_dmu
    vert_div = im_over_a[:, None] * vu_oc2 - one_over_a * vv_dmu
    dvor_hat = dvor_hat + vert_vor
    ddiv_hat = ddiv_hat + vert_div

    # Theta equation: horizontal advection via spectral flux form.
    # NOTE: Vertical advection of theta by w is handled ONLY by the
    # acoustic substeps (forward-backward scheme) to avoid double counting
    # in the split-explicit time integration (Skamarock & Klemp 2008).
    flux_theta_div = im_over_a[:, None] * theta_u_oc2 - one_over_a * theta_v_dmu
    # Continuity for the prognostic J*rho': minus the spectral divergence
    # of the J*rho*v flux, kept in spectral space (no /J round trip, #2682).
    # Vertical mass-flux divergence is handled by the acoustic step.
    flux_rho_div = im_over_a[:, None] * rho_u_oc2 - one_over_a * rho_v_dmu
    drho_p_hat = (jnp.zeros_like(flux_rho_div)       # in the acoustic loop
                  if config.substep_horizontal_acoustic else -flux_rho_div)

    _theta_div_grid = theta_total * div

    # --- 14. w tendency (slow part) ---
    # Slow w tendency is zero: vertical PGF, buoyancy, and w-divergence are
    # all handled by the acoustic substeps (forward-backward scheme).
    dw_hat = jnp.zeros_like(state.w_hat.data)

    # --- 15. Tracer transport (horizontal, flux form) ---
    # ``tracers_hat`` carries the J-weighted tracer density J*rho*q
    # [kg/m^3] (Rule 0): its horizontal tendency is -div_h(rho q v J),
    # built with the SAME spectral flux-divergence operator as the J*rho'
    # continuity tendency above (kept in spectral space), so the global
    # integral of the tendency is zero (the n=0 mode of a spectral divergence vanishes)
    # and a uniform mixing ratio q gives exactly q times the rho'
    # tendency.  The VERTICAL tracer flux is applied in the acoustic
    # update with the substep-integrated mass flux that moves rho'
    # (``_tracer_vertical_flux_divergence``), as in WRF/MPAS.  The former
    # advective form (q prognostic, -v.grad q, upwind -w dq/dz) is not
    # conservative: it lost 3.4e-4 of the TC3 total water in 4 min.
    if n_tracers > 0:
        # Fold the tracer dimension into the trailing level axis so all
        # SH transforms in the tracer block run ONCE on a thicker
        # ``(..., nlev*n_tracers)`` tensor (passive-trailing-axis batch).
        # rho*q on the grid: synthesized once at step 4 (n_sh_t, nlev_tr too)

        if n_tracers == 1:
            u_cos_b = u_cos
            v_cos_b = v_cos
        else:
            u_cos_b = jnp.repeat(u_cos, n_tracers, axis=-1)
            v_cos_b = jnp.repeat(v_cos, n_tracers, axis=-1)

        rq_u_cos_flat = rq_grid_flat * u_cos_b * J[..., None]
        rq_v_cos_flat = rq_grid_flat * v_cos_b * J[..., None]
        flux_q_div_flat = (
            im_over_a[:, None] * sh_analysis_oc2_3d(grid, rq_u_cos_flat)
            - one_over_a * sh_analysis_dmu_3d(grid, rq_v_cos_flat)
        )
        theta_div_hat = sh_analysis_3d(grid, _theta_div_grid)
        # Substepped continuity: the tracers ride its time-integrated flux.
        dq_hat_flat = (jnp.zeros_like(flux_q_div_flat)
                       if config.substep_horizontal_acoustic else -flux_q_div_flat)

        # Restore the (n_sh, nlev, n_tracers) layout that matches
        # ``state.tracers_hat.data``.
        dtracers_hat = dq_hat_flat.reshape(n_sh_t, nlev_tr, n_tracers)
    else:
        theta_div_hat = sh_analysis_3d(grid, _theta_div_grid)
        dtracers_hat = jnp.zeros_like(state.tracers_hat.data)

    dtheta_p_hat = -flux_theta_div + theta_div_hat

    # --- 16. All-field sponge (the w-only one is applied after the RK step) ---
    if config.sponge_coeff > 0 and not config.sponge_w_only:
        sponge, sponge_half = (
            sponge_profile(z, H, config.sponge_width, config.sponge_coeff)
            for z in (height_coord.z_full, height_coord.z_half))
        # Damp vorticity, divergence, theta toward reference
        dvor_hat = dvor_hat - sponge * state.vor_hat.data
        ddiv_hat = ddiv_hat - sponge * state.div_hat.data
        dtheta_p_hat = dtheta_p_hat - sponge * state.theta_prime_hat.data
        dw_hat = dw_hat - sponge_half * state.w_hat.data

    # --- 17. Spectral hyperdiffusion ---
    if config.hyperdiff_coeff > 0:
        def _hd(c, **kw):
            return spectral_hyperdiffusion_3d(
                grid, c, config.hyperdiff_coeff, config.hyperdiff_order, **kw)
        dvor_hat = dvor_hat + _hd(state.vor_hat.data, wind=True)
        ddiv_hat = ddiv_hat + _hd(state.div_hat.data, wind=True)
        dtheta_p_hat = dtheta_p_hat + _hd(state.theta_prime_hat.data)

    # --- 18. Physics tendencies ---
    if physics_tendency is not None:
        dvor_hat = dvor_hat + physics_tendency.vor_hat.data
        ddiv_hat = ddiv_hat + physics_tendency.div_hat.data
        dtheta_p_hat = dtheta_p_hat + physics_tendency.theta_prime_hat.data
        drho_p_hat = drho_p_hat + physics_tendency.jrho_prime_hat.data
        dtracers_hat = dtracers_hat + physics_tendency.tracers_hat.data

    # --- 19. Orszag 2/3-rule de-aliasing of the nonlinear slow tendencies ---
    # The horizontal slow tendencies above are quadratic/cubic products
    # ((zeta+f)*v, |v|^2, theta*v, rho*v*J, q*v) transformed back to SH
    # space, which folds aliased power across the whole spectrum.  Zero
    # every coefficient with total wavenumber n above
    # floor(dealiasing_fraction * n_max) so the spurious upper band cannot
    # destabilise the run.  The mask is (n_sh,); broadcast over the
    # trailing level / tracer axes.  ``dw_hat`` (slow part = sponge only;
    # acoustic dynamics handled in grid space) is masked for uniformity.
    # n=0 modes (n << n_cut) are always retained, so global integrals are
    # untouched.  Applied LAST so masked modes are held identically at
    # zero — matching spectral_pe.
    _dealias = dealiasing_mask(grid, config.dealiasing_fraction)
    _dealias_2d = _dealias[:, None]            # (n_sh, 1) for (n_sh, nlev[+1])
    dvor_hat = dvor_hat * _dealias_2d
    ddiv_hat = ddiv_hat * _dealias_2d
    dw_hat = dw_hat * _dealias_2d
    dtheta_p_hat = dtheta_p_hat * _dealias_2d
    drho_p_hat = drho_p_hat * _dealias_2d
    # Tracers carry an extra trailing axis (n_sh, nlev, n_tracers); match
    # the mask rank to whatever the tracer tendency rank is (3D in every
    # constructor since tracers_hat = zeros((n_sh, nlev, max(n_tr, 1))),
    # but stay robust to a 2D tracer tendency).
    _dealias_tr = _dealias.reshape(
        (-1,) + (1,) * (dtracers_hat.ndim - 1)
    )
    dtracers_hat = dtracers_hat * _dealias_tr

    tendency = SpectralNHState(
        vor_hat=state.vor_hat.replace(data=dvor_hat),
        div_hat=state.div_hat.replace(data=ddiv_hat),
        w_hat=state.w_hat.replace(data=dw_hat),
        theta_prime_hat=state.theta_prime_hat.replace(data=dtheta_p_hat),
        jrho_prime_hat=state.jrho_prime_hat.replace(data=drho_p_hat),
        phis_hat=state.phis_hat.replace(data=jnp.zeros_like(state.phis_hat.data)),
        tracers_hat=state.tracers_hat.replace(data=dtracers_hat),
    )
    if not return_energy_parts:
        return tendency
    return tendency, (rho_u_cos, rho_v_cos, c_p * theta_pgf,
                      height_coord.exner_ref + pi_p, _specific_kinetic(u, v, w))


# =============================================================================
# Acoustic substeps (grid space, purely vertical)
# =============================================================================

def _moist_acoustic_terms(rho_p, theta_p, theta_total, water, height_coord, config):
    """``(pi', theta_pgf, theta_b)`` of the acoustic w equation
    ``dw/dt = -c_p theta_pgf dpi'/dz / J + g theta_b_half / theta_0_half``.
    Moist (total-density EOS ``p = rho R_d T_rho``): pi' from rho theta_rho,
    ``theta_pgf = theta_rho`` and ``theta_b = theta' + theta_rho - theta``
    (the dry hydrostatic reference has ``dpi_0/dz = -g/(c_p theta_0)``).
    ``water`` (mass fractions of the total density, held over the acoustic
    loop) ``None`` or no
    slots: the dry terms, bit for bit."""
    moist = (None if water is None else moist_theta_factors(
        theta_total, water, config.water_vapour_slot, config.condensate_slots,
        density="total"))
    if moist is None:
        return (compute_exner_perturbation(rho_p, theta_p, height_coord),
                theta_total, theta_p)
    return (compute_exner_perturbation(rho_p, theta_p + moist[0], height_coord),
            moist[1], theta_p + (moist[1] - theta_total))


def _heat_flux(rho_w, theta, exner):
    """``F theta pi`` on interfaces, zero where ``F = rho_w`` is (top, ground)."""
    def half(x):
        return 0.5 * (x[..., :-1] + x[..., 1:])
    return rho_w * jnp.pad(half(theta) * half(exner),
                           (*((0, 0),) * (rho_w.ndim - 1), (1, 1)))


def _acoustic_substeps_grid(
    w_grid, theta_p_grid, rho_p_grid,
    dt_s, n_substeps,
    height_coord, terrain_metric, config,
    *, return_mass_flux=False, return_heat_flux=False, water=None,
    terrain_projection=None,
):
    """Run acoustic substeps in grid space.

    Same vertical-only operations as compressible_euler.acoustic_substeps,
    but working on Gaussian grid arrays (n_lat, n_lon, ...) shapes.

    Returns ``(w, theta', rho')``; with ``return_mass_flux=True``
    ``((w, theta', rho'), mass_flux)`` where ``mass_flux`` (half levels,
    positive upward, zero at top and bottom) is the substep-integrated
    vertical mass flux ``sum_s dt_s * rho_half * Omega`` [kg/m^2] that moved
    rho'. Here Omega=w on flat terrain and Omega=w-u.grad(z) over terrain.
    The model advances J*rho' and the tracer densities with its
    divergence (:func:`_tracer_vertical_flux_divergence`).
    ``return_heat_flux=True`` (with ``return_mass_flux``) appends
    ``sum_s dt_s F theta_half pi_half``, each substep's flux with the theta it
    moved and the exner that pushed it, for :func:`_stage_energy_outflow`.
    """
    g = config.g
    c_p = constants.c_pd
    dz = height_coord.dz
    theta_0 = height_coord.theta_ref
    rho_0 = height_coord.rho_ref
    J = terrain_metric.jacobian  # (n_lat, n_lon)
    terrain = has_terrain(terrain_metric)

    def substep_body(i, carry):
        w_c, theta_p_c, rho_p_c = carry[:3]

        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p_c,
            rho_0 + rho_p_c,
        )

        # --- Forward: update w ---
        pi_p, theta_pgf, theta_b = _moist_acoustic_terms(
            rho_p_c, theta_p_c, theta_total, water, height_coord, config)
        dpi_dz_inner = (pi_p[..., :-1] - pi_p[..., 1:]) / (
            0.5 * (dz[:-1] + dz[1:])
        )
        theta_half_inner = 0.5 * (theta_pgf[..., :-1] + theta_pgf[..., 1:])
        theta_p_half = 0.5 * (theta_b[..., :-1] + theta_b[..., 1:])
        theta_0_half = 0.5 * (theta_0[:-1] + theta_0[1:])
        buoyancy = g * theta_p_half / theta_0_half
        if terrain:
            # z,w positive UPWARD. The 1-D reference is defined on zstar:
            # -cp*theta/J*d_star(pi0)-g = g*theta_b/(J*theta0)+g*(1/J-1).
            buoyancy = buoyancy / J[..., None] + g * (1.0 / J[..., None] - 1.0)

        dw_dt_inner = (
            -c_p * theta_half_inner * dpi_dz_inner / J[..., None]
            + buoyancy
        )
        w_new = w_c.at[..., 1:-1].set(
            w_c[..., 1:-1] + dt_s * dw_dt_inner
        )

        # --- Backward: update rho' ---
        rho_half = 0.5 * (rho_total[..., :-1] + rho_total[..., 1:])
        # Use ``jnp.pad`` to attach the zero top/bottom boundaries
        # instead of allocating ``zeros_like(w_new)`` and scattering
        # the interior; one Pad HLO op vs alloc + scatter inside
        # the per-substep ``fori_loop`` body.
        pad_axes = ((0, 0),) * (w_new.ndim - 1)
        omega = w_new
        if terrain_projection is not None:
            # SUBTRACT u.grad(z): Omega is positive UPWARD across zstar.
            omega = (w_new - terrain_projection).at[..., (0, -1)].set(0.0)
        rho_w = jnp.pad(rho_half * omega[..., 1:-1], (*pad_axes, (1, 1)))
        vert_div = (rho_w[..., :-1] - rho_w[..., 1:]) / dz
        vert_div = vert_div / J[..., None]
        rho_p_new = rho_p_c - dt_s * vert_div

        # --- Backward: update theta' ---
        # Flux form on the mass flux that moved rho', solved for theta: the
        # column integral of J rho theta is unchanged, end levels included.
        theta_p_new = theta_p_c + dt_s * vertical_transport_mass_flux(
            theta_total, rho_w[..., 1:-1],
            J[..., None] * (rho_0 + rho_p_new) * dz)

        out = (w_new, theta_p_new, rho_p_new)
        if return_mass_flux:
            # Positive upward, indexed top to bottom: density uses
            # -(F_top - F_bottom)/(J*dz) at this exact backward update.
            out = (*out, carry[3] + dt_s * rho_w)
        if return_heat_flux:
            out = (*out, carry[4] + dt_s * _heat_flux(
                rho_w, theta_total, height_coord.exner_ref + pi_p))
        return out

    initial = (w_grid, theta_p_grid, rho_p_grid) + (
        jnp.zeros_like(w_grid),) * (return_mass_flux + return_heat_flux)
    result = jax.lax.fori_loop(0, n_substeps, substep_body, initial)
    return (result[:3], *result[3:]) if return_mass_flux else result


def _acoustic_substeps_grid_semi_implicit(
    w_grid, theta_p_grid, rho_p_grid,
    dt_s, n_substeps,
    height_coord, terrain_metric, config,
    *, return_mass_flux=False, return_heat_flux=False, water=None,
    terrain_projection=None,
):
    """Semi-implicit acoustic substeps in grid space (tridiagonal w solve).

    Same structure as the explicit version but the vertical pressure
    gradient in the w equation is treated implicitly via a tridiagonal
    solve, removing the vertical acoustic CFL constraint.  The tridiagonal
    bands come from the shared :func:`precompute_si_tridiag_bands`
    (stretched-grid metric, both couplings on the boundary diagonal).  The
    substep body is not delegated to ``semi_implicit_acoustic_column_kernel``
    because this model moves theta in flux form where the shared kernel uses
    the advective form.
    """
    g = config.g
    c_p = constants.c_pd
    dz = height_coord.dz
    theta_0 = height_coord.theta_ref
    rho_0 = height_coord.rho_ref
    J = terrain_metric.jacobian
    terrain = has_terrain(terrain_metric)

    dz_inner = 0.5 * (dz[:-1] + dz[1:])
    nlev = theta_p_grid.shape[-1]
    a_tri, b_tri, c_tri = precompute_si_tridiag_bands(
        height_coord, J, dt_s, g, implicit_buoyancy=False, nlev=nlev,
    )

    def substep_body(i, carry):
        w_c, theta_p_c, rho_p_c = carry[:3]

        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p_c,
            rho_0 + rho_p_c,
        )

        # --- Explicit RHS for w ---
        pi_p, theta_pgf, theta_b = _moist_acoustic_terms(
            rho_p_c, theta_p_c, theta_total, water, height_coord, config)
        dpi_dz_inner = (pi_p[..., :-1] - pi_p[..., 1:]) / dz_inner
        theta_half_inner = 0.5 * (theta_pgf[..., :-1] + theta_pgf[..., 1:])
        theta_p_half = 0.5 * (theta_b[..., :-1] + theta_b[..., 1:])
        theta_0_half = 0.5 * (theta_0[:-1] + theta_0[1:])
        buoyancy = g * theta_p_half / theta_0_half
        if terrain:
            # z,w positive UPWARD; same reference-metric force as the
            # explicit kernel: +g*theta_b/(J*theta0) + g*(1/J-1).
            buoyancy = buoyancy / J[..., None] + g * (1.0 / J[..., None] - 1.0)

        dw_dt_inner = (
            -c_p * theta_half_inner * dpi_dz_inner / J[..., None]
            + buoyancy
        )

        rhs = w_c[..., 1:-1] + dt_s * dw_dt_inner
        if terrain_projection is not None:
            # Solve for Omega = w - u.grad(z), whose rigid-boundary values
            # are zero. The stage-held projection is an affine source;
            # the shared column tridiagonal matrix is unchanged.
            rhs = rhs - terrain_projection[..., 1:-1]

        w_inner_new = thomas_solve_batched(a_tri, b_tri, c_tri, rhs)
        if terrain_projection is not None:
            w_inner_new = w_inner_new + terrain_projection[..., 1:-1]
        w_new = w_c.at[..., 1:-1].set(w_inner_new)

        # --- Backward: update rho' ---
        rho_half = 0.5 * (rho_total[..., :-1] + rho_total[..., 1:])
        pad_axes = ((0, 0),) * (w_new.ndim - 1)
        omega = w_new
        if terrain_projection is not None:
            # SUBTRACT u.grad(z): Omega is positive UPWARD across zstar.
            omega = (w_new - terrain_projection).at[..., (0, -1)].set(0.0)
        rho_w = jnp.pad(rho_half * omega[..., 1:-1], (*pad_axes, (1, 1)))
        vert_div = (rho_w[..., :-1] - rho_w[..., 1:]) / dz
        vert_div = vert_div / J[..., None]
        rho_p_new = rho_p_c - dt_s * vert_div

        # --- Backward: update theta' ---
        # Flux form on the mass flux that moved rho', solved for theta: the
        # column integral of J rho theta is unchanged, end levels included.
        theta_p_new = theta_p_c + dt_s * vertical_transport_mass_flux(
            theta_total, rho_w[..., 1:-1],
            J[..., None] * (rho_0 + rho_p_new) * dz)

        out = (w_new, theta_p_new, rho_p_new)
        if return_mass_flux:
            # Positive upward, indexed top to bottom: density uses
            # -(F_top - F_bottom)/(J*dz) at this exact backward update.
            out = (*out, carry[3] + dt_s * rho_w)
        if return_heat_flux:
            out = (*out, carry[4] + dt_s * _heat_flux(
                rho_w, theta_total, height_coord.exner_ref + pi_p))
        return out

    initial = (w_grid, theta_p_grid, rho_p_grid) + (
        jnp.zeros_like(w_grid),) * (return_mass_flux + return_heat_flux)
    result = jax.lax.fori_loop(0, n_substeps, substep_body, initial)
    return (result[:3], *result[3:]) if return_mass_flux else result


def _flux_divergence_hat(grid, fu_cos, fv_cos):
    """Spectral ``div(F)`` of a grid flux given as ``F cos(lat)``."""
    im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype)[:, None] / grid.radius
    return (im_over_a * sh_analysis_oc2_3d(grid, fu_cos)
            - sh_analysis_dmu_3d(grid, fv_cos) / grid.radius)


def _filter_scales(grid, config):
    """``(n_t, width [m])`` of the sound filter: the largest retained total
    wavenumber and the half wavelength ``pi a / n_t``."""
    mask = dealiasing_mask(grid, config.dealiasing_fraction)
    n_t = jnp.max(jnp.where(mask > 0, grid.ls, 0))
    return n_t, jnp.pi * grid.radius / n_t


def _acoustic_substeps_full_split(
    vor_hat, div_hat, w_grid, theta_p_grid, rho_p_grid,
    dt_s, n_substeps, grid, height_coord, terrain_metric, config, *, water=None,
    slow=None,
):
    """Acoustic substeps with the horizontal pressure force and mass
    divergence inside the loop (``substep_horizontal_acoustic``).

    One substep, in the order of the MPAS core: v and w from the pressure of
    the SAME old state, then density and theta' from the new v and w.  The
    order matters: w from a density that already holds the new horizontal
    divergence leaves a stationary mode growing like n(n+1) (rest state, T10,
    10 levels, dt 20 s: 5e-9 n(n+1) 1/s explicit, 5e-10 implicit; with this
    order < 1e-12).  Returns
    ``(vor_hat, div_hat, w, theta'), (Fu cos, Fv cos, Fw, Fw theta pi)`` with
    the substep-integrated mass fluxes: horizontal ``J rho v`` [kg/m^2/s * s] and
    upward ``rho Omega``.  Their divergences are the whole change of J*rho'.
    The last is :func:`_heat_flux`.

    ``slow`` (ws_rk3): slow tendencies ``(vor_hat, div_hat, w, theta', rho')``,
    the last three on the grid, added in every substep.  Its rho' part only
    enters the pressure; the caller adds it to J*rho'.

    ``config.sound_damping`` > 0 ends every substep with the sound filter: the
    substep's change of rho theta, as a pressure, pushes the wind along the
    levels (and w, explicit vertical) after density and theta' are advanced,
    which it leaves alone.
    """
    J = terrain_metric.jacobian[..., None]
    cos_lat = grid.cos_lat[:, None, None]
    cos_safe = jnp.clip(cos_lat, _COS_LAT_MIN, None)
    mask = dealiasing_mask(grid, config.dealiasing_fraction)[:, None]
    im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype)[:, None] / grid.radius
    vertical = (_acoustic_substeps_grid_semi_implicit
                if config.semi_implicit_acoustic else _acoustic_substeps_grid)
    grad_h = (_terrain_gradient(grid, terrain_metric)
              if has_terrain(terrain_metric) else None)
    full_factor = 1.0 - height_coord.z_full / height_coord.H
    if slow is not None:
        s_vor, s_div, s_w, s_theta, s_rho = slow
        s_w = s_w.at[..., (0, -1)].set(0.0)    # lid and ground are not advanced
        # the unforced state can be fp32 while the tendency is not: the loop
        # carry takes the promoted type, as the once-per-stage update does
        vor_hat, div_hat, w_grid, theta_p_grid, rho_p_grid = (
            x.astype(jnp.result_type(x, s)) for x, s in zip(
                (vor_hat, div_hat, w_grid, theta_p_grid, rho_p_grid), slow))

    damping = config.sound_damping
    if damping > 0:
        damping_speed = damping * reference_sound_speed(height_coord)
        width = _filter_scales(grid, config)[1]

    def push(vor, div, px, py):
        """Wind after ``dt_s`` of the force ``-(px, py)`` per unit mass."""
        px, py = px * cos_lat, py * cos_lat
        curl = (im_over_a * sh_analysis_oc2_3d(grid, py)
                + sh_analysis_dmu_3d(grid, px) / grid.radius)
        return (vor - dt_s * mask * curl,
                div - dt_s * mask * _flux_divergence_hat(grid, px, py))

    def substep_body(i, carry):
        vor_c, div_c, w_c, theta_p_c, rho_p_c, fu, fv, fw, fh = carry
        theta_total, rho_total = sanitize_theta_rho(
            height_coord.theta_ref + theta_p_c, height_coord.rho_ref + rho_p_c)
        pi_p, theta_pgf, _ = _moist_acoustic_terms(
            rho_p_c, theta_p_c, theta_total, water, height_coord, config)

        # Wind: dv/dt = -c_p theta grad_z(pi')
        dpi_dx, dpi_dy = spectral_gradient_3d(grid, sh_analysis_3d(grid, pi_p))
        px = constants.c_pd * theta_pgf * dpi_dx
        py = constants.c_pd * theta_pgf * dpi_dy
        if grad_h is not None:
            pressure_z = _slope_pressure_force(
                pi_p, theta_pgf, height_coord, terrain_metric, config.g)
            px = px - grad_h[0] * full_factor * pressure_z
            py = py - grad_h[1] * full_factor * pressure_z
        vor_n, div_n = push(vor_c, div_c, px, py)
        if slow is not None:
            vor_n, div_n = vor_n + dt_s * s_vor, div_n + dt_s * s_div
            w_c = w_c + dt_s * s_w
        u_cos, v_cos = uv_from_vordiv_3d(grid, vor_n, div_n)

        projection = None
        if grad_h is not None:
            _, _, projection = _terrain_terms(
                u_cos / cos_safe, v_cos / cos_safe, grid, height_coord,
                terrain_metric, grad_h)
            w_c = w_c.at[..., 0].set(0.0).at[..., -1].set(projection[..., -1])
        (w_n, theta_p_n, rho_p_n), fw_i, fh_i = vertical(
            w_c, theta_p_c, rho_p_c, dt_s, 1, height_coord, terrain_metric,
            config, return_mass_flux=True, return_heat_flux=True, water=water,
            terrain_projection=projection)
        if slow is not None:
            theta_p_n = theta_p_n + dt_s * s_theta
            rho_p_n = rho_p_n + dt_s * s_rho
        # Density, horizontal part: d(J rho)/dt = -div_h(J rho v)
        fu_i, fv_i = J * rho_total * u_cos, J * rho_total * v_cos
        rho_p_n = rho_p_n - dt_s * sh_synthesis_3d(
            grid, mask * _flux_divergence_hat(grid, fu_i, fv_i)) / J
        if damping > 0:
            # d(rho theta)/dt of this substep, heating included (MPAS-A),
            # from increments so that fp32 keeps it
            rho_n = height_coord.rho_ref + rho_p_n
            d_rt = (rho_n * (theta_p_n - theta_p_c)
                    + theta_total * (rho_p_n - rho_p_c)) / dt_s
            p_d = -damping_speed * d_rt / theta_total
            dp_dx, dp_dy = spectral_gradient_3d(
                grid, sh_analysis_3d(grid, p_d * width))
            vor_n, div_n = push(vor_n, div_n, -dp_dx / rho_n, -dp_dy / rho_n)
            if not config.semi_implicit_acoustic:
                w_n = w_n.at[..., 1:-1].add(
                    sound_filter_w(p_d, rho_n, height_coord.dz, dt_s))
        return (vor_n, div_n, w_n, theta_p_n, rho_p_n,
                fu + dt_s * fu_i, fv + dt_s * fv_i, fw + fw_i, fh + fh_i)

    zero = jnp.zeros_like(theta_p_grid)
    out = jax.lax.fori_loop(0, n_substeps, substep_body, (
        vor_hat, div_hat, w_grid, theta_p_grid, rho_p_grid,
        zero, zero, jnp.zeros_like(w_grid), jnp.zeros_like(w_grid)))
    return out[:4], out[5:]


def _specific_kinetic(u, v, w):
    """``(u^2 + v^2)/2`` plus the interface mean of ``w^2/2`` [J/kg]."""
    return 0.5 * (u * u + v * v) + 0.25 * (w[..., :-1] ** 2 + w[..., 1:] ** 2)


def _stage_energy_outflow(parts, horizontal_flux, up_mass, up_heat, q, dz, grid,
                          terrain_metric, config, mask):
    """Total energy [J/m^3 of ``dz dA``] that leaves each cell in one RK stage::

        div(F_theta_rho c_p pi + F (K + g z))

    on the mass fluxes of the stage: ``horizontal_flux`` ``(J rho u cos,
    J rho v cos)`` and ``up_mass`` through interfaces, both integrated over the
    stage, as is ``up_heat`` (:func:`_heat_flux`); the mass fractions ``q`` give
    the donor-cell water that moved with it.  A flux divergence: its global sum
    is zero.
    """
    _, _, cp_theta, exner, kinetic = parts
    z_half = terrain_metric.z_half_3d
    z_full = terrain_metric.z_full_3d
    energy = cp_theta * exner + kinetic + config.g * z_full

    def mean(x):
        return 0.5 * (x[..., :-1] + x[..., 1:])

    f, heat = up_mass[..., 1:-1], up_heat[..., 1:-1]
    moist = None if q is None else moist_theta_factors(
        heat, _donor(q, f), config.water_vapour_slot,
        config.condensate_slots, density="total")
    if moist is not None:
        heat = moist[1]                         # of theta_rho
    up = constants.c_pd * heat + f * (mean(kinetic) + config.g * z_half[..., 1:-1])
    up = jnp.pad(up, (*((0, 0),) * (up.ndim - 1), (1, 1)))
    return sh_synthesis_3d(grid, mask * _flux_divergence_hat(
        grid, *(x * energy for x in horizontal_flux))) + (
        up[..., :-1] - up[..., 1:]) / dz


# Encoding markers (Field.name) of the J-weighted mass prognostics.  States
# from the former encodings -- mixing ratio q (units kg/kg), or unweighted
# rho' / rho*q (Field names "rho_prime_hat" / "tracers_hat") -- carry the
# same shapes and units, so the name is what tells them apart.  The density
# marker equals the field name since #2682 (main's J*rho' states carry it;
# their mixing-ratio tracers are refused by the tracer check).
_JRHO_NAME = "jrho_prime_hat"
_JRQ_NAME = "J_rho_q_hat"


def _require_tracer_density(state) -> None:
    """Refuse a state not in the current mass encoding: ``jrho_prime_hat`` =
    J*rho' and ``tracers_hat`` = J*rho*q (units ``kg/m^3``), marked by their
    Field names.  A state from an older encoding is refused rather than
    silently mis-read (over terrain an unweighted rho' would be divided by J
    again); migrate it by synthesizing rho' and rho*q to the grid,
    multiplying by J and analysing back."""
    if state.jrho_prime_hat.units != "kg/m^3":
        raise ValueError(
            "spectral NH jrho_prime_hat must be J*rho' in 'kg/m^3', got "
            f"units {state.jrho_prime_hat.units!r}")
    if state.tracers_hat.units != "kg/m^3":
        raise ValueError(
            "spectral NH tracers_hat must be the J-weighted tracer density "
            f"J*rho*q (units 'kg/m^3'), got units {state.tracers_hat.units!r}")
    if (state.jrho_prime_hat.name != _JRHO_NAME
            or state.tracers_hat.name != _JRQ_NAME):
        raise ValueError(
            "spectral NH state is not in the J-weighted mass encoding "
            f"(Field names {_JRHO_NAME!r}, {_JRQ_NAME!r}); got "
            f"{state.jrho_prime_hat.name!r}, {state.tracers_hat.name!r}.  "
            "Migrate: grid rho' and rho*q times J, analysed back.")


def _donor(q, f):
    """Upwind-cell ``q`` (..., nlev, n_tr) on the inner interfaces of the upward
    flux ``f`` (..., nlev-1); interface i sits between level i-1 (above) and i."""
    return jnp.where(f[..., None] > 0, q[..., 1:, :], q[..., :-1, :])


def _tracer_vertical_flux_divergence(rq, rho_total, mass_flux, dz):
    """Stage increment of the J-weighted tracer density J*rho*q from the
    vertical flux-form transport of ``rq = rho*q``.

    ``mass_flux`` is the substep-integrated interface mass flux returned by
    the acoustic kernels (the exact flux that changed rho' this stage).
    The tracer flux is ``mass_flux * q_up`` with ``q = rq / rho`` taken from
    the upwind (donor) cell -- the flux-form counterpart of the first-order
    upwind scheme the dycore used before.  Boundary fluxes are zero, so the
    column integral of ``J * rq * dz`` is unchanged to round-off, and a
    uniform q stays uniform (the tracer change is q times the rho' change).
    Positivity holds when each cell's TOTAL stage-integrated outflow, the
    sum of the outward mass fluxes through BOTH its faces, does not exceed
    its starting air mass ``J * dz * rho_stage`` (per unit area) -- for a
    one-sided outflow, velocity CFL times rho_face / rho_cell <= 1, within
    a few percent of the former upwind form's bound for a hydrostatically
    stratified column (adjacent-layer density ratios ~1.0-1.1), but not
    identical to it; a diverging cell (outflow through both faces) needs
    the sum of the two face Courant numbers <= 1.  The donor q is frozen at
    its stage-start value while the substep fluxes accumulate (WRF/MPAS
    practice: scalars ride the time-averaged acoustic mass flux), so the
    bound is on the stage-integrated OUTflow vs the cell's starting air
    mass, not on the per-substep flux.

    ``rq``: (..., nlev, n_tr); ``rho_total``: (..., nlev);
    ``mass_flux``: (..., nlev+1) positive upward, levels indexed top to
    bottom; returns ``(F_q[bottom face] - F_q[top face]) / dz`` per level, no
    /J (the carried density already includes J) -- the same formula the
    model applies to J*rho' with the bare mass flux, so for a uniform q the
    tracer increment is exactly q times the J*rho' increment.
    """
    q = rq / rho_total[..., None]
    f = mass_flux[..., 1:-1]                           # interior interfaces
    pad = ((0, 0),) * (rq.ndim - 2)
    fq = jnp.pad(f[..., None] * _donor(q, f), (*pad, (1, 1), (0, 0)))
    return (fq[..., 1:, :] - fq[..., :-1, :]) / dz[:, None]


#: Tracer-tendency encoding a spectral-NH ``physics_fn`` must declare: its
#: ``tracers_hat`` tendency is d(J rho q)/dt (and its ``jrho_prime_hat``
#: tendency d(J rho')/dt).  A mixing-ratio tendency has the same shape, so
#: the encoding cannot be inferred -- it is an explicit attribute, checked
#: by :meth:`SpectralCompressibleEulerModel.step`.
TRACER_TENDENCY_ENCODING = "J_rho_q"
#: The legacy encoding :func:`mixing_ratio_physics_adapter` converts from
#: (q and unweighted rho' in, dq/dt and drho'/dt out).  An untagged legacy
#: function is accepted by the (explicit, opt-in) adapter too.
MIXING_RATIO_ENCODING = "mixing_ratio"


def tag_tracer_tendency_encoding(physics_fn):
    """Declare that ``physics_fn`` returns J-weighted tendencies
    (:data:`TRACER_TENDENCY_ENCODING`) and return the DECLARED callable.

    A plain Python function is tagged in place and returned.  Anything else
    (partial, bound method, callable instance, proxy) is wrapped in a plain
    forwarding function (``functools.wraps``, so the stateful-physics marker
    stays reachable through ``__wrapped__``) that carries the declaration --
    ``step()`` reads declarations only from plain functions, the one kind
    of callable whose own attribute storage cannot be redirected.  Use the
    RETURN value.  Physics written for mixing ratios must go through
    :func:`mixing_ratio_physics_adapter` instead."""
    import functools
    import types

    if type(physics_fn) is types.FunctionType:
        physics_fn.tracer_tendency_encoding = TRACER_TENDENCY_ENCODING
        return physics_fn

    @functools.wraps(physics_fn)
    def tagged(*args, **kwargs):
        return physics_fn(*args, **kwargs)
    tagged.tracer_tendency_encoding = TRACER_TENDENCY_ENCODING
    return tagged


def _physics_encoding_tag(physics_fn):
    """The encoding DECLARED on ``physics_fn`` itself, or None.

    Only a plain Python function (``types.FunctionType``, exact type) can
    carry a declaration, read from its own attribute storage through the
    built-in function ``__dict__`` descriptor -- no ``__getattr__`` /
    ``__getattribute__`` / ``__dict__``-property delegation and no inference
    through ``functools.partial`` / ``__wrapped__`` links: what a wrapper
    runs cannot be verified by introspection, so anything else must be
    (re-)declared with :func:`tag_tracer_tendency_encoding`, which wraps it
    in a plain function.  ``functools.wraps`` copies the attribute, i.e. a
    pass-through wrapper inherits its target's declaration by construction."""
    import types

    if type(physics_fn) is not types.FunctionType:
        return None
    local = types.FunctionType.__dict__["__dict__"].__get__(physics_fn)
    return local.get("tracer_tendency_encoding")


def _chain_encoding_tags(physics_fn):
    """Every encoding tag reachable from ``physics_fn`` through
    ``__wrapped__`` and ``functools.partial.func`` links (cycle-guarded) --
    used CONSERVATIVELY by :func:`mixing_ratio_physics_adapter` to refuse
    anything that may already return J-weighted tendencies.  Also follows
    bound methods' ``__func__`` and callable instances' type-resolved
    ``__call__``."""
    import functools
    import types

    queue, seen, tags, keep = [physics_fn], set(), set(), []
    while queue and len(seen) < 256:        # bounded: bound-method / method-
        fn = queue.pop(0)                    # wrapper __call__ chains mint new
        if fn is None or id(fn) in seen:     # objects at every lookup
            continue
        seen.add(id(fn))
        keep.append(fn)                      # keep ids alive while searching
        for tag in (getattr(fn, "tracer_tendency_encoding", None),
                    _physics_encoding_tag(fn)):
            if tag is not None:
                tags.add(tag)
        queue.append(getattr(fn, "__wrapped__", None))
        if issubclass(type(fn), functools.partial):
            # The STORED target (what partial.__call__ runs), immune to a
            # subclass shadowing ``.func``; plus the visible attribute.
            queue.append(functools.partial.func.__get__(fn))
            queue.append(getattr(fn, "func", None))
        # What actually runs for bound methods and callable instances.
        queue.append(getattr(fn, "__func__", None))
        if type(fn) is not types.FunctionType and not isinstance(
                fn, (types.MethodWrapperType, types.WrapperDescriptorType,
                     types.BuiltinFunctionType)):
            queue.append(getattr(type(fn), "__call__", None))
            try:                           # instance-bound call target
                queue.append(getattr(fn, "__call__", None))
            except Exception:              # noqa: BLE001 -- best effort
                pass
    return tags


def _require_physics_encoding(physics_fn) -> None:
    """Reject a ``physics_fn`` without, or with an incompatible, explicit
    tracer-tendency encoding tag."""
    if physics_fn is None:
        return
    tag = _physics_encoding_tag(physics_fn)
    if tag is None:
        raise ValueError(
            "spectral NH physics_fn has no tracer_tendency_encoding tag: "
            "tendencies must be d(J rho q)/dt, d(J rho')/dt -- declare it "
            "with tag_tracer_tendency_encoding(fn), or wrap physics written "
            "for mixing ratios (dq/dt) with mixing_ratio_physics_adapter(fn)")
    if tag != TRACER_TENDENCY_ENCODING:
        raise ValueError(
            f"spectral NH physics_fn tracer_tendency_encoding={tag!r} is "
            f"incompatible with {TRACER_TENDENCY_ENCODING!r}; wrap mixing-"
            "ratio physics with mixing_ratio_physics_adapter(fn)")


def mixing_ratio_physics_adapter(legacy_physics_fn):
    """Explicit opt-in wrapper for a ``physics_fn`` written for the former
    spectral-NH convention: it receives a state whose ``jrho_prime_hat`` SLOT
    holds the UNWEIGHTED rho' (Field name ``"rho_prime_hat"``) and whose
    ``tracers_hat`` are mixing ratios q (units ``kg/kg``), and returns
    ``drho'/dt`` (in the ``jrho_prime_hat`` slot) and ``dq/dt``.  The slot
    keeps the state's attribute name, so a callback written against the
    pre-#2682 attribute ``rho_prime_hat`` fails loudly (AttributeError) and
    must be renamed; the values it sees are unchanged.

    The wrapper builds that view from the J-weighted prognostics
    (rho' = (J rho')/J, q = (J rho q)/(J rho) on the Gaussian grid, analysed
    back to spectral; the view's q is therefore the spectral projection of
    the grid q), calls the legacy function, and converts its tendencies to
    the prognostic ones using the CURRENT rho and q:

        d(J rho')/dt  = J * drho'/dt
        d(J rho q)/dt = J * (rho * dq/dt + q * drho'/dt)

    Vorticity, divergence and theta' tendencies pass through unchanged; a
    ``(tendencies, diagnostics)`` tuple return is preserved.  NOTE: with
    ``fix_mass`` + ``anchor_mass_to_initial`` the anchored fixer removes any
    net dry-mass source (it anchors dry mass by design), while the
    corresponding ``J q drho'/dt`` tracer source stays: physics that
    changes the DRY mass must run with the anchor off.  The
    ``_requires_phys_state`` tag of a stateful legacy function is still
    found through ``__wrapped__`` (``functools.wraps``).  The wrapper is
    tagged :data:`TRACER_TENDENCY_ENCODING`; a function that already
    declares that encoding is refused (it would be converted twice).
    """
    import functools

    _tags = _chain_encoding_tags(legacy_physics_fn)
    _own = _physics_encoding_tag(legacy_physics_fn)
    if _own is not None:
        _tags.add(_own)
    if TRACER_TENDENCY_ENCODING in _tags:
        raise ValueError(
            "mixing_ratio_physics_adapter: the function (or something it "
            "wraps) declares J-weighted tendencies (tracer_tendency_encoding="
            f"{TRACER_TENDENCY_ENCODING!r}); do not adapt it")
    _other = _tags - {MIXING_RATIO_ENCODING}
    if _other:
        raise ValueError(
            f"mixing_ratio_physics_adapter: tracer_tendency_encoding "
            f"{sorted(_other)} (on the function or its wrapper chain) is not "
            f"the mixing-ratio convention ({MIXING_RATIO_ENCODING!r} or "
            "untagged) this adapter converts from")

    @functools.wraps(legacy_physics_fn)
    def physics_fn(state, grid, height_coord, terrain_metric):
        _require_tracer_density(state)      # decode only the current encoding
        J = terrain_metric.jacobian
        n_sh, nlev, n_tr = state.tracers_hat.data.shape
        theta_p = sh_synthesis_3d(grid, state.theta_prime_hat.data)
        rho_p = sh_synthesis_3d(grid, state.jrho_prime_hat.data) / J[..., None]
        _, rho = sanitize_theta_rho(height_coord.theta_ref + theta_p,
                                    height_coord.rho_ref + rho_p)
        rq = sh_synthesis_3d(
            grid, state.tracers_hat.data.reshape(n_sh, nlev * n_tr),
        ).reshape(grid.n_lat, grid.n_lon, nlev, n_tr) / J[..., None, None]
        q = rq / rho[..., None]
        view = state._replace(           # legacy encoding + metadata
            jrho_prime_hat=state.jrho_prime_hat.replace(
                data=sh_analysis_3d(grid, rho_p), name="rho_prime_hat"),
            tracers_hat=state.tracers_hat.replace(
                data=sh_analysis_3d(
                    grid, q.reshape(grid.n_lat, grid.n_lon, nlev * n_tr),
                ).reshape(n_sh, nlev, n_tr),
                name="tracers_hat", units="kg/kg"),
        )
        result = legacy_physics_fn(view, grid, height_coord, terrain_metric)
        is_tuple = (not isinstance(result, SpectralNHState)
                    and isinstance(result, tuple))
        tend = result[0] if is_tuple else result
        drho = sh_synthesis_3d(grid, tend.jrho_prime_hat.data)
        dq = sh_synthesis_3d(
            grid, tend.tracers_hat.data.reshape(n_sh, nlev * n_tr),
        ).reshape(grid.n_lat, grid.n_lon, nlev, n_tr)
        # Conservative conversion with the PROGNOSTIC density (J rho =
        # J rho_ref + J rho', exactly what compute_dry_mass integrates) in
        # BOTH product-rule terms; the sanitized rho only forms the q the
        # legacy code sees.  Where the raw density is not positive (a
        # column the sanitizer floors) q falls back to the sanitized ratio.
        rho_raw = height_coord.rho_ref + rho_p
        q_raw = jnp.where(rho_raw[..., None] > 0.0,
                          rq / jnp.where(rho_raw > 0.0, rho_raw, 1.0)[..., None],
                          q)
        d_jrq = J[..., None, None] * (rho_raw[..., None] * dq
                                      + q_raw * drho[..., None])
        tend = tend._replace(            # back to the J-weighted encoding
            jrho_prime_hat=tend.jrho_prime_hat.replace(
                data=sh_analysis_3d(grid, J[..., None] * drho),
                name=_JRHO_NAME, units="kg/m^3/s"),
            tracers_hat=tend.tracers_hat.replace(
                data=sh_analysis_3d(
                    grid, d_jrq.reshape(grid.n_lat, grid.n_lon, nlev * n_tr),
                ).reshape(n_sh, nlev, n_tr),
                name=_JRQ_NAME, units="kg/m^3/s"),
        )
        return (tend,) + tuple(result[1:]) if is_tuple else tend

    physics_fn.tracer_tendency_encoding = TRACER_TENDENCY_ENCODING
    return physics_fn


# =============================================================================
# Model class
# =============================================================================

def _pin_stage_terrain(slow_tendency_fn, phis_hat):
    """``phis_hat`` is static (#2704): SSP-RK stage combinations move it by
    ULPs, so every stage (and the physics it calls) sees the input terrain."""
    def pinned(s):
        return slow_tendency_fn(s._replace(phis_hat=phis_hat))
    return pinned


class SpectralCompressibleEulerModel:
    """Spectral non-hydrostatic compressible Euler model.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid with SH transform matrices.
    height_coord : HeightCoordinate
        Height-based vertical coordinate with reference state.
    terrain_metric : TerrainMetric
        Terrain metric (Jacobian, physical heights).
    config : SpectralNHConfig, optional
        Model configuration.
    """

    def __init__(
        self,
        grid: GaussianGrid,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
        config: SpectralNHConfig | None = None,
        *,
        allow_unsupported_backend: bool = False,
        legoesm_config=None,
    ):
        # The transforms set the working precision: fp64 coordinates on an
        # fp32 grid (create_gaussian_grid run_dtype) would mix dtypes in the
        # acoustic column solve.  Unchanged arrays when both are fp64.
        jacobian_dtype = terrain_metric.jacobian.dtype
        height_coord, terrain_metric = jax.tree.map(
            lambda x: x.astype(grid.Pnm.dtype) if isinstance(x, jax.Array)
            else x, (height_coord, terrain_metric))
        self.height_coord = height_coord
        self.terrain_metric = terrain_metric
        self.config = config or SpectralNHConfig()
        if (self._is_ws_rk3()
                and not self.config.substep_horizontal_acoustic):
            raise ValueError(
                "spectral NH: outer_integrator='ws_rk3' needs "
                "substep_horizontal_acoustic=True (the stage-held columns do not "
                "take the slow tendency).")
        if not self.config.sound_damping >= 0.0:
            raise ValueError(
                "spectral NH: sound_damping must be >= 0, got "
                f"{self.config.sound_damping}; a negative one feeds sound waves.")
        if (self.config.sound_damping > 0.0
                and not self.config.substep_horizontal_acoustic):
            raise ValueError(
                "spectral NH: sound_damping > 0 needs "
                "substep_horizontal_acoustic=True (the filter is part of the "
                "sound loop).")
        if has_terrain(terrain_metric) and height_coord.n_levels < 3:
            raise ValueError(
                "spectral NH terrain needs >= 3 levels (shared MPAS-A ground extrapolation)")
        if self.config.small_earth_factor != 1.0:
            factor = self.config.small_earth_factor
            grid = grid._replace(
                radius=constants.R_earth / factor,
                f=(grid.f * factor if self.config.rotating
                   else jnp.zeros_like(grid.f)),
            )
        elif not self.config.rotating:
            grid = grid._replace(f=jnp.zeros_like(grid.f))
        self._use_cpu_for_spectral = False
        self._cpu_device = None
        self._default_device = None

        if legoesm_config is not None:
            allow_unsupported_backend = bool(
                legoesm_config.get(
                    "atmosphere.spectral.allow_unsupported", False
                )
            )

        placement = place_spectral_grid(
            grid, allow_unsupported=allow_unsupported_backend
        )
        self.grid = placement.grid
        self._use_cpu_for_spectral = placement.use_cpu_for_spectral
        self._cpu_device = placement.cpu_device
        self._default_device = placement.default_device
        # iter-9: lazy fp64 dry-mass snapshot for anchor-to-initial.
        self._target_mass = None

        # State-truncation mask for the Orszag 2/3 rule (the band-limit
        # contract of the spectral SW / PE / tracer twins).  The slow
        # TENDENCIES are masked in ``spectral_nh_slow_tendencies``, which
        # FREEZES (does not remove) upper-third modes of the state: initial
        # content (e.g. the under-resolved TC3 warm bubble) and the
        # upper-band power the grid-space acoustic update and vertical
        # tracer transport put back every stage.  Those frozen modes are
        # neither advected, diffused nor given a horizontal pressure
        # gradient, yet the vertical acoustic columns keep acting on them.
        # Truncating the incoming state and every acoustic-update output
        # enforces the band-limit at every stage;
        # exact no-op for band-limited states, and the n=0 row (global
        # mass / tracer integrals) is never touched.
        self._dealias_state = None
        if self.config.dealiasing_fraction > 0.0:
            self._dealias_state = dealiasing_mask(
                self.grid, self.config.dealiasing_fraction,
            )
            # The terrain must lie in the same band: J = (H - z_s)/H weights
            # every mass prognostic, so off-band orography would let the
            # truncation imprint the terrain on a uniform tracer (1.2e-2 at
            # TC2a T21).  Grid-space check, so terrain the transform cannot
            # represent at all (n > n_max) is refused too.  Build orography
            # with :func:`band_limited_orography`.  Checked on the Jacobian
            # the solver consumes: max over points of |J - P(J)| / J (the
            # uniform-tracer error it would cause), tolerance max(1e-10,
            # 10 * eps of the coarser of J as given and the transforms); the fp64
            # projection's own round-off in z_s is <= 6.5e-13 relative
            # (TC1/TC2a, T21-T85).
            J = terrain_metric.jacobian
            if self._use_cpu_for_spectral:     # same device as self.grid
                J = jax.device_put(J, self._cpu_device)
            if jacobian_dtype not in (jnp.float32, jnp.float64):
                raise ValueError(
                    f"spectral NH terrain Jacobian must be float32/float64, "
                    f"got {jacobian_dtype}")
            if not bool(jnp.all(jnp.isfinite(J))):
                raise ValueError("spectral NH terrain Jacobian is not finite")
            _jmin = float(jnp.min(J))
            if not _jmin > 0.0:
                raise ValueError(
                    f"spectral NH terrain gives min J = {_jmin} (needs "
                    "z_s < H everywhere)")
            _off = float(jnp.max(jnp.abs(J - band_limited_orography(
                self.grid, J, self.config.dealiasing_fraction)) / J))
            _tol = max(1e-10, *(10.0 * float(jnp.finfo(x).eps)
                                for x in (jacobian_dtype, self.grid.Pnm.dtype)))
            if not _off <= _tol:
                raise ValueError(
                    "spectral NH terrain is not band-limited to the active "
                    f"band (dealiasing_fraction="
                    f"{self.config.dealiasing_fraction}): relative Jacobian "
                    f"error {_off:.3e} > {_tol:.1e}.  Build "
                    "z_s with band_limited_orography(grid, z_s, fraction).")

        if self.config.conserve_momentum:
            # Solid-body rotations about x, y and z, 1 m/s at their equators: vorticity
            # (n_sh, 3) and wind.  They span the wave number 1, each on a real number
            # of its own.  The planet turns about ``axis``.  In the working precision
            # of the model, on its device.
            g = self.grid
            axis, omega = planet_rotation(g.lon2d, g.lat2d, g.f)
            cos_lat = jnp.cos(g.lat2d)
            vor_hat = sh_analysis_3d(g, (2.0 / g.radius) * jnp.stack([
                cos_lat * jnp.cos(g.lon2d), cos_lat * jnp.sin(g.lon2d),
                jnp.sin(g.lat2d)], axis=-1)) * (g.ls == 1)[:, None]
            wind = uv_from_vordiv_3d(g, vor_hat, jnp.zeros_like(vor_hat))
            self._spins = (vor_hat, *(x / g.cos_lat[:, None, None] for x in wind))
            self._turn = tuple(jnp.sum(x * jnp.asarray(axis, g.Pnm.dtype), axis=-1, keepdims=True)
                               for x in self._spins)
            self._planet = omega * g.radius
            #: slope of the ground along that wind, None on level ground
            self._uphill = None
            if has_terrain(self.terrain_metric):
                self._uphill = sum(t[..., 0] * d[..., 0] for t, d in zip(
                    self._turn[1:], _terrain_gradient(g, self.terrain_metric)))
        # once, outside any trace: step() may run inside an outer jit or scan
        self._sound_substep_max = self._longest_sound_substep()

        # Warn if de-aliasing is off — the NH slow tendencies are
        # quadratic/cubic and alias without the Orszag 2/3 truncation.
        # This is the PRIMARY stabiliser (hyperdiff_coeff defaults to 0).
        if self.config.dealiasing_fraction == 0.0:
            import warnings
            warnings.warn(
                "dealiasing_fraction=0.0: spectral aliasing from the "
                "nonlinear NH tendencies is not suppressed (and "
                "hyperdiff_coeff defaults to 0.0). Set "
                "dealiasing_fraction=0.667 for production runs.",
                stacklevel=2,
            )

    def _longest_sound_substep(self) -> float:
        """Longest stable sound substep [s] with the filter.  Infinite without
        the filter or for traced grids.

        A wave of horizontal wavenumber K and, with explicit vertical
        acoustics, vertical wavenumber 2/dz is stable while
        ``x^2 + 2 d <= 4``: ``x^2 = (c_s dt_s)^2 (K^2 + 4/dz^2)`` and
        ``d = a c_s dt_s (K^2 width + 4/dz)`` (1 - d is the determinant of the
        substep's amplification).  Both directions act on the same wave, so
        their limits are not independent.  Semi-implicit: the density takes
        the horizontal divergence after the implicit column, so in a stiff
        column the bound on the horizontal ``x^2 + 2 d`` is 2, not 4."""
        cfg = self.config
        if not cfg.sound_damping > 0.0:
            return float("inf")
        hc = self.height_coord
        grid = (hc.theta_ref, hc.exner_ref, hc.dz, self.terrain_metric.jacobian)
        if any(isinstance(x, jax.core.Tracer) for x in grid):
            return float("inf")
        n_t, width = (float(x) for x in _filter_scales(self.grid, cfg))
        if n_t < 1:
            raise ValueError(
                "spectral NH: sound_damping > 0 needs a retained wavenumber "
                f"above 0; dealiasing_fraction={cfg.dealiasing_fraction} keeps none.")
        k2 = n_t * (n_t + 1.0) / float(self.grid.radius) ** 2
        c = np.asarray(reference_sound_speed(hc), dtype=np.float64)
        inv_dz = np.zeros_like(c)
        if not cfg.semi_implicit_acoustic:
            inv_dz = 1.0 / (np.asarray(hc.dz, dtype=np.float64)
                            * float(jnp.min(self.terrain_metric.jacobian)))
        a = c ** 2 * (k2 + 4.0 * inv_dz ** 2)               # x^2 = a dt_s^2
        b = 2.0 * cfg.sound_damping * c * (k2 * width + 4.0 * inv_dz)  # 2 d
        bound = 2.0 if cfg.semi_implicit_acoustic else 4.0
        return float(((np.sqrt(b ** 2 + 4.0 * bound * a) - b) / (2.0 * a)).min())

    def _check_sound_substep(self, dt) -> None:
        if isinstance(dt, jax.core.Tracer):          # as the MPAS core: unchecked
            return
        # every scheme's longest stage is at most dt
        dt_s = float(dt) / self.config.n_acoustic_substeps
        limit = self._sound_substep_max
        if dt_s > limit:
            raise ValueError(
                f"spectral NH sound substep: {dt_s:.4g} s is longer than "
                f"{limit:.4g} s, where the filtered sound loop amplifies sound "
                "waves. Raise n_acoustic_substeps or lower dt.")

    def reset_target_mass(self) -> None:
        """Clear the anchored mass target (iter-18; see iter-4 SW twin)."""
        self._target_mass = None

    def set_target_mass(self, target_mass) -> None:
        """Explicitly set the anchored mass target (iter-19)."""
        self._target_mass = target_mass

    def compute_dry_mass(self, state) -> jax.Array:
        """Global dry mass ``∫ (J · rho_ref + J rho') · dz · dA`` (fp64);
        ``jrho_prime_hat`` is the J-weighted J*rho'."""
        _require_tracer_density(state)
        jrho_p_grid = sh_synthesis_3d(self.grid, state.jrho_prime_hat.data)
        J = self.terrain_metric.jacobian                    # (n_lat, n_lon)
        dz = self.height_coord.dz                           # (nlev,)
        col_mass = jnp.sum(
            (J[..., None] * self.height_coord.rho_ref + jrho_p_grid)
            * dz[None, None, :], axis=-1,
        )                                                   # (n_lat, n_lon)
        acc = jnp.float64
        return jnp.sum(
            col_mass.astype(acc) * self.grid.grid_area.astype(acc),
        )

    def compute_tracer_mass(self, state) -> jax.Array:
        """Global tracer mass ``∫ (J rho q) · dz · dA`` per tracer (fp64).

        ``tracers_hat`` is the J-weighted tracer density J*rho*q, so this
        is the conserved budget quantity (e.g. total water = sum over q_v,
        q_c, q_r).
        """
        _require_tracer_density(state)
        n_sh, nlev, n_tr = state.tracers_hat.data.shape
        jrq = sh_synthesis_3d(
            self.grid, state.tracers_hat.data.reshape(n_sh, nlev * n_tr),
        ).reshape(self.grid.n_lat, self.grid.n_lon, nlev, n_tr)
        w = jnp.broadcast_to(self.height_coord.dz,
                             (self.grid.n_lat, self.grid.n_lon, nlev))
        acc = jnp.float64
        return jnp.einsum(
            "ijkt,ijk,ij->t", jrq.astype(acc), w.astype(acc),
            self.grid.grid_area.astype(acc),
        )

    def _apply_state_truncation(self, state):
        """Truncate the prognostic state to the de-aliased 2/3 band.

        Multiplies vor/div/w/theta'/J*rho' and the tracer densities by the
        0/1 dealiasing mask -- the SAME fields whose slow tendencies are
        masked in :func:`spectral_nh_slow_tendencies`.  ``phis_hat`` is
        static forcing and is never truncated.  No-op when
        ``dealiasing_fraction == 0``.
        """
        if self._dealias_state is None:
            return state
        m = self._dealias_state

        def _cut(f):
            return f.replace(data=f.data * m.reshape(
                (-1,) + (1,) * (f.data.ndim - 1)).astype(f.data.dtype))

        return state._replace(
            vor_hat=_cut(state.vor_hat),
            div_hat=_cut(state.div_hat),
            w_hat=_cut(state.w_hat),
            theta_prime_hat=_cut(state.theta_prime_hat),
            jrho_prime_hat=_cut(state.jrho_prime_hat),
            tracers_hat=_cut(state.tracers_hat),
        )

    def _apply_mass_fixer(self, state, target_mass=None):
        """Anchor ``∫ (J · rho_ref + J rho') · dz · dA`` to ``target_mass``
        (falls back to ``self._target_mass`` for the eager call sites).

        Additive correction (cubed-sphere / MPAS ``fix_mass_nonhydrostatic``
        convention): ``Δρ = (target − current) / (∫ J · dz · dA)``, applied
        as ``Δρ · analysis(J)`` on every level of ``jrho_prime_hat``.  Its
        global integral is exactly ``Δρ · ∫ J dz dA``; the physical rho'
        change is ``Δρ · P(J) / J``: uniform wherever P(J) = J, which the
        model enforces (to round-off) by refusing off-band terrain when
        ``dealiasing_fraction > 0``; with the band check off (fraction 0) a
        Jacobian outside the native SH span makes it vary as P(J)/J.
        With J·rho' prognostic the dry mass already closes to round-off
        without this opt-in fixer.

        Only rho' is corrected: the tracer DENSITY (tracer mass) is left
        untouched, so tracer mass stays conserved and the recovered mixing
        ratio q = (rho q) / rho is rescaled by rho / (rho + delta_rho)
        wherever the fixer applies a finite correction (rescaling rho*q with
        it would create or destroy tracer mass).
        """
        current_mass = self.compute_dry_mass(state)
        if target_mass is None:
            target_mass = self._target_mass
        J = self.terrain_metric.jacobian
        dz = self.height_coord.dz
        acc = jnp.float64
        area_acc = self.grid.grid_area.astype(acc)
        total_vol = jnp.sum(J.astype(acc) * area_acc) * jnp.sum(dz.astype(acc))
        delta_rho = (target_mass - current_mass) / total_vol
        jrho_hat = state.jrho_prime_hat.data
        j_hat = sh_analysis(self.grid, J.astype(acc))      # (n_sh,)
        jrho_hat_new = jrho_hat + (delta_rho * j_hat)[:, None].astype(
            jrho_hat.dtype)
        return state._replace(
            jrho_prime_hat=state.jrho_prime_hat.replace(data=jrho_hat_new),
        )

    def _build_se_functions(self, physics_fn=None, ledger=None):
        """Build slow tendency and acoustic update functions for split-explicit.

        ``physics_fn(state, grid, height_coord, terrain_metric)`` (optional)
        returns a :class:`SpectralNHState` of SPECTRAL tendencies; it is
        evaluated at every RK stage and passed to
        :func:`spectral_nh_slow_tendencies` as ``physics_tendency`` (so the
        Orszag de-aliasing mask applies to it too).  Same contract as the
        MPAS NH ``step(physics_fn=...)``, including the plain
        ``(tendencies, diagnostics)`` tuple return.  Only the ``vor_hat``,
        ``div_hat``, ``theta_prime_hat``, ``jrho_prime_hat`` and
        ``tracers_hat`` tendencies are applied; ``w_hat`` and ``phis_hat``
        of the returned state are not read.  Tendencies are for the
        PROGNOSTIC variables: ``jrho_prime_hat`` -> ``d(J rho')/dt`` and
        ``tracers_hat`` -> ``d(J rho q)/dt`` [kg/m^3/s] (for physics that
        leaves rho unchanged, ``J * rho * dq/dt``), not ``dq/dt``; the
        state it receives is J-weighted too.  The callable must declare
        this with ``tracer_tendency_encoding == TRACER_TENDENCY_ENCODING``
        (:func:`tag_tracer_tendency_encoding`; checked in :meth:`step`).
        Physics written for the former convention (q and unweighted rho'
        in, ``dq/dt`` out) is run through :func:`mixing_ratio_physics_adapter`.

        ``ledger`` (a dict of lists, or None): each RK stage appends the energy
        that left every cell (``"outflow"`` [W/m^3]) and what the physics brings
        (``"physics"``, :meth:`_physics_sources`), for :meth:`_close_budgets`.
        """
        parts = []              # of the stage in progress

        def slow_tendency_fn(s):
            phys = None
            if physics_fn is not None:
                _phys_result = physics_fn(
                    s, self.grid, self.height_coord, self.terrain_metric,
                )
                phys = (_phys_result[0] if type(_phys_result) is tuple
                        else _phys_result)
            if ledger is None:
                return spectral_nh_slow_tendencies(
                    s, self.grid, self.height_coord,
                    self.terrain_metric, self.config, phys)
            if phys is not None:
                ledger["physics"].append(self._physics_sources(s, phys))
            tendency, stage_parts = spectral_nh_slow_tendencies(
                s, self.grid, self.height_coord, self.terrain_metric,
                self.config, phys, return_energy_parts=True)
            parts[:] = [stage_parts]
            return tendency

        ws_rk3 = self._is_ws_rk3()

        def acoustic_update_fn(s, slow_tend, dt_s, n_sub, cfg, eval_state=None):
            # Convert acoustic variables from spectral to grid.  Theta_p
            # and rho_p share (n_sh, nlev); w_hat has (n_sh, nlev+1).
            # Concatenate all three along the trailing axis and run a
            # single ``sh_synthesis_3d`` — the 3D transform treats the
            # trailing axis as a passive batch, so different "level"
            # axes in different fields combine cleanly into one
            # ``segment_sum`` + IRFFT.  3 SH syntheses → 1.  Loop 179
            # extends Loop 97.
            n_sh_a, nlev_a = s.theta_prime_hat.data.shape
            s.w_hat.data.shape[-1]  # nlev + 1
            theta_rho_w_hat = jnp.concatenate(
                [s.theta_prime_hat.data, s.jrho_prime_hat.data, s.w_hat.data],
                axis=-1,
            )  # (n_sh, 2*nlev + (nlev+1))
            theta_rho_w_grid = sh_synthesis_3d(self.grid, theta_rho_w_hat)
            J = self.terrain_metric.jacobian
            theta_p_grid = theta_rho_w_grid[..., :nlev_a]
            # Prognostic is J*rho'; the acoustic solver works on rho'.
            rho_p_grid = theta_rho_w_grid[..., nlev_a:2 * nlev_a] / J[..., None]
            w_grid = theta_rho_w_grid[..., 2 * nlev_a:]
            terrain_projection = None
            if has_terrain(self.terrain_metric):
                uc, vc = uv_from_vordiv_3d(self.grid, s.vor_hat.data, s.div_hat.data)
                cos_lat = jnp.clip(self.grid.cos_lat[:, None, None], _COS_LAT_MIN, None)
                _, _, terrain_projection = _terrain_terms(
                    uc / cos_lat, vc / cos_lat, self.grid,
                    self.height_coord, self.terrain_metric)
                # z,w positive UPWARD; kinematic ground w = +u.grad(h).
                # Omega = 0 at top and ground; mass/tracers use that SAME flux.
                w_grid = w_grid.at[..., 0].set(0.0).at[..., -1].set(
                    terrain_projection[..., -1])

            # Run acoustic substeps in grid space
            acoustic_fn = (
                _acoustic_substeps_grid_semi_implicit
                if self.config.semi_implicit_acoustic
                else _acoustic_substeps_grid
            )
            # Water and transported mixing ratios: of the state the slow
            # tendency was evaluated at (ws_rk3 passes it; ssp_rk3 evaluates at
            # the input state), on that state's prognostic density, the same
            # rq / rho_stage the tracer flux uses below.  Held over the acoustic
            # loop: moisture in the EOS / PGF / buoyancy.  Transporting the
            # step's START mixing ratios in every ws_rk3 stage would be forward
            # Euler, which amplifies spectral advection.
            tr_hat = s.tracers_hat.data
            n_tr = tr_hat.shape[-1]
            ev = s if eval_state is None else eval_state
            rq = sh_synthesis_3d(
                self.grid, ev.tracers_hat.data.reshape(n_sh_a, nlev_a * n_tr),
            ).reshape(self.grid.n_lat, self.grid.n_lon, nlev_a, n_tr) / J[
                ..., None, None]                               # rho*q
            if eval_state is None:
                theta_p_ev, rho_p_ev = theta_p_grid, rho_p_grid
            else:
                ev_grid = sh_synthesis_3d(self.grid, jnp.concatenate(
                    [ev.theta_prime_hat.data, ev.jrho_prime_hat.data], axis=-1))
                theta_p_ev = ev_grid[..., :nlev_a]
                rho_p_ev = ev_grid[..., nlev_a:] / J[..., None]
            rho_raw = self.height_coord.rho_ref + rho_p_ev
            _, rho_floor = sanitize_theta_rho(
                self.height_coord.theta_ref + theta_p_ev, rho_raw,
            )
            rho_stage = jnp.where(rho_raw > 0.0, rho_raw, rho_floor)
            q_stage = (rq / rho_stage[..., None]) if n_tr > 0 else None
            vor_new, div_new = s.vor_hat.data, s.div_hat.data
            horizontal_flux = None
            slow = None
            if ws_rk3:                     # s is then the step's start state
                slow_grid = sh_synthesis_3d(self.grid, jnp.concatenate(
                    [slow_tend.w_hat.data, slow_tend.theta_prime_hat.data,
                     slow_tend.jrho_prime_hat.data], axis=-1))
                slow = (slow_tend.vor_hat.data, slow_tend.div_hat.data,
                        slow_grid[..., :nlev_a + 1],
                        slow_grid[..., nlev_a + 1:2 * nlev_a + 1],
                        slow_grid[..., 2 * nlev_a + 1:] / J[..., None])
            if self.config.substep_horizontal_acoustic:
                ((vor_new, div_new, w_new, theta_p_new),
                 (*horizontal_flux, mass_flux, heat_flux)) = _acoustic_substeps_full_split(
                    vor_new, div_new, w_grid, theta_p_grid, rho_p_grid,
                    dt_s, n_sub, self.grid, self.height_coord,
                    self.terrain_metric, self.config, water=q_stage, slow=slow)
                heat_flux = [heat_flux]
            else:
                (w_new, theta_p_new, _), mass_flux, *heat_flux = acoustic_fn(
                    w_grid, theta_p_grid, rho_p_grid,
                    dt_s, n_sub,
                    self.height_coord, self.terrain_metric, self.config,
                    return_mass_flux=True,
                    return_heat_flux=ledger is not None,
                    water=q_stage,
                    terrain_projection=terrain_projection,
                )
            if ledger is not None:
                ledger["outflow"].append(_stage_energy_outflow(
                    parts[0],
                    [dt_s * n_sub * x for x in parts[0][:2]]
                    if horizontal_flux is None else horizontal_flux,
                    mass_flux, *heat_flux, q_stage, self.height_coord.dz, self.grid,
                    self.terrain_metric, self.config,
                    dealiasing_mask(self.grid, self.config.dealiasing_fraction)
                    [:, None]) / (n_sub * dt_s))
            # J*rho' increment from the stage-integrated vertical mass flux
            # (positive upward, top-to-bottom index): bottom minus top over
            # dz, no /J (#2682).  The tracer increment below is the same
            # formula with the donor-cell q times that flux.
            jrho_incr = (
                mass_flux[..., 1:] - mass_flux[..., :-1]
            ) / self.height_coord.dz

            # Vertical tracer-mass transport with the SAME substep-integrated
            # mass flux that just moved rho' (Rule 0; WRF/MPAS practice).
            # q_up uses the stage's pre-acoustic PROGNOSTIC rho (the density
            # the carried J*rho*q is weighted with), so a uniform q gives a
            # tracer increment exactly q times the J*rho' increment; only
            # where that density is not positive does it fall back to the
            # sanitize_theta_rho floor the acoustic solver applies.
            jrq_incr = _tracer_vertical_flux_divergence(
                rq, rho_stage, mass_flux, self.height_coord.dz,
            )

            # Convert back to spectral via the same concat trick (theta',
            # the J*rho' increment, w and the tracer-density increments in
            # ONE SH analysis).  The mass prognostics are advanced by the
            # analysed increments, not re-analysed from the grid (#2682).
            theta_rho_w_new = jnp.concatenate(
                [theta_p_new, jrho_incr, w_new,
                 jrq_incr.reshape(self.grid.n_lat, self.grid.n_lon,
                                  nlev_a * n_tr)], axis=-1,
            )  # (n_lat, n_lon, 2*nlev + (nlev+1) + nlev*n_tr)
            theta_rho_w_new_hat = sh_analysis_3d(self.grid, theta_rho_w_new)
            theta_p_new_hat = theta_rho_w_new_hat[..., :nlev_a]
            rho_p_new_hat = (s.jrho_prime_hat.data
                             + theta_rho_w_new_hat[..., nlev_a:2 * nlev_a])
            w_new_hat = theta_rho_w_new_hat[..., 2 * nlev_a:3 * nlev_a + 1]
            tr_hat_new = tr_hat + theta_rho_w_new_hat[
                ..., 3 * nlev_a + 1:].reshape(n_sh_a, nlev_a, n_tr)
            if horizontal_flux is not None:
                # Air and tracers move on the SAME substep-integrated flux.
                rho_p_new_hat = rho_p_new_hat - _flux_divergence_hat(
                    self.grid, *horizontal_flux)
                if n_tr > 0:
                    tr_hat_new = tr_hat_new - _flux_divergence_hat(
                        self.grid, *((f[..., None] * q_stage).reshape(
                            self.grid.n_lat, self.grid.n_lon, nlev_a * n_tr)
                            for f in horizontal_flux),
                    ).reshape(n_sh_a, nlev_a, n_tr)
            if ws_rk3:
                # J*rho' and J*rho*q are rebuilt from the fluxes: their slow
                # part (sponge, diffusion, physics) is added here.
                rho_p_new_hat = rho_p_new_hat + n_sub * dt_s * slow_tend.jrho_prime_hat.data
                tr_hat_new = tr_hat_new + n_sub * dt_s * slow_tend.tracers_hat.data
            # The grid-space vertical update re-creates upper-band power in
            # w/theta'/J rho'/tracers; project back to the active band so
            # every stage (not only the step's end) stays band-limited.
            return self._apply_state_truncation(SpectralNHState(
                vor_hat=s.vor_hat.replace(data=vor_new),
                div_hat=s.div_hat.replace(data=div_new),
                w_hat=s.w_hat.replace(data=w_new_hat),
                theta_prime_hat=s.theta_prime_hat.replace(
                    data=theta_p_new_hat,
                ),
                jrho_prime_hat=s.jrho_prime_hat.replace(
                    data=rho_p_new_hat,
                ),
                phis_hat=s.phis_hat,
                tracers_hat=s.tracers_hat.replace(data=tr_hat_new),
            ))

        return slow_tendency_fn, acoustic_update_fn

    def _damp_w(self, state: SpectralNHState, dt, stored) -> SpectralNHState:
        """The w-only top sponge: ``w`` decays, its kinetic energy heats
        (:meth:`_band_limited_warming`).  ``stored``: the complex dtype
        ``w_hat`` is stored in; only what that wind loses heats."""
        cfg, hc = self.config, self.height_coord
        if not cfg.sponge_w_only or cfg.sponge_coeff <= 0.0:
            return state
        w_hat = state.w_hat.data.astype(stored)
        theta_hat = state.theta_prime_hat.data
        theta_p, jrho_p, w, jrho_q, _, _ = self._grid_fields(
            state._replace(w_hat=state.w_hat.replace(data=w_hat)))
        theta = hc.theta_ref + theta_p
        # c_v T_rho is the energy of the moist core; theta_rho / theta depends
        # on the water only
        jrho, T = self._thermal(theta_p, jrho_p, jrho_q)
        decay, dtheta = w_sponge_step(
            w.astype(w_hat.real.dtype), theta, T,
            w_sponge_rate(hc.z_half, hc.H, cfg.sponge_width, cfg.sponge_coeff),
            dt)
        return state._replace(
            w_hat=state.w_hat.replace(data=w_hat * decay),
            theta_prime_hat=state.theta_prime_hat.replace(
                data=theta_hat + self._band_limited_warming(
                    dtheta, theta, jrho * T)))

    def _band_limited_warming(self, dtheta, theta, jrho_T):
        """Spectral theta increment for the grid increment ``dtheta``: cut to the
        active band; what the cut drops of its energy comes back as a uniform
        warming of the level.  ``jrho_T`` = J rho T_rho before the warming."""
        dtheta_hat = sh_analysis_3d(self.grid, dtheta)
        if self._dealias_state is not None:
            dtheta_hat = dtheta_hat * self._dealias_state[:, None]
        kept = sh_synthesis_3d(self.grid, dtheta_hat)
        gamma = constants.c_pd / constants.c_vd      # T ~ theta^gamma
        heat = jrho_T * self.grid.grid_area[..., None]

        def warmed(x):
            return jnp.expm1(gamma * jnp.log1p(x / theta))
        uniform = 0.0
        for _ in range(3):      # Newton: round-off by the third step
            x = kept + uniform
            uniform = uniform + jnp.sum(
                heat * (warmed(dtheta) - warmed(x)), axis=(0, 1)) / jnp.sum(
                heat * gamma * (1.0 + warmed(x)) / (theta + x), axis=(0, 1))
        # P_0^0 = 1/sqrt(4 pi)
        return dtheta_hat.at[0].add(jnp.sqrt(4.0 * jnp.pi) * uniform)

    def _grid_fields(self, s):
        """``(theta', J rho', w, J rho q, u, v)`` on the grid; linear in ``s``."""
        theta_hat, tr_hat = s.theta_prime_hat.data, s.tracers_hat.data
        nlev = theta_hat.shape[-1]
        theta_p, jrho_p, w, jrho_q = jnp.split(sh_synthesis_3d(
            self.grid, jnp.concatenate(
                [theta_hat, s.jrho_prime_hat.data, s.w_hat.data,
                 tr_hat.reshape(tr_hat.shape[0], -1)], axis=-1)),
            [nlev, 2 * nlev, 3 * nlev + 1], axis=-1)
        cos_lat = self.grid.cos_lat[:, None, None]
        u, v = (x / cos_lat for x in uv_from_vordiv_3d(
            self.grid, s.vor_hat.data, s.div_hat.data))
        return theta_p, jrho_p, w, jrho_q.reshape(
            *theta_p.shape, tr_hat.shape[-1]), u, v

    def _thermal(self, theta_p, jrho_p, jrho_q):
        """``(J rho, T_rho)``: the energy of this core is
        ``J rho (c_v T_rho + K + g z)``, rho the total density."""
        hc, jac = self.height_coord, self.terrain_metric.jacobian[..., None]
        jrho = jac * hc.rho_ref + jrho_p
        pi_p, theta_rho, _ = _moist_acoustic_terms(
            jrho_p / jac, theta_p, hc.theta_ref + theta_p,
            jrho_q / jrho[..., None], hc, self.config)
        return jrho, theta_rho * (hc.exner_ref + pi_p)

    def _kinetic(self, jrho):
        """Kinetic energy [J] per column of a wind ``(vor_hat, u, v)`` on the layers
        ``jrho``; the first entry only rides along."""
        acc = conservation_accumulator(jrho)
        mass = (jrho * self.height_coord.dz * self.grid.grid_area[..., None]).astype(acc)
        return lambda wind: 0.5 * jnp.sum(mass * (
            wind[1].astype(acc) ** 2 + wind[2].astype(acc) ** 2), axis=-1)

    def _physics_sources(self, s, phys):
        """What the physics tendencies ``phys`` put into ``s``: energy into each
        cell [W/m^3 of ``dz dA``] and angular momentum over the radius into each
        column [N] (0 without ``conserve_momentum``).  The step applies no w
        tendency of theirs."""
        def totals(fields):
            theta_p, jrho_p, w, jrho_q, u, v = fields
            jrho, T = self._thermal(theta_p, jrho_p, jrho_q)
            energy = jrho * (constants.c_vd * T + _specific_kinetic(u, v, w)
                             + self.config.g * self.terrain_metric.z_full_3d)
            return energy, (column_angular_momentum(
                self._kinetic(jrho), (s.vor_hat.data, u, v), self._turn, self._planet)
                if self.config.conserve_momentum else jnp.zeros(()))

        rates = self._apply_state_truncation(phys._replace(
            w_hat=s.w_hat.replace(data=jnp.zeros_like(s.w_hat.data))))
        fields = self._grid_fields(s)
        return jax.jvp(totals, (fields,), (tuple(
            jnp.broadcast_to(x, f.shape).astype(f.dtype)
            for x, f in zip(self._grid_fields(rates), fields)),))[1]

    def _about(self, dvor_hat):
        """Rotation about x, y and z ``(nlev, 3)`` of a vorticity change that holds
        nothing else, about any axis and another one on each level."""
        modes = self._spins[0]
        return jnp.sum(jnp.real(jnp.conj(modes)[:, None] * dvor_hat[..., None]), axis=0
                       ) / jnp.sum(jnp.abs(modes) ** 2, axis=0)

    def _rotation_wind(self, dvor_hat):
        """Wind of such a change: what the storage rounded included."""
        about = self._about(dvor_hat)
        return [jnp.sum(x[..., None, :] * about, axis=-1) for x in self._spins[1:]]

    def _mountain_push(self, jrho_T, jrho):
        """``-int p_s dh dA`` along the rotation, per column [N]: the torque of the
        ground over the radius.  Surface pressure hydrostatic from the lowest full
        level, exact if isothermal."""
        p = constants.R_d * jrho_T[..., -1] / self.terrain_metric.jacobian
        p_s = p * jnp.exp(0.5 * self.config.g * jrho[..., -1] * self.height_coord.dz[-1] / p)
        return -(p_s * self._uphill * self.grid.grid_area).astype(conservation_accumulator(p))

    def _close_budgets(self, old, new, ledger, dt):
        """``new`` with the uniform rotation that closes the angular momentum about
        the planet's axis (``conserve_momentum``) and then the heat that closes every
        cell's total-energy budget (``conserve_energy``)::

            d(J rho (c_v T_rho + K + g z)) = dt sum_i b_i (power_i - outflow_i)

        The change is built from the transformed increments ``new - old``, so
        single precision keeps it.  The heating is cut to the active band level
        by level (:meth:`_band_limited_warming`), which keeps each level's sum;
        cell by cell it is off by the share of the heat that ``J rho T``, varying
        along the level, moves out of the band."""
        new = match_leaf_dtypes(new, old)       # as stored: rounding heats too
        cfg, cvd = self.config, constants.c_vd
        gamma = constants.c_pd / cvd
        theta_p, jrho_p, w, jrho_q, u, v = self._grid_fields(old)
        d_theta, d_jrho, d_w, d_jrho_q, d_u, d_v = self._grid_fields(
            jax.tree.map(jnp.subtract, new, old))
        theta = self.height_coord.theta_ref + theta_p
        jrho, T = self._thermal(theta_p, jrho_p, jrho_q)
        jrho_new = jrho + d_jrho

        def lightness(q):               # theta_rho / theta: of the water alone
            moist = moist_theta_factors(jnp.ones_like(theta), q, cfg.water_vapour_slot,
                                        cfg.condensate_slots, density="total")
            return 0.0 if moist is None else jnp.log(moist[1])

        water = (lightness((jrho_q + d_jrho_q) / jrho_new[..., None])
                 - lightness(jrho_q / jrho[..., None]))
        # internal energy ~ (J rho theta_rho)^gamma
        grown = jnp.expm1(gamma * (jnp.log1p(d_jrho / jrho)
                                   + jnp.log1p(d_theta / theta) + water))
        jrho_T = jrho * T * (1.0 + grown)

        weights = STAGE_WEIGHTS[cfg.outer_integrator.lower()]

        def over_stages(x):
            return sum(b * p for b, p in zip(weights, x, strict=True) if b)

        if cfg.conserve_momentum:
            hat = new.vor_hat.data
            missing = -(column_angular_momentum(
                self._kinetic(d_jrho), (hat, u, v), self._turn, self._planet)
                + column_angular_momentum(
                    self._kinetic(jrho_new), (hat, d_u, d_v), self._turn, 0.0))
            if self._uphill is not None:
                jrho_ref = self.terrain_metric.jacobian[..., None] * self.height_coord.rho_ref
                rest = (jrho_ref * self.height_coord.theta_ref * self.height_coord.exner_ref,
                        jrho_ref)
                missing = missing + dt * (0.5 * (
                    self._mountain_push(jrho * T, jrho)
                    + self._mountain_push(jrho_T, jrho_new))
                    # a pressure that depends on height alone turns nothing
                    - self._mountain_push(*rest))
            if ledger["physics"]:
                missing = missing + dt * over_stages([torque for _, torque in ledger["physics"]])
            acc = conservation_accumulator(jrho)
            kept = return_angular_momentum(
                self._kinetic(jrho_new), (hat.astype(jnp.result_type(hat, acc)), u, v),
                self._turn, missing)[0]
            if kept.dtype != hat.dtype:
                # The rotation of one step is below half the last digit of a single
                # precision wind: what the storage drops of a level goes to the next,
                # from the ground to the thin top layer.  Lost is what the top layer
                # drops: at most half the last digit of each of its coefficients times
                # the momentum of that rotation.  About the pole 1e-6 m/s times 3e-3 on
                # the gate's 20 levels (measured 2e-9 in 20 steps).
                mode, *spin = self._turn
                axis = self._about(mode)[0]
                # momentum of each level per unit rotation about x, y and z
                response = jnp.sum((jrho_new[..., None] * sum(
                    a[..., None] * b[..., None, :] for a, b in zip(spin, self._spins[1:]))
                    * self.grid.grid_area[..., None, None]).astype(acc), axis=(0, 1)
                    ) * self.height_coord.dz[:, None]

                def store(dropped, level):          # ``dropped``: momentum
                    x, response = level
                    x = x + dropped / jnp.sum(response * axis) * mode[:, 0]
                    stored = x.astype(hat.dtype)
                    return jnp.sum(response * self._about((x - stored)[:, None])[0]), stored
                kept = jax.lax.scan(store, jnp.zeros((), response.dtype),
                                    (kept.T, response), reverse=True)[1].T
            new = new._replace(vor_hat=new.vor_hat.replace(data=kept))
            d_u, d_v = (d + x for d, x in zip((d_u, d_v), self._rotation_wind(kept - hat)))
            if self._uphill is not None:        # the air at the ground follows it
                w_hat = new.w_hat.data
                new = _with_ground_w(new, self.grid, self.height_coord,
                                     self.terrain_metric, self._dealias_state)
                d_w = d_w.at[..., -1:].add(sh_synthesis_3d(
                    self.grid, new.w_hat.data[:, -1:] - w_hat[:, -1:]))
        if not cfg.conserve_energy:
            return new
        d_kinetic = (u * d_u + v * d_v + 0.5 * (d_u ** 2 + d_v ** 2) + sum(
            0.25 * (2.0 * a + b) * b for a, b in (
                (w[..., :-1], d_w[..., :-1]), (w[..., 1:], d_w[..., 1:]))))
        gained = (jrho_new * d_kinetic + cvd * jrho * T * grown + d_jrho * (
            _specific_kinetic(u, v, w) + cfg.g * self.terrain_metric.z_full_3d))

        heat = -gained - dt * over_stages(ledger["outflow"])
        if ledger["physics"]:
            heat = heat + dt * over_stages([power for power, _ in ledger["physics"]])
        # What the band cannot hold is truncation of the height-weighted mass
        # increments, not heat: cut it before it is divided by the mass.
        heat_hat = sh_analysis_3d(self.grid, heat)
        if self._dealias_state is not None:
            heat_hat = heat_hat * self._dealias_state[:, None]
        theta_now = theta + d_theta
        warm = theta_now * jnp.expm1(jnp.log1p(
            sh_synthesis_3d(self.grid, heat_hat) / (cvd * jrho_T)) / gamma)
        hat = new.theta_prime_hat.data
        return new._replace(theta_prime_hat=new.theta_prime_hat.replace(
            data=(hat + self._band_limited_warming(warm, theta_now, jrho_T))
            .astype(hat.dtype)))
    def _is_ws_rk3(self) -> bool:
        return self.config.outer_integrator.lower() == "ws_rk3"   # as the dispatcher

    def _se_config(self) -> SplitExplicitConfig:
        return SplitExplicitConfig(
            n_substeps=self.config.n_acoustic_substeps,
            outer_integrator=self.config.outer_integrator,
            slow_in_acoustic=self._is_ws_rk3(),
        )

    def _se_hooks(self) -> TracerMassHooks | None:
        """ws_rk3 only: hand the slow tendency's evaluation state to the
        acoustic update (``split_explicit``'s hook for transport inside the
        loop).  The update already carries the tracers, so nothing is redone
        after it, and ws_rk3 has no blends that would use the other callbacks."""
        if not self._is_ws_rk3():
            return None
        return TracerMassHooks(
            density=None, tracers=None, with_tracers=None,
            finish_stage=lambda base, ev, state_slow, out, slow, dt_eff: out,
            acoustic_eval_state=True)

    def step(self, state: SpectralNHState, dt: float,
             physics_fn=None) -> SpectralNHState:
        """Outer wrapper: snapshots dry mass on first call when
        ``anchor_mass_to_initial`` is on (fp64, outside JIT).

        ``physics_fn`` (optional, static under JIT): see
        :meth:`_build_se_functions`.  ``None`` = dynamics only.
        """
        # No PhysicsState carry is threaded here — refuse a stateful
        # physics_fn rather than silently reseeding it every step.
        refuse_unthreaded_stateful_physics(
            physics_fn, None, where="spectral NH step()")
        _require_physics_encoding(physics_fn)
        _require_tracer_density(state)
        self._check_sound_substep(dt)
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and self._target_mass is None):
            self._target_mass = self.compute_dry_mass(state)
        # fp64 coordinates promote an fp32 state inside the step
        return match_leaf_dtypes(
            self._step_jit(state, dt, physics_fn), state)

    def _dynamics(self, start, dt, physics_fn=None, target_mass=None):
        """One step: split-explicit RK3, the top sponge, the ground w, the dry-mass
        anchor (``target_mass``, None = off), the momentum and energy closures.

        2/3-rule STATE truncation (see __init__) of the incoming state (IC /
        restart upper band) first; the stages then stay in the band (masked slow
        tendencies, truncated acoustic update), so the returned state is
        band-limited.  n=0 is kept: masses unchanged.  What the truncation takes
        is in the budget too."""
        state = self._apply_state_truncation(start)
        ledger = ({"outflow": [], "physics": []}
                  if self.config.conserve_energy or self.config.conserve_momentum else None)
        slow_tendency_fn, acoustic_update_fn = self._build_se_functions(
            physics_fn, ledger)
        slow_tendency_fn = _pin_stage_terrain(slow_tendency_fn, state.phis_hat)
        # static terrain (#2704): the SSP-RK stage combinations move phis_hat by
        # ULPs; the step returns the input bytes
        new = split_explicit_step(
            state, slow_tendency_fn, acoustic_update_fn, dt,
            self._se_config(), self._se_hooks(),
        )._replace(phis_hat=state.phis_hat)
        new = _with_ground_w(
            self._damp_w(new, dt, state.w_hat.data.dtype), self.grid,
            self.height_coord, self.terrain_metric, self._dealias_state)
        if target_mass is not None:
            new = self._apply_mass_fixer(new, target_mass)
        return new if ledger is None else self._close_budgets(start, new, ledger, dt)

    @partial(jax.jit, static_argnums=(0, 3))
    def _step_jit(self, state: SpectralNHState, dt: float,
                  physics_fn=None) -> SpectralNHState:
        """Advance one time step using split-explicit RK3.

        Slow tendencies use spectral horizontal operators.
        Acoustic substeps run in grid space; by default they also step the
        horizontal pressure force and mass divergence.
        """
        # iter-9: anchored dry-mass fixer.  ``_target_mass`` is None
        # when disabled OR before the first ``step()`` call (snapshot
        # happens in the Python wrapper).  When set, it's a fp64 scalar
        # that JIT captures as a closure constant.
        target = (self._target_mass if self.config.fix_mass
                  and self.config.anchor_mass_to_initial else None)
        # The truncation mask lives with self.grid, on the execution device.
        if self._use_cpu_for_spectral:
            state_new = jax.device_put(self._dynamics(
                jax.device_put(state, self._cpu_device), dt, physics_fn, target),
                self._default_device)
        else:
            state_new = self._dynamics(state, dt, physics_fn, target)

        return state_new

    @partial(jax.jit, static_argnums=(0,))
    def _step_on_cpu(self, state: SpectralNHState, dt: float,
                     target_mass=None) -> SpectralNHState:
        """Step without device transfers (for batched CPU integration on Metal).

        Applies the same anchored-mass fixer as :meth:`_step_jit` — the
        batched path previously skipped it entirely, so long batched-Metal
        integrations silently ran unanchored (codex 2026-07-12).
        ``target_mass`` is a TRACED argument (codex round 2): reading
        ``self._target_mass`` here would freeze the first target into the
        compiled closure, ignoring a later ``set_target_mass``.
        ``_integrate_on_cpu`` takes the snapshot before the loop.
        """
        if not (self.config.fix_mass and self.config.anchor_mass_to_initial):
            target_mass = None
        return match_leaf_dtypes(
            self._dynamics(state, dt, None, target_mass), state)

    def integrate(
        self,
        state: SpectralNHState,
        duration: float,
        dt: float,
        save_every: int = 1,
    ) -> tuple[SpectralNHState, list]:
        """Integrate forward for a given duration (Python loop).

        On Metal, batches CPU transfers: transfer state to CPU once,
        run all steps on CPU, then transfer results back to Metal.
        This avoids per-step CPU↔Metal round-trips.
        """
        n_steps = int(duration / dt)

        if self._use_cpu_for_spectral:
            return self._integrate_on_cpu(state, n_steps, dt, save_every)

        trajectory = [state]
        for i in range(n_steps):
            state = self.step(state, dt)
            if (i + 1) % save_every == 0:
                trajectory.append(state)
        return state, trajectory

    def _integrate_on_cpu(self, state, n_steps, dt, save_every):
        """Batch integration on CPU: transfer once, not per step."""
        self._check_sound_substep(dt)
        state_cpu = jax.device_put(state, self._cpu_device)
        trajectory_cpu = [state_cpu]

        # Anchored-mass snapshot (mirrors step(); the batched path calls
        # _step_on_cpu directly, so the snapshot must happen here or the
        # fixer never engages).  Taken BEFORE tracing so the jitted step
        # sees a non-None target on its first trace.
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and self._target_mass is None):
            self._target_mass = self.compute_dry_mass(state_cpu)

        for i in range(n_steps):
            state_cpu = self._step_on_cpu(state_cpu, dt, self._target_mass)
            if (i + 1) % save_every == 0:
                trajectory_cpu.append(state_cpu)

        # Transfer back to Metal
        state_out = jax.device_put(state_cpu, self._default_device)
        trajectory_out = [
            jax.device_put(s, self._default_device) for s in trajectory_cpu
        ]
        return state_out, trajectory_out


# =============================================================================
# Initialization helpers
# =============================================================================

def band_limited_orography(grid: GaussianGrid, z_s: jax.Array,
                           dealiasing_fraction: float) -> jax.Array:
    """Project grid orography onto the model's ACTIVE spectral band.

    The model truncates its prognostic state to the Orszag band
    ``n <= floor(dealiasing_fraction * n_max)`` after every step
    (:meth:`SpectralCompressibleEulerModel._apply_state_truncation`).  The
    terrain enters through ``J = (H - z_s)/H`` (linear in ``z_s``), which
    weights every mass prognostic (``J rho'``, ``J rho q``); an orography
    with power above the band would make ``J * rho_ref * q0`` (a uniform
    tracer) not band-limited, so the state truncation would imprint the
    terrain on the recovered mixing ratio.  Truncating ``z_s`` to the same
    band keeps ``J``, ``phis`` and the J-weighted prognostics consistent
    (standard spectral-model practice: orography at model resolution).
    ``dealiasing_fraction <= 0`` (no state truncation) returns ``z_s``
    unchanged (the former terrain of that configuration).
    """
    if dealiasing_fraction <= 0.0:
        return z_s
    mask = dealiasing_mask(grid, dealiasing_fraction)
    z_hat = sh_analysis(grid, z_s.astype(jnp.float64)) * mask
    return sh_synthesis(grid, z_hat)


def dcmip25_tc1_init_spectral(
    grid: GaussianGrid,
    n_levels: int = 88,
    params: dict | None = None,
    dealiasing_fraction: float = SpectralNHConfig._field_defaults["dealiasing_fraction"],
) -> tuple['SpectralNHState', HeightCoordinate, 'TerrainMetric']:
    """Initialize DCMIP-2025 TC1 (gravity waves) on Gaussian grid.

    Evaluates the TC1 initial condition (piecewise lapse rate, uniform
    horizontal wind u=u0*cos(lat), Schaer mountain topography) on the
    Gaussian grid, then transforms to spectral space.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid with SH transform matrices.
    n_levels : int
        Number of vertical levels.
    params : dict, optional
        Override default parameters (see dcmip2025.test_case_1.TC1_PARAMS).
    dealiasing_fraction : float
        Active spectral band of the model the state is built for; the
        orography is truncated to it (:func:`band_limited_orography`).
        Must equal the model's ``SpectralNHConfig.dealiasing_fraction``.

    Returns
    -------
    state : SpectralNHState
        Initial state in spectral space.
    height_coord : HeightCoordinate
        Vertical coordinate with reference state.
    terrain_metric : TerrainMetric
        Terrain metric on Gaussian grid.
    """

    p = {**TC1_PARAMS, **(params or {})}

    # Reference state with piecewise lapse rate
    theta_fn = piecewise_lapse_theta_ref(
        T_s=p["T_s"],
        lapse_tropo=p["lapse_tropo"],
        lapse_strato=p["lapse_strato"],
        z_tropopause=p["z_tropopause"],
    )

    # Vertical coordinate
    height_coord = create_height_coordinate(n_levels, p["H"], theta_fn)

    # --- Topography on Gaussian grid ---
    # Schaer mountain: z_s = h0 * exp(-(d/halfwidth)^2)
    lat_2d = grid.lat[:, None] * jnp.ones(grid.n_lon)[None, :]  # (n_lat, n_lon)
    lon_2d = grid.lon2d
    lat0 = p["mountain_lat"]
    lon0 = p["mountain_lon"]
    h0 = p["mountain_height"]
    halfwidth = p["mountain_halfwidth"]

    dlat = lat_2d - lat0
    dlon = lon_2d - lon0
    a_hav = (
        jnp.sin(dlat / 2) ** 2
        + jnp.cos(lat_2d) * jnp.cos(lat0) * jnp.sin(dlon / 2) ** 2
    )
    angular_dist = 2.0 * jnp.arcsin(jnp.sqrt(jnp.clip(a_hav, 0.0, 1.0)))
    dist = angular_dist * grid.radius
    z_s = h0 * jnp.exp(-(dist / halfwidth) ** 2)
    # Orography at the model's active band (see band_limited_orography);
    # ``dealiasing_fraction`` must equal the model config's.
    z_s = band_limited_orography(grid, z_s, dealiasing_fraction)

    # Terrain metric
    terrain_metric = compute_terrain_metric(z_s, height_coord)

    # --- Initial conditions on Gaussian grid ---
    n_lat = grid.n_lat
    n_lon = grid.n_lon
    nlev = n_levels

    # Horizontal wind: u = u0 * cos(lat), v = 0
    u0 = p["u0"]
    u_grid = jnp.ones((n_lat, n_lon, nlev), dtype=jnp.float64) * (
        u0 * jnp.cos(grid.lat)
    )[:, None, None]
    v_grid = jnp.zeros((n_lat, n_lon, nlev), dtype=jnp.float64)

    # Transform u,v to spectral vorticity/divergence
    a_rad = grid.radius
    im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype) / a_rad
    one_over_a = 1.0 / a_rad

    cos_lat_3d = grid.cos_lat[:, None, None]
    u_cos = u_grid * cos_lat_3d
    v_cos = v_grid * cos_lat_3d

    vor_hat = (
        im_over_a[:, None] * sh_analysis_oc2_3d(grid, v_cos)
        + one_over_a * sh_analysis_dmu_3d(grid, u_cos)
    )
    div_hat = (
        im_over_a[:, None] * sh_analysis_oc2_3d(grid, u_cos)
        - one_over_a * sh_analysis_dmu_3d(grid, v_cos)
    )

    # Physical-height resting atmosphere, encoded against the SAME 1-D
    # reference as every model state. Shared MPAS base-state integration.
    n_sh = grid.n_sh
    w_hat = jnp.zeros((n_sh, nlev + 1), dtype=jnp.complex128)
    rest = nh_rest_state_spectral(
        grid, height_coord, terrain_metric=terrain_metric, theta_ref_fn=theta_fn)
    theta_p_hat = rest.theta_prime_hat.data
    rho_p_hat = rest.jrho_prime_hat.data

    # Surface geopotential
    phis_grid = constants.g * z_s
    phis_hat = sh_analysis(grid, phis_grid.astype(jnp.float64))

    # No tracers for dry dynamics
    tracers_hat = jnp.zeros((n_sh, nlev, 1), dtype=jnp.complex128)

    dims_3d = ("spectral", "level")
    dims_w = ("spectral", "level_half")
    dims_2d = ("spectral",)
    dims_tr = ("spectral", "level", "tracer")

    state = SpectralNHState(
        vor_hat=Field(data=vor_hat, name="vor_hat", dims=dims_3d, units="1/s"),
        div_hat=Field(data=div_hat, name="div_hat", dims=dims_3d, units="1/s"),
        w_hat=Field(data=w_hat, name="w_hat", dims=dims_w, units="m/s"),
        theta_prime_hat=Field(
            data=theta_p_hat, name="theta_prime_hat", dims=dims_3d, units="K",
        ),
        jrho_prime_hat=Field(
            data=rho_p_hat, name=_JRHO_NAME, dims=dims_3d, units="kg/m^3",
        ),
        phis_hat=Field(data=phis_hat, name="phis_hat", dims=dims_2d, units="m^2/s^2"),
        tracers_hat=Field(
            data=tracers_hat, name=_JRQ_NAME, dims=dims_tr, units="kg/m^3",
        ),
    )

    state = _with_ground_w(state, grid, height_coord, terrain_metric,
                           dealiasing_mask(grid, dealiasing_fraction))
    return state, height_coord, terrain_metric


def nh_rest_state_spectral(
    grid: GaussianGrid,
    height_coord: HeightCoordinate,
    n_tracers: int = 0,
    *, terrain_metric: TerrainMetric | None = None, theta_ref_fn=None,
) -> SpectralNHState:
    """Create a rest-state initial condition in spectral space.

    Wind is zero. With terrain, use the shared MPAS physical-height base
    state, encoded as theta-theta0 and J*(rho-rho0) against the existing
    one-dimensional reference. theta_ref_fn must be the coordinate's profile.
    Flat terrain retains the original exactly-zero perturbations.
    """
    nlev = len(height_coord.z_full)
    n_sh = grid.n_sh

    dims_3d = ("spectral", "level")
    dims_w = ("spectral", "level_half")
    dims_2d = ("spectral",)
    dims_tr = ("spectral", "level", "tracer")

    vor_hat = jnp.zeros((n_sh, nlev), dtype=jnp.complex128)
    div_hat = jnp.zeros((n_sh, nlev), dtype=jnp.complex128)
    w_hat = jnp.zeros((n_sh, nlev + 1), dtype=jnp.complex128)
    theta_p_hat = jnp.zeros((n_sh, nlev), dtype=jnp.complex128)
    rho_p_hat = jnp.zeros((n_sh, nlev), dtype=jnp.complex128)
    phis_hat = jnp.zeros(n_sh, dtype=jnp.complex128)
    tracers_hat = jnp.zeros((n_sh, nlev, max(n_tracers, 1)), dtype=jnp.complex128)
    if terrain_metric is not None and has_terrain(terrain_metric):
        base = compute_base_state_3d(height_coord, terrain_metric, theta_ref_fn)
        theta_p_hat = sh_analysis_3d(grid, base.theta - height_coord.theta_ref)
        rho_p_hat = sh_analysis_3d(
            grid, terrain_metric.jacobian[..., None] * (base.rho - height_coord.rho_ref))
        phis_hat = sh_analysis(grid, constants.g * terrain_metric.z_s)

    state = SpectralNHState(
        vor_hat=Field(data=vor_hat, name="vor_hat", dims=dims_3d, units="1/s"),
        div_hat=Field(data=div_hat, name="div_hat", dims=dims_3d, units="1/s"),
        w_hat=Field(data=w_hat, name="w_hat", dims=dims_w, units="m/s"),
        theta_prime_hat=Field(
            data=theta_p_hat, name="theta_prime_hat", dims=dims_3d, units="K",
        ),
        jrho_prime_hat=Field(
            data=rho_p_hat, name=_JRHO_NAME, dims=dims_3d, units="kg/m^3",
        ),
        phis_hat=Field(data=phis_hat, name="phis_hat", dims=dims_2d, units="m^2/s^2"),
        tracers_hat=Field(
            data=tracers_hat, name=_JRQ_NAME, dims=dims_tr, units="kg/m^3",
        ),
    )
    return state


def legoesm_tc2_init_spectral(
    grid: GaussianGrid,
    n_levels: int = 48,
    subcase: str = "a",
    params: dict | None = None,
    dealiasing_fraction: float = SpectralNHConfig._field_defaults["dealiasing_fraction"],
) -> tuple['SpectralNHState', HeightCoordinate, 'TerrainMetric']:
    """Our own mountain flow on the Gaussian grid (not the published DCMIP-2025
    case, whose values are ``DCMIP2025_GAP_FLOW_PARAMS``).

    Isothermal atmosphere with solid-body rotation and mountain topography
    on a small Earth (radius/20). Transforms to spectral space.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid (used for n_max only; a small-Earth grid is created).
    n_levels : int
        Number of vertical levels.
    subcase : str
        "a" for gap flow, "b" for vortex shedding.
    params : dict, optional
        Override default parameters.
    dealiasing_fraction : float
        Active spectral band of the model the state is built for; the
        orography is truncated to it (:func:`band_limited_orography`).
        Must equal the model's ``SpectralNHConfig.dealiasing_fraction``.
    """

    p = {**LEGOESM_TC2_PARAMS, **(params or {})}
    factor = p["small_earth_factor"]
    # The rotation rate MUST be scaled the same way as on the cube and MPAS
    # (Omega*X preserves the Rossby number on a radius/X planet, which is the
    # DCMIP-2025 small-planet convention).  This call previously omitted
    # ``omega`` entirely, so the spectral arm silently ran at Omega while the
    # cube arm ran at Omega*20 for the SAME case — a 20x cross-grid confound
    # that invalidated any spectral-vs-cube comparison (codex r2 P1).
    small_grid = create_gaussian_grid(
        grid.n_max, radius=constants.R_earth / factor,
        omega=(constants.Omega * factor
               if p.get("rotating", True) else 0.0))

    theta_fn = isothermal_theta_ref(T0=p["T0"])
    height_coord = create_height_coordinate(n_levels, p["H"], theta_fn)

    n_lat, n_lon = small_grid.n_lat, small_grid.n_lon
    lat_2d = small_grid.lat[:, None] * jnp.ones(n_lon)[None, :]
    lon_2d = small_grid.lon2d

    if subcase == "a":
        dlon = jnp.mod(lon_2d - p["chain_lon"] + jnp.pi, 2 * jnp.pi) - jnp.pi
        x_dist = dlon * small_grid.radius * jnp.cos(lat_2d)
        y_dist = (lat_2d - p["gap_lat"]) * small_grid.radius
        z_s = (p["chain_h0"]
               * jnp.exp(-(x_dist / p["chain_halfwidth_lon"]) ** 2)
               * jnp.exp(-(y_dist / p["chain_halfwidth_lat"]) ** 4)
               * (1.0 - jnp.exp(-(y_dist / p["gap_halfwidth"]) ** 2)))
    elif subcase == "b":
        dlat = lat_2d - p["mountain_lat"]
        dlon = lon_2d - p["mountain_lon"]
        a_hav = (jnp.sin(dlat / 2) ** 2
                 + jnp.cos(lat_2d) * jnp.cos(p["mountain_lat"])
                 * jnp.sin(dlon / 2) ** 2)
        dist = 2.0 * jnp.arcsin(jnp.sqrt(jnp.clip(a_hav, 0.0, 1.0))) * small_grid.radius
        z_s = p["mountain_h0"] * jnp.exp(-(dist / p["mountain_d"]) ** 2)
    else:
        raise ValueError(f"Unknown subcase: {subcase!r}")
    # Orography at the model's active band (see band_limited_orography);
    # ``dealiasing_fraction`` must equal the model config's.
    z_s = band_limited_orography(small_grid, z_s, dealiasing_fraction)

    terrain_metric = compute_terrain_metric(z_s, height_coord)

    nlev = n_levels
    u0 = p["u0"]
    u_grid = (jnp.ones((n_lat, n_lon, nlev), dtype=jnp.float64)
              * (u0 * jnp.cos(small_grid.lat))[:, None, None])
    v_grid = jnp.zeros((n_lat, n_lon, nlev), dtype=jnp.float64)

    a_rad = small_grid.radius
    im_over_a = 1j * small_grid.ms.astype(grid.Pnm.dtype) / a_rad
    one_over_a = 1.0 / a_rad
    cos_lat_3d = small_grid.cos_lat[:, None, None]
    u_cos = u_grid * cos_lat_3d
    v_cos = v_grid * cos_lat_3d

    vor_hat = (im_over_a[:, None] * sh_analysis_oc2_3d(small_grid, v_cos)
               + one_over_a * sh_analysis_dmu_3d(small_grid, u_cos))
    div_hat = (im_over_a[:, None] * sh_analysis_oc2_3d(small_grid, u_cos)
               - one_over_a * sh_analysis_dmu_3d(small_grid, v_cos))

    n_sh = small_grid.n_sh
    w_hat = jnp.zeros((n_sh, nlev + 1), dtype=jnp.complex128)
    rest = nh_rest_state_spectral(
        small_grid, height_coord, terrain_metric=terrain_metric, theta_ref_fn=theta_fn)
    theta_p_hat = rest.theta_prime_hat.data
    rho_p_hat = rest.jrho_prime_hat.data
    phis_hat = sh_analysis(small_grid, (constants.g * z_s).astype(jnp.float64))
    tracers_hat = jnp.zeros((n_sh, nlev, 1), dtype=jnp.complex128)

    dims_3d = ("spectral", "level")
    dims_w = ("spectral", "level_half")
    dims_2d = ("spectral",)
    dims_tr = ("spectral", "level", "tracer")

    state = SpectralNHState(
        vor_hat=Field(data=vor_hat, name="vor_hat", dims=dims_3d, units="1/s"),
        div_hat=Field(data=div_hat, name="div_hat", dims=dims_3d, units="1/s"),
        w_hat=Field(data=w_hat, name="w_hat", dims=dims_w, units="m/s"),
        theta_prime_hat=Field(data=theta_p_hat, name="theta_prime_hat", dims=dims_3d, units="K"),
        jrho_prime_hat=Field(data=rho_p_hat, name=_JRHO_NAME, dims=dims_3d, units="kg/m^3"),
        phis_hat=Field(data=phis_hat, name="phis_hat", dims=dims_2d, units="m^2/s^2"),
        tracers_hat=Field(data=tracers_hat, name=_JRQ_NAME, dims=dims_tr, units="kg/m^3"),
    )
    state = _with_ground_w(state, small_grid, height_coord, terrain_metric,
                           dealiasing_mask(small_grid, dealiasing_fraction))
    return state, height_coord, terrain_metric


def dcmip25_tc3_init_spectral(
    grid: GaussianGrid,
    n_levels: int = 40,
    params: dict | None = None,
    balanced: bool = True,
) -> tuple['SpectralNHState', HeightCoordinate, 'TerrainMetric']:
    """Initialize DCMIP-2025 TC3 (squall line) on Gaussian grid.

    Wind shear, moisture, and warm bubbles on a small Earth (radius/60).
    Transforms to spectral space.

    ``balanced=True`` (default): the Klemp et al. (2015) / DCMIP2016
    reduced-radius construction -- zonal wind ``u = u_eq(z) cos(lat)`` and
    theta', rho' in hydrostatic + cyclostrophic balance, vapour included
    (:func:`~legoesm.atmosphere.dynamics.gcm.dcmip2025_ic.cyclostrophic_balance_theta_exner`),
    with the sounding as the equatorial profile.  ``balanced=False``: the
    former IC shared with the cube / MPAS arms -- latitude-independent
    ``u = u_eq(z)`` with rho' = theta' = 0, which no pressure field can
    balance near the poles (u^2 tan(lat)/a diverges) and on the radius/60
    sphere drove polar |w| to 3.3 m/s in 4 min at T21 (vs <0.1 m/s at the
    bubbles).  The warm bubbles are added to theta' at fixed rho' in both
    cases (as in the other arms).

    KNOWN DIFFERENCE (vapour convention): the vapour profile is RH times the
    saturation MIXING RATIO r (the DCMIP sounding's variable), stored as the
    tracer J*rho*q, while this core's moist equation of state reads
    q = (J rho q)/(J rho) as a MASS FRACTION; the Kessler adapter also
    treats it as r.  At r = 0.014 the density potential temperature is
    ~1.2e-4 relative (~0.04 K) above the mass-fraction value.  Left as is
    pending one core-wide r-vs-q fix of this IC and the Kessler adapter
    together (vote 2026-12-04, author/codex/GLM a, a, a).

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid (used for n_max only; a small-Earth grid is created).
    n_levels : int
        Number of vertical levels.
    params : dict, optional
        Override default parameters.
    """

    p = {**TC3_PARAMS, **(params or {})}
    factor = p["small_earth_factor"]
    # Same-rotation requirement as TC2 above; TC3 is non-rotating by spec, so
    # this resolves to omega=0 and now MATCHES the cube and MPAS arms.
    small_grid = create_gaussian_grid(
        grid.n_max, radius=constants.R_earth / factor,
        omega=(constants.Omega * factor
               if p.get("rotating", True) else 0.0))

    theta_fn = _squall_line_theta_fn(p)
    height_coord = create_height_coordinate(n_levels, p["H"], theta_fn)

    n_lat, n_lon = small_grid.n_lat, small_grid.n_lon
    z_s = jnp.zeros((n_lat, n_lon))
    terrain_metric = compute_terrain_metric(z_s, height_coord)

    nlev = n_levels
    z_full = height_coord.z_full
    T_sounding, _, p_sounding = _squall_line_sounding(z_full, p)

    RH_profile = jnp.clip(
        p["RH_low"] * jnp.exp(-z_full / p["RH_transition_z"]),
        p["RH_high"], p["RH_low"])
    q_v_profile = RH_profile * saturation_mixing_ratio(T_sounding, p_sounding)

    u_profile = p["U_c"] + p["U_s"] * jnp.minimum(z_full / p["z_s"], 1.0)
    u_grid = jnp.ones((n_lat, n_lon, nlev), dtype=jnp.float64) * u_profile[None, None, :]
    if balanced:
        u_grid = u_grid * small_grid.cos_lat[:, None, None]
    v_grid = jnp.zeros((n_lat, n_lon, nlev), dtype=jnp.float64)

    a_rad = small_grid.radius
    im_over_a = 1j * small_grid.ms.astype(grid.Pnm.dtype) / a_rad
    one_over_a = 1.0 / a_rad
    cos_lat_3d = small_grid.cos_lat[:, None, None]
    u_cos = u_grid * cos_lat_3d
    v_cos = v_grid * cos_lat_3d

    vor_hat = (im_over_a[:, None] * sh_analysis_oc2_3d(small_grid, v_cos)
               + one_over_a * sh_analysis_dmu_3d(small_grid, u_cos))
    div_hat = (im_over_a[:, None] * sh_analysis_oc2_3d(small_grid, u_cos)
               - one_over_a * sh_analysis_dmu_3d(small_grid, v_cos))

    n_sh = small_grid.n_sh
    w_hat = jnp.zeros((n_sh, nlev + 1), dtype=jnp.complex128)
    if balanced:
        theta_bal_p, rho_bal_p = tc3_balanced_perturbations(   # (n_lat, nlev)
            small_grid.lat, height_coord, u_profile, params=p, density="total")
        ones = jnp.ones((1, n_lon, 1))
        theta_bal_p = theta_bal_p[:, None, :] * ones     # (n_lat, n_lon, nlev)
        rho_bal_p = rho_bal_p[:, None, :] * ones
    else:
        theta_bal_p = jnp.zeros((n_lat, n_lon, nlev))
        rho_bal_p = jnp.zeros((n_lat, n_lon, nlev))
    # Prognostic is J*rho' (flat here, J = 1).
    rho_p_hat = sh_analysis_3d(
        small_grid, terrain_metric.jacobian[..., None] * rho_bal_p)

    q_v_profile = _squall_line_qv(z_full, p)

    q_v_grid = jnp.ones((n_lat, n_lon, nlev), dtype=jnp.float64) * q_v_profile[None, None, :]
    q_c_grid = jnp.zeros((n_lat, n_lon, nlev), dtype=jnp.float64)
    q_r_grid = jnp.zeros((n_lat, n_lon, nlev), dtype=jnp.float64)

    # Warm bubbles
    lat_2d = small_grid.lat[:, None] * jnp.ones(n_lon)[None, :]
    lon_2d = small_grid.lon2d
    theta_pert = jnp.zeros((n_lat, n_lon, nlev), dtype=jnp.float64)
    for i in range(p["n_bubbles"]):
        lat_c = (i - p["n_bubbles"] // 2) * p["bubble_spacing"] / small_grid.radius
        dlat = lat_2d - lat_c
        dlon = jnp.mod(lon_2d - p["bubble_lon"] + jnp.pi, 2 * jnp.pi) - jnp.pi
        x_dist = dlon * small_grid.radius * jnp.cos(lat_2d)
        y_dist = dlat * small_grid.radius
        r_horiz = jnp.sqrt(x_dist**2 + y_dist**2)
        z_dist = z_full[None, None, :] - p["bubble_zc"]
        r_norm = jnp.sqrt((r_horiz[..., None] / p["bubble_rh"]) ** 2
                          + (z_dist / p["bubble_rz"]) ** 2)
        theta_pert = theta_pert + p["bubble_dtheta"] * jnp.where(
            r_norm <= 1.0, jnp.cos(0.5 * jnp.pi * r_norm) ** 2, 0.0)

    theta_p_hat = sh_analysis_3d(small_grid, theta_bal_p + theta_pert)
    # Vapour mixing ratio q_v(z) is latitude-independent ON PURPOSE in the
    # balanced state too: DCMIP2016 Eq. 13, q(z, lat) = q_eq(z) (the RH
    # profile is prescribed on the equatorial column only).
    # Prognostic tracer = J * rho * q with the (balanced) total rho; J = 1.
    jrho_3d = terrain_metric.jacobian[..., None] * (
        height_coord.rho_ref[None, None, :] + rho_bal_p)
    tracers_hat = jnp.stack([
        sh_analysis_3d(small_grid, jrho_3d * q_v_grid),
        sh_analysis_3d(small_grid, jrho_3d * q_c_grid),
        sh_analysis_3d(small_grid, jrho_3d * q_r_grid),
    ], axis=-1)
    phis_hat = jnp.zeros(n_sh, dtype=jnp.complex128)

    dims_3d = ("spectral", "level")
    dims_w = ("spectral", "level_half")
    dims_2d = ("spectral",)
    dims_tr = ("spectral", "level", "tracer")

    return SpectralNHState(
        vor_hat=Field(data=vor_hat, name="vor_hat", dims=dims_3d, units="1/s"),
        div_hat=Field(data=div_hat, name="div_hat", dims=dims_3d, units="1/s"),
        w_hat=Field(data=w_hat, name="w_hat", dims=dims_w, units="m/s"),
        theta_prime_hat=Field(data=theta_p_hat, name="theta_prime_hat", dims=dims_3d, units="K"),
        jrho_prime_hat=Field(data=rho_p_hat, name=_JRHO_NAME, dims=dims_3d, units="kg/m^3"),
        phis_hat=Field(data=phis_hat, name="phis_hat", dims=dims_2d, units="m^2/s^2"),
        tracers_hat=Field(data=tracers_hat, name=_JRQ_NAME, dims=dims_tr, units="kg/m^3"),
    ), height_coord, terrain_metric
