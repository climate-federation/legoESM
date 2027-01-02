"""Arakawa C-grid Hydrostatic Primitive Equations on the latitude-longitude grid.

True staggered C-grid discretisation following Sadourny / MITgcm / NEMO
conventions:

  u at longitude interfaces:  shape (n_lat, n_lon+1, nlev)
  v at latitude interfaces:   shape (n_lat+1, n_lon, nlev)
  T, p_s, phis at cell centers: shape (n_lat, n_lon, nlev) / (n_lat, n_lon)

Key design choices:
- Vector-invariant momentum with Bernoulli function at cell centers.
- Sigma-coordinate pressure gradient: -grad(Φ + KE) - R_d T grad(ln p_s).
- Sadourny (1975) energy-conserving Coriolis from the ocean C-grid operators.
- Conservative C-grid divergence for continuity and sigma-dot diagnosis.
- Vertical advection using upwind differencing in sigma.
- Pole treatment: v = 0 at poles (wall BC), periodic longitude.

Operator reuse:
- Gradient, divergence, Coriolis, vector Laplacian from the ocean lat-lon
  C-grid operator module.
- Vertical coordinate utilities (sigma-dot, vertical advection, geopotential)
  from grids.vertical.
- PPM-compatible cell-centered gradients from operators_fv_latlon for
  temperature advection.

References
----------
- Simmons & Burridge (1981): An Energy and Angular-Momentum Conserving
  Vertical Finite-Difference Scheme and Hybrid Vertical Coordinates.
- Sadourny (1975): The dynamics of finite-difference models of the
  shallow water equations.
- Lin (2004): A "Vertically Lagrangian" FV Dynamical Core (sigma-coordinate
  hydrostatic PE sections).
"""

from __future__ import annotations

from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp

import inspect

from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
    cgrid_latlon_pe_tendencies,
    latlon_trisk_kinetic_energy,
    moist_density_temperature,
    resolve_latlon_vert_scheme,
    resolve_latlon_vertical_form,
)
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import moist_density_temperature as _tv
from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
    absolute_vorticity_coriolis,
    latlon_cell_ke,
    nu_del4_row_profiles,
)
from legoesm.core.cfl import cfl_max_dt, pole_cell_dx
from legoesm.core.conservation import (
    CONDENSATE_TRACERS,
    apply_physics_water_mass,
    apply_water_positivity,
    batch_global_area_sums,
    conservation_accumulator,
    dry_surface_pressure,
    gridded_energy_fixer_dT,
    latlon_decomposition_sum,
    zero_mean_tendency,
)
from legoesm.core.field import Field
from legoesm.core.operators_fv_latlon import fv_gradient_lat_3d as _fv_gradient_lat_3d
from legoesm.core.operators_fv_latlon import fv_gradient_lon_3d as _fv_gradient_lon_3d
from legoesm.core.operators_fv_latlon_3d import (
    cgrid_fv_flux_divergence_latlon_3d,
    cgrid_fv_flux_divergence_latlon_multi_3d,
    cgrid_fv_scalar_advection_latlon_3d,
)
from legoesm.core.precision import (cast_pytree, divide, finalize_to_storage,
                                     match_leaf_dtypes)
from legoesm.core.sponge import sponge_profile
from legoesm.core.state import HydrostaticState, with_dyn_tendencies
from legoesm.grids.halo import get_halo_backend
from legoesm.grids.halo_latlon import (
    pad_halo_latlon_3d,
    pad_with_pole_bc_lat,
    pad_with_pole_bc_lat_multi,
    zero_polar_lat_ends,
)
from legoesm.grids.latlon import LatLonGrid
from legoesm.grids.operators_latlon_cgrid import (
    cell_to_cgrid_winds,
    divergence_cgrid,
    gradient_x_cgrid,
    gradient_y_cgrid,
    interp_cell_to_uface,
    interp_cell_to_vface_halo,
    is_tripolar,
    laplacian_cgrid,
    pad_lon_cgrid,
    reads_stored_vface_metric,
    vector_laplacian_cgrid,
)
from legoesm.grids.polar_filter import (
    compute_polar_filter_mask,
    fourier_filter,
    fourier_filter_3d,
    get_polar_filter_lon_gather,
    polar_filter_untouched_band,
)
from legoesm.grids.vertical import (
    HybridSigmaPressureCoordinate,
    SigmaCoordinate,
    as83_lid_moves,
    as83_lid_window_work,
    cam_pi_B_dT_dp,
    compute_geopotential,
    compute_geopotential_hybrid,
    compute_mass_flux_from_cumsum,
    compute_omega_hybrid,
    compute_pressure_velocity,
    compute_sigma_dot_from_cumsum,
    dp_from_hybrid,
    pressure_from_hybrid,
    pressure_from_sigma,
    sb81_full_level_ln_p,
    sb81_omega_over_p_dyn,
    vertical_advection,
    vertical_advection_hybrid,
    vertical_advection_hybrid_sb,
    vertical_advection_hybrid_van_leer,
    vertical_advection_tracer,
)
from legoesm.parallel.latlon_spmd import (
    apply_pole_end_masks,
    make_latlon_band_packed_pad_body,
    packed_exchange_mesh,
    spmd_pole_end_masks,
)
from legoesm.timestepping.dispatch import dispatch_integrator
from legoesm.timestepping.integration import (
    IntegrationMixin,
    refuse_unthreaded_stateful_physics,
)

from legoesm import constants


# ==============================================================================
# State and Config
# ==============================================================================

class CGridLatLonHydrostaticState(NamedTuple):
    """Hydrostatic state on the lat-lon Arakawa C-grid.

    u      : (n_lat, n_lon+1, nlev)  -- zonal velocity at lon interfaces [m/s]
    v      : (n_lat+1, n_lon, nlev)  -- meridional velocity at lat interfaces [m/s]
    T      : (n_lat, n_lon, nlev)    -- temperature at cell centres [K]
    p_s    : (n_lat, n_lon)          -- surface pressure at cell centres [Pa]
    phis   : (n_lat, n_lon)          -- surface geopotential [m^2/s^2]  (static)
    tracers: dict mapping name → (n_lat, n_lon, nlev) arrays [various]
    """
    u: jax.Array
    v: jax.Array
    T: jax.Array
    p_s: jax.Array
    phis: jax.Array
    tracers: dict = {}


class LatLonFaceWindState(NamedTuple):
    """Driver-facing lat-lon state that CARRIES the native C-grid face winds.

    ``u_f`` (n_lat, n_lon+1, nlev) and ``v_f`` (n_lat+1, n_lon, nlev) are the
    dycore's own face winds; T / p_s / phis / tracers are cell-centred, all
    ``Field``-wrapped like ``HydrostaticState``.  Feeding this back into
    :meth:`CGridLatLonPrimitiveEquationModel.step` every step keeps the winds
    on the faces between steps; the ``HydrostaticState`` entry instead lifts
    cell-centre winds to the faces and averages them back on EVERY step, which
    removes most of the eddy kinetic energy within a simulated day.
    """
    u_f: Field
    v_f: Field
    T: Field
    p_s: Field
    phis: Field
    tracers: dict | None = None


class CGridLatLonPrimitiveEquationConfig(NamedTuple):
    """Configuration for the C-grid lat-lon hydrostatic PE model.

    Time integrator options: "ssp_rk3", "ssp_rk34", "ssp_rk54", "rk4".

    pole_v_bc : tuple[bool, bool]
        (south, north) — whether to zero ``v`` at the south / north pole
        rows of the lat axis.  Default ``(True, True)`` is the serial /
        single-rank convention (wall BC at both global poles).  Under
        latitude-band MPI, the wrapper sets each flag to
        ``layout.<side>_rank is None`` so only the boundary ranks zero
        the actual global poles and interior ranks leave their band
        boundaries (which are interior v-faces shared with the
        neighbour rank) alone.  See
        :func:`legoesm.parallel.latlon_mpi.make_latlon_mpi_step`.
    """
    g: float = constants.g
    A_h: float = 0.0              # Laplacian viscosity [m^2/s]
    time_integrator: str = "ssp_rk3"
    fix_mass: bool = True
    anchor_mass_to_initial: bool = False  # Mirror cubed-sphere: anchor fixer to initial mass
    T_min: float = 50.0           # Temperature floor [K]
    p_floor: float = 100.0        # Pressure floor [Pa] for surface pressure positivity
    # #1354/#1515: column-conserving tracer positivity BORROW (shared MPAS form).
    # Default TRUE — this lane previously had NO tracer floor, so transport
    # undershoots left negative water; the borrow moves the deficit between
    # levels (frozen-MSE-neutral for vapour AND condensate).  False = no floor.
    conservative_tracer_clamp: bool = True
    # Positivity: pay a column's net-negative condensate from the same
    # column's vapour with its latent heat before the borrow
    # (``apply_water_positivity(condensate_from_vapour=...)``).  False = the
    # legacy form, which creates water when the globe cannot repay a deficit.
    positivity_condensate_from_vapour: bool = True
    # #1354/#1515: hard-floor path only (conservative_tracer_clamp=False): the
    # floor removes the per-species latent heat of the clipped water (vapour
    # cools, ice warms, liquid unchanged) so frozen MSE is conserved.  No-op
    # under the borrow.
    energy_consistent_moisture_clip: bool = False
    zero_mean_ps_tendency: bool = True
    use_ppm_transport: bool = True  # PPM scalar transport (vs cell-centered gradient)
    use_polar_filter: bool = False
    polar_filter_cutoff_deg: float = 60.0
    polar_filter_max_wave_speed: float = 300.0
    pole_v_bc: tuple = (True, True)  # (south_pole, north_pole) — see docstring
    pole_v_bc_offset: int = 0
    """Where the global pole rows live relative to the array ends.

    ``0`` (serial / single-rank): the actual pole rows sit at indices
    ``v[0]`` and ``v[-1]``, matching the legacy
    ``jnp.pad(v[1:-1], ((1, 1), ...))`` pattern.

    ``halo`` (lat-lon MPI on a state padded by ``halo`` rows on each
    side): the actual pole rows are ``halo`` cells *into* the padded
    array — ``v[halo]`` and ``v[-(halo+1)]``.  Zeroing the padded
    ends instead silently leaves the real poles non-zero, drives the
    next RK stage into a divergent state, and produces NaNs (caught
    by ``tests/parallel/test_latlon_mpi_step_serial.py`` on Stage-2
    smoke).
    """
    p_ceil: float = 2.0e6          # Surface-pressure ceiling [Pa] (~20-bar overflow guard for omega/p).
    # --- Top sponge (Rayleigh damping increasing toward the model lid, #836) ---
    # The hydrostatic lat-lon C-grid dycore otherwise has NO absorbing layer at
    # the rigid lid, so upward gravity-wave / convective energy reflects and
    # contaminates the upper levels (the nonhydrostatic cores already carry
    # ``sponge_profile``; the hydrostatic path dropped it).  ``sponge_coeff == 0``
    # (default) is OFF and byte-identical.  ``sponge_coeff > 0`` damps u/v toward
    # REST over the top ``sponge_width_m`` metres via the SHARED
    # ``compressible_euler.sponge_profile`` fed a log-pressure height proxy.
    # Appended after ``p_ceil`` (defaults => positional-ABI-safe for old callers).
    sponge_coeff: float = 0.0          # Rayleigh damping SCALE [1/s]: the exact lid
    #                                   value for shape='sin2'; 'sam_rational' peaks
    #                                   at sponge_coeff*100/101 (see sponge_profile)
    sponge_width_m: float = 10000.0    # sponge-layer depth below the top [m]
    sponge_shape: str = "sin2"         # "sin2" | "sam_rational" (see sponge_profile)
    sponge_scale_height_m: float = 7500.0  # log-pressure scale height for sigma->z (kept in place for positional ABI).
    # --- #1029 ω-side SB81 energy conversion (hybrid coordinate only) ---
    # True: the thermodynamic κT·ω/p dynamic conversion uses the SB81
    # α-weighted form (sb81_omega_over_p_dyn) built from the SAME half-level
    # construction as the geopotential and the momentum/thermo ln p^SB
    # gradients — the discretization-consistent closure of the #1029 PGF
    # chain (default).  False: the legacy arithmetic ω_full/p_full form,
    # kept only for A/B against older runs.  History: it was opt-in because
    # the arithmetic form accidentally damped the #1029(b) lid-amplified
    # orographic-wave mode (held_suarez_topo blowup day ~49 -> ~12, A/B job
    # 9130802, old mountain, before the #836 top sponge and del-4).  Static Python
    # bool (feature-gating exception): each value compiles its own branch.
    sb81_omega_conversion: bool = True
    # Biharmonic (del-4) hyperdiffusion [m^4/s] on u, v and T, the same
    # scheme as the lat-lon shallow-water lane: scale-selective (k^4), with
    # the per-latitude-row pole stability cap ``nu_del4_row_profiles``.
    # 0.0 (default) is OFF and byte-identical; needs ``dt`` in the tendency.
    nu_del4: float = 0.0
    # Numerics safety fraction of the del-4 diffusive CFL; not a tunable.
    nu_del4_cfl_frac: float = 0.25
    # CAM-style dycore total-energy fixer (check_energy_fix, review
    # 2026-10-10 F15): the energy the dynamics window loses (del-4 / sponge
    # damping, polar filter, numerics) comes back as a uniform heating
    # (``core.conservation.gridded_energy_fixer_dT``) BEFORE the physics.
    # False on the raw dycore (idealized dycore tests unchanged); the driver
    # sets it from ``DycoreConfig.energy_fixer`` (default True).  Appended at
    # the tuple END: preserves positional construction.
    energy_fixer: bool = False
    # Divergence-SELECTIVE biharmonic damping (CAM-FV ``ldiv4``), as a
    # multiple of CAM's nondimensional rate: per latitude row
    # nu_row = nu_div4_scale * 0.01 * area_row**2 / dt [m^4/s], applied
    # inside the final gradient as CAM does (sw_core.F90 ~1098).  The
    # driver fills it from ``DycoreConfig.mpas_div_damp4_scale`` (one
    # meaning, one value on every grid).  Per row, not one global value:
    # built from the equatorial cell a global value is RK3-unstable near
    # the poles, built from the pole cell it is ~1000x too weak.  0.0
    # (default) is OFF and byte-identical; needs ``dt`` in the tendency.
    nu_div4_scale: float = 0.0
    # Shared PE core vertical form (``primitive_eq_generic.VERTICAL_FORMS``).
    # "as83" (default since 2026-11-28, user directive "never lose or gain
    # energy"): Arakawa-Suarez, semi-discrete total energy conserved to
    # round-off on a fixed lid; sigma runs it on the A = 0 hybrid view, whose
    # moving lid p_top = sigma_top p_s exchanges exactly the lid work
    # ``grids.vertical.as83_lid_energy_flux``), on every decomposition (the
    # form is band-aware).  "legacy" runs :func:`latlon_legacy_pe_tendencies`,
    # this lane's pre-core body (the only form of the opt-in packed-exchange
    # lane); it does NOT conserve energy (undamped, 72x144, 2 d:
    # JW sigma L40 -0.069 W/m^2 from the upwind vertical T transport, JW
    # hybrid L32 -0.0016 from the upwind vertical momentum transport,
    # mountain Rossby +0.0124 from the advective horizontal T transport and
    # the cell-averaged kappa T v.grad(ln p) conversion; as83 on the same
    # cases: <= 2e-6 W/m^2).  The driver fills it from
    # ``DycoreConfig.vertical_form``.  "auto" (the default) resolves to "as83",
    # or to "legacy" when ``vert_advection_scheme`` is set explicitly (a
    # legacy-form transport switch: such direct callers keep what they ran
    # before; ``primitive_eq_generic.resolve_latlon_vertical_form``, the
    # driver's rule too); the model resolves it at construction.  Appended at
    # the tuple END.
    vertical_form: str = "auto"
    # ASKED(user), 2026-11-15: smooth hybrid tracer reconstruction.
    tracer_van_leer_width: float = 1e-10  # Mixing-ratio increments [kg/kg]
    # Hybrid only; sigma retains its existing upwind tracer operator.
    tracer_vertical_scheme: Literal["sb", "van_leer"] = "sb"
    tracer_van_leer_flux_width: float = 1e-6  # Mass flux [Pa/s]
    # A_h temperature diffusion partially corrected to pressure surfaces
    # (CAM3, Collins et al. 2004, eq. 3.80 with the eq. 3.194-3.196 vertical
    # differences): lap_p T = lap_eta T - (pi B dT/dp) lap(ln pi).  Without it
    # a stratified atmosphere at rest over terrain is heated / cooled along the
    # sloping eta surfaces (~140 K/day at the lowest level of DCMIP 2012 2-0-0
    # on 72x144).  OPT-IN (user decision 2026-11-24): False (default) is the
    # eta-surface Laplacian, bit-identical to commit 97ddee4056; the
    # atmosphere matrix sets it explicitly; drivers via
    # DycoreConfig.latlon_ah_pressure_surfaces.  Needs A_h > 0 to act.
    A_h_pressure_surfaces: bool = False
    # APPENDED LAST.  Tracers advance through the RK step as layer mass Q = dp*q (q = Q/dp
    # after the step): each stage's mass-form tendency then sums exactly, so
    # sum(q dp) is conserved across the stages.  False = the legacy
    # mixing-ratio update, which creates or destroys tracer mass at second
    # order in dt (KNOWN DIFFERENCE; gaps in test_latlon_mass_weighted_rk).
    tracer_mass_weighted_rk: bool = True
    # Vertical temperature transport on a HYBRID coordinate, in the "legacy"
    # form (advective -F dT/dp) and the shared-core "sb81_theta" form (theta
    # form), mirroring ``MPASPrimitiveEquationConfig.vert_advection_scheme``.
    # "auto" (DEFAULT, user decision 2026-11-26) resolves to "sb" on a hybrid
    # coordinate (legacy / sb81_theta) and "upwind" on sigma and in the
    # Arakawa-Suarez forms (inert there): ``resolve_latlon_vert_scheme``.
    # "sb" = the centred Simmons-Burridge (1981) form (CAM-EUL; the ico
    # lane's hybrid setting); "upwind" = the first-order donor cell, kept as
    # the explicit opt-out that reproduces pre-2026-11-26 runs.  The upwind
    # form is not conservative (its dp-weighted column sum does not
    # telescope; the SB form's does, paired with continuity): on DCMIP 2012
    # 3-1 (72x144, L10) it drifted the global-mean T per level linearly in the
    # wave amplitude (legacy: lid +0.041 K, surface -0.026 K in 1 h), a drift
    # the single-term swap to "sb" removed in that setup (commit
    # 3aa75b62d9).  Vertical momentum advection stays upwind either way
    # (as on the ico lane).  "sb" on sigma or as83 raises (it would be
    # inert).  Appended after ``tracer_mass_weighted_rk`` (positional ABI).
    vert_advection_scheme: str = "auto"
    # Form of the A_h (del-2) TEMPERATURE diffusion (user decision
    # 2026-11-28; u, v unchanged).  "mass_flux" (DEFAULT) is the layer-mass-
    # weighted flux form on model levels
    #     dT/dt = (1/dp) div(dp_face * A_h * G),
    # dp_face the 2-point face average of the layer thickness, G the face
    # gradient of T: along the eta surface, or with
    # ``A_h_pressure_surfaces`` the CAM3 pressure-surface gradient
    # G = grad_eta T - (pi B dT/dp)_face grad(ln pi) (the flux-form
    # counterpart of eq. 3.80, the same eq. 3.194-3.196 coefficient).  The
    # area- and dp-weighted global sum of the tendency telescopes to zero
    # (flux divergence, wall at the poles): the diffusion conserves
    # sum(c_p T dp/g) exactly.  "cam3" is the pre-2026-11-28 form, kept to
    # reproduce older runs: A_h lap_eta T (plus the CAM3 correction with
    # ``A_h_pressure_surfaces``); neither variant is mass-weighted, so it
    # creates / destroys column enthalpy over terrain (DCMIP 2012 2-0-0 at
    # 72x144: +0.17 W/m^2 corrected, -0.59 W/m^2 eta-surface; CAM3 relies on
    # its energy fixer).  Appended LAST (positional ABI).
    A_h_T_form: Literal["mass_flux", "cam3"] = "mass_flux"
    # Frictional (dissipative) heating, user decision 2026-11-28: the kinetic
    # energy the explicit momentum damping of :func:`latlon_dissipation`
    # removes (A_h del-2, del-4, CAM-FV div-4, top sponge) returns as LOCAL
    # heating dT = -dK/c_pd, dK the directional derivative of the TRiSK /
    # Arakawa-Lamb cell KE (``latlon_trisk_kinetic_energy``) along the
    # damping's (du, dv) -- the lat-lon analogue of the spectral lane's
    # ``frictional_heating`` and FV3's ``d_con = 1``.  The area- and
    # dp-weighted sum of c_pd*dT + dK vanishes identically: the damping's
    # (signed) work on sum((c_pd T + K) dp/g) is zero to roundoff at the
    # TENDENCY level (semi-discrete; :func:`latlon_frictional_heating`).  The
    # model step closes the FINITE step too: it carries the step's damping
    # increment through the RK scheme and adds the heat of its actual
    # discrete KE change (CAM-EUL style, ``_step_cgrid_impl``), so the
    # damping's net total-energy change per step is round-off.  Under the
    # polar filter the heat is built from the FILTERED damping increment
    # and added after the dT filter.  True (DEFAULT);
    # False is the pre-2026-11-28 open budget (byte-identical).  Appended
    # LAST.
    frictional_heating: bool = True
    # Condensate MASS tracers of the run's microphysics (its declaration,
    # ``microphysics.config.condensate_mass_species``; P3 reuses q_s / q_g
    # for rime mass / rime volume): the T_rho loading and the water budgets.
    condensate_species: tuple = CONDENSATE_TRACERS
    icon_2mom_lwf_bound_width_rel: float | None = None


# CAM-FV ldiv4 nondimensional rate tau4*dt (cd_core.F90:620-684); the same
# 0.01 as the MPAS lane's ``nu_div4_cam`` in driver.component_factory.
CAM_DIV4_RATE = 0.01
# Highest polar-filter start latitude [deg] at which the div-4 damping's
# stability was measured (Fourier-block eigen check, 96x48, dt 450 s:
# worst eig*dt -0.67 at 35.9041 deg, -0.83 at 60 deg, RK3 limit ~-2.51).
# Above it the filter covers fewer rows and nothing was measured, so the
# model refuses it (user decision 2026-10-13).
DIV4_MAX_POLAR_FILTER_CUTOFF_DEG = 60.0


def _zero_v_at_pole(v, *, south: bool, north: bool, offset: int = 0):
    """Zero ``v`` at the south / north pole rows (wall BC).

    Default ``offset=0`` reproduces the legacy
    ``jnp.pad(v[1:-1], ((1, 1), (0, 0), (0, 0)))`` exactly — same
    single-Pad HLO, same bit-output.

    With ``offset>0`` the helper zeros ``v[offset]`` (south pole on an
    array padded by ``offset`` halo rows below) and ``v[-(offset+1)]``
    (north pole on an array padded by ``offset`` halo rows above).
    The halo rows themselves are left unchanged; they get stripped
    after the step by the MPI wrapper.

    Implementation note: for the asymmetric ``offset>0`` paths we use
    ``.at[...].set(0.0)`` rather than ``jnp.pad`` because the latter
    only models zero-pads at the array ends, not at an interior
    index.  ``.at`` lowers to a small ``Scatter`` on the lat axis —
    one HLO more than the legacy Pad, acceptable for the few
    per-step v-updates.
    """
    if south and north and offset == 0:
        # Legacy fast path — single Pad HLO, serial bit-identical.
        return jnp.pad(v[1:-1, :, :], ((1, 1), (0, 0), (0, 0)))
    out = v
    if south:
        out = out.at[offset].set(jnp.zeros_like(out[offset]))
    if north:
        n = out.shape[0]
        out = out.at[n - 1 - offset].set(jnp.zeros_like(out[n - 1 - offset]))
    return out


# interp_cell_to_uface and interp_cell_to_vface_halo are imported from
# legoesm.grids.operators_latlon_cgrid (shared with ocean).  The v-face
# variant is the backend-dispatched twin of ``interp_cell_to_vface``:
# bit-identical in serial, neighbour-averaged at MPI band cuts.


def _face_to_cell_u(u: jnp.ndarray) -> jnp.ndarray:
    """Average u from lon faces to cell centers.

    u : (n_lat, n_lon+1, nlev) → (n_lat, n_lon, nlev)
    """
    return 0.5 * (u[:, :-1] + u[:, 1:])


def _face_to_cell_v(v: jnp.ndarray) -> jnp.ndarray:
    """Average v from lat faces to cell centers.

    v : (n_lat+1, n_lon, nlev) → (n_lat, n_lon, nlev)
    """
    return 0.5 * (v[:-1] + v[1:])


# ==============================================================================
# Adapter: cell-centered HydrostaticState ↔ C-grid state
# ==============================================================================

def hydrostatic_to_cgrid(
    state: HydrostaticState,
    grid: LatLonGrid,
) -> CGridLatLonHydrostaticState:
    """Convert a cell-centered HydrostaticState to C-grid.

    Winds are interpolated from cell centers to faces.
    v is set to zero at pole boundaries.
    """
    u_cell = state.u.data
    v_cell = state.v.data if state.v is not None else jnp.zeros_like(u_cell)

    u_face, v_face = cell_to_cgrid_winds(u_cell, v_cell)

    tracers = {}
    if hasattr(state, 'tracers') and state.tracers is not None:
        tracers = {name: f.data for name, f in state.tracers.items()}

    return CGridLatLonHydrostaticState(
        u=u_face,
        v=v_face,
        T=state.T.data,
        p_s=state.p_s.data,
        phis=state.phis.data,
        tracers=tracers,
    )


def face_to_cell_winds(u_face, v_face):
    """Cell-centre view of C-grid face winds (the averaging
    :func:`cgrid_to_hydrostatic` applies)."""
    return _face_to_cell_u(u_face), _face_to_cell_v(v_face)


def facewind_to_cgrid(state: LatLonFaceWindState) -> CGridLatLonHydrostaticState:
    """Unwrap a :class:`LatLonFaceWindState` to the raw-array C-grid state."""
    tracers = ({name: f.data for name, f in state.tracers.items()}
               if state.tracers else {})
    return CGridLatLonHydrostaticState(
        u=state.u_f.data, v=state.v_f.data, T=state.T.data,
        p_s=state.p_s.data, phis=state.phis.data, tracers=tracers)


def cgrid_to_facewind(state: CGridLatLonHydrostaticState) -> LatLonFaceWindState:
    """Wrap a raw-array C-grid state as a :class:`LatLonFaceWindState`."""
    dims_3d = ("lat", "lon", "level")
    dims_2d = ("lat", "lon")
    tracers = None
    if state.tracers:
        tracers = {name: Field(data=arr, name=name, dims=dims_3d, units="kg/kg")
                   for name, arr in state.tracers.items()}
    return LatLonFaceWindState(
        u_f=Field(data=state.u, name="u_f", dims=("lat", "lon_face", "level"),
                  units="m/s"),
        v_f=Field(data=state.v, name="v_f", dims=("lat_face", "lon", "level"),
                  units="m/s"),
        T=Field(data=state.T, name="T", dims=dims_3d, units="K"),
        p_s=Field(data=state.p_s, name="p_s", dims=dims_2d, units="Pa"),
        phis=Field(data=state.phis, name="phis", dims=dims_2d,
                   units="m^2/s^2"),
        tracers=tracers)


def hydrostatic_to_facewind(state: HydrostaticState,
                            grid: LatLonGrid) -> LatLonFaceWindState:
    """Lift cell-centre winds to the faces ONCE (run start / old restart)."""
    return cgrid_to_facewind(hydrostatic_to_cgrid(state, grid))


def facewind_to_hydrostatic(state: LatLonFaceWindState,
                            grid: LatLonGrid) -> HydrostaticState:
    """Cell-centre VIEW of a face-wind state (face winds averaged)."""
    return cgrid_to_hydrostatic(facewind_to_cgrid(state), grid)


def cgrid_to_hydrostatic(
    state: CGridLatLonHydrostaticState,
    grid: LatLonGrid,
) -> HydrostaticState:
    """Convert a C-grid state to cell-centered HydrostaticState.

    Winds are averaged from faces to cell centers.
    """
    u_cell = _face_to_cell_u(state.u)
    v_cell = _face_to_cell_v(state.v)

    dims_3d = ("lat", "lon", "level")
    dims_2d = ("lat", "lon")

    tracers = None
    if state.tracers:
        tracers = {
            name: Field(data=arr, name=name, dims=dims_3d, units="kg/kg")
            for name, arr in state.tracers.items()
        }

    return HydrostaticState(
        u=Field(data=u_cell, name="u", dims=dims_3d, units="m/s"),
        v=Field(data=v_cell, name="v", dims=dims_3d, units="m/s"),
        T=Field(data=state.T, name="T", dims=dims_3d, units="K"),
        p_s=Field(data=state.p_s, name="p_s", dims=dims_2d, units="Pa"),
        phis=Field(data=state.phis, name="phis", dims=dims_2d, units="m^2/s^2"),
        tracers=tracers,
    )


# ==============================================================================
# Tendency computation
# ==============================================================================

def latlon_tracer_tendencies(tracers, u, v, u_c, v_c, dp_u, dp_v, div_dp, dp,
                              vert_vel, p_s, grid, sigma_coord, config, _hybrid,
                              *, mass_flux_horiz=None):
    """Tracer tendencies with selectable conservative hybrid transport.

    ``vert_vel`` is the hybrid interface mass flux (positive downward) or
    the sigma-dot.
    """

    if config.tracer_vertical_scheme not in ("sb", "van_leer"):
        raise ValueError(f"unknown tracer vertical scheme {config.tracer_vertical_scheme!r}")

    # --- 12. Tracer transport (mass-weighted flux form) ---
    # Uses the same mass fluxes (dp_u*u, dp_v*v) as the continuity
    # equation for discrete consistency.  The mixing-ratio tendency is:
    #   dq/dt = [-div(dp·q·v) + q·div(dp·v)] / dp + vertical_tendency
    # With PPM horizontal transport, the hybrid flux form closes the
    # instantaneous product rule for ∫ q·dp·dA (tracer mass) to round-off.
    tracer_tends = {}
    if tracers:
        tracer_names = list(tracers.keys())
        raw_list = [tracers[n] for n in tracer_names]
        common_q_dtype = jnp.result_type(*raw_list)
        tracer_list = [q.astype(common_q_dtype) for q in raw_list]
        n_tracers = len(tracer_names)

        if config.use_ppm_transport:
            if mass_flux_horiz is not None:
                u_mass, v_mass = mass_flux_horiz
            else:
                u_mass = dp_u * u  # (n_lat, n_lon+1, nlev)
                v_mass = dp_v * v  # (n_lat+1, n_lon, nlev)
            flux_list = cgrid_fv_flux_divergence_latlon_multi_3d(
                tracer_list, u_mass, v_mass, grid)
            dp_safe = dp + 1e-10
            horiz_list = [
                (flx + q * div_dp) / dp_safe
                for flx, q in zip(flux_list, tracer_list)
            ]
        else:
            tracer_stack = jnp.stack(tracer_list, axis=-1)
            n_lat_t, n_lon_t, nlev_t, _ = tracer_stack.shape
            tracer_flat = tracer_stack.reshape(n_lat_t, n_lon_t, nlev_t * n_tracers)
            _q_pad_h2 = pad_halo_latlon_3d(tracer_flat, halo=2)
            dq_dx_flat = _fv_gradient_lon_3d(tracer_flat, grid, padded=_q_pad_h2)
            dq_dy_flat = _fv_gradient_lat_3d(tracer_flat, grid, padded=_q_pad_h2)
            dq_dx_stack = dq_dx_flat.reshape(n_lat_t, n_lon_t, nlev_t, n_tracers)
            dq_dy_stack = dq_dy_flat.reshape(n_lat_t, n_lon_t, nlev_t, n_tracers)
            horiz_q_stack = -(
                u_c[..., None] * dq_dx_stack + v_c[..., None] * dq_dy_stack
            )
            horiz_list = [horiz_q_stack[..., i] for i in range(n_tracers)]

        if _hybrid and config.tracer_vertical_scheme == "sb" and n_tracers > 1 and get_halo_backend() == "local":
            # Avoid stacking 5 tracers into a 24 MB tensor (stays in L3 cache on CPU)
            # while dividing directly by 2*dp so promoted numerator dtypes keep full precision.
            two_dp = 2.0 * jnp.clip(dp, 1e-10, None)
            md_int = vert_vel[..., 1:-1]
            for i, name in enumerate(tracer_names):
                contrib = md_int * jnp.diff(tracer_list[i], axis=-1)
                vert_q = -(
                    jnp.pad(contrib, ((0, 0), (0, 0), (1, 0)))
                    + jnp.pad(contrib, ((0, 0), (0, 0), (0, 1)))
                ) / two_dp
                tracer_tends[name] = horiz_list[i] + vert_q
        else:
            # Both vertical operators use axis=-1 and broadcast their shared
            # mass fluxes across the leading tracer axis.
            tracers_lead = jnp.stack(tracer_list, axis=0)  # (n_tracers, n_lat, n_lon, nlev)
            if _hybrid:
                if config.tracer_vertical_scheme == "sb":
                    vert_q_lead = vertical_advection_hybrid_sb(
                        tracers_lead, vert_vel, p_s, sigma_coord,
                    )
                else:  # Membership checked above, including empty tracer states.
                    vert_q_lead = vertical_advection_hybrid_van_leer(
                        tracers_lead, vert_vel, p_s, sigma_coord,
                        flux_smoothing_width=config.tracer_van_leer_flux_width,
                        smoothing_width=config.tracer_van_leer_width,
                    )
            else:
                vert_q_lead = vertical_advection_tracer(
                    tracers_lead, vert_vel, sigma_coord, p_s,
                    scheme=config.tracer_vertical_scheme,
                    smoothing_width=config.tracer_van_leer_width,
                    flux_smoothing_width=config.tracer_van_leer_flux_width,
                )
            for i, name in enumerate(tracer_names):
                tracer_tends[name] = horiz_list[i] + vert_q_lead[i]

    return tracer_tends


def latlon_mass_flux_T_diffusion(T, p_s, grid, sigma_coord, hybrid, A_h, *,
                                 pressure_surfaces: bool, lat_pad=None):
    """Layer-mass-weighted flux-form del-2 temperature diffusion [K/s]:

        (1/dp) div(dp_face * A_h * G)

    on the model levels (``CGridLatLonPrimitiveEquationConfig.A_h_T_form``
    "mass_flux").  ``dp_face`` is the 2-point face average of the layer
    thickness (the continuity equation's ``dp_u`` / ``dp_v``); ``G`` the
    compact face gradient of ``T``, or with ``pressure_surfaces`` the CAM3
    pressure-surface gradient ``grad T - (pi B dT/dp)_face grad(ln pi)``
    (Collins et al. 2004 eq. 3.80 with the eq. 3.194-3.196 coefficient
    :func:`cam_pi_B_dT_dp`, averaged to the faces).  The ``G`` at the pole
    v-faces is zero (wall), so ``sum(area * dp * tendency) = 0`` to roundoff
    per level: the operator conserves ``sum(c_p T dp/g)``.
    """
    dp = dp_from_hybrid(sigma_coord, p_s) if hybrid else (
        p_s[..., None] * sigma_coord.dsigma.astype(p_s.dtype))
    g_x = gradient_x_cgrid(T, grid)
    g_y = gradient_y_cgrid(T, grid)
    if pressure_surfaces:
        c = cam_pi_B_dT_dp(T, p_s, sigma_coord)          # (.., nlev) cells
        ln_ps = jnp.log(p_s)[..., jnp.newaxis]
        g_x = g_x - interp_cell_to_uface(c) * gradient_x_cgrid(ln_ps, grid)
        g_y = g_y - interp_cell_to_vface_halo(c) * gradient_y_cgrid(ln_ps,
                                                                    grid)
    f_x = A_h * interp_cell_to_uface(dp) * g_x
    f_y = A_h * interp_cell_to_vface_halo(dp) * g_y
    return divergence_cgrid(f_x, f_y, grid, lat_pad=lat_pad) / dp


def latlon_face_metrics_local(grid, *, lat_pad=None, dtype=None):
    """Band-local face metrics ``(l_u, d_u, l_v, d_v)``: face length and
    centre distance of the u faces ``(n_lat,)`` and v faces ``(n_lat+1,)``,
    in closed form from the SAME expressions the C-grid operators use
    (``divergence_cgrid``: ``l_u = dy / 2``, ``l_v = R cos(lat_v) dlon`` with
    ``cos`` zeroed at the physical poles; ``gradient_x_cgrid`` /
    ``gradient_y_cgrid``: ``d_u = R dlon cos(lat)``, ``d_v`` the edge-padded
    mean half-cell ``dy``), so ``A_f = l_f d_f`` is exactly their
    summation-by-parts weight on any decomposition: an interior lat-band cut
    face gets its true metric through ``lat_pad`` / the backend-aware pad
    (MPI sendrecv / SPMD ppermute), where
    :func:`primitive_eq_generic.latlon_face_metrics`' cumulative sum would
    start from zero.  Pole v faces: ``l_v = d_v = 0`` (wall).  Regular
    lat-lon geometry only (no tripolar / stored 2-D v-face metric).
    ``lat_pad``: optional precomputed ``pad_with_pole_bc_lat(grid.lat, 1, 0,
    0)``.  ``dtype``: arithmetic dtype (``None`` = the grid's own); the
    energy-identity callers pass the widest float (fp64 under x64) so
    ``A_f = l_f d_f`` and ``l_f``, ``d_f`` agree to fp64 round-off even on an
    fp32 grid (as the former operator probe did)."""
    if is_tripolar(grid) or reads_stored_vface_metric(grid):
        raise NotImplementedError(
            "latlon_face_metrics_local: regular lat-lon geometry only "
            "(tripolar / stored 2-D v-face metrics are not supported).")
    cast = (lambda x: x) if dtype is None else (lambda x: jnp.asarray(x, dtype))
    dy_h = cast(grid.dy) * 0.5                              # (n_lat,)
    d_u = grid.radius * grid.dlon * cast(grid.cos_lat)
    if lat_pad is None:     # the divergence's own v-face latitude pad
        lat_pad = pad_with_pole_bc_lat(cast(grid.lat), halo=1, south_value=0.0,
                                       north_value=0.0)
    lat_pad = cast(lat_pad)
    cos_v = jnp.cos(0.5 * (lat_pad[:-1] + lat_pad[1:]))
    l_v = grid.radius * grid.dlon * zero_polar_lat_ends(cos_v)  # (n_lat+1,)
    dy_hp = jnp.pad(dy_h, (1, 1), mode="edge")
    d_v = zero_polar_lat_ends(0.5 * (dy_hp[1:] + dy_hp[:-1]))  # (n_lat+1,)
    return dy_h, d_u, l_v, d_v


def latlon_face_ke_weights(grid, *, lat_pad=None):
    """Face summation-by-parts weights ``(A_u (n_lat,), A_v (n_lat+1,))``,
    ``A_f = l_f d_f`` from :func:`latlon_face_metrics_local` (band-local,
    equal to :func:`primitive_eq_generic.latlon_face_metrics`, tested).  Pole
    v faces: 0 (wall).  Regular lat-lon geometry only.  Evaluated in the
    widest float (fp64 under x64), the precision of the Arakawa-Suarez core's
    own face metrics and of its energy fixer, so heating, core and fixer
    share one KE norm also on an fp32 grid under x64 (codex merge review
    LOW); without x64 this is the fp32 grid dtype, unchanged."""
    if is_tripolar(grid) or reads_stored_vface_metric(grid):
        raise NotImplementedError(
            "latlon_face_ke_weights: regular lat-lon geometry only (tripolar "
            "/ stored 2-D v-face metrics are not supported); set "
            "frictional_heating=False on such a grid.")
    l_u, d_u, l_v, d_v = latlon_face_metrics_local(
        grid, lat_pad=lat_pad, dtype=jnp.result_type(float))
    return l_u * d_u, l_v * d_v


def latlon_frictional_heating(u, v, du, dv, grid, *, lat_pad=None,
                              ke_weights=None):
    """Frictional heating [K/s] returning the KE a momentum increment
    ``(du, dv)`` [m/s^2] removes:

        dT_c = -dK_c / c_pd,   dK_c = sum_{f in c} A_f u_f du_f / (2 A_c),

    ``dK`` the exact directional derivative of the TRiSK cell KE
    ``K_c = sum_f A_f u_f^2 / (4 A_c)`` (``latlon_trisk_kinetic_energy``) along
    ``(du, dv)`` -- signed work (a damping can locally add KE).  For any
    layer masses ``dp``, ``sum_c A_c dp_c (c_pd dT_c + dK_c) = 0`` term by
    term, so with ``dp`` unchanged by the increment the TENDENCY of the
    global ``sum((c_pd T + K) dp/g + phis p_s/g)``
    (``core.conservation.dycore_column_energy``) from the pair is zero to
    roundoff (semi-discrete).  With a FINITE increment ``(du, dv)`` [m/s]
    and the trapezoidal wind ``(u, v) = (u0 + u1)/2`` it is the discrete work
    of the increment [K returned], the model step's finite-step closure (K
    quadratic: exactly K(u0) - K(u1) when the increment acts alone).  Each
    face's
    work is split between its two cells (half each) -- local, no halo: under lat-band decomposition each band heats its own
    cells from the faces it holds."""
    A_u, A_v = (
        latlon_face_ke_weights(grid, lat_pad=lat_pad)
        if ke_weights is None else ke_weights
    )
    dt_ = du.dtype
    u_ = u.astype(dt_)
    v_ = v.astype(dv.dtype)
    ex = (None,) * (u_.ndim - 1)
    A_u_ = A_u.astype(dt_)[(slice(None),) + ex]
    A_v_ = A_v.astype(dt_)
    dku = A_u_ * (u_[:, :-1] * du[:, :-1] + u_[:, 1:] * du[:, 1:])
    dkv = (A_v_[(slice(-1),) + ex] * (v_[:-1] * dv[:-1])
           + A_v_[(slice(1, None),) + ex] * (v_[1:] * dv[1:]))
    a = jnp.asarray(grid.area, dtype=dt_)[(Ellipsis,) + (None,) * (u_.ndim - 2)]
    dK = (dku + dkv) / (2.0 * a)
    return -dK / jnp.asarray(constants.c_pd, dK.dtype)


def polar_band_limit_heat(H, dp, grid, polar_mask):
    """Polar-filter projection of a heating ``H`` [K/s or K] that keeps
    each latitude row's layer heat (issue #2819):

        P(H) = F(H) + sum_i dp_i (H_i - F(H)_i) / sum_i dp_i,

    ``F`` the polar filter, sums along longitude per row and level (the cell
    area is constant along a row).  The correction is a zonal (k = 0)
    constant, so ``P(H)`` has no power above the row's cutoff, and
    ``sum_i dp_i P(H)_i = sum_i dp_i H_i`` exactly, also where ``dp`` varies
    zonally (terrain).  Plain ``F(H)`` loses ``sum dp (H - F(H))`` there;
    ``F(dp H) / dp`` keeps the sum but re-injects power above the cutoff.
    The physics wind increments use it too (``dp`` the face layer mass: each
    row keeps its momentum).
    Under a longitude split, zonal means reuse the polar filter's gather;
    otherwise they use direct ``jnp.mean`` along longitude (zero extra FFTs)
    and skip equatorial rows where ``polar_mask == 1`` everywhere."""
    ctx = get_polar_filter_lon_gather()
    if ctx is not None:
        gather_full, scatter_block, self_adj = ctx
        F = fourier_filter_3d(H, grid, polar_mask)

        def _zmean_raw(x):
            full = gather_full(x)
            return scatter_block(
                jnp.broadcast_to(jnp.mean(full, axis=1, keepdims=True), full.shape)
            )

        if self_adj:
            # Zonal averaging M is self-adjoint (M^T == M): custom VJP avoids
            # calling gather_full's transpose when self_adjoint_vjp=True.
            @jax.custom_vjp
            def _zmean(x):
                return _zmean_raw(x)

            def _zmean_fwd(x):
                return _zmean_raw(x), None

            def _zmean_bwd(_, ct):
                return (_zmean_raw(ct),)

            _zmean.defvjp(_zmean_fwd, _zmean_bwd)
            zm_num = _zmean(dp * (H - F))
            zm_den = _zmean(dp)
        else:
            zm_num = jnp.mean(gather_full(dp * (H - F)), axis=1, keepdims=True)
            zm_den = jnp.mean(gather_full(dp), axis=1, keepdims=True)
        return F + zm_num / zm_den

    band = polar_filter_untouched_band(polar_mask)
    if band is not None:
        lo, hi = band
        n_lat = H.shape[0]
        out_dtype = jnp.result_type(H.dtype, dp.dtype, polar_mask.dtype)
        if lo == 0 and hi == n_lat:
            return H.astype(out_dtype)

        def _proj(h_sl, d_sl, m_sl):
            f_sl = fourier_filter_3d(h_sl, grid, m_sl)
            return f_sl + (
                jnp.mean(d_sl * (h_sl - f_sl), axis=1, keepdims=True)
                / jnp.mean(d_sl, axis=1, keepdims=True)
            )

        mid = H[lo:hi].astype(out_dtype)
        if lo > 0 and hi < n_lat:
            p_h = jnp.concatenate([H[:lo], H[hi:]], axis=0)
            p_d = jnp.concatenate([dp[:lo], dp[hi:]], axis=0)
            p_m = jnp.concatenate([polar_mask[:lo], polar_mask[hi:]], axis=0)
            p_out = _proj(p_h, p_d, p_m)
            return jnp.concatenate([p_out[:lo], mid, p_out[lo:]], axis=0)
        if lo > 0:
            return jnp.concatenate([_proj(H[:lo], dp[:lo], polar_mask[:lo]), mid], axis=0)
        return jnp.concatenate([mid, _proj(H[hi:], dp[hi:], polar_mask[hi:])], axis=0)

    F = fourier_filter_3d(H, grid, polar_mask)
    return F + (
        jnp.mean(dp * (H - F), axis=1, keepdims=True)
        / jnp.mean(dp, axis=1, keepdims=True)
    )


def frictional_heating_active(config) -> bool:
    """Static: frictional heating on AND some momentum damping active."""
    return bool(config.frictional_heating) and (
        config.A_h > 0.0 or config.nu_del4 > 0.0
        or config.nu_div4_scale > 0.0 or config.sponge_coeff > 0.0)


def div4_increment(u, v, grid, nu_div4_scale, dt, *, lat_pad=None):
    """CAM-FV ldiv4 momentum tendency ``-grad(nu_row lap(div(u, v)))``.

    nu_row = nu_div4_scale * CAM_DIV4_RATE * area_row**2 / dt [m^4/s], one
    value per latitude row.  The one implementation: the tendency and the
    construction-time stability check (:func:`div4_filtered_spectrum`)
    both call it.
    """
    D = divergence_cgrid(u, v, grid, lat_pad=lat_pad)
    nu_row = (nu_div4_scale * CAM_DIV4_RATE
              * grid.area[:, 0] ** 2 / dt).astype(D.dtype)       # (n_lat,)
    psi = nu_row[:, None, None] * laplacian_cgrid(D, grid)
    return -gradient_x_cgrid(psi, grid), -gradient_y_cgrid(psi, grid)


def div4_filtered_spectrum(grid, dt, nu_div4_scale, mask_u, mask_v,
                           time_integrator):
    """Linear stability of the polar-filtered div-4 damping under one RK step.

    Eigenvalues z = dt * eig(F_k B_k) per zonal wavenumber k, with B_k the
    k-block of :func:`div4_increment` (one level, impulse responses at
    longitude 0 Fourier-transformed in longitude; interior u faces and
    interior v faces, poles walled) and F_k the polar-filter masks
    ``mask_u`` (cell / u rows) and ``mask_v`` (v-face rows), which act on
    the increment as in the step.  The amplification |R(z)| comes from the
    model's own integrator (``dispatch_integrator`` on y' = z y, dt = 1),
    not a re-derived polynomial.

    Returns ``(most negative Re z, max |R(z)|)``; max |R| <= 1 means no
    mode of the damping grows (the non-divergent nullspace gives exactly 1).
    A necessary condition only: the advective terms are not included.

    ponytail: dense (n, n, n_lon) impulse response, n = 2 n_lat - 1; ~0.45 GB
    at n_lat 192.  Truncate to the stencil's few longitudes if a finer
    lat-lon grid ever runs div-4.
    """
    import numpy as np

    n_lat, n_lon = grid.n_lat, grid.n_lon
    n = 2 * n_lat - 1                     # n_lat u rows + (n_lat-1) v rows

    def incr(x):                          # x: (n, n_lon) -> increment, same shape
        u = jnp.concatenate([x[:n_lat], x[:n_lat, :1]], axis=1)  # closure col
        v = jnp.zeros((n_lat + 1, n_lon), x.dtype).at[1:-1].set(x[n_lat:])
        du, dv = div4_increment(u[..., None], v[..., None], grid,
                                nu_div4_scale, dt)
        return jnp.concatenate([du[:, :-1, 0], dv[1:-1, :, 0]], axis=0)

    imp = jnp.zeros((n, n, n_lon)).at[jnp.arange(n), jnp.arange(n), 0].set(1.0)
    resp = np.asarray(jax.vmap(incr)(imp), dtype=np.float64)   # (in, out, lon)
    B = np.fft.rfft(resp, axis=-1).transpose(2, 1, 0)          # (k, out, in)
    mu, mv = np.asarray(mask_u), np.asarray(mask_v)
    z = np.stack([np.linalg.eigvals(
        dt * np.concatenate([mu[:, k], mv[1:-1, k]])[:, None] * B[k])
        for k in range(n_lon // 2 + 1)])
    z_j = jnp.asarray(z.ravel(), dtype=jnp.complex128
                      if jax.config.jax_enable_x64 else jnp.complex64)
    amp = np.abs(np.asarray(dispatch_integrator(
        jnp.ones_like(z_j), lambda y: z_j * y, 1.0, time_integrator)))
    return float(z.real.min()), float(amp.max())


# Largest SSP/RK amplification the construction check accepts: the
# non-divergent nullspace gives exactly 1, so only round-off is allowed.
# Measured nullspace excess (#2820): <= 4.2e-15 with x64, <= 5.1e-6 without
# (96x48 / 64x32 / 48x24, five integrators).  Votes 2026-12-14, author +
# GLM + codex unanimous: 1e-9 (x64) and 1e-4 (fp32, 20x margin).
DIV4_MAX_AMPLIFICATION = 1.0 + 1e-9
DIV4_MAX_AMPLIFICATION_FP32 = 1.0 + 1e-4


def div4_check_applies(grid) -> bool:
    """True when :func:`div4_filtered_spectrum` sees the real operator: the
    halo backend is local and ``grid`` spans the globe (poles to poles, all
    longitudes).  On an MPI / SPMD band the operators exchange halos and the
    band's ends are not walls, so the check cannot run there."""
    import math
    lat_v = grid.lat_v
    return (get_halo_backend() == "local"
            and math.isclose(float(lat_v[0]), -0.5 * math.pi, abs_tol=1e-6)
            and math.isclose(float(lat_v[-1]), 0.5 * math.pi, abs_tol=1e-6)
            and math.isclose(grid.n_lon * float(grid.dlon), 2.0 * math.pi,
                             abs_tol=1e-6))


def latlon_dissipation(du_dt, dv_dt, dT_dt, u, v, T, p_s, grid, sigma_coord,
                        config, dt, _hybrid, lat_pad=None, *,
                        return_damping: bool = False):
    """Add the optional del-2 / del-4 / div-4 damping and the top sponge,
    and (``config.frictional_heating``) the heating that returns the KE that
    momentum damping removes (:func:`latlon_frictional_heating`)."""
    _lat_pad = lat_pad
    if config.A_h_T_form not in ("mass_flux", "cam3"):
        raise ValueError(
            f"A_h_T_form must be 'mass_flux' or 'cam3', got "
            f"{config.A_h_T_form!r}")
    _heat = frictional_heating_active(config)
    _track_damp = _heat or return_damping
    if _track_damp:
        # Accumulate the damping's momentum increment on its own (from zero)
        # so the heating sees exactly the delivered damping tendency.
        du_in, dv_in = du_dt, dv_dt
        du_dt, dv_dt = jnp.zeros_like(du_in), jnp.zeros_like(dv_in)
    # --- 13. Diffusion (optional) ---
    if config.A_h > 0.0:
        lap_u, lap_v = vector_laplacian_cgrid(u, v, grid)
        du_dt = du_dt + config.A_h * lap_u
        dv_dt = dv_dt + config.A_h * lap_v
        if config.A_h_T_form == "mass_flux":
            dT_dt = dT_dt + latlon_mass_flux_T_diffusion(
                T, p_s, grid, sigma_coord, _hybrid, config.A_h,
                pressure_surfaces=config.A_h_pressure_surfaces,
                lat_pad=_lat_pad)
        else:   # "cam3" (validated above)
            lap_T = laplacian_cgrid(T, grid)
            if config.A_h_pressure_surfaces:
                # Opt-in partial correction to pressure surfaces (CAM3 eq.
                # 3.80, see the config field): lap_p T = lap_eta T
                # - (pi B dT/dp) lap(ln pi).  Isothermal columns: dT/dp = 0.
                lap_lnps = laplacian_cgrid(
                    jnp.log(p_s)[..., jnp.newaxis], grid)
                lap_T = lap_T - cam_pi_B_dT_dp(T, p_s, sigma_coord) * lap_lnps
            dT_dt = dT_dt + config.A_h * lap_T

    # --- 13a. Biharmonic hyperdiffusion (optional) ---
    # SIGN: lap(lap) of a Fourier mode is +k^4, so -nu*lap(lap(f)) decays it.
    # T uses the layer-mass-weighted form -(1/dp) lap(dp * nu * lap(T)):
    # sum(dp * dT * area) telescopes to zero (global heat conserved) and
    # sum(dp * T * dT * area) = -sum(dp * nu * lap(T)^2 * area) <= 0.
    if config.nu_del4 > 0.0:
        if dt is None:
            raise ValueError(
                "latlon_legacy_pe_tendencies: nu_del4 > 0 requires "
                "the dt argument (the per-row pole stability cap needs it).")
        nu_u, nu_v = nu_del4_row_profiles(
            grid, config.nu_del4, config.nu_del4_cfl_frac, dt)
        lap_u, lap_v = vector_laplacian_cgrid(u, v, grid)
        lap2_u, lap2_v = vector_laplacian_cgrid(lap_u, lap_v, grid)
        du_dt = du_dt - nu_u[..., None] * lap2_u
        dv_dt = dv_dt - nu_v[..., None] * lap2_v
        dp_T = dp_from_hybrid(sigma_coord, p_s) if _hybrid else (
            p_s[..., None] * sigma_coord.dsigma.astype(p_s.dtype))
        flux_T = dp_T * nu_u[..., None] * laplacian_cgrid(T, grid)
        dT_dt = dT_dt - laplacian_cgrid(flux_T, grid) / dp_T

    # --- 13a'. Divergence-selective del-4 damping (CAM-FV ldiv4) ---
    # SIGN: (du, dv) -= grad(nu * lap(D)), D = div(u, v).  The divergence of
    # that increment is -lap(nu lap D); for constant nu a Fourier mode of D
    # (lap -> -k^2) decays at nu k^4.  Non-divergent flow (D = 0) gets
    # exactly zero.  nu is per latitude ROW (cell area squared), inside the
    # final gradient as in CAM.  It runs at every RK stage, so the polar
    # filter of du/dv covers it (without the filter the pole rows are
    # unstable).  Off (0.0) adds nothing: byte-identical.
    if config.nu_div4_scale > 0.0:
        if dt is None:
            raise ValueError(
                "latlon_legacy_pe_tendencies: nu_div4_scale > 0 "
                "requires the dt argument (the coefficient is 0.01*area^2/dt).")
        du4, dv4 = div4_increment(u, v, grid, config.nu_div4_scale, dt,
                                  lat_pad=_lat_pad)
        du_dt = du_dt + du4
        dv_dt = dv_dt + dv4

    # --- 13b. Top sponge (Rayleigh damping increasing toward the lid, #836) ---
    # Absorb upward-propagating gravity-wave / convective energy that would else
    # reflect off the rigid model lid and contaminate the upper levels.  Gated on
    # config.sponge_coeff (0 -> OFF, byte-identical).  Reuse the SHARED
    # sponge_profile (no re-derivation): it ramps 0 -> sponge_coeff over the top
    # sponge_width_m metres, so feed it a log-pressure height proxy
    # z = -H_scale * ln(sigma_full), which increases UPWARD (small sigma = high
    # altitude).  SIGN: du/dt gets a -k*u term with k >= 0 -> damps u toward REST
    # (an absorbing sponge, matching the compressible core's -sponge*w); level-
    # only profile broadcasts over the horizontal (u/v have level as the last
    # axis).  OFF path adds nothing, so production stays bit-for-bit unchanged.
    if config.sponge_coeff > 0.0:
        z_full = -config.sponge_scale_height_m * jnp.log(
            jnp.clip(sigma_coord.sigma_full, 1e-30, None))  # (nlev,), up = large z
        H_top = z_full[0]   # top level has the smallest sigma -> the largest z
        spge = sponge_profile(
            z_full, H_top, config.sponge_width_m, config.sponge_coeff,
            shape=config.sponge_shape,
        ).astype(du_dt.dtype)   # (nlev,), 0 below the sponge base
        du_dt = du_dt - spge * u
        dv_dt = dv_dt - spge * v
    if _track_damp:
        D_u, D_v = du_dt, dv_dt
        if _heat:
            dT_dt = dT_dt + latlon_frictional_heating(
                u, v, D_u, D_v, grid, lat_pad=_lat_pad).astype(dT_dt.dtype)
        du_dt, dv_dt = du_in + D_u, dv_in + D_v
        if return_damping:
            return du_dt, dv_dt, dT_dt, D_u, D_v
    return du_dt, dv_dt, dT_dt


def latlon_pole_bc(dv_dt, config):
    """Zero the meridional tendency on the physical-pole v faces."""

    # Enforce zero tendency at poles (wall BC) so that intermediate RK
    # stages never see nonzero v at poles feeding into divergence/Coriolis.
    # Rank-aware via config.pole_v_bc — under latitude-band MPI, only the
    # boundary ranks zero the actual global poles; interior ranks pass
    # through unchanged (their band-edge v-faces are shared with the
    # neighbour rank and kept consistent by halo exchange).
    #
    # Under single-program lat-band SPMD the SAME compiled body runs on every
    # band, so config.pole_v_bc is (True, True) on ALL bands — the static
    # _zero_v_at_pole would then zero every INTERIOR band cut's v-row (the
    # SPMD-blind bug: the cut v-tendency was wrong by ~1e-3 while interior
    # rows were machine-exact).  Select the physical-pole zeroing per band via
    # the traced axis_index masks; interior cuts pass through so their cut row
    # keeps the cross-band meridional v-tendency (function-scope import:
    # atmosphere -> core.parallel; returns None off the SPMD backend).
    _spmd_pm = spmd_pole_end_masks()
    if _spmd_pm is not None:
        dv_dt = apply_pole_end_masks(
            dv_dt, _spmd_pm, offset=config.pole_v_bc_offset)
    else:
        dv_dt = _zero_v_at_pole(
            dv_dt,
            south=config.pole_v_bc[0],
            north=config.pole_v_bc[1],
            offset=config.pole_v_bc_offset,
        )
    return dv_dt


def latlon_legacy_pe_tendencies(
    state: CGridLatLonHydrostaticState,
    grid: LatLonGrid,
    sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
    config: CGridLatLonPrimitiveEquationConfig = CGridLatLonPrimitiveEquationConfig(),
    *,
    geom_pads: tuple | None = None,
    dt=None,
    include_host_omega=False,
    return_damping: bool = False,
):
    """Compute hydrostatic PE tendencies on the lat-lon C-grid.

    The shared PE core's ``"legacy"`` vertical form on this grid (call it
    through ``primitive_eq_generic.cgrid_latlon_pe_tendencies``); TEMPORARY,
    kept for comparability, retired after the A/B.  KNOWN DEFECTS: #930 (the
    split vertical temperature transport leaves a 2dz dry-adiabat residual)
    and the in-tendency ``T_min`` floor (a hard clip: not conserving, not
    smooth).

    Supports both pure sigma and hybrid sigma-pressure vertical coordinates.

    Parameters
    ----------
    state : CGridLatLonHydrostaticState
    grid : LatLonGrid
    sigma_coord : SigmaCoordinate or HybridSigmaPressureCoordinate
    config : CGridLatLonPrimitiveEquationConfig
    geom_pads : tuple, optional
        ``(lat_pad, lat_pad_pole, cos_lat_pad)`` — the three precomputed
        stage-invariant 1-D geometry pads, exactly
        ``pad_with_pole_bc_lat(grid.lat, 1, 0, 0)``,
        ``pad_with_pole_bc_lat(grid.lat, 1, -pi/2, +pi/2)`` and
        ``pad_with_pole_bc_lat(grid.cos_lat, 1, 0, 0)``.  Supplied by the
        SPMD band step (built once from the GLOBAL grid, sliced per band)
        so the per-stage scalar-row collective-permutes are skipped;
        ``None`` (every other lane) keeps the in-operator pads
        byte-identical.
    dt : float, optional
        Step length [s]; required only when ``config.nu_del4 > 0`` (sizes the
        per-row pole stability cap of the hyperdiffusion) or
        ``config.nu_div4_scale > 0`` (the div-4 rate 0.01*area^2/dt).

    Returns
    -------
    (du_dt, dv_dt, dT_dt, dp_s_dt, tracer_tends)
        Tendencies at (lon faces, lat faces, cell centers, cell centers,
        dict of cell-center tracer tendencies).
    """
    u, v, T, p_s, phis = state.u, state.v, state.T, state.p_s, state.phis
    tracers = state.tracers

    _lat_pad, _lat_pad_pole, _cos_lat_pad = (
        geom_pads if geom_pads is not None else (None, None, None))

    R_d = constants.R_d
    kappa = constants.kappa

    _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    # Vertical T transport (hybrid): "sb" (the "auto" default, user decision
    # 2026-11-26) = the centred Simmons-Burridge form, "upwind" = the old
    # first-order donor cell.  Sigma keeps upwind.
    _vert_scheme = resolve_latlon_vert_scheme(
        config.vert_advection_scheme, "legacy", _hybrid)

    # Positivity protections
    T = jnp.maximum(T, config.T_min)
    p_s = jnp.clip(p_s, config.p_floor, config.p_ceil)

    # --- 1. Pressure at full levels ---
    if _hybrid:
        p_full = pressure_from_hybrid(sigma_coord, p_s)
        dp = dp_from_hybrid(sigma_coord, p_s)
    else:
        p_full = pressure_from_sigma(sigma_coord.sigma_full, p_s)

    # Moisture enters buoyancy (CAM-EUL/CAM-FV): T_v in the hydrostatic
    # geopotential, the PGF and the omega-alpha conversion (dry c_p); the
    # advected variable stays T.  No q_v: Tv IS T (the dry path, bitwise).
    Tv = moist_density_temperature(T, tracers, config.condensate_species)
    _is_moist = Tv is not T

    # --- 2. Geopotential via hydrostatic integration ---
    if _hybrid:
        Phi = compute_geopotential_hybrid(Tv, p_s, sigma_coord, phis)
    else:
        Phi = compute_geopotential(Tv, p_s, sigma_coord, phis)

    # --- 3. KE at cell centres from C-grid face velocities ---
    u_c = _face_to_cell_u(u)
    v_c = _face_to_cell_v(v)
    KE = latlon_cell_ke(u_c, v_c, v, grid)   # pole rows: no wall-v=0 sample

    # --- 4. Bernoulli function B = Φ + KE ---
    B = Phi + KE

    # --- 5/6. Bernoulli + log-pressure gradients (batched at faces) ---
    # ``gradient_*_cgrid`` treats any trailing axis as a passive batch
    # (the per-lat ``cos_lat`` / ``dx_u`` metric broadcasts cleanly), so the
    # per-lane pressure field is concatenated onto ``B`` along the level
    # axis and each gradient runs ONCE on the batched tensor:
    #   sigma:  [B (nlev), ln_ps (1)]        -> (n_lat, n_lon, nlev+1)
    #   hybrid: [B (nlev), ln p^SB (nlev)]   -> (n_lat, n_lon, 2*nlev)
    # Multiple gradient calls collapse to 2 (one batched x + one batched y).
    #
    # #1029 (hybrid only): the momentum pressure-gradient correction
    # differences the SB81 full-level log-pressure ``ln p_k =
    # ln p_{k+1/2} - alpha_k`` — the SAME half-level construction the
    # geopotential integrates — so ``-grad(Phi) - R_d T grad(ln p)``
    # cancels discretely at uniform-T rest over terrain.  The analytic
    # ``hybrid_factor = B p_s / p`` it replaces is the LOCAL derivative
    # of a DIFFERENT p(p_s) (arithmetic full-level mean), which does not
    # match the finite-difference secant of the nonlinear SB81 Phi(p_s)
    # and left an O(slope) spurious force (the #1029 seed).  The SB81
    # gradients feed BOTH the momentum correction and the thermodynamic
    # ``v . grad_eta(ln p)`` conversion (one shared discrete field — see
    # section 11), so the hybrid lane neither carries nor differences a
    # ``ln p_s`` channel.
    n_lat_g, n_lon_g, nlev_g = B.shape
    if _hybrid:
        lnp_sb = sb81_full_level_ln_p(sigma_coord, p_s)  # (n_lat, n_lon, nlev)
        _Bln_stack = jnp.concatenate(
            [B, lnp_sb], axis=-1,
        )  # (n_lat, n_lon, 2*nlev)
    else:
        ln_ps = jnp.log(p_s)
        _Bln_stack = jnp.concatenate(
            [B, ln_ps[..., jnp.newaxis]], axis=-1,
        )  # (n_lat, n_lon, nlev+1)
    # --- Packed per-stage exchange epoch (packing-plan bucket A; opt-in
    # ``LEGOESM_LATLON_PACKED_EXCHANGE=1``, armed 1-D lat-band SPMD mesh
    # only).  Merges the three per-stage exchanges whose operands are all
    # live here — P1 the ``[B|ln p]`` gradient-stack fold pad (halo 1,
    # gradient_y_cgrid), P4 the PPM T-advection fold pad (halo 3), and P2
    # the fused wall-BC entry pad (T, u, dp[, p_s], halo 1) — into ONE
    # north+south ppermute pair per RK stage: raw un-lon-padded edge rows
    # ride one buffer per dtype group; wall constants / pole folds / lon
    # wrap are applied locally after receipt (bit-exact — see
    # ``make_latlon_band_packed_pad_body``).  NOT merged: (a) the
    # sigma_dot / mass-flux v-interp exchange below — its operand is built
    # from div(dp*v), which needs the padded dp of THIS epoch first; (b)
    # the step-entry ``v_lower`` boundary-row ppermute
    # (``reconstruct_vface_lower``) — its OUTPUT feeds the KE inside B
    # upstream of this epoch, so merging would be cyclic.  T rides the
    # epoch twice (fold h2 + wall h1; one duplicated row per direction,
    # zero extra collectives) to keep the per-field unpacking uniform.
    # Default OFF: the legacy per-exchange pads below, byte-identical.
    _packed_mesh = packed_exchange_mesh()
    _Bln_pad = None
    _T_ppm_pad = None
    if _packed_mesh is not None:
        if _hybrid:
            _ps3 = p_s[..., jnp.newaxis]
            _wall_ins = (T, u, dp, _ps3)
        else:
            # Same expression as the legacy sigma branch below (dtype
            # pinned to p_s — see the comment there); built early so its
            # ghost rows ride this epoch.
            dp = p_s[..., jnp.newaxis] * sigma_coord.dsigma.astype(p_s.dtype)
            _wall_ins = (T, u, dp)
        # PPM T advection needs halo 3; the gradient fallback reads halo 2.
        _T_halo = 3 if config.use_ppm_transport else 2
        _packed_specs = (("fold", 1, False), ("fold", _T_halo, False)) + (
            ("wall", 1, 0.0, 0.0),) * len(_wall_ins)
        _packed_out = make_latlon_band_packed_pad_body(
            _packed_mesh, _packed_specs)(_Bln_stack, T, *_wall_ins)
        _Bln_pad, _T_ppm_pad = _packed_out[0], _packed_out[1]
        if _hybrid:
            (_T_lat_pad, _u_lat_pad, _dp_lat_pad,
             _ps_lat_pad) = _packed_out[2:]
        else:
            _T_lat_pad, _u_lat_pad, _dp_lat_pad = _packed_out[2:]

    _dBln_dx = gradient_x_cgrid(_Bln_stack, grid)  # (n_lat, n_lon+1, ...)
    _dBln_dy = gradient_y_cgrid(                   # (n_lat+1, n_lon, ...)
        _Bln_stack, grid, f_padded=_Bln_pad)
    dB_dx = _dBln_dx[..., :nlev_g]
    dB_dy = _dBln_dy[..., :nlev_g]
    if _hybrid:
        dlnpsb_dx = _dBln_dx[..., nlev_g:]  # (n_lat, n_lon+1, nlev)
        dlnpsb_dy = _dBln_dy[..., nlev_g:]  # (n_lat+1, n_lon, nlev)
        dln_dx = dln_dy = None  # hybrid: no ln p_s gradient consumer left
    else:
        dln_dx = _dBln_dx[..., -1]   # squeeze trailing-1 → (n_lat, n_lon+1)
        dln_dy = _dBln_dy[..., -1]

    # Cell→face interps: the v-face (latitude) direction uses the
    # halo-aware variant so a band's end faces — which are interior
    # partition cuts under latitude-band MPI, not poles — receive the
    # serial interior average across the cut (AD-safe sendrecv) instead
    # of the legacy pole edge-copy.  Serial / single-rank behaviour is
    # bit-identical (the helper falls back to ``interp_cell_to_vface``).
    # The u-face (longitude) direction never needs a halo variant: lon
    # is periodic and fully rank-local under band decomposition.
    # Fused entry-level lat pads (audit lever O4; atm census probe
    # 8460424, fusion-completion round 8463739): ONE sendrecv pair per
    # cut carries every ENTRY-KNOWN field needing v-face-interp ghost
    # rows — T, u (consumed twice: curl circulation + the
    # absolute-vorticity 4-pt u->v-face average), the layer thickness
    # dp (hybrid: dA+dB*p_s from entry; sigma: p_s*dsigma built here),
    # and on the hybrid lane also p_s.  Only the
    # sigma_dot / mass-flux v-interps stay separate: they depend on
    # div(dp*v), which needs the padded dp first.  Census (np=2 LL32
    # dry): 9 -> 6 per-step exchanges on the sigma path.  Serial/local
    # backend: per-field jnp.pads, value-identical (unused ones are
    # dead-code-eliminated).
    if _packed_mesh is not None:
        # Entry pads already produced by the packed exchange epoch above.
        pass
    elif _hybrid:
        # #1029: BOTH the momentum correction and the thermodynamic
        # ``v . grad(ln p)`` conversion difference the SB81 ``ln p_k``
        # face gradients from section 5/6, so the analytic
        # ``hybrid_factor`` no longer exists on this lane and nothing of
        # it rides this pad.
        _ps3 = p_s[..., jnp.newaxis]
        (_T_lat_pad, _u_lat_pad, _dp_lat_pad,
         _ps_lat_pad) = pad_with_pole_bc_lat_multi(
            (T, u, dp, _ps3), halo=1)
    else:
        # Sigma-coord layer thickness, hoisted from the continuity
        # branch below so its ghost rows ride the entry exchange.
        # dtype-pinned to p_s: under the default fp32 PrecisionPolicy
        # the sigma arrays are float32 while the state is float64, and
        # a stray f32 dp SPLITS the fused exchange into two dtype
        # groups (census 8463821: fused[3f/2g|f64,f64,f32]) — one
        # extra sendrecv pair per cut per stage.  astype is a no-op
        # when dtypes already match.
        dp = p_s[..., jnp.newaxis] * sigma_coord.dsigma.astype(p_s.dtype)
        _T_lat_pad, _u_lat_pad, _dp_lat_pad = pad_with_pole_bc_lat_multi(
            (T, u, dp), halo=1)

    # PGF face temperatures: T_v (the halo pad is T's; a moist T_v pads itself)
    T_u = interp_cell_to_uface(Tv)
    T_v = (interp_cell_to_vface_halo(T, f_pad=_T_lat_pad) if not _is_moist
           else interp_cell_to_vface_halo(Tv))

    # Momentum pressure-gradient correction ``-R_d T grad_eta(ln p)``:
    # sigma:  grad_eta(ln p) = grad(ln p_s) — exact.
    # hybrid: grad_eta(ln p) = grad(ln p_{k+1/2} - alpha_k), the discrete
    #   gradient of the SB81 full-level log-pressure built from the SAME
    #   half-level construction as Phi (#1029) — replaces the analytic
    #   ``(B p_s/p) grad(ln p_s)`` factor, which is not the secant derivative
    #   of the discrete Phi(p_s) and spuriously accelerates a rest state over
    #   terrain.
    if _hybrid:
        pg_corr_x = R_d * T_u * dlnpsb_dx
        pg_corr_y = R_d * T_v * dlnpsb_dy
    else:
        pg_corr_x = R_d * T_u * dln_dx[:, :, jnp.newaxis]
        pg_corr_y = R_d * T_v * dln_dy[:, :, jnp.newaxis]

    # --- 7. Momentum tendencies ---
    du_dt = -(dB_dx + pg_corr_x)
    dv_dt = -(dB_dy + pg_corr_y)

    # --- 8. Coriolis using absolute vorticity (ζ+f) ---
    cor_u, cor_v = absolute_vorticity_coriolis(
        u, v, grid, u_lat_pad=_u_lat_pad,
        lat_pad=_lat_pad, lat_pad_pole=_lat_pad_pole,
        cos_lat_pad=_cos_lat_pad,
    )
    du_dt = du_dt + cor_u
    dv_dt = dv_dt + cor_v

    # --- 9. Surface pressure tendency and vertical motion ---
    # Both branches use flux-form continuity: sum_k div(dp_k * v).
    # This differs from the advective form p_s * div(v) when p_s has
    # horizontal gradients (which is always the case in practice).

    # Iter-54: precompute the cumsum of ``div_dp`` once and reuse it
    # both for ``D_total_p = sum(div_dp)`` (the surface-pressure
    # tendency) and for the sigma_dot / mass_flux integration below.
    # Saves one cross-shard reduction per RK3 stage in each branch on
    # any horizontal sharding (lat-lon mesh).
    if _hybrid:
        # Hybrid closure: dp = dA + dB * p_s varies horizontally.
        dp_u = interp_cell_to_uface(dp)  # (n_lat, n_lon+1, nlev)
        dp_v = interp_cell_to_vface_halo(  # (n_lat+1, n_lon, nlev)
            dp, f_pad=_dp_lat_pad)
        _u_mass, _v_mass = dp_u * u, dp_v * v
        div_dp = divergence_cgrid(_u_mass, _v_mass, grid,
                                  lat_pad=_lat_pad)  # (n_lat, n_lon, nlev)
        _cumsum_dp = jnp.cumsum(div_dp, axis=-1)  # (n_lat, n_lon, nlev)
        D_total_p = _cumsum_dp[..., -1]
        dp_s_dt = -D_total_p / sigma_coord.B_range
    else:
        sigma_top = sigma_coord.sigma_half[0]
        sigma_range = 1.0 - sigma_top
        # Flux-form: div(dp_k * v); dp = p_s * dsigma_k built at the
        # fused entry pad above so its ghost rows shared the entry
        # exchange.
        dp_u = interp_cell_to_uface(dp)  # (n_lat, n_lon+1, nlev)
        dp_v = interp_cell_to_vface_halo(  # (n_lat+1, n_lon, nlev)
            dp, f_pad=_dp_lat_pad)
        _u_mass, _v_mass = dp_u * u, dp_v * v
        div_dp = divergence_cgrid(_u_mass, _v_mass, grid,
                                  lat_pad=_lat_pad)  # (n_lat, n_lon, nlev)
        _cumsum_dp = jnp.cumsum(div_dp, axis=-1)  # (n_lat, n_lon, nlev)
        D_total_p = _cumsum_dp[..., -1]
        dp_s_dt = -D_total_p / sigma_range

    # RAW continuity diagnosis, captured BEFORE any zero-mean correction:
    # the SB81 moving-top conversion term (section 11) rests on the exact
    # continuity identity F_top=0 + dp_s_dt = -D_total/B_range, which a
    # globally corrected dp_s_dt would break (codex #1029 r1 a3).  The
    # PROGNOSTIC surface-pressure update keeps the corrected field.
    _dp_s_dt_raw = dp_s_dt

    # Apply zero-mean correction only when the post-step mass fixer is OFF.
    # When fix_mass=True the mass fixer already corrects the global integral,
    # and applying both creates a double-correction artifact.
    if config.zero_mean_ps_tendency and not config.fix_mass:
        dp_s_dt = zero_mean_tendency(dp_s_dt, grid)

    # --- 10. Vertical advection ---
    # Compute vertical advection directly at face positions to avoid the
    # smoothing from a cell-center round-trip.  sigma_dot/mass_flux are
    # interpolated to u-face and v-face locations first.
    if _hybrid:
        # Build mass flux from the corrected div(dp*v) closure (div_dp), NOT
        # from div(v)*dp which is what compute_mass_flux_hybrid's INTERNAL
        # div_dp uses.  The integration + boundary closure is the shared
        # compute_mass_flux_from_cumsum; we feed it the flux-form cumsum
        # precomputed above (iter-54 reuse — no extra cross-shard reduction).
        mass_flux = compute_mass_flux_from_cumsum(
            _cumsum_dp, D_total_p[..., jnp.newaxis], sigma_coord)
        mf_u = interp_cell_to_uface(mass_flux)
        # mass_flux depends on div(dp*v) -> cannot join the entry pad.
        mf_v = interp_cell_to_vface_halo(mass_flux)
        ps_u = interp_cell_to_uface(p_s[..., jnp.newaxis])[..., 0]
        ps_v = interp_cell_to_vface_halo(
            p_s[..., jnp.newaxis], f_pad=_ps_lat_pad)[..., 0]
        du_dt = du_dt + vertical_advection_hybrid(u, mf_u, ps_u, sigma_coord)
        dv_dt = dv_dt + vertical_advection_hybrid(v, mf_v, ps_v, sigma_coord)
        # T: SB81 centred (CAM-EUL; the ico lane's hybrid "sb") by default,
        # paired with the SB81 alpha omega/p conversion below; momentum
        # stays upwind (as on the ico lane).  The first-order upwind T form
        # drifted the level-mean T linearly in the wave amplitude (DCMIP
        # 2012 3-1: lid +0.041 K, surface -0.026 K in 1 h).
        _vadv_T = (vertical_advection_hybrid_sb if _vert_scheme == "sb"
                   else vertical_advection_hybrid)
        vert_adv_T = _vadv_T(T, mass_flux, p_s, sigma_coord)
    else:
        # Flux-form sigma_dot consistent with mass-flux continuity:
        # σ̇_{k+1/2} = [frac_k · D_total_p - cumsum_k(div(dp·v))] / p_s
        # Iter-54: reuse the cumsum precomputed for D_total_p above.
        # Single-sourced closure (shared with the cube + MPAS PE dycores);
        # bit-identical to the previous inline form — the surface element
        # was exact cancellation D_total_p − D_total_p (frac[-1] = 1), which
        # the shared drop-last + (1,1)-pad closure replaces with literal 0.
        sigma_dot = compute_sigma_dot_from_cumsum(
            _cumsum_dp, D_total_p[..., jnp.newaxis], p_s, sigma_coord,
        )
        sd_u = interp_cell_to_uface(sigma_dot)
        sd_v = interp_cell_to_vface_halo(sigma_dot)
        du_dt = du_dt + vertical_advection(u, sd_u, sigma_coord)
        dv_dt = dv_dt + vertical_advection(v, sd_v, sigma_coord)
        vert_adv_T = vertical_advection(T, sigma_dot, sigma_coord)

    # --- 11. Temperature equation ---
    if config.use_ppm_transport:
        # C-grid PPM advection of T (4th-order, shared operator).
        # ``q_pad``: the packed epoch's halo-3 fold pad of T (None off the
        # packed path — the operator pads internally, byte-identical).
        horiz_adv_T = cgrid_fv_scalar_advection_latlon_3d(
            T, u, v, grid, q_pad=_T_ppm_pad)
    else:
        # Cell-centered gradient advection (fallback) — 3D-native variants
        # share one halo pad + PPM reconstruction across all levels.
        # Pre-pad T once so both gradient calls share the halo (or reuse
        # the packed epoch's halo-2 fold pad — same pad, same bits).
        _T_pad_h2 = (_T_ppm_pad if _T_ppm_pad is not None
                     else pad_halo_latlon_3d(T, halo=2))
        # iter-169: use the imported aliases (lines 92-93) — bare
        # ``fv_gradient_lon_3d`` would F821 NameError at runtime.
        dT_dx = _fv_gradient_lon_3d(T, grid, padded=_T_pad_h2)
        dT_dy = _fv_gradient_lat_3d(T, grid, padded=_T_pad_h2)
        horiz_adv_T = -(u_c * dT_dx + v_c * dT_dy)

    # Adiabatic heating: κ T (ω/p + v·∇_η(ln p))
    # The v·∇_η(ln p) term is the horizontal pressure-gradient correction
    # to the thermodynamic equation (Simmons & Burridge 1981).
    if _hybrid and config.sb81_omega_conversion:
        # #1029 ω-side (default ON): SB81 α-weighted dynamic conversion
        #   (ω/p)_k^dyn = -(1/Δp_k)[L_k Σ_{j<k}C_j + α_k C_k],
        # built from the SAME flux-form cumsum as continuity (iter-54
        # reuse) and the SAME sb81_halflevel_construction as Phi and the
        # ln p^SB gradients — the LAST piece of the one-convention chain
        # (momentum + v·∇ln p shared the SB81 field since PR #1215; the
        # arithmetic ω_full/p_full form below is a third convention).
        # ∂p/∂t and η̇∂p/∂η are contained in the cumsum (continuity);
        # _dp_s_dt_raw threads the exact moving-top term (nonzero only
        # for B_top != 0 sigma-like tops; RAW, pre-zero-mean — see the
        # capture at section 9); the advective v·∇ln p part is added
        # below (shared field).  Default OFF pending the #1029(b) lid
        # treatment — see the config-field comment.
        omega_over_p = sb81_omega_over_p_dyn(
            _cumsum_dp, sigma_coord, p_s, dp_s_dt=_dp_s_dt_raw)
        adiabatic = kappa * Tv * omega_over_p
    else:
        if _hybrid:
            omega = compute_omega_hybrid(mass_flux, p_s, dp_s_dt, sigma_coord)
        else:
            omega = compute_pressure_velocity(
                sigma_dot, p_s, dp_s_dt, sigma_coord)
        # Tiny epsilon prevents division by zero without suppressing physics
        # at the model top (the old p_floor=100 Pa clamp distorted heating
        # for all levels with p < 100 Pa).
        adiabatic = kappa * Tv * omega / (p_full + 1e-10)

    # v · grad_eta(ln p) at cell centres (average face gradients to centres).
    # #1029: the thermodynamic conversion MUST difference the SAME discrete
    # ln p field as the momentum PGF correction — sigma: grad(ln p_s);
    # hybrid: grad(ln p_{k+1/2} - alpha_k) (the SB81 full-level field).  A
    # mixed pairing (SB81 momentum + analytic ``B p_s/p`` thermo) is
    # rest-neutral but energetically inconsistent under flow over terrain:
    # the KE<->APE conversion then uses a DIFFERENT effective grad(ln p)
    # than the momentum work term, and the forced ``held_suarez_topo`` case
    # blows up by day ~13 (vs day 50+ pre-fix, same environment) — measured
    # 2026-07-19.  Hence one shared discrete field for both terms.
    if _hybrid:
        v_dot_grad_lnps = (u_c * _face_to_cell_u(dlnpsb_dx)
                           + v_c * _face_to_cell_v(dlnpsb_dy))
    else:
        dln_dx_cc = _face_to_cell_u(
            jnp.broadcast_to(dln_dx[:, :, jnp.newaxis], u.shape))
        dln_dy_cc = _face_to_cell_v(
            jnp.broadcast_to(dln_dy[:, :, jnp.newaxis], v.shape))
        v_dot_grad_lnps = u_c * dln_dx_cc + v_c * dln_dy_cc
    adiabatic = adiabatic + kappa * Tv * v_dot_grad_lnps
    if include_host_omega:
        # Dp/Dt at the full-level pressure A p0 + B p_s, whatever form the T
        # equation above uses: the continuity part + B v . grad p_s
        if _hybrid:
            b, omega = sigma_coord.B_full, compute_omega_hybrid(
                mass_flux, p_s, _dp_s_dt_raw, sigma_coord)
        else:
            b, omega = sigma_coord.sigma_full, compute_pressure_velocity(
                sigma_dot, p_s, _dp_s_dt_raw, sigma_coord)
        ps3 = p_s[..., jnp.newaxis]
        omega = omega + b * (u_c * _face_to_cell_u(gradient_x_cgrid(ps3, grid))
                             + v_c * _face_to_cell_v(gradient_y_cgrid(ps3, grid)))

    dT_dt = horiz_adv_T + vert_adv_T + adiabatic
    tracer_tends = latlon_tracer_tendencies(
        tracers, u, v, u_c, v_c, dp_u, dp_v, div_dp, dp,
        mass_flux if _hybrid else sigma_dot, p_s, grid, sigma_coord,
        config, _hybrid, mass_flux_horiz=(_u_mass, _v_mass))

    if return_damping:
        du_dt, dv_dt, dT_dt, D_u, D_v = latlon_dissipation(
            du_dt, dv_dt, dT_dt, u, v, T, p_s, grid, sigma_coord, config, dt,
            _hybrid, lat_pad=_lat_pad, return_damping=True)
        D_v = latlon_pole_bc(D_v, config)
    else:
        du_dt, dv_dt, dT_dt = latlon_dissipation(
            du_dt, dv_dt, dT_dt, u, v, T, p_s, grid, sigma_coord, config, dt,
            _hybrid, lat_pad=_lat_pad)

    dv_dt = latlon_pole_bc(dv_dt, config)

    result = du_dt, dv_dt, dT_dt, dp_s_dt, tracer_tends
    if include_host_omega:
        result = (*result, omega)
    if return_damping:
        return (*result, (D_u, D_v))
    return result


# ==============================================================================
# Model class
# ==============================================================================

class CGridLatLonPrimitiveEquationModel(IntegrationMixin):
    """C-grid hydrostatic PE model on the latitude-longitude grid.

    Features:
    - Compact-stencil C-grid operators (no checkerboard mode).
    - Sadourny (1975) energy-conserving Coriolis.
    - Simmons-Burridge geopotential integration.
    - Conservative C-grid divergence for continuity.
    - Wall BC at poles (v = 0), periodic longitude.
    - Adapter to/from cell-centered HydrostaticState for physics coupling.

    Parameters
    ----------
    grid : LatLonGrid
    sigma_coord : SigmaCoordinate
    config : CGridLatLonPrimitiveEquationConfig, optional
    """

    def __init__(
        self,
        grid: LatLonGrid,
        sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
        config: CGridLatLonPrimitiveEquationConfig | None = None,
        dt: float = 600.0,
    ):
        self.grid = grid
        self.sigma_coord = sigma_coord
        self.config = config or CGridLatLonPrimitiveEquationConfig()
        if self.config.vertical_form == "auto":
            self.config = self.config._replace(
                vertical_form=resolve_latlon_vertical_form(self.config))
        if (self.config.vertical_form.startswith("as83")
                and self.config.vert_advection_scheme in ("sb", "upwind")):
            raise ValueError(
                f"vert_advection_scheme={self.config.vert_advection_scheme!r} "
                "selects the legacy / sb81_theta vertical T transport; "
                f"vertical_form={self.config.vertical_form!r} carries its own "
                "centred transport, so it would be inert (leave the scheme at "
                "'auto', or vertical_form='auto' keeps 'legacy' for it)")
        if is_tripolar(grid) or reads_stored_vface_metric(grid):
            # Setup-time refusal (codex merge review): both the AS83 core and
            # the frictional heating need the regular 1-D face metrics, and
            # used to fail only at the first tendency / heating call.  No
            # silent fallback (vote 2026-11-29: codex + author, refuse): the
            # user opts out of each energy-closing piece explicitly.
            _need = []
            if self.config.vertical_form.startswith("as83"):
                _need.append("vertical_form='legacy' (or 'sb81_theta')")
            if frictional_heating_active(self.config):
                _need.append("frictional_heating=False (the momentum "
                             "damping's KE loss is then not returned as heat)")
            if _need:
                raise ValueError(
                    "tripolar / stored 2-D v-face metric grid: the "
                    f"{'Arakawa-Suarez core' if self.config.vertical_form.startswith('as83') else 'frictional heating'}"
                    " needs the regular lat-lon face metrics; set "
                    + " and ".join(_need) + ".")
        if self.config.nu_div4_scale > 0.0 and not self.config.use_polar_filter:
            # Measured (Fourier-block eigen check of the damping on the 96x48
            # grid): worst eigenvalue x dt -149.6 with no filter, against the
            # SSP-RK3 real-axis limit ~-2.51; -0.67 / -0.83 with the filter
            # starting at 35.9 / 60 deg.  A smaller dt does not help: the
            # coefficient scales as 1/dt, so the per-step damping is fixed.
            raise ValueError(
                "nu_div4_scale > 0 needs use_polar_filter=True: the per-row "
                "div-4 coefficient 0.01*area^2/dt is unstable on the pole rows "
                "without the polar filter (measured at scale 1; a smaller dt "
                "does not help).")
        if (self.config.nu_div4_scale > 0.0
                and self.config.polar_filter_cutoff_deg
                > DIV4_MAX_POLAR_FILTER_CUTOFF_DEG):
            raise ValueError(
                "nu_div4_scale > 0 needs polar_filter_cutoff_deg <= "
                f"{DIV4_MAX_POLAR_FILTER_CUTOFF_DEG} (got "
                f"{self.config.polar_filter_cutoff_deg}): the div-4 damping's "
                "stability under the polar filter was measured only for a "
                "filter starting at 35.9041 and 60 deg.")
        if self.config.nu_div4_scale > 0.0 and not div4_check_applies(grid):
            # vote 2026-12-14 (#2820, author + codex; GLM: rebuild the
            # global grid): band-local grids skip the check, loudly.
            import logging
            logging.getLogger(__name__).warning(
                "nu_div4_scale > 0 on a band-local grid / non-local halo "
                "backend: the div-4 linear stability check did NOT run; "
                "construct the serial global model once with this dt to "
                "check it.")
        elif self.config.nu_div4_scale > 0.0:
            # #2820: the filter admits more zonal wavenumbers as dt shrinks
            # (k_cut ~ 1/dt) while dt * nu_row is fixed, so a SMALLER dt can
            # be unstable (96x48, 35.9 deg, SSP-RK3: stable at 450 s, max|R|
            # 4.5 at 150 s, NaN in 10 steps).  Check the real filtered
            # spectrum for this grid, dt, filter and integrator.
            _m = lambda v_face: compute_polar_filter_mask(
                grid, dt=dt,
                max_wave_speed=self.config.polar_filter_max_wave_speed,
                cutoff_lat_deg=self.config.polar_filter_cutoff_deg,
                is_v_face=v_face)
            _zmin, _amp = div4_filtered_spectrum(
                grid, float(dt), self.config.nu_div4_scale, _m(False),
                _m(True), self.config.time_integrator)
            _tol = (DIV4_MAX_AMPLIFICATION if jax.config.jax_enable_x64
                    else DIV4_MAX_AMPLIFICATION_FP32)
            if not _amp <= _tol:                 # NaN refuses too
                raise ValueError(
                    f"nu_div4_scale={self.config.nu_div4_scale} is linearly "
                    f"unstable at dt={float(dt)} s with "
                    f"time_integrator={self.config.time_integrator!r} and the "
                    f"polar filter from {self.config.polar_filter_cutoff_deg} "
                    f"deg: most negative Re(eig*dt) {_zmin:.3f}, max "
                    f"amplification {_amp:.3f} > 1.  Here a smaller dt makes "
                    "it worse (the filter passes more wavenumbers); use a larger "
                    "dt, a smaller nu_div4_scale, or an integrator with a "
                    "longer real-axis stability interval.")

        # Stash the constructor ``dt`` so callers downstream (notably
        # ``make_latlon_mpi_step`` rebuilding an MPI-aware model) can
        # recover it without falling back to the pole-cell ``_max_dt``
        # — Codex review Stage 3-E round 3 BLOCK caught the fallback
        # silently using ``_max_dt`` on direct-construction paths
        # where ``component_factory`` did not set ``effective_dt``.
        self.dt = float(dt)

        # Pole-cell CFL limit: dx_pole is the smallest cell on the grid.
        dx_pole = pole_cell_dx(grid)
        self._max_dt = cfl_max_dt(dx_pole, 300.0, cfl_number=0.8, ndim=1)

        # Precompute polar filter masks: one for cell-centered fields
        # (dT, dps, du after lon-trim, every tracer) and one for v-face
        # fields (dv).  The v-face mask is built against
        # ``grid.cos_lat_v`` + the half-cell-offset lat-interface
        # coordinates so the wavenumber cutoff matches the actual
        # v-face CFL — using the cell-centered mask on v-face indices
        # admits k modes the v-face CFL forbids (Codex review Stage
        # 3-E round 2 BLOCK #1).
        if self.config.use_polar_filter:
            self._polar_mask = compute_polar_filter_mask(
                grid, dt=dt,
                max_wave_speed=self.config.polar_filter_max_wave_speed,
                cutoff_lat_deg=self.config.polar_filter_cutoff_deg,
            )
            self._polar_mask_v = compute_polar_filter_mask(
                grid, dt=dt,
                max_wave_speed=self.config.polar_filter_max_wave_speed,
                cutoff_lat_deg=self.config.polar_filter_cutoff_deg,
                is_v_face=True,
            )
        else:
            self._polar_mask = None
            self._polar_mask_v = None

        # Cache for the last C-grid output state.  Keyed on Python id()
        # of (u, v, T, p_s, phis, tracers) arrays in the HydrostaticState.
        # When the returned state is passed back unmodified, the cache
        # avoids a lossy cell→face re-projection of winds.  However, the
        # cache is invalidated whenever ANY field is replaced (e.g. by
        # driver friction/smoothing, checkpoint restore, or _replace()).
        # In practice this means the cache only helps consecutive
        # step_with_physics() calls that do NOT modify the returned state
        # between steps.
        self._cgrid_cache_key: tuple | None = None
        self._cgrid_cache: CGridLatLonHydrostaticState | None = None

        # Operator-split physics carry (issue #413, mirrors the MPAS and
        # CDGrid PEs): ``step(..., phys_state=...)`` stashes the updated
        # ``PhysicsState`` here for the caller to feed back next step,
        # while ``step`` keeps returning the state only.
        self._phys_state = None

        # Anchored mass target (lazy: filled on first step when
        # ``anchor_mass_to_initial`` is True). Mirrors the cubed-sphere
        # ``CDGridPrimitiveEquationModel`` pattern so the per-step
        # additive correction is taken against an unchanging fp64 scalar
        # instead of the (potentially fp32-rounded) previous-step mass.
        self._target_mass: jax.Array | None = None



    def compute_mass(self, state: CGridLatLonHydrostaticState, grid=None) -> jax.Array:
        """Compute global DRY mass (the conservation fixer's target).

        Iter-12: use the fp64 budget accumulator unconditionally.
        ``_accumulation_dtype`` is fp32 under the default storage
        policy, so a 16k-cell reduction leaked ~N·eps noise into the
        anchored target and blocked sub-fp32 conservation even after
        iter-2's anchor wiring.
        """
        acc = conservation_accumulator()
        _grid = self.grid if grid is None else grid
        ps_dry = dry_surface_pressure(state.p_s, state.tracers or None, self.sigma_coord,
                                      water_names=("q_v",) + tuple(self.config.condensate_species))
        return jnp.sum(ps_dry.astype(acc) * _grid.area.astype(acc))

    def tendencies(self, state: CGridLatLonHydrostaticState):
        return cgrid_latlon_pe_tendencies(
            state, self.grid, self.sigma_coord, self.config, dt=self.dt,
            vertical_form=self.config.vertical_form,
        )

    def host_pressure_velocity(self, state, dt, *, grid=None, sigma_coord=None,
                               geom_pads=None):
        """Native full-level pressure velocity [Pa/s] at the physics state.

        KNOWN DIFFERENCE: native pressure velocity converted to w, not resolved.
        The dycore handles the omega/p and AS83 conversions (V129/V134).
        """
        return cgrid_latlon_pe_tendencies(
            state, self.grid if grid is None else grid,
            self.sigma_coord if sigma_coord is None else sigma_coord, self.config,
            geom_pads=geom_pads, dt=dt, include_host_omega=True)[-1]

    # ------------------------------------------------------------------
    # Internal C-grid stepping (raw-array CGridLatLonHydrostaticState)
    # ------------------------------------------------------------------

    def _call_physics(self, physics_fn, hs, phys_state=None, *,
                      grid=None, sigma_coord=None):
        """Call physics_fn with the correct contract and unwrap tuples.

        Supports both calling conventions used in the repo:
        - Legacy 3-arg: ``physics_fn(state, grid, sigma_coord)``
        - 1-arg closure: ``physics_fn(state)``

        When *phys_state* is supplied the 4-arg carry contract
        ``physics_fn(state, grid, sigma_coord, phys_state)`` is used
        (issue #413); a 3-arg-only physics_fn then fails loudly rather
        than silently dropping the carry.

        ``grid`` / ``sigma_coord`` default to ``self.*`` (serial). The lat-band
        SPMD body passes the BAND geometry so a lat-dependent physics (e.g.
        Held-Suarez ``T_eq``/``k_T``) sees the band's latitudes, not the global
        ones (a shape/value mismatch otherwise). Column-local physics is
        otherwise decomposition-invariant.

        Also unwraps ``(tendencies, aux)`` tuple returns from
        PhysicsModuleProtocol-style callables.
        """
        result = self._call_physics_raw(
            physics_fn, hs, phys_state, grid=grid, sigma_coord=sigma_coord)
        if type(result) is tuple:
            return result[0]
        return result

    def _call_physics_raw(self, physics_fn, hs, phys_state=None, *,
                          grid=None, sigma_coord=None):
        """As :meth:`_call_physics` but WITHOUT unwrapping the result —
        the carry-out evaluation needs ``result[1]``. ``grid`` / ``sigma_coord``
        default to ``self.*`` (serial / single-rank); the SPMD body passes the
        BAND grid so per-band physics is correct."""
        _grid = self.grid if grid is None else grid
        _sigma = self.sigma_coord if sigma_coord is None else sigma_coord
        if phys_state is not None:
            return physics_fn(hs, _grid, _sigma, phys_state)
        sig = inspect.signature(physics_fn)
        n_params = len(sig.parameters)
        if n_params >= 3:
            return physics_fn(hs, _grid, _sigma)
        return physics_fn(hs)

    @partial(jax.jit, static_argnums=(0, 4))
    def _step_cgrid(
        self,
        state: CGridLatLonHydrostaticState,
        dt: float,
        target_mass: jax.Array | None = None,
        physics_fn=None,
        phys_state=None,
        energy_pre=None,
    ) -> tuple:
        """Internal (JITTED): advance one step on C-grid state (raw arrays).

        Thin wrapper over :meth:`_step_cgrid_impl` with the model's own grid /
        sigma_coord / polar masks. The lat-band SPMD body calls
        ``_step_cgrid_impl`` directly with the BAND geometry (un-jitted, so the
        band grid stays a concrete value rather than a tracer).
        """
        return self._step_cgrid_impl(
            state, dt, target_mass, physics_fn, phys_state,
            energy_pre=energy_pre,
        )

    def _step_cgrid_impl(
        self,
        state: CGridLatLonHydrostaticState,
        dt: float,
        target_mass: jax.Array | None = None,
        physics_fn=None,
        phys_state=None,
        *,
        grid=None,
        sigma_coord=None,
        polar_mask=None,
        polar_mask_v=None,
        pole_v_bc_masks=None,
        geom_pads=None,
        energy_pre=None,
        include_host_omega=False,
    ) -> tuple:
        """Advance one step on C-grid state (raw arrays). UN-jitted.

        ``energy_pre``: the energy fixer's window START as cell-centre
        ``(T, u, v, p_s, phis)`` -- a cell-centre caller's own state, so its
        cell -> face projection is inside the closed window; ``None`` = the
        cell-centre view of ``state``.

        ``geom_pads``: optional ``(lat_pad, lat_pad_pole, cos_lat_pad)``
        precomputed stage-invariant geometry pads for the band grid,
        forwarded to :func:`cgrid_latlon_pe_tendencies` (SPMD
        band step only; ``None`` everywhere else — byte-identical).

        OPERATOR-SPLIT physics (user decision 2026-09-28, the MPAS-lane
        and production-model order): a dynamics-only RK step, then ONE
        physics evaluation on the post-dynamics state applied as an Euler
        increment (T, p_s, face-interpolated winds; tracers WITH their
        water mass through ``apply_physics_water_mass``, so rain leaves
        the column through p_s), the polar filter applied to the physics
        increments exactly as it was to the RK tendencies, v re-walled at
        the poles, then the safety rails with the DRY-mass fixer.  That
        one evaluation also yields the physics carry-out.  Before this
        the physics rode inside every RK stage and its water tendency
        was applied at fixed p_s: precipitated water stayed behind as dry
        air, and physics ran n_stages + 1 times per step.
        Returns ``(state_new, phys_state_out)``.

        ``grid`` / ``sigma_coord`` / ``polar_mask`` / ``polar_mask_v`` default
        to ``self.*`` (serial / single-rank).  The lat-band SPMD wrapper passes
        the BAND geometry + band polar masks so the whole step runs on the band;
        un-jitted because a nested ``jax.jit`` would trace ``grid`` as a tracer
        and crash the operators' trace-time static ``if`` / pole constructions.
        """
        if grid is None:
            grid = self.grid
        if sigma_coord is None:
            sigma_coord = self.sigma_coord
        if polar_mask is None:
            polar_mask = self._polar_mask
        if polar_mask_v is None:
            polar_mask_v = self._polar_mask_v
        state_c = cast_pytree(state, None, "compute")

        # Frictional heating (config.frictional_heating), built so that the
        # FINITE step conserves the discrete total energy (codex HIGH 1):
        #  * each RK stage gets the instantaneous heat H_i of its own damping
        #    increment D_i (after the polar filter, from the FILTERED D_i:
        #    heat from the raw increment, then filtered with dT, would not
        #    match the KE the delivered momentum loses, codex r1), so the
        #    bulk of the heat rides in the same T update as the dynamics;
        #  * the integrator also carries the step's damping increment
        #    dD = dt sum_i b_i D_i and heat dH = dt sum_i b_i H_i as auxiliary
        #    pytree leaves (any explicit RK scheme: they are blended exactly
        #    like the state);
        #  * after the step T gets dT_W - dH, c_pd dT_W = -W, W = dD . ubar
        #    the discrete work of the step's damping increment on the
        #    trapezoidal (midpoint) wind ubar = (u0 + u1)/2.  This is the
        #    exact discrete KE-change partition K(u1) - K(u0) = (dA + dD) .
        #    ubar (K quadratic; dA the non-damping increment): the damping's
        #    share closes to round-off whenever the damping acts alone
        #    (CAM-EUL's time-split diffusion heating K(u0) - K(u0 + dD)), and
        #    with other forcing it is second-order accurate to the coupled
        #    work -int D.u dt (local O(dt^3)); the endpoint form
        #    K(u1) - K(u1 - dD) would charge the damping the whole dA . dD
        #    cross term (O(dt^2) local, and can cool under a wind reversal,
        #    codex r2).  The stage heats alone leave a discrete budget error
        #    (RK truncation, ~u^2 (k dt)^4 / 8 per step for a linear sponge
        #    k: ~0.5 J/kg at k dt = 0.3).  When the wind REVERSES within a
        #    step (|non-damping increment| > |u|) a face's trapezoidal work
        #    can be ~0 or of either sign although the damping did work at
        #    every stage: K(u1) ~ K(u0) there, so the damping's share of the
        #    discrete KE change is ~0 and heating by the stage work would
        #    CREATE energy; the discrepancy is the O(dt^3) time truncation,
        #    not a budget leak (codex r3, kept by author vote).
        #  * the energy fixer (``energy_fixer``, after this) measures KE on
        #    the cell-centre winds (``gridded_energy_fixer_dT``, vote
        #    F15b-V1), not the TRiSK face KE this heating closes: with it on
        #    the GLOBAL mean heat is set by the fixer in its own norm (e.g.
        #    damping grid-scale KE invisible to the cell-centre norm is
        #    removed again as a uniform cooling) and the frictional heating
        #    sets the local placement; unchanged by this closure.
        _heat = frictional_heating_active(self.config)
        _cfg_tend = (self.config._replace(frictional_heating=False)
                     if _heat else self.config)
        _lat_pad = geom_pads[0] if geom_pads is not None else None
        _as83 = self.config.vertical_form.startswith("as83")
        _need_ke_weights = _heat or (
            self.config.energy_fixer and _as83 and energy_pre is None
        )
        _ke_weights = (
            latlon_face_ke_weights(grid, lat_pad=_lat_pad)
            if _need_ke_weights else None
        )
        _tend_has_return_damping = (
            _heat
            and "return_damping" in inspect.signature(cgrid_latlon_pe_tendencies).parameters
        )
        _polar_band = (
            polar_filter_untouched_band(polar_mask)
            if (polar_mask is not None and get_polar_filter_lon_gather() is None)
            else None
        )

        def _layer_dp(p_s):
            if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
                return dp_from_hybrid(sigma_coord, p_s)
            return p_s[..., jnp.newaxis] * sigma_coord.dsigma.astype(p_s.dtype)

        def _band_limit(H, p_s):
            # #2819: the heat must not bypass the polar filter (every other
            # T tendency is filtered, so nothing would damp its power above
            # the cutoff); projected keeping each row's layer heat.
            if polar_mask is None:
                return H
            return polar_band_limit_heat(H, _layer_dp(p_s), grid, polar_mask)

        def tendency_aux(s, *, return_mass_dq: bool = False):
            """``(tendency, aux)``; aux = (D_u, D_v, H) [m/s^2, K/s], the
            delivered damping increment and its heat (``None`` if off).
            When ``return_mass_dq=True``, tracer tendencies are returned
            directly as mass tendencies ``dQ/dt = dp*dq + q*dB*dps`` (cancelling
            the redundant divide/multiply by ``dp`` under polar filtering)."""
            # ``phis`` is static (#2704): the RK stage combinations
            # (e.g. SSP-RK3's (1/3)x + (2/3)x) move it by 1 ULP, so every
            # stage sees the step's input terrain, never a combined copy.
            s = s._replace(phis=state_c.phis)
            if _tend_has_return_damping:
                du, dv, dT, dps, dq, (D_u, D_v) = cgrid_latlon_pe_tendencies(
                    s, grid, sigma_coord, _cfg_tend, geom_pads=geom_pads,
                    dt=dt, vertical_form=self.config.vertical_form,
                    return_damping=True,
                )
            else:
                du, dv, dT, dps, dq = cgrid_latlon_pe_tendencies(
                    s, grid, sigma_coord, _cfg_tend, geom_pads=geom_pads,
                    dt=dt, vertical_form=self.config.vertical_form,
                )
                if _heat:
                    # Fallback when cgrid_latlon_pe_tendencies is monkeypatched
                    # in tests without return_damping support.
                    _z = jnp.zeros_like
                    D_u, D_v, _ = latlon_dissipation(
                        _z(du), _z(dv), _z(s.T), s.u, s.v, s.T, s.p_s, grid,
                        sigma_coord, _cfg_tend, dt,
                        isinstance(sigma_coord, HybridSigmaPressureCoordinate),
                        lat_pad=_lat_pad)
                    D_v = latlon_pole_bc(D_v, self.config)

            # Polar filter: damp high-frequency modes near poles for
            # EVERY transported quantity (dT, dps, du, dv, every dq).
            # Filtering only dT/dps/du leaves dv + tracers running at
            # full explicit resolution near the poles, so the lifted
            # equatorial-CFL dt (which only the filtered fields can
            # tolerate) would crash on the unfiltered transport.
            # Codex review of Stage 3-E BLOCK #1 + #2 caught this.
            if polar_mask is not None:
                dps_raw = dps
                dT = fourier_filter_3d(dT, grid, polar_mask)
                dps = fourier_filter(dps, grid, polar_mask)

                # u: lon-interface, shape (n_lat, n_lon+1, nlev).  Drop the
                # duplicated last lon column, filter the n_lon interior faces,
                # then restore the shared east-boundary column.  The closure
                # is the EASTWARD wrap of the filtered interior faces via the
                # backend-dispatched ``pad_lon_cgrid``: at proc_lon==1 that is
                # the periodic wrap (== ``du_int[:, 0]``, byte-identical to the
                # old code); under a LONGITUDE split it is the east
                # neighbour's first FILTERED column (an MPI/ppermute ring
                # exchange), so the shared u-face carries the filtered value
                # instead of this rank's stale local column.
                def _filter_u(du):
                    du_int = fourier_filter_3d(du[:, :-1, :], grid, polar_mask)
                    du_closure = (
                        du_int[:, 0:1, :]
                        if get_halo_backend() == "local"
                        else pad_lon_cgrid(du_int, halo=1)[:, -1:, :]
                    )
                    return jnp.concatenate([du_int, du_closure], axis=1)
                du = _filter_u(du)

                # v: lat-interface, shape (n_lat+1, n_lon, nlev).  Use
                # the v-face mask (precomputed in __init__ against
                # cos_lat_v) so EVERY v-face row is filtered — not
                # only the first n_lat rows.  Codex review Stage 3-E
                # round 2 caught: under lat-band MPI, interior ranks'
                # ``dv[-1]`` is NOT a pole row (it's a shared v-face
                # with the northern neighbour) so re-appending it
                # unfiltered would leak an unfiltered perturbation
                # into v at each step.
                dv = fourier_filter_3d(dv, grid, polar_mask_v)
                if _heat:
                    D_u = _filter_u(D_u)
                    D_v = fourier_filter_3d(D_v, grid, polar_mask_v)

                # Tracers: each transported tracer has the same
                # (n_lat, n_lon, nlev) shape as dT, so the same mask
                # applies directly.  Without this loop, the lifted
                # equatorial-CFL dt would race the (un-filtered)
                # polar tracer advection past its CFL.
                # Filtered as layer-MASS tendencies, dp*dq + q*dB*dps, and
                # rebuilt with the filtered dps: the filter keeps each row's
                # zonal sum, so the tracer mass sum(q dp) is conserved;
                # filtering dq and dps separately keeps neither weighted sum.
                if dq:
                    if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
                        dp_t = dp_from_hybrid(sigma_coord, s.p_s)
                        dB = sigma_coord.dB
                    else:
                        dB = sigma_coord.dsigma
                        dp_t = s.p_s[..., jnp.newaxis] * dB
                    if return_mass_dq:
                        # Mass-weighted RK consumes dQ = dp*dq_filt + q*dB*dps,
                        # which cancels (-q*dB*dps)/dp identically to F(dp*dq + q*dB*dps_raw).
                        dq = {
                            name: fourier_filter_3d(
                                dp_t * dq_field
                                + s.tracers[name] * dB * dps_raw[..., jnp.newaxis],
                                grid, polar_mask)
                            for name, dq_field in dq.items()
                        }
                    elif _polar_band is not None:
                        _lo, _hi = _polar_band
                        _n_lat = s.T.shape[0]
                        if _lo == 0 and _hi == _n_lat:
                            pass
                        else:
                            def _filt_tr(q_cur, dq_f):
                                out_dt = jnp.result_type(dq_f.dtype, polar_mask.dtype)
                                mid = dq_f[_lo:_hi].astype(out_dt)
                                def _do_slice(sl):
                                    dp_s = dp_t[sl]
                                    q_s = q_cur[sl]
                                    flux_s = (
                                        dp_s * dq_f[sl]
                                        + q_s * dB * dps_raw[sl][..., jnp.newaxis]
                                    )
                                    return (
                                        fourier_filter_3d(flux_s, grid, polar_mask[sl])
                                        - q_s * dB * dps[sl][..., jnp.newaxis]
                                    ) / dp_s
                                if _lo > 0 and _hi < _n_lat:
                                    p_dp = jnp.concatenate([dp_t[:_lo], dp_t[_hi:]], axis=0)
                                    p_q = jnp.concatenate([q_cur[:_lo], q_cur[_hi:]], axis=0)
                                    p_dq = jnp.concatenate([dq_f[:_lo], dq_f[_hi:]], axis=0)
                                    p_dr = jnp.concatenate([dps_raw[:_lo], dps_raw[_hi:]], axis=0)
                                    p_df = jnp.concatenate([dps[:_lo], dps[_hi:]], axis=0)
                                    p_m = jnp.concatenate([polar_mask[:_lo], polar_mask[_hi:]], axis=0)
                                    p_flux = p_dp * p_dq + p_q * dB * p_dr[..., jnp.newaxis]
                                    p_out = (
                                        fourier_filter_3d(p_flux, grid, p_m)
                                        - p_q * dB * p_df[..., jnp.newaxis]
                                    ) / p_dp
                                    return jnp.concatenate([p_out[:_lo], mid, p_out[_lo:]], axis=0)
                                if _lo > 0:
                                    return jnp.concatenate([_do_slice(slice(None, _lo)), mid], axis=0)
                                return jnp.concatenate([mid, _do_slice(slice(_hi, None))], axis=0)
                            dq = {
                                name: _filt_tr(s.tracers[name], dq_field)
                                for name, dq_field in dq.items()
                            }
                    else:
                        dq = {
                            name: (fourier_filter_3d(
                                dp_t * dq_field
                                + s.tracers[name] * dB * dps_raw[..., jnp.newaxis],
                                grid, polar_mask)
                                - s.tracers[name] * dB * dps[..., jnp.newaxis]
                            ) / dp_t
                            for name, dq_field in dq.items()
                        }
            elif return_mass_dq and dq:
                if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
                    dp_t = dp_from_hybrid(sigma_coord, s.p_s)
                    dB = sigma_coord.dB
                else:
                    dB = sigma_coord.dsigma
                    dp_t = s.p_s[..., jnp.newaxis] * dB
                dq = {
                    name: dp_t * dq_field + s.tracers[name] * dB * dps[..., jnp.newaxis]
                    for name, dq_field in dq.items()
                }

            aux = None
            if _heat:
                H = _band_limit(latlon_frictional_heating(
                    s.u, s.v, D_u, D_v, grid,
                    lat_pad=_lat_pad, ke_weights=_ke_weights), s.p_s).astype(dT.dtype)
                dT = dT + H
                aux = (D_u.astype(du.dtype), D_v.astype(dv.dtype), H)
            return CGridLatLonHydrostaticState(
                u=du, v=dv, T=dT, p_s=dps,
                phis=jnp.zeros_like(s.phis),
                tracers=dq,
            ), aux

        def _integrate(s0, f_aux):
            """RK step of ``s0`` under ``f_aux``; returns ``(s1, acc)``, acc
            the step-integrated aux (``None`` when the heating is off: then
            this is the plain pre-heating call, byte-identical)."""
            if not _heat:
                return dispatch_integrator(
                    s0, lambda s: f_aux(s)[0], dt,
                    self.config.time_integrator), None
            _z = jnp.zeros_like
            return dispatch_integrator(
                (s0, (_z(s0.u), _z(s0.v), _z(s0.T))),
                lambda a: f_aux(a[0]), dt, self.config.time_integrator)

        if self.config.tracer_mass_weighted_rk and state_c.tracers:
            if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
                dB_m = sigma_coord.dB

                def _dp(p_s):
                    return dp_from_hybrid(sigma_coord, p_s)
            else:
                dB_m = sigma_coord.dsigma

                def _dp(p_s):
                    return p_s[..., jnp.newaxis] * dB_m
            def tendency_Q(sQ):
                dp_s = _dp(sQ.p_s)
                s_q = sQ._replace(tracers={k: Q / dp_s
                                           for k, Q in sQ.tracers.items()})
                return tendency_aux(s_q, return_mass_dq=True)

            dp0 = _dp(state_c.p_s)
            out_Q, heat_acc = _integrate(
                state_c._replace(tracers={k: dp0 * q for k, q
                                          in state_c.tracers.items()}),
                tendency_Q)
            dp1 = _dp(out_Q.p_s)
            state_new = out_Q._replace(tracers={k: divide(Q, dp1) for k, Q
                                                in out_Q.tracers.items()})
        else:
            state_new, heat_acc = _integrate(state_c, tendency_aux)

        # Enforce v = 0 at poles via the rank-aware helper (matches the
        # tendency-side rewrite above).  Serial config has
        # ``pole_v_bc=(True, True)`` so this preserves bit-exact
        # behaviour with the pre-refactor single-Pad implementation.
        if pole_v_bc_masks is not None:
            # Lat-band SPMD: zero v at the PHYSICAL pole faces only (the south
            # band's bottom / north band's top), selected DATA-dependently per
            # band — an interior cut's end v-face is a shared interior face and
            # must NOT be walled.  ``_zero_v_at_pole``'s static ``if south`` /
            # fast-path cannot take traced masks, so apply the wall via
            # ``jnp.where`` over the same offset rows.
            _south_m, _north_m = pole_v_bc_masks
            _off = self.config.pole_v_bc_offset
            v_new = state_new.v
            _n = v_new.shape[0]
            v_new = jnp.where(
                _south_m, v_new.at[_off].set(jnp.zeros_like(v_new[_off])), v_new)
            v_new = jnp.where(
                _north_m,
                v_new.at[_n - 1 - _off].set(jnp.zeros_like(v_new[_n - 1 - _off])),
                v_new)
        else:
            # Enforce v = 0 at poles via the rank-aware helper.  Serial config
            # has ``pole_v_bc=(True, True)`` so this preserves bit-exact
            # behaviour with the pre-refactor single-Pad implementation.
            v_new = _zero_v_at_pole(
                state_new.v,
                south=self.config.pole_v_bc[0],
                north=self.config.pole_v_bc[1],
                offset=self.config.pole_v_bc_offset,
            )
        # static terrain (#2704): drop the integrator's stage-combined phis
        state_new = state_new._replace(v=v_new, phis=state_c.phis)

        if _heat:
            # Finite-step closure of the frictional heating (see above): the
            # shared jvp form at the trapezoidal wind ubar along dD is the
            # cell work sum_f A_f ubar_f dD_f / (2 A_c), so per cell
            # c_pd * (dH + corr) = -W_c, both weighted by the same
            # end-of-step dp.  The correction is the RK truncation of dH.
            # Pure-fp32 STORAGE caveat (codex HIGH 2; author + codex vote:
            # accept the intrinsic loss, no new prognostic leaf / fixer):
            # T ~ 250 K carries an ulp of 1.5e-5 K (c_pd*ulp ~ 0.015 J/kg),
            # and each rounding of the absolute T in the RK update (two per
            # SSP-RK3 stage blend + this add, ~3.7 half-ulps with the blend
            # weights) can drop a heat increment below it, so a pure-fp32
            # step's energy error from the heating is bounded by
            # ~2 c_pd ulp(T) per unit mass, not by the heat itself; this is
            # the fp32-storage resolution of c_pd*T, shared by every small T
            # tendency.  (The wind side adds its own fp32 term: a stage
            # update below half an ulp of u rounds out of the stored wind but
            # stays in the zero-started dD accumulator, ~|u| ulp(u) per face
            # -- negligible at atmospheric speeds, codex r4.)  Budgets closed below it use the existing
            # ``PrecisionPolicy.mixed_fp64_storage`` (fp64 state, fp32
            # kernels).  Pinned by
            # test_latlon_frictional_heating.py::test_fp32_storage_loss_bound.
            aD_u, aD_v, aH = heat_acc
            # under the polar filter the step's total heat is P(dT_W) on the
            # end-of-step dp (aH is already projected): band-limited, and
            # each row's layer heat is the trapezoidal work exactly (#2819)
            dT_W = _band_limit(latlon_frictional_heating(
                0.5 * (state_c.u + state_new.u),
                0.5 * (state_c.v + state_new.v),
                aD_u, aD_v, grid, lat_pad=_lat_pad,
                ke_weights=_ke_weights), state_new.p_s)
            state_new = state_new._replace(
                T=state_new.T + (dT_W - aH).astype(state_new.T.dtype))

        _ke_post_cached = None
        if self.config.energy_fixer:
            # --- Dycore energy fixer (CAM check_energy_fix, F15): the energy
            # the dynamics window lost comes back as a uniform heating
            # [K, +warming] BEFORE physics.  ``grid`` is the band / tile /
            # rank-local geometry; the helper's reduction is global.
            def _cc(s):
                return (s.T, _face_to_cell_u(s.u), _face_to_cell_v(s.v),
                        s.p_s, s.phis)
            _pre = _cc(state_c) if energy_pre is None else energy_pre
            _ke = None
            if _as83 and energy_pre is None:
                # The Arakawa-Suarez core conserves the TRiSK face-weighted KE:
                # target that energy, not the cell-centre one (else the fixer
                # injects the step change of K_TRiSK - K_cell as heat; codex
                # 2026-11-29).  A cell-centre caller (energy_pre given) keeps
                # the cell-centre window, which covers its own cell -> face
                # projection.
                # the as83 core's own (widest-float) face metrics, the
                # weights the frictional heating also uses
                _A_u, _A_v = (
                    latlon_face_ke_weights(grid)
                    if _ke_weights is None else _ke_weights
                )
                _area = jnp.asarray(grid.area)
                _ke = tuple(latlon_trisk_kinetic_energy(x.u, x.v, _A_u, _A_v, _area)
                            for x in (state_c, state_new))
                _ke_post_cached = _ke[1]
            _lid = None
            if _as83 and as83_lid_moves(sigma_coord):
                # Moving lid (as83 on sigma): the lid work of the window is a
                # physical exchange, kept by the fixer target (E(pre) + W).
                # moist: the lid geopotential is that of the T_v column (the
                # core's hydrostatics), so the window work takes T_v.
                _lid = as83_lid_window_work(
                    sigma_coord,
                    _tv(_pre[0], state_c.tracers, self.config.condensate_species),
                    _pre[3],
                    _tv(state_new.T, state_new.tracers, self.config.condensate_species),
                    state_new.p_s,
                    state_new.phis)
            _dT_fix = gridded_energy_fixer_dT(
                _pre, _cc(state_new), grid, sigma_coord, lid_work=_lid, ke=_ke)
            state_new = state_new._replace(
                T=state_new.T + _dT_fix.astype(state_new.T.dtype))

        # --- Operator-split physics: one evaluation on the post-dynamics
        # state, applied as an Euler increment (see the docstring). ---
        phys_state_out = phys_state
        if physics_fn is not None:
            _hs_new = cgrid_to_hydrostatic(state_new, grid)
            if phys_state is not None:
                phys_state = with_dyn_tendencies(
                    phys_state, cgrid_to_hydrostatic(state_c, grid), _hs_new, dt)
            if include_host_omega:
                omega = self.host_pressure_velocity(
                    state_new, dt, grid=grid, sigma_coord=sigma_coord, geom_pads=geom_pads)
                _pr = physics_fn(_hs_new, grid, sigma_coord, phys_state, omega)
            else:
                _pr = self._call_physics_raw(
                    physics_fn, _hs_new,
                    phys_state, grid=grid, sigma_coord=sigma_coord)
            if type(_pr) is tuple:
                phys_tend = _pr[0]
                if len(_pr) > 1 and phys_state is not None:
                    phys_state_out = _pr[1]
            else:
                phys_tend = _pr
            state_new = self._apply_physics_increment(
                state_new, phys_tend, dt, grid=grid, sigma_coord=sigma_coord,
                polar_mask=polar_mask, polar_mask_v=polar_mask_v,
                pole_v_bc_masks=pole_v_bc_masks)

        # Safety rails: T floor, p_s floor, DRY-mass fixer (band grid +
        # global area denominator under SPMD).
        state_new = self._apply_safety_rails(
            state_new, target_mass, state, grid=grid, sigma_coord=sigma_coord,
            # a face-state caller (no cell-centre energy_pre) under as83: the
            # mass fixer's energy return in the TRiSK norm the core's fixer
            # closes (codex merge review MEDIUM); else the cell-centre view
            face_ke=(energy_pre is None and _as83),
            polar_mask=polar_mask,
            ke_weights=_ke_weights,
            cached_face_ke=_ke_post_cached if physics_fn is None else None)

        # #1675: ``cast_pytree`` skips DOWNCASTS, so in ``mixed`` it never
        # rounded the mass fixer's float64 back out of the bulk state.
        # ``finalize_to_storage`` does, and keeps ``p_s`` at the accumulate
        # dtype (the exact mass correction is load-bearing). No-op wherever
        # storage == accumulate, i.e. every mode except mixed.
        # Under fp32 with x64 on, fp64 coordinates promote the 3-D fields too:
        # they return as they came; p_s keeps the fixer's precision.
        state_out = cast_pytree(state_new, None, "storage")
        state_out = finalize_to_storage(
            match_leaf_dtypes(state_out, state)._replace(p_s=state_out.p_s))
        # #2704: the returned terrain IS the input terrain, bit for bit and
        # in its own dtype (the checkpoint restart compares it exactly).
        state_out = state_out._replace(phis=state.phis)

        # The physics carry-out is the second return of the ONE physics
        # evaluation above (issue #413 semantics: prognostic fields and
        # the carry advance exactly once per dt, from the same state).
        return state_out, phys_state_out

    # ------------------------------------------------------------------
    # Public API — matches the driver contract
    # ------------------------------------------------------------------

    def lift_wind_increment(self, du_cell, dv_cell, u_face, v_face, p_s, *,
                            u_cell=None, v_cell=None, grid=None,
                            sigma_coord=None, polar_mask=None,
                            polar_mask_v=None, own_polar_masks: bool = False,
                            pole_v_bc_masks=None):
        """Cell-centre physics wind INCREMENTS [m/s] -> walled u/v face
        increments + the per-cell heating [K] that closes energy (#2862).

        Momentum: mass-weighted, ``du_f = avg(du dp) / avg(dp)`` with the
        face mass ``avg(dp)`` the continuity equation uses, so the face
        column momentum ``sum_k dp_f du_f`` is the mean of the two cells'
        column momenta (exactly zero for a column-conserving scheme).  The
        polar Fourier filter (when on) acts on the VELOCITY increment
        ``du_f`` and keeps each row's momentum ``sum_i dp_f du_f`` per level
        (:func:`polar_band_limit_heat`), so the winds receive no wave above
        the row's cutoff.  Filtering the momentum ``avg(du dp)`` and then
        dividing by ``dp_f`` closes every column too, but over terrain the
        division puts waves above the cutoff into the winds at every physics
        step; the dynamics tendencies and the physics increments are both
        filtered there, so nothing ever took them out again (12 m/s after
        one day at 86 S on 24x48, blow-up on day 6).  Pole v
        faces: numerator and mass both copy the edge row (finite ratio),
        then the wall zeroes them (zero face length: no momentum/energy).

        Energy: the schemes close their heating against the CELL kinetic
        energy ``(u_c^2 + v_c^2)/2`` of the winds they saw (``u_cell`` /
        ``v_cell``, default the face-to-cell view of ``u_face`` /
        ``v_face``); the core carries the TRiSK face KE.  The returned
        ``dT = -(dK_face - dK_cell) / c_pd`` (both exact finite-step
        differences; the face one through :func:`latlon_frictional_heating`
        with the trapezoidal wind) makes ``c_pd dT_phys + c_pd dT +
        dK_face = 0`` per cell and level for any layer mass.

        ``grid`` / ``sigma_coord`` default to the model's;
        ``own_polar_masks`` takes the model's filter masks (``None`` masks =
        no filter); ``pole_v_bc_masks`` as :meth:`wall_v`.
        """
        grid = self.grid if grid is None else grid
        sigma_coord = self.sigma_coord if sigma_coord is None else sigma_coord
        if own_polar_masks:
            if polar_mask is not None or polar_mask_v is not None:
                raise ValueError("pass explicit polar masks OR "
                                 "own_polar_masks=True, not both")
            polar_mask, polar_mask_v = self._polar_mask, self._polar_mask_v
        if u_cell is None:
            u_cell, v_cell = face_to_cell_winds(u_face, v_face)
        dp = sigma_coord.layer_thickness_dp(p_s).astype(du_cell.dtype)
        dp_u, dp_v = interp_cell_to_uface(dp), interp_cell_to_vface_halo(dp)
        du = interp_cell_to_uface(du_cell * dp) / dp_u
        dv = interp_cell_to_vface_halo(dv_cell * dp) / dp_v
        if polar_mask is not None:
            d_int = polar_band_limit_heat(
                du[:, :-1, :], dp_u[:, :-1, :], grid, polar_mask)
            du = jnp.concatenate(
                [d_int, pad_lon_cgrid(d_int, halo=1)[:, -1:, :]], axis=1)
            dv = polar_band_limit_heat(dv, dp_v, grid, polar_mask_v)
        dv = self.wall_v(dv, pole_v_bc_masks)
        if is_tripolar(grid) or reads_stored_vface_metric(grid):
            # KNOWN NON-CONSERVING PATH (#2862, vote D7 author B / codex A /
            # GLM B): the TRiSK face-KE metrics exist for regular lat-lon
            # geometry only, so on tripolar / stored-v-face-metric grids the
            # momentum lift is mass-weighted but no heating closes the face
            # KE (the pre-fix energy gap remains there).
            import warnings
            warnings.warn(
                "lift_wind_increment: tripolar / stored-v-face-metric grid -- "
                "physics wind increments are lifted WITHOUT the face-KE "
                "heating, so energy is not closed against the face kinetic "
                "energy (#2862)", stacklevel=2)
            return du, dv, jnp.zeros_like(du_cell)
        u0, v0 = u_face.astype(du.dtype), v_face.astype(dv.dtype)
        dT_face = latlon_frictional_heating(
            u0 + 0.5 * du, v0 + 0.5 * dv, du, dv, grid)
        dK_cell = ((u_cell + 0.5 * du_cell) * du_cell
                   + (v_cell + 0.5 * dv_cell) * dv_cell)
        dT = dT_face + dK_cell / jnp.asarray(constants.c_pd, dK_cell.dtype)
        return du, dv, dT

    def wall_v(self, v, pole_v_bc_masks=None):
        """Re-impose the pole wall on face ``v`` (the same rule
        :meth:`_apply_physics_increment` applies after its increment)."""
        if pole_v_bc_masks is not None:
            _south_m, _north_m = pole_v_bc_masks
            _off = self.config.pole_v_bc_offset
            _n = v.shape[0]
            v = jnp.where(
                _south_m, v.at[_off].set(jnp.zeros_like(v[_off])), v)
            return jnp.where(
                _north_m,
                v.at[_n - 1 - _off].set(jnp.zeros_like(v[_n - 1 - _off])), v)
        return _zero_v_at_pole(
            v, south=self.config.pole_v_bc[0], north=self.config.pole_v_bc[1],
            offset=self.config.pole_v_bc_offset)

    def _apply_physics_increment(
        self, state, phys_tend, dt, *, grid, sigma_coord,
        polar_mask=None, polar_mask_v=None, pole_v_bc_masks=None,
    ):
        """Euler application of one physics evaluation to a C-grid state.

        Sign convention: every ``d*_dt`` is a tendency OF the named field
        (positive = the field increases), applied as ``field += dt*d``.
        Winds: cell tendencies to the u/v faces through the same
        interpolators the RK coupling used.  Tracers and p_s: through
        ``apply_physics_water_mass`` (water species carry their mass;
        every tracer re-weighted onto the new layer masses; column dry
        mass exact).  The polar Fourier filter damps the T, p_s and wind
        INCREMENTS with the same masks that damp the RK tendencies (T and
        wind keep each row's heat and momentum), so the lifted
        equatorial-CFL dt keeps its polar protection for the physics
        part; tracer increments pass unfiltered (mass-exact against the
        scheme's precipitation); v is re-walled at the poles afterwards.
        """
        dT = dt * phys_tend.dT_dt.data
        dps = dt * phys_tend.dp_s_dt.data
        du_phys = dt * phys_tend.du_dt.data
        # PhysicsTendencies.dv_dt is Optional (state.py); du_dt is not
        dv_phys = dt * (phys_tend.dv_dt.data if phys_tend.dv_dt is not None
                        else jnp.zeros_like(du_phys))
        # mass-weighted lift + the face-KE heating that closes energy (#2862)
        du, dv, dT_lift = self.lift_wind_increment(
            du_phys, dv_phys, state.u, state.v, state.p_s, grid=grid,
            sigma_coord=sigma_coord, polar_mask=polar_mask,
            polar_mask_v=polar_mask_v, pole_v_bc_masks=pole_v_bc_masks)
        tt = phys_tend.tracer_tendencies
        dq_dt = ({k: f.data for k, f in tt.items() if k in state.tracers}
                 if (tt is not None and state.tracers) else {})
        dT_lift = dT_lift.astype(dT.dtype)
        if polar_mask is not None:
            # The scheme's heating and the lift's together (each holds the
            # cell KE the other gives back): a share left unfiltered would
            # stay in T above the cutoff for good.  Row heat kept (#2819),
            # weighted with the cell area too: a stored-metric grid's area
            # varies along the row.
            dm = (sigma_coord.layer_thickness_dp(state.p_s)
                  * grid.area[..., None]).astype(dT.dtype)
            dT = polar_band_limit_heat(dT + dT_lift, dm, grid, polar_mask)
            dT_lift = 0.0
            dps = fourier_filter(dps, grid, polar_mask)
            # tracer increments are NOT filtered: a physics increment has
            # no advective CFL (the filter protects transport at the
            # lifted equatorial dt), and filtering the water increment
            # would remove a different mass than the scheme's diagnosed
            # precipitation at the polar rows (codex 2026-09-28)
        T_new = state.T + dT + dT_lift
        u_new = state.u + du
        v_new = state.v + dv
        p_s_new = state.p_s
        tracers_new = state.tracers
        if dq_dt:
            # the water mass update is evaluated on the PRE-physics layer
            # masses (the state the scheme acted on); a direct dp_s_dt is
            # added afterwards, not folded into the water re-weighting
            # (GLM 2026-09-28: D on dp(p_s+dps) would be silently
            # inconsistent with the scheme's diagnosed precipitation)
            tracers_new, p_s_new = apply_physics_water_mass(
                state.tracers, dq_dt, state.p_s, sigma_coord, dt,
                water_names=("q_v",) + tuple(self.config.condensate_species))
        p_s_new = p_s_new + dps
        v_new = self.wall_v(v_new, pole_v_bc_masks)
        return state._replace(u=u_new, v=v_new, T=T_new, p_s=p_s_new,
                              tracers=tracers_new)

    def _apply_safety_rails(
        self,
        state: CGridLatLonHydrostaticState,
        target_mass: jax.Array | None = None,
        pre_state: CGridLatLonHydrostaticState | None = None,
        *,
        grid=None,
        sigma_coord=None,
        face_ke=False,
        polar_mask=None,
        ke_weights=None,
        cached_face_ke=None,
    ) -> CGridLatLonHydrostaticState:
        """Apply T_min floor, p_floor clamp, and mass fixer.

        Called after dynamics and again after physics to ensure safety
        invariants hold regardless of what physics tendencies produce.

        ``grid`` / ``sigma_coord`` default to ``self.*`` (serial / single-rank).
        The lat-band SPMD body passes the BAND grid (with a GLOBAL
        ``grid_total_area`` denominator kept global by the band slicer + the
        ``batch_global_area_sums`` "lat"-psum) so the mass fixer's numerator
        AND denominator stay global across bands.
        """
        if grid is None:
            grid = self.grid
        if sigma_coord is None:
            sigma_coord = self.sigma_coord
        # Temperature floor
        T_new = jnp.maximum(state.T, self.config.T_min)
        state = state._replace(T=T_new)

        # Surface pressure positivity
        p_s_new = jnp.maximum(state.p_s, self.config.p_floor)
        state = state._replace(p_s=p_s_new)

        # Conservation fixer for mass — fp64 budget accumulator
        # (iter-12 mirrors compute_mass; see docstring there).
        if self.config.fix_mass:
            _pre_mf = state
            acc = conservation_accumulator()
            # ``grid_total_area`` is a precomputed scalar on the grid;
            # avoids recomputing ``jnp.sum(area)`` every step (one
            # extra reduction in serial, one extra allreduce under
            # latlon SPMD sharding).
            total_area = grid.grid_total_area.astype(acc)
            # DRY mass (p_top + sum dp(1-Q)): water enters and leaves the
            # column through the physics and the fixer must not refill it
            # (user decision 2026-09-28; the MPAS-lane fixers likewise)
            ps_dry = dry_surface_pressure(state.p_s, state.tracers or None, sigma_coord,
                                          water_names=("q_v",) + tuple(self.config.condensate_species))
            if target_mass is not None:
                # Closure-constant target → only ``mass_new`` is reduced.
                area = grid.area.astype(acc)
                mass_target = target_mass
                mass_new = jnp.sum(ps_dry.astype(acc) * area)
            elif pre_state is not None:
                # Iter-57: batch the two area-weighted sums into a
                # single MPI allreduce / cross-shard reduction (the
                # cubed-sphere ``fix_mass_hydrostatic`` already does
                # this via ``batch_global_area_sums``).  Under lat-band SPMD
                # this psum's across the "lat" axis (the global numerator).
                pre_dry = dry_surface_pressure(
                    pre_state.p_s, pre_state.tracers or None, sigma_coord,
                    water_names=("q_v",) + tuple(self.config.condensate_species))
                mass_target, mass_new = batch_global_area_sums(
                    [pre_dry, ps_dry], grid,
                )
            else:
                # Degenerate case: mass_target == mass_new → correction=0.
                # Skip the redundant second reduction.
                area = grid.area.astype(acc)
                mass_new = jnp.sum(ps_dry.astype(acc) * area)
                mass_target = mass_new
            correction = (mass_target - mass_new) / total_area

            # Preserve tracer mass: ∫ q·dp·dA must be invariant when the
            # mass fixer adjusts p_s.  Scale q by dp_pre / dp_post per
            # level.  For pure sigma dp = p_s·dσ so the ratio is just
            # p_s_pre/p_s_post, but for hybrid coords dp = dA + dB·p_s
            # and the ratio differs per level (upper levels with large dA
            # barely change).
            p_s_pre = state.p_s
            # Iter-2: keep ``correction`` at fp64 (no ``astype`` to
            # ``p_s_pre.dtype``) so the additive fixer matches the
            # cubed-sphere ``fix_ps_mass`` semantics. JAX promotes the
            # sum to fp64; ``cast_pytree(..., "storage")`` at the end
            # of ``_step_cgrid`` rounds back to storage dtype, but the
            # correction is applied before that single round-trip
            # instead of compounding fp32 quantization every step.
            p_s_post = jnp.maximum(
                p_s_pre + correction,
                self.config.p_floor,
            )
            if state.tracers:
                _hybrid = isinstance(
                    sigma_coord, HybridSigmaPressureCoordinate)
                if _hybrid:
                    dp_pre = dp_from_hybrid(sigma_coord, p_s_pre)
                    dp_post = dp_from_hybrid(sigma_coord, p_s_post)
                else:
                    dsigma = sigma_coord.dsigma
                    dp_pre = p_s_pre[..., jnp.newaxis] * dsigma
                    dp_post = p_s_post[..., jnp.newaxis] * dsigma
                ratio = dp_pre / (dp_post + 1e-10)  # (n_lat, n_lon, nlev)
                new_tracers = {
                    name: q * ratio
                    for name, q in state.tracers.items()
                }
                state = state._replace(tracers=new_tracers)

            state = state._replace(p_s=p_s_post)
            if self.config.energy_fixer:
                # The mass fixer sits outside the energy window (after
                # physics): return the energy its p_s shift changed as a
                # uniform heating [K, +warming] (F15 V8, vote B).  Same
                # cell-centre energy and global reduction as the fixer.
                def _cc(s):
                    return (s.T, _face_to_cell_u(s.u), _face_to_cell_v(s.v),
                            s.p_s, s.phis)
                _ke_mf = None
                if face_ke:
                    # TRiSK KE of the (unchanged) faces: the norm the as83
                    # core's fixer closes; a +U/-U face mode has zero
                    # cell-centre wind but carries layer-mass KE
                    if cached_face_ke is not None:
                        _K = cached_face_ke
                    else:
                        _A_u, _A_v = (
                            latlon_face_ke_weights(grid)
                            if ke_weights is None else ke_weights
                        )
                        _K = latlon_trisk_kinetic_energy(
                            state.u, state.v, _A_u, _A_v, jnp.asarray(grid.area))
                    _ke_mf = (_K, _K)
                _dT_mf = gridded_energy_fixer_dT(
                    _cc(_pre_mf), _cc(state), grid, sigma_coord, ke=_ke_mf)
                state = state._replace(
                    T=state.T + _dT_mf.astype(state.T.dtype))

        # #1354/#1515: shared tracer positivity stage — this lane previously had
        # NO tracer floor, so negatives from non-monotone transport persisted.
        # Borrow (default) is frozen-MSE-neutral for vapour AND condensate; the
        # hard-floor fallback adds the per-species latent-heat T correction incl
        # ice.  dp = TRUE layer mass from the FINAL (post-mass-fix) p_s.
        # The borrow's GLOBAL net-negative-column residual reduces with
        # latlon_decomposition_sum: across bands (SPMD psum) / ranks (MPI), so
        # water is conserved globally, not per band; serial is jnp.sum.
        if state.tracers:
            _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
            if _hybrid:
                _dp = jnp.maximum(dp_from_hybrid(sigma_coord, state.p_s), 0.0)  # +weight
            else:
                _dp = state.p_s[..., jnp.newaxis] * sigma_coord.dsigma
            _tr_out, _T_out = apply_water_positivity(
                state.tracers, state.T, _dp,
                width_rel=self.config.icon_2mom_lwf_bound_width_rel,
                conservative=self.config.conservative_tracer_clamp,
                energy_consistent=self.config.energy_consistent_moisture_clip,
                area=grid.area, sum_fn=latlon_decomposition_sum,
                # partition-independent reference: the GLOBAL mean cell area
                area_ref=(latlon_decomposition_sum(grid.area)
                          / latlon_decomposition_sum(jnp.ones_like(grid.area))),
                condensate_from_vapour=self.config.positivity_condensate_from_vapour,
                condensate=self.config.condensate_species)
            if polar_mask is not None:
                # The latent heat of the stage, like every other increment of
                # T: no wave above the cutoff, each row's heat kept.  Heat
                # conservation outranks the guard T_min: the filter cools the
                # neighbours of a heated cell a little (0.0025 K for a cell
                # heated by 0.03 K), so a row at T_min or that close to it can
                # end below it; the next step floors T as before.
                _T_out = state.T + polar_band_limit_heat(
                    _T_out - state.T,
                    (_dp * grid.area[..., None]).astype(state.T.dtype),
                    grid, polar_mask)
            state = state._replace(tracers=_tr_out, T=_T_out)

        # #1675: the mass fixer's accumulate-dtype correction promotes ``p_s``
        # on purpose, but the tracer mass rescale above then carries that
        # float64 into the 3-D bulk state, so a ``mixed`` run silently stops
        # being fp32-storage (measured: q_v/q_c/q_r all float64 after one
        # step).  Re-cast the bulk state to storage and leave ``p_s`` at
        # accumulate.  No-op in every mode where the two roles share a dtype.
        state = finalize_to_storage(state)

        return state

    def step(
        self,
        state,
        dt: float,
        target_mass: jax.Array | None = None,
        physics_fn=None,
        phys_state=None,
    ):
        """Advance one time step.

        Pure with respect to the explicit state argument — always
        advances the supplied state, never a cached copy.

        Accepts either ``CGridLatLonHydrostaticState`` (native C-grid,
        raw arrays) or ``HydrostaticState`` (cell-centred, Field members).
        Returns the same type as the input.

        Physics is evaluated inside each RK stage (matching CDGrid PE),
        not as a post-step Euler update.

        Parameters
        ----------
        state : CGridLatLonHydrostaticState or HydrostaticState
        dt : float
        target_mass : jax.Array or None
            If provided, the mass fixer corrects to this target.
        physics_fn : callable or None
            Evaluated at each RK stage alongside dynamics (3-arg legacy
            or 1-arg closure, tuple returns unwrapped).
        phys_state : PhysicsState or None
            Operator-split physics carry (issue #413, mirrors the MPAS
            and CDGrid PEs).  Every RK stage's physics evaluation
            receives this STEP-INPUT carry; the carry-out comes from
            one extra physics evaluation on the post-step state and is
            stashed on ``self._phys_state`` for the caller to feed
            back next step.  ``None`` (default) is byte-identical to
            the legacy path.

        """
        refuse_unthreaded_stateful_physics(
            physics_fn, phys_state, where="lat-lon C-grid step()")
        # Anchor-to-initial: snapshot mass once outside JIT (mirrors
        # primitive_eq_cdgrid.step()).  Computed in fp64 via
        # ``compute_mass`` so it stays clean of the per-step
        # ``cast_pytree(..., "storage")`` round-trip and the runner-side
        # fp32 reduction noise that iter-1 cleaned out of the diagnostic.
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and self._target_mass is None
                and target_mass is None):
            if isinstance(state, CGridLatLonHydrostaticState):
                self._target_mass = self.compute_mass(state)
            else:
                # HS path: cell-centred Field state.  ``compute_mass``
                # expects a CGrid state, but the integral is the same
                # area-weighted sum of p_s.  Iter-12: fp64 budget acc.
                acc = conservation_accumulator()
                _tr = ({k: f.data for k, f in state.tracers.items()}
                       if state.tracers else None)
                _ps_dry = dry_surface_pressure(state.p_s.data, _tr, self.sigma_coord,
                                               water_names=("q_v",) + tuple(self.config.condensate_species))
                self._target_mass = jnp.sum(
                    _ps_dry.astype(acc) * self.grid.area.astype(acc)
                )
        if (target_mass is None
                and self.config.fix_mass
                and self.config.anchor_mass_to_initial):
            target_mass = self._target_mass

        if isinstance(state, CGridLatLonHydrostaticState):
            state_new, self._phys_state = self._step_cgrid(
                state, dt, target_mass, physics_fn, phys_state)
            return state_new

        if isinstance(state, LatLonFaceWindState):
            # Native face winds in, native face winds out: no cell<->face
            # projection.  The energy fixer's window is the cell-centre view
            # of these faces (the same window a raw C-grid input gets).
            cgrid_out, self._phys_state = self._step_cgrid(
                facewind_to_cgrid(state), dt, target_mass, physics_fn,
                phys_state)
            return cgrid_to_facewind(cgrid_out)

        # HydrostaticState input: use cached face-staggered winds from
        # the previous step to avoid lossy cell→face re-projection.
        # Cache is keyed on identity (Python id()) of ALL state fields
        # including tracers.  Any field replacement invalidates.
        cache_key = self._hs_cache_key(state)
        if (self._cgrid_cache is not None
                and self._cgrid_cache_key == cache_key):
            cgrid_in = self._cgrid_cache
        else:
            cgrid_in = hydrostatic_to_cgrid(state, self.grid)

        cgrid_out, self._phys_state = self._step_cgrid(
            cgrid_in, dt, target_mass, physics_fn, phys_state,
            # the fixer's window starts at THIS cell-centre state (F15b)
            (state.T.data, state.u.data, state.v.data, state.p_s.data,
             state.phis.data) if self.config.energy_fixer else None)

        # Cache the output and convert to HydrostaticState
        hs_out = cgrid_to_hydrostatic(cgrid_out, self.grid)
        self._cgrid_cache = cgrid_out
        self._cgrid_cache_key = self._hs_cache_key(hs_out)
        return hs_out

    @staticmethod
    def _hs_cache_key(hs) -> tuple:
        """Build a cache key from all HydrostaticState array identities.

        Includes tracer names in the key so schema changes (renaming/
        adding/removing tracers) invalidate the cache.
        """
        key = [id(hs.u.data), id(hs.v.data),
               id(hs.T.data), id(hs.p_s.data),
               id(hs.phis.data)]
        if hs.tracers is not None:
            names = sorted(hs.tracers)
            key.append(tuple(names))  # schema part
            for name in names:
                f = hs.tracers[name]
                key.append(id(f.data if hasattr(f, 'data') else f))
        return tuple(key)

    def step_with_physics(self, state, dt, physics_fn=None,
                          phys_state=None):
        """Advance one step, optionally applying physics.

        This is the entry point used by ``ModelDriver``.  It accepts
        both ``HydrostaticState`` and ``CGridLatLonHydrostaticState``
        and returns the same type as the input.  ``physics_fn=None``
        runs dynamics only (no physics).  ``phys_state`` threads the
        operator-split physics carry (issue #413); the updated carry
        is stashed on ``self._phys_state``.
        """
        return self.step(state, dt, physics_fn=physics_fn,
                         phys_state=phys_state)


__param_spec__ = {
    "CGridLatLonPrimitiveEquationConfig": {
        "scheme_key": "latlon_pe",
        "params": {},
        "excluded": {
            "tracer_van_leer_width": "tunable_tier 0: numerics smoothing width",
            "tracer_van_leer_flux_width": "tunable_tier 0: numerics smoothing width",
        },
    },
}
