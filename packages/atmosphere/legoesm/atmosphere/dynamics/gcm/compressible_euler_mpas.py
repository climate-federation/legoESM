"""Non-hydrostatic compressible Euler equations on MPAS Voronoi meshes.

Solves the fully compressible Euler equations using TRiSK operators on
C-grids with height-based terrain-following (z*) coordinates and
reference-state subtraction.

Equations (moist, MPAS; dry: q = 0, θ_m = θ_eff = θ):
    du/dt   = F_pv - grad(KE) - c_p θ_eff grad(π') + s g θ_b/θ₀ + visc + vert_adv + sponge
    dw/dt   = -v·∇w - Ω ∂w/∂z - c_p θ_eff (1/J) ∂π'/∂z* + g θ_b/θ₀ + sponge,  θ_b = θ' + θ_eff - θ
    π       = (R_d ρ_d θ_m / p_0)^(R_d/c_v),  θ_m = θ (1 + (R_v/R_d) q_v),
    θ_eff   = θ_m / (1 + q_t)   (q_t = vapour + condensate tracer slots)
    d(J ρ θ)/dt = -div_h(J ρ v_h θ) - ∂(ρ Ω θ)/∂z* + diffusion + sponge
    dρ'/dt  = -(1/J)[div_h(J ρ v_h) + ∂(ρ Ω)/∂z*]

Terrain follows MPAS-A (MPAS-Model v8.4.2): the base state (θ₀, ρ₀, π₀)
is a function of PHYSICAL height (``BaseState3D``), the horizontal pressure
force carries the hydrostatic slope term ``+s g θ_b/θ₀`` (s = slope of a
model level along the edge; θ_b the w-equation buoyancy), and the flux
through z* surfaces is Ω = w - u·∇z, built with the order-2 ``zb`` metric
of the theta transport (Ω = 0 at the ground and the model top; the
physical surface w is diagnosed as u·∇z_s).

Known differences to MPAS-A (#2821): the slope term uses the hydrostatic
part of the vertical perturbation gradient only (as MPAS-A does,
dp'/dz ~ -g rho'), so a non-hydrostatic pi' along sloping levels keeps a
residual force; the projection weights the edge flux with mean(rho), where
MPAS-A uses mean(J rho) and the receiving column's 1/J (an O(dJ) change in
Omega, no effect on mass closure).

Known gap (separate work): the sponge uses the 1-D z* profile.  Physics
callbacks receive the physical-height base state (``height_coord`` with
3-D ``rho_ref``/``theta_ref``/``exner_ref``) so ``ref + prime`` is the
physical state.

Time integration: split-explicit (Wicker-Skamarock RK3 as in MPAS-A, with the
slow forces in every one of the forward-backward acoustic substeps for fast
sound/gravity waves; ``outer_integrator`` selects an SSP scheme instead).  The horizontal pressure
force (with its slope term) and the horizontal mass divergence are stepped
inside the acoustic loop with the vertical terms, as in MPAS-A.  Held fixed
over an RK stage instead, they amplify noise in a resting atmosphere: at
11 km and dt = 6 s, 1 mm/s grew at 1.1e-2 1/s and our mountain gap case blew up
after 1080 s.  The substep must resolve horizontal sound waves too:
``c_s dt_s K < 2`` with ``K`` about ``2.6/dx`` on these meshes (< 1.76 with
the sound filter below at its default).

Each acoustic substep ends with a filter of sound waves (``sound_damping``),
the 3-D divergence damping of Klemp, Skamarock & Ha (2018): the change of
``rho theta`` over the substep acts like a pressure on w and on u (along the
levels, without a slope term, as there).  It vanishes in steady flow and leaves
mass and rho theta untouched.  Known difference to MPAS-A: this one explicit
filter covers both directions, where MPAS-A damps along the levels
(``config_smdiv``) and off-centres its implicit vertical solve
(``config_epssm``).  The vertical is explicit, so ``c_s dt_s / (J dz)`` must stay
below 0.90 (1 without the filter); ``step`` refuses more.

Total energy (:func:`mpas_nh_energy_terms`) closes every step: what damping and
time truncation remove returns as a uniform heating (``energy_fixer``), the
CAM ``check_energy_fix`` form of the hydrostatic cores.  With physics the step
keeps ``dt sum_i b_i dE/dt|physics`` of the RK stages.

Theta transport is in flux form on the acoustic mass flux, so ``sum(area J dz
rho theta)`` changes only by the named sources: physics, the theta sponge,
the energy fixer's heating and
a rho source (physics) at fixed theta.  Horizontal edge values are the MPAS
3rd-order upwind-biased reconstruction of the RK stage's theta,
weighted by the current substep wind; interface values are the 2-point
mean of the current theta, which keeps the gravity-wave coupling.

References
----------
- Skamarock & Klemp (2008): A Time-Split Nonhydrostatic Atmospheric Model.
- Skamarock et al. (2012): MPAS-Atmosphere. Mon. Wea. Rev., 140, 3090-3105.
- Klemp, Skamarock & Ha (2018): Damping acoustic modes in compressible
  horizontally explicit vertically implicit (HEVI) and split-explicit time
  integration schemes. Mon. Wea. Rev., 146, 1911-1923.
- Ringler et al. (2010). J. Comput. Phys., 229(9), 3065-3090.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.field import Field
from legoesm.core.state import MPASNonHydrostaticState, MPASNonHydrostaticTendencies
from legoesm.core.conservation import (
    apply_packed_option_positivity,
    compute_nh_dry_mass_mpas,
    conservation_accumulator,
    fix_mass_nonhydrostatic_mpas,
    nh_energy_fixer_dT_mpas,
)
from legoesm.core.operators_3d import vertical_transport_mass_flux
from legoesm.core.operators_voronoi import (
    # 3D-native operators (loop-free per-level computation).
    divergence_cell_3d,
    gradient_edge_3d,
    kinetic_energy_cell_3d,
    potential_vorticity_vertex_3d,
    pv_flux_energy_conserving_3d,
    pv_flux_enstrophy_conserving_3d,
    cell_to_edge_avg_3d,
    MPASAdvectionCoefs,
    mpas_advection_coefficients,
    mpas_edge_reconstruction,
)
from legoesm.grids.voronoi import VoronoiMesh
from legoesm.grids.vertical import (
    BaseState3D, HeightCoordinate, TerrainMetric, has_terrain,
    height_interface_interpolation, height_surface_extrapolation,
)
from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    NH_CONDENSATE_SLOTS,
    NH_VAPOUR_SLOT,
    compute_exner_perturbation,
    moist_theta_factors,
)
from legoesm.core.sponge import sponge_profile
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_momentum_dissipation
from legoesm.atmosphere.physics._shared import buoyancy_coefficient
from legoesm.atmosphere.physics.thermodynamics import sanitize_theta_rho
from legoesm.parallel.voronoi_mpi import get_matching_voronoi_layout
from legoesm.timestepping.integration import (
    IntegrationMixin,
    refuse_unthreaded_stateful_physics,
)
from legoesm.timestepping.split_explicit import (
    STAGE_WEIGHTS,
    split_explicit_step,
    SplitExplicitConfig,
    TracerMassHooks,
)
from legoesm import constants


# RK damps dx/dt = -r x only for r dt < 2.5127 (three stages) or 5.1494
# (the four-stage SSP-RK(4,3)); every other accepted integrator has three.
_SPONGE_RATE_DT_MAX = 2.5
_SPONGE_RATE_DT_MAX_4STAGE = 5.1


def _sponge_rate_dt_max(outer_integrator: str) -> float:
    four_stage = outer_integrator.lower() in ("ssp_rk34", "ssp34", "rk34")
    return _SPONGE_RATE_DT_MAX_4STAGE if four_stage else _SPONGE_RATE_DT_MAX


def _sound_substep_max(sound_damping, height_coord, jacobian) -> float:
    """Longest stable sound substep [s] of the explicit vertical: the shortest
    wave in the layer that sound crosses fastest.  Infinite for traced grids."""
    grid = (height_coord.dz, height_coord.theta_ref, height_coord.exner_ref, jacobian)
    if any(isinstance(x, jax.core.Tracer) for x in grid):
        return float("inf")
    dz, theta, exner, J = (np.asarray(x, dtype=np.float64) for x in grid)
    crossing = J[:, None] * dz / np.sqrt(
        constants.c_pd / constants.c_vd * constants.R_d * theta * exner)
    return float(crossing.min()) * (np.sqrt(1.0 + sound_damping**2) - sound_damping)


class MPASCompressibleEulerConfig(NamedTuple):
    """Configuration for the MPAS non-hydrostatic compressible Euler model."""
    g: float = constants.g
    nu_del2: float = 0.0           # del2 viscosity for u [m²/s]
    nu_del4: float = 0.0           # del4 viscosity for u [m⁴/s]
    K_h: float = 0.0               # scalar diffusion [m²/s]
    pv_scheme: str = "energy"      # "energy" or "enstrophy"
    sponge_width: float = 10000.0  # sponge layer width from top [m]
    sponge_coeff: float = 0.05     # max Rayleigh damping rate [1/s]; step() refuses rate * dt > 2.5 (four-stage: 5.1)
    n_acoustic_substeps: int = 6   # per step; ws_rk3 needs a multiple of 6
    # Sound-wave filter, dimensionless: a viscosity of sound_damping * c_s * dx
    # along the levels and * J dz across them on the fast 3-D divergence, dx =
    # sqrt(cell area).  0.1 is MPAS-A's config_smdiv and config_epssm.  The
    # vertical substep limit falls from c_s dt_s / (J dz) = 1 to
    # sqrt(1 + a^2) - a with a = sound_damping (0.90 at 0.1); 0 = no filter.
    sound_damping: float = 0.1
    use_coriolis: bool = True
    # "ws_rk3" is MPAS-A's split: every substep carries the slow forces.  The
    # SSP schemes add them once before the substeps, so where a slow force
    # balances the fast pressure force (geostrophic wind) the wind speeds up at
    # first order in dt: on an Earth that rotates 20 times faster by 1.1 % in the
    # first hour at dt = 6 s and 0.6 % at 3 s, against 0.1 % with ws_rk3 (#3119).
    outer_integrator: str = "ws_rk3"
    fix_mass: bool = False                 # iter-8: opt-in anchored dry-mass fixer
    anchor_mass_to_initial: bool = False   # iter-8: snapshot target on first step
    # Water slots of the tracer array (moisture in the EOS / PGF / buoyancy,
    # MPAS theta_m formulation): the microphysics layout by default; a run
    # whose tracers are passive dyes sets water_vapour_slot=None.
    water_vapour_slot: int | None = NH_VAPOUR_SLOT
    condensate_slots: tuple = NH_CONDENSATE_SLOTS
    # Horizontal edge value of theta and w (MPAS ``config_coef_3rd_order``):
    # 0 = 4th-order centred, 1 = 3rd-order upwind.
    theta_coef_3rd_order: float = 0.25
    # Width [m/s] of the smooth |u| = hypot(u, width) - width of the upwind
    # part, exactly 0 at rest (theta on sloping levels varies at rest); 0 = |u|.
    theta_upwind_width_ms: float = 1.0e-3
    # Global total-energy fixer: energy a step loses (damping, time truncation)
    # returns as a uniform heating, net of the work done by physics.
    energy_fixer: bool = True


class _CEDissipation(NamedTuple):
    """The MPAS CE's view of the shared dissipation's config: del2 / del4 only."""
    nu_del2: float
    nu_del4: float
    nu_div4: float = 0.0
    sponge_del2_top_layers: int = 0
    sponge_del2_top_factor: float = 1.0


# ============================================================================
# Terrain metric (MPAS-A, MPAS-Model v8.4.2)
# ============================================================================

def _terrain_projection(u_3d, rho_e_3d, z_half_3d, dz, mesh):
    """Mass-weighted ``u·∇z`` on interfaces, MPAS-A order-2 ``zb`` form.

    P(k) = sum_i sign_i (z_edge - z_cell) dvEdge/areaCell F_i(k), with
    z_edge = (z_cell1 + z_cell2)/2 and F = rho_e u linearly interpolated to
    the interface (``fzm``/``fzp``, linear_interpolation) and extrapolated
    to the ground with ``cf1..cf3``; zero at the model top.  Shape
    (nCells, nlev+1); exactly zero on flat terrain.
    """
    F = rho_e_3d * u_3d
    F_int = jnp.concatenate(
        [jnp.zeros_like(F[:, :1]), height_interface_interpolation(F, dz),
         height_surface_extrapolation(F, dz)[:, None]],
        axis=-1,
    )
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    z_edge = 0.5 * (z_half_3d[c1] + z_half_3d[c2])
    eoc = mesh.edgesOnCell
    eoc_safe = jnp.maximum(eoc, 0)
    weight = mesh.edgeSignOnCell * (eoc >= 0) * mesh.dvEdge[eoc_safe]
    zb = z_edge[eoc_safe] - z_half_3d[None]
    return (jnp.sum(weight[..., None] * zb * F_int[eoc_safe], axis=0)
            / mesh.areaCell[:, None])


def cross_surface_velocity(u_3d, w, rho_total, z_half_3d, dz, mesh):
    """Ω = w - u·∇z through z* surfaces and the diagnosed ground w.

    Returns ``(omega, w_sfc, P)``: omega (nCells, nlev+1) is zero at the
    model top and the ground (MPAS-A lower boundary Ω_sfc = 0); w_sfc is
    the physical ground vertical velocity u·∇z_s; P is the projected mass
    flux, so the mass flux through an interior interface is rho w - P.
    """
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    rho_e = 0.5 * (rho_total[c1] + rho_total[c2])
    P = _terrain_projection(u_3d, rho_e, z_half_3d, dz, mesh)
    # Interface density: this core's two-point mean, the same one its
    # vertical mass flux uses (so rho_half * omega == rho_half * w - P).
    # MPAS-A uses its fzm/fzp weights; identical on uniform levels.
    rho_half = 0.5 * (rho_total[:, :-1] + rho_total[:, 1:])
    omega = jnp.pad(w[:, 1:-1] - P[:, 1:-1] / rho_half, ((0, 0), (1, 1)))
    w_sfc = P[:, -1] / height_surface_extrapolation(rho_total, dz)
    return omega, w_sfc, P


# ============================================================================
# Slow tendency computation
# ============================================================================

def mpas_compressible_euler_slow_tendencies(
    state: MPASNonHydrostaticState,
    mesh: VoronoiMesh,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
    config: MPASCompressibleEulerConfig,
    physics_tendency: MPASNonHydrostaticTendencies | None = None,
    conservative_tracers: bool = False,
    terrain: bool | None = None,
    *,
    theta_coefs: MPASAdvectionCoefs,
) -> MPASNonHydrostaticTendencies:
    """Compute slow (advective) tendencies for the MPAS compressible Euler equations.

    These are evaluated once per RK3 stage and held constant during
    acoustic substeps. ``conservative_tracers=True`` (the model step,
    #2641) leaves tracer advection to :func:`mpas_conservative_tracer_stage`
    and returns only the physics tracer tendency.  The horizontal pressure
    force and mass divergence are not here: :func:`mpas_acoustic_substeps`
    applies them, so ``drho_prime_dt`` holds physics only.  ``terrain=False``
    (static) skips the terrain metric terms, which are identically zero on
    flat terrain; ``None`` derives it from the (concrete) surface height.
    ``theta_coefs`` is ``mpas_advection_coefficients(mesh)``, for the edge
    values of w as in :func:`mpas_acoustic_substeps` for theta.
    """
    if terrain is None:
        terrain = has_terrain(terrain_metric)
    u_3d = state.u.data           # (nEdges, nlev)
    w = state.w.data              # (nCells, nlev+1)
    theta_p = state.theta_prime.data  # (nCells, nlev)
    rho_p = state.rho_prime.data      # (nCells, nlev)
    tracers = state.tracers.data      # (nCells, nlev, n_tracers)

    rho_0 = height_coord.rho_ref        # (nlev,)
    theta_0 = height_coord.theta_ref    # (nlev,)
    dz = height_coord.dz                # (nlev,)
    dz_half = height_coord.dz_half      # (nlev-1,)
    J = terrain_metric.jacobian         # (nCells,)

    c1 = mesh.cellsOnEdge[0]  # (nEdges,)
    c2 = mesh.cellsOnEdge[1]

    _, rho_total = sanitize_theta_rho(theta_0 + theta_p, rho_0 + rho_p)

    # --- 1. All-levels horizontal momentum terms (3D-native) ---
    # ``operators_voronoi`` exposes ``*_3d`` variants that broadcast
    # over the trailing level axis natively, so the previous per-level
    # ``jax.lax.scan`` + 3 ``jnp.moveaxis`` round-trip is redundant.

    ke_3d = kinetic_energy_cell_3d(u_3d, mesh)             # (nCells, nlev)
    grad_ke_3d = gradient_edge_3d(ke_3d, mesh)

    rho_e_3d = cell_to_edge_avg_3d(rho_total, mesh)        # (nEdges, nlev)

    # PV flux (Coriolis + vorticity).  Use rho*dz as thickness proxy
    # for mass-weighted PV.  ``rho_e_3d`` exists already, so the matching
    # edge-thickness proxy is just ``rho_e_3d * dz`` — pass it via ``h_edge_3d=`` to
    # skip the internal ``edge_thickness_3d`` (one redundant
    # ``cellsOnEdge`` gather).
    h_proxy_3d = rho_total * dz[None, :]                   # (nCells, nlev)
    h_proxy_edge_3d = rho_e_3d * dz[None, :]               # (nEdges, nlev)
    f_v = mesh.fVertex if config.use_coriolis else jnp.zeros_like(mesh.fVertex)
    q_v_3d = potential_vorticity_vertex_3d(u_3d, h_proxy_3d, f_v, mesh)

    if config.pv_scheme == "energy":
        pv_flux_3d = pv_flux_energy_conserving_3d(
            u_3d, h_proxy_3d, q_v_3d, mesh,
            h_edge_3d=h_proxy_edge_3d,
        )
    elif config.pv_scheme == "enstrophy":
        pv_flux_3d = pv_flux_enstrophy_conserving_3d(
            u_3d, h_proxy_3d, q_v_3d, mesh,
            h_edge_3d=h_proxy_edge_3d,
        )
    else:
        raise ValueError(
            f"Unknown pv_scheme {config.pv_scheme!r}; "
            "expected one of: 'energy', 'enstrophy'."
        )

    du_dt_3d = pv_flux_3d - grad_ke_3d

    # Viscosity: the SHARED MPAS momentum dissipation (del2 / del4 with the
    # inner-del2 reuse) -- one body with the MPAS PE (the same scalar
    # ``nu_del2 * del2`` product as before, bit for bit).  The PE's div-4
    # damping and top del2 sponge stay OFF here: no config selects them on
    # this lane and their KE loss has no recorded sink (#2900).
    du_dt_3d = mpas_momentum_dissipation(
        du_dt_3d, u_3d, mesh, _CEDissipation(config.nu_del2, config.nu_del4))

    # Theta advection and diffusion are in the acoustic loop, on its mass flux.
    dtheta_p_dt = jnp.zeros_like(theta_p)

    # --- 2. Vertical advection of u ---
    # Transport through z* surfaces uses Omega = w - u.grad z (MPAS-A).
    if terrain:
        omega, _, _ = cross_surface_velocity(
            u_3d, w, rho_total, terrain_metric.z_half_3d, dz, mesh)
    else:
        omega = w
    du_dt_3d = du_dt_3d + _vertical_momentum_transport(
        u_3d, omega, rho_total, dz, J, c1, c2)

    # --- 3. Sponge layer ---
    sponge = sponge_profile(
        height_coord.z_full, height_coord.H,
        config.sponge_width, config.sponge_coeff,
    )
    du_dt_3d = du_dt_3d - sponge * u_3d
    dtheta_p_dt = dtheta_p_dt - sponge * theta_p

    sponge_half = sponge_profile(
        height_coord.z_half, height_coord.H,
        config.sponge_width, config.sponge_coeff,
    )

    # --- 4. w tendency (slow part: transport + sponge) ---
    dw_dt = _w_transport(
        w, u_3d, omega, rho_total, rho_e_3d, dz, J, mesh, theta_coefs,
        config.theta_coef_3rd_order, config.theta_upwind_width_ms,
    ) - sponge_half * w

    # --- 5. Tracer advection ---
    n_tracers = tracers.shape[-1] if tracers.ndim > 1 else 0
    if n_tracers > 0 and not conservative_tracers:
        dtracers_dt = _tracer_tendencies(
            tracers, u_3d, omega, dz, dz_half, J, mesh, c1, c2,
        )
    else:
        dtracers_dt = jnp.zeros_like(tracers)

    # --- 6. Add physics tendencies (the only slow rho' source) ---
    drho_p_dt = jnp.zeros_like(rho_p)
    if physics_tendency is not None:
        du_dt_3d = du_dt_3d + physics_tendency.du_dt.data
        dw_dt = dw_dt + physics_tendency.dw_dt.data
        dtheta_p_dt = dtheta_p_dt + physics_tendency.dtheta_prime_dt.data
        drho_p_dt = drho_p_dt + physics_tendency.drho_prime_dt.data
        dtracers_dt = dtracers_dt + physics_tendency.dtracers_dt.data

    return MPASNonHydrostaticTendencies(
        du_dt=Field(data=du_dt_3d, name="du_dt",
                    dims=("nEdges", "nlev"), units="m/s²"),
        dw_dt=Field(data=dw_dt, name="dw_dt",
                    dims=("nCells", "nlev_half"), units="m/s²"),
        dtheta_prime_dt=Field(data=dtheta_p_dt, name="dtheta_prime_dt",
                              dims=("nCells", "nlev"), units="K/s"),
        drho_prime_dt=Field(data=drho_p_dt, name="drho_prime_dt",
                            dims=("nCells", "nlev"), units="kg/m³/s"),
        dphis_dt=Field(data=jnp.zeros_like(state.phis.data),
                       name="dphis_dt", dims=("nCells",), units="m²/s³"),
        dtracers_dt=Field(data=dtracers_dt, name="dtracers_dt",
                          dims=("nCells", "nlev", "tracer"), units="1/s"),
    )


def _vertical_momentum_transport(u, omega, rho_total, dz, J, c1, c2):
    """Vertical transport of the edge wind on continuity's mass flux [m/s²].

    ``m du/dt = -d(F u)/dz* + u dF/dz*`` with ``F`` the edge mean of the upward
    flux ``rho_half Omega`` (zero at both lids), 2-point interface winds and
    ``m`` the edge mean of ``J rho``, the weight of u^2 in the TRiSK kinetic
    energy.  Continuity's vertical part gives ``dm/dt = -dF/dz*``, so column
    momentum ``m u`` and kinetic energy are conserved exactly in the
    semi-discrete equations, over terrain too.  A velocity
    gradient times a level-mean Omega does not, and grew a one-level jet that
    blew up our mountain gap case after 5.3 h.
    """
    flux = (0.5 * (rho_total[:, :-1] + rho_total[:, 1:])) * omega[:, 1:-1]
    J_rho = J[:, None] * rho_total
    mass = 0.5 * (J_rho[c1] + J_rho[c2]) * dz
    return vertical_transport_mass_flux(u, 0.5 * (flux[c1] + flux[c2]), mass)


def _smooth_abs(u, width):
    """|u|, or ``hypot(u, width) - width`` (exactly 0 at rest) for ``width > 0``."""
    return u ** 2 / (jnp.hypot(u, width) + width) if width > 0 else jnp.abs(u)


def _w_transport(w, u, omega, rho_total, rho_e, dz, J, mesh, coefs, coef_3rd, width):
    """Transport of w at the interfaces on continuity's mass fluxes [m/s²].

    ``m dw/dt = -div_h(F w) + w div_h F - d(G w)/dz* + w dG/dz*``.  An interface
    carries half the dry mass ``J rho dz`` of the layer above and below it, in dry
    air the weight of ``w²/2`` in the energy; ``F`` is the mean of the two layers'
    horizontal flux and ``G`` (upward, at the layer centres) of the flux through
    a layer's two faces, so ``dm/dt = -div_h F - dG``.  A uniform w stays
    uniform, and mass-weighted w is only exchanged.  Horizontal edge values as
    for theta (MPAS-A, 3rd order with ``coef_3rd``), vertical ones 2-point, as
    for u.  Zero at the lid and at the ground, where w is prescribed.

    KNOWN DIFFERENCE to an exact energy budget, as for u: the upwind part and the
    4th-order edge values change ``m w²/2``, and in moist air the energy also
    weights ``w²/2`` with the water (``1 + q_t``), which this flux does not
    carry.  The step's energy fixer returns both.
    """
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    m = J[:, None] * rho_total * dz
    m_e = 0.5 * (J[c1] + J[c2])[:, None] * rho_e * dz
    F = 0.5 * (m_e[:, :-1] * u[:, :-1] + m_e[:, 1:] * u[:, 1:])
    m_e = 0.5 * (m_e[:, :-1] + m_e[:, 1:])
    q4, q3 = mpas_edge_reconstruction(w[:, 1:-1], coefs)
    div = divergence_cell_3d(jnp.concatenate(
        [F * q4 + coef_3rd * m_e * _smooth_abs(F / m_e, width) * q3, F], axis=-1), mesh)
    n = F.shape[-1]
    dw_h = -(div[:, :n] - w[:, 1:-1] * div[:, n:]) / (0.5 * (m[:, :-1] + m[:, 1:]))

    flux = jnp.pad(0.5 * (rho_total[:, :-1] + rho_total[:, 1:]) * omega[:, 1:-1],
                   ((0, 0), (1, 1)))
    m_pad = jnp.pad(m, ((0, 0), (1, 1)))
    dw_v = vertical_transport_mass_flux(
        w, 0.5 * (flux[:, :-1] + flux[:, 1:]), 0.5 * (m_pad[:, :-1] + m_pad[:, 1:]))
    return jnp.pad(dw_h + dw_v[:, 1:-1], ((0, 0), (1, 1)))


def _vertical_advection_height_1d(field_3d, w, dz, dz_half, J):
    """Vertical advection for height-based coords: -(w/J) df/dz*.

    Parameters
    ----------
    field_3d : (n, nlev)
    w : (n, nlev+1) at interfaces
    dz : (nlev,)
    dz_half : (nlev-1,)
    J : (n,) or scalar

    Returns
    -------
    (n, nlev) tendency
    """
    nlev = field_3d.shape[-1]
    # w at full levels
    w_full = 0.5 * (w[:, :-1] + w[:, 1:])

    # Vertical gradient at full levels (centred); zero at top/bottom
    # (no ghost cells).  Single Pad HLO op replaces alloc-zeros + scatter.
    if nlev > 2:
        inner = (field_3d[:, :-2] - field_3d[:, 2:]) / (dz_half[:-1] + dz_half[1:])
        df_dz = jnp.pad(inner, ((0, 0), (1, 1)))
    else:
        df_dz = jnp.zeros_like(field_3d)

    J_col = J[:, None] if J.ndim == 1 else J
    return -w_full / J_col * df_dz


def _tracer_tendencies(tracers, u_3d, w, dz, dz_half, J, mesh, c1, c2):
    """Horizontal + vertical advection of tracers.

    Fold the tracer axis into the level axis so the cell→edge gather and
    ``divergence_cell_3d`` operate on a single thicker (nCells, nlev*n_tracers)
    field — one HLO graph for all tracers instead of n_tracers vmap'd graphs.
    """
    nCells, nlev_t, n_tracers = tracers.shape

    # Horizontal advection (advective form): -(div(u*q) - q*div(u)).
    # Reshape so cell→edge gather and divergence run once on all tracers.
    tracers_flat = tracers.reshape(nCells, nlev_t * n_tracers)
    q_e_flat = 0.5 * (tracers_flat[c1] + tracers_flat[c2])  # (nEdges, nlev*n_tracers)
    # Multiply by u_3d via reshape→multiply→reshape so u_3d (nEdges, nlev)
    # broadcasts against the tracer axis without materializing a tile.
    n_edges = q_e_flat.shape[0]
    q_e = q_e_flat.reshape(n_edges, nlev_t, n_tracers)
    flux = u_3d[..., None] * q_e                              # (nEdges, nlev, n_tracers)
    flux_flat = flux.reshape(n_edges, nlev_t * n_tracers)

    # Batch ``div(u)`` (used by the advective-form correction) with the
    # per-tracer ``div(u*q)`` flux divergences into one
    # ``divergence_cell_3d`` call by concatenating along the trailing
    # axis.  ``edgesOnCell`` is gathered once and the
    # ``sign·dvEdge`` weighting applies uniformly.  ``n_tracers + 1``
    # divergences → 1.  Same exploit as Loop 156 for the prescribed-wind
    # tracer transport.
    _u_and_flux = jnp.concatenate(
        [u_3d, flux_flat], axis=-1,
    )  # (nEdges, nlev*(1 + n_tracers))
    _u_flux_div = divergence_cell_3d(_u_and_flux, mesh)
    div_u_3d = _u_flux_div[:, :nlev_t]
    div_uq_flat = _u_flux_div[:, nlev_t:]
    div_uq = div_uq_flat.reshape(nCells, nlev_t, n_tracers)
    horiz = -(div_uq - tracers * div_u_3d[..., None])

    # Vertical advection — local stencil along axis -1, no halo cost.
    # ``_vertical_advection_height_1d`` hard-codes axis 1 as nlev for 2D
    # input, so vmap over the trailing tracer axis to get one batched
    # kernel rather than a Python-unrolled loop.
    def _vert_one(q):
        return _vertical_advection_height_1d(q, w, dz, dz_half, J)

    vert = jax.vmap(_vert_one, in_axes=-1, out_axes=-1)(tracers)
    return horiz + vert


def mpas_conservative_tracer_stage(
    base: MPASNonHydrostaticState,
    eval_state: MPASNonHydrostaticState,
    state_slow: MPASNonHydrostaticState,
    acoustic_out: tuple[MPASNonHydrostaticState, jax.Array],
    slow_tend: MPASNonHydrostaticState,
    dt_eff: float,
    mesh: VoronoiMesh,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
) -> MPASNonHydrostaticState:
    """Mass-conserving tracer update of one split-explicit RK stage (#2641).

    MPAS-A: tracers ride the mass flux continuity used over the stage, in
    flux form on the pseudo-density ``J*rho``. ``acoustic_out`` is
    ``(state, mass_flux)`` of :func:`mpas_acoustic_substeps`: the horizontal
    flux is the time-integrated flux ``J_edge * rho_edge * u`` continuity
    used, and the upward flux ``G`` is recovered exactly from the density
    change the horizontal flux leaves (vertical acoustic continuity is a pure
    flux divergence between rigid lids). Edge and interface tracer values are
    the 2-point averages the advective scheme used. ``dq_slow`` carries
    physics, the only tracer source. Without it ``sum(area*J*dz*rho*q)``
    is conserved to round-off; a uniform
    ``q`` stays uniform unless a rho-only term (sponge, physics, mass fixer)
    changes ``rho``.
    """
    rho_0 = height_coord.rho_ref
    dz = height_coord.dz
    J = terrain_metric.jacobian[:, None]                  # (nCells, 1)
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    q_e = eval_state.tracers.data                         # (nCells, nlev, n_tr)
    n_cells, nlev, n_tr = q_e.shape
    acoustic_out, mass_flux = acoustic_out

    # One gather for air and tracers: the same flux moves both.
    div = divergence_cell_3d(jnp.concatenate(
        [mass_flux,
         (mass_flux[..., None] * 0.5 * (q_e[c1] + q_e[c2])
          ).reshape(-1, nlev * n_tr)], axis=-1), mesh)
    div_mass = div[:, :nlev]
    div_h = div[:, nlev:].reshape(n_cells, nlev, n_tr)

    # Upward mass through interface j (0 = top) = column gain above it.
    drho = acoustic_out.rho_prime.data - state_slow.rho_prime.data
    g_inner = jnp.cumsum(dz * (J * drho + div_mass), axis=-1)[:, :-1]
    g_flux = jnp.pad(g_inner, ((0, 0), (1, 1)))[..., None]  # (nCells, nlev+1, 1)
    q_pad = jnp.pad(q_e, ((0, 0), (1, 1), (0, 0)), mode="edge")
    gq = g_flux * 0.5 * (q_pad[:, :-1] + q_pad[:, 1:])
    gain_z = (gq[:, 1:] - gq[:, :-1]) / dz[:, None]

    rho_b = (rho_0 + base.rho_prime.data)[..., None]
    rho_e = (rho_0 + eval_state.rho_prime.data)[..., None]
    rho_o = (rho_0 + acoustic_out.rho_prime.data)[..., None]
    mq = (rho_b * base.tracers.data + (gain_z - div_h) / J[..., None]
          + dt_eff * rho_e * slow_tend.tracers.data)
    return acoustic_out._replace(
        tracers=acoustic_out.tracers.replace(data=mq / rho_o))


# ============================================================================
# Acoustic substeps
# ============================================================================

def mpas_acoustic_substeps(
    state: MPASNonHydrostaticState,
    slow_tend: MPASNonHydrostaticTendencies,
    dt_s: float,
    n_substeps: int,
    config: SplitExplicitConfig,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
    euler_config: MPASCompressibleEulerConfig,
    mesh: VoronoiMesh,
    theta_coefs: MPASAdvectionCoefs,
    terrain: bool | None = None,
    return_mass_flux: bool = False,
    theta_eval: jax.Array | None = None,
    rho_eval: jax.Array | None = None,
) -> (MPASNonHydrostaticState
      | tuple[MPASNonHydrostaticState, jax.Array]):
    """Forward-backward acoustic substeps on MPAS.

    Each substep:
    1. Forward: update u (horizontal Exner gradient + terrain slope term) and
       w (vertical Exner gradient + buoyancy) from the same old pi', theta'
    2. Backward: update rho' with the horizontal and vertical divergence of
       the new u, w: drho'/dt = -(1/J)[div_h(J rho u) + d(rho Omega)/dz*]
    3. Backward: update rho theta with the same horizontal and vertical mass
       fluxes, so its mass integral is unchanged and a uniform theta stays so

    ``theta_coefs`` is ``mpas_advection_coefficients(mesh)``; ``theta_eval``
    the theta' the horizontal edge values are reconstructed from (the RK
    stage's evaluation state; default the input state). ``rho_eval`` is the
    evaluation state's rho' (default the input state's), at which the
    rho*theta source of an in-loop slow tendency is formed once per stage.

    ``return_mass_flux=True`` also returns the time-integrated horizontal
    mass flux ``sum dt_s J_edge rho_edge u`` [kg/m^2] (nEdges, nlev), the
    flux tracers must ride (:func:`mpas_conservative_tracer_stage`).
    """
    if terrain is None:
        terrain = has_terrain(terrain_metric)
    g = euler_config.g
    c_p = constants.c_pd
    dz = height_coord.dz
    theta_0 = height_coord.theta_ref
    rho_0 = height_coord.rho_ref
    J = terrain_metric.jacobian  # (nCells,)

    # One dtype for the loop carry: an fp32 state on fp64 coordinates promotes,
    # an all-fp32 run stays fp32.
    fields = (state.u.data, state.w.data, state.theta_prime.data,
              state.rho_prime.data)
    dtype = jnp.result_type(*fields, theta_0, rho_0, dz, J, mesh.dcEdge, dt_s)
    # u (nEdges, nlev), w (nCells, nlev+1), theta' and rho' (nCells, nlev)
    u_3d, w, theta_p, rho_p = (f.astype(dtype) for f in fields)
    tracers = state.tracers.data.astype(dtype)   # water held fixed in the loop
    nlev = theta_p.shape[-1]
    z_half_3d = terrain_metric.z_half_3d
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    J_edge = 0.5 * (J[c1] + J[c2])[:, None]
    if terrain:
        # Slope of model level k along the edge (MPAS-A zxu: mean of its two
        # interfaces).
        dzh_e = z_half_3d[c2] - z_half_3d[c1]
        slope_e = 0.5 * (dzh_e[:, :-1] + dzh_e[:, 1:]) / mesh.dcEdge[:, None]

    # Horizontal theta edge value, frozen over the substeps; the upwind part
    # takes its sign from each substep's wind.
    theta_p_eval = theta_p if theta_eval is None else theta_eval.astype(dtype)
    theta_q4, theta_q3 = mpas_edge_reconstruction(
        theta_0 + theta_p_eval, theta_coefs)
    theta_q3 = euler_config.theta_coef_3rd_order * theta_q3
    upwind_width = euler_config.theta_upwind_width_ms
    if euler_config.K_h > 0:
        grad_theta = gradient_edge_3d(theta_p_eval, mesh)
    sound_damping = euler_config.sound_damping
    if sound_damping > 0:
        damping_speed = sound_damping * jnp.sqrt(
            constants.c_pd / constants.c_vd * constants.R_d
            * theta_0 * height_coord.exner_ref).astype(dtype)
        cell_width = jnp.sqrt(mesh.areaCell)[:, None].astype(dtype)

    # MPAS-A adds the large-step tendencies in every acoustic substep
    # (``config.slow_in_acoustic``, the ws_rk3 split), each in its own
    # update: wind with the pressure force (forward), density and
    # rho*theta with the flux divergences (backward); otherwise the caller
    # has added them once before the substeps.
    slow_in_loop = getattr(config, "slow_in_acoustic", False)
    if slow_in_loop:
        s_u, s_w, s_theta, s_rho = (f.astype(dtype) for f in (
            slow_tend.u.data, slow_tend.w.data,
            slow_tend.theta_prime.data, slow_tend.rho_prime.data))
        # d(rho theta)/dt of the slow tendency, frozen at the evaluation
        # state for the whole stage (MPAS-A tend_rt)
        rho_e = rho_0 + (rho_p if rho_eval is None else rho_eval.astype(dtype))
        s_rt = rho_e * s_theta + (theta_0 + theta_p_eval) * s_rho

    def substep_body(i, carry):
        u_c, w_c, theta_p_c, rho_p_c, flux_c = carry

        theta_total, rho_total = sanitize_theta_rho(
            theta_0 + theta_p_c, rho_0 + rho_p_c,
        )

        # --- Forward: update w ---
        # Moist (MPAS): dw/dt = -c_p theta_m/(1+q_t) dpi/dz - g; with the
        # dry hydrostatic reference (dpi_0/dz = -g/(c_p theta_0)) that is
        # -c_p theta_eff dpi'/dz + g (theta' + delta)/theta_0, delta =
        # theta_m/(1+q_t) - theta (vapour lightens, condensate loads).
        _moist = moist_theta_factors(theta_total, tracers,
                                     euler_config.water_vapour_slot,
                                     euler_config.condensate_slots)
        if _moist is None:
            pi_p = compute_exner_perturbation(rho_p_c, theta_p_c, height_coord)
            theta_pgf = theta_total
            theta_b = theta_p_c
            loading = 1.0
        else:
            pi_p = compute_exner_perturbation(
                rho_p_c, theta_p_c + _moist[0], height_coord)
            theta_pgf = _moist[1]
            theta_b = theta_p_c + (_moist[1] - theta_total)
            loading = (theta_total + _moist[0]) / _moist[1]       # 1 + q_t

        # --- Forward: update u ---
        # du/dt = -c_p theta_eff grad_z pi'.  On sloping levels grad_z pi' =
        # grad_z* pi' - s dpi'/dz, so the force gains +c_p theta_eff s dpi'/dz;
        # MPAS-A (tend_u_euler) takes the hydrostatic part of dpi'/dz, which
        # for this Exner perturbation is g theta_b/theta_0, averaged over the
        # two cells.
        du_dt = (-c_p * cell_to_edge_avg_3d(theta_pgf, mesh)
                 * gradient_edge_3d(pi_p, mesh))
        if terrain:
            buoy = buoyancy_coefficient(theta_0, gravity=g) * theta_b
            du_dt = du_dt + slope_e * 0.5 * (buoy[c1] + buoy[c2])
        if slow_in_loop:
            du_dt = du_dt + s_u
        u_new = u_c + dt_s * du_dt

        # Exner gradient at half levels
        dpi_dz_inner = (pi_p[:, :-1] - pi_p[:, 1:]) / (
            0.5 * (dz[:-1] + dz[1:])
        )

        theta_half_inner = 0.5 * (theta_pgf[:, :-1] + theta_pgf[:, 1:])
        theta_p_half = 0.5 * (theta_b[:, :-1] + theta_b[:, 1:])
        theta_0_half = 0.5 * (theta_0[..., :-1] + theta_0[..., 1:])
        buoyancy = g * theta_p_half / theta_0_half

        dw_dt_inner = (
            -c_p * theta_half_inner * dpi_dz_inner / J[:, None]
            + buoyancy
        )

        if slow_in_loop:              # MPAS-A: tend_rw at inner interfaces only
            dw_dt_inner = dw_dt_inner + s_w[:, 1:-1]
        w_new = w_c.at[:, 1:-1].set(
            w_c[:, 1:-1] + dt_s * dw_dt_inner
        )

        # --- Backward: update rho' ---
        # ``rho_w`` zero at top/bottom (rigid BC); single Pad HLO op
        # replaces alloc-zeros + scatter.
        rho_half = 0.5 * (rho_total[:, :-1] + rho_total[:, 1:])
        if terrain:
            _, _, P = cross_surface_velocity(
                u_new, w_new, rho_total, z_half_3d, dz, mesh)
            rho_w = jnp.pad(rho_half * w_new[:, 1:-1] - P[:, 1:-1],
                            ((0, 0), (1, 1)))
        else:
            rho_w = jnp.pad(rho_half * w_new[:, 1:-1], ((0, 0), (1, 1)))

        vert_div = (rho_w[:, :-1] - rho_w[:, 1:]) / dz
        rho_J_edge = J_edge * cell_to_edge_avg_3d(rho_total, mesh)
        mass_flux = rho_J_edge * u_new
        theta_flux = (mass_flux * theta_q4
                      + rho_J_edge * _smooth_abs(u_new, upwind_width) * theta_q3)
        if euler_config.K_h > 0:                      # down-gradient
            theta_flux = theta_flux - rho_J_edge * euler_config.K_h * grad_theta
        div = divergence_cell_3d(jnp.concatenate(
            [mass_flux, theta_flux], axis=-1), mesh)  # > 0 for outflow
        div_h, div_h_theta = div[:, :nlev], div[:, nlev:]

        rho_p_new = rho_p_c - dt_s * (vert_div + div_h) / J[:, None]
        if slow_in_loop:
            rho_p_new = rho_p_new + dt_s * s_rho

        # --- Backward: update theta' ---
        # (J rho theta)_new - (J rho theta) = -dt_s (div_h_theta + vert_theta),
        # solved for theta so that fp32 keeps the small increment.
        theta_raw = theta_0 + theta_p_c
        rho_w_theta = rho_w * jnp.pad(
            0.5 * (theta_raw[:, :-1] + theta_raw[:, 1:]), ((0, 0), (1, 1)))
        vert_theta = (rho_w_theta[:, :-1] - rho_w_theta[:, 1:]) / dz
        theta_p_new = theta_p_c - dt_s / (J[:, None] * (rho_0 + rho_p_new)) * (
            div_h_theta + vert_theta - theta_raw * (div_h + vert_div))
        if slow_in_loop:
            # rho*theta gains dt_s * s_rt; theta_raw * s_rho of it is already
            # in rho_new
            theta_p_new = theta_p_new + dt_s * (
                s_rt - theta_raw * s_rho) / (rho_0 + rho_p_new)

        if sound_damping > 0:
            # The substep's change of rho theta as a pressure p_d * dx (* dz)
            # [Pa] on the substep's new air with its water: momentum is only
            # exchanged.  Heating counts, as in MPAS-A: air that expands at
            # constant pressure is not sound.
            d_rt = -(div_h_theta + vert_theta) / J[:, None]
            if slow_in_loop:
                d_rt = d_rt + s_rt
            p_d = -damping_speed * d_rt / theta_raw
            rho_air = (rho_0 + rho_p_new) * loading
            u_new = u_new + dt_s * gradient_edge_3d(
                p_d * cell_width, mesh) / cell_to_edge_avg_3d(rho_air, mesh)
            p_dz, m = p_d * dz, rho_air * dz      # interface: half of both layers
            w_new = w_new.at[:, 1:-1].add(
                dt_s * (p_dz[:, :-1] - p_dz[:, 1:]) / (0.5 * (m[:, :-1] + m[:, 1:])))

        return (u_new, w_new, theta_p_new, rho_p_new,
                flux_c + dt_s * mass_flux)

    u_final, w_final, theta_p_final, rho_p_final, flux_sum = jax.lax.fori_loop(
        0, n_substeps, substep_body,
        (u_3d, w, theta_p, rho_p, jnp.zeros_like(u_3d)),
    )
    if terrain:
        w_final = _with_surface_w(
            u_final, w_final, theta_p_final, rho_p_final, height_coord,
            terrain_metric, mesh)

    out = MPASNonHydrostaticState(
        u=state.u.replace(data=u_final),
        w=state.w.replace(data=w_final),
        theta_prime=state.theta_prime.replace(data=theta_p_final),
        rho_prime=state.rho_prime.replace(data=rho_p_final),
        phis=state.phis,
        tracers=(state.tracers.replace(data=state.tracers.data + (
            n_substeps * dt_s) * slow_tend.tracers.data) if slow_in_loop
                 else state.tracers),
    )
    return (out, flux_sum) if return_mass_flux else out


def _with_surface_w(u_3d, w, theta_p, rho_p, height_coord, terrain_metric,
                    mesh):
    """Set the ground w to its kinematic value u·∇z_s (Ω_sfc = 0)."""
    _, rho_total = sanitize_theta_rho(
        height_coord.theta_ref + theta_p, height_coord.rho_ref + rho_p)
    _, w_sfc, _ = cross_surface_velocity(
        u_3d, w, rho_total, terrain_metric.z_half_3d, height_coord.dz, mesh)
    return w.at[:, -1].set(w_sfc)


# ============================================================================
# Total energy
# ============================================================================

def mpas_nh_energy_terms(fields, height_coord, terrain_metric, mesh, config):
    """``(KE + g z [J/kg], 1 + q_t, rho_d [kg/m^3], theta_m, T_m [K])`` per cell
    and layer, ``T_m = theta_m pi``.

    Their total energy ``rho_d [(1 + q_t)(KE + g z) + c_vd T_m]`` [J/m^3] is the
    invariant of the continuous equations.  ``fields =
    (u, w, theta', rho', tracers)``.  KE is the TRiSK cell value of u plus the
    interface mean of w^2.  Accumulator precision (fp64 under x64).
    """
    acc = conservation_accumulator()
    u, w, theta_p, rho_p, tracers = (f.astype(acc) for f in fields)
    theta = height_coord.theta_ref.astype(acc) + theta_p
    rho = height_coord.rho_ref.astype(acc) + rho_p
    moist = moist_theta_factors(theta, tracers, config.water_vapour_slot,
                                config.condensate_slots)
    theta_m = theta if moist is None else theta + moist[0]
    loading = jnp.ones_like(theta) if moist is None else theta_m / moist[1]
    T_m = theta_m * (constants.R_d * rho * theta_m / constants.p_ref) ** (
        constants.R_d / constants.c_vd)
    z_half = terrain_metric.z_half_3d.astype(acc)
    z = 0.5 * (z_half[:, :-1] + z_half[:, 1:])
    ke = kinetic_energy_cell_3d(u, mesh) + 0.25 * (w[:, :-1] ** 2 + w[:, 1:] ** 2)
    return ke + config.g * z, loading, rho, theta_m, T_m


def _energy_fields(s):
    return (s.u.data, s.w.data, s.theta_prime.data, s.rho_prime.data,
            s.tracers.data)


# ============================================================================
# Model class
# ============================================================================

class MPASCompressibleEulerModel(IntegrationMixin):
    """Non-hydrostatic compressible Euler model on an MPAS Voronoi mesh.

    Parameters
    ----------
    mesh : VoronoiMesh
    height_coord : HeightCoordinate
    terrain_metric : TerrainMetric
    config : MPASCompressibleEulerConfig, optional
    base_state : BaseState3D, optional
        Physical-height base state (``compute_base_state_3d``).  Required
        with terrain; on flat terrain the 1-D reference is used.
    """

    def __init__(
        self,
        mesh: VoronoiMesh,
        height_coord: HeightCoordinate,
        terrain_metric: TerrainMetric,
        config: MPASCompressibleEulerConfig | None = None,
        base_state: BaseState3D | None = None,
    ):
        self.mesh = mesh
        self.height_coord = height_coord
        self.terrain_metric = terrain_metric
        self.config = config or MPASCompressibleEulerConfig()
        if not self.config.sound_damping >= 0.0:
            raise ValueError(
                "MPASCompressibleEulerModel: sound_damping must be >= 0, got "
                f"{self.config.sound_damping}; a negative one feeds sound waves.")
        self._terrain = has_terrain(terrain_metric)
        if self._terrain and height_coord.n_levels < 3:
            raise ValueError(
                "MPASCompressibleEulerModel: terrain needs >= 3 levels "
                "(MPAS-A ground extrapolation uses the lowest three).")
        if base_state is None:
            if self._terrain:
                raise ValueError(
                    "MPASCompressibleEulerModel: terrain needs a physical-"
                    "height base state; pass base_state="
                    "compute_base_state_3d(height_coord, terrain_metric, "
                    "theta_ref_fn).")
            self._hc_dyn = height_coord
        else:
            self._hc_dyn = height_coord._replace(
                rho_ref=base_state.rho, theta_ref=base_state.theta,
                exner_ref=base_state.exner)
        self._theta_coefs = mpas_advection_coefficients(mesh)
        # Largest rate the sponge applies (w is held at 0 on the lid).
        z = np.concatenate([np.asarray(height_coord.z_full),
                            np.asarray(height_coord.z_half)[1:-1]])
        self._sponge_rate_max = float(jnp.max(sponge_profile(
            z, height_coord.H, self.config.sponge_width,
            self.config.sponge_coeff)))
        self._sound_substep_max = _sound_substep_max(
            self.config.sound_damping, self._hc_dyn, terrain_metric.jacobian)
        # iter-8: lazy fp64 dry-mass snapshot for anchor-to-initial.
        self._target_mass: jax.Array | None = None



    def compute_dry_mass(self, state) -> jax.Array:
        """Global dry mass ``∫ J · (rho_ref + rho_prime) · dz · dA`` (fp64)."""
        return compute_nh_dry_mass_mpas(
            state.rho_prime.data, self._hc_dyn,
            self.terrain_metric, self.mesh,
        )

    def tendencies(
        self,
        state: MPASNonHydrostaticState,
        physics_tendency: MPASNonHydrostaticTendencies | None = None,
    ) -> MPASNonHydrostaticTendencies:
        return mpas_compressible_euler_slow_tendencies(
            state, self.mesh, self._hc_dyn, self.terrain_metric,
            self.config, physics_tendency, terrain=self._terrain,
            theta_coefs=self._theta_coefs,
        )

    def step(
        self,
        state: MPASNonHydrostaticState,
        dt: float,
        physics_fn=None,
    ) -> MPASNonHydrostaticState:
        """Outer wrapper: snapshots dry mass on first call when
        ``anchor_mass_to_initial`` is on (fp64, outside JIT).  Refuses a
        sponge rate * dt or a sound substep above the integrator's limit when
        ``dt`` is concrete; a traced ``dt`` (or, for sound, a traced grid)
        cannot be checked."""
        # NH MPAS does not thread a PhysicsState carry — refuse a stateful
        # make_physics(model_type="nonhydrostatic") fn rather than silently
        # reseed its prognostic fields every step (#405/#413).
        refuse_unthreaded_stateful_physics(
            physics_fn, None, where="NH MPAS step()")
        limit = _sponge_rate_dt_max(self.config.outer_integrator)
        if not isinstance(dt, jax.core.Tracer) and (
                self._sponge_rate_max * float(dt) > limit):
            raise ValueError(
                f"NH MPAS sponge: rate * dt = {self._sponge_rate_max:.4g} 1/s "
                f"* {float(dt):g} s = {self._sponge_rate_max * float(dt):.3g} "
                f"exceeds {limit}, where an explicit "
                f"{self.config.outer_integrator} step starts to amplify the "
                "wind. Lower sponge_coeff or dt.")
        n = self.config.n_acoustic_substeps         # the split refuses n <= 0
        if n > 0 and not isinstance(dt, jax.core.Tracer):
            # the longest stage is dt / 2 with four stages, else dt
            stage = 0.5 if limit == _SPONGE_RATE_DT_MAX_4STAGE else 1.0
            dt_s = stage * float(dt) / n
            if dt_s > self._sound_substep_max:
                raise ValueError(
                    f"NH MPAS sound substep: {dt_s:.4g} s is longer than "
                    f"{self._sound_substep_max:.4g} s, where the explicit vertical "
                    "starts to amplify sound waves in the thinnest layer. Raise "
                    "n_acoustic_substeps or lower dt.")
        target_mass = self._target_mass
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and target_mass is None):
            target_mass = self.compute_dry_mass(state)
            if not isinstance(target_mass, jax.core.Tracer):
                # Designed eager path: cache the concrete t=0 mass so
                # later segments keep anchoring to the same constant.
                self._target_mass = target_mass
            # Traced path (step() inside an OUTER jit/grad/scan): NEVER
            # cache — a tracer stored on self leaks into the next trace
            # (UnexpectedTracerError; gh-417, same class as the
            # primitive_eq_cdgrid A1-gate bug).  Thread the per-call
            # pre-step mass instead (telescoping fixer semantics).
        return self._step_jit(state, dt, physics_fn, target_mass)

    @partial(jax.jit, static_argnums=(0, 3))
    def _step_jit(
        self,
        state: MPASNonHydrostaticState,
        dt: float,
        physics_fn=None,
        target_mass=None,
    ) -> MPASNonHydrostaticState:
        """Advance one time step using split-explicit RK3.

        Parameters
        ----------
        state : MPASNonHydrostaticState
        dt : float
        physics_fn : callable, optional
            Function (state, mesh, height_coord, terrain_metric) -> tendencies.
        target_mass : jax.Array | None
            Anchored dry mass; passed by ``step()``.  Skipped when fix_mass
            is off OR ``anchor_mass_to_initial`` is off.
        """
        options = getattr(physics_fn, "option_tracer_slots", {})
        config = self.config
        hail_slot = options.get("q_h")
        if hail_slot is not None and hail_slot not in config.condensate_slots:
            config = config._replace(condensate_slots=config.condensate_slots + (hail_slot,))
        # ws_rk3 is the MPAS-A split: the slow tendency enters every
        # acoustic substep, as in atm_advance_acoustic_step.
        se_config = SplitExplicitConfig(
            n_substeps=config.n_acoustic_substeps,
            outer_integrator=config.outer_integrator,
            slow_in_acoustic=config.outer_integrator.lower() == "ws_rk3",
        )
        conservative = (state.tracers.data.ndim == 3
                        and state.tracers.data.shape[-1] > 0)

        def energy_terms(fields):
            return mpas_nh_energy_terms(fields, self._hc_dyn,
                                        self.terrain_metric, self.mesh, config)

        def applied_energy(fields):
            # The ground w is diagnosed from u: a physics dw there is not applied.
            u, w, theta_p, rho_p, tracers = fields
            if self._terrain:
                w = _with_surface_w(u, w, theta_p, rho_p, self._hc_dyn,
                                    self.terrain_metric, self.mesh)
            phi, load, rho, _, T_m = energy_terms((u, w, theta_p, rho_p, tracers))
            return rho * (load * phi + constants.c_vd * T_m)

        physics_power = []      # dE/dt [W/m^3], one entry per RK stage

        def slow_tendency_fn(s):
            # ``phis`` is static (#2704): SSP-RK stage combinations move it
            # by ULPs, so every stage sees the step's input terrain.
            s = s._replace(phis=state.phis)
            phys = None
            if physics_fn is not None:
                _phys_result = physics_fn(
                    s, self.mesh, self._hc_dyn, self.terrain_metric,
                )
                phys = _phys_result[0] if type(_phys_result) is tuple else _phys_result
                if config.energy_fixer:
                    fields = _energy_fields(s)
                    drho, dq = phys.drho_prime_dt.data, phys.dtracers_dt.data
                    if conservative:     # a rho source leaves rho*q unchanged
                        dq = dq - s.tracers.data * (drho / density(s))[..., None]
                    rates = (phys.du_dt.data, phys.dw_dt.data,
                             phys.dtheta_prime_dt.data, drho, dq)
                    physics_power.append(jax.jvp(
                        applied_energy, (fields,),
                        (tuple(jnp.broadcast_to(r, f.shape).astype(f.dtype)
                               for r, f in zip(rates, fields)),))[1])
            tend = mpas_compressible_euler_slow_tendencies(
                s, self.mesh, self._hc_dyn, self.terrain_metric,
                config, phys, conservative_tracers=conservative,
                terrain=self._terrain, theta_coefs=self._theta_coefs,
            )
            return MPASNonHydrostaticState(
                u=s.u.replace(data=tend.du_dt.data),
                w=s.w.replace(data=tend.dw_dt.data),
                theta_prime=s.theta_prime.replace(data=tend.dtheta_prime_dt.data),
                rho_prime=s.rho_prime.replace(data=tend.drho_prime_dt.data),
                phis=s.phis.replace(data=jnp.zeros_like(s.phis.data)),
                tracers=s.tracers.replace(data=tend.dtracers_dt.data),
            )

        def acoustic_update_fn(s, slow_tend, dt_s, n_sub, cfg, eval_state):
            return mpas_acoustic_substeps(
                s, slow_tend, dt_s, n_sub, cfg,
                self._hc_dyn, self.terrain_metric, config, self.mesh,
                self._theta_coefs, terrain=self._terrain, return_mass_flux=True,
                theta_eval=eval_state.theta_prime.data,
                rho_eval=eval_state.rho_prime.data,
            )

        # RK blends act on rho*theta' and rho*tracer, theta' riding as the last
        # slot of the tracer array.  The blended rho is the same blend, so this
        # equals blending rho*theta, and a resting state stays at rest exactly.
        rho_ref, theta_ref = self._hc_dyn.rho_ref, self._hc_dyn.theta_ref

        def mass_fields(s):
            theta_p = s.theta_prime.data[..., None]
            return (jnp.concatenate([s.tracers.data, theta_p], axis=-1)
                    if conservative else theta_p)

        def with_mass_fields(s, q):
            # Packing promotes to the widest slot; each field keeps its own.
            def own_dtype(x, field):
                return field.replace(data=x.astype(
                    jnp.result_type(rho_ref, s.rho_prime.data, field.data)))

            s = s._replace(theta_prime=own_dtype(q[..., -1], s.theta_prime))
            return (s._replace(tracers=own_dtype(q[..., :-1], s.tracers))
                    if conservative else s)

        def finish_stage(base, eval_state, state_slow, acoustic_out, slow, dt_eff):
            if not conservative:
                return acoustic_out[0]
            return mpas_conservative_tracer_stage(
                base, eval_state, state_slow, acoustic_out, slow, dt_eff,
                mesh=self.mesh, height_coord=self._hc_dyn,
                terrain_metric=self.terrain_metric)

        def density(s):
            return rho_ref + s.rho_prime.data

        tracer_mass = TracerMassHooks(
            density=density, tracers=mass_fields,
            with_tracers=with_mass_fields, finish_stage=finish_stage,
            acoustic_eval_state=True)
        state_new = split_explicit_step(
            state, slow_tendency_fn, acoustic_update_fn, dt, se_config,
            tracer_mass=tracer_mass,
        )._replace(phis=state.phis)  # static terrain (#2704), input bytes

        # iter-8: anchored dry-mass fixer (opt-in via fix_mass +
        # anchor_mass_to_initial).  Uniform additive correction to
        # ``rho_prime``; preserves rho gradients (same property as
        # cubed-sphere ``fix_mass_nonhydrostatic``).
        if (self.config.fix_mass and target_mass is not None):
            before = state_new
            state_new = fix_mass_nonhydrostatic_mpas(
                state_new, target_mass,
                self._hc_dyn, self.terrain_metric, self.mesh,
            )
            # The fixer shifts dry density only; hold rho*theta, rho*q fixed.
            ratio = density(before) / density(state_new)
            q = mass_fields(before) * ratio[..., None]
            q = q.at[..., -1].add(theta_ref * (ratio - 1.0))
            state_new = with_mass_fields(state_new, q)

        if options:
            # Match the conservative transport measure J * dz * rho * area.
            layer_mass = ((self._hc_dyn.rho_ref + state_new.rho_prime.data)
                          * self.terrain_metric.jacobian[..., None] * self._hc_dyn.dz)
            tracers = apply_packed_option_positivity(
                state_new.tracers.data, options, layer_mass,
                width_rel=(physics_fn.icon_2mom_lwf_bound_width_rel
                           if "qgl" in options or "qhl" in options else None),
                area=self.mesh.areaCell)
            state_new = state_new._replace(tracers=state_new.tracers.replace(data=tracers))

        if self._terrain:
            state_new = state_new._replace(w=state_new.w.replace(data=_with_surface_w(
                state_new.u.data, state_new.w.data, state_new.theta_prime.data,
                state_new.rho_prime.data, self._hc_dyn, self.terrain_metric,
                self.mesh)))
        if not config.energy_fixer:
            return state_new
        if get_matching_voronoi_layout(self.mesh) is not None:
            raise ValueError(
                "MPASCompressibleEulerModel: energy_fixer needs the whole mesh, "
                "got one rank's Voronoi partition (its sums miss other ranks).")
        # Last, so the mass fixer and the positivity step are energy-neutral too.
        phi, load, rho, theta_m, T_m = jax.vmap(energy_terms)(tuple(
            jnp.stack([a, b]) for a, b in zip(
                _energy_fields(state), _energy_fields(state_new))))
        # Old minus new from the change of each factor: exactly 0 at rest, where a
        # difference of two rounded products or powers is not.
        # Internal energy ~ (rho theta_m)^(c_p/c_v).
        ratio = (rho[1] / rho[0]) * (theta_m[1] / theta_m[0])
        deficit = (rho[0] * load[0] * (phi[0] - phi[1])
                   + phi[1] * (rho[0] * (load[0] - load[1])
                               + load[1] * (rho[0] - rho[1]))
                   - constants.c_vd * rho[0] * T_m[0] * jnp.expm1(
                       constants.c_pd / constants.c_vd * jnp.log(ratio)))
        if physics_power:
            deficit = deficit + dt * sum(
                b * p for b, p in zip(STAGE_WEIGHTS[config.outer_integrator.lower()],
                                      physics_power, strict=True))
        depth = (self.terrain_metric.jacobian.astype(deficit.dtype)[:, None]
                 * self._hc_dyn.dz.astype(deficit.dtype))
        dT = nh_energy_fixer_dT_mpas((deficit * depth).sum(-1),
                                     (rho[1] * depth).sum(-1), self.mesh)
        # T_m ~ theta^(c_p/c_v) at fixed density and water: raises c_vd T_m by
        # exactly c_vd dT.
        theta_p = state_new.theta_prime.data
        warm = (theta_ref + theta_p) * jnp.expm1(
            constants.c_vd / constants.c_pd * jnp.log1p(dT / T_m[1]))
        return state_new._replace(theta_prime=state_new.theta_prime.replace(
            data=theta_p + warm.astype(theta_p.dtype)))

    # integrate() and integrate_scan() inherited from IntegrationMixin
