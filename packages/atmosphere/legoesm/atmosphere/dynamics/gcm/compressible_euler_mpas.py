"""Non-hydrostatic compressible Euler equations on MPAS Voronoi meshes.

Solves the fully compressible Euler equations using TRiSK operators on
C-grids with height-based terrain-following (z*) coordinates and
reference-state subtraction.

Equations (moist, MPAS; dry: q = 0, θ_m = θ_eff = θ):
    du/dt   = F_pv - grad(KE) - c_p θ_eff grad(π') + s g θ_b/θ₀ + visc + vert_adv + sponge
    dw/dt   = -c_p θ_eff (1/J) ∂π'/∂z* + g θ_b/θ₀ + sponge,  θ_b = θ' + θ_eff - θ
    π       = (R_d ρ_d θ_m / p_0)^(R_d/c_v),  θ_m = θ (1 + (R_v/R_d) q_v),
    θ_eff   = θ_m / (1 + q_t)   (q_t = vapour + condensate tracer slots)
    dθ'/dt  = -v·∇θ - (Ω/J) ∂θ/∂z* + diffusion + sponge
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

Known gaps (separate work): horizontal theta fluxes are not J-weighted;
w has no vertical advection; the sponge uses the 1-D z* profile.  Physics
callbacks receive the physical-height base state (``height_coord`` with
3-D ``rho_ref``/``theta_ref``/``exner_ref``) so ``ref + prime`` is the
physical state.

Time integration: split-explicit (SSP-RK3 outer + forward-backward
acoustic substeps for fast sound/gravity waves).

References
----------
- Skamarock & Klemp (2008): A Time-Split Nonhydrostatic Atmospheric Model.
- Skamarock et al. (2012): MPAS-Atmosphere. Mon. Wea. Rev., 140, 3090-3105.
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
    fix_mass_nonhydrostatic_mpas,
)
from legoesm.core.operators_voronoi import (
    # 3D-native operators (loop-free per-level computation).
    divergence_cell_3d,
    gradient_edge_3d,
    kinetic_energy_cell_3d,
    potential_vorticity_vertex_3d,
    pv_flux_energy_conserving_3d,
    pv_flux_enstrophy_conserving_3d,
    cell_to_edge_avg_3d,
)
from legoesm.grids.voronoi import VoronoiMesh
from legoesm.grids.vertical import BaseState3D, HeightCoordinate, TerrainMetric
from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    NH_CONDENSATE_SLOTS,
    NH_VAPOUR_SLOT,
    compute_exner_perturbation,
    moist_theta_factors,
)
from legoesm.core.sponge import sponge_profile
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_momentum_dissipation
from legoesm.atmosphere.physics.thermodynamics import sanitize_theta_rho
from legoesm.timestepping.integration import (
    IntegrationMixin,
    refuse_unthreaded_stateful_physics,
)
from legoesm.timestepping.split_explicit import (
    split_explicit_step,
    SplitExplicitConfig,
    TracerMassHooks,
)
from legoesm import constants


class MPASCompressibleEulerConfig(NamedTuple):
    """Configuration for the MPAS non-hydrostatic compressible Euler model."""
    g: float = constants.g
    nu_del2: float = 0.0           # del2 viscosity for u [m²/s]
    nu_del4: float = 0.0           # del4 viscosity for u [m⁴/s]
    K_h: float = 0.0               # scalar diffusion [m²/s]
    pv_scheme: str = "energy"      # "energy" or "enstrophy"
    sponge_width: float = 10000.0  # sponge layer width from top [m]
    sponge_coeff: float = 0.05     # max Rayleigh damping rate [1/s]
    n_acoustic_substeps: int = 6
    use_coriolis: bool = True
    outer_integrator: str = "ssp_rk3"
    fix_mass: bool = False                 # iter-8: opt-in anchored dry-mass fixer
    anchor_mass_to_initial: bool = False   # iter-8: snapshot target on first step
    # Water slots of the tracer array (moisture in the EOS / PGF / buoyancy,
    # MPAS theta_m formulation): the microphysics layout by default; a run
    # whose tracers are passive dyes sets water_vapour_slot=None.
    water_vapour_slot: int | None = NH_VAPOUR_SLOT
    condensate_slots: tuple = NH_CONDENSATE_SLOTS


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

def has_terrain(terrain_metric: TerrainMetric) -> bool:
    """Static terrain flag from the surface height.

    A traced ``z_s`` (metric passed as a jit argument) takes the terrain
    path: on flat terrain every terrain term is exactly zero there (level
    slope 0, ``zb`` 0, so Omega = w), so the result equals the flat path.
    """
    if isinstance(terrain_metric.z_s, jax.core.Tracer):
        return True
    return bool(np.any(np.asarray(terrain_metric.z_s) != 0.0))


def _surface_extrapolation_coeffs(dz):
    """MPAS-A ``cf1, cf2, cf3`` (mpas_init_atm_cases.F, COF1/COF2 form).

    Weights of the lowest three layers giving a value at the ground.
    MPAS indexes bottom-up; ``dz`` here is top-to-bottom.
    """
    dzw1, dzw2, dzw3 = dz[-1], dz[-2], dz[-3]
    dzu2 = 0.5 * (dzw2 + dzw1)
    dzu3 = 0.5 * (dzw3 + dzw2)
    fzp2 = 0.5 * dzw2 / dzu2
    fzm2 = 0.5 * dzw1 / dzu2
    cof1 = (2.0 * dzu2 + dzu3) / (dzu2 + dzu3) * dzw1 / dzu2
    cof2 = dzu2 / (dzu2 + dzu3) * dzw1 / dzu3
    return fzp2 + cof1, fzm2 - cof1 - cof2, cof2


def _to_surface(f, dz):
    cf1, cf2, cf3 = _surface_extrapolation_coeffs(dz)
    return cf1 * f[:, -1] + cf2 * f[:, -2] + cf3 * f[:, -3]


def _to_interfaces(f, dz):
    """Linear interpolation to interior interfaces (MPAS-A fzm/fzp)."""
    return (dz[1:] * f[:, :-1] + dz[:-1] * f[:, 1:]) / (dz[:-1] + dz[1:])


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
        [jnp.zeros_like(F[:, :1]), _to_interfaces(F, dz),
         _to_surface(F, dz)[:, None]],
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
    w_sfc = P[:, -1] / _to_surface(rho_total, dz)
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
) -> MPASNonHydrostaticTendencies:
    """Compute slow (advective) tendencies for the MPAS compressible Euler equations.

    These are evaluated once per RK3 stage and held constant during
    acoustic substeps. ``conservative_tracers=True`` (the model step,
    #2641) leaves tracer advection to :func:`mpas_conservative_tracer_stage`
    and returns only the physics tracer tendency.  ``terrain=False``
    (static) skips the terrain metric terms, which are identically zero on
    flat terrain; ``None`` derives it from the (concrete) surface height.
    """
    if terrain is None:
        terrain = has_terrain(terrain_metric)
    u_3d = state.u.data           # (nEdges, nlev)
    w = state.w.data              # (nCells, nlev+1)
    theta_p = state.theta_prime.data  # (nCells, nlev)
    rho_p = state.rho_prime.data      # (nCells, nlev)
    tracers = state.tracers.data      # (nCells, nlev, n_tracers)

    c_p = constants.c_pd
    rho_0 = height_coord.rho_ref        # (nlev,)
    theta_0 = height_coord.theta_ref    # (nlev,)
    dz = height_coord.dz                # (nlev,)
    dz_half = height_coord.dz_half      # (nlev-1,)
    J = terrain_metric.jacobian         # (nCells,)

    c1 = mesh.cellsOnEdge[0]  # (nEdges,)
    c2 = mesh.cellsOnEdge[1]
    nlev = theta_p.shape[-1]

    theta_total, rho_total = sanitize_theta_rho(
        theta_0 + theta_p, rho_0 + rho_p,
    )

    # --- 1. Exner perturbation and horizontal pressure gradient ---
    # Moist (MPAS): EOS on theta_m with the dry density; PGF coefficient
    # c_p theta_m / (1 + q_t).  Dry (no tracers): theta, bitwise.
    _moist = moist_theta_factors(theta_total, tracers, config.water_vapour_slot,
                                 config.condensate_slots)
    if _moist is None:
        pi_prime = compute_exner_perturbation(rho_p, theta_p, height_coord)
    else:
        pi_prime = compute_exner_perturbation(rho_p, theta_p + _moist[0], height_coord)

    # --- All-levels momentum and continuity (3D-native) ---
    # ``operators_voronoi`` exposes ``*_3d`` variants that broadcast
    # over the trailing level axis natively, so the previous per-level
    # ``jax.lax.scan`` + 3 ``jnp.moveaxis`` round-trip is redundant.

    # KE, Exner, and (optional) theta-prime gradients at edges.  All
    # are cell-centered (nCells, nlev) fields, and ``gradient_edge_3d``
    # treats the trailing axis as a passive batch (the cellsOnEdge
    # gather operates on the leading nCells axis only).  Stack the
    # fields along a new trailing axis, fold to (nCells, nlev*K), call
    # ``gradient_edge_3d`` once, then unfold and slice.  When K_h > 0
    # we add ``theta_p`` to the batch so its scalar-diffusion gradient
    # is computed in the same pass — Loop 128 extension of Loop 111.
    ke_3d = kinetic_energy_cell_3d(u_3d, mesh)             # (nCells, nlev)
    n_cells_g = pi_prime.shape[0]
    if config.K_h > 0:
        _grad_stack = jnp.stack(
            [pi_prime, ke_3d, theta_p], axis=-1,
        )  # (nCells, nlev, 3)
        _grad_flat = gradient_edge_3d(
            _grad_stack.reshape(n_cells_g, nlev * 3), mesh,
        ).reshape(-1, nlev, 3)
        grad_pi_3d = _grad_flat[..., 0]
        grad_ke_3d = _grad_flat[..., 1]
        grad_th_3d = _grad_flat[..., 2]
    else:
        _grad_stack = jnp.stack([pi_prime, ke_3d], axis=-1)
        _grad_flat = gradient_edge_3d(
            _grad_stack.reshape(n_cells_g, nlev * 2), mesh,
        ).reshape(-1, nlev, 2)
        grad_pi_3d = _grad_flat[..., 0]
        grad_ke_3d = _grad_flat[..., 1]
        grad_th_3d = None

    # Cell-to-edge averaging for theta, rho, and w_full — all three are
    # (nCells, nlev) inputs and ``cell_to_edge_avg_3d`` is a pure
    # ``cellsOnEdge`` gather + average (passive on the trailing axis).
    # Stack and fold so a single gather computes all three edge
    # averages.  3 calls → 1.  ``w_full`` is the half-to-full level
    # average of ``w``; computing it here lets us share its
    # cell-to-edge gather with theta/rho.  ``rho_e_3d`` and ``w_e_3d``
    # are consumed in the divergence batching below.
    n_cells_e = theta_total.shape[0]
    w_full = 0.5 * (w[:, :-1] + w[:, 1:])              # (nCells, nlev)
    _te_stack = jnp.stack(
        [theta_total, rho_total, w_full], axis=-1,
    )  # (nCells, nlev, 3)
    _te_edge = cell_to_edge_avg_3d(
        _te_stack.reshape(n_cells_e, nlev * 3), mesh,
    ).reshape(-1, nlev, 3)
    theta_e_3d = _te_edge[..., 0]
    rho_e_3d = _te_edge[..., 1]
    w_e_3d = _te_edge[..., 2]

    # PV flux (Coriolis + vorticity).  Use rho*dz as thickness proxy
    # for mass-weighted PV.  ``rho_e_3d`` is already produced by the
    # batched cell-to-edge gather above, so the matching edge-thickness
    # proxy is just ``rho_e_3d * dz`` — pass it via ``h_edge_3d=`` to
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

    # Momentum tendency (PGF coefficient theta_m/(1+q_t) on edges when moist;
    # theta_e_3d itself stays the dry theta the advective flux carries)
    theta_pgf_e = (theta_e_3d if _moist is None
                   else cell_to_edge_avg_3d(_moist[1], mesh))
    du_dt_3d = pv_flux_3d - grad_ke_3d - c_p * theta_pgf_e * grad_pi_3d

    # Terrain slope pressure force, MPAS-A hydrostatic form
    # (mpas_atm_time_integration.F tend_u_euler: the slope term uses the
    # hydrostatic perturbation vertical gradient, averaged over the two
    # cells).  grad_z pi' = grad_z* pi' - s d(pi')/dz, so the force gains
    # +c_p theta_eff s d(pi')/dz.  MPAS writes it for its pressure perturbation
    # (dp'/dz = -g rho'); for this core's Exner perturbation the
    # hydrostatic counterpart is c_p theta_eff d(pi')/dz = g theta_b/theta_0
    # (dry: theta_b = theta').
    # s_e = zxu = slope of model level k along the edge (mean of its two
    # interfaces).
    z_half_3d = terrain_metric.z_half_3d
    if terrain:
        dzh_e = z_half_3d[c2] - z_half_3d[c1]
        s_e = 0.5 * (dzh_e[:, :-1] + dzh_e[:, 1:]) / mesh.dcEdge[:, None]
        # Moist: the w-equation buoyancy theta_b = theta' + theta_eff - theta.
        theta_b = (theta_p if _moist is None
                   else theta_p + (_moist[1] - theta_total))
        buoy = config.g * theta_b / theta_0
        du_dt_3d = du_dt_3d + s_e * 0.5 * (buoy[c1] + buoy[c2])

    # Viscosity: the SHARED MPAS momentum dissipation (del2 / del4 with the
    # inner-del2 reuse) -- one body with the MPAS PE (the same scalar
    # ``nu_del2 * del2`` product as before, bit for bit).  The PE's div-4
    # damping and top del2 sponge stay OFF here: no config selects them on
    # this lane and their KE loss has no recorded sink (#2900).
    du_dt_3d = mpas_momentum_dissipation(
        du_dt_3d, u_3d, mesh, _CEDissipation(config.nu_del2, config.nu_del4))

    # Horizontal divergences batched.  ``divergence_cell_3d`` does a
    # gather (``u_edge_3d[edgesOnCell]``) + weighted reduce on the
    # leading axis only — the trailing nlev axis is purely passive.
    # Stack the four (nEdges, nlev) flux inputs along a new trailing
    # axis to (nEdges, nlev, 4), fold to (nEdges, nlev*4), call
    # ``divergence_cell_3d`` once on the thicker tensor, then unfold.
    # 4 divergence calls → 1.  ``w_e_3d`` is now produced by the
    # batched cell-to-edge gather above (Loop 154), so we can plug it
    # directly into the divergence batch.
    #
    # Loop 186 — when ``K_h > 0`` the scalar-diffusion step also needs
    # ``divergence_cell_3d(grad_th_3d)`` (theta diffusion).  Append it
    # to the trailing axis as a 5th passive batch entry — same gather
    # + weighted reduce, no extra halo cost — saving one full
    # ``divergence_cell_3d`` call per RHS evaluation.  Same exploit as
    # Loop 156 for the prescribed-wind tracer transport.
    n_edges_d, nlev_d = u_3d.shape
    # Terrain-following z* (J = dz/dz*, horizontally varying): continuity
    # is conservative in the pseudo-density J·ρ (docstring eq:
    # dρ'/dt = -(1/J)[div_h(J ρ v_h) + ∂(ρ w)/∂z*]).  J is averaged
    # cell→edge exactly like ρ (2-pt cellsOnEdge mean, mirroring
    # ``cell_to_edge_avg_3d``); J ≡ 1 (flat terrain) is bit-identical.
    J_edge = 0.5 * (J[c1] + J[c2])  # (nEdges,)
    _div_inputs = jnp.stack(
        [J_edge[:, None] * rho_e_3d * u_3d, u_3d * theta_e_3d, u_3d,
         u_3d * w_e_3d], axis=-1,
    )  # (nEdges, nlev, 4)
    _div_inputs_flat = _div_inputs.reshape(n_edges_d, nlev_d * 4)
    if config.K_h > 0:
        _div_inputs_flat = jnp.concatenate(
            [_div_inputs_flat, grad_th_3d], axis=-1,
        )  # (nEdges, nlev*4 + nlev) = (nEdges, nlev*5)
    _div_outputs_flat = divergence_cell_3d(_div_inputs_flat, mesh)
    _div_outputs = _div_outputs_flat[:, : nlev_d * 4].reshape(
        -1, nlev_d, 4,
    )
    div_rho_v_3d = _div_outputs[..., 0]
    div_u_theta_3d = _div_outputs[..., 1]
    div_u_3d = _div_outputs[..., 2]
    div_uw_3d = _div_outputs[..., 3]
    if config.K_h > 0:
        # 5th slice: ``divergence_cell_3d(grad_th_3d)`` — consumed below
        # in section 6 ("Scalar diffusion on theta").
        _diff_th_3d = _div_outputs_flat[:, nlev_d * 4:]  # (nCells, nlev)
    else:
        _diff_th_3d = None

    # Horizontal theta advection (advective form): -(div(u·θ) - θ · div(u)).
    dtheta_p_dt = -(div_u_theta_3d - theta_total * div_u_3d)

    # Horizontal continuity in z*: drho'/dt = -(1/J) div_h(J rho v).
    # The vertical leg carries its 1/J in ``mpas_acoustic_substeps``;
    # both legs now apply the metric consistently (net outflow of the
    # J-weighted flux lowers rho — sign per divergence_cell_3d > 0 for
    # outflow).
    drho_p_dt = -div_rho_v_3d / J[:, None]

    # --- 2. Vertical advection of u ---
    # Interpolate w from cells to edges, then apply vertical advection
    # (``J_edge`` hoisted above the continuity flux batch).
    # Transport through z* surfaces uses Omega = w - u.grad z (MPAS-A).
    if terrain:
        omega, _, _ = cross_surface_velocity(
            u_3d, w, rho_total, z_half_3d, dz, mesh)
    else:
        omega = w
    w_edge = 0.5 * (omega[c1] + omega[c2])  # (nEdges, nlev+1)
    du_dt_3d = du_dt_3d + _vertical_advection_height_1d(
        u_3d, w_edge, dz, dz_half, J_edge,
    )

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

    # --- 4. w tendency (slow part: horizontal advection + sponge) ---
    # ``div_uw_3d`` was already computed via the batched divergence
    # block above.  Use it together with ``div_u_3d`` to assemble the
    # horizontal w-advection in advective form: -v·∇w ≈ -(div(u*w) -
    # w·div(u)).
    w_adv_full = -(div_uw_3d - w_full * div_u_3d)         # (nCells, nlev)

    # Map back to half levels by averaging.  ``dw_dt`` zero at top/bottom
    # interfaces (rigid BC); single Pad HLO op replaces alloc-zeros +
    # scatter.
    dw_dt = jnp.pad(
        0.5 * (w_adv_full[:, :-1] + w_adv_full[:, 1:]),
        ((0, 0), (1, 1)),
    )
    dw_dt = dw_dt - sponge_half * w

    # --- 5. Tracer advection ---
    n_tracers = tracers.shape[-1] if tracers.ndim > 1 else 0
    if n_tracers > 0 and not conservative_tracers:
        dtracers_dt = _tracer_tendencies(
            tracers, u_3d, omega, dz, dz_half, J, mesh, c1, c2,
        )
    else:
        dtracers_dt = jnp.zeros_like(tracers)

    # --- 6. Scalar diffusion on theta (3D-native) ---
    if config.K_h > 0:
        # ``_diff_th_3d`` is the 5th slice of the merged
        # ``divergence_cell_3d`` batch above (Loop 186) — its
        # ``divergence_cell_3d(grad_th_3d, mesh)`` call has already
        # been folded in at zero extra ``edgesOnCell`` gather cost.
        dtheta_p_dt = dtheta_p_dt + config.K_h * _diff_th_3d

    # --- 7. Add physics tendencies ---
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
    acoustic_out: MPASNonHydrostaticState,
    slow_tend: MPASNonHydrostaticState,
    dt_eff: float,
    mesh: VoronoiMesh,
    height_coord: HeightCoordinate,
    terrain_metric: TerrainMetric,
) -> MPASNonHydrostaticState:
    """Mass-conserving tracer update of one split-explicit RK stage (#2641).

    MPAS-A: tracers ride the mass flux continuity used over the stage, in
    flux form on the pseudo-density ``J*rho``. Horizontal flux is the slow
    continuity flux ``dt_eff * J_edge * rho_edge * u`` at the evaluation
    state; the time-integrated upward flux ``G`` is recovered exactly from
    the acoustic density change (vertical acoustic continuity is a pure flux
    divergence between rigid lids). Edge and interface tracer values are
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

    _, rho_e_flux = sanitize_theta_rho(
        height_coord.theta_ref + eval_state.theta_prime.data,
        rho_0 + eval_state.rho_prime.data,
    )
    rho_edge = cell_to_edge_avg_3d(rho_e_flux, mesh)
    flux = (dt_eff * 0.5 * (J[c1] + J[c2]) * rho_edge
            * eval_state.u.data)[..., None]               # (nEdges, nlev, 1)
    tracer_flux = flux * 0.5 * (q_e[c1] + q_e[c2])
    div_h = divergence_cell_3d(
        tracer_flux.reshape(-1, nlev * n_tr), mesh,
    ).reshape(n_cells, nlev, n_tr)

    # Upward mass through interface j (0 = top) = column gain above it.
    drho_vert = acoustic_out.rho_prime.data - state_slow.rho_prime.data
    g_inner = jnp.cumsum(J * dz * drho_vert, axis=-1)[:, :-1]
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
    mesh: VoronoiMesh | None = None,
    terrain: bool | None = None,
) -> MPASNonHydrostaticState:
    """Forward-backward acoustic substeps on MPAS.

    Each substep:
    1. Forward: update w using vertical Exner gradient + buoyancy
    2. Backward: update rho' using vertical divergence
    3. Backward: update theta' using vertical advection by w
    """
    if terrain is None:
        terrain = has_terrain(terrain_metric)
    if terrain and mesh is None:
        raise ValueError("mpas_acoustic_substeps: terrain needs the mesh "
                         "(cross-surface flux Omega = w - u.grad z).")
    g = euler_config.g
    c_p = constants.c_pd
    dz = height_coord.dz
    theta_0 = height_coord.theta_ref
    rho_0 = height_coord.rho_ref
    J = terrain_metric.jacobian  # (nCells,)

    w = state.w.data              # (nCells, nlev+1)
    theta_p = state.theta_prime.data
    rho_p = state.rho_prime.data
    tracers = state.tracers.data   # water held fixed over the acoustic loop
    nlev = theta_p.shape[-1]
    u_3d = state.u.data           # held fixed through the substeps
    z_half_3d = terrain_metric.z_half_3d

    def substep_body(i, carry):
        w_c, theta_p_c, rho_p_c = carry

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
        else:
            pi_p = compute_exner_perturbation(
                rho_p_c, theta_p_c + _moist[0], height_coord)
            theta_pgf = _moist[1]
            theta_b = theta_p_c + (_moist[1] - theta_total)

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

        w_new = w_c.at[:, 1:-1].set(
            w_c[:, 1:-1] + dt_s * dw_dt_inner
        )

        # --- Backward: update rho' ---
        # ``rho_w`` zero at top/bottom (rigid BC); single Pad HLO op
        # replaces alloc-zeros + scatter.
        rho_half = 0.5 * (rho_total[:, :-1] + rho_total[:, 1:])
        if terrain:
            omega, _, P = cross_surface_velocity(
                u_3d, w_new, rho_total, z_half_3d, dz, mesh)
            rho_w = jnp.pad(rho_half * w_new[:, 1:-1] - P[:, 1:-1],
                            ((0, 0), (1, 1)))
        else:
            omega = w_new
            rho_w = jnp.pad(rho_half * w_new[:, 1:-1], ((0, 0), (1, 1)))

        vert_div = (rho_w[:, :-1] - rho_w[:, 1:]) / dz
        vert_div = vert_div / J[:, None]

        rho_p_new = rho_p_c - dt_s * vert_div

        # --- Backward: update theta' ---
        w_full = 0.5 * (omega[:, :-1] + omega[:, 1:])
        if nlev > 2:
            dz_half_val = height_coord.dz_half
            dz_centered = dz_half_val[:-1] + dz_half_val[1:]
            inner_grad = (theta_total[:, :-2] - theta_total[:, 2:]) / dz_centered
            dtheta_dz = jnp.pad(inner_grad, ((0, 0), (1, 1)))
        else:
            dtheta_dz = jnp.zeros_like(theta_total)

        theta_p_new = theta_p_c - dt_s * w_full / J[:, None] * dtheta_dz

        return (w_new, theta_p_new, rho_p_new)

    w_final, theta_p_final, rho_p_final = jax.lax.fori_loop(
        0, n_substeps, substep_body, (w, theta_p, rho_p),
    )
    if terrain:
        w_final = _with_surface_w(
            u_3d, w_final, theta_p_final, rho_p_final, height_coord,
            terrain_metric, mesh)

    return MPASNonHydrostaticState(
        u=state.u,
        w=state.w.replace(data=w_final),
        theta_prime=state.theta_prime.replace(data=theta_p_final),
        rho_prime=state.rho_prime.replace(data=rho_p_final),
        phis=state.phis,
        tracers=state.tracers,
    )


def _with_surface_w(u_3d, w, theta_p, rho_p, height_coord, terrain_metric,
                    mesh):
    """Set the ground w to its kinematic value u·∇z_s (Ω_sfc = 0)."""
    _, rho_total = sanitize_theta_rho(
        height_coord.theta_ref + theta_p, height_coord.rho_ref + rho_p)
    _, w_sfc, _ = cross_surface_velocity(
        u_3d, w, rho_total, terrain_metric.z_half_3d, height_coord.dz, mesh)
    return w.at[:, -1].set(w_sfc)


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
        )

    def step(
        self,
        state: MPASNonHydrostaticState,
        dt: float,
        physics_fn=None,
    ) -> MPASNonHydrostaticState:
        """Outer wrapper: snapshots dry mass on first call when
        ``anchor_mass_to_initial`` is on (fp64, outside JIT)."""
        # NH MPAS does not thread a PhysicsState carry — refuse a stateful
        # make_physics(model_type="nonhydrostatic") fn rather than silently
        # reseed its prognostic fields every step (#405/#413).
        refuse_unthreaded_stateful_physics(
            physics_fn, None, where="NH MPAS step()")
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
        se_config = SplitExplicitConfig(
            n_substeps=config.n_acoustic_substeps,
            outer_integrator=config.outer_integrator,
        )
        conservative = (state.tracers.data.ndim == 3
                        and state.tracers.data.shape[-1] > 0)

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
            tend = mpas_compressible_euler_slow_tendencies(
                s, self.mesh, self._hc_dyn, self.terrain_metric,
                config, phys, conservative_tracers=conservative,
                terrain=self._terrain,
            )
            return MPASNonHydrostaticState(
                u=s.u.replace(data=tend.du_dt.data),
                w=s.w.replace(data=tend.dw_dt.data),
                theta_prime=s.theta_prime.replace(data=tend.dtheta_prime_dt.data),
                rho_prime=s.rho_prime.replace(data=tend.drho_prime_dt.data),
                phis=s.phis.replace(data=jnp.zeros_like(s.phis.data)),
                tracers=s.tracers.replace(data=tend.dtracers_dt.data),
            )

        def acoustic_update_fn(s, slow_tend, dt_s, n_sub, cfg):
            return mpas_acoustic_substeps(
                s, slow_tend, dt_s, n_sub, cfg,
                self._hc_dyn, self.terrain_metric, config, self.mesh,
                terrain=self._terrain,
            )

        tracer_mass = None
        if conservative:
            rho_ref = self._hc_dyn.rho_ref
            tracer_mass = TracerMassHooks(
                density=lambda s: rho_ref + s.rho_prime.data,
                tracers=lambda s: s.tracers.data,
                with_tracers=lambda s, q: s._replace(
                    tracers=s.tracers.replace(data=q)),
                finish_stage=partial(
                    mpas_conservative_tracer_stage, mesh=self.mesh,
                    height_coord=self._hc_dyn,
                    terrain_metric=self.terrain_metric),
            )
        state_new = split_explicit_step(
            state, slow_tendency_fn, acoustic_update_fn, dt, se_config,
            tracer_mass=tracer_mass,
        )._replace(phis=state.phis)  # static terrain (#2704), input bytes

        # iter-8: anchored dry-mass fixer (opt-in via fix_mass +
        # anchor_mass_to_initial).  Uniform additive correction to
        # ``rho_prime``; preserves rho gradients (same property as
        # cubed-sphere ``fix_mass_nonhydrostatic``).
        if (self.config.fix_mass and target_mass is not None):
            rho_before = self._hc_dyn.rho_ref + state_new.rho_prime.data
            state_new = fix_mass_nonhydrostatic_mpas(
                state_new, target_mass,
                self._hc_dyn, self.terrain_metric, self.mesh,
            )
            if conservative:
                # The fixer shifts dry density only; hold rho*q fixed.
                rho_after = self._hc_dyn.rho_ref + state_new.rho_prime.data
                state_new = state_new._replace(tracers=state_new.tracers.replace(
                    data=state_new.tracers.data
                    * (rho_before / rho_after)[..., None]))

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

        if not self._terrain:
            return state_new
        return state_new._replace(w=state_new.w.replace(data=_with_surface_w(
            state_new.u.data, state_new.w.data, state_new.theta_prime.data,
            state_new.rho_prime.data, self._hc_dyn, self.terrain_metric,
            self.mesh)))

    # integrate() and integrate_scan() inherited from IntegrationMixin
