"""Hydrostatic Primitive Equations on MPAS Voronoi meshes.

Implements the vector-invariant form of the hydrostatic PE using the
TRiSK discretization (Ringler et al. 2010) on the C-grid.  Reuses
the existing Voronoi operators and shape-agnostic vertical coordinate
functions (sigma and hybrid) from the core library.

Equations (per level k):
    du/dt = F_pv - grad(B_k) - R_d T_k grad(ln p_s) + visc + vert_adv
    dT/dt = -v·∇T - σ̇ ∂T/∂σ + κ T ω/p
    dp_s/dt = -(1/σ_range) ∫ div(p_s v) dσ

where B_k = KE + Φ_k (Bernoulli function), F_pv is the potential-
vorticity flux, and σ̇ is diagnosed from the continuity equation.

References
----------
- Ringler, T. D., et al. (2010). J. Comput. Phys., 229(9), 3065-3090.
- Skamarock, W. C., et al. (2012). Mon. Wea. Rev., 140, 3090-3105.
- Simmons & Burridge (1981). Mon. Wea. Rev., 109, 758-766.
"""

from __future__ import annotations

import math
import warnings
from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp

from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
    moist_density_temperature,
    mpas_pe_tendencies,
    theta_form_vertical_conversion,
)
from legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas import (
    tracer_horizontal_advection,
    tracer_horizontal_flux_fct,
)
from legoesm.core.conservation import (
    BORROW_ELIGIBLE_TRACERS,
    CONDENSATE_TRACERS,
    apply_physics_water_mass,
    apply_water_positivity,
    conservative_positive_clip,
    conservative_positive_clip_global,
    dry_surface_pressure,
    is_borrow_eligible_tracer,
    shift_ps_keep_tracer_mass,
    planet_rotation,
    voronoi_energy_fixer_dT,
    voronoi_hydrostatic_momentum_return,
)
from legoesm.core.field import Field
from legoesm.core.operators_voronoi import (
    apvm_correction_3d,
    cell_to_edge_avg_3d,
    div_damp_del4_3d,
    # 2D operators used for surface-pressure-only fields (ln_ps, p_s).
    divergence_cell,
    divergence_cell_3d,
    gradient_edge,
    gradient_edge_3d,
    kinetic_energy_cell_3d,
    kinetic_energy_rate_cell_3d,
    mpas_advection_coefficients,
    potential_vorticity_vertex_3d,
    pv_flux_energy_conserving_3d,
    pv_flux_enstrophy_conserving_3d,
    vector_laplacian_del2_3d,
    vector_laplacian_del2_with_grad_div_3d,
    vector_laplacian_del4_3d,
    vector_laplacian_row_sum,
)
from legoesm.core.precision import cast_pytree, finalize_to_storage, resolve_dtype
from legoesm.core.sponge import del2_sponge_multiplier
from legoesm.core.state import (
    MPAS_SFC_DIAG_EXTRA_KEYS,
    convective_sfc_diag_slots,
    MPASHydrostaticState,
    MPASHydrostaticTendencies,
    with_dyn_tendencies,
)
from legoesm.grids.vertical import (
    VERTICAL_ADVECTION_SCHEMES,
    HybridSigmaPressureCoordinate,
    SigmaCoordinate,
    compute_geopotential,
    compute_geopotential_hybrid,
    compute_mass_flux_from_cumsum,
    compute_sigma_dot_from_cumsum,
    dp_from_hybrid,
    pressure_from_hybrid,
    pressure_from_sigma,
    sigma_as_hybrid,
    vertical_advection,
    vertical_advection_hybrid,
    vertical_advection_hybrid_ppm,
    vertical_advection_theta,
    vertical_advection_theta_hybrid,
    vertical_advection_tracer,
    vertical_advection_tv_hybrid_ppm,
    warn_if_unaligned_levels,
)
from legoesm.grids.voronoi import VoronoiMesh
from legoesm.parallel.reductions import global_sum_mpi, is_multi_process
from legoesm.timestepping.dispatch import dispatch_integrator
from legoesm.timestepping.integration import (
    IntegrationMixin,
    refuse_unthreaded_stateful_physics,
)

from legoesm import constants


class MPASPrimitiveEquationConfig(NamedTuple):
    """Configuration for the MPAS hydrostatic primitive equation model."""
    g: float = constants.g
    nu_del2: float = 0.0          # del2 viscosity [m²/s]
    nu_del4: float = 0.0          # del4 viscosity [m⁴/s]
    nu_del4_ps: float = 0.0       # del4 diffusion for surface pressure [m⁴/s]
    K_h: float = 0.0              # scalar diffusion [m²/s]
    T_min: float = 50.0           # temperature floor [K]
    p_floor: float = 100.0        # pressure floor [Pa] for adiabatic heating (limits 1/p)
    pv_scheme: str = "energy"     # "energy" or "enstrophy"
    apvm_scale: float = 0.0       # APVM upwinding (0 = off)
    fix_mass: bool = True
    # Column-conserving tracer positivity clamp (borrow the clipped deficit
    # from the positives) instead of the mass-CREATING plain max(q, 0).  See
    # the "--- 3. Floors ---" note: the naive clamp invents ~+30 kg/m2/yr of
    # water on the AMIP century.  Default TRUE since 2026-08-16 (owner
    # decision: "conserving form always"); False restores the legacy clamp
    # for bit-comparison against older runs.
    conservative_tracer_clamp: bool = True
    # Positivity: pay a column's net-negative condensate from the same
    # column's vapour with its latent heat before the borrow
    # (``apply_water_positivity(condensate_from_vapour=...)``).  False = the
    # legacy form, which creates water when the globe cannot repay a deficit.
    positivity_condensate_from_vapour: bool = True
    # Optional (nlev,) per-layer weight restricting the budget ledger's
    # SNAPSHOT-derived rows (dynamics, clips) to a vertical band, matching the
    # weight the physics rows use. Both sides must carry the same weight or the
    # rows no longer sum to the column-store change and the table is silently
    # inconsistent. None = full column, byte-identical.
    budget_ledger_level_weight: object = None
    # #1354/#1515: applies ONLY to the plain-max hard-floor path (i.e. when
    # conservative_tracer_clamp=False).  Then the q_v floor removes the latent
    # heat tied to the clipped vapour (energy_consistent_water_floor) so
    # column MSE is conserved instead of leaving +L_v*deficit of spurious heat.
    # The default conservative BORROW is already column-MSE-neutral (it
    # preserves the q_v integral with T untouched), so this is a no-op there and
    # must NOT be stacked on it (that would inject -L_v*deficit of cooling).
    energy_consistent_moisture_clip: bool = False
    anchor_mass_to_initial: bool = False  # iter-11: mirror PE/SW anchor pattern
    # Default integrator is the 5-stage 4th-order SSP scheme — NOT the
    # 3-stage ``ssp_rk3`` — because ``ssp_rk3`` has the smaller absolute-
    # stability region and cannot tolerate the operational ``del2``/``del4``
    # hyperdiffusion at the time steps used here.  Measured (GPU jobs
    # 8087100/8088578, reproduced CPU x64 in
    # ``tests/unit/test_mpas_atmosphere.py::TestMPASHydrostaticIntegratorStability``):
    #   * With ZERO dissipation (nu_del2 = nu_del4 = 0, the bare config),
    #     BOTH ssp_rk3 and ssp_rk54 are stable to dt >= 600 s on L4/nlev30
    #     from a near-rest IC — the integrator choice is irrelevant.
    #   * With hyperdiffusion ON, ssp_rk3 diverges within ~3 steps at
    #     dt = 600 s while ssp_rk54 stays bounded.  The biharmonic ∇⁴
    #     operator's (negative-real-axis) eigenvalues fall outside ssp_rk3's
    #     stability region at this dt but inside the 5-stage ssp_rk54 one.
    # A long run should damp grid-scale noise with hyperdiffusion, so the
    # default must cope with it; ssp_rk54 also matches the spectral-PE
    # default (``component_factory`` builds Spectral PE with ``ssp_rk54``).
    #
    # This supersedes the earlier "undamped gravity wave on the imaginary
    # axis / hidden-CFL at ~300 s any resolution" explanation, which the
    # zero-dissipation sweep disproved.  The separate ~450 s dt-ceiling seen
    # with the gray AMIP deck (driver ``_run_column``) is a radiative startup
    # transient (T=300 K isothermal IC), integrator-independent — and well
    # above the production dt=240 s, which is stable for both integrators.
    #
    # We default to the SCAN-FOLDED variant ``ssp_rk54_scan`` (identical
    # Spiteri-Ruuth scheme and stability region as ``ssp_rk54`` — only the
    # tendency is compiled once instead of inlined five times).  The inlined
    # form makes XLA-CPU cross an op-count threshold that de-vectorizes the
    # TRiSK indirect-addressing gathers, costing ~8x its nominal 5-evaluation
    # work (439 ms/step vs 173 ms/step at ico5/nlev=40).  The fold removes
    # that blowup at no stability cost.  Use ``ssp_rk54`` for a bit-exact
    # reference run.  See ``timestepping/ssp_rk54.py``.
    time_integrator: str = "ssp_rk54_scan"
    p_ceil: float = 2.0e6          # Surface-pressure ceiling [Pa] (~20-bar overflow guard for omega/p).
    # Vertical biharmonic (∂⁴/∂σ⁴) hyperdiffusion RATE for T [1/s] — an
    # index-space fourth-difference filter (NOT a physical hyperdiffusivity;
    # cf. the horizontal ``nu_del4`` [m⁴/s]).  Scale-selective damping of the
    # grid-scale 2Δσ vertical mode.  Cures the #930 vertical checkerboard: the
    # thermodynamic equation's adiabatic term κ·T·ω/p amplifies vertical T
    # structure in subsidence (1/p explodes at the low-pressure top levels),
    # and NOTHING else in this dycore damps a 2Δσ mode in T (vertical advection
    # is upwind but vanishes where the mass flux is weak; ω is smoothed by the
    # ½ half→full average).  A 2Δσ mode grows until the silent ``T_min`` floor
    # pins its cold levels and rectifies it into an even/odd checkerboard (#915
    # autopsy: even levels pinned at 50 K, odd exploding to 8e8 K).  Damping
    # rate is 16·ν interior / 12·ν next-to-boundary / 4·ν at the top+bottom
    # level (τ = 1/(16ν); e.g. ν=2e-6 ⇒ ~8.7 h interior, ~35 h boundary — fast
    # vs the day-20 blowup); a linear profile is untouched (zero tendency).  del4 damps 2Δσ ~47× faster than an 8Δσ resolved wave, so
    # resolved vertical structure is essentially untouched, and it conserves
    # column-integrated T to machine precision (flux form).  0.0 (default)
    # reproduces the pre-fix dycore bit-for-bit (matches the ``nu_del2``/
    # ``nu_del4`` "off by default, set in production" convention); the
    # coupled/AMIP path sets a small value.
    nu_vert4_T: float = 0.0
    # Vertical advection scheme for the SIGMA lane (``vertical_coord="sigma"``),
    # applied to the θ thermodynamic transport and the edge winds (tracers
    # take ``tracer_vertical_scheme``, below, except hybrid 'ppm').
    # "upwind" (the default until 2026-11-28; now "sb", below) is first-order donor cell; its leading truncation
    # error is a diffusion K_σ = |σ̇|·Δσ/2, measured at +0.822 K/day at the
    # tropical UTLS maximum (15S-15N, 91.4 hPa, cldF_fsd N=37 checkpoints) —
    # larger than the entire production temperature tendency there.
    # "van_leer" is the 2nd-order TVD reconstruction, which removes that term
    # where the profile is smooth.  Its face values are unconditionally bounded
    # by the two adjacent cells; the UPDATE is monotone only under a Courant
    # condition.  That condition (~ nu_k + nu_{k+1} <= 1) is DERIVED for a
    # uniform grid only; on a stretched grid or with a varying sigma_dot there
    # is regression evidence, not a guarantee (see the kernel docstring).
    # Measured global max of that pair on the target run (raw interface
    # velocities, 37 checkpoint snapshots, uniform grid): 0.0642, 15.6x inside
    # the uniform-grid bound.  Requires nlev >= 4.  NOT wired to the hybrid lane's temperature
    # (theta form, upwind or 'sb') — selecting it there RAISES rather than
    # running silently inert. Tracers select their conservative reconstruction
    # independently via tracer_vertical_scheme on both pressure coordinates.
    # "sb" on SIGMA (user decision 2026-11-28; sigma = hybrid with A = 0) runs
    # the hybrid lane's vertical numerics on the A = 0 view (sigma_as_hybrid):
    # conservative SB theta-form T and the hybrid upwind edge-wind operator
    # (ico JW 2 d energy rate +0.30 W/m^2 sigma / +0.52 hybrid with upwind,
    # ~-0.002 W/m^2 with 'sb').  DEFAULT "sb" since 2026-11-28 (user
    # approved): the conservative transport is the production default on both
    # coordinates; "upwind" (first-order donor cell) stays selectable.
    # Appended at the tuple END: this preserves POSITIONAL CONSTRUCTION by
    # existing callers, not full tuple ABI (exact unpacking / len() / _make
    # with a short tuple still break; no such caller exists in-repo).
    vert_advection_scheme: str = "sb"
    # CAM-style top diffusion sponge: the del2 viscosity in the top n layers
    # is multiplied by factor**((n-k)/n) (k = 0 the model top, so the top
    # layer gets the full factor), 1 below.  0 / 1.0 = off, byte-identical.
    sponge_del2_top_layers: int = 0
    sponge_del2_top_factor: float = 1.0
    # Divergence-SELECTIVE biharmonic damping [m⁴/s], CAM-FV's ``ldiv4``
    # (``fv_div24del2flag=4``, the CAM6 physics default at every horizontal
    # grid).  ``nu_del2``/``nu_del4`` above are VECTOR Laplacians: they damp
    # the rotational and divergent modes together, so cranking them to quiet
    # a noisy divergence field also crushes the jets.  This term damps only
    # the curl-free part.  It matters most on a hybrid table with
    # pure-pressure (B=0) layers, whose fixed mass leaves continuity no
    # choice but to convert horizontal divergence into vertical mass flux.
    # 0.0 = off, byte-identical.  Appended at the tuple END: preserves
    # POSITIONAL CONSTRUCTION by existing callers.
    nu_div4: float = 0.0
    # CAM-style global total-energy fixer (``check_energy_fix``): the energy
    # the dynamics window loses is returned each step as a uniform heating
    # (``core.conservation.voronoi_energy_fixer_dT``), before
    # physics.  False on the raw dycore (idealized dycore tests unchanged); the
    # driver sets it from ``DycoreConfig.energy_fixer`` (default True, review
    # 2026-10-10 F15).  The damping needs no fixer: its KE heats the cells it
    # is taken from (:func:`mpas_damping_with_heat`; not in the legacy body).
    energy_fixer: bool = False
    # (appended last: positional ABI)
    # Tracer names whose vertical del4 filter uses the mass-weighted FLUX form
    # (``vertical_del4_tracer_tendency_flux``) instead of the projected form.
    # Empty = every tracer projected (pre-2026-10 behaviour, bit-identical).
    vert4_flux_form_tracers: tuple = ()
    # Tracer names whose vertical del4 filter acts on ln(q + q_eps) with a
    # water-weighted, mass-conserving interface flux
    # (``vertical_del4_tracer_tendency_log``).  Must not overlap
    # ``vert4_flux_form_tracers``.  Empty = unused (bit-identical).
    vert4_log_form_tracers: tuple = ()
    # Shared PE core vertical form (``primitive_eq_generic.VERTICAL_FORMS``).
    # "as83" (default, as the driver and the lat-lon core): kinetic and
    # potential energy exchange exactly.  "legacy" is this lane's pre-core
    # body :func:`mpas_legacy_pe_tendencies`, whose pressure work does not
    # balance (energy drift 9e-8 in 6000 s, whatever the time step).
    vertical_form: str = "as83"
    # ASKED(user), 2026-11-15: smooth hybrid tracer reconstruction.
    tracer_van_leer_width: float = 1e-10  # Mixing-ratio increments [kg/kg]
    tracer_van_leer_flux_width: float = 1e-6  # Mass flux [Pa/s]
    # Rate [1/s] of the vertical del4 filter on TRACERS.  None = follow
    # ``nu_vert4_T`` (bit-identical); 0.0 leaves tracers unfiltered.
    nu_vert4_tracer: float | None = None
    # Sharpness of the PPM limiter's branch decisions under
    # vert_advection_scheme='ppm' (RULE 5): inf = CAM-FV's ppm2m exactly, a
    # finite value blends branches within about 4/sharpness of 1 % of the field (of 1 m/s).
    vert_ppm_limiter_sharpness: float = 1.0e4
    # Terrain and variable-mesh options (ENSO fork port; shared PE core only,
    # the legacy vertical form refuses them).  Horizontal tracer transport:
    # "advective" (centred two-cell average: semi-discretely conserves layer
    # tracer mass with the continuity's mean-of-cells dp_edge, but is neither
    # positive nor damping), "flux_fct"
    # (flux form on the continuity's layer mass flux, upwind + Zalesak FCT,
    # ``tracer_transport_mpas.tracer_horizontal_flux_fct``) or "flux_fct3" (the
    # same with MPAS-A's third-order edge value, see ``tracer_coef_3rd_order``).
    tracer_horizontal_scheme: str = "advective"
    # RULE 5 widths of the FCT switches: relative band of its min/max, sign
    # splits and donor/acceptor blend (dimensionless), and the upwind
    # selection's speed scale [m/s]; both 0 = the hard Zalesak limiter.
    fct_smoothing_width: float = 1.0e-4
    fct_upwind_width_ms: float = 1.0e-3
    # K_h temperature diffusion on pressure surfaces: the flux follows
    # grad_p T = grad T - (dT/dp) B grad(p_s) (CAM3, Collins et al. 2004,
    # eq. 3.84, takes the leading term of its divergence).
    K_h_pressure_surfaces: bool = False
    # Per-edge damping on a variable-resolution mesh: every horizontal damping
    # coefficient is the finest cells' value times f_p = rho_e**(-p/4) on each
    # edge (rho_e the mean meshDensity of its cells, 1 at the finest), capped
    # at (damping_ref_stiffness / G_e)**(p/2) with G_e the edge's
    # vector-Laplacian Gershgorin row sum; p = damping_exp_del2 for nu_del2
    # and K_h, damping_exp_del4 for nu_del4, nu_del4_ps and nu_div4 (MPAS-A
    # mesh scaling, Martini et al. 2015, doi:10.1002/2015MS000470).  The
    # factory sets damping_ref_stiffness from the GLOBAL mesh.  Uniform mesh:
    # every factor is exactly 1.0.
    edge_scaled_damping: bool = False
    damping_exp_del2: float = 2.0
    damping_exp_del4: float = 4.0
    damping_ref_stiffness: float = 0.0
    # Appended after existing fields to preserve positional construction.
    # "ppm" (hybrid only): CAM-FV's parabolas, kord 7, positive definite.
    tracer_vertical_scheme: Literal["sb", "van_leer", "ppm"] = "van_leer"
    # Condensate MASS tracers of the run's microphysics (its declaration,
    # ``microphysics.config.condensate_mass_species``; P3 reuses q_s / q_g
    # for rime mass / rime volume): the T_rho loading and the water budgets.
    condensate_species: tuple = CONDENSATE_TRACERS
    icon_2mom_lwf_bound_width_rel: float | None = None
    # Reference temperature [K] of the surface-pressure del4: the shared PE core diffuses
    # p_s exp(phis/(R_d T_ref)) (zero for a balanced isothermal state at T_ref at rest);
    # 0 = raw p_s (the form before 2026-12-17).  The legacy body always diffuses raw p_s.
    ps_del4_t_ref_K: float = 300.0
    # Own base del2 coefficient of the top sponge [m²/s].  0.0 (default) =
    # the sponge multiplies ``nu_del2`` as before, byte-identical.  > 0: on
    # the top ``sponge_del2_top_layers`` levels the del2 viscosity is
    # ``sponge_del2_base * del2_sponge_multiplier`` INSTEAD of
    # ``nu_del2 * del2_sponge_multiplier``; levels below keep ``nu_del2``
    # (0 there when the background Laplacian is off).  With
    # sponge_del2_base == nu_del2 the tendency is identical to the default.
    # Model steps require energy_fixer=True for a positive base, so the
    # dynamics window returns its energy loss as heat before physics.
    # Appended at the tuple END: preserves POSITIONAL CONSTRUCTION.
    sponge_del2_base: float = 0.0
    # Vertical transport of the edge winds in the shared PE core.  "form" = the
    # vertical form's own (as83: centred, conserves kinetic energy and damps
    # nothing); "ppm" (hybrid only) = CAM-FV's parabolas for winds, kord 4, which
    # damp layer-to-layer noise.  Model steps require energy_fixer=True with it.
    wind_vertical_scheme: Literal["form", "ppm"] = "form"
    # Weight of the upwind third-order part under tracer_horizontal_scheme =
    # "flux_fct3" and theta_horizontal_scheme = "mpas3": 1.0 as CAM sets it for its
    # MPAS core (mpas_coef_3rd_order), 0.25 = MPAS-A's own default, 0 = fourth order.
    tracer_coef_3rd_order: float = 1.0
    # Sideways transport of theta (as83 forms).  "form" = the centred face theta of the
    # pressure force (closes the column energy, damps nothing); "mpas3" = MPAS-A's
    # third-order edge value.  Model steps require energy_fixer=True with it.
    theta_horizontal_scheme: Literal["form", "mpas3"] = "form"
    # The axial angular momentum the dynamics lost or made beyond the mountain
    # torque comes back as a uniform rotation, its kinetic energy out of the
    # heat of the same cell (``core.conservation.voronoi_momentum_return``;
    # FV3's ``consv_am``).  1e-4 m/s a day at icosahedral level 4 on a
    # baroclinic wave.
    conserve_momentum: bool = True


# ============================================================================
# Tendency computation
# ============================================================================

class ThermoTerms(NamedTuple):
    """The three constituents of the dry thermodynamic tendency, as assembled.

    Diagnostic only: returned by :func:`mpas_legacy_pe_tendencies` when it is
    called with ``return_thermo_terms=True``, which no production path does.
    ``horiz_adv + horiz_diff + vert_adv + adiabatic_ps`` is the thermodynamic
    tendency before the vertical del4 filter and before physics are added, so a
    budget that splits the dycore's contribution needs no re-derivation from
    state.  Advection and the horizontal Laplacian diffusion are separate
    because they answer different questions and the diffusion is large: at the
    production coefficient it is down-gradient heat transport across the polar
    front, which looks exactly like resolved advection if the two are summed.
    """

    horiz_adv: jax.Array      # -v.grad(T) on cell centres, ADVECTION ONLY [K/s]
    horiz_diff: jax.Array     # K_h * div(grad T), zero when K_h == 0 [K/s]
    vert_adv: jax.Array       # theta-form vertical term, carries the sigma-dot
                              # part of the adiabatic heating [K/s]
    adiabatic_ps: jax.Array   # kappa*T*(omega_ps/p + v.grad ln p_s) [K/s]
    sigma_dot: jax.Array      # the coordinate vertical velocity the vertical
                              # term was built from, at interfaces [1/s]; it is
                              # what turns a tendency into a rate of descent


def vertical_del4_T_tendency(
    T_3d: jax.Array, nu_vert4_T: float, layer_mass: jax.Array | None = None,
) -> jax.Array:
    """Scale-selective vertical biharmonic damping of the grid-scale T mode.

    Returns the tendency ``-nu · ∂⁴T/∂σ⁴`` (a discrete fourth-difference on the
    level INDEX — so ``nu_vert4_T`` is a filter RATE [1/s], NOT a physical
    hyperdiffusivity like the horizontal ``nu_del4`` [m⁴/s]).  It damps the 2Δσ
    (Nyquist) vertical mode while leaving resolved vertical structure
    essentially untouched — the vertical analogue of the dycore's horizontal
    ``nu_del4`` biharmonic hyperdiffusion.

    Implemented as del2∘del2 (Laplacian of the Laplacian).  Boundary treatment:
    the INNER Laplacian uses linearly EXTRAPOLATED ghost levels (a boundary
    gradient is not a mode: linear profiles give exactly zero; a 2Δσ mode is
    still damped at 4ν on the boundary level and 12ν on the next — where the
    #930 checkerboard is worst, at the low-pressure top), while the OUTER
    Laplacian is ``edge``
    (zero-gradient) padded (a no-flux boundary → the INDEX-space sum
    ``Σ_k tendency_k`` is ZERO to machine precision for ANY profile).
    That is NOT the same as column conservation: the conserved quantity is the
    MASS-weighted ``Σ_k tendency_k · Δσ_k``, and the two coincide only when
    ``Δσ`` is constant.  On a stretched grid the unweighted-zero operator is a
    spurious column source/sink — measured on the tropopause-refined σ grid
    (``grids.vertical.tropopause_refined_sigma_half``, refine=3, nlev=30) at
    -7.86 W/m² of column enthalpy and -0.135 mm/day of column water for a
    ±5 K / ±1 g/kg 2Δσ checkerboard, and -0.99 W/m² on the shipped stretched
    HYBRID L40 grid.  Pass ``dsigma`` to remove it: the mass-weighted mean of
    the tendency is subtracted, which is the minimum-norm conservative
    projection (it leaves every vertical DIFFERENCE — hence the filter's
    variance damping — untouched and only cancels the spurious column mean).
    On a uniform grid the correction is identically zero to round-off
    (measured ≤1.4e-20 K/s, far below the float32 ULP of the tendency), so the
    uniform and ``dsigma=None`` paths stay bit-identical.  Discrete 2Δσ
    ``(-1)^k`` response: ``-16·nu`` in the interior, ``-12·nu`` next to the
    boundary and ``-4·nu`` on the top/bottom level (the extrapolated ghost
    sees no gradient; still strong).  An 8Δσ resolved wave sees ``≈-0.34·nu``
    (≈47× weaker than 2Δσ), so the filter is grid-scale-selective.

    Parameters
    ----------
    T_3d : jax.Array
        Temperature, shape ``(..., nlev)``.
    nu_vert4_T : float
        Biharmonic filter rate [1/s].  ``0.0`` ⇒ exact zero tendency.
    layer_mass : jax.Array or None
        Per-layer mass weight, either ``(nlev,)`` or per-column
        ``(..., nlev)``.  Any positive multiple of the true layer mass works
        (it is normalised): in σ pass ``Δσ`` — ``dp_k = p_s·Δσ_k`` and p_s
        cancels — but in HYBRID pass the actual ``dp = dA·p_ref + dB·p_s``,
        NOT ``dA + dB``, which is the thickness only at ``p_s = p_ref``.
        When given, the mass-weighted column mean is removed so
        ``Σ_k tendency_k · dp_k == 0`` to machine precision on ANY grid.
        ``None`` keeps the legacy index-space-only behaviour (correct only for
        a uniform grid).

    Returns
    -------
    jax.Array
        Vertical-hyperdiffusion tendency of T, same shape as ``T_3d``.
    """
    pad_axes = ((0, 0),) * (T_3d.ndim - 1)
    # Inner Laplacian: ghost levels by LINEAR EXTRAPOLATION
    # (ghost_top = 2*T[0] - T[1], ghost_bot = 2*T[-1] - T[-2]), so a boundary
    # GRADIENT is invisible to the filter: linear profiles give exactly zero,
    # a quadratic 1·nu at the boundary; 2Δσ damping is 4·nu at the boundary
    # level, 12·nu at the next, 16·nu interior.  A reflect pad turned any
    # boundary gradient into a fake 2Δσ mode (measured -2.77/+2.77 K/day on
    # the top two layers of a linear 8 K/layer profile at nu=2e-6).
    ghost_top = 2.0 * T_3d[..., 0:1] - T_3d[..., 1:2]
    ghost_bot = 2.0 * T_3d[..., -1:] - T_3d[..., -2:-1]
    Tp = jnp.concatenate([ghost_top, T_3d, ghost_bot], axis=-1)
    lap = Tp[..., :-2] - 2.0 * Tp[..., 1:-1] + Tp[..., 2:]      # ∂²/∂σ²
    # Outer Laplacian: edge (zero-gradient / no-flux) BC ⇒ Σ_k tendency = 0
    # exactly (flux form), so the filter conserves column-integrated T.
    lap_p = jnp.pad(lap, (*pad_axes, (1, 1)), mode="edge")
    bih = lap_p[..., :-2] - 2.0 * lap_p[..., 1:-1] + lap_p[..., 2:]  # ∂⁴/∂σ⁴ (>0 at 2Δσ)
    tend = -nu_vert4_T * bih
    if layer_mass is None:
        return tend
    # Conservative projection onto the mass-weighted zero-mean subspace.
    # Sign convention: ``tend`` is a source term added to dX/dt, so removing
    # its mass-weighted mean makes the filter a pure REDISTRIBUTOR of X within
    # the column — no net column source or sink, either sign.
    # ``keepdims`` on BOTH reductions so a per-column weight (..., nlev) and a
    # coordinate-constant weight (nlev,) both normalise by their OWN column
    # sum; a scalar ``.sum()`` would silently sum over cells for the former.
    # PRECISION: the weight is cast DOWN to the tendency dtype, so the closure
    # is exact only to that dtype's reduction round-off — measured residual
    # 4e-14 W/m² in fp64 and 3.6e-5 W/m² in fp32, against the 7.9 W/m² leak
    # this replaces.  fp32 is therefore 2e5x better than the status quo and
    # 4 orders below the <1 W/m² TOA-imbalance target, not an exact fp64
    # guarantee (codex round 3).
    _w = layer_mass.astype(tend.dtype)
    return tend - ((tend * _w).sum(axis=-1, keepdims=True)
                   / _w.sum(axis=-1, keepdims=True))


def validate_vert4_flux_form_tracers(names, log_names=()) -> None:
    """Raise on a vertical-filter form selection that names no known per-mass
    water/number tracer (a typo, or a string that ``tuple()`` split into
    characters), in either the flux-form list ``names`` or the log-form list
    ``log_names``, or that puts one tracer in both lists.  Static Python check
    on the config value."""
    _unknown = [n for n in names if n not in BORROW_ELIGIBLE_TRACERS]
    if _unknown:
        raise ValueError(
            f"vert4_flux_form_tracers: unknown tracer names {_unknown} for the "
            f"vertical filter scheme (expected per-mass water/number tracers "
            f"such as q_v)")
    _unknown_log = [n for n in log_names if n not in BORROW_ELIGIBLE_TRACERS]
    if _unknown_log:
        raise ValueError(
            f"vert4_log_form_tracers: unknown tracer names {_unknown_log} for "
            f"the vertical filter scheme (expected per-mass water/number "
            f"tracers such as q_v)")
    _both = sorted(set(names) & set(log_names))
    if _both:
        raise ValueError(
            f"tracers {_both} are in both vert4_flux_form_tracers and "
            f"vert4_log_form_tracers; each tracer takes one filter form")


def vertical_del4_tracer_tendency_flux(
    q_3d: jax.Array, nu_vert4: float, layer_mass: jax.Array,
    mobility: jax.Array | None = None,
) -> jax.Array:
    """Vertical biharmonic filter of a mixing ratio in MASS-WEIGHTED FLUX form.

    Same inner operator as :func:`vertical_del4_T_tendency` (index-space
    Laplacian with linearly extrapolated ghosts, so a linear profile gives zero),
    but the OUTER Laplacian is a mass-weighted flux divergence with no-flux top
    and bottom::

        L_k = (w_{k+1/2} (g_{k+1} - g_k) - w_{k-1/2} (g_k - g_{k-1})) / dp_k,
        w_{k+1/2} = min(dp_k, dp_{k+1}),   w_{1/2} = w_{nlev+1/2} = 0

    so ``sum_k L_k dp_k == 0`` by telescoping, column by column, with NO
    projection.  The projected form removes the column's index-space
    non-conservation as a UNIFORM mixing-ratio offset at every level; for water
    vapour (four decades between surface and stratosphere) that offset is a
    -0.4 ppmv/day (45-70N) to -3 ppmv/day (tropics) sink in the stratosphere
    (measured on e12_year, 2026-10-07), which dried it to ~1 ppmv.  Here the
    redistribution is between ADJACENT layers only.  On a uniform grid
    ``w/dp == 1`` and this equals the projected form (whose projection is then
    zero) to round-off.

    Stability: spectral radius <= 16 for any positive layer masses (the
    uniform-grid value; see the interface weight below), so nu*dt*lambda
    <= 3.6e-3 at nu = 2e-6, dt = 112.5 s.

    Parameters
    ----------
    q_3d : (..., nlev) mixing ratio.
    nu_vert4 : filter rate [1/s] (``nu_vert4_T``).
    layer_mass : (..., nlev) or (nlev,) positive layer mass (``dp``).
    mobility : (..., nlev-1) or None.  Non-negative interface factor multiplying
        each flux (``vertical_del4_tracer_tendency_log`` passes the water at the
        interface).  None = 1 (this function's own form, unchanged).
    """
    pad_axes = ((0, 0),) * (q_3d.ndim - 1)
    ghost_top = 2.0 * q_3d[..., 0:1] - q_3d[..., 1:2]
    ghost_bot = 2.0 * q_3d[..., -1:] - q_3d[..., -2:-1]
    qp = jnp.concatenate([ghost_top, q_3d, ghost_bot], axis=-1)
    lap = qp[..., :-2] - 2.0 * qp[..., 1:-1] + qp[..., 2:]
    dp = jnp.broadcast_to(layer_mass.astype(q_3d.dtype), q_3d.shape)
    # Interface weight = the THINNER adjacent layer's mass (>= 0).  Then
    # w/dp_k <= 1 on every row, so by Gershgorin the operator's spectral radius
    # is bounded by the uniform-grid value (16) for ANY layer masses -- the
    # arithmetic mean was unbounded as a layer thins (codex + GLM review).  A
    # non-positive layer (broken hybrid layer under very high terrain) gets
    # w = 0 on both interfaces and zero tendency, so every column still
    # conserves exactly by telescoping.
    live = dp > 0
    w = jnp.maximum(jnp.minimum(dp[..., 1:], dp[..., :-1]), 0.0)
    flux = w * (lap[..., 1:] - lap[..., :-1])                    # (..., nlev-1)
    if mobility is not None:
        flux = flux * mobility
    flux = jnp.pad(flux, (*pad_axes, (1, 1)))                    # no-flux top/bottom
    div = flux[..., 1:] - flux[..., :-1]
    return -nu_vert4 * jnp.where(live, div / jnp.where(live, dp, 1.0), 0.0)


# Offset of the log in ``vertical_del4_tracer_tendency_log`` [kg/kg]
# (~0.16 ppmv): log behaviour where q >> it (2-5 ppmv lower stratosphere and
# above), finite ln at q = 0.  Owner decision 2026-10-13.
VERT4_LOG_Q_EPS = 1.0e-7


def vertical_del4_tracer_tendency_log(
    q_3d: jax.Array, nu_vert4: float, layer_mass: jax.Array,
    q_eps: float = VERT4_LOG_Q_EPS,
) -> jax.Array:
    """Vertical biharmonic filter of a mixing ratio acting on ln(q + q_eps).

    Index-space fourth difference of g = ln(max(q, 0) + q_eps), carried by the
    mass-weighted interface fluxes of :func:`vertical_del4_tracer_tendency_flux`
    with each flux multiplied by the interface water min(q+_k, q+_k+1)::

        F_{k+1/2} = w_{k+1/2} min(q+_k, q+_{k+1}) (lap g_{k+1} - lap g_k)
        dq_k/dt   = -nu (F_{k+1/2} - F_{k-1/2}) / dp_k

    * Column water is conserved by telescoping (no correction step).
    * A profile with q + q_eps exponential in level index has zero tendency.
      The flux form's fourth difference of q itself is positive for any
      exponential decay, which removes upper-tropospheric water: 4.5 %/day at
      45-70N and 8.8 %/day at 20S-20N 103-168 hPa on ERA5 February humidity
      (probe utls_vfilter_forms.py, 2026-10-13).
    * A small 2-level zigzag on q = Q is damped at the flux form's rate times
      Q / (Q + q_eps).
    * A dry layer (q <= 0) has zero mobility on both faces: nothing moves in or
      out of it, and it cannot drain its neighbours.
    * Outflow from a layer per step is at most nu*dt*|delta lap g|*w/dp_k of its
      own water (mobility <= q+_k); measured <= 0.22 % per step on a day-60
      AMIP state at nu = 2e-6 /s, dt = 112.5 s.

    Differentiable: ln's argument is >= q_eps > 0; max/min have finite
    subgradients.  Shapes as :func:`vertical_del4_tracer_tendency_flux`.
    """
    q_pos = jnp.maximum(q_3d, 0.0)
    g = jnp.log(q_pos + q_eps)
    mobility = jnp.minimum(q_pos[..., 1:], q_pos[..., :-1])
    return vertical_del4_tracer_tendency_flux(g, nu_vert4, layer_mass, mobility=mobility)


def edge_damping_scales(mesh, config):
    """Per-edge multipliers ``(f2, f4)`` of the del2 and del4 damping
    coefficients (``MPASPrimitiveEquationConfig.edge_scaled_damping``), or
    ``None`` when off.  Padded edges (density 0) and edges with an incomplete
    stencil (``G_e = 0``) keep the density factor (1.0 for padding)."""
    if not config.edge_scaled_damping:
        return None
    if not config.damping_ref_stiffness > 0.0:
        raise ValueError("edge_scaled_damping needs damping_ref_stiffness > 0 (the "
                         "finest band's vector-Laplacian row sum, "
                         "damping_reference_stiffness)")
    rho = jnp.asarray(mesh.meshDensity)
    rho_e = 0.5 * (rho[mesh.cellsOnEdge[0]] + rho[mesh.cellsOnEdge[1]])
    rho_e = jnp.where(rho_e > 0.0, rho_e, 1.0)
    g = vector_laplacian_row_sum(mesh)
    ref = float(config.damping_ref_stiffness)
    ratio = ref / jnp.where(g > 0.0, g, ref)

    def f(p):
        return jnp.minimum(rho_e ** (-0.25 * float(p)), ratio ** (0.5 * float(p)))
    return f(config.damping_exp_del2), f(config.damping_exp_del4)


def damping_reference_stiffness(mesh) -> float:
    """``damping_ref_stiffness`` of a mesh: the largest vector-Laplacian row
    sum over its finest edges (both cells at meshDensity 1).  Computed on the
    GLOBAL mesh so every rank of a cell partition caps alike."""
    import numpy as np
    rho = np.asarray(mesh.meshDensity)
    c0, c1 = np.asarray(mesh.cellsOnEdge[0]), np.asarray(mesh.cellsOnEdge[1])
    finest = (c0 >= 0) & (c1 >= 0)
    finest &= ((rho[np.maximum(c0, 0)] >= 1.0 - 1e-12)
               & (rho[np.maximum(c1, 0)] >= 1.0 - 1e-12))
    g = np.asarray(vector_laplacian_row_sum(mesh))
    if not np.any(finest & (g > 0)):
        raise ValueError("damping_reference_stiffness: the mesh has no complete "
                         "edge at meshDensity 1")
    return float(np.max(g[finest & (g > 0)]))


def mpas_momentum_dissipation(du_dt_3d, u_3d, mesh, config, scales=None):
    """Add the optional del-2 / del-4 viscosity and div-4 damping; ``scales``
    = :func:`edge_damping_scales` (None = the scalar coefficients)."""
    if scales is None:
        def _s2(x):
            return x
        _s4 = _s2
    else:
        def _s2(x):
            return scales[0][:, None].astype(x.dtype) * x

        def _s4(x):
            return scales[1][:, None].astype(x.dtype) * x
    # Viscosity — when both del2 and del4 are active, the biharmonic
    # ``vector_laplacian_del4_3d`` is defined as
    # ``-vector_laplacian_del2_3d(vector_laplacian_del2_3d(u))``, so
    # the *inner* del2 is identical to the explicit del2 viscosity.
    # Compute it once and reuse — saves one full
    # ``vector_laplacian_del2_3d`` call (1 div + 1 curl + 1 grad +
    # 1 tangential-curl difference) per RHS evaluation.  Same exploit
    # as Loop 135 for the latlon ocean K_h+K_bih sharing.
    _base = getattr(config, "sponge_del2_base", 0.0)
    _sponge_own = _base > 0 and config.sponge_del2_top_layers > 0
    # Keep main's scalar path for shared CE callers with no sponge.
    if config.sponge_del2_top_layers <= 0:
        def _nu2x(x):
            return config.nu_del2 * x
    else:
        _nlev = u_3d.shape[-1]
        _prof = del2_sponge_multiplier(
            _nlev, config.sponge_del2_top_layers,
            config.sponge_del2_top_factor).astype(u_3d.dtype)
        _nu2 = config.nu_del2 * _prof
        if _sponge_own:
            _nu2 = jnp.where(jnp.arange(_nlev) < config.sponge_del2_top_layers,
                             _base * _prof, _nu2)

        def _nu2x(x):
            return _nu2[None, :] * x
    _del2_on = config.nu_del2 > 0 or _sponge_own
    _grad_div = None
    if _del2_on and config.nu_del4 > 0:
        if config.nu_div4 > 0:
            _del2_u, _grad_div = vector_laplacian_del2_with_grad_div_3d(u_3d, mesh)
        else:
            _del2_u = vector_laplacian_del2_3d(u_3d, mesh)
        du_dt_3d = du_dt_3d + _nu2x(_s2(_del2_u))
        du_dt_3d = du_dt_3d - config.nu_del4 * _s4(vector_laplacian_del2_3d(_del2_u, mesh))
    elif _del2_on:
        if config.nu_div4 > 0:
            _del2_u, _grad_div = vector_laplacian_del2_with_grad_div_3d(u_3d, mesh)
        else:
            _del2_u = vector_laplacian_del2_3d(u_3d, mesh)
        du_dt_3d = du_dt_3d + _nu2x(_s2(_del2_u))
    elif config.nu_del4 > 0:
        if config.nu_div4 > 0:
            _del2_u, _grad_div = vector_laplacian_del2_with_grad_div_3d(u_3d, mesh)
            du_dt_3d = du_dt_3d - config.nu_del4 * _s4(vector_laplacian_del2_3d(_del2_u, mesh))
        else:
            du_dt_3d = du_dt_3d + config.nu_del4 * _s4(vector_laplacian_del4_3d(u_3d, mesh))

    # Divergence-selective biharmonic damping (CAM-FV ldiv4).  Same sign
    # convention as the vector biharmonic above: the del4 term enters with a
    # minus sign, del2 with a plus.  When del2/del4 already computed
    # grad_div = grad(div(u)), reuse it directly: div_damp_del4_3d(u) ==
    # grad(div(grad(div(u)))) == grad(div(grad_div)).
    if config.nu_div4 > 0:
        if _grad_div is not None:
            _div4 = gradient_edge_3d(divergence_cell_3d(_grad_div, mesh), mesh)
        else:
            _div4 = div_damp_del4_3d(u_3d, mesh)
        du_dt_3d = du_dt_3d - config.nu_div4 * _s4(_div4)
    return du_dt_3d


def mpas_damping_with_heat(u_3d, mesh, config, scales=None):
    """``(du, heat)`` of :func:`mpas_momentum_dissipation`: its wind tendency
    [m/s^2] and the kinetic energy it takes from each cell's air [J/kg/s], which
    the caller adds to that cell's heat, so for any layer mass nothing is lost.
    Signed: a biharmonic damping can add kinetic energy locally.  ``(None,
    None)`` when no damping is on."""
    still = jnp.zeros_like(u_3d)
    du = mpas_momentum_dissipation(still, u_3d, mesh, config, scales)
    if du is still:
        return None, None
    # a float64 mesh promotes the tendency of a float32 wind; exact closed-form
    # directional derivative of kinetic_energy_cell_3d avoids tracing jax.jvp.
    return du, -kinetic_energy_rate_cell_3d(u_3d.astype(du.dtype), du, mesh)


def mpas_tracer_tendencies(tracers, u_3d, mesh, sigma_coord, config, _hybrid,
                            mass_flux, sigma_dot, p_s, _dps_del4,
                            _filter_weight, physics_tendency=None, dt=0.0,
                            dp=None, dp_edge=None, adv_coefs=None, div_dp=None):
    """Tracer tendency dict (``None`` for a dry state).  ``dp``/``dp_edge``:
    the continuity's layer thicknesses, read by ``tracer_horizontal_scheme
    = "flux_fct"`` and ``"flux_fct3"``; ``adv_coefs``: the latter's edge stencil
    (the model's own; built here when absent, seconds on a coarse mesh);
    ``div_dp``: optional precomputed ``div(u_3d * dp_edge)``."""
    _vert_scheme = config.vert_advection_scheme
    if config.tracer_vertical_scheme not in ("sb", "van_leer", "ppm"):
        raise ValueError(f"unknown tracer vertical scheme {config.tracer_vertical_scheme!r}")
    if config.tracer_vertical_scheme == "ppm":
        if not _hybrid:
            raise ValueError("tracer_vertical_scheme='ppm' is hybrid-only")
    # --- 7. Tracer transport (moisture etc.) ---
    # Advect prognostic tracers with the dycore's OWN edge wind (u_3d) and
    # vertical mass flux (mass_flux for hybrid / sigma_dot for σ), so moisture
    # transport is MASS-CONSISTENT with the thermodynamics — same horizontal
    # operator (shared ``tracer_horizontal_advection``) and the SAME vertical
    # mass flux (continuity-paired ``vertical_advection_tracer`` selected by
    # ``tracer_vertical_scheme``; hybrid 'ppm' takes CAM-FV PPM).  Physics (microphysics/convection)
    # tracer tendencies add on.  ``tracers=None`` ⇒ dry, no extra work.
    tracer_tends_out = None
    if tracers is not None and len(tracers) > 0:
        _tnames = list(tracers.keys())
        q = jnp.stack([tracers[k].data for k in _tnames], axis=-1)
        if config.tracer_horizontal_scheme in ("flux_fct", "flux_fct3"):
            if config.tracer_horizontal_scheme == "flux_fct":
                adv_coefs = None
            elif adv_coefs is None:
                adv_coefs = mpas_advection_coefficients(mesh, partial=True)
            dq = tracer_horizontal_flux_fct(q, u_3d, dp, dp_edge, mesh, dt,
                                            config.fct_smoothing_width,
                                            config.fct_upwind_width_ms, adv_coefs,
                                            config.tracer_coef_3rd_order,
                                            div_fm=div_dp)
        elif config.tracer_horizontal_scheme == "advective":
            dq = tracer_horizontal_advection(q, u_3d, mesh)
        else:
            raise ValueError(f"unknown tracer_horizontal_scheme "
                             f"{config.tracer_horizontal_scheme!r}; expected "
                             "'advective', 'flux_fct' or 'flux_fct3'")
        if _hybrid and "ppm" in (_vert_scheme, config.tracer_vertical_scheme):
            # CAM-FV kord 7, positive definite (te_map's constituents); edge
            # values (step 0), as this runs inside the time integrator's stages.
            dq = dq + jax.vmap(
                lambda qk: vertical_advection_hybrid_ppm(
                    qk, mass_flux, p_s, sigma_coord, 0.0, kord=7, iv=0,
                    sharpness=config.vert_ppm_limiter_sharpness,
                    flux_smoothing_width=config.tracer_van_leer_flux_width),
                in_axes=-1, out_axes=-1)(q)
        else:
            # Broadcast (n_tr, nCells, nlev) over shared vertical metric/flux
            # so dp, dc, and smooth |mass_flux| are computed once for all tracers.
            _q_lead = jnp.moveaxis(q, -1, 0)
            _vv = mass_flux if _hybrid else sigma_dot
            _dv_lead = vertical_advection_tracer(
                _q_lead, _vv[None, :, :], sigma_coord, p_s[None, :],
                scheme=config.tracer_vertical_scheme,
                smoothing_width=config.tracer_van_leer_width,
                flux_smoothing_width=config.tracer_van_leer_flux_width,
            )
            dq = dq + jnp.moveaxis(_dv_lead, 0, -1)
        if _dps_del4 is not None:
            # The p_s hyperdiffusion moves layer mass dB_k * _dps_del4 that no
            # tracer flux accompanies; count it as dry air so each tracer's
            # layer mass q*dp is unchanged: dq = -q dB_k _dps_del4 / dp_k.
            # Without this it removed ~0.009 mm/day of water at res 6.
            _dB = (sigma_coord.dB if _hybrid else sigma_coord.dsigma).astype(p_s.dtype)
            _dp_c = sigma_coord.layer_thickness_dp(p_s)
            _dp_c = jnp.where(_dp_c != 0, _dp_c, 1.0)  # halo padding (p_s = 0)
            dq = dq - q * (_dB * _dps_del4[:, None] / _dp_c)[..., None]
        # #930 vertical checkerboard damper on TRACERS (same operator + rate
        # as the T filter above).  The 2026-07-23 moist-AMIP blowup forensics
        # (Tibetan-plateau cell, ±140 K 2Δσ T zigzag with 66 g/kg q_v pooling
        # at the hot levels) show the moist checkerboard's primary oscillator
        # is the TRACER field: tracer vertical transport reuses the
        # checkerboard-prone ``vertical_advection`` form (only T got the #962
        # θ-form rewrite), so damping T alone cannot stabilize the coupled
        # q↔latent-heating mode.  ``dsigma`` is passed so the MASS-weighted
        # column integral (not merely the index-space sum) is zero to machine
        # precision → conserves column moisture on the stretched hybrid and
        # tropopause-refined σ grids too, not just on a uniform grid.
        # Rate: ``nu_vert4_tracer``, or ``nu_vert4_T`` when it is None; zero
        # rate is bit-identical.
        _nu4_q = (config.nu_vert4_T if config.nu_vert4_tracer is None
                  else config.nu_vert4_tracer)
        if _nu4_q > 0.0 and q.shape[-2] > 2:
            # Per-tracer form: names in ``vert4_flux_form_tracers`` get the
            # mass-weighted flux form (no projection); the rest keep the
            # projected form.  Static Python selection on the tracer names.
            # A known water/number name this state does not carry (e.g. the
            # q_v default on a passive-tracer-only state) is simply unused; a
            # name that is no water/number tracer at all raised at function
            # entry (``validate_vert4_flux_form_tracers``).
            _flux_set = tuple(n for n in config.vert4_flux_form_tracers
                              if n in _tnames)
            _log_set = tuple(n for n in config.vert4_log_form_tracers
                             if n in _tnames)
            if not _flux_set and not _log_set:
                dq = dq + jax.vmap(
                    lambda qk: vertical_del4_T_tendency(
                        qk, _nu4_q, _filter_weight),
                    in_axes=-1, out_axes=-1)(q)
            else:
                dq = dq + jnp.stack([
                    (vertical_del4_tracer_tendency_flux(
                        q[..., _i], _nu4_q, _filter_weight)
                     if _n in _flux_set else
                     vertical_del4_tracer_tendency_log(
                         q[..., _i], _nu4_q, _filter_weight)
                     if _n in _log_set else
                     vertical_del4_T_tendency(
                         q[..., _i], _nu4_q, _filter_weight))
                    for _i, _n in enumerate(_tnames)], axis=-1)
        _phys_tt = (physics_tendency.tracer_tendencies
                    if physics_tendency is not None else None)
        for _i, k in enumerate(_tnames):
            if _phys_tt is not None and k in _phys_tt:
                dq = dq.at[..., _i].add(_phys_tt[k].data)
        tracer_tends_out = {
            k: Field(data=dq[..., _i], name=f"d{k}_dt",
                     dims=("nCells", "nlev"), units="kg/kg/s")
            for _i, k in enumerate(_tnames)
        }
    return tracer_tends_out


def mpas_legacy_pe_tendencies(
    state: MPASHydrostaticState,
    mesh: VoronoiMesh,
    sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
    config: MPASPrimitiveEquationConfig = MPASPrimitiveEquationConfig(),
    physics_tendency: MPASHydrostaticTendencies | None = None,
    dt: float = 0.0,
    return_thermo_terms: bool = False,
    fence_pv_flux: bool = False,
) -> MPASHydrostaticTendencies | tuple[MPASHydrostaticTendencies, "ThermoTerms"]:
    """Compute tendencies for the hydrostatic PE on an MPAS mesh.

    The shared PE core's ``"legacy"`` vertical form on this grid (call it
    through ``primitive_eq_generic.mpas_pe_tendencies``); TEMPORARY, kept for
    comparability, retired after the A/B.  KNOWN DEFECT: #1029 (the analytic
    ``B p_s / p`` hybrid pressure-gradient factor leaves a spurious wind
    tendency in a resting atmosphere over terrain).

    Parameters
    ----------
    state : MPASHydrostaticState
    mesh : VoronoiMesh
    sigma_coord : SigmaCoordinate or HybridSigmaPressureCoordinate
    config : MPASPrimitiveEquationConfig
    physics_tendency : MPASHydrostaticTendencies, optional
    dt : float
        Time step (needed for APVM correction).

    Returns
    -------
    MPASHydrostaticTendencies
    """
    _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    if (config.tracer_horizontal_scheme != "advective" or config.K_h_pressure_surfaces
            or config.edge_scaled_damping or config.wind_vertical_scheme != "form"
            or config.theta_horizontal_scheme != "form"):
        raise ValueError(
            "tracer_horizontal_scheme / K_h_pressure_surfaces / edge_scaled_damping / "
            "wind_vertical_scheme / theta_horizontal_scheme are wired into the shared PE "
            "core only; the legacy vertical form would run them silently inert")
    # Typo guard on the static tracer-form selection, whether or not the
    # filter runs (nu_vert4_T = 0 or <= 2 levels) and whether or not the state
    # carries tracers: a misspelled name is an error, never silently unused.
    validate_vert4_flux_form_tracers(config.vert4_flux_form_tracers,
                                     config.vert4_log_form_tracers)

    # Fail-early dispatch guard on the STATIC config value (never on a tracer):
    # an unknown scheme must raise, and a scheme the hybrid lane cannot honour
    # must raise rather than run silently inert (cf. the ``conservative_tracer_
    # clamp`` MPI regression).  ``vertical_advection`` raises on unknown too —
    # this catches it before any tracing work, and catches the hybrid gap that
    # the shared operator cannot see.
    _vert_scheme = config.vert_advection_scheme
    if _vert_scheme not in VERTICAL_ADVECTION_SCHEMES:
        raise ValueError(
            f"unknown vert_advection_scheme {_vert_scheme!r}; expected one of "
            f"{VERTICAL_ADVECTION_SCHEMES}"
        )
    if _hybrid and _vert_scheme not in ("upwind", "sb", "ppm"):
        raise ValueError(
            f"vert_advection_scheme={_vert_scheme!r} is implemented for the "
            "sigma vertical coordinate only; the hybrid lane's temperature "
            "takes 'upwind' or 'sb' (its tracers always use the conservative "
            "limited operator), so it would be silently inert. "
            "Use vertical_coord='sigma', or 'upwind'/'sb' on the hybrid lane."
        )
    # 'sb' on sigma (user decision 2026-11-28): sigma is the hybrid
    # coordinate with A = 0, so the sigma lane takes the hybrid lane's
    # vertical numerics on that twin (``sigma_as_hybrid``): SB theta-form T
    # (``vertical_advection_theta(scheme="sb")``), the hybrid upwind
    # edge-wind operator, the conservative limited tracer operator.  'ppm' stays hybrid-only.
    if not _hybrid and _vert_scheme == "ppm":
        raise ValueError(
            f"vert_advection_scheme={_vert_scheme!r} is wired into the HYBRID "
            "lane only; on the sigma lane it would be silently inert. Use "
            "vertical_coord='cam_l32'/'hybrid', or 'upwind'/'van_leer'/'sb' "
            "on sigma."
        )

    _nu4_tr = config.nu_vert4_tracer
    if _nu4_tr is not None and not (math.isfinite(_nu4_tr) and _nu4_tr >= 0.0):
        raise ValueError(
            f"nu_vert4_tracer must be None or finite and >= 0; got {_nu4_tr!r}")

    u_3d = state.u.data        # (nEdges, nlev)
    T_3d = state.T.data        # (nCells, nlev)
    p_s = state.p_s.data       # (nCells,)
    phis = state.phis.data     # (nCells,)

    R_d = constants.R_d
    kappa = constants.kappa
    T_3d.shape[-1]
    p_s = jnp.clip(p_s, config.p_floor, config.p_ceil)

    # Moisture enters buoyancy (CAM-EUL/CAM-FV): T_v in the hydrostatic
    # geopotential, the PGF and the omega-alpha conversion (dry c_p); the
    # advected variable stays T.  No q_v: Tv IS T_3d (the dry path, bitwise).
    Tv = moist_density_temperature(T_3d, state.tracers, config.condensate_species)
    _is_moist = Tv is not T_3d

    # --- 1. Pressure at full levels ---
    if _hybrid:
        p_full = pressure_from_hybrid(sigma_coord, p_s)   # (nCells, nlev)
        dp = dp_from_hybrid(sigma_coord, p_s)
    else:
        p_full = pressure_from_sigma(sigma_coord.sigma_full, p_s)

    # --- 2. Geopotential ---
    if _hybrid:
        Phi = compute_geopotential_hybrid(Tv, p_s, sigma_coord, phis)
    else:
        Phi = compute_geopotential(Tv, p_s, sigma_coord, phis)

    ln_ps = jnp.log(p_s)

    # --- Batched 3D tendencies (single gather for all levels) ---
    # Kinetic energy at all levels
    ke_3d = kinetic_energy_cell_3d(u_3d, mesh)  # (nCells, nlev)

    # Bernoulli function: KE + Phi
    bernoulli_3d = ke_3d + Phi  # (nCells, nlev)

    # Bernoulli + ln(p_s) [+ T] gradient batch.  All three quantities use
    # the same ``cellsOnEdge`` gather + ``dcEdge`` divide; the trailing
    # axis is purely passive.  Promote ``ln_ps`` to a single-level slot
    # via ``[..., None]`` and concatenate along the trailing axis with
    # the (bernoulli, T) batch.  When ``K_h > 0`` the batch has 2
    # 3D channels + 1 2D channel = ``nlev*2 + 1`` slots; when ``K_h = 0``
    # it has 1 + 1 = ``nlev + 1`` slots.  Saves one full
    # ``gradient_edge`` (2D) call per RHS evaluation — same Loop 148/159
    # exploit as the latlon PE (B, ln_ps) batch.
    n_cells_BT = bernoulli_3d.shape[0]
    nlev_BT = bernoulli_3d.shape[-1]
    if config.K_h > 0:
        _BT_stack = jnp.stack(
            [bernoulli_3d, T_3d], axis=-1,
        )  # (nCells, nlev, 2)
        _BT_flat = _BT_stack.reshape(n_cells_BT, nlev_BT * 2)
    else:
        _BT_flat = bernoulli_3d  # (nCells, nlev)
    _BTln_input = jnp.concatenate(
        [_BT_flat, ln_ps[:, jnp.newaxis]], axis=-1,
    )  # (nCells, nlev*K + 1)
    _BTln_grad = gradient_edge_3d(_BTln_input, mesh)
    if config.K_h > 0:
        _grad_BT = _BTln_grad[:, : nlev_BT * 2].reshape(-1, nlev_BT, 2)
        grad_B_3d = _grad_BT[..., 0]
        grad_T_3d_pre = _grad_BT[..., 1]
    else:
        grad_B_3d = _BTln_grad[:, :nlev_BT]
        grad_T_3d_pre = None
    grad_ln_ps = _BTln_grad[:, -1]  # (nEdges,)

    # Pressure gradient correction: R_d * T_edge * grad_eta(ln p)
    # In sigma coords: grad_eta(ln p) = grad(ln p_s).
    # In hybrid coords: grad_eta(ln p) = (B*p_s/p) * grad(ln p_s).
    if _hybrid:
        # Batch the cell-to-edge gathers — three 3D fields (T_3d, p_full,
        # dp) and two 2D fields (p_s, ln_ps) — into a single
        # ``cell_to_edge_avg_3d`` call.  The 2D fields are promoted to
        # single-level slots via ``[..., None]`` and concatenated along
        # the trailing axis, so total trailing axis = ``nlev*3 + 2``.
        # ``cell_to_edge_avg_3d`` is a pure ``cellsOnEdge`` gather + average
        # — the trailing axis is purely passive.  Saves *two* full
        # ``cell_to_edge_avg`` (2D) calls per RHS evaluation.  Same
        # exploit as Loop 154 / 174.
        nlev_te = T_3d.shape[-1]
        _Tpd_stack = jnp.stack([T_3d, p_full, dp], axis=-1)  # (nCells, nlev, 3)
        _Tpd_flat = _Tpd_stack.reshape(_Tpd_stack.shape[0], nlev_te * 3)
        _Tpd_pl_input = jnp.concatenate(
            [_Tpd_flat, p_s[:, jnp.newaxis], ln_ps[:, jnp.newaxis]], axis=-1,
        )  # (nCells, nlev*3 + 2)
        _Tpd_pl_edge = cell_to_edge_avg_3d(_Tpd_pl_input, mesh)
        _Tpd_edge = _Tpd_pl_edge[:, : nlev_te * 3].reshape(-1, nlev_te, 3)
        T_edge_3d = _Tpd_edge[..., 0]
        p_full_edge = _Tpd_edge[..., 1]
        dp_edge_3d = _Tpd_edge[..., 2]  # consumed in the divergence batch below
        p_s_edge_scalar = _Tpd_pl_edge[:, -2]  # (nEdges,)
        ln_ps_edge_pre = _Tpd_pl_edge[:, -1]   # (nEdges,) — reused below
        B_full = sigma_coord.B_full  # (nlev,)
        hybrid_factor_edge = B_full * p_s_edge_scalar[:, None] / jnp.maximum(p_full_edge, 1e-10)
        Tv_edge_3d = T_edge_3d if not _is_moist else cell_to_edge_avg_3d(Tv, mesh)
        pg_corr_3d = R_d * Tv_edge_3d * grad_ln_ps[:, None] * hybrid_factor_edge
    else:
        # Batch (T_3d, p_s, ln_ps) into a single cell_to_edge_avg_3d call.
        # ``p_s`` rides as one extra passive slot so the σ-branch flux-form
        # continuity below gets the SAME edge-averaged p_s the hybrid branch
        # uses for its dp_edge — no extra gather.
        nlev_te = T_3d.shape[-1]
        _T_ln_input = jnp.concatenate(
            [T_3d, p_s[:, jnp.newaxis], ln_ps[:, jnp.newaxis]], axis=-1,
        )  # (nCells, nlev + 2)
        _T_ln_edge = cell_to_edge_avg_3d(_T_ln_input, mesh)
        T_edge_3d = _T_ln_edge[:, :nlev_te]
        p_s_edge_scalar = _T_ln_edge[:, -2]  # (nEdges,)
        ln_ps_edge_pre = _T_ln_edge[:, -1]
        # σ-coordinate layer thickness at edges: dp_k = p_s·Δσ_k (astype:
        # keep the state dtype when the σ arrays are f32).
        dp_edge_3d = (
            p_s_edge_scalar[:, None]
            * sigma_coord.dsigma.astype(p_s.dtype)[None, :]
        )  # (nEdges, nlev)
        Tv_edge_3d = T_edge_3d if not _is_moist else cell_to_edge_avg_3d(Tv, mesh)
        pg_corr_3d = R_d * Tv_edge_3d * grad_ln_ps[:, None]  # (nEdges, nlev)

    # PV flux: h_proxy = dp/g (pressure thickness).  For the hybrid
    # branch ``dp_edge_3d`` was produced by the batched cell-to-edge
    # gather above, so ``h_proxy_edge = dp_edge_3d / g`` is free —
    # forward it to ``pv_flux_*_conserving_3d`` via ``h_edge_3d=`` to
    # skip one redundant ``cellsOnEdge`` gather.
    if _hybrid:
        h_proxy_3d = dp / config.g  # (nCells, nlev)
        h_proxy_edge_3d = dp_edge_3d / config.g
    else:
        h_proxy_3d = p_s[:, None] * sigma_coord.dsigma[None, :] / config.g
        h_proxy_edge_3d = None

    q_v_3d = potential_vorticity_vertex_3d(u_3d, h_proxy_3d, mesh.fVertex, mesh)

    if config.apvm_scale > 0:
        q_v_3d = apvm_correction_3d(q_v_3d, u_3d, mesh, config.apvm_scale * dt)

    if config.pv_scheme == "energy":
        pv_flux_3d = pv_flux_energy_conserving_3d(
            u_3d, h_proxy_3d, q_v_3d, mesh, h_edge_3d=h_proxy_edge_3d,
        )
        # Value-neutral fusion split, set only by the sharded (multi-GPU)
        # step: there it cuts the A100 step 7-15% (s9 16/32 GPUs, s7 2 GPUs);
        # on one device it costs 1-3.5%, so the serial path leaves it off.
        if fence_pv_flux:
            pv_flux_3d = jax.lax.optimization_barrier(pv_flux_3d)
    elif config.pv_scheme == "enstrophy":
        pv_flux_3d = pv_flux_enstrophy_conserving_3d(
            u_3d, h_proxy_3d, q_v_3d, mesh, h_edge_3d=h_proxy_edge_3d,
        )
    else:
        raise ValueError(
            f"Unknown pv_scheme {config.pv_scheme!r}; "
            "expected one of: 'energy', 'enstrophy'."
        )

    # Momentum tendency
    du_dt_3d = -grad_B_3d - pg_corr_3d + pv_flux_3d  # (nEdges, nlev)

    du_dt_3d = mpas_momentum_dissipation(du_dt_3d, u_3d, mesh, config)

    # Batched divergences.  ``divergence_cell_3d`` shares the same
    # MPAS edgesOnCell gather + reduce on the leading edge axis (the
    # trailing nlev axis is purely passive), so all the divergences
    # the dycore needs at this stage can fold into a single call:
    #
    #   * div(u)                 — horizontal-advection / PV bookkeeping
    #   * div(u * T_edge)        — temperature flux divergence
    #   * div(u * ln_ps_edge)    — v·∇(ln p_s) thermodynamic correction
    #   * div(u * dp_edge)       — flux-form layer-mass continuity
    #                              (BOTH branches; σ uses dp = p_s_edge·Δσ)
    #   * div(grad_T)            — K_h scalar Laplacian (only when ``K_h > 0``)
    #
    # Pull ``ln_ps_edge`` and (when hybrid) ``u*dp_edge_3d`` and (when
    # K_h > 0) ``grad_T_3d_pre`` up into the batch so the standalone
    # divergence calls that previously fired later in the function are
    # eliminated.
    flux_T_3d = u_3d * T_edge_3d  # (nEdges, nlev)
    # ``ln_ps_edge_pre`` was already produced by the batched
    # ``cell_to_edge_avg_3d`` block above (Loop 175); reuse it here so
    # the standalone 2D ``cell_to_edge_avg(ln_ps)`` call is eliminated.
    ln_ps_edge = ln_ps_edge_pre
    flux_lnps_3d = u_3d * ln_ps_edge[:, None]   # (nEdges, nlev)
    n_edges_d, nlev_d = u_3d.shape

    _div_input_list = [u_3d, flux_T_3d, flux_lnps_3d]
    _idx_u, _idx_uT, _idx_ulnps = 0, 1, 2
    _idx_gradT = -1
    # Flux-form layer-mass divergence for BOTH vertical-coordinate branches
    # (dp_edge_3d is dA+dB·p_s at edges when hybrid, p_s_edge·Δσ when σ).
    _div_input_list.append(u_3d * dp_edge_3d)
    _idx_udp = len(_div_input_list) - 1
    if config.K_h > 0:
        _div_input_list.append(grad_T_3d_pre)
        _idx_gradT = len(_div_input_list) - 1

    _n_div = len(_div_input_list)
    _div_inputs = jnp.stack(_div_input_list, axis=-1)  # (nEdges, nlev, K)
    _div_outputs = divergence_cell_3d(
        _div_inputs.reshape(n_edges_d, nlev_d * _n_div), mesh,
    ).reshape(-1, nlev_d, _n_div)
    div_3d = _div_outputs[..., _idx_u]
    div_uT_3d = _div_outputs[..., _idx_uT]
    div_flux_lnps = _div_outputs[..., _idx_ulnps]
    div_dp_3d = _div_outputs[..., _idx_udp]  # flux-form div(u·dp), both branches
    if config.K_h > 0:
        _div_grad_T = _div_outputs[..., _idx_gradT]
    horiz_adv_T_3d = -div_uT_3d + T_3d * div_3d  # (nCells, nlev)

    # Scalar diffusion — ``grad_T_3d`` and its divergence were already
    # computed in the batched blocks above; reuse the cached results.
    _horiz_diff_T = (config.K_h * _div_grad_T if config.K_h > 0
                     else jnp.zeros_like(horiz_adv_T_3d))
    _horiz_adv_only = horiz_adv_T_3d
    if config.K_h > 0:
        horiz_adv_T_3d = horiz_adv_T_3d + _horiz_diff_T

    # --- 4. Surface pressure tendency and vertical velocity ---
    # Flux-form continuity (both branches): ``div_dp_3d = div(u·dp_edge)``
    # from the batched divergence block above.  The cumsum is shared between
    # ``dp_s_dt`` (last entry) and the σ̇ / mass-flux integration (iter-53/54
    # pattern: one cross-cell-shard reduction per RK stage).  Positive
    # divergence (mass export) ⇒ dp_s/dt < 0.
    _cumsum_dp = jnp.cumsum(div_dp_3d, axis=-1)  # (nCells, nlev)
    _D_total_p = _cumsum_dp[..., -1:]            # (nCells, 1)  [Pa/s]
    if _hybrid:
        # Hybrid closure on MPAS:
        #   B_range * dp_s/dt = -sum_k div(dp_k * v_k)
        dp_s_dt = -_D_total_p[..., 0] / sigma_coord.B_range

        # Flux-form mass flux from the SAME cumsum — consistent with the
        # flux-form dp_s_dt above.  (compute_mass_flux_hybrid would rebuild
        # it from the ADVECTIVE div(v)·dp, which differs wherever ∇p_s ≠ 0.)
        mass_flux = compute_mass_flux_from_cumsum(
            _cumsum_dp, _D_total_p, sigma_coord,
        )
        # θ-form vertical thermodynamic transport (cancellation-free, #930):
        #   -F·∂T/∂p + κ·T·F/p  ==  -exner·F·∂θ/∂p   (θ = T·(p₀/p)^κ).
        # Advecting θ cancels the two large near-equal terms BEFORE
        # discretization, killing the 2Δz residual the 1/p prefactor
        # amplified at the stretched top levels.  See the σ branch below.
        # scheme='sb' swaps the upwind advective operator inside the θ
        # round-trip for the conservative Simmons-Burridge flux form, which
        # satisfies the discrete product rule the advective one violates.
        if _vert_scheme == "ppm":
            # CAM-FV te_map's temperature step: T_v mapped over ln p with
            # kord 4, divided by 1 + zvir q_v of the vapour after its own
            # kord 7 step.  Same quantity as the theta form below.
            # Step 0 (the limit), as this runs inside the integrator's stages.
            _ppm = dict(sharpness=config.vert_ppm_limiter_sharpness,
                        flux_smoothing_width=config.tracer_van_leer_flux_width)
            if state.tracers is not None and "q_v" in state.tracers:
                _qv = state.tracers["q_v"].data
                _dqv = vertical_advection_hybrid_ppm(
                    _qv, mass_flux, p_s, sigma_coord, 0.0, kord=7, iv=0, **_ppm)
            else:
                _qv = jnp.zeros_like(T_3d)
                _dqv = jnp.zeros_like(T_3d)
            vert_thermo_T = vertical_advection_tv_hybrid_ppm(
                T_3d, _qv, _dqv, mass_flux, p_s, sigma_coord, 0.0, **_ppm)
        else:
            vert_thermo_T = vertical_advection_theta_hybrid(
                T_3d, mass_flux, p_s, sigma_coord,
                conservative=(_vert_scheme == "sb"))
        # Hybrid carries a mass flux, not a coordinate velocity; the
        # diagnostic reports the equivalent dsigma/dt so the two branches are
        # comparable (dp/dt per unit layer mass).
        _sigma_dot_diag = mass_flux / jnp.maximum(p_s[:, None], 1.0)
        # Only the surface-pressure-tendency part of ω stays in ``adiabatic``:
        #   ω = B·dp_s/dt + F  ⇒  ω_ps = B·dp_s/dt.  The F (mass-flux) part
        # κ·T·F/p is now folded into ``vert_thermo_T`` above — NO double-count.
        omega_ps = sigma_coord.B_full * dp_s_dt[:, None]
    else:
        sigma_top = sigma_coord.sigma_half[0]
        sigma_range = 1.0 - sigma_top

        # σ closure: (1 - σ_top)·dp_s/dt = -Σ_k div(u·p_s_edge·Δσ_k).
        # ``div_dp`` already carries the p_s factor (flux form) — no extra
        # p_s multiply, unlike the old advective div(v)·Δσ closure.
        dp_s_dt = -_D_total_p[..., 0] / sigma_range

        # Flux-form σ̇ from the SAME cumsum (shared closure; mirrors the
        # lat-lon C-grid reference implementation).
        sigma_dot = compute_sigma_dot_from_cumsum(
            _cumsum_dp, _D_total_p, p_s, sigma_coord,
        )
        _sigma_dot_diag = sigma_dot

        # θ-form vertical thermodynamic transport (cancellation-free, #930):
        #   -σ̇·∂T/∂σ + κ·T·σ̇/σ  ==  -exner·σ̇·∂θ/∂σ   (θ = T·(p₀/p)^κ).
        # The split form computes -σ̇·∂T/∂σ (first-diff, ×2 at the 2Δz
        # Nyquist) and κ·T·σ̇/σ (point value, ×1) separately, leaving a
        # spurious 2Δz residual that the 1/σ prefactor amplifies at the
        # stretched top levels.  Advecting θ cancels the two large terms
        # BEFORE discretization.  σ-convention (index 0 top, σ̇>0 downward)
        # is inherited verbatim from the reused ``vertical_advection``.
        vert_thermo_T = vertical_advection_theta(
            T_3d, sigma_dot, p_s, sigma_coord, scheme=_vert_scheme)
        # Only the surface-pressure-tendency part of ω stays in ``adiabatic``:
        #   ω = σ·dp_s/dt + p_s·σ̇  ⇒  ω_ps = σ·dp_s/dt.  The σ̇ part
        # κ·T·σ̇/σ is now folded into ``vert_thermo_T`` above — NO double-count.
        omega_ps = sigma_coord.sigma_full * dp_s_dt[:, None]

    # Surface pressure hyperdiffusion: -nu * del2(del2(p_s))
    _dps_del4 = None
    if config.nu_del4_ps > 0:
        if config.ps_del4_t_ref_K not in (0.0, MPASPrimitiveEquationConfig._field_defaults[
                "ps_del4_t_ref_K"]):
            raise ValueError("the legacy MPAS body diffuses raw p_s and ignores "
                             f"ps_del4_t_ref_K={config.ps_del4_t_ref_K!r}; use the shared "
                             "PE core (vertical_form != 'legacy') or leave it at its default")
        if config.ps_del4_t_ref_K > 0.0:
            warnings.warn("the legacy MPAS body diffuses raw p_s; ps_del4_t_ref_K="
                          f"{config.ps_del4_t_ref_K!r} acts on the shared PE core only",
                          stacklevel=2)
        del2_ps = divergence_cell(gradient_edge(p_s, mesh), mesh)
        del4_ps = divergence_cell(gradient_edge(del2_ps, mesh), mesh)
        _dps_del4 = -config.nu_del4_ps * del4_ps
        dp_s_dt = dp_s_dt + _dps_del4

    # Vertical advection of u: approximate via edge-averaged sigma-dot
    if _hybrid:
        vert_adv_u = _vertical_advection_edge(u_3d, mass_flux, sigma_coord, mesh, hybrid=True, p_s=p_s)
    elif _vert_scheme == "sb":
        # sigma + 'sb': the hybrid lane's edge-wind operator (upwind
        # ``vertical_advection_hybrid``, edge-averaged mass flux) on the A = 0
        # view, interface mass flux p_s * sigma_dot.
        vert_adv_u = _vertical_advection_edge(
            u_3d, p_s[:, None] * sigma_dot, sigma_as_hybrid(sigma_coord), mesh,
            hybrid=True, p_s=p_s)
    else:
        vert_adv_u = _vertical_advection_edge(
            u_3d, sigma_dot, sigma_coord, mesh, hybrid=False,
            scheme=_vert_scheme)

    du_dt_3d = du_dt_3d + vert_adv_u

    # --- 5. Thermodynamic equation ---
    # Adiabatic heating from the surface-pressure tendency ONLY: κ·T·ω_ps/p.
    # The σ̇/mass-flux part of the adiabatic term (κ·T·σ̇/σ resp. κ·T·F/p)
    # now lives inside ``vert_thermo_T`` via the θ-form (#930) — using the
    # full ω here would double-count it.
    # ``p_floor`` still caps THIS term because it forms an explicit 1/p; the
    # σ̇-part inside ``vert_thermo_T`` needs no such cap — the θ-form carries
    # it as exner·∂θ/∂σ (exner = (p/p₀)^κ → 0 at the top), so it is bounded by
    # construction rather than by a 1/p clip.  (For the standard σ / hybrid
    # coordinate builders p_full stays well above ``p_floor`` at every full
    # level, so the two paths' top-level behaviour coincides in practice.)
    p_adiab = jnp.maximum(p_full, config.p_floor)
    adiabatic = kappa * Tv * omega_ps / p_adiab

    # v·∇(ln p_s) at cells: div(u * ln_ps_edge) - ln_ps * div(u).
    # ``div_flux_lnps`` was already computed via the batched divergence
    # block above; just combine it with ``div_3d`` here.
    v_grad_lnps = div_flux_lnps - ln_ps[:, None] * div_3d  # (nCells, nlev)

    # In hybrid coords: grad_eta(ln p) = (B*p_s/p) * grad(ln p_s),
    # so the adiabatic correction needs the same factor.
    if _hybrid:
        v_grad_lnps = v_grad_lnps * (sigma_coord.B_full * p_s[:, None] / p_adiab)
    adiabatic = adiabatic + kappa * Tv * v_grad_lnps
    if _is_moist:
        # vert_thermo_T carries kappa T F/p (theta form, and the ppm T_v
        # remap too: measured, wet - dry = 0 at constant q_v); the moist
        # vertical conversion adds kappa (T_v - T) F/p, on ppm via the
        # conservative theta-form pair.
        adiabatic = adiabatic + theta_form_vertical_conversion(
            Tv - T_3d, mass_flux if _hybrid else sigma_dot, p_s, sigma_coord,
            _hybrid, "sb" if _vert_scheme == "ppm" else _vert_scheme)

    dT_dt_3d = horiz_adv_T_3d + vert_thermo_T + adiabatic
    _thermo_terms = (ThermoTerms(horiz_adv=_horiz_adv_only,
                                 horiz_diff=_horiz_diff_T,
                                 vert_adv=vert_thermo_T,
                                 adiabatic_ps=adiabatic,
                                 sigma_dot=_sigma_dot_diag)
                     if return_thermo_terms else None)

    # Vertical biharmonic hyperdiffusion of T (#930 cure): damp the grid-scale
    # 2Δσ vertical mode that the adiabatic κ·T·ω/p term amplifies but no other
    # vertical operator in this dycore opposes.  Zero when nu_vert4_T == 0.
    # Mass weight for the filter's conservative projection.  Must be the TRUE
    # layer mass dp_k, not a coordinate proxy: in σ, dp_k = p_s·Δσ_k and p_s
    # cancels between numerator and denominator, so Δσ is EXACT and cheaper;
    # in hybrid, dp_k = dA_k·p_ref + dB_k·p_s varies by column and
    # ``sigma_coord.dsigma`` (= dA + dB) is the thickness only at p_s = p_ref
    # — using it would leave the filter conservative only to the p_s/p_ref
    # departure (~50% of the dB share at p_s = 500 hPa).  ``dp`` is already
    # built above in the hybrid branch, so this is free.
    _filter_weight = dp if _hybrid else sigma_coord.dsigma
    if config.nu_vert4_T > 0.0 and T_3d.shape[-1] > 2:
        dT_dt_3d = dT_dt_3d + vertical_del4_T_tendency(
            T_3d, config.nu_vert4_T, _filter_weight)

    # --- 6. Add physics tendencies ---
    if physics_tendency is not None:
        du_dt_3d = du_dt_3d + physics_tendency.du_dt.data
        dT_dt_3d = dT_dt_3d + physics_tendency.dT_dt.data
        dp_s_dt = dp_s_dt + physics_tendency.dp_s_dt.data

    tracer_tends_out = mpas_tracer_tendencies(
        state.tracers, u_3d, mesh, sigma_coord, config, _hybrid,
        mass_flux if _hybrid else None, None if _hybrid else sigma_dot,
        p_s, _dps_del4, _filter_weight, physics_tendency, dt=dt)

    _out = MPASHydrostaticTendencies(
        du_dt=Field(data=du_dt_3d, name="du_dt",
                    dims=("nEdges", "nlev"), units="m/s²"),
        dT_dt=Field(data=dT_dt_3d, name="dT_dt",
                    dims=("nCells", "nlev"), units="K/s"),
        dp_s_dt=Field(data=dp_s_dt, name="dp_s_dt",
                      dims=("nCells",), units="Pa/s"),
        dphis_dt=Field(data=jnp.zeros_like(phis), name="dphis_dt",
                       dims=("nCells",), units="m²/s³"),
        tracer_tendencies=tracer_tends_out,
    )
    # ``return_thermo_terms`` is a STATIC Python bool, false on every
    # production path, so the traced graph and the returned pytree are
    # unchanged when it is not requested.
    if return_thermo_terms:
        return _out, _thermo_terms
    return _out


def _vertical_advection_edge(
    u_3d, vert_vel, sigma_coord, mesh, hybrid=False, p_s=None,
    scheme="upwind",
):
    """Vertical advection of edge-based velocity.

    Interpolates the vertical velocity (sigma-dot or mass flux) from
    cells to edges, then applies the standard vertical advection.
    """
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]

    if hybrid:
        # mass_flux is (nCells, nlev+1), average to edges
        mass_flux_edge = 0.5 * (vert_vel[c1] + vert_vel[c2])
        p_s_edge = 0.5 * (p_s[c1] + p_s[c2])
        return vertical_advection_hybrid(u_3d, mass_flux_edge, p_s_edge, sigma_coord)
    else:
        # sigma_dot is (nCells, nlev+1), average to edges
        sigma_dot_edge = 0.5 * (vert_vel[c1] + vert_vel[c2])
        return vertical_advection(
            u_3d, sigma_dot_edge, sigma_coord, scheme=scheme)


# ============================================================================
# Model class
# ============================================================================

def mpas_model_tendencies(state, mesh, sigma_coord, config, physics_tendency=None,
                          dt=0.0, *, return_thermo_terms=False, fence_pv_flux=False,
                          adv_coefs=None):
    """The model's tendency RHS: the shared PE core with ``config.vertical_form``
    (the multi-device sharder calls it with a rank-local mesh and the config)."""
    return mpas_pe_tendencies(
        state, mesh, sigma_coord, config, physics_tendency, dt,
        vertical_form=config.vertical_form, return_thermo_terms=return_thermo_terms,
        fence_pv_flux=fence_pv_flux, adv_coefs=adv_coefs)


class MPASPrimitiveEquationModel(IntegrationMixin):
    """Hydrostatic primitive equation model on an MPAS Voronoi mesh.

    Parameters
    ----------
    mesh : VoronoiMesh
    sigma_coord : SigmaCoordinate or HybridSigmaPressureCoordinate
    config : MPASPrimitiveEquationConfig, optional
    """

    #: The free RHS function ``(state, mesh, sigma_coord, config, *, dt, ...)``,
    #: exposed on the model so the shared-substrate multi-device sharder
    #: (``parallel.sharded_dynamics``) can compute tendencies on a rank-LOCAL,
    #: traced mesh WITHOUT importing this atmosphere module — keeping
    #: legoesm-core free of an upward atmosphere dependency.  (The ``.tendencies``
    #: method binds ``self.mesh``; the sharder needs the per-device mesh, so it
    #: needs the unbound function.)
    sharded_tendency_fn = staticmethod(mpas_model_tendencies)

    def __init__(
        self,
        mesh: VoronoiMesh,
        sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
        config: MPASPrimitiveEquationConfig | None = None,
    ):
        self.mesh = mesh
        self.sigma_coord = sigma_coord
        # The unstructured core's cost per cell per level varies threefold
        # with the level count, and the lat-lon core measured flat over the
        # same counts — so the advisory belongs here, not in the shared
        # vertical-coordinate factory.
        warn_if_unaligned_levels(
            getattr(sigma_coord, "n_levels", 0),
            where="MPASPrimitiveEquationModel")
        self.config = config or MPASPrimitiveEquationConfig()
        if self.config.vertical_form == "legacy" and not self.config.energy_fixer:
            warnings.warn("MPAS vertical_form='legacy' loses energy: its pressure work does "
                          "not balance and its damping returns no heat; it is kept for "
                          "comparison, the default 'as83' conserves", stacklevel=2)
        if self.config.sponge_del2_base > 0 and not self.config.energy_fixer:
            raise ValueError("sponge_del2_base > 0 requires energy_fixer=True "
                             "to return damping energy as heat")
        if self.config.wind_vertical_scheme == "ppm" and not self.config.energy_fixer:
            raise ValueError("wind_vertical_scheme='ppm' requires energy_fixer=True "
                             "to return the kinetic energy it removes as heat")
        if (self.config.vert_advection_scheme == "ppm" and not self.config.energy_fixer
                and self.config.vertical_form.startswith("as83")):
            raise ValueError("vert_advection_scheme='ppm' requires energy_fixer=True under the "
                             "as83 forms (its face theta is not the one of the hydrostatic relation)")
        if self.config.theta_horizontal_scheme == "mpas3" and not self.config.energy_fixer:
            raise ValueError("theta_horizontal_scheme='mpas3' requires energy_fixer=True "
                             "(its edge theta is not the one of the pressure force)")
        # Owner decision 2026-08-16: conserving form always, and any
        # NON-conserving form must announce itself. Static Python at build
        # time (never in traced code).
        if not self.config.conservative_tracer_clamp:
            import logging
            logging.getLogger(__name__).warning(
                "MPAS floors: NON-CONSERVING plain max(q, 0) tracer clamp "
                "selected (conservative_tracer_clamp=False). This clamp "
                "CREATES mass at every transport undershoot (+30 kg/m2/yr "
                "of water measured on the AMIP century) — legacy "
                "bit-comparison mode only.")
        # Pre-compute the global total area once at construction time so
        # the per-step mass fixer does not include this constant in its
        # cross-device reduction payload (drops 3-element allreduce → 2).
        # ``mesh`` here is the full global mesh (the MPI-partitioned step
        # lives in ``parallel/voronoi_mpi.py`` and has its own constant);
        # under SPMD sharding XLA folds this value as a compile-time
        # constant and avoids the live-time reduction.
        self._total_area = float(jnp.sum(mesh.areaCell))
        # third-order edge stencil: host-side, once per mesh (a rank's partition too)
        self._adv_coefs = (
            mpas_advection_coefficients(mesh, partial=True)
            if self.config.tracer_horizontal_scheme == "flux_fct3"
            or self.config.theta_horizontal_scheme == "mpas3" else None)
        #: ``(axis, Omega a)`` of the planet, for ``conserve_momentum``.
        self.planet = None
        if self.config.conserve_momentum:
            axis, omega = planet_rotation(mesh.lonEdge, mesh.latEdge, mesh.fEdge)
            self.planet = (axis, omega * float(mesh.radius))
        # iter-11: lazy fp64 mass snapshot for anchor-to-initial.
        self._target_mass: jax.Array | None = None
        # Operator-split physics carry (prognostic TKE / convection state).
        # ``step`` stashes the physics-state OUT here each call so the driver
        # can feed it back in via ``phys_state`` next step, while ``step``
        # itself still returns just the dynamical state (backward-compatible).
        self._phys_state = None



    def compute_mass(self, state) -> jax.Array:
        """Global DRY mass ``∫ (p_s - g*column water) dA`` in the fp64
        budget accumulator (what the fixer conserves)."""
        ps_dry = dry_surface_pressure(state.p_s.data, state.tracers,
                                      self.sigma_coord,
                                      water_names=("q_v",) + tuple(self.config.condensate_species))
        return jnp.sum(
            ps_dry.astype(jnp.float64)
            * self.mesh.areaCell.astype(jnp.float64),
        )

    def tendencies(
        self,
        state: MPASHydrostaticState,
        dt: float = 0.0,
        physics_tendency: MPASHydrostaticTendencies | None = None,
    ) -> MPASHydrostaticTendencies:
        return mpas_model_tendencies(
            state, self.mesh, self.sigma_coord, self.config,
            physics_tendency=physics_tendency, dt=dt, adv_coefs=self._adv_coefs,
        )

    def step(
        self,
        state: MPASHydrostaticState,
        dt: float,
        physics_fn=None,
        forcing=None,
        phys_state=None,
    ):
        """Outer wrapper: snapshots initial mass on first call when
        ``anchor_mass_to_initial`` is on (fp64, outside JIT).

        ``forcing`` is an optional TRACED pytree (e.g. ``{"T_sfc": (nCells,)}``)
        threaded to ``physics_fn`` — the AMIP path passes a time-varying
        prescribed SST through here WITHOUT retracing (jit argument, not a
        static closure).  ``phys_state`` is the operator-split physics carry
        (prognostic TKE / convection state); pass back ``model._phys_state``
        from the previous step.  ``step`` returns just the dynamical state
        (backward-compatible) and stashes the physics-state OUT on
        ``self._phys_state`` — EAGER calls only: under an outer trace the
        side-channel is skipped (a stashed tracer leaks into the next
        trace; gh-417), so traced callers must thread ``phys_state``
        explicitly through their own carry.
        """
        state_new, phys_out, sfc_diag, led_step = self.step_pure(
            state, dt, physics_fn=physics_fn, forcing=forcing,
            phys_state=phys_state, target_mass=self.mass_target(state))
        if not any(isinstance(leaf, jax.core.Tracer)
                   for leaf in jax.tree_util.tree_leaves(phys_out)):
            self._phys_state = phys_out
        # Per-step per-column budget ledger (#1311), (nCells, N_LEDGER, 2) or
        # None (ledger off).  Same eager-only side-channel + tracer guard as
        # _phys_state (gh-417: a stashed tracer leaks into the next trace);
        # traced callers read the 4th _step_jit return directly.
        if led_step is None or not isinstance(led_step, jax.core.Tracer):
            self._step_ledger = led_step
        # Stash the surface net radiative fluxes (sw/lw net [W/m^2, +into
        # surface]) so the coupled MPAS loop can export them to the coupler.
        # Eager-only (same tracer guard as _phys_state — a stashed tracer leaks
        # into the next trace, gh-417); keep the last radiation-step value
        # across held-radiation sub-steps (sfc_diag is None then).
        if sfc_diag is not None and not any(
                isinstance(leaf, jax.core.Tracer)
                for leaf in jax.tree_util.tree_leaves(sfc_diag)):
            # Merge ELEMENT-WISE into the persisted bundle: sw/lw refresh only on
            # a full-radiation step, precip every step, so a wholesale overwrite
            # on a held-radiation step (sw/lw None) would DROP the last radiation
            # fluxes. Keep the last non-None value per slot (sw, lw, precip).
            _prev = getattr(self, "_sfc_diag", None) or ()
            # Pad the shorter of (prev, new) so a session that grows the
            # tuple contract (3-slot legacy -> 8-slot with TOA/turb-flux
            # extras) merges slot-wise instead of truncating.
            _n = max(len(sfc_diag), len(_prev))
            _prev = _prev + (None,) * (_n - len(_prev))
            sfc_diag = sfc_diag + (None,) * (_n - len(sfc_diag))
            self._sfc_diag = tuple(
                new if new is not None else old
                for new, old in zip(sfc_diag, _prev))
        return state_new

    def mass_target(self, state):
        """Dry-mass target ``step`` anchors the fixer to (None when not
        anchoring).  Caches only a concrete (eager) value."""
        target_mass = self._target_mass
        if (self.config.fix_mass
                and self.config.anchor_mass_to_initial
                and target_mass is None):
            target_mass = self.compute_mass(state)
            if not isinstance(target_mass, jax.core.Tracer):
                # Designed eager path: cache the concrete t=0 mass so
                # later segments keep anchoring to the same constant.
                self._target_mass = target_mass
            # Traced path (step() inside an OUTER jit/grad/scan): NEVER
            # cache — a tracer stored on self leaks into the next trace
            # (UnexpectedTracerError; gh-417, same class as the
            # primitive_eq_cdgrid A1-gate bug).  A traced caller passes
            # the target it wants explicitly (``step_pure``).
        return target_mass

    def step_pure(self, state, dt, physics_fn=None, forcing=None,
                  phys_state=None, target_mass=None):
        """The step with NO side channels: ``(state_new, phys_state_out,
        sfc_diag, ledger)``.  ``step`` is this plus the eager stashes; a
        differentiable caller threads ``phys_state`` and ``target_mass``
        itself (``legoesm.driver.mpas_diff_step``)."""
        refuse_unthreaded_stateful_physics(
            physics_fn, phys_state, where="MPAS step_pure()")
        return self._step_jit(state, dt, physics_fn, target_mass, forcing,
                              phys_state)

    @partial(jax.jit, static_argnums=(0, 3))
    def _step_jit(
        self,
        state: MPASHydrostaticState,
        dt: float,
        physics_fn=None,
        target_mass: jax.Array | None = None,
        forcing=None,
        phys_state=None,
    ):
        """Advance one time step with OPERATOR-SPLIT physics.

        Dynamics (incl. tracer ADVECTION) are RK-integrated first with NO
        physics in the per-stage tendency; the physics package is then
        evaluated ONCE on the post-dynamics state and its tendencies applied
        forward over ``dt``.  This is the correct coupling for implicit /
        stateful physics (turbulent vertical diffusion, microphysics
        saturation adjustment, prognostic TKE), which assume a single forward
        application per step — mixing them into the per-RK-stage tendency
        (the previous scheme) integrates an adjustment scheme with sub-dt RK
        weights, which is wrong, and re-evaluates expensive physics
        (radiation) once per stage.  Additive physics (radiation heating) is
        unaffected to leading order.

        Returns ``(state_new, phys_state_out)``.  ``phys_state`` carries the
        prognostic physics state (TKE etc.) across steps; ``forcing`` carries
        per-step traced forcing (e.g. prescribed ``T_sfc``).  Both are jit
        arguments (NOT static), so new values each step do not retrace.

        NB: the spectral and cubed-sphere PE paths add physics INSIDE the
        per-RK-stage tendency (see ``spectral_pe.py`` / ``primitive_eq.py``);
        MPAS deliberately diverges to operator-split because its physics now
        includes the stateful / implicit turbulence (TKE + vertical diffusion)
        the others do not run.  Converging those paths onto operator-split is
        a future-consistency item, not a correctness issue here.
        """
        phis_in = state.phis  # static terrain (#2704), input bytes
        state = cast_pytree(state, None, "compute")

        # --- 1. Dynamics: RK-integrate dynamics-only tendencies (physics OFF;
        #        tracer ADVECTION stays in the dynamics, mass-consistently). ---
        def dyn_tendency_fn(s):
            # ``phis`` is static (#2704): SSP-RK stage combinations move it
            # by ULPs, so every stage sees the step's input terrain.
            s = s._replace(phis=state.phis)
            tend = mpas_model_tendencies(
                s, self.mesh, self.sigma_coord, self.config,
                physics_tendency=None, dt=dt,
                adv_coefs=self._adv_coefs,
            )
            # Pin every tendency leaf to the state's dtype.  Under an fp32
            # compute policy with x64 enabled, the f64 mesh-geometry
            # closure constants promote the tendency products to f64; the
            # scan-folded integrators (ssp_rk54_scan — the MPAS default via
            # time_integrator="auto") have a fixed-dtype scan carry and
            # REFUSE a tendency wider than the state (the unrolled ssp_rk3
            # used to promote silently instead).  Scan-carry dtype
            # stability rule: outputs at result dtype of the state.
            _new = MPASHydrostaticState(
                u=s.u.replace(data=tend.du_dt.data.astype(s.u.data.dtype)),
                T=s.T.replace(data=tend.dT_dt.data.astype(s.T.data.dtype)),
                p_s=s.p_s.replace(
                    data=tend.dp_s_dt.data.astype(s.p_s.data.dtype)),
                phis=s.phis.replace(data=jnp.zeros_like(s.phis.data)),
            )
            # Carry tracer ADVECTION tendencies as a tendency-shaped state so
            # the pytree RK integrator advances moisture with u/T/p_s.  Same
            # tracer keys as the input state ⇒ tree-axpy lines up.
            if s.tracers is not None and tend.tracer_tendencies is not None:
                _new = _new._replace(tracers={
                    k: s.tracers[k].replace(
                        data=tend.tracer_tendencies[k].data.astype(
                            s.tracers[k].data.dtype))
                    for k in s.tracers
                })
            return _new

        state_new = dispatch_integrator(
            state, dyn_tendency_fn, dt, self.config.time_integrator,
        )._replace(phis=state.phis)  # static terrain (#2704)
        if self.config.conserve_momentum:
            u, T = voronoi_hydrostatic_momentum_return(
                state, state_new, self.mesh, self.sigma_coord,
                self.mesh.areaCell, dt, self.planet)
            state_new = state_new._replace(u=state_new.u.replace(data=u),
                                           T=state_new.T.replace(data=T))
        if self.config.energy_fixer:
            # --- 1b. Dycore energy fixer (CAM check_energy_fix, F15): the
            # energy the dynamics window lost (damping KE, numerics) comes
            # back as a uniform heating BEFORE physics [K, +warming].
            _dT_fix = voronoi_energy_fixer_dT(
                state, state_new, self.mesh, self.sigma_coord,
                self.mesh.areaCell)
            state_new = state_new._replace(T=state_new.T.replace(
                data=state_new.T.data
                + _dT_fix.astype(state_new.T.data.dtype)))

        # --- 2. Operator-split physics: evaluate ONCE on the post-dynamics
        #        state, apply forward over dt.  ``state += dt * tendency``
        #        recovers a scheme's internal dt integration when its tendency
        #        is defined as (post-physics - pre)/dt (the package's
        #        convention). ---
        phys_state_out = phys_state
        sfc_diag = None
        # Budget-ledger stage references (#1311).  Cheap: these bind names to
        # existing immutable pytrees; the snapshots themselves are computed at
        # the end ONLY when the physics carried ledger rows (a trace-time
        # structural check, so the default path adds nothing to the graph).
        _state_postdyn = state_new
        _led_phys_rows = None
        if physics_fn is not None:
            phys_state = with_dyn_tendencies(phys_state, state, state_new, dt)
            _pr = physics_fn(state_new, self.mesh, self.sigma_coord,
                             phys_state=phys_state, forcing=forcing)
            if type(_pr) is tuple:
                _pt, phys_state_out = _pr[0], _pr[1]
            else:
                _pt = _pr
            # Export the surface net radiative fluxes the physics computed
            # (sw/lw net [W/m^2, +into surface]); the lean loop has no
            # PhysicsOutput channel, so without this the coupled-voronoi ocean
            # and land tiles were forced with zero shortwave. None (static,
            # radiation inactive / held-radiation sub-step) leaves it unset.
            _sw_sfc = getattr(_pt, "sw_net_sfc", None)
            _lw_sfc = getattr(_pt, "lw_net_sfc", None)
            _pr_sfc = getattr(_pt, "precip", None)   # surface precip [kg/m^2/s]
            # CMOR-feed diagnostic extras: TOA fluxes (radiation steps only)
            # + surface turbulent fluxes (every step).  Slot ORDER comes from
            # the SHARED ``MPAS_SFC_DIAG_EXTRA_KEYS`` contract in core.state,
            # which the MPI producer (parallel/voronoi_mpi._step) and the
            # driver consumer read too — see that constant for the slot map
            # and for why it is shared rather than hand-copied.  A key the
            # tendency does not carry (clear-sky pair with
            # RadiationConfig.clear_sky_diag off; TOA trio on a
            # held-radiation sub-step) is None and never reaches the
            # accumulator.
            _extras = tuple(getattr(_pt, _k, None)
                            for _k in MPAS_SFC_DIAG_EXTRA_KEYS) + convective_sfc_diag_slots(_pt)
            # Publish when ANY surface diagnostic is fresh — precip (microphysics)
            # advances every step even on a held-radiation sub-step or a
            # radiation=none run where sw/lw are None, so gating on sw/lw would
            # stash stale precip. Each element is None-guarded by the consumer.
            if (_sw_sfc is not None or _lw_sfc is not None
                    or _pr_sfc is not None
                    or any(_e is not None for _e in _extras)):
                sfc_diag = (_sw_sfc, _lw_sfc, _pr_sfc) + _extras
            _ps_phys = state_new.p_s.data + dt * _pt.dp_s_dt.data
            _tr_phys = state_new.tracers
            if (state_new.tracers is not None
                    and _pt.tracer_tendencies is not None):
                # water tendencies carry their MASS (FV3 fv_update_phys
                # nwat block): precipitation lowers p_s, evaporation
                # raises it; every tracer re-weighted onto the new
                # layer masses (column totals exact, dry mass exact)
                _tr_phys, _ps_phys = apply_physics_water_mass(
                    state_new.tracers, _pt.tracer_tendencies, _ps_phys,
                    self.sigma_coord, dt,
                    water_names=("q_v",) + tuple(self.config.condensate_species))
            state_new = MPASHydrostaticState(
                u=state_new.u.replace(data=state_new.u.data + dt * _pt.du_dt.data),
                T=state_new.T.replace(data=state_new.T.data + dt * _pt.dT_dt.data),
                p_s=state_new.p_s.replace(data=_ps_phys),
                phis=state_new.phis,
                tracers=_tr_phys,
            )
            # Per-process ledger rows from the combined physics (per-column,
            # (nCells, N_LEDGER, 2)).  Structural (trace-time) check: None
            # unless the physics was built with budget_ledger=True.
            _led_phys_rows = getattr(_pt, "ledger_rows", None)

        _state_postphys = state_new       # ledger: after physics application

        # --- 3a. Dry-mass fix BEFORE the floors (codex 2026-07-26 round 2,
        # finding 5).  The fixer touches ONLY p_s and the floors touch ONLY
        # T/tracers, so the two stages commute and this order is bit-identical
        # for p_s and T.  What changes is the water bookkeeping: diagnosed
        # column water is sum(q*p_s*dsigma)/g, so a p_s correction AFTER the
        # conserving tracer clamp shifted water by c*B/g (uncapped — a cold
        # start or large transport error makes c large).  With p_s finalised
        # FIRST, the clamp preserves B against the final p_s and end-of-step
        # column water is conserved exactly, no empirical bound needed.
        _state_prefix = state_new         # ledger: after filter, before fixer
        if self.config.fix_mass:
            state_new = _fix_mass_mpas_hydro(
                state_new, state, self.mesh,
                total_area=self._total_area,
                target_mass=target_mass,
                sigma_coord=self.sigma_coord,
                water_names=("q_v",) + tuple(self.config.condensate_species),
            )
            if self.config.energy_fixer:
                # The dry-mass fixer runs OUTSIDE the energy window (after
                # physics); return the energy its p_s shift changed as a
                # uniform heating [K, +warming], so E is unchanged across it
                # (CAM's window covers its mass fixer; F15 V8, vote B).
                _dT_mf = voronoi_energy_fixer_dT(
                    _state_prefix, state_new, self.mesh, self.sigma_coord,
                    self.mesh.areaCell)
                state_new = state_new._replace(T=state_new.T.replace(
                    data=state_new.T.data
                    + _dT_mf.astype(state_new.T.data.dtype)))
        _state_postfix = state_new        # ledger: after the dry-mass fixer

        # --- 3. Floors ---
        # Last-resort NaN-safety guard, now BEHIND the #930 cure (``nu_vert4_T``
        # damps the 2Δσ mode so this floor is dead in normal operation — the
        # integration test asserts T_min never binds once the cure is on).  It
        # is no longer the SILENT masker it was: #915's daily ``T < 100`` bounds
        # guard aborts the run on ANY floor activation, so a clamp to 50 K can
        # never again hide a runaway (#871/#912/#915).
        if self.config.T_min > 0:
            state_new = state_new._replace(
                T=state_new.T.replace(
                    data=jnp.maximum(state_new.T.data, self.config.T_min)))
        # Tracer non-negativity: advection is not positive-definite and
        # microphysics can leave tiny undershoots; clamp before they feed
        # saturation calculations.
        #
        # The plain ``maximum(f, 0.0)`` below is NOT mass-neutral, contrary to
        # the "negligible mass impact" this comment used to claim.  MEASURED
        # 2026-07-26 on the AMIP century (checkpoint day 520, dt=75 s):
        # horizontal advection ALONE leaves enough undershoot that the clamp
        # invents **7.13e-5 kg/m2/step = +0.0822 kg/m2/day = +30 kg/m2/yr** of
        # water — 96% of it from the spiky ``q_i`` (42773 cells) and ``q_c``
        # (26214 cells) fields, vs only 23 cells of ``q_v``.  That is 2.2x the
        # +0.0367 kg/m2/day total-water residual measured from the checkpoints,
        # and it compounded into column water 23->42 kg/m2, OLR 199->109 W/m2
        # and +10 K/yr of warming.
        #
        # ``conservative_tracer_clamp`` swaps the naive clamp for the
        # column-conserving borrow (shared with the LES lane).  Default TRUE
        # since 2026-08-16 (owner decision: conserving form always); False
        # restores the legacy mass-creating clamp for bit-comparison runs.
        if state_new.tracers is not None:
            # Borrow weight = TRUE layer mass dp (post-mass-fix p_s — the
            # dry-mass fixer runs before the floors).  On pure sigma dp =
            # dsigma*p_s and the per-column p_s cancels in the rescale; on
            # HYBRID dsigma is NOT the layer mass (mis-conserves by O(0.1%)),
            # so use real dp.  Non-positive dp (broken hybrid layer) is
            # zero-weighted rather than borrowed from.  The naive max(q,0)
            # clamp INVENTED +30 kg/m2/yr of water (MEASURED 2026-07-26, 96%
            # from the spiky q_i/q_c fields; N_i reached 1e193/NaN by day 803
            # of century3) — the conserving BORROW is the default cure.
            _ph = self.sigma_coord.pressure_at_half(state_new.p_s.data)
            _dp = jnp.maximum(_ph[..., 1:] - _ph[..., :-1], 0.0)
            # ONE shared positivity stage for every dycore (#1354/#1515):
            # borrow (default) is frozen-MSE-neutral for vapour AND condensate;
            # the hard-floor fallback carries the per-species latent-heat T
            # correction incl ice.  Serial jnp.sum here; the MPI lane passes an
            # allreduce-SUM reduction.
            _tr_out, _T_out = apply_water_positivity(
                state_new.tracers, state_new.T.data, _dp,
                width_rel=self.config.icon_2mom_lwf_bound_width_rel,
                conservative=self.config.conservative_tracer_clamp,
                energy_consistent=self.config.energy_consistent_moisture_clip,
                area=self.mesh.areaCell,
                condensate_from_vapour=self.config.positivity_condensate_from_vapour,
                condensate=self.config.condensate_species)
            state_new = state_new._replace(
                tracers=_tr_out, T=state_new.T.replace(data=_T_out))

        # (dry-mass fix moved to stage 3a, BEFORE the floors — see the note
        # there; running it after the tracer clamp shifted diagnosed column
        # water by c*B/g, codex round-2 finding 5.)

        # --- 4. Budget-ledger stage rows (#1311 MPAS attribution port) -----
        # Fill the dynamics/clips rows from stage-boundary column-store
        # snapshots so the full ledger closes per column:
        #   sum(rows) == (snapshot(final) − snapshot(pre-step)) / dt.
        # Row conventions, matching the FV reference where the stage order
        # allows and DOCUMENTED where it does not:
        #   dynamics = the dycore delta PLUS the dry-mass fixer's p_s
        #     adjustment (FV books the fixer under dynamics; on this lane the
        #     fixer runs post-physics, so its delta is added here explicitly).
        #   clips = the positivity floors / conserving borrow PLUS the vert4
        #     2Δσ T filter (the FV "operator-split tail" row).
        # Gate is the trace-time structural check on _led_phys_rows — the
        # default (ledger off) path computes NONE of this.
        _led_step = None
        if _led_phys_rows is not None:
            # Loaded only when the ledger is on.
            from legoesm.core.process_ledger import step_ledger_from_stages
            # Closure residual -> other_physics (the FV residual philosophy):
            # the physics rows are tendency integrals at the PRE-application
            # p_s, while the store snapshots see the applied state — a
            # physics dp_s_dt and the dt² cross-term (dt·dT_dt vs the p_s
            # change) land nowhere otherwise.
            _led_step = step_ledger_from_stages(
                _led_phys_rows,
                (state, _state_postdyn, _state_postphys, _state_prefix,
                 _state_postfix, state_new),
                self.sigma_coord.dsigma, dt,
                level_weight=self.config.budget_ledger_level_weight,
                layer_dp=self.sigma_coord.layer_thickness_dp,
                water_species=("q_v",) + tuple(self.config.condensate_species))

        # #1675: ``cast_pytree`` skips DOWNCASTS, so in ``mixed`` it never
        # rounded the mass fixer's float64 back out of the bulk state.
        # ``finalize_to_storage`` does, and keeps ``p_s`` at the accumulate
        # dtype (the exact mass correction is load-bearing). No-op wherever
        # storage == accumulate, i.e. every mode except mixed.
        # #2704: the returned terrain IS the input terrain, bit for bit.
        return (finalize_to_storage(
                    cast_pytree(state_new, None, "storage"))._replace(
                        phis=phis_in), phys_state_out,
                sfc_diag, _led_step)

    # integrate() and integrate_scan() inherited from IntegrationMixin







def _fix_mass_mpas_hydro(
    state_new, state_old, mesh, total_area=None, target_mass=None,
    sigma_coord=None, water_names=None,
):
    """Fix DRY-mass conservation: uniform additive correction to p_s.

    The conserved integral is ``∫ (p_s - g*column water) dA`` (user
    decision 2026-09-28): water enters and leaves the column through the
    physics (``apply_physics_water_mass``) and the fixer must not refill
    it.  ``sigma_coord=None`` keeps the legacy TOTAL-mass fixer for
    callers without a coordinate (none in the lanes).

    iter-11: cast both p_s fields to the fp64 budget accumulator before
    the area-weighted sum.  Plain fp32 reductions over ~10^4–10^5
    Voronoi cells leak ~N·eps noise into ``mass_old``/``mass_new`` and
    leave a residual O(10^-7) random walk in the global integral.
    When ``target_mass`` is provided (anchor-to-initial path), skip the
    ``state_old`` reduction entirely.

    Parameters
    ----------
    total_area : float or jax.Array, optional
        Pre-allreduced global ``sum(areaCell)``.  Defaults to a fresh
        ``jnp.sum(mesh.areaCell)`` (correct for single-rank /
        non-sharded; redundant work under MPI when *total_area* is
        already known at the call site).
    target_mass : jax.Array, optional
        Anchored initial mass; when supplied (and only-then),
        ``mass_old`` is replaced by this fp64 scalar.
    """
    area = mesh.areaCell
    if total_area is None:
        total_area = jnp.sum(area)
    acc = jnp.float64
    area_acc = area.astype(acc)
    if sigma_coord is not None:
        _w = {} if water_names is None else {"water_names": water_names}
        ps_old = dry_surface_pressure(state_old.p_s.data, state_old.tracers, sigma_coord, **_w)
        ps_new = dry_surface_pressure(state_new.p_s.data, state_new.tracers, sigma_coord, **_w)
    else:
        ps_old, ps_new = state_old.p_s.data, state_new.p_s.data
    if target_mass is not None:
        mass_new = jnp.sum(ps_new.astype(acc) * area_acc)
        # is_multi_process(), NOT jax.process_count() > 1: the mpi4jax
        # allreduce is correct only when each rank holds a LOCAL partition
        # (route-A MPI).  Under multi-controller SPMD (route-B, federated
        # jax.distributed) every process traces the GLOBAL sharded arrays —
        # the sum above is already global via GSPMD, and routing it through
        # mpi4jax would arm the forbidden mixed stack AND over-count by the
        # world size (#751 latent-bug class).
        if is_multi_process():
            mass_new = global_sum_mpi(mass_new)
        mass_old = target_mass
    else:
        _ps_stack = jnp.stack(
            [
                ps_old.astype(acc),
                ps_new.astype(acc),
            ],
            axis=-1,
        ) * area_acc[..., None]
        local = jnp.sum(_ps_stack, axis=tuple(range(area.ndim)))
        if is_multi_process():  # route-A local partitions only (see above)
            local = global_sum_mpi(local)
        mass_old, mass_new = local[0], local[1]
    correction = (mass_old - mass_new) / total_area
    # iter-11: the add is done in float64 (the correction's dtype).  The
    # corrected p_s is then carried at the policy ACCUMULATE dtype (#1675),
    # never below the incoming p_s dtype: float64 in 'mixed' and 'fp64' (no-op
    # cast there), float32 in an fp32 run with a float32 p_s -- without this
    # an fp32 run under JAX_ENABLE_X64 got a float64 p_s that promoted the
    # whole state.  The float64 reductions above stay.
    ps_dtype = jnp.promote_types(state_new.p_s.data.dtype,
                                 resolve_dtype(None, "accumulate"))
    if sigma_coord is not None:
        # the added/removed mass is DRY air: tracers re-weighted so
        # their column masses are untouched (exact dry correction)
        ps_new, tr_new = shift_ps_keep_tracer_mass(
            state_new.p_s.data, state_new.tracers, sigma_coord, correction,
            p_s_dtype=ps_dtype)
        return state_new._replace(p_s=state_new.p_s.replace(data=ps_new),
                                  tracers=tr_new)
    p_s_fixed = state_new.p_s.replace(
        data=(state_new.p_s.data + correction).astype(ps_dtype))
    return state_new._replace(p_s=p_s_fixed)


__param_spec__ = {
    "MPASPrimitiveEquationConfig": {
        "scheme_key": "mpas_pe",
        "params": {},
        "excluded": {
            "tracer_van_leer_width": "tunable_tier 0: numerics smoothing width",
            "tracer_van_leer_flux_width": "tunable_tier 0: numerics smoothing width",
        },
    },
}
