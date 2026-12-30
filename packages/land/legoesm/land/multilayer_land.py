"""Multi-layer soil land model with pluggable surface scheme.

Dispatches between:

- ``SimpleSEBConfig`` (default): bulk-flux surface energy balance with
  skin T = ``T_soil[:, 0]``, optional Jarvis / Leuning stomatal coupling.
- ``TwoLeafCanopyConfig``: DifferBESS-style two-leaf canopy Newton +
  Picard closure on top of the same soil column.
- ``CLMMLCanopyConfig``: CLM-ML-JAX multilayer canopy model (Phase 3).

Both ``SimpleSEBConfig`` and ``TwoLeafCanopyConfig`` produce a
``SurfaceFluxOutput``; the post-flux pipeline (snow, Richards, soil
thermal, carbon, TileResponse) is shared.

Physics sequence each time step:

1. Pre-flux: root distribution, root-zone soil moisture stress,
   spatial parameter resolution.
2. Surface scheme dispatch: compute ``SurfaceFluxOutput`` (``shflx``,
   ``lhflx``, ``G_soil``, ``gpp``, ``tau_*``, surface state).
3. Snow budget (energy-limited melt).
4. Sublimation vs soil evaporation partition (water-limited).
5. Richards equation for soil moisture.
6. Soil thermal diffusion with the converged ground heat flux.
7. Post-step surface state (``q_surface``, ``lw_up``) for the coupler.
8. Carbon cycle (GPP override from surface scheme).
9. Build ``TileResponse``.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp

from legoesm.core.coupling_fields import AtmToSurface, TileResponse
from legoesm.core.smooth import positive_part_c1, smooth_max_c1, smooth_min_c1
from legoesm.core.surface_energy import surface_radiation_fluxes
from legoesm.land.carbon.carbon_cycle import step_carbon
from legoesm.land.carbon.config import CarbonState
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.richards import dry_floor, pore_humidity, solve_richards
from legoesm.land.snow_budget import update_snow, update_snow_age
from legoesm.land.snow_column import (
    SnowColumnState,
    new_snow_bulk_density,
    pack_thickness,
    seed_snow_state,
    snow_add_base_ice,
    snow_add_mass,
    snow_albedo_by_band,
    snow_grains,
    snow_phase_and_percolate,
    snow_remap_compact,
    snow_thermal_props,
    total_water,
)
from legoesm.land.soil_grid import exponential_root_fraction, make_soil_grid
from legoesm.land.soil_hydraulics import (
    hydraulic_conductivity,
    ICE_FREE_PORES_MIN,
    hydraulics_beside_ice,
    least_liquid,
    psi_from_theta,
    theta_from_psi,
)
from legoesm.land.soil_thermal import (
    add_moved_water_heat,
    liquid_water_content,
    melt_snow_node_excess,
    moisture_fusion_heat_source,
    snow_node_robin_ground_flux,
    snow_skin_cap,
    solve_snow_node_soil_thermal,
    solve_snow_soil_thermal,
    solve_soil_thermal,
)
from legoesm.land.state import MultiLayerLandState
from legoesm.land.stomata_utils import compute_effective_beta
from legoesm.land.surface_water import (
    beside_snow,
    covered_fraction,
    infiltration_capacity,
    surface_water_step,
)
from legoesm.thermo import (
    charged_latent_heat,
    latent_heat_fusion,
    latent_heat_sublimation,
    saturation_mixing_ratio,
    saturation_mixing_ratio_ice,
    surface_latent_heat,
)

from legoesm import constants

# Sub-steps of the final soil-thermal solve when soil freeze/thaw is on: at the
# 1800 s land step a single apparent-heat-capacity step overshoots the 0 C
# curtain in a thin top layer; six 300 s sub-steps keep it on the curtain
# (user decision 2026-09-28).  A loop count, never config or trainable.
FINAL_THERMAL_SUBSTEPS = 6

# --- Unsolved-canopy fallback guards (containment thresholds, NOT physics) ---
# A finite column whose canopy solve did not converge is ACCEPTED with the
# scheme's fallback fluxes, energy-closed into sensible heat (CLM CanopyFluxes
# carries its iteration-cap imbalance into eflx_sh_veg the same way).  It is
# still reverted (held) if accepting it would move the top soil layer more than
# this in one land step, or hand the atmosphere a turbulent flux beyond this
# magnitude.  User decision 2026-10-02 (20 K, 1000 W/m2).  Tier 0: never tuned.
FALLBACK_MAX_TOP_SOIL_CHANGE_K = 20.0
FALLBACK_MAX_FLUX_W_M2 = 1000.0
from legoesm.land.canopy.clm_ml_backend.clm_src_biogeophys.SurfaceResistanceMod import (
    soil_resistance_sl14,
)
from legoesm.land.canopy.clm_ml_interface import compute_clm_ml_canopy_fluxes
from legoesm.land.canopy.config import CLMMLCanopyConfig
from legoesm.land.canopy.interception import (
    canopy_cold_weight,
    canopy_snow_catch,
    canopy_snow_fraction,
    canopy_snow_step,
    canopy_snow_water_params,
    intercept_rain,
    max_canopy_water,
    split_wet_evap,
    validate_canopy_snow_config,
    validate_interception_config,
    wetted_fraction_per_water,
)
from legoesm.land.canopy.interception import wetted_fraction as interception_wetted_fraction
from legoesm.land.canopy.plant_hydraulics import (
    LOWEST_POTENTIAL_M,
    layer_uptake,
    leaf_stress,
    soil_to_root_conductance,
)
from legoesm.land.canopy.radiative_transfer import (
    bands_absorbing,
    broadband_albedo,
    canopy_column_albedo,
    canopy_masked_snow_albedo,
    clm5_canopy_light,
    clm5_exposed_area,
    split_sw_components,
)
from legoesm.land.canopy.stability import snowy_ground_roughness
from legoesm.land.canopy.state import CanopyState
from legoesm.land.snow_bands import (
    band_albedo,
    band_net_radiation,
    band_precip_snow,
    step_snow_bands,
)
from legoesm.land.soil_albedo import rewet_soil_bands
from legoesm.land.surface_scheme import (
    SimpleSEBConfig,
    TwoLeafCanopyConfig,
    compute_simple_seb_fluxes,
    compute_two_leaf_canopy_fluxes,
)
from legoesm.land.surface_scheme.patch_mosaic import (
    compute_plant_type_fluxes, flat_plant_types)
from legoesm.land.surface_scheme.two_leaf_canopy import (
    CLM5_TGC_EMA_TAU_S,
    TGC_EMA_TAU_S,
    advance_TgC_ema,
    canopy_band_albedo,
    compute_prognostic_lai,
    photoperiod_factor,
    scale_leaf_traits,
    static_canopy_roughness,
)
from legoesm.surface_albedo import (
    dry_soil_brightening,
    ice_sheet_band_albedo,
    land_vegetation_albedo,
    snow_albedo,
    snow_cover_fraction,
)
from legoesm.surface_albedo import land_albedo as compute_land_albedo
from legoesm.thermo import latent_heat_sublimation as _lhs

# ln 10: CLM5 writes the ice impedance as a power of ten.
_LN10 = math.log(10.0)
# Depth of the temperature an ice sheet's snow albedo follows: e^-1.7 of the daily
# cycle is left there.
_ICE_SHEET_ALBEDO_DEPTH_M = 0.25


def _get(lp, name: str, fallback):
    """Read a per-column field from ``lp`` if present, else return ``fallback``.

    Uses the safe ``getattr(lp, name, fallback)`` form because ``lp`` can be
    either ``LandSurfaceParams`` (for SimpleSEB; full field set) or
    ``CanopyLandParams`` (for TwoLeafCanopy; disjoint field set).  Missing
    fields fall back to the caller-supplied default rather than raising.

    A field that EXISTS but is ``None`` is also treated as absent: optional
    per-column params (``root_depth``/``theta_wp``/``theta_fc``) are declared on
    ``CanopyLandParams`` with a ``None`` default, so a params object that does
    not carry them must still fall back to the scalar config value rather than
    propagating ``None`` into the arithmetic.
    """
    if lp is None:
        return fallback
    v = getattr(lp, name, fallback)
    return fallback if v is None else v


def solved_stress_magnitude(surface_out, response):
    """The land's solved surface stress magnitude [Pa] per column.

    The scheme's own ``rho*u*^2`` (``surface_out.tau_mag``) when it reports
    one -- the ``(tau_x, tau_y)`` vector can be shortened by a wind-speed
    floor in light wind -- else the vector length.  Non-finite stays NaN, so a
    failed solve cannot pass as a calm one.  sqrt guarded so a zero vector
    has a finite derivative.
    """
    mag = getattr(surface_out, "tau_mag", None)
    if mag is not None:
        return jnp.asarray(mag).reshape(response.tau_x.shape)
    t2 = response.tau_x ** 2 + response.tau_y ** 2
    return jnp.where(t2 > 0.0, jnp.sqrt(jnp.where(t2 > 0.0, t2, 1.0)),
                     jnp.where(jnp.isfinite(t2), 0.0, jnp.nan))


def static_land_roughness(land_params, config, ncol):
    """Momentum roughness z0m and displacement height d [m] of each column from
    its STATIC parameters, through the same function and defaults its surface
    scheme uses (two-leaf: ``canopy.stability.compute_aerodynamics`` on the
    prescribed LAI / hc / rz0m / rd; SimpleSEB: its per-column z0, d = 0).

    Used where no solved land state may be trusted (the first host step after a
    start or restart, before any land step has succeeded for a column): it never
    depends on a solve.  The prognostic LAI of a carbon-coupled canopy is NOT
    used here, only the prescribed one.
    """
    if isinstance(config.surface_scheme, TwoLeafCanopyConfig):
        return static_canopy_roughness(land_params, ncol)
    if isinstance(config.surface_scheme, SimpleSEBConfig):
        z0 = jnp.broadcast_to(
            jnp.asarray(_get(land_params, "z0", config.z0_land), dtype=float),
            (ncol,))
        return z0, jnp.zeros((ncol,), dtype=z0.dtype)
    raise ValueError(
        f"static_land_roughness: no static roughness for surface scheme "
        f"{type(config.surface_scheme).__name__}")


def resolve_plant_wilting_point(land_params, config):
    """The PLANT wilting point that drives root-zone transpiration and GPP.

    It is deliberately separate from the SOIL wilting point (deep-rooted
    vegetation extracts water below the soil-evaporation cutoff), and it is
    resolved in one place because the two callers -- the multilayer land step
    and the coupler's land-tile beta -- disagreed: the step fell straight back
    to the SCALAR ``config.theta_wp`` and so ignored a per-column
    ``theta_wp``.  Any calibration that varies the wilting point by plant
    functional type therefore reached soil evaporation and was silently inert
    in transpiration and GPP -- the two arms of the same column disagreeing
    about how dry the soil is.

    Order, most specific first: a per-column ``theta_wp_plant``, then a
    per-column ``theta_wp``, then ``config.theta_wp_plant``, then the scalar
    ``config.theta_wp``.  With none of them set this reproduces the
    single-wilting-point behaviour exactly.
    """
    scalar = (config.theta_wp_plant if config.theta_wp_plant is not None
              else config.theta_wp)
    return _get(land_params, "theta_wp_plant",
                _get(land_params, "theta_wp", scalar))


def plant_water_limits(land_params, config):
    """Soil water without use for the plants and enough for them, ``(wilting, enough)`` [m3/m3].

    Per column, or per column and layer with ``config.plant_water_limits = "suction"``."""
    if config.plant_water_limits == "suction":
        from legoesm.land.soil_texture import wilting_field_capacity_of
        return wilting_field_capacity_of(config.hydraulics)
    if config.plant_water_limits != "volumetric":
        raise ValueError(f"Unknown plant_water_limits {config.plant_water_limits!r}; "
                         "expected 'volumetric' or 'suction'.")
    return (resolve_plant_wilting_point(land_params, config),
            _get(land_params, "theta_fc", config.theta_fc))


def root_zone_moisture_stress(theta, beta_min, root_depth, theta_wp, theta_fc,
                              z_interface, ncol):
    """Root-zone soil-moisture evaporative efficiency ``beta_soil`` in
    ``[beta_min, 1]`` plus its per-layer pieces.

    Single source of the moisture-stress formula, shared by the land surface
    energy balance (:func:`_step_multilayer_land_impl`, pre- AND post-step) and
    the coupler's atmospheric land tile (via :func:`land_tile_beta_soil`) so
    BOTH throttle land evaporation by the IDENTICAL stress.  Previously the
    atmosphere re-derived the land surface humidity at ``beta = 1`` (a saturated
    swamp surface) while the land model throttled internally, giving a land
    latent flux ~10x too large (hfls ~775 W/m^2, Bowen ~0.04).

        beta_root  = clip((theta - theta_wp) / max(theta_fc - theta_wp, 1e-3), 0, 1)
        w_frac_rz  = clip(sum_layers(root_frac * beta_root), 0, 1)
        beta_soil  = beta_min + (1 - beta_min) * w_frac_rz

    ``root_frac`` is the exponential root density integrated over each layer
    between the ``z_interface`` depths and normalised over the column
    (:func:`~legoesm.land.soil_grid.exponential_root_fraction`).
    ``root_depth``/``theta_wp``/``theta_fc`` may be scalars (config) or
    per-column arrays (``LandSurfaceParams``); both are promoted to ``(ncol,)``.
    Returns ``(beta_soil, root_frac, beta_root, w_frac_rz)``.
    """
    def _to_ncol(v):
        arr = jnp.asarray(v)
        if arr.ndim == 0:
            return jnp.broadcast_to(arr, (ncol,))
        return arr

    root_depth_c = _to_ncol(root_depth)
    theta_wp_c   = _to_ncol(theta_wp)
    theta_fc_c   = _to_ncol(theta_fc)

    root_frac = exponential_root_fraction(z_interface, root_depth_c)
    # Delegate the moisture-stress arithmetic (beta_root, beta_soil, and the
    # audit-#6 theta_fc-theta_wp range floor) to the single kernel
    # root_zone_beta_soil so the formula lives in exactly one place; add
    # root_frac + w_frac_rz here for callers that need the per-layer pieces.
    beta_soil, beta_root = root_zone_beta_soil(
        theta, root_frac, theta_wp_c, theta_fc_c, beta_min, spatial=True)
    w_frac_rz = jnp.clip(jnp.sum(root_frac * beta_root, axis=-1), 0.0, 1.0)
    return beta_soil, root_frac, beta_root, w_frac_rz


def liquid_soil_water(theta, T_soil, config):
    """Soil water that evaporation, root uptake and the land-tile humidity can
    draw on: the unfrozen liquid share when soil freeze/thaw is on, else all of
    it.  Static Python branch on the config, so a run without freeze/thaw is
    bit-identical.  Ice stays in ``theta`` for Richards and the heat budget."""
    if not config.thermal.enable_freeze_thaw:
        return theta
    theta_liq, _ = liquid_water_content(T_soil, theta, config.thermal)
    return theta_liq


def land_tile_beta_soil(theta_soil, T_soil, config, land_params=None):
    """Root-zone ``beta_soil`` for the coupler's atmospheric land tile, resolved
    from the SAME ``config`` / ``land_params`` thresholds the land SEB uses.

    The coupler forms the land-tile effective surface humidity
    ``q_sfc = beta_soil * q_sat(T_land)`` (the alpha-method, matching
    ``simple_seb`` ``q_sfc = beta_effective * q_sat_sfc``) so the atmospheric
    land latent flux is throttled by soil moisture instead of running at the
    saturated-surface potential rate.  ``theta_soil`` / ``T_soil`` are the
    ``(ncol, n_layers)`` fields of the carried multilayer land state; frozen
    water is excluded via :func:`liquid_soil_water`.
    """
    grid = make_soil_grid(config.soil_grid)
    root_depth = _get(land_params, "root_depth", config.root_depth)
    # Plant wilting point (transpiration extraction) drives this root-zone
    # availability; falls back to the soil wilting point when unset.
    theta_wp, theta_fc = plant_water_limits(land_params, config)
    beta_soil, _, _, _ = root_zone_moisture_stress(
        liquid_soil_water(theta_soil, T_soil, config),
        config.beta_min, root_depth, theta_wp, theta_fc,
        grid.z_interface, theta_soil.shape[0])
    return beta_soil


def step_multilayer_land_with_diagnostics(
    state: MultiLayerLandState,
    forcing: AtmToSurface,
    config: MultiLayerLandConfig,
    U_min: float,
    dt: float,
    lat: jnp.ndarray | None = None,
    carbon_state: CarbonState | None = None,
    doy: float = 0.0,
    land_params=None,
    clm_ml_grid_info=None,
    clm_ml_pft_per_col=None,
    clm_ml_vcmaxpft_jax=None,
    clm_ml_g1_medlyn_jax=None,
    soil_frozen_fraction: jnp.ndarray | None = None,
    burning=None,
):
    """Like :func:`step_multilayer_land` but also returns the ``SurfaceFluxOutput``.

    The 4th element is the surface scheme's ``SurfaceFluxOutput`` with all
    scheme-specific diagnostic fields populated (``Tf_Sun``, ``Tf_Sh``,
    ``gs_Sun``, ``n_iters``, ``f_veg`` for the canopy scheme; the common
    flux / radiation / state fields for both schemes).  Intended for
    offline diagnostic runs — no performance cost beyond the extra pytree
    allocation.

    ``burning`` (:class:`legoesm.land.carbon.fire.Burning`) is the step's burned
    area, given exactly when ``config.carbon.fire`` is.
    """
    return _step_multilayer_land_impl(
        state, forcing, config, U_min, dt,
        lat=lat, carbon_state=carbon_state, doy=doy, land_params=land_params,
        clm_ml_grid_info=clm_ml_grid_info,
        clm_ml_pft_per_col=clm_ml_pft_per_col,
        clm_ml_vcmaxpft_jax=clm_ml_vcmaxpft_jax,
        clm_ml_g1_medlyn_jax=clm_ml_g1_medlyn_jax,
        soil_frozen_fraction=soil_frozen_fraction, burning=burning)


def root_zone_beta_soil(
    theta: jnp.ndarray,
    root_frac: jnp.ndarray,
    theta_wp,
    theta_fc,
    beta_min: float,
    spatial: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Root-zone soil-moisture stress: ``(beta_soil, beta_root)``.

    Single source of truth for the moisture-stress factor used both at the
    start of a step (from the incoming ``theta``) and at the end (from the
    Richards-updated ``theta_new``); the carbon-equilibrium validator reuses
    it so the diagnostic GPP sees exactly the model's beta_soil (no
    re-derived numerics).

    Parameters
    ----------
    theta : (ncol, n_layers) volumetric water content [m3/m3].
    root_frac : root-density weights summing to 1 along the layer axis;
        shape (n_layers,) (scalar params) or (ncol, n_layers) (spatial).
    theta_wp, theta_fc : wilting-point / field-capacity water content
        [m3/m3]; scalar when ``spatial`` is False, else (ncol,) or (ncol, n_layers).
    beta_min : floor on availability [-].
    spatial : True when ``theta_wp``/``theta_fc`` are per-column arrays.

    Returns
    -------
    beta_soil : (ncol,) root-zone-weighted availability in [beta_min, 1],
        used for stomatal / GPP moisture stress.
    beta_root : (ncol, n_layers) per-layer stress in [0, 1], reused for the
        root-water-uptake sink partition.

    Notes
    -----
    The field-capacity minus wilting-point range is floored at 1e-3 m3/m3
    (~1 % of theta_sat) so even a pathological PFT lookup with
    ``theta_fc <= theta_wp`` cannot blow ``beta_root`` up: the denominator
    would otherwise go near-zero on the same scale as theta itself.  Audit
    finding #6.
    """
    if spatial:
        theta_wp, theta_fc = (v if v.ndim == 2 else v[:, None] for v in (theta_wp, theta_fc))
        denom = jnp.maximum(
            theta_fc - theta_wp, 1e-3,  # coeff-ok: theta-range divide-safety floor
        )
        beta_root = jnp.clip((theta - theta_wp) / denom, 0.0, 1.0)
    else:
        denom = jnp.maximum(theta_fc - theta_wp, 1e-3)  # coeff-ok: theta-range divide-safety floor
        beta_root = jnp.clip((theta - theta_wp) / denom, 0.0, 1.0)
    # Root-zone weighted beta: integrates moisture stress across layers
    # weighted by root density, so a dry top with wet deeper layers still
    # permits transpiration.  Numpy broadcasting handles both ``root_frac``
    # shapes uniformly, no per-branch reduction needed.
    w_frac_rz = jnp.clip(jnp.sum(root_frac * beta_root, axis=-1), 0.0, 1.0)
    beta_soil = beta_min + (1.0 - beta_min) * w_frac_rz
    return beta_soil, beta_root


def step_multilayer_land(
    state: MultiLayerLandState,
    forcing: AtmToSurface,
    config: MultiLayerLandConfig,
    U_min: float,
    dt: float,
    lat: jnp.ndarray | None = None,
    carbon_state: CarbonState | None = None,
    doy: float = 0.0,
    land_params=None,
    clm_ml_grid_info=None,
    clm_ml_pft_per_col=None,
    clm_ml_vcmaxpft_jax=None,
    clm_ml_g1_medlyn_jax=None,
    soil_frozen_fraction: jnp.ndarray | None = None,
) -> tuple[MultiLayerLandState, TileResponse, CarbonState | None]:
    """Step the multi-layer land model forward by ``dt`` seconds.

    Dispatches between ``SimpleSEBConfig`` and ``TwoLeafCanopyConfig``
    surface schemes via ``isinstance(config.surface_scheme, ...)``.  The
    post-flux pipeline (snow, Richards, soil thermal, carbon, TileResponse)
    is shared between both branches.  Returns a 3-tuple; use
    :func:`step_multilayer_land_with_diagnostics` to also receive the raw
    ``SurfaceFluxOutput`` for diagnostic inspection.

    ``clm_ml_grid_info`` threads a concrete CLM-ML ``GridInfo`` to the canopy
    interface for multi-step differentiable rollouts;
    ``clm_ml_vcmaxpft_jax`` / ``clm_ml_g1_medlyn_jax`` thread the optional
    trainable per-PFT Vcmax25 / Medlyn-g1 overrides (see
    :func:`_step_multilayer_land_impl`); all ``None`` for forward-only /
    non-CLM-ML.
    """
    new_state, response, carbon_new, _surface_out = _step_multilayer_land_impl(
        state, forcing, config, U_min, dt,
        lat=lat, carbon_state=carbon_state, doy=doy, land_params=land_params,
        clm_ml_grid_info=clm_ml_grid_info,
        clm_ml_pft_per_col=clm_ml_pft_per_col,
        clm_ml_vcmaxpft_jax=clm_ml_vcmaxpft_jax,
        clm_ml_g1_medlyn_jax=clm_ml_g1_medlyn_jax,
        soil_frozen_fraction=soil_frozen_fraction)
    return new_state, response, carbon_new


def _partition_latent_root_top(soil_evap, has_snow, f_veg, le_canopy, le_soil):
    """Split the water-limited L_v evaporation stream (mass rate, kg/m^2/s) into a
    TOP-boundary (bare-soil) part and a ROOT-ZONE (transpiration) part.

    Transpiration is drawn from the root zone; below-canopy soil evaporation leaves
    the top-soil boundary.  When the canopy scheme reports its ACTUAL split
    (``le_canopy`` = transpiration, ``le_soil`` = soil evaporation, both W/m^2, not
    None — the two-leaf canopy AND the CLM-ML multilayer canopy both do), the
    transpiration fraction of the net stream is ``le_canopy / (le_canopy + le_soil)``.
    The prior code always used the root-zone-wetness heuristic ``f_veg``, which
    MIS-SOURCED transpiration whenever ``f_veg`` differed from the true transpiration
    share — e.g. a deciduous canopy transpiring hard over a drying surface (small
    ``f_veg``) had its transpiration wrongly charged to bare-soil top-layer water
    (codex 2026-07-20).

    Mixed signs: the NET stream comes from the evaporating component alone
    (transpiration over soil dew: roots; soil evaporation under leaf dew: top
    boundary).  An approximation of the storage-free canopy: 20 up from the leaves and
    10 down onto the soil draws 10 from the roots, not 20 from the roots with 10 added
    on top; the net is exact, the exchange between the layers is missing.

    The split has no jump at any value of the two fluxes.  The budget needs that: one
    of them is often zero up to rounding (the leaf flux when it is all wet-leaf
    evaporation, the snow-free ground's when snow covers everything), and one compiled
    step can evaluate the split more than once with different rounding.  With the former
    jump to ``f_veg`` there (until 2026-12-28) the solver and the reported flux could
    take different sides: up to 3e-3 kg/m2 per half hour left the soil without reaching
    the air (offline land on CPU).  SimpleSEB and any scheme reporting no split use
    ``f_veg``.

    Over snow the stream is pure canopy transpiration (the ground component already
    sublimated from the pack upstream), so it is drawn ENTIRELY from the root zone
    (``transp_frac = 1``).  Net dew (``soil_evap < 0``) routes entirely to the top
    boundary (transpiration sink = 0).

    CONSERVATION-NEUTRAL: ``evap_bare + evap_transp == soil_evap`` (to floating-point
    rounding — the two fractions sum to 1), so only the SPLIT changes, never the
    total withdrawal.
    """
    if le_canopy is not None and le_soil is not None:
        _up_canopy = jnp.maximum(le_canopy, 0.0)
        transp_frac_veg = _up_canopy / jnp.maximum(
            _up_canopy + jnp.maximum(le_soil, 0.0), 1e-12)
    else:
        transp_frac_veg = f_veg
    transp_frac = jnp.where(has_snow, 1.0, transp_frac_veg)
    is_dew = soil_evap < 0.0
    evap_bare = jnp.where(is_dew, soil_evap, soil_evap * (1.0 - transp_frac))
    evap_transp = jnp.where(is_dew, 0.0, soil_evap * transp_frac)
    return evap_bare, evap_transp


def _canopy_exposed_vai(lp, lai, swe, config, by_type=False, depth=None):
    """CLM5 exposed plant area ``elai + esai`` over the bulk snow ``swe`` (the
    burial the canopy snow masking applies).  With ``lp.tiles`` the area mean over
    the plant types, or ``by_type`` each one's, (ncol, n), in place of ``lai``.
    ``depth`` [m]: the layered pack's thickness; None = the bulk density's."""
    share, elai, esai, _ = _plants_above_snow(lp, lai, swe, config, depth)
    return elai + esai if by_type else jnp.sum(share * (elai + esai), axis=1)


def _depth_over_cover(swe, config, thickness=None):
    """Depth [m] of the snow ``swe`` over the ground it covers (CLM5 ``snow_depth``);
    ``thickness``: the layered pack's, spread over the whole ground, None = the bulk
    density's.  The burial sees the PHYSICAL cover: the calibrated per-PFT
    ``snow_cover_scale`` is a brightness correction (user 2026-10-03)."""
    cover = snow_cover_fraction(swe, config.land_albedo)
    thickness = swe / constants.rho_snow_land if thickness is None else thickness
    onset = config.land_albedo.burial_onset_cover
    if onset == 0.0:
        return jnp.where(cover > 0.0, thickness / jnp.where(cover > 0.0, cover, 1.0), 0.0)
    return thickness / smooth_max_c1(cover, onset, onset)


def _plants_above_snow(lp, lai, swe, config, depth=None):
    """The canopy's plant types as they stand above the snow ``swe`` (CLM5 burial):
    ``(share, elai, esai, kind)``, ``(ncol, n)`` each; without ``lp.tiles`` the one
    dominant type with leaf area ``lai``.  ``depth`` as in :func:`_canopy_exposed_vai`,
    spread over the whole ground."""
    depth = _depth_over_cover(swe, config, depth)[:, None]
    share, p = ((jnp.ones_like(depth), lp._replace(LAI=lai)) if lp.tiles is None
                else lp.tiles)
    each = lambda x: x if jnp.ndim(x) == 2 else jnp.broadcast_to(x, swe.shape)[:, None]
    leaves, stems, top, bottom, kind = map(each, (p.LAI, p.SAI_dom, p.hc, p.hbot_dom, p.pft_dom))
    return (share, *clm5_exposed_area(leaves, stems, top, bottom, kind, depth), kind)


def _diffuse_share(forcing, band):
    """This step's diffuse share of a band's light, from the SAME Erbs split the canopy
    RT absorbs with; 1 without light."""
    par_dir, par_dif, nir_dir, nir_dif, _ = split_sw_components(
        forcing.sw_down, forcing.cos_zenith)
    s_dir, s_dif = (par_dir, par_dif) if band == 0 else (nir_dir, nir_dif)
    tot = s_dir + s_dif
    return jnp.where(tot > 0.0, s_dif / jnp.where(tot > 0.0, tot, 1.0), 1.0)


def _snowy_canopy_share(snocan, lp, lai, swe, config, depth):
    """Share of the plants above the snow that intercepted snow whitens (CLM5 ON_RAD)."""
    return 0.0 if snocan is None else canopy_snow_fraction(
        snocan, _canopy_exposed_vai(lp, lai, swe, config, depth=depth),
        _canopy_snow_params(config), config.canopy_snow)


def _pack_albedo(pack, lp, forcing, config, *, layers=False):
    """``(ncol, band, light)`` brightness of the snow layers over the soil of ``lp``; None
    where the snow's brightness follows its age.  ``layers``: with what each layer absorbs."""
    if config.snow_scheme != "layered" or config.snow_column.albedo == "age":
        return None
    if pack.radius is None:
        raise ValueError("snow_column.albedo='snicar' needs the grains of the snow layers in the "
                         "state; build it with init_multilayer_land_state or seed_snow_layers")
    return snow_albedo_by_band(pack, forcing.cos_zenith, jnp.stack([lp.ALB_VIS, lp.ALB_NIR], axis=-1),
                               config.snow_column, layers=layers)


def _snowy_ground(snow, snow_age, by_band, lat, config):
    """``(a, band, f_dif) -> brightness`` of soil of brightness ``a`` with its snow, in one
    band, for light of which ``f_dif`` is diffuse.  ``by_band``: :func:`_pack_albedo`; the
    snow then covers its physical part of the ground (``snow_cover_scale`` belongs to the
    brightness by age)."""
    if by_band is None:
        return lambda a, band, f_dif: compute_land_albedo(
            lat, snow, snow_age, config.land_albedo, base_albedo=jnp.broadcast_to(a, snow.shape))
    cover = snow_cover_fraction(snow, config.land_albedo)
    return lambda a, band, f_dif: a + cover * (
        (1.0 - f_dif) * by_band[:, band, 0] + f_dif * by_band[:, band, 1] - a)


def _ground_albedo(a, band, snowy_fn, lp, config, forcing, f_dif, T_soil, z_interface):
    """Albedo of the ground under the plants in one band: snow on the soil's ``a``; with
    ``albedo_by_band`` ice sheets take their own, from ``T_soil`` (ncol, layer) at depth."""
    ground = snowy_fn(a, band, f_dif)
    if not config.albedo_by_band:
        return ground
    deep = T_soil[:, jnp.argmax(z_interface[1:] > _ICE_SHEET_ALBEDO_DEPTH_M)]
    return jnp.where(lp.ice_sheet > 0.0, ice_sheet_band_albedo(
        band, jnp.clip(forcing.cos_zenith, 0.0, 1.0), deep, f_dif), ground)


def _pack_depth(state, config):
    """Thickness [m] of a state's layered pack; None for the bulk pack."""
    return pack_thickness(_state_pack(state)) if config.snow_scheme == "layered" else None


def _state_pack(state):
    """The state's snow layers as a :class:`SnowColumnState`."""
    if state.snow_T_layers is None:
        raise ValueError(
            "snow_scheme='layered' needs the snow-layer state; build the state "
            "with init_multilayer_land_state(config=...) or seed_snow_layers().")
    return SnowColumnState(swe_ice=state.snow_ice_layers, swe_liq=state.snow_liq_layers,
                           T=state.snow_T_layers, density=state.snow_rho_layers,
                           radius=state.snow_radius_layers, soot=state.snow_soot_layers,
                           dust=state.snow_dust_layers)


def _canopy_snow_params(config):
    """The canopy-water constants the canopy snow store reads: the liquid
    interception's when it is on, else CLM5.0's (``CLM5_CANOPY_WATER``) with the
    smoothing widths of the canopy snow (0 there = CLM5's hard form here too)."""
    if config.interception is not None:
        return config.interception
    return canopy_snow_water_params(config.canopy_snow)


def _canopy_masked_band(snowy_fn, lp, LAI_override, swe, config, band, forcing,
                        snocan=None, T_soil=None, z_interface=None, f_dif=None,
                        depth=None):
    """``a -> column albedo`` of one band with the canopy hiding the snow
    (``config.canopy_snow_masking``): wraps the unmasked ``snowy_fn`` (:func:`_snowy_ground`)
    in :func:`canopy_masked_snow_albedo`, with the LAI the
    canopy fluxes use, buried by :func:`_depth_over_cover`.  ``f_dif``: the diffuse share of
    the light, instead of this step's.  With ``albedo_by_band`` ice sheets take
    their own snow albedo, from ``T_soil`` (ncol, layer) at depth."""
    if lp.SAI_dom is None or lp.hbot_dom is None or lp.pft_dom is None:
        raise ValueError(
            "canopy_snow_masking needs per-column SAI_dom, hbot_dom and pft_dom in the "
            "canopy parameters (build_canopy_params / the per-step updater set "
            "them); these parameters carry none")
    lai = lp.LAI if LAI_override is None else LAI_override
    f_dif = (_diffuse_share(forcing, band) if f_dif is None
             else jnp.full_like(forcing.sw_down, f_dif))
    fcansno = _snowy_canopy_share(snocan, lp, lai, swe, config, depth)
    depth = _depth_over_cover(swe, config, depth)
    if config.canopy_two_stream_albedo:
        if lp.plant_types is None or LAI_override is not None:
            raise ValueError(
                "canopy_two_stream_albedo needs every plant type of the column "
                "(CanopyLandParams.plant_types, make_step_land_params_updater("
                "plant_types=True)) with prescribed leaf area")
        share, lai_p, sai_p, top_p, bot_p = jnp.moveaxis(lp.plant_types, -1, 0)
        kinds = jnp.arange(share.shape[1])
        col = lambda x: jnp.broadcast_to(x, swe.shape)[:, None]

        def mixed(a):
            # Area mean of the types over one ground; written around the ground so
            # that it is exact where no plant shows.
            ground = _ground_albedo(a, band, snowy_fn, lp, config, forcing, f_dif,
                                    T_soil, z_interface)
            return ground + jnp.sum(share * (canopy_column_albedo(
                col(ground), band, lai_p, sai_p, top_p, bot_p, kinds, col(depth), col(forcing.cos_zenith), col(f_dif), col(fcansno))
                - col(ground)), axis=1)
        return mixed
    return lambda a: canopy_masked_snow_albedo(
        a, snowy_fn(a, band, f_dif), band, jnp.broadcast_to(lai, swe.shape), lp.SAI_dom, lp.hc,
        lp.hbot_dom, lp.pft_dom, depth, forcing.cos_zenith, f_dif,
        fcansno=fcansno)


# --- CLM5's split of rain and snow (CESM 2.1 namelist precip_repartition_*) ---
_ALL_SNOW_C = 0.0            # the lowest air at which everything falls as snow [degC]
_ALL_SNOW_ICE_SHEET_C = -2.0
_RAIN_RAMP_K = 2.0           # warmer than that by this much: everything is rain


def resort_precipitation(forcing, config):
    """``(forcing, heat)`` with rain and snow sorted again by the temperature of the lowest
    air, as CLM5 does (atm2lndMod.F90 partition_precip): all snow up to 0 degC, all rain from
    2 degC, linear between (ice sheets, ``thermal.firn_ground``: -2 to 0 degC).

    The sum stays.  ``heat`` [W/m2, positive up] is the heat of fusion of what changed: rain
    that becomes snow gives it to the air, snow that becomes rain takes it, so that air and
    land together keep their energy.  The heat that snow colder or rain warmer than 0 degC
    carries is booked as for precipitation the air delivers in that form (the change: up to
    0.017 W/m2 in any latitude belt over 1979).  KNOWN DIFFERENCE: the corners of the ramp
    are rounded (``rain_snow_split_width`` w of the ramp: at most w/8 of the precipitation,
    there)."""
    if config.rain_snow_split == "air":
        return forcing, None
    if config.rain_snow_split != "clm5":
        raise ValueError(f"Unknown MultiLayerLandConfig.rain_snow_split "
                         f"{config.rain_snow_split!r}; expected 'air' or 'clm5'.")
    ice_sheet = config.thermal.firn_ground
    all_snow = constants.T_freeze + (_ALL_SNOW_C if ice_sheet is None else jnp.where(
        ice_sheet, _ALL_SNOW_ICE_SHEET_C, _ALL_SNOW_C))
    width = config.rain_snow_split_width
    rain = smooth_max_c1(smooth_min_c1(
        (forcing.T_lowest - all_snow) / _RAIN_RAMP_K, 1.0, width), 0.0, width)
    snow = forcing.precip_total * (1.0 - rain)
    heat = latent_heat_fusion(constants.T_freeze) * (snow - forcing.precip_snow)
    return forcing._replace(precip_snow=snow), heat


def _step_multilayer_land_impl(
    state: MultiLayerLandState,
    forcing: AtmToSurface,
    config: MultiLayerLandConfig,
    U_min: float,
    dt: float,
    lat: jnp.ndarray | None = None,
    carbon_state: CarbonState | None = None,
    doy: float = 0.0,
    land_params=None,
    clm_ml_grid_info=None,
    clm_ml_pft_per_col=None,
    clm_ml_vcmaxpft_jax=None,
    clm_ml_g1_medlyn_jax=None,
    soil_frozen_fraction: jnp.ndarray | None = None,
    burning=None,
):
    """Internal 4-tuple (new_state, TileResponse, carbon, SurfaceFluxOutput).

    Kept non-public so the two public entry points (``step_multilayer_land``
    and ``step_multilayer_land_with_diagnostics``) can return different
    arities without branching inside the tight-loop code.

    ``clm_ml_grid_info`` (concrete ``GridInfo``) is forwarded to the CLM-ML
    canopy interface for a MULTI-STEP differentiable rollout — extract it once
    from a warm-start state with
    ``legoesm.land.canopy.clm_ml_interface.extract_clm_ml_grid_info`` and close
    over it before the ``jax.grad`` scan, so the traced carried state is never
    ``int()``-ed.  ``clm_ml_vcmaxpft_jax`` / ``clm_ml_g1_medlyn_jax`` are the
    optional TRAINABLE per-PFT Vcmax25 / Medlyn-g1 overrides (traced leaves
    injected from the loss), forwarded so gradients w.r.t. these canopy
    parameters flow through the standard land rollout.  All three are ignored by
    the non-CLM-ML schemes and by forward-only runs.
    """
    lp = scale_leaf_traits(land_params, config)
    forcing, _resorted_heat = resort_precipitation(forcing, config)
    T_soil = state.T_soil        # (ncol, n_layers)
    psi = state.psi_soil         # (ncol, n_layers)
    theta = state.theta_soil     # (ncol, n_layers)
    # Water that evaporation and root uptake can draw on (#1815): liquid only
    # when soil freeze/thaw is on.  Richards, infiltration and the heat budget
    # keep total water (ice fills pores; its conductivity impedance is in
    # Richards).  psi_avail is the suction of that liquid on the same curve.
    theta_avail = liquid_soil_water(theta, T_soil, config)
    psi_avail = (psi_from_theta(theta_avail, config.hydraulics)
                 if config.thermal.enable_freeze_thaw else psi)
    snow = state.snow_depth      # (ncol,)
    snow_age = state.snow_age    # (ncol,)

    grid = make_soil_grid(config.soil_grid)

    # The column's largest plant types, each with its own canopy over the one soil.
    _n_types = (config.surface_scheme.n_plant_types
                if isinstance(config.surface_scheme, TwoLeafCanopyConfig) else 1)
    _tiles = getattr(lp, "tiles", None)
    if (1 if _tiles is None else _tiles.share.shape[1]) != _n_types:
        raise ValueError(
            f"CanopyConfig.n_plant_types={_n_types} needs that many types in "
            "CanopyLandParams.tiles (make_step_land_params_updater(plant_types=True)), got "
            f"{None if _tiles is None else _tiles.share.shape[1]}")

    # Spatially-varying surface parameters (or config scalar fallbacks).
    _albedo_base = _get(lp, "albedo_veg", config.albedo_land)   # snow-free veg/soil base
    # Dry-soil brightening (Oleson et al. 2013 / CLM): snow-free bare soil brightens
    # by up to ``soil_dry_albedo_boost`` as the top layer dries out, so a desert
    # (theta~0.05) is bright while moist tundra (theta~0.3) stays dark.  This term was
    # dropped in the main land-refactor merge; re-wire it onto the per-cell base albedo
    # BEFORE the surface scheme / snow feedback so the SEB, the banded ``_base`` (line
    # ~372/599) and ``compute_land_albedo`` all see the brightened desert soil.  Uses the
    # START-of-step top-layer moisture here (this base drives the pre-step SEB fluxes);
    # the post-step reported albedo (coupler hand-off) re-brightens with END-of-step
    # moisture below for state consistency.
    albedo_land = _albedo_base + dry_soil_brightening(theta[:, 0], config.land_albedo)
    emissivity = _get(lp, "emissivity", config.emissivity_land)
    z0 = _get(lp, "z0", config.z0_land)

    # Spatially-varying root zone params.
    root_depth = _get(lp, "root_depth", config.root_depth)
    theta_wp = _get(lp, "theta_wp", config.theta_wp)          # SOIL wilting point
    # PLANT wilting point drives the ROOT-ZONE transpiration / GPP stress and is
    # kept SEPARATE from the soil wilting point: deep-rooted vegetation extracts
    # water below the soil-evaporation cutoff.  Falls back to ``theta_wp`` (per-
    # column params first, then config) so an unset plant wp reproduces the
    # single-wilting-point behaviour exactly.
    theta_wp_plant, theta_fc = plant_water_limits(lp, config)

    # Start-of-step skin temperature = top soil layer, or -- with the snow
    # thermal node on -- the snow-cover blend of the snow-surface node and the
    # top soil (the top soil wherever there is no snow).
    _snow_node = bool(config.thermal.snow_insulation)
    # Ice sheets whose ground stands for snow and firn: the snow on them takes no part
    # in the heat conduction (one temperature for ten tonnes of snow per m2 would hold
    # their surface still: daily range 1.0 K, CLM5 7.1 K).  They keep the heat-free
    # pack, melted by the surface flux.
    _firn = config.thermal.firn_ground
    _firn = jnp.zeros_like(snow, bool) if _firn is None else _firn

    def _on_node(x):
        return jnp.where(_firn, 0.0, x)

    if _snow_node:
        if state.T_snow is None:
            raise ValueError(
                "config.thermal.snow_insulation is on but state.T_snow is None; "
                "initialise the state with init_multilayer_land_state(config=...) "
                "or init_snow_temperature(state) on a restart without it.")
        if (config.elev_bands is not None
                or not isinstance(config.surface_scheme,
                                  (TwoLeafCanopyConfig, SimpleSEBConfig))
                or isinstance(config.surface_scheme, CLMMLCanopyConfig)):
            raise ValueError(
                "config.thermal.snow_insulation (one-layer snow thermal node) is "
                "supported only with the two-leaf canopy or SimpleSEB surface "
                "scheme and no elevation-band snow.")
        if config.snow_scheme != "bulk":
            raise ValueError(
                "config.thermal.snow_insulation is the one-layer thermal node of "
                "the BULK snowpack; snow_scheme="
                f"{config.snow_scheme!r} carries its own snow heat.")
        # Node heat above freezing melts snow BEFORE the step (phase
        # re-partition at fixed enthalpy, CLM5 unlayered-snow analogue,
        # SoilTemperatureMod.F90:1307-1320): the pack is left at T_freeze, the
        # meltwater infiltrates this step, and heat beyond what melts the whole
        # pack passes to the soil through the final solve.
        _, T_snow0, _store_melt, _store_heat = melt_snow_node_excess(
            _on_node(snow), state.T_snow)
        snow = snow - _store_melt
        # A pack melted away entirely leaves the skin to the top soil.
        T_snow0 = jnp.where(_on_node(snow) > 0.0, T_snow0, T_soil[:, 0])
        # PHYSICAL snow cover (unscaled, as the layered pack): the node covers
        # f of the cell; the surface sees the cover-blended skin.  Whole-cell
        # cover of a trace pack pinned the canopy's ground at T_freeze and
        # overheated the soil (snow-node runaway, 2026-10).  As the layered
        # pack, the cover counts this step's snowfall (no elevation bands on
        # this branch, so the snowfall is the forcing's).
        f_snow = snow_cover_fraction(
            jnp.maximum(snow, 0.0) + forcing.precip_snow * dt, config.land_albedo)
        T_surface = _node_skin(T_snow0, T_soil[:, 0], _on_node(f_snow), config.thermal)
    else:
        T_surface = T_soil[:, 0]
    ncol = T_surface.shape[0]

    # --- Sub-grid elevation-band snow (opt-in gaps 1,2,4) ---
    # Re-partition the cell precipitation phase PER elevation band (lapse-downscaled
    # air T), so a warm cell whose high sub-grid fractions sit below freezing still
    # accumulates snow there.  The cell-level snow logic below then runs on the
    # area-weighted band aggregates; ``band_net_radiation`` (below) replaces the
    # cell-mean radiation in ``G_surface`` with the banded per-band balance.
    bands = config.elev_bands
    if forcing.sw_net is not None and isinstance(
            config.surface_scheme, CLMMLCanopyConfig):
        raise ValueError(
            "forcing.sw_net (the sunlight the radiation solve delivered) is not "
            "taken by the CLM-ML canopy, whose albedo comes out of its own light "
            "solution; it would be silently ignored")
    if config.canopy_snow_masking and (
            bands is not None
            or not isinstance(config.surface_scheme, TwoLeafCanopyConfig)
            or not config.snow_albedo_feedback or lat is None
            or land_params is None):
        raise ValueError(
            "canopy_snow_masking is implemented only for the two-leaf canopy with "
            "snow_albedo_feedback on, a latitude field, canopy land_params and no "
            "elevation bands; anywhere else it would be silently inert")
    if config.snow_column.albedo != "age" and not (
            config.snow_scheme == "layered" and config.canopy_snow_masking):
        raise ValueError(
            f"snow_column.albedo={config.snow_column.albedo!r} is supported for the "
            "layered snowpack under the two-leaf canopy only: it needs "
            "snow_scheme='layered' and canopy_snow_masking")
    if config.canopy_two_stream_albedo and not config.canopy_snow_masking:
        raise ValueError(
            "canopy_two_stream_albedo is the whole-column form of "
            "canopy_snow_masking and needs it on; alone it would be silently inert")
    if (isinstance(config.surface_scheme, TwoLeafCanopyConfig)
            and config.surface_scheme.sw_scheme == "clm5" and not config.canopy_two_stream_albedo):
        raise ValueError("sw_scheme='clm5' divides the light the two-stream albedo leaves: it "
                         "needs canopy_two_stream_albedo=True")
    if config.albedo_by_band and not config.canopy_two_stream_albedo:
        raise ValueError(
            "albedo_by_band exports the bands of canopy_two_stream_albedo and needs "
            "it on; alone it would be silently inert")
    if config.ground_exchange not in ("sellers", "clm5"):
        raise ValueError(
            f"Unknown MultiLayerLandConfig.ground_exchange {config.ground_exchange!r}; "
            "expected 'sellers' or 'clm5'.")
    if config.ground_exchange == "clm5" and (
            not isinstance(config.surface_scheme, TwoLeafCanopyConfig)
            or any(getattr(land_params, k, None) is None
                   for k in ("LAI", "SAI_dom", "hc", "hbot_dom", "pft_dom"))):
        raise ValueError(
            "ground_exchange='clm5' is implemented only for the two-leaf canopy with "
            "land_params that carry leaf and stem area, canopy heights and plant type; "
            "anywhere else it would be silently inert")
    if config.surface_water_scheme not in ("pond", "clm5"):
        raise ValueError(
            f"Unknown MultiLayerLandConfig.surface_water_scheme {config.surface_water_scheme!r}; "
            "expected 'pond' or 'clm5'.")
    _water_store = config.surface_water_scheme == "clm5"
    if _water_store and (
            not config.thermal.enable_freeze_thaw or config.snow_scheme != "layered"
            or config.ground_exchange != "clm5" or state.surface_water is None
            or any(getattr(land_params, k, None) is None
                   for k in ("saturated_area", "topographic_slope_deg"))):
        raise ValueError(
            "surface_water_scheme='clm5' needs soil freeze/thaw, the layered snowpack (which "
            "takes the water that freezes), ground_exchange='clm5' (whose humidity counts the "
            "wet part), a state that carries surface_water and land_params with saturated_area "
            "and topographic_slope_deg")
    _canopy_snow_on = config.canopy_snow is not None
    if _canopy_snow_on and (
            not config.canopy_snow_masking or state.W_canopy_snow is None):
        # Canopy snow feeds the albedo through the masking (fcansno) and reads
        # its exposed plant area; its store is heat-free (over the snow thermal
        # node the final solve returns the cold content it would bring).
        raise ValueError(
            "canopy_snow needs canopy_snow_masking on and a state carrying W_canopy_snow "
            "(init_multilayer_land_state(config=...) / restart)")
    if _canopy_snow_on:
        validate_canopy_snow_config(config.canopy_snow)
    if config.interception is not None:
        validate_interception_config(config.interception)
    if bands is not None:
        if isinstance(config.surface_scheme,
                      (TwoLeafCanopyConfig, CLMMLCanopyConfig)):
            # The banded radiation replaces the surface scheme's radiation/G with a
            # BARE (no-canopy) per-band balance; mixing it with a canopy scheme's
            # radiative closure (two-leaf Kelvin RT, or CLM-ML's multilayer canopy
            # RT — both carry their own T_rad/lw_up) would be inconsistent.  Reject
            # rather than silently apply incompatible closures.  Applies to BOTH
            # canopy schemes (the guard predates CLMMLCanopyConfig, which needs the
            # same treatment as TwoLeafCanopyConfig).
            raise ValueError(
                "config.elev_bands (sub-grid snow bands) is not supported with the "
                "TwoLeafCanopyConfig or CLMMLCanopyConfig surface scheme — the "
                "banded radiation would override the canopy radiative closure.  "
                "Use SimpleSEBConfig with bands.")
        if state.snow_bands is None:
            raise ValueError(
                "config.elev_bands is set but state.snow_bands is None; initialise "
                "the state with init_multilayer_land_state(config=...) so the banded "
                "SWE field exists.")
        ice_bands_in = (jnp.zeros_like(state.snow_bands) if state.ice_bands is None
                        else state.ice_bands)
        snowfall_bands = band_precip_snow(
            forcing.T_lowest, forcing.precip_total, forcing.precip_snow, bands)
        precip_snow_eff = jnp.mean(snowfall_bands, axis=-1)   # equal-area bands
    else:
        precip_snow_eff = forcing.precip_snow

    # --- Canopy snow, CLM5 ON_RAD (opt-in): intercept, shed, unload ---------
    # Mass: precip_snow_eff = snow_to_ground + d(W_canopy_snow)/dt exactly; the
    # store's sublimation is drawn after the surface solve (phase 2 below).
    # The rain partition keeps the forcing snowfall (only the solid phase is
    # intercepted here).
    snow_to_ground = precip_snow_eff
    _snocan_mid = None
    if _canopy_snow_on:
        _lai_cs = compute_prognostic_lai(carbon_state, config, config.surface_scheme)
        _lai_cs = land_params.LAI if _lai_cs is None else _lai_cs
        _vai_cs = _canopy_exposed_vai(land_params, _lai_cs, snow, config,
                                      depth=_pack_depth(state, config))
        _wind_cs = jnp.sqrt(jnp.maximum(
            forcing.u_lowest ** 2 + forcing.v_lowest ** 2, 1e-12))   # AD-safe at calm
        _snocan_mid, snow_to_ground = canopy_snow_step(
            state.W_canopy_snow, precip_snow_eff, forcing.T_lowest, _wind_cs,
            _vai_cs, dt, _canopy_snow_params(config), config.canopy_snow)

    # --- Layered snowpack (``snow_scheme == "layered"``, snow_column.py) ---
    # Snowfall enters the pack at the START of the step, the pack is remapped and
    # compacted, and the surface schemes see a skin temperature and a ground
    # emissivity blended by the PHYSICAL snow-covered fraction f (unscaled
    # snow_cover_fraction; only the albedo blend applies snow_cover_scale).
    # The pack and the soil are then solved as ONE implicit column (the canopy
    # Picard callback below and the final solve), with f*G entering the pack top
    # and (1-f)*G the soil top; the pack's thickness lies on the covered area.
    if config.snow_scheme not in ("bulk", "layered"):
        raise ValueError(
            f"Unknown MultiLayerLandConfig.snow_scheme {config.snow_scheme!r}; "
            "expected 'bulk' or 'layered'.")
    layered = config.snow_scheme == "layered"
    if layered:
        if bands is not None:
            raise ValueError(
                "snow_scheme='layered' is not supported with config.elev_bands "
                "(the banded snowpack is a separate bulk scheme).")
        if isinstance(config.surface_scheme, CLMMLCanopyConfig):
            raise ValueError(
                "snow_scheme='layered' is not supported with the CLM-ML canopy "
                "scheme (it runs its own soil/snow boundary).")
        scc = config.snow_column
        pack = _state_pack(state)
        # Enthalpy [J/m^2, relative to ice at T_freeze] carried INTO the pack by
        # mass this step (snowfall, frost, rain) minus that leaving it (sublimated
        # ice, drainage).  What the air pays of it moves to the sensible heat below;
        # the rest is the closure term reported as snow_advected_heat.
        _T_fresh = jnp.where(_firn, constants.T_freeze, forcing.T_lowest)   # heat-free there
        snow_advected_heat = (snow_to_ground * dt * constants.c_pi
                              * (jnp.minimum(_T_fresh, constants.T_freeze)
                                 - constants.T_freeze))
        # CLM5 fresh-snow density and wind-drift compaction use the lowest-level
        # wind speed (CTSM forc_wind), not the floored exchange wind below.
        _wind_air = jnp.sqrt(jnp.maximum(
            forcing.u_lowest ** 2 + forcing.v_lowest ** 2, 1e-12))   # AD-safe at calm
        pack = snow_add_mass(pack, snow_to_ground * dt, _T_fresh,
                             rho_fresh=new_snow_bulk_density(forcing.T_lowest, _wind_air))
        pack = snow_remap_compact(pack, dt, _wind_air, scc.top_layer_max_m)
        # Pack-top temperature the surface fluxes are evaluated at (the Robin
        # linearisation point; sublimation and rain modify the pack afterwards).
        T_pack_top_ref = pack.T[:, 0]
        # PHYSICAL snow cover (CTSM frac_sno): the unscaled cover fraction.  The
        # per-PFT snow_cover_scale is an albedo brightness calibration and stays
        # in the albedo blend only (user 2026-10-03 / 2026-10-06).
        f_snow = snow_cover_fraction(total_water(pack), config.land_albedo)
        f_pack = _on_node(f_snow)     # the cover that conducts
        T_surface = _snow_skin(pack, T_soil[:, 0], f_pack)

    # Smooth wind speed floor.
    wind_speed = jnp.sqrt(
        forcing.u_lowest ** 2 + forcing.v_lowest ** 2 + U_min ** 2)
    wind_dir_x = forcing.u_lowest / jnp.maximum(wind_speed, 1e-6)
    wind_dir_y = forcing.v_lowest / jnp.maximum(wind_speed, 1e-6)

    # --- Snow phase (iter-68 — consistent with simple_seb's flux calc) ---
    # Reuse the same warm-surface-snowfall gate as simple_seb.py so
    # downstream latent-mass partition (sublimation vs soil evap) is
    # consistent with the L_eff that produced the demand.  Ported from
    # main during the jianing/land ↔ main sync 2026-06-03.  Uses the banded
    # ``precip_snow_eff`` (== forcing.precip_snow when bands are off).
    # Evaluated BEFORE the surface solve: the canopy schemes charge the snow
    # weight of their ground latent flux at L_s(T_surface) inside the solve
    # (#1875) -- the bulk pack's binary gate, the layered pack's cover f.
    if _canopy_snow_on and _snow_node:
        # The node's cover counts only the snow that reaches the ground.
        f_snow = snow_cover_fraction(
            jnp.maximum(snow, 0.0) + snow_to_ground * dt, config.land_albedo)
        T_surface = _node_skin(T_snow0, T_soil[:, 0], _on_node(f_snow), config.thermal)
    fresh_snow_mass = snow_to_ground * dt
    has_existing_snow = snow > 1e-6
    has_surviving_fresh_snow = (
        (fresh_snow_mass > 1e-6) & (T_surface < constants.T_freeze)
    )
    has_snow = has_existing_snow | has_surviving_fresh_snow
    _partial_cover = layered or _snow_node     # snow weight = cover f, not binary
    _w_ground_snow = f_snow if _partial_cover else has_snow.astype(T_surface.dtype)
    # Temperature the latent heats are taken at (freezing: CLM5's constants).
    _T_latent = (jnp.full_like(T_surface, constants.T_freeze)
                 if getattr(config.surface_scheme, "constant_latent_heat", False) else T_surface)
    _L_s_T = latent_heat_sublimation(_T_latent)

    # --- Root distribution and per-layer moisture stress (shared) ---
    theta_r = config.hydraulics.theta_r

    # ``root_depth``, ``theta_wp``, ``theta_fc`` may be scalars (from the
    # config) or per-column arrays (from ``LandSurfaceParams``).  Handle
    # both by promoting to (ncol,) shape.
    def _to_ncol(v):
        arr = jnp.asarray(v)
        if arr.ndim == 0:
            return jnp.broadcast_to(arr, (ncol,))
        return arr

    root_depth_c = _to_ncol(root_depth)
    # Root-zone stress uses the PLANT wilting point (transpiration extraction
    # limit); the soil wilting point ``theta_wp`` is the soil-column reference.
    theta_wp_c   = _to_ncol(theta_wp_plant)
    theta_fc_c   = _to_ncol(theta_fc)

    root_frac = exponential_root_fraction(grid.z_interface, root_depth_c)

    # --- Moisture availability from root-zone water content ---
    # Root-zone moisture stress via the shared helper (single source of truth;
    # see root_zone_beta_soil for the audit-#6 / iter-65 theta_fc-theta_wp
    # range floor).  theta_wp_c / theta_fc_c are already promoted to (ncol,),
    # so use the spatial (per-column) path.  beta_root (per-layer) is reused
    # below for the root-water-uptake sink partition.  (#823 keeps this
    # root_zone_beta_soil path — numerically identical to main's canonical
    # root_zone_moisture_stress, which stays available for the coupler land
    # tile via land_tile_beta_soil — because the soil-C-spin-up + carbon audit
    # downstream reuse the inline root_frac / theta_wp_c / theta_fc_c / w_frac_rz.)
    beta_soil, beta_root = root_zone_beta_soil(
        theta_avail, root_frac, theta_wp_c, theta_fc_c, config.beta_min,
        spatial=True,
    )
    # Root-zone-integrated wetness (vegetation-cover proxy), reused downstream
    # for the transpiration/bare-soil evaporation partition (f_veg).  Same
    # reduction the helper applies internally for beta_soil.
    w_frac_rz = jnp.clip(jnp.sum(root_frac * beta_root, axis=-1), 0.0, 1.0)
    _hydraulics = getattr(config.surface_scheme, "plant_water_stress", "soil") == "hydraulics"
    if _hydraulics and _tiles is None:
        raise ValueError("plant_water_stress='hydraulics' needs land parameters with plant types "
                         "(CanopyLandParams.tiles)")
    _leaf_stress = None
    if _tiles is not None:
        # Every type's own roots and moisture thresholds in the column's one soil water.
        _lp_types = flat_plant_types(lp)
        _each = lambda v: jnp.broadcast_to(jnp.asarray(v), (ncol * _n_types,))
        _limits = ((jnp.repeat(v, _n_types, axis=0) for v in (theta_wp_c, theta_fc_c))
                   if config.plant_water_limits == "suction"           # the soil's, not the type's
                   else (_each(v) for v in plant_water_limits(_lp_types, config)))
        _root_types = exponential_root_fraction(
            grid.z_interface, _each(_get(_lp_types, "root_depth", config.root_depth)))
        _root_types = _root_types * root_zone_beta_soil(
            jnp.repeat(theta_avail, _n_types, axis=0), _root_types,
            *_limits, config.beta_min, spatial=True)[1]                    # (ncol * n, n_layers)
        if _hydraulics:
            # Suction and conductivity of the liquid water alone (CLM5 smp_l, hk_l); the suction
            # of the traces left in hard-frozen soil is bounded as there (smpmin).
            _soil_of = lambda v: jnp.repeat(v, _n_types, axis=0)  # noqa: E731
            _psi_liq = jnp.maximum(psi_from_theta(theta_avail, config.hydraulics),
                                   LOWEST_POTENTIAL_M)
            _K_liq = hydraulic_conductivity(_psi_liq, theta_avail, config.hydraulics)
            if config.thermal.enable_freeze_thaw:
                _K_liq = _K_liq * jnp.exp(soil_ice_log_impedance(T_soil, theta, config))
            _plant_kind = jnp.asarray(_lp_types.pft_dom).astype(jnp.int32).reshape(-1)
            _psi_types, _stem = _soil_of(_psi_liq), _each(_lp_types.SAI_dom)
            _traits = config.surface_scheme.plant_hydraulics
            _k_root = soil_to_root_conductance(
                _plant_kind, _each(_lp_types.LAI), _stem, _psi_types, _soil_of(_K_liq),
                grid.z_interface, _traits)
            _leaf_stress = lambda *leaves: leaf_stress(  # noqa: E731
                *leaves, _stem, _each(_lp_types.hc), _k_root, _psi_types, grid.z_node, _plant_kind,
                _traits)
        _w_types = jnp.clip(jnp.sum(_root_types, axis=-1), 0.0, 1.0)
        w_frac_rz = jnp.sum(_tiles.share * _w_types.reshape(ncol, _n_types), axis=1)

    # Top-layer effective saturation S_top = (theta0 - theta_r)/(theta_sat - theta_r),
    # used by BOTH surface schemes' bare-soil-evaporation resistance.  Compute it in
    # the (ncol, nlayers) layer space THEN take layer 0, so a per-column (ncol, 1)
    # theta_r / theta_sat (spatial hydraulics, e.g. the coupled land tile) broadcasts
    # against the 2-D theta rather than outer-producting against the 1-D theta[:, 0]
    # to (ncol, ncol) — the shape bug behind the coupled multilayer-land driver crash.
    # .astype(theta.dtype): a per-column theta_r/theta_sat may be float64 while the
    # coupled land state theta is float32 — keep S_top in the state precision so the
    # bare-soil-evap throttle does not silently promote the step output to float64
    # (the scan carry requires input/output dtypes to match).
    _S_top = jnp.clip(
        (theta_avail - theta_r)
        / jnp.maximum(config.hydraulics.theta_sat - theta_r, 1e-6),
        1e-6, 1.0)[:, 0].astype(theta.dtype)

    # =================================================================
    # Surface scheme dispatch
    # =================================================================
    canopy_state_new = None  # updated only by CLMMLCanopyConfig branch
    _eps_ground = None       # layered: snow-blended ground emissivity (two-leaf)
    if layered:
        emissivity = f_snow * scc.emissivity_snow + (1.0 - f_snow) * emissivity
        if isinstance(config.surface_scheme, TwoLeafCanopyConfig):
            _eps_ground = (f_snow * scc.emissivity_snow
                           + (1.0 - f_snow) * config.surface_scheme.epss)
    _alpha_applied = None    # set by the two-leaf branch: one albedo, absorbed + exported
    _sw_scheme = getattr(config.surface_scheme, "sw_scheme", None)
    _lp_soil = None          # two-leaf: params with soil bands at start-of-step water
    _own_light = None        # snow_ground_heat "own": sunlight of each snow layer and the soil
    _bare_light = None       # and of a square metre of bare ground beyond the mean
    if config.snow_ground_heat not in ("shared", "own"):
        raise ValueError(f"Unknown MultiLayerLandConfig.snow_ground_heat "
                         f"{config.snow_ground_heat!r}; expected 'shared' or 'own'.")
    if config.snow_ground_heat == "own" and not (
            layered and scc.albedo == "snicar" and config.snow_albedo_feedback and config.albedo_by_band
            and isinstance(config.surface_scheme, TwoLeafCanopyConfig)
            and _sw_scheme == "clm5" and config.surface_scheme.implicit_ground_flux):
        raise ValueError("snow_ground_heat='own' needs snow_scheme='layered' with the brightness of "
                         "snicar, snow_albedo_feedback, albedo_by_band and the two-leaf canopy with "
                         "sw_scheme='clm5' and implicit_ground_flux")
    if isinstance(config.surface_scheme, TwoLeafCanopyConfig):
        # Canopy surface scheme: Newton closure with Picard loop that
        # advances soil thermal tentatively between passes.  These run before
        # Richards on unchanged theta, so they carry no moisture fusion source.
        # Tentative skins only, nothing is stored: the plain linear solves.
        def _soil_thermal_cb(G, dt_):
            if layered:
                # Tentative combined pack+soil solve; the SEB boundary is the
                # snow-blended skin of the tentative column.
                C_s, coeff_s, rb_s = snow_thermal_props(pack, scc, f_pack, config.land_albedo.snow_depth_crit)
                T_s, T_g = solve_snow_soil_thermal(
                    pack.T, C_s, coeff_s, rb_s, f_pack, T_soil, theta, grid,
                    config.hydraulics, config.thermal, G, dt_, linear=True, own_light=_own_light)
                return _snow_skin(pack._replace(T=T_s), T_g[:, 0], f_pack)
            if _snow_node:
                # Ground = cover-blended skin of the tentative node + soil solve
                # (start-of-step snow mass; cover including this step's snowfall).  A pack cannot be warmer
                # than freezing: heat that would lift it above T_freeze is melt
                # (taken from the node's enthalpy at the next step start).
                _Ts, _Tg = solve_snow_node_soil_thermal(
                    T_snow0, _on_node(snow), T_soil, theta, grid,
                    config.hydraulics, config.thermal, G, dt_, snow_cover=_on_node(f_snow),
                    empty_cover_swe=config.land_albedo.snow_depth_crit, linear=True)
                return _node_skin(_Ts, _Tg[:, 0], _on_node(f_snow), config.thermal)
            T_tent = solve_soil_thermal(
                T_soil, theta, grid,
                config.hydraulics, config.thermal,
                G, dt_, linear=True,
            )
            return T_tent[:, 0]

        # State-carried 30-day TgC EMA takes precedence over any
        # ``CanopyLandParams.TgC`` override (which the canopy uses if
        # ``TgC_override`` is None).
        TgC_override = state.TgC

        # Phase 6 / Stage 2b: prognostic LAI feedback.  When
        # ``use_prognostic_lai`` (opt-in; off by default) and
        # differland carbon is active, LAI = C_fol / LCMA takes
        # precedence over any prescribed ``CanopyLandParams.LAI``.
        LAI_override = compute_prognostic_lai(
            carbon_state, config, config.surface_scheme)
        if _tiles is not None and LAI_override is not None:
            raise ValueError("n_plant_types > 1 takes prescribed leaf area only")

        # Kelvin pore relative humidity h_r = exp(psi_top g/(R_v T)) — the
        # thermodynamic vapour-pressure lowering of the drying surface (bites only
        # near residual water).  Shape (ncol,), in state precision.
        _h_r_top = pore_humidity(psi_avail[:, 0], T_soil[:, 0]).astype(theta.dtype)
        # Top-layer RELATIVE saturation W_1 = theta_1/theta_sat for the Sellers-1992
        # surface resistance (computed in layer space then sliced, same broadcast-safe
        # pattern as _S_top above).
        _W1_top = jnp.clip(
            theta_avail / jnp.maximum(config.hydraulics.theta_sat, 1e-6),
            1e-6, 1.0)[:, 0].astype(theta.dtype)

        # Wetted leaf fraction from the START-of-step canopy-water store, driving
        # the wet-leaf evaporation INSIDE the canopy energy balance (interception
        # loss: a wet leaf evaporates at the boundary-layer limit, so LE rises).
        # ``None`` when interception is off — the canopy then runs the pure-
        # stomatal balance unchanged.
        # ``_wet_water`` is the water those leaves may evaporate this step (never
        # more than the reservation below finds: a store above a shrunken capacity
        # drips); the canopy solve holds the wet-leaf evaporation to it.
        _fwet_pre = _wet_per_supply = None
        _wet_args = None
        if config.interception is not None and state.W_canopy is not None:
            _lai_i = jnp.broadcast_to(
                LAI_override if LAI_override is not None else
                _get(lp, "LAI", jnp.zeros_like(T_surface)), T_surface.shape)
            _sai_i = _get(lp, "SAI", None)
            _pai_i = _lai_i + (0.0 if _sai_i is None
                               else jnp.broadcast_to(_sai_i, T_surface.shape))
            _wet_water = jnp.minimum(
                state.W_canopy, max_canopy_water(_pai_i, config.interception))
            _wet_args = (_wet_water, _pai_i, config.interception)
        if _canopy_snow_on:
            # CLM5 FracWet: fwet from h2ocan = snocan + liqcan over the exposed
            # plant area, after this step's snow interception and unloading.
            _liq_i = 0.0 if _wet_args is None else _wet_args[0]
            _wet_args = (_snocan_mid + _liq_i, _vai_cs, _canopy_snow_params(config))
        if _wet_args is not None:
            _fwet_pre = interception_wetted_fraction(*_wet_args)
            _wet_per_supply = dt * wetted_fraction_per_water(*_wet_args)

        # Soil-colour bands follow the START-of-step top-layer water (CTSM
        # evaluates the soil albedo from the current h2osoi_vol); parameter
        # sets without soil-colour bounds carry a prescribed albedo and pass
        # through unchanged.
        lp = rewet_soil_bands(lp, theta[:, 0])
        _lp_soil = lp
        _bands_given = None
        # ONE surface albedo for absorption and for export.  The canopy RT's
        # band albedos are the snow-free soil-colour background, so without
        # this the land absorbed sunlight through ~0.15 while the atmosphere
        # reflected the exported snow-aged 0.52 on the same cell -- nothing
        # reconciled them (energy created on snow-covered tundra, lost on
        # glacier).  Snow is layered on each band's own base, so snow-free
        # columns absorb exactly as before and the calibrated glacier bands
        # survive; the prognostic dry-soil brightening the old export added
        # is NOT applied here because the bands carry the CTSM soil-colour
        # moisture dependence (rewet above) and both reviewers flagged the
        # double count.  Absorption this step is exactly (1 - broadband of
        # these bands) * sw_down in daylight (the RT's own low-light fallback,
        # sw_down < 1 W/m2, is the only exception).  With snow feedback on, the
        # EXPORT (post-step block below) is the same construction on the
        # post-step snow and soil water, i.e. what the NEXT step absorbs with,
        # so the hand-off to the next radiation call is exact; within one step
        # they differ by that step's snow and top-layer water change.
        if (config.snow_albedo_feedback and lat is not None
                and lp is not None and hasattr(lp, "ALB_VIS")):
            _snow_by_band = _pack_albedo(_state_pack(state) if layered else None, lp, forcing,
                                         config, layers=config.snow_ground_heat == "own")
            if config.snow_ground_heat == "own":
                _snow_by_band, _snow_takes = _snow_by_band
            _band = _snowy_ground(snow, snow_age, _snow_by_band, lat, config)
            _vis, _nir = (lambda a, ib=ib: _band(a, ib, _diffuse_share(forcing, ib))
                          for ib in (0, 1))
            if config.canopy_snow_masking:
                _vis, _nir = (_canopy_masked_band(_band, lp, LAI_override, snow,
                                                  config, ib, forcing,
                                                  snocan=state.W_canopy_snow
                                                  if _canopy_snow_on else None,
                                                  T_soil=state.T_soil,
                                                  z_interface=grid.z_interface,
                                                  depth=_pack_depth(state, config))
                              for ib in (0, 1))
            lp = lp._replace(ALB_VIS=_vis(lp.ALB_VIS), ALB_NIR=_nir(lp.ALB_NIR))
            _alpha_applied = broadband_albedo(lp.ALB_VIS, lp.ALB_NIR, _sw_scheme)
        if forcing.sw_net is not None:
            # The solve reflected with the albedo of an earlier export (other sun,
            # snow and soil water): absorb what it delivered, not what today's
            # bands would.
            _bands_given = bands_absorbing(
                *canopy_band_albedo(lp, ncol), forcing.sw_down, forcing.sw_net, _sw_scheme)
            if hasattr(lp, "ALB_VIS"):      # else: the canopy's default bands
                lp = lp._replace(ALB_VIS=_bands_given[0], ALB_NIR=_bands_given[1])
        _light = _above = None
        if _sw_scheme == "clm5":
            # The light goes to leaves and ground, and heat is exchanged, as the plants
            # above the snow stand over the snowy ground at the start of the step.
            _share, *_above, _kind = _plants_above_snow(
                lp, lp.LAI if LAI_override is None else LAI_override, snow, config,
                _pack_depth(state, config))
            _soil_bands = (_lp_soil.ALB_VIS, _lp_soil.ALB_NIR)
            _ground_bands = [_ground_albedo(
                a, ib, _band, lp, config, forcing, _diffuse_share(forcing, ib),
                state.T_soil, grid.z_interface) for ib, a in enumerate(_soil_bands)]
            _light = clm5_canopy_light(
                forcing.sw_down, forcing.cos_zenith, lp.ALB_VIS, lp.ALB_NIR, _ground_bands,
                _share, *_above, _kind, _snowy_canopy_share(
                    state.W_canopy_snow if _canopy_snow_on else None, lp,
                    lp.LAI if LAI_override is None else LAI_override, snow, config,
                    _pack_depth(state, config)))
            if config.snow_ground_heat == "own":
                # Sunlight [W/m2 of the cell] beyond the ground's mean: the layers below the
                # snow's top take what reaches them, the soil that through the snow and that beside
                # it, each by its own brightness; the top layer the rest (less, snow is bright).
                _below = _bare_light = 0.0
                for ib, x in enumerate((_light.par_ground, _light.sw_ground - _light.par_ground)):
                    _down = jnp.sum(_share * x, axis=1) / jnp.maximum(1.0 - _ground_bands[ib], 1e-6)
                    _dif = _diffuse_share(forcing, ib)[:, None]
                    _takes = (1.0 - _dif) * _snow_takes[:, ib, 0, 1:] + _dif * _snow_takes[:, ib, 1, 1:]
                    _bare = _down * (_ground_bands[ib] - _soil_bands[ib])
                    _bare_light = _bare_light + _bare
                    _below = _below + (_down * f_snow)[:, None] * _takes
                    _below = _below.at[:, -1].add((1.0 - f_snow) * _bare)
                # none on an ice sheet: one brightness, and its snow takes no heat
                _below = jnp.where(((lp.ice_sheet > 0.0) | _firn)[:, None], 0.0, _below)
                _own_light = jnp.concatenate([-jnp.sum(_below, 1, keepdims=True), _below], axis=1)
            _light, _above = jax.tree.map(lambda x: x.reshape(-1), (_light, _above))
        # What a unit of pore humidity adds to the efficiency of the ground's evaporation.
        _per_humidity = (1.0 if config.soil_evap_series_resistance
                         or config.ground_exchange == "clm5"
                         else _S_top ** config.soil_evap_resistance_exp)
        _r_dry = _w_bare = _z0_ground = None
        if config.ground_exchange == "clm5":
            # Snow is saturated, whatever the soil beneath it (qg = f q_sat + (1-f) h_r q_sat);
            # so is water on the ground.
            _w_wet = _w_ground_snow
            if _water_store:
                _w_wet = jnp.minimum(_w_wet + beside_snow(
                    covered_fraction(state.surface_water, land_params.topographic_slope_deg),
                    _w_ground_snow, config.surface_water_smoothing), 1.0)
            _h_r_top = _h_r_top + (1.0 - _h_r_top) * _w_wet
            _per_humidity = 1.0 - _w_wet
            _z0_ground = snowy_ground_roughness(snow, config.snow_roughness_width)
            _r_dry = dry_layer_evap_resistance(
                theta, theta_avail, T_soil, grid, config.hydraulics,
                config.dry_layer_smoothing)
            _w_bare = jnp.exp(-_canopy_exposed_vai(
                lp, lp.LAI if LAI_override is None else LAI_override, snow, config,
                by_type=_tiles is not None, depth=_pack_depth(state, config)))
        # What the ground, the air and the leaf water of the column prescribe ...
        _by_column = dict(
            T_soil_top=T_surface,
            forcing=forcing,
            wind_speed=wind_speed,
            wind_dir_x=wind_dir_x,
            wind_dir_y=wind_dir_y,
            TgC_override=TgC_override,
            fwet=_fwet_pre,
            photoperiod=(photoperiod_factor(lat, doy) if lat is not None
                         and config.surface_scheme.photoperiod_capacity else None),
            # Bare-soil evaporation efficiency = TWO complementary top-layer
            # limiters, applied as a beta conductance efficiency in the canopy
            # soil energy balance (both tie evaporation to the fast-drying
            # SURFACE, not the root-zone average):
            #   * Kelvin pore RELATIVE HUMIDITY  h_r = exp(psi_top g /(R_v T))
            #     — thermodynamic vapour-pressure lowering; only bites as the
            #     surface approaches residual (psi -> -inf).
            #   * Soil-moisture control, ONE of two mutually-exclusive forms
            #     (never both — same Sellers-1992 physics, or the limitation
            #     double-counts):
            #       - series_resistance ON (default): Kelvin h_r ONLY here; the
            #         moisture control is the Sellers-1992 SURFACE RESISTANCE r_ss
            #         (+ SZ09 litter), added in SERIES with raw_below inside the
            #         canopy soil energy balance via ``soil_surface_relsat`` below.
            #         Fixes the aerodynamic-only path that let a wet forest floor
            #         evaporate at near-potential rate (LE_soil ~57% of total at
            #         US-MMS; <15% is physical).
            #       - series_resistance OFF (legacy): the beta EFFICIENCY
            #         S_top**soil_evap_resistance_exp (Sellers-1992 / Lee-Pielke-1992
            #         diffusion crust; the SimpleSEB #671 counterpart), which
            #         throttles the conductance but barely helps a surface that
            #         rewets to S_top~1.  exp=0 recovers Kelvin-only.
            w_frac_soil_evap=(
                _h_r_top if (config.soil_evap_series_resistance
                             or _r_dry is not None)
                # _S_top floored at 1e-6 keeps d(S_top**exp)/dS_top finite at the
                # residual boundary for a trainable exp<1 (AD-safe; see above).
                else _h_r_top * _per_humidity),
            soil_surface_relsat=_W1_top,
            soil_surface_resistance=_r_dry,
            ground_roughness=_z0_ground,
            ground_emissivity=_eps_ground,
            ground_latent_heat=surface_latent_heat(_T_latent, _w_ground_snow),
            # The resistance of the soil is not the snow's.  CLM5 puts its own, which
            # is small in frozen soil, in front of both.
            ground_snow=_w_ground_snow if _r_dry is None else None,
        )
        # ... and what the canopy itself brings.
        _standing = lambda p: p if _above is None else p._replace(LAI=_above[0], SAI_dom=_above[1])
        _by_type = dict(canopy_params=_standing(lp), w_frac_rz=w_frac_rz, canopy_light=_light,
                        fwet_per_supply=_wet_per_supply, ground_bare_weight=_w_bare)
        # Warm start: the previous step's last converged canopy solution
        # (None on a state that does not carry the cache -> cold start).
        _call = dict(canopy_config=config.surface_scheme, land_config=config, dt=dt,
                     soil_thermal_fn=_soil_thermal_cb, canopy_seed=state.canopy_x,
                     thin_ground=layered or _snow_node)
        if _tiles is None:
            surface_out = compute_two_leaf_canopy_fluxes(
                **_by_column, **_by_type, **_call, band_albedo=_bands_given,
                LAI_override=LAI_override if _above is None else None)
        else:
            _by_type = dict(
                # one brightness for the column, that of all its plant types
                canopy_params=_standing(_lp_types._replace(
                    ALB_VIS=jnp.repeat(lp.ALB_VIS, _n_types),
                    ALB_NIR=jnp.repeat(lp.ALB_NIR, _n_types))),
                w_frac_rz=_w_types, canopy_light=_light, leaf_stress_fn=_leaf_stress,
                fwet_per_supply=None, ground_bare_weight=(
                    None if _w_bare is None else _w_bare.reshape(-1)))
            if _wet_args is not None:
                # The column's leaf water lies on the types in proportion to their plant
                # area: one wetted fraction, and each type may evaporate its own part.
                _area = (_canopy_exposed_vai(lp, None, snow, config, by_type=True,
                                              depth=_pack_depth(state, config))
                         if _canopy_snow_on else _tiles.params.LAI)
                _by_type["fwet_per_supply"] = (_wet_per_supply[:, None] * jnp.where(
                    _area > 0.0, _wet_args[1][:, None] / jnp.where(_area > 0.0, _area, 1.0),
                    0.0)).reshape(-1)
            surface_out, _drawn_by = compute_plant_type_fluxes(
                _tiles.share, by_column=_by_column, by_type=_by_type, **_call)
    elif isinstance(config.surface_scheme, CLMMLCanopyConfig):
        # CLM-ML-JAX multilayer canopy scheme (Phase 3 implementation).
        # Architectural constraints:
        #   1. NOT jax.jit-compatible — CLM-ML uses Python/NumPy control flow internally.
        #   2. ``lon`` is not forwarded; a virtual longitude is inferred from
        #      forcing.cos_zenith via CLM's shr_orb_cosz inversion for round-trip consistency.
        #   3. ``canopy_state.t_a10_arr`` (np.ndarray, shape (ncol,)) carries the
        #      10-day running-mean air temperature on the Python host between steps.
        # Lazy import keeps clm_ml_jax optional.

        # Prognostic LAI feedback for CLM-ML — mirrors the two-leaf branch above.
        # When ``CLMMLCanopyConfig.use_prognostic_lai`` is set AND differland
        # carbon is active, ``compute_prognostic_lai`` returns C_fol / LCMA and it
        # supersedes the prescribed ``LandSurfaceParams.LAI`` inside CLM-ML; it
        # returns ``None`` otherwise, so CLM-ML falls back to the prescribed
        # climatology (or its scalar default).  Canopy structure (SAI/htop/hbot)
        # stays prescribed — the carbon cycle produces no allometric mapping.
        # FORWARD-ONLY coupling: the whole CLM-ML interface is eager/non-jit
        # (Python-NumPy control flow, host-side ``float(lai_override[i])`` reads),
        # so this is a prognostic forward feedback (carbon evolves -> LAI updates
        # each step), NOT a differentiable one — do not ``jax.grad`` through it.
        LAI_override = compute_prognostic_lai(
            carbon_state, config, config.surface_scheme)

        # Wind-speed floor PARITY with the two-leaf arm: the CLM-ML backend takes
        # uref = sqrt(u^2 + v^2) with NO floor, so in calm/stable (night) air it
        # sees wind -> 0, collapsing u*/aerodynamic conductance and under-predicting
        # H.  Scale (u, v) direction-preserving so their magnitude equals the same
        # sqrt(u^2 + v^2 + U_min^2) floor the two-leaf arm applies above.
        _wsp_floored = jnp.sqrt(
            forcing.u_lowest ** 2 + forcing.v_lowest ** 2 + U_min ** 2)
        _wsp_sq = forcing.u_lowest ** 2 + forcing.v_lowest ** 2
        _calm = _wsp_sq > 1e-12
        _wsp_raw = jnp.where(_calm, jnp.sqrt(jnp.where(_calm, _wsp_sq, 1.0)), 0.0)
        # Direction-preserving rescale to the floored magnitude; at (near-)calm the
        # direction is undefined, so fall back to (U_min, 0) — a nonzero magnitude
        # (=U_min) with an arbitrary but definite direction, so CLM-ML's
        # sqrt(u^2+v^2) never collapses to 0 the way the raw wind would.
        _sc = jnp.where(_calm, _wsp_floored / jnp.where(_calm, _wsp_raw, 1.0), 0.0)
        clmml_forcing = forcing._replace(
            u_lowest=jnp.where(_calm, forcing.u_lowest * _sc, U_min),
            v_lowest=jnp.where(_calm, forcing.v_lowest * _sc, 0.0))
        surface_out, canopy_state_new = compute_clm_ml_canopy_fluxes(
            T_soil_top=T_surface,
            forcing=clmml_forcing,
            canopy_config=config.surface_scheme,
            land_config=config,
            land_params=lp,
            canopy_state=state.canopy_state,
            dt=dt,
            T_soil=T_soil,
            psi_soil=psi_avail,
            theta_soil=theta_avail,
            lat=lat,
            doy=doy,
            lai_override=LAI_override,
            grid_info=clm_ml_grid_info,
            pft_per_col=clm_ml_pft_per_col,
            vcmaxpft_jax=clm_ml_vcmaxpft_jax,
            g1_medlyn_jax=clm_ml_g1_medlyn_jax,
            ground_snow_weight=_w_ground_snow,
            ground_sublimation_heat=_L_s_T,
        )
    elif isinstance(config.surface_scheme, SimpleSEBConfig):
        # SimpleSEB: bulk fluxes with skin T = T_soil[:, 0].
        surface_out = compute_simple_seb_fluxes(
            T_surface=T_surface,
            snow=snow,
            snow_age=snow_age,
            beta_soil=beta_soil,
            forcing=forcing,
            land_config=config,
            U_min=U_min,
            lat=lat,
            carbon_state=carbon_state,
            dt=dt,
            land_params=lp,
            albedo_land=albedo_land,
            emissivity=emissivity,
            z0=z0,
            snow_cover=f_snow if _partial_cover else None,
        )
    else:
        raise ValueError(
            f"Unknown surface_scheme type: {type(config.surface_scheme)!r}. "
            f"Expected TwoLeafCanopyConfig, CLMMLCanopyConfig, or SimpleSEBConfig."
        )

    # =================================================================
    # Shared post-flux pipeline
    # =================================================================
    shflx = surface_out.shflx
    # stflx_air + stflx_veg (CLM-ML canopy heat storage) are intentionally
    # NOT folded into shflx.  They are internal canopy redistribution terms,
    # not turbulent SH going to the atmosphere.  Standard CLM-CAM coupling
    # reports eflx_sh_tot = shflx_canopy without stflx (Bonan et al. 2021).
    # The coupler sees a small per-step residual that integrates to zero diurnally.
    lhflx = surface_out.lhflx
    tau_x = surface_out.tau_x
    tau_y = surface_out.tau_y
    G_surface = surface_out.G_soil

    # --- Unsolved canopy column: close its energy at the land boundary ---
    # A column whose canopy solve did not converge carries finite fallback
    # fluxes. Any residual at the land boundary goes to sensible heat, as CLM
    # CanopyFluxes does
    # with its iteration-cap error (eflx_sh_veg = ... + err), so that
    # Rn_ext = SH + LE + G holds exactly for the column and it can be accepted
    # instead of held (see ``_hold_unsolved_columns``).  ``G_surface`` is the
    # ground flux the soil receives.
    # Positive up for SH/LE, G positive into the soil.  Static gate: only a
    # scheme that reports both ``converged`` and ``Rn_ext`` (the two-leaf
    # canopy), and only without elevation bands (which recompute G from the
    # band radiation below; bands are off on every MPAS lane).
    _fallback_ok = (surface_out.converged is not None
                    and surface_out.Rn_ext is not None
                    and bands is None)
    if _fallback_ok:
        _unsolved = ~jnp.asarray(surface_out.converged).reshape(-1).astype(bool)
        _fallback_resid = surface_out.Rn_ext - (shflx + lhflx + G_surface)
        shflx = jnp.where(_unsolved, shflx + _fallback_resid, shflx)

    # --- Banded surface radiation (gaps 1,2): override the cell-mean radiation in
    # G_surface with the area-weighted per-band balance (elevation-lapsed SW/LW +
    # per-band albedo + per-band skin T), keeping the (cell-mean) turbulent fluxes
    # from the surface scheme.  ``band_rad.Rn_bands`` drives per-band melt below.
    if bands is not None:
        # per-band cover with the canopy snow mask applied and clipped PER BAND
        # (post-aggregate scaling is wrong on saturated bands — see land_albedo)
        _scl = (1.0 if config.land_albedo.snow_cover_scale is None
                else jnp.asarray(config.land_albedo.snow_cover_scale)[:, None])
        _cover_fn = lambda s: jnp.clip(
            snow_cover_fraction(s, config.land_albedo) * _scl, 0.0, 1.0)
        # gap 3: solar-zenith snow brightening (cos_zenith per cell -> broadcast over
        # the band axis).  Inactive where cos_zenith is a constant placeholder.
        _cz = forcing.cos_zenith[:, None]
        _alb_fn = lambda a: snow_albedo(a, config.land_albedo, cos_zenith=_cz)

        def _band_radiation(T_sfc, base, snow_b, age_b, ice_b, sw_net=None):
            if config.snow_albedo_feedback and lat is not None:
                # Snow-free base = ``albedo_land`` (per-cell CLM map / lp.albedo_veg, or
                # the config scalar carrying the trainable pft_alb) so the base flows to
                # the gradient — NOT the latitude-band veg albedo, which would zero
                # pft_alb.
                alpha = band_albedo(
                    snow_b, age_b, jnp.broadcast_to(base, T_sfc.shape),
                    _cover_fn, _alb_fn, ice_bands=ice_b, cfg=bands)
            else:
                alpha = jnp.broadcast_to(
                    jnp.reshape(base, (-1, 1)), (ncol, bands.band_dz.shape[-1]))
            return band_net_radiation(
                T_sfc, alpha, forcing.sw_down, forcing.lw_down, emissivity, bands, sw_net)

        _T_sfc_band = T_surface[:, None] - bands.lapse_rate_K_m * bands.band_dz
        _band_surviving = ((snowfall_bands * dt > 1e-6)
                           & (_T_sfc_band < constants.T_freeze))
        _bands_eff = state.snow_bands + jnp.where(
            _band_surviving, snowfall_bands * dt, 0.0)
        band_rad = _band_radiation(
            T_surface, albedo_land, _bands_eff, state.snow_age_bands, ice_bands_in,
            sw_net=forcing.sw_net)
        # surface_out.G_soil = sw_net + lw_net - shflx - lhflx; swap the radiation.
        G_surface = band_rad.sw_net_agg + band_rad.lw_net_agg - shflx - lhflx
    else:
        band_rad = None

    # (Snow phase gate ``has_snow`` is evaluated before the surface solve.)

    # --- Snow (+ firn/ice, banded) budget (energy-limited melt) ---
    if bands is not None:
        # Per-band melt limited by each band's OWN net radiation minus the (cell)
        # turbulent fluxes; area-weighted mean equals the aggregate G_surface, so
        # soil-column energy is conserved.  Firn/ice reservoir per gap 4.
        # Per-band rain (gap 6 refreeze input) + cell wind (gap 5 blowing snow).
        _precip_rain_bands = forcing.precip_total[:, None] - snowfall_bands
        band_step = step_snow_bands(
            state.snow_bands, state.snow_age_bands, ice_bands_in, T_surface,
            snowfall_bands, dt,
            Q_net=band_rad.Rn_bands - shflx[:, None] - lhflx[:, None],
            cfg=bands, T_snow_melt=config.T_snow_melt,
            snow_age_activation_K=config.land_albedo.snow_age_activation_K,
            precip_rain_bands=_precip_rain_bands, wind=wind_speed)
        snow_bands_new = band_step.swe_bands
        ice_bands_new = band_step.ice_bands
        snow_age_bands_new = band_step.snow_age_bands
        snow_new = band_step.swe_total
        snow_age_new = band_step.snow_age
        snow_melt = band_step.snow_melt
        ice_melt = band_step.ice_melt
        refreeze = band_step.refreeze          # (ncol,) rain refrozen [kg/m2] (gap 6)
        blow_subl = band_step.blow_subl        # (ncol,) blowing-snow sublimation [kg/m2/s]
        # Frozen glacier discharge + ablation ice meltwater both leave as runoff.
        cap_runoff = band_step.ice_runoff + ice_melt / dt
    elif layered:
        # Melt lives in the pack's enthalpy (after the final combined solve), so
        # neither the bulk energy-limited melt nor its SEB sink applies here, except
        # to the heat-free pack of ice sheets.
        _ice = jnp.sum(pack.swe_ice, axis=-1)
        _, _, snow_melt = update_snow(
            _ice, snow_age, T_surface, jnp.zeros_like(_ice), dt,
            Q_net=jnp.where(_firn, G_surface, 0.0), T_snow_melt=config.T_snow_melt,
            snow_age_activation_K=config.land_albedo.snow_age_activation_K)
        _left = 1.0 - snow_melt / jnp.where(_ice > 0.0, _ice, 1.0)
        pack = pack._replace(swe_ice=pack.swe_ice * _left[:, None])
        snow_new = total_water(pack)
        snow_age_new = None          # set after the final solve
        snow_bands_new = state.snow_bands
        snow_age_bands_new = state.snow_age_bands
        ice_bands_new = state.ice_bands
        ice_melt = jnp.zeros_like(snow_new)
        refreeze = jnp.zeros_like(snow_new)
        blow_subl = jnp.zeros_like(snow_new)
        cap_runoff = jnp.zeros_like(snow_new)
    else:
        snow_new, snow_age_new, snow_melt = update_snow(
            snow, snow_age, T_surface, snow_to_ground, dt,
            # Snow node on: melt is NOT taken from the surface flux here.  The
            # flux heats the node in the coupled solve and the node's heat
            # above freezing melts snow at the next step start (enthalpy
            # method, as CLM5's phase change after its temperature solve), so a
            # pack never both melts and ends the step below freezing.
            Q_net=(jnp.where(_firn, G_surface, 0.0) if _snow_node else G_surface),
            snow_melt_rate=config.snow_melt_rate,
            T_snow_melt=config.T_snow_melt,
            snow_age_activation_K=config.land_albedo.snow_age_activation_K,
        )
        snow_bands_new = state.snow_bands
        snow_age_bands_new = state.snow_age_bands
        ice_bands_new = state.ice_bands
        ice_melt = jnp.zeros_like(snow_new)
        refreeze = jnp.zeros_like(snow_new)
        blow_subl = jnp.zeros_like(snow_new)
        cap_runoff = jnp.zeros_like(snow_new)
    # Energy into the surface budget: seasonal-snow + ablation-ice melt CONSUME L_f;
    # rain-on-snow refreezing (gap 6) RELEASES L_f; blowing-snow sublimation (gap 5)
    # consumes L_s.  (Frozen glacier discharge leaves as ice — no fusion.)
    # melt at T_freeze, L_f(T_freeze) == L_f
    melt_energy = ((snow_melt + ice_melt - refreeze) * latent_heat_fusion(constants.T_freeze) / dt
                   + blow_subl * _lhs(T_surface))
    G_surface = G_surface - melt_energy

    # --- Latent mass partition (component- and phase-correct, water-limited) ---
    # The surface latent flux is split into a SNOWPACK-sublimation energy stream
    # (charged at L_s, drawn from / deposited on the pack) and a SOIL / plant-
    # water evaporation stream (charged at L_v), by COMPONENT and phase, so each
    # unit of latent ENERGY removes the correct vapour MASS from the correct
    # reservoir:
    #   * SimpleSEB (bare surface): the whole lhflx is the ground flux -> the
    #     snowpack when snow covers the cell (L_s), else the soil top (L_v).
    #   * Two-leaf / CLM-ML canopy: lhflx = LE_canopy (leaf transpiration + wet-
    #     leaf evaporation drawn from soil / plant water ABOVE the snow, at L_v) +
    #     LE_soil (the BELOW-canopy GROUND latent).  Over snow the ground surface
    #     IS the snowpack, so LE_soil sublimates from the pack at L_s while the
    #     transpiration stream still draws soil water at L_v.  A NEGATIVE
    #     transpiration flux over snow is canopy dew with no canopy-water
    #     reservoir, so it frosts the pack (L_s) alongside the ground component.
    #     Charging the WHOLE canopy latent at L_s (pre-audit) mis-phased the
    #     transpiration (~12% mass error, wrong reservoir); charging it all at
    #     L_v soil (first audit pass) mis-routed the ground sublimation off the
    #     pack.  ``surface_out.LE_soil`` carries the ground component for BOTH
    #     canopy schemes (two-leaf ``LE_Soil``; CLM-ML ``lhsoi_soil``).  The
    #     ``LE_soil is None`` fallback (whole positive latent -> L_v soil) is a
    #     bounded last resort for a canopy scheme that does not expose a ground
    #     component (e.g. an older clm-ml-jax lacking ``lhsoi_soil``).
    # ``scheme_is_seb`` and ``LE_soil is None`` are STATIC (trace-time) branches;
    # ``transp_to_snow`` is the (traced) canopy-dew-over-snow mask.
    rho_w = constants.rho_water
    scheme_is_seb = isinstance(config.surface_scheme, SimpleSEBConfig)
    # Canopy-air condensation (dew limit, two-leaf): the scheme netted L_soil * C
    # out of lhflx, with L_soil = (1-w) L_v + w L_s.  The snow-covered share
    # w * C frosts the pack (stays in lhflx, booked by the snow stream below and
    # kept out of the leaf stream);
    # the liquid share is added back so the evaporation streams see the gross
    # surface latent flux, then deposited in the canopy-water store (overflow
    # to the soil) and removed again from the latent flux the atmosphere gets.
    _cond = surface_out.condensation
    if _cond is None:
        _cond_ice = _cond_liq = jnp.zeros_like(lhflx)
    else:
        _cond_ice = _w_ground_snow * _cond
        _cond_liq = _cond - _cond_ice
    lhflx = lhflx + _cond_liq * charged_latent_heat("two_leaf", _T_latent)
    if scheme_is_seb:
        lhflx_ground = lhflx
        lhflx_transp = jnp.zeros_like(lhflx)
    elif surface_out.LE_soil is not None:
        lhflx_ground = surface_out.LE_soil
        # The leaf (transpiration / leaf dew) stream excludes the frost share
        # of the canopy-air condensation, which the snow stream books itself.
        lhflx_transp = lhflx + _cond_ice * _L_s_T - lhflx_ground
    else:  # canopy scheme without an exposed ground component (CLM-ML)
        lhflx_ground = jnp.zeros_like(lhflx)
        lhflx_transp = lhflx
    transp_to_snow = has_snow & (lhflx_transp < 0.0)
    if isinstance(config.surface_scheme, CLMMLCanopyConfig):
        _lsch = "clm_ml"
    elif scheme_is_seb:
        _lsch = "simple_seb"
    elif isinstance(config.surface_scheme, TwoLeafCanopyConfig):
        _lsch = "two_leaf"
    else:
        raise ValueError(
            f"no latent-heat charge known for surface_scheme "
            f"{type(config.surface_scheme)!r}")
    # Every stream converts latent energy to water with exactly the latent heat
    # the surface solve CHARGED it, so the vapour mass equals the scheme's own E.
    # CLM-ML charges its leaves at its reference air temperature (the forcing
    # T_lowest: hsub at or below freezing, hvap above), the two-leaf leaves at
    # L_v(T_surface).  Over snow every scheme charges the snow-covered ground
    # sublimation L_s(T_surface) INSIDE its solve (#1875): SimpleSEB through its
    # L_eff / layered LE_snow, the two-leaf canopy through the snow's own part
    # ``LE_snow`` of the ground's flux, and a canopy without it through the snow weight
    # of its ground charge ``surface_out.L_soil`` = (1-w) L_leaf + w L_s(T_surface).
    _T_charge = forcing.T_lowest if _lsch == "clm_ml" else _T_latent
    _L_v_T = charged_latent_heat(_lsch, _T_charge)
    # Partial cover (layered pack or snow node): only the snow-covered fraction
    # f of the ground (and of canopy dew) is the pack; the snow-free (1-f) evaporates from the soil.
    # A binary split here routed ALL ground latent to a trace pack, whose
    # top-layer clamp then returned it to G (measured: ~0 latent flux over
    # 290 K soil for ~20 h while a 3 kg/m2 pack melted out).
    # SimpleSEB already computes the snow and soil exchange separately and
    # returns the pack's share (``LE_snow``, f-weighted); taking f of its
    # f-blended total again put only ~f^2 of the snow's potential on the pack.
    if _partial_cover and scheme_is_seb and surface_out.LE_snow is None:
        raise ValueError(
            "partial snow cover with SimpleSEB needs the scheme's pack share "
            "(SurfaceFluxOutput.LE_snow): call compute_simple_seb_fluxes with "
            "snow_cover=f.")
    if scheme_is_seb:
        snow_latent = (surface_out.LE_snow if _partial_cover else
                       jnp.where(has_snow, lhflx_ground, 0.0)
                       + jnp.where(transp_to_snow, lhflx_transp, 0.0))
        sublim_demand = snow_latent / charged_latent_heat(_lsch, _T_charge, ice=True)
        _dew_to_snow = jnp.zeros_like(lhflx)
    else:
        # The ground's vapour mass is LE_soil / L_soil; its snow weight w leaves
        # the pack as ice at the L_s(T_surface) it was charged, the rest is soil
        # water at L_leaf (a scheme that returns ``LE_snow`` has split them itself).
        # Canopy dew over snow (negative transpiration) is a
        # LEAF flux charged L_leaf that frosts the pack, so it keeps an
        # (L_leaf - L_s) ground term below.
        if surface_out.LE_soil is None:
            _E_ground = jnp.zeros_like(lhflx)
        elif surface_out.L_soil is None:
            raise ValueError(
                "a canopy scheme reporting LE_soil must report the latent heat it "
                "charged it (SurfaceFluxOutput.L_soil)")
        else:
            _E_ground = lhflx_ground / surface_out.L_soil
        if _partial_cover:
            _E_snow_ground = f_snow * _E_ground
            _dew_to_snow = f_snow * jnp.where(lhflx_transp < 0.0, lhflx_transp, 0.0)
        else:
            _E_snow_ground = jnp.where(has_snow, _E_ground, 0.0)
            _dew_to_snow = jnp.where(transp_to_snow, lhflx_transp, 0.0)
        if surface_out.LE_snow is not None:
            _E_snow_ground = surface_out.LE_snow / _L_s_T
        snow_latent = _E_snow_ground * _L_s_T + _dew_to_snow - _cond_ice * _L_s_T
        sublim_demand = _E_snow_ground + _dew_to_snow / _L_v_T - _cond_ice
    soil_latent = lhflx - snow_latent

    # --- Snowpack sublimation / frost (L_s), pack-limited ---
    snow_after_melt = snow_new
    # Layered: only the TOP layer's ice can sublimate this step (unmet demand
    # leaves as sensible heat through ``evap_excess_energy`` below).
    # Relies on: percolation leaves no more liquid than ice in a layer, so
    # after the remap a non-empty top layer always holds ice.
    max_sublim = jnp.maximum((pack.swe_ice[:, 0] if layered else snow_after_melt)
                             / dt, 0.0)
    sublim_actual = jnp.minimum(sublim_demand, max_sublim)
    sublim_actual = jnp.where(sublim_demand < 0.0, sublim_demand, sublim_actual)
    snow_new = jnp.maximum(snow_new - sublim_actual * dt, 0.0)
    if layered:
        # Sublimation removes / frost deposits top-layer ICE at that layer's
        # temperature (its latent L_s is in the surface energy balance).
        snow_advected_heat = snow_advected_heat - (
            sublim_actual * dt * constants.c_pi
            * (pack.T[:, 0] - constants.T_freeze))
        pack = pack._replace(swe_ice=pack.swe_ice.at[:, 0].set(
            jnp.maximum(pack.swe_ice[:, 0] - sublim_actual * dt, 0.0)))
    if bands is not None:
        # Redistribute the aggregate sublimation/deposition across bands (preserve the
        # band distribution + aggregate mass); empty-pack deposition (frost) spreads
        # equally across the equal-area bands so mass is not lost.
        _agg_ok = snow_after_melt > 1e-12
        _scale = jnp.where(
            _agg_ok, snow_new / jnp.where(_agg_ok, snow_after_melt, 1.0), 1.0)
        _deposit_empty = (~_agg_ok) & (snow_new > 1e-12)
        snow_bands_new = jnp.where(
            _deposit_empty[:, None], snow_new[:, None], snow_bands_new * _scale[:, None])

    dz = grid.dz
    # Water the soil can give: above the SOLVER's dry floor (the same curve point
    # richards.py clips at), not above theta_r.  A demand measured against theta_r
    # (0 for every Clapp-Hornberger soil) asked for water the solver then refused
    # and its floor clip recreated, opening the column budget by the shortfall.
    _, _theta_floor = dry_floor(config.hydraulics)
    extractable_water = jnp.sum(
        jnp.maximum(theta_avail - _theta_floor, 0.0) * dz[None, :], axis=-1) * rho_w
    # Rain that refroze into the pack (gap 6) is now snow, so it no longer infiltrates.
    precip_rain = forcing.precip_total - precip_snow_eff - refreeze / dt
    melt_rate = snow_melt / dt
    if _snow_node:
        # Pre-step stored-heat meltwater infiltrates with the rest (its L_f was
        # paid by the node's own heat, so it is NOT in ``melt_energy``).
        melt_rate = melt_rate + _store_melt / dt

    # --- Canopy interception, phase 1: intercept rain into the store ----------
    # Only the THROUGHFALL (direct + drip) infiltrates, so the water-availability
    # limiter below and the Richards top flux both see ``infil_rain`` (not raw
    # precip).  The store pays the wet-leaf evaporation in phase 2, after the soil's
    # own evaporation streams are split.  Two-leaf path only (CLM-ML has its own
    # internal store; SimpleSEB has no canopy latent stream).  See
    # land/canopy/interception.py.
    # Gated ALSO on ``state.W_canopy is not None`` so the step never changes the
    # carry pytree structure (``None`` -> array would break a ``lax.scan``) and
    # never intercepts water it cannot store (which would leak): the store is
    # allocated at init / restored from restart when interception is configured,
    # so a genuine run always carries it (codex).
    _do_intercept = (config.interception is not None
                     and isinstance(config.surface_scheme, TwoLeafCanopyConfig)
                     and state.W_canopy is not None)
    infil_rain = precip_rain
    _W_int = None
    _pai = None
    if _do_intercept:
        # Live foliage must match the LAI seen by the energy balance above.
        # intercept_rain routes any loss of capacity into explicit drip, even
        # without rain; SAI remains prescribed structural stem area.
        _lai = jnp.broadcast_to(
            LAI_override if LAI_override is not None else
            _get(lp, "LAI", jnp.zeros_like(precip_rain)), precip_rain.shape)
        _sai = _get(lp, "SAI", None)
        _pai = _lai + (0.0 if _sai is None
                       else jnp.broadcast_to(_sai, precip_rain.shape))
        _W_int, _throughfall = intercept_rain(
            state.W_canopy, jnp.maximum(precip_rain, 0.0), _pai, dt,
            config.interception)
        # ``_throughfall`` already carries the canopy DRIP (which is nonzero even
        # at zero rain when the plant area — hence storage capacity — shrinks, so
        # it must NOT be discarded, else that water leaks; codex).  Add back any
        # negative "rain" (numerical / refreeze deficit) so the column budget is
        # unchanged in that edge case.
        infil_rain = _throughfall + jnp.minimum(precip_rain, 0.0)
        # Canopy-air dew condenses on the leaves: into the store, excess drips.
        _W_dew = _W_int + _cond_liq * dt
        _cap = max_canopy_water(_pai, config.interception)
        infil_rain = infil_rain + jnp.maximum(_W_dew - _cap, 0.0) / dt
        _W_int = jnp.minimum(_W_dew, _cap)
    else:
        # No canopy-water store: the dew drips straight to the soil.
        infil_rain = infil_rain + _cond_liq
    if layered:
        # Rain-on-snow: the snow-covered fraction of the throughfall enters the
        # pack top as liquid at max(T_air, T_freeze), carrying its enthalpy
        # (it refreezes into a cold pack, releasing L_f); the rest infiltrates.
        rain_pack = f_pack * jnp.maximum(infil_rain, 0.0) * dt
        # Share of this water that is rain of this step; the rest, dew and older drip off
        # the leaves, did not fall through the air.
        _fresh = jnp.maximum(jnp.minimum(infil_rain, precip_rain), 0.0) / jnp.maximum(
            infil_rain, 1.0e-30)
        _rain_capacity = _fresh * rain_pack * constants.c_pw / dt                   # W/m2/K
        # The atmosphere counts its water from 0 degC.  What snowfall, rain and
        # sublimated ice (all booked above) bring relative to T_freeze is therefore
        # paid by the sensible heat, in this step.  Sign: + = into the pack, SH + = up.
        _mass_heat = (snow_advected_heat + rain_pack * constants.c_pw * (
            jnp.maximum(forcing.T_lowest, constants.T_freeze) - constants.T_freeze)) / dt
        shflx = shflx - _mass_heat
        # pack enthalpy is referenced to ice at T_freeze, where L_f(T_freeze) == L_f
        snow_advected_heat = rain_pack * constants.L_f  # latent-ok: reference energy definition
        pack = snow_add_mass(pack, 0.0, forcing.T_lowest, rain=rain_pack,
                             T_rain=forcing.T_lowest)
        infil_rain = infil_rain - rain_pack / dt
    # --- Soil / plant-water evaporation (L_v), water-limited ---
    soil_evap_demand = soil_latent / _L_v_T
    # Bare-soil evaporation resistance (#671, Sellers 1992 / Lee & Pielke 1992):
    # throttle the (positive, evaporative) bare-soil demand by the TOP-layer
    # effective saturation S_top**exp — the surface dries into a high-resistance
    # crust far faster than the root-zone mean.  GATED to SimpleSEB ONLY: BOTH
    # canopy schemes (two-leaf Kelvin h_r, and CLM-ML's Philip (1957) rhg_soil
    # soil-humidity closure) apply their OWN top-layer soil-evap throttle inside
    # the canopy energy balance, so surface_out.lhflx already reflects it;
    # applying S_top**exp again here would double-throttle AND wrongly throttle
    # the canopy transpiration folded into the total lhflx.  Testing
    # ``isinstance(SimpleSEBConfig)`` (not ``not isinstance(TwoLeafCanopyConfig)``)
    # so the third scheme, CLMMLCanopyConfig, is correctly excluded too.  Dew
    # (demand<0) left un-throttled.
    if isinstance(config.surface_scheme, SimpleSEBConfig):
        # Bare-soil evaporation efficiency = Kelvin pore RELATIVE HUMIDITY x diffusion-crust
        # resistance, matching the two-leaf-canopy path (above) and CLM5 (Oleson 2013):
        #   * h_r = exp(psi_top g /(R_v T_top)) — pore-space vapour-pressure lowering; ~1
        #     except as the surface nears residual (psi -> -inf), where it shuts evap off.
        #     Previously MISSING on the SimpleSEB path (only S_top**exp), unlike the canopy.
        #   * _S_top (top-layer effective saturation, floored at 1e-6 in its shared
        #     definition above so d(S_top**exp)/dS_top stays finite at the residual-water
        #     boundary for a trainable exp < 1; AD-safe, negligible fwd).
        _h_r = pore_humidity(psi_avail[:, 0], T_soil[:, 0])
        _beta_surf = (_h_r * _S_top ** config.soil_evap_resistance_exp).astype(
            soil_evap_demand.dtype)
        soil_evap_demand = jnp.where(
            soil_evap_demand > 0.0, soil_evap_demand * _beta_surf, soil_evap_demand)
    # Water available to bare-soil evaporation uses the THROUGHFALL (infil_rain),
    # not raw precip, since interception removed the intercepted part upstream.
    max_soil_evap = jnp.maximum(
        extractable_water / dt + infil_rain + melt_rate, 0.0)
    if _water_store:
        max_soil_evap = max_soil_evap + state.surface_water * rho_w / dt
    # The canopy's own stores supply the wet-leaf evaporation (phase 2 below), so a
    # frozen or dry root zone does not block it.  It is reserved here, outside the
    # soil cap and the bare/root partition below (whose canopy share excludes it),
    # and never funds transpiration or bare-soil evaporation.  The canopy solve
    # already holds this flux to the stores (``_store_limited_fwet``), so they pay
    # all of it; of the two minima the first only keeps the excess of Penman-
    # Monteith's expansion with the soil, the second lets dew elsewhere in the
    # column offset the draw.
    _wet_leaf = _canopy_snow_on or _do_intercept
    _snow_reserved = _liq_reserved = 0.0                  # kg m-2 s-1
    if _wet_leaf:
        _snow_av = _snocan_mid if _canopy_snow_on else 0.0
        _liq_av = _W_int if _do_intercept else 0.0
        _wet_evap = jnp.minimum(
            jnp.minimum(surface_out.LE_wet_canopy / _L_v_T, (_snow_av + _liq_av) / dt),
            jnp.maximum(soil_evap_demand, 0.0))
        if _canopy_snow_on:
            if surface_out.Tf_Sun is None or surface_out.Tf_Sh is None:
                raise ValueError("canopy_snow needs the two-leaf leaf temperatures")
            _cs = config.canopy_snow
            _fs = 0.5 if surface_out.fSun is None else surface_out.fSun
            _cold = canopy_cold_weight(
                _fs * surface_out.Tf_Sun + (1.0 - _fs) * surface_out.Tf_Sh,
                constants.T_freeze, _cs.temperature_width_K)
            _dem_wet = _wet_evap * dt                     # kg m-2
            _snow_supply, _ = split_wet_evap(
                _cold * _dem_wet, (1.0 - _cold) * _dem_wet, _snow_av,
                jnp.broadcast_to(_liq_av, _snow_av.shape), _cs.relative_width)
            # The smooth split can fall short of the demand by width/4 of a store;
            # the bounds make the two draws add up to it, each within its store.
            _snow_reserved = jnp.clip(_snow_supply, _dem_wet - _liq_av,
                                      jnp.minimum(_dem_wet, _snow_av)) / dt
        _liq_reserved = _wet_evap - _snow_reserved
        soil_evap_demand = soil_evap_demand - _wet_evap
    soil_evap = jnp.minimum(soil_evap_demand, max_soil_evap)
    _evaporates = soil_evap_demand > 0.0
    _met = jnp.where(                                     # part of the demand allowed [-]
        _evaporates, soil_evap / jnp.where(_evaporates, soil_evap_demand, 1.0), 1.0)

    # --- Root water uptake partition ---
    # ``soil_flux`` is the L_v soil / plant-water stream ONLY: the snowpack
    # already swallowed the sublimation / frost stream (``sublim_actual``)
    # upstream, so routing any of it through ``flux_top`` would double-count the
    # mass (codex iter-23 stop-time review).  Within this stream a negative value
    # is dew / downward deposition on bare soil, which routes ENTIRELY to
    # ``flux_top`` (transpiration sink = 0) so the column water budget closes;
    # vegetated-fraction dew on a snow-free cell is treated as bare-soil input
    # (of the dew, only canopy-air condensation wets the leaf store).
    #
    # Bare-soil-top vs root-sink partition: the snow-free MIXED stream (bare-soil
    # surface evaporation + transpiration) is split by the root-zone wetness
    # ``f_veg`` heuristic, sending (1 - f_veg) through the top boundary.  OVER SNOW
    # the soil stream is PURE canopy transpiration — the below-canopy ground
    # component (LE_soil) has already sublimated from the pack — so it must be
    # drawn from the ROOT ZONE in full (transp_frac = 1), never partly through the
    # top-soil boundary (which would corrupt the surface water balance under
    # snow).  SimpleSEB over snow leaves soil_flux == 0, so the branch is a no-op
    # for it.
    f_veg = jnp.clip(w_frac_rz, 0.0, 1.0)
    _le_canopy_part = surface_out.LE_canopy
    if _wet_leaf and _le_canopy_part is not None:
        _le_canopy_part = _le_canopy_part - _wet_evap * _L_v_T
    if _partial_cover:
        # The soil stream is transpiration plus the snow-FREE share of the ground
        # latent, split like any snow-free cell.
        # (energy of the ground's snow-free water: LE_soil less the snow share
        # charged L_s inside the solve; (1 - f) LE_soil when that charge is L_leaf)
        _le_soil = (None if surface_out.LE_soil is None
                    else surface_out.LE_soil - _E_snow_ground * _L_s_T)
        evap_bare, evap_transp = _partition_latent_root_top(
            soil_evap, jnp.zeros_like(has_snow), f_veg,
            _le_canopy_part, _le_soil)
    else:
        evap_bare, evap_transp = _partition_latent_root_top(
            soil_evap, has_snow, f_veg,
            _le_canopy_part, surface_out.LE_soil)

    # --- Canopy interception, phase 2: the stores pay the wet-leaf evaporation --
    # The canopy energy balance already computed that flux (``surface_out.
    # LE_wet_canopy``, the fwet share of the boosted LE: a real interception loss,
    # not re-labelled transpiration).  CLM5 CanopyFluxesMod 1257-1272: leaves at or
    # below freezing (CLM's one t_veg; here the sunlit-fraction-weighted mean leaf
    # temperature) draw snow first then liquid, warmer leaves the reverse.  What the
    # stores cannot supply stays with the soil, so precip - ET - runoff closes.
    W_canopy_new = state.W_canopy
    W_canopy_snow_new = state.W_canopy_snow
    _E_canopy_snow = jnp.zeros_like(evap_transp)   # canopy-snow sublimation [kg m-2 s-1]
    if _wet_leaf:
        soil_evap = soil_evap + _wet_evap
        if _canopy_snow_on:
            W_canopy_snow_new = _snocan_mid - _snow_reserved * dt
            _E_canopy_snow = _snow_reserved
        if _do_intercept:
            W_canopy_new = jnp.maximum(_W_int - _liq_reserved * dt, 0.0)
    else:
        _wet_evap = jnp.zeros_like(evap_transp)

    # Canopy dew frosts the pack (L_s) but was charged L_leaf: the ground heat flux
    # pays the difference, whether or not the pack capped the sublimation beside
    # it.  Ground snow is charged L_s inside the solve and SimpleSEB charges L_s,
    # so they add nothing.  Sign: W/m^2, positive = INTO the column (frost warms).
    _sublim_cost = _dew_to_snow * (1.0 - _L_s_T / _L_v_T)

    if layered:
        # FINAL combined pack+soil solve with the converged ground flux (plus the
        # sublimation cost), then melt / refreeze by enthalpy and percolation.
        # Soil temperature is solved BEFORE the soil hydrology here (CLM5 order)
        # because the pack's drainage feeds the Richards top flux; the bulk branch
        # keeps its post-hydrology solve below.
        C_s, coeff_s, rb_s = snow_thermal_props(pack, scc, f_pack, config.land_albedo.snow_depth_crit)
        # Two-leaf canopy with implicit_ground_flux: its one flux G was evaluated at the
        # cover-blended ground T_ref; SimpleSEB's Robin term at the start-of-step tops.
        # Sub-stepped with freeze/thaw like the bulk solve: in one 1800 s step at the
        # apparent heat capacity of its start, a 3 mm layer near 0 C takes up far
        # more heat than its ice can use and overshoots by 20-40 K.
        _G0 = G_surface + _sublim_cost
        _standing = None if not _water_store else (
            state.surface_water,
            beside_snow(covered_fraction(state.surface_water, land_params.topographic_slope_deg),
                        f_pack, config.surface_water_smoothing),
            config.surface_water_smoothing,
            None if _bare_light is None else surface_out.surface_conductance * (
                constants.T_freeze - surface_out.surface_conductance_T_ref) - _G0 - _bare_light)
        T_pack_solved, T_soil_new, _robin_flux, *_unfrozen = solve_snow_soil_thermal(
            pack.T, C_s, coeff_s, rb_s, f_pack, T_soil, theta, grid,
            config.hydraulics, config.thermal, _G0, dt,
            surface_conductance=surface_out.surface_conductance,
            T_snow_top_ref=T_pack_top_ref,
            skin_ref=surface_out.surface_conductance_T_ref,
            n_substeps=(FINAL_THERMAL_SUBSTEPS
                        if config.thermal.enable_freeze_thaw else 1),
            return_robin_flux=True, pond=_standing, own_light=_own_light)
        snow_T_top_excess = jnp.maximum(
            T_pack_solved[:, 0] - constants.T_freeze, 0.0)
        # Ground heat flux the column actually received [W/m^2].  The semi-implicit
        # (Robin) part it did not take leaves to the atmosphere as sensible heat
        # (#2542; see the bulk branch's final solve).  Sign: _robin_flux > 0 = the
        # surface lost more than the explicit balance (less INTO the column, more
        # UP); SH positive up.
        snow_ground_heat_applied = _G0 - _robin_flux + _mass_heat
        shflx = shflx + _robin_flux
        pack = pack._replace(T=T_pack_solved)
        if _water_store:
            # What froze joins the pack; its heat of fusion went into the soil row above.
            _standing_water = _unfrozen[0]
            _pond_ice = (state.surface_water - _standing_water) * rho_w              # kg/m2
            pack = snow_add_base_ice(pack, _pond_ice)
            snow_advected_heat = snow_advected_heat + _pond_ice * constants.L_f  # latent-ok: reference energy definition
        pack, snow_drainage, snow_drainage_heat = snow_phase_and_percolate(pack, scc)
        snow_drain_sensible = None   # handed to the soil only with freeze/thaw (below)
        # Meltwater leaves the pack base into the soil top (no sensible heat,
        # the same convention as rain infiltration).
        melt_rate = melt_rate + snow_drainage / dt
        snow_new = total_water(pack)
        if scc.albedo != "age":
            _falls = _get(land_params, "soot_dust_deposition", jnp.zeros((ncol, 2)))   # kg/m2/s
            pack = snow_grains(pack, snow_cover_fraction(snow_new, config.land_albedo),
                               T_soil_new[:, 0], dz[0], *(_falls.T * dt), dt, scc)
        snow_age_new = update_snow_age(
            snow_new, snow_age, snow_to_ground, dt, T_snow=T_surface,
            age_activation_K=config.land_albedo.snow_age_activation_K)
    flux_top = (infil_rain + melt_rate - evap_bare) / rho_w

    E_pot_transp = jnp.maximum(evap_transp, 0.0) / rho_w
    weight = (root_frac * beta_root  # both are (ncol, n_layers)
              if _tiles is None else _root_types)
    weight_sum = jnp.sum(weight, axis=-1, keepdims=True)
    weight_norm = weight / jnp.maximum(weight_sum, 1e-20)
    if _tiles is not None:   # each type draws its share of the transpiration by its own roots
        weight_norm = jnp.sum(_drawn_by[:, :, None] * weight_norm.reshape(
            ncol, _n_types, -1), axis=1)
    sink = weight_norm * E_pot_transp[:, None] / dz[None, :]
    if _hydraulics:   # what each layer gives to (or, drier than the root, gets from) the roots
        sink = jnp.sum(layer_uptake(
            (_drawn_by * E_pot_transp[:, None]).reshape(-1) * rho_w, _tiles.share.reshape(-1),
            _k_root, _psi_types, grid.z_node).reshape(ncol, _n_types, -1), axis=1) / (
                rho_w * dz[None, :])

    # --- Frozen-soil ice impedance (CLM5 IceImpedance), freeze/thaw lanes only ---
    # At start-of-step T and water, held for the step.  Off -> original Richards path.
    _log_imped = (soil_ice_log_impedance(T_soil, theta, config)
                  if config.thermal.enable_freeze_thaw else None)

    # --- Richards equation (+ coupled surface ponding cell, #671) ---
    _pond, _richards = state.surface_water, config.richards
    if _water_store:
        # The store decides what enters the soil; what the soil then refuses returns to it.
        _reaches = (infil_rain + melt_rate) / rho_w
        _store, flux_top, _overland = surface_water_step(
            _standing_water, jnp.maximum(_reaches, 0.0),
            evap_bare / rho_w - jnp.minimum(_reaches, 0.0),
            infiltration_capacity(config.hydraulics.K_sat, _log_imped, grid.z_interface,
                                  land_params.saturated_area, config.surface_water_smoothing),
            land_params.saturated_area, land_params.topographic_slope_deg, _w_ground_snow, dt,
            config.surface_water_smoothing)
        _pond, _richards = jnp.zeros_like(_store), _richards._replace(pond_max=jnp.inf)
    _ice = None
    if config.thermal.enable_freeze_thaw and config.thermal.supercooled is not None:
        # CLM5: only the liquid water moves, by its own suction; the ice stays where it is.
        _liquid = jnp.minimum(theta, jnp.maximum(
            liquid_water_content(T_soil, theta, config.thermal)[0], least_liquid(config.hydraulics)))
        _from_ice = ice_drawn_by_evaporation(
            theta[:, 0], _liquid[:, 0], -flux_top * dt / dz[0], _richards.ice_smoothing)
        _ice = (theta - _liquid).at[:, 0].add(-_from_ice)                                     # m3/m3
        psi, theta_moves = psi_from_theta(_liquid, hydraulics_beside_ice(
            config.hydraulics, _ice, _richards.ice_smoothing)), _liquid
    # The surface solve took the pore humidity of the START of the step.  The ground's
    # evaporation is taken at the humidity of the END here, solved with the water (see
    # solve_richards); its latent heat differs from the surface solve's like any demand
    # the soil does not meet: through the sensible heat, below.  In frozen soil both
    # humidities are those over the liquid water; the ice gives its share of the start.
    _evap_slope = None if surface_out.E_bare_slope is None else (
        surface_out.E_bare_slope * _per_humidity * _met / rho_w)
    _flux_solve = flux_top if _ice is None else flux_top + _from_ice * dz[0] / dt
    richards_out = solve_richards(
        psi, theta if _ice is None else theta_moves, grid,
        config.hydraulics, _richards,
        _flux_solve, sink, dt,
        surface_water=_pond,
        log_impedance=_log_imped,
        ice_volume=_ice,
        evap_slope=_evap_slope, T_top=T_soil[:, 0],
    )
    _less_evap = richards_out.flux_top - _flux_solve
    evap_bare = evap_bare - _less_evap * rho_w
    flux_top = flux_top + _less_evap
    richards_out = richards_out._replace(flux_top=flux_top)      # of ice and liquid, as theta below
    if _ice is not None:
        _wet = richards_out.theta_new + _ice
        richards_out = richards_out._replace(
            theta_new=_wet, psi_new=psi_from_theta(_wet, config.hydraulics))
    # Water that entered the soil [kg/m2], past the pond
    _water_in = None if _pond is None else (
        flux_top * rho_w - richards_out.runoff_surface) * dt - rho_w * (
        richards_out.surface_water - _pond)
    if _water_store:
        richards_out = richards_out._replace(
            surface_water=_store + richards_out.surface_water,
            runoff_surface=richards_out.runoff_surface + _overland * rho_w)
    # NB (#671): the former "evaporation water budget closure" — a clip of
    # theta_new to [theta_r, theta_sat] — is removed.  It was a non-conservative
    # band-aid for the old infiltration/evap mismatch; theta_from_psi is now
    # bounded below at theta_r by construction, the coupled surface cell carries
    # the ponded excess, and the mixed-form solve closes the water budget.

    # --- Realised soil / plant-water evaporation (what the soil actually gave) ---
    # A draw the dry column cannot supply (bare-soil top flux or root sink) ends
    # at the Richards psi dry floor, which REFILLS it: the soil loses less than
    # the demand (measured: 0.51 of a 0.8 mm/d desert demand was refilled).  The
    # evaporation handed to the atmosphere is therefore the demand minus that
    # refill (``richards_out.refill``, bounded by the solver's draw, so a negative
    # or non-draw residual is never turned into evaporation or dew; the solver
    # takes non-draw created water back out of the soil).  Draws are NOT pre-capped by
    # start-of-step layer water: that would also cut legitimate capillary supply
    # from moister layers below (-3.7% of a moist-subsoil day's ET, measured).
    # Transpiration is rebuilt from the sink the solve received, so a column with
    # zero root weight reports none.  Units: kg m-2 s-1, positive = upward.
    evap_transp = rho_w * jnp.sum(sink * dz[None, :], axis=-1)
    soil_evap = evap_bare + evap_transp + _wet_evap - richards_out.refill * rho_w / dt

    # --- Combine the two phase streams ---
    # Total vapour mass leaving the surface = pack sublimation + soil / plant
    # evaporation; total latent energy = their L_s / L_v weighted sum.
    #
    # X = lhflx - lhflx_actual has two parts.  UNMET demand -- latent energy the
    # surface solve spent on evaporation the reservoirs could not supply
    # (snow-pack cap, SimpleSEB bare-soil resistance, Richards dry-floor refill)
    # -- leaves as SENSIBLE heat to the air, the CLM/CTSM rule (SoilFluxesMod:
    # "conserve total energy flux", eflx_sh_grnd += (demand - limit)*htvp;
    # t_grnd is not re-solved).  The SUBLIMATION COST of snow charged below
    # L_s -- since #1875 only canopy dew frosting the pack (charged L_leaf);
    # the ground's snow pays L_s inside the solve -- stays in the ground heat
    # flux (warms it under frost; see above).
    # The land boundary still closes: Rn = (SH + X_unmet) + LE_actual
    # + (G + X_sublim).
    # Previously X went into G, i.e. into the ~3 mm top soil layer with no skin
    # re-solve: 85-160 W/m2 at midday over dry desert, top soil 336-351 K, and
    # the overheated columns then failed their canopy solve and were held.
    # CTSM applies this to its snow/urban caps; the refill is our analogue.
    # Sign: positive up for SH/LE; X < 0 (delivery above demand) lowers SH.
    lhflx_actual = sublim_actual * _L_s_T + soil_evap * _L_v_T
    evap_excess_energy = lhflx - lhflx_actual
    shflx = shflx + (evap_excess_energy - _sublim_cost)
    if _canopy_snow_on:
        # Canopy snow sublimates at L_s, but the leaf balance charged L_leaf
        # (CLM5 charges hvap and drops the fusion term): the vapour leaves with
        # its full latent heat and the sensible flux pays the difference, so
        # Rn - G = SH + LE is unchanged (RULE 0).
        _cs_fusion = (_L_s_T - _L_v_T) * _E_canopy_snow
        lhflx_actual = lhflx_actual + _cs_fusion
        shflx = shflx - _cs_fusion

    if layered:
        if config.thermal.enable_freeze_thaw:
            # Soil freeze/thaw: the solve left every layer on its freezing curve at
            # the start-of-step water; the water Richards moved brings its heat now.
            # Pack + soil energy closes exactly (to float64 roundoff in tests) with
            # the heat of the water that crossed the column's boundary; the surface
            # flux stays the one booked by the solve.
            # The pack's drainage leaves it with c_liq (T - T_freeze) + L_f per
            # kg; the L_f of what the soil takes in is booked with the moved water.
            # The sensible part (nonzero only from an all-liquid layer above
            # T_freeze) goes to the top soil layer for the share of the surface
            # water the soil accepts; the surface runoff carries its own share away.
            snow_drain_sensible = drainage_heat_to_soil(
                # T_freeze reference
                snow_drainage_heat - constants.L_f * snow_drainage,  # latent-ok: reference energy definition
                richards_out.runoff_surface, infil_rain + melt_rate)
            # Water counts from 0 degC, as for the air and the ocean.  Rain and the pond enter
            # at the air's temperature (the pond holds no heat of its own: the air pays when
            # the water goes into the soil), melt water at 0 degC; the ground's evaporation
            # and the roots take water at the temperature of its layer, drainage at that of
            # the lowest.  Water the dry floor supplied (refill) went through no surface.
            # Dew has the temperature of the top layer, on which it falls.
            # Only what crosses the surface on balance counts: water that evaporates from a
            # pond or from this step's rain was never in the soil and takes no heat from it.
            _as_air = jnp.maximum(infil_rain, 0.0) * dt + rho_w * (
                _standing_water if _water_store else state.surface_water)      # liquid alone
            _dew = jnp.maximum(-evap_bare, 0.0) * dt
            _on_top = _as_air + melt_rate * dt + _dew
            _top_heat = _dew * (T_soil_new[:, 0] - constants.T_freeze) + _as_air * (
                jnp.maximum(forcing.T_lowest, constants.T_freeze) - constants.T_freeze)
            _drawn = rho_w * (dt * sink * dz - richards_out.refill_roots)           # kg/m2
            T_soil_new, _moved_sensible, _drained = add_moved_water_heat(
                T_soil_new, theta, richards_out.theta_new,
                _water_in + rho_w * (richards_out.refill
                                     - jnp.sum(richards_out.refill_roots, axis=-1)),
                _drawn,
                snow_drain_sensible, grid, config.hydraulics, config.thermal, dt,
                offered=(_on_top, _top_heat))
            # What came with the rain and left with the vapour the air pays or gets, in this
            # step; what drained goes to the river, with the pack's share of the runoff.
            # Sign: + = into the soil, SH + = up.
            _air_heat = (_moved_sensible + _drained) / dt
            shflx = shflx - _air_heat
            snow_ground_heat_applied = snow_ground_heat_applied + _air_heat
            _rain_capacity = _rain_capacity + (
                config.thermal.C_water_vol / rho_w * jnp.maximum(_water_in, 0.0)
                * _fresh * jnp.maximum(infil_rain, 0.0) / jnp.maximum(_on_top, 1.0e-12))
            surface_out = surface_out._replace(runoff_heat=(
                _drained + snow_drainage_heat
                - constants.L_f * snow_drainage  # latent-ok: reference energy definition
                - snow_drain_sensible) / dt)

    # --- Soil thermal diffusion (final, with converged G) ---
    # Semi-implicit surface conductance (Robin BC): the SimpleSEB scheme returns a
    # linearised lambda = -dG/dT_sfc that makes the surface energy balance's
    # T_sfc-dependence implicit here, removing the explicit-coupling large-dt/thin-
    # top-layer instability.  None for the two-leaf canopy (its Newton closure owns
    # the coupling) and for slab builds that leave it unset -> explicit BC, unchanged.
    if not layered:
        G_surface = G_surface + _sublim_cost
        # Fusion heat of the ice change Richards made at fixed T (evaluated at the
        # start-of-step T the apparent heat capacity uses).
        _fusion_source = (
            moisture_fusion_heat_source(
                T_soil, theta, richards_out.theta_new, dz,
                config.thermal, dt)
            if config.thermal.enable_freeze_thaw else None)
        _thermal_kw = dict(
            surface_conductance=surface_out.surface_conductance,
            layer_source=_fusion_source,
            n_substeps=(FINAL_THERMAL_SUBSTEPS
                        if config.thermal.enable_freeze_thaw else 1),
        )
        if _snow_node:
            # End-of-step snow mass: snowfall, melt and sublimation enter the
            # node at its start-of-step temperature (see
            # solve_snow_node_soil_thermal).  A pack created this step (no snow
            # at the start of the step, after the stored-heat melt) starts at
            # the top-soil temperature capped at freezing, the same rule as a
            # restart without a node: snow cannot arrive warmer than T_freeze.
            _T_start = jnp.where(snow > 0.0, T_snow0,
                                 jnp.minimum(T_soil[:, 0], constants.T_freeze))
            _G_node = G_surface
            _lam = _thermal_kw.pop("surface_conductance")
            if _lam is not None:
                # Semi-implicit surface: the flux that is consistent
                # with the capped skin of the tentative node + soil solve on the
                # start-of-step state (as the two-leaf Picard callback), applied
                # explicitly below like the canopy's.  The scheme's G holds at
                # the skin it was evaluated at: SimpleSEB's start-of-step skin,
                # the canopy's own last ground temperature.
                _T_ref = surface_out.surface_conductance_T_ref
                _G_node, _ = snow_node_robin_ground_flux(
                    G_surface, _lam, T_surface if _T_ref is None else _T_ref,
                    T_snow0, _on_node(snow), T_soil, theta, grid, config.hydraulics,
                    config.thermal, dt, snow_cover=_on_node(f_snow),
                    empty_cover_swe=config.land_albedo.snow_depth_crit)
                # Semi-implicit correction -> sensible heat to the air (#2542,
                # same booking and sign as the snow-free arm below): the column
                # receives _G_node = G_surface - R explicitly, so R is exactly
                # the flux withheld from it (no sub-step mean needed).  R > 0 =
                # less INTO the column, more UP; SH positive up.
                shflx = shflx + (G_surface - _G_node)
            _leaf_heat = 0.0
            if _canopy_snow_on:
                # Snow on leaves holds no heat, but the node takes every kilogram
                # at _T_start.  Give back the cold content [J/m2] of what slid
                # off the leaves, so that moving snow inside the land creates none.
                _slid = snow_to_ground - precip_snow_eff * (1.0 - canopy_snow_catch(_vai_cs))
                _leaf_heat = _on_node(constants.c_pi * _slid * dt
                                      * (constants.T_freeze - _T_start))
            T_snow_new, T_soil_new = solve_snow_node_soil_thermal(
                _T_start, _on_node(snow_new), T_soil, richards_out.theta_new, grid,
                config.hydraulics, config.thermal,
                _G_node + (_store_heat + _leaf_heat) / dt, dt,
                # Same cover as the canopy closure that produced G (as the
                # layered pack's final solve); the exported skin re-evaluates it.
                snow_cover=_on_node(f_snow),
                empty_cover_swe=config.land_albedo.snow_depth_crit, **_thermal_kw)
        elif surface_out.surface_conductance is None:
            T_soil_new = solve_soil_thermal(
                T_soil, richards_out.theta_new, grid,
                config.hydraulics, config.thermal,
                G_surface, dt, **_thermal_kw)
        else:
            # Two-leaf canopy with implicit_ground_flux: G was evaluated at the
            # canopy's own ground temperature T_ref (last Picard pass), not at
            # the start-of-step top layer the solve linearises about, so shift
            # it there first (CLM5 eq. 2.6.15); the shift, like the Robin
            # correction, is energy the soil did not take and goes to SH below.
            # Sign: positive = INTO the soil; SH positive up.
            _G_in = G_surface
            if surface_out.surface_conductance_T_ref is not None:
                _G_in = G_surface + surface_out.surface_conductance * (
                    surface_out.surface_conductance_T_ref - T_soil[:, 0])
                shflx = shflx + (G_surface - _G_in)
            T_soil_new, _robin_flux = solve_soil_thermal(
                T_soil, richards_out.theta_new, grid,
                config.hydraulics, config.thermal,
                _G_in, dt, return_robin_flux=True, **_thermal_kw)
            # Semi-implicit correction -> sensible heat to the air (#2542).
            # The column received G_surface - _robin_flux, while SH/LE/LW
            # were charged at the start-of-step skin temperature, so the
            # difference must leave the land or the exchange does not close:
            #   Rn = (SH + X_unmet + R) + LE_actual + (G + X_sublim - R).
            # All of it goes to SH, the CLM "conserve total energy flux"
            # rule used for X_unmet above: this step's radiation is already
            # computed, and a latent share would need a vapour mass the
            # hydrology (already run) did not draw.  Sign: _robin_flux > 0 =
            # the skin warmed, the surface lost more (less INTO the soil,
            # more UP); SH positive up.  Linear in the solved temperatures
            # (no switch).  Step-mean over the solve's sub-steps.
            # Rn here is the scheme's, with longwave emitted at the
            # START-of-step skin temperature.  The exported post-step lw_up /
            # skin temperature are the boundary of the atmosphere's NEXT
            # radiation call, where the next land step charges the same
            # emission; they carry none of this step's correction.
            # KNOWN LIMITATION: the latent share (lambda_lh * dT) is exported
            # as sensible, not latent, heat (energy and water both close; the
            # Bowen ratio of the correction is not preserved).
            shflx = shflx + _robin_flux
    if not _snow_node:
        T_snow_new = None

    # --- Advance the growth temperature (only when state carries it) ---
    if state.TgC is not None:
        TgC_new = advance_TgC_ema(state.TgC, forcing.T_lowest, dt, (
            CLM5_TGC_EMA_TAU_S if has_clm5_plants(config) else TGC_EMA_TAU_S))
    else:
        TgC_new = None

    # --- Build new state ---
    # Preserve the INPUT state's precision.  The Richards + soil-thermal solves run
    # in an internal working precision that is float64 whenever the hydraulics config
    # carries float64 params (x64 enabled), even for a float32 coupled land state — so
    # cast each updated leaf back to its input dtype.  Without this the multilayer step
    # returns float64 leaves for a float32 carry and the driver's lax.scan rejects the
    # segment ("carry input/output dtypes must match").  No-op for a uniform-precision
    # (offline / test) state, where input dtype == working dtype.
    def _match(new, old):
        # Cast an updated leaf back to its input dtype (None-safe on either side —
        # e.g. TgC is None for the SimpleSEB scheme).
        if new is None or old is None:
            return new
        return new.astype(old.dtype)

    # Banded glacier discharge + ablation ice meltwater (``cap_runoff``) leave via the
    # runoff/freshwater path WITHOUT infiltrating (glacier outflow, not soil water).
    runoff_surface_total = richards_out.runoff_surface + cap_runoff
    new_state = MultiLayerLandState(
        T_soil=_match(T_soil_new, state.T_soil),
        psi_soil=_match(richards_out.psi_new, state.psi_soil),
        theta_soil=_match(richards_out.theta_new, state.theta_soil),
        runoff_surface=_match(runoff_surface_total, state.runoff_surface),
        runoff_subsurface=_match(richards_out.runoff_subsurface,
                                 state.runoff_subsurface),
        snow_depth=_match(snow_new, state.snow_depth),
        snow_age=_match(snow_age_new, state.snow_age),
        TgC=_match(TgC_new, state.TgC),
        surface_water=_match(richards_out.surface_water,   # coupled ponding cell (#671)
                             state.surface_water),
        snow_bands=_match(snow_bands_new, state.snow_bands),
        snow_age_bands=_match(snow_age_bands_new, state.snow_age_bands),
        ice_bands=_match(ice_bands_new, state.ice_bands),
        # CLM-ML canopy carry is a NamedTuple pytree (not a dtype-castable leaf),
        # so it bypasses ``_match``; ``None`` for the non-canopy schemes.
        canopy_state=canopy_state_new,
        # Intercepted-water store: structure-preserving — an array in, an array
        # out (updated on the two-leaf interception path, else carried), a
        # ``None`` in stays ``None``.  ``_do_intercept`` already requires the
        # store to exist, so an active interception step never introduces the
        # store (no ``None`` -> array carry-structure change under a scan).
        W_canopy=(_match(W_canopy_new, state.W_canopy)
                  if state.W_canopy is not None else None),
        # Intercepted canopy snow (CLM5 snocan): same structure rule.
        W_canopy_snow=(_match(W_canopy_snow_new, state.W_canopy_snow)
                       if state.W_canopy_snow is not None else None),
        # Canopy warm-start cache.  Carried ONLY when the incoming state already
        # carries it, so the pytree structure is invariant under a ``lax.scan``
        # (a None -> array transition mid-scan would be a carry-structure
        # change).  ``surface_out.canopy_x`` is None for every non-canopy
        # surface scheme, in which case the cache is dropped.
        canopy_x=(_match(surface_out.canopy_x, state.canopy_x)
                  if (state.canopy_x is not None
                      and surface_out.canopy_x is not None) else None),
        snow_ice_layers=(_match(pack.swe_ice, state.snow_ice_layers)
                         if layered else state.snow_ice_layers),
        snow_liq_layers=(_match(pack.swe_liq, state.snow_liq_layers)
                         if layered else state.snow_liq_layers),
        snow_T_layers=(_match(pack.T, state.snow_T_layers)
                       if layered else state.snow_T_layers),
        snow_rho_layers=(_match(pack.density, state.snow_rho_layers)
                         if layered else state.snow_rho_layers),
        T_snow=_match(T_snow_new, state.T_snow),
        **({f"snow_{k}_layers": _match(getattr(pack, k), getattr(state, f"snow_{k}_layers"))
            for k in ("radius", "soot", "dust")}
           if layered and pack.radius is not None else {}),
    )

    # --- Post-step surface state for coupler ---
    T_surface_new = T_soil_new[:, 0]
    # Radiative / humidity skin: the snow-blended surface on the layered branch
    # and with the snow thermal node (post-step cover; the node enters at most
    # at freezing, a pack's heat above T_freeze is melt released at the next
    # step start), the top soil layer otherwise.  The carbon cycle keeps the
    # soil-top temperature.
    if layered:
        T_skin_new = _snow_skin(
            pack, T_surface_new,
            _on_node(snow_cover_fraction(snow_new, config.land_albedo)))
    elif _snow_node:
        T_skin_new = _node_skin(
            T_snow_new, T_surface_new,
            _on_node(snow_cover_fraction(jnp.maximum(snow_new, 0.0), config.land_albedo)),
            config.thermal)
    else:
        T_skin_new = T_surface_new
    # Re-brighten the snow-free base with the END-of-step top-layer moisture so the albedo
    # handed to the coupler (drives the next radiation step) is consistent with the updated
    # T_surface_new / snow_new state — the pre-step ``albedo_land`` used start-of-step theta.
    albedo_land_post = _albedo_base + dry_soil_brightening(
        richards_out.theta_new[:, 0], config.land_albedo)

    bands_new = bands_start = None
    if bands is not None:
        # Post-step banded albedo + up-welling LW for the atmosphere: the SAME
        # flux-weighted band radiation as the pre-step (gap 1), so the coupler sees a
        # consistent albedo (alpha_eff) and banded LW emission (not a cell-mean value).
        band_rad_new = _band_radiation(
            T_surface_new, albedo_land_post, snow_bands_new, snow_age_bands_new,
            ice_bands_new)
        alpha_new = band_rad_new.alpha_eff
        lw_up_new = band_rad_new.lw_up_agg
        alpha_start = _band_radiation(
            T_surface, albedo_land, state.snow_bands, state.snow_age_bands,
            ice_bands_in).alpha_eff
    else:
        def _export_albedo(theta_top, base, snow_x, snow_age_x, snocan_x, T_soil_x, depth_x,
                           pack_x):
            """Albedo exported for a state: what the next step absorbs with."""
            if _alpha_applied is not None:
                # Same bands, same snow layering, POST-step snow and soil water:
                # the export feeds the NEXT radiation call, whose canopy will
                # absorb with the post-step state (codex).  Absorption this step
                # used the pre-step bands (``_alpha_applied``); the two differ only
                # by one step's snow and top-layer water change.
                lp_x = rewet_soil_bands(_lp_soil, theta_top)
                band = _snowy_ground(
                    snow_x, snow_age_x, _snow_by_band if pack_x is None else
                    _pack_albedo(pack_x, lp_x, forcing, config), lat, config)

                def light(ib, a, f_dif=None):
                    if not config.canopy_snow_masking:
                        return band(a, ib, _diffuse_share(forcing, ib) if f_dif is None else f_dif)
                    return _canopy_masked_band(
                        band, lp_x, LAI_override, snow_x, config, ib, forcing,
                        snocan=snocan_x if _canopy_snow_on else None,
                        T_soil=T_soil_x, z_interface=grid.z_interface, f_dif=f_dif,
                        depth=depth_x)(a)
                base = (lp_x.ALB_VIS, lp_x.ALB_NIR)
                alpha = broadband_albedo(*(light(ib, a) for ib, a in enumerate(base)),
                                         _sw_scheme)
                if not config.albedo_by_band:
                    return alpha
                return alpha, jnp.stack([light(ib, a, f_dif) for ib, a in enumerate(base)
                                         for f_dif in (0.0, 1.0)], axis=-1)
            if getattr(_lp_soil, "ALB_VIS_DRY", None) is not None:
                # Two-leaf without snow layering: the soil bands at the state's
                # water, i.e. what the next step absorbs with (same hand-off as
                # above, minus snow).
                lp_x = rewet_soil_bands(_lp_soil, theta_top)
                return broadband_albedo(lp_x.ALB_VIS, lp_x.ALB_NIR, _sw_scheme)
            if config.snow_albedo_feedback and lat is not None:
                # Per-cell base albedo (CLM PFT / trainable), consistent with the SEB.
                return compute_land_albedo(
                    lat, snow_x, snow_age_x, config.land_albedo,
                    base_albedo=jnp.broadcast_to(base, T_surface_new.shape))
            if forcing.sw_net is not None and isinstance(
                    config.surface_scheme, TwoLeafCanopyConfig):
                # its own: surface_out has that of the light it was given
                return broadband_albedo(*canopy_band_albedo(_lp_soil, ncol), _sw_scheme)
            return surface_out.albedo

        alpha_new = _export_albedo(richards_out.theta_new[:, 0], albedo_land_post,
                                   snow_new, snow_age_new, W_canopy_snow_new,
                                   T_soil_new, pack_thickness(pack) if layered else None,
                                   pack if layered else None)
        alpha_start = _export_albedo(theta[:, 0], albedo_land, state.snow_depth,
                                     snow_age, state.W_canopy_snow, state.T_soil,
                                     _pack_depth(state, config), None)
        if config.albedo_by_band:
            (alpha_new, bands_new), (alpha_start, bands_start) = alpha_new, alpha_start
        # lw_up recomputed with post-step surface T and surface scheme's
        # effective emissivity (canopy RT vs scalar land emissivity).
        _, _, lw_up_new = surface_radiation_fluxes(
            forcing.sw_down, forcing.lw_down, T_skin_new, alpha_new,
            emissivity,
        )

    # --- Post-step q_surface ---
    # Reuse the same Audit #6 / Iter-65 range floor as the pre-step branch
    # above (now inside root_zone_beta_soil) so degenerate PFT cells cannot
    # blow up beta_soil_new propagating into the q_surface reported back to
    # the atmosphere.  Computed UNCONDITIONALLY (not folded into the
    # non-canopy branch): the carbon cycle below consumes ``beta_soil_new``
    # for EVERY surface scheme, including CLM-ML canopy — moving it inside
    # ``else`` leaves it undefined for canopy + carbon runs.  theta_wp_c /
    # theta_fc_c are already (ncol,), so use the spatial path.
    theta_new = richards_out.theta_new
    beta_soil_new, _ = root_zone_beta_soil(
        liquid_soil_water(theta_new, T_soil_new, config), root_frac, theta_wp_c, theta_fc_c, config.beta_min,
        spatial=True,
    )
    # SimpleSEB: stomatal_ratio carries the stomatal limitation through
    # the updated moisture state.  Canopy: stomatal_ratio = 1 (LE is
    # computed from leaf-level gradients, not via beta * q_sat).
    stom_ratio = surface_out.stomatal_ratio
    if stom_ratio is None:
        stom_ratio = jnp.ones_like(beta_soil_new)
    beta_new = stom_ratio * beta_soil_new
    q_sat_liq_new = saturation_mixing_ratio(T_skin_new, forcing.p_surface)
    q_sat_ice_new = saturation_mixing_ratio_ice(T_skin_new, forcing.p_surface)
    has_snow_new = snow_new > 1e-6
    q_sat_sfc_new = jnp.where(has_snow_new, q_sat_ice_new, q_sat_liq_new)
    # Snow that was present when the scheme computed its humidity but melted
    # away during the step leaves that humidity stale on the ICE curve; the
    # end-state reconstruction below is the honest value for that transition.
    _snow_melted_out = (snow > 1e-6) & ~has_snow_new
    if surface_out.q_surface is not None:
        # The surface scheme SOLVED for its own boundary humidity -- CLM-ML's
        # Philip soil relative humidity, the two-leaf canopy's canopy-air
        # humidity q_c (solved through the stomatal + soil + aerodynamic
        # resistance network), or SimpleSEB's bounded gradient form.  Use it.
        # This branch used to be CLM-ML only, and the else-branch OVERWROTE the
        # two-leaf canopy's solved q_c with the product form beta*q_sat -- the
        # resistance physics ran and was then discarded at the boundary (the
        # slab wrapper preserved it; this wrapper did not).  Snow still
        # overrides to the ice-saturation surface.
        q_sfc_new = jnp.where(has_snow_new, q_sat_sfc_new, surface_out.q_surface)
        q_sfc_new = jnp.where(
            _snow_melted_out,
            forcing.q_lowest
            + jnp.where(has_snow_new, 1.0, beta_new)
            * (q_sat_sfc_new - forcing.q_lowest),
            q_sfc_new)
    else:
        # Scheme returned no humidity: reconstruct the bounded GRADIENT form
        # (never the product form -- beta is a flux efficiency, and beta*q_sat
        # manufactures condensation over dry soil; see simple_seb.py).
        beta_effective_new = jnp.where(has_snow_new, 1.0, beta_new)
        q_sfc_new = (forcing.q_lowest
                     + beta_effective_new * (q_sat_sfc_new - forcing.q_lowest))
    if _partial_cover and surface_out.q_surface is not None:
        # Fractional cover: export the humidity the scheme solved its flux with
        # (SimpleSEB's is already f-blended), never the binary ice override,
        # so the exported humidity and the realised flux agree in sign.
        q_sfc_new = surface_out.q_surface
        if surface_out.vapour_conductance is not None:
            # SimpleSEB with separate snow / soil exchange: its area-mean humidity
            # carries the DEMAND vapour flux, which is neither the latent energy
            # (L_s / L_v weighted) nor the REALISED flux after the pack and soil
            # supply limits (a dry soil can turn a net evaporation demand into
            # net frost).  Export the humidity that implies the realised vapour
            # flux through the scheme's own positive conductance: q_air + E / g.
            E_realised = sublim_actual + soil_evap
            q_sfc_new = forcing.q_lowest + E_realised / jnp.maximum(
                surface_out.vapour_conductance, 1e-12)

    # --- Carbon cycle ---
    if config.carbon.scheme != "none":
        lat_arr = lat if lat is not None else jnp.zeros(ncol)
        if surface_out.gpp is not None:
            # Canopy or SimpleSEB+stomata both populate this.
            gpp_override = surface_out.gpp
        else:
            # Neither scheme produced GPP (stomata disabled, carbon=none?).
            # Re-derive via compute_effective_beta on post-step state so
            # the carbon cycle sees a consistent end-of-step GPP.
            _, gpp_override, _ = compute_effective_beta(
                T_surface_new, forcing, beta_soil_new, config, carbon_state,
                dt, land_params=lp)
        carbon_state_new, co2_flux = step_carbon(
            carbon_state, forcing.sw_down, T_surface_new, forcing.co2_ppmv,
            beta_soil_new, lat_arr, doy, forcing.precip_total, config.carbon,
            dt, gpp_override=gpp_override,
            soil_frozen_fraction=soil_frozen_fraction, burning=burning,
        )
    else:
        carbon_state_new = carbon_state
        co2_flux = jnp.zeros(ncol)

    # --- TileResponse ---
    # ``T_sfc`` is the AERODYNAMIC surface temperature for the atmosphere's
    # sensible-heat coupling.  For the two-leaf canopy that is the canopy
    # air-space temperature ``Tc`` (the exchange node, H_tot = rho*cp*(Tc-Ta)/Ra);
    # for SimpleSEB it is the top-soil surface temperature ``T_surface_new``.
    # Static dispatch on the (compile-time) surface-scheme type — feature gating,
    # not data-dependent selection.
    if isinstance(config.surface_scheme, (TwoLeafCanopyConfig, CLMMLCanopyConfig)):
        # For both canopy schemes the coupler must receive the canopy-consistent
        # LW_up (computed inside the canopy RT, not recomputed from post-step soil T)
        # and the aerodynamic canopy-air temperature (not the soil skin T).
        # CLMMLCanopyConfig populates T_canopy_air in _extract_surface_fluxes;
        # fall back to T_surface if absent (should not happen post-Iter 9).
        response_T_sfc = (surface_out.T_canopy_air
                          if surface_out.T_canopy_air is not None
                          else surface_out.T_surface)
        response_lw_up = surface_out.lw_up          # canopy LW_out
    else:
        response_T_sfc = T_skin_new                 # SimpleSEB: surface skin temp
        response_lw_up = lw_up_new                  # recomputed from post-step skin T
    response = TileResponse(
        T_sfc=response_T_sfc,
        # Emission-equivalent canopy temperature for the LW boundary
        # (eps_col*sigma*T_surface^4 = LW_emit); T_sfc above is the aerodynamic
        # (Tc for canopy / top-soil for SimpleSEB) temperature for sensible heat.
        # The tile blend emits with this radiometric T_rad, not the aerodynamic
        # temp, to conserve LW for vegetated cells.
        T_rad=surface_out.T_surface,
        albedo=alpha_new,
        emissivity=surface_out.emissivity,
        z0=surface_out.z0,
        q_surface=q_sfc_new,
        shflx=shflx,
        # Latent heat to the atmosphere = the evaporative/sublimation demand PLUS the
        # blowing-snow sublimation (gap 5): its L_s was charged to the surface energy
        # budget, so it must reach the atmosphere as latent heat (0 when bands off).
        lhflx=lhflx_actual + blow_subl * _L_s_T - _cond_liq * _L_v_T,
        tau_x=tau_x,
        tau_y=tau_y,
        lw_up=response_lw_up,
        u_ocean_sfc=jnp.zeros(ncol),
        v_ocean_sfc=jnp.zeros(ncol),
        co2_flux=co2_flux,
        # Freshwater leaving the column to the ocean = total Richards runoff
        # (surface + subsurface) [kg/m²/s]; closes the coupler water budget.
        freshwater_flux=runoff_surface_total + richards_out.runoff_subsurface,
        # Land does not extract heat or exert stress on the ocean.
        ocean_heat_extraction=jnp.zeros(ncol),
        ocean_stress_x=jnp.zeros(ncol),
        ocean_stress_y=jnp.zeros(ncol),
        # Phase-aware moisture mass flux (up): pack sublimation (``sublim_actual``,
        # L_s) + soil / plant-water evaporation (``soil_evap``, L_v) + the blowing-
        # snow sublimated SWE that left as vapor (gap 5) — so the vapor mass
        # balances the reported latent heat across BOTH phases.
        surface_mass_flux=sublim_actual + soil_evap + blow_subl - _cond_liq,
        # Of that, what left snow (pack, drifting, intercepted) at L_s.
        frozen_mass_flux=sublim_actual + blow_subl + _E_canopy_snow,
        # Land tile does not exchange salt with the ocean directly.
        salt_flux=jnp.zeros(ncol),
        albedo_bands=bands_new,
    )

    # A REVERTED column is reverted atomically (soil, snow, carbon, cache).  An
    # ACCEPTED unsolved column advances its energy and water but keeps its
    # carbon pools and exchanges no CO2: the fallback GPP is the cold state's,
    # not physics, and pools + flux are held as a consistent pair.
    (new_state, response, carbon_state_new, _held_mask, _n_held,
     _fb_mask, _n_fb, _fb_rej_mask, _n_fb_rej) = _hold_unsolved_columns(
        state, new_state, response, surface_out, forcing, config, ncol,
        carbon_old=carbon_state, carbon_new=carbon_state_new,
        fallback_ok=_fallback_ok, albedo=alpha_start, albedo_bands=bands_start)
    if _resorted_heat is not None:           # held columns too: they took the sorted snow
        response = response._replace(shflx=response.shflx + _resorted_heat)
    if _canopy_snow_on:
        # A held column's store and fluxes were reverted: so is its diagnostic.
        surface_out = surface_out._replace(canopy_snow_sublimation=jnp.where(
            _held_mask, 0.0, _E_canopy_snow))
    surface_out = surface_out._replace(
        transpiration=jnp.where(
            _held_mask, 0.0, evap_transp - jnp.sum(richards_out.refill_roots, axis=-1) * rho_w / dt),
        canopy_evaporation=jnp.where(_held_mask, 0.0, _wet_evap - _cond_liq),
        held=_held_mask, n_held=_n_held, fallback=_fb_mask,
        n_fallback=_n_fb, fallback_rejected=_fb_rej_mask,
        n_fallback_rejected=_n_fb_rej,
        soil_unconverged=~richards_out.converged)
    if layered:
        # A held column kept its state: nothing advected, no net heat from above.
        surface_out = surface_out._replace(
            snow_T_top_excess=jnp.where(_held_mask, 0.0, snow_T_top_excess),
            snow_advected_heat=jnp.where(_held_mask, 0.0, (
                snow_advected_heat - snow_drainage_heat
                if snow_drain_sensible is None else
                snow_advected_heat - snow_drainage_heat + snow_drain_sensible
                - _drained)),
            runoff_heat=None if snow_drain_sensible is None else jnp.where(
                _held_mask, 0.0, surface_out.runoff_heat),
            rain_heat_capacity=jnp.where(_held_mask, 0.0, _rain_capacity),
            snow_ground_heat_applied=jnp.where(
                _held_mask, -config.thermal.Q_geothermal, snow_ground_heat_applied))

    return new_state, response, carbon_state_new, surface_out


def drainage_heat_to_soil(drain_sensible, runoff_surface, water_in):
    """Share [J/m2] of the pack drainage's sensible heat ``drain_sensible`` that
    stays with the surface water the soil (or its pond) accepts: the surface
    runoff ``runoff_surface`` [kg/m2/s] takes its proportional share of the
    well-mixed surface input ``water_in`` [kg/m2/s] (rain + meltwater)."""
    accepted = jnp.clip(1.0 - runoff_surface / jnp.maximum(water_in, 1e-30), 0.0, 1.0)
    return accepted * drain_sensible


def _node_skin(T_snow, T_soil_top, f_snow, thermal_config):
    """Snow-node skin ``f*cap(T_snow) + (1-f)*T_soil_top`` (a pack's heat above
    freezing is melt; ``cap`` = :func:`snow_skin_cap`, the smooth
    ``min(T_snow, T_freeze)``); ``f = 0`` (no snow) gives the top soil."""
    return (f_snow * snow_skin_cap(T_snow, thermal_config.snow_skin_cap_width_K)
            + (1.0 - f_snow) * T_soil_top)


def _snow_skin(pack, T_soil_top, f_snow):
    """Snow-blended skin ``f*T_pack_top + (1-f)*T_soil_top``.  A pack top that
    still holds ice cannot be warmer than T_freeze at its surface (the excess is
    melt, carried by the column enthalpy), so it enters the blend clamped."""
    T_top = jnp.where(pack.swe_ice[:, 0] > 0.0,
                      jnp.minimum(pack.T[:, 0], constants.T_freeze), pack.T[:, 0])
    return f_snow * T_top + (1.0 - f_snow) * T_soil_top


def seed_snow_layers(state: MultiLayerLandState,
                     config: MultiLayerLandConfig) -> MultiLayerLandState:
    """Build the layered pack from the bulk ``snow_depth`` (all ice, equal mass,
    ``T = min(T_soil_top, T_freeze)``, ``snow_column.seed_density``).  Used at cold
    start and after grafting a land IC that carries no snow layers; NOT an
    equilibrated pack (expect weeks of drift in pack T and density).  The heat-free
    pack of ice sheets starts at ``T_freeze``."""
    firn = config.thermal.firn_ground
    T_top = state.T_soil[:, 0] if firn is None else jnp.where(
        firn, constants.T_freeze, state.T_soil[:, 0])
    pack = seed_snow_state(state.snow_depth, T_top, config.snow_column)
    dt_ = state.T_soil.dtype
    return state._replace(
        snow_ice_layers=pack.swe_ice.astype(dt_),
        snow_liq_layers=pack.swe_liq.astype(dt_),
        snow_T_layers=pack.T.astype(dt_),
        snow_rho_layers=pack.density.astype(dt_),
        **({} if pack.radius is None else {
            f"snow_{k}_layers": getattr(pack, k).astype(dt_) for k in ("radius", "soot", "dust")}))


# ---------------------------------------------------------------------------
# Per-column containment: an unsolved column must not be able to kill the model
# ---------------------------------------------------------------------------

def _hold_unsolved_columns(state, new_state, response, surface_out, forcing,
                           config, ncol, carbon_old=None, carbon_new=None,
                           fallback_ok=False, albedo=None, albedo_bands=None):
    """Contain columns the land model failed to solve, and say so.

    Two things make a column suspect:

    * the surface scheme's iterative closure did not reach a root
      (``SurfaceFluxOutput.converged is False``), so its fluxes are the
      scheme's fallback rather than a solution of the surface energy balance; or
    * some leaf of the new state or of the tile response came back non-finite.

    A NON-FINITE column is REVERTED (held): its state (soil, snow, ponding,
    carbon, canopy cache) goes back to the start of the step.  Since it stores
    nothing, its tile response returns what it received: the absorbed sunlight,
    the net longwave of the exported surface (previous skin temperature) and the
    geothermal heat as sensible heat, less the heat that melts its snowfall, and the
    precipitation as surface runoff.  It evaporates nothing.  ``albedo`` (and
    ``albedo_bands``) is that of the state it keeps, which the radiation of this step
    used and which it exports again (default ``surface_out.albedo``).  The exported surface reaches the
    atmosphere with the next radiation solve, as for every other column.

    A FINITE UNSOLVED column, when ``fallback_ok`` (the caller closed its energy
    into sensible heat: two-leaf canopy, no elevation bands), is ACCEPTED, the
    way CLM CanopyFluxes proceeds past its iteration cap: soil heat and water,
    snow and the response advance with the fallback fluxes, which close
    ``Rn_ext = SH + LE + G`` exactly.  Its carbon pools are kept and its CO2
    flux is zero (the fallback GPP is not physics), and its canopy warm-start
    cache keeps the previous root, so the next step retries from it.  It is
    reverted instead if accepting it would move the top soil layer by more than
    ``FALLBACK_MAX_TOP_SOIL_CHANGE_K`` or report a turbulent flux beyond
    ``FALLBACK_MAX_FLUX_W_M2``.  Without ``fallback_ok`` every unsolved column
    is reverted, as before.

    Why the revert exists.  Before it, ONE column of 2562 that went non-finite
    reached the atmosphere through the land skin temperature and, via the
    dynamical core's global mass fixer, made every column of the model
    non-finite within a single step.  Why unsolved columns are no longer
    reverted: a reverted column restarts from the identical state, tends to
    fail again, and was measured frozen for 40 consecutive land steps (20 h) at
    its 342 K midday skin, with its energy discarded every step.

    The canopy warm-start cache (``canopy_x``) is NaN by design where a column
    has never converged ("cold start"), so NaN there is not a failure; Inf is.

    On the MPAS lane with ``land_beta_soil`` (production) the atmosphere
    receives the land's own sensible and latent fluxes (``shflx_land`` /
    ``lhflx_land``), so what this returns is what it exchanges with; without
    that switch it recomputes its fluxes from the returned skin state.  This
    runs inside the jitted step, where a host print is not available on a
    GPU-only runtime; the caller surfaces the counts.

    Returns
    -------
    held_state, held_response, held_carbon,
    held_mask (ncol,) bool, n_held () int32         -- reverted columns
    fallback_mask (ncol,) bool, n_fallback () int32 -- accepted unsolved columns
    rejected_mask (ncol,) bool, n_rejected () int32 -- finite unsolved columns
        the guards reverted (already inside held_mask / n_held)
    """
    def _is_float_leaf(leaf):
        # NOT ``dtype.kind in "fc"``: bfloat16 is an extension dtype whose kind
        # is "V", so a kind test silently skips it and a bfloat16 NaN would go
        # unheld (reproduced by review).  ``jnp.issubdtype(..., jnp.inexact)``
        # covers every float and complex dtype JAX supports.
        dtype = getattr(leaf, "dtype", None)
        return dtype is not None and jnp.issubdtype(dtype, jnp.inexact)

    def _col_reduce(leaf, test):
        """Per-column ``any(test)`` over one (ncol, ...) array leaf."""
        arr = jnp.asarray(leaf)
        if arr.ndim == 0 or arr.shape[0] != ncol:
            return jnp.zeros(ncol, dtype=bool)
        return jnp.any(test(arr.reshape(ncol, -1)), axis=-1)

    def _any_bad(tree, test=lambda a: ~jnp.isfinite(a)):
        # Over tree LEAVES, so a nested carrier (the CLM-ML canopy state) is
        # inspected too, not just the top-level fields.
        acc = jnp.zeros(ncol, dtype=bool)
        for leaf in jax.tree.leaves(tree):
            if _is_float_leaf(leaf):
                acc = acc | _col_reduce(leaf, test)
        return acc

    nonfinite = _any_bad(response)
    for name in new_state._fields:
        field = getattr(new_state, name)
        if name == "canopy_x":
            nonfinite = nonfinite | _any_bad(field, jnp.isinf)
        else:
            nonfinite = nonfinite | _any_bad(field)

    unsolved = (jnp.zeros(ncol, dtype=bool) if surface_out.converged is None
                else ~jnp.asarray(surface_out.converged).reshape(-1).astype(bool))
    if fallback_ok:
        dT_top = jnp.abs(new_state.T_soil[:, 0] - state.T_soil[:, 0])
        guard_fail = ((dT_top > FALLBACK_MAX_TOP_SOIL_CHANGE_K)
                      | (jnp.abs(response.shflx) > FALLBACK_MAX_FLUX_W_M2)
                      | (jnp.abs(response.lhflx) > FALLBACK_MAX_FLUX_W_M2))
        candidate = unsolved & ~nonfinite
        fallback = candidate & ~guard_fail
        rejected = candidate & guard_fail
    else:
        fallback = jnp.zeros(ncol, dtype=bool)
        rejected = jnp.zeros(ncol, dtype=bool)
    def _revert_leaf(mask):
        def _rl(new_leaf, old_leaf):
            if not _is_float_leaf(new_leaf) or old_leaf is None:
                return new_leaf
            if new_leaf.ndim == 0 or new_leaf.shape[0] != ncol:
                return new_leaf
            old_arr = jnp.asarray(old_leaf)
            if old_arr.shape != new_leaf.shape:
                return new_leaf
            m = mask.reshape((ncol,) + (1,) * (new_leaf.ndim - 1))
            return jnp.where(m, old_arr, new_leaf)
        return _rl

    def _hold_field(new_field, old_field, mask):
        # Per FIELD rather than one tree.map over the whole state: a field that
        # is None on one side and an array on the other (an optional store
        # switched on mid-run) makes the two states different pytrees, which a
        # single tree.map cannot walk.  Inside a field we DO recurse, so a
        # nested carrier (the CLM-ML canopy state) is held as well.
        if new_field is None or old_field is None:
            return new_field
        if _is_float_leaf(new_field):
            return _revert_leaf(mask)(new_field, old_field)
        try:
            return jax.tree.map(_revert_leaf(mask), new_field, old_field)
        except (ValueError, TypeError):
            # Structurally different this step (e.g. a carrier rebuilt from
            # scratch): nothing to revert to, so leave it. Loud rather than
            # silent — the count below still reports the column as held.
            return new_field

    # Carbon first: an accepted unsolved column keeps its pools (D3).  If the
    # carrier changed structure this step there is nothing to revert to: the
    # fallback cannot honour D3, so the column's state and response are reverted
    # instead, but its carbon CANNOT be and stays new -- the same pre-existing
    # limitation as for any reverted column.  Unreachable today: CarbonState has
    # no optional fields and step_carbon returns the structure it was given.
    held_carbon = carbon_new
    if carbon_old is not None and carbon_new is not None:
        try:
            held_carbon = jax.tree.map(
                _revert_leaf(nonfinite | unsolved), carbon_new, carbon_old)
        except (ValueError, TypeError):
            held_carbon = carbon_new
            rejected = rejected | fallback
            fallback = jnp.zeros(ncol, dtype=bool)

    bad = nonfinite | (unsolved & ~fallback)
    n_held = jnp.sum(bad.astype(jnp.int32))
    n_fallback = jnp.sum(fallback.astype(jnp.int32))
    n_rejected = jnp.sum(rejected.astype(jnp.int32))

    # The canopy cache of an accepted unsolved column keeps its previous root
    # (its new entry is NaN: nothing converged this step).
    _cache_mask = bad | fallback
    held_state = new_state._replace(
        **{name: _hold_field(getattr(new_state, name), getattr(state, name),
                             _cache_mask if name == "canopy_x" else bad)
           for name in new_state._fields})
    raw = [jnp.asarray(x).reshape(-1) for x in (
        forcing.sw_down, forcing.lw_down, forcing.precip_snow, forcing.T_lowest,
        forcing.precip_total, forcing.q_lowest)]
    # Non-finite values are replaced before any arithmetic: a NaN operand would
    # reach the gradient even where its result is not selected.
    sw_down, lw_down, snowfall, _, precip, q_air = (
        jnp.where(jnp.isfinite(x), x, 0.0) for x in raw)
    held_state = held_state._replace(
        runoff_surface=jnp.where(bad, precip.astype(held_state.runoff_surface.dtype),
                                 held_state.runoff_surface),
        runoff_subsurface=jnp.where(bad, 0.0, held_state.runoff_subsurface))

    # Inert-surface response for a reverted column.  The emissivity is that of the
    # step, as a solved column exports it.
    T_prev = land_skin_temperature(state, config)

    def _of_step(x, fallback):
        x = jnp.broadcast_to(jnp.asarray(x), (ncol,))
        return jnp.where(jnp.isfinite(x), x, fallback)

    albedo = _of_step(surface_out.albedo if albedo is None else albedo, config.albedo_land)
    eps = _of_step(surface_out.emissivity, config.emissivity_land)
    # Grey-body upward LW of the exported (T_rad, emissivity) pair: the
    # emission PLUS the reflected (1 - eps) * La, so the radiation's LW
    # boundary eps*sigma*T_rad^4 + (1 - eps)*La reproduces this field
    # (it omitted the reflected term: 14-20 W/m2 off, tier-5 U11-2).
    lw_up = eps * constants.sigma_sb * T_prev ** 4 + (1.0 - eps) * lw_down
    # Snowfall leaves as water at T_freeze.  Its cold content counts as in the step:
    # the one-node pack takes snow in at the node's temperature (a new pack at the top
    # soil's), all others at T_freeze (the air pays what the layered pack takes beyond).
    melt = constants.L_f                         # latent-ok: reference energy definition
    if state.T_snow is not None:
        T_fall = jnp.where(state.snow_depth > 0.0, state.T_snow, state.T_soil[:, 0])
        if config.thermal.firn_ground is not None:
            T_fall = jnp.where(config.thermal.firn_ground, constants.T_freeze, T_fall)
        melt = melt + constants.c_pi * jnp.maximum(constants.T_freeze - T_fall, 0.0)
    # W/m2, positive up: what the surface absorbed and what the soil column gets from
    # below, less that melt
    absorbed = ((1.0 - albedo) * sw_down if forcing.sw_net is None else
                _of_step(forcing.sw_net, 0.0))
    sensible = (absorbed + lw_down - lw_up
                + config.thermal.Q_geothermal - melt * snowfall)
    inert = dict(
        T_sfc=T_prev, T_rad=T_prev,
        albedo=albedo,
        emissivity=eps,
        z0=jnp.full(ncol, config.z0_land),
        # Equal to the air, so any consumer that forms a humidity GRADIENT from
        # this field gets zero.
        q_surface=q_air,
        lw_up=lw_up,
        shflx=jnp.where(jnp.isfinite(sum(raw[:4])), sensible, 0.0),
        freshwater_flux=precip,                  # kg/m2/s, out of the column
    )
    if albedo_bands is not None:
        inert["albedo_bands"] = jnp.where(
            jnp.isfinite(albedo_bands), albedo_bands, albedo[:, None])

    def _hold_response(name, leaf):
        if leaf is None or not _is_float_leaf(leaf):
            return leaf
        arr = jnp.asarray(leaf)
        if arr.ndim == 0 or arr.shape[0] != ncol:
            return leaf
        fallback_val = inert.get(name, jnp.zeros_like(arr))
        arr = jnp.where(bad.reshape((ncol,) + (1,) * (arr.ndim - 1)),
                        jnp.broadcast_to(fallback_val, arr.shape), arr)
        if name == "co2_flux":
            # Carbon is held on an accepted unsolved column: no exchange either.
            arr = jnp.where(fallback, jnp.zeros_like(arr), arr)
        return arr

    held_response = response._replace(
        **{name: _hold_response(name, getattr(response, name))
           for name in response._fields})

    return (held_state, held_response, held_carbon, bad, n_held,
            fallback, n_fallback, rejected, n_rejected)


# Depth of CLM5's first soil layer [m]: its water sets the dry surface layer.
_DRY_LAYER_DEPTH_M = 0.02
# Matric potential of air-dry soil in CLM5's dry surface layer [m].
_AIR_DRY_PSI_M = -1.0e4
# Floor of the ice-free pore space there [-].


def dry_layer_evap_resistance(theta, theta_liq, T_soil, grid, hydraulics,
                              smoothing=1.0):
    """CLM5's resistance of the soil to evaporation [s/m], ``(ncol,)``: the dry
    surface layer of Swenson & Lawrence (2014, SurfaceResistanceMod.F90
    calc_soil_resistance_sl14) from liquid water, ice and temperature of the top 2 cm
    (CLM5's first layer; thinner layers count by their thickness).

    ``smoothing`` scales the widths of its switches (RULE 5; those of the CLM-ML
    canopy); 0 = CLM5's hard min / max.  KNOWN DIFFERENCE: CLM5 lifts the resistance
    for dew, here it holds both ways (no switch on the sign of the flux).
    """
    z = grid.z_interface
    share = jnp.clip(jnp.minimum(z[1:], _DRY_LAYER_DEPTH_M) - z[:-1], 0.0)
    top = lambda x: jnp.broadcast_to(x, theta.shape) @ (share / jnp.sum(share))
    width = {k: smoothing * CLMMLCanopyConfig._field_defaults[f] for k, f in (
        ("w_liq", "sl14_liq_floor_width_kg_m2"), ("w_num", "sl14_deficit_floor_width"),
        ("w_dsl", "sl14_dsl_cap_width_mm"), ("w_rs", "sl14_rs_cap_width_s_m"))}
    pores, liquid = top(hydraulics.theta_sat), top(theta_liq)
    ice = (top(theta) - liquid) * constants.rho_water / constants.rho_ice
    return soil_resistance_sl14(
        liquid * _DRY_LAYER_DEPTH_M * constants.rho_water, _DRY_LAYER_DEPTH_M,
        smooth_max_c1(pores - ice, ICE_FREE_PORES_MIN, width["w_num"]), pores,
        top(theta_from_psi(jnp.full_like(theta, _AIR_DRY_PSI_M), hydraulics)),
        top(hydraulics.b_ch), top(T_soil), **width)[1]


def ice_drawn_by_evaporation(water, liquid, drawn, smoothing):
    """Ice [m3/m3] that leaves the top layer when ``drawn`` [m3/m3] evaporates from it: the share
    ice has of the layer's ``water``; none where water enters (``drawn`` <= 0)."""
    share = positive_part_c1(drawn / jnp.maximum(water, 1e-6),
                             1.0 / (_DRAW_ONSET * smoothing) if smoothing else jnp.inf)
    return (water - liquid) * jnp.minimum(share, 1.0)


def soil_ice_log_impedance(
    T_soil: jnp.ndarray,
    theta: jnp.ndarray,
    config: MultiLayerLandConfig,
) -> jnp.ndarray:
    """ln of the CLM5 frozen-soil conductivity multiplier, per layer.

    ``10**(-e * icefrac)`` with ``icefrac = min(1, vol_ice / theta_sat)`` and
    ``vol_ice`` the ice (``theta - theta_liq(T)``, the thermal solve's own split)
    at ice density, as CLM5 SoilHydrologyMod / IceImpedance.  ``e`` =
    ``config.richards.ice_impedance_exponent``.  Zero-porosity cells get no ice.
    """
    liq, _ = liquid_water_content(T_soil, theta, config.thermal)
    theta_sat = jnp.broadcast_to(config.hydraulics.theta_sat, theta.shape)
    ice_vol = (theta - liq) * (constants.rho_water / constants.rho_ice)
    icefrac = jnp.where(
        theta_sat > 0.0,
        jnp.clip(ice_vol / jnp.maximum(theta_sat, 1e-6), 0.0, 1.0), 0.0)
    return -config.richards.ice_impedance_exponent * _LN10 * icefrac


_DRAW_ONSET = 1e-3      # numerics: band of the onset of evaporation out of ice, per ice_smoothing


def lift_to_dry_floor(theta_seed, hydraulics, storage_dtype):
    """Raise a cold-start soil-water seed [m3/m3] to the Richards dry floor.

    The floor is cast to the seed's own dtype (at least ``storage_dtype``),
    the same rule :func:`init_multilayer_land_state` uses to check it, so a
    float64 seed is never lifted to a rounded-down float32 floor and then
    refused.
    """
    floor = jnp.asarray(dry_floor(hydraulics)[1]).astype(
        jnp.result_type(theta_seed, storage_dtype))
    return jnp.maximum(theta_seed, floor)


def init_multilayer_land_state(
    ncol: int,
    config: MultiLayerLandConfig,
    T_init: float = 280.0,  # coeff-ok: initial condition (default land skin/soil temperature)
    theta_init: float | None = None,
    TgC_init: float | None = None,
    dtype=None,
) -> MultiLayerLandState:
    """Create initial multi-layer land state.

    Parameters
    ----------
    ncol : int
        Number of columns.
    config : MultiLayerLandConfig
        Land model configuration.
    T_init : float
        Initial uniform soil temperature [K].
    theta_init : float or None
        Initial uniform volumetric water content [m3/m3].
        If None, uses 0.5 * theta_sat. Each cell must be at or above
        ``dry_floor(config.hydraulics)[1]``; smaller values raise an error
        rather than silently adding water on the first Richards step.
    TgC_init : float or None
        Initial value of the air-temperature EMA in [°C].  Only
        consumed by the two-leaf canopy surface scheme.  When ``None``, with
        ``plant_constants="clm5"`` that of the soil 0.3 m deep; otherwise
        the state's ``TgC`` field is left as ``None`` and the canopy
        falls back to per-column ``CanopyLandParams.TgC`` (or to the
        instantaneous ``forcing.T_lowest - 273.15``).  Pass a numerical
        value (typically ``T_init - 273.15``) to enable the in-state
        EMA accumulator.
    dtype : jnp.dtype or None
        Optional explicit floating-point storage dtype for all state arrays.
        When ``None`` (default), ``T_soil`` and ``theta_soil`` preserve
        explicit floating input dtypes (promoting non-floating inputs such as
        integer Kelvin temperatures to the active default float dtype) and
        auxiliary zero-initialized fields match ``T_soil.dtype``.

    Returns
    -------
    MultiLayerLandState
    """

    grid = make_soil_grid(config.soil_grid)
    nlayers = grid.n_layers

    if theta_init is None:
        theta_init = 0.5 * config.hydraulics.theta_sat

    _dtype = None
    if dtype is not None:
        _dtype = jnp.dtype(dtype)
        if not jnp.issubdtype(_dtype, jnp.floating):
            raise ValueError(
                "init_multilayer_land_state dtype must be a floating-point "
                f"dtype, got {_dtype!r}."
            )
    _default_float = jnp.asarray(0.0).dtype

    # T_init may be a scalar (uniform column, legacy) or a per-column (ncol,)
    # array (spatial warm start, e.g. lat-varying near-surface air T) — #671.
    # Promote non-floating inputs (e.g. integer Kelvin T_init=280) to the
    # active default floating dtype so auxiliary water/snow/TgC stores never
    # inherit an integer dtype and truncate fractional updates.
    _T = jnp.asarray(T_init)
    if _dtype is not None:
        _T = _T.astype(_dtype)
    elif not jnp.issubdtype(_T.dtype, jnp.floating):
        _T = _T.astype(_default_float)
    else:
        _T = _T.astype(_T.dtype)
    if _T.ndim == 0:
        T_soil = jnp.full((ncol, nlayers), _T, dtype=_T.dtype)
    else:
        T_soil = jnp.broadcast_to(_T.reshape(ncol, 1), (ncol, nlayers))
    _state_dtype = T_soil.dtype
    # broadcast_to (not full) so a PER-COLUMN theta_init (ncol,1) from a spatial
    # theta_sat works; scalar theta_init broadcasts identically.
    _theta = jnp.asarray(theta_init)
    if _dtype is not None:
        _theta = _theta.astype(_dtype)
    elif not jnp.issubdtype(_theta.dtype, jnp.floating):
        _theta = _theta.astype(_default_float)
    else:
        _theta = _theta.astype(_theta.dtype)
    theta_soil = jnp.broadcast_to(_theta, (ncol, nlayers))
    # The solver cannot retain water below this curve point. Refuse the IC
    # instead of allowing its first floor clamp to create unbudgeted water.
    # Compared in the STORED dtype: a float32 state cannot hold the float64
    # floor exactly, and the solver's clamp is a no-op once cast back.
    _, theta_floor = dry_floor(config.hydraulics)
    # Integer input is promoted to float first, so theta_init=0 cannot round
    # the floor to zero and pass.
    theta_cmp = theta_soil.astype(jnp.result_type(theta_soil.dtype, jnp.float32))
    below_floor = jnp.any(
        theta_cmp < jnp.asarray(theta_floor).astype(theta_cmp.dtype))
    message = (
        "theta_init is below the Richards dry floor [m3/m3]. Supply "
        "theta_init >= dry_floor(config.hydraulics)[1] in every soil cell; "
        "initial water is never adjusted automatically.")
    try:
        invalid = bool(below_floor)
    except jax.errors.TracerBoolConversionError:
        theta_soil = eqx.error_if(
            theta_soil, below_floor, message, on_error="raise")
    else:
        if invalid:
            raise ValueError(
                f"{message} Minimum theta_init={float(jnp.min(theta_soil)):.9g}, "
                f"maximum required floor={float(jnp.max(theta_floor)):.9g}.")
    psi_soil = psi_from_theta(theta_soil, config.hydraulics).astype(
        theta_soil.dtype)

    if TgC_init is not None:
        TgC = jnp.full(ncol, TgC_init, dtype=_state_dtype)
    elif has_clm5_plants(config):
        TgC = growth_temperature_of_soil(T_soil, config).astype(_state_dtype)
    else:
        TgC = None

    # Banded SWE/age/ice only when the elevation-band scheme is configured; ``None``
    # keeps the legacy pytree (single cell-mean snowpack, no ice reservoir).  Match the
    # soil dtype so the banded fields do not start float32 under a float64 state.
    if config.elev_bands is not None:
        _nb = config.elev_bands.band_dz.shape[-1]
        snow_bands = jnp.zeros((ncol, _nb), dtype=_state_dtype)
        snow_age_bands = jnp.zeros((ncol, _nb), dtype=_state_dtype)
        ice_bands = jnp.zeros((ncol, _nb), dtype=_state_dtype)
    else:
        snow_bands = snow_age_bands = ice_bands = None

    # Initialize canopy state for CLM-ML-JAX scheme.
    # On cold start the mlcanopy_type is not allocated here — the interface
    # allocates it lazily on the first call to compute_clm_ml_canopy_fluxes
    # when canopy_state is None.
    if isinstance(config.surface_scheme, CLMMLCanopyConfig):
        canopy_state = CanopyState(mlcanopy=None)
    else:
        canopy_state = None

    state = MultiLayerLandState(
        T_soil=T_soil,
        psi_soil=psi_soil,
        theta_soil=theta_soil,
        runoff_surface=jnp.zeros(ncol, dtype=_state_dtype),
        runoff_subsurface=jnp.zeros(ncol, dtype=_state_dtype),
        snow_depth=jnp.zeros(ncol, dtype=_state_dtype),
        snow_age=jnp.zeros(ncol, dtype=_state_dtype),
        TgC=TgC,
        surface_water=jnp.zeros(ncol, dtype=_state_dtype),   # coupled ponding cell (#671)
        snow_bands=snow_bands,
        snow_age_bands=snow_age_bands,
        ice_bands=ice_bands,
        canopy_state=canopy_state,
        # Dry canopy at start; carried only when interception is configured.
        W_canopy=(jnp.zeros(ncol, dtype=_state_dtype)
                  if config.interception is not None else None),
        # Empty canopy snow store; carried only when canopy snow is configured.
        W_canopy_snow=(jnp.zeros(ncol, dtype=_state_dtype)
                       if config.canopy_snow is not None else None),
        # Canopy warm-start cache, allocated (as "no converged solution yet")
        # only for the scheme that has a Newton closure to seed.  It must be
        # ALLOCATED here rather than left None and filled on the first step: a
        # ``lax.scan`` carry cannot change pytree structure mid-scan.  All-NaN
        # is the honest sentinel — the canopy tests it with ``isfinite`` and
        # cold-starts every column on the first step, exactly as before.
        # Six numbers per plant type with a canopy of its own.
        canopy_x=(jnp.full((ncol, 6 * config.surface_scheme.n_plant_types), jnp.nan,
                           dtype=_state_dtype)
                  if (isinstance(config.surface_scheme, TwoLeafCanopyConfig)
                      and not isinstance(config.surface_scheme,
                                         CLMMLCanopyConfig)) else None),
        # Snow thermal node: no snow at a cold start, so it mirrors the top soil.
        T_snow=(T_soil[:, 0] if config.thermal.snow_insulation else None),
    )
    if config.snow_scheme == "layered":
        state = seed_snow_layers(state, config)
    return state


def land_skin_temperature(state: MultiLayerLandState,
                          config: MultiLayerLandConfig) -> jnp.ndarray:
    """Ground skin temperature [K], (ncol,): with snow layers or a snow-node
    temperature in the state, the snow-cover blend of the pack's top (capped at
    T_freeze, a pack's heat above freezing is melt) and the top soil -- the skin
    the step exports; else the top soil layer."""
    if config.snow_scheme == "layered":
        cover = snow_cover_fraction(state.snow_depth, config.land_albedo)
        firn = config.thermal.firn_ground
        return _snow_skin(_state_pack(state), state.T_soil[:, 0],
                          cover if firn is None else jnp.where(firn, 0.0, cover))
    if state.T_snow is None:
        return state.T_soil[:, 0]
    return _node_skin(state.T_snow, state.T_soil[:, 0],
                      snow_cover_fraction(jnp.maximum(state.snow_depth, 0.0),
                                          config.land_albedo), config.thermal)


_GROWTH_T_DEPTH_M = 0.3


def has_clm5_plants(config) -> bool:
    """Do the plants follow CLM5, whose growth temperature the state carries?"""
    return getattr(config.surface_scheme, "plant_constants", None) == "clm5"


def growth_temperature_of_soil(T_soil, config):
    """First guess of the plants' growth temperature [degC], the ten-day mean of the air: the
    soil at the depth a ten-day wave reaches."""
    z = make_soil_grid(config.soil_grid).z_node
    return T_soil[:, jnp.argmin(jnp.abs(z - _GROWTH_T_DEPTH_M))] - constants.T_freeze


def init_snow_temperature(state: MultiLayerLandState) -> MultiLayerLandState:
    """Give a state that lacks it a snow-node temperature ``T_snow``.

    For a restart from a run without the snow thermal node: under snow the node
    starts at the top-soil temperature capped at freezing; elsewhere it mirrors
    the top soil (user decision 2026-10-03).  The pack's ice enthalpy relative
    to ``T_freeze`` appears once, at this initialisation.
    """
    T0 = state.T_soil[:, 0]
    T_snow = jnp.where(state.snow_depth > 0.0,
                       jnp.minimum(T0, constants.T_freeze), T0)
    return state._replace(T_snow=T_snow.astype(T0.dtype))


def aridity_theta_init(rh_surface, theta_wp, theta_fc):
    """Aridity-aware initial soil moisture from near-surface relative humidity.

    Cold-starting the deep Richards column at the moisture-uniform
    ``0.5 * theta_sat`` default (a soil *porosity* fraction, aridity-blind)
    leaves subtropical deserts holding rainforest-scale water — ~375 kg/m^2 in a
    3 m column.  A hot bare-soil skin then drives runaway *potential*
    evaporation: the supply limiter never binds because the water is there, the
    atmosphere moistens without bound, and the coupled AMIP run blows up after
    ~a week (issue #730, day-8 non-finite winds).

    Anchor the initial plant-available water to atmospheric aridity instead.  Map
    the near-surface relative humidity of the IC atmosphere linearly into the
    plant-available range ``[theta_wp, theta_fc]``::

        theta_init = theta_wp + clip(rh_surface, 0, 1) * (theta_fc - theta_wp)

    Arid columns (low near-surface RH) start near the wilting point, so from step
    one the root-zone ``beta`` is at its floor (``beta`` multiplies
    ``q_sat(T_skin)`` in the surface specific humidity) AND the extractable water
    is small — the evaporation limiter binds immediately.  Humid columns start
    near field capacity (the physical drained equilibrium).

    ``theta_wp`` / ``theta_fc`` MUST be the SAME per-column thresholds the tile's
    ``beta`` reads (``LandSurfaceParams.theta_wp`` / ``theta_fc``) so the seed is
    consistent with the running physics.  CLM setup enforces
    ``theta_fc > theta_wp``, and physically ``theta_wp >= theta_r``, so the result
    lies in ``[theta_wp, theta_fc] ⊂ [theta_r, theta_sat]`` — a valid Richards
    state for ``psi_from_theta``.

    Parameters
    ----------
    rh_surface : array
        Near-surface relative-humidity proxy ``q_v / q_sat`` (per column).
        Clipped to ``[0, 1]``.
    theta_wp, theta_fc : array or float
        Per-column wilting-point / field-capacity volumetric water content
        [m^3/m^3].

    Returns
    -------
    array
        Per-column initial volumetric water content (broadcast of the inputs).
    """
    rh = jnp.clip(rh_surface, 0.0, 1.0)
    return theta_wp + rh * (theta_fc - theta_wp)


# --- Packed land columns (2026-08-25 step-cost profile) ---------------------
# The coupled driver solves the tile only on the f_land > 0 columns and keeps
# the full-grid state between calls; these three helpers are the whole
# contract, factored here so the gather/scatter convention is testable
# without a driver.  A leaf participates iff its LEADING axis is the full
# column count — every other leaf (scalars, per-PFT tables) passes through.

def gather_land_columns(tree, idx, ncol_full: int):
    """Gather leading-``ncol_full`` leaves of ``tree`` onto columns ``idx``."""
    return jax.tree_util.tree_map(
        lambda x: (x[idx]
                   if (hasattr(x, "shape") and getattr(x, "ndim", 0) >= 1
                       and x.shape[0] == ncol_full)
                   else x),
        tree)


def scatter_land_columns(full_tree, packed_tree, idx, ncol_full: int):
    """Write packed leaves back into the full-grid tree at columns ``idx``.

    Non-column leaves take the PACKED (advanced) value — they were passed
    through the solve unpacked, so the solved value is the current one.
    """
    return jax.tree_util.tree_map(
        lambda full, packed: (
            full.at[idx].set(packed)
            if (hasattr(full, "shape") and getattr(full, "ndim", 0) >= 1
                and full.shape[0] == ncol_full)
            else packed),
        full_tree, packed_tree)


def scatter_cells(v, idx, ncol_full: int):
    """Packed per-column values -> full-grid cells, zero fill (never NaN:
    the consumers multiply by f_land, and 0 * NaN would contaminate them)."""
    if v.ndim > 1 and v.shape[1] > 1:       # several values per column
        return jnp.zeros((ncol_full,) + v.shape[1:], v.dtype).at[idx].set(v)
    return jnp.zeros((ncol_full,), v.dtype).at[idx].set(v.reshape(-1))
