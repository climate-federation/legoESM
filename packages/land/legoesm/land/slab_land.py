"""Slab thermal + bucket hydrology land model.

Energy balance:
    C_soil * d_soil * dT/dt = SW_net + LW_net - SH - LH - L_f * melt_rate

Bucket hydrology:
    dW/dt = precip_rain + melt - E_bare,   W in [0, W_max]

Snow:
    d(snow)/dt = precip_snow - melt - sublimation + deposition
    Energy-limited melt: melt = min(snow, max(0, Q_net * dt / L_f))
    Melt energy subtracted from the surface energy budget.
    Meltwater enters the soil water bucket.
    Sublimation/deposition uses L_s (not L_v) and draws from/adds to
    the snowpack — not the liquid soil bucket.

Optional two-layer soil (``LandConfig.two_layer_soil``): the surface scheme
sees a top layer of depth ``d_top`` (``LandState.T_soil``) over a lower layer
of depth ``d_soil - d_top`` (``LandState.T_soil_low``).  All surface energy
(G, melt, unrealised latent heat) enters the top layer; the layers exchange
``k_soil (T_top - T_low) / (d_soil / 2)``, implicit over the step
(:func:`two_layer_soil_update`), so
``C_soil (d_top dT_top + d_low dT_low) = dt (G - melt + evap_excess - R)``.
The surface scheme's ``surface_conductance`` (SimpleSEB always; the two-leaf
canopy with its default ``implicit_ground_flux``) enters as a Robin term and
``R = surface_conductance * dT_top`` (plus, on the canopy, the shift of G
from the canopy's last Picard ground temperature to the start-of-step top
layer) leaves as sensible heat -- the multilayer convention (#2542).  Without
it the explicit bulk fluxes on a 5 cm layer are unstable at dt = 3600 s.
KNOWN LIMITATION (as multilayer): the radiative and latent shares of R are
exported as sensible heat; the exported ``lw_up`` is the next step's boundary.

Phase 3b: surface scheme dispatch.  ``LandConfig.surface_scheme`` may be
either ``SimpleSEBConfig`` (default — bulk flux on slab T as the skin
temperature) or ``TwoLeafCanopyConfig`` (DifferBESS-style two-leaf
canopy Newton + Picard with an explicit single-layer thermal callback).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from legoesm.core.coupling_fields import AtmToSurface, TileResponse
from legoesm.core.surface_energy import surface_radiation_fluxes
from legoesm.land.bucket_hydrology import partition_bucket_runoff
from legoesm.land.canopy.radiative_transfer import bands_absorbing, broadband_albedo
from legoesm.land.carbon.carbon_cycle import step_carbon
from legoesm.land.carbon.config import CarbonState
from legoesm.land.config import LandConfig
from legoesm.land.snow_budget import update_snow
from legoesm.land.state import LandState
from legoesm.land.stomata_utils import compute_effective_beta
from legoesm.land.surface_scheme import (
    SimpleSEBConfig,
    TwoLeafCanopyConfig,
    compute_simple_seb_fluxes,
    compute_two_leaf_canopy_fluxes,
)
from legoesm.land.surface_scheme.two_leaf_canopy import (
    advance_TgC_ema,
    canopy_band_albedo,
    compute_prognostic_lai,
    scale_leaf_traits,
)
from legoesm.land.topmodel_runoff import partition_topmodel_runoff
from legoesm.surface_albedo import land_albedo as compute_land_albedo
from legoesm.thermo import (
    charged_latent_heat,
    latent_heat_fusion,
    saturation_mixing_ratio,
    saturation_mixing_ratio_ice,
    surface_latent_heat,
)

from legoesm import constants


def _get(lp, name: str, fallback):
    """Read a per-column field from ``lp`` if present, else ``fallback``.

    Safe ``getattr(lp, name, fallback)`` form: ``lp`` may be ``LandSurfaceParams``
    (SimpleSEB; full field set) or ``CanopyLandParams`` (TwoLeafCanopy; disjoint
    set) — a missing field falls back to the default rather than raising.
    """
    if lp is None:
        return fallback
    return getattr(lp, name, fallback)


def two_layer_soil_update(T_top, T_low, Q, dt, C_soil, d_top, d_low, k_soil,
                          surface_conductance=0.0):
    """Two soil layers over one step, implicit (backward Euler) in both.

    Sign: ``Q`` [W/m2] positive INTO the top layer (downward); the inter-layer
    flux ``F = K (T_top' - T_low')``, ``K = k_soil / dz``,
    ``dz = (d_top + d_low) / 2``, positive downward (top -> low); the Robin
    term ``lam (T_top' - T_top)`` (``lam = surface_conductance`` =
    ``-dQ/dT_top`` >= 0, W/m2/K) makes the surface flux semi-implicit:

        C_soil d_top (T_top' - T_top) / dt = Q - lam (T_top' - T_top) - F
        C_soil d_low (T_low' - T_low) / dt = F

    Solved exactly (2x2, determinant > 0 for any ``dt``): unconditionally
    stable, and energy closes to round-off,
    ``C_soil (d_top dT_top + d_low dT_low) = dt (Q - lam dT_top)``.  Returns
    ``(T_top_new, T_low_new)``; the caller routes ``lam dT_top`` (the energy
    the soil did not take) to the atmosphere.
    """
    a_top = C_soil * d_top / dt
    a_low = C_soil * d_low / dt
    K = k_soil / (0.5 * (d_top + d_low))
    s = T_top - T_low
    a_sfc = a_top + surface_conductance
    det = (a_sfc + K) * (a_low + K) - K * K
    dT_top = (Q * (a_low + K) - K * s * a_low) / det
    dT_low = (K * s * a_sfc + K * Q) / det
    return T_top + dT_top, T_low + dT_low


def _check_two_layer_soil(state: LandState, config: LandConfig, d_soil) -> None:
    """Fail early on an inconsistent two-layer soil configuration / state.

    State-structure checks always run (static).  Value checks run on concrete
    values only; a traced
    ``d_top`` / ``k_soil`` (``jax.grad``) is bounded by its ``__param_spec__``
    transform instead.
    """
    if not config.two_layer_soil:
        if state.T_soil_low is not None:
            raise ValueError(
                "LandState.T_soil_low is set but LandConfig.two_layer_soil is "
                "False: the lower soil layer would be carried unchanged.  Drop "
                "T_soil_low or set two_layer_soil=True.")
        return
    if state.T_soil_low is None:
        raise ValueError(
            "LandConfig.two_layer_soil=True needs LandState.T_soil_low (the "
            "lower-layer temperature); initialise it, e.g. to T_soil.")
    if state.T_soil_low.data.shape != state.T_soil.data.shape:
        raise ValueError(
            f"LandState.T_soil_low shape {state.T_soil_low.data.shape} != T_soil "
            f"shape {state.T_soil.data.shape}")
    # Evaluated eagerly even under jit (a jnp op on a concrete Python float
    # would otherwise trace); works on grad (JVP) tracers with concrete
    # primals.  A traced value is left to its __param_spec__ transform.
    with jax.ensure_compile_time_eval():
        k_ok = _concrete_all(jnp.isfinite(config.k_soil) & (config.k_soil > 0.0))
        if k_ok is False:
            raise ValueError(f"LandConfig.k_soil must be finite and > 0 W/m/K, "
                             f"got {config.k_soil!r}")
        d_soil = jnp.asarray(d_soil)
        # d_top alone first: a concrete bad d_top must not hide behind a
        # traced provider depth.
        top_ok = _concrete_all(jnp.isfinite(config.d_top) & (config.d_top > 0.0))
        d_ok = _concrete_all((config.d_top > 0.0) & (config.d_top < d_soil)
                             & jnp.isfinite(d_soil))
        if top_ok is False or d_ok is False:
            rng = ("traced" if d_ok is None else
                   f"[{float(jnp.min(d_soil))!r}, {float(jnp.max(d_soil))!r}] m")
            raise ValueError(f"LandConfig.d_top must satisfy 0 < d_top < d_soil "
                             f"(finite); got d_top={config.d_top!r}, d_soil "
                             f"range {rng}")


def _concrete_all(cond):
    """``bool(all(cond))`` when ``cond`` is concrete, else ``None`` (traced)."""
    try:
        return bool(jnp.all(cond))
    except (jax.errors.TracerBoolConversionError,
            jax.errors.ConcretizationTypeError):
        return None


def step_land(
    state: LandState,
    forcing: AtmToSurface,
    config: LandConfig,
    U_min: float,
    dt: float,
    lat: jnp.ndarray | None = None,
    carbon_state: CarbonState | None = None,
    doy: float = 0.0,
    land_params=None,
) -> tuple[LandState, TileResponse, CarbonState | None]:
    """Step the slab land model forward by dt seconds.

    Dispatches between ``SimpleSEBConfig`` (default — bulk flux on the
    slab T) and ``TwoLeafCanopyConfig`` (two-leaf canopy with explicit
    single-layer thermal Picard callback) via
    ``isinstance(config.surface_scheme, TwoLeafCanopyConfig)``.  Use
    :func:`step_land_with_diagnostics` to also receive the surface scheme's
    ``SurfaceFluxOutput``.
    """
    new_state, response, carbon_new, _surface_out = step_land_with_diagnostics(
        state, forcing, config, U_min, dt, lat=lat, carbon_state=carbon_state,
        doy=doy, land_params=land_params)
    return new_state, response, carbon_new


def step_land_with_diagnostics(
    state: LandState,
    forcing: AtmToSurface,
    config: LandConfig,
    U_min: float,
    dt: float,
    lat: jnp.ndarray | None = None,
    carbon_state: CarbonState | None = None,
    doy: float = 0.0,
    land_params=None,
):
    """Like :func:`step_land` but also returns the ``SurfaceFluxOutput``.

    Mirrors ``multilayer_land.step_multilayer_land_with_diagnostics``.  For the
    two-leaf canopy its ``converged`` field is ``False`` on columns whose canopy
    root solve failed.  The slab lane does NOT hold those columns (the
    multilayer lane does): their fluxes are the solver's fallback iterate and
    are used as-is, so callers that care must count them from ``converged``.
    """
    land_params = scale_leaf_traits(land_params, config)
    if isinstance(config.surface_scheme, TwoLeafCanopyConfig):
        result = _step_land_canopy(
            state, forcing, config, U_min, dt,
            lat=lat, carbon_state=carbon_state, doy=doy,
            land_params=land_params)
        return _restore_carry_dtypes(state, carbon_state, result)

    # Fail-early: a surface_scheme that is neither canopy nor SimpleSEB would
    # otherwise SILENTLY run the bulk SEB path below (matches the
    # ``multilayer_land.py`` sibling guard).
    if not isinstance(config.surface_scheme, SimpleSEBConfig):
        raise ValueError(
            f"unknown surface_scheme {type(config.surface_scheme).__name__}; "
            "expected SimpleSEBConfig (default bulk SEB) or TwoLeafCanopyConfig")

    lp = land_params
    T_soil = state.T_soil.data
    W = state.W_bucket.data
    snow = state.snow_depth.data
    snow_age = state.snow_age.data

    # Spatially-varying surface parameters (or config scalar fallbacks)
    albedo_land = _get(lp, "albedo_veg", config.albedo_land)
    emissivity = _get(lp, "emissivity", config.emissivity_land)
    z0 = _get(lp, "z0", config.z0_land)
    W_max = _get(lp, "W_max", config.W_max)
    C_soil = _get(lp, "C_soil", config.C_soil)
    d_soil = _get(lp, "d_soil", config.d_soil)
    # Green-Ampt infiltration params are CONFIG-ONLY (no per-cell field on
    # LandSurfaceParams): reading them through ``_get(lp, ...)`` raised
    # AttributeError for every provider-driven run.  Promote to per-cell params
    # only when a provider actually supplies them.
    K_infiltration = config.K_infiltration
    infil_suction_boost = config.infil_suction_boost
    _check_two_layer_soil(state, config, d_soil)

    # Moisture availability: smooth ramp from beta_min to 1
    w_frac = jnp.clip(W / W_max, 0.0, 1.0)
    beta_soil = config.beta_min + (1.0 - config.beta_min) * w_frac

    # Shared SimpleSEB surface closure.  Keep the slab-specific post-flux
    # pipeline below, but do not reimplement bulk fluxes / snow-phase humidity /
    # albedo here: the multilayer SimpleSEB path uses this same helper, and it is
    # where the land MOST exchange cap, condensation floor, and albedo fixes live.
    surface_out = compute_simple_seb_fluxes(
        T_surface=T_soil,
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
    )
    tau_x = surface_out.tau_x
    tau_y = surface_out.tau_y
    shflx = surface_out.shflx
    lhflx = surface_out.lhflx
    alpha = surface_out.albedo
    Q_net = surface_out.G_soil
    stomatal_ratio = surface_out.stomatal_ratio

    # Match compute_simple_seb_fluxes' snow-phase gate for water/energy
    # partitioning after the flux demand has been computed.
    fresh_snow_mass = forcing.precip_snow * dt
    has_existing_snow = snow > 1e-6
    has_surviving_fresh_snow = (fresh_snow_mass > 1e-6) & (T_soil < constants.T_freeze)
    has_snow = has_existing_snow | has_surviving_fresh_snow

    # Phase-appropriate latent heat: sublimation (L_s) over snow, vaporisation (L_v) over bare soil
    L_eff = surface_latent_heat(T_soil, has_snow)

    # --- Snow budget (energy-limited melt) ---
    # Q_net drives the melt rate: M = max(0, Q_net * dt / L_f)
    snow_new, snow_age_new, snow_melt = update_snow(
        snow, snow_age, T_soil, forcing.precip_snow, dt,
        Q_net=Q_net,
        snow_melt_rate=config.snow_melt_rate,
        T_snow_melt=config.T_snow_melt,
        snow_age_activation_K=config.land_albedo.snow_age_activation_K,
    )

    # --- Energy balance: dT/dt ---
    # The melt consumes latent heat of fusion, reducing the energy
    # available for warming the soil slab.
    heat_cap = C_soil * d_soil
    # Melt at T_freeze uses L_f(T_freeze) == L_f (W/m²).
    melt_energy = snow_melt * latent_heat_fusion(constants.T_freeze) / dt
    if not config.two_layer_soil:
        dT_dt = (Q_net - melt_energy) / heat_cap
        T_soil_new = T_soil + dt * dT_dt

    # --- Latent mass exchange ---
    # Convert lhflx to mass flux using the phase-appropriate latent heat.
    # lhflx already embeds L_eff (passed to bulk flux), so dividing by
    # L_eff recovers the correct mass flux for either phase.
    evap_rate = lhflx / L_eff  # kg/m2/s (positive = upward)
    precip_rain = forcing.precip_total - forcing.precip_snow
    melt_rate = snow_melt / dt  # kg/m2/s entering liquid budget

    # --- Snow sublimation / deposition ---
    # Over snow: latent exchange removes/adds mass from/to the snowpack.
    # Sublimation (evap_rate>0) limited by available snow after melt.
    # Deposition (evap_rate<0) always accepted (adds to snow).
    snow_after_melt = snow_new  # snow already updated by update_snow
    max_sublim = jnp.maximum(snow_after_melt / dt, 0.0)  # kg/m2/s
    sublim_demand = jnp.where(has_snow, evap_rate, 0.0)
    sublim_actual = jnp.minimum(sublim_demand, max_sublim)
    # Deposition: negative sublim_demand adds to snow (no limit)
    sublim_actual = jnp.where(sublim_demand < 0.0, sublim_demand, sublim_actual)
    snow_new = snow_new - sublim_actual * dt  # sublimation removes, deposition adds
    snow_new = jnp.maximum(snow_new, 0.0)

    # --- Bucket hydrology: Green-Ampt-style infiltration excess + saturation excess
    # Over bare soil: evaporation removes from the bucket.  Over snow: the bucket is
    # not the latent source (snow sublimation handles it), so soil_evap is the bare-
    # soil demand only.  partition_bucket_runoff caps infiltration (Hortonian runoff
    # for the rejected rain) and spills the overfilled bucket (saturation-excess
    # runoff).  limit_evaporation=True throttles soil_evap to the available water and
    # returns soil_evap_actual, which is then used for the latent heat flux below so
    # energy and water stay consistent: precip + melt == dW/dt + E + runoff exactly.
    soil_evap = jnp.where(has_snow, 0.0, evap_rate)
    P_input = precip_rain + melt_rate
    # Runoff scheme dispatch (hardened: unknown -> ValueError on the static
    # config string).  "bucket" (default) is byte-identical; "topmodel" adds
    # the SIMTOP sub-grid saturated fraction + topographic baseflow.  Direct
    # attribute read (LandConfig always carries the field) so a non-LandConfig
    # caller fails LOUDLY rather than silently defaulting to bucket.
    _runoff_scheme = config.runoff_scheme
    if _runoff_scheme == "topmodel":
        W_new, soil_evap_actual, runoff, _runoff_inf, _runoff_sat = partition_topmodel_runoff(
            W, P_input, soil_evap, dt, W_max,
            K_infiltration, infil_suction_boost, config.topmodel,
            infiltration_excess=config.infiltration_excess,
        )
    elif _runoff_scheme == "bucket":
        W_new, soil_evap_actual, runoff, _runoff_inf, _runoff_sat = partition_bucket_runoff(
            W, P_input, soil_evap, dt, W_max,
            K_infiltration, infil_suction_boost,
            infiltration_excess=config.infiltration_excess,
        )
    else:
        raise ValueError(
            f"Unknown land runoff_scheme {_runoff_scheme!r}; "
            "expected one of: 'bucket', 'topmodel'."
        )

    # Total actual mass flux and excess energy
    evap_rate_actual = jnp.where(has_snow, sublim_actual, soil_evap_actual)
    evap_excess_energy = (evap_rate - evap_rate_actual) * L_eff  # W/m2
    # Actual lhflx consistent with water-limited evaporation/sublimation
    lhflx_actual = evap_rate_actual * L_eff

    if config.two_layer_soil:
        # Top layer takes G, melt and the unrealised latent energy in ONE
        # implicit two-layer update (T_soil is the top layer here).  The bulk
        # fluxes were charged at the start-of-step skin T; the Robin term
        # (surface_conductance) keeps the thin layer stable and the energy it
        # did not take leaves as sensible heat (multilayer convention, #2542).
        # Sign: robin_flux > 0 = the skin warmed, less INTO the soil, more UP;
        # SH positive up.
        T_soil_new, T_low_new = two_layer_soil_update(
            T_soil, state.T_soil_low.data, Q_net - melt_energy + evap_excess_energy,
            dt, C_soil, config.d_top, d_soil - config.d_top, config.k_soil,
            surface_conductance=surface_out.surface_conductance)
        shflx = shflx + surface_out.surface_conductance * (T_soil_new - T_soil)
        T_soil_low_new = state.T_soil_low.replace(data=T_low_new)
    else:
        # Correct soil temperature: energy that couldn't drive evaporation heats soil
        T_soil_new = T_soil_new + dt * evap_excess_energy / heat_cap
        T_soil_low_new = None

    # Advance the optional 30-day TgC EMA on the SimpleSEB path too —
    # if the user later switches surface_scheme to TwoLeafCanopy mid-run
    # the accumulated value is already warm.
    if state.TgC is not None:
        TgC_new = advance_TgC_ema(state.TgC, forcing.T_lowest, dt)
    else:
        TgC_new = None

    new_state = LandState(
        T_soil=state.T_soil.replace(data=T_soil_new),
        W_bucket=state.W_bucket.replace(data=W_new),
        snow_depth=state.snow_depth.replace(data=snow_new),
        snow_age=state.snow_age.replace(data=snow_age_new),
        runoff=runoff,
        TgC=TgC_new,
        T_soil_low=T_soil_low_new,
    )

    # Post-step albedo: reflects updated snow state for the next atmosphere step
    if config.snow_albedo_feedback and lat is not None:
        # Mirror the pre-step block: snow-free base = per-cell map albedo (CLM
        # PFT) when land_params supplied, else the latitude-band default. Without
        # base_albedo the post-step value silently reverts to the vegetation
        # default over snow-free cells, creating a pre/post discontinuity in the
        # albedo reported to the atmosphere (corrupts the coupled SW balance).
        _base_new = None if lp is None else jnp.broadcast_to(
            albedo_land, T_soil_new.shape
        )
        alpha_new = compute_land_albedo(
            lat, snow_new, snow_age_new, config.land_albedo,
            base_albedo=_base_new,
        )
    else:
        alpha_new = alpha

    # Recompute upward LW with updated temperature and post-step albedo
    _, _, lw_up_new = surface_radiation_fluxes(
        forcing.sw_down, forcing.lw_down, T_soil_new, alpha_new,
        emissivity,
    )

    # Recompute q_surface from updated T and moisture for consistency.
    # Apply the stomatal reduction factor so that q_surface reflects both
    # soil moisture availability AND stomatal conductance limitation.
    w_frac_new = jnp.clip(W_new / W_max, 0.0, 1.0)
    beta_soil_new = config.beta_min + (1.0 - config.beta_min) * w_frac_new
    beta_new = stomatal_ratio * beta_soil_new
    q_sat_liq_new = saturation_mixing_ratio(T_soil_new, forcing.p_surface)
    q_sat_ice_new = saturation_mixing_ratio_ice(T_soil_new, forcing.p_surface)
    has_snow_new = snow_new > 1e-6
    q_sat_sfc_new = jnp.where(has_snow_new, q_sat_ice_new, q_sat_liq_new)
    # Over snow, moisture is freely available (beta=1)
    beta_effective_new = jnp.where(has_snow_new, 1.0, beta_new)
    q_sfc_new = beta_effective_new * q_sat_sfc_new

    # --- Carbon cycle ---
    if config.carbon.scheme != "none":
        lat_arr = lat if lat is not None else jnp.zeros_like(T_soil)
        # Recompute Farquhar GPP with updated T and moisture so that
        # photosynthesis and respiration use consistent end-of-step state.
        _, gpp_farq_new, _ = compute_effective_beta(
            T_soil_new, forcing, beta_soil_new, config, carbon_state, dt,
            land_params=lp,
        )
        carbon_state_new, co2_flux = step_carbon(
            carbon_state, forcing.sw_down, T_soil_new, forcing.co2_ppmv,
            beta_soil_new, lat_arr, doy, forcing.precip_total, config.carbon, dt,
            gpp_override=gpp_farq_new,
        )
    else:
        carbon_state_new = carbon_state
        co2_flux = jnp.zeros_like(T_soil)

    response = TileResponse(
        T_sfc=T_soil_new,
        # Radiometric surface T for the coupler's LW blend: for the no-canopy slab it
        # is the emitting skin temperature (same T that produced ``lw_up_new``).
        T_rad=T_soil_new,
        albedo=alpha_new,
        emissivity=jnp.full(T_soil.shape, emissivity, dtype=T_soil.dtype),
        z0=jnp.full(T_soil.shape, z0, dtype=T_soil.dtype),
        q_surface=q_sfc_new,
        shflx=shflx,
        lhflx=lhflx_actual,
        tau_x=tau_x,
        tau_y=tau_y,
        lw_up=lw_up_new,
        u_ocean_sfc=jnp.zeros_like(T_soil),
        v_ocean_sfc=jnp.zeros_like(T_soil),
        co2_flux=co2_flux,
        # Slab land: freshwater leaving the column to the ocean is the
        # bucket overflow ``runoff`` (kg/m²/s).  This closes the water
        # budget through the coupler if a downstream consumer wires it.
        freshwater_flux=runoff,
        # Land does not extract heat directly from the ocean.
        ocean_heat_extraction=jnp.zeros_like(T_soil),
        # Land does not exert stress on the ocean.
        ocean_stress_x=jnp.zeros_like(T_soil),
        ocean_stress_y=jnp.zeros_like(T_soil),
        # Phase-aware moisture mass flux: lhflx_actual was computed
        # using L_eff (L_s if snow-covered, L_v otherwise) so dividing
        # by L_eff recovers the correct mass.
        surface_mass_flux=lhflx_actual / L_eff,
        # Land tile does not exchange salt with the ocean directly.
        salt_flux=jnp.zeros_like(T_soil),
        frozen_mass_flux=sublim_actual,
    )

    result = new_state, response, carbon_state_new, surface_out
    return _restore_carry_dtypes(state, carbon_state, result)


def _restore_carry_dtypes(state, carbon_state, result):
    new_state, response, carbon_state_new, surface_out = result
    # Carry-dtype stability (mirrors multilayer_land, commit 49e9fa41e): under
    # JAX_ENABLE_X64 float64 forcing / land_params / lat promote the slab
    # updates (T_soil, W_bucket, snow_*, runoff) and the carbon pools to
    # float64 while the carried leaves keep the storage dtype (float32 in the
    # SOTA runs).  lax.scan REQUIRES carry input/output dtypes to match PER
    # LEAF (SurfaceState — land + carbon — is a scan carry; see
    # coupler.init_surface_state), so cast every returned leaf back to the
    # corresponding INPUT leaf's dtype.  Compute stays at working precision;
    # only the STORED carry is coerced.  The response (fluxes to the
    # atmosphere) is NOT cast.  is_leaf treats None as a leaf so an optional
    # field (state.runoff=None on legacy callers) is paired safely, not
    # descended.
    def _pin_to_input_dtype(new, ref):
        if hasattr(ref, "dtype") and hasattr(new, "astype"):
            return new.astype(ref.dtype)
        return new

    new_state = jax.tree.map(_pin_to_input_dtype, new_state, state,
                             is_leaf=lambda x: x is None)
    if carbon_state is not None and carbon_state_new is not None:
        carbon_state_new = jax.tree.map(
            _pin_to_input_dtype, carbon_state_new, carbon_state,
            is_leaf=lambda x: x is None)

    return new_state, response, carbon_state_new, surface_out


# ---------------------------------------------------------------------------
# Slab + Two-leaf canopy surface scheme
# ---------------------------------------------------------------------------

def _step_land_canopy(
    state: LandState,
    forcing: AtmToSurface,
    config: LandConfig,
    U_min: float,
    dt: float,
    lat: jnp.ndarray | None,
    carbon_state: CarbonState | None,
    doy: float,
    land_params,
) -> tuple[LandState, TileResponse, CarbonState | None]:
    """Slab land step with the two-leaf canopy surface scheme.

    The slab model has a single-layer explicit soil thermal update
    (no Richards, no multi-layer thermal solver), so the canopy Picard
    loop receives a closure that computes
    ``Ts_new = Ts_old + dt * G / (C_soil * d_soil)`` for each tentative
    G.  Root-zone moisture stress is the bucket fraction
    ``W / W_max`` (clipped), since there is no per-layer ``theta``
    profile to integrate over.

    The slab cubed-sphere shape ``(6, n, n)`` is flattened to a
    pseudo-columnar ``(6*n*n,)`` axis for the duration of the canopy
    closure (which uses ``jax.vmap`` over the leading axis) and
    reshaped back on return.  1D slab states pass through unchanged.

    Latent-flux cold-start guarding differs from the SimpleSEB slab path
    (``step_land``): the two-leaf canopy bounds spurious condensation via its
    own ``le_cap_mode`` latent-energy cap in ``two_leaf_canopy.py``, so the
    ``LAND_CONDENSATION_FLOOR_W`` floor used on the bulk SimpleSEB path is not
    applied here.
    """
    lp = land_params
    T_soil = state.T_soil.data
    W = state.W_bucket.data
    snow = state.snow_depth.data
    snow_age = state.snow_age.data

    original_shape = T_soil.shape
    is_flat = (T_soil.ndim == 1)

    # --- Flatten state for the canopy vmap, and back ---
    def _flat(x):
        return x if is_flat else x.reshape(-1)

    def _unflat(x):
        return x if x is None or is_flat else x.reshape(original_shape)

    # Every spatial land param (the coupler hands slab land ``reshape_params``
    # output: each leaf on the state's grid shape) is flattened like the state,
    # for the post-flux pipeline AND the canopy solve.  Leaves whose leading
    # dims are not the grid (scalars, per-PFT tables) pass through unchanged.
    if lp is not None and not is_flat:
        _nd = len(original_shape)
        lp = jax.tree.map(
            lambda x: (x.reshape((-1,) + x.shape[_nd:])
                       if getattr(x, "shape", ())[:_nd] == original_shape else x),
            lp)

    # --- Spatial parameters (for slab post-flux pipeline) ---
    W_max  = _get(lp, "W_max", config.W_max)
    C_soil = _get(lp, "C_soil", config.C_soil)
    d_soil = _get(lp, "d_soil", config.d_soil)
    _check_two_layer_soil(state, config, d_soil)
    two_layer = config.two_layer_soil

    T_soil_flat   = _flat(T_soil)
    W_flat        = _flat(W)
    snow_flat     = _flat(snow)
    snow_age_flat = _flat(snow_age)

    # Forcing fields are typically the same shape as T_soil.  Flatten them.
    forcing_flat = jax.tree.map(
        lambda x: _flat(x) if hasattr(x, "shape") and x.ndim >= 1 else x,
        forcing,
    )

    # --- Bucket-derived soil moisture stress (slab analogue of root-zone β) ---
    w_frac = jnp.clip(W_flat / W_max, 0.0, 1.0)
    # ``w_frac_rz`` here is the unclamped bucket fraction — the canopy
    # uses it as fStress_soil / fStress_vcmax directly.  No beta_min
    # floor applied (the canopy module has its own thresholds).
    w_frac_rz = w_frac

    # --- Wind speed and direction (flattened) ---
    wind_speed = jnp.sqrt(
        forcing_flat.u_lowest ** 2
        + forcing_flat.v_lowest ** 2
        + U_min ** 2)
    wind_dir_x = forcing_flat.u_lowest / jnp.maximum(wind_speed, 1e-6)
    wind_dir_y = forcing_flat.v_lowest / jnp.maximum(wind_speed, 1e-6)

    # --- Slab thermal callback for the canopy Picard loop ---
    # Captures the start-of-step T_soil and slab heat capacity so each
    # Picard iteration can compute a fresh tentative end-of-step T_soil
    # from the candidate G value.
    heat_cap_total = C_soil * d_soil  # J / m^2 / K
    if two_layer:
        # The canopy sees the TOP layer; the conducted heat enters every
        # Picard pass through the implicit two-layer update.
        T_low_flat = _flat(state.T_soil_low.data)
        d_low = d_soil - config.d_top

        def _slab_thermal_cb(G, dt_):
            return two_layer_soil_update(
                T_soil_flat, T_low_flat, G, dt_, C_soil, config.d_top, d_low,
                config.k_soil)[0]
    else:
        def _slab_thermal_cb(G, dt_):
            return T_soil_flat + dt_ * G / heat_cap_total

    # State-carried TgC EMA (flattened) takes precedence over any
    # ``CanopyLandParams.TgC`` override (which the canopy uses if
    # ``TgC_override`` is None).
    TgC_override = _flat(state.TgC) if state.TgC is not None else None

    # Phase 6 / Stage 2b: prognostic LAI feedback.  ``compute_prognostic_lai``
    # returns ``C_fol / LCMA`` if differland carbon + use_prognostic_lai
    # are both active (the flag defaults to False; enable explicitly on
    # the canopy surface scheme to opt in).  For slab on cubed-sphere
    # shapes, the carbon_state is (6, n, n) matching the slab state; we
    # flatten it for the canopy vmap and unflatten is not needed because
    # LAI_override is only read inside the canopy compute function.
    _lai_full = compute_prognostic_lai(carbon_state, config, config.surface_scheme)
    LAI_override = _flat(_lai_full) if _lai_full is not None else None

    # One albedo for the column, absorbed and handed to the atmosphere, as in
    # multilayer_land: snow of the state's amount and age on each band's own
    # snow-free albedo.  The canopy absorbs with the start-of-step snow; the
    # atmosphere gets that of the post-step snow, in the precision the state
    # stores, with which the next step absorbs.
    def _snowy_bands(swe, age):
        return tuple(compute_land_albedo(
            lat, swe.astype(snow.dtype), age.astype(snow_age.dtype), config.land_albedo,
            base_albedo=_unflat(jnp.broadcast_to(a, T_soil_flat.shape)))
            for a in canopy_band_albedo(lp, T_soil_flat.shape[0]))

    # --- Canopy surface flux closure ---
    # Under the canopy the ground IS the snowpack where snow lies, so its latent
    # flux is charged L_s inside the solve; the leaves are charged L_v.  Snow is
    # a saturated surface: the bucket does not throttle it (beta = 1, as in the
    # SimpleSEB path).
    band_albedo = (tuple(map(_flat, _snowy_bands(snow, snow_age)))
                   if config.snow_albedo_feedback else None)
    if forcing_flat.sw_net is not None:
        # The radiation solve reflected with the albedo of an earlier export:
        # absorb what it delivered, not what today's snow would.
        band_albedo = bands_absorbing(
            *(band_albedo or canopy_band_albedo(lp, T_soil_flat.shape[0])),
            forcing_flat.sw_down, forcing_flat.sw_net, config.surface_scheme.sw_scheme)
    has_snow = snow_flat > 1e-6
    surface_out = compute_two_leaf_canopy_fluxes(
        T_soil_top=T_soil_flat,
        forcing=forcing_flat,
        canopy_config=config.surface_scheme,
        land_config=config,
        canopy_params=lp,
        w_frac_rz=w_frac_rz,
        wind_speed=wind_speed,
        wind_dir_x=wind_dir_x,
        wind_dir_y=wind_dir_y,
        soil_thermal_fn=_slab_thermal_cb,
        dt=dt,
        TgC_override=TgC_override,
        LAI_override=LAI_override,
        w_frac_soil_evap=jnp.where(has_snow, 1.0, w_frac),
        ground_latent_heat=surface_latent_heat(T_soil_flat, has_snow),
        band_albedo=band_albedo,
    )

    # --- Slab post-flux: snow, bucket, T_soil dT/dt (flattened) ---
    G_surface = surface_out.G_soil  # canopy-converged ground heat flux

    snow_new, snow_age_new, snow_melt = update_snow(
        snow_flat, snow_age_flat, T_soil_flat, _flat(forcing.precip_snow), dt,
        Q_net=G_surface,
        snow_melt_rate=config.snow_melt_rate,
        T_snow_melt=config.T_snow_melt,
        snow_age_activation_K=config.land_albedo.snow_age_activation_K,
    )
    # melt at T_freeze, L_f(T_freeze) == L_f
    melt_energy = snow_melt * latent_heat_fusion(constants.T_freeze) / dt

    # Slab energy balance: net energy into soil = G - melt_energy.
    # NOTE: the canopy already accounts for SW/LW/SH/LE in G; melt is the
    # only additional sink at this layer.
    Q_net_slab = G_surface - melt_energy
    if not two_layer:
        T_soil_new = T_soil_flat + dt * Q_net_slab / heat_cap_total

    # --- Latent mass partition ---
    # Each stream becomes water with the latent heat the solve charged it, as in
    # multilayer_land: the ground (less the canopy-air condensate) leaves the
    # pack at L_s over snow, transpiration leaves the bucket at L_v.  Leaf dew
    # over snow has no canopy store and frosts the pack; the fusion heat it
    # releases is in ``evap_excess_energy``.
    L_ground = surface_out.L_soil
    L_leaf = charged_latent_heat("two_leaf", T_soil_flat)
    E_ground = surface_out.LE_soil / L_ground - surface_out.condensation
    E_leaf = surface_out.LE_canopy / L_leaf

    snow_after_melt = snow_new
    max_sublim = jnp.maximum(snow_after_melt / dt, 0.0)
    sublim_demand = jnp.where(has_snow, E_ground + jnp.minimum(E_leaf, 0.0), 0.0)
    sublim_actual = jnp.minimum(sublim_demand, max_sublim)
    sublim_actual = jnp.where(sublim_demand < 0.0, sublim_demand, sublim_actual)
    snow_new = jnp.maximum(snow_new - sublim_actual * dt, 0.0)

    precip_rain = _flat(forcing.precip_total) - _flat(forcing.precip_snow)
    melt_rate = snow_melt / dt

    # Snow-free: one latent heat for every stream (L_ground == L_leaf == L_v).
    soil_evap_demand = jnp.where(has_snow, jnp.maximum(E_leaf, 0.0),
                                 surface_out.lhflx / L_leaf)
    P_input = precip_rain + melt_rate
    _runoff_scheme = config.runoff_scheme
    if _runoff_scheme == "topmodel":
        W_new, soil_evap_actual, runoff, _runoff_inf, _runoff_sat = partition_topmodel_runoff(
            W_flat, P_input, soil_evap_demand, dt, W_max,
            config.K_infiltration, config.infil_suction_boost, config.topmodel,
            infiltration_excess=config.infiltration_excess,
        )
    elif _runoff_scheme == "bucket":
        W_new, soil_evap_actual, runoff, _runoff_inf, _runoff_sat = partition_bucket_runoff(
            W_flat, P_input, soil_evap_demand, dt, W_max,
            config.K_infiltration, config.infil_suction_boost,
            infiltration_excess=config.infiltration_excess,
        )
    else:
        raise ValueError(
            f"Unknown land runoff_scheme {_runoff_scheme!r}; "
            "expected one of: 'bucket', 'topmodel'."
        )
    evap_rate_actual = sublim_actual + soil_evap_actual
    lhflx_actual = sublim_actual * L_ground + soil_evap_actual * L_leaf
    # = surface_out.lhflx - lhflx_actual: demand the stores could not meet, plus
    # the fusion heat of leaf dew that froze onto the pack.
    evap_excess_energy = (
        (sublim_demand - sublim_actual) * L_ground
        + (soil_evap_demand - soil_evap_actual) * L_leaf
        + jnp.minimum(E_leaf, 0.0) * (L_leaf - L_ground))

    if two_layer:
        # G, melt and the unrealised latent energy all enter the top layer in
        # one implicit two-layer update.  The Picard loop runs a fixed number
        # of damped passes, so G was evaluated at the canopy's last ground
        # temperature T_ref, not at the start-of-step top layer.  With the
        # canopy's implicit_ground_flux (default) apply the multilayer
        # convention (CLM5 eq. 2.6.15, #2542): shift G to the start-of-step
        # top layer, solve with the Robin term, and send both corrections to
        # sensible heat.  Sign: positive INTO the soil; SH positive up.
        G_in = Q_net_slab + evap_excess_energy
        lam = surface_out.surface_conductance
        if lam is not None:
            G_shift = lam * (surface_out.surface_conductance_T_ref - T_soil_flat)
            G_in = G_in + G_shift
        T_soil_new, T_low_new = two_layer_soil_update(
            T_soil_flat, T_low_flat, G_in, dt, C_soil, config.d_top, d_low,
            config.k_soil, surface_conductance=0.0 if lam is None else lam)
        if lam is not None:
            sh_correction = lam * (T_soil_new - T_soil_flat) - G_shift
    else:
        # Excess (unrealised) latent flux warms the slab.
        T_soil_new = T_soil_new + dt * evap_excess_energy / heat_cap_total
    # End-of-step bucket fraction, on the flat axis W_max lives on (carbon below).
    w_frac_new = jnp.clip(W_new / W_max, 0.0, 1.0)

    # --- Reshape back to original (cubed-sphere or columnar) shape ---
    T_soil_new   = _unflat(T_soil_new)
    T_soil_low_new = (state.T_soil_low.replace(data=_unflat(T_low_new))
                      if two_layer else None)
    W_new        = _unflat(W_new)
    snow_new     = _unflat(snow_new)
    snow_age_new = _unflat(snow_age_new)
    runoff       = _unflat(runoff)
    lhflx_actual_full = _unflat(lhflx_actual)

    # Advance state-carried TgC EMA if present.
    if state.TgC is not None:
        TgC_new = advance_TgC_ema(state.TgC, forcing.T_lowest, dt)
    else:
        TgC_new = None

    new_state = LandState(
        T_soil=state.T_soil.replace(data=T_soil_new),
        W_bucket=state.W_bucket.replace(data=W_new),
        snow_depth=state.snow_depth.replace(data=snow_new),
        snow_age=state.snow_age.replace(data=snow_age_new),
        runoff=runoff,
        TgC=TgC_new,
        T_soil_low=T_soil_low_new,
    )

    # Post-step coupler-facing surface state (re-uses canopy-derived
    # emissivity from surface_out, and its albedo where snow_albedo_feedback is
    # off).  T_soil_new is already unflattened above; surface_out fields are
    # still flat.
    # ``T_sfc`` is the AERODYNAMIC surface temperature for the atmosphere's
    # sensible-heat coupling: the canopy air-space temperature ``Tc`` (the
    # exchange node, H_tot = rho*cp*(Tc - Ta)/Ra), NOT the soil temperature.
    # The LW-derived radiometric ``T_surface`` is carried separately as T_rad.
    # (``T_soil_new`` remains the soil thermal prognostic in the land state.)
    response_T_surface     = _unflat(surface_out.T_canopy_air)
    if config.snow_albedo_feedback:
        response_albedo = broadband_albedo(*_snowy_bands(snow_new, snow_age_new),
                                           config.surface_scheme.sw_scheme)
    elif forcing.sw_net is None:
        response_albedo = _unflat(surface_out.albedo)
    else:       # its own: surface_out has that of the light it was given
        response_albedo = _unflat(broadband_albedo(
            *canopy_band_albedo(lp, T_soil_flat.shape[0]), config.surface_scheme.sw_scheme))
    response_emissivity    = _unflat(surface_out.emissivity)
    response_z0            = _unflat(surface_out.z0)
    response_q_surface     = _unflat(surface_out.q_surface)
    response_shflx         = _unflat(surface_out.shflx)
    if two_layer and surface_out.surface_conductance is not None:
        response_shflx = response_shflx + _unflat(sh_correction)
    response_tau_x         = _unflat(surface_out.tau_x)
    response_tau_y         = _unflat(surface_out.tau_y)
    response_lw_up         = _unflat(surface_out.lw_up)

    # --- Carbon cycle ---
    if config.carbon.scheme != "none":
        lat_arr = lat if lat is not None else jnp.zeros_like(T_soil)
        if surface_out.gpp is not None:
            gpp_override = _unflat(surface_out.gpp)
        else:
            gpp_override = None
        # Slab carbon path: pass start-of-step bucket beta as the
        # moisture forcing (consistent with the existing SimpleSEB path).
        beta_soil_new = config.beta_min + (1.0 - config.beta_min) * _unflat(w_frac_new)
        carbon_state_new, co2_flux = step_carbon(
            carbon_state, forcing.sw_down, T_soil_new, forcing.co2_ppmv,
            beta_soil_new, lat_arr, doy, forcing.precip_total,
            config.carbon, dt, gpp_override=gpp_override,
        )
    else:
        carbon_state_new = carbon_state
        co2_flux = jnp.zeros_like(T_soil_new)

    response = TileResponse(
        T_sfc=response_T_surface,
        # Emission-equivalent canopy temperature for the LW boundary: the
        # two-leaf ``surface_out.T_surface`` satisfies eps_col*sigma*T_surface^4
        # = LW_emit, whereas ``T_sfc`` above is the aerodynamic canopy air-space
        # temperature ``Tc`` used by the (linear) sensible-heat path.  The tile
        # blend MUST emit with this radiometric T_rad, not Tc, or LW conservation
        # breaks for vegetated cells.
        T_rad=_unflat(surface_out.T_surface),
        albedo=response_albedo,
        emissivity=response_emissivity,
        z0=response_z0,
        q_surface=response_q_surface,
        shflx=response_shflx,
        lhflx=lhflx_actual_full,
        tau_x=response_tau_x,
        tau_y=response_tau_y,
        lw_up=response_lw_up,
        u_ocean_sfc=jnp.zeros_like(T_soil_new),
        v_ocean_sfc=jnp.zeros_like(T_soil_new),
        co2_flux=co2_flux,
        # Freshwater leaving the column to the ocean = bucket overflow
        # runoff [kg/m²/s]; closes the coupler water budget.
        freshwater_flux=runoff,
        # Land does not extract heat or exert stress on the ocean.
        ocean_heat_extraction=jnp.zeros_like(T_soil_new),
        ocean_stress_x=jnp.zeros_like(T_soil_new),
        ocean_stress_y=jnp.zeros_like(T_soil_new),
        # Phase-aware moisture mass flux (kg/m²/s): the actual evaporation
        # rate that produced lhflx_actual_full.
        surface_mass_flux=_unflat(evap_rate_actual),
        frozen_mass_flux=_unflat(sublim_actual),
        # Land tile does not exchange salt with the ocean directly.
        salt_flux=jnp.zeros_like(T_soil_new),
    )

    return new_state, response, carbon_state_new, surface_out
