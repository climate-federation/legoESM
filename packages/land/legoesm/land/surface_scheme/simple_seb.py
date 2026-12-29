"""Simple bulk-flux surface energy balance (SimpleSEB).

``SimpleSEB`` is the default surface scheme for the slab and multilayer
land models.  The surface behaves as a homogeneous skin with temperature
equal to the top-layer soil T (multilayer) or the single-slab T.  Fluxes
are computed via bulk transfer with an optional stomatal down-regulation
(Jarvis or coupled Leuning Farquhar + Ball-Berry / Medlyn via
``legoesm.land.stomata_utils.compute_effective_beta``).

``SimpleSEBConfig`` is a marker NamedTuple — it has no scheme-specific
parameters because the stomatal / carbon configuration is still read
from ``config.stomata`` at the top level of ``LandConfig`` /
``MultiLayerLandConfig``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from legoesm import constants
from legoesm.thermo import (
    latent_heat_sublimation, latent_heat_vaporization, saturation_mixing_ratio,
    saturation_mixing_ratio_ice)
from legoesm.core.bulk_flux import (
    beta_limited_surface_humidity, simple_bulk_fluxes, compute_most_fluxes, surface_flux_widths,
    surface_reference_state)
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.surface_energy import surface_radiation_fluxes
from legoesm.land.carbon.config import CarbonState
from legoesm.land.stomata_utils import compute_effective_beta
from legoesm.land.surface_scheme.base import SurfaceFluxOutput
from legoesm.surface_albedo import land_albedo as compute_land_albedo


# --- SimpleSEB cold-start numerics safety guards (peers; NOT climate-tuning knobs) ---
# Public so the slab-land inline flux path (slab_land.step_land) applies the SAME
# two guards instead of carrying its own copy (single source of truth).
# Ceiling on the neutral-equivalent bulk transfer coefficient for the MOST land
# fluxes: the default floor lets C_e reach ~0.64 at extreme cold-start instability,
# turning a ~0.6 g/kg humidity gradient into a spurious ~4900 W/m2 latent shock that
# NaNs the thin top soil layer.  0.02 is a generous strong-instability bound (>> the
# ~3.4e-3 neutral value), so it binds ONLY on pathological cold-start columns and is
# climatologically inert (byte-identical) once the surface has spun up.
LAND_MAX_EXCHANGE_COEFF = 0.02
# Floor on the CONDENSATION (negative) latent flux [W/m2] (issue #730): a cold/dry
# surface under moister advected air can produce a spurious ~-3000 W/m2 condensation
# flux (vs real frost/dew ~O(10-100)) which the SEB balances at an unphysical hot skin
# T -> thin top-layer runaway (land skin 224 -> 1156 K -> NaN in coupled AMIP without
# it).  -150 W/m2 is safely ABOVE any real frost/dew, so near-inert; only CONDENSATION
# is floored (evaporation stays free so the SEB keeps its self-limiting feedback).
# None disables it.
LAND_CONDENSATION_FLOOR_W = -150.0
# Perturbation [K] for the one-sided finite-difference linearisation of the turbulent
# fluxes when building the semi-implicit surface conductance (Robin BC).  Small enough
# for an accurate slope, large enough to stay above bulk-flux round-off.
_SURFACE_LIN_DT_K = 0.1
# Humidity [kg/kg] below which the layered path's exchange coefficient falls back
# from the secant E / (q_c - q_air) (0/0 there) to a finite-difference slope.
_VAPOUR_COND_DQ = 1.0e-5


class SimpleSEBConfig(NamedTuple):
    """Marker config for the simple bulk-flux surface scheme.

    Has no fields — the stomatal / carbon configuration lives on
    ``config.stomata`` at the top level of ``LandConfig`` /
    ``MultiLayerLandConfig``.  This NamedTuple only exists so that the
    ``surface_scheme`` dispatch in ``step_*_land`` can distinguish it
    from ``TwoLeafCanopyConfig`` via ``isinstance``.
    """


def compute_simple_seb_fluxes(
    *,
    T_surface: jnp.ndarray,
    snow: jnp.ndarray,
    snow_age: jnp.ndarray,
    beta_soil: jnp.ndarray,
    forcing: AtmToSurface,
    land_config,
    U_min: float,
    lat: jnp.ndarray | None,
    carbon_state: CarbonState | None,
    dt: float,
    land_params,
    albedo_land,
    emissivity,
    z0,
    snow_cover: jnp.ndarray | None = None,
) -> SurfaceFluxOutput:
    """Compute SimpleSEB surface fluxes for one time step.

    Operates identically for slab (``T_surface = T_soil``,
    ``beta_soil`` from bucket) and multilayer (``T_surface = T_soil[:, 0]``,
    ``beta_soil`` from root-zone weighted theta).  The caller prepares
    the per-column ``beta_soil`` and surface parameters so this function
    is agnostic to whether soil state is a slab or a multi-layer column.

    Parameters
    ----------
    T_surface : (ncol,) skin temperature [K]
    snow      : (ncol,) snow water equivalent [kg/m^2]
    snow_age  : (ncol,) snow age [s]
    beta_soil : (ncol,) root-zone weighted soil moisture beta [0-1]
    forcing   : atmospheric forcing fields
    land_config : LandConfig or MultiLayerLandConfig
                  (must have ``stomata``, ``carbon``, ``snow_albedo_feedback``,
                  ``land_albedo``, ``bulk_scheme``, ``Cd_land``, ``Ch_land``,
                  ``z_ref``, ``bulk_n_iter``)
    U_min     : minimum wind speed floor [m/s]
    lat       : latitude [rad] (for snow-albedo feedback)
    carbon_state : current carbon pool state (for Farquhar coupling)
    dt        : time step [s]
    land_params : optional LandSurfaceParams
    albedo_land : spatial or scalar bare-land albedo
    emissivity  : spatial or scalar emissivity
    z0          : spatial or scalar roughness length [m]
    snow_cover  : optional (ncol,) fractional snow cover f of the layered pack.
                  Snow (ice-saturated, free) and soil (beta-limited) then exchange
                  separately and are area-weighted; ``LE_snow`` returns the pack's
                  share.  ``None`` keeps the binary snow/no-snow surface.

    Returns
    -------
    SurfaceFluxOutput with ``gpp`` populated if ``stomata.enabled`` and
    ``carbon.scheme == "differland"``.
    """
    # --- Wind speed with floor ---
    wind_speed = jnp.sqrt(
        forcing.u_lowest ** 2 + forcing.v_lowest ** 2 + U_min ** 2)

    # --- Stomatal + Farquhar beta (uses forcing.sw_down, co2, q_lowest) ---
    beta, gpp_farq, sif_farq = compute_effective_beta(
        T_surface, forcing, beta_soil, land_config, carbon_state, dt,
        land_params=land_params)

    # Ratio used in the post-flux q_surface recomputation to carry
    # stomatal limitation through the updated soil-moisture state.
    stomatal_ratio = beta / jnp.maximum(beta_soil, 1e-10)

    # --- Surface saturation humidity: ice over snow, liquid over bare soil ---
    q_sat_liq = saturation_mixing_ratio(T_surface, forcing.p_surface)
    q_sat_ice = saturation_mixing_ratio_ice(T_surface, forcing.p_surface)
    # Iter-68 audit fix (ported from main during the jianing/land ↔ main
    # sync 2026-06-03).  A brief warm-surface snowfall event would
    # otherwise flip the latent-heat phase to L_s for the whole step even
    # though the new snow melts in seconds.  Gate the phase decision on
    # (existing snowpack) OR (fresh snowfall AND T_surface < T_freeze) so
    # we only enter snow phase when the snow can actually survive the step.
    fresh_snow_mass = forcing.precip_snow * dt
    has_existing_snow = snow > 1e-6
    has_surviving_fresh_snow = (
        (fresh_snow_mass > 1e-6) & (T_surface < constants.T_freeze)
    )
    has_snow = has_existing_snow | has_surviving_fresh_snow
    q_sat_sfc = jnp.where(has_snow, q_sat_ice, q_sat_liq)
    # Snow surface is freely evaporating (snowpack limits later).
    beta_effective = jnp.where(has_snow, 1.0, beta)
    # Condensation is NOT moisture-limited: water arriving on the surface does
    # not have to come out of the soil.  Where the surface is colder than the
    # air is moist (q_sat < q_air) the resistance drops out, so real dew and
    # frost survive while a dry soil can never manufacture them.
    beta_effective = jnp.where(q_sat_sfc < forcing.q_lowest, 1.0, beta_effective)
    # beta throttles the GRADIENT, not the absolute humidity.  The product form
    # beta*q_sat used here previously is not the beta method: beta is a flux
    # efficiency (r_a/(r_a+r_s)), and applying it to a humidity leaves
    #     E = beta*E_pot - rho*(1-beta)*q_air/r_a,
    # whose second term is a condensation source that GROWS as the soil dries.
    # Measured, offline global 5-year: latent flux pinned at its -150 W/m2
    # condensation clamp over 91 % of land, mean -103, i.e. 3.6 mm/day of dew --
    # more than global mean rainfall -- with the surface balancing it at 310 K
    # everywhere and the Sahara irrigated to 0.276 volumetric moisture.
    # This is the SAME helper the atmospheric surface layer already uses, so the
    # two now agree instead of disagreeing on the SIGN of the flux (at
    # q_air=0.010, q_sat=0.020, beta=0.4 the old form gave condensation where
    # the atmosphere's gave evaporation).  f_land=1: this is the land tile.
    q_sfc = beta_limited_surface_humidity(
        q_sat_sfc, forcing.q_lowest, jnp.ones_like(q_sat_sfc), beta_effective)

    # Phase-appropriate latent heat (consistent with iter-68 gate above).
    from legoesm.thermo import surface_latent_heat
    L_eff = surface_latent_heat(T_surface, has_snow)

    # --- Bulk fluxes ---
    # Dispatch hardening (restores the guard lost when this dispatch moved
    # out of step_multilayer_land in the surface-scheme refactor): an unknown
    # bulk_scheme must raise, not silently run the constant-coefficient else.
    _valid_bulk = ("constant", "most", "coare3", "large_yeager")
    if land_config.bulk_scheme not in _valid_bulk:
        raise ValueError(
            f"Unknown bulk_scheme {land_config.bulk_scheme!r}; "
            f"expected one of {_valid_bulk}."
        )
    rho = forcing.rho_lowest
    T_ref, z_ref = surface_reference_state(
        forcing.T_lowest, land_config.z_ref, forcing.z_lowest)

    def _bulk(T_s, q_s, L):
        if land_config.bulk_scheme in ("most", "coare3", "large_yeager"):
            tx, ty, sh, lh, ustar, km, kh, _ = compute_most_fluxes(
                forcing.u_lowest, forcing.v_lowest,
                T_ref, forcing.q_lowest,
                T_s, q_s, rho,
                z_ref=z_ref,
                z0_init=z0,
                scheme=land_config.bulk_scheme,
                n_iter=land_config.bulk_n_iter,
                L_latent=L,
                max_exchange_coeff=LAND_MAX_EXCHANGE_COEFF,
                return_exchange=True,
                **surface_flux_widths(land_config),
            )
        else:
            ustar = None   # constant-coefficient law: no friction velocity
            km, kh = land_config.Cd_land * wind_speed, land_config.Ch_land * wind_speed
            tx, ty, sh, lh = simple_bulk_fluxes(
                forcing.u_lowest, forcing.v_lowest,
                forcing.T_lowest, forcing.q_lowest,
                T_s, q_s, rho, wind_speed,
                land_config.Cd_land, land_config.Ch_land,
                L_latent=L,
            )
        # Cold-start condensation floor (issue #730): bound the spurious (negative)
        # condensation shock BEFORE it enters G_soil / the returned demand;
        # evaporation (positive lhflx) stays free.  See LAND_CONDENSATION_FLOOR_W.
        # On the layered path it bounds each component (snow, soil) per unit of its
        # own area before the f / (1-f) weighting, so the cell total stays >= floor.
        lh_raw = lh
        if LAND_CONDENSATION_FLOOR_W is not None:
            lh = jnp.maximum(lh, LAND_CONDENSATION_FLOOR_W)
        return tx, ty, sh, lh, lh_raw, ustar, km, kh

    def _layered_q(T_s):
        # Layered pack (fractional cover f): the snow is an ice-saturated, freely
        # evaporating surface; the soil is beta-limited with the dew bypass.
        q_ice = saturation_mixing_ratio_ice(T_s, forcing.p_surface)
        q_liq = saturation_mixing_ratio(T_s, forcing.p_surface)
        b = jnp.where(q_liq < forcing.q_lowest, 1.0, beta)
        return q_ice, beta_limited_surface_humidity(
            q_liq, forcing.q_lowest, jnp.ones_like(q_liq), b)

    LE_snow = None
    vapour_conductance = None
    if snow_cover is None:
        tau_x, tau_y, shflx, lhflx, _, _ustar, km, kh = _bulk(T_surface, q_sfc, L_eff)
        tau_mag = None if _ustar is None else rho * _ustar ** 2
    else:
        # Snow and soil exchange computed SEPARATELY, then area-weighted by f and
        # 1-f.  One blended surface (f-weighted q_sat, beta and L) put about f of
        # the snow's potential on the column, and the caller then gave the pack f
        # of THAT (f^2): measured 13.8-21 W/m2 of latent demand left unmet on a
        # dry soil under f = 0.10-0.66.  ``LE_snow`` (per unit CELL area) is the
        # pack's share, which the multilayer partition charges to the pack.
        f = snow_cover
        q_sfc_snow, q_sfc_soil = _layered_q(T_surface)
        _L_s, _L_v = latent_heat_sublimation(T_surface), latent_heat_vaporization(T_surface)
        _snow = _bulk(T_surface, q_sfc_snow, _L_s)
        _soil = _bulk(T_surface, q_sfc_soil, _L_v)
        tau_x, tau_y, shflx, lhflx = (
            f * a + (1.0 - f) * b for a, b in zip(_snow[:4], _soil[:4]))
        km, kh = (f * a + (1.0 - f) * b for a, b in zip(_snow[6:], _soil[6:]))
        LE_snow = f * _snow[3]
        # Solved stress magnitude rho*u*^2, area-weighted like (tau_x, tau_y).
        tau_mag = (None if _snow[5] is None
                   else rho * (f * _snow[5] ** 2 + (1.0 - f) * _soil[5] ** 2))
        q_sfc = f * q_sfc_snow + (1.0 - f) * q_sfc_soil
        # Cell vapour conductance [kg m-2 s-1 per kg/kg], > 0: the exchange
        # coefficient AT THE SOLVED HUMIDITY (and stability) of each component,
        # E_raw / (q_c - q_air) from the UNFLOORED flux, area-weighted.  Under MOST
        # the coefficient depends on q through stability, so a local slope dE/dq
        # is not it.  Where q_c ~ q_air the secant is 0/0 and the slope (the same
        # coefficient in that limit) is used.  The caller exports q_air + E / g
        # from the REALISED vapour flux E, so the exported humidity implies that
        # flux in sign and magnitude through this coefficient.
        def _coeff(q_c, L, raw):
            dq_c = q_c - forcing.q_lowest
            slope = (_bulk(T_surface, q_c + _VAPOUR_COND_DQ, L)[4] - raw) / (
                L * _VAPOUR_COND_DQ)
            ok = jnp.abs(dq_c) > _VAPOUR_COND_DQ
            secant = (raw / L) / jnp.where(ok, dq_c, 1.0)
            return jnp.where(ok, secant, slope)

        vapour_conductance = (f * _coeff(q_sfc_snow, _L_s, _snow[4])
                              + (1.0 - f) * _coeff(q_sfc_soil, _L_v, _soil[4]))

    # --- Surface albedo (iter-71 audit fix ported from main 2026-06-03) ---
    # Use the SAME effective snow mass as the iter-68 bulk-flux phase
    # decision above so SW absorption does not lag the LH/SH phase
    # transition by one step on every fresh-snow event.  Without this
    # consistency, albedo would treat the column as snow-free for one
    # step while LH was already computed as snow phase.
    snow_effective = jnp.where(
        has_existing_snow | has_surviving_fresh_snow,
        snow + jnp.where(has_surviving_fresh_snow, fresh_snow_mass, 0.0),
        snow,
    )
    if land_config.snow_albedo_feedback and lat is not None:
        # Snow-free base = the per-cell ``albedo_land`` (CLM PFT / soil-colour map or
        # the trainable per-PFT albedo), NOT the latitude-band vegetation albedo —
        # otherwise the calibrated per-cell / per-PFT albedo (and its gradient) is
        # dropped whenever the snow feedback is on (bright deserts + trainable pft_alb).
        alpha = compute_land_albedo(
            lat, snow_effective, snow_age, land_config.land_albedo,
            base_albedo=jnp.broadcast_to(jnp.asarray(albedo_land), T_surface.shape))
    else:
        alpha = jnp.broadcast_to(jnp.asarray(albedo_land), T_surface.shape)

    # --- Radiation ---
    sw_net, lw_net, lw_up = surface_radiation_fluxes(
        forcing.sw_down, forcing.lw_down, T_surface, alpha, emissivity)
    if forcing.sw_net is not None:      # what the radiation solve delivered
        sw_net = forcing.sw_net

    # --- Ground heat flux (residual of surface energy balance) ---
    G_soil = sw_net + lw_net - shflx - lhflx

    # --- Semi-implicit surface conductance lambda = -dG_soil/dT_sfc (>= 0) for the
    # soil-thermal Robin BC (removes the explicit-coupling large-dt/thin-layer/stiff-
    # surface instability that otherwise diverges to NaN).  Longwave slope is analytic
    # (4 eps sigma T^3); the sensible + latent slopes are one-sided finite differences
    # re-evaluating the SAME bulk-flux scheme at T_surface + _SURFACE_LIN_DT_K.  All
    # slopes are clamped >= 0 so lambda can only ADD damping.  The latent slope uses
    # the DEMAND lhflx (the caller's post-hoc water-limiting is not visible here); when
    # evaporation is supply-limited that slightly OVER-damps, which errs toward
    # stability (the guard's purpose) and never destabilises.  Consumed by
    # solve_soil_thermal(surface_conductance=...).
    T_sfc_lin = T_surface + _SURFACE_LIN_DT_K
    # The SAME bounded-gradient + dew-bypass formula as the actual flux above.
    # Review caught the first pass leaving the product form here: the baseline
    # flux then used one formula and the perturbed flux another, so the finite
    # difference carried an artificial -(1-beta)*q_air offset and the >=0 clamp
    # on the inferred conductance could zero the implicit latent damping.
    if snow_cover is None:
        _q_sat_lin = jnp.where(
            has_snow,
            saturation_mixing_ratio_ice(T_sfc_lin, forcing.p_surface),
            saturation_mixing_ratio(T_sfc_lin, forcing.p_surface),
        )
        _beta_lin = jnp.where(_q_sat_lin < forcing.q_lowest, 1.0, beta_effective)
        q_sfc_lin = beta_limited_surface_humidity(
            _q_sat_lin, forcing.q_lowest, jnp.ones_like(_q_sat_lin), _beta_lin)
        _, _, shflx_lin, lhflx_lin, *_ = _bulk(T_sfc_lin, q_sfc_lin, L_eff)
    else:
        # Same per-component exchange as the flux above (latent heats held at
        # T_surface, as L_eff is on the binary path).
        _qs_lin, _ql_lin = _layered_q(T_sfc_lin)
        _sn = _bulk(T_sfc_lin, _qs_lin, latent_heat_sublimation(T_surface))
        _so = _bulk(T_sfc_lin, _ql_lin, latent_heat_vaporization(T_surface))
        shflx_lin = f * _sn[2] + (1.0 - f) * _so[2]
        lhflx_lin = f * _sn[3] + (1.0 - f) * _so[3]
    _emis_b = jnp.broadcast_to(jnp.asarray(emissivity), T_surface.shape)
    lambda_lw = 4.0 * _emis_b * constants.sigma_sb * T_surface ** 3
    lambda_sh = jnp.maximum((shflx_lin - shflx) / _SURFACE_LIN_DT_K, 0.0)
    lambda_lh = jnp.maximum((lhflx_lin - lhflx) / _SURFACE_LIN_DT_K, 0.0)
    surface_conductance = lambda_lw + lambda_sh + lambda_lh

    return SurfaceFluxOutput(
        shflx=shflx, lhflx=lhflx,
        tau_x=tau_x, tau_y=tau_y,
        sw_net=sw_net, lw_net=lw_net, lw_up=lw_up,
        G_soil=G_soil,
        T_surface=T_surface,
        q_surface=q_sfc,
        albedo=alpha,
        emissivity=jnp.broadcast_to(jnp.asarray(emissivity), T_surface.shape),
        z0=jnp.broadcast_to(jnp.asarray(z0), T_surface.shape),
        gpp=gpp_farq,
        sif=sif_farq,
        stomatal_ratio=stomatal_ratio,
        surface_conductance=surface_conductance,
        LE_snow=LE_snow,
        vapour_conductance=vapour_conductance,
        tau_mag=tau_mag,
        exchange=(rho * km, rho * kh),
        # Canopy-specific diagnostics left as None
    )
