"""Skin temperature, snow and melt ponds on PRESCRIBED sea ice (AMIP runs).

An AMIP run prescribes where the ice is.  CESM's prescribed-ice mode (CICE
5.1.2, ``ice_prescribed_mod.F90``) also fixes its thickness (2 m north, 1 m
south), but lets snow and melt ponds evolve on it, and the ice's brightness
follows them.  This module does the same with three numbers per unit ICE area
(:class:`IceCover`): skin temperature, snow mass and pond water.

Fitted, not ported: CICE computes the brightness with a delta-Eddington solver
over snow grain size, brine and pond depth.  :func:`prescribed_ice_albedo` is a
smooth function of skin temperature, snow depth, pond share and ice thickness
fitted to hourly means of an unchanged CESM 2.1 run (June, July and December
1979).  Offline under that run's own sky, a month at a time, the sunlight
reflected per ice area is within 3 W/m2 of CESM's in the six months not used for
the fit (May, August to November 1979, January 1980) and 5 too low in June; the
0.80 -> 0.50 melt ramp of ``maykut_untersteiner`` is 26 too low in June and 25
too high in January.  Run through May to September in one go, June is 9 too low.

Known differences from CICE: one brightness for direct and diffuse light, and for
all wavelengths unless the run asks for bands
(:func:`prescribed_ice_albedo_by_band`); the inside of the ice has no temperature (sunlight absorbed
there is a named loss); rain on the ice is not counted; pond water is a memory
of the melt that only the brightness reads.

Changes of the prescribed ice cover: the snow DEPTH on the ice stays (as in
``ice_prescribed_mod.F90:462-472``), new ice starts bare.  Per grid cell, snow
therefore enters and leaves with the prescribed ice.

What a fixed thickness cannot store leaves the model as a named term of
:class:`IceCoverExchange`: melt water, snow turned to snow ice by flooding, ice
melted or sublimated from the slab, sunlight absorbed below the skin.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.smooth import (
    pnorm_smooth_min,
    positive_part_c1,
    smooth_relu,
    smoothstep_cubic,
)
from legoesm.core.time_utils import (
    NOLEAP_DAYS_PER_MONTH,
    NOLEAP_DAYS_PER_YEAR,
    NOLEAP_MONTH_STARTS,
)
from legoesm.ice.snow import combined_conductance
from legoesm.thermo import charged_latent_heat, latent_heat_fusion

_S_PER_DAY = 86400.0

__param_spec__ = {
    "PrescribedCoverConfig": {
        "scheme_key": "atm.prescribed_ice_cover",
        "excluded": {
            "skin_heat_capacity_J_m2_K": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "sun_below_thin": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "sun_below_thick": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "sun_below_depth_m": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "alpha_bare": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "alpha_pond": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "bare_ice_depth_m": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "alpha_snow_cold": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "alpha_snow_melting": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "snow_cover_depth_cold_m": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "snow_cover_depth_melting_m": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "melt_width_K": "smoothing width of a fitted ramp",
            "pond_freeze_width_K": "smoothing width of a fitted ramp",
            "pond_fill": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "pond_aspect_m": "CICE pndaspect, a fixed choice of the reference",
            "pond_share_onset": "numerics: finite slope at the first melt water",
            "pond_decay_days": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "melt_point_width_K": "smoothing width of a fitted ramp",
            "split_snow_cold": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "split_snow_melting": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "split_bare": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "split_pond": "fitted to CESM 2.1's prescribed ice: refit, do not tune",
            "visible_share": "measured in CESM 2.1: refit, do not tune",
            "limit_sharpness": "numerics: sharpness of the smooth minimum",
            "flooding_width_kg_m2": "smoothing width",
        },
        "params": {},
    },
}


class PrescribedCoverConfig(NamedTuple):
    # --- skin (heat capacity of 0.1 m of ice: follows the weather as CICE's layers do)
    skin_heat_capacity_J_m2_K: float = 2.0e5
    # --- share of the absorbed sunlight that passes the skin into the ice [-]:
    #     thick + (thin - thick) d / (snow depth + d)
    sun_below_thin: float = 0.37
    sun_below_thick: float = 0.17
    sun_below_depth_m: float = 0.08
    # --- brightness
    alpha_bare: float = 0.70              # melting ice without ponds, thick slab
    alpha_pond: float = 0.33              # under ponds, thick slab
    bare_ice_depth_m: float = 0.54        # e-folding thickness of the slab's brightness
    alpha_snow_cold: float = 0.84
    alpha_snow_melting: float = 0.73
    snow_cover_depth_cold_m: float = 0.013     # snow depth that hides half the ice
    snow_cover_depth_melting_m: float = 0.026
    melt_width_K: float = 1.4             # snow darkens over this range below 0 C
    pond_freeze_width_K: float = 3.75     # ponds brighten over this range below 0 C
    # --- pond water: share of the melt that stays on the ice; area share =
    #     sqrt(volume per ice area / pond_aspect_m)
    pond_fill: float = 0.7
    pond_aspect_m: float = 0.8            # CICE pndaspect: depth / area share
    pond_share_onset: float = 0.01        # [-] of pond_aspect_m
    pond_decay_days: float = 15.0         # refreezing well below 0 C
    melt_point_width_K: float = 0.3       # sunlight below the skin fills ponds this near 0 C
    # --- smooth limits (RULE 5)
    limit_sharpness: float = 8.0          # p-norm minimum: no more snow lost than there is; inf = hard
    flooding_width_kg_m2: float = 1.0     # 0 = hard
    # --- by band: half the visible minus near-infrared albedo, fitted to 41,000
    #     points of CESM 2.1 (rms 0.022; one value 0.033), and the visible share of
    #     the light over that ice, under which the broadband albedo above was fitted
    split_snow_cold: float = 0.147
    split_snow_melting: float = 0.208
    split_bare: float = 0.157
    split_pond: float = 0.226
    visible_share: float = 0.55


# CICE's prescribed slab (ice_prescribed_mod.F90:445-449) [m]
_THICKNESS_NORTH_M, _THICKNESS_SOUTH_M = 2.0, 1.0


class IceCover(NamedTuple):
    """The ice's own state per unit ICE area."""
    T_skin: jnp.ndarray     # [K]
    snow: jnp.ndarray       # [kg/m^2]
    # [kg/m^2] memory of the melt since the last freeze-up, read by the
    # brightness only: no store of the water budget, all melt water leaves
    pond: jnp.ndarray


class IceCoverExchange(NamedTuple):
    """One step's exchange per unit ice area.  Water and energy close:

    ``d(snow) = snowfall - snow_to_air - snow_melted - snow_flooded``
    ``C d(T_skin) = dt (f_net - sunlight below the skin) + conducted
    - L_f (snow_melted + ice_melted)``
    """
    snowfall: jnp.ndarray         # [kg/m^2]
    snow_to_air: jnp.ndarray      # [kg/m^2] sublimated snow; negative: frost
    ice_to_air: jnp.ndarray       # [kg/m^2] sublimated from the slab once the snow is gone
    snow_melted: jnp.ndarray      # [kg/m^2]
    ice_melted: jnp.ndarray       # [kg/m^2] from the slab once the snow is gone
    snow_flooded: jnp.ndarray     # [kg/m^2] pressed below the water line, now snow ice
    conducted: jnp.ndarray        # [J/m^2] from the sea into the skin
    sunlight_below: jnp.ndarray   # [J/m^2] absorbed below the skin


def prescribed_thickness(lat):
    """Slab thickness [m] of CESM's prescribed ice at latitude ``lat`` [any unit]."""
    return jnp.where(lat > 0.0, _THICKNESS_NORTH_M, _THICKNESS_SOUTH_M)


def snow_pond_at_day(path, day: float):
    """``(snow, pond water)`` [kg/m^2 of ice] at model day ``day`` (0 = 1 January),
    linear in time between the twelve month starts of the npz ``path``
    (``snow``, ``pond``: (12, cell); scripts/data/build_sea_ice_snow_init.py)."""
    d = day % NOLEAP_DAYS_PER_YEAR
    m = int(np.searchsorted(NOLEAP_MONTH_STARTS, d, side="right")) - 1
    w = (d - NOLEAP_MONTH_STARTS[m]) / NOLEAP_DAYS_PER_MONTH[m]
    with np.load(path) as z:
        return tuple((1.0 - w) * z[k][m] + w * z[k][(m + 1) % 12]
                     for k in ("snow", "pond"))


def pond_share(pond, cfg: PrescribedCoverConfig = PrescribedCoverConfig()):
    """Share of the ice under ponds: ``sqrt(volume / pond_aspect_m)``, levelling
    off at 1, with a finite slope at the first melt water."""
    x = pond / (constants.rho_water * cfg.pond_aspect_m)
    return x / jnp.sqrt(x + cfg.pond_share_onset) * (1.0 + x * x) ** -0.25


def _over_ice(T_skin, snow, pond, h_ice_m, cfg, bare, ponded, snow_cold, snow_melting):
    """Area mean of a property of bare ice, ponds, cold and melting snow."""
    below = T_skin - constants.T_freeze                       # [K], <= 0
    melting = smoothstep_cubic(1.0 + below / cfg.melt_width_K)
    wet = smoothstep_cubic(1.0 + below / cfg.pond_freeze_width_K)
    slab = 1.0 - jnp.exp(-h_ice_m / cfg.bare_ice_depth_m)
    ice = slab * (bare + pond_share(pond, cfg) * wet * (ponded - bare))
    bright = snow_cold + melting * (snow_melting - snow_cold)
    half = cfg.snow_cover_depth_cold_m + melting * (
        cfg.snow_cover_depth_melting_m - cfg.snow_cover_depth_cold_m)
    depth = snow / constants.rho_snow
    return ice + (bright - ice) * depth / (depth + half)


def prescribed_ice_albedo(T_skin, snow, pond, h_ice_m,
                          cfg: PrescribedCoverConfig = PrescribedCoverConfig()):
    """Broadband albedo of the ice from skin temperature [K], snow and pond
    water [kg/m^2 of ice] and slab thickness [m]."""
    return _over_ice(T_skin, snow, pond, h_ice_m, cfg, cfg.alpha_bare, cfg.alpha_pond,
                     cfg.alpha_snow_cold, cfg.alpha_snow_melting)


def prescribed_ice_albedo_by_band(T_skin, snow, pond, h_ice_m,
                                  cfg: PrescribedCoverConfig = PrescribedCoverConfig()):
    """``(mean, split)`` of the ice's visible and near-infrared albedo: visible =
    mean + split, near infrared = mean - split.  Light with the visible share
    ``cfg.visible_share`` meets :func:`prescribed_ice_albedo`."""
    split = _over_ice(T_skin, snow, pond, h_ice_m, cfg, cfg.split_bare, cfg.split_pond,
                      cfg.split_snow_cold, cfg.split_snow_melting)
    broadband = prescribed_ice_albedo(T_skin, snow, pond, h_ice_m, cfg)
    return broadband - (2.0 * cfg.visible_share - 1.0) * split, split


def advance_ice_cover(cover: IceCover, sw_net, lw_net, shflx, lhflx, snowfall, sic, *,
                      dt_s: float, h_ice_m, melt_cap_width_K: float = 0.0,
                      cfg: PrescribedCoverConfig = PrescribedCoverConfig(),
                      ) -> tuple[IceCover, IceCoverExchange]:
    """One step of the ice's skin temperature, snow and pond water.

    All fluxes are per unit ICE area.  ``sw_net``, ``lw_net`` [W/m^2, + into the
    ice]; ``shflx``, ``lhflx`` [W/m^2, + upward], both of the ``cice`` ice-tile
    law; ``snowfall`` [kg/m^2/s].  ``sic``: ice cover; a
    cell without ice returns bare ice at the freezing point of sea water, the
    state new ice starts from.

    Skin: ``C dT/dt = f_net + K (T_base - T)`` with the conductance ``K`` of snow
    and ice in series, backward Euler in the conduction, capped at 0 C.  The
    energy above the cap melts snow, then ice.
    """
    T, snow, pond = cover
    C, L_f = cfg.skin_heat_capacity_J_m2_K, latent_heat_fusion(constants.T_freeze)
    # --- skin temperature
    depth = snow / constants.rho_snow
    below = sw_net * (cfg.sun_below_thick + (cfg.sun_below_thin - cfg.sun_below_thick)
                      * cfg.sun_below_depth_m / (depth + cfg.sun_below_depth_m))
    f_net = sw_net - below + lw_net - shflx - lhflx           # + into the skin
    K = combined_conductance(h_ice_m, depth, constants.k_ice_default, constants.k_snow, 0.0, 0.0)
    r = dt_s / C
    T_free = (T + r * (f_net + K * constants.T_freeze_ocean)) / (1.0 + r * K)
    over = T_free - constants.T_freeze
    over = smooth_relu(over, 1.0 / melt_cap_width_K if melt_cap_width_K > 0.0 else jnp.inf)
    T_new = T_free - over
    melt = (C + dt_s * K) * over / L_f                        # [kg/m^2] >= 0
    # --- snow: gains first, then sublimation, melt, flooding
    fall = snowfall * dt_s
    vapour = lhflx / charged_latent_heat("cice", T) * dt_s
    frost = jnp.maximum(-vapour, 0.0)
    s = snow + fall + frost
    dry = pnorm_smooth_min(jnp.maximum(vapour, 0.0), s, cfg.limit_sharpness, 0.0)
    s = s - dry
    snow_melt = pnorm_smooth_min(melt, s, cfg.limit_sharpness, 0.0)
    s = s - snow_melt
    afloat = (constants.rho_ocean - constants.rho_ice) * h_ice_m   # [kg/m^2] the slab can carry
    flooded = positive_part_c1(s - afloat, 1.0 / cfg.flooding_width_kg_m2
                               if cfg.flooding_width_kg_m2 > 0.0 else jnp.inf)
    s = s - flooded
    # --- pond water
    at_melt = smoothstep_cubic(1.0 + (T_new - constants.T_freeze) / cfg.melt_point_width_K)
    wet = smoothstep_cubic(1.0 + (T_new - constants.T_freeze) / cfg.pond_freeze_width_K)
    fading = jnp.exp(-dt_s / (cfg.pond_decay_days * _S_PER_DAY) * (1.0 - wet))
    pond_new = pond * fading + cfg.pond_fill * (melt + at_melt * below * dt_s / L_f)

    ice = sic > 0.0
    new = IceCover(jnp.where(ice, T_new, constants.T_freeze_ocean),
                   jnp.where(ice, s, 0.0), jnp.where(ice, pond_new, 0.0))
    return new, IceCoverExchange(
        snowfall=fall, snow_to_air=dry - frost, ice_to_air=jnp.maximum(vapour, 0.0) - dry,
        snow_melted=snow_melt, ice_melted=melt - snow_melt, snow_flooded=flooded,
        conducted=dt_s * K * (constants.T_freeze_ocean - T_new), sunlight_below=dt_s * below)
