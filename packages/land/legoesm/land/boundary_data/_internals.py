"""Shared constants and private helpers for the boundary-data consumer.

These are intentionally module-private (``_`` prefix on the few callables and
on the file itself).  Public API lives in :mod:`~legoesm.land.boundary_data`'s
top-level re-exports.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.land.global_surface_data import interp_monthly
from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5
from legoesm.land.canopy.config import (
    LITTER_PERSISTENCE_DAYS,
    PFT_AERO_PARAMS,
    PFT_CANOPY_HEIGHT,
    lookup_vcmax25,
)


# --- Canopy / Ball-Berry column defaults (CLM5 tech note; Ball-Berry 1987;
#     Bonan 2019 two-leaf canopy) — fill CanopyLandParams columns the surfdata /
#     PFT tables do not prescribe per-column. ---
CI_DEFAULT = 0.75          # clumping index [-]
ALF_DEFAULT = 0.3          # quantum yield [mol CO2 / mol photon]
M_C3 = 9.0                 # Ball-Berry slope, C3 [-]
M_C4 = 4.0                 # Ball-Berry slope, C4 [-]
B0_C3 = 0.01               # Ball-Berry intercept, C3 [mol m-2 s-1]
B0_C4 = 0.04               # Ball-Berry intercept, C4 [mol m-2 s-1]
TGC_DEFAULT_C = 25.0       # growth-temperature default for Vcmax acclimation [°C]
HC_MIN_M = 0.1             # minimum canopy height [m]
EMISS_VEG = 0.97           # vegetated-surface emissivity [-]
EMISS_BARE = 0.96          # bare-soil emissivity [-]
RZ0M_BARE = 0.01           # bare-surface z0m/hc ratio [-]
ALB_VIS_BARE = 0.2         # bare fallback visible albedo [-]
ALB_NIR_BARE = 0.3         # bare fallback NIR albedo [-]

# --- Glacier ice-surface albedo (snow/ice; CLM glacier landunit) ---
GLACIER_ALB_VIS = 0.70
GLACIER_ALB_NIR = 0.50
GLACIER_ALBEDO_DEFAULT = 0.6   # broadband for the SEB / slab path

# --- Soil-texture fallback where HWSD has no soil (sandy default) ---
FALLBACK_SAND_PCT = 92.0
FALLBACK_CLAY_PCT = 3.0

# --- Nominal top-layer wetness for soil-colour albedo before state exists ---
THETA_TOP_DEFAULT = 0.2

# --- Ages [days] at which the litter of the past year is looked up ---
_LITTER_AGES_D = np.arange(24) * 365.0 / 24


# CLM5 PFT name -> (biome key, climate zone, is_c4).  ``None`` biome = bare.
_CLM5_TO_BIOME: dict[str, tuple] = {
    "bare_soil": (None, "temperate", False),
    "needleleaf_evergreen_temperate": ("ENF", "temperate", False),
    "needleleaf_evergreen_boreal": ("ENF", "boreal", False),
    "needleleaf_deciduous_boreal": ("DNF", "boreal", False),
    "broadleaf_evergreen_tropical": ("EBF", "tropical", False),
    "broadleaf_evergreen_temperate": ("EBF", "temperate", False),
    "broadleaf_deciduous_tropical": ("DBF", "tropical", False),
    "broadleaf_deciduous_temperate": ("DBF", "temperate", False),
    "broadleaf_deciduous_boreal": ("DBF", "boreal", False),
    "broadleaf_evergreen_shrub": ("SHR", "temperate", False),
    "broadleaf_deciduous_temperate_shrub": ("SHR", "temperate", False),
    "broadleaf_deciduous_boreal_shrub": ("SHR", "boreal", False),
    "c3_arctic_grass": ("GRA", "boreal", False),
    "c3_grass": ("GRA", "temperate", False),
    "c4_grass": ("GRA", "temperate", True),
    "crop_c3": ("CRO", "temperate", False),
    "crop_c4": ("CRO", "temperate", True),
}


def pft_lookup_arrays(vcmax25_scale=None) -> dict[str, np.ndarray]:
    """Per-CLM5-PFT (length-17) lookups built from the canopy biome tables;
    ``vcmax25_scale`` (``CanopyConfig.vcmax25_scale_per_pft``) multiplies both capacities."""
    vc3 = np.zeros(N_PFT_CLM5); vc4 = np.zeros(N_PFT_CLM5)
    rz0m = np.zeros(N_PFT_CLM5); rd = np.zeros(N_PFT_CLM5)
    hc = np.zeros(N_PFT_CLM5); fc4 = np.zeros(N_PFT_CLM5); is_veg = np.zeros(N_PFT_CLM5)
    for i, name in enumerate(CLM5_PFT_NAMES):
        biome, zone, c4 = _CLM5_TO_BIOME[name]
        if biome is None:                      # bare soil: no canopy
            continue
        is_veg[i] = 1.0
        fc4[i] = 1.0 if c4 else 0.0
        if c4:
            vc4[i] = lookup_vcmax25(biome, zone, c4=True)
        else:
            vc3[i] = lookup_vcmax25(biome, zone)
        rz0m[i] = PFT_AERO_PARAMS[biome]["rz0m"]
        rd[i] = PFT_AERO_PARAMS[biome]["rd"]
        hc[i] = PFT_CANOPY_HEIGHT[biome]
    if vcmax25_scale is not None:
        vc3, vc4 = vc3 * np.asarray(vcmax25_scale), vc4 * np.asarray(vcmax25_scale)
    return {"vc3": vc3, "vc4": vc4, "rz0m": rz0m, "rd": rd,
            "hc": hc, "fc4": fc4, "is_veg": is_veg}


# --- CLM5's plant types, in the order of ``CLM5_PFT_NAMES`` ---
# Medlyn slope [kPa^0.5] and intercept [mol m-2 s-1]: clm5_params.c171117 (corn for C4 crops).
_CLM5_MEDLYN_SLOPE = (0.0, 2.35, 2.35, 2.35, 4.12, 4.12, 4.45, 4.45, 4.45, 4.70, 4.70, 4.70,
                      2.22, 5.25, 1.62, 5.79, 1.79)
_CLM5_MEDLYN_INTERCEPT = 1.0e-4
# Leaf capacity at 25 degC at the top of the canopy [umol m-2 s-1].  CLM5 predicts it (its nitrogen
# scheme LUNA); these are the leaf-area-weighted means of a CESM 2.1 run for July 1979.
_CLM5_VCMAX25 = (0.0, 45.9, 54.5, 63.2, 51.3, 44.2, 41.0, 48.7, 52.2, 47.4, 47.8, 69.6,
                 50.2, 37.0, 15.4, 64.3, 16.0)


def plant_lookup_arrays(plant_constants: str, vcmax25_scale=None) -> dict[str, np.ndarray]:
    """:func:`pft_lookup_arrays` for ``CanopyConfig.plant_constants``.  ``"clm5"`` replaces the
    leaf capacity (``vc3``, ``vc4``; 0 for a type's other pathway) and adds the stomatal
    ``slope`` and ``intercept`` of every type.  ``vcmax25_scale`` multiplies either capacity."""
    lut = pft_lookup_arrays(vcmax25_scale)
    if plant_constants == "clm5":
        v, c4 = np.asarray(_CLM5_VCMAX25), lut["fc4"]
        v = v if vcmax25_scale is None else v * np.asarray(vcmax25_scale)
        lut |= {"vc3": v * (1.0 - c4), "vc4": v * c4, "slope": np.asarray(_CLM5_MEDLYN_SLOPE),
                "intercept": np.full(N_PFT_CLM5, _CLM5_MEDLYN_INTERCEPT)}
    elif plant_constants != "calibrated":
        raise ValueError(f"unknown plant_constants {plant_constants!r}")
    return lut


def litter_leaf_area(lai_monthly, doy):
    """Leaf area whose litter still lies on the ground [m2/m2] on day ``doy``, from the ``(12, ...)``
    climatology: the largest of the past year's, each decayed over the time since.  The running
    maximum of the flux towers (``ec_site``) within 3 %."""
    leaves = jnp.nan_to_num(jnp.asarray(lai_monthly))
    left = lambda age: jnp.exp(-age / LITTER_PERSISTENCE_DAYS) * interp_monthly(leaves, doy - age)
    return jnp.max(jax.vmap(left)(jnp.asarray(_LITTER_AGES_D, leaves.dtype)), axis=0)


def annual_leaf_area(gsd):
    """``(ncol, npft)`` annual-mean leaf area index of every plant type (missing = 0)."""
    lai = jnp.asarray(gsd.lai_monthly)
    return jnp.mean(jnp.where(jnp.isfinite(lai), lai, 0.0), axis=0)


def leaf_mixture(fracs, leaf_area_pft, fc4, vc3, vc4):
    """``(ncol, 3)``: C4 share of a column's leaf area and the mean C3 and C4 leaf
    capacity [umol m-2 s-1] of its plant types (``CanopyConfig.plant_mixture``).

    A canopy's capacity is the sum over its leaves, so a type counts with its
    cover ``fracs`` (ncol, npft) times its leaf area.  A pathway without leaves
    gets capacity 0; its weight in the canopy is 0 as well.  ``fc4, vc3, vc4``:
    the per-type values of :func:`pft_lookup_arrays`.
    """
    leaves = fracs * leaf_area_pft
    c3, c4 = jnp.sum(leaves * (1.0 - fc4), -1), jnp.sum(leaves * fc4, -1)
    part = lambda a, whole: a / jnp.where(whole > 0.0, whole, 1.0)
    return jnp.stack([part(c4, c3 + c4), part(jnp.sum(leaves * vc3, -1), c3),
                      part(jnp.sum(leaves * vc4, -1), c4)], axis=-1)


def cover1d(a):
    """A cover fraction as ``(ncol,)`` (squeeze a leading single-year axis)."""
    a = np.asarray(a)
    return a[0] if a.ndim == 2 else a
