"""ICON's aerosol input to NWP radiation: Tegen climatology, band factors, CAMS interpolation, dust factor.

ORACLE.  ICON release-2026.10-public (7de853356c), one function per ICON routine:

* ``atm_phy_nwp/mo_nwp_aerosol.f90``: :func:`nwp_aerosol_tegen` (:933-1123), :func:`vinterp_cams` (:858-929),
  :func:`calc_aod550_kinne` (:607-641);
* ``atm_phy_schemes/mo_aerosol_util.f90``: :func:`init_aerosol_props_tegen_rrtm` (:105-181),
  :func:`init_aerosol_props_tegen_ecrad` (:193-297), :func:`tune_dust` (:717-736).

What they compute.  Five monthly 550-nm optical depths (sea salt, organics, black carbon, sulphate, dust) are
interpolated in time, spread over the column with the profile ``(p/p_ref)**(8434/H)``, H = 1000 m (dust 3000 m), and
removed above the tropopause (100 hPa at the equator, 300 hPa at the poles), where a constant sulphate background takes
over.  Organics, black carbon and sulphate are enhanced under stable stratification and, with the prognostic scheme for
them, scaled by humidity (0.5 in dry, 5.3 in saturated air).  Band factors turn each 550-nm optical depth into
absorption, scattering and asymmetry per band.

HARD LIMIT.  ``IconTegenAerosolConfig(**ICON_TEGEN_AEROSOL_HARD_LIMIT)`` (all widths 0) is a bitwise translation
(``.physics-validator/icon_oracle/nwp_tegen_aerosol_optics/RULES.md``): Fortran evaluation order is kept; every MIN /
MAX has the operand order gfortran 10.2 -O0 chose at its call site (it decides what a NaN does); EXP / LOG / SIN go
through the ``_exp``, ``_log``, ``_sin`` hooks that the oracle compare swaps for glibc's.  In float64, with glibc's
functions and the fixed XLA flags of that comparison, it is bitwise equal to the compiled routines on every banked case
(the band product to ICON's matmul as gfortran inlines it; the library matmul of an unoptimised build differs by up to 2
units in the last place; a NaN counts as equal where ICON has one).  The same hard limit in ordinary use, with XLA's
own functions and default flags, differs from ICON on the bank by at most 8.5e-15 in the layer optical depths, 1 unit in
the last place in the interpolated climatology and 20 in the dust factor (measured on one CPU type).  Other precisions
follow the inputs and are not compared.

KNOWN DIFFERENCES of the default (CLAUDE.md RULE 5).  Every MIN and MAX on model state is C1 in a band of 1 % around
its switch point and ICON's outside it.  The largest change of a layer in the banked columns, relative to the largest
layer value of the column (per column in tests/atmosphere/icon_tegen_aerosol_smooth_gaps.json), and the width that
recovers ICON:

* reference pressure ``MAX(0.95 p_sfc, p_ref)``: up to 0.25 % higher, which the exponent 8.4 turns into 2.1 % less
  optical depth above every level (dust 0.7 %) (``limiter_rel_width``);
* relative humidity ``MIN(1, rh)``: up to 0.25 % lower; organics, black carbon and sulphate 3.0 % lower in the bank,
  4.8 % in exactly saturated air, because the growth factor is steep there; only with ``i2daero_anthro = 1``
  (``limiter_rel_width``);
* stability cap ``MIN(1.5, .)`` 0.18 %, growth-factor floor ``MIN(2, .)`` 0.11 %, organics background ``MAX`` 0.044 %,
  upper end of the tropopause transition 0.031 % (``limiter_rel_width``);
* stability floor ``MAX(0, .)`` 0.047 %, lower end of the tropopause transition 0.037 % (``positive_part_rel_width``);
* CAMS interpolation: the corner at each CAMS level is a parabola over 0.5 % of the thinner adjacent layer on either
  side, 0.12 % (``level_rel_width``).

No bound of ICON is crossed: the reference pressure stays at or above 0.95 of the surface pressure, the organics at or
above the background, humidity, stability and growth factors and the stratosphere factor within their limits; CAMS
values stay within the range of the file's column (both divided by the rescaling) up to rounding, about one machine
epsilon of the column's largest value on the bank.  A NaN gives NaN in every layer that uses it; ICON hides some (a
NaN humidity counts as saturated air, a NaN pressure gives a CAMS value of 0), and so does the hard limit.  Selections
and limits that depend only on latitude, longitude, ``k850`` or options, not on model state, are ICON's exactly.  At
``k850 = nlev - 1`` ICON divides 0 by 0 and its MAX returns 0, neutral air: both forms return that, without the
division, so that the derivative is finite.

Conventions: arrays ``(ncol, nlev)``, level 0 = model top, interfaces ``(ncol, nlev + 1)``; species last, in ICON's
order sea salt, organics, black carbon, sulphate, dust; ``k850`` is ICON's 1-based level index.  The five optical depths
``zaeq`` have ICON's other order: organics, sea salt, dust, black carbon, sulphate with the stratospheric background,
which are the aerosol types continental, maritime, desert, urban, stratospheric background of the band factors.

NOT PORTED: ecRad's routine that builds the band mapping matrix (an input here), the prognostic 2-D aerosol itself, file
readers and calendar.  Reference: Tegen et al. (1997).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig, icon_cloud_cover_constants
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10, tetens_vapor_pressure
from legoesm.atmosphere.physics.radiation.ecrad_ifs.mcica_solvers import seqsum
from legoesm.core.smooth import max_rel, min_rel, positive_part_rel, stable_div, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON 2026.10 aerosol input to NWP radiation: Tegen monthly 550-nm optical depths of five species spread over "
        "the model layers, factors to radiation bands, CAMS mixing ratios on model levels, regional dust factor."
    ),
    "inputs": {
        "temp": "K", "pres": "Pa", "pres_ifc": "Pa (interfaces)", "dpres_mc": "Pa (layer thickness, positive)",
        "qv": "kg/kg (specific humidity)", "aer_mo1, aer_mo2, aerosol, aercl": "1 (column optical depth at 550 nm)",
        "pref_aerdis": "Pa (reference pressure of the vertical profile)", "latitude, lat, lon": "rad",
        "time_weight": "1",
        "k850": "1-based index of the highest level less than 1457.235199 m above ground, at least 2",
        "sfcpres, cams_pres_in": "Pa", "cams": "kg/kg",
        "od_sw_band10": "1 (layer optical depth)", "mapping_lw, mapping_sw": "1 (weights, RRTM band x ecRad band)",
    },
    "outputs": {
        "zaeq": "1 (layer optical depth at 550 nm, five aerosol types)", "vinterp_cams": "kg/kg",
        "calc_aod550_kinne": "1 (column optical depth)", "tune_dust": "1 (factor on dust longwave absorption)",
        "init_aerosol_props_tegen_*": "1 (band factors; asymmetry factor)",
    },
    "sign_convention": (
        "Level 0 = model top, pressure increases with the index; optical depths, factors and mixing ratios are "
        "non-negative for non-negative inputs; no tendencies and no fluxes."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_nwp_aerosol.f90:607-641, 858-1123 and mo_aerosol_util.f90:40-297, "
        "717-736; Tegen et al. (1997)."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_tegen_aerosol_oracle.py: bitwise equal to the compiled ICON routines at the hard "
        "limit (float64, glibc's exp / log / sin, fixed XLA flags); test_icon_tegen_aerosol_smooth.py: stored gap and "
        "gradient of every switch at the default."
    ),
}

__param_spec__ = {
    "IconTegenAerosolConfig": {
        "scheme_key": "atm.radiation.IconTegenAerosolConfig",
        "excluded": {
            "tune_dust_abs": "ICON namelist tuning; not trainable until a radiation driver reads tune_dust",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's MIN and MAX",
            "positive_part_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's MAX(0, x)",
            "level_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's linear interpolation",
        },
        "params": {},
    },
}

_exp, _log, _sin = jnp.exp, jnp.log, jnp.sin          # libm hooks: the oracle compare swaps in glibc's

# --- band factors relative to 550 nm (mo_aerosol_util.f90:111-179), generated from the Fortran text ---
# one row per aerosol type; 16 longwave bands, then 14 shortwave bands
_JPBAND, _JPSW, _NSPECIES = 16, 14, 5
_ABSORPTION = (  # zaea_rrtm: absorption
    # continental
    (0.0304, 0.0367, 0.0462, 0.0566, 0.0496, 0.0336, 0.0355, 0.0456, 0.0272, 0.0264,
     0.0290, 0.0156, 0.0165, 0.0157, 0.0138, 0.0401, 0.0401, 0.0760, 0.0214, 0.0227,
     0.0295, 0.0394, 0.0431, 0.0519, 0.0611, 0.0774, 0.1012, 0.1412, 0.2632, 0.0324),
    # maritime
    (0.1096, 0.1614, 0.2294, 0.2506, 0.2242, 0.1190, 0.0680, 0.0664, 0.0656, 0.0749,
     0.1250, 0.0425, 0.0498, 0.0425, 0.0259, 0.1619, 0.1619, 0.2152, 0.0139, 0.0119,
     0.0046, 0.0036, 0.0020, 0.0016, 0.0012, 0.0013, 0.0016, 0.0035, 0.0147, 0.0882),
    # desert
    (0.0974, 0.1529, 0.1643, 0.1373, 0.1753, 0.1923, 0.2804, 0.2426, 0.1263, 0.1321,
     0.0979, 0.0664, 0.0360, 0.0311, 0.0325, 0.0833, 0.0833, 0.1170, 0.0739, 0.0631,
     0.0604, 0.0628, 0.0645, 0.0677, 0.0843, 0.1328, 0.2224, 0.3022, 0.3579, 0.1820),
    # urban
    (0.0267, 0.0329, 0.0420, 0.0515, 0.0461, 0.0332, 0.0354, 0.0447, 0.0303, 0.0306,
     0.0342, 0.0248, 0.0274, 0.0276, 0.0271, 0.0526, 0.0526, 0.0903, 0.0450, 0.0492,
     0.0596, 0.0754, 0.0842, 0.1082, 0.1429, 0.1926, 0.2595, 0.3379, 0.4761, 0.0340),
    # stratospheric background
    (0.0060, 0.0117, 0.0269, 0.0222, 0.0195, 0.0398, 0.0733, 0.1091, 0.1124, 0.0415,
     0.0424, 0.0495, 0.0451, 0.0484, 0.0540, 0.0735, 0.0735, 0.0188, 0.0021, 0.0014,
     0.0007, 0.0002, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0628),
)
_SCATTERING = (  # zaes_rrtm: scattering
    # continental
    (0.0060, 0.0107, 0.0134, 0.0150, 0.0152, 0.0200, 0.0232, 0.0211, 0.0112, 0.0186,
     0.0128, 0.0260, 0.0339, 0.0368, 0.0409, 0.0527, 0.0527, 0.0621, 0.0715, 0.0929,
     0.1276, 0.1895, 0.2350, 0.3930, 0.6641, 0.9834, 1.3737, 1.7160, 1.9115, 0.0198),
    # maritime
    (0.0188, 0.0421, 0.0576, 0.0547, 0.0430, 0.0367, 0.0806, 0.1209, 0.1681, 0.2257,
     0.2440, 0.3622, 0.4540, 0.5026, 0.5765, 0.5986, 0.5986, 0.5225, 0.7420, 0.8311,
     0.8970, 0.9444, 0.9637, 0.9763, 0.9855, 1.0034, 1.0337, 1.0640, 1.0795, 0.1312),
    # desert
    (0.0458, 0.0823, 0.0667, 0.0642, 0.1080, 0.1471, 0.2422, 0.1216, 0.0717, 0.1616,
     0.2027, 0.3042, 0.4045, 0.4369, 0.4685, 0.5043, 0.5043, 0.5782, 0.6898, 0.7477,
     0.7926, 0.8320, 0.8503, 0.8736, 0.8874, 0.8737, 0.8278, 0.7857, 0.7571, 0.1714),
    # urban
    (0.0048, 0.0085, 0.0107, 0.0119, 0.0121, 0.0160, 0.0185, 0.0170, 0.0090, 0.0150,
     0.0103, 0.0210, 0.0274, 0.0298, 0.0332, 0.0430, 0.0430, 0.0485, 0.0593, 0.0776,
     0.1073, 0.1610, 0.2008, 0.3398, 0.5809, 0.8701, 1.2309, 1.5535, 1.7368, 0.0159),
    # stratospheric background
    (0.0000, 0.0000, 0.0000, 0.0000, 0.0001, 0.0003, 0.0006, 0.0008, 0.0005, 0.0003,
     0.0008, 0.0013, 0.0024, 0.0030, 0.0040, 0.0059, 0.0059, 0.0123, 0.0236, 0.0384,
     0.0651, 0.1246, 0.1801, 0.3807, 0.7105, 1.0514, 1.3754, 1.5334, 1.5495, 0.0009),
)
_ASYMMETRY = (  # zaeg_rrtm: asymmetry factor
    # continental
    (0.4388, 0.5396, 0.6191, 0.6535, 0.6876, 0.6718, 0.6493, 0.6782, 0.7958, 0.7537,
     0.7757, 0.7821, 0.7583, 0.7487, 0.7351, 0.6917, 0.6917, 0.6989, 0.6982, 0.6726,
     0.6426, 0.6294, 0.6337, 0.6582, 0.6850, 0.7061, 0.7212, 0.7306, 0.7417, 0.6978),
    # maritime
    (0.4062, 0.4507, 0.4878, 0.5302, 0.5850, 0.6962, 0.7242, 0.7293, 0.7414, 0.7484,
     0.7607, 0.7785, 0.7805, 0.7785, 0.7724, 0.7690, 0.7690, 0.8348, 0.8316, 0.8170,
     0.8074, 0.7990, 0.7954, 0.7897, 0.7884, 0.7927, 0.8001, 0.8057, 0.8076, 0.7462),
    # desert
    (0.4219, 0.3928, 0.5306, 0.6229, 0.5544, 0.5454, 0.4353, 0.5736, 0.7502, 0.6957,
     0.7038, 0.6881, 0.6740, 0.6739, 0.6784, 0.6969, 0.6969, 0.7068, 0.6965, 0.6918,
     0.6904, 0.6911, 0.6915, 0.6952, 0.7080, 0.7326, 0.7689, 0.8000, 0.8206, 0.5788),
    # urban
    (0.4387, 0.5394, 0.6187, 0.6531, 0.6871, 0.6712, 0.6482, 0.6756, 0.7930, 0.7498,
     0.7685, 0.7766, 0.7520, 0.7419, 0.7277, 0.6828, 0.6828, 0.6875, 0.6872, 0.6622,
     0.6333, 0.6209, 0.6250, 0.6479, 0.6725, 0.6912, 0.7043, 0.7129, 0.7254, 0.6956),
    # stratospheric background
    (0.0021, 0.0039, 0.0061, 0.0078, 0.0109, 0.0161, 0.0201, 0.0206, 0.0217, 0.0320,
     0.0428, 0.0583, 0.0773, 0.0856, 0.0985, 0.1310, 0.1310, 0.1906, 0.2625, 0.3154,
     0.3869, 0.4787, 0.5279, 0.6272, 0.6941, 0.7286, 0.7358, 0.7177, 0.6955, 0.0616),
)
# --- RRTM band limits [1/cm] (:54-70), which ICON passes to ecRad for the mapping matrix ---
ICON_RRTM_WAVENUMBER_LOWER_LW = (
    10.0, 350.0, 500.0, 630.0, 700.0, 820.0, 980.0, 1080.0,
    1180.0, 1390.0, 1480.0, 1800.0, 2080.0, 2250.0, 2380.0, 2600.0)
ICON_RRTM_WAVENUMBER_UPPER_LW = (
    350.0, 500.0, 630.0, 700.0, 820.0, 980.0, 1080.0, 1180.0,
    1390.0, 1480.0, 1800.0, 2080.0, 2250.0, 2380.0, 2600.0, 3250.0)
ICON_RRTM_WAVENUMBER_LOWER_SW = (
    2600.0, 3250.0, 4000.0, 4650.0, 5150.0, 6150.0, 7700.0, 8050.0,
    12850.0, 16000.0, 22650.0, 29000.0, 38000.0, 820.0)
ICON_RRTM_WAVENUMBER_UPPER_SW = (
    3250.0, 4000.0, 4650.0, 5150.0, 6150.0, 7700.0, 8050.0, 12850.0,
    16000.0, 22650.0, 29000.0, 38000.0, 50000.0, 2600.0)

# --- nwp_aerosol_tegen (mo_nwp_aerosol.f90:991-995, :1049, :1069-1078, :1095-1104) ---
_ZTRBGA = 0.03 / (101325.0 - 19330.0)                  # tropospheric background optical depth [1/Pa]
_ZSTBGA = 0.015 / 19330.0                              # stratospheric background optical depth [1/Pa]
_ZHSS = 8434.0 / 1000.0                                # exponent of the profile, scale height 1000 m
_ZHSD = 8434.0 / 3000.0                                # ... dust, 3000 m
_PREF_MIN_FRAC = 0.95                                  # reference pressure >= 0.95 surface pressure
_PTROP_EQUATOR, _PTROP_POLE_ADD = 1.0e4, 2.0e4         # tropopause pressure [Pa]
_LATFAC_MIN = 0.1
_STRATO_SLOPE = 10.0                                   # transition zone: 0.1 of the tropopause pressure
_TUNEFAC_LAT0, _TUNEFAC_DLAT = 25.0, 25.0              # latitude ramp of the stable-layer factor [deg]
_TUNEFAC_MIN, _TUNEFAC_ADD = 0.5, 1.5
_STAB_SLOPE, _STAB_MAX = 1.0e2, 1.5                    # [m/K], cap
_RH_CUBIC = (-9.2, 19.36, -14.97, 5.0)                 # 1 / growth factor, coefficients of rh**3 .. rh**0
# --- tune_dust (mo_aerosol_util.f90:727-731): box around 15 N, 20 E ---
_DUST_FAC, _DUST_FULL_BANDS = 5.0, 8                   # factor at tune_dust_abs = 1; bands 1-8 get all of it
_DUST_LAT0, _DUST_DLAT, _DUST_LON0, _DUST_DLON = 15.0, 20.0, 20.0, 50.0        # [deg]
_RAD2DEG = 180.0 / math.pi
# --- vinterp_cams (mo_nwp_aerosol.f90:894-899): twice (lowest mid-level / surface pressure) of the CAMS file ---
_CAMS_HALF_SIGMA = {60: 1.997630, 21: 1.992281, 137: 1.997630}


class IconTegenAerosolConfig(NamedTuple):
    """What the ICON routines read from module variables; defaults = ICON 2026.10's namelist defaults
    (mo_nwp_phy_nml.f90:252, :319-321, mo_nwp_tuning_nml.f90:569)."""

    i2daero_dust: int = 0         # 0 = climatology, 1 = prognostic 2-D aerosol: dust
    i2daero_seas: int = 0         # ... sea salt
    i2daero_anthro: int = 0       # ... organics, black carbon, sulphate; also switches on the humidity growth
    itype_satpres: int = 1        # ICON itype_satpres_coeffs: 1 = DWD, 2 = IFS
    tune_dust_abs: float = 0.0    # strength of the regional dust factor in the longwave
    # RULE 5 widths (field names of the other ICON ports), at most 1; 0 = ICON's hard form
    limiter_rel_width: float = 0.01         # MIN, MAX: C1 where |a - b| < width (|a| + |b|) / 2
    positive_part_rel_width: float = 0.01   # MAX(0, x): C1 for x between 0 and width times the range of x
    level_rel_width: float = 0.01           # CAMS levels: corners rounded over this share of the thinner layer


ICON_TEGEN_AEROSOL_HARD_LIMIT = dict(limiter_rel_width=0.0, positive_part_rel_width=0.0, level_rel_width=0.0)
_SWITCHES = {               # switch on model state -> its width field
    "reference_pressure": "limiter_rel_width",
    "stability_floor": "positive_part_rel_width",
    "stability_cap": "limiter_rel_width",
    "saturation": "limiter_rel_width",
    "growth_cap": "limiter_rel_width",
    "background": "limiter_rel_width",
    "tropopause": "positive_part_rel_width",
    "stratosphere": "limiter_rel_width",
    "cams_level": "level_rel_width",
}


class IconTegenBandFactors(NamedTuple):
    """Factors from the 550-nm optical depth to each band, ``(n_bands, 5)``, longwave bands first."""

    absorption: jax.Array
    scattering: jax.Array
    asymmetry: jax.Array


class IconTegenAerosol(NamedTuple):
    zaeq: tuple[jax.Array, ...]   # five (ncol, nlev): 550-nm optical depth per layer of organics, sea salt, dust,
    #                               black carbon, sulphate with the stratospheric background
    aerosol: jax.Array            # (ncol, 5) column optical depth used: prognostic where its switch is 1
    aercl: jax.Array | None       # (ncol, 5) the argument, with the climatology where the switch is 1


def _switch_widths(config):
    """The width of every switch (:data:`_SWITCHES`)."""
    for name in ICON_TEGEN_AEROSOL_HARD_LIMIT:
        width = getattr(config, name)
        validate_smoothing_width(f"IconTegenAerosolConfig.{name}", width)
        if width > 1.0:
            raise ValueError(f"IconTegenAerosolConfig.{name} must be at most 1, got {width!r}")
    return {switch: getattr(config, field) for switch, field in _SWITCHES.items()}


def _max(a, b, width):
    """Fortran ``MAX(a, b)`` in gfortran 10.2's operand order; C1 for ``width > 0``."""
    return fmax_gf10(a, b) if width == 0 else max_rel(a, b, width)


def _min(a, b, width):
    return fmin_gf10(a, b) if width == 0 else min_rel(a, b, width)


def _prognostic_species(config):
    """Which of the five species carry a prognostic optical depth (ICON's order)."""
    for name in ("i2daero_dust", "i2daero_seas", "i2daero_anthro"):
        if getattr(config, name) not in (0, 1):
            raise ValueError(f"IconTegenAerosolConfig.{name} must be 0 or 1, got {getattr(config, name)!r}")
    anthro = config.i2daero_anthro
    return np.array([config.i2daero_seas, anthro, anthro, anthro, config.i2daero_dust]) == 1


def _sum_from_zero(terms):
    """ICON's loop ``s = 0; s = s + terms(i)`` over the first axis (terms that are all -0.0 give +0.0)."""
    return seqsum(jnp.concatenate([jnp.zeros_like(terms[:1]), terms]), axis=0)


def init_aerosol_props_tegen_rrtm() -> IconTegenBandFactors:
    """The factors for the 16 + 14 RRTM bands."""
    return IconTegenBandFactors(*(jnp.asarray(t).T for t in (_ABSORPTION, _SCATTERING, _ASYMMETRY)))


def init_aerosol_props_tegen_ecrad(mapping_lw=None, mapping_sw=None, *, l_rrtm_gas_model: bool,
                                   n_bands_lw: int | None = None,
                                   n_bands_sw: int | None = None) -> IconTegenBandFactors:
    """The factors for ecRad's bands or g-points.

    ``l_rrtm_gas_model``: the RRTM factors; ecRad must then have ``n_bands_lw`` = 16 and ``n_bands_sw`` = 14 bands.
    Otherwise the product with the matrices of ecRad's ``calc_mapping_from_wavenumber_bands`` for the RRTM band limits
    (:data:`ICON_RRTM_WAVENUMBER_LOWER_LW` ...), ``(RRTM band, ecRad band)``; ``None`` = that spectrum is off."""
    factors = init_aerosol_props_tegen_rrtm()
    if l_rrtm_gas_model:
        if (n_bands_lw, n_bands_sw) != (_JPBAND, _JPSW):
            raise ValueError(f"init_aerosol_props_tegen_ecrad: the RRTM gas model has {_JPBAND} + {_JPSW} bands, "
                             f"got n_bands_lw={n_bands_lw}, n_bands_sw={n_bands_sw}")
        return factors
    spectra = []
    for name, mapping, rows in (("mapping_lw", mapping_lw, slice(0, _JPBAND)),
                                ("mapping_sw", mapping_sw, slice(_JPBAND, _JPBAND + _JPSW))):
        if mapping is not None:
            if mapping.shape[0] != rows.stop - rows.start:
                raise ValueError(f"init_aerosol_props_tegen_ecrad: {name} must have {rows.stop - rows.start} rows, "
                                 f"got shape {mapping.shape}")
            spectra.append((mapping, rows))

    def remap(table):       # ICON's matmul as a loop over the RRTM bands
        parts = [_sum_from_zero(m[:, :, None] * table[rows][:, None, :]) for m, rows in spectra]
        return jnp.concatenate(parts or [table[:0]])

    return IconTegenBandFactors(*map(remap, factors))


def tune_dust(lat, lon, *, config: IconTegenAerosolConfig = IconTegenAerosolConfig()):
    """Factor ``(ncol, 16)`` on the longwave absorption of dust in the RRTM bands: up to ``1 + 5 tune_dust_abs`` around
    the Sahara (5 S - 35 N, 30 W - 70 E), 1 elsewhere and in band 16.  ``lat``, ``lon`` [rad]; longitudes run from -pi
    to pi (on 0 to 2 pi ICON's formula misses the part west of Greenwich)."""
    band = np.arange(1, _JPBAND + 1)
    maxfac = config.tune_dust_abs * _DUST_FAC * (_JPBAND - np.maximum(_DUST_FULL_BANDS, band)) \
        / (_JPBAND - _DUST_FULL_BANDS)

    def fourth_power(x):    # x**4 as libgcc's __powidf2 forms it
        return (x * x) * (x * x)

    lat_term = fmin_gf10(fourth_power((_RAD2DEG * lat - _DUST_LAT0) / _DUST_DLAT), 1.0)
    lon_term = fmin_gf10(1.0, fourth_power((_RAD2DEG * lon - _DUST_LON0) / _DUST_DLON))
    return 1.0 + jnp.asarray(maxfac, lat.dtype) * (1.0 - lat_term)[:, None] * (1.0 - lon_term)[:, None]


def calc_aod550_kinne(od_sw_band10):
    """Column optical depth ``(ncol,)`` of shortwave band 10 (442-625 nm), ICON's diagnostic for 550 nm:
    ``od_sw_band10`` ``(ncol, nlev)`` summed from the top down."""
    return _sum_from_zero(od_sw_band10.T)


def _round_level_corners(out, pres, scaled, cams, rescale, layer, width):
    """The interpolation ``out`` with the corner at each CAMS level replaced by a parabola tangent to both lines.

    It spans ``h = width/2`` times the thinner adjacent ``layer`` on either side of the level.  Such an arc lies in the
    triangle of the corner and its two ends, so the result stays within the range of the CAMS values, up to rounding."""
    def at(x, index):
        return jnp.take_along_axis(x, index, axis=1)

    slope = jnp.pad((cams[:, 1:] - cams[:, :-1]) / (scaled[:, 1:] - scaled[:, :-1]), ((0, 0), (1, 1)))
    layer = jnp.pad(layer, ((0, 0), (1, 1)), mode="edge")
    half_width = 0.5 * width * rescale * jnp.minimum(layer[:, :-1], layer[:, 1:])
    level = jnp.argmin(jnp.abs(pres[:, :, None] - scaled[:, None, :]), axis=-1)
    above, below, h, d = at(slope, level), at(slope, level + 1), at(half_width, level), pres - at(scaled, level)
    arc = at(cams, level) + above * d + (below - above) * ((d + h) * (d + h)) / (4.0 * h)
    return jnp.where(jnp.abs(d) < h, arc / rescale, out)


def vinterp_cams(pres, sfcpres, cams_pres_in, cams, *, config: IconTegenAerosolConfig = IconTegenAerosolConfig()):
    """CAMS mixing ratio [kg/kg] on the model levels, ``(ncol, nlev)``.

    ``pres`` ``(ncol, nlev)``, ``sfcpres`` ``(ncol,)``: model pressure [Pa]; ``cams_pres_in``, ``cams`` ``(ncol, nk)``:
    mid-level pressure [Pa] (strictly increasing with the index, also after the scaling in the precision used) and
    mixing ratio of the CAMS file, nk = 21, 60 or 137.
    The CAMS pressures are scaled to the model's surface pressure and the mixing ratios divided by the same factor, so
    the mass of the CAMS column on its own levels is kept; the interpolation to the model levels is pointwise and
    conserves no mass (a layer between two model levels can be missed).  Beyond the first and last CAMS level (and the
    arcs there) the end value holds.  Where a pressure is NaN no ICON branch applies: the result is NaN, at the hard
    limit 0, the value ICON's caller puts there beforehand."""
    width = _switch_widths(config)["cams_level"]
    nk = cams_pres_in.shape[1]
    if nk not in _CAMS_HALF_SIGMA:
        raise ValueError(f"vinterp_cams: a CAMS climatology with {nk} levels is not supported "
                         f"(ICON: {sorted(_CAMS_HALF_SIGMA)})")
    sigmasfc = 1.0 / (0.5 * _CAMS_HALF_SIGMA[nk])
    rescale = (sfcpres / (cams_pres_in[:, -1] * sigmasfc))[:, None]
    scaled = cams_pres_in * rescale
    p = pres[:, :, None]
    inside = (p > scaled[:, None, :-1]) & (p <= scaled[:, None, 1:])
    interval = jnp.max(jnp.where(inside, jnp.arange(nk - 1), -1), axis=-1)       # -1: in none
    k = jnp.maximum(interval, 0)
    (p1, c1), (p2, c2) = ([jnp.take_along_axis(x, i, axis=1) for x in (scaled, cams)] for i in (k, k + 1))
    between = (c1 + (pres - p1) * (c2 - c1) / (p2 - p1)) / rescale
    out = jnp.where(pres > scaled[:, -1:], cams[:, -1:] / rescale, 0.0 if width == 0 else jnp.nan)
    out = jnp.where(interval >= 0, between, out)
    out = jnp.where(pres <= scaled[:, :1], cams[:, :1] / rescale, out)
    if width == 0:
        return out
    return _round_level_corners(out, pres, scaled, cams, rescale, jnp.diff(cams_pres_in, axis=1), width)


def nwp_aerosol_tegen(temp, pres, pres_ifc, qv, aer_mo1, aer_mo2, pref_aerdis, latitude, dpres_mc, time_weight, k850,
                      aerosol=None, aercl=None, *,
                      config: IconTegenAerosolConfig = IconTegenAerosolConfig()) -> IconTegenAerosol:
    """550-nm optical depth per layer of the five Tegen aerosol types.

    ``temp`` [K], ``pres``, ``dpres_mc`` [Pa], ``qv`` [kg/kg] ``(ncol, nlev)``; ``pres_ifc`` [Pa] ``(ncol, nlev + 1)``;
    ``aer_mo1``, ``aer_mo2`` ``(ncol, 5)``: column optical depths of the two months around the date, ``time_weight`` the
    weight of the second (ICON cuts the date to the full hour before it computes the weight); ``pref_aerdis`` [Pa]:
    reference pressure of the profile; ``latitude`` [rad]; ``k850``: 1-based index of the highest level less than
    1457.235199 m above GROUND (850 hPa in the standard atmosphere, not the level at 850 hPa), at least 2, as
    mo_nwp_phy_init.f90:1367-1387 sets it.  At nlev-1 the stratification is neutral, as ICON's 0/0 gives; values
    outside 2..nlev are not checked and pick a wrong level.

    ``aerosol``, ``aercl`` ``(ncol, 5)`` are ICON's INOUT arrays, needed only if an ``i2daero_*`` is 1.  The
    time-interpolated climatology of a species goes into ``aercl`` if its switch is 1 (``aerosol`` then keeps the
    prognostic value), else into ``aerosol`` (``aercl`` keeps its value).  The profile always uses ``aerosol``."""
    prognostic, width = _prognostic_species(config), _switch_widths(config)
    c = icon_cloud_cover_constants(IconCloudCoverConfig(itype_satpres=config.itype_satpres))    # raises on others
    for name, x in (("aer_mo1", aer_mo1), ("aer_mo2", aer_mo2), ("aerosol", aerosol), ("aercl", aercl)):
        if x is not None and x.shape[-1] != _NSPECIES:
            raise ValueError(f"nwp_aerosol_tegen: {name} must have {_NSPECIES} species, got shape {x.shape}")
    climatology = aer_mo1 + (aer_mo2 - aer_mo1) * time_weight
    if not prognostic.any():
        aerosol = climatology
    elif aerosol is None or aercl is None:
        raise ValueError("nwp_aerosol_tegen: i2daero_* = 1 needs the arguments aerosol and aercl")
    else:
        aerosol, aercl = jnp.where(prognostic, aerosol, climatology), jnp.where(prognostic, climatology, aercl)
    ss, org, bc, so4, du = (aerosol[:, i, None] for i in range(_NSPECIES))

    # optical depth above each layer's lower interface, then per layer (nothing above the top layer)
    p_ref = _max(_PREF_MIN_FRAC * pres_ifc[:, -1], pref_aerdis, width["reference_pressure"])
    log_eta = _log(pres_ifc[:, 1:] / p_ref[:, None])
    zvdaes, zvdaed = _exp(_ZHSS * log_eta), _exp(_ZHSD * log_eta)

    def per_layer(cumulative):
        return cumulative - jnp.concatenate([jnp.zeros_like(cumulative[:, :1]), cumulative[:, :-1]], axis=1)

    # stratification between level k850 and level nlev-1; for k850 = nlev-1 ICON's MAX turns 0/0 into 0 (neutral)
    same_level = k850 == temp.shape[1] - 1
    t_850, p_850 = (jnp.take_along_axis(x, k850[:, None] - 1, axis=1)[:, 0] for x in (temp, pres))
    t_low, p_low = temp[:, -2], pres[:, -2]
    zdtdz = (t_850 - t_low) / (-constants.R_d_icon / constants.g_icon * (t_850 + t_low)
                               * jnp.where(same_level, 1.0, p_850 - p_low) / (p_850 + p_low))
    stability = jnp.where(same_level, 0.0, zdtdz + constants.g_icon / constants.c_pd)
    if width["stability_floor"] == 0:
        stability = fmax_gf10(stability, 0.0)
    else:
        stability = positive_part_rel(stability, _STAB_MAX / _STAB_SLOPE, width["stability_floor"])
    stability = _min(_STAB_SLOPE * stability, _STAB_MAX, width["stability_cap"])

    # tropopause pressure, latitude factor of the tropospheric background
    sin_lat = _sin(latitude)
    zslatq = sin_lat * sin_lat
    zptrop = (_PTROP_EQUATOR + _PTROP_POLE_ADD * zslatq)[:, None]
    zlatfac = fmax_gf10(1.0 - jnp.where(latitude > 0.0, zslatq * (zslatq * zslatq), zslatq), _LATFAC_MIN)

    if config.i2daero_anthro:
        deglat = jnp.abs(latitude * _RAD2DEG)
        tunefac_pbl = _TUNEFAC_MIN + _TUNEFAC_ADD * fmax_gf10(
            fmin_gf10(1.0, (deglat - _TUNEFAC_LAT0) / _TUNEFAC_DLAT), 0.0)
        e_sat = tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], temp)
        # stable_div: up to 97 K the square of the denominator is below float32's normal range (derivative 0 * inf)
        rh = _min(stable_div(qv * pres, (c["rdv"] + c["one_m_rdv"] * qv) * e_sat), 1.0, width["saturation"])
        a3, a2, a1, a0 = _RH_CUBIC
        humidity_fac = 1.0 / _min(2.0, a3 * (rh * (rh * rh)) + a2 * (rh * rh) + a1 * rh + a0, width["growth_cap"])
    else:
        tunefac_pbl, humidity_fac = 1.0, 1.0
    zpblfac = (1.0 + tunefac_pbl * stability)[:, None] * humidity_fac

    # 1 in the stratosphere, 0 in the troposphere
    zstrfac = _STRATO_SLOPE * (zptrop - pres) / zptrop
    if width["tropopause"] == 0:
        zstrfac = fmax_gf10(0.0, zstrfac)
    else:
        zstrfac = positive_part_rel(zstrfac, 1.0, width["tropopause"])
    zstrfac = _min(1.0, zstrfac, width["stratosphere"])
    tropo = 1.0 - zstrfac
    background = _ZTRBGA * zlatfac[:, None] * dpres_mc
    zaeq = (
        tropo * _max(background, zpblfac * per_layer(zvdaes * org), width["background"]),
        tropo * per_layer(zvdaes * ss),
        tropo * per_layer(zvdaed * du),
        tropo * zpblfac * per_layer(zvdaes * bc),
        tropo * zpblfac * per_layer(zvdaes * so4) + zstrfac * _ZSTBGA * dpres_mc,
    )
    return IconTegenAerosol(zaeq, aerosol, aercl)
