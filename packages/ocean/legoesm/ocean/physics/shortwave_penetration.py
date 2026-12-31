"""Subsurface shortwave penetration heating.

Two selectable schemes (``ShortwavePenetrationConfig.scheme``):

``"jerlov_2band"`` (default) / ``"nemo_qsr_2bd"``
    Spatially-uniform two-band exponential absorption (Paulson & Simpson
    1977, Jerlov water types).  Cheap, no chlorophyll input.

``"rgb_chl"`` / ``"nemo_qsr_rgb"``
    Faithful port of NEMO 5.0.1 ``tra_qsr`` RGB scheme (``ln_qsr_rgb``):
    an infrared band plus three visible (red/green/blue) bands whose
    extinction lengths are chlorophyll-dependent via the Morel & Maritorena
    (2001) 61-class look-up table (``trc_oce.F90::trc_oce_tab``).  With
    ``rgb_chl_profile="morel_berthon"`` the column chlorophyll follows the
    Morel & Berthon (1989) analytical vertical profile (NEMO
    ``nn_chlprfl=1``); with ``"surface"`` the surface value is extended
    downward (``nn_chlprfl=0``).  Clear (low-Chl) subtropical water lets
    blue light penetrate ~60 m, cooling the surface; productive
    (high-Chl) subpolar water traps light near the surface.  This spatial
    contrast is the physical lever for the subtropical warm / subpolar cold
    SST biases against NEMO.

Without any penetration, all SW heating lands in the surface layer,
producing unrealistically warm SST and shallow mixed layers.

References
----------
Paulson, C. A. & Simpson, J. J. (1977): Irradiance measurements in the
    upper ocean. J. Phys. Oceanogr., 7(6), 952-956.
Jerlov, N. G. (1976): Marine Optics. Elsevier, 231 pp.
Morel, A. & Berthon, J.-F. (1989): Surface pigments, algal biomass
    profiles ... Limnol. Oceanogr., 34(8), 1545-1562.
Lengaigne, M. et al. (2007): Influence of the oceanic biology on the
    tropical Pacific climate ... Clim. Dyn., 28, 503-516.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm.core.source_rounding import nemo_source_round
from legoesm.core.transcendentals import exp as precision_exp
from legoesm.core.transcendentals import log as precision_log
from legoesm.core.transcendentals import log10 as precision_log10
from legoesm.ocean.eos import c_sw as _C_SW_DEFAULT
from legoesm.ocean.eos import rho_0 as _RHO_0_DEFAULT

__physics_contract__ = {
    "summary": (
        "Subsurface shortwave penetration heating. Two schemes: a uniform "
        "two-band Jerlov exponential (Paulson & Simpson 1977), and a faithful "
        "port of NEMO tra_qsr RGB (ln_qsr_rgb): an infrared band plus three "
        "visible bands (red/green/blue) whose extinction lengths follow "
        "chlorophyll via the Morel & Maritorena (2001) 61-class table, with "
        "an optional Morel & Berthon (1989) analytical vertical Chl profile "
        "(NEMO nn_chlprfl=1). Light reaching the seabed is deposited in the "
        "deepest wet level (no-flux bottom). Clear low-Chl water penetrates "
        "deeper (cooler surface); turbid high-Chl water traps light near top."
    ),
    "inputs": {
        "sw_down": "W/m^2", "chl_surface": "mg/m^3", "dz_live": "m",
        "wet_cell": "1", "dz_ref": "m", "z_half_ref": "m", "jacobian": "1",
        "rho_0": "kg/m^3", "c_sw": "J/(kg K)",
    },
    "outputs": {"dT_dt": "degC/s"},
    "sign_convention": (
        "sw_down >= 0 is net shortwave INTO the ocean (post-albedo); the "
        "returned dT/dt >= 0 everywhere it heats, summing over the column to "
        "deposit 100% of sw_down in the wet cells (no light lost below the "
        "seabed)."
    ),
    # Column-integral heat closure: sum_k (rho_0*c_sw*dz*dT/dt) == sw_down to
    # floating-point tolerance, because the interface-flux telescopes and the
    # bottom no-flux mask routes the residual into the last wet level.
    "conserves": ["energy"],
    "differentiable": True,
    "reference": (
        "Paulson & Simpson (1977) JPO 7 952-956; Morel & Berthon (1989) "
        "Limnol. Oceanogr. 34 1545-1562; Morel & Maritorena (2001) JGR 106 "
        "7163-7180; Lengaigne+ (2007) Clim. Dyn. 28 503-516; NEMO 5.0.1 "
        "TRA/traqsr.F90 + trc_oce.F90 (ORCA1 RUN_REF: ln_qsr_rgb, nn_chldta=1, "
        "nn_chlprfl=1, rn_abs=0.58, rn_si0=0.35)."
    ),
    "idealized_test": (
        "tests/ocean/unit/test_rgb_chl_penetration.py: NEMO class-index "
        "regression (Chl=0.03->11, 1->41, 10->61), single-column band-sum vs "
        "an independent hand recursion, exact column heat closure, dry-column "
        "zero, and Morel-Berthon profile regression against the NEMO polynomial."
    ),
}

__param_spec__ = {
    "ShortwavePenetrationConfig": {
        "scheme_key": "ocean.sw_penetration",
        "excluded": {
            "nemo_time_step_s": "NEMO qsr_ext_lev discrete initialization input",
        },
        "params": {
            "rgb_ir_fraction": {
                "units": "1", "bounds": (0.4, 0.7), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "NEMO rn_abs (ORCA1 default 0.58); Paulson & Simpson (1977)",
                "shape": None,
            },
            "rgb_ir_extinction_m": {
                "units": "m", "bounds": (0.1, 1.0), "tunable_tier": 2,
                "transform": "sigmoid", "category": "closure",
                "reference": "NEMO rn_si0 (ORCA1 default 0.35 m); Paulson & Simpson (1977)",
                "shape": None,
            },
        },
    },
}


# ==============================================================================
# Jerlov water type parameters
# ==============================================================================
# Two-band model: I(z) = Q_sw * [R * exp(z/zeta1) + (1-R) * exp(z/zeta2)]
# where z is negative (depth below surface), zeta1/zeta2 are e-folding depths.

class JerlovParams(NamedTuple):
    """Two-band parameters for a Jerlov water type."""
    R: float        # Fraction in short-wavelength band (red/IR)
    zeta1: float    # e-folding depth of band 1 [m] (short, ~red/IR)
    zeta2: float    # e-folding depth of band 2 [m] (long, ~blue/green)


# Standard Jerlov water types (Paulson & Simpson 1977, Table 1).
JERLOV_TYPES: dict[str, JerlovParams] = {
    "I":   JerlovParams(R=0.58, zeta1=0.35, zeta2=23.0),
    "IA":  JerlovParams(R=0.62, zeta1=0.60, zeta2=20.0),
    "IB":  JerlovParams(R=0.67, zeta1=1.00, zeta2=17.0),
    "II":  JerlovParams(R=0.77, zeta1=1.50, zeta2=14.0),
    "III": JerlovParams(R=0.78, zeta1=1.40, zeta2=7.9),
}


class ShortwavePenetrationConfig(NamedTuple):
    """Configuration for subsurface SW penetration.

    Parameters
    ----------
    scheme : str
        ``"jerlov_2band"`` (default), ``"rgb_chl"``, ``"sweeney_2band"``
        (FESOM2 / Sweeney 2005 chlorophyll two-band; see module docstring),
        or the source-named NEMO identities ``"nemo_qsr_2bd"`` /
        ``"nemo_qsr_rgb"``.  The NEMO names select the same physical kernels
        while preserving NEMO's full-qsr surface composition.
    water_type : str
        Jerlov water type ("I", "IA", "IB", "II", "III") for the two-band
        scheme.  Type I = clearest open ocean, Type III = coastal/turbid.
        Default "II" is a reasonable global average.
    rgb_ir_fraction : float
        ``rgb_chl`` only.  Fraction of net SW in the infrared band absorbed
        in the very-near surface (NEMO ``rn_abs``; ORCA1 default 0.58).  The
        remaining ``1 - rgb_ir_fraction`` is split equally among R, G, B.
    rgb_ir_extinction_m : float
        ``rgb_chl`` only.  Infrared e-folding depth [m] (NEMO ``rn_si0``;
        ORCA1 default 0.35 m).
    rgb_chl_profile : str
        ``rgb_chl`` only.  ``"morel_berthon"`` (NEMO ``nn_chlprfl=1``,
        analytical vertical Chl profile with deep-Chl maximum) or
        ``"surface"`` (``nn_chlprfl=0``, surface Chl extended downward).
    nemo_time_step_s : float or None
        Whole-step ``rDt`` used by NEMO's ``qsr_ext_lev`` initialization.
        Required by ``nemo_qsr_2bd``; absent for the generic Jerlov scheme.
    nemo_qsr_kbb_live_stretch : bool
        For ``nemo_qsr_2bd``, select main's live Kbb stretch in the shared
        physics pipeline and its source-identical Jacobian at RK3 stage 3.
        ``False`` preserves the lane-certified static pipeline and Kbb
        thickness-quotient association.  Other schemes ignore this field.
    """
    scheme: str = "jerlov_2band"
    water_type: str = "II"
    rgb_ir_fraction: float = 0.58       # NEMO rn_abs
    rgb_ir_extinction_m: float = 0.35   # NEMO rn_si0 [m]
    rgb_chl_profile: str = "morel_berthon"
    nemo_time_step_s: float | None = None
    nemo_qsr_kbb_live_stretch: bool = True


SHORTWAVE_PENETRATION_SCHEMES = (
    "jerlov_2band",
    "rgb_chl",
    "sweeney_2band",
    "nemo_qsr_2bd",
    "nemo_qsr_rgb",
)


# ==============================================================================
# NEMO RGB chlorophyll scheme (faithful port of tra_qsr / trc_oce_tab)
# ==============================================================================
# 61-class Red-Green-Blue attenuation look-up table, transcribed verbatim from
# NEMO 5.0.1 ``src/OCE/trc_oce.F90`` (trc_oce_tab), columns ztab(2:4,:) =
# (blue, green, red) inverse-extinction-length [1/m].  Row j (0-based) is
# chlorophyll class j+1; class index from Chl is the NEMO formula
# ``NINT(41 + 20*log10(Chl))`` with Chl clamped to [0.03, 10] mg/m^3.
# Reference: Morel & Maritorena (2001) JGR 106(C4):7163-7180; Lengaigne+ 2007.
_RGB_ATTENUATION_BGR: tuple = (
    (0.01618, 0.07464, 0.37807),  # class  1
    (0.01654, 0.07480, 0.37823),  # class  2
    (0.01693, 0.07499, 0.37840),  # class  3
    (0.01736, 0.07518, 0.37859),  # class  4
    (0.01782, 0.07539, 0.37879),  # class  5
    (0.01831, 0.07562, 0.37900),  # class  6
    (0.01885, 0.07586, 0.37923),  # class  7
    (0.01943, 0.07613, 0.37948),  # class  8
    (0.02005, 0.07641, 0.37976),  # class  9
    (0.02073, 0.07672, 0.38005),  # class 10
    (0.02146, 0.07705, 0.38036),  # class 11
    (0.02224, 0.07741, 0.38070),  # class 12
    (0.02310, 0.07780, 0.38107),  # class 13
    (0.02402, 0.07821, 0.38146),  # class 14
    (0.02501, 0.07866, 0.38189),  # class 15
    (0.02608, 0.07914, 0.38235),  # class 16
    (0.02724, 0.07967, 0.38285),  # class 17
    (0.02849, 0.08023, 0.38338),  # class 18
    (0.02984, 0.08083, 0.38396),  # class 19
    (0.03131, 0.08149, 0.38458),  # class 20
    (0.03288, 0.08219, 0.38526),  # class 21
    (0.03459, 0.08295, 0.38598),  # class 22
    (0.03643, 0.08377, 0.38676),  # class 23
    (0.03842, 0.08466, 0.38761),  # class 24
    (0.04057, 0.08561, 0.38852),  # class 25
    (0.04289, 0.08664, 0.38950),  # class 26
    (0.04540, 0.08775, 0.39056),  # class 27
    (0.04811, 0.08894, 0.39171),  # class 28
    (0.05103, 0.09023, 0.39294),  # class 29
    (0.05420, 0.09162, 0.39428),  # class 30
    (0.05761, 0.09312, 0.39572),  # class 31
    (0.06130, 0.09474, 0.39727),  # class 32
    (0.06529, 0.09649, 0.39894),  # class 33
    (0.06959, 0.09837, 0.40075),  # class 34
    (0.07424, 0.10040, 0.40270),  # class 35
    (0.07927, 0.10259, 0.40480),  # class 36
    (0.08470, 0.10495, 0.40707),  # class 37
    (0.09056, 0.10749, 0.40952),  # class 38
    (0.09690, 0.11024, 0.41216),  # class 39
    (0.10374, 0.11320, 0.41502),  # class 40
    (0.11114, 0.11639, 0.41809),  # class 41
    (0.11912, 0.11984, 0.42142),  # class 42
    (0.12775, 0.12356, 0.42500),  # class 43
    (0.13707, 0.12757, 0.42887),  # class 44
    (0.14715, 0.13189, 0.43304),  # class 45
    (0.15803, 0.13655, 0.43754),  # class 46
    (0.16978, 0.14158, 0.44240),  # class 47
    (0.18248, 0.14701, 0.44765),  # class 48
    (0.19620, 0.15286, 0.45331),  # class 49
    (0.21102, 0.15918, 0.45942),  # class 50
    (0.22703, 0.16599, 0.46601),  # class 51
    (0.24433, 0.17334, 0.47313),  # class 52
    (0.26301, 0.18126, 0.48080),  # class 53
    (0.28320, 0.18981, 0.48909),  # class 54
    (0.30502, 0.19903, 0.49803),  # class 55
    (0.32858, 0.20898, 0.50768),  # class 56
    (0.35404, 0.21971, 0.51810),  # class 57
    (0.38154, 0.23129, 0.52934),  # class 58
    (0.41125, 0.24378, 0.54147),  # class 59
    (0.44336, 0.25725, 0.55457),  # class 60
    (0.47804, 0.27178, 0.56870),  # class 61
)

# Chlorophyll clamp bounds (NEMO: 0.03 <= Chl <= 10 mg/m^3 before class index).
_CHL_MIN: float = 0.03
_CHL_MAX: float = 10.0

# RGB class-index formula (NEMO trc_oce.F90): itab = NINT(offset + slope*log10(Chl)).
# Fixed published constants — not tunable.
_RGB_CLASS_INDEX_OFFSET: float = 41.0
_RGB_CLASS_INDEX_SLOPE: float = 20.0

# --- Morel & Berthon (1989) analytical vertical Chl profile coefficients ----
# Verbatim from NEMO 5.0.1 src/OCE/TRA/traqsr.F90 qsr_RGBc CASE(1) (nn_chlprfl=1).
# Horner-form polynomial fits in zlogc = ln(Chl): log(zCze), log(zCtot), log(zze)
# with a high-Chl branch, 1/delpsi, zCb, zCmax, zpsimax. Published fixed fit
# constants (Morel & Berthon 1989, Limnol. Oceanogr. 34 1545-1562) — not tunable.
_MB89_ZCZE_C0: float = 0.113328685307
_MB89_ZCZE_C1: float = 0.803
_MB89_ZCTOT_C0: float = 3.703768066608
_MB89_ZCTOT_C1: float = 0.459
_MB89_ZZE_C0: float = 6.34247346942
_MB89_ZZE_C1: float = 0.746
_MB89_ZZE_BRANCH: float = 4.62497281328
_MB89_ZZE_ALT_C0: float = 5.298317366548
_MB89_ZZE_ALT_C1: float = 0.293
_MB89_DELPSI_C0: float = 0.710
_MB89_DELPSI_C1: float = 0.159
_MB89_DELPSI_C2: float = 0.021
_MB89_ZCB_C0: float = 0.768
_MB89_ZCB_C1: float = 0.087
_MB89_ZCB_C2: float = 0.179
_MB89_ZCB_C3: float = 0.025
_MB89_ZCMAX_C0: float = 0.299
_MB89_ZCMAX_C1: float = 0.289
_MB89_ZCMAX_C2: float = 0.579
_MB89_ZPSIMAX_C0: float = 0.6
_MB89_ZPSIMAX_C1: float = 0.640
_MB89_ZPSIMAX_C2: float = 0.021
_MB89_ZPSIMAX_C3: float = 0.115


def _rgb_class_row(chl: jnp.ndarray) -> jnp.ndarray:
    """0-based row into the RGB table for chlorophyll ``chl`` [mg/m^3].

    Faithful to NEMO ``itab = NINT(41 + 20*log10(Chl))`` (1-based) with Chl
    clamped to [0.03, 10]; the 0-based row is ``itab - 1`` clipped to [0, 60].
    ``NINT`` (round-half-up for positive args) is reproduced as
    ``floor(x + 0.5)`` rather than ``jnp.round`` (banker's rounding).
    """
    chl_c = jnp.clip(chl, _CHL_MIN, _CHL_MAX)
    x = _RGB_CLASS_INDEX_OFFSET + _RGB_CLASS_INDEX_SLOPE * jnp.log10(chl_c)
    itab = jnp.floor(x + 0.5)            # NEMO NINT for positive x
    row = jnp.clip(itab - 1.0, 0.0, 60.0)
    return row.astype(jnp.int32)


def _morel_berthon_chl_column(
    chl_surface: jnp.ndarray, gdepw_bottom: jnp.ndarray
) -> jnp.ndarray:
    """Morel & Berthon (1989) analytical vertical Chl profile (NEMO nn_chlprfl=1).

    Parameters
    ----------
    chl_surface : array, shape (...)
        Surface chlorophyll [mg/m^3].
    gdepw_bottom : array, shape (..., nlev)
        Depth of the bottom interface of each cell [m, positive down]
        (NEMO ``gdepw(jk+1)``).

    Returns
    -------
    array, shape (..., nlev)
        Chlorophyll at each model level [mg/m^3], clamped to [0.03, 10].

    Notes
    -----
    Verbatim polynomial coefficients from NEMO ``traqsr.F90`` qsr_RGBc
    ``CASE(1)``.  All operations are smooth (log / exp / poly) and therefore
    differentiable; ``chl_surface`` is treated as static forcing.
    """
    chl_c = jnp.clip(chl_surface, _CHL_MIN, _CHL_MAX)
    zlogc = jnp.log(chl_c)                                   # natural log
    zc1 = _MB89_ZCZE_C0 + _MB89_ZCZE_C1 * zlogc             # log(zCze)
    zc2 = _MB89_ZCTOT_C0 + _MB89_ZCTOT_C1 * zlogc          # log(zCtot)
    zc3 = _MB89_ZZE_C0 - _MB89_ZZE_C1 * zc2                 # log(zze)
    zc3 = jnp.where(zc3 > _MB89_ZZE_BRANCH, _MB89_ZZE_ALT_C0 - _MB89_ZZE_ALT_C1 * zc2, zc3)
    zCze = precision_exp(zc1)
    inv_delpsi = 1.0 / (_MB89_DELPSI_C0 + zlogc * (_MB89_DELPSI_C1 + zlogc * _MB89_DELPSI_C2))
    inv_zze = precision_exp(-zc3)
    zCb = _MB89_ZCB_C0 + zlogc * (_MB89_ZCB_C1 - zlogc * (_MB89_ZCB_C2 + zlogc * _MB89_ZCB_C3))
    zCmax = _MB89_ZCMAX_C0 - zlogc * (_MB89_ZCMAX_C1 - zlogc * _MB89_ZCMAX_C2)
    zpsimax = _MB89_ZPSIMAX_C0 - zlogc * (
        _MB89_ZPSIMAX_C1 - zlogc * (_MB89_ZPSIMAX_C2 + zlogc * _MB89_ZPSIMAX_C3)
    )
    # Dimensionless depth psi = gdepw / zze, broadcast over levels.
    zpsi = inv_zze[..., jnp.newaxis] * gdepw_bottom
    chl_z = zCze[..., jnp.newaxis] * (
        zCb[..., jnp.newaxis]
        + zCmax[..., jnp.newaxis]
        * precision_exp(
            -(((zpsi - zpsimax[..., jnp.newaxis])
               * inv_delpsi[..., jnp.newaxis]) ** 2)
        )
    )
    return jnp.clip(chl_z, _CHL_MIN, _CHL_MAX)


def _nemo_rgb_extinction_level(
    gdepw_ref: jnp.ndarray,
    e3t_ref: jnp.ndarray,
    *,
    attenuation_m: jnp.ndarray,
    fraction: jnp.ndarray,
    rho0_csw: jnp.ndarray,
    time_step_s: float,
) -> jnp.ndarray:
    """Literal ``qsr_ext_lev`` for NEMO's positive 1-D depth ladder."""
    sr = nemo_source_round
    dtype = e3t_ref.dtype
    zprec = jnp.asarray(10.0e-15, dtype=dtype)
    qmax = jnp.asarray(1000.0, dtype=dtype)
    dt = jnp.asarray(time_step_s, dtype=dtype)
    numerator = sr(zprec * rho0_csw)
    denominator = sr(sr(dt * qmax) * fraction)
    zcoef = sr(numerator / denominator)
    zhext = sr((-attenuation_m) * precision_log(sr(zcoef * e3t_ref)))
    levels = jnp.arange(1, e3t_ref.shape[-1] + 1, dtype=jnp.int32)
    return jnp.min(
        jnp.where(gdepw_ref[1:] >= zhext, levels, e3t_ref.shape[-1])
    )


def _nemo_morel_berthon_chl_column(
    chl_surface: jnp.ndarray, gdepw_bottom_live: jnp.ndarray
) -> jnp.ndarray:
    """Source-statement ``qsr_RGBc CASE(1)`` chlorophyll profile."""
    sr = nemo_source_round
    dtype = chl_surface.dtype

    def c(value: float) -> jnp.ndarray:
        return jnp.asarray(value, dtype=dtype)

    zlogc = precision_log(jnp.clip(chl_surface, c(_CHL_MIN), c(_CHL_MAX)))
    zlogc = sr(zlogc)
    zc1 = sr(c(_MB89_ZCZE_C0) + sr(c(_MB89_ZCZE_C1) * zlogc))
    zc2 = sr(c(_MB89_ZCTOT_C0) + sr(c(_MB89_ZCTOT_C1) * zlogc))
    zc3 = sr(c(_MB89_ZZE_C0) - sr(c(_MB89_ZZE_C1) * zc2))
    zc3_alt = sr(c(_MB89_ZZE_ALT_C0) - sr(c(_MB89_ZZE_ALT_C1) * zc2))
    zc3 = jnp.where(zc3 > c(_MB89_ZZE_BRANCH), zc3_alt, zc3)
    zcze = sr(precision_exp(zc1))
    delpsi_inner = sr(c(_MB89_DELPSI_C1) + sr(zlogc * c(_MB89_DELPSI_C2)))
    delpsi = sr(c(_MB89_DELPSI_C0) + sr(zlogc * delpsi_inner))
    zrdpsi = sr(c(1.0) / delpsi)
    inv_zze = sr(precision_exp(sr(-zc3)))

    zcb_inner = sr(c(_MB89_ZCB_C2) + sr(zlogc * c(_MB89_ZCB_C3)))
    zcb_inner = sr(c(_MB89_ZCB_C1) - sr(zlogc * zcb_inner))
    zcb = sr(c(_MB89_ZCB_C0) + sr(zlogc * zcb_inner))
    zcmax_inner = sr(c(_MB89_ZCMAX_C1) - sr(zlogc * c(_MB89_ZCMAX_C2)))
    zcmax = sr(c(_MB89_ZCMAX_C0) - sr(zlogc * zcmax_inner))
    zpsimax_inner = sr(c(_MB89_ZPSIMAX_C2) + sr(zlogc * c(_MB89_ZPSIMAX_C3)))
    zpsimax_inner = sr(c(_MB89_ZPSIMAX_C1) - sr(zlogc * zpsimax_inner))
    zpsimax = sr(c(_MB89_ZPSIMAX_C0) - sr(zlogc * zpsimax_inner))

    zpsi = sr(inv_zze[..., jnp.newaxis] * gdepw_bottom_live)
    profile_arg = sr(zpsi - zpsimax[..., jnp.newaxis])
    profile_arg = sr(profile_arg * zrdpsi[..., jnp.newaxis])
    profile_arg = sr(profile_arg * profile_arg)
    profile_exp = sr(precision_exp(sr(-profile_arg)))
    profile_sum = sr(
        zcb[..., jnp.newaxis]
        + sr(zcmax[..., jnp.newaxis] * profile_exp)
    )
    chl = sr(zcze[..., jnp.newaxis] * profile_sum)
    return jnp.clip(chl, c(_CHL_MIN), c(_CHL_MAX))


def _nemo_rgb_class_row(chl: jnp.ndarray) -> jnp.ndarray:
    """Literal 0-based spelling of ``NINT(41+20*LOG10(chl)+1.e-15)``."""
    sr = nemo_source_round
    dtype = chl.dtype
    log10_chl = sr(precision_log10(chl))
    # NEMO trc_oce.F90 RGB class index: NINT(offset + slope*log10(Chl)),
    # the published fit already held as module constants above.
    value = sr(
        jnp.asarray(_RGB_CLASS_INDEX_OFFSET, dtype=dtype)
        + sr(jnp.asarray(_RGB_CLASS_INDEX_SLOPE, dtype=dtype) * log10_chl))
    value = sr(value + jnp.asarray(1.0e-15, dtype=dtype))
    itab = jnp.floor(sr(value + jnp.asarray(0.5, dtype=dtype)))
    return jnp.clip(itab - 1.0, 0.0, 60.0).astype(jnp.int32)


def _nemo_qsr_rgb_attenuation_coeffs(
    chl_surface: jnp.ndarray,
    gdepw_bottom_live: jnp.ndarray,
    dtype,
):
    """Shared ``traqsr.f90:327-353,382-384`` chlorophyll-to-RGB table lookup."""
    table = jnp.asarray(_RGB_ATTENUATION_BGR, dtype=dtype)
    chl_z = _nemo_morel_berthon_chl_column(chl_surface, gdepw_bottom_live)
    row = _nemo_rgb_class_row(chl_z)
    coeffs = table[row]
    return table, coeffs[..., 0], coeffs[..., 1], coeffs[..., 2]


def _nemo_qsr_rgb_surface_bands(
    sw_down: jnp.ndarray,
    config: ShortwavePenetrationConfig,
):
    """Shared ``traqsr.f90:367-374`` surface band partition."""
    sr = nemo_source_round
    dtype = sw_down.dtype

    def c(value: float) -> jnp.ndarray:
        return jnp.asarray(value, dtype=dtype)

    rn_abs = c(config.rgb_ir_fraction)
    r1_si0 = sr(c(1.0) / c(config.rgb_ir_extinction_m))
    visible_fraction = sr(c(1.0) - rn_abs)
    zz0 = rn_abs
    zz1 = sr(visible_fraction / c(3.0))
    ze0 = sr(zz0 * sw_down)
    zeR = sr(zz1 * sw_down)
    zeG = sr(zz1 * sw_down)
    zeB = sr(zz1 * sw_down)
    return rn_abs, r1_si0, zz1, ze0, zeR, zeG, zeB


def _nemo_qsr_rgb_attenuate_level(
    ze0_k: jnp.ndarray,
    zeR_k: jnp.ndarray,
    zeG_k: jnp.ndarray,
    zeB_k: jnp.ndarray,
    ze3t: jnp.ndarray,
    r1_si0: jnp.ndarray,
    r1_LB: jnp.ndarray,
    r1_LG: jnp.ndarray,
    r1_LR: jnp.ndarray,
):
    """Shared ``traqsr.f90:388-390`` four-band level attenuation."""
    sr = nemo_source_round
    zze0 = sr(ze0_k * precision_exp(sr(sr(-ze3t) * r1_si0)))
    zzeR = sr(zeR_k * precision_exp(sr(sr(-ze3t) * r1_LR)))
    zzeG = sr(zeG_k * precision_exp(sr(sr(-ze3t) * r1_LG)))
    zzeB = sr(zeB_k * precision_exp(sr(sr(-ze3t) * r1_LB)))
    total0 = sr(sr(sr(zze0 + zzeB) + zzeG) + zzeR)
    return zze0, zzeR, zzeG, zzeB, total0


def nemo_fraqsr_1lev(
    sw_down: jnp.ndarray,
    chl_surface: jnp.ndarray,
    e3t_1_live: jnp.ndarray,
    gdepw_2_live: jnp.ndarray,
    wmask_2: jnp.ndarray,
    config: ShortwavePenetrationConfig,
) -> jnp.ndarray:
    """Literal ``fraqsr_1lev`` from NEMO ``traqsr.f90:327-402`` (`jk = 1`)."""
    sr = nemo_source_round
    sw_down = jnp.asarray(sw_down, dtype=jnp.float64)
    dtype = sw_down.dtype
    chl_surface = jnp.asarray(chl_surface, dtype=dtype)
    e3t_1_live = jnp.asarray(e3t_1_live, dtype=dtype)
    gdepw_2_live = jnp.asarray(gdepw_2_live, dtype=dtype)
    wmask_2 = jnp.asarray(wmask_2, dtype=dtype)

    _, k_blue, k_green, k_red = _nemo_qsr_rgb_attenuation_coeffs(
        chl_surface, gdepw_2_live[..., jnp.newaxis], dtype
    )
    _, r1_si0, _, ze0, zeR, zeG, zeB = _nemo_qsr_rgb_surface_bands(
        sw_down, config
    )
    _, _, _, _, total0 = _nemo_qsr_rgb_attenuate_level(
        ze0,
        zeR,
        zeG,
        zeB,
        e3t_1_live,
        r1_si0,
        k_blue[..., 0],
        k_green[..., 0],
        k_red[..., 0],
    )
    zzeT = sr(total0 * wmask_2)
    one = jnp.asarray(1.0, dtype=dtype)
    safe_qsr = jnp.where(sw_down != 0.0, sw_down, one)
    return jnp.where(sw_down != 0.0, sr(one - sr(zzeT / safe_qsr)), one)


def _nemo_qsr_rgb_tendency(
    sw_down: jnp.ndarray,
    chl_surface: jnp.ndarray,
    e3t_live: jnp.ndarray,
    wet_cell: jnp.ndarray,
    gdepw_bottom_live: jnp.ndarray,
    gdepw_ref: jnp.ndarray,
    e3t_ref: jnp.ndarray,
    config: ShortwavePenetrationConfig,
    rho_0: float,
    c_sw: float,
) -> jnp.ndarray:
    """Literal RK3 ``qsr_RGBc`` statements from NEMO ``traqsr.F90``."""
    if config.nemo_time_step_s is None:
        raise ValueError("nemo_qsr_rgb requires nemo_time_step_s for qsr_ext_lev")
    sr = nemo_source_round
    dtype = sw_down.dtype

    def c(value: float) -> jnp.ndarray:
        return jnp.asarray(value, dtype=dtype)

    table, k_blue, k_green, k_red = _nemo_qsr_rgb_attenuation_coeffs(
        chl_surface, gdepw_bottom_live, dtype
    )

    rho0_csw = sr(c(rho_0) * c(c_sw))
    r1_rho0_csw = sr(c(1.0) / rho0_csw)
    rn_abs, r1_si0, zz1, ze0, zeR, zeG, zeB = _nemo_qsr_rgb_surface_bands(
        sw_down, config
    )
    zeT = sw_down

    # ``tra_qsr_init`` uses the minimum chlorophyll class for the deepest
    # possible RGB attenuation.  These are grid-derived selectors, not card
    # constants; ORCA2 resolves them to 2/8/19/22.
    min_row = _nemo_rgb_class_row(c(_CHL_MIN))
    min_coeffs = table[min_row]
    red_length = sr(c(1.0) / min_coeffs[2])
    green_length = sr(c(1.0) / min_coeffs[1])
    blue_length = sr(c(1.0) / min_coeffs[0])
    nk0 = _nemo_rgb_extinction_level(
        gdepw_ref, e3t_ref,
        attenuation_m=c(config.rgb_ir_extinction_m), fraction=rn_abs,
        rho0_csw=rho0_csw, time_step_s=config.nemo_time_step_s,
    )
    nkR = _nemo_rgb_extinction_level(
        gdepw_ref, e3t_ref, attenuation_m=red_length,
        fraction=zz1, rho0_csw=rho0_csw,
        time_step_s=config.nemo_time_step_s,
    )
    nkG = _nemo_rgb_extinction_level(
        gdepw_ref, e3t_ref, attenuation_m=green_length,
        fraction=zz1, rho0_csw=rho0_csw,
        time_step_s=config.nemo_time_step_s,
    )
    nkB = _nemo_rgb_extinction_level(
        gdepw_ref, e3t_ref, attenuation_m=blue_length,
        fraction=zz1, rho0_csw=rho0_csw,
        time_step_s=config.nemo_time_step_s,
    )

    wet = wet_cell.astype(dtype)
    wmask_next = jnp.concatenate(
        [wet[..., 1:], jnp.zeros_like(wet[..., :1])], axis=-1
    )
    scan_inputs = (
        jnp.arange(1, e3t_live.shape[-1] + 1, dtype=jnp.int32),
        jnp.moveaxis(e3t_live, -1, 0),
        jnp.moveaxis(k_blue, -1, 0),
        jnp.moveaxis(k_green, -1, 0),
        jnp.moveaxis(k_red, -1, 0),
        jnp.moveaxis(wmask_next, -1, 0),
    )

    def level_step(carry, inputs):
        ze0_k, zeR_k, zeG_k, zeB_k, zeT_k = carry
        jk, ze3t, r1_LB, r1_LG, r1_LR, wmask = inputs
        zze0, zzeR, zzeG, zzeB, total0 = _nemo_qsr_rgb_attenuate_level(
            ze0_k, zeR_k, zeG_k, zeB_k, ze3t, r1_si0, r1_LB, r1_LG, r1_LR
        )
        totalR = sr(sr(zzeR + zzeG) + zzeB)
        totalG = sr(zzeG + zzeB)
        zzeT = jnp.where(
            jk <= nk0, sr(total0 * wmask),
            jnp.where(
                jk <= nkR, sr(totalR * wmask),
                jnp.where(
                    jk <= nkG, sr(totalG * wmask),
                    jnp.where(jk <= nkB, sr(zzeB * wmask), c(0.0)),
                ),
            ),
        )
        delta = sr(zeT_k - zzeT)
        # Gradient-only: 1 below the blue level (discarded by the where) and
        # on zero-thickness dry levels (masked downstream).
        increment = sr(sr(r1_rho0_csw * delta)
                       / jnp.where((jk <= nkB) & (ze3t != 0.0), ze3t, c(1.0)))
        increment = jnp.where(jk <= nkB, increment, c(0.0))
        next_carry = (
            jnp.where(jk <= nk0, zze0, ze0_k),
            jnp.where(jk <= nkR, zzeR, zeR_k),
            jnp.where(jk <= nkG, zzeG, zeG_k),
            jnp.where(jk <= nkB, zzeB, zeB_k),
            jnp.where(jk <= nkB, zzeT, zeT_k),
        )
        return next_carry, increment

    _, tendency_levels_first = jax.lax.scan(
        level_step, (ze0, zeR, zeG, zeB, zeT), scan_inputs
    )
    tendency = jnp.moveaxis(tendency_levels_first, 0, -1)
    return jnp.where(wet > c(0.0), tendency, c(0.0))


def shortwave_penetration_rgb_tendency(
    sw_down: jnp.ndarray,
    chl_surface: jnp.ndarray,
    dz_live: jnp.ndarray,
    wet_cell: jnp.ndarray,
    config: ShortwavePenetrationConfig = ShortwavePenetrationConfig(),
    rho_0: float = _RHO_0_DEFAULT,
    c_sw: float = _C_SW_DEFAULT,
    *,
    gdepw_bottom_live: jnp.ndarray | None = None,
    gdepw_ref: jnp.ndarray | None = None,
    e3t_ref: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """NEMO RGB chlorophyll SW penetration temperature tendency.

    Faithful port of NEMO 5.0.1 ``tra_qsr`` ``qsr_RGBc`` (IR + R + G + B
    bands).  Uses the **live** (z*/partial-cell) layer thickness ``dz_live``
    for the optical-depth integral so absorption is placed at the correct
    physical depths over arbitrary bathymetry (the equal-recursion identity
    of NEMO's per-level ``exp(-e3t*k)`` written as a cumulative single
    exponential).  100% of incident SW is deposited in the wet column: the
    no-flux bottom boundary (NEMO ``wmask`` on the deepest wet w-level)
    routes all light that reaches the seabed into the last wet level.

    Parameters
    ----------
    sw_down : array, shape (...)
        Net shortwave into the ocean surface [W/m^2] (post-albedo, the full
        ``qsr`` — NEMO partitions 100% of it across the four bands).
    chl_surface : array, shape (...)
        Surface chlorophyll [mg/m^3].
    dz_live : array, shape (..., nlev)
        Live layer thickness [m] (z*-scaled, partial-cell aware).  Dry cells
        carry ``dz_live = 0``.
    wet_cell : array, shape (..., nlev)
        Wet-cell mask in {0, 1} (1 = ocean).
    config : ShortwavePenetrationConfig
    rho_0, c_sw : float
        Reference seawater density [kg/m^3] and specific heat [J/(kg K)].

    Returns
    -------
    array, shape (..., nlev)
        Temperature tendency dT/dt [K/s] from RGB SW absorption.
    """
    if config.scheme not in ("rgb_chl", "nemo_qsr_rgb"):
        raise ValueError(
            "shortwave_penetration_rgb_tendency is the RGB kernel but got "
            f"scheme={config.scheme!r}; use apply_shortwave_penetration(...) or "
            "pass ShortwavePenetrationConfig(scheme='nemo_qsr_rgb')."
        )
    if config.scheme == "nemo_qsr_rgb":
        if gdepw_bottom_live is None or gdepw_ref is None or e3t_ref is None:
            raise ValueError(
                "nemo_qsr_rgb requires gdepw_bottom_live, gdepw_ref, and e3t_ref"
            )
        if config.rgb_chl_profile != "morel_berthon":
            raise ValueError("nemo_qsr_rgb currently requires nn_chlprfl=1/morel_berthon")
        return _nemo_qsr_rgb_tendency(
            sw_down, chl_surface, dz_live, wet_cell,
            gdepw_bottom_live, gdepw_ref, e3t_ref,
            config, rho_0, c_sw,
        )
    table = jnp.asarray(_RGB_ATTENUATION_BGR, dtype=sw_down.dtype)  # (61, 3) = (B,G,R)
    wet = wet_cell.astype(dz_live.dtype)

    # Per-level chlorophyll -> per-level RGB extinction coefficients.
    if config.rgb_chl_profile == "morel_berthon":
        gdepw_bottom = jnp.cumsum(dz_live, axis=-1)              # bottom-interface depth
        chl_z = _morel_berthon_chl_column(chl_surface, gdepw_bottom)
    elif config.rgb_chl_profile == "surface":
        chl_z = jnp.broadcast_to(
            chl_surface[..., jnp.newaxis], dz_live.shape
        )
    else:
        raise ValueError(
            f"unknown rgb_chl_profile {config.rgb_chl_profile!r} "
            "(expected 'morel_berthon' or 'surface')"
        )
    row = _rgb_class_row(chl_z)                                  # (..., nlev) int
    coeffs = table[row]                                         # (..., nlev, 3) = (B,G,R)
    k_blue = coeffs[..., 0]
    k_green = coeffs[..., 1]
    k_red = coeffs[..., 2]
    k_ir = 1.0 / config.rgb_ir_extinction_m

    # Surface partition of qsr: IR + equal R/G/B (NEMO rn_abs split).
    frac_ir = config.rgb_ir_fraction
    frac_rgb = (1.0 - config.rgb_ir_fraction) / 3.0

    # Cumulative optical depth at each interface (nlev+1), tau[...,0] = 0.
    def _interface_fraction(frac_band, k_band_per_level):
        incr = dz_live * k_band_per_level                       # (..., nlev)
        tau = jnp.cumsum(incr, axis=-1)                         # (..., nlev)
        zeros = jnp.zeros(incr.shape[:-1] + (1,), dtype=incr.dtype)
        tau = jnp.concatenate([zeros, tau], axis=-1)            # (..., nlev+1)
        return frac_band * precision_exp(-tau)

    I_ir = _interface_fraction(frac_ir, jnp.broadcast_to(k_ir, dz_live.shape))
    I_red = _interface_fraction(frac_rgb, k_red)
    I_green = _interface_fraction(frac_rgb, k_green)
    I_blue = _interface_fraction(frac_rgb, k_blue)
    I_total = I_ir + I_red + I_green + I_blue                   # (..., nlev+1) fraction of qsr

    return _absorbed_tendency_from_faces(I_total, sw_down, wet, dz_live, rho_0, c_sw)


def _absorbed_tendency_from_faces(I_face, sw, wet, dz_live, rho_0, c_sw):
    """dT/dt per cell from the interface flux fractions ``I_face`` (..., nlev+1).

    Wet mask on interfaces (NEMO wmask): surface face = top wet cell; an
    interior face is wet iff both adjacent cells are wet; the face below the
    deepest wet cell is dry -> all remaining light deposited in that cell.
    Shared by the rgb_chl and sweeney_2band kernels.
    """
    face0 = wet[..., :1]
    face_interior = wet[..., :-1] * wet[..., 1:]               # (..., nlev-1)
    face_bottom = jnp.zeros_like(wet[..., :1])
    face_wet = jnp.concatenate([face0, face_interior, face_bottom], axis=-1)  # (..., nlev+1)
    I_face = I_face * face_wet

    frac_absorbed = I_face[..., :-1] - I_face[..., 1:]         # (..., nlev)
    dz_safe = jnp.where(dz_live > 0.0, dz_live, 1.0)
    dT_dt = sw[..., jnp.newaxis] * frac_absorbed / (rho_0 * c_sw * dz_safe)
    return jnp.where(dz_live > 0.0, dT_dt, 0.0)


# --- Sweeney et al. 2005 two-band visible attenuation (FESOM2 oce_shortwave_pene.F90,
# fesom_bulk.c:389-413; polynomials in c = log10(chl), ascending powers) ---
_SWEENEY_CHL_FLOOR_MG_M3 = 0.02
_SWEENEY_V1_BASE = 0.321                    # v1 = base + poly(c)
_SWEENEY_V2_BASE = 0.679                    # v2 = base - poly(c)   (v1 + v2 = 1)
_SWEENEY_V1_COEFFS = (0.0, 0.008, 0.132, 0.038, -0.017, -0.007)
_SWEENEY_SC1_COEFFS = (1.54, -0.197, 0.166, -0.252, -0.055, 0.042)   # [m]
_SWEENEY_SC2_COEFFS = (7.925, -6.644, 3.662, -1.815, -0.218, 0.502)  # [m]
# Fraction of the net surface shortwave each scheme routes through the column
# (the rest heats the surface cell): FESOM's visible band, the MPAS/tripole
# Jerlov skin split, and NEMO's RGB (IR band absorbed inside the kernel).
SWEENEY_VISIBLE_FRACTION = 0.54
JERLOV_PENETRATING_FRACTION = 0.94
RGB_PENETRATING_FRACTION = 1.0


def _poly(c, coeffs):
    return sum(a * c ** i for i, a in enumerate(coeffs))


def penetrating_fraction(config: ShortwavePenetrationConfig) -> float:
    """Fraction of the NET surface shortwave that ``apply_shortwave_penetration``
    expects as ``sw_down`` for ``config.scheme``; the caller keeps the rest as
    non-solar surface heating so the column total stays q_net."""
    if config.scheme == "jerlov_2band":
        return JERLOV_PENETRATING_FRACTION
    if config.scheme == "rgb_chl":
        return RGB_PENETRATING_FRACTION
    if config.scheme == "sweeney_2band":
        return SWEENEY_VISIBLE_FRACTION
    raise ValueError(
        f"unknown shortwave penetration scheme {config.scheme!r} "
        "(expected 'jerlov_2band', 'rgb_chl' or 'sweeney_2band')"
    )


def shortwave_penetration_sweeney_tendency(
    sw_visible: jnp.ndarray,
    chl: jnp.ndarray,
    dz_live: jnp.ndarray,
    wet_cell: jnp.ndarray,
    rho_0: float = _RHO_0_DEFAULT,
    c_sw: float = _C_SW_DEFAULT,
) -> jnp.ndarray:
    """FESOM2 (Sweeney et al. 2005) two-band chlorophyll-dependent penetration.

    ``sw_visible`` (...,) is the VISIBLE net shortwave [W/m2]
    (``SWEENEY_VISIBLE_FRACTION`` of the post-albedo flux); ``chl`` (...,)
    mg/m3; ``dz_live``/``wet_cell`` (..., nlev).  Interface depths are the
    cumulative live thicknesses.  FESOM zeroes the flux below the first
    interface where the attenuation drops under 1e-5; here the remainder is
    deposited in the deepest wet cell (conservative, <1e-5 difference).
    """
    dz_live = jnp.asarray(dz_live)
    wet = jnp.asarray(wet_cell, dtype=dz_live.dtype)
    sw_visible = jnp.asarray(sw_visible, dtype=dz_live.dtype)
    chl = jnp.asarray(chl, dtype=dz_live.dtype)
    z = -jnp.concatenate(
        [jnp.zeros_like(dz_live[..., :1]), jnp.cumsum(dz_live, axis=-1)], axis=-1
    )                                                          # (..., nlev+1), <= 0
    c = jnp.log10(jnp.maximum(chl, _SWEENEY_CHL_FLOOR_MG_M3))
    dv = _poly(c, _SWEENEY_V1_COEFFS)
    v1 = (_SWEENEY_V1_BASE + dv)[..., jnp.newaxis]
    v2 = (_SWEENEY_V2_BASE - dv)[..., jnp.newaxis]
    sc1 = _poly(c, _SWEENEY_SC1_COEFFS)[..., jnp.newaxis]
    sc2 = _poly(c, _SWEENEY_SC2_COEFFS)[..., jnp.newaxis]
    I_face = v1 * jnp.exp(z / sc1) + v2 * jnp.exp(z / sc2)
    return _absorbed_tendency_from_faces(I_face, sw_visible, wet, dz_live, rho_0, c_sw)


# --- Ohlmann (2003, J. Climate 16, 1337-1351, doi:10.1175/1520-0442(2003)16<1337:ORHICM>2.0.CO;2) ---
# Chlorophyll-dependent double exponential for the transmission normalised to the NET shortwave just beneath the
# surface (his Eq. 2a and Eq. 5): Tr(z) = A1 exp(-B1 z) + A2 exp(-B2 z), valid below 2 m. A1 + A2 < 1; the remainder
# is absorbed above about 2 m and goes to the top cell. Table 1a of the paper (chl in mg m-3, B in m-1), read first
# hand from the PDF (6 November 2026). The paper tabulates 0.01 to 3.0 mg m-3 only; MOM6 MOM_opacity.F90
# (init_ohlmann_table, commit 0e9a561) and CESM-POP add rows at 0.001, 0.005 and 4 to 10 mg m-3 "provided by
# C. Ohlmann", which are not in the paper and are not used here. Within 0.01 to 3.0 the MOM6 rows equal Table 1a.
# Parameters between rows: linear interpolation in chl, as the paper recommends ("simple linear interpolation
# between successive tabled quantities"); chl is clamped to 0.01 to 3.0. The paper's functional fits (Eqs. 6a to
# 6d) are for Table 1b, carry round-off (their own note), and print A2 with +0.010 where Fig. 3 has -0.016, so the
# table is used.
OHLMANN_CHL = (0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60,
               0.70, 0.80, 0.90, 1.00, 1.50, 2.00, 2.50, 3.00)
OHLMANN_A1 = (0.4488, 0.4563, 0.4622, 0.4715, 0.4877, 0.4993, 0.5084, 0.5159, 0.5223, 0.5278,
              0.5326, 0.5369, 0.5408, 0.5474, 0.5529, 0.5576, 0.5615, 0.5649, 0.5757, 0.5802, 0.5808, 0.5788)
OHLMANN_A2 = (0.2940, 0.2894, 0.2858, 0.2800, 0.2703, 0.2628, 0.2571, 0.2523, 0.2481, 0.2444,
              0.2411, 0.2382, 0.2356, 0.2309, 0.2269, 0.2235, 0.2206, 0.2181, 0.2106, 0.2089, 0.2113, 0.2167)
OHLMANN_B1 = (0.0319, 0.0355, 0.0384, 0.0434, 0.0532, 0.0612, 0.0681, 0.0743, 0.0800, 0.0853,
              0.0902, 0.0949, 0.0993, 0.1077, 0.1154, 0.1227, 0.1294, 0.1359, 0.1640, 0.1876, 0.2082, 0.2264)
OHLMANN_B2 = (0.3306, 0.3433, 0.3537, 0.3705, 0.4031, 0.4262, 0.4456, 0.4621, 0.4763, 0.4889,
              0.4999, 0.5100, 0.5191, 0.5347, 0.5477, 0.5588, 0.5682, 0.5764, 0.6042, 0.6206, 0.6324, 0.6425)


def ohlmann_parameters(chl):
    """(A1, A2, B1, B2) of Ohlmann (2003) Table 1a at ``chl`` [mg m-3], linear in chl between rows, clamped."""
    chl = jnp.asarray(chl)
    c = jnp.clip(chl, OHLMANN_CHL[0], OHLMANN_CHL[-1])
    xp = jnp.asarray(OHLMANN_CHL, dtype=c.dtype)
    return tuple(jnp.interp(c, xp, jnp.asarray(t, dtype=c.dtype))
                 for t in (OHLMANN_A1, OHLMANN_A2, OHLMANN_B1, OHLMANN_B2))


def shortwave_penetration_ohlmann_tendency(
    sw_net: jnp.ndarray,
    chl: jnp.ndarray,
    dz_live: jnp.ndarray,
    wet_cell: jnp.ndarray,
    rho_0: float = _RHO_0_DEFAULT,
    c_sw: float = _C_SW_DEFAULT,
) -> jnp.ndarray:
    """Ohlmann (2003) penetration of the NET surface shortwave ``sw_net`` (...,) [W/m2] for surface ``chl`` (...,).

    The flux fraction at the surface face is 1; at every deeper interface it is A1 exp(-B1 z) + A2 exp(-B2 z), so
    the top cell takes 1 - Tr(z1), which holds the near-surface remainder 1 - A1 - A2 (Ohlmann's scheme is not
    valid above 2 m; MOM6 likewise puts that part in the first layer). The light reaching the seabed is deposited
    in the deepest wet cell, as the other kernels do. The column total equals ``sw_net``.
    """
    dz_live = jnp.asarray(dz_live)
    wet = jnp.asarray(wet_cell, dtype=dz_live.dtype)
    sw_net = jnp.asarray(sw_net, dtype=dz_live.dtype)
    A1, A2, B1, B2 = (p[..., jnp.newaxis] for p in ohlmann_parameters(jnp.asarray(chl, dtype=dz_live.dtype)))
    depth = jnp.cumsum(dz_live, axis=-1)                                       # (..., nlev), > 0
    Tr = A1 * jnp.exp(-B1 * depth) + A2 * jnp.exp(-B2 * depth)
    I_face = jnp.concatenate([jnp.ones_like(dz_live[..., :1]), Tr], axis=-1)    # (..., nlev+1)
    return _absorbed_tendency_from_faces(I_face, sw_net, wet, dz_live, rho_0, c_sw)


def apply_shortwave_penetration(
    config: ShortwavePenetrationConfig,
    sw_down: jnp.ndarray,
    *,
    dz_ref: jnp.ndarray | None = None,
    z_half_ref: jnp.ndarray | None = None,
    jacobian: jnp.ndarray | None = None,
    dz_live: jnp.ndarray | None = None,
    wet_cell: jnp.ndarray | None = None,
    chl: jnp.ndarray | None = None,
    gdepw_bottom_live: jnp.ndarray | None = None,
    gdepw_ref: jnp.ndarray | None = None,
    e3t_ref: jnp.ndarray | None = None,
    rho_0: float = _RHO_0_DEFAULT,
    c_sw: float = _C_SW_DEFAULT,
) -> jnp.ndarray:
    """Dispatch SW penetration on ``config.scheme`` (hardened: raises on unknown).

    The two-band path needs ``dz_ref``/``z_half_ref``/``jacobian``; the
    ``rgb_chl`` path needs ``chl``/``dz_live``/``wet_cell``.  Missing inputs
    for the selected scheme raise ``ValueError`` (fail-early, never a silent
    fallback to the other scheme).
    """
    if config.scheme in ("jerlov_2band", "nemo_qsr_2bd"):
        if dz_ref is None or z_half_ref is None or jacobian is None:
            raise ValueError(
                "jerlov_2band SW penetration requires dz_ref, z_half_ref, jacobian"
            )
        return shortwave_penetration_tendency(
            sw_down, dz_ref, z_half_ref, jacobian, config, rho_0, c_sw
        )
    if config.scheme in ("rgb_chl", "nemo_qsr_rgb"):
        if chl is None:
            raise ValueError("rgb_chl SW penetration requires a chlorophyll field (chl=)")
        if dz_live is None or wet_cell is None:
            raise ValueError("rgb_chl SW penetration requires dz_live and wet_cell")
        return shortwave_penetration_rgb_tendency(
            sw_down, chl, dz_live, wet_cell, config, rho_0, c_sw,
            gdepw_bottom_live=gdepw_bottom_live,
            gdepw_ref=gdepw_ref,
            e3t_ref=e3t_ref,
        )
    if config.scheme == "sweeney_2band":
        if chl is None:
            raise ValueError("sweeney_2band SW penetration requires a chlorophyll field (chl=)")
        if dz_live is None or wet_cell is None:
            raise ValueError("sweeney_2band SW penetration requires dz_live and wet_cell")
        return shortwave_penetration_sweeney_tendency(
            sw_down, chl, dz_live, wet_cell, rho_0, c_sw
        )
    raise ValueError(
        f"unknown shortwave penetration scheme {config.scheme!r} "
        f"(expected one of {SHORTWAVE_PENETRATION_SCHEMES})"
    )


def _nemo_qsr_extinction_level(
    z_half_ref: jnp.ndarray,
    dz_ref: jnp.ndarray,
    *,
    attenuation_m: jnp.ndarray,
    fraction: jnp.ndarray,
    rho0_csw: jnp.ndarray,
    time_step_s: float,
) -> jnp.ndarray:
    """NEMO ``qsr_ext_lev`` for a 1-D reference ladder.

    This is the executed ``key_vco_1d3d`` branch at ``traqsr.F90:1182-1192``.
    The LOG is initialization-only; on the scalar-math GYRE grid its cutoff is
    levels 2/17 for the IR/visible bands, far from a branch tie.
    """
    sr = nemo_source_round
    dtype = dz_ref.dtype
    zprec = jnp.asarray(10.0e-15, dtype=dtype)
    qmax = jnp.asarray(1000.0, dtype=dtype)
    dt = jnp.asarray(time_step_s, dtype=dtype)
    denominator = sr(sr(dt * qmax) * fraction)
    zcoef = sr(sr(zprec * rho0_csw) / denominator)
    zhext = sr((-attenuation_m) * jnp.log(sr(zcoef * dz_ref)))
    depth_next = -z_half_ref[1:]
    indices = jnp.arange(1, dz_ref.shape[-1] + 1, dtype=jnp.int32)
    return jnp.min(jnp.where(depth_next >= zhext, indices, dz_ref.shape[-1]))


def _nemo_qsr_2bd_tendency(
    sw_down: jnp.ndarray,
    z_half_ref: jnp.ndarray,
    dz_ref: jnp.ndarray,
    stretch: jnp.ndarray,
    config: ShortwavePenetrationConfig,
    rho_0: float,
    c_sw: float,
) -> jnp.ndarray:
    """Literal NEMO RK3 ``qsr_2BD`` source statements.

    Associations follow executed ``traqsr.f90:615-645``.  Every source
    operation is materialized with the same shared IEEE identity used by the
    EOS literal chain.  Unlike the generic Jerlov kernel, NEMO stops at the
    ``qsr_ext_lev`` cutoff rather than depositing the negligible remainder in
    the physical bottom cell.
    """
    if config.nemo_time_step_s is None:
        raise ValueError("nemo_qsr_2bd requires nemo_time_step_s for qsr_ext_lev")
    sr = nemo_source_round
    dtype = sw_down.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    params = JERLOV_TYPES[config.water_type]
    rn_abs = jnp.asarray(params.R, dtype=dtype)
    rn_si0 = jnp.asarray(params.zeta1, dtype=dtype)
    rn_si1 = jnp.asarray(params.zeta2, dtype=dtype)
    rho0_csw = sr(jnp.asarray(rho_0, dtype=dtype) * jnp.asarray(c_sw, dtype=dtype))
    r1_rho0_csw = sr(one / rho0_csw)
    r1_si0 = sr(one / rn_si0)
    r1_si1 = sr(one / rn_si1)
    visible_fraction = sr(one - rn_abs)
    zz0 = sr(rn_abs * r1_rho0_csw)
    zz1 = sr(visible_fraction * r1_rho0_csw)

    # gdepw(Kmm) = gdepw_1d * (1+r3t), then the source forms
    # ``-gdepw*r1_si*``.  ``z_half_ref`` is the signed legoESM spelling.
    depth = sr((-z_half_ref) * stretch[..., jnp.newaxis])
    arg0 = sr((-depth) * r1_si0)
    arg1 = sr((-depth) * r1_si1)
    exp0 = precision_exp(arg0)
    exp1 = precision_exp(arg1)
    both = sr(sr(zz0 * exp0) + sr(zz1 * exp1))
    visible = sr(zz1 * exp1)
    nk0 = _nemo_qsr_extinction_level(
        z_half_ref,
        dz_ref,
        attenuation_m=rn_si0,
        fraction=rn_abs,
        rho0_csw=rho0_csw,
        time_step_s=config.nemo_time_step_s,
    )
    nkv = _nemo_qsr_extinction_level(
        z_half_ref,
        dz_ref,
        attenuation_m=rn_si1,
        fraction=visible_fraction,
        rho0_csw=rho0_csw,
        time_step_s=config.nemo_time_step_s,
    )
    interface = jnp.arange(z_half_ref.shape[-1], dtype=jnp.int32)
    attenuation = jnp.where(
        interface == 0,
        r1_rho0_csw,
        jnp.where(interface <= nk0, both, jnp.where(interface <= nkv, visible, zero)),
    )
    absorbed = sr(attenuation[..., :-1] - attenuation[..., 1:])
    dz_live = sr(dz_ref * stretch[..., jnp.newaxis])
    numerator = sr(sw_down[..., jnp.newaxis] * absorbed)
    tendency = sr(numerator / jnp.where(dz_live > zero, dz_live, one))
    level = jnp.arange(dz_ref.shape[-1], dtype=jnp.int32)
    return jnp.where((level < nkv) & (dz_live > zero), tendency, zero)


def shortwave_penetration_tendency(
    sw_down: jnp.ndarray,
    z_coord_dz_ref: jnp.ndarray,
    z_coord_z_half_ref: jnp.ndarray,
    jacobian: jnp.ndarray,
    config: ShortwavePenetrationConfig = ShortwavePenetrationConfig(),
    rho_0: float = _RHO_0_DEFAULT,
    c_sw: float = _C_SW_DEFAULT,
    z_half_stretch: jnp.ndarray | None = None,
    dz_live: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute 3D temperature tendency from subsurface SW absorption.

    Parameters
    ----------
    sw_down : array, shape (...,)
        Downwelling shortwave at the sea surface [W/m²].
    z_coord_dz_ref : array, shape (nlev,)
        Reference layer thicknesses [m].
    z_coord_z_half_ref : array, shape (nlev+1,)
        Reference interface depths [m] (negative, z_half_ref[0]=0).
    jacobian : array, shape (...,)
        Dynamic z-star Jacobian (eta + H) / H.
    config : ShortwavePenetrationConfig
    rho_0 : float
        Reference seawater density [kg/m³].
    c_sw : float
        Specific heat of seawater [J/(kg·K)].
    z_half_stretch : array, shape (..., 1) or (...,) or None
        NEMO ``key_qco`` z* stretch factor ``(1 + r3t)`` (``eos.nemo_r3t_stretch``)
        applied to BOTH the interface depths and the layer thickness before
        the absorption profile is evaluated — i.e. NEMO's LIVE
        ``gdepw(Kmm) = gdepw_0*(1+r3t)`` (``domzgr_substitute.h90:139``,
        ``domqco.F90:160``), consumed by ``qsr_2BD`` at
        ``traqsr.F90:665-712`` (``zatt(k+1) = [rn_abs*exp(-gdepw(k+1,Kmm)*
        r1_si0) + (1-rn_abs)*exp(-gdepw(k+1,Kmm)*r1_si1)]*r1_rho0_rcp``).
        ``None`` (default) keeps the STATIC reference ladder — BIT-IDENTICAL
        to the prior behaviour, so non-bridged recipes (no live free-surface
        stretch available) are unaffected. Measured on the DINO RUN_GDB
        kt=57601 twin (#1226 ``tra_sbc_tem_piece_decompose.py`` Part 2b): the
        live ladder shrinks the all-levels pointwise-|rel| err_norm median
        2.022e-05 -> 4.979e-07 (~40x, below the c_p-truncation floor).
    dz_live : array, shape (..., nlev) or None
        Live (z*/partial-cell) layer thickness [m], zero below the seabed
        (``vertical.compute_layer_thickness``).  When given, the profile is
        evaluated at the live interface depths, cells with ``dz_live = 0``
        receive nothing, and the light reaching the seabed is deposited in
        the deepest WET cell (same face masking as the rgb_chl/sweeney
        kernels).  Without it, the reference ladder is used and the remainder
        goes to array level ``nlev-1``, which on partial cells is below the
        seabed.  ``dz_ref``/``z_half_ref``/``jacobian`` are then unused.

    Returns
    -------
    array, shape (..., nlev)
        Temperature tendency dT/dt [K/s] from SW absorption.
    """
    if config.scheme not in ("jerlov_2band", "nemo_qsr_2bd"):
        raise ValueError(
            "shortwave_penetration_tendency is the two-band Jerlov kernel but got "
            f"scheme={config.scheme!r}; call apply_shortwave_penetration(...) to "
            "dispatch the rgb_chl scheme (needs chl/dz_live/wet_cell)."
        )
    if config.scheme == "nemo_qsr_2bd":
        stretch = (
            jnp.ones_like(jacobian)
            if z_half_stretch is None
            else z_half_stretch
        )
        return _nemo_qsr_2bd_tendency(
            sw_down,
            z_coord_z_half_ref,
            z_coord_dz_ref,
            stretch,
            config,
            rho_0,
            c_sw,
        )
    params = JERLOV_TYPES[config.water_type]
    R = params.R
    zeta1 = params.zeta1
    zeta2 = params.zeta2

    if dz_live is not None:
        if z_half_stretch is not None:
            raise ValueError("pass either dz_live or z_half_stretch, not both")
        dz_live = jnp.asarray(dz_live)
        z_face = -jnp.concatenate(
            [jnp.zeros_like(dz_live[..., :1]), jnp.cumsum(dz_live, axis=-1)],
            axis=-1)                                           # (..., nlev+1), <= 0
        I_face = R * precision_exp(z_face / zeta1) + (1.0 - R) * precision_exp(z_face / zeta2)
        wet = jnp.asarray(dz_live > 0.0, dtype=dz_live.dtype)
        return _absorbed_tendency_from_faces(
            I_face, jnp.asarray(sw_down, dtype=dz_live.dtype), wet, dz_live,
            rho_0, c_sw)

    # Interface depths (negative), shape (nlev+1,) for the STATIC reference
    # ladder, or (..., nlev+1) once a per-column live stretch is applied.
    # Uses reference z (not dynamic z*J) for the absorption profile UNLESS
    # z_half_stretch is given (see the z_half_stretch docstring above).
    # Error is O(eta/H) ~ O(1e-4), negligible vs Jerlov parameter
    # uncertainty.  Standard practice in MOM6, NEMO, and POP.
    if z_half_stretch is None:
        z_half = z_coord_z_half_ref
    else:
        z_half = z_coord_z_half_ref * z_half_stretch[..., jnp.newaxis]

    # SW flux at each interface: I(z) = Q_sw * [R*exp(z/zeta1) + (1-R)*exp(z/zeta2)]
    # z_half[..., 0] = 0 (surface), z_half[..., -1] = -H_max (bottom)
    I_half = (R * precision_exp(z_half / zeta1)
              + (1.0 - R) * precision_exp(z_half / zeta2))
    # Shape: (nlev+1,) static, or (..., nlev+1) once per-column stretched.

    # Fraction absorbed in each layer = I_half[k] - I_half[k+1] (last axis:
    # the level axis in both the static (nlev+1,) and stretched (..., nlev+1)
    # cases, so index the LAST axis explicitly rather than the bare [:-1]/
    # [1:] this used before the stretched (batched) shape was introduced).
    # Without correction, frac_absorbed sums to 1 - I_half[-1] (the
    # remainder reaches the bathymetric bottom and is "lost" from the
    # column heat budget).  For deep open ocean (H >> zeta2 = 23 m)
    # the leakage is negligible, but for shelf seas / lakes (H ≈ 50 m,
    # I_half[-1] ≈ 0.06) the loss is non-trivial.  Add the leaked
    # fraction to the bottom layer so the column always absorbs the
    # full surface SW (boundary condition: total absorption at the
    # bottom; backscatter from the seafloor is neglected).
    frac_absorbed = I_half[..., :-1] - I_half[..., 1:]  # (..., nlev)
    frac_absorbed = frac_absorbed.at[..., -1].add(I_half[..., -1])

    # Actual layer thickness. When z_half_stretch is given, the SAME stretch
    # multiplies the reference thickness (NEMO's single live e3t(:,:,:,Kmm) =
    # e3t_0*(1+r3t), domzgr_substitute.h90:139 — the identical factor used
    # for z_half above, not a second independent quantity) instead of the
    # dynamic jacobian; jacobian keeps its existing (non-live-ladder) role
    # for callers that pass z_half_stretch=None.
    if z_half_stretch is None:
        dz_actual = z_coord_dz_ref * jacobian[..., jnp.newaxis]  # (..., nlev)
    else:
        dz_actual = z_coord_dz_ref * z_half_stretch[..., jnp.newaxis]  # (..., nlev)

    # Temperature tendency: dT/dt = Q_sw * frac / (rho_0 * c_sw * dz).
    # Dry / land cells have ``jacobian = 0`` → ``dz_actual = 0`` so the
    # division would produce Inf/NaN that downstream summation cannot
    # mask out (``NaN * 0 = NaN`` in IEEE).  Use a safe denominator and
    # gate the output by ``dz_actual > 0`` so dry columns contribute
    # exactly zero heating and gradients stay clean.
    dz_safe = jnp.where(dz_actual > 0.0, dz_actual, 1.0)
    dT_dt_raw = (
        sw_down[..., jnp.newaxis] * frac_absorbed / (rho_0 * c_sw * dz_safe)
    )
    return jnp.where(dz_actual > 0.0, dT_dt_raw, 0.0)


# --- top_layer_absorbed_fraction evaluation column (numerics, not physics) ---
# Thickness of the second layer of the two-layer probe column [m]; deep
# enough that every band is fully absorbed before the bottom.
_TOP_FRACTION_DEEP_LAYER_M = 1.0e4


def top_cell_surface_heat(q_net, sw_down, h, *, scheme="auto",
                          water_type="II", skin_fraction=None, chl=None):
    """Heat [W/m2] that an external ``OceanSurfaceForcing`` puts into the TOP
    cell of the column with live layer thicknesses ``h`` [m] (..., nlev; 0 below
    the seabed and on land): the column cores' split of
    ``q_net`` and ``sw_down`` (``_bc_external_surface_forcing``,
    ``mpas_physics``) for their ``surface_forcing.shortwave_scheme``.  All of
    ``q_net`` except the penetrating light that passes below the cell.  Read by
    the sea-ice lead heat budget (``lead_freeze_source="nemo_qlead"``).
    """
    if sw_down is None:
        return q_net
    dz = jnp.asarray(h)
    dz_top = dz[..., 0]
    wet = jnp.asarray(dz > 0.0, dtype=dz.dtype)
    unit = jnp.ones_like(dz_top)
    if scheme == "auto" and chl is not None:
        penetrating = 1.0
        tend = shortwave_penetration_rgb_tendency(
            unit, chl, dz, wet, config=ShortwavePenetrationConfig(scheme="rgb_chl"),
            rho_0=1.0, c_sw=1.0)
    elif scheme in ("auto", "jerlov_2band"):
        cfg = (ShortwavePenetrationConfig() if scheme == "auto"
               else ShortwavePenetrationConfig(water_type=water_type))
        if scheme == "auto" or skin_fraction is None:
            penetrating = JERLOV_PENETRATING_FRACTION
        else:
            penetrating = 1.0 - float(skin_fraction)
        tend = shortwave_penetration_tendency(
            unit, None, None, None, cfg, rho_0=1.0, c_sw=1.0, dz_live=dz)
    elif scheme == "sweeney_2band":
        penetrating = SWEENEY_VISIBLE_FRACTION
        tend = shortwave_penetration_sweeney_tendency(unit, chl, dz, wet, 1.0, 1.0)
    elif scheme == "ohlmann_2003":
        penetrating = 1.0
        tend = shortwave_penetration_ohlmann_tendency(unit, chl, dz, wet, 1.0, 1.0)
    else:
        raise ValueError(
            f"Unknown shortwave penetration scheme {scheme!r} for the top cell's heat")
    below = 1.0 - tend[..., 0] * dz_top
    heat = q_net - penetrating * sw_down * jnp.where(dz_top > 0.0, below, 0.0)
    return heat.astype(jnp.result_type(q_net))


def top_layer_absorbed_fraction(dz_top, chl_surface=None,
                                config: ShortwavePenetrationConfig | None = None):
    """Fraction of the net surface shortwave absorbed in the TOP ocean layer
    (NEMO ``fraqsr_1lev`` / ``frq_m``), from the same optics the ocean uses:
    the RGB-chlorophyll kernel when ``chl_surface`` is given, else ``config``
    (default two-band Jerlov).  Evaluated on a two-layer column
    ``[dz_top, 1e4 m]`` with unit sw and unit rho*c, so the returned value is
    dimensionless and independent of the model's full ladder.  Consumers:
    the sea-ice lead heat budget (NEMO icesbc zqld adds ``(1-A)*qsr*frq_m``).
    """
    dz_top = jnp.asarray(dz_top, dtype=jnp.float64)
    deep = _TOP_FRACTION_DEEP_LAYER_M
    if chl_surface is not None:
        chl = jnp.asarray(chl_surface, dtype=jnp.float64)
        shape = jnp.broadcast_shapes(chl.shape, dz_top.shape)
        dz_live = jnp.stack([jnp.broadcast_to(dz_top, shape),
                             jnp.full(shape, deep)], axis=-1)
        wet = jnp.ones(shape + (2,))
        frac_per_m = shortwave_penetration_rgb_tendency(
            jnp.ones(shape), jnp.broadcast_to(chl, shape), dz_live, wet,
            config=(config if config is not None
                    else ShortwavePenetrationConfig(scheme="rgb_chl")),
            rho_0=1.0, c_sw=1.0)
        return frac_per_m[..., 0] * dz_live[..., 0]
    cfg = config if config is not None else ShortwavePenetrationConfig()
    dz0 = float(jnp.asarray(dz_top).ravel()[0])  # ponytail: uniform top cell
    dz_ref = jnp.asarray([dz0, deep])
    z_half = jnp.asarray([0.0, -dz0, -dz0 - deep])
    tend = shortwave_penetration_tendency(
        jnp.ones(jnp.asarray(dz_top).shape), dz_ref, z_half,
        jnp.ones(jnp.asarray(dz_top).shape), config=cfg, rho_0=1.0, c_sw=1.0)
    return tend[..., 0] * dz0
