"""ICON NWP ``radheat``: radiative fluxes and heating rates at every fast-physics step.

ORACLE.  ICON release-2026.10-public (7de853356c), ``src/atm_phy_schemes/mo_radiation.f90``
``radheat`` (:1726-2293), compiled with gfortran 10.2 ``-O0 -ffp-contract=off``
(``.physics-validator/icon_oracle/nwp_radheat_zenith``).  Line numbers below are in that file.

WHAT IT DOES.  The radiation solver runs every ``dt_rad`` and stores the net shortwave
flux divided by the top-of-atmosphere insolation of that call (a transmissivity) and
the net longwave flux.  ``radheat`` runs every step in between and

* multiplies the stored shortwave transmissivities by the CURRENT insolation (:1971);
* corrects the stored longwave net flux for the change of surface temperature since
  the radiation call, with a flux derivative that depends on column water vapour, on
  the pressure distance to the surface and on the cloud water path below the level
  (:2048-2089);
* turns the flux divergence into heating rates with the moist heat capacity of the
  layer, ``1 / (m (c_d + (c_v - c_d) q_v))`` (:1950, :2231-2234; ICON's call site passes
  the constant-VOLUME capacities ``cvd``, ``cvv``, mo_nh_interface_nwp.f90:1911-1912);
* optionally scales the surface shortwave fluxes for slope and horizon shading
  (``islope_rad >= 1``, :1996-2004, :2024-2030, :2253-2257).

HARD LIMIT.  With ``IconRadheatConfig(**ICON_RADHEAT_HARD_LIMIT)`` this is ICON's
arithmetic and evaluation order, bitwise equal to the compiled routine on the banked
fixtures (``RULES.md`` there) when ``exp`` / ``log`` are glibc's and XLA runs with
``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``; with XLA's own functions
the last bits of the longwave outputs differ.  Levels run from the
top of the atmosphere (index 0) to the surface (index ``nlev``).

KNOWN DIFFERENCES at the default (RULE 5: the smooth form is kept, the gap is recorded).
ICON's limiters and its regime switch are hard; here they are C1 in a band of relative width
0.01 and exact outside it.

* ``limiter_rel_width``: ``MAX(0.1, q, diffuse)`` and ``MIN(10, slope / MAX(1e-5, cos_zenith))``
  of the slope factors, ``LOG(MAX(1, tqv))`` and the cloud-path clamp ``MIN(0.30119,
  MAX(1.008e-3, .))`` of the longwave correction.  Largest changes in the banked columns:
  4.3e-3 W/m2 of net longwave flux and 4.0e-5 K/day, all at ``MAX(1, tqv)``; no banked column
  lies in the band of the slope factors or of the cloud-path clamp.  In the synthetic columns
  placed inside each band: 1.6e-3 W/m2 of longwave flux, 0.15 % of the slope-corrected shortwave
  (1.5 of 1056 W/m2, at the cap of 10), 0.07 % of the shading-only one.  The direct beam
  ``MAX(0.1, q) - diffuse`` is smoothed one-sided: where ICON has none (an overcast column) both
  factors stay exactly 1, and a beam below 1 % of the total loses at most 0.15 % of the total, or
  0.30 % where the diffuse part is also within 1 % of the floor 0.1 (both maxima act).  The slope factor
  multiplies that loss by up to 9, on a slope facing a low sun: at most -1.3 % of the surface
  shortwave, or -2.6 % near the floor.
* ``comparison_rel_width``: ``tqv > 15`` kg/m2, a step from 15 to 15.303.  The two regimes are
  blended as results because their coefficients and exponents are far apart but their products
  differ by 0.02 % at 15.  Largest changes in the banked columns: 8.1e-3 W/m2 at the top of the
  atmosphere and 2.7e-3 K/day.

No budget is broken: the column heating still equals the flux difference (to rounding), the smooth
limiters never cross their bounds (unshaded factor 1, shading-only factor in [0, 1],
longwave correction between 0 and the emission change), and equal surface temperatures return the
stored flux unchanged.  ``IconRadheatConfig(**ICON_RADHEAT_HARD_LIMIT)`` recovers ICON.
The per-column table is ``tests/atmosphere/icon_radheat_smooth_gaps.json``.

NOT PORTED.  The per-tile surface fluxes ``pflxsfcsw_t`` / ``pflxsfclw_t`` (:2093-2218,
tile albedo, tile surface temperature, tile index lists): surface-tile fluxes come from
the repository's surface code (user decision 2026-12-23, "no land model, only the
atmosphere"); no output of this kernel depends on that block.  ``jcs``/``jce``: the
kernel computes every column it is given.

HAZARD H1 (ICON).  Without the non-hydrostatic correction (``nh_corr=False``) ICON never
assigns the longwave flux, so its longwave outputs are uninitialised memory; the port
returns ``None`` for them and for everything else ICON does not write.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10, if_
from legoesm.core.smooth import max_rel, min_rel, positive_part_rel, step_rel, validate_smoothing_width

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON NWP radheat (release-2026.10): every-step shortwave and longwave fluxes and heating "
        "rates from the transmissivities and the net longwave flux of the last radiation call, the "
        "current insolation and the change of surface temperature since that call."
    ),
    "inputs": {
        "air_mass": "kg/m^2 (moist air per layer)", "qv/qc/qi": "kg/kg", "toa_insolation": "W/m^2",
        "sw_transmissivity": "1 (net shortwave flux / insolation, interfaces)",
        "lw_net_flux/lw_up_sfc_rad": "W/m^2", "c_dry/c_vapor": "J/kg/K", "T_sfc/T_sfc_rad": "K",
        "emissivity/albedo/trsol_*": "1", "p_half": "Pa",
        "cos_zenith/cos_zenith_slope/shading_mask": "1",
    },
    "outputs": {"dT_dt_sw/dT_dt_lw": "K/s", "sw_*/lw_*": "W/m^2"},
    "sign_convention": (
        "Level 0 = model top, interface nlev = surface. Net fluxes are positive DOWNWARD, so a layer "
        "warms by (net flux at its top - net flux at its bottom) / (m c). lw_up_sfc and sw_up_* are "
        "positive upward. A surface warmer than at the radiation call lowers the net (downward) "
        "longwave flux."
    ),
    # sum over layers of m c dT/dt = net flux at the top - net flux at the surface, both spectra
    "conserves": ["energy"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c src/atm_phy_schemes/mo_radiation.f90 radheat (:1726-2293)",
    "idealized_test": (
        "tests/atmosphere/test_icon_radheat_zenith_oracle.py: bitwise vs the compiled oracle at the "
        "hard limit; tests/atmosphere/test_icon_radheat_zenith_smooth.py: RULE 5 stored gaps, "
        "check_grads, column energy closure, unchanged longwave flux when T_sfc = T_sfc_rad."
    ),
}

__param_spec__ = {
    "IconRadheatConfig": {
        "scheme_key": "atm.radiation.IconRadheatConfig",
        "params": {},
        "excluded": {
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote S5)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote S5)",
        },
    },
}

_exp = jnp.exp   # hooks: the oracle comparison swaps in glibc exp / log (XLA's are not glibc's)
_log = jnp.log

# --- longwave correction for a changed surface temperature (mo_radiation.f90:1900, :2066-2085) ---
_PSCAL = 1.0 / 4000.0            # [1/Pa] pressure scale of the correction (:1900)
_TQV_LOG_FLOOR = 1.0             # [kg/m2] floor of the column water vapour inside LOG (:2066)
_LWFAC2_COEF = 0.92              # [-] (:2069)
_LWFAC2_EXPONENT = 0.07          # [-] lwfac2 = 0.92 tqv**(-0.07)
_TQV_MOIST = 15.0                # [kg/m2] regime switch of lwfac1 (:2070-2071), strict ``>``
_LWFAC1_MOIST_COEF = 1.677       # [-] tqv > 15
_LWFAC1_MOIST_EXPONENT = -0.72
_LWFAC1_DRY_COEF = 0.4388        # [-] tqv <= 15
_LWFAC1_DRY_EXPONENT = -0.225
_CLOUD_PATH_MIN = 1.008e-3       # [kg/m2] clamp of the cloud water path below a level (:2080)
_CLOUD_PATH_MAX = 0.30119        # [kg/m2]
_ICE_PATH_WEIGHT = 0.2           # [-] weight of the ice path in that sum
_CLOUD_LOG_OFFSET = 6.9          # [-] (:2085)
_CLOUD_LOG_SCALE = 5.7           # [-]
# --- slope and horizon-shading factors (mo_radiation.f90:1999-2000) ---
_SOLRAD_MIN = 0.1                # [-] floor of the downward surface transmissivity
_COS_ZENITH_MIN = 1.0e-5         # [-] floor of cos(zenith) in the slope ratio
_ANGLE_RATIO_MAX = 10.0          # [-] cap of cos(zenith on the slope) / cos(zenith)

_NH_CORR_INPUTS = ("emissivity", "T_sfc", "T_sfc_rad", "qc", "qi", "p_half", "lw_up_sfc_rad", "trsol_up_toa",
                   "trsol_up_sfc", "trsol_nir_sfc", "trsol_vis_sfc", "trsol_par_sfc", "trsol_dn_sfc_diff")
_SLOPE_INPUTS = ("albedo", "cos_zenith", "cos_zenith_slope", "shading_mask")


class IconRadheatConfig(NamedTuple):
    """RULE 5 widths (field names of the other ICON ports); 0 = ICON."""

    limiter_rel_width: float = 0.01      # MAX / MIN: C1 band |a - b| < width (|a| + |b|) / 2
    comparison_rel_width: float = 0.01   # tqv > 15: C1 step over 15 < tqv < 15 + width (tqv + 15)


ICON_RADHEAT_HARD_LIMIT = {"limiter_rel_width": 0.0, "comparison_rel_width": 0.0}


def validate_config(cfg: IconRadheatConfig) -> None:
    for k in IconRadheatConfig._fields:
        validate_smoothing_width(f"IconRadheatConfig.{k}", getattr(cfg, k))
    if cfg.limiter_rel_width >= 2.0:     # a wider band contains the |a| cusp at a = 0
        raise ValueError(f"IconRadheatConfig.limiter_rel_width must be < 2, got {cfg.limiter_rel_width!r}")


def _max(a, b, width):
    """C1 MAX; at width 0 gfortran 10.2's (operand order read from the object file, RULES.md T6)."""
    return fmax_gf10(a, b) if width == 0 else max_rel(a, b, width)


def _min(a, b, width):
    return fmin_gf10(a, b) if width == 0 else min_rel(a, b, width)


def _max_from_below(a, b, width):
    """C1 MAX that is exactly ``b`` for ``a <= b`` (:func:`_max` is above both operands there): ``b`` plus a
    one-sided positive part of ``a - b``, exactly ``a`` above the same band; width 0 as in :func:`_max`."""
    if width == 0:
        return fmax_gf10(a, b)
    d, scale = a - b, 0.5 * (jnp.abs(a) + jnp.abs(b))
    return jnp.where(d >= width * scale, a, b + positive_part_rel(d, scale, width))


class IconRadheatOutput(NamedTuple):
    """Outputs of :func:`icon_radheat` (ICON dummy argument in brackets); ``None`` = ICON
    does not write the field in this configuration.  Fluxes in W/m2, net = downward."""

    dT_dt_sw: jnp.ndarray                 # [.., nlev] K/s   shortwave heating rate [pdtdtradsw]
    dT_dt_lw: jnp.ndarray | None          # [.., nlev] K/s   longwave heating rate [pdtdtradlw]
    sw_net: jnp.ndarray                   # [.., nlev+1]     net shortwave flux at interfaces [swflxall]
    sw_net_sfc: jnp.ndarray               # [..]             [pflxsfcsw]
    sw_net_toa: jnp.ndarray               # [..]             [pflxtoasw]
    lw_net_sfc: jnp.ndarray | None        # [..]             [pflxsfclw]
    lw_net_toa: jnp.ndarray | None        # [..]             [pflxtoalw]
    lw_up_sfc: jnp.ndarray | None         # [..]             upward longwave at the surface [lwflx_up_sfc]
    sw_up_toa: jnp.ndarray | None         # [..]             [swflx_up_toa]
    sw_up_sfc: jnp.ndarray | None         # [..]             [swflx_up_sfc]
    sw_dn_sfc_diff: jnp.ndarray | None    # [..]             diffuse downward [swflx_dn_sfc_diff]
    sw_nir_sfc: jnp.ndarray | None        # [..]             near-infrared downward [swflx_nir_sfc]
    sw_vis_sfc: jnp.ndarray | None        # [..]             visible downward [swflx_vis_sfc]
    sw_par_sfc: jnp.ndarray | None        # [..]             photosynthetically active downward [swflx_par_sfc]
    sw_clr_sfc: jnp.ndarray | None        # [..]             clear-sky net [swflx_clr_sfc]
    sw_net_sfc_os: jnp.ndarray | None     # [..]             net, horizon shading [pflxsfcsw_os]
    sw_net_sfc_tan_os: jnp.ndarray | None  # [..]            net, slope and shading [pflxsfcsw_tan_os]
    sw_up_sfc_os: jnp.ndarray | None      # [..]             [swflx_up_sfc_os]
    sw_up_sfc_tan_os: jnp.ndarray | None  # [..]             [swflx_up_sfc_tan_os]
    sw_par_sfc_tan_os: jnp.ndarray | None  # [..]            [swflx_par_sfc_tan_os]


def column_paths(qv, qc, qi, p_half):
    """Column water vapour [..] and the cloud liquid and ice paths below each interface
    [.., nlev+1] (kg/m2) in ICON's order (:2048-2063): layer by layer from the surface
    upward, each layer ``q * ((p_below - p_above) / grav)``."""
    dpresg = (p_half[..., 1:] - p_half[..., :-1]) / constants.g_icon

    def layer(carry, x):
        tqv, clw, cli = carry
        q, c, i, d = x
        carry = (tqv + q * d, clw + c * d, cli + i * d)
        return carry, carry[1:]

    zero = jnp.zeros(p_half.shape[:-1], jnp.result_type(qv, qc, qi, p_half))
    xs = tuple(jnp.moveaxis(a, -1, 0) for a in (qv, qc, qi, dpresg))
    (tqv, _, _), paths = jax.lax.scan(layer, (zero, zero, zero), xs, reverse=True)
    clw, cli = (jnp.concatenate([jnp.moveaxis(a, 0, -1), zero[..., None]], axis=-1) for a in paths)
    return tqv, clw, cli


def lw_flux_sensitivity(tqv, clw, cli, p_half, emissivity, T_sfc, config=IconRadheatConfig()):
    """``(dlwem_o_dtg [..], dlwflxall_o_dtg [.., nlev+1])``: derivative of the surface
    longwave emission and of the net longwave flux at every interface with respect to the
    surface temperature, W/m2/K (:2066-2085)."""
    w = config.limiter_rel_width
    logtqv = _log(_max(tqv, _TQV_LOG_FLOOR, w))
    dlwem_o_dtg = emissivity * 4.0 * constants.sigma_sb_icon * (T_sfc * (T_sfc * T_sfc))
    lwfac2 = _LWFAC2_COEF * _exp(-(_LWFAC2_EXPONENT * logtqv))
    # MERGE(c1, c2, tqv > 15) * EXP(MERGE(e1, e2, tqv > 15) * logtqv): at 15 the two products agree to
    # 2e-4 relative, the coefficients and exponents are far apart, so the products are blended
    moist = (tqv > _TQV_MOIST if config.comparison_rel_width == 0 else
             step_rel(tqv - _TQV_MOIST, tqv + _TQV_MOIST, config.comparison_rel_width))
    lwfac1 = if_(moist, _LWFAC1_MOIST_COEF * _exp(_LWFAC1_MOIST_EXPONENT * logtqv),
                 _LWFAC1_DRY_COEF * _exp(_LWFAC1_DRY_EXPONENT * logtqv))
    # EXP(-SQRT((p_sfc - p) pscal)); the surface interface is EXP(-SQRT(0)) = 1 exactly, written out
    # because the derivative of SQRT at 0 is infinite
    decay = _exp(-jnp.sqrt((p_half[..., -1:] - p_half[..., :-1]) * _PSCAL))
    decay = jnp.concatenate([decay, jnp.ones_like(decay[..., :1])], axis=-1)
    pfaclw = lwfac1[..., None] + (lwfac2 - lwfac1)[..., None] * decay
    intqctot = _min(_CLOUD_PATH_MAX, _max(clw + _ICE_PATH_WEIGHT * cli, _CLOUD_PATH_MIN, w), w)
    dlwflxclr_o_dtg = -dlwem_o_dtg[..., None] * pfaclw
    return dlwem_o_dtg, dlwflxclr_o_dtg * (1.0 - (_CLOUD_LOG_OFFSET + _log(intqctot)) / _CLOUD_LOG_SCALE)


def slope_factors(sw_trans_sfc, albedo, trsol_dn_sfc_diff, cos_zenith, cos_zenith_slope, shading_mask,
                  config=IconRadheatConfig()):
    """``(shading_corr, slopeshade_corr)`` [..]: factors on the surface shortwave fluxes
    for horizon shading alone and for slope plus shading (:1999-2003)."""
    w = config.limiter_rel_width
    # one-sided: where ICON has no direct beam (solrad = diffuse, overcast) there is none here either; the two-sided
    # C1 MAX would create one of 0.25 %, and angle_ratio multiplies it by up to 10
    solrad = _max_from_below(_max_from_below(sw_trans_sfc / (1.0 - albedo), _SOLRAD_MIN, w), trsol_dn_sfc_diff, w)
    angle_ratio = _min(cos_zenith_slope / _max(cos_zenith, _COS_ZENITH_MIN, w), _ANGLE_RATIO_MAX, w)
    direct = solrad - trsol_dn_sfc_diff
    shading_corr = (trsol_dn_sfc_diff + direct * shading_mask) / solrad
    slopeshade_corr = (trsol_dn_sfc_diff + direct * angle_ratio * shading_mask) / solrad
    return shading_corr, slopeshade_corr


def icon_radheat(air_mass, qv, toa_insolation, sw_transmissivity, lw_net_flux, *, c_dry, c_vapor, nh_corr,
                 islope_rad, emissivity=None, T_sfc=None, T_sfc_rad=None, qc=None, qi=None, p_half=None,
                 lw_up_sfc_rad=None, trsol_up_toa=None, trsol_up_sfc=None, trsol_nir_sfc=None,
                 trsol_vis_sfc=None, trsol_par_sfc=None, trsol_dn_sfc_diff=None, trsol_clr_sfc=None,
                 albedo=None, cos_zenith=None, cos_zenith_slope=None, shading_mask=None,
                 config: IconRadheatConfig = IconRadheatConfig()) -> IconRadheatOutput:
    """ICON ``radheat``.  ICON's dummy argument in brackets; ``config`` (static) holds the
    smoothing widths.

    air_mass [pmair] kg/m2 and qv [pqv] kg/kg, shape [.., nlev]; toa_insolation [pi0] W/m2
    [..]; sw_transmissivity [ptrmsw] and lw_net_flux [pflxlw] (W/m2) at the last radiation
    call, [.., nlev+1].  ``c_dry`` [pcd], ``c_vapor`` [pcv]: specific heats of dry air and
    vapour, J/kg/K (ICON passes cvd, cvv).  Static switches: ``nh_corr`` [opt_nh_corr],
    ``islope_rad`` (mo_radiation_config; ICON's tests ``>= 1`` / ``> 0``).

    Needed with ``nh_corr``: emissivity [pemiss], T_sfc [ptsfc] now and T_sfc_rad
    [ptsfctrad] at the radiation call (K), qc [pqc], qi [pqi] (kg/kg), p_half [ppres_ifc]
    (Pa), lw_up_sfc_rad [lwflx_up_sfc_rs] (W/m2) and the surface/TOA transmissivities
    trsol_* of the last radiation call; trsol_clr_sfc only for ``sw_clr_sfc``.  Needed in
    addition with ``islope_rad >= 1``: albedo, cos_zenith [cosmu0], cos_zenith_slope
    [cosmu0_slp], shading_mask.

    Every layer must have a positive mass and pressure thickness, as in ICON (:1950 divides by
    the mass); in a layer without thickness the pressure derivative of the longwave flux is infinite.
    """
    validate_config(config)
    if islope_rad not in (0, 1, 2, 3):
        raise ValueError(f"icon_radheat: islope_rad must be 0, 1, 2 or 3, got {islope_rad!r}")
    given = dict(emissivity=emissivity, T_sfc=T_sfc, T_sfc_rad=T_sfc_rad, qc=qc, qi=qi, p_half=p_half,
                 lw_up_sfc_rad=lw_up_sfc_rad, trsol_up_toa=trsol_up_toa, trsol_up_sfc=trsol_up_sfc,
                 trsol_nir_sfc=trsol_nir_sfc, trsol_vis_sfc=trsol_vis_sfc, trsol_par_sfc=trsol_par_sfc,
                 trsol_dn_sfc_diff=trsol_dn_sfc_diff, albedo=albedo, cos_zenith=cos_zenith,
                 cos_zenith_slope=cos_zenith_slope, shading_mask=shading_mask)
    needed = (_NH_CORR_INPUTS + (_SLOPE_INPUTS if islope_rad >= 1 else ())) if nh_corr else ()
    missing = [k for k in needed if given[k] is None]
    if missing:
        raise ValueError(f"icon_radheat: nh_corr={nh_corr}, islope_rad={islope_rad} needs {missing}")

    zconv = 1.0 / (air_mass * (c_dry + (c_vapor - c_dry) * qv))                    # :1950
    zflxsw = sw_transmissivity * toa_insolation[..., None]                         # :1971
    sw_sfc = zflxsw[..., -1]
    out = dict.fromkeys(IconRadheatOutput._fields)
    shading_corr = slopeshade_corr = 1.0                                           # :1959-1960
    zflxlw = None
    if nh_corr:
        if islope_rad >= 1:
            shading_corr, slopeshade_corr = slope_factors(
                sw_transmissivity[..., -1], albedo, trsol_dn_sfc_diff, cos_zenith, cos_zenith_slope, shading_mask,
                config)
        out.update(sw_up_toa=toa_insolation * trsol_up_toa, sw_up_sfc=toa_insolation * trsol_up_sfc,   # :2012-2017
                   sw_dn_sfc_diff=toa_insolation * trsol_dn_sfc_diff,
                   sw_nir_sfc=toa_insolation * trsol_nir_sfc, sw_vis_sfc=toa_insolation * trsol_vis_sfc,
                   sw_par_sfc=toa_insolation * trsol_par_sfc)
        if islope_rad > 0:                                                         # :2026-2028
            out.update(sw_up_sfc_os=toa_insolation * trsol_up_sfc * shading_corr,
                       sw_up_sfc_tan_os=toa_insolation * trsol_up_sfc * slopeshade_corr,
                       sw_par_sfc_tan_os=toa_insolation * trsol_par_sfc * slopeshade_corr)
        if trsol_clr_sfc is not None:                                              # :2038
            out["sw_clr_sfc"] = toa_insolation * trsol_clr_sfc
        tqv, clw, cli = column_paths(qv, qc, qi, p_half)
        dlwem_o_dtg, dlwflxall_o_dtg = lw_flux_sensitivity(tqv, clw, cli, p_half, emissivity, T_sfc, config)
        dtsfc = T_sfc - T_sfc_rad
        out["lw_up_sfc"] = lw_up_sfc_rad + dlwem_o_dtg * dtsfc                     # :2068
        zflxlw = lw_net_flux + dlwflxall_o_dtg * dtsfc[..., None]                  # :2087
        out.update(dT_dt_lw=(zflxlw[..., :-1] - zflxlw[..., 1:]) * zconv,          # :2233
                   lw_net_sfc=zflxlw[..., -1], lw_net_toa=zflxlw[..., 0])          # :2265, :2285
    out.update(dT_dt_sw=(zflxsw[..., :-1] - zflxsw[..., 1:]) * zconv,              # :2231
               sw_net=zflxsw, sw_net_sfc=sw_sfc, sw_net_toa=zflxsw[..., 0])        # :1981, :2246, :2277
    if islope_rad > 0:                                                             # :2255-2256
        out.update(sw_net_sfc_os=shading_corr * sw_sfc, sw_net_sfc_tan_os=slopeshade_corr * sw_sfc)
    return IconRadheatOutput(**out)
