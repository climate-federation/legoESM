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
  the pressure distance to the surface and on the cloud water path above the level
  (:2048-2089);
* turns the flux divergence into heating rates with the moist heat capacity of the
  layer, ``1 / (m (c_d + (c_v - c_d) q_v))`` (:1950, :2231-2234; ICON's call site passes
  the constant-VOLUME capacities ``cvd``, ``cvv``, mo_nh_interface_nwp.f90:1911-1912);
* optionally scales the surface shortwave fluxes for slope and horizon shading
  (``islope_rad >= 1``, :1996-2004, :2024-2030, :2253-2257).

This module is the HARD form: ICON's arithmetic and evaluation order, bitwise equal to
the compiled routine on the banked fixtures (``RULES.md`` there) when ``exp`` / ``log`` are
glibc's and XLA runs with ``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``; with
XLA's own functions the last bits of the longwave outputs differ.  Levels run from the
top of the atmosphere (index 0) to the surface (index ``nlev``).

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
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10

from legoesm import constants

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
_CLOUD_PATH_MIN = 1.008e-3       # [kg/m2] clamp of the cloud water path above a level (:2080)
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
    """Column water vapour [..] and the cloud liquid and ice paths above each interface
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


def lw_flux_sensitivity(tqv, clw, cli, p_half, emissivity, T_sfc):
    """``(dlwem_o_dtg [..], dlwflxall_o_dtg [.., nlev+1])``: derivative of the surface
    longwave emission and of the net longwave flux at every interface with respect to the
    surface temperature, W/m2/K (:2066-2085)."""
    logtqv = _log(fmax_gf10(tqv, _TQV_LOG_FLOOR))
    dlwem_o_dtg = emissivity * 4.0 * constants.sigma_sb_icon * (T_sfc * (T_sfc * T_sfc))
    lwfac2 = _LWFAC2_COEF * _exp(-(_LWFAC2_EXPONENT * logtqv))
    moist = tqv > _TQV_MOIST

    def merge(a, b):                               # MERGE(a, b, tqv > 15) in the state's dtype
        return jnp.where(moist, jnp.asarray(a, logtqv.dtype), jnp.asarray(b, logtqv.dtype))
    lwfac1 = (merge(_LWFAC1_MOIST_COEF, _LWFAC1_DRY_COEF)
              * _exp(merge(_LWFAC1_MOIST_EXPONENT, _LWFAC1_DRY_EXPONENT) * logtqv))
    # EXP(-SQRT((p_sfc - p) pscal)); the surface interface is EXP(-SQRT(0)) = 1 exactly, written out
    # because the derivative of SQRT at 0 is infinite
    decay = _exp(-jnp.sqrt((p_half[..., -1:] - p_half[..., :-1]) * _PSCAL))
    decay = jnp.concatenate([decay, jnp.ones_like(decay[..., :1])], axis=-1)
    pfaclw = lwfac1[..., None] + (lwfac2 - lwfac1)[..., None] * decay
    intqctot = fmin_gf10(_CLOUD_PATH_MAX, fmax_gf10(clw + _ICE_PATH_WEIGHT * cli, _CLOUD_PATH_MIN))
    dlwflxclr_o_dtg = -dlwem_o_dtg[..., None] * pfaclw
    return dlwem_o_dtg, dlwflxclr_o_dtg * (1.0 - (_CLOUD_LOG_OFFSET + _log(intqctot)) / _CLOUD_LOG_SCALE)


def slope_factors(sw_trans_sfc, albedo, trsol_dn_sfc_diff, cos_zenith, cos_zenith_slope, shading_mask):
    """``(shading_corr, slopeshade_corr)`` [..]: factors on the surface shortwave fluxes
    for horizon shading alone and for slope plus shading (:1999-2003)."""
    solrad = fmax_gf10(fmax_gf10(sw_trans_sfc / (1.0 - albedo), _SOLRAD_MIN), trsol_dn_sfc_diff)
    angle_ratio = fmin_gf10(cos_zenith_slope / fmax_gf10(cos_zenith, _COS_ZENITH_MIN), _ANGLE_RATIO_MAX)
    direct = solrad - trsol_dn_sfc_diff
    shading_corr = (trsol_dn_sfc_diff + direct * shading_mask) / solrad
    slopeshade_corr = (trsol_dn_sfc_diff + direct * angle_ratio * shading_mask) / solrad
    return shading_corr, slopeshade_corr


def icon_radheat(air_mass, qv, toa_insolation, sw_transmissivity, lw_net_flux, *, c_dry, c_vapor, nh_corr,
                 islope_rad, emissivity=None, T_sfc=None, T_sfc_rad=None, qc=None, qi=None, p_half=None,
                 lw_up_sfc_rad=None, trsol_up_toa=None, trsol_up_sfc=None, trsol_nir_sfc=None,
                 trsol_vis_sfc=None, trsol_par_sfc=None, trsol_dn_sfc_diff=None, trsol_clr_sfc=None,
                 albedo=None, cos_zenith=None, cos_zenith_slope=None, shading_mask=None) -> IconRadheatOutput:
    """ICON ``radheat``, hard form.  ICON's dummy argument in brackets.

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
    """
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
                sw_transmissivity[..., -1], albedo, trsol_dn_sfc_diff, cos_zenith, cos_zenith_slope, shading_mask)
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
        dlwem_o_dtg, dlwflxall_o_dtg = lw_flux_sensitivity(tqv, clw, cli, p_half, emissivity, T_sfc)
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
