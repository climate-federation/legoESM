"""ICON 2026.10 NWP slow-physics interface arithmetic (convection, SSO, cloud cover).

ORACLE.  ICON release-2026.10-public 7de853356c, the lines ICON's *interface* routines
apply around three schemes that are converted elsewhere in this package:

* ``mo_nwp_conv_interface.f90`` (``nwp_convection``): the inputs of ``cumastrn``
  (:284-347) and the post-processing of its output (:654-814);
* ``mo_nwp_gw_interface.f90`` (``nwp_gwdrag``): the height-dependent limit of the SSO
  wind tendencies (:117-129) and its application (:180-205);
* ``mo_nwp_cldcov_interface.f90`` (``nwp_cldcov``, ``nwp_cldcov_sanity_check``): the
  reset above ``kstart_moist`` (:229-240) and the total-water sanity check (:512-571);
* ``mo_util_phys.f90`` ``nwp_con_gust`` (:140-154), called at conv :787.

Every function is ICON's arithmetic in ICON's evaluation order (the HARD form) and
matches the compiled oracle bitwise in fp64 on the banked fixtures
(``.physics-validator/icon_oracle/nwp_slowphys_interface_postproc``, RULES.md there).
Standalone kernels: nothing is wired, no scheme selector reads this module.  The
schemes themselves (``cumastrn``, ``sso``, the cloud-cover schemes) are plain inputs.

Arrays are ``[ncol, nlev]`` with level 0 at the model top; ``w`` has ``nlev + 1`` half
levels.  ``kstart_moist`` and the level-index arrays ``mtop_con``, ``k850``, ``k950``
are 1-based, as in ICON (the repository's ICON convection port also counts from 1; it
does not return ``k850``, which ICON sets in mo_nwp_phy_init.f90:1368-1387).
Tracer tendencies of convection (``ddt_q*``) are density-weighted [kg m-3 s-1], as
``cumastrn`` returns them (``ptenrhoq`` ...).  Temperature tendencies leave
:func:`icon_conv_temperature_tendency` at CONSTANT VOLUME (factor cpd/cvd), ICON's
dynamical-core convention.

MIN / MAX follow gfortran 10.2 at -O0, one ``minsd`` / ``maxsd`` per call site
(``icon_switches.fmin_gf10`` / ``fmax_gf10(p, q)``; ``p`` per site from the oracle's
disassembly, ``banked/minmax_sites.txt``); the order shows on signed zeros and NaN.

Not here, already in the repository: the top-layer factor and the 0.05 m/s2 cap of the
non-orographic drag (gw :255-277) are ``top_layer_factor`` and ``tendency_cap_m_s2`` of
``gravity_wave_drag/ifs_wms.py::wms_drag``; the oracle comparison proves that on the
same fixtures.

KNOWN DIFFERENCES (see RULES.md):
  1. Hard form only (stage B of the conversion).  The switches on model state
     (temperature gates, MIN / MAX clips, the tendency cap, the cloud limiters) are
     ICON's; the smooth differentiable default (CLAUDE.md RULE 5) is the next stage.
  2. Level indices outside 1..nlev are clipped into range in the gather.  ICON reads
     ``temp(mtop_con)`` only where ice is re-partitioned and the wind levels only where
     ``ktype == 1`` (there an index outside the arrays is undefined behaviour in ICON);
     elsewhere the gathered value is not used.
  3. No padding columns: every column is computed (ICON's ``i_startidx..i_endidx``).
  4. ``icon_sso_tendency_limit`` runs on the host (numpy, ``math.exp`` = the C library's
     ``exp`` that gfortran calls): the nominal heights ``vct_a`` are static geometry
     and cannot be a traced value.
  5. ICON's SBM branch (conv :721-757) subtracts the rain, ice and snow latent terms
     with the sign opposite to the cloud-water term; ported as written.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON 2026.10 NWP interface arithmetic around convection (cumastrn inputs, "
        "detrained ice to liquid, rain/snow split, gust), the SSO tendency limit and the "
        "cloud-cover total-water sanity check."
    ),
    "inputs": {
        "w": "m/s (half levels, positive up)", "rho": "kg/m3", "temp": "K", "u": "m/s", "v": "m/s",
        "ddt_qv_adv": "kg/kg/s", "ddt_qv_turb": "kg/kg/s", "ddt_temp_radsw": "K/s",
        "ddt_temp_radlw": "K/s", "ddt_temp_turb": "K/s", "ddt_temp_dyn": "K/s",
        "qv": "kg/kg", "qc": "kg/kg", "qi": "kg/kg", "qhfl_s": "kg/m2/s", "shfl_s": "W/m2",
        "z_dtdt": "K/s", "z_dtdt_sv": "K/s", "ddt_temp_pconv": "K/s",
        "ddt_qv": "kg/m3/s", "ddt_qc": "kg/m3/s", "ddt_qi": "kg/m3/s", "ddt_qr": "kg/m3/s",
        "ddt_qs": "kg/m3/s", "mtop_con": "1-based level", "k850": "1-based level",
        "k950": "1-based level", "ktype": "1 (ICON convection type)", "t_2m": "K",
        "rain_sfc": "kg/m2/s", "snow_sfc": "kg/m2/s", "z_ddspeed": "m/s",
        "lpi_con": "J/kg", "mlpi_con": "J/kg", "lfd_con": "1/km2/day (all three with their running maxima)",
        "ddt_u_sso": "m/s2", "ddt_v_sso": "m/s2", "vct_a": "m (nominal half-level heights)",
        "clc": "1", "qc_tot": "kg/kg", "qi_tot": "kg/kg",
    },
    "outputs": {
        "z_omega_p": "Pa/s", "z_dtdqv": "kg/kg/s", "z_dtdt": "K/s", "z_plitot": "kg/kg",
        "z_qhfl": "kg/m2/s", "z_shfl": "W/m2", "ddt_temp_pconv": "K/s (constant volume)",
        "ddt_qv": "kg/m3/s", "ddt_qc": "kg/m3/s", "ddt_qi": "kg/m3/s", "ddt_qr": "kg/m3/s",
        "ddt_qs": "kg/m3/s", "rain_con_rate": "kg/m2/s", "snow_con_rate": "kg/m2/s",
        "con_gust": "m/s", "lpi_con_max": "J/kg", "mlpi_con_max": "J/kg", "lfd_con_max": "1/km2/day",
        "ssolim": "m/s2", "ddt_u_sso": "m/s2", "ddt_v_sso": "m/s2",
        "clc": "1", "qv_tot": "kg/kg", "qc_tot": "kg/kg", "qi_tot": "kg/kg",
    },
    "sign_convention": (
        "z up, level 0 at the model top; w positive upward, so z_omega_p = -rho g w is positive "
        "downward; surface fluxes qhfl / shfl positive downward (negative = upward, ICON "
        "turbulence convention); tendencies are d/dt of the named quantity."
    ),
    "conserves": ["none"],
    "differentiable": False,
    "reference": (
        "ICON release-2026.10-public 7de853356c: src/atm_phy_nwp/mo_nwp_conv_interface.f90, "
        "mo_nwp_gw_interface.f90, mo_nwp_cldcov_interface.f90, mo_util_phys.f90 (nwp_con_gust); "
        "Bechtold and Bidlot 2009, ECMWF Newsletter 119 (convective gusts)."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_slowphys_interface_oracle.py: every function bitwise against "
        "the compiled ICON oracle on the banked fixtures (columns on both sides of every switch "
        "and on exact ties)."
    ),
}

# --- ICON constants (mo_granules_phys.f90:15-22, mo_physical_constants.f90:130), folded as ICON ---
_GRAV = constants.g_icon                    # grav
_CPD = constants.c_pd                       # cpd
_CVD = _CPD - constants.R_d_icon            # cvd = cpd - rd
_ALV = constants.L_v_icon                   # alv
_ALS = constants.L_s_icon                   # als
_ALF = _ALS - _ALV                          # alf = als - alv
_TMELT = constants.T_freeze                 # tmelt

# --- nwp_convection (mo_nwp_conv_interface.f90) ---
_LFOCVD = _ALF / _CVD                       # :188
_LVOCVD = _ALV / _CVD                       # :189
_LSOCVD = _ALS / _CVD                       # :190
_CPDOCVD = _CPD / _CVD                      # :191
_TICEINI = 256.15                           # :192 [K] no ice initiation above
_QHFL_NO_TURB = -(4.79846 * 1.0e-5)         # :290 [kg/m2/s] inwp_turb = 0 (product of two literals)
_SHFL_NO_TURB = -17.0                       # :291 [W/m2]
_T2M_SNOW_OFFSET_K = 1.5                    # :765
_T2M_SNOW = _TMELT + _T2M_SNOW_OFFSET_K     # :765 (tmelt + 1.5), folded by the compiler
_INWP_GSCP_SBM = 8                          # :721
_KTYPE_PENETRATIVE = 1                      # :776

# --- nwp_con_gust (mo_util_phys.f90:151) ---
_CON_GUST_ALPHA = 0.6

# --- nwp_gwdrag, SSO part (mo_nwp_gw_interface.f90) ---
_SSO_LIMIT = 0.05                           # :124-126 [m/s2]
_SSO_LIMIT_TOP_M = 20000.0                  # :123 [m]
_SSO_LIMIT_DECAY_PER_M = 1.0e-4             # :126 [1/m]
_SSO_TOP_LAYER_FACTOR = 0.125               # :186-187

# --- nwp_cldcov_sanity_check (mo_nwp_cldcov_interface.f90, mo_atm_phy_nwp_config.f90:256) ---
_ZCLDLIM = IconCloudCoverConfig().zcldlim   # [kg/kg] one definition in the repository (vote B7)
_QV_TOT_MIN_FRAC = 0.1                      # :553


class IconConvInputs(NamedTuple):
    """Inputs of ``cumastrn`` under ICON's local names.  ``z_dtdt`` is also ICON's saved copy
    ``z_dtdt_sv`` on the levels ICON writes; ``z_qhfl`` / ``z_shfl`` are the surface slot."""
    z_omega_p: jax.Array    # [Pa/s]
    z_dtdqv: jax.Array      # [kg/kg/s]
    z_dtdt: jax.Array       # [K/s]
    z_plitot: jax.Array     # [kg/kg]
    z_qhfl: jax.Array       # [kg/m2/s], [ncol]
    z_shfl: jax.Array       # [W/m2], [ncol]


class IconConvOutput(NamedTuple):
    ddt_temp_pconv: jax.Array
    ddt_qv: jax.Array
    ddt_qc: jax.Array
    ddt_qi: jax.Array
    ddt_qr: jax.Array
    ddt_qs: jax.Array
    rain_con_rate: jax.Array
    snow_con_rate: jax.Array
    con_gust: jax.Array
    lpi_con_max: jax.Array
    mlpi_con_max: jax.Array
    lfd_con_max: jax.Array


class IconCldcovOutput(NamedTuple):
    clc: jax.Array
    qv_tot: jax.Array
    qc_tot: jax.Array
    qi_tot: jax.Array


def _moist_levels(nlev: int, kstart_moist: int):
    """Levels ``kstart_moist..nlev`` (1-based) as a ``[nlev]`` mask."""
    return jnp.arange(nlev) >= kstart_moist - 1


def _at_level(a, k):
    """``a(jc, k(jc))`` for a 1-based index array; the index is clipped into range."""
    idx = jnp.clip(k - 1, 0, a.shape[1] - 1)
    return jnp.take_along_axis(a, idx[:, None], axis=1)[:, 0]


def icon_conv_interface_inputs(w, rho, ddt_qv_adv, ddt_qv_turb, ddt_temp_radsw, ddt_temp_radlw,
                               ddt_temp_turb, ddt_temp_dyn, qc, qi, qhfl_s, shfl_s, *,
                               kstart_moist: int, inwp_turb: int) -> IconConvInputs:
    """conv :284-347.  ``inwp_turb == 0`` feeds ICON's fixed surface fluxes, every other
    value passes ``qhfl_s`` / ``shfl_s`` through (ICON's ``CASE DEFAULT``).  The four
    profiles are zero above ``kstart_moist``."""
    moist = _moist_levels(rho.shape[1], kstart_moist)
    # vertical velocity in the p-system: z up, w > 0 upward gives omega < 0
    z_omega_p = -0.5 * (w[:, :-1] + w[:, 1:]) * rho * _GRAV
    z_dtdqv = ddt_qv_adv + ddt_qv_turb
    z_dtdt = ddt_temp_radsw + ddt_temp_radlw + ddt_temp_turb + ddt_temp_dyn
    z_plitot = qc + qi
    if inwp_turb == 0:
        z_qhfl = jnp.full_like(qhfl_s, _QHFL_NO_TURB)
        z_shfl = jnp.full_like(shfl_s, _SHFL_NO_TURB)
    else:
        z_qhfl, z_shfl = qhfl_s, shfl_s
    profiles = (jnp.where(moist, x, 0.0) for x in (z_omega_p, z_dtdqv, z_dtdt, z_plitot))
    return IconConvInputs(*profiles, z_qhfl, z_shfl)


def icon_conv_temperature_tendency(z_dtdt, z_dtdt_sv):
    """conv :660-666: convective heating as the change of the accumulated tendency over
    ``cumastrn``, converted from constant pressure to constant volume (x cpd/cvd)."""
    return (z_dtdt - z_dtdt_sv) * _CPDOCVD


def icon_conv_detrained_ice_to_liquid(ddt_temp_pconv, ddt_qc, ddt_qi, temp, rho, mtop_con):
    """conv :676-699: where ice is detrained (tendency > 0) at ``temp > 256.15 K``, the
    fraction ``wfac`` becomes liquid; the melting cools by ``alf/cvd`` per unit mass.
    Returns ``(ddt_temp_pconv, ddt_qc, ddt_qi)``; ``ddt_qc + ddt_qi`` is unchanged up to
    rounding."""
    t_top = _at_level(temp, mtop_con)[:, None]
    gate = (ddt_qi > 0.0) & (temp > _TICEINI)
    wfac = fmax_gf10(0.0, fmin_gf10(0.25 * (temp - _TICEINI), 1.0)
                     + 0.25 * fmin_gf10(t_top - _TICEINI, 0.0))
    return (jnp.where(gate, ddt_temp_pconv - _LFOCVD * wfac * ddt_qi / rho, ddt_temp_pconv),
            jnp.where(gate, ddt_qc + wfac * ddt_qi, ddt_qc),
            jnp.where(gate, (1.0 - wfac) * ddt_qi, ddt_qi))


def icon_conv_sbm_to_vapour(ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr, ddt_qs, rho, *,
                            ldetrain_conv_prec: bool):
    """conv :721-757 (``inwp_gscp == 8``, SBM microphysics): detrained condensate goes to
    vapour with a temperature increment; rain and snow too when ``ldetrain_conv_prec``.
    Signs of the latent terms as in ICON.  Returns
    ``(ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr, ddt_qs)``."""
    zero = jnp.zeros_like(ddt_qc)
    if ldetrain_conv_prec:
        ddt_temp = ddt_temp_pconv - (_LVOCVD * ddt_qc - _LVOCVD * ddt_qr - _LSOCVD * ddt_qi
                                     - _LSOCVD * ddt_qs) / rho
        return ddt_temp, ddt_qv + ddt_qc + ddt_qi + ddt_qr + ddt_qs, zero, zero, zero, zero
    ddt_temp = ddt_temp_pconv - (_LVOCVD * ddt_qc - _LSOCVD * ddt_qi) / rho
    return ddt_temp, ddt_qv + ddt_qc + ddt_qi, zero, zero, ddt_qr, ddt_qs


def icon_conv_rain_snow_split(rain_sfc, snow_sfc, temp, k950, t_2m):
    """conv :761-769: surface convective snow becomes rain by the factor ``convfac`` (no
    snow showers at temperatures where they do not occur).  ``rain_sfc`` / ``snow_sfc``
    are the surface slot of ``cumastrn``'s flux profiles; rain + snow is unchanged up to
    rounding.  Returns ``(rain_con_rate, snow_con_rate)``."""
    convfac = fmin_gf10(1.0, fmax_gf10(_at_level(temp, k950) - _TMELT, 0.0)
                        * fmax_gf10(0.0, t_2m - _T2M_SNOW))
    return rain_sfc + convfac * snow_sfc, (1.0 - convfac) * snow_sfc


def icon_nwp_con_gust(u_850, u_950, v_850, v_950):
    """``mo_util_phys::nwp_con_gust``: 0.6 x the positive part of the 850 hPa minus
    950 hPa wind speed (Bechtold and Bidlot 2009)."""
    return _CON_GUST_ALPHA * fmax_gf10(0.0, jnp.sqrt(u_850 * u_850 + v_850 * v_850)
                                       - jnp.sqrt(u_950 * u_950 + v_950 * v_950))


def icon_conv_gust(u, v, k850, k950, ktype, z_ddspeed):
    """conv :775-791: convective gust where convection is penetrative (``ktype == 1``),
    winds as the mean of level ``k`` and ``k - 1``, scaled by the downdraft speed."""
    def mean(a, k):
        return 0.5 * (_at_level(a, k) + _at_level(a, k - 1))

    gust = (icon_nwp_con_gust(mean(u, k850), mean(u, k950), mean(v, k850), mean(v, k950))
            * fmin_gf10(0.5 * z_ddspeed, 1.0))
    return jnp.where(ktype == _KTYPE_PENETRATIVE, gust, 0.0)


def icon_conv_interface_post(z_dtdt, z_dtdt_sv, ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr,
                             ddt_qs, temp, rho, u, v, mtop_con, k850, k950, ktype, t_2m, rain_sfc,
                             snow_sfc, z_ddspeed, lpi_con, mlpi_con, lfd_con, lpi_con_max,
                             mlpi_con_max, lfd_con_max, *, kstart_moist: int, inwp_gscp: int,
                             ldetrain_conv_prec: bool, lcompute_lpi: bool,
                             lcompute_lfd: bool) -> IconConvOutput:
    """conv :654-814 in ICON's order.  ``ddt_temp_pconv`` and the five tracer tendencies
    are ICON's INOUT fields: above ``kstart_moist`` they are returned as passed in
    (``ddt_qc`` ... hold ``cumastrn``'s output on entry).  ``inwp_gscp == 8`` selects the
    SBM branch (any other value: none); the running maxima are updated when their flag
    is set."""
    moist = _moist_levels(temp.shape[1], kstart_moist)
    dtemp = icon_conv_temperature_tendency(z_dtdt, z_dtdt_sv)
    dtemp, dqc, dqi = icon_conv_detrained_ice_to_liquid(dtemp, ddt_qc, ddt_qi, temp, rho, mtop_con)
    dqv, dqr, dqs = ddt_qv, ddt_qr, ddt_qs
    if inwp_gscp == _INWP_GSCP_SBM:
        dtemp, dqv, dqc, dqi, dqr, dqs = icon_conv_sbm_to_vapour(
            dtemp, dqv, dqc, dqi, dqr, dqs, rho, ldetrain_conv_prec=ldetrain_conv_prec)
    rain, snow = icon_conv_rain_snow_split(rain_sfc, snow_sfc, temp, k950, t_2m)
    gust = icon_conv_gust(u, v, k850, k950, ktype, z_ddspeed)
    if lcompute_lpi:    # :794-802 MAX(stored, new)
        lpi_con_max = fmax_gf10(lpi_con_max, lpi_con)
        mlpi_con_max = fmax_gf10(mlpi_con_max, mlpi_con)
    if lcompute_lfd:    # :804-812
        lfd_con_max = fmax_gf10(lfd_con_max, lfd_con)
    new = (dtemp, dqv, dqc, dqi, dqr, dqs)
    old = (ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr, ddt_qs)
    return IconConvOutput(*(jnp.where(moist, a, b) for a, b in zip(new, old)), rain, snow, gust,
                          lpi_con_max, mlpi_con_max, lfd_con_max)


def icon_sso_tendency_limit(vct_a, nlev: int, nshift_total: int = 0) -> np.ndarray:
    """gw :117-129: limit of the SSO wind tendencies per full level [m/s2], 0.05 up to a
    nominal height of 20 km and decaying with 10 km scale above.  ``vct_a`` are the
    nominal half-level heights [m] of the global grid, ``nshift_total`` the number of
    global levels above a vertically nested domain.  Host function (static geometry)."""
    a = np.asarray(vct_a, dtype=np.float64)
    zf = 0.5 * (a[nshift_total:nshift_total + nlev] + a[nshift_total + 1:nshift_total + nlev + 1])
    return np.array([_SSO_LIMIT if z <= _SSO_LIMIT_TOP_M
                     else _SSO_LIMIT * math.exp(-_SSO_LIMIT_DECAY_PER_M * (z - _SSO_LIMIT_TOP_M))
                     for z in zf.tolist()], dtype=np.float64)


def icon_sso_interface_post(ddt_u_sso, ddt_v_sso, ssolim):
    """gw :180-205: the top-layer tendencies of ``sso`` x 0.125, then every level limited
    to ``|tendency| <= ssolim`` (:func:`icon_sso_tendency_limit`) keeping the sign.
    Returns ``(ddt_u_sso, ddt_v_sso)``."""
    def post(x):
        x = x.at[:, 0].set(_SSO_TOP_LAYER_FACTOR * x[:, 0])
        return jnp.copysign(fmin_gf10(jnp.abs(x), jnp.asarray(ssolim, x.dtype)), x)

    return post(ddt_u_sso), post(ddt_v_sso)


def icon_cldcov_sanity_check(qv, qc, qi, clc, qc_tot, qi_tot) -> IconCldcovOutput:
    """``nwp_cldcov_sanity_check`` (cldcov :512-571) on every level passed in: vapour of
    the diagnosed cloud state from total water, ``qv_tot >= 0.1 qv`` restored from the
    diagnosed condensate in proportion to its phases, clouds below ``zcldlim`` removed
    (their water to vapour, cover 0).  ``qv_tot + qc_tot + qi_tot = qv + qc + qi`` up to
    rounding unless a clip at zero binds."""
    qv_tot = qv + qc + qi - qc_tot - qi_tot
    qv_min = _QV_TOT_MIN_FRAC * qv
    limit = qv_tot < qv_min
    zf_ice = qi_tot / fmax_gf10(qc_tot + qi_tot, _ZCLDLIM)
    qc_lim = fmax_gf10(qc_tot + (qv_tot - qv_min) * (1.0 - zf_ice), 0.0)
    qi_lim = fmax_gf10(qi_tot + (qv_tot - qv_min) * zf_ice, 0.0)
    qc_tot = jnp.where(limit, qc_lim, qc_tot)
    qi_tot = jnp.where(limit, qi_lim, qi_tot)
    qv_tot = jnp.where(limit, qv_min, qv_tot)
    remove = qc_tot + qi_tot < _ZCLDLIM
    return IconCldcovOutput(clc=jnp.where(remove, 0.0, clc),
                            qv_tot=jnp.where(remove, qv_tot + qc_tot + qi_tot, qv_tot),
                            qc_tot=jnp.where(remove, 0.0, qc_tot),
                            qi_tot=jnp.where(remove, 0.0, qi_tot))


def icon_cldcov_interface_post(qv, qc, qi, clc, qc_tot, qi_tot, *,
                               kstart_moist: int) -> IconCldcovOutput:
    """cldcov :229-240 and :434-447: above ``kstart_moist`` the diagnostic cloud is reset
    (``qv_tot = qv``, no condensate, no cover); from ``kstart_moist`` down the sanity
    check runs on the cloud scheme's output ``clc``, ``qc_tot``, ``qi_tot``."""
    moist = _moist_levels(qv.shape[1], kstart_moist)
    out = icon_cldcov_sanity_check(qv, qc, qi, clc, qc_tot, qi_tot)
    return IconCldcovOutput(clc=jnp.where(moist, out.clc, 0.0),
                            qv_tot=jnp.where(moist, out.qv_tot, qv),
                            qc_tot=jnp.where(moist, out.qc_tot, 0.0),
                            qi_tot=jnp.where(moist, out.qi_tot, 0.0))
