"""ICON-AES radiation host layer around RTE+RRTMGP: inputs of the library, outputs from its fluxes.

Port of ICON release-2026.10-public (7de853356c) ``src/atm_phy_rte_rrtmgp``:
``mo_rte_rrtmgp_radiation.f90`` (half-level temperature), ``mo_cloud_gas_profiles.f90`` (gas
volume mixing ratios, 0/1 cloud mask), ``mo_rte_rrtmgp_interface.f90`` (pressure and temperature
limits, cloud paths, particle radii, cloud inhomogeneity, band albedo, solar irradiance per band,
heating) and ``mo_fluxes_icon.f90`` (top / surface fluxes, visible / PAR / near-infrared split).
The radiative transfer itself (gas optics, cloud optics, ``rte_lw``, ``rte_sw``) is the library and is
NOT here; nothing in the model calls this module yet.

One function per ICON routine, under ICON's name.  :func:`icon_aes_radiation_inputs` and
:func:`icon_aes_radiation_outputs` chain them in ICON's order (``rte_rrtmgp_radiation`` and
``rte_rrtmgp_interface_onBlock``).  ``init_gas_profiles`` has no function: its table is
:class:`IconAesRadHostConfig` plus ``_MMR2VMR`` and ``_TANH_VPP``; ICON's tracer indices become named
arrays (vote V23).  Not ported: ``snow_profiles`` (no caller in ICON), the aerosol schemes and the
ozone regridding (plain inputs), column chunking.

Arrays are ``(ncol, nlev)``, level 0 = model top; emissivity and albedo handed to the library are
``(band, ncol)`` as in ICON (vote V27); level arguments are 0-based.  Upward and downward fluxes are both
positive; heating is flux convergence, positive = the layer gains energy.

Facts of the ICON code kept as they are (RULES.md "Findings"): the inhomogeneity factors scale the
SHORTWAVE cloud paths only; both particle radii come from the unscaled paths; the surface temperature
goes to the longwave gas optics unclamped; the PAR fractions sit on band indices 9-11, one band lower
in the RRTMGP band order than in the RRTMG order they were written for.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_switches import as_weight, fmax_gf10, fmin_gf10

# --- gases, in the order of mo_cloud_gas_profiles.f90:77-133 ---
GASES = ("h2o", "co2", "ch4", "o2", "o3", "n2o", "cfc11", "cfc12")
_MOLAR_MASS = {**constants.M_gas_ecrad, "h2o": constants.M_h2o_icon, "o2": constants.M_o2_icon}
_MMR2VMR = {gas: constants.M_air_ecrad / _MOLAR_MASS[gas] for gas in GASES}
_TANH_VPP = {"ch4": (1.25e-01, 683.0, -1.43), "n2o": (1.20e-02, 1395.0, -1.43)}   # [1, Pa, 1] :72-73
# irad_* values ICON accepts (mo_aes_rad_config.f90 eval_aes_rad_config): 0 none, 1 tracer, 2 constant,
# 3 scenario, 4/5/6 ozone field on model levels, 12/13 = 2/3 times the tanh profile
_IRAD_ALLOWED = {"h2o": (0, 1), "co2": (0, 1, 2, 3), "ch4": (0, 2, 3, 12, 13), "o2": (0, 2),
                 "o3": (0, 1, 4, 5, 6), "n2o": (0, 2, 3, 12, 13), "cfc11": (0, 2, 3), "cfc12": (0, 2, 3)}
_IRAD_TANH = 12

# --- limits of the library inputs (mo_rte_rrtmgp_interface.f90:853-880) ---
_PLEV_MIN_PA, _PLEV_MAX_PA = 0.0, 1.0e6
_MU0_MIN, _MU0_MAX = 1.0e-10, 1.0

# --- clouds (interface:1801-1842) ---
_CCWMIN = 1.0e-7                         # path threshold [kg/m^2]
_G_PER_KG = 1000.0
_UM_PER_M = 1.0e6
_ZKAP_CONT, _ZKAP_MRTM = 1.143, 1.077    # Martin et al. (1994) breadth parameters
# ICON's constant 1e6 droplet_scale (3e-9 / (4 pi rhoh2o))**(1/3), folded by the compiler (rule H5)
_DROPLET_PREFACTOR = 1.0e6 * 1.0e2 * (3.0e-9 / (4.0 * math.pi * constants.rho_water)) ** (1.0 / 3.0)
_THIRD = 1.0 / 3.0
_RD_O_CPD = constants.R_d_icon / constants.c_pd
_P0REF = constants.p0ref_icon            # 1e5 Pa (interface:1908)

# --- spectral ranges (mo_fluxes_icon.f90:51, :67-69) ---
_NIR_VIS_BOUNDARY = 14500.0              # [1/cm]
_PAR_FRACTION = {8: 0.533725, 9: 1.0, 10: 0.550164}      # 0-based band index
_MIN_SW_BANDS = 11
# mo_radiation_solar_data.f90:66-69, the one solar table ICON reads (isolrad = 2): mean 1850-1873 of the CMIP6
# irradiance [W/m^2] at 1 AU, in RRTMG band order (the caller rotates it by one band to RRTMGP order, divides
# by the squared sun-earth distance and passes the result as ``ssi_radt``; vote V39)
SSI_CMIP6_PICONTROL = (12.02503, 20.24537, 23.69633, 22.42093, 55.91312, 103.5685, 24.46918, 346.3545,
                       217.1642, 344.9984, 127.7391, 45.95287, 2.957935, 13.2384)

# --- elementwise hooks the oracle compare swaps for glibc's ---
_pow, _log, _tanh, _atan2 = jnp.power, jnp.log, jnp.tanh, jnp.arctan2


class IconAesRadHostConfig(NamedTuple):
    """ICON namelist values read by the host layer; defaults = ICON's."""
    # --- gas sources (mo_aes_rad_config.f90:149-178) ---
    irad_h2o: int = 1
    irad_co2: int = 2
    irad_ch4: int = 2
    irad_o2: int = 2
    irad_o3: int = 0
    irad_n2o: int = 2
    irad_cfc11: int = 2
    irad_cfc12: int = 2
    vmr_co2: float = 348.0e-06               # [mol/mol]
    vmr_ch4: float = 1650.0e-09
    vmr_o2: float = 0.20946
    vmr_n2o: float = 306.0e-09
    vmr_cfc11: float = 214.5e-12
    vmr_cfc12: float = 371.1e-12
    frad_h2o: float = 1.0                    # factor on the concentration in radiation [1]
    frad_co2: float = 1.0
    frad_ch4: float = 1.0
    frad_o2: float = 1.0
    frad_o3: float = 1.0
    frad_n2o: float = 1.0
    frad_cfc11: float = 1.0
    frad_cfc12: float = 1.0
    # --- clouds (mo_aes_cov_config.f90:58, mo_aes_cop_config.f90:90-97) ---
    cqx: float = 1.0e-8                      # cloud mask threshold on qc + qi [kg/kg]
    cinhomi: float = 0.80                    # ice inhomogeneity factor [1]
    cinhoml_cfl: float = 0.40                # liquid, cumuliform over land [1]
    cinhoml_cfo: float = 0.40                # liquid, cumuliform over ocean [1]
    cinhoml_sf: float = 0.80                 # liquid, stratiform limit [1]
    cinhoml_del1: float = 2.0                # width of the stability blend [K]
    cinhoml_del2: float = 20.0               # centre of the stability blend [K]


class IconAesSpectral(NamedTuple):
    """What the host reads from the library's tables (static host values)."""
    sw_band_lims_wvn: np.ndarray             # (2, nbndsw) [1/cm]
    sw_band2gpt: np.ndarray                  # (2, nbndsw) first / last g-point, 1-based
    sw_solar_source: np.ndarray              # (ngptsw,) default solar source [W/m^2]
    nbndlw: int
    press_min: float                         # longwave gas table limits [Pa], [K]
    press_max: float
    temp_min: float
    temp_max: float
    lw_radius_limits: tuple                  # (liquid min, liquid max, ice min, ice max) [micron]
    sw_radius_limits: tuple


class IconAesCloudInputs(NamedTuple):
    """Cloud optics inputs of one spectral range."""
    zlwp: jax.Array                          # [g/m^2]
    ziwp: jax.Array
    re_drop: jax.Array                       # [micron]
    re_cryst: jax.Array


class IconAesRadInputs(NamedTuple):
    """Everything ICON hands to the library, plus the host's own diagnostics."""
    vmr: dict                                # gas -> (ncol, nlev) [mol/mol]
    play: jax.Array                          # [Pa]
    plev: jax.Array
    tlay: jax.Array                          # [K]
    tlev: jax.Array
    tsfc: jax.Array
    lw_sfc_emis: jax.Array                   # (nbndlw, ncol)
    lw_cloud: IconAesCloudInputs
    sw_cloud: IconAesCloudInputs
    mu0: jax.Array
    toa_flux: jax.Array                      # (ncol, ngptsw) [W/m^2]
    albdir: jax.Array                        # (nbndsw, ncol)
    albdif: jax.Array
    cinhoml: jax.Array                       # liquid inhomogeneity factor [1]
    lts: jax.Array | None                    # lower tropospheric stability [K]; None without the blend


# ------------------------------------------------------------------ mo_rte_rrtmgp_radiation.f90
def calculate_temperature_pressure(p_half, p_full, T_full, T_sfc):
    """radiation:314-382.  Returns ``(p_sfc, T_half)``: interior half levels pressure-weighted between the
    two layers, the top extrapolated, the lowest = the surface temperature."""
    ph, p0, p1 = p_half[:, 1:-1], p_full[:, :-1], p_full[:, 1:]
    inner = (T_full[:, :-1] * p0 * (p1 - ph) + T_full[:, 1:] * p1 * (ph - p0)) / (ph * (p1 - p0))
    top = T_full[:, 0] - p_full[:, 0] * (T_full[:, 0] - inner[:, 0]) / (p_full[:, 0] - p_half[:, 1])
    return p_half[:, -1], jnp.concatenate([top[:, None], inner, T_sfc[:, None]], axis=1)


# ------------------------------------------------------------------ mo_cloud_gas_profiles.f90
def tanh_profile(pressure, vpp, gas_profile):
    """gas_profiles:448-468: ``gas_profile`` (surface value) decreasing with height as a tanh of ln p."""
    zx_p = 1.0 + vpp[0]
    zx_m = 1.0 - vpp[0]
    return (1.0 - (zx_m / zx_p) * _tanh(_log(pressure / vpp[1]) / vpp[2])) * gas_profile * zx_p * 0.5


def gas_profiles(cfg: IconAesRadHostConfig, p_full, qv, *, q_co2=None, q_o3=None, o3_vmr=None, ghg_vmr=None):
    """gas_profiles:141-332: volume mixing ratio [mol/mol] of the eight gases, ``{gas: (ncol, nlev)}``.

    ``q_*`` tracer mass fractions [kg/kg] (``irad = 1``), ``o3_vmr`` ozone on model levels (``irad_o3``
    4, 5, 6), ``ghg_vmr`` ``{gas: value}`` of the greenhouse-gas scenario (``irad`` 3, 13)."""
    tracer = {"h2o": qv, "co2": q_co2, "o3": q_o3}
    out = {}
    for gas in GASES:
        irad = getattr(cfg, f"irad_{gas}")
        if irad not in _IRAD_ALLOWED[gas]:
            raise ValueError(f"IconAesRadHostConfig.irad_{gas} must be one of {_IRAD_ALLOWED[gas]}, got {irad!r}")
        if irad == 0:
            vmr = jnp.zeros_like(p_full)
        elif irad == 1:
            vmr = _given(tracer[gas], f"irad_{gas} = 1 needs the {gas} tracer") * _MMR2VMR[gas]
        elif irad in (4, 5, 6):
            vmr = _given(o3_vmr, f"irad_{gas} = {irad} needs o3_vmr")
        else:
            value = (getattr(cfg, f"vmr_{gas}") if irad in (2, _IRAD_TANH)
                     else _given((ghg_vmr or {}).get(gas), f"irad_{gas} = {irad} needs ghg_vmr['{gas}']"))
            vmr = jnp.full_like(p_full, value)
            if irad >= _IRAD_TANH:
                vmr = tanh_profile(p_full, _TANH_VPP[gas], vmr)
        out[gas] = fmax_gf10(0.0, vmr * getattr(cfg, f"frad_{gas}"))
    return out


def _given(x, message):
    if x is None:
        raise ValueError(f"ICON radiation host: {message}")
    return x


def cloud_profiles(cfg: IconAesRadHostConfig, qc, qi, m_air, k_cloudy: int):
    """gas_profiles:334-408: cloud liquid and ice mass per layer [kg/m^2], ``(xm_liq, xm_ice)``: all or
    nothing per cell (``qc + qi >= cqx``), none above level ``k_cloudy`` (ICON ``jks_cloudy - 1``)."""
    if cfg.irad_h2o == 0:
        return jnp.zeros_like(qc), jnp.zeros_like(qi)
    frad = cfg.frad_h2o
    xrad = 0.0 if frad == 0.0 else 1.0
    xc_frc = xrad * as_weight(qc + qi >= cfg.cqx, qc.dtype)
    allowed = np.arange(qc.shape[1]) >= k_cloudy
    return tuple(jnp.where(allowed, xc_frc * fmax_gf10(0.0, q * m_air * frad), 0.0) for q in (qc, qi))


# ------------------------------------------------------------------ mo_rte_rrtmgp_interface.f90
def clamp_pressure(src, low, high):
    """interface:517-546: ``low <= p <= high``, the limits offset by one machine epsilon per level."""
    n = src.shape[1]
    eps = float(jnp.finfo(src.dtype).eps)
    j = np.arange(n)
    tgt_min = jnp.asarray(low + j * eps, src.dtype)
    tgt_max = jnp.asarray(high - (n - 1 - j) * eps, src.dtype)
    return fmin_gf10(tgt_max, fmax_gf10(src, tgt_min))


def clamp_temperature(src, low, high):
    """interface:555-563."""
    return fmin_gf10(fmax_gf10(src, low), high)


def limit_cos_zenith(cos_zenith):
    """interface:880: ``mu0`` for ``rte_sw`` (never 0: the night flux is removed in the source)."""
    return fmax_gf10(_MU0_MIN, fmin_gf10(cos_zenith, _MU0_MAX))


def band_albedo(alb_vis, alb_nir, frc_vis):
    """interface:900-910: ``(band, ncol)`` albedo, visible and near-infrared mixed by band overlap."""
    frc = jnp.asarray(frc_vis, alb_vis.dtype)[:, None]
    return alb_vis * frc + alb_nir * (1.0 - frc)


def solar_source(spectral: IconAesSpectral, ssi_radt, cos_zenith):
    """interface:1138-1174: incident flux ``(ncol, ngpt)`` [W/m^2]: the library's default source rescaled to
    the band irradiance ``ssi_radt`` (RRTMGP band order), exactly 0 where the sun is below the horizon."""
    band = _band_of_gpoint(spectral.sw_band2gpt)
    ssrc_bnd = np.zeros(spectral.sw_band2gpt.shape[1])
    for gpt, b in enumerate(band):
        ssrc_bnd[b] += spectral.sw_solar_source[gpt]
    scale_gpt = (jnp.asarray(ssi_radt) / jnp.asarray(ssrc_bnd, cos_zenith.dtype))[band]
    toa = jnp.asarray(spectral.sw_solar_source, cos_zenith.dtype)
    return toa * scale_gpt * as_weight(cos_zenith > 0.0, cos_zenith.dtype)[:, None]


def _band_of_gpoint(band2gpt):
    """0-based band index of every g-point (bands cover the g-points in order)."""
    first, last = np.asarray(band2gpt, int)
    band = np.repeat(np.arange(first.size), last - first + 1)
    if not np.array_equal(np.concatenate([np.arange(a, b + 1) for a, b in zip(first, last)]),
                          np.arange(1, band.size + 1)):
        raise ValueError(f"g-point limits of the bands are not contiguous: {band2gpt!r}")
    return band


def reorient_3d_wrt2(field):
    """interface:1734-1757: levels reversed (aerosol optics arrive bottom-up)."""
    return field[:, ::-1, :]


def rearrange_bands2rrtmgp(field):
    """interface:1761-1791: shortwave bands from ICON's RRTMG order to RRTMGP's (last band first)."""
    return jnp.roll(field, 1, axis=2)


def prepare_cloud_mass_for_optics(xm_liq, xm_ice):
    """interface:1795-1808: cloud paths ``(zlwp, ziwp)`` [g/m^2], 0 up to the threshold 1e-7 kg/m^2."""
    return tuple(jnp.where(xm > _CCWMIN, xm * _G_PER_KG, 0.0) for xm in (xm_liq, xm_ice))


def prepare_cloud_particle_size_for_optics(radius_limits, zlwp, ziwp, cdnc, reff_ice, dz, land, glacier):
    """interface:1812-1859: ``(re_drop, re_cryst)`` [micron] within the cloud-optics table limits.

    ``radius_limits`` = (liquid min, liquid max, ice min, ice max) [micron]; ``cdnc`` [1/m^3], ``reff_ice``
    [m], ``dz`` [m]; ``land``, ``glacier`` boolean masks.  Cells without cloud get the table minimum."""
    relmin, relmax, reimin, reimax = radius_limits
    if relmax < relmin or reimax < reimin:
        raise ValueError(f"cloud particle minimum size above the maximum size: {radius_limits}")
    re_cryst = jnp.where(ziwp > 0.0, fmax_gf10(fmin_gf10(_UM_PER_M * reff_ice, reimax), reimin), reimin)
    zkap = jnp.where(land & ~glacier, _ZKAP_CONT, _ZKAP_MRTM)[:, None]
    liquid = zlwp > 0.0
    ratio = jnp.where(liquid, zlwp / dz / cdnc, 1.0)             # masked: no 0**(-2/3) in the derivative
    radius = _DROPLET_PREFACTOR * zkap * _pow(ratio, _THIRD)
    re_drop = jnp.where(liquid, fmax_gf10(relmin, fmin_gf10(relmax, radius)), relmin)
    return re_drop, re_cryst


def modify_hydrometeor_conc_by_inhomogeneity(cfg: IconAesRadHostConfig, zlwp, ziwp, T_full, T_sfc, p_full, p_sfc,
                                             land, glacier, k_lts: int):
    """interface:1863-1925: cloud paths times their inhomogeneity factors.

    ``cinhoml`` blends the cumuliform value (land or ocean) to ``cinhoml_sf`` with the lower tropospheric
    stability ``lts`` = potential temperature at level ``k_lts`` (ICON ``cinhoml_jk - 1``, at most the lowest
    layer) minus the surface's.  Returns ``(zlwp, ziwp, cinhoml, lts)``; ``lts`` is ``None`` when the blend
    is off (``cinhoml_sf == cinhoml_cfo``), where ICON leaves it unwritten."""
    cinhoml = jnp.where(land & ~glacier, cfg.cinhoml_cfl, cfg.cinhoml_cfo).astype(T_sfc.dtype)
    lts = None
    if cfg.cinhoml_sf != cfg.cinhoml_cfo:
        k = min(k_lts, T_full.shape[1] - 1)
        lts = (T_full[:, k] * _pow(_P0REF / p_full[:, k], _RD_O_CPD)
               - T_sfc * _pow(_P0REF / p_sfc, _RD_O_CPD))
        cinhoml = cinhoml + (cfg.cinhoml_sf - cinhoml) * (
            1.0 - _atan2(cfg.cinhoml_del1, lts - cfg.cinhoml_del2) / math.pi)
    return zlwp * cinhoml[:, None], ziwp * cfg.cinhomi, cinhoml, lts


def radiative_heating(flux_dn, flux_up):
    """interface:1334-1345: energy gained by each layer [W/m^2], net downward flux in minus out."""
    return (flux_dn[:, :-1] - flux_up[:, :-1]) - (flux_dn[:, 1:] - flux_up[:, 1:])


# ------------------------------------------------------------------ mo_fluxes_icon.f90
def set_fractions(band_lims_wvn):
    """fluxes_icon:46-82: share of every shortwave band in PAR, visible and near infrared,
    ``(frc_par, frc_vis, frc_nir)`` (static host values)."""
    lo, hi = np.asarray(band_lims_wvn, np.float64)
    if lo.size < _MIN_SW_BANDS:
        raise ValueError(f"ICON sets the PAR share of bands 9 to 11; the table has {lo.size} shortwave bands")
    frc_par = np.zeros(lo.size)
    for band, share in _PAR_FRACTION.items():
        frc_par[band] = share
    frc_vis = np.clip((hi - _NIR_VIS_BOUNDARY) / (hi - lo), 0.0, 1.0)
    return frc_par, frc_vis, 1.0 - frc_vis


def reduce_icon(flux_up, flux_dn, *, top_at_1: bool = True):
    """fluxes_icon:112-137: broadband fluxes at the top and at the surface, ``net = down - up``."""
    top, sfc = (0, -1) if top_at_1 else (-1, 0)
    return {"dn_toa": flux_dn[:, top], "up_toa": flux_up[:, top], "nt_toa": flux_dn[:, top] - flux_up[:, top],
            "dn_sfc": flux_dn[:, sfc], "up_sfc": flux_up[:, sfc], "nt_sfc": flux_dn[:, sfc] - flux_up[:, sfc]}


def surface_flux_partition(band_lims_wvn, band2gpt, gpt_up, gpt_dn, gpt_dn_dir):
    """fluxes_icon:140-201 (``reduce_icon``, shortwave all-sky only): surface g-point fluxes ``(ncol, ngpt)``
    split into visible, PAR and near infrared; downward direct, downward diffuse (= total - direct), upward."""
    band = _band_of_gpoint(band2gpt)
    frc_par, frc_vis, frc_nir = set_fractions(band_lims_wvn)
    weights = jnp.asarray(np.stack([frc_vis, frc_par, frc_nir], axis=1)[band], gpt_dn.dtype)      # (ngpt, 3)
    fluxes = jnp.stack([gpt_dn_dir, gpt_dn - gpt_dn_dir, gpt_up])                                  # (3, ncol, ngpt)

    def add(total, gpt):                 # g-point by g-point, ICON's order of summation
        weight, flux = gpt
        return total + weight[:, None, None] * flux, None

    total, _ = jax.lax.scan(add, jnp.zeros((3, 3, gpt_dn.shape[0]), gpt_dn.dtype),
                            (weights, jnp.moveaxis(fluxes, 2, 0)))
    return {f"{part}_{kind}_sfc": total[i, k] for i, part in enumerate(("vis", "par", "nir"))
            for k, kind in enumerate(("dn_dir", "dn_dff", "up"))}


# ------------------------------------------------------------------ the two halves of the host
def icon_aes_radiation_inputs(cfg: IconAesRadHostConfig, spectral: IconAesSpectral, *, p_half, p_full, T_full, T_sfc,
                              m_air, dz, qv, qc, qi, cdnc, reff_ice, land, glacier, cos_zenith, alb_vis_dir,
                              alb_nir_dir, alb_vis_dif, alb_nir_dif, emissivity, ssi_radt, k_cloudy: int, k_lts: int,
                              q_co2=None, q_o3=None, o3_vmr=None, ghg_vmr=None) -> IconAesRadInputs:
    """Everything ``rte_rrtmgp_radiation`` / ``_interface_onBlock`` compute before and between the library calls.

    ``p_*`` [Pa], ``T_*`` [K], ``m_air`` layer air mass [kg/m^2], ``dz`` [m], ``q*`` mass fractions [kg/kg],
    ``cdnc`` [1/m^3], ``reff_ice`` [m], ``ssi_radt`` band irradiance at the actual sun distance [W/m^2]."""
    p_sfc, T_half = calculate_temperature_pressure(p_half, p_full, T_full, T_sfc)
    vmr = gas_profiles(cfg, p_full, qv, q_co2=q_co2, q_o3=q_o3, o3_vmr=o3_vmr, ghg_vmr=ghg_vmr)
    zlwp, ziwp = prepare_cloud_mass_for_optics(*cloud_profiles(cfg, qc, qi, m_air, k_cloudy))
    _, frc_vis, _ = set_fractions(spectral.sw_band_lims_wvn)

    def radii(limits):
        return prepare_cloud_particle_size_for_optics(limits, zlwp, ziwp, cdnc, reff_ice, dz, land, glacier)

    lw_cloud = IconAesCloudInputs(zlwp, ziwp, *radii(spectral.lw_radius_limits))
    sw_radii = radii(spectral.sw_radius_limits)          # before the paths are scaled
    sw_zlwp, sw_ziwp, cinhoml, lts = modify_hydrometeor_conc_by_inhomogeneity(
        cfg, zlwp, ziwp, T_full, T_sfc, p_full, p_sfc, land, glacier, k_lts)
    return IconAesRadInputs(
        vmr=vmr, play=clamp_pressure(p_full, spectral.press_min, spectral.press_max),
        plev=clamp_pressure(p_half, _PLEV_MIN_PA, _PLEV_MAX_PA),
        tlay=clamp_temperature(T_full, spectral.temp_min, spectral.temp_max),
        tlev=clamp_temperature(T_half, spectral.temp_min, spectral.temp_max), tsfc=T_sfc,
        lw_sfc_emis=jnp.broadcast_to(emissivity, (spectral.nbndlw, *emissivity.shape)),
        lw_cloud=lw_cloud, sw_cloud=IconAesCloudInputs(sw_zlwp, sw_ziwp, *sw_radii),
        mu0=limit_cos_zenith(cos_zenith), toa_flux=solar_source(spectral, ssi_radt, cos_zenith),
        albdir=band_albedo(alb_vis_dir, alb_nir_dir, frc_vis), albdif=band_albedo(alb_vis_dif, alb_nir_dif, frc_vis),
        cinhoml=cinhoml, lts=lts)


def icon_aes_radiation_outputs(spectral: IconAesSpectral, *, lw_up, lw_dn, sw_up, sw_dn, sw_gpt_up_sfc, sw_gpt_dn_sfc,
                               sw_gpt_dn_dir_sfc, lw_clear=None, sw_clear=None) -> dict:
    """The host's fields from the library's fluxes [W/m^2], under ICON's names.

    All-sky broadband fluxes ``(ncol, nlev + 1)``, all-sky shortwave g-point fluxes at the surface ``(ncol,
    ngpt)``; ``lw_clear`` / ``sw_clear`` = clear-sky ``(up, down)`` or ``None``, and then their fields are
    absent (ICON leaves them unwritten)."""
    out = {f"lw_{k}": v for k, v in reduce_icon(lw_up, lw_dn).items()}
    out |= {f"sw_{k}": v for k, v in reduce_icon(sw_up, sw_dn).items()}
    for band, clear in (("lw", lw_clear), ("sw", sw_clear)):
        if clear is not None:
            out |= {f"{band}_{k}_clr": v for k, v in reduce_icon(*clear).items()}
    out |= surface_flux_partition(spectral.sw_band_lims_wvn, spectral.sw_band2gpt, sw_gpt_up_sfc, sw_gpt_dn_sfc,
                                  sw_gpt_dn_dir_sfc)
    q_rlw, q_rsw = radiative_heating(lw_dn, lw_up), radiative_heating(sw_dn, sw_up)
    return out | {"q_rlw": q_rlw, "q_rsw": q_rsw, "q_rad": q_rlw + q_rsw}
