"""ICON-AES radiation host layer around RTE+RRTMGP: inputs of the library, outputs from its fluxes.

Port of ICON release-2026.10-public (7de853356c) ``src/atm_phy_rte_rrtmgp``:
``mo_rte_rrtmgp_radiation.f90`` (half-level temperature), ``mo_cloud_gas_profiles.f90`` (gas
volume mixing ratios, 0/1 cloud mask), ``mo_rte_rrtmgp_interface.f90`` (pressure and temperature
limits, cloud paths, particle radii, cloud inhomogeneity, band albedo, solar irradiance per band,
heating) and ``mo_fluxes_icon.f90`` (top / surface fluxes, visible / PAR / near-infrared split).
The radiative transfer itself (gas optics, cloud optics, ``rte_lw``, ``rte_sw``) is the library and is
NOT here; nothing in the model calls this module yet.

One function per ICON routine, under ICON's name.  :func:`icon_aes_radiation_inputs` and
:func:`icon_aes_radiation_outputs` compose them with the data flow of ``rte_rrtmgp_radiation`` and
``rte_rrtmgp_interface_onBlock`` (independent steps are not in ICON's textual order).  ``init_gas_profiles`` has no function: its table is
:class:`IconAesRadHostConfig` plus ``_MMR2VMR`` and ``_TANH_VPP``; ICON's tracer indices become named
arrays (vote V23).  Not ported: ``snow_profiles`` (no caller in ICON), the aerosol schemes and the
ozone regridding (plain inputs), column chunking.

Arrays are ``(ncol, nlev)``, level 0 = model top; emissivity and albedo handed to the library are
``(band, ncol)`` as in ICON (vote V27); level arguments are 0-based.  Upward and downward fluxes are both
positive; heating is flux convergence, positive = the layer gains energy.

Facts of the ICON code kept as they are (RULES.md "Findings"): the inhomogeneity factors scale the
SHORTWAVE cloud paths only; both particle radii come from the unscaled paths; the surface temperature
goes to the longwave gas optics unclamped; the PAR fractions sit on band indices 9-11 of the library's band
order (suspected, not proven, to be one band too low: RULES.md F1).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5): 22 branches on the model state are C1 functions whose bands are set by the
8 width fields of :class:`IconAesRadHostConfig`.  The tests of the droplet radius on a liquid path and on a quotient of
exactly 0 have no width, because both sides give the table minimum there (votes V35, V52).  The one point where the
default is not C1 is a droplet number of exactly 0 where the liquid path goes to 0 (vote V50), see
:func:`prepare_cloud_particle_size_for_optics`.  ``ICON_AES_RAD_HOST_HARD_LIMIT`` (all widths 0) is ICON: bitwise on
the banked fixtures in fp64 with glibc's ``pow`` / ``log`` / ``tanh`` / ``atan2`` and the fixed XLA flags of the test,
except one subnormal input that XLA flushes to 0.  With XLA's own functions and default flags 315 of the 1379 arrays
differ from ICON, by at most 1.5e-13 relative.  Exact in both (no model state involved): the band shares of the spectral
ranges, the land / glacier masks, the floor of constant and scenario gases, level limits, every option of the
configuration.

KNOWN DIFFERENCES of the smooth default, nonzero only inside the band.  Gap = largest difference relative to
the largest ICON value of the column; per fixture case and column in
``tests/atmosphere/icon_aes_rad_host_smooth_gaps.json``:

* ``limiter_rel_width`` 0.01: ``play``, both particle radii within 1 % of a table limit, ``plev`` within 1 % of
  1e6 Pa; at the limit itself 2.5e-3.
* ``temperature_width_K`` 0.1: ``tlay``, ``tlev`` within 0.05 K of a table limit; at most 0.0125 K.
* ``pressure_width_Pa`` 0.01: half-level pressure between 0 and 0.01 Pa; at most 1.5e-3 Pa low.
* ``cos_zenith_width`` 1e-3: for 0 < cos(zenith) < 1e-3 the incident flux rises from 0 where ICON has the full
  flux (gap up to 1; the flux through a horizontal surface is below 1e-3 of it there, 3e-7 of the global mean
  insolation), and ``mu0`` is up to 1.5e-4 off within 1e-3 of 0 and of 1.
* ``presence_width`` 1e-9 kg/kg: clouds of 0.9e-8 to 1e-8 kg/kg, which ICON drops, are kept in part.
* ``positive_part_rel_width`` 0.01: liquid (ice) that is less than 1 % of the cell's cloud water loses up to
  0.15 % of that cloud water (5.1e-3 of the column's largest ice path in one fixture column).
* ``vmr_width`` 1e-9: tracer or ozone-input gases between 0 and 1e-9 mol/mol, at most 1.5e-10 low.
* ``comparison_rel_width`` 0.01: cloud paths rise from 0 over 1.00e-7 to 1.02e-7 kg/m^2 where ICON jumps, and the ice
  radius leaves the table minimum over ice paths of 0 to 1e-6 g/m^2 (gap up to 0.94 of the radius).

What still holds: pressures, temperatures and radii inside the table limits, cloud paths >= 0, zero flux at
night, heating = flux convergence.  A NaN pressure or temperature, and a NaN ice radius in a cell with ice, stay NaN
(ICON's compiled MIN / MAX return a limit).  A NaN cos(zenith) gives a NaN ``mu0`` (1 at the hard limit, as ICON) and an
incident flux of 0 in both forms, as ICON's ``MERGE(1, 0, pcos_mu0 > 0)`` (vote V68).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, as_weight, fmax_gf10, fmin_gf10, if_
from legoesm.core.smooth import (
    max_c1,
    max_rel,
    min_c1,
    min_rel,
    positive_part_rel,
    smooth_max_c1,
    smooth_min_c1,
    validate_smoothing_width,
)

__physics_contract__ = {
    "summary": (
        "ICON AES radiation host layer (release-2026.10): prepares the inputs of RTE+RRTMGP (half-level temperature, "
        "gases, 0/1 clouds with paths, radii and inhomogeneity factors, table limits, band albedo, solar source per "
        "band) and turns its fluxes into top / surface fluxes, a visible / PAR / near-infrared split and heating. "
        "No radiative transfer here."
    ),
    "inputs": {
        "p_half/p_full/p_sfc": "Pa (index 0 = model top)", "T_full/T_sfc": "K", "m_air": "kg/m^2 (per layer)",
        "dz": "m", "qv/qc/qi/q_co2/q_o3": "kg/kg (mass fractions)", "o3_vmr/ghg_vmr": "mol/mol", "cdnc": "1/m^3",
        "reff_ice": "m", "land/glacier": "bool", "cos_zenith/alb_*/emissivity": "1",
        "ssi_radt": "W/m^2 per shortwave band at the actual sun distance", "flux_*": "W/m^2",
    },
    "outputs": {
        "vmr": "mol/mol", "play/plev": "Pa", "tlay/tlev/tsfc": "K", "zlwp/ziwp": "g/m^2", "re_drop/re_cryst": "micron",
        "mu0/cinhoml": "1", "toa_flux": "W/m^2 per g-point", "lts": "K", "*_toa/*_sfc": "W/m^2", "q_rlw/q_rsw/q_rad": "W/m^2",
    },
    "sign_convention": (
        "Level 0 = model top. Upward and downward fluxes are both positive; net = down - up; heating of a layer = "
        "net flux at its top minus net flux at its bottom, positive = the layer gains energy."
    ),
    "conserves": ["energy"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c src/atm_phy_rte_rrtmgp; Martin et al. (1994) breadth parameters",
    "idealized_test": (
        "tests/atmosphere/test_icon_aes_rad_host.py: bitwise vs the compiled ICON routines at the hard limit (fp64, glibc's "
        "pow/log/tanh/atan2, fixed XLA flags, except one subnormal input; with XLA's own functions and default flags within "
        "1.5e-13 relative), isothermal column, column energy budget; test_icon_aes_rad_host_smooth.py: recorded smooth "
        "gaps and gradients."
    ),
}

__param_spec__ = {
    "IconAesRadHostConfig": {
        "scheme_key": "atm.radiation.IconAesRadHostConfig",
        "excluded": {
            "vmr_co2": "ICON namelist (aes_rad_nml): prescribed gas concentration, a forcing",
            "vmr_ch4": "ICON namelist (aes_rad_nml): prescribed gas concentration, a forcing",
            "vmr_o2": "ICON namelist (aes_rad_nml): prescribed gas concentration, a forcing",
            "vmr_n2o": "ICON namelist (aes_rad_nml): prescribed gas concentration, a forcing",
            "vmr_cfc11": "ICON namelist (aes_rad_nml): prescribed gas concentration, a forcing",
            "vmr_cfc12": "ICON namelist (aes_rad_nml): prescribed gas concentration, a forcing",
            "frad_h2o": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "frad_co2": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "frad_ch4": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "frad_o2": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "frad_o3": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "frad_n2o": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "frad_cfc11": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "frad_cfc12": "ICON namelist (aes_rad_nml): experiment factor on the gas in radiation",
            "cqx": "ICON namelist (aes_cov_nml cqx); tier/bounds pending (port only, vote V38)",
            "cinhomi": "ICON namelist (aes_cop_nml cinhomi); tier/bounds pending (port only, vote V38)",
            "cinhoml_cfl": "ICON namelist (aes_cop_nml cinhoml_cfl); tier/bounds pending (port only, vote V38)",
            "cinhoml_cfo": "ICON namelist (aes_cop_nml cinhoml_cfo); tier/bounds pending (port only, vote V38)",
            "cinhoml_sf": "ICON namelist (aes_cop_nml cinhoml_sf); tier/bounds pending (port only, vote V38)",
            "cinhoml_del1": "ICON namelist (aes_cop_nml cinhoml_del1); tier/bounds pending (port only, vote V38)",
            "cinhoml_del2": "ICON namelist (aes_cop_nml cinhoml_del2); tier/bounds pending (port only, vote V38)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable",
            "pressure_width_Pa": "RULE 5 smoothing width (numerics), not trainable",
            "cos_zenith_width": "RULE 5 smoothing width (numerics), not trainable",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "vmr_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
}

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
# irradiance [W/m^2] at 1 AU, in RRTMG band order.  ICON's caller (mo_aes_phy_bcs.f90:331-335) rotates it by one
# band to RRTMGP order, divides by the squared sun-earth distance, multiplies by the namelist factor fsolrad
# and passes the result, here ``ssi_radt`` (vote V39)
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
    # --- widths of the smooth switches (RULE 5), 0 = ICON's hard form (ICON_AES_RAD_HOST_HARD_LIMIT) ---
    limiter_rel_width: float = 0.01          # table limits of play and of the particle radii, cap of plev [1]
    temperature_width_K: float = 0.1         # table limits of tlay, tlev
    pressure_width_Pa: float = 0.01          # floor of plev at 0 Pa
    cos_zenith_width: float = 1.0e-3         # floor and cap of mu0, day / night factor [1]
    presence_width: float = 1.0e-9           # cloud mask [kg/kg]
    positive_part_rel_width: float = 0.01    # negative cloud liquid or ice, relative to their sum [1]
    vmr_width: float = 1.0e-9                # negative gas concentration from tracers or ozone input [mol/mol]
    comparison_rel_width: float = 0.01       # cloud path threshold, ice radius gate [1]


WIDTH_FIELDS = ("limiter_rel_width", "temperature_width_K", "pressure_width_Pa", "cos_zenith_width", "presence_width",
                "positive_part_rel_width", "vmr_width", "comparison_rel_width")
ICON_AES_RAD_HOST_HARD_LIMIT = {k: 0.0 for k in WIDTH_FIELDS}


def _switches(cfg: IconAesRadHostConfig) -> Switches:
    for k in WIDTH_FIELDS:
        validate_smoothing_width(f"IconAesRadHostConfig.{k}", getattr(cfg, k))
    return Switches({k: getattr(cfg, k) for k in WIDTH_FIELDS})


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
    lower = jnp.concatenate([inner, T_sfc[:, None]], axis=1)         # a single layer extrapolates from the surface
    top = T_full[:, 0] - p_full[:, 0] * (T_full[:, 0] - lower[:, 0]) / (p_full[:, 0] - p_half[:, 1])
    return p_half[:, -1], jnp.concatenate([top[:, None], lower], axis=1)


# ------------------------------------------------------------------ mo_cloud_gas_profiles.f90
def tanh_profile(pressure, vpp, gas_profile):
    """gas_profiles:448-468: ``gas_profile`` (surface value) decreasing with height as a tanh of ln p."""
    zx_p = 1.0 + vpp[0]
    zx_m = 1.0 - vpp[0]
    return (1.0 - (zx_m / zx_p) * _tanh(_log(pressure / vpp[1]) / vpp[2])) * gas_profile * zx_p * 0.5


def gas_profiles(cfg: IconAesRadHostConfig, p_full, qv, *, q_co2=None, q_o3=None, o3_vmr=None, ghg_vmr=None):
    """gas_profiles:141-332: volume mixing ratio [mol/mol] of the eight gases, ``{gas: (ncol, nlev)}``.

    ``MAX(vmr * frad, 0)`` is smooth (``vmr_width``) for gases read from a tracer or the ozone input; a constant or
    scenario gas has the sign of its setting, its floor does not depend on the state and stays exact.

    ``q_*`` tracer mass fractions [kg/kg] (``irad = 1``), ``o3_vmr`` ozone on model levels (``irad_o3``
    4, 5, 6), ``ghg_vmr`` ``{gas: value}`` of the greenhouse-gas scenario (``irad`` 3, 13)."""
    width = _switches(cfg).w["vmr_width"]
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
        vmr = vmr * getattr(cfg, f"frad_{gas}")
        from_state = irad in (1, 4, 5, 6)
        out[gas] = positive_part_rel(vmr, 1.0, width) if from_state and width else fmax_gf10(0.0, vmr)
    return out


def _given(x, message):
    if x is None:
        raise ValueError(f"ICON radiation host: {message}")
    return x


def cloud_profiles(cfg: IconAesRadHostConfig, qc, qi, m_air, k_cloudy: int):
    """gas_profiles:334-408: cloud liquid and ice mass per layer [kg/m^2], ``(xm_liq, xm_ice)``: all or
    nothing per cell (``qc + qi >= cqx``), none above level ``k_cloudy`` (ICON ``jks_cloudy - 1``).

    Smooth: the mask falls to 0 over ``presence_width`` BELOW ``cqx`` (exactly 1 from ``cqx`` on); a phase below
    ``positive_part_rel_width`` of the cell's total is tapered to 0 at ``q = 0``."""
    if cfg.irad_h2o == 0:
        return jnp.zeros_like(qc), jnp.zeros_like(qi)
    sw = _switches(cfg)
    frad = cfg.frad_h2o
    xrad = 0.0 if frad == 0.0 else 1.0
    q_cloud = qc + qi
    xc_frc = xrad * as_weight(sw.le("presence_width", q_cloud >= cfg.cqx, cfg.cqx - q_cloud, 1.0), qc.dtype)
    allowed = np.arange(qc.shape[1]) >= k_cloudy

    def phase(q):
        x = q * m_air * frad
        return jnp.where(allowed, xc_frc * sw.pos(fmax_gf10(0.0, x), x, jnp.abs(q_cloud * m_air * frad)), 0.0)

    return phase(qc), phase(qi)


# ------------------------------------------------------------------ mo_rte_rrtmgp_interface.f90
def _check_limits(name, low, high, band):
    """Two smooth limits act one after the other: with overlapping bands the second would undo the first (votes V51, V63).

    For relative limits ``band = width * (low + high)`` is a sufficient criterion at any width: overlapping bands never
    pass, and at width 0.01 limits whose ratio is up to 5e-7 above that of touching bands are refused too (V67)."""
    if band and high - low < band:
        raise ValueError(f"{name} limits {low}, {high} are closer than their smoothing bands ({band}); set the width to 0")


def clamp_pressure(cfg: IconAesRadHostConfig, src, low, high):
    """interface:517-546: ``low <= p <= high``, the limits offset by one machine epsilon per level.

    Smooth: band ``limiter_rel_width`` around each limit; at ``low = 0``, where a relative band is empty,
    ``pressure_width_Pa`` above it (exactly ``low`` for ``p <= low``)."""
    w = _switches(cfg).w
    n = src.shape[1]
    eps = float(jnp.finfo(src.dtype).eps)
    j = np.arange(n)
    tgt_min = jnp.asarray(low + j * eps, src.dtype)
    tgt_max = jnp.asarray(high - (n - 1 - j) * eps, src.dtype)
    floor, cap = w["pressure_width_Pa"] if low == 0.0 else w["limiter_rel_width"], w["limiter_rel_width"]
    # every level's interval is (n - 1) eps shorter than the table's; the lowest level has the widest bands (vote V59)
    lowest = low + (n - 1) * eps
    _check_limits("pressure", lowest, high, (floor if low == 0.0 else cap * lowest) + cap * high)
    if floor == 0:
        p = fmax_gf10(src, tgt_min)
    else:
        p = max_c1(src, tgt_min, 1.0 / floor) if low == 0.0 else max_rel(src, tgt_min, floor)
    return min_rel(tgt_max, p, cap) if cap else fmin_gf10(tgt_max, p)


def clamp_temperature(cfg: IconAesRadHostConfig, src, low, high):
    """interface:555-563; smooth within half ``temperature_width_K`` of each limit."""
    w = _switches(cfg).w["temperature_width_K"]
    if w == 0:
        return fmin_gf10(fmax_gf10(src, low), high)
    _check_limits("temperature", low, high, w)
    return smooth_min_c1(smooth_max_c1(src, low, w), high, w)


def limit_cos_zenith(cfg: IconAesRadHostConfig, cos_zenith):
    """interface:880: ``mu0`` for ``rte_sw`` (never 0: the night flux is removed in the source).
    Smooth over ``cos_zenith_width`` above the floor and below the cap."""
    w = _switches(cfg).w["cos_zenith_width"]
    if w == 0:
        return fmax_gf10(_MU0_MIN, fmin_gf10(cos_zenith, _MU0_MAX))
    _check_limits("cos_zenith", _MU0_MIN, _MU0_MAX, 2.0 * w)
    return max_c1(min_c1(cos_zenith, _MU0_MAX, 1.0 / w), _MU0_MIN, 1.0 / w)


def band_albedo(alb_vis, alb_nir, frc_vis):
    """interface:900-910: ``(band, ncol)`` albedo, visible and near-infrared mixed by band overlap."""
    frc = jnp.asarray(frc_vis, alb_vis.dtype)[:, None]
    return alb_vis * frc + alb_nir * (1.0 - frc)


def solar_source(cfg: IconAesRadHostConfig, spectral: IconAesSpectral, ssi_radt, cos_zenith):
    """interface:1138-1174: incident flux ``(ncol, ngpt)`` [W/m^2]: the library's default source rescaled to
    the band irradiance ``ssi_radt`` (RRTMGP band order), exactly 0 where the sun is below the horizon.
    Smooth: the day / night factor rises over ``0 < cos_zenith < cos_zenith_width``."""
    band = _band_of_gpoint(spectral.sw_band2gpt)
    ssrc_bnd = np.zeros(spectral.sw_band2gpt.shape[1])
    for gpt, b in enumerate(band):
        ssrc_bnd[b] += spectral.sw_solar_source[gpt]
    if np.shape(ssi_radt) != ssrc_bnd.shape:
        raise ValueError(f"ssi_radt has shape {np.shape(ssi_radt)}, the table has {ssrc_bnd.size} shortwave bands")
    scale_gpt = (jnp.asarray(ssi_radt) / jnp.asarray(ssrc_bnd, cos_zenith.dtype))[band]
    toa = jnp.asarray(spectral.sw_solar_source, cos_zenith.dtype)
    day = _switches(cfg).gt("cos_zenith_width", cos_zenith > 0.0, cos_zenith, 1.0)
    return toa * scale_gpt * as_weight(day, cos_zenith.dtype)[:, None]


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


def prepare_cloud_mass_for_optics(cfg: IconAesRadHostConfig, xm_liq, xm_ice):
    """interface:1795-1808: cloud paths ``(zlwp, ziwp)`` [g/m^2], 0 up to the threshold 1e-7 kg/m^2.
    Smooth: the step rises over ``comparison_rel_width`` above the threshold."""
    sw = _switches(cfg)
    return tuple(if_(sw.cgt(xm > _CCWMIN, xm, _CCWMIN), xm * _G_PER_KG, 0.0) for xm in (xm_liq, xm_ice))


def prepare_cloud_particle_size_for_optics(cfg: IconAesRadHostConfig, radius_limits, zlwp, ziwp, cdnc, reff_ice, dz, land, glacier):
    """interface:1812-1859: ``(re_drop, re_cryst)`` [micron] within the cloud-optics table limits.

    ``radius_limits`` = (liquid min, liquid max, ice min, ice max) [micron]; ``cdnc`` [1/m^3], ``reff_ice``
    [m], ``dz`` [m]; ``land``, ``glacier`` boolean masks.  Cells without cloud get the table minimum.

    Smooth: both limits of both radii (``limiter_rel_width``) and the test ``ziwp > 0``, whose weight rises to 1
    over ``comparison_rel_width`` times the path threshold.  ``zlwp > 0`` needs no width: at a droplet number above 0
    the droplet radius goes to 0 with the path and is already at its lower limit there, so both arms give the same
    value (vote V35).  A droplet number of 0 in a cell with liquid gives the upper limit, ICON's MIN of an infinite
    radius (vote V50; ICON's own number is 2e7 or more by default)."""
    sw = _switches(cfg)
    width = sw.w["limiter_rel_width"]

    def limit(radius, low, high, hard):
        return max_rel(min_rel(radius, high, width), low, width) if width else hard

    relmin, relmax, reimin, reimax = radius_limits
    if relmax < relmin or reimax < reimin:
        raise ValueError(f"cloud particle minimum size above the maximum size: {radius_limits}")
    _check_limits("droplet radius", relmin, relmax, width * (relmin + relmax))
    _check_limits("ice radius", reimin, reimax, width * (reimin + reimax))
    r_ice = _UM_PER_M * reff_ice
    r_ice = limit(r_ice, reimin, reimax, fmax_gf10(fmin_gf10(r_ice, reimax), reimin))
    re_cryst = if_(sw.gt("comparison_rel_width", ziwp > 0.0, ziwp, _CCWMIN * _G_PER_KG), r_ice, reimin)
    zkap = jnp.where(land & ~glacier, _ZKAP_CONT, _ZKAP_MRTM)[:, None]
    liquid = zlwp > 0.0
    infinite = cdnc == 0.0
    ratio = zlwp / dz / jnp.where(liquid & ~infinite, cdnc, 1.0)
    positive = liquid & (ratio != 0.0)                 # a ratio that underflows to 0 gives relmin as well (vote V52)
    radius = _DROPLET_PREFACTOR * zkap * _pow(jnp.where(positive, ratio, 1.0), _THIRD)   # no 0**(-2/3) in the derivative
    radius = limit(radius, relmin, relmax, fmax_gf10(relmin, fmin_gf10(relmax, radius)))
    return jnp.where(liquid & infinite, relmax, jnp.where(positive, radius, relmin)), re_cryst


def modify_hydrometeor_conc_by_inhomogeneity(cfg: IconAesRadHostConfig, zlwp, ziwp, T_full, T_sfc, p_full, p_sfc,
                                             land, glacier, k_lts: int):
    """interface:1863-1925: cloud paths times their inhomogeneity factors.

    ``cinhoml`` blends the cumuliform value (land or ocean) to ``cinhoml_sf`` with the lower tropospheric
    stability ``lts`` = potential temperature at level ``k_lts`` (ICON ``cinhoml_jk - 1``, at most the lowest
    layer) minus the surface's.  Returns ``(zlwp, ziwp, cinhoml, lts)``; ``lts`` is ``None`` when the blend
    is off (``cinhoml_sf == cinhoml_cfo``), where ICON leaves it unwritten.

    The blend ``ATAN2(del1, lts - del2)`` is smooth in ``lts``, except for ``del1 = 0`` where it is a step: refused
    unless all smoothing widths are 0 (vote V36)."""
    cinhoml = jnp.where(land & ~glacier, cfg.cinhoml_cfl, cfg.cinhoml_cfo).astype(T_sfc.dtype)
    lts = None
    if cfg.cinhoml_sf != cfg.cinhoml_cfo:
        if cfg.cinhoml_del1 == 0.0 and _switches(cfg).diff:
            raise ValueError("IconAesRadHostConfig.cinhoml_del1 = 0 makes the stability blend a step; use a non-zero "
                             "width or ICON_AES_RAD_HOST_HARD_LIMIT")
        if k_lts < 0:
            raise ValueError(f"the stability blend needs a level k_lts >= 0, got {k_lts}")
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
    zlwp, ziwp = prepare_cloud_mass_for_optics(cfg, *cloud_profiles(cfg, qc, qi, m_air, k_cloudy))
    _, frc_vis, _ = set_fractions(spectral.sw_band_lims_wvn)

    def radii(limits):
        return prepare_cloud_particle_size_for_optics(cfg, limits, zlwp, ziwp, cdnc, reff_ice, dz, land, glacier)

    lw_cloud = IconAesCloudInputs(zlwp, ziwp, *radii(spectral.lw_radius_limits))
    sw_radii = radii(spectral.sw_radius_limits)          # before the paths are scaled
    sw_zlwp, sw_ziwp, cinhoml, lts = modify_hydrometeor_conc_by_inhomogeneity(
        cfg, zlwp, ziwp, T_full, T_sfc, p_full, p_sfc, land, glacier, k_lts)
    return IconAesRadInputs(
        vmr=vmr, play=clamp_pressure(cfg, p_full, spectral.press_min, spectral.press_max),
        plev=clamp_pressure(cfg, p_half, _PLEV_MIN_PA, _PLEV_MAX_PA),
        tlay=clamp_temperature(cfg, T_full, spectral.temp_min, spectral.temp_max),
        tlev=clamp_temperature(cfg, T_half, spectral.temp_min, spectral.temp_max), tsfc=T_sfc,
        lw_sfc_emis=jnp.broadcast_to(emissivity, (spectral.nbndlw, *emissivity.shape)),
        lw_cloud=lw_cloud, sw_cloud=IconAesCloudInputs(sw_zlwp, sw_ziwp, *sw_radii),
        mu0=limit_cos_zenith(cfg, cos_zenith), toa_flux=solar_source(cfg, spectral, ssi_radt, cos_zenith),
        albdir=band_albedo(alb_vis_dir, alb_nir_dir, frc_vis), albdif=band_albedo(alb_vis_dif, alb_nir_dif, frc_vis),
        cinhoml=cinhoml, lts=lts)


def icon_aes_radiation_outputs(spectral: IconAesSpectral, *, lw_up, lw_dn, sw_up, sw_dn, sw_gpt_up_sfc, sw_gpt_dn_sfc,
                               sw_gpt_dn_dir_sfc, lw_clear=None, sw_clear=None) -> dict:
    """The host's fields from the library's fluxes [W/m^2], under ICON's names.

    All-sky broadband fluxes ``(ncol, nlev + 1)``, all-sky shortwave g-point fluxes at the surface ``(ncol,
    ngpt)``; ``lw_clear`` / ``sw_clear`` = clear-sky ``(up, down)`` or ``None``, and then their fields are
    absent (ICON leaves them unwritten).  ``lw_dn_toa``, ``lw_dn_toa_clr``, ``lw_up_sfc_clr`` and ``sw_dn_toa_clr``
    are local to ICON's host (finding F5) and returned here."""
    out = {f"lw_{k}": v for k, v in reduce_icon(lw_up, lw_dn).items()}
    out |= {f"sw_{k}": v for k, v in reduce_icon(sw_up, sw_dn).items()}
    for band, clear in (("lw", lw_clear), ("sw", sw_clear)):
        if clear is not None:
            out |= {f"{band}_{k}_clr": v for k, v in reduce_icon(*clear).items()}
    out |= surface_flux_partition(spectral.sw_band_lims_wvn, spectral.sw_band2gpt, sw_gpt_up_sfc, sw_gpt_dn_sfc,
                                  sw_gpt_dn_dir_sfc)
    q_rlw, q_rsw = radiative_heating(lw_dn, lw_up), radiative_heating(sw_dn, sw_up)
    return out | {"q_rlw": q_rlw, "q_rsw": q_rsw, "q_rad": q_rlw + q_rsw}
