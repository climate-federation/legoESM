"""ICON's NWP interface to the ecRad radiation solver: input preparation, flux post-processing.

ORACLE.  ICON release-2026.10-public (7de853356c), one function per ICON routine:

* ``atm_phy_nwp/mo_nwp_ecrad_utilities.f90``: :func:`ecrad_set_single_level` (with
  :func:`create_rdm_seed_in_time`, :func:`create_rdm_seed`), :func:`ecrad_set_thermodynamics`,
  :func:`ecrad_set_clouds` (with :func:`reff_droplet`, :func:`reff_crystal`),
  :func:`ecrad_set_gas` (with :func:`gas_profile`), :func:`ecrad_store_fluxes` (with
  :func:`transmissivity_in_band`), :func:`add_3d_diffuse_rad`;
* ``atm_phy_nwp/mo_nwp_ecrad_prep_aerosol.f90``: :func:`nwp_ecrad_prep_aerosol_tegen`.

ecRad itself is not here: these kernels only build what ICON hands to it and convert what
it returns.  Outputs are dicts keyed by ecRad's / ICON's component names (votes B1).

Bitwise translation (``.physics-validator/icon_oracle/nwp_ecrad_interface_kernels/RULES.md``):
Fortran evaluation order is kept; every MIN / MAX has the operand order gfortran 10.2 -O0 chose
at that call site (read from the oracle's disassembly); EXP / LOG / TANH / COS / real ``**`` go
through the ``_exp`` ... ``_pow`` hooks the oracle compare swaps for glibc's; every constant that
divides is read from the traced ``consts`` pytree (XLA folds ``x / literal`` into ``x * (1 / literal)``).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, votes C1).  Three widths, 0.01 each; ``cfg._replace(
**ICON_ECRAD_INTERFACE_HARD_LIMIT)`` (all 0) is ICON bit for bit on the 23 banked cases with the glibc hooks and fixed XLA
flags; with JAX's own functions and default XLA flags the largest difference measured there is 2.7e-15 relative:

* ``comparison_rel_width``, a one-sided ramp above the threshold: cloud cover > ``clc_min`` (cloud fraction and
  in-cloud water), large hydrometeor > 5e-5 kg/kg (cloud fraction 1), pressure > 0.75 of the lowest level;
* ``limiter_rel_width``, a two-sided band around the tie: radius clamps, the floors EPSILON (diffuse fraction) and
  1e-20 (cloud cover in the overlap ratio), the smaller of the two overlap factors;
* ``positive_part_rel_width``, one-sided and never beyond the hard value's bound: caps at 1 and at the total
  transmissivity, direct / total < 1, the larger of cloud cover and low-cloud cover.

KNOWN DIFFERENCES of the default from ICON, largest per switch on the fixture columns placed inside each band
(tests/atmosphere/icon_ecrad_interface_smooth_gaps.json, relative to ICON's value unless noted; not measured on real
ICON input); outside its band every switch returns ICON's branch:

* cloud cover 1e-6 .. 1.02e-6: cloud fraction up to 1e-6 too small (100 %), radii up to 80 % (liquid) and 72 % (ice);
* large hydrometeor 5e-5 .. 5.1e-5 kg/kg: cloud fraction 0.50 too small, its mixing ratio up to 5e-5 kg/kg too small;
* pressure 0.75 .. 0.765 of the lowest level: that level counts partly; the 3-D correction (at most 0.074 at ICON's
  tuning) was 2.1 times ICON's in the test column;
* radii within 1 % of a clamp: 0.23 % (0.25 % at the exact tie); overlap factor: 0.10 % of the 3-D correction;
* direct / total 0.99 .. 1: diffuse fraction 1.25e-3 too small at 0.995 (a quarter of it), at most 1.5e-3 in the band;
* caps, from 0.99 of the cap on: 0.13 % too large at 0.995 of it, at most 0.15 % in the band, never above the cap; this
  holds for every diffuse fraction 0.99 .. 1 even without low cloud;
* larger of the two covers: 0.46 % of the 3-D correction in the test column.

Kept invariants: diffuse fractions in [0, 1], diffuse <= total transmissivity, radii inside the clamps; the cloud fraction
is never above the larger of cloud cover and 1 (as ICON, which clamps cloud cover above 1 only with ``ecrad_check_input``).
Ported exactly (independent of model state): sun masks ``cosmu0 > 0`` and ``cosmu0 > 0.05``, option dispatch, the integer
seed.  Domain, as in ICON: droplet number > 0 and non-zero aerosol optical depth (0 / 0 gives NaN; droplet number 0 with
water gives the largest radius, with derivative 0); negative cloud water gives a NaN liquid radius, negative cloud ice
the minimum radius.  Single precision: with a surface band flux of exactly 0 the reverse-mode derivatives of that diffuse
fraction overflow (NaN to ``cosmu0``) for 0 < cosmu0 <= 2**-105 (measured down to 2**-125); ICON's lit ``cosmu0`` is at
least 0.05 by default (vote U1).

Conventions: arrays ``(ncol, nlev)``, level 0 = model top, half levels ``(ncol, nlev + 1)``; bands
last (``(ncol, nband)``, ``(ncol, nlev, nband)``); band indices 0-based; the
whole array is computed (ICON's sub-block index range is framework).  Storage ICON leaves
unwritten is not returned: ``None`` for an output, no key for a gas.

References: ICON 2026.10 sources above; Shonk et al. (2010); Martin et al. (1994); Roeckner et al.
(2003, MPI report 349); Tegen et al. (1997).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import max_c1, max_rel, min_rel, positive_part_rel, stable_div, validate_smoothing_width
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, fmax_gf10, fmin_gf10, if_, nonzero
from legoesm.atmosphere.physics.turbulence.icon_turb_transfer import nint

__physics_contract__ = {
    "summary": (
        "ICON NWP interface to the ecRad radiation solver (release-2026.10): half-level temperature, cloud "
        "fraction threshold and effective radii, gas inputs with tanh profiles, McICA seed, conversion of ecRad's "
        "fluxes to transmissivities and diffuse fractions, 3-D diffuse correction under low cloud, Tegen aerosol "
        "band optics.  ecRad itself is not part of it."
    ),
    "inputs": {
        "temp/tsfc": "K", "pres/pres_ifc": "Pa", "qc/qi/qr/qs/qg/qv/o3/ext/ghg_mmr": "kg/kg",
        "clc/fr_land/fr_glac": "1",
        "acdnc": "1/m^3 (> 0)", "reff_*": "m", "lon/lat": "rad", "cosmu0": "1 (cosine of the solar zenith angle)",
        "flux": "W/m^2 (LW); SW per unit solar irradiance", "zsct": "W/m^2",
        "zaeq": "1 (550 nm optical depth per layer)",
    },
    "outputs": {
        "temperature_hl": "K", "fraction": "1", "mixing_ratio": "kg/kg (clouds); per ecrad_gas_units (gases)",
        "effective_radius": "m", "decorrelation_length": "m", "iseed": "1", "trsol*": "1 (SW flux / cosmu0)",
        "fr_*_sfc_diff": "1", "lwflx*/swflx*": "W/m^2", "od_*/ssa_*/g_*": "1",
    },
    "sign_convention": (
        "Level 0 = model top.  Net fluxes and transmissivities (trsolall, lwflxall, trsolclr_sfc, lwflxclr_sfc) are "
        "positive DOWNWARD (down minus up); up / down fluxes are both positive.  No tendency is computed here."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c mo_nwp_ecrad_utilities.f90, mo_nwp_ecrad_prep_aerosol.f90",
    "idealized_test": (
        "tests/atmosphere/test_icon_ecrad_interface_oracle.py: bitwise vs the compiled ICON routines on the banked "
        "fixtures at the hard limit (glibc hooks, XLA ISA SSE4_2, algsimp off); "
        "test_icon_ecrad_interface_smooth.py: recorded RULE 5 gaps per switch site, check_grads at the default."
    ),
}

__param_spec__ = {
    "IconEcradInterfaceConfig": {
        "scheme_key": "atm.radiation.IconEcradInterfaceConfig",
        "params": {},
        "excluded": {
            "vmr_co2": "greenhouse-gas concentration (forcing), not a closure parameter",
            "vmr_ch4": "greenhouse-gas concentration (forcing), not a closure parameter",
            "vmr_n2o": "greenhouse-gas concentration (forcing), not a closure parameter",
            "vmr_o2": "atmospheric composition, not a closure parameter",
            "vmr_cfc11": "greenhouse-gas concentration (forcing), not a closure parameter",
            "vmr_cfc12": "greenhouse-gas concentration (forcing), not a closure parameter",
            "decorr_pole": "ICON namelist tuning (mo_radiation_nml); tiers/bounds pending, as the other ICON ports' tune_* fields",
            "decorr_equator": "ICON namelist tuning (mo_radiation_nml); tiers/bounds pending, as the other ICON ports' tune_* fields",
            "tune_difrad_3dcont": "ICON namelist tuning (mo_nwp_tuning_nml); tiers/bounds pending, as the other ICON ports' tune_* fields",
            "lon_scm": "single-column site coordinate, not a parameter",
            "lat_scm": "single-column site coordinate, not a parameter",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
        },
    },
}

# libm hooks: the oracle compare swaps in glibc's
_exp, _log, _tanh, _cos, _pow = jnp.exp, jnp.log, jnp.tanh, jnp.cos, jnp.power

# --- hydrometeor indices (mo_ecrad.f90:155) ---
ECRAD_IQC, ECRAD_IQI, ECRAD_IQR, ECRAD_IQS, ECRAD_IQG = 1, 2, 3, 4, 5
# --- angles (mo_math_constants), McICA seed (mo_nwp_ecrad_utilities.f90:1187) ---
_DEG_PER_HALF_TURN = 180.0
_RAD2DEG = _DEG_PER_HALF_TURN / math.pi
_SEED_LON_FACTOR, _SEED_LAT_FACTOR = 108000000.0, 100.0
_MINUTES_PER_HOUR = 60
# --- effective radii (:1199-1245; Roeckner et al. 2003, Martin et al. 1994) ---
_REFF_ICE_MIN_UM, _REFF_ICE_MAX_UM = 4.0, 99.0
_REFF_ICE_COEF_UM, _REFF_ICE_EXP = 83.8, 0.216
_UM_TO_M = 1.0e-6
_REFF_LIQ_MIN, _REFF_LIQ_MAX = 2.0e-6, 32.0e-6          # [m]
_ZKAP_CONT, _ZKAP_MRTM = 1.143, 1.077                   # breadth parameters, continental / maritime
_PER_M3_TO_PER_CM3 = 1.0e-6
_ONE_THIRD = 1.0 / 3.0
# --- ecrad_set_clouds (:357, :425-436, :498, :552-553) ---
_QCRIT_RAD = 5.0e-5                                     # large hydrometeors seen by the radiation [kg/kg]
_REFF_FRZ_MIN, _REFF_FRZ_MAX = 5.0e-6, 99.0e-6          # external frozen radius [m]
_G_PER_KG = 1000.0
# --- mo_nwp_ecrad_interface.f90:202 (the caller's fact_reffc), mo_nwp_ecrad_init.f90:333 ---
_FACT_REFFC_NUM = 3.0e-9
ICON_FACT_REFFC = (_FACT_REFFC_NUM / (4.0 * math.pi * constants.rho_water)) ** _ONE_THIRD
ICON_CLC_MIN = 1.0e-6                                   # ecrad_conf%cloud_fraction_threshold
# --- add_3D_diffuse_rad (:1068-1110) ---
_DIFF3D_ZDECORR_M, _DIFF3D_EPSI = 2000.0, 1.0e-20
_DIFF3D_PRES_FRAC, _DIFF3D_COSMU0_MIN = 0.75, 0.05
# --- tanh gas profiles (mo_radiation_config.f90:179-180): (top/surface ratio, centre [Pa], ln-p scale) ---
_VPP_CH4 = (1.25e-01, 683.0, -1.43)
_VPP_N2O = (1.20e-02, 1395.0, -1.43)

# --- ecrad_set_gas: irad_<gas> -> (unit as put into ecRad, source); None = ICON puts nothing ---
_MASS, _VOLUME = "mass_mixing_ratio", "volume_mixing_ratio"
_ZERO = {-1: (_MASS, "ext"), 0: (_VOLUME, "zero")}
_CONST = {**_ZERO, 2: (_VOLUME, "vmr")}
_CONST_FILE = {**_CONST, 4: (_MASS, "ghg")}
_TANH_FILE = {**_CONST_FILE, 3: (_VOLUME, "tanh")}
_GAS_SOURCES = {
    "h2o": {**_ZERO, 1: (_MASS, "field")},
    "o3": {**_ZERO, **{i: (_MASS, "field") for i in (5, 7, 9, 10, 79, 97)}, 11: None},
    "co2": _CONST_FILE, "o2": _CONST, "cfc11": _CONST_FILE, "cfc12": _CONST_FILE,
    "n2o": _TANH_FILE, "ch4": _TANH_FILE,
}
_WELL_MIXED = ("zero", "vmr", "ghg")
_ZERO_GASES = ("hcfc22", "ccl4")                        # always put as 0 (:784-787)


class IconEcradInterfaceConfig(NamedTuple):
    """What ICON's routines read from module variables; defaults = ICON 2026.10 namelist
    defaults (mo_radiation_nml.f90:280-318, mo_nwp_tuning_nml.f90:570, mo_grid_nml.f90:166)."""
    # --- gas selectors (static; -1 external field, 0 none, other values per gas) ---
    irad_h2o: int = 1
    irad_co2: int = 2
    irad_ch4: int = 3
    irad_n2o: int = 3
    irad_o3: int = 0
    irad_o2: int = 2
    irad_cfc11: int = 2
    irad_cfc12: int = 2
    # --- volume mixing ratios [mol/mol] ---
    vmr_co2: float = 348.0e-06
    vmr_ch4: float = 1650.0e-09
    vmr_n2o: float = 306.0e-09
    vmr_o2: float = 0.20946
    vmr_cfc11: float = 214.5e-12
    vmr_cfc12: float = 371.1e-12
    # --- clouds ---
    decorr_pole: float = 2000.0         # overlap decorrelation length at the poles [m]
    decorr_equator: float = 2000.0      # ... at the equator [m]
    lcalculate_fsd: bool = False        # pass the diagnosed fractional standard deviation on
    ecrad_check_input: bool = False     # debug switch; here only its clamp fraction <= 1
    # --- fluxes ---
    l_3d_rad_fluxes: bool = False       # also return the 3-D up / down fluxes
    tune_difrad_3dcont: float = 0.5     # 3-D contribution to the diffuse surface radiation
    # --- single-column mode: one longitude / latitude [degrees] for every column ---
    l_scm_mode: bool = False
    lon_scm: float = 0.0
    lat_scm: float = 0.0
    # --- RULE 5 widths (0 = ICON's hard form) ---
    limiter_rel_width: float = 0.01
    positive_part_rel_width: float = 0.01
    comparison_rel_width: float = 0.01


ICON_ECRAD_INTERFACE_HARD_LIMIT = dict(limiter_rel_width=0.0, positive_part_rel_width=0.0, comparison_rel_width=0.0)


def icon_ecrad_interface_constants() -> dict:
    """Every constant that divides in the kernels; pass it TRACED (a jit argument)."""
    return dict(rd=constants.R_d_icon, grav=constants.g_icon, zdecorr=_DIFF3D_ZDECORR_M,
                vpp_ch4=_VPP_CH4, vpp_n2o=_VPP_N2O)


def _need(routine: str, **fields):
    """ICON would dereference a NULL pointer (or stop) here."""
    for name, value in fields.items():
        if value is None:
            raise ValueError(f"{routine}: input {name!r} is required by the selected options")


def _scm_angle(cfg, name, angle):
    """Column longitude / latitude [rad]; in single-column mode the configured value everywhere (:168-179)."""
    if cfg.l_scm_mode:
        return jnp.full_like(angle, getattr(cfg, name) * math.pi / _DEG_PER_HALF_TURN, jnp.result_type(angle, float))
    return angle


# --- RULE 5 switch forms; ``hard`` is ICON's own MIN / MAX in the operand order of its call site ---

def _switches(cfg) -> Switches:
    widths = {k: getattr(cfg, k) for k in ICON_ECRAD_INTERFACE_HARD_LIMIT}
    for k, v in widths.items():
        validate_smoothing_width(f"IconEcradInterfaceConfig.{k}", v)
    return Switches(widths)


def _limit(sw, hard, soft, *operands):
    """A MIN / MAX of two quantities >= 0: ``soft`` = min_rel / max_rel (band relative to the operands, empty and so exact
    where one of them is 0)."""
    w = sw.w["limiter_rel_width"]
    return hard if w == 0 else soft(*operands, w)


def _clamp(sw, hard, x, lo, hi):
    """x limited to [lo, hi]; the inner cap at 2 hi keeps an infinite x out of the band arithmetic
    (beyond 2 hi the result is constant for every width below 2/3)."""
    return _limit(sw, hard, lambda x, lo, hi, w: max_rel(min_rel(jnp.minimum(x, 2.0 * hi), hi, w), lo, w), x, lo, hi)


def _cap(sw, hard, x, cap):
    """MIN(cap, x), one-sided: exactly ``cap`` from x = cap on, exactly ``x`` below cap (1 - width), never above."""
    w = sw.w["positive_part_rel_width"]
    if w == 0:
        return hard
    room = cap - x
    return jnp.where(room >= w * cap, x, cap - positive_part_rel(room, cap, w))


def _root(sw, x, exponent, positive):
    """x**exponent whose differentiable mode returns the value 0 with derivative 0 where not ``positive``
    (the slope is infinite at 0 and would meet the zero slope of the clamp as inf * 0)."""
    if not sw.diff:
        return _pow(x, exponent)
    return jnp.where(positive, _pow(jnp.where(positive, x, 1.0), exponent), 0.0)


# ---------------------------------------------------------------------------
# single level
# ---------------------------------------------------------------------------

def create_rdm_seed_in_time(day, hour, minute):
    """Temporal part (int32) of the McICA seed: minute of the day + day of the month."""
    day, hour, minute = (jnp.asarray(v, jnp.int32) for v in (day, hour, minute))        # ICON: INT(...)
    time = hour * _MINUTES_PER_HOUR + minute
    return time + day


def create_rdm_seed(lon, lat, seed_in_time):
    """McICA seed (int32) of a column at ``lon``, ``lat`` [rad]; ICON (IFS algorithm): distinct for roughly every
    1-km square and every minute.  Single-precision angles keep the latitude part only to 0.32
    degrees near lon = +-pi."""
    in_space = nint(lon * _SEED_LON_FACTOR + (lat * _RAD2DEG * _SEED_LAT_FACTOR)).astype(jnp.int32)
    return jnp.asarray(seed_in_time, jnp.int32) + in_space


def ecrad_set_single_level(cfg: IconEcradInterfaceConfig, *, day, hour, minute, lon, lat, cosmu0, tsfc,
                           albvisdif, albnirdif, albvisdir, albnirdir, emis_rad) -> dict:
    """Surface and sun fields; the albedo bands are (visible, near infrared)."""
    seed_in_time = create_rdm_seed_in_time(day, hour, minute)
    return dict(
        cos_sza=cosmu0, skin_temperature=tsfc,
        sw_albedo=jnp.stack([albvisdif, albnirdif], axis=-1),
        sw_albedo_direct=jnp.stack([albvisdir, albnirdir], axis=-1),
        lw_emissivity=emis_rad[..., None],
        iseed=create_rdm_seed(_scm_angle(cfg, "lon_scm", lon), _scm_angle(cfg, "lat_scm", lat), seed_in_time))


# ---------------------------------------------------------------------------
# thermodynamics
# ---------------------------------------------------------------------------

def ecrad_set_thermodynamics(temp, pres, pres_ifc) -> dict:
    """Half-level temperature [K]: pressure-weighted between full levels, extrapolated linearly
    in pressure to the surface and to the model top."""
    temp, pres, pres_ifc = (jnp.asarray(x, jnp.result_type(x, float)) for x in (temp, pres, pres_ifc))      # vote D4
    t0, t1, p0, p1 = temp[:, :-1], temp[:, 1:], pres[:, :-1], pres[:, 1:]
    ph = pres_ifc[:, 1:-1]
    inner = (t0 * p0 * (p1 - ph) + t1 * p1 * (ph - p0)) / (ph * (p1 - p0))
    sfc = temp[:, -1] + (pres_ifc[:, -1] - pres[:, -1]) * (temp[:, -2] - temp[:, -1]) / (pres[:, -2] - pres[:, -1])
    top = temp[:, 0] + (pres_ifc[:, 0] - pres[:, 0]) * (temp[:, 0] - inner[:, 0]) / (pres[:, 0] - pres_ifc[:, 1])
    return dict(pressure_hl=pres_ifc, temperature_hl=jnp.concatenate([top[:, None], inner, sfc[:, None]], axis=1),
                pressure_fl=pres, temperature_fl=temp)


# ---------------------------------------------------------------------------
# clouds
# ---------------------------------------------------------------------------

def reff_crystal(cfg: IconEcradInterfaceConfig, ziwc):
    """Effective radius [m] of ice crystals from the in-cloud ice water content [g/m^3] (<= 0: the minimum)."""
    sw = _switches(cfg)
    x = _REFF_ICE_COEF_UM * _root(sw, ziwc, _REFF_ICE_EXP, ziwc > 0.0)
    hard = fmax_gf10(fmin_gf10(_REFF_ICE_MAX_UM, x), _REFF_ICE_MIN_UM)
    return _clamp(sw, hard, x, _REFF_ICE_MIN_UM, _REFF_ICE_MAX_UM) * _UM_TO_M


def reff_droplet(cfg: IconEcradInterfaceConfig, zlwc, zcdnc, zland, zglac, zfact):
    """Effective radius [m] of cloud droplets from the in-cloud liquid water content [g/m^3], the
    droplet number [1/m^3] (ICON does not check it for 0) and the land / glacier fractions.  Single precision:
    the forward-mode tangent can be NaN (Inf * 0) for droplet numbers in (0, 1e-14); reverse mode is finite wherever the
    radius is (vote D3)."""
    sw = _switches(cfg)
    zkap = _ZKAP_CONT * (zland - zglac) + _ZKAP_MRTM * (1.0 - zland + zglac)
    number = zcdnc * _PER_M3_TO_PER_CM3
    # (almost) no droplets, differentiable mode: where ICON's ratio is Inf (upper clamp) the derivative is 0 instead of NaN
    no_drops = sw.diff & (jnp.divide(zlwc, number) == jnp.inf)
    ratio = stable_div(zlwc, jnp.where(no_drops, 1.0, number))
    x = jnp.where(no_drops, jnp.inf, zfact * zkap * _root(sw, ratio, _ONE_THIRD, ratio != 0.0))
    return _clamp(sw, fmax_gf10(_REFF_LIQ_MIN, fmin_gf10(_REFF_LIQ_MAX, x)), x, _REFF_LIQ_MIN, _REFF_LIQ_MAX)


def ecrad_set_clouds(cfg: IconEcradInterfaceConfig, consts, *, qc, qi, clc, temp, pres, lat, icpl_reff: int = 0,
                     use_general_cloud_optics: bool = False, hyd_list=(ECRAD_IQC, ECRAD_IQI), acdnc=None,
                     fr_glac=None, fr_land=None, qr=None, qs=None, qg=None, reff_liq=None, reff_frz=None,
                     reff_rain=None, reff_snow=None, reff_graupel=None, fsd=None, fact_reffc=ICON_FACT_REFFC,
                     clc_min=ICON_CLC_MIN) -> dict:
    """Cloud fraction, mixing ratios [kg/kg], effective radii [m], overlap decorrelation length [m].

    ``icpl_reff``: 0 ICON's own radii (needs ``acdnc``, ``fr_glac``, ``fr_land``), 1 / 2 external radii.
    ``mixing_ratio`` / ``effective_radius`` are tuples over the cloud types: (liquid, ice) without general
    cloud optics (ecRad's q_liq, q_ice, re_liq, re_ice), else ``hyd_list``; ``None`` = not written by ICON.
    """
    name = "ecrad_set_clouds"
    if icpl_reff not in (0, 1, 2):
        raise ValueError(f"{name}: icpl_reff must be 0, 1 or 2, got {icpl_reff!r}")
    hyd_list = tuple(hyd_list) if use_general_cloud_optics else (ECRAD_IQC, ECRAD_IQI)
    if unknown := set(hyd_list) - {ECRAD_IQC, ECRAD_IQI, ECRAD_IQR, ECRAD_IQS, ECRAD_IQG}:
        raise ValueError(f"{name}: unknown hydrometeor index {sorted(unknown)} in hyd_list")

    _need(name, qc=qc, qi=qi)
    sw = _switches(cfg)
    # Shonk et al. (2010), cos**2 instead of |lat| (smooth over the equator)
    zcos_lat = _cos(_scm_angle(cfg, "lat_scm", lat))
    zdecorr = cfg.decorr_pole + (cfg.decorr_equator - cfg.decorr_pole) * zcos_lat * zcos_lat

    cloudy = sw.cgt(clc > clc_min, clc, clc_min)
    fraction = if_(cloudy, clc, 0.0)
    if icpl_reff == 0:
        if ECRAD_IQC in hyd_list:
            _need(name, acdnc=acdnc, fr_glac=fr_glac, fr_land=fr_land)
        clc_in = jnp.where(nonzero(cloudy), clc, 1.0)
        liwcfac = if_(cloudy, _G_PER_KG / clc_in * pres / temp / consts["rd"], 0.0)
        own = {ECRAD_IQC: lambda: (qc, reff_droplet(cfg, qc * liwcfac, acdnc, fr_land[:, None], fr_glac[:, None],
                                                    fact_reffc)),
               ECRAD_IQI: lambda: (qi, reff_crystal(cfg, qi * liwcfac))}
        # ICON keeps one index per type, the last one in the list (:483-493)
        types = [own[i]() if i in own and i not in hyd_list[n + 1:] else (None, None) for n, i in enumerate(hyd_list)]
    else:
        # gfortran's operand order differs between the general (:474) and the plain (:552-553) branch
        def clamp(x, lo, hi):
            capped = fmin_gf10(x, hi)
            hard = fmax_gf10(capped, lo) if use_general_cloud_optics else fmax_gf10(lo, capped)
            return _clamp(sw, hard, x, lo, hi)

        small = {ECRAD_IQC: ("reff_liq", qc, reff_liq, _REFF_LIQ_MIN, _REFF_LIQ_MAX),
                 ECRAD_IQI: ("reff_frz", qi, reff_frz, _REFF_FRZ_MIN, _REFF_FRZ_MAX)}
        large = {ECRAD_IQR: (("qr", qr), ("reff_rain", reff_rain)),
                 ECRAD_IQS: (("qs", qs), ("reff_snow", reff_snow)),
                 ECRAD_IQG: (("qg", qg), ("reff_graupel", reff_graupel))}
        types = []
        for i in hyd_list:
            if i in small:
                nm, q, reff, lo, hi = small[i]
                _need(name, **{nm: reff})
                types.append((q, clamp(reff, lo, hi)))
            else:
                _need(name, **dict(large[i]))
                (_, q), (_, reff) = large[i]
                seen = sw.cgt(q > _QCRIT_RAD, q, _QCRIT_RAD)
                fraction = if_(seen, 1.0, fraction)         # large hydrometeors fill the grid box
                types.append((if_(seen, q, 0.0), reff))

    if cfg.lcalculate_fsd:
        _need(name, fsd=fsd)
    if cfg.ecrad_check_input:                               # truncation errors above 1 (:575-583)
        fraction = _cap(sw, fmin_gf10(1.0, fraction), fraction, 1.0)
    return dict(decorrelation_length=zdecorr, fraction=fraction, mixing_ratio=tuple(q for q, _ in types),
                effective_radius=tuple(r for _, r in types), fractional_std=fsd if cfg.lcalculate_fsd else None)


# ---------------------------------------------------------------------------
# gases
# ---------------------------------------------------------------------------

def _gas_source(cfg, gas):
    irad = getattr(cfg, f"irad_{gas}")
    if irad not in _GAS_SOURCES[gas]:
        raise ValueError(f"ecrad_set_gas: irad_{gas} must be one of {sorted(_GAS_SOURCES[gas])}, got {irad!r}")
    return _GAS_SOURCES[gas][irad]


def ecrad_gas_units(cfg: IconEcradInterfaceConfig) -> dict:
    """Static: ``{gas: (unit, well mixed)}`` of every gas :func:`ecrad_set_gas` returns."""
    src = {g: _gas_source(cfg, g) for g in _GAS_SOURCES}
    out = {g: (s[0], s[1] in _WELL_MIXED) for g, s in src.items() if s is not None}
    return {**out, **{g: (_VOLUME, True) for g in _ZERO_GASES}}


def gas_profile(vmr_gas, pres, xp):
    """Volume mixing ratio decaying with height as tanh(ln p): ``vmr_gas`` near the surface,
    ``xp[0] * vmr_gas`` aloft, centre ``xp[1]`` [Pa]."""
    zx_m = (vmr_gas + xp[0] * vmr_gas) * 0.5
    zx_d = (vmr_gas - xp[0] * vmr_gas) * 0.5
    return (1.0 - (zx_d / zx_m) * _tanh(_log(pres / xp[1]) / xp[2])) * zx_m


def ecrad_set_gas(cfg: IconEcradInterfaceConfig, consts, *, pres, qv=None, o3=None, ext=None, ghg_mmr=None) -> dict:
    """``{gas: (ncol, nlev) mixing ratio}`` in the units of :func:`ecrad_gas_units`.

    ``qv`` (irad_h2o = 1) and ``o3`` (climatology or interactive) in kg/kg; ``ext`` maps a gas with
    irad = -1 to its external field [kg/kg]; ``ghg_mmr`` maps a gas with irad = 4 to its value [kg/kg]
    from the greenhouse-gas file.  irad_o3 = 11 (single-column input) puts no ozone.
    """
    name, out, dtype = "ecrad_set_gas", {}, jnp.result_type(pres, float)        # integer pressure: float output (vote D4)
    for gas in _GAS_SOURCES:
        spec = _gas_source(cfg, gas)
        if spec is None:
            continue
        source = spec[1]
        if source == "zero":
            value = 0.0
        elif source == "vmr":
            value = getattr(cfg, f"vmr_{gas}")
        elif source == "tanh":
            value = gas_profile(getattr(cfg, f"vmr_{gas}"), pres, consts[f"vpp_{gas}"])
        elif source == "field":
            field = {"h2o": "qv", "o3": "o3"}[gas]
            value = {"qv": qv, "o3": o3}[field]
            _need(name, **{field: value})
        else:
            table, label = (ext, "ext") if source == "ext" else (ghg_mmr, "ghg_mmr")
            value = (table or {}).get(gas)
            _need(name, **{f"{label}[{gas}]": value})
        out[gas] = jnp.broadcast_to(jnp.asarray(value, dtype), pres.shape)
    return {**out, **{g: jnp.zeros(pres.shape, dtype) for g in _ZERO_GASES}}


# ---------------------------------------------------------------------------
# fluxes
# ---------------------------------------------------------------------------

def transmissivity_in_band(weights, tr_band, cosmu0, mask):
    """Weighted sum over bands of ``tr_band`` (ncol, nband) / ``cosmu0`` on the lit columns, 0 elsewhere.
    ``weights`` = (0-based band indices, weights), static, in ICON's order."""
    mu = jnp.where(mask, cosmu0, 1.0)
    tr_wgt = jnp.zeros_like(cosmu0)
    for band, weight in zip(*weights, strict=True):
        tr_wgt = tr_wgt + stable_div(weight * tr_band[:, band], mu)
    return jnp.where(mask, tr_wgt, 0.0)


def ecrad_store_fluxes(cfg: IconEcradInterfaceConfig, flux, *, cosmu0, cosmu0mask, zsct, nir_weights, vis_weights,
                       par_weights) -> dict:
    """ICON's radiation diagnostics from ecRad's fluxes (``flux`` keyed by ecRad's component names,
    solar irradiance 1): net transmissivities (positive downward), diffuse fractions, LW net fluxes.

    ``cosmu0mask`` = sun above the horizon; ``zsct`` the solar constant [W/m^2] of the 3-D SW fluxes.
    """
    sw = _switches(cfg)
    mu = jnp.where(cosmu0mask, cosmu0, 1.0)

    def lit(x):
        return jnp.where(cosmu0mask, stable_div(x, mu), 0.0)

    sw_dn, sw_up, lw_dn, lw_up = (flux[k] for k in ("sw_dn", "sw_up", "lw_dn", "lw_up"))
    sw_dn_clear, sw_up_clear, lw_dn_clear, lw_up_clear = (
        flux[k] for k in ("sw_dn_clear", "sw_up_clear", "lw_dn_clear", "lw_up_clear"))
    out = dict(
        trsolall=jnp.where(cosmu0mask[:, None], stable_div(sw_dn - sw_up, mu[:, None]), 0.0),
        lwflxall=lw_dn - lw_up,
        lwflx_up_sfc_rs=lw_up[:, -1],
        lwflxclr_sfc=lw_dn_clear[:, -1] - lw_up_clear[:, -1],
        trsol_up_toa=lit(sw_up[:, 0]), trsol_up_sfc=lit(sw_up[:, -1]),
        trsol_dn_sfc_diff=lit(sw_dn[:, -1] - flux["sw_dn_direct"][:, -1]),
        trsolclr_sfc=lit(sw_dn_clear[:, -1] - sw_up_clear[:, -1]))
    fluxes_3d = dict(lwflx_up=(lw_up, None), lwflx_dn=(lw_dn, None), swflx_up=(sw_up, zsct), swflx_dn=(sw_dn, zsct),
                     lwflx_up_clr=(lw_up_clear, None), lwflx_dn_clr=(lw_dn_clear, None),
                     swflx_up_clr=(sw_up_clear, zsct), swflx_dn_clr=(sw_dn_clear, zsct))
    for k, (f, scale) in fluxes_3d.items():
        out[k] = None if not cfg.l_3d_rad_fluxes else f if scale is None else f * scale
    for k, w in (("nir", nir_weights), ("vis", vis_weights), ("par", par_weights)):
        total = transmissivity_in_band(w, flux["sw_dn_surf_band"], cosmu0, cosmu0mask)
        direct = transmissivity_in_band(w, flux["sw_dn_direct_surf_band"], cosmu0, cosmu0mask)
        out[f"trsol_{k}_sfc"] = total
        eps = jnp.finfo(total.dtype).eps
        ratio = direct / _limit(sw, fmax_gf10(total, eps), max_rel, total, eps)
        out[f"fr_{k}_sfc_diff"] = sw.pos(1.0 - fmin_gf10(1.0, ratio), 1.0 - ratio, 1.0)
    return out


def add_3d_diffuse_rad(cfg: IconEcradInterfaceConfig, consts, *, sw_dn, clc, pres, temp, cosmu0, fr_nir_sfc_diff,
                       fr_vis_sfc_diff, fr_par_sfc_diff, trsol_dn_sfc_diff) -> dict:
    """Extra diffuse surface radiation from sunlight reflected by scattered low clouds: the three diffuse
    fractions and the diffuse transmissivity after the correction (``sw_dn``: ecRad's half-level flux)."""
    sw = _switches(cfg)
    # low-level cloud cover, exponential-random overlap from level 2 down (level index 1)
    clc_up, clc_k = clc[:, :-1], clc[:, 1:]
    pres_frac = pres[:, 1:] / pres[:, -1:]
    low = sw.cgt(pres_frac > _DIFF3D_PRES_FRAC, pres_frac, _DIFF3D_PRES_FRAC)
    deltaz = ((pres[:, 1:] - pres[:, :-1]) / (pres[:, :-1] + pres[:, 1:])
              * (temp[:, :-1] + temp[:, 1:]) * consts["rd"] / consts["grav"])
    overlap = _exp(-deltaz / consts["zdecorr"])
    clc_ratio = stable_div(clc_up, _limit(sw, fmax_gf10(clc_k, _DIFF3D_EPSI), max_rel, clc_k, _DIFF3D_EPSI))
    alpha = _limit(sw, fmin_gf10(overlap, clc_ratio), min_rel, overlap, clc_ratio)
    w_max = sw.w["positive_part_rel_width"]

    def level(zcloud, x):
        low_k, c, a = x
        # one-sided: never above the hard maximum, so zcloud stays <= 1
        ccmax = fmax_gf10(c, zcloud) if w_max == 0 else max_c1(zcloud, c, 1.0 / w_max)
        ccran = c + zcloud - c * zcloud
        return if_(low_k, a * ccmax + (1.0 - a) * ccran, zcloud), None

    zcloud, _ = jax.lax.scan(level, jnp.zeros(cosmu0.shape, jnp.result_type(cosmu0, alpha)), (low.T, clc_k.T, alpha.T))

    lit = cosmu0 > _DIFF3D_COSMU0_MIN
    mu = jnp.where(lit, cosmu0, 1.0)
    clear = 1.0 - zcloud
    corr = cfg.tune_difrad_3dcont * zcloud * (clear * clear)
    out = {k: jnp.where(lit, _cap(sw, fmin_gf10(fr + corr, 1.0), fr + corr, 1.0), fr) for k, fr in (
        ("fr_nir_sfc_diff", fr_nir_sfc_diff), ("fr_vis_sfc_diff", fr_vis_sfc_diff),
        ("fr_par_sfc_diff", fr_par_sfc_diff))}
    total = sw_dn[:, -1] / mu
    diffuse = trsol_dn_sfc_diff + corr * sw_dn[:, -1] / mu
    out["trsol_dn_sfc_diff"] = jnp.where(
        lit, _cap(sw, fmin_gf10(diffuse, total), diffuse, total), trsol_dn_sfc_diff)
    return out


# ---------------------------------------------------------------------------
# aerosol
# ---------------------------------------------------------------------------

def _species_sum(terms):
    total = terms[0]
    for t in terms[1:]:                                     # Fortran order, left to right
        total = total + t
    return total


def nwp_ecrad_prep_aerosol_tegen(zaeq, scal_abs, scal_sct, scal_asy, *, n_bands_lw: int, n_bands_sw: int,
                                 do_lw: bool = True, do_sw: bool = True) -> dict:
    """Band optical depth, single-scattering albedo and asymmetry factor (ncol, nlev, nband) of the five
    Tegen species: ``zaeq`` = ICON's zaeq1 .. zaeq5, a sequence of five (ncol, nlev) arrays, the 550 nm optical
    depth per layer of the continental, maritime, desert, urban and stratospheric background aerosol; ``scal_*``
    (n_bands_lw + n_bands_sw, 5) the band factors, LW bands first.
    LW: absorption only.  All levels are computed (ICON calls it with ``slev = 1``)."""
    zaeq = [z[..., None] for z in zaeq]

    def tau(table, bands):
        return [z * table[bands, i] for i, z in enumerate(zaeq)]

    out = dict.fromkeys(("od_lw", "ssa_lw", "g_lw", "od_sw", "ssa_sw", "g_sw"))
    if do_lw:
        od = _species_sum(tau(scal_abs, slice(0, n_bands_lw)))
        out.update(od_lw=od, ssa_lw=jnp.zeros_like(od), g_lw=jnp.zeros_like(od))
    if do_sw:
        bands = slice(n_bands_lw, n_bands_lw + n_bands_sw)
        tau_abs = _species_sum(tau(scal_abs, bands))
        scattering = tau(scal_sct, bands)
        tau_sca = _species_sum(scattering)
        asymmetry = _species_sum([t * scal_asy[bands, i] for i, t in enumerate(scattering)])
        out.update(od_sw=tau_abs + tau_sca, ssa_sw=stable_div(tau_sca, tau_abs + tau_sca),
                   g_sw=stable_div(asymmetry, tau_sca))
    return out
