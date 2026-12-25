"""ICON NWP diagnostics driver (``src/atm_phy_nwp/mo_nwp_diagnosis.f90``): the arithmetic it does once per column.

Port of ICON release-2026.10-public (7de853356c).  Standalone kernels: nothing is wired, nothing here changes a model state.
ICON's six routines are split by quantity:

* ``nwp_statistics``: :func:`nwp_statistics` (precipitation rates, running extremes, time average or accumulation of fluxes);
* ``calc_filtered_gusts``: :func:`filtered_gusts` (10-minute mean wind and the gust built on it);
* ``calc_gs_tke``: :func:`grid_scale_tke` (running mean and variance of the wind);
* ``calc_moist_integrals``: :func:`layer_mass`, :func:`column_integral`, :func:`overlap_height_factor`, :func:`cloud_cover`;
* ``nwp_diag_for_output``: :func:`convective_heights`, :func:`dry_convection_top`, :func:`freezing_level`, :func:`surface_drag`,
  :func:`boundary_layer_height`;
* ``calcmod``: :func:`cloud_depth`, :func:`modified_cloud_cover`.

Order in ICON: each physics step runs the filtered gusts (only for ``itune_gust_diag = 4``, not its default), the grid-scale TKE
(only if switched on), the moist integrals (only in large-eddy runs), then the statistics, which read the new gust; each output
step runs the moist integrals, the heights, then ``calcmod``.

Hard form (``config._replace(**ICON_NWP_DIAGNOSIS_HARD_LIMIT)``, all widths 0) = the compiled ICON bitwise on the banked calls, with
glibc's ``exp``, ``log`` and ``cos`` and the XLA flags of ``.physics-validator/icon_oracle/nwp_diagnosis_column/port/compare_port.py``.
As shipped (JAX's own functions, no flags, fp64, CPU) the hard form is within 6e-16 of each array's largest value.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5).  Four widths, plus those of the nested gust formula (``icon_nwp_util_phys``):

* ``temperature_width_K`` (0.1 K): 0 C level, buoyancy of the dry parcel, freezing rain, extreme 2 m temperatures;
* ``comparison_rel_width`` (0.01): critical Richardson number, saturation of the parcel, cloud cover 0.5;
* ``limiter_rel_width`` (0.01): MIN and MAX with a limit (calibration, floors, cloud depth, gust limit), two-sided;
* ``positive_part_rel_width`` (0.01): MAX(0, x) and the larger or smaller of two model values (running extremes, covers, overlap
  parameter, limit of the total cover), one-sided.

At an exact tie the default gives ICON's answer except at a two-sided MIN or MAX; so layers of equal cover, unless it is near ICON's floor
of 1e-7, overlap as in ICON, and the calibration leaves a total of 1 at 1.  The band of the larger of two values is empty where both are
0 (no rain so far): an isolated kink there, with ICON's value and derivative 1.  Level searches: every level's test becomes a weight, the
weights run through ICON's search as if the tests were independent, and the result is the mean of the per-level answers; one level counts
outside the bands.

KNOWN DIFFERENCES from ICON at the default widths, per column in ``tests/atmosphere/icon_nwp_diagnosis_smooth_gaps.json``.  Largest gaps
on the banked columns, which include columns built inside each band (switch by switch in RULES.md):

* top of dry convection 1.8 km: where the parcel is buoyant by less than 0.1 K at the first level, "no dry convection" takes part in the
  mean, and ICON writes 0 m above sea level for that: over ground at 2490 m the default gives 847 m where ICON has 2615 m, or 0 if the
  parcel is a little colder.  Do not read values below the surface as heights.  Elsewhere a part of one layer (200 m);
* 0 C level 1.2 km: a warm nose within 0.1 K below 0 C counts in part.  The flag -999 (``itype_hzerocl = 2``) is never mixed with a
  height: it stands exactly where ICON writes it, so the output still jumps there;
* boundary-layer height 15 m (one layer of the designed grid);
* modified cloud cover 0.47: a cloud with cover 0.49 ... 0.5 counts in part as significant; 0.001 by the corner of ICON's cosine at a
  cloud base of 200 hPa.  Cloud covers 0.003, cloud depth 0.0025;
* the gaps of searches and covers grow with the number of levels that lie inside one band at once (RULES.md; not in the bank): a melting
  layer of 500 m, ten levels less than 0.1 K below 0 C, moves the 0 C level by up to that depth, and an isothermal column just below 0 C
  gets a level that ICON does not find; ten layers of cover 0.495 make a modified cover of 0.4945 where ICON has 0; covers are 0.02 off
  at worst in 90 layers of 25 m, where the cover grows downward in most layers at about the rate at which the overlap decays;
* gust 0.25 % where it is within 1 % of its limit (0.33 m/s at 130 m/s), extreme gust 0.09 m/s, extreme temperatures 0.015 K (never beyond ICON's extreme, never inside the old one);
* freezing rain: up to all the rain of a step, which counts in part within 0.1 K of ICON's limits; the gaps of the steps add up in the
  sum, each with its sign;
* direct shortwave: at most 4/27 % of the norm of its three terms, floor 1e-10 W/m^2 (0.15 W/m^2 for 50, 80 and 30 W/m^2).

Invariants.  Covers stay in [0, 1] and a running extreme between its old value and ICON's.  Diffuse + direct = global shortwave holds at
every width.  Broken inside the bands: a cover, before the calibration, can be less than that of one of its layers, by at most 4/27 % of
the sum of the two (0.003); global - upward = net shortwave, which ICON keeps wherever its direct flux is not cut at 0, misses by the
gap of the direct flux.

Not smoothed, because they do not depend on the traced state: tests on time and on heights, the mountain, land and lake masks.  The level
indices ``mbas_con``, ``mtop_con`` and ``ktop_envel`` do depend on it in the ICON schemes that find them; here they are integer inputs, no
derivative passes through them.  Heights are fixed fields in ICON; a caller that traces them gets ICON's kinks in them.

Not ported (RULES.md, scope): land accumulations, latent heat of bare soil and plants, ``t_ice`` (surface model), the calls of
other units (snow limit, CAPE / CIN, showalter and lifted index, cloud top, precipitation type, weather code), and the
maximum-random overlap that ICON keeps as dead code (``diagnostics.cloud_overlap.maximum_random_overlap`` gives it).

Conventions.  Arrays are ``[ncol, nlev]`` (half levels ``nlev + 1``), of one floating-point type, level 0 = model top; every column is computed.  LEVEL INDICES
passed as arguments are ICON's 1-based values.  Heights are above sea level.  Net and downward radiative fluxes are positive
downward, upward ones positive upward; the other fluxes keep the caller's sign (ICON: positive downward).  Times are seconds
since the start of the run.  ``start=True`` is ICON's starting step (``p_sim_time <= 1e-6``): the caller decides it, so the
time itself may be traced.  Settings ICON does not know raise ``ValueError`` (ICON runs on: another ``itype_hzerocl`` acts as 1).

What ICON's formulas do, kept as they are: the boundary-layer height is the UPPERMOST level where the bulk Richardson number
passes 0.28 (0 if the start level is still below), and that number uses the wind speed at the level itself, not the
difference to the lowest level; high cloud cover is not calibrated; the grid-scale TKE is half the population variance;
the starting step sets the averaged wind but leaves the gust untouched.

Every MIN / MAX has gfortran 10.2's operand order, read per call site from the disassembly (``banked/minmax_sites.txt``); it
shows only on signed zeros and NaN.  It is not the order of the Fortran text: ``MAX(1.e-6, t)`` is compiled both ways.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig, icon_cloud_cover_constants
from legoesm.atmosphere.physics.icon_nwp_util_phys import ICON_NWP_UTIL_PHYS_HARD_LIMIT, IconNwpUtilPhysConfig, nwp_dyn_gust
from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import icon_aes_specific_humidity
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches, and_, as_weight, clip_q, fmax_gf10, fmin_gf10, if_, or_, tetens_vapor_pressure)
from legoesm.atmosphere.physics.radiation.ecrad_ifs.mcica_solvers import seqsum
from legoesm.core.profile_metrics import safe_sqrt_nan
from legoesm.core.smooth import max_c1, min_c1, positive_part_rel, smooth_max_c1, stable_div, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON NWP column diagnostics (release-2026.10 mo_nwp_diagnosis.f90): column integrals and overlapped cloud cover, "
        "convective, freezing-level and boundary-layer heights, running averages of fluxes, wind, gusts and grid-scale TKE."
    ),
    "inputs": {
        "u/v/w": "m/s", "temp/tempv/theta_v": "K", "pres/pres_ifc": "Pa", "z_mc/z_ifc": "m above sea level", "rho": "kg/m^3",
        "qv/tracer": "kg/kg (specific)", "clc": "1", "lat": "rad", "fluxes": "W/m^2, kg/m^2/s or N/m^2", "precipitation rates": "kg/m^2/s",
        "precipitation sums": "kg/m^2", "tke": "m^2/s^2", "dt/p_sim_time": "s",
    },
    "outputs": {
        "cloud cover, cloud depth": "1", "column integrals": "kg/m^2", "heights": "m", "averaged fluxes": "as the flux",
        "accumulated fluxes": "flux times s", "gust": "m/s", "gs_tke": "m^2/s^2", "surface drag": "Pa",
    },
    "sign_convention": (
        "Level 0 = model top. Net and downward radiative fluxes positive downward, upward fluxes positive upward: down = net + up. "
        "Turbulent fluxes keep the sign of the input (ICON: positive downward). w positive up. Diagnostics only, no tendency."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c src/atm_phy_nwp/mo_nwp_diagnosis.f90",
    "idealized_test": (
        "tests/atmosphere/test_icon_nwp_diagnosis.py: bitwise vs the compiled oracle (gfortran 10.2 -O0) on the 52 banked calls at the "
        "hard limit (fixed XLA flags, glibc exp / log / cos); tests/atmosphere/test_icon_nwp_diagnosis_smooth.py: RULE 5 stored gaps, "
        "check_grads per switch, the searches against an enumeration of all outcomes."
    ),
}

__param_spec__ = {
    "IconNwpDiagnosisConfig": {
        "scheme_key": "atm.icon.IconNwpDiagnosisConfig",
        "excluded": {
            "max_calibfac_clcl": "ICON namelist tuning; tiers/bounds pending, as the other ICON ports",
            "decorr_pole_m": "ICON namelist tuning; tiers/bounds pending, as the other ICON ports",
            "decorr_equator_m": "ICON namelist tuning; tiers/bounds pending, as the other ICON ports",
            "tune_gustlim_fac": "ICON namelist tuning; tiers/bounds pending, as the other ICON ports",
            "ff10m_interval_s": "averaging interval of an output field: convention, not a closure",
            "gstke_interval_s": "averaging interval of an output field: convention, not a closure",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
        "params": {},
    },
}

# --- ICON constants (mo_physical_constants) ---
_TMELT = constants.T_freeze
_GRAV_O_CPD = constants.g_icon / constants.c_pd
_VTMPC1 = constants.R_v / constants.R_d_icon - 1.0
_UNDEF = -999.0                                      # zundef: no dry convection, no 0 C level [m]
# --- running averages ---
_ELAPSED_MIN = 1.0e-6                                # floor of the elapsed time [s]
_T_FREEZING_RAIN = _TMELT - 0.5                      # Tm05 [K]
_FLUX2_MIN = 1.0e-20                                 # smooth form only: floor of a squared flux [(W/m2)^2]
_MASK_MIN, _MASK_RANGE = 0.25, 0.75                  # mountain mask from which the envelope wind counts [1]
_FF_LIM, _FF_LIM_RANGE = 30.0, 15.0                  # 10 m wind over which the gust limit tightens [m/s]
# --- cloud cover (Hogan and Illingworth 2000; Shonk et al. 2010) ---
_EPS_CLC = 1.0e-7                                    # eps_clc
_Z_DECORR = 3000.0                                   # nominal height below which the decorrelation length shrinks [m]
_DECORR_0, _DECORR_SLOPE, _DECORR_REF = 800.0, 0.4, 0.0005     # [m], [1], [1/m]
_CALIBFAC_SEA, _CALIBFAC_MID_LAND = 1.5, 3.0         # largest calibration factors; low cloud over land: configuration
_CLCT_MIN_CALIB = 0.05
# --- convection, boundary layer ---
_NO_CONVECTION = -500.0                              # value of all four fields without (deep enough) convection
_MIN_DEPTH = 100.0                                   # [m]
_PARCEL_EXCESS = 0.25                                # [K]
_DRY_TOP_MAX = 3000.0                                # above the surface [m]
_RI_CRIT = 0.28
_WIND2_MIN = 1.0e-6                                  # [m2/s2]
# --- calcmod ---
_P_DEPTH = 700.0e2                                   # pressure depth of a full cloud [Pa]
_CLC_SIGNIFICANT = 0.5                               # clct_min
_CLC_STEP_MIN = 0.001
_P_BASE_MIN, _P_BASE_MAX = 200.0e2, 600.0e2          # cloud base pressure: cover ignored above, kept below [Pa]
_COS_FACTOR = 0.5 * math.pi / (_P_BASE_MIN - _P_BASE_MAX)

_exp, _log, _cos = jnp.exp, jnp.log, jnp.cos         # hooks: the oracle comparison swaps in glibc's


class IconNwpDiagnosisConfig(NamedTuple):
    """Settings; defaults are ICON's namelist defaults (mo_nwp_tuning_nml.f90:556-564, mo_radiation_nml.f90:305, mo_io_nml.f90:223-249,
    mo_nwp_phy_nml.f90:252), except ``gust``: ICON's default ``itune_gust_diag`` is 1, and then it does not run :func:`filtered_gusts`."""
    # --- cloud cover ---
    lcalib_clcov: bool = True               # height-dependent overlap and calibration of the cover
    max_calibfac_clcl: float = 4.0          # largest calibration factor of low cloud over land [1]
    decorr_pole_m: float = 2000.0           # decorrelation length of the cloud overlap at the poles
    decorr_equator_m: float = 2000.0
    # --- running averages ---
    lflux_avg: bool = True                  # time average (else accumulation) of the fluxes
    gust: IconNwpUtilPhysConfig = IconNwpUtilPhysConfig(itune_gust_diag=4)      # the only value filtered_gusts takes
    tune_gustlim_fac: float = 0.0           # weight of the gust limit, 0 = no limit [1]
    ff10m_interval_s: float = 600.0         # averaging interval of the 10 m wind
    gstke_interval_s: float = 3600.0        # averaging interval of the grid-scale TKE
    # --- output ---
    itype_hzerocl: int = 1                  # no 0 C level: 1 surface height, 2 -999, 3 extrapolated with 6.5 K/km
    itype_satpres: int = 1                  # ICON itype_satpres_coeffs: 1 DWD, 2 IFS
    # --- RULE 5 widths (0 = ICON's hard form); the gust formula has its own in ``gust`` ---
    temperature_width_K: float = 0.1        # 0 C level, buoyancy of the dry parcel, freezing rain, extreme temperatures
    comparison_rel_width: float = 0.01      # critical Richardson number, saturation of the parcel, cloud cover 0.5
    limiter_rel_width: float = 0.01         # MIN and MAX with a limit
    positive_part_rel_width: float = 0.01   # MAX(0, x), larger or smaller of two model values


NWP_DIAGNOSIS_WIDTH_FIELDS = ("temperature_width_K", "comparison_rel_width", "limiter_rel_width", "positive_part_rel_width")
# config._replace(**this): ICON
ICON_NWP_DIAGNOSIS_HARD_LIMIT = {**dict.fromkeys(NWP_DIAGNOSIS_WIDTH_FIELDS, 0.0),
                                 "gust": IconNwpUtilPhysConfig(itune_gust_diag=4, **ICON_NWP_UTIL_PHYS_HARD_LIMIT)}


class IconStatisticsSetup(NamedTuple):
    """Static switches of :func:`nwp_statistics` (ICON's switch in brackets)."""
    start: bool = False                     # starting step
    turb: bool = True                       # turbulence was called (lcall_phy_jg(itturb))
    rad: bool = True                        # radiative heating was called (lcall_phy_jg(itradheat))
    convection: bool = True                 # inwp_convection > 0
    extra_avg: bool = False                 # lcalc_extra_avg: orographic and resolved drag
    slope_rad: bool = False                 # islope_rad > 0: shaded and slope-corrected radiation
    tot_pr_max: bool = False                # the last four: field is in the output list
    kef_hail_max_s: bool = False
    ke_hail_s: bool = False
    freez_rain_prec: bool = False


class IconGustState(NamedTuple):
    u_10m_a: jax.Array                      # running averages since the last reset [m/s]
    v_10m_a: jax.Array
    tcm_a: jax.Array                        # of the momentum transfer coefficient [1]
    dyn_gust: jax.Array                     # [m/s]


class IconTkeState(NamedTuple):
    pop_mean: jax.Array                     # running mean of (u, v, w), [ncol, nlev, 3], [m/s]
    pop_var: jax.Array                      # sum of the squared departures [m2/s2]
    sgs_tke: jax.Array                      # running averages on half levels
    avg_edr: jax.Array
    gs_tke: jax.Array                       # grid-scale TKE of the last complete interval [m2/s2]


class IconCloudCover(NamedTuple):
    clct: jax.Array                         # total, high, middle, low cover [1]
    clch: jax.Array
    clcm: jax.Array
    clcl: jax.Array


class IconConvectiveHeights(NamedTuple):
    hbas_con: jax.Array                     # base and top height [m] and pressure [Pa]; -500 without convection
    htop_con: jax.Array
    pbas_con: jax.Array
    ptop_con: jax.Array


# {running average or sum: instantaneous flux}, ICON's component names
TURB_FLUXES = {"alhfl_s": "lhfl_s", "ashfl_s": "shfl_s", "aqhfl_s": "qhfl_s", "aumfl_s": "umfl_s", "avmfl_s": "vmfl_s"}
EXTRA_FLUXES = {"astr_u_sso": "str_u_sso", "astr_v_sso": "str_v_sso", "adrag_u_grid": "drag_u_grid", "adrag_v_grid": "drag_v_grid"}
RAD_FLUXES = {
    "swflxsfc_a": "swflxsfc", "swflxclrsfc_a": "swflxclr_sfc", "asodifd_s": "swflx_dn_sfc_diff", "asodifu_s": "swflx_up_sfc",
    "lwflxsfc_a": "lwflxsfc", "lwflxclrsfc_a": "lwflxclr_sfc", "athu_s": "lwflx_up_sfc", "swflxtoa_a": "swflxtoa",
    "lwflxtoa_a": "lwflxall", "asod_t": "flxdwswtoa", "aswflx_par_sfc": "swflx_par_sfc"}
SLOPE_FLUXES = {
    "swflxsfc_a_os": "swflxsfc_os", "swflxsfc_a_tan_os": "swflxsfc_tan_os", "asodifu_s_os": "swflx_up_sfc_os",
    "asodifu_s_tan_os": "swflx_up_sfc_tan_os", "aswflx_par_sfc_tan_os": "swflx_par_sfc_tan_os"}


# ---------------------------------------------------------------- switches
def _switches(cfg):
    widths = {k: getattr(cfg, k) for k in NWP_DIAGNOSIS_WIDTH_FIELDS}
    for k, v in widths.items():
        validate_smoothing_width(f"IconNwpDiagnosisConfig.{k}", v)
    return Switches(widths)


def _max(sw, a, b):
    """MAX of a value and a limit, compiled as ``(a > b) ? a : b``; smooth: C1 on both sides, never below MAX."""
    return fmax_gf10(a, b) if sw.w["limiter_rel_width"] == 0 else sw.max(a, b)


def _min(sw, a, b):
    """MIN of a value and a limit, compiled as ``(a < b) ? a : b``; smooth: C1 on both sides, never above MIN."""
    return fmin_gf10(a, b) if sw.w["limiter_rel_width"] == 0 else sw.min(a, b)


def _larger(sw, old, new):
    """MAX of two model values.  Smooth: ``old`` plus the C1 positive part of ``new - old``, so never above MAX and never below
    ``old``: a running maximum neither creeps nor sinks, and a cover does not exceed 1.  0 and 0 (no rain so far): the band is empty,
    ``new`` with derivative 1 as in ICON, an isolated kink."""
    width = sw.w["positive_part_rel_width"]
    if width == 0:
        return fmax_gf10(old, new)
    rise, scale = new - old, jnp.abs(old) + jnp.abs(new)
    return jnp.where(rise >= width * scale, new, old + positive_part_rel(rise, scale, width))


def _smaller(sw, old, new):
    """MIN of two model values, as :func:`_larger`: exact where ``old`` is the smaller one and at the tie, else between MIN and ``old``."""
    return -_larger(sw, -old, -new)


# ---------------------------------------------------------------- running averages
def time_average(old, new, weight):
    """Running average (``mo_statistics.f90`` ``time_avg``); ``weight`` = time step / elapsed time."""
    return (1.0 - weight) * old + weight * new


def nwp_statistics(cfg: IconNwpDiagnosisConfig, fields: dict, *, dt, p_sim_time, setup: IconStatisticsSetup = IconStatisticsSetup()):
    """Precipitation rates, running extremes and averaged or accumulated fluxes since the start of the run.

    ``fields``: ICON's component names -> arrays ``[ncol]`` (``lwflxall`` ``[ncol, levels]``, level 0 = top of the atmosphere): the
    instantaneous fields and the previous value of every running one.  Returns the fields ICON writes for this ``setup``.
    A missing field raises ``KeyError``.  An average keeps the unit of its flux, an accumulation (``lflux_avg=False``) is flux times
    seconds.  ICON's time loop, here the caller, resets the running extremes at intervals of their own (``mo_nwp_phy_state.f90``):
    ``gust10``, ``tot_pr_max``, ``kef_hail_max_s`` to 0, ``tmax_2m`` to -999, ``tmin_2m`` to 999."""
    f, out, sw = fields, {}, _switches(cfg)
    rate = f["prec_gsp_rate"]
    if setup.convection:
        rate = rate + f["rain_con_rate_corr"] + f["snow_con_rate_corr"]
    out["tot_prec_rate"] = rate
    gust = f["dyn_gust"] + f["con_gust"]
    if setup.start:
        out.update(gust10=gust, tmax_2m=f["t_2m"], tmin_2m=f["t_2m"])
        if setup.tot_pr_max:
            out["tot_pr_max"] = rate
        if setup.kef_hail_max_s:
            out["kef_hail_max_s"] = f["kef_hail_s"]
        return out

    elapsed = fmax_gf10(p_sim_time, _ELAPSED_MIN)
    per_second, weight = 1.0 / elapsed, dt / elapsed
    out["gust10"] = _larger(sw, f["gust10"], gust)
    out["tot_prec"] = f["prec_gsp"] + f["prec_con"]
    out["tot_prec_d"] = f["prec_gsp_d"] + f["prec_con_d"]
    out["tot_prec_rate_avg"] = out["tot_prec"] * per_second
    out["prec_gsp_rate_avg"] = f["prec_gsp"] * per_second
    out["prec_con_rate_avg"] = f["prec_con"] * per_second
    if setup.tot_pr_max:
        out["tot_pr_max"] = _larger(sw, f["tot_pr_max"], rate)
    if setup.kef_hail_max_s:
        out["kef_hail_max_s"] = _larger(sw, f["kef_hail_max_s"], f["kef_hail_s"])
    if setup.ke_hail_s:
        out["ke_hail_s"] = f["ke_hail_s"] + f["kef_hail_s"] * dt
    if setup.freez_rain_prec:
        cold = [sw.tgt(f[k] < _T_FREEZING_RAIN, _T_FREEZING_RAIN - f[k]) for k in ("t_2m", "t_g", "t_s")]
        frost = [sw.tle(f[k] <= _TMELT, f[k] - _TMELT) for k in ("t_2m", "t_g")]
        freezing = or_(or_(cold[0], or_(cold[1], cold[2])), and_(*frost))
        rain = if_(freezing, f["rain_gsp_rate"] + f["rain_con_rate_corr"], 0.0)
        out["freez_rain_prec"] = f["freez_rain_prec"] + rain * dt

    def running(table):
        for avg, inst in table.items():
            x = f[inst][:, 0] if inst == "lwflxall" else f[inst]
            out[avg] = time_average(f[avg], x, weight) if cfg.lflux_avg else f[avg] + x * dt

    def direct(net, diffuse_up):
        """Direct downward shortwave from the net flux and the two diffuse ones."""
        net, down, up = out[net], out["asodifd_s"], out[diffuse_up]
        x = net - down + up
        # relative to the norm of the terms: smooth where one of them is 0; the floor keeps it so at night, in float32 too
        return sw.pos(fmax_gf10(x, 0.0), x, jnp.sqrt(net * net + down * down + up * up + _FLUX2_MIN))

    if setup.turb:                                     # extremes over the surface tiles
        width = sw.w["temperature_width_K"]            # smooth: never beyond ICON's extreme nor inside the old one, as _larger
        warmest, coldest = f["t_tilemax_inst_2m"], f["t_tilemin_inst_2m"]
        out["tmax_2m"] = fmax_gf10(warmest, f["tmax_2m"]) if width == 0 else max_c1(warmest, f["tmax_2m"], 1.0 / width)
        out["tmin_2m"] = fmin_gf10(coldest, f["tmin_2m"]) if width == 0 else min_c1(coldest, f["tmin_2m"], 1.0 / width)
        running(TURB_FLUXES)
        if setup.extra_avg:
            running(EXTRA_FLUXES)
    if setup.rad:
        running(RAD_FLUXES)
        out["athd_s"] = out["lwflxsfc_a"] + out["athu_s"]                   # net + up = down
        out["asou_t"] = out["asod_t"] - out["swflxtoa_a"]                   # down - net = up
        out["asodird_s"] = direct("swflxsfc_a", "asodifu_s")
        out["asod_s"] = out["asodifd_s"] + out["asodird_s"]
        if setup.slope_rad:
            running(SLOPE_FLUXES)
            for s in ("os", "tan_os"):
                out[f"asodird_s_{s}"] = direct(f"swflxsfc_a_{s}", f"asodifu_s_{s}")
                out[f"asod_s_{s}"] = out["asodifd_s"] + out[f"asodird_s_{s}"]
    return out


def _interval(dt, p_sim_time, prev_reset, interval):
    """Weight of the new value in an average since ``prev_reset``, and whether the interval is complete after this step."""
    since = p_sim_time - prev_reset
    return dt / fmax_gf10(_ELAPSED_MIN, since), since + 0.5 * dt >= interval


def filtered_gusts(cfg: IconNwpDiagnosisConfig, state: IconGustState, u_10m, v_10m, tcm, u, v, mask_mtnpoints_g, fr_water, gust_lim,
                   ktop_envel=None, *, dt, p_sim_time, prev_reset=0.0, start: bool = False) -> IconGustState:
    """10 m wind averaged since ``prev_reset`` and, when the interval is complete, the dynamic gust built on it [m/s].

    On mountain points (``mask_mtnpoints_g`` > 0.25) the average takes part of the wind one level above the top of the
    sub-grid orography envelope, ``ktop_envel`` (1-based level, at least 2; ``None``: no orography scheme, lowest level).
    ``gust_lim`` [m/s] limits the gust where ``cfg.tune_gustlim_fac > 0``.  The caller sets the averages to 0 at a reset, as ICON's
    reset action does (``mo_nh_stepping.f90:1709``); ``dyn_gust`` keeps its value (only the running maximum ``gust10`` is reset)."""
    if cfg.gust.itune_gust_diag != 4:
        raise ValueError(f"filtered_gusts needs IconNwpDiagnosisConfig.gust.itune_gust_diag = 4, got {cfg.gust.itune_gust_diag!r}")
    if start:
        return IconGustState(u_10m, v_10m, tcm, state.dyn_gust)
    weight, complete = _interval(dt, p_sim_time, prev_reset, cfg.ff10m_interval_s)
    nlev = u.shape[1]
    if ktop_envel is None:
        u_env, v_env = u[:, -1], v[:, -1]
    else:
        k = jnp.where(ktop_envel < nlev, ktop_envel - 2, nlev - 1)[:, None]
        u_env, v_env = (jnp.take_along_axis(x, k, axis=1)[:, 0] for x in (u, v))
    mtn = fmin_gf10(fmax_gf10(mask_mtnpoints_g - _MASK_MIN, 0.0) / _MASK_RANGE, 1.0)
    u_a = time_average(state.u_10m_a, u_10m + mtn * (u_env - u_10m), weight)
    v_a = time_average(state.v_10m_a, v_10m + mtn * (v_env - v_10m), weight)
    tcm_a = time_average(state.tcm_a, tcm, weight)
    # ICON hands the lowest-level wind to both wind arguments: the envelope term of the gust is 0 here
    low = u[:, -1], v[:, -1]
    gust = nwp_dyn_gust(cfg.gust, u_a, v_a, tcm_a, *low, *low, fr_water, mtn)
    if cfg.tune_gustlim_fac > 0.0:
        sw, ff = _switches(cfg), safe_sqrt_nan(u_a * u_a + v_a * v_a)
        x = (_FF_LIM - ff) / _FF_LIM_RANGE
        x = clip_q(sw, fmax_gf10(0.0, x), x, (_FF_LIM + ff) / _FF_LIM_RANGE)
        fac = cfg.tune_gustlim_fac + 0.5 * _min(sw, x, 1.0) * mtn
        gust = _min(sw, ff + fac * (gust_lim - ff), gust)
    return IconGustState(u_a, v_a, tcm_a, jnp.where(complete, gust, state.dyn_gust))


def grid_scale_tke(cfg: IconNwpDiagnosisConfig, state: IconTkeState, u, v, w, tke, edr, *, dt, p_sim_time, prev_reset=0.0,
                   start: bool = False) -> IconTkeState:
    """Turbulent kinetic energy of the resolved wind fluctuations since ``prev_reset`` [m2/s2] (Welford's running variance).

    ``w`` (positive up), ``tke`` and the dissipation rate ``edr`` are on half levels; ``w`` at the upper interface of a layer
    counts for that layer.  The starting step sets every field to 0; so does the caller at a reset (ICON's reset action)."""
    if start:
        return jax.tree.map(jnp.zeros_like, state)
    weight, complete = _interval(dt, p_sim_time, prev_reset, cfg.gstke_interval_s)
    wind = jnp.stack([u, v, w[:, :-1]], axis=2)
    departure = wind - state.pop_mean
    mean = state.pop_mean + departure * weight
    var = state.pop_var + departure * (wind - mean)
    gs_tke = 0.5 * weight * (var[..., 0] + var[..., 1] + var[..., 2])
    return IconTkeState(mean, var, time_average(state.sgs_tke, tke, weight), time_average(state.avg_edr, edr, weight),
                        jnp.where(complete, gs_tke, state.gs_tke))


# ---------------------------------------------------------------- column integrals and cloud cover
def _sum_down(x):
    """Sum over the levels from the top down, from ICON's start value +0."""
    return 0.0 + seqsum(x, 1)


def _index(name, level, last):
    """0-based index of ICON's ``level``, which must be 1 ... ``last``: 0 and below would slice from the wrong end without an error."""
    if not 1 <= level <= last:
        raise ValueError(f"{name} must be between 1 and {last}, got {level!r}")
    return level - 1


def layer_mass(ddqz_z_full, rho, deepatmo_vol_mc):
    """Mass of each layer [kg/m2]; ``deepatmo_vol_mc`` ``[nlev]``: volume factor of a deep atmosphere (1 for a shallow one)."""
    return ddqz_z_full * rho * deepatmo_vol_mc


def column_integral(mass, q, first_level: int = 1):
    """``sum(mass * q)`` from ``first_level`` (1-based) down [kg/m2 for a specific mass ``q``]; ``q`` may have a trailing species axis."""
    mass = mass if q.ndim == 2 else mass[..., None]
    return _sum_down((mass * q)[:, _index("first_level", first_level, mass.shape[1]):])


def overlap_height_factor(cfg: IconNwpDiagnosisConfig, vct_a, nlev: int, nshift_total: int = 0):
    """``[nlev]``: factor of the decorrelation length, below 1 under 3000 m nominal height.

    ``vct_a``: nominal half-level heights [m], decreasing; ``nshift_total``: levels of the parent grid above a nest."""
    z = jnp.asarray(vct_a)[nshift_total:nshift_total + nlev + 1]
    z = 0.5 * (z[:-1] + z[1:])
    return jnp.where((z < _Z_DECORR) & cfg.lcalib_clcov, (_DECORR_0 + _DECORR_SLOPE * z) * _DECORR_REF, 1.0)


def _calibrated(sw, cover, factor):
    """``MIN(factor * cover, MAX(1e-7, cover) ** ((1 + cover) / 2))`` as ICON writes it."""
    return _min(sw, _exp((1.0 + cover) / 2.0 * _log(_max(sw, cover, _EPS_CLC))), factor * cover)


def _overlap_parameter(sw, c_above, c, dz, length):
    """1 maximum, 0 random overlap of two neighbouring layers; in ICON never more than the ratio of their covers."""
    return _smaller(sw, _exp(-dz / length), c_above / _max(sw, c, _EPS_CLC))        # smooth: exact in thin layers of equal cover


def cloud_cover(cfg: IconNwpDiagnosisConfig, clc, z_mc, lat, height_factor, k400, k800, fr_land, fr_lake, *,
                kstart_moist: int = 1) -> IconCloudCover:
    """Total, high, middle and low cloud cover [1] by generalised overlap (Hogan and Illingworth 2000).

    Two neighbouring layers overlap at random the more, the further apart they are relative to a decorrelation length
    that depends on latitude ``lat`` [rad] and nominal height (``height_factor``, :func:`overlap_height_factor`).  High: above level
    ``k400``, middle: above ``k800`` (``[ncol]``, 1-based).  ``cfg.lcalib_clcov`` then raises low and middle cover, more over land and
    lakes than over sea, and the total cover with them."""
    ks, sw = _index("kstart_moist", kstart_moist, clc.shape[1]), _switches(cfg)
    cos_lat = _cos(lat)
    length = cfg.decorr_pole_m + (cfg.decorr_equator_m - cfg.decorr_pole_m) * cos_lat * cos_lat

    def down(cover, layer):
        level, c, c_above, dz, factor = layer
        alpha = _overlap_parameter(sw, c_above, c, dz, length * factor)

        def combined(x):
            # smooth: from the cover so far, which must not sink level by level under a cover that falls slowly downward
            larger = fmax_gf10(c, x) if sw.w["positive_part_rel_width"] == 0 else _larger(sw, x, c)
            return alpha * larger + (1.0 - alpha) * (c + x - c * x)

        high = level <= k400 - 1
        middle = ~high & (level <= k800 - 1)
        return IconCloudCover(
            combined(cover.clct), jnp.where(high, combined(cover.clch), cover.clch),
            jnp.where(middle, combined(cover.clcm), cover.clcm),
            jnp.where(high | middle, cover.clcl, combined(cover.clcl))), None

    top, zero = clc[:, ks], jnp.zeros_like(clc[:, ks])
    layers = (jnp.arange(ks + 2, clc.shape[1] + 1), clc[:, ks + 1:].T, clc[:, ks:-1].T, (z_mc[:, ks:-1] - z_mc[:, ks + 1:]).T,
              height_factor[ks + 1:])
    cover, _ = jax.lax.scan(down, IconCloudCover(top, top, zero, zero), layers)
    if not cfg.lcalib_clcov:
        return cover
    clct, clch, clcm, clcl = cover
    land = fr_land + fr_lake > 0.0
    low = _calibrated(sw, clcl, jnp.where(land, cfg.max_calibfac_clcl, _CALIBFAC_SEA))
    mid = _calibrated(sw, clcm, jnp.where(land, _CALIBFAC_MID_LAND, _CALIBFAC_SEA))
    factor = (low + mid + clch) / _max(sw, clcl + clcm + clch, _EPS_CLC)
    factor = _smaller(sw, jnp.sqrt(1.0 / _max(sw, clct, _CLCT_MIN_CALIB)), factor)              # exact for an overcast sky, 1 and 1
    return IconCloudCover(factor * clct, clch, mid, low)


# ---------------------------------------------------------------- heights for output
def _pick(x, k):
    """``x[column, k[column]]``, ``k`` 0-based."""
    return jnp.take_along_axis(x, k[:, None], axis=1)[:, 0]


def convective_heights(z_ifc, pres_ifc, locum, mbas_con, mtop_con) -> IconConvectiveHeights:
    """Height [m] and pressure [Pa] of convective base and top from the half levels ``mbas_con``, ``mtop_con`` (1-based) of the
    convection scheme; -500 where it did not run (``locum`` false) or the cloud is thinner than 100 m."""
    bas, top = jnp.asarray(mbas_con) - 1, jnp.asarray(mtop_con) - 1
    h_bas, h_top = _pick(z_ifc, bas), _pick(z_ifc, top)
    none = ~jnp.asarray(locum, bool) | (h_top - h_bas < _MIN_DEPTH)
    return IconConvectiveHeights(*(jnp.where(none, _NO_CONVECTION, x)
                                   for x in (h_bas, h_top, _pick(pres_ifc, bas), _pick(pres_ifc, top))))


def dry_convection_top(cfg: IconNwpDiagnosisConfig, temp, tempv, pres, qv, z_mc, z_ifc, hbas_con, *, ih_clch: int, ih_clcm: int):
    """Top of dry convection [m]: how far a surface parcel 0.25 K warmer than the lowest level rises buoyant and unsaturated.

    At most 3000 m above the surface and not above the convective base ``hbas_con`` (-500: no convection); the search ends at level
    ``(ih_clch + ih_clcm) / 2`` (1-based).  Without dry convection the surface height, or 0 if that is above sea level."""
    c, sw = icon_cloud_cover_constants(IconCloudCoverConfig(itype_satpres=cfg.itype_satpres)), _switches(cfg)
    k_top, qv, z_sfc = _index("(ih_clch + ih_clcm) // 2", (ih_clch + ih_clcm) // 2, temp.shape[1] - 1), qv[:, -1], z_ifc[:, -1]

    def rise(parcel, level):
        t, rising = parcel
        dz, tv, p = level
        t = jnp.where(rising > 0.0, t - _GRAV_O_CPD * dz, t)                # a parcel that has stopped keeps its temperature, as in ICON
        buoyancy = t * (1.0 + _VTMPC1 * qv) - tv
        q_sat = icon_aes_specific_humidity(tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], t), p)
        rising = rising * as_weight(and_(sw.cgt(qv - q_sat < 0.0, q_sat, qv), sw.tgt(buoyancy > 0.0, buoyancy)), t.dtype)
        return (t, rising), rising

    levels = tuple(x.T for x in (z_mc[:, k_top:-1] - z_mc[:, k_top + 1:], tempv[:, k_top:-1], pres[:, k_top:-1]))
    # weight of "the parcel comes through this level", top down; then of "and not through the next one above"
    _, rising = jax.lax.scan(rise, (temp[:, -1] + _PARCEL_EXCESS, jnp.ones_like(temp[:, -1])), levels, reverse=True)
    last = rising - jnp.concatenate([jnp.zeros_like(rising[:1]), rising[:-1]])
    top = fmin_gf10(z_ifc[:, k_top:-2], z_sfc[:, None] + _DRY_TOP_MAX)
    top = jnp.where((hbas_con != _NO_CONVECTION)[:, None], fmin_gf10(top, hbas_con[:, None]), top)
    return jnp.sum(last.T * top, axis=1) + (1.0 - rising[-1]) * fmin_gf10(0.0, z_sfc)


def freezing_level(cfg: IconNwpDiagnosisConfig, temp, z_mc, z_ifc, *, kstart_moist: int = 1):
    """Height of the uppermost 0 C level [m] below level ``kstart_moist`` (1-based, above the lowest level); without one see
    ``cfg.itype_hzerocl``."""
    if cfg.itype_hzerocl not in (1, 2, 3):
        raise ValueError(f"IconNwpDiagnosisConfig.itype_hzerocl must be 1, 2 or 3, got {cfg.itype_hzerocl!r}")
    ks, sw, width = _index("kstart_moist", kstart_moist, temp.shape[1] - 1), _switches(cfg), cfg.temperature_width_K
    t, z = temp[:, ks:], z_mc[:, ks:]
    subzero = t < _TMELT
    cold = as_weight(sw.tgt(subzero, _TMELT - t), t.dtype)

    def down(searching, cold_here):
        """Weights of "no crossing yet, last level below 0 C" and "no crossing yet, last level not below 0 C"."""
        frozen, warm = searching
        return ((frozen + warm) * cold_here, warm * (1.0 - cold_here)), frozen * (1.0 - cold_here)

    (frozen, warm), found = jax.lax.scan(down, (cold[:, 0], 1.0 - cold[:, 0]), cold[:, 1:].T)
    rise = t[:, 1:] - t[:, :-1]                                             # positive at a crossing
    rise = jnp.where(rise > 0.0, rise, 1.0) if width == 0 else smooth_max_c1(rise, 0.5 * width, width)
    height = jnp.sum(found.T * (z[:, :-1] + (z[:, :-1] - z[:, 1:]) * (t[:, :-1] - _TMELT) / rise), axis=1)
    if cfg.itype_hzerocl == 2:                                              # -999 is a flag: never mixed with a height
        share, some = jnp.sum(found, axis=0), (subzero[:, :-1] & ~subzero[:, 1:]).any(axis=1)
        return jnp.where(some, stable_div(height, jnp.where(some, share, 1.0)), _UNDEF)
    none = z_ifc[:, -1]
    if cfg.itype_hzerocl == 3:
        x = z_mc[:, -1] + (_TMELT - temp[:, -1]) / constants.dtdz_standardatm_icon
        none = fmax_gf10(x, 0.0) if width == 0 else positive_part_rel(x, 1.0, width / -constants.dtdz_standardatm_icon)
    return height + (frozen + warm) * none


def surface_drag(pres_sfc, grad_topo):
    """Resolved surface drag [Pa], ``[2, ncol]`` (eastward, northward): surface pressure times the slope ``grad_topo`` ``[2, ncol]``."""
    return pres_sfc * grad_topo


def boundary_layer_height(cfg: IconNwpDiagnosisConfig, theta_v, u, v, z_mc, topography_c, *, kstart_moist: int = 1):
    """Height above the surface [m] of the uppermost level between ``kstart_moist`` (1-based, above the lowest level) and the ground
    where the bulk Richardson number passes 0.28; 0 if it is still at most 0.28 at ``kstart_moist``."""
    ks, sw = _index("kstart_moist", kstart_moist, theta_v.shape[1] - 1), _switches(cfg)
    th_s, z_s = theta_v[:, -1:], z_mc[:, -1:]
    th, z, u, v = (x[:, ks:-1] for x in (theta_v, z_mc, u, v))
    ri = constants.g_icon / th_s * (th - th_s) * (z - z_s) / _max(sw, u * u + v * v, _WIND2_MIN)
    over = as_weight(sw.cgt(ri > _RI_CRIT, ri, _RI_CRIT), ri.dtype)
    below = jnp.concatenate([over[:, 1:], jnp.zeros_like(th_s)], axis=1)    # Ri = 0 at the lowest level
    found = jnp.cumprod(over, axis=1) * (1.0 - below)                       # over the limit from the start level down to here
    return jnp.sum(found * (z - topography_c[:, None]), axis=1)


# ---------------------------------------------------------------- cloud quantities for television
def cloud_depth(cfg: IconNwpDiagnosisConfig, clc, dpres_mc):
    """Pressure depth of the cloud, 1 for 700 hPa of full cover [1]; ``dpres_mc`` layer pressure thickness [Pa]."""
    return _min(_switches(cfg), _sum_down(clc * dpres_mc) / _P_DEPTH, 1.0)


def modified_cloud_cover(cfg: IconNwpDiagnosisConfig, clc, pres, pres_sfc):
    """Largest layer cover, without columns that have only high cloud [1].

    The reduction goes from 1 to 0 as the base of significant cloud (cover 0.5, interpolated in pressure) rises from 600 to
    200 hPa.  A cloud that reaches the lowest level has its base at ``pres_sfc`` [Pa]."""
    sw, width = _switches(cfg), cfg.comparison_rel_width
    dense = as_weight(sw.le("comparison_rel_width", clc >= _CLC_SIGNIFICANT, _CLC_SIGNIFICANT - clc, 1.0), clc.dtype)
    thin_below = jnp.cumprod((1.0 - dense)[:, ::-1], axis=1)[:, ::-1]       # no significant cloud from here down
    lowest = dense * jnp.concatenate([thin_below[:, 1:], jnp.ones_like(clc[:, :1])], axis=1)
    c, p, step = clc[:, :-1], pres[:, :-1], clc[:, :-1] - clc[:, 1:]
    step = _max(sw, step if width == 0 else smooth_max_c1(step, 0.5 * width, width), _CLC_STEP_MIN)
    base = (c - _CLC_SIGNIFICANT) / step * (pres[:, 1:] - p) + p            # where the cover falls to 0.5 under each level
    base = jnp.concatenate([base, pres_sfc[:, None]], axis=1)
    cosine = _cos(_COS_FACTOR * (base - _P_BASE_MAX))
    reduced = sw.pos(fmax_gf10(cosine, 0.0), cosine, 1.0)                   # and at 600 hPa the cosine is 1 with slope 0: no corner
    reduced = jnp.where(base < _P_BASE_MIN, 0.0, jnp.where(base < _P_BASE_MAX, reduced, 1.0))
    cover, _ = jax.lax.scan(lambda a, x: (_larger(sw, a, x), None), jnp.zeros_like(pres_sfc), clc.T)
    return jnp.sum(lowest * reduced, axis=1) * cover
