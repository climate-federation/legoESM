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

STATUS: hard form only (ICON's arithmetic, evaluation order and branches), with one exception: the gust formula is the sister
port ``icon_nwp_util_phys.nwp_dyn_gust``, whose DEFAULT is smooth (``ICON_NWP_DIAGNOSIS_HARD_LIMIT`` makes it hard).  The smooth
differentiable default of CLAUDE.md RULE 5 is not written yet, so nothing may be trained through this module.

Not ported (RULES.md, scope): land accumulations, latent heat of bare soil and plants, ``t_ice`` (surface model), the calls of
other units (snow limit, CAPE / CIN, showalter and lifted index, cloud top, precipitation type, weather code), and the
maximum-random overlap that ICON keeps as dead code (``diagnostics.cloud_overlap.maximum_random_overlap`` gives it).

Conventions.  Arrays are ``[ncol, nlev]`` (half levels ``nlev + 1``), level 0 = model top; every column is computed.  LEVEL INDICES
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
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10, tetens_vapor_pressure
from legoesm.atmosphere.physics.radiation.ecrad_ifs.mcica_solvers import seqsum
from legoesm.core.profile_metrics import safe_sqrt_nan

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
    "differentiable": False,      # hard form; the smooth default is the next stage of the port
    "reference": "ICON release-2026.10-public 7de853356c src/atm_phy_nwp/mo_nwp_diagnosis.f90",
    "idealized_test": (
        "tests/atmosphere/test_icon_nwp_diagnosis.py: bitwise vs the compiled oracle (gfortran 10.2 -O0) on the 45 banked calls."
    ),
}

# --- ICON constants (mo_physical_constants) ---
_TMELT = constants.T_freeze
_GRAV_O_CPD = constants.g_icon / constants.c_pd
_VTMPC1 = constants.R_v / constants.R_d_icon - 1.0
_UNDEF = -999.0                                      # zundef: no dry convection, no 0 C level [m]
# --- running averages ---
_ELAPSED_MIN = 1.0e-6                                # floor of the elapsed time [s]
_T_FREEZING_RAIN = _TMELT - 0.5                      # Tm05 [K]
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


# ICON's hard form: every kernel here is hard already, the gust formula comes from the smooth sister port
ICON_NWP_DIAGNOSIS_HARD_LIMIT = {"gust": IconNwpUtilPhysConfig(itune_gust_diag=4, **ICON_NWP_UTIL_PHYS_HARD_LIMIT)}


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
    f, out = fields, {}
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
    out["gust10"] = fmax_gf10(f["gust10"], gust)
    out["tot_prec"] = f["prec_gsp"] + f["prec_con"]
    out["tot_prec_d"] = f["prec_gsp_d"] + f["prec_con_d"]
    out["tot_prec_rate_avg"] = out["tot_prec"] * per_second
    out["prec_gsp_rate_avg"] = f["prec_gsp"] * per_second
    out["prec_con_rate_avg"] = f["prec_con"] * per_second
    if setup.tot_pr_max:
        out["tot_pr_max"] = fmax_gf10(f["tot_pr_max"], rate)
    if setup.kef_hail_max_s:
        out["kef_hail_max_s"] = fmax_gf10(f["kef_hail_max_s"], f["kef_hail_s"])
    if setup.ke_hail_s:
        out["ke_hail_s"] = f["ke_hail_s"] + f["kef_hail_s"] * dt
    if setup.freez_rain_prec:
        t_2m, t_g = f["t_2m"], f["t_g"]
        freezing = ((t_2m < _T_FREEZING_RAIN) | (fmin_gf10(t_g, f["t_s"]) < _T_FREEZING_RAIN)
                    | ((t_2m <= _TMELT) & (t_g <= _TMELT)))
        rain = jnp.where(freezing, f["rain_gsp_rate"] + f["rain_con_rate_corr"], 0.0)
        out["freez_rain_prec"] = f["freez_rain_prec"] + rain * dt

    def running(table):
        for avg, inst in table.items():
            x = f[inst][:, 0] if inst == "lwflxall" else f[inst]
            out[avg] = time_average(f[avg], x, weight) if cfg.lflux_avg else f[avg] + x * dt

    def direct(net, diffuse_up):
        """Direct downward shortwave from the net flux and the two diffuse ones."""
        return fmax_gf10(out[net] - out["asodifd_s"] + out[diffuse_up], 0.0)

    if setup.turb:                                     # extremes over the surface tiles
        out["tmax_2m"] = fmax_gf10(f["t_tilemax_inst_2m"], f["tmax_2m"])
        out["tmin_2m"] = fmin_gf10(f["t_tilemin_inst_2m"], f["tmin_2m"])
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
        ff = safe_sqrt_nan(u_a * u_a + v_a * v_a)
        fac = cfg.tune_gustlim_fac + 0.5 * fmin_gf10(fmax_gf10(0.0, (_FF_LIM - ff) / _FF_LIM_RANGE), 1.0) * mtn
        gust = fmin_gf10(ff + fac * (gust_lim - ff), gust)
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


def layer_mass(ddqz_z_full, rho, deepatmo_vol_mc):
    """Mass of each layer [kg/m2]; ``deepatmo_vol_mc`` ``[nlev]``: volume factor of a deep atmosphere (1 for a shallow one)."""
    return ddqz_z_full * rho * deepatmo_vol_mc


def column_integral(mass, q, first_level: int = 1):
    """``sum(mass * q)`` from ``first_level`` (1-based) down [kg/m2 for a specific mass ``q``]; ``q`` may have a trailing species axis."""
    mass = mass if q.ndim == 2 else mass[..., None]
    return _sum_down((mass * q)[:, first_level - 1:])


def overlap_height_factor(cfg: IconNwpDiagnosisConfig, vct_a, nlev: int, nshift_total: int = 0):
    """``[nlev]``: factor of the decorrelation length, below 1 under 3000 m nominal height.

    ``vct_a``: nominal half-level heights [m], decreasing; ``nshift_total``: levels of the parent grid above a nest."""
    z = jnp.asarray(vct_a)[nshift_total:nshift_total + nlev + 1]
    z = 0.5 * (z[:-1] + z[1:])
    return jnp.where((z < _Z_DECORR) & cfg.lcalib_clcov, (_DECORR_0 + _DECORR_SLOPE * z) * _DECORR_REF, 1.0)


def _calibrated(cover, factor):
    """``MIN(factor * cover, MAX(1e-7, cover) ** ((1 + cover) / 2))`` as ICON writes it."""
    return fmin_gf10(_exp((1.0 + cover) / 2.0 * _log(fmax_gf10(cover, _EPS_CLC))), factor * cover)


def _overlap_parameter(c_above, c, dz, length):
    """1 maximum, 0 random overlap of two neighbouring layers; never more than the ratio of their covers."""
    return fmin_gf10(_exp(-dz / length), c_above / fmax_gf10(c, _EPS_CLC))


def cloud_cover(cfg: IconNwpDiagnosisConfig, clc, z_mc, lat, height_factor, k400, k800, fr_land, fr_lake, *,
                kstart_moist: int = 1) -> IconCloudCover:
    """Total, high, middle and low cloud cover [1] by generalised overlap (Hogan and Illingworth 2000).

    Two neighbouring layers overlap at random the more, the further apart they are relative to a decorrelation length
    that depends on latitude ``lat`` [rad] and nominal height (``height_factor``, :func:`overlap_height_factor`).  High: above level
    ``k400``, middle: above ``k800`` (``[ncol]``, 1-based).  ``cfg.lcalib_clcov`` then raises low and middle cover, more over land and
    lakes than over sea, and the total cover with them."""
    ks = kstart_moist - 1
    cos_lat = _cos(lat)
    length = cfg.decorr_pole_m + (cfg.decorr_equator_m - cfg.decorr_pole_m) * cos_lat * cos_lat

    def down(cover, layer):
        level, c, c_above, dz, factor = layer
        alpha = _overlap_parameter(c_above, c, dz, length * factor)

        def combined(x):
            return alpha * fmax_gf10(c, x) + (1.0 - alpha) * (c + x - c * x)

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
    low = _calibrated(clcl, jnp.where(land, cfg.max_calibfac_clcl, _CALIBFAC_SEA))
    mid = _calibrated(clcm, jnp.where(land, _CALIBFAC_MID_LAND, _CALIBFAC_SEA))
    factor = (low + mid + clch) / fmax_gf10(clcl + clcm + clch, _EPS_CLC)
    factor = fmin_gf10(jnp.sqrt(1.0 / fmax_gf10(clct, _CLCT_MIN_CALIB)), factor)
    return IconCloudCover(factor * clct, clch, mid, low)


# ---------------------------------------------------------------- heights for output
def _pick(x, k):
    """``x[column, k[column]]``, ``k`` 0-based."""
    return jnp.take_along_axis(x, k[:, None], axis=1)[:, 0]


def _first(hit):
    """Uppermost level where ``hit`` is true (0-based; 0 if there is none)."""
    return jnp.argmax(hit, axis=1)


def _pairs_from(kstart_moist, nlev):
    """0-based level from which neighbouring pairs of levels are searched."""
    if not 1 <= kstart_moist < nlev:
        raise ValueError(f"kstart_moist must be between 1 and {nlev - 1} (above the lowest level), got {kstart_moist!r}")
    return kstart_moist - 1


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
    c = icon_cloud_cover_constants(IconCloudCoverConfig(itype_satpres=cfg.itype_satpres))
    k_top, qv, z_sfc = (ih_clch + ih_clcm) // 2 - 1, qv[:, -1], z_ifc[:, -1]

    def rise(carry, level):
        t, rising, top = carry
        dz, tv, p, z_up = level
        t = jnp.where(rising, t - _GRAV_O_CPD * dz, t)
        buoyancy = t * (1.0 + _VTMPC1 * qv) - tv
        excess = qv - icon_aes_specific_humidity(tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], t), p)
        rising = rising & (excess < 0.0) & (buoyancy > 0.0)
        return (t, rising, jnp.where(rising, z_up, top)), None

    levels = tuple(x.T for x in (z_mc[:, k_top:-1] - z_mc[:, k_top + 1:], tempv[:, k_top:-1], pres[:, k_top:-1], z_ifc[:, k_top:-2]))
    start = (temp[:, -1] + _PARCEL_EXCESS, jnp.ones(qv.shape, bool), jnp.full_like(z_sfc, _UNDEF))
    (_, _, top), _ = jax.lax.scan(rise, start, levels, reverse=True)
    capped = fmin_gf10(top, z_sfc + _DRY_TOP_MAX)
    capped = jnp.where(hbas_con != _NO_CONVECTION, fmin_gf10(capped, hbas_con), capped)
    return jnp.where(top > _UNDEF, capped, fmin_gf10(0.0, z_sfc))


def freezing_level(cfg: IconNwpDiagnosisConfig, temp, z_mc, z_ifc, *, kstart_moist: int = 1):
    """Height of the uppermost 0 C level [m] below level ``kstart_moist`` (1-based, above the lowest level); without one see
    ``cfg.itype_hzerocl``."""
    if cfg.itype_hzerocl not in (1, 2, 3):
        raise ValueError(f"IconNwpDiagnosisConfig.itype_hzerocl must be 1, 2 or 3, got {cfg.itype_hzerocl!r}")
    ks = _pairs_from(kstart_moist, temp.shape[1])
    t, t_below, z, z_below = temp[:, ks:-1], temp[:, ks + 1:], z_mc[:, ks:-1], z_mc[:, ks + 1:]
    crossing = (t < _TMELT) & (t_below >= _TMELT)
    height = z - (z - z_below) * (t - _TMELT) / jnp.where(crossing, t - t_below, 1.0)
    if cfg.itype_hzerocl == 1:
        none = z_ifc[:, -1]
    elif cfg.itype_hzerocl == 2:
        none = _UNDEF
    else:
        none = fmax_gf10(z_mc[:, -1] + (_TMELT - temp[:, -1]) / constants.dtdz_standardatm_icon, 0.0)
    return jnp.where(crossing.any(axis=1), _pick(height, _first(crossing)), none)


def surface_drag(pres_sfc, grad_topo):
    """Resolved surface drag [Pa], ``[2, ncol]`` (eastward, northward): surface pressure times the slope ``grad_topo`` ``[2, ncol]``."""
    return pres_sfc * grad_topo


def boundary_layer_height(theta_v, u, v, z_mc, topography_c, *, kstart_moist: int = 1):
    """Height above the surface [m] of the uppermost level between ``kstart_moist`` (1-based, above the lowest level) and the ground
    where the bulk Richardson number passes 0.28; 0 if it is still at most 0.28 at ``kstart_moist``."""
    ks = _pairs_from(kstart_moist, theta_v.shape[1])
    th_s, z_s = theta_v[:, -1:], z_mc[:, -1:]
    th, z, u, v = (x[:, ks:-1] for x in (theta_v, z_mc, u, v))
    ri = constants.g_icon / th_s * (th - th_s) * (z - z_s) / fmax_gf10(u * u + v * v, _WIND2_MIN)
    below = jnp.concatenate([ri[:, 1:], jnp.zeros_like(th_s)], axis=1)      # 0 at the lowest level
    height = _pick(z, _first((ri > _RI_CRIT) & (below <= _RI_CRIT))) - topography_c
    return jnp.where(ri[:, 0] <= _RI_CRIT, 0.0, height)


# ---------------------------------------------------------------- cloud quantities for television
def cloud_depth(clc, dpres_mc):
    """Pressure depth of the cloud, 1 for 700 hPa of full cover [1]; ``dpres_mc`` layer pressure thickness [Pa]."""
    return fmin_gf10(_sum_down(clc * dpres_mc) / _P_DEPTH, 1.0)


def modified_cloud_cover(clc, pres, pres_sfc):
    """Largest layer cover, without columns that have only high cloud [1].

    The reduction goes from 1 to 0 as the base of significant cloud (cover 0.5, interpolated in pressure) rises from 600 to
    200 hPa.  A cloud that reaches the lowest level has its base at ``pres_sfc`` [Pa]."""
    nlev = clc.shape[1]
    significant = clc >= _CLC_SIGNIFICANT
    k = nlev - 1 - _first(significant[:, ::-1])                             # lowest significant level
    kb = jnp.minimum(k + 1, nlev - 1)
    c, p = _pick(clc, k), _pick(pres, k)
    base = (c - _CLC_SIGNIFICANT) / fmax_gf10(c - _pick(clc, kb), _CLC_STEP_MIN) * (_pick(pres, kb) - p) + p
    base = jnp.where(significant.any(axis=1), jnp.where(k == nlev - 1, pres_sfc, base), 0.0)
    cover, _ = jax.lax.scan(lambda a, x: (fmax_gf10(a, x), None), jnp.zeros_like(pres_sfc), clc.T)
    reduced = fmax_gf10(_cos(_COS_FACTOR * (base - _P_BASE_MAX)), 0.0)
    return jnp.where(base < _P_BASE_MIN, 0.0, jnp.where(base < _P_BASE_MAX, reduced, 1.0)) * cover
