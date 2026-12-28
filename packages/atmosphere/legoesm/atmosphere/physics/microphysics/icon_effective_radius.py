"""ICON NWP effective radius of cloud water, ice, rain, snow and graupel (mo_reff_main).

ORACLE.  ICON release-2026.10-public (7de853356c) ``atm_phy_schemes/mo_reff_main.f90``
with ``mo_reff_types.f90`` and, for the ice number, ``mo_cpl_aerosol_microphys.f90``
(``ice_nucleation_cooper`` / ``_demott``, ``ncn_from_tau_aerosol_speccnconst_dust``).
One function per ICON routine (vote E7): :func:`icon_init_reff_calc` (``init_reff_calc``
with ``one_mom_reff_coefficients``, ``two_mom_reff_coefficients_for_gscp3`` and
``reff_coeff_monodisperse_spherical``; static), :func:`icon_reff_mapping`
(``mapping_indices`` / ``mapping_indices_gscp3``: a 0/1 weight instead of index lists),
:func:`icon_calculate_ncn` (``calculate_ncn`` + ``one_mom_calculate_ncn``),
:func:`icon_calculate_reff`, :func:`icon_combine_reff`, :func:`icon_set_max_reff`.
ICON's driver (``mo_nwp_reff_interface``) for ``icalc_reff`` 1/2, liquid and ice, is
:func:`icon_nwp_cloud_reff`, selected in the radiation by ``CloudConfig.r_eff_scheme =
"icon_nwp"`` (default ``"repo"``, unchanged; votes WR1-WR10).

One-moment parameters (``microphysics_1mom_init``) come from
:func:`~legoesm.atmosphere.physics.microphysics.icon_graupel.icon_graupel_coefficients`
(vote E2; ICON's cloud-ice and graupel schemes give the same values).  Not ported: the
Seifert-Beheng two-moment coefficients (``microph_param`` 4-9, vote E3) and the snow n0
branches ``isnow_n0temp`` 1 and 3, unreachable in ICON (a PARAMETER = 2, vote E4).  Every
static option outside ICON's handled set and every ``return_fct = .FALSE.`` path raises
``ValueError`` (votes E6, F4).

Bitwise translation (``.physics-validator/icon_oracle/effective_radius/port/RULES.md``):
every IF is a ``where`` on the same condition; MIN/MAX keep gfortran 8's operand order and
NaN rule; Fortran evaluation order is kept; EXP / LOG / real ``**`` go through the
``_exp`` / ``_log`` / ``_pow`` hooks the oracle test swaps for glibc's; integer ``**2`` /
``**3`` are ``x*x`` / ``x*(x*x)``; every constant that divides is read from the traced
``consts`` pytree.  Static coefficients use glibc ``tgamma`` / ``pow`` (vote E9).  ICON
builds without ``-fdefault-real-8``, so its unsuffixed literals are single precision: the
port uses them rounded to float32 (``1.0e-8`` in calculate_reff, ``5e-5`` and ``1E-6`` in
combine_reff, ``pi`` and ``ln 2`` of the dust profile; vote F1).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, vote E8), the five widths of the ICON ports:

* ``presence_width`` (1e-9, absolute): ``q > 1e-6`` (mapping), ``qtot > zcldlim``
  (gscp3 mapping), ``q2 > 5e-5`` (combine_reff); the absence ``q < 1e-6`` is 1 minus the
  band (rule C9 of the cloud-cover port);
* ``temperature_width_K`` (0.1 K): the snow clamp ``MAX(MIN(T - t0, 0), -40)``, as the
  graupel port (vote F3);
* ``limiter_rel_width`` (0.01): the mean-mass clamp ``[x_min, x_max]``, the radius clamp
  ``[r_min, r_max]``, the snow n0 caps, the Cooper cap ``znimax``, the DeMott and dust caps,
  the dust ``MAX(ztrans, hhl)``;
* ``comparison_rel_width`` (0.01): ``q`` vs ``0.5 qtot`` (gscp3 mapping), the radius tests
  of combine_reff (``> 1e-5``, ``> 1e-6``), ``q/reff > 1e-6``, ``reff > reff_max``
  (set_max_reff), ``z <= z0`` (dust profile);
* ``positive_part_rel_width``: no ``MAX(0, x)`` here (unused).

Cells outside the mapping weight keep the caller's ``reff`` (ICON leaves them untouched)
and get ``ncn = 0`` (ICON zeroes ``ncn``); in the differentiable mode they blend by the
weight.  KNOWN DIFFERENCE (smooth default vs ICON): measured per fixture column and stored
with the tests (``tests/atmosphere/microphysics/unit/icon_effective_radius_smooth_gaps.json``);
see the PR body and RULES.md for the sizes.  ``ICON_REFF_HARD_LIMIT`` (all widths 0)
recovers ICON bitwise on the banked fixtures with the oracle compare's libm hooks and XLA
flags.  Diagnostic routines: no invariant beyond combine_reff's ``q/reff`` sum, which the
smooth blend keeps only outside its bands.

Conventions: arrays ``[ncol, nlev]``, level 0 = model top (ICON ``k = 1``); ``z_ifc`` is
``[ncol, nlev+1]``; ``iv_start`` / ``k_start`` 0-based, ``iv_end`` exclusive (ICON's
``k_end`` is the bottom level, as its driver passes).  Every input cell must be finite.

References: ICON 2026.10 sources above; Fu (1996); Fu et al. (1998); Roeckner et al.
(2003, MPI report 349); Cooper (1986); DeMott et al. (2015); Field et al. (2005).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
from fractions import Fraction
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm.core.smooth import smooth_max_c1, smooth_min_c1
from legoesm.atmosphere.physics.microphysics.icon_graupel import (
    IconGraupelConfig, icon_graupel_coefficients, poly_n0s)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS, Switches, and_, fmax, fmin, if_, switch_widths)

__physics_contract__ = {
    "summary": (
        "ICON NWP effective radius (release-2026.10 mo_reff_main): coefficients consistent with "
        "the one-moment and gscp3 schemes or spherical/RRTM forms, number concentrations "
        "(constant, external, one-moment n0, Cooper/DeMott ice), reff from the mean particle "
        "mass (spheroid or Fu hexagonal), combination of phases and a radius cap."
    ),
    "inputs": {
        "q/qtot/q1/q2": "kg/kg", "rho": "kg/m^3", "t": "K", "z_ifc": "m",
        "ncn3d": "1/m^3 (acdnc) or 1/kg (two-moment number)", "ncn2d": "1/m^3",
        "cams5/cams6": "kg/kg", "aer_dust": "1 (optical depth)", "clc": "1",
        "fr_gl/fr_land": "1", "reff/reff_in": "m",
    },
    "outputs": {"reff": "m", "ncn": "1/m^3 (1/kg for the two-moment number)", "q": "kg/kg", "clc": "1"},
    "sign_convention": "Level 0 = model top. Diagnostic: no prognostic state is changed.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c mo_reff_main.f90, mo_cpl_aerosol_microphys.f90",
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_effective_radius.py: bitwise vs the compiled "
        "oracle (gfortran -O0, ICON's literal kinds) on the banked fixtures at the hard limit "
        "(glibc exp/log/pow hooks, XLA ISA SSE4_2, algsimp off); RULE 5 stored gaps; check_grads."
    ),
}

__param_spec__ = {
    "IconReffConfig": {
        "scheme_key": "atm.microphysics.IconReffConfig",
        "params": {},
        "excluded": {
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote E8, ICON ports' field)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote E8)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote E8)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote E8)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote E8)",
        },
    },
}

# --- ICON constants (iconmath mo_math_constants, mo_physical_constants) ---
_ICON_PI = 3.14159265358979323846264338327950288
_RHOH2O = 1000.0                     # rhoh2o [kg/m^3]
_RHOI = 917.0                        # rhoi [kg/m^3]
_ICON_ZCLDLIM = 1.0e-8               # mo_atm_phy_nwp_config zcldlim [kg/kg]
# --- init_reff_calc / one_mom_reff_coefficients / two_mom_..._gscp3 literals ---
_R_MIN_DEF, _R_MAX_DEF = 1.0e-6, 1.0e-1         # default radius limits [m]
_DSD_UNSET = -999.0                             # mu / nu "not given"
_DSD_UNSET_TEST = -900.0
_X_CONST = 4.0 / 3.0                            # x = 4/3 pi rhoh2o r**3
_GEO_SPHERE = 6.0                               # a_geo = pi/6 rhoh2o
_B_SPHERE = 3.0
_GRAUPEL_AGEO, _GRAUPEL_BGEO, _GRAUPEL_N0 = 169.6, 3.1, 4.0e6
_FU_C1_NUM, _FU_C1_DEN, _FU_C3_DEN = 3.0, 8.0, 4.0   # SQRT(3 SQRT(3) rhoi/8), SQRT(3)/4
_FU_SQRT = 3.0
_GSCP3_BGEO_DEN = 3.0
# --- mo_reff_main selector codes (microph_param 100 / 101, ncn_param 101 / 102) ---
_MICROPH_SPHERE, _MICROPH_RRTM = 100, 101   # monodisperse spheres; RRTM (:699)
_NCN_EXTERNAL, _NCN_CLOUD_NUM_RAD = 101, 102  # acdnc / other field (:1324); cloud_num (:1347)
_GSCP3_MU, _GSCP3_NU, _GSCP3_XMAX = 5.0, 0.5, 1.0e-7
_RRTM_QC_RMIN, _RRTM_QC_RMAX = 2.0e-6, 32.0e-6
_RRTM_QI_C1, _RRTM_QI_C2 = 83.8e-6, 0.216
_RRTM_QI_RMIN, _RRTM_QI_RMAX = 4.0e-6, 99.0e-6
# --- mapping_indices ---
_MAP_QMIN, _MAP_QSUB, _GSCP3_SPLIT = 1.0e-6, 1.0e-6, 0.5
# --- calculate_reff ---
_REFF_EPS = float(np.float32(1.0e-8))           # unsuffixed literal: single precision in ICON (F1)
_ZKAP_CONT, _ZKAP_MRTM = 1.143, 1.077           # Martin et al. (1994) breadth parameters
_RRTM_QI_G_PER_KG = 1000.0
_REFF_HALF = 0.5
# --- combine_reff ---
_COMB_REFF2_MIN, _COMB_REFF1_MIN = 1.0e-5, 1.0e-6
_COMB_QCRIT = float(np.float32(5e-5))           # qcrit_reff, unsuffixed literal (F1)
_COMB_QOVR_MIN = float(np.float32(1e-6))        # 1E-6, unsuffixed literal (F1)
# --- mo_cpl_aerosol_microphys: DeMott (2015), Tegen dust profile ---
_CAMS5_NUM, _CAMS6_NUM = 2.54819635e+14, 1.16388010e+13
_DEMOTT_L_TO_M3, _DEMOTT_M3_TO_CM3 = 1.0e3, 1.0e-6
_DEMOTT_BETA, _DEMOTT_GAMA, _DEMOTT_DELTA = 1.25, 0.46, -11.6
_DEMOTT_MAX, _DEMOTT_MIN = 1.0e7, 1.0e-7
# public: icon_aerosol_cloud_number.py uses the same two literals and cube_folded
PI_F32 = float(np.float32(3.141592653589793))   # local PARAMETER, unsuffixed literal (F1)
LN2_F32 = float(np.float32(0.693147180559945286))
_DUST_BETA_EXT, _DUST_RHO, _DUST_R = 1.5e3, 2500.0, 1.0e-6
_DUST_ZTRANS, _DUST_Z1OE, _DUST_ZMAX, _DUST_Z12 = 3000.0, 2000.0, 12000.0, 6000.0
_DUST_RHO_MSL = 1.225
_DUST_THREE, _DUST_FOUR, _DUST_HALF = 3.0, 4.0, 0.5
_DUST_MAX, _DUST_MIN = 1.0e5, 1.0

# glibc libm: gfortran calls it for the runtime GAMMA / ** of the coefficient init (E9).
_LIBM = ctypes.CDLL(ctypes.util.find_library("m"))
for _f in ("pow", "tgamma"):
    getattr(_LIBM, _f).restype = ctypes.c_double
    getattr(_LIBM, _f).argtypes = [ctypes.c_double] * (2 if _f == "pow" else 1)
_pw, _gam = _LIBM.pow, _LIBM.tgamma


class IconReffConfig(NamedTuple):
    """RULE 5 widths (vote F5; 0 = ICON's hard form, :data:`ICON_REFF_HARD_LIMIT`)."""
    presence_width: float = 1.0e-9
    temperature_width_K: float = 0.1
    limiter_rel_width: float = 0.01
    positive_part_rel_width: float = 0.01
    comparison_rel_width: float = 0.01


ICON_REFF_HARD_LIMIT = {k: 0.0 for k in SWITCH_WIDTH_FIELDS}


def icon_reff_widths(config: IconReffConfig = IconReffConfig()) -> dict[str, float]:
    return switch_widths(config, "IconReffConfig")


class IconReffCalc(NamedTuple):
    """``t_reff_calc`` after ``init_reff_calc`` (static Python values; the array
    pointers are function arguments, their presence the ``has_*`` flags)."""
    hydrometeor: int
    microph_param: int
    grid_scope: int
    reff_param: int
    dsd_type: int
    ncn_param: int
    ncn_param_incloud: int
    has_qtot: bool
    has_ncn3d: bool
    has_ncn2d: bool
    reff_coeff: tuple
    ncn_coeff: tuple
    x_min: float
    x_max: float
    r_min: float
    r_max: float
    mu: float
    nu: float
    reff_fac: float


def _one_mom(h, dsd_type, reff_param, mu_in, nu_in, x_min, x_max, g):
    """``one_mom_reff_coefficients``: (reff_coeff, ncn_coeff, x_min, x_max)."""
    n0 = -1.0
    mu = nu = None
    if h == 0:
        a_geo, b_geo, mono = _ICON_PI / _GEO_SPHERE * _RHOH2O, _B_SPHERE, True
    elif h == 1:
        a_geo, b_geo, mono = g["zami"], _B_SPHERE, True
        x_min, x_max = g["zmi0"], g["zmimax"]
    elif h == 2:
        a_geo, b_geo, mono = _ICON_PI / _GEO_SPHERE * _RHOH2O, _B_SPHERE, False
        n0, nu, mu = g["zn0r"], g["mu_rain"], 1.0
    elif h == 3:
        a_geo, b_geo, mono = g["ageo_snow"], g["zbms"], False
        n0, nu, mu = 1.0, 0.0, 1.0
        x_min = g["zmsmin"]
    elif h == 4:
        a_geo, b_geo, mono = _GRAUPEL_AGEO, _GRAUPEL_BGEO, False
        n0, nu, mu = _GRAUPEL_N0, 0.0, 1.0
    else:
        raise ValueError(f"ICON reff: hydrometeor {h!r} not in 0..4 (one_mom_reff_coefficients)")
    if dsd_type != 0:
        if dsd_type not in (1, 2):
            raise ValueError(f"ICON reff: dsd_type {dsd_type!r} not in 0, 1, 2")
        mono = dsd_type == 1
        if dsd_type == 2:
            mu, nu = mu_in, nu_in
    c = [0.0, 0.0, 0.0, 0.0]
    if reff_param == 0:
        c[0] = _pw(a_geo, -1.0 / b_geo)
        c[1] = 1.0 / b_geo
        if not mono:
            bf = (_gam((nu + 4.0) / mu) / _gam((nu + 3.0) / mu)
                  * _pw(_gam((nu + 1.0) / mu) / _gam((b_geo + nu + 1.0) / mu), 1.0 / b_geo))
            c[0] = c[0] * bf
    elif reff_param == 1:
        c[0] = math.sqrt(_FU_C1_NUM * math.sqrt(_FU_SQRT) * _RHOI / _FU_C1_DEN) * _pw(a_geo, -1.0 / 2.0 / b_geo)
        c[1] = (1.0 - b_geo) / 2.0 / b_geo
        c[2] = math.sqrt(_FU_SQRT) / _FU_C3_DEN * _pw(a_geo, 1.0 / b_geo)
        c[3] = -1.0 / b_geo
        if not mono:
            bf = (_gam((b_geo + 2.0 * nu + 3.0) / mu / 2.0) / _gam((b_geo + nu + 1.0) / mu)
                  * _pw(_gam((nu + 1.0) / mu) / _gam((b_geo + nu + 1.0) / mu), (1.0 - b_geo) / 2.0 / b_geo))
            bf2 = (_gam((b_geo + nu) / mu) / _gam((b_geo + nu + 1.0) / mu)
                   * _pw(_gam((nu + 1.0) / mu) / _gam((b_geo + nu + 1.0) / mu), -1.0 / b_geo))
            c[0], c[2] = c[0] * bf, c[2] * bf2
    else:
        raise ValueError(f"ICON reff: reff_param {reff_param!r} not 0 or 1 for a one-moment scheme")
    n = [0.0, 0.0, 0.0]
    if n0 > 0.0:
        n[0] = (_gam((nu + 1.0) / mu) / a_geo / _gam((b_geo + nu + 1.0) / mu)
                * _pw(a_geo * n0 / mu * _gam((b_geo + nu + 1.0) / mu), b_geo / (nu + b_geo + 1.0)))
        n[1] = (nu + 1.0) / (nu + b_geo + 1.0)
        n[2] = b_geo / (nu + b_geo + 1.0)
    return c, n, x_min, x_max


def _gscp3(dsd_type, reff_param, mu_in, nu_in, g):
    """``two_mom_reff_coefficients_for_gscp3``: (reff_coeff, x_min, x_max)."""
    b_geo = 1.0 / _GSCP3_BGEO_DEN
    a_geo = _pw(1.0 / g["zami"], b_geo)
    mu, nu, mono = _GSCP3_MU, _GSCP3_NU, dsd_type == 1
    if dsd_type == 2:
        mu, nu = mu_in, nu_in
    c = [0.0, 0.0, 0.0, 0.0]
    if reff_param == 0:
        c[0], c[1] = a_geo, b_geo
        if not mono:
            bf = (_gam((3.0 * b_geo + nu + 1.0) / mu) / _gam((2.0 * b_geo + nu + 1.0) / mu)
                  * _pw(_gam((nu + 1.0) / mu) / _gam((nu + 2.0) / mu), b_geo))
            c[0] = c[0] * bf
    elif reff_param in (1, 11):
        c[0] = math.sqrt(_FU_C1_NUM * math.sqrt(_FU_SQRT) * _RHOI * a_geo / _FU_C1_DEN)
        c[1] = (b_geo - 1.0) / 2.0
        c[2] = math.sqrt(_FU_SQRT) / _FU_C3_DEN / a_geo
        c[3] = -b_geo
        if not mono:
            bf = (_gam((b_geo + 2.0 * nu + 3.0) / mu / 2.0) / _gam((nu + 2.0) / mu)
                  * _pw(_gam((nu + 1.0) / mu) / _gam((nu + 2.0) / mu), (b_geo - 1.0) / 2.0))
            bf2 = (_gam((-b_geo + nu + 2.0) / mu) / _gam((nu + 2.0) / mu)
                   * _pw(_gam((nu + 1.0) / mu) / _gam((nu + 2.0) / mu), -b_geo))
            c[0], c[2] = c[0] * bf, c[2] * bf2
    else:
        raise ValueError(f"ICON reff: reff_param {reff_param!r} not 0, 1 or 11 for gscp3")
    return c, g["zmi0"], _GSCP3_XMAX


def _monodisperse_spherical():
    a = _ICON_PI / _GEO_SPHERE * _RHOH2O
    return [_pw(a, -1.0 / _B_SPHERE), 1.0 / _B_SPHERE, 0.0, 0.0]


def icon_init_reff_calc(hydrometeor: int, grid_scope: int, microph_param: int, *,
                        has_qtot: bool = False, has_ncn3d: bool = False, has_ncn2d: bool = False,
                        ncn_param: int | None = None, dsd_type: int | None = None,
                        reff_param: int | None = None, reff_fac: float | None = None,
                        x_min: float | None = None, x_max: float | None = None,
                        mu: float | None = None, nu: float | None = None,
                        r_max: float | None = None, r_min: float | None = None,
                        graupel_config: IconGraupelConfig = IconGraupelConfig()) -> IconReffCalc:
    """``init_reff_calc`` (``None`` = argument absent).  Raises ``ValueError`` where ICON
    returns ``return_fct = .FALSE.`` or calls ``finish``, and for options ICON does not
    handle or the port does not carry (votes E3, E6, F4)."""
    if hydrometeor not in (0, 1, 2, 3, 4):
        raise ValueError(f"ICON reff: hydrometeor {hydrometeor!r} not in 0..4")
    if grid_scope not in (0, 1, 2):
        raise ValueError(f"ICON reff: grid_scope {grid_scope!r} not in 0, 1, 2")
    if microph_param in (4, 5, 6, 7, 8, 9):
        raise ValueError(f"ICON reff: microph_param {microph_param} needs the Seifert-Beheng "
                         "two-moment coefficients (two_mom_reff_coefficients), not ported")
    if microph_param not in (1, 2, 3, _MICROPH_SPHERE, _MICROPH_RRTM):
        raise ValueError(f"ICON reff: microph_param {microph_param!r} not in 1, 2, 3, 100, 101")
    g = icon_graupel_coefficients(graupel_config)
    mu_c = _DSD_UNSET if mu is None else float(mu)
    nu_c = _DSD_UNSET if nu is None else float(nu)
    xr_min, xr_max = _R_MIN_DEF, _R_MAX_DEF
    xs = _X_CONST * _ICON_PI * _RHOH2O
    xm_min, xm_max = xs * _pw(xr_min, 3.0), xs * _pw(xr_max, 3.0)
    dsd = 0 if dsd_type is None else int(dsd_type)
    rp = 0 if reff_param is None else int(reff_param)
    ncnp = 0 if ncn_param is None else int(ncn_param)
    fac = 1.0 if reff_fac is None else float(reff_fac)
    if dsd not in (0, 1, 2):
        raise ValueError(f"ICON reff: dsd_type {dsd!r} not in 0, 1, 2")
    if ncnp not in (-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, _NCN_EXTERNAL, _NCN_CLOUD_NUM_RAD):
        raise ValueError(f"ICON reff: ncn_param {ncnp!r} unknown (calculate_ncn)")
    if (4 <= ncnp <= 7 or ncnp == 9) and not has_ncn3d:
        raise ValueError("ICON reff: ncn_param 4-7/9 needs the 3-D number concentration")
    if 1 <= ncnp <= 3 and not 1 <= microph_param <= 3 and hydrometeor >= 2:
        raise ValueError("ICON reff: one-moment ncn for rain/snow/graupel needs a one-moment scheme")
    if dsd == 2 and (mu_c < _DSD_UNSET_TEST or nu_c < _DSD_UNSET_TEST):
        raise ValueError("ICON reff: dsd_type 2 needs mu and nu")
    if grid_scope == 1 and not has_qtot:
        grid_scope = 0
    if grid_scope == 2 and not has_qtot:
        raise ValueError("ICON reff: grid_scope 2 (sub-grid) needs the total mixing ratio")
    rc, nc = [0.0] * 4, [0.0] * 3   # pinned (vote E10)
    if microph_param in (1, 2):
        rc, nc, xm_min, xm_max = _one_mom(hydrometeor, dsd, rp, mu_c, nu_c, xm_min, xm_max, g)
    elif microph_param == 3:
        rc, xm_min, xm_max = _gscp3(dsd, rp, mu_c, nu_c, g)
    elif microph_param == _MICROPH_RRTM:
        if hydrometeor == 0:
            rc = _monodisperse_spherical()
            xr_min, xr_max = _RRTM_QC_RMIN, _RRTM_QC_RMAX
        elif hydrometeor == 1:
            rc = [_RRTM_QI_C1, _RRTM_QI_C2, 0.0, 0.0]
            ncnp = -1
            xr_min, xr_max = _RRTM_QI_RMIN, _RRTM_QI_RMAX
        else:
            raise ValueError("ICON reff: RRTM (microph_param 101) is only for cloud water and ice")
    else:   # 100, spherical liquid particles
        rc = _monodisperse_spherical()
        if dsd == 2:
            bf = (_gam((nu_c + 4.0) / mu_c) / _gam((nu_c + 3.0) / mu_c)
                  * _pw(_gam((nu_c + 1.0) / mu_c) / _gam((nu_c + 4.0) / mu_c), 1.0 / _B_SPHERE))
            rc[0] = rc[0] * bf
    if x_min is not None:
        xm_min = float(x_min)
    if x_max is not None:
        xm_max = float(x_max)
    if r_min is not None:
        xr_min = float(r_min)
    if r_max is not None:
        xr_max = float(r_max)
    incloud = 0   # pinned (vote E10): ICON leaves it unset when ncn_param is absent
    if ncn_param is not None:
        if 1 <= ncnp <= 3:
            incloud = 1 if hydrometeor in (0, 1) else 0
        elif 4 <= ncnp <= 9:
            incloud = 0
        else:
            incloud = 1
    if rp not in (0, 1, 11):
        raise ValueError(f"ICON reff: reff_param {rp!r} not in 0, 1, 11")
    return IconReffCalc(hydrometeor, microph_param, grid_scope, rp, dsd, ncnp, incloud,
                        bool(has_qtot), bool(has_ncn3d), bool(has_ncn2d), tuple(rc), tuple(nc),
                        float(xm_min), float(xm_max), float(xr_min), float(xr_max), mu_c, nu_c, fac)


def icon_reff_constants(calc: IconReffCalc,
                        graupel_config: IconGraupelConfig = IconGraupelConfig()) -> dict:
    """Every real the kernels read, as Python floats; pass it TRACED (a jit argument) so
    XLA cannot fold a division by a literal (cloud-cover vote W2)."""
    g = icon_graupel_coefficients(graupel_config)
    z1oe_rho = _DUST_Z12 / LN2_F32
    c = dict(
        reff_c1=calc.reff_coeff[0], reff_c2=calc.reff_coeff[1], reff_c3=calc.reff_coeff[2],
        reff_c4=calc.reff_coeff[3], ncn_c1=calc.ncn_coeff[0], ncn_c2=calc.ncn_coeff[1],
        ncn_c3=calc.ncn_coeff[2], x_min=calc.x_min, x_max=calc.x_max, r_min=calc.r_min,
        r_max=calc.r_max, reff_fac=calc.reff_fac, eps=_REFF_EPS,
        cloud_num=g["cloud_num"], ageo_snow=g["ageo_snow"], zn0s1=g["zn0s1"], zn0s2=g["zn0s2"],
        znimax=g["znimax"], zlog_10=g["zlog_10"], t0=g["t0"], cooper_a=g["cooper_a"],
        cooper_b=g["cooper_b"], tc_max=g["n0s_tc_max"], tc_min=g["n0s_tc_min"], nnr=g["n0s_nnr"],
        n0s_fac=g["n0s_fac"], n0s_lo=g["n0s_lo_fac"], n0s_hi=g["n0s_hi_fac"], n0s_max=g["n0s_max"],
        n0s_min=g["n0s_min"],
        mma=[g[f"mma{i}"] for i in range(1, 11)], mmb=[g[f"mmb{i}"] for i in range(1, 11)],
        dust_c=_DUST_THREE / (_DUST_FOUR * PI_F32),
        dust_den=_DUST_BETA_EXT * _DUST_RHO * cube_folded(_DUST_R),
        z1oe=_DUST_Z1OE, z1oe_rho=z1oe_rho,
        z1oe_eff=(_DUST_Z1OE * z1oe_rho) / (_DUST_Z1OE + z1oe_rho),
    )
    return c


def cube_folded(x):
    """``x**3`` of a PARAMETER, folded by gfortran at compile time (MPFR): the exact
    cube rounded once."""
    return float(Fraction(x) ** 3)


_exp = jnp.exp   # hooks: the oracle test swaps in glibc exp / log / pow
_log = jnp.log
_pow = jnp.power


def _region(shape, iv_start, iv_end, k_start):
    ncol, nlev = shape
    col = (jnp.arange(ncol) >= iv_start) & (jnp.arange(ncol) < iv_end)
    return col[:, None] & (jnp.arange(nlev) >= k_start)[None, :]


def _in_region(w, reg):
    return (w & reg) if w.dtype == jnp.bool_ else jnp.where(reg, w, 0.0)


def _absent(sw, hard, q, floor):
    """``q < floor``: 1 minus the presence band (exactly 1 at ``q <= floor``; rule C9)."""
    return sw.le("presence_width", hard, q - floor, 1.0)


def _sw(widths):
    return Switches(icon_reff_widths() if widths is None else widths)


def icon_reff_mapping(calc: IconReffCalc, q, qtot=None, *, gscp3: bool = False,
                      iv_start: int = 0, iv_end: int | None = None, k_start: int = 0,
                      widths: dict | None = None):
    """``mapping_indices`` (``gscp3 = False``) / ``mapping_indices_gscp3``: the cells
    ICON computes, as a bool mask (hard) or a weight in [0, 1]."""
    sw = _sw(widths)
    if calc.has_qtot != (qtot is not None):
        raise ValueError("ICON reff: pass qtot exactly when the calc was built with has_qtot")
    qmin = _ICON_ZCLDLIM if gscp3 else _MAP_QMIN
    gs = calc.grid_scope
    if gs == 0:
        qq = qtot if calc.has_qtot else q
        w = sw.pres(qq > qmin, qq, qmin)
    elif gscp3:
        h = _GSCP3_SPLIT * qtot
        pt = sw.pres(qtot > qmin, qtot, qmin)
        if gs == 1:
            w = and_(sw.cgt(q > h, q, h), pt)
        else:
            w = and_(sw.gt("comparison_rel_width", q < h, h - q, jnp.abs(q) + jnp.abs(h)), pt)
    elif gs == 1:
        w = and_(sw.pres(q > _MAP_QSUB, q, _MAP_QSUB), sw.pres(qtot > qmin, qtot, qmin))
    else:
        w = and_(sw.pres(qtot > qmin, qtot, qmin), _absent(sw, q < _MAP_QSUB, q, _MAP_QSUB))
    ncol = q.shape[0]
    return _in_region(w, _region(q.shape, iv_start, ncol if iv_end is None else iv_end, k_start))


def icon_ice_nucleation_cooper(c, t):
    """``ice_nucleation_cooper`` [1/m^3] at temperature ``t`` [K], without the caller's cap."""
    return c["cooper_a"] * _exp(c["cooper_b"] * (c["t0"] - t))


def icon_ice_nucleation_demott(sw, c, t, aerncn):
    """``ice_nucleation_demott`` [1/m^3] at ``t`` [K] and dust number ``aerncn`` [1/m^3]."""
    znin = (_DEMOTT_L_TO_M3 * _pow(_DEMOTT_M3_TO_CM3 * aerncn, _DEMOTT_BETA)
            * _exp(_DEMOTT_GAMA * (c["t0"] - t) + _DEMOTT_DELTA))
    return sw.max(sw.min(znin, _DEMOTT_MAX), _DEMOTT_MIN)


def icon_ncn_from_tau_aerosol_speccnconst_dust(sw, c, hhl, hhl1, aer_dust):
    """``ncn_from_tau_aerosol_speccnconst_dust`` (per cell; ``aer_dust`` per column)."""
    nscale = c["dust_c"] * (aer_dust / c["dust_den"])
    z0 = sw.max(jnp.full_like(hhl, _DUST_ZTRANS), hhl)
    rho_air_0 = _DUST_RHO_MSL * _exp(-z0 / c["z1oe_rho"])
    nscale = nscale / (rho_air_0 * (c["z1oe_rho"] * (_exp((z0 - hhl) / c["z1oe_rho"]) - 1.0)
                                    + c["z1oe_eff"] * (1.0 - _exp((z0 - _DUST_ZMAX) / c["z1oe_eff"]))))
    z = _DUST_HALF * (hhl + hhl1)
    below = sw.le("comparison_rel_width", z <= z0, z - z0, jnp.abs(z) + jnp.abs(z0))
    ncn = if_(below, nscale * _DUST_RHO_MSL * _exp(-z / c["z1oe_rho"]),
              nscale * _exp((z0 - z) / c["z1oe"] - z / c["z1oe_rho"]) * _DUST_RHO_MSL)
    return sw.max(sw.min(ncn, _DUST_MAX), _DUST_MIN)


def icon_snow_n0(sw, c, t, rho, q, w):
    """``one_mom_calculate_ncn`` snow n0, ``isnow_n0temp = 2`` (vote E4); also the snow n0 of
    ``icon_radar_reflectivity.py``."""
    wt = sw.w["temperature_width_K"]
    if wt == 0:
        ztc = fmax(fmin(t - c["t0"], c["tc_max"]), c["tc_min"])
    else:
        ztc = smooth_max_c1(smooth_min_c1(t - c["t0"], c["tc_max"], wt), c["tc_min"], wt)
    nnr = c["nnr"]
    alf = _exp(poly_n0s(c["mma"], ztc, nnr) * c["zlog_10"])
    bet = poly_n0s(c["mmb"], ztc, nnr)
    m2s = sw.safe(q * rho / c["ageo_snow"], w)
    m3s = alf * _exp(bet * _log(m2s))
    hlp = c["zn0s1"] * _exp(c["zn0s2"] * ztc)
    zn0s = c["n0s_fac"] * m2s * ((m2s / m3s) * ((m2s / m3s) * (m2s / m3s)))
    zn0s = sw.max(zn0s, c["n0s_lo"] * hlp)
    zn0s = sw.min(zn0s, c["n0s_hi"] * hlp)
    zn0s = sw.min(zn0s, c["n0s_max"])
    return sw.max(zn0s, c["n0s_min"])


def icon_calculate_ncn(calc: IconReffCalc, consts, weight, *, q, qtot=None, ncn3d=None,
                       ncn2d=None, rho=None, t=None, z_ifc=None, cams5=None, cams6=None,
                       aer_dust=None, icpl_aero_ice: int = 0, irad_aero: int = 0,
                       widths: dict | None = None):
    """``calculate_ncn``: the number concentration on the mapped cells, 0 elsewhere."""
    sw = _sw(widths)
    c = consts
    p = calc.ncn_param
    zero = jnp.zeros_like(q)
    qq = qtot if (calc.has_qtot and calc.grid_scope != 1) else q
    if p == -1:
        return zero
    if p == 0:
        val = c["cloud_num"] + zero
    elif p in (1, 2, 3):
        h = calc.hydrometeor
        if h == 0:
            val = (ncn2d[:, None] + zero) if calc.has_ncn2d else (c["cloud_num"] + zero)
        elif h == 1:
            if icpl_aero_ice == 1:
                if irad_aero in (7, 8):
                    aerncn = rho * (cams5 * _CAMS5_NUM + cams6 * _CAMS6_NUM)
                elif irad_aero == 6:
                    aerncn = icon_ncn_from_tau_aerosol_speccnconst_dust(sw, c, z_ifc[:, :-1], z_ifc[:, 1:],
                                                                        aer_dust[:, None])
                else:
                    raise ValueError("ICON reff: icpl_aero_ice = 1 only for irad_aero = 6, 7, 8")
                val = icon_ice_nucleation_demott(sw, c, t, aerncn)
            else:
                val = sw.min(icon_ice_nucleation_cooper(c, t), c["znimax"])
        elif h in (2, 4):
            val = c["ncn_c1"] * _exp(c["ncn_c2"] * _log(sw.safe(rho * qq, weight)))
        else:
            zn0s = icon_snow_n0(sw, c, t, rho, qq, weight)
            val = (c["ncn_c1"] * _exp(c["ncn_c3"] * _log(zn0s))
                   * _exp(c["ncn_c2"] * _log(sw.safe(rho * qq, weight))))
    elif p in (4, 5, 6, 7, 8, 9, _NCN_EXTERNAL):
        if not calc.has_ncn3d or ncn3d is None:
            raise ValueError("ICON reff: a 3-D cloud number field (cdnc/qn) is needed")
        val = ncn3d
    else:   # 102
        if not calc.has_ncn2d or ncn2d is None:
            raise ValueError("ICON reff: surface cloud number (ncn2d) is needed for ncn_param 102")
        val = ncn2d[:, None] + zero
    return if_(weight, val, zero)


def icon_calculate_reff(calc: IconReffCalc, consts, weight, *, rho, q, qtot=None, ncn, reff_in,
                        clc=None, fr_gl=None, fr_land=None, widths: dict | None = None):
    """``calculate_reff``: returns ``(reff, ncn)``; ``ncn`` is ICON's INOUT array
    (scaled by ``clc`` on the mapped cells for in-cloud number parameterizations)."""
    sw = _sw(widths)
    c = consts
    gs = calc.grid_scope
    qq = (qtot if calc.has_qtot else q) if gs == 0 else (q if gs == 1 else qtot)
    if calc.ncn_param_incloud == 1 and calc.ncn_param >= 0:
        ncn = if_(weight, ncn * clc, ncn)
    if calc.microph_param != _MICROPH_RRTM:
        rp = calc.reff_param
        x = (qq / (ncn + c["eps"])) if rp == 11 else (rho * qq / (ncn + c["eps"]))
        x = sw.max(sw.min(x, c["x_max"]), c["x_min"])
        lx = _log(x)
        if rp == 0:
            new = _REFF_HALF * c["reff_c1"] * _exp(c["reff_c2"] * lx)
        else:
            new = _REFF_HALF / (c["reff_c1"] * _exp(c["reff_c2"] * lx) + c["reff_c3"] * _exp(c["reff_c4"] * lx))
            if rp == 11:
                new = c["reff_fac"] * new
    elif calc.hydrometeor == 0:
        x = rho * qq / (ncn + c["eps"])
        bf = _ZKAP_CONT * (fr_land - fr_gl) + _ZKAP_MRTM * (1.0 - fr_land + fr_gl)
        new = _REFF_HALF * bf[:, None] * c["reff_c1"] * _exp(c["reff_c2"] * _log(sw.safe(x, weight)))
        new = sw.max(sw.min(new, c["r_max"]), c["r_min"])
    else:
        x = rho * qq * _RRTM_QI_G_PER_KG / (clc + c["eps"])
        new = c["reff_c1"] * _exp(c["reff_c2"] * _log(sw.safe(x, weight)))
        new = sw.max(sw.min(new, c["r_max"]), c["r_min"])
    return if_(weight, new, reff_in), ncn


def icon_combine_reff(q1, reff1, q2, reff2, clc, *, iv_start: int = 0, iv_end: int | None = None,
                      k_start: int = 0, widths: dict | None = None):
    """``combine_reff``: merge phase 2 into phase 1 keeping ``q/reff`` summed;
    returns ``(q1, reff1, clc)``."""
    sw = _sw(widths)
    zero, one = jnp.zeros_like(q1), jnp.ones_like(q1)
    w2 = and_(sw.cgt(reff2 > _COMB_REFF2_MIN, reff2, _COMB_REFF2_MIN),
              sw.pres(q2 > _COMB_QCRIT, q2, _COMB_QCRIT))
    w1 = sw.cgt(reff1 > _COMB_REFF1_MIN, reff1, _COMB_REFF1_MIN)
    q_ov = q1 / sw.safe(reff1, w1) + q2 / sw.safe(reff2, w2)
    wb = sw.cgt(q_ov > _COMB_QOVR_MIN, q_ov, _COMB_QOVR_MIN)
    qs = q1 + q2
    q_in = if_(w1, if_(wb, qs, zero), q2)
    r_in = if_(w1, if_(wb, qs / sw.safe(q_ov, wb), zero), reff2)
    reg = _region(q1.shape, iv_start, q1.shape[0] if iv_end is None else iv_end, k_start)
    return (jnp.where(reg, if_(w2, q_in, q1), q1), jnp.where(reg, if_(w2, r_in, reff1), reff1),
            jnp.where(reg, if_(w2, one, clc), clc))


def icon_set_max_reff(q, reff, reff_max, *, iv_start: int = 0, iv_end: int | None = None,
                      k_start: int = 0, widths: dict | None = None):
    """``set_max_reff``: cap ``reff`` at ``reff_max`` keeping ``q/reff``; returns ``(q, reff)``."""
    sw = _sw(widths)
    w = sw.cgt(reff > reff_max, reff, reff_max)
    reg = _region(q.shape, iv_start, q.shape[0] if iv_end is None else iv_end, k_start)
    qn = if_(w, q * reff_max / sw.safe(reff, w), q)
    rn = if_(w, jnp.zeros_like(reff) + reff_max, reff)
    return jnp.where(reg, qn, q), jnp.where(reg, rn, reff)


# --- mo_nwp_reff_interface (combine_phases_radiation_reff) ---
ICON_REFF_MAX_QC = 30.0e-6    # reff_max_qc [m], RRTM liquid table maximum
ICON_REFF_MAX_QI = 99.0e-6    # reff_max_qi [m], ecRad ice maximum
_NWP_LIQ_NU, _NWP_LIQ_MU = 5.0, 3.0   # cloud-water gamma DSD of icalc_reff 1/2


def icon_nwp_cloud_reff(t, rho, q_c, q_i, clc, r_eff_liq_in, r_eff_ice_in, *, n_cloud=None,
                        n_cloud_in_cloud: bool = False, ice_radius_factor: float = 1.0,
                        widths: dict | None = None,
                        graupel_config: IconGraupelConfig = IconGraupelConfig()):
    """ICON's radiative radii for ``icalc_reff`` 1/2 (``mo_nwp_reff_interface``):
    cloud water spherical (gamma, nu = 5, mu = 3; number = ``n_cloud`` as ICON's
    ``acdnc``, else the constant ``cloud_num``), cloud ice Fu hexagonal with the Cooper
    number, both grid + sub-grid (``grid_scope`` 0 reads only the total ``q``), then
    ``set_max_reff`` (30 / 99 um).  Returns ``(r_eff_liq, r_eff_ice, f_liq, f_ice)``,
    ``f`` = the factor ``set_max_reff`` applies to the radiative water (1 where uncapped).
    Units: ``t`` [K], ``rho`` [kg/m3], ``q_c`` / ``q_i`` grid-mean [kg/kg], ``clc``
    grid-box fraction, ``n_cloud`` [1/m3] (ICON's ``acdnc``), radii [m].
    ``ice_radius_factor`` multiplies ICON's ice radius before it is blended with
    ``r_eff_ice_in`` (a caller's radius convention; 1 = ICON's).

    Wiring choices (votes WR1-WR10 in the port's RULES.md): ICON's clc scaling of the
    number (``ncn_param_incloud``) applies to an in-cloud number (``n_cloud_in_cloud`` or
    the constant ``cloud_num``), not to a grid-mean tracer; cells ICON does not compute
    (total ``q <= 1e-6``, ICON radius 0) keep ``r_eff_*_in``.  KNOWN DIFFERENCES vs
    ICON's driver: rain, snow and graupel are not combined into the radiative phases
    (``icpl_rad_reff`` 1 does), and the uncomputed cells keep the caller's radius."""
    has_n = n_cloud is not None
    liq = icon_init_reff_calc(0, 0, _MICROPH_SPHERE, has_qtot=True, has_ncn3d=has_n,
                              ncn_param=_NCN_EXTERNAL if has_n else 0, dsd_type=2,
                              nu=_NWP_LIQ_NU, mu=_NWP_LIQ_MU,
                              reff_param=0, graupel_config=graupel_config)
    if has_n and not n_cloud_in_cloud:
        liq = liq._replace(ncn_param_incloud=0)
    ice = icon_init_reff_calc(1, 0, 2, has_qtot=True, reff_param=1, ncn_param=1,
                              graupel_config=graupel_config)
    out = []
    for calc, q, r_in, r_max, fac in ((liq, q_c, r_eff_liq_in, ICON_REFF_MAX_QC, 1.0),
                                      (ice, q_i, r_eff_ice_in, ICON_REFF_MAX_QI, ice_radius_factor)):
        c = icon_reff_constants(calc, graupel_config)
        w = icon_reff_mapping(calc, q, q, widths=widths)
        ncn = icon_calculate_ncn(calc, c, w, q=q, qtot=q, ncn3d=n_cloud if calc is liq else None,
                                 rho=rho, t=t, widths=widths)
        r, _ = icon_calculate_reff(calc, c, w, rho=rho, q=q, qtot=q, ncn=ncn,
                                   reff_in=jnp.zeros_like(q), clc=clc, widths=widths)
        f, r = icon_set_max_reff(jnp.ones_like(q), r, r_max, widths=widths)
        out.append((if_(w, r * fac, r_in), if_(w, f, jnp.ones_like(q))))   # fac may be traced
    (r_liq, f_liq), (r_ice, f_ice) = out
    return r_liq, r_ice, f_liq, f_ice
