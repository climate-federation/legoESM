"""ICON 2026.10 parcel-ascent and column diagnostics (``src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90``).

Output diagnostics only; nothing feeds back on the model state.  One function per ICON routine:

* :func:`icon_parcel_ascent` -- ``ascent`` (:3458): dry, then moist ascent of one parcel per column; CAPE, CIN,
  CAPE up to 3 km, lifting condensation level, level of free convection, lifted index at 500 hPa;
* :func:`icon_cape_cin_ml` -- ``cal_cape_cin`` (:2656): the mean parcel of the lowest 50 hPa;
* :func:`icon_cape_cin_mu` -- ``cal_cape_cin_mu`` (:2866): most unstable parcel, start level from theta_e;
* :func:`icon_cape_cin_mu_cosmo` -- ``cal_cape_cin_mu_COSMO`` (:2976): most unstable parcel, one ascent from
  every level less than 300 hPa above the lowest one;
* :func:`icon_si_sli_swiss` -- ``cal_si_sli_swiss`` (:3095): Showalter index, surface lifted index, SWISS12, SWISS00;
* :func:`icon_cloud_top` -- ``cal_cloudtop`` (:3384); :func:`icon_snowfall_limit` -- ``calsnowlmt`` (:163);
* :func:`icon_vertical_integral` -- ``vert_integral_vec_1d`` (:5933);
* :func:`icon_fqvs` (:3999), :func:`icon_fthetae` (:4022), :func:`icon_esat_water` (:4043),
  :func:`icon_dewpoint_water` (:4061).

Arrays are ``(..., nlev)``, half-level heights ``hhl`` ``(..., nlev + 1)``; index 0 is the model top, heights are
positive upward, pressure increases downward.  Level indices are 0-based and -1 means "not found" (ICON: 1-based, 0).  ``kmoist`` is the highest
level used, a static integer.  Missing values are ICON's: :data:`ICON_MISSING`, :data:`ICON_MISSING_SNOWLMT`.

This is ICON's hard form: bit for bit with glibc's ``exp``, ``log``, ``log10`` and ``pow`` and without fused or
reordered operations, to the last bits otherwise.  Three properties of ICON a user should know:

* ``icon_cape_cin_mu`` starts from the LOWEST level (up to ``z_limit_m``) at which theta_e increases downward, not from
  the level of maximum theta_e that ICON's comment describes;
* the level nearest to a pressure or height (600 and 650 hPa, 3000 and 6000 m) is never searched for in the
  lowest layer;
* SWISS12 does not test whether the surface lifted index exists: a missing one (-999.9) goes into the sum.

Oracle, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_cape_parcel/RULES.md``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10, tetens_vapor_pressure

from legoesm import constants

ICON_MISSING = -999.9
ICON_MISSING_SNOWLMT = -999.0

# --- thermodynamic constants (mo_physical_constants.f90:135-151) ---
_P0 = constants.p0ref_icon
_GRAV = constants.g_icon
_TMELT = constants.T_freeze
_KAPPA = constants.R_d_icon / constants.c_pd           # rd_o_cpd
_RDV = constants.R_d_icon / constants.R_v              # rdv
_O_M_RDV = 1.0 - constants.R_d_icon / constants.R_v    # o_m_rdv
_VTMPC1 = constants.R_v / constants.R_d_icon - 1.0     # vtmpc1
_ALVDCP = constants.L_v_icon / constants.c_pd          # alvdcp
# --- saturation over water, (c3les, c4les) per itype_satpres_coeffs: 1 = DWD (ICON default), 2 = IFS ---
_C1ES = 610.78   # satcurve-ok: ICON init_satpres_coeffs c1es
_SATPRES = {1: (17.269, 35.86), 2: (17.502, 32.19)}
_ESAT_T_MARGIN = 1.0e-6      # [K] no vapour pressure at or below c4les + this (:4050)
_DEWPOINT_Q_MIN = 1.0e-16    # up to it the dew point is c4les (:4072)
# --- parcel ascent (:3565-3585, :3865, :3976) ---
_NEWTON_EPS = float(np.float32(0.03))   # [K] ICON's literal has no kind: single precision
_NEWTON_MAX = 21                        # updates; ICON stops at icount > 20
_CC_COMP = 2.0                          # an LFC restarts the search if this times the CIN below it exceeds the CAPE so far
_CAPE_MIN = 1.0e-8                      # [J/kg] below it CIN is missing
_P_SI_STOP = 50000.0                    # [Pa] level of the lifted indices
_Z_CAPE_3KM = 3000.0                    # [m above ground]
# --- parcels ---
_ML_DEPTH = 5000.0           # [Pa] mixed layer (:2720)
_MU_DEPTH = 30000.0          # [Pa] COSMO search depth (:3022)
_P_SI_START = 85000.0        # [Pa] start of the Showalter parcel (:3147)
# --- temperature at the LCL, Bolton (1980) Eq. 15 (:2924-2925) ---
_LCL_T_DEW_MIN, _LCL_T_OFFSET, _LCL_LOG_SCALE = 57.0, 56.0, 800.0
# --- SWISS indices (:3252-3375): levels, dew-point fit, weights ---
_P_SWISS00, _P_SWISS12 = 60000.0, 65000.0              # [Pa]
_Z_SWISS_LOW, _Z_SWISS_HIGH = 3000.0, 6000.0           # [m above sea level]
_SW_ES0, _SW_T0, _SW_A, _SW_B = 610.78, 273.16, 17.2693882, 35.86   # satcurve-ok: ICON's own dew-point inversion
_SW00_SHEAR, _SW00_DEWP = 0.4, 0.1
_SW12_SHEAR, _SW12_DEWP = 0.3, 0.3
_SI_DEFINED = -900.0                                   # a Showalter index below it is missing
# --- cloud top (:3447) ---
_CLC_TOP = 0.5
# --- snowfall limit (:194-206, :234), wet-bulb temperature after Egger/Joss ---
_Z_SNOW_TOP = 8000.0         # [m] highest reference half level searched
_HPA, _DECI = 100.0, 10.0
_ZA, _ZB, _ZC, _ZD = 0.78588481, 7.567, 2066.92605, 33.45
_ZE, _ZF = 0.622, 0.378      # const-ok: ICON's literals in calsnowlmt (:198-199), not its rdv; bitwise against the oracle
_ZG, _ZH, _ZI, _ZL, _ZM, _ZN, _ZO = 0.5, 0.6, 700.0, 0.1, 6400.0, 11.564, 1742.0
_WB_FLOOR = 1.0e-10          # humidity and vapour pressure [hPa]
# --- vertical integral (:5983) ---
_DZ_MIN = 1.0e-20            # [m] thinner layers are not divided by

_exp = jnp.exp     # hooks: the oracle comparison swaps in glibc's functions
_log = jnp.log
_log10 = jnp.log10
_pow = jnp.power


class IconCapeParcelConfig(NamedTuple):
    """What ICON's callers set (defaults: ``mo_nwp_diagnosis.f90:1719, 1895``)."""
    itype_satpres: int = 1       # saturation coefficients: 1 = DWD, 2 = IFS
    z_limit_m: float = 3000.0    # highest start level of icon_cape_cin_mu, above ground
    wbl_C: float = 1.3           # wet-bulb temperature at the snowfall limit


class ParcelAscent(NamedTuple):
    """Result of :func:`icon_parcel_ascent`."""
    cape: jax.Array          # [J/kg]
    cape_3km: jax.Array      # [J/kg] up to the level nearest to 3000 m above ground
    cin: jax.Array           # [J/kg] positive; ICON_MISSING without an LFC or CAPE
    k_lcl: jax.Array         # level where the parcel is first saturated, -1 = none
    k_lfc: jax.Array         # level of free convection, -1 = none
    lifted_index: jax.Array  # [K] environment minus parcel at 500 hPa; ICON_MISSING if 500 hPa is not crossed


class _Parcel(NamedTuple):
    """What the ascent carries from one level to the next."""
    tp: jax.Array            # parcel temperature
    qvp: jax.Array           # parcel specific humidity
    thp: jax.Array           # theta_e held constant above the LCL
    buo: jax.Array           # virtual temperature excess
    cape: jax.Array
    cape_3km: jax.Array
    cin: jax.Array           # negative
    cin_help: jax.Array      # the part of cin above the LFC
    lcl: jax.Array
    lfc: jax.Array
    second_lfc: jax.Array    # an LFC above a capping inversion was found: the search is over
    lifted_index: jax.Array


# ------------------------------------------------------------------------------------------ levels and columns
def _check_level(name, k, nlev):
    if not 0 <= k < nlev:
        raise ValueError(f"{name} must be a level index 0..{nlev - 1}, got {k}")


def _at(x, k):
    """``x(k)`` on the trailing level axis."""
    return jnp.take_along_axis(x, k[..., None], axis=-1)[..., 0]


def _first(hit, default):
    """The first level from the top where ``hit`` holds, ``default`` if there is none."""
    return jnp.where(jnp.any(hit, axis=-1), jnp.argmax(hit, axis=-1), default)


def _level_sum(x, reverse=False):
    """Sum over the levels one after the other, from the top (``reverse``: from the surface), as ICON's loops."""
    x = jnp.moveaxis(x, -1, 0)
    return jax.lax.scan(lambda total, layer: (total + layer, None), jnp.zeros_like(x[0]), x, reverse=reverse)[0]


def _above(x):
    """``x(k-1)``; the top level, which has none above it, gets its own."""
    return jnp.concatenate([x[..., :1], x[..., :-1]], axis=-1)


def _full_heights(hhl):
    return 0.5 * (hhl[..., :-1] + hhl[..., 1:])


def _nearest_level(x, target, kmoist):
    """The level where ``x``, which increases downward, is nearest to ``target``; the lower one of two at the same
    distance; -1 if ``target`` is not bracketed.  ICON looks at the pairs of neighbours from ``kmoist`` down except
    the lowest pair, and the highest bracketing pair wins (:3253-3294, :3715-3728)."""
    k, above = jnp.arange(x.shape[-1]), _above(x)
    hit = (x >= target) & (above <= target) & (k > kmoist) & (k < x.shape[-1] - 1)
    nearest = jnp.where(jnp.abs(x - target) <= jnp.abs(above - target), k, k - 1)
    return jnp.where(jnp.any(hit, axis=-1), _at(nearest, _first(hit, 0)), -1)


# ------------------------------------------------------------------------------------------ thermodynamic functions
def _satpres(config):
    if config.itype_satpres not in _SATPRES:
        raise ValueError(f"IconCapeParcelConfig.itype_satpres must be 1 or 2, got {config.itype_satpres!r}")
    return _SATPRES[config.itype_satpres]


def icon_esat_water(t, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Saturation vapour pressure over water [Pa]; 0 at and below ``c4les`` (35.86 K, IFS 32.19 K), and for a NaN."""
    c3, c4 = _satpres(config)
    warm = t > c4 + _ESAT_T_MARGIN
    return jnp.where(warm, tetens_vapor_pressure(_exp, _C1ES, c3, c4, _TMELT, jnp.where(warm, t, _TMELT)), 0.0)


def icon_fqvs(e, p):
    """Specific humidity at vapour pressure ``e``, which is limited to the pressure ``p``."""
    e = fmin_gf10(e, p)
    return _RDV * e / (p - _O_M_RDV * e)


def icon_fthetae(t, p, q):
    """Equivalent potential temperature of saturated air [K], Bolton (1980) Eq. 28."""
    return _pow(_P0 / p, _KAPPA) * t * _exp(_ALVDCP * q / (t * (1.0 - q)))


def icon_dewpoint_water(q, p, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Dew point over water [K]; ``c4les`` where ``q <= 1e-16``."""
    c3, c4 = _satpres(config)
    moist = q > _DEWPOINT_Q_MIN
    z = _log(p / (_RDV / jnp.where(moist, q, 1.0) + _O_M_RDV) / _C1ES)
    return jnp.where(moist, (z * c4 - c3 * _TMELT) / (z - c3), c4)


def _virtual_temperature(t, q):
    """ICON's form for this diagnostic: the factor takes the mixing ratio ``q / (1 - q)`` (:3878-3879)."""
    return t * (1.0 + _VTMPC1 * q / (1.0 - q))


# ------------------------------------------------------------------------------------------ parcel ascent
def _moist_adiabat(guess, thp, p, moist, config):
    """Temperature at which saturated air at ``p`` has the equivalent potential temperature ``thp``, and the number
    of updates.  ICON's iteration (:3835-3869): the slope is the difference over 1 K, the residual tested is
    the one BEFORE the update, and the updated value is kept."""
    def theta_e(t):
        return icon_fthetae(t, p, icon_fqvs(icon_esat_water(t, config), p))

    def update(_, state):
        t, running, count = state
        here = theta_e(t)
        new = t + (here - thp) / (theta_e(t - 1.0) - here)
        return jnp.where(running, new, t), running & ~(jnp.abs(here - thp) < _NEWTON_EPS), count + running

    t, _, count = jax.lax.fori_loop(0, _NEWTON_MAX, update, (guess, moist, jnp.zeros(moist.shape, dtype=int)))
    return t, count


def _ascent(te, qve, prs, hhl, kstart, qvp_start, te_start, kmoist, config, active=True):
    """The ascent and its profile: the :class:`_Parcel` after every level, the levels it visited, and the number of
    Newton updates (level axis first, starting with ``kmoist``)."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    kstart = jnp.broadcast_to(jnp.asarray(kstart), te.shape[:-1])
    tp_start = te_start * _pow(_P0 / _at(prs, kstart), _KAPPA)
    k_3km = _nearest_level(-(_full_heights(hhl) - hhl[..., -1:]), -_Z_CAPE_3KM, kmoist)

    def step(c, level):
        k, t_env, q_env, p, p_below, dz = level
        visited = active & (k <= kstart)

        # dry ascent until the parcel is saturated
        dry = c.lcl < 0
        tp = jnp.where(dry, tp_start * _pow(p / _P0, _KAPPA), c.tp)
        qvp = jnp.where(dry, qvp_start, c.qvp)
        saturated = dry & (qvp >= icon_fqvs(icon_esat_water(tp, config), p))
        lcl = jnp.where(saturated, k, c.lcl)
        thp = jnp.where(saturated, icon_fthetae(tp, p, qvp), c.thp)

        # moist ascent, on the LCL level too; first guess: the temperature so far, on the start level the environment's
        moist = visited & (lcl >= 0)
        t_moist, count = _moist_adiabat(jnp.where(k == kstart, t_env, tp), thp, p, moist, config)
        tp = jnp.where(moist, t_moist, tp)
        qvp = jnp.where(moist, icon_fqvs(icon_esat_water(tp, config), p), qvp)

        tv_env = _virtual_temperature(t_env, q_env)
        buo = _virtual_temperature(tp, qvp) - tv_env

        # LFC: buoyancy turns positive.  With CAPE below it, only if _CC_COMP times the CIN in between exceeds that CAPE
        # (a capping inversion); then everything restarts here and the search ends
        crossing = (buo > 0.0) & (c.buo <= 0.0) & ~c.second_lfc
        restart = crossing & (c.cape > 0.0) & (_CC_COMP * jnp.abs(c.cin_help) > c.cape)
        found = restart | (crossing & ~(c.cape > 0.0))
        lfc = jnp.where(found, k, c.lfc)
        cape = jnp.where(restart, 0.0, c.cape)
        cape_3km = jnp.where(restart, 0.0, c.cape_3km)
        cin_help = jnp.where(found, 0.0, c.cin_help)

        work = buo / tv_env * _GRAV * dz
        up = (buo >= 0.0) & (k <= lfc)
        down = (buo < 0.0) & (k < kstart)
        at_500 = (p <= _P_SI_STOP) & (p_below > _P_SI_STOP)
        new = _Parcel(
            tp=tp, qvp=qvp, thp=thp, buo=buo,
            cape=jnp.where(up, cape + work, cape),
            cape_3km=jnp.where(up & (k_3km >= 0) & (k >= k_3km), cape_3km + work, cape_3km),
            cin=jnp.where(down, c.cin + work, c.cin),
            cin_help=jnp.where(down, cin_help + work, cin_help),
            lcl=lcl, lfc=lfc, second_lfc=c.second_lfc | restart,
            lifted_index=jnp.where(at_500, t_env - tp, c.lifted_index))
        new = jax.tree.map(lambda a, b: jnp.where(visited, a, b), new, c)
        return new, (new, visited, count)

    p_below = jnp.concatenate([prs[..., 1:], jnp.zeros_like(prs[..., :1])], axis=-1)   # 0: the lowest level has none
    fields = (te, qve, prs, p_below, hhl[..., :-1] - hhl[..., 1:])
    levels = (jnp.arange(kmoist, nlev), *(jnp.moveaxis(x[..., kmoist:], -1, 0) for x in fields))
    zero = jnp.zeros_like(te[..., 0])
    none = jnp.full(zero.shape, -1)
    start = _Parcel(tp=zero, qvp=zero, thp=zero, buo=zero, cape=zero, cape_3km=zero, cin=zero, cin_help=zero,
                    lcl=none, lfc=none, second_lfc=none >= 0, lifted_index=zero + ICON_MISSING)
    c, profile = jax.lax.scan(step, start, levels, reverse=True)
    cin = jnp.where((c.lfc < 0) | (jnp.abs(c.cape) < _CAPE_MIN), ICON_MISSING, jnp.abs(c.cin - c.cin_help))
    return ParcelAscent(c.cape, c.cape_3km, cin, c.lcl, c.lfc, c.lifted_index), profile


def icon_parcel_ascent(te, qve, prs, hhl, kstart, qvp_start, te_start, kmoist: int,
                       config: IconCapeParcelConfig = IconCapeParcelConfig()) -> ParcelAscent:
    """Lift a parcel of temperature ``te_start`` and humidity ``qvp_start`` from level ``kstart``: dry adiabatic to
    the first level where it is saturated, then at constant equivalent potential temperature without condensate.
    ``te, qve, prs`` are the environment [K, kg/kg, Pa]."""
    return _ascent(te, qve, prs, hhl, kstart, qvp_start, te_start, kmoist, config)[0]


def icon_cape_cin_ml(te, qve, prs, hhl, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``cape_ml, cin_ml, cape_3km, lcl_ml, lfc_ml`` [J/kg, J/kg, J/kg, m, m above ground] of the parcel with the mean
    humidity and potential temperature of the levels in the lowest 50 hPa (every level counts the same), started from
    the highest level in the lowest 25 hPa."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    used = jnp.arange(nlev) >= kmoist
    p_low = prs[..., -1:]
    layer = (prs > p_low - _ML_DEPTH) & used
    kstart = _first((prs > p_low - 0.5 * _ML_DEPTH) & used, nlev - 1)
    count = nlev - _first(layer, nlev)

    def mean(x):
        return _level_sum(jnp.where(layer, x, 0.0), reverse=True) / jnp.maximum(count, 1)

    # no level in the layer (a NaN pressure): the lowest level (:2812-2814)
    t_mean = mean(te * _pow(_P0 / prs, _KAPPA)) * _pow(_at(prs, kstart) / _P0, _KAPPA)
    a = icon_parcel_ascent(te, qve, prs, hhl, kstart, jnp.where(count > 0, mean(qve), qve[..., -1]),
                           jnp.where(count > 0, t_mean, te[..., -1]), kmoist, config)

    def height(k):
        return jnp.where(k < 0, ICON_MISSING, _at(_full_heights(hhl), k) - hhl[..., -1])

    return a.cape, a.cin, a.cape_3km, height(a.k_lcl), height(a.k_lfc)


def icon_cape_cin_mu(te, qve, prs, hhl, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``cape_mu, cin_mu`` [J/kg] of the parcel from the lowest level, not higher than ``z_limit_m`` above ground, whose
    theta_e exceeds that of the level above it (``kmoist`` if there is none)."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    t_dew = fmax_gf10(_LCL_T_DEW_MIN, icon_dewpoint_water(qve, prs, config))
    t_lcl = _LCL_T_OFFSET + 1.0 / (1.0 / (t_dew - _LCL_T_OFFSET) + _log(fmax_gf10(te / t_dew, 1.0)) / _LCL_LOG_SCALE)
    p_lcl = prs * _pow(t_lcl / te, 1.0 / _KAPPA)
    low = _full_heights(hhl) - hhl[..., -1:] <= config.z_limit_m
    theta_e = jnp.where(low, icon_fthetae(t_lcl, p_lcl, qve), -jnp.inf)       # ICON: -HUGE
    increase = (theta_e > _above(theta_e)) & (jnp.arange(nlev) > kmoist)
    kstart = nlev - 1 - _first(increase[..., ::-1], nlev - 1 - kmoist)
    a = icon_parcel_ascent(te, qve, prs, hhl, kstart, _at(qve, kstart), _at(te, kstart), kmoist, config)
    return a.cape, a.cin


def icon_cape_cin_mu_cosmo(te, qve, prs, hhl, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``cape_mu, cin_mu`` [J/kg] of the parcel with the largest CAPE among one ascent from every level less than
    300 hPa above the lowest one; the highest start level wins a tie."""
    _check_level("kmoist", kmoist, te.shape[-1])
    te, qve, prs = map(jnp.asarray, (te, qve, prs))     # indexed by a traced level

    def lift(k):
        near = prs[..., k] > prs[..., -1] - _MU_DEPTH
        return _ascent(te, qve, prs, hhl, k, qve[..., k], te[..., k], kmoist, config, active=near)[0]

    a = jax.vmap(lift)(jnp.arange(kmoist, te.shape[-1]))
    best = jnp.argmax(a.cape, axis=0)[None]
    return tuple(jnp.take_along_axis(x, best, axis=0)[0] for x in (a.cape, a.cin))


def icon_si_sli_swiss(te, qve, prs, hhl, u, v, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``si, sli, swiss12, swiss00`` [K]: Showalter index (parcel from the highest level with at least 850 hPa), surface
    lifted index (from the lowest level), and the two SWISS thunderstorm indices (Huntrieser et al. 1997)."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)

    def lifted_index(k):
        return icon_parcel_ascent(te, qve, prs, hhl, k, _at(qve, k), _at(te, k), kmoist, config).lifted_index

    lowest = jnp.full(te.shape[:-1], nlev - 1)
    k_850 = _first((prs >= _P_SI_START) & (jnp.arange(nlev) >= kmoist), nlev - 1)
    si = jnp.where(prs[..., -1] < _P_SI_START, ICON_MISSING, lifted_index(k_850))
    sli = lifted_index(lowest)

    z = _full_heights(hhl)
    k_600, k_650 = (_nearest_level(prs, p, kmoist) for p in (_P_SWISS00, _P_SWISS12))
    k_3km, k_6km = (_nearest_level(-z, -height, kmoist) for height in (_Z_SWISS_LOW, _Z_SWISS_HIGH))

    def speed(k):
        return jnp.sqrt(_at(u, k) * _at(u, k) + _at(v, k) * _at(v, k))

    def dew_point_depression(k):
        """And where it is undefined (no humidity)."""
        q = _at(qve, k)
        e = _at(prs, k) * q / (q + _RDV * (1.0 - q))
        x = _log(jnp.where(e <= 0.0, 1.0, e) / _SW_ES0)
        return fmax_gf10(_at(te, k) - (_SW_T0 * _SW_A - x * _SW_B) / (_SW_A - x), 0.0), e <= 0.0

    spread, dry = dew_point_depression(k_600)
    swiss00 = si + _SW00_SHEAR * (speed(k_6km) - speed(k_3km)) + _SW00_DEWP * spread
    swiss00 = jnp.where((k_600 < 0) | (k_3km < 0) | (k_6km < 0) | (si < _SI_DEFINED) | dry, ICON_MISSING, swiss00)
    spread, dry = dew_point_depression(k_650)
    swiss12 = sli - _SW12_SHEAR * (speed(k_3km) - speed(lowest)) + _SW12_DEWP * spread
    return si, sli, jnp.where((k_650 < 0) | (k_3km < 0) | dry, ICON_MISSING, swiss12), swiss00


# ------------------------------------------------------------------------------------------ other column diagnostics
def icon_cloud_top(clc, h, kmoist: int):
    """Height ``h`` of the highest level, from ``kmoist`` down, with a cloud cover above 0.5; ICON_MISSING without one."""
    nlev = clc.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    k = _first((clc > _CLC_TOP) & (jnp.arange(nlev) >= kmoist), -1)
    return jnp.where(k < 0, ICON_MISSING, _at(h, k))


def _wet_bulb_C(t, p, q):
    """Wet-bulb temperature after Egger and Joss [deg C] (:254-267).  The operands of the three MAX stand as gfortran
    compiled them, not as ICON writes them (RULES.md C11)."""
    p_hpa = p / _HPA
    e = fmax_gf10(_WB_FLOOR, q) * p_hpa / (_ZE + _ZF * fmax_gf10(q, _WB_FLOOR))
    x = _log10(fmax_gf10(_WB_FLOOR, e)) - _ZA
    t_dew = (_ZD * x - _ZC) / (x - _ZB)
    tl, tp = (t - _TMELT) * _DECI, (t_dew - _TMELT) * _DECI      # tenths of a degree
    zt = tp + _ZG * (tl - tp) * (_ZH - tp / _ZI)
    return _ZL * (tp + (tl - tp) / (1.0 + _ZM * _exp(_ZN * zt / (_ZO + zt)) / (p_hpa * _DECI)))


def icon_snowfall_limit(temp, pres, qv, hhl, hhl_ref, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Height above sea level [m] where the wet-bulb temperature reaches ``wbl_C``, interpolated upward from the first
    level that is as warm; ICON_MISSING_SNOWLMT without one.  ``hhl_ref`` ``(nlev + 1)`` are the half levels over sea
    level: the search starts one level below the first of them under 8000 m (on the third level if there is none)."""
    wet = _wet_bulb_C(temp, pres, qv)
    top = _first(jnp.asarray(hhl_ref) < _Z_SNOW_TOP, 1)
    k = _first((wet >= config.wbl_C) & (jnp.arange(wet.shape[-1]) > top), -1)
    above = jnp.maximum(k - 1, 0)
    z = _full_heights(hhl)
    z_low, wet_low = _at(z, k), _at(wet, k)
    limit = z_low + (_at(z, above) - z_low) * ((config.wbl_C - wet_low) / (_at(wet, above) - wet_low))
    return jnp.where(k < 0, ICON_MISSING_SNOWLMT, limit)


def icon_vertical_integral(hhl, f, zlow: float, zup: float, above_ground: bool, mean: bool = False,
                           rescale: bool = False, kstart: int = 0):
    """Integral of ``f`` [f m] over the heights ``zlow`` to ``zup`` (above ground, else above sea level).  ``mean``: divided
    by the thickness found inside the column; else ``rescale``: that mean times ``zup - zlow``, so that parts below
    the surface or above the top count with the mean value.  ``kstart`` is the first level summed."""
    _check_level("kstart", kstart, f.shape[-1])
    z = hhl - (hhl[..., -1:] if above_ground else 0.0)
    upper, lower = z[..., :-1], z[..., 1:]
    inside = (lower <= zup) & (upper >= zlow) & (jnp.arange(f.shape[-1]) >= kstart)
    dz = jnp.where(inside, fmin_gf10(upper, zup) - fmax_gf10(lower, zlow), 0.0)
    total, depth = _level_sum(jnp.where(inside, f * dz, 0.0)), _level_sum(dz)
    if not (mean or rescale):
        return total
    thick = depth > _DZ_MIN
    average = total / jnp.where(thick, depth, 1.0)
    return jnp.where(thick, average if mean else average * (zup - zlow), total)
