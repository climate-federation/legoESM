"""Aerosol functions of WRF v4.8.0 aerosol-aware Thompson microphysics (``mp_physics=28``).

Line-by-line JAX port of the parts of WRF ``phys/module_mp_thompson.F`` (tag
v4.8.0, commit 06d4240ae989cc3e50af412bb472df3d9048783c) that only the
aerosol-aware scheme (Thompson & Eidhammer 2014) uses:

====================================  =====================================
``Eff_aero``                          :func:`eff_aero`
``activ_ncloud`` + ``table_ccnAct``   :func:`activ_ncloud`, :func:`ccn_activation_table`
``iceDeMott``                         :func:`ice_demott`
``iceKoop``                           :func:`ice_koop`
``delta_p``                           :func:`delta_p`
``table_dropEvap``                    :func:`drop_evap_number_table`
aerosol part of ``thompson_init``     :func:`wrf_aerosol_profiles`
====================================  =====================================

Constants, gamma values and bins come from :mod:`.thompson_wrf_tables`.  Every
Fortran IF is a ``jnp.where`` on the same condition, so these are the hard
(piecewise-differentiable) forms.  Where the Fortran is undefined (a collector
that does not fall, an air temperature above 0 C in ``iceDeMott``) the kernel
never uses the value; the functions return a finite number with a zero gradient
there, so that masked levels stay free of NaN.

Facts of v4.8.0 that its comments or other versions of the scheme suggest otherwise:

* The Phillips et al. (2008) branch of ``iceDeMott`` (below water saturation) is
  commented out.  ``qv``, ``qvs`` and ``qvsi`` have no effect: the dust nuclei follow
  DeMott et al. (2010) at every humidity.  ``delta_p`` is called from those lines only.
* ``activ_ncloud`` returns ``NCCN*fraction``, without a lower limit on the fraction or
  a cap; the fractions of the table lie between 3.3e-4 and 0.9993.

Not ported: black carbon (``wif_input_opt = 2``) and ``calc_effectRad``, the effective
radii for WRF's radiation (legoESM's radiation derives its own from the carried droplet
and crystal numbers).
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W
from legoesm.core.smooth import max_rel, min_rel

__physics_contract__ = {
    "summary": (
        "Aerosol functions of WRF v4.8.0 Thompson mp_physics=28: scavenging efficiency, "
        "droplet activation, ice nucleation on dust, freezing of solution drops, number of "
        "droplets lost by evaporation, default aerosol profiles and surface emission."
    ),
    "inputs": {
        "D": "m", "Da": "m", "visc": "kg/m/s", "rhoa": "kg/m^3", "temp": "K", "w": "m/s",
        "nccn": "1/m^3", "tempc": "degC", "qv": "kg/kg", "qvs": "kg/kg", "qvsi": "kg/kg",
        "rho": "kg/m^3", "nifa": "1/m^3", "naero": "1/m^3", "dt": "s", "hgt": "m",
    },
    "outputs": {
        "eff_aero": "1", "activ_ncloud": "1/m^3", "ice_demott": "1/m^3", "ice_koop": "1/m^3",
        "tnc_wev": "1/m^3", "tnccn_act": "1", "nwfa": "1/kg", "nifa": "1/kg",
        "nwfa2d": "1/kg/s",
    },
    "sign_convention": "Every output is a number or an efficiency >= 0; w is positive upward.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Thompson & Eidhammer (2014), J. Atmos. Sci. 71, 3636-3658; "
        "WRF v4.8.0 phys/module_mp_thompson.F"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_thompson_wrf_aerosol_functions.py: "
        "every function equals the compiled WRF v4.8.0 function to round-off (fp64)."
    ),
}

# --- Eff_aero: Slinn (1983), Wang et al. (2010, ACP 10, 5685) ------------------
_MEAN_PATH = 0.0256e-6               # :4972 mean free path of air [m]
_CC_A, _CC_B, _CC_C = 1.257, 0.4, -0.55   # Cunningham slip correction
_RHO_AERO = 1000.0                   # particle density in the Stokes number [kg/m^3]
_ST_DEN = 9.0                        # St = Da^2 rho_a vt / (9 mu D)
_ST2_A, _ST2_B = 1.2, 1.0 / 12.0     # critical Stokes number
_BROWN_A, _BROWN_SC, _BROWN_B = 0.4, 0.3333, 0.16   # Brownian diffusion
_INTERCEPT = 0.02                    # interception, ratio of the viscosities
_IMPACT_C, _IMPACT_EXP = 0.666667, 1.5              # inertial impaction
_EFF_MIN, _EFF_MAX = 1.0e-5, 1.0

# --- activ_ncloud: parcel-model table (Feingold & Heymsfield; Eidhammer) --------
TA_NA = (10.0, 31.6, 100.0, 316.0, 1000.0, 3160.0, 10000.0)               # CCN [1/cm^3]
TA_WW = (0.01, 0.0316, 0.1, 0.316, 1.0, 3.16, 10.0, 31.6, 100.0)          # updraught [m/s]
NTB_ART, NTB_ARR, NTB_ARK = 7, 5, 4  # temperature, radius (0.01..0.16 um), kappa (0.2..0.8)
_TA_TK1, _TA_TK_ODT = 243.15, 0.1    # first temperature [K], 1/(10 K)
_IDX_RA, _IDX_KA = 3, 2              # :5229 fixed (1-based): 0.04 um, kappa 0.4
_NA_IN, _WW_IN = 1.0, 0.001          # step inside the table past either end (upper w: 1.0)
CCN_ACTIVATE = Path(__file__).resolve().parent / "data" / "CCN_ACTIVATE.BIN"

# --- iceDeMott: DeMott et al. (2010, PNAS 107, 11217) --------------------------
_DM_A, _DM_B, _DM_C, _DM_D = 5.94e-5, 3.33, -0.0264, 0.0033
_DM_NIFA_MIN = 0.5                   # [1/cm^3 at standard conditions]

# --- iceKoop: Koop et al. (2000, Nature 406, 611) -------------------------------
_KOOP_MU = (210368.0, 131.438, 3.32373e6, 41729.1)   # chemical potential, ice - pure water
_KOOP_J = (-906.7, 8502.0, 26924.0, 29180.0)         # log10 J(delta a_w)
_KOOP_LOGJ_MAX = 20.0
_KOOP_VOLUME = 4. / 3. * W.PI * (2.5e-6) ** 3        # :213 ar_volume, radius 0.025 um [cm^3]
_KOOP_N_MAX = 1000.0e3               # [1/m^3]

# --- thompson_init: default aerosols (:94-97, 482-565) --------------------------
NA_IN0, NA_CCN0, NA_CCN1 = 1.5e6, 300.0e6, 50.0e6    # [1/kg]; naIN1 is W.NA_IN1
_H01_LOW, _H01_HIGH = 0.8, 0.01      # e-folding factor below 1000 m, above 2500 m
_HGT_LOW, _HGT_HIGH = 1000.0, 2500.0
_HGT_KM = 0.001
_EMIS, _EMIS_DZ = 0.000196, 50.0     # surface source: 1.96e-4 /s in a 50 m deep layer


def eff_aero(D, Da, visc, rhoa, temp, species):
    """``Eff_aero``: collision efficiency of a collector of diameter ``D`` with
    aerosols of diameter ``Da``.  ``species`` (static): ``"r"``, ``"s"`` or ``"g"``.

    Where the collector does not fall (``D <= 0``; the rain polynomial is negative
    below 20.8 um) the formula is undefined and its limit, 1, is returned.
    """
    falls = D > 0.0
    d = jnp.where(falls, D, W.D0R)
    if species == "r":
        vt = W.rain_fall_speed(d)
    elif species == "s":
        vt = W.AV_S * d ** W.BV_S
    elif species == "g":
        c = W.init_constants()
        vt = float(c["av_g"][W.IDX_BG1 - 1]) * d ** float(c["bv_g"][W.IDX_BG1 - 1])
    else:
        raise ValueError(f"unknown collector species {species!r}; use 'r', 's' or 'g'")
    falls = falls & (vt > 0.0)
    vt = jnp.where(falls, vt, 1.0)

    cc = 1. + 2. * _MEAN_PATH / Da * (_CC_A + _CC_B * jnp.exp(_CC_C * Da / _MEAN_PATH))
    diff = constants.k_B_wrf_thompson * temp * cc / (3. * W.PI * visc * Da)
    re = 0.5 * rhoa * d * vt / visc
    sc = visc / (rhoa * diff)
    st = Da * Da * vt * _RHO_AERO / (_ST_DEN * visc * d)
    aval = 1. + jnp.log(1. + re)
    st2 = (_ST2_A + _ST2_B * aval) / (1. + aval)
    eff = (4. / (re * sc) * (1. + _BROWN_A * jnp.sqrt(re) * sc ** _BROWN_SC
                             + _BROWN_B * jnp.sqrt(re) * jnp.sqrt(sc))
           + 4. * Da / d * (_INTERCEPT + Da / d * (1. + 2. * jnp.sqrt(re))))
    impact = st > st2
    dst = jnp.where(impact, st - st2, 1.0)
    eff = jnp.where(impact, eff + (dst / (dst + _IMPACT_C)) ** _IMPACT_EXP, eff)
    return jnp.where(falls, jnp.maximum(_EFF_MIN, jnp.minimum(eff, _EFF_MAX)), _EFF_MAX)


@functools.lru_cache(maxsize=1)
def ccn_activation_table():
    """``tnccn_act[na, nw, nt, nr, nk]``: activated fraction of the CCN (float32).

    Verbatim ``run/CCN_ACTIVATE.BIN`` of WRF v4.8.0 (public domain, notice in
    ``data/WRF_LICENSE.txt``): one big-endian Fortran record of 4-byte reals.
    """
    shape = (len(TA_NA), len(TA_WW), NTB_ART, NTB_ARR, NTB_ARK)
    raw = np.frombuffer(CCN_ACTIVATE.read_bytes(), dtype=">f4", count=int(np.prod(shape)), offset=4)
    tab = raw.reshape(shape, order="F").astype(np.float32)
    tab.setflags(write=False)                  # one cached array for every caller
    return tab


def _cell(x, edges):
    """0-based ``i`` with ``edges[i] <= x < edges[i + 1]`` (the oracle's search loop)."""
    i = jnp.sum(x[..., None] >= jnp.asarray(edges, x.dtype), axis=-1) - 1
    return jnp.clip(i, 0, len(edges) - 2)


def activ_ncloud(temp, w, nccn, *, clip_width=0.0, interpolate_temperature=False):
    """``activ_ncloud``: droplets [1/m^3] activated from ``nccn`` [1/m^3] at updraught ``w``.

    Bilinear in the logarithms of number and updraught between the table entries,
    nearest entry in temperature, fixed size and hygroscopicity.  Values outside
    the table are moved a fixed step inside it, so at ``w <= 0.01`` m/s (zero and
    downward motion included) the scheme activates as at 0.011 m/s.

    Differentiable form (static arguments, :mod:`.thompson_wrf_smooth`): with
    ``clip_width > 0`` number and updraught are held at those inner values by C1 bounds
    of that relative width; ``interpolate_temperature`` is linear between the 10 K nodes.
    """
    dtype = jnp.result_type(temp, w, nccn)
    temp, w, nccn = (jnp.asarray(x, dtype) for x in (temp, w, nccn))
    n_local = nccn * 1.0e-6
    if clip_width > 0:
        n_local = min_rel(max_rel(n_local, TA_NA[0] + _NA_IN, clip_width),
                          TA_NA[-1] - _NA_IN, clip_width)
        w_local = min_rel(max_rel(w, TA_WW[0] + _WW_IN, clip_width),
                          TA_WW[-1] - 1.0, clip_width)
    else:
        n_local = jnp.where(n_local >= TA_NA[-1], TA_NA[-1] - _NA_IN,
                            jnp.where(n_local <= TA_NA[0], TA_NA[0] + _NA_IN, n_local))
        w_local = jnp.where(w >= TA_WW[-1], TA_WW[-1] - 1.0,
                            jnp.where(w <= TA_WW[0], TA_WW[0] + _WW_IN, w))
    i = _cell(n_local, TA_NA)
    j = _cell(w_local, TA_WW)
    k = jnp.clip(jnp.floor((temp - _TA_TK1) * _TA_TK_ODT + 0.5).astype(jnp.int32), 0, NTB_ART - 1)
    if interpolate_temperature:
        q = jnp.clip((temp - _TA_TK1) * _TA_TK_ODT, 0.0, NTB_ART - 1.0)
        k = jnp.minimum(jnp.floor(q), NTB_ART - 2.0).astype(jnp.int32)
    tab = jnp.asarray(ccn_activation_table()[..., _IDX_RA - 1, _IDX_KA - 1], dtype)
    log_na = jnp.asarray(np.log(TA_NA), dtype)
    log_ww = jnp.asarray(np.log(TA_WW), dtype)
    t = (jnp.log(n_local) - log_na[i]) / (log_na[i + 1] - log_na[i])
    u = (jnp.log(w_local) - log_ww[j]) / (log_ww[j + 1] - log_ww[j])

    def at(k):
        return ((1.0 - t) * (1.0 - u) * tab[i, j, k] + t * (1.0 - u) * tab[i + 1, j, k]
                + t * u * tab[i + 1, j + 1, k] + (1.0 - t) * u * tab[i, j + 1, k])

    fraction = at(k)
    if interpolate_temperature:
        fraction = fraction + (q - k) * (at(k + 1) - fraction)
    return nccn * fraction


def ice_demott(tempc, qv, qvs, qvsi, rho, nifa, *, floor_width=0.0):
    """``iceDeMott``: ice nuclei [1/m^3] active on ``nifa`` [1/m^3] dust particles at
    ``tempc`` [degC]; 0 at and above 0 C.  ``qv``, ``qvs``, ``qvsi`` have no effect
    in v4.8.0 (module docstring) and are kept for the oracle's argument list.
    ``floor_width > 0`` (static) makes the lower bound of the dust number C1.
    """
    del qv, qvs, qvsi
    cold = tempc < 0.0
    tc = jnp.where(cold, tempc, -1.0)
    rho_not0 = constants.rho_not0_wrf_thompson
    nifa_cc = max_rel(_DM_NIFA_MIN, nifa * rho_not0 * 1.0e-6 / rho, floor_width)
    xni = (_DM_A * (-tc) ** _DM_B) * nifa_cc ** (_DM_C * tc + _DM_D)
    xni = xni * rho / rho_not0 * 1000.
    return jnp.where(cold, jnp.maximum(0., xni), 0.)


def ice_koop(temp, qv, qvs, naero, dt, *, cap_width=0.0):
    """``iceKoop``: solution drops [1/m^3] of the ``naero`` [1/m^3] aerosols that
    freeze homogeneously within ``dt`` [s].  ``cap_width > 0`` (static) makes the cap of
    1000 per litre C1."""
    satw = qv / qvs
    mu_diff = (_KOOP_MU[0] + (_KOOP_MU[1] * temp) - (_KOOP_MU[2] / temp)
               - (_KOOP_MU[3] * jnp.log(temp)))
    a_w_i = jnp.exp(mu_diff / (constants.R_gas_wrf_thompson * temp))
    delta_aw = satw - a_w_i
    log_j_rate = (_KOOP_J[0] + (_KOOP_J[1] * delta_aw)
                  - (_KOOP_J[2] * delta_aw * delta_aw)
                  + (_KOOP_J[3] * delta_aw * delta_aw * delta_aw))
    j_rate = 10. ** jnp.minimum(_KOOP_LOGJ_MAX, log_j_rate)              # [1/cm^3/s]
    prob_h = jnp.minimum(1. - jnp.exp(-j_rate * _KOOP_VOLUME * dt), 1.)
    return jnp.maximum(0.0, jnp.where(
        prob_h > 0., min_rel(prob_h * naero, _KOOP_N_MAX, cap_width), 0.0))


def delta_p(yy, y1, y2, aa, bb):
    """``delta_p``: cubic step from ``aa`` (``yy <= y1``) to ``bb`` (``yy >= y2``) of
    Phillips et al. (2008); as in the oracle the closing bounds assume ``aa <= bb``.
    v4.8.0 calls it from commented-out lines only (module docstring).
    """
    a = 6. * (aa - bb) / ((y2 - y1) * (y2 - y1) * (y2 - y1))
    b = aa + (a * y1 * y1 * y1 / 6.) - (a * y1 * y1 * y2 * 0.5)
    cubic = b + (a * y1 * y2 * yy) + (-a * (y1 + y2) * 0.5 * yy * yy) + (a / 3. * yy * yy * yy)
    dab = jnp.where(yy <= y1, aa, jnp.where(yy >= y2, bb, cubic))
    dab = jnp.where(dab < aa, aa, dab)
    return jnp.where(dab > bb, bb, dab)


@functools.lru_cache(maxsize=1)
def drop_evap_number_table():
    """``table_dropEvap``: ``tnc_wev[idx_d, idx_c, idx_n]``, the droplets [1/m^3] of the
    spectrum (``r_c(idx_c)``, ``t_Nc(idx_n)``) not larger than ``Dc(idx_d)``."""
    tab = np.moveaxis(np.cumsum(W.cloud_psd(W.init_constants()), axis=-1), -1, 0)
    tab.setflags(write=False)                  # one cached array for every caller
    return tab


def wrf_aerosol_profiles(hgt):
    """Aerosols ``thompson_init`` fills in when the input has none.

    ``hgt`` (ncol, nz) [m] is the height above sea level of the LOWER interface of each
    layer (WRF's ``z_at_q``; ``hgt[:, 0]`` is the terrain).  Returns ``nwfa`` and ``nifa``
    [1/kg] (ncol, nz) and the surface source ``nwfa2d`` [1/kg/s] (ncol,) of the
    water-friendly aerosols; ``thompson_init`` has no source of ``nifa``.
    """
    h1 = hgt[..., 0]
    h_01 = jnp.where(h1 <= _HGT_LOW, _H01_LOW,
                     jnp.where(h1 >= _HGT_HIGH, _H01_HIGH, _H01_LOW * jnp.cos(h1 * _HGT_KM - 1.0)))
    above = hgt - h1[..., None]
    above = above.at[..., 0].set(above[..., 1])      # the lowest level takes level 2's value

    def profile(na0, na1):
        decay = -1.0 * math.log(na1 / na0) / h_01
        return na1 + na0 * jnp.exp(-(above / 1000.) * decay[..., None])

    nwfa = profile(NA_CCN0, NA_CCN1)
    return nwfa, profile(NA_IN0, W.NA_IN1), nwfa[..., 0] * _EMIS * (_EMIS_DZ / above[..., 0])
