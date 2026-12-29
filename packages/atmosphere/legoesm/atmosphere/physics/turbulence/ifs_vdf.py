"""OpenIFS 49r1 vertical diffusion (VDF) column kernels, stage 1a.

Faithful port of OpenIFS (github.com/ecmwf-ifs/openifs @ 8f6f722f73, cycle
49r1) ``ifs-source/arpifs/phys_ec/``:

* ``vdfdpbl.F90`` -- diagnostic boundary-layer height (bulk Richardson
  number 0.25 crossing) :func:`ifs_vdfdpbl`;
* ``vdfexcu.F90`` -- exchange coefficients between the model levels above the
  surface layer (Louis-Tiedtke-Geleyn stable functions with a PBL-height
  asymptotic length, Monin-Obukhov unstable functions, the K-profile of the
  mixed layer with cloud-top driven K and top entrainment)
  :func:`ifs_vdfexcu`;
* ``vdftofdc.F90`` -- the turbulent orographic form drag coefficient
  (Beljaars, Brown & Wood 2004) :func:`ifs_tofd_coefficient`.

Configuration ported: the 49r1 defaults, ``LRDIFF_STRATO = .FALSE.``
(sugwd.F90:200, the stratospheric reduction branch is not ported), no SPP
perturbation (``LSPP = .FALSE.``), Earth (``RPLRG = RPLDARE = 1``).
``vdffblend.F90`` (blending-height wind for the surface postprocessing
SURFPP) is not ported: SURFPP is not ported (VOTES.md vote 3, S1).

Inputs that VDFHGHTN produces (``kinv``, ``kcbase``, ``kctop``, ``kpbltype``,
``zinv``, ``ri``, ``khvfl``) are arguments; stage 1b ports VDFHGHTN.

Differentiability (oracle_audit/ifs_vdf/VOTES.md vote 3): integer level picks
(the Ri = 0.25 crossing level, KINV/KCBASE/KCTOP/KPBLTYPE) stay discrete as in
the merged IFS convection and SSO ports; every value switch, floor and cap on
traced state is smooth (C1, exact outside its band) with a width in
:class:`IFSVDFConfig`.  :func:`hard_config` (all widths 0) is the oracle's
hard form.

KNOWN DIFFERENCES at the smooth default (measured per fixture column and
stored with the test, tests/atmosphere/test_ifs_vdf_oracle.py): the smooth
switches move the exchange coefficients only for columns with a level inside
a switch band; the hard form matches the oracle to 1e-12.  Largest measured
gaps (max |smooth - hard| / max |hard| per column):

- K_M, K_H, CFM, CFH up to 9.1x on a near-neutral mixed layer under a weak
  stable surface flux and strong wind (Ri ~ 0 inside the ri_width band).
  OpenIFS switches between its stable and unstable branches at Ri = 0, and
  the two differ ~20x there; the smooth form gives their blend.  ri_width = 0
  recovers OpenIFS.
- Up to 0.69 at the VDFEXCU cumulus Bowen-ratio test (flux_test_width_w_m2).
- EIS 0.0024 (eis_width_k); the VDFHGHTN mass flux, updraught and Ri fields
  agree to round-off.
- The VDFHGHTN surface test parcel is the convection port's CUBASEN in its
  hard form (vote 5; as the IFS convection port), so the parcel's excess and
  every PBL-type flag switch discretely at KHVFL = 0: on a 1.5 km dry mixed
  layer the updraught SLG at the lowest half level jumps 201 J/kg (0.2 K)
  between KHFL = -1e-8 and 0 K m/s (codex review, stage 1b).

Levels run top -> surface; full-level arrays have KLEV entries (Fortran
1..KLEV), half-level arrays KLEV+1 entries (Fortran 0..KLEV).  One column per
call, vmapped over columns.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth
from legoesm.atmosphere.physics._ifs_thermo import lego_thermo, satur_qsat
from legoesm.atmosphere.physics.convection._ifs_cuascent import cubasen, cuinin
from legoesm.atmosphere.physics.convection._ifs_cumastrn import njkt_levels
from legoesm.atmosphere.physics.gravity_wave_drag.ifs_sso import IFSSSOConfig, ifs_sso_tendencies
from legoesm.core.smooth import sqrt_c1
from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
from legoesm.atmosphere.physics.turbulence.output import TurbulenceOutput
from legoesm.atmosphere.physics.turbulence.surface_layer import (
    latent_enthalpy_correction, surface_fluxes_at_lowest_level, surface_moisture_flux)
from legoesm.timestepping.tridiagonal import thomas_solve

__physics_contract__ = {
    "summary": (
        "OpenIFS 49r1 VDF column kernels: diagnostic PBL height (VDFDPBL), "
        "exchange coefficients above the surface layer (VDFEXCU), TOFD "
        "coefficient (VDFTOFDC)."
    ),
    "inputs": {
        "u, v": "m s-1 (KLEV, top -> surface)", "T": "K", "q": "kg kg-1",
        "geo_full": "m2 s-2 above the surface", "geo_half": "m2 s-2 (KLEV+1)",
        "p_half": "Pa (KLEV+1)", "cptgz": "J kg-1 (dry static energy)",
        "kmfl": "m2 s-2 (kinematic momentum flux)", "khfl": "K m s-1 (downward +)",
        "kqfl": "m s-1 (downward +)", "khvfl": "K m s-1 (buoyancy flux, downward +)",
        "ri": "1 (gradient Richardson number from VDFHGHTN)",
        "hrlw, hrsw": "K s-1", "z0m": "m",
    },
    "outputs": {
        "pblh": "m", "cfm, cfh": "kg m-2 s-1 x (1/m) scaled exchange (C-star, VDFDIFH/M units)",
        "km, kh": "m2 s-1", "tofdc": "s-1 (du/dt = -tofdc*u)",
    },
    "sign_convention": (
        "levels top -> surface; surface fluxes positive DOWNWARD (IFS), so a "
        "negative khvfl is an unstable surface layer; exchange coefficients >= 0."
    ),
    # coefficients only: the VDFDIFH/VDFDIFM solvers (stage 2) carry the budgets
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Beljaars & Viterbo (1998); Koehler et al. (2011) QJRMS 137, 43-57; "
        "Sandu et al. (2013) JAMES 5, 117-133; Lock et al. (2000) MWR 128, 3187; "
        "Beljaars, Brown & Wood (2004) QJRMS 130, 1327-1347; OpenIFS 49r1 "
        "(8f6f722) vdfdpbl.F90 / vdfexcu.F90 / vdftofdc.F90 / suvdf.F90 / suvdfs.F90"
    ),
    "idealized_test": "tests/atmosphere/test_ifs_vdf_oracle.py (hard form vs running OpenIFS)",
}

__param_spec__ = {
    "IFSVDFConfig": {
        "scheme_key": "atm.turb.IFSVDFConfig",
        "excluded": {
            "repdu2_width": "smoothing width",
            "repust_width_m_s": "smoothing width",
            "khvfl_gate_width": "smoothing width",
            "ri_width": "smoothing width",
            "pblh_switch_width_m": "smoothing width",
            "lmin_width_m": "smoothing width",
            "lmax_width_m": "smoothing width",
            "hr_min_width": "smoothing width",
            "dradflx_width": "smoothing width",
            "flux_test_width_w_m2": "smoothing width",
            "cbase_ratio_width": "smoothing width",
            "wtventr_width": "smoothing width",
            "dtv_width_k": "smoothing width",
            "kcap_width": "smoothing width",
            "cbrt_width": "smoothing width",
            "sqrt_width": "smoothing width",
            "guard_width_frac": "smoothing width",
            "eis_width_k": "smoothing width",
            "khvfl_pos_width": "smoothing width",
            "wsfc_pow_width": "smoothing width",
            "mf_cap_width": "smoothing width",
            "dmf_split_width": "smoothing width",
            "foedelta_width_k": "smoothing width",
        },
        "params": {},
    },
    "IFSVDFMainConfig": {
        "scheme_key": "atm.turb.IFSVDFMainConfig",
        "excluded": {"repqmi_width": "smoothing width"},
        "params": {},
    },
    "IFSVDFLaneConfig": {
        "scheme_key": "atm.turb.IFSVDFLaneConfig",
        "excluded": {"cfm_wind_width_m_s": "smoothing width"},
        "params": {},
    },
    "IFSTOFDConfig": {
        "scheme_key": "atm.turb.IFSTOFDConfig",
        "excluded": {"zmax_width_m": "smoothing width", "repdu2_width_frac": "smoothing width"},
        "params": {
            "tofd_alpha": {"units": "1", "bounds": (5.0, 50.0), "tunable_tier": 1,
                           "transform": "sigmoid", "category": "form_drag",
                           "reference": "Beljaars et al. (2004); OpenIFS 49r1 suvdf RTOFDALPHA",
                           "shape": None, "explicit_only": True},
        },
    },
}

# --- shared numbers (parphy.F90, surf suvexc_mod.F90) ---
_REPDU2 = 0.1 ** 2           # m2 s-2, parphy.F90:25
_REPUST = 0.0001             # m s-1, suvexc_mod.F90:160 (SURF_INQ PREPUST)
_RKAP = 0.4                  # parphy.F90:24 von Karman (= constants.kappa_von_karman)
# --- vdfdpbl.F90 / vdfexcu.F90 fixed numbers (49r1) ---
_RICRI = 0.25                # critical bulk Richardson number
_PARZI_M = 1000.0            # vdfdpbl.F90 ZPARZI (no crossing found)
_EPS_SV = 1.0e-10            # ZEPS added to the surface s_v (vdfdpbl/vdfexcu)
_ENTRSFC = 0.2               # vdfexcu.F90 ZENTRSFC, surface-driven top entrainment
_ENTRRAD = 0.3               # vdfexcu.F90 ZENTRRAD, radiation-driven top entrainment
_LTG_D = 1.0                 # vdfexcu.F90 ZCD
_LTG_B = 5.0                 # vdfexcu.F90 ZCB
_LMIN_M = 30.0               # vdfexcu.F90 ZLMIN, free-shear asymptotic length
_LMAX_M = 300.0              # vdfexcu.F90 cap of the stable PBL length
_LSTAB_FRAC = 0.1            # vdfexcu.F90 asymptotic length = 0.1 x PBL height
_PHIK_H = 39.0               # vdfexcu.F90 ZPHIKH = (1 - 39 z/L)^(-1/3)
_PHIK_M = 15.0               # vdfexcu.F90 ZPHIKM = (1 - 15 z/L)^(-1/3)
_KCLD_COEF = 0.85            # vdfexcu.F90 Lock et al. (2000) eq. 5 prefactor
_FLUX_TEST_W_M2 = -0.1       # vdfexcu.F90 RCPD*PKHFL < -0.1
_FLUX_TEST_BOWEN = -0.25     # vdfexcu.F90 -RCPD*PKHFL < -0.25*RLVTT*PKQFL
_DTV_MIN_K = 1.0e-3          # vdfexcu.F90 ZDTV > 1E-3
_KCAP_M2_S = 1.0e6           # vdfexcu.F90 safety limit on K
_EPS_FLUX = 1.0e-10          # vdfexcu.F90 ZEPS in the Obukhov length
_EPS_MACH = 100.0 * float(np.finfo(np.float64).eps)   # vdfexcu.F90 ZEPSILON
_RLAM_M = 150.0              # suvdf.F90:124 RLAM, unstable asymptotic length
_RCDHALF = 16.0              # suvdfs.F90:159, PHIMU/PHIHU (fcvdfs.func.h)
# --- vdfhghtn.F90 fixed numbers (49r1) ---
_RICRI_OVERSHOOT = 50.0      # ZRICRI, overshoot limit of the inversion level
_REISTHSC_K = 5.0            # suvdf.F90:135 REISTHSC, stratocumulus inversion strength
_RDEPTHS_PA = 2.0e4          # sucumf.F90:170 RDEPTHS, maximum shallow cloud depth
_MF_CM = 0.1                 # ZCM, mass-flux prefactor (consistent with vdfexcu)
_MF_SIGW = 1.2               # sigma-w scale factor
_MF_WSFC = 1.5               # surface velocity-scale factor
_MF_POW = 0.33333            # the literal exponent of vdfhghtn.F90
_MF_CFL = 3.0                # ZCONS10 = 3/(g*dt): mass-flux CFL cap
_MF_ENTR_UP = 0.9            # entrainment share where the mass flux grows
_MF_ENTR_DN = 0.1 * 0.5      # MAX(0,-0.1*ZFAC)*0.5 where it shrinks
_MF_EPS = 1.0e-10            # ZDMFN/(PMFLX+1E-10)
_SLGS_QT = 5.87              # vdfmain.F90:974 entropy-equivalent static energy factor
# --- branch-evaluation bounds (numerics, vote 4 G1): inside the validity of
# the LTG denominators and (1-16Ri)^(-1/4), outside the Ri blend band ---
_RI_STABLE_LO = -0.03          # the LTG momentum denominator vanishes at Ri = -0.095
_RI_UNSTABLE_HI = 0.03
# --- TOFD spectral fit (Beljaars et al. 2004; vdftofdc.F90).  The Fortran
# assigns these as default-REAL (single precision) literals, so the oracle
# computes with their float32 values; kept bit-identical here. ---
_f4 = lambda x: float(np.float32(x))
_TOFD_BETA = _f4(1.0)
_TOFD_CMD = _f4(0.005)
_TOFD_CORR = _f4(0.6)
_TOFD_K1 = _f4(0.003)
_TOFD_IH = _f4(0.00102)
_TOFD_KFLT = _f4(0.00035)
_TOFD_N1 = _f4(-1.9)
_TOFD_N2 = _f4(-2.8)
_TOFD_IC = _f4(2.109)
_TOFD_IZ_M = _f4(1500.0)
_TOFD_IN = _f4(-1.2)
_TOFD_EXP = _f4(1.5)
_TOFD_ZMAX_M = _f4(5000.0)
_TOFD_FACT1 = _TOFD_K1 ** (_TOFD_N1 - _TOFD_N2) / (_TOFD_IH * _TOFD_KFLT ** _TOFD_N1)


class IFSVDFConfig(NamedTuple):
    """Smoothing widths (0 = the oracle's hard form; VOTES.md vote 3)."""

    repdu2_width: float = 1.0e-4          # m2 s-2, MAX(REPDU2, du^2)
    repust_width_m_s: float = 1.0e-6      # MAX(sqrt(KMFL), REPUST)
    khvfl_gate_width: float = 1.0e-3      # K m s-1, stable PBL height only if KHVFL > 0
    ri_width: float = 0.0025              # stable (Ri > 0) / unstable blend
    pblh_switch_width_m: float = 10.0     # z <= PBL height (stable length)
    lmin_width_m: float = 0.3             # MAX(30 m, 0.1 h)
    lmax_width_m: float = 3.0             # MIN(300 m, .)
    hr_min_width: float = 1.0e-6          # K s-1, MIN of the two heating rates
    dradflx_width: float = 1.0e-4         # K m s-1, MAX(radiative jump, 0)
    flux_test_width_w_m2: float = 1.0     # the two surface-flux tests
    cbase_ratio_width: float = 0.01       # MIN(1, z/z_cloudbase)
    wtventr_width: float = 1.0e-4         # K m s-1, MAX(0, entrainment flux)
    dtv_width_k: float = 1.0e-5           # ZDTV > 1e-3 K
    kcap_width: float = 1.0e4             # m2 s-1, MIN(K, 1e6)
    cbrt_width: float = 0.0033            # m3 s-3, C1 bridge of the radiative velocity cube root
    sqrt_width: float = 0.01              # C1 bridge of (1 - z/zml)^0.5
    guard_width_frac: float = 0.01        # |L| >= ZEPSILON and MAX(ZEPSILON, z_inv) guards
    # --- VDFHGHTN (vote 5) ---
    eis_width_k: float = 0.05             # MAX of the two static-energy jumps / cp
    khvfl_pos_width: float = 1.0e-3       # K m s-1, MAX(0, -KHVFL)
    wsfc_pow_width: float = 3.0e-4        # m3 s-3, C1 bridge of (.)^0.33333
    mf_cap_width: float = 5.0e-4          # kg m-2 s-1, MIN(MF, MF_max)
    dmf_split_width: float = 5.0e-4       # kg m-2 s-1, SIGN(dMF) entrainment split
    foedelta_width_k: float = 0.01        # FOEDELTA (T >= RTT) in FOELH


class IFSTOFDConfig(NamedTuple):
    """OpenIFS 49r1 TOFD setting (suvdf.F90) and smooth widths (0 = hard)."""

    tofd_alpha: float = 24.0             # RTOFDALPHA, suvdf.F90:128
    zmax_width_m: float = 50.0           # 0.01 x the 5000 m cut-off
    repdu2_width_frac: float = 0.01


class IFSVDFExcuOutput(NamedTuple):
    """VDFEXCU outputs; entry KLEV (the surface layer) is set by the caller."""

    cfm: jax.Array    # scaled momentum exchange (VDFDIFM units), KLEV-1 interfaces + 0
    cfh: jax.Array    # scaled heat exchange (VDFDIFH units)
    km: jax.Array     # m2 s-1
    kh: jax.Array     # m2 s-1


def hard_config(cfg: IFSVDFConfig = IFSVDFConfig()) -> IFSVDFConfig:
    """The oracle's hard form: every smoothing width 0 (oracle-match test only)."""
    return cfg._replace(**{f: 0.0 for f in cfg._fields})


def hard_tofd_config(cfg: IFSTOFDConfig = IFSTOFDConfig()) -> IFSTOFDConfig:
    """The oracle's hard form (oracle-match test only)."""
    return cfg._replace(zmax_width_m=0.0, repdu2_width_frac=0.0)


def _sm(width):
    """The shared IFS-port switch forms (CLOUDSC, CUMASTRN): hard at width 0."""
    return IfsSmooth(width == 0.0)


def _step(x, width, strict=True):
    """Heaviside(x), C1 cubic over |x| < width/2, exact outside (vote 3 W1).

    Hard (width 0): ``x > 0`` if strict else ``x >= 0``, as the oracle's test.
    """
    x = jnp.asarray(x)
    sm = _sm(width)
    return sm.gt(x, 0.0, width) if strict else sm.ge(x, 0.0, width)


def _max(a, b, width):
    """MAX(a, b): exact for a <= b, C1 for 0 < a - b < width (vote 3 W2)."""
    return _sm(width).max(a, b, width)


def _min(a, b, width):
    return _sm(width).min(a, b, width)


def _pow_c1(x, p, width):
    """C1 x**p (0 < p < 1) for x >= 0: exact for x >= width, cubic bridge below
    (vote 3 Wm, vote 5 H7).

    The bridge width**p * ((3-p) t^2 + (p-2) t^3), t = x/width, matches value and
    slope at t = 1, is 0 with zero slope at t = 0 and is monotone on [0, 1].
    """
    if width == 0.0:
        ok = x > 0.0
        return jnp.where(ok, jnp.where(ok, x, 1.0) ** p, 0.0)
    t = jnp.clip(x / width, 0.0, 1.0)
    bridge = width ** p * t * t * ((3.0 - p) + (p - 2.0) * t)  # coeff-ok: C1 Hermite bridge coefficients
    above = x >= width
    return jnp.where(above, jnp.where(above, x, width) ** p, bridge)


def _pbl_height_crossing(sv, geo_full, u, v, sv_bot, cfg, g):
    """First upward level where the bulk Ri exceeds 0.25 and the interpolated
    height (vdfdpbl.F90 / vdfexcu.F90 loop, identical formula).

    Returns (height_m, found).  The crossing level is a discrete pick
    (vote 3 S3); the interpolation is differentiable.
    """
    klev = sv.shape[0]
    du2 = _max(u[:-1] ** 2 + v[:-1] ** 2, _REPDU2, cfg.repdu2_width)
    droro = (sv[:-1] - sv_bot) / (sv[:-1] - geo_full[:-1])
    rilev = (geo_full[:-1] - geo_full[-1]) * droro / du2          # levels 1..KLEV-1
    # ZRIB(JL) is the previous (lower) level's Ri; 0 below level KLEV-1
    riprev = jnp.concatenate([rilev[1:], jnp.zeros((1,), rilev.dtype)])
    above = rilev > _RICRI
    idx = jnp.arange(klev - 1)
    # first crossing going up from KLEV-1 = the largest index with above
    k = jnp.max(jnp.where(above, idx, -1))
    found = k >= 0
    kk = jnp.maximum(k, 0)
    ri_k, ri_p = rilev[kk], riprev[kk]
    den = jnp.where(found, ri_k - ri_p, 1.0)     # no crossing: result discarded (vote 4 G3)
    h = ((ri_k - _RICRI) * geo_full[kk + 1] + (_RICRI - ri_p) * geo_full[kk]) / (den * g)
    return h, found


def ifs_vdfdpbl(u, v, T, q, geo_full, cfg: IFSVDFConfig = IFSVDFConfig(),
                g: float = constants.g, cpd: float = constants.c_pd,
                retv: float = constants.R_v / constants.R_d - 1.0):
    """VDFDPBL: diagnostic PBL height (m), one column (levels top -> surface)."""
    sv = cpd * T * (1.0 + retv * q) + geo_full
    h, found = _pbl_height_crossing(sv, geo_full, u, v, sv[-1] + _EPS_SV, cfg, g)
    return jnp.where(found, h, _PARZI_M)


def _phimu(eta):
    return 1.0 / jnp.sqrt(jnp.sqrt(1.0 - _RCDHALF * eta))


def _phihu(eta):
    return 1.0 / jnp.sqrt(1.0 - _RCDHALF * eta)


def ifs_vdfexcu(u, v, T, q, p_half, geo_full, geo_half, cptgz, hrlw, hrsw, z0m,
                kmfl, khfl, kqfl, khvfl, ri, zinv, kinv, kcbase, kctop, kpbltype,
                cfg: IFSVDFConfig = IFSVDFConfig(), g: float = constants.g,
                rd: float = constants.R_d, cpd: float = constants.c_pd,
                retv: float = constants.R_v / constants.R_d - 1.0,
                lv: float = constants.L_v, rlam: float = _RLAM_M):  # latent-ok: IFS VDF oracle CRLVTT
    """VDFEXCU, one column.  Integer arguments are 1-based Fortran levels.

    Returns :class:`IFSVDFExcuOutput` with entries 1..KLEV-1 (Python 0..KLEV-2)
    filled and entry KLEV zero (VDFEXCU leaves the surface layer to the caller).
    ``zinv`` is accepted for signature parity (VDFEXCU reads it only in a
    commented-out test) and is unused.
    """
    del zinv
    klev = T.shape[0]
    dt = T.dtype
    rg = 1.0 / g
    rcpd = 1.0 / cpd
    iinv = kinv - 1                                    # vdfexcu.F90: IINV = KINV-1
    # --- 2. mixed-layer scaling ---
    # sqrt_c1 alters sqrt only below REPUST/2, where the MAX returns REPUST
    # exactly; it keeps the gradient finite at KMFL = 0 (vote 4 G2)
    ust = _max(sqrt_c1(kmfl, (0.5 * _REPUST) ** 2), _REPUST, cfg.repust_width_m_s)
    # 1/L for the unstable branch (the stable value L = 1 is never read: the
    # mixed-layer branch needs IINV < KLEV-1, which only an unstable PBL sets)
    inv_l = _RKAP * g * (khvfl - _EPS_FLUX) / (ust ** 3 * T[-1])
    inv_l_cap = 1.0 / _EPS_MACH
    inv_l = jnp.sign(inv_l) * _min(jnp.abs(inv_l), inv_l_cap, cfg.guard_width_frac * inv_l_cap)

    # cloud-top radiative flux jump (KPBLTYPE == 2), K m s-1
    jk = jnp.clip(iinv, 2, klev - 1)                   # Fortran index (>= 2: reads JK-1); KINV >= NJKT5
    hr_k = hrlw[jk - 1] + hrsw[jk - 1]
    hr_km1 = hrlw[jk - 2] + hrsw[jk - 2]
    drad = -_min(hr_k, hr_km1, cfg.hr_min_width) * (geo_half[jk - 1] - geo_half[jk]) * rg
    drad = _max(drad, 0.0, cfg.dradflx_width)
    drad = jnp.where(kpbltype == 2, drad, 0.0)

    # --- 3. stable PBL height (only if KHVFL > 0) ---
    sv = cpd * T * (1.0 + retv * q) + geo_full
    h, found = _pbl_height_crossing(sv, geo_full, u, v, sv[-1] + _EPS_SV, cfg, g)
    pblh = jnp.where(found, h, 0.0) * _step(khvfl, cfg.khvfl_gate_width)

    # --- interfaces JK = 1..KLEV-1 (python i = JK-1): levels JK and JK+1 ---
    JK = jnp.arange(1, klev)
    tu, tl = T[:-1], T[1:]
    qu, ql = q[:-1], q[1:]
    gu, gl = geo_full[:-1], geo_full[1:]
    mgeom = gu - gl
    du2 = _max((u[:-1] - u[1:]) ** 2 + (v[:-1] - v[1:]) ** 2, _REPDU2, cfg.repdu2_width)
    dudz = jnp.sqrt(du2) / mgeom * g
    zzh = 0.5 * rg * (gu + gl) + z0m

    # statically stable: LTG functions with the PBL-height asymptotic length
    # each branch is evaluated unclipped through the blend band and clipped only
    # where its weight is exactly 0, so the blend is C1 (vote 4 G1)
    ri_pos = jnp.maximum(ri[:-1], _RI_STABLE_LO)
    in_pbl = _step(pblh - gu * rg, cfg.pblh_switch_width_m, strict=False)   # z <= h
    lent_pbl = _min(_max(_LMIN_M, _LSTAB_FRAC * pblh, cfg.lmin_width_m), _LMAX_M, cfg.lmax_width_m)
    lent_s = in_pbl * lent_pbl + (1.0 - in_pbl) * _LMIN_M
    klen2_s = _RKAP * zzh * lent_s / (_RKAP * zzh + lent_s)
    scf = jnp.sqrt(1.0 + _LTG_D * ri_pos)
    cfm_s = dudz * klen2_s ** 2 / (1.0 + 2.0 * _LTG_B * ri_pos / scf)
    cfh_s = dudz * klen2_s ** 2 / (1.0 + 2.0 * _LTG_B * ri_pos * scf)
    # statically unstable: Monin-Obukhov functions with eta = Ri, length RLAM
    ri_neg = jnp.minimum(ri[:-1], _RI_UNSTABLE_HI)
    klen2_u = _RKAP * zzh * rlam / (_RKAP * zzh + rlam)
    phim, phih = _phimu(ri_neg), _phihu(ri_neg)
    cfm_u = dudz * klen2_u ** 2 * (1.0 / phim ** 2)
    cfh_u = dudz * klen2_u ** 2 * (1.0 / (phim * phih))
    stab = _step(ri[:-1], cfg.ri_width)                                     # Ri > 0
    cfm = stab * cfm_s + (1.0 - stab) * cfm_u
    cfh = stab * cfh_s + (1.0 - stab) * cfh_u

    # mixed layer (surface and outer layer) below the entrainment level
    mixed = (JK > iinv) & (iinv < klev - 1)
    zz = geo_half[1:klev] * rg                                              # PGEOH(JK)
    zinv_geo = geo_half[jnp.clip(iinv, 0, klev)] * rg
    gz = cfg.guard_width_frac * _EPS_MACH
    dh = zz / _max(zinv_geo, _EPS_MACH, gz)
    dl = jnp.where(mixed, zz * inv_l, 0.0)
    phikh = (1.0 - _PHIK_H * dl) ** (-1.0 / 3.0)
    phikm = (1.0 - _PHIK_M * dl) ** (-1.0 / 3.0)
    znorm = zz * (1.0 - dh) ** 2
    cu_ok = (kpbltype >= 2) & (kcbase > kctop + 1)
    sens = cpd * khfl
    flux_ok = (_step(_FLUX_TEST_W_M2 - sens, cfg.flux_test_width_w_m2)
               * _step(_FLUX_TEST_BOWEN * lv * kqfl + sens, cfg.flux_test_width_w_m2))
    zcb = geo_half[jnp.clip(kcbase - 1, 0, klev)] * rg
    dh2 = _min(1.0, zz / _max(zcb, _EPS_MACH, gz), cfg.cbase_ratio_width)
    znorm_cu = zz * (1.0 - dh) ** 4 + zz * (1.0 - dh2) ** 2
    w_cu = jnp.where(cu_ok, flux_ok, 0.0)
    znorm = w_cu * znorm_cu + (1.0 - w_cu) * znorm
    cfh_ml = _RKAP / phikh * ust * znorm
    cfm_ml = _RKAP / phikm * ust * znorm
    # cloud-top driven K (Lock et al. 2000 eq. 5), stratocumulus only
    zml = zinv_geo
    tl_lev = T[:-1]                                                         # PTM1(JL,JK)
    vsc = _pow_c1(g / tl_lev * zml * drad, 1.0 / 3.0, cfg.cbrt_width)
    zml_s = _max(zml, _EPS_MACH, gz)
    kcld = (_KCLD_COEF * _RKAP * vsc * zz ** 2 / zml_s
            * sqrt_c1(1.0 - zz / zml_s, cfg.sqrt_width))
    kcld = jnp.where(kpbltype == 2, kcld, 0.0)
    cfh = jnp.where(mixed, cfh_ml + kcld, cfh)
    cfm = jnp.where(mixed, cfm_ml + kcld, cfm)

    # top entrainment at the entrainment level (Lock & MacVean 1999 eq. 11)
    entr = (JK == iinv) & (iinv < klev - 1)
    wtv = -_ENTRSFC * khvfl + jnp.where(kpbltype == 2, _ENTRRAD * drad, 0.0)
    wtv = _max(wtv, 0.0, cfg.wtventr_width)
    i_e = jnp.clip(iinv, 2, klev - 1)                                      # Fortran JK = IINV
    dtv = ((cptgz[i_e - 2] - cptgz[i_e - 1]) * rcpd
           + retv * 0.5 * (q[i_e - 2] - q[i_e - 1]) * (T[i_e - 1] + T[i_e - 2]))
    ok = _step(dtv - _DTV_MIN_K, cfg.dtv_width_k)
    dtv_safe = jnp.where(dtv > 0.5 * _DTV_MIN_K, dtv, _DTV_MIN_K)
    k_entr = jnp.where(ok > 0.0, ok * wtv * (geo_full[i_e - 2] - geo_full[i_e - 1]) * rg / dtv_safe, 0.0)
    cfh = jnp.where(entr, k_entr, cfh)
    cfm = jnp.where(entr, k_entr, cfm)

    # safety limit and conversion to VDFDIFH/M units
    cfh = _min(cfh, _KCAP_M2_S, cfg.kcap_width)
    cfm = _min(cfm, _KCAP_M2_S, cfg.kcap_width)
    kh, km = cfh, cfm
    cfnc1 = g * p_half[1:klev] / (0.5 * rd * mgeom * (tu * (1.0 + retv * qu) + tl * (1.0 + retv * ql)))
    z = jnp.zeros((1,), dt)
    return IFSVDFExcuOutput(
        cfm=jnp.concatenate([cfm * cfnc1, z]), cfh=jnp.concatenate([cfh * cfnc1, z]),
        km=jnp.concatenate([km, z]), kh=jnp.concatenate([kh, z]))


def ifs_tofd_coefficient(geo_full, u, v, sigflt, cfg: IFSTOFDConfig = IFSTOFDConfig(),
                         g: float = constants.g):
    """VDFTOFDC: TOFD implicit coefficient (s-1) on (ncol, klev) full levels.

    geo_full: geopotential above the surface (m2 s-2); sigflt: standard
    deviation of the filtered subgrid orography (m), one per column.
    """
    fact2 = cfg.tofd_alpha * _TOFD_BETA * _TOFD_CMD * _TOFD_CORR * _TOFD_IC * _TOFD_FACT1
    coef = fact2 * sigflt[:, None] ** 2
    zz = geo_full / g
    usq = u ** 2 + v ** 2
    w = cfg.repdu2_width_frac * _REPDU2
    uabs = jnp.sqrt(_max(usq, _REPDU2, w))
    zs = jnp.where(zz > 0.0, zz, 1.0)
    c = coef * uabs * jnp.exp(-(zs / _TOFD_IZ_M) ** _TOFD_EXP) * zs ** _TOFD_IN
    return jnp.where(zz > 0.0, c, 0.0) * _step(_TOFD_ZMAX_M - zz, cfg.zmax_width_m, strict=False)


class IFSVDFHghtnOutput(NamedTuple):
    """VDFHGHTN outputs.  Half-level fields have KLEV+1 entries (Fortran
    vdfhghtn 1..KLEV+1 = vdfmain 0..KLEV); integer levels are 1-based."""

    ri: jax.Array        # (KLEV,) gradient Richardson number, entry KLEV = 0
    khvfl: jax.Array     # K m s-1, surface buoyancy flux (downward +)
    zinv: jax.Array      # m, PBL height
    zcldbase: jax.Array  # m, cloud base (-100 = none)
    eis: jax.Array       # K, inversion strength
    kinv: jax.Array      # inversion level
    kcbase: jax.Array    # cloud base level (-1 = none)
    kctop: jax.Array     # cloud top level (-1 = none)
    kpbltype: jax.Array  # 0 stable, 1 dry, 2 stratocumulus, 3 cumulus
    mflx: jax.Array      # (KLEV+1,) kg m-2 s-1 dry-PBL mass flux
    slguh: jax.Array     # (KLEV+1,) updraught generalised liquid static energy
    qtuh: jax.Array      # (KLEV+1,) updraught total water
    uuh: jax.Array       # (KLEV+1,) updraught u
    vuh: jax.Array       # (KLEV+1,) updraught v


def ifs_slgs(T, q, ql, geo_full, cpd, lv):
    """vdfmain.F90:966-974 ZSLGSM1 (RVTMP2 = 0): s_l,g + cp T 5.87 q_t."""
    return geo_full + cpd * T - lv * ql + cpd * T * _SLGS_QT * (q + ql)


def ifs_hghtn_parcel(th, T, q, u, v, qe, p_half, p_full, geo_full, geo_half, kmfl, khfl,
                     kqfl, land):
    """VDFHGHTN's surface test parcel (vdfhghtn.F90:295-330): SATUR, CUININ and
    CUBASEN (convection port, hard form) in the convection port's 1-based padded
    layout.  Returns the half-level u, v (CUININ) and the CUBASEN dict."""
    K = T.shape[0]
    rd, cpd, retv = th.RD, th.RCPD, th.RETV
    # 1-based padded layout of the convection port (index 0 a finite copy)
    pf = lambda a: jnp.concatenate([a[:1], a])
    pten, pqen, puen, pven, pgeo, pap = (pf(a) for a in (T, q, u, v, geo_full, p_full))
    paph, pgeoh = pf(p_half), pf(geo_half)
    lev = jnp.arange(K + 1)
    njkt1, njkt2, _, _, njkt6, _ = njkt_levels(K, pap)
    # --- 2. SATUR (KFLAG 1) from NJKT2 down, PQM1 above; CUININ
    pqsen = jnp.where(lev >= njkt2, satur_qsat(th, pten, pap, kflag=1), pqen)
    ztenh, zqenh, _, puu, pvu = cuinin(th, K, pten, pqen, pqsen, puen, pven, pgeo,
                                             paph, pgeoh, njkt2)
    # --- 3. surface fluxes for the test parcel (vdfhghtn.F90:316-322), CUBASEN
    zrho = paph[K + 1] / (rd * T[-1] * (1.0 + retv * q[-1]))
    b = cubasen(th, K, ztenh, zqenh, pgeoh, paph, kqfl * zrho, khfl * cpd * zrho, pf(qe),
                pten, pqen, pqsen, pgeo, land, njkt1, njkt2, njkt6,
                kindex=K, ldmixs=True, pkmfl=kmfl)
    return puu, pvu, b


def ifs_vdfhghtn(th, T, q, u, v, slgs, cptgz, qe, p_half, p_full, geo_full, geo_half,
                 kmfl, khfl, kqfl, land, dt, cfg: IFSVDFConfig = IFSVDFConfig()):
    """VDFHGHTN, one column (vdfhghtn.F90, 49r1).  PBLH is not an argument: it
    feeds only VDFEIS, which 49r1 disables (LLEIS = .false., vdfhghtn.F90:159).

    ``th`` is the :class:`legoesm.atmosphere.physics._ifs_thermo.IFSThermo` of
    the run (RVTMP2 = 0); full-level arrays KLEV, half-level arrays KLEV+1
    (vdfmain 0..KLEV); ``land`` is 0 or 1 (LDLAND).  CUININ/CUBASEN are the
    convection port's, in their exact hard form (vote 5 HR; KNOWN DIFFERENCE as
    the IFS convection port #2281): the surface test parcel, its cloud base and
    top, and the PBL type are discrete.
    """
    K = T.shape[0]
    rg, rd, cpd, retv = th.RG, th.RD, th.RCPD, th.RETV
    zrg = 1.0 / rg
    dt_ = T.dtype
    # --- 1. Richardson number between full levels (vdfhghtn.F90:279-293)
    zdz = geo_full[:-1] - geo_full[1:]
    du2 = _max((u[:-1] - u[1:]) ** 2 + (v[:-1] - v[1:]) ** 2, _REPDU2, cfg.repdu2_width)
    droro = (2.0 * (cptgz[:-1] - cptgz[1:])
             / (cptgz[:-1] + cptgz[1:] - geo_full[:-1] - geo_full[1:])
             + retv * (q[:-1] - q[1:]))
    ri = jnp.concatenate([zdz * droro / du2, jnp.zeros((1,), dt_)])

    puu, pvu, b = ifs_hghtn_parcel(th, T, q, u, v, qe, p_half, p_full, geo_full, geo_half,
                                   kmfl, khfl, kqfl, land)
    ztu, zqu, zlu, zwu2h = b["ptu"], b["pqu"], b["plu"], b["pwu2h"]
    kcbase, kctop = b["kcbot"], b["kctop"]
    _, _, njkt3, njkt5, njkt6, _ = njkt_levels(K, jnp.concatenate([p_full[:1], p_full]))
    pgeoh = jnp.concatenate([geo_half[:1], geo_half])
    # --- 4. updraught conserved quantities on half levels 1..KLEV (+ KLEV+1 copy)
    delta = _step(ztu - th.RTT, cfg.foedelta_width_k, strict=False)     # FOEDELTA
    lh = delta * th.RLVTT + (1.0 - delta) * th.RLSTT                     # FOELH
    slg = cpd * ztu + pgeoh[:K + 1] - lh * zlu                           # RVTMP2 = 0
    slguh = jnp.concatenate([slg[1:K + 1], slg[K:K + 1]])
    qtuh = jnp.concatenate([(zqu + zlu)[1:K + 1], (zqu + zlu)[K:K + 1]])
    uuh0 = jnp.concatenate([puu[1:K + 1], u[-1:]])
    vuh0 = jnp.concatenate([pvu[1:K + 1], v[-1:]])

    # --- 5. inversion height and PBL type (discrete, vote 5 H2)
    khvfl = khfl + retv * T[-1] * kqfl
    conv = khvfl < 0.0
    sg = lambda k: slgs[jnp.clip(k, 1, K) - 1]
    eis = _max(sg(njkt6) - sg(njkt3), sg(njkt3) - slgs[-1], cfg.eis_width_k * cpd) / cpd
    jk = jnp.arange(1, K + 1)
    ok = conv & (zwu2h[1:K + 1] > 0.0) & (ri < _RICRI_OVERSHOOT) & (jk >= 2)
    iinv = jnp.where(jnp.any(ok), jnp.min(jnp.where(ok, jk, K + 1)), K)
    gh = lambda k: geo_half[jnp.clip(k - 1, 0, K)] * zrg                  # PGEOH(k)/g
    ph = lambda k: p_half[jnp.clip(k - 1, 0, K)]
    ikb = kcbase
    ikt = jnp.where(kcbase == kctop, ikb, kctop + 1)
    has_cb = ikb > 0
    sc = has_cb & (eis > _REISTHSC_K) & (ph(ikb) - ph(ikt) <= _RDEPTHS_PA)
    kpbl = jnp.where(conv, jnp.where(has_cb, jnp.where(sc, 2, 3), 1), 0)
    zinv_loop = jnp.where(conv, gh(iinv), 0.0)
    zinv_m = jnp.where(conv & has_cb, gh(ikb), zinv_loop)             # ZINV (mass flux)
    iinv = jnp.where(conv & sc, ikt, iinv)
    zinv_p = jnp.where(conv & sc, gh(ikt), zinv_loop)                 # PZINV
    zcldbase = jnp.where(conv & has_cb, gh(ikb), -100.0)
    zt5 = gh(njkt5)
    # all heights here are gh(k) of integer levels, so MIN and the gates below are
    # exact index picks (vote 6 V6)
    zinv_p = jnp.where(conv, jnp.minimum(zinv_p, zt5), zinv_p)
    zinv_m = jnp.where(conv, jnp.minimum(zinv_m, zt5), zinv_m)
    kinv = jnp.maximum(njkt5, iinv)

    # --- 6. dry-PBL mass flux and updraught momentum (vdfhghtn.F90:471-500)
    zcons10 = _MF_CFL / (rg * dt)
    zz = geo_half[K - 1] * zrg                                           # PGEOH(KLEV)/g
    dry = kpbl <= 1
    gate = dry & (zinv_m > zz)
    w0 = gate.astype(dt_)
    zinv_s = jnp.where(zinv_m > 0.0, zinv_m, 1.0)
    rho_k = p_full[-1] / (rd * T[-1] * (1.0 + retv * q[-1]))
    wsfc = _MF_WSFC * _RKAP * _max(-khvfl, 0.0, cfg.khvfl_pos_width) * rg * zz / T[-1]
    mf_k = (_MF_CM * _MF_SIGW * _pow_c1(wsfc, _MF_POW, cfg.wsfc_pow_width)
            * jnp.sqrt(jnp.where(gate, 1.0 - zz / zinv_s, 1.0)) * rho_k)   # vote 6 V7
    mf_k = _min(mf_k, (p_full[-1] - p_full[-2]) * zcons10, cfg.mf_cap_width)
    mf_k = w0 * mf_k

    def body(carry, j):
        # Fortran JK = j (KLEV-1 .. 2); python full index j-1, half index j-1
        mf_up, uu_up, vu_up = carry
        zh = geo_half[j - 1] * zrg
        w = w0 * (zh < zinv_m)
        mfmax = (p_full[j - 1] - p_full[j - 2]) * zcons10
        mf = mf_k * geo_half[j - 1] / geo_half[K - 1] * (1.0 - zh / zinv_s) ** 2
        mf = _min(mf, mfmax, cfg.mf_cap_width)
        dmf = mf - mf_up
        entr = (_MF_ENTR_UP * _sm(cfg.dmf_split_width).pos(dmf, cfg.dmf_split_width)
                + _MF_ENTR_DN * _sm(cfg.dmf_split_width).pos(-dmf, cfg.dmf_split_width))
        entr = entr / (mf + _MF_EPS)
        uu = (uu_up * (1.0 - entr) + 2.0 * entr * u[j - 1]) / (1.0 + entr)
        vu = (vu_up * (1.0 - entr) + 2.0 * entr * v[j - 1]) / (1.0 + entr)
        mf_o = w * mf
        uu_o = w * uu + (1.0 - w) * uuh0[j - 1]
        vu_o = w * vu + (1.0 - w) * vuh0[j - 1]
        return (mf_o, uu_o, vu_o), (mf_o, uu_o, vu_o)

    js = jnp.arange(K - 1, 1, -1)
    _, (mfs, uus, vus) = jax.lax.scan(body, (mf_k, uuh0[K - 1], vuh0[K - 1]), js)
    idx = js - 1
    mflx = jnp.zeros(K + 1, dt_).at[K - 1].set(mf_k).at[idx].set(mfs)
    uuh = uuh0.at[idx].set(uus)
    vuh = vuh0.at[idx].set(vus)
    return IFSVDFHghtnOutput(ri=ri, khvfl=khvfl, zinv=zinv_p, zcldbase=zcldbase, eis=eis,
                             kinv=kinv, kcbase=kcbase, kctop=kctop, kpbltype=kpbl,
                             mflx=mflx, slguh=slguh, qtuh=qtuh, uuh=uuh, vuh=vuh)


# --------------------------------------------------------------------------
# Stage 2: implicit solvers (vdfdifm, vdfdifh flux path, vdfincr, vdfdifc).
# No switches on traced state.  Tridiagonal solves use the shared
# thomas_solve (vote 7 D2); round-off differs from the IFS eliminations.
# Exchange coefficients cfm/cfh are full-level (KLEV entries): cfh[k] is
# PCFH(k+1), on the half level below full level k.
# KTOP is the static Fortran (1-based) top level (vote 7 D3); above it the
# tendencies are 0 and the solved fields equal the inputs (undefined in IFS).
# --------------------------------------------------------------------------

def _diffusion_bands(coef, z1dp, extra_diag):
    """Bands of (1 - dt g d/dp coef d/dp + extra) on levels ktop..KLEV: the
    exchange coefficient coef[k] sits on the half level below full level k."""
    prev = jnp.concatenate([jnp.zeros((1,), coef.dtype), coef[:-1]])
    a = -prev * z1dp
    c = (-coef * z1dp).at[-1].set(0.0)
    b = 1.0 + (prev + coef) * z1dp + extra_diag
    return a, b, c


class IFSVDFDifmOutput(NamedTuple):
    udif: jax.Array
    vdif: jax.Array
    dtutofd: jax.Array
    dtvtofd: jax.Array
    dtuso: jax.Array
    dtvso: jax.Array
    dtuvdf: jax.Array
    dtvvdf: jax.Array


def ifs_vdfdifm(u, v, p_half, cfm, tofdc, soteu, sotev, sobeta, vom, vol, ucurr, vcurr,
                dt, g, ktop: int) -> IFSVDFDifmOutput:
    """VDFDIFM (vdfdifm.F90, 49r1): implicit momentum diffusion with TOFD and
    SSO drag and the surface stress against the ocean current.  ZMF = 0 in
    the Fortran, so the mass-flux terms vanish and are not taken (vote 7 D4)."""
    u, v = jnp.asarray(u), jnp.asarray(v)
    s = ktop - 1
    z1dp = g * dt / (p_half[s + 1:] - p_half[s:-1])
    a, b, c = _diffusion_bands(cfm[s:], z1dp, (tofdc[s:] + sobeta[s:]) * dt)
    hu = cfm[-1] * z1dp[-1]
    du = u[s:] + dt * (vom[s:] + soteu[s:])
    dv = v[s:] + dt * (vol[s:] + sotev[s:])
    du, dv = du.at[-1].add(hu * ucurr), dv.at[-1].add(hu * vcurr)
    udif = u.at[s:].set(thomas_solve(a, b, c, du))
    vdif = v.at[s:].set(thomas_solve(a, b, c, dv))
    act = jnp.arange(u.shape[0]) >= s
    z = lambda x: jnp.where(act, x, 0.0)
    dtutofd, dtvtofd = z(-tofdc * udif), z(-tofdc * vdif)
    dtuso, dtvso = z(-sobeta * udif + soteu), z(-sobeta * vdif + sotev)
    dtuvdf = z((udif - u) / dt - vom - dtuso)
    dtvvdf = z((vdif - v) / dt - vol - dtvso)
    return IFSVDFDifmOutput(udif, vdif, dtutofd, dtvtofd, dtuso, dtvso, dtuvdf, dtvvdf)


class IFSVDFDifhOutput(NamedTuple):
    tdif: jax.Array        # s_lg after diffusion (KLEV)
    qdif: jax.Array        # q_t after diffusion (KLEV)
    slgevdf: jax.Array
    qtevdf: jax.Array
    tskh: jax.Array        # skin temperature per tile (KTILES)
    tskte: jax.Array       # skin temperature tendency per tile


def ifs_vdfdifh_flux(th, slg, qt, p_half, cfh, mflx, sluh, qtuh, slge, qte, frti, evapsnw,
                     tskti, cfhti, fsh1d, flh1d, dt, ktop: int) -> IFSVDFDifhOutput:
    """VDFDIFH (vdfdifh.F90, 49r1) on its prescribed-flux path (LDFLUX1D,
    vote 1 V1): implicit diffusion of s_lg and q_t with the mass-flux terms,
    the snow-evaporation correction on tile 7, the surface fluxes FSH1D/FLH1D
    (W m-2, downward positive) and the per-tile skin temperature.  ``mflx``,
    ``sluh``, ``qtuh`` are half-level (vdfmain 0..KLEV); tile arrays have
    KTILES >= 7 entries.  SURFSEB is not ported: every output of it is
    overwritten on this path (vote 7 D1)."""
    slg, qt = jnp.asarray(slg), jnp.asarray(qt)
    s = ktop - 1
    rg, cpd = th.RG, th.RCPD                        # RVTMP2 = 0 (suphec.F90:231)
    z1dp = rg * dt / (p_half[s + 1:] - p_half[s:-1])
    cf = cfh[s:]
    mf = mflx[s + 1:]                                       # PMFLX(JK), JK = ktop..KLEV
    prev_cf = jnp.concatenate([jnp.zeros((1,), cf.dtype), cf[:-1]])
    a = (-prev_cf - mflx[s:-1].at[0].set(0.0)) * z1dp       # PMFLX(JK-1); none at KTOP
    c = (-cf * z1dp).at[-1].set(0.0)
    b = 1.0 + (prev_cf + cf + mf) * z1dp
    b = b.at[-1].set(1.0 + prev_cf[-1] * z1dp[-1])          # no exchange to the surface
    msl, mqt = mflx * sluh, mflx * qtuh
    dmsl = (msl[s + 1:].at[-1].set(0.0) - msl[s:-1].at[0].set(0.0)) * z1dp
    dmqt = (mqt[s + 1:].at[-1].set(0.0) - mqt[s:-1].at[0].set(0.0)) * z1dp
    csnq = frti[6] * evapsnw * z1dp[-1]                    # ZCSNS = RCPD*RVTMP2*.. = 0
    ys = slg[s:] + dt * slge[s:] + dmsl
    yq = (qt[s:] + dt * qte[s:] + dmqt).at[-1].add(-csnq)
    e_k = jnp.zeros_like(ys).at[-1].set(1.0)
    x0s, x0q, col = (thomas_solve(a, b, c, y) for y in (ys, yq, e_k))
    # x_KLEV = ZBSL + ZASL * J; ZASL = -g RPLDARE dt / dp_KLEV * Z1BET (RPLDARE = 1)
    fac = -rg * dt / (p_half[-1] - p_half[-2])
    zasl = fac * col[-1]
    js = jnp.broadcast_to(fsh1d, tskti.shape)
    jq = flh1d / th.RLVTT
    zssk = x0s[-1] - js * (zasl - 1.0 / cfhti)
    tskh = zssk / cpd
    tdif = slg.at[s:].set(x0s + js[0] * fac * col)
    qdif = qt.at[s:].set(x0q + jq * fac * col)
    act = jnp.arange(slg.shape[0]) >= s
    slgevdf = jnp.where(act, (tdif - slg) / dt - slge, 0.0)
    qtevdf = jnp.where(act, (qdif - qt) / dt - qte, 0.0)
    return IFSVDFDifhOutput(tdif, qdif, slgevdf, qtevdf, tskh, (tskh - tskti) / dt)


class IFSVDFIncrOutput(NamedTuple):
    vom: jax.Array
    vol: jax.Array
    slge: jax.Array
    qte: jax.Array
    slgewodis: jax.Array
    vdis: jax.Array        # W m-2
    vdisg: jax.Array
    strtu: jax.Array       # half levels 0..KLEV
    strtv: jax.Array
    strsou: jax.Array
    strsov: jax.Array
    strtofdu: jax.Array
    strtofdv: jax.Array
    tofdu: jax.Array
    tofdv: jax.Array
    disgw3d: jax.Array


def ifs_vdfincr(u, v, p_half, dtutofd, dtvtofd, dtuso, dtvso, dtuvdf, dtvvdf, vom, vol,
                slge, qte, slgevdf, qtevdf, dt, g) -> IFSVDFIncrOutput:
    """VDFINCR (vdfincr.F90, 49r1): tendency increments, the kinetic-energy
    dissipation added to s_lg, and the cumulative stress profiles (ILEV = 1)."""
    dp = p_half[1:] - p_half[:-1]
    gdph = -dp / g
    u1, v1 = u + vom * dt, v + vol * dt
    u2, v2 = u1 + dtuvdf * dt, v1 + dtvvdf * dt
    u3, v3 = u2 + dtuso * dt, v2 + dtvso * dt
    vdfdis = 0.5 * (u1 - u2) * (u1 + u2) + 0.5 * (v1 - v2) * (v1 + v2)
    sodis = 0.5 * (u2 - u3) * (u2 + u3) + 0.5 * (v2 - v3) * (v2 + v3)
    cum = lambda x: jnp.concatenate([jnp.zeros((1,), x.dtype), jnp.cumsum(x * gdph)])
    strtofdu, strtofdv = cum(dtutofd), cum(dtvtofd)
    return IFSVDFIncrOutput(
        vom=vom + dtuvdf + dtuso, vol=vol + dtvvdf + dtvso,
        slge=slge + slgevdf + (vdfdis + sodis) / dt, qte=qte + qtevdf,
        slgewodis=slge + slgevdf,
        vdis=jnp.sum(vdfdis * dp) / (g * dt), vdisg=jnp.sum(sodis * dp) / (g * dt),
        strtu=cum(dtuvdf), strtv=cum(dtvvdf), strsou=cum(dtuso), strsov=cum(dtvso),
        strtofdu=strtofdu, strtofdv=strtofdv, tofdu=strtofdu[-1], tofdv=strtofdv[-1],
        disgw3d=sodis)


class IFSVDFDifcOutput(NamedTuple):
    tenc: jax.Array        # (KLEV, KTRAC) total tracer tendency
    cflxt: jax.Array       # (KTRAC) surface flux incl. dry deposition


def ifs_vdfdifc(c, tenc, p_half, cfh, wd, cflx, dt, g, ktop: int) -> IFSVDFDifcOutput:
    """VDFDIFC (vdfdifc.F90, 49r1): implicit tracer diffusion (ZALF = 1) with
    surface flux ``cflx`` and dry-deposition velocity ``wd`` per tracer;
    ``c``/``tenc`` are (KLEV, KTRAC)."""
    c, tenc = jnp.asarray(c), jnp.asarray(tenc)
    s = ktop - 1
    zqdp = g * dt / (p_half[s + 1:] - p_half[s:-1])
    cf = cfh[s:]
    prev = jnp.concatenate([jnp.zeros((1,), cf.dtype), cf[:-1]])
    a = -prev * zqdp
    cc = (-cf * zqdp).at[-1].set(0.0)
    b0 = (1.0 + (prev + cf) * zqdp).at[-1].set(1.0 + prev[-1] * zqdp[-1])

    def one(ci, ti, wdi, fi):
        b = b0.at[-1].add(wdi * zqdp[-1])
        y = (ci[s:] + dt * ti[s:]).at[-1].add(-zqdp[-1] * fi)
        x = thomas_solve(a, b, cc, y)
        return ti.at[s:].set((x - ci[s:]) / dt), fi + wdi * x[-1]

    t_out, fl = jax.vmap(one, in_axes=(1, 1, 0, 0), out_axes=(1, 0))(c, tenc, wd, cflx)
    return IFSVDFDifcOutput(t_out, fl)


# --------------------------------------------------------------------------
# Stage 3: VDFMAIN glue (vdfmain.F90, 49r1) on the prescribed-flux path
# (LSFCFLX; vote 9), over-implicit time scheme only (LWDS = .false., RVDIFTS
# = 1.5; vote 9 G8), no tracers.  SURFEXCDRIVER is not ported: the caller
# supplies the surface momentum coefficient CFM(KLEV), u*, and the fluxes.
# --------------------------------------------------------------------------
_RVDIFTS = 1.5               # suvdf.F90 RVDIFTS (49r1 default)
_REPQMI = 1.0e-8             # sucldp.F90 / yoecnd REPQMI, kg kg-1
_FOG_ZINV_M = 150.0          # vdfmain.F90:1043 PZINV < 150 m (cloud/fog correction)
_FOG_SHF_W_M2 = -20.0        # vdfmain.F90:1043 ZKHVFL*RCPD > -20


class IFSVDFMainConfig(NamedTuple):
    """Glue switch widths (0 = hard; vote 9 G6)."""

    repqmi_width: float = 1.0e-10     # kg kg-1, the REPQMI tests and their MIN/MAX


class IFSVDFMainOutput(NamedTuple):
    te: jax.Array            # K s-1 (KLEV), total incl. the input tendency
    qe: jax.Array            # kg kg-1 s-1
    le: jax.Array            # liquid
    ie: jax.Array            # ice
    vom: jax.Array           # m s-2
    vol: jax.Array
    kh: jax.Array            # m2 s-1 (KLEV)
    km: jax.Array
    ri: jax.Array
    zinv: jax.Array          # m
    pblh: jax.Array          # m
    kpbltype: jax.Array      # 0..3
    strtu: jax.Array         # turbulent stress, half levels 0..KLEV (N m-2)
    strtv: jax.Array
    tofdu: jax.Array         # vertically integrated TOFD stress
    tofdv: jax.Array
    vdis: jax.Array          # W m-2 turbulent dissipation
    vdisg: jax.Array


def _fog_correction(th, zinv, kpbl, kinv, kcbase, kctop, khvfl, pblh, ql, qi, geo_full,
                    geo_half, njkt6):
    """vdfmain.F90:1040-1060: a dry-convective PBL (type 1, inversion < 150 m)
    with cloud or fog below max(PBLH, inversion) becomes type 2 at the level
    of maximum condensate.  Discrete (vote 9 G7)."""
    K = ql.shape[0]
    test = (kpbl == 1) & (zinv < _FOG_ZINV_M) & (khvfl * th.RCPD > _FOG_SHF_W_M2)
    c = ql + qi

    def body(carry, jk):
        zi, lmin, first, cb, ct, ii, kp = carry
        hit = (test & (jk >= njkt6) & (geo_half[jk] / th.RG <= jnp.maximum(pblh, zi))
               & (c[jk - 1] > lmin))
        zi = jnp.where(hit, geo_full[jk - 1] / th.RG, zi)
        cb = jnp.where(hit & first, jk, cb)
        first = first & ~hit
        ct, ii = jnp.where(hit, jk, ct), jnp.where(hit, jk, ii)
        kp = jnp.where(hit, 2, kp)
        lmin = jnp.where(hit, c[jk - 1], lmin)
        return (zi, lmin, first, cb, ct, ii, kp), None

    i32 = lambda x: jnp.asarray(x, jnp.int32)
    init = (zinv, jnp.zeros((), ql.dtype), jnp.array(True), i32(kcbase), i32(kctop), i32(kinv),
            i32(kpbl))
    (zi, _, _, cb, ct, ii, kp), _ = jax.lax.scan(body, init, jnp.arange(K, 0, -1, dtype=jnp.int32))
    return zi, kp, ii, cb, ct


def _repqmi_correction(th, q, ql, qi, te, qe, le, ie, dt, w):
    """vdfmain.F90:1478-1493: where the updated humidity would fall below REPQMI
    under cloud, take the deficit from the condensate (liquid share first by
    its updated amount), with the latent heat.  Smooth over ``w`` (vote 9 G6)."""
    sm = _sm(w)
    w1 = q + qe * dt
    w2 = ql + qi + (le + ie) * dt
    gate = sm.gt(_REPQMI - w1, 0.0, w) * sm.gt(w2 - _REPQMI, 0.0, w)
    dq = gate * _min(_REPQMI - w1, w2, w) / dt
    frac = _max(0.0, ql + le * dt, w) * (1.0 / _max(w2, _REPQMI, w))   # ZW3 = .*ZW4, as the Fortran
    return (te - th.RLVTT / th.RCPD * frac * dq - th.RLSTT / th.RCPD * (1.0 - frac) * dq,
            qe + dq, le - frac * dq, ie - (1.0 - frac) * dq)


def ifs_vdfmain(th, u, v, T, q, ql, qi, p_half, p_full, geo_full, geo_half, hrlw, hrsw, z0m,
                sigflt, shf, lhf, ustar, cfm_sfc, frti, evapsnw, tskti, cfhti, sobeta, soteu,
                sotev, ucurr, vcurr, te, qe, le, ie, vom, vol, dt,
                cfg: IFSVDFConfig = IFSVDFConfig(), tofd_cfg: IFSTOFDConfig = IFSTOFDConfig(),
                main_cfg: IFSVDFMainConfig = IFSVDFMainConfig()) -> IFSVDFMainOutput:
    """VDFMAIN (vdfmain.F90, 49r1), one column, levels top -> surface.

    Surface: ``shf``/``lhf`` W m-2 downward positive (REXTSHF/REXTLHF),
    ``ustar`` m s-1 (KMFL = u*^2), ``cfm_sfc`` the surface momentum coefficient
    CFM(KLEV) (kg m-2 s-1, VDFDIFM units).  Tiles (KTILES = 8) enter only the
    land test (FRTI(1)+FRTI(2) <= 0.5), the snow-evaporation term and the skin
    temperature, which is not returned.  ``te .. vol`` are the tendencies the
    scheme receives (process-split callers pass zeros); outputs are totals.

    KNOWN DIFFERENCE (RULE 5): the REPQMI low-humidity correction
    (vdfmain.F90:1478-1493) is smoothed over ``main_cfg.repqmi_width``; width 0
    is the oracle.  The gap per fixture case is stored with the tests.
    """
    u, v, T, q, ql, qi = (jnp.asarray(x) for x in (u, v, T, q, ql, qi))
    K = T.shape[0]
    rg, cpd, lv = th.RG, th.RCPD, th.RLVTT                 # RVTMP2 = 0
    cptgz = geo_full + cpd * T
    slg = cptgz - lv * ql
    qt = q + ql
    slgs = ifs_slgs(T, q, ql, geo_full, cpd, lv)
    slge = cpd * te - lv * le
    qte = qe + le
    rho = p_half[-1] / (th.RD * T[-1] * (1.0 + th.RETV * q[-1]))
    kmfl = ustar ** 2
    khfl = shf / cpd / rho
    kqfl = lhf / lv / rho
    land = (frti[0] + frti[1] <= 0.5).astype(T.dtype)

    pblh = ifs_vdfdpbl(u, v, T, q, geo_full, cfg, rg, cpd, th.RETV)
    hg = ifs_vdfhghtn(th, T, q, u, v, slgs, cptgz, qe, p_half, p_full, geo_full, geo_half,
                      kmfl, khfl, kqfl, land, dt, cfg)
    njkt6 = njkt_levels(K, jnp.concatenate([p_full[:1], p_full]))[4]
    zinv, kpbl, kinv, kcb, kct = _fog_correction(th, hg.zinv, hg.kpbltype, hg.kinv, hg.kcbase,
                                                 hg.kctop, hg.khvfl, pblh, ql, qi, geo_full,
                                                 geo_half, njkt6)
    ex = ifs_vdfexcu(u, v, T, q, p_half, geo_full, geo_half, cptgz, hrlw, hrsw, z0m, kmfl,
                     khfl, kqfl, hg.khvfl, hg.ri, zinv, kinv, kcb, kct, kpbl, cfg=cfg, g=rg,
                     rd=th.RD, cpd=cpd, retv=th.RETV, lv=lv)
    cfm = ex.cfm.at[-1].set(cfm_sfc)
    # vdfmain.F90:1093-1096 (half levels 0..KLEV): ZMFLX(KLEV-1) = 0 when ZMFLX(KLEV-2) < eps (vote 10 G11)
    mflx = hg.mflx.at[K - 1].set(jnp.where(hg.mflx[K - 2] < _EPS_MACH, 0.0, hg.mflx[K - 1]))
    tofdc = ifs_tofd_coefficient(geo_full[None], u[None], v[None], jnp.atleast_1d(sigflt),
                                 tofd_cfg, rg)[0]
    tmst = dt * _RVDIFTS
    m = ifs_vdfdifm(u, v, p_half, cfm, tofdc, soteu, sotev, sobeta, vom, vol, ucurr, vcurr,
                    tmst, rg, 1)
    h = ifs_vdfdifh_flux(th, slg, qt, p_half, ex.cfh, mflx, hg.slguh, hg.qtuh, slge, qte, frti,
                         evapsnw, tskti, cfhti, shf, lhf, tmst, 1)
    n = ifs_vdfincr(u, v, p_half, m.dtutofd, m.dtvtofd, m.dtuso, m.dtvso, m.dtuvdf, m.dtvvdf,
                    vom, vol, slge, qte, h.slgevdf, h.qtevdf, dt, rg)

    te_o, qe_o, le_o, ie_o = _repqmi_correction(
        th, q, ql, qi, (n.slge + lv * le) / cpd, n.qte - le, le, ie, dt, main_cfg.repqmi_width)
    return IFSVDFMainOutput(
        te=te_o, qe=qe_o, le=le_o, ie=ie_o, vom=n.vom, vol=n.vol, kh=ex.kh, km=ex.km,
        ri=hg.ri, zinv=zinv, pblh=pblh, kpbltype=kpbl, strtu=n.strtu, strtv=n.strtv,
        tofdu=n.tofdu, tofdv=n.tofdv, vdis=n.vdis, vdisg=n.vdisg)


# --------------------------------------------------------------------------
# Lane kernel (turbulence="ifs_vdf"): VDFMAIN per column on the lane's state.
# --------------------------------------------------------------------------
class IFSVDFLaneConfig(NamedTuple):
    """``TurbulenceConfig.ifs_vdf``.  ``surface.z0`` is the momentum roughness
    VDFEXCU reads (vote 9 G4); the surface fluxes are the lane's (handed-in
    land/tile flux) or the shared bulk formula on ``surface`` (vote 9 G5)."""

    vdf: IFSVDFConfig = IFSVDFConfig()
    tofd: IFSTOFDConfig = IFSTOFDConfig()
    main: IFSVDFMainConfig = IFSVDFMainConfig()
    surface: SurfaceLayerConfig = SurfaceLayerConfig()
    cfm_wind_width_m_s: float = 1.0e-3     # MAX(|U|, 0.1 m/s) in CFM(KLEV) (vote 9 G3)
    sso: IFSSSOConfig = IFSSSOConfig()     # Lott-Miller SSO (GWDRAG) feeding SOBETA/SOTEU/SOTEV


def ifs_vdf_turbulence(u, v, T, q_v, p_full, p_half, z_full, z_half, T_sfc, q_sfc, rho, dt,
                       config: IFSVDFLaneConfig, surface_flux=None, *, q_c=None, q_i=None,
                       rad_heating=None, sigflt=None, land_fraction=None, sso=None,
                       sso_levels=None) -> TurbulenceOutput:
    """OpenIFS 49r1 VDF (``ifs_vdfmain``) on (ncol, nlev) columns, top first.

    Required lane inputs, refused when absent (votes 9 G1/G9, 11): cloud liquid
    and ice ``q_c``/``q_i`` (kg/kg; not diffused, they enter s_lg, the cloud/fog
    PBL correction and the REPQMI correction), ``rad_heating`` (K/s, the total
    radiative heating as HRLW; HRSW = 0), ``sigflt`` (m, std of the filtered
    subgrid orography for TOFD), ``land_fraction``, ``sso`` (the Lott-Miller
    std/gamma/theta/sigma, ``topography.SSOFields`` of (ncol,) arrays) and
    ``sso_levels`` (NKTOPG, NGWDTOP, NGWDLIM from ``sugwd_levels``).  The SSO
    drag (``ifs_sso_tendencies``) is handed to VDFMAIN as SOBETA/SOTEU/SOTEV,
    as 49r1 CALLPAR does: blocking joins the implicit momentum solve and its
    kinetic-energy loss is heated by VDFINCR.

    KNOWN DIFFERENCES vs VDFMAIN: SURFEXCDRIVER is not ported -- CFM(KLEV) =
    |tau| / max(|U_KLEV|, 0.1 m/s) from the lane's stress and the fluxes are the
    lane's (prescribed-flux path); input tendencies are zero (process split,
    vote 9 G2); SSO drag with momentum closure (see ``ifs_sso``), no ocean current, no snow
    evaporation tile; tiles are open water 1 - land_fraction and land
    land_fraction (vote 11).
    """
    for name, val in (("q_c", q_c), ("q_i", q_i), ("rad_heating", rad_heating),
                      ("sigflt", sigflt), ("land_fraction", land_fraction), ("sso", sso),
                      ("sso_levels", sso_levels)):
        if val is None:
            raise ValueError(f"turbulence=ifs_vdf needs {name} from the lane; none was passed "
                             "(only the MPAS lane supplies the IFS VDF inputs).")
    if surface_flux is None:
        surface_flux = surface_fluxes_at_lowest_level(
            u[:, -1], v[:, -1], T[:, -1], q_v[:, -1], T_sfc, q_sfc, rho[:, -1],
            config.surface, z_full[:, -1] - z_half[:, -1])
    tau_x, tau_y, shflx, lhflx, ustar = surface_flux
    # water BC = the surface's own water flux; VDFMAIN divides REXTLHF by RLVTT,
    # so it is handed evap*RLVTT, and the heat BC carries the latent enthalpy
    # correction, as every lane kernel does (vote 13 G22/G23)
    evap = surface_moisture_flux(config.surface, lhflx, T_sfc)
    shf_in = shflx + latent_enthalpy_correction(lhflx, evap, config.surface)
    th = lego_thermo()
    ncol, K = T.shape
    g = th.RG
    geo_full = g * (z_full - z_half[:, -1:])
    geo_half = g * (z_half - z_half[:, -1:])
    usq = u[:, -1] ** 2 + v[:, -1] ** 2
    cfm_sfc = jnp.hypot(tau_x, tau_y) / jnp.sqrt(
        _max(usq, _REPDU2, 2.0 * math.sqrt(_REPDU2) * config.cfm_wind_width_m_s))
    lf = jnp.broadcast_to(jnp.asarray(land_fraction, T.dtype), (ncol,))
    e8 = jnp.eye(8, dtype=T.dtype)
    frti = (1.0 - lf)[:, None] * e8[0] + lf[:, None] * e8[3]
    zk = jnp.zeros((K,), T.dtype)
    z8 = jnp.zeros((8,), T.dtype)
    z0m = jnp.asarray(config.surface.z0, T.dtype)
    bc = lambda x: jnp.broadcast_to(jnp.asarray(x, T.dtype), (ncol,))
    so = ifs_sso_tendencies(p_half, p_full, geo_full, T, u, v, *(bc(x) for x in sso),
                            *sso_levels, config.sso, g, th.RD, th.RCPD)

    def col(u_, v_, T_, q_, qc_, qi_, ph_, pf_, gf_, gh_, hr_, sig_, shf_, lhf_, ust_, cfm_,
            fr_, ts_, sob_, sou_, sov_):
        return ifs_vdfmain(th, u_, v_, T_, q_, qc_, qi_, ph_, pf_, gf_, gh_, hr_, zk, z0m, sig_,
                           -shf_, -lhf_, ust_, cfm_, fr_, 0.0, z8 + ts_, z8 + 1.0, sob_, sou_,
                           sov_, 0.0, 0.0, zk, zk, zk, zk, zk, zk, dt, config.vdf, config.tofd,
                           config.main)

    o = jax.vmap(col)(u, v, T, q_v, q_c, q_i, p_half, p_full, geo_full, geo_half, rad_heating,
                      jnp.broadcast_to(sigflt, (ncol,)), shf_in, evap * th.RLVTT, ustar, cfm_sfc,
                      frti, T_sfc, so.sobeta, so.soteu, so.sotev)
    return TurbulenceOutput(
        du_dt=o.vom, dv_dt=o.vol, dT_dt=o.te, dq_v_dt=o.qe, Km=o.km, Kh=o.kh, shflx=shflx,
        lhflx=lhflx, ustar=ustar, h_pbl=o.pblh, dq_c_dt=o.le, evap_sfc=evap,
        dq_i_dt=o.ie)
