"""ICON Tiedtke-Bechtold downdraught: CUDLFSN (level of free sinking) and CUDDRAFN.

Port of ICON 2026.10 (7de853356c) ``src/atm_phy_schemes/mo_cudescn.f90`` in ICON's
default configuration: LMFDD = .TRUE., LPHYLIN = .FALSE., lconv_cdnc_interp = .FALSE.
(raises otherwise).  Differs from the OpenIFS 48r1 CUDLFSN/CUDDRAFN of
:mod:`._ifs_cumastrn` (minimum-saturated-MSE departure search, land/ocean RMFDEPS with
FAC_RMFDEPS, K950 detrainment below 950 hPa, buoyancy-driven organised entrainment), so
it is a separate port; CUADJTQ and FOELHMCU are reused from :mod:`.._ifs_thermo`.

Layout as :mod:`._icon_cuinit`.  CUDDRAFN's PDMFDE output is not
returned, for any column: CUMASTRN never reads it (and the source writes it from stale
work values in columns without a downdraught, depending on the other columns).

Differentiability (RULE 5, votes R1-R8).  ``sm`` (an :class:`.._ifs_smooth.IfsSmooth`,
None = exact): CUDDRAFN's entrainment bounds, the buoyancy clip, the drag ratio clip and
its entrainment/detrainment select and the kinetic-energy floor take C1 forms (``_S_*``,
0.01 x the 2nd percentile over the ICON fixtures), CUADJTQ its own (vote R5).  KNOWN
DIFFERENCE, kept hard in both modes: CUDLFSN's departure test and minimum-MSE level,
CUDDRAFN's termination test, the T clamp [ZTD_MIN, ZTD_MAX], the rain-loading gate
(continuous: the term vanishes at zero rain) and the division guards.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .._ifs_smooth import IfsSmooth
from .._ifs_thermo import cuadjtq, foelhmcu
from ._ifs_cuascent import kget, kset

__physics_contract__ = {
    "summary": (
        "ICON TB downdraught: level of free sinking from the minimum saturated moist "
        "static energy (CUDLFSN) and the entraining/detraining downdraught with "
        "evaporation of precipitation and kinetic energy (CUDDRAFN); one column."
    ),
    "inputs": {"T": "K", "q": "kg kg-1", "p_half": "Pa", "geopotential": "m2 s-2",
               "updraught mass flux": "kg m-2 s-1", "precipitation flux": "kg m-2 s-1"},
    "outputs": {"downdraught T/q": "K, kg kg-1", "mass flux": "kg m-2 s-1 (negative)",
                "evaporation": "kg m-2 s-1"},
    "sign_convention": "downdraught mass flux negative; levels top-down, surface = K",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_cudescn.f90 (cudlfsn, cuddrafn)",
    "idealized_test": "tests/atmosphere/test_icon_tiedtke_bechtold_oracle.py",
}

# --- mo_cudescn.f90 fixed numbers (ICON 2026.10) ---
ZHSMIN0 = 1.0e8          # :145  initial minimum of the saturated MSE [J/kg]
ZLFS_RAIN = 10.0         # :226  rain needed per downdraught evaporation at the LFS
ZLFS_EVAP = 0.5          # :233
ZDD_ENTR_MIN = 0.3       # :624  entrainment floor, fraction of the downdraught flux
ZDD_UP_FRAC = 0.75       # :625
ZTD_MIN = 100.0          # :645
ZTD_MAX = 400.0          # :644
Z_CWDRAG = (3.0 / 8.0) * 0.506 / 0.2   # :556 (divided by RG there)
ZFACBUO = 0.5 / (1.0 + 0.5)            # :555
ZCONV_GUST_RAIN = 0.0    # :539  conv_gust_rain

# --- RULE 5 smooth-window widths (IfsSmooth, smooth mode; votes R1-R8): w = 0.01 x
# the 2nd percentile of |x| (x = distance to the switch point) per class over the
# ICON oracle fixtures (switch_scales.measure on the exact run); discarded lanes
# included. ---
_W_REL = 0.01
# _S_*: 2nd percentile of |distance to the switch| over the fixtures, measured
# by switch_scales.measure (compare_port --smooth scales) at pin 4dd0bc1757 (vote R4)
_S_DDEN = 2.19e-4     # [kg m-2 s-1] downdraught entrainment against its bounds
_S_DDBUO = 1.56e-4    # [1] downdraught buoyancy / T
_S_KED = 0.141      # [m2 s-2] downdraught kinetic energy
_W_DDEN, _W_DDBUO, _W_KED = (_W_REL * v for v in (_S_DDEN, _S_DDBUO, _S_KED))
_W_ONE = _W_REL                    # O(1) ratio against 1


def _sm(sm):
    sm = IfsSmooth(True) if sm is None else sm
    return sm, (None if sm.hard else sm)


def icon_cudlfsn(th, K, ktdia, p, kcbot, kctop, ldcum, ptenh, pqenh, pten, pqsen, pgeo, pgeoh,
                 paph, ptu, pqu, pmfub, prfl, ptd, pqd, pmfd, pmfds, pmfdq, pdmfdp, ldland,
                 ldlake, fac_rmfdeps, *, lcdnc_interp=False, sm=None):
    """``p``: rmfdeps, rmfdeps_ocean.  Returns dict: ptd, pqd, pmfd, pmfds, pmfdq, pdmfdp,
    prfl, kdtop, lddraf."""
    if lcdnc_interp:
        raise ValueError("ICON cudlfsn port: lconv_cdnc_interp=True is not ported")
    sm, ts = _sm(sm)
    rcpd, retv = th.RCPD, th.RETV
    lev = jnp.arange(K + 1)
    # minimum saturated MSE between KTDIA+2 and KLEV-2 (first minimum from the top)
    zhsk = rcpd * pten + pgeo + foelhmcu(th, pten) * pqsen
    rng = (lev >= ktdia + 2) & (lev <= K - 2)
    h = jnp.where(rng, zhsk, jnp.inf)
    hmin = jnp.min(h)
    ikhsmin = jnp.where(hmin < ZHSMIN0, jnp.min(jnp.where(h == hmin, lev, K + 1)), K + 1)
    zmftop0 = jnp.where(ldland | ldlake, p["rmfdeps"], p["rmfdeps_ocean"])
    zmftop = -fac_rmfdeps * zmftop0 * pmfub

    st = dict(ptd=ptd, pqd=pqd, pmfd=pmfd, pmfds=pmfds, pmfdq=pmfdq, pdmfdp=pdmfdp, prfl=prfl,
              kdtop=jnp.int32(K + 1), lddraf=jnp.bool_(False))

    def level(i, s):
        jk = ktdia + 2 + i
        s = dict(s)
        llo2 = (ldcum & (s["prfl"] > 0.0) & ~s["lddraf"] & (jk < kcbot) & (jk > kctop)
                & (jk >= ikhsmin))
        tw, qw = cuadjtq(th, 2, kget(paph, jk), kget(ptenh, jk), kget(pqenh, jk), llo2, sm=ts)
        zttest = 0.5 * (kget(ptu, jk) + tw)
        zqtest = 0.5 * (kget(pqu, jk) + qw)
        zbuo = zttest * (1.0 + retv * zqtest) - kget(ptenh, jk) * (1.0 + retv * kget(pqenh, jk))
        zcond = kget(pqenh, jk) - qw
        go = llo2 & (zbuo < 0.0) & (s["prfl"] > ZLFS_RAIN * zmftop * zcond)
        s["kdtop"] = jnp.where(go, jk, s["kdtop"])
        s["lddraf"] = s["lddraf"] | go
        s["ptd"] = kset(s["ptd"], jk, zttest, go)
        s["pqd"] = kset(s["pqd"], jk, zqtest, go)
        s["pmfd"] = kset(s["pmfd"], jk, zmftop, go)
        s["pmfds"] = kset(s["pmfds"], jk, zmftop * (rcpd * zttest + kget(pgeoh, jk)), go)
        s["pmfdq"] = kset(s["pmfdq"], jk, zmftop * zqtest, go)
        dp = -ZLFS_EVAP * zmftop * zcond
        s["pdmfdp"] = kset(s["pdmfdp"], jk - 1, dp, go)
        s["prfl"] = jnp.where(go, s["prfl"] + dp, s["prfl"])
        return s

    return jax.lax.fori_loop(0, max(K - 3 - (ktdia + 2) + 1, 0), level, st)


def icon_cuddrafn(th, K, ktdia, p, k950, lddraf, ptenh, pqenh, pgeo, pgeoh, paph, prfl, ptd, pqd,
                  pmfu, pmfd, pmfds, pmfdq, pdmfdp, sm=None):
    """``p``: entrdd, rmfcmin.  Returns dict: ptd, pqd, pmfd, pmfds, pmfdq, pdmfdp, prfl,
    pmfdde_rate, pkined, pvbuo."""
    sm, ts = _sm(sm)
    rg, rcpd, retv = th.RG, th.RCPD, th.RETV
    f = ptenh.dtype
    zrg = 1.0 / rg
    z_cwdrag = Z_CWDRAG / rg
    rmfcmin = p["rmfcmin"]
    zero = jnp.zeros(K + 1, f)
    sc = lambda: jnp.zeros((), f)  # noqa: E731
    st = dict(ptd=ptd, pqd=pqd, pmfd=pmfd, pmfds=pmfds, pmfdq=pmfdq, pdmfdp=pdmfdp, prfl=prfl,
              pmfdde_rate=zero, pkined=zero, pvbuo=sc(), zoentr=sc(), zbuoy=sc())

    def level(i, s):
        jk = ktdia + 2 + i
        s = dict(s)
        g = lambda nm, k: kget(s[nm], k)  # noqa: E731
        md1 = g("pmfd", jk - 1)
        llo2 = lddraf & (md1 < 0.0)
        zentr = p["entrdd"] * md1 * (kget(pgeoh, jk - 1) - kget(pgeoh, jk)) * zrg
        zdmfen = zentr
        zdmfde = zentr
        lo = jk > k950
        zdmfen = jnp.where(lo, 0.0, zdmfen)
        zdmfde = jnp.where(lo, kget(s["pmfd"], k950) * (kget(paph, jk) - kget(paph, jk - 1))
                           / (paph[K + 1] - kget(paph, k950)), zdmfde)
        zdz = -(kget(pgeoh, jk - 1) - kget(pgeoh, jk)) * zrg
        en = zdmfen + s["zoentr"] * zdz * md1
        en = sm.max(en, ZDD_ENTR_MIN * md1, _W_DDEN)
        en = sm.max(en, -ZDD_UP_FRAC * kget(pmfu, jk) - (md1 - zdmfde), _W_DDEN)
        en = sm.min(en, 0.0, _W_DDEN) if sm.hard else -sm.pos(-en, _W_DDEN)   # smooth: <= 0
        zdmfen = jnp.where(lo, zdmfen, en)
        md = md1 + zdmfen - zdmfde
        zseen = (rcpd * kget(ptenh, jk - 1) + kget(pgeoh, jk - 1)) * zdmfen
        zqeen = kget(pqenh, jk - 1) * zdmfen
        zsdde = (rcpd * g("ptd", jk - 1) + kget(pgeoh, jk - 1)) * zdmfde
        zqdde = g("pqd", jk - 1) * zdmfde
        zmfdsk = g("pmfds", jk - 1) + zseen - zsdde
        zmfdqk = g("pmfdq", jk - 1) + zqeen - zqdde
        rmd = 1.0 / jnp.minimum(-rmfcmin, md)
        qd = zmfdqk * rmd
        td = (zmfdsk * rmd - kget(pgeoh, jk)) / rcpd
        td = jnp.maximum(ZTD_MIN, jnp.minimum(ZTD_MAX, td))
        zcond = qd
        td = jnp.where(llo2, td, kget(ptenh, jk))
        qd = jnp.where(llo2, qd, kget(pqenh, jk))
        td, qd = cuadjtq(th, 2, kget(paph, jk), td, qd, llo2, sm=ts)
        zcond = zcond - qd
        zbuo = td * (1.0 + retv * qd) - kget(ptenh, jk) * (1.0 + retv * kget(pqenh, jk))
        mfu = kget(pmfu, jk)
        wet = (s["prfl"] > 0.0) & (mfu > 0.0)
        zbuo = jnp.where(wet, zbuo - td * (s["prfl"] / jnp.where(wet, mfu, 1.0)), zbuo)
        stop = (zbuo >= 0.0) | (s["prfl"] <= md * zcond)
        md = jnp.where(stop, 0.0, md)
        zbuo = jnp.where(stop, 0.0, zbuo)
        zdmfdp = -md * zcond
        prfl = s["prfl"] + zdmfdp
        zbuoyz = zbuo / kget(ptenh, jk)
        zbuoyv = zbuoyz
        zbuoyz = sm.min(zbuoyz, 0.0, _W_DDBUO) if sm.hard else -sm.pos(-zbuoyz, _W_DDBUO)
        zdzg = -(kget(pgeo, jk - 1) - kget(pgeo, jk))
        zbuoy = s["zbuoy"] + zbuoyz * zdzg
        zdkbuo = zdzg * zbuoyv * ZFACBUO
        ent = sm.sel(sm.on(-zdmfen, 0.0, _W_DDEN), zdmfen, zdmfde)
        zdken = sm.min(1.0, (1.0 + rg * z_cwdrag) * ent / jnp.minimum(-rmfcmin, md1), _W_ONE)
        ked = (g("pkined", jk - 1) * (1.0 - zdken) + zdkbuo) / (1.0 + zdken)
        ked = sm.max(0.0, ked, _W_KED) if sm.hard else sm.pos(ked, _W_KED)   # smooth: >= 0
        zqprec = ZCONV_GUST_RAIN * prfl / jnp.maximum(rmfcmin, -md1)
        s["ptd"] = kset(s["ptd"], jk, td, llo2)
        s["pqd"] = kset(s["pqd"], jk, qd, llo2)
        s["pmfd"] = kset(s["pmfd"], jk, md, llo2)
        s["pmfds"] = kset(s["pmfds"], jk, (rcpd * td + kget(pgeoh, jk)) * md, llo2)
        s["pmfdq"] = kset(s["pmfdq"], jk, qd * md, llo2)
        s["pdmfdp"] = kset(s["pdmfdp"], jk - 1, zdmfdp, llo2)
        s["prfl"] = jnp.where(llo2, prfl, s["prfl"])
        s["zbuoy"] = jnp.where(llo2, zbuoy, s["zbuoy"])
        s["zoentr"] = jnp.where(llo2, rg * zbuoyz * 0.5 / (1.0 + zbuoy), s["zoentr"])
        s["pmfdde_rate"] = kset(s["pmfdde_rate"], jk, -zdmfde, llo2)
        s["pkined"] = kset(s["pkined"], jk, ked, llo2)
        s["pvbuo"] = jnp.where(llo2, s["pvbuo"] + 2.0 * (zbuoyv + zqprec) * zdzg, s["pvbuo"])
        return s

    st = jax.lax.fori_loop(0, max(K - (ktdia + 2) + 1, 0), level, st)
    return {k: st[k] for k in ("ptd", "pqd", "pmfd", "pmfds", "pmfdq", "pdmfdp", "prfl",
                               "pmfdde_rate", "pkined", "pvbuo")}
