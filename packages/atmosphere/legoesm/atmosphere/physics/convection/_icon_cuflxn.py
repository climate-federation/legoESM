"""ICON Tiedtke-Bechtold fluxes and tendencies: CUFLXN, CUDTDQN, CUDUDV, CUBIDIAG.

Port of ICON 2026.10 (7de853356c) ``src/atm_phy_schemes/mo_cuflxtends.f90::cuflxn`` in
ICON's default configuration: LPHYLIN = .FALSE., lmfwetb = lmfglac = .TRUE.,
lmfdsnow (ldetrain_conv_prec) = lconv_cdnc_interp = .FALSE. (raise otherwise).
Differs from the OpenIFS 48r1 CUFLXN of :mod:`._ifs_cumastrn` (land/ocean and tropical
RHEBC/RCUCOV, wet-bulb melting, flux extrapolation below cloud base by pressure), so
it is a separate port; FOE* are reused from :mod:`.._ifs_thermo`.

Layout as :mod:`._icon_cuinit` (half-level fluxes ``a[1..K+1]``).

Differentiability (RULE 5, votes R1-R8).  ``sm`` (an :class:`.._ifs_smooth.IfsSmooth`,
None = exact): CUFLXN's wet-bulb deficit, melting (the IFS port's bounded cap_min form
and onset weights), freezing, the sub-cloud evaporation bounds and phase select and the
negative-total-flux fixer (the IFS port's conservative nonneg_precip form; the added
amount goes to ICON's own sink, PDMFDP above cloud base, PDMFUP below) take C1 forms
(``_S_*``, 0.01 x the 2nd percentile over the ICON fixtures), FOE* their own (vote R5).
KNOWN DIFFERENCE, kept hard in both modes: the level/flag masks (active levels, IDBAS,
the KTYPE = 3 squares), the ZRFL_MIN gate and denominator. The implicit-solve masks
and pivot guard in CUDTDQN/CUDUDV/CUBIDIAG also stay hard.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import _ifs_thermo as T
from .._ifs_smooth import IfsSmooth
from .._ifs_thermo import foealfcu, foeewmcu, foelhmcu
from ._ifs_cuascent import kget, kset
from ._ifs_cumastrn import cap_min, nonneg_precip

__physics_contract__ = {
    "summary": (
        "ICON TB final fluxes: environment-relative updraught/downdraught fluxes, "
        "sub-cloud extrapolation, freezing/melting, rain/snow fluxes and their "
        "evaporation below cloud base (CUFLXN); implicit T/q (CUDTDQN) and u/v (CUDUDV) "
        "tendencies from the flux divergence (CUBIDIAG solve); one column."
    ),
    "inputs": {"T": "K", "q": "kg kg-1", "p_full": "Pa", "p_half": "Pa",
               "mass fluxes": "kg m-2 s-1", "condensate production": "kg m-2 s-1"},
    "outputs": {"dry static energy / moisture fluxes": "W m-2, kg m-2 s-1",
                "rain/snow fluxes": "kg m-2 s-1", "melting": "kg m-2 s-1",
                "T/q/u/v tendencies": "K s-1, kg kg-1 s-1, m s-2"},
    "sign_convention": "fluxes positive downward for precipitation, mass flux positive upward",
    "conserves": ["none"],   # column conservation check of the assembled scheme pending
    "differentiable": True,
    "reference": "ICON 2026.10 mo_cuflxtends.f90 (cuflxn, cudtdqn, cududv, cubidiag)",
    "idealized_test": "tests/atmosphere/test_icon_tiedtke_bechtold_oracle.py",
}

# --- mo_cuflxtends.f90 cuflxn fixed numbers (ICON 2026.10) ---
ZTW1 = 1329.31           # :185  wet-bulb fit (Calvo/IFS)
ZTW2 = 0.0074615         # :186
ZTW3 = 0.85e5            # :187
ZTW4 = 40.637            # :188
ZTW5 = 275.0             # :189
ZWETB = 1.0              # lmfwetb = .TRUE.
ZGLAC = 0.5              # lmfglac = .TRUE.
ZMELT_T = 0.5            # :367  melting-rate temperature factor [1/K]
ZRFL_MIN = 1.0e-20       # :428,:448
ZEVAP_EXP = 0.5777       # :431  Kessler evaporation exponent
ZEVAP_RFL = 5.09e-3      # :431
ZSHAL_FAC = 0.5          # :416  shallow-convection evaporation limit factor
RMFSOL = 1.0             # mo_cuparameters :1450-1451 rmfsoltq = rmfsoluv (implicit solver weight)
ZBIDIAG_EPS = 1.0e-35    # cubidiag pivot guard

# --- RULE 5 smooth-window widths (IfsSmooth, smooth mode; votes R1-R8): w = 0.01 x
# the 2nd percentile of |x| (x = distance to the switch point) per class over the
# ICON oracle fixtures (switch_scales.measure on the exact run); discarded lanes
# included. ---
_W_REL = 0.01
# _S_*: 2nd percentile of |distance to the switch| over the fixtures, measured
# by switch_scales.measure (compare_port --smooth scales) at pin 4dd0bc1757 (vote R4)
_S_QDEF = 1.58e-6     # [kg/kg] saturation deficit
_S_TFRZ = 1.29     # [K] temperature against RTT
_S_PFLX = 1.34e-8     # [kg m-2 s-1] precipitation fluxes and their bounds
_W_QDEF, _W_TFRZ, _W_PFLX = (_W_REL * v for v in (_S_QDEF, _S_TFRZ, _S_PFLX))


def _p0(sm, x, w):
    """MAX(0, x): the source's expression when exact, the C1 positive part (never above
    it, exactly 0 for x <= 0) when smooth."""
    return sm.max(0.0, x, w) if sm.hard else sm.pos(x, w)


def icon_cuflxn(th, K, ktdia, ptsphy, p, trop_mask, pten, pqen, pqsen, ptenh, pqenh, paph, pap,
                pgeoh, ldland, ldlake, ldcum, kcbot, kctop, kdtop, ktype, lddraf, pmfu, pmfd,
                pmfus, pmfds, pmfuq, pmfdq, pmful, plude, pdmfup, pdmfdp, pdpmel, plglac,
                pmflxr, pmflxs, pmfdde_rate, *, lmfdsnow=False, lcdnc_interp=False, sm=None):
    """``p``: mfcfl, rhebc_land, rhebc_ocean, rcucov, rhebc_land_trop, rhebc_ocean_trop,
    rcucov_trop, rtaumel, rcpecons.  Returns dict: pqsen, ktype, lddraf, pmfu, pmfd,
    pmfus, pmfds, pmfuq, pmfdq, pmful, plude, pdmfup, pdmfdp, pdpmel, plglac, pmflxr,
    pmflxs, prain, pmfdde_rate (KTOPM2 = 2)."""
    if lmfdsnow or lcdnc_interp:
        raise ValueError("ICON cuflxn port: lmfdsnow/lconv_cdnc_interp=True are not ported")
    sm = IfsSmooth(True) if sm is None else sm
    ts = None if sm.hard else sm   # the reused _ifs_thermo routines: None = their exact form
    rg, rcpd, rtt = th.RG, th.RCPD, th.RTT
    lev = jnp.arange(K + 1)
    zcons1a = rcpd / (th.RLMLT * rg * p["rtaumel"])
    zcons2 = p["mfcfl"] / (rg * ptsphy)
    lddraf = lddraf & ldcum & ~(kdtop < kctop)
    ktype = jnp.where(ldcum, ktype, 0)
    tm = trop_mask
    zrhebc = jnp.where(ldland | ldlake, p["rhebc_land"] * (1.0 - tm) + p["rhebc_land_trop"] * tm,
                       p["rhebc_ocean"] * (1.0 - tm) + p["rhebc_ocean_trop"] * tm)
    zrcucov = p["rcucov"] * (1.0 - tm) + p["rcucov_trop"] * tm

    # environment-relative fluxes, :262-305
    rng = (lev >= ktdia + 1) & (lev <= K)
    pmflxr = jnp.where(jnp.concatenate([rng, jnp.array([True])]), 0.0, pmflxr)
    pmflxs = jnp.where(jnp.concatenate([rng, jnp.array([True])]), 0.0, pmflxs)
    pdpmel = jnp.where(rng, 0.0, pdpmel)
    act = rng & ldcum & (lev >= kctop)
    ll = lddraf & (lev >= kdtop)
    dse = rcpd * ptenh + pgeoh[:K + 1]
    pmfd0 = pmfd
    pmfus = jnp.where(act, pmfus - pmfu * dse, pmfus)
    pmfuq = jnp.where(act, pmfuq - pmfu * pqenh, pmfuq)
    plglac = jnp.where(act, pmfu * plglac, plglac)
    pmfds = jnp.where(act & ll, pmfds - pmfd * dse, jnp.where(act, 0.0, pmfds))
    pmfdq = jnp.where(act & ll, pmfdq - pmfd * pqenh, jnp.where(act, 0.0, pmfdq))
    pmfd = jnp.where(act & ~ll, 0.0, pmfd)
    nxt = jnp.concatenate([pmfd0[1:], pmfd0[-1:]])               # PMFD(MIN(JK+1,KLEV))
    dbas = act & ll & (pmfd0 < 0.0) & (nxt == 0.0)
    idbas = jnp.where(jnp.any(dbas), jnp.max(jnp.where(dbas, lev, 0)), K)
    off = rng & ~act
    pmfu = jnp.where(off, 0.0, pmfu)
    pmfd = jnp.where(off, 0.0, pmfd)
    pmfus = jnp.where(off, 0.0, pmfus)
    pmfds = jnp.where(off, 0.0, pmfds)
    pmfuq = jnp.where(off, 0.0, pmfuq)
    pmfdq = jnp.where(off, 0.0, pmfdq)
    pmful = jnp.where(off, 0.0, pmful)
    plglac = jnp.where(off, 0.0, plglac)
    up = lambda m: jnp.concatenate([m[1:], jnp.array([False])])   # noqa: E731  mask at JK -> JK-1
    pdmfup = jnp.where(up(off), 0.0, pdmfup)
    pdmfdp = jnp.where(up(off) | up(act & ~ll), 0.0, pdmfdp)
    plude = jnp.where(up(off), 0.0, plude)

    # sub-cloud extrapolation, :312-361
    ikb = kcbot
    ik = ikb + 1
    pb = paph[K + 1]
    zzp = (pb - kget(paph, ik)) / jnp.where(ldcum, pb - kget(paph, ikb), 1.0)  # G4: kset gates on ldcum
    zzp = jnp.where(ktype == 3, zzp * zzp, zzp)
    mu_ik = kget(pmfu, ikb) * zzp
    mus_ik = (kget(pmfus, ikb) - foelhmcu(th, kget(ptenh, ikb)) * kget(pmful, ikb)) * zzp
    muq_ik = (kget(pmfuq, ikb) + kget(pmful, ikb)) * zzp
    pmfu = kset(pmfu, ik, mu_ik, ldcum)
    pmfus = kset(pmfus, ik, mus_ik, ldcum)
    pmfuq = kset(pmfuq, ik, muq_ik, ldcum)
    pmful = kset(pmful, ik, 0.0, ldcum)
    ph = paph[:K + 1]
    sub = rng & ldcum & (lev > kcbot + 1)
    z = (pb - ph) / jnp.where(ldcum, pb - kget(paph, ik), 1.0)  # G4: sub gates on ldcum
    z = jnp.where(ktype == 3, z * z, z)
    pmfu = jnp.where(sub, kget(pmfu, ik) * z, pmfu)
    pmfus = jnp.where(sub, kget(pmfus, ik) * z, pmfus)
    pmfuq = jnp.where(sub, kget(pmfuq, ik) * z, pmfuq)
    pmful = jnp.where(sub, 0.0, pmful)
    ib = idbas
    l2 = rng & lddraf & (lev > ib) & (ib < K)
    c1 = l2 & (ib == kcbot + 1)
    zd = (pb - ph) / jnp.where(lddraf & (ib < K), pb - kget(paph, ib), 1.0)  # G4: l2 gates on these
    zd = jnp.where(ktype == 3, zd * zd, zd)
    pmfd = jnp.where(c1, kget(pmfd, ib) * zd, pmfd)
    pmfds = jnp.where(c1, kget(pmfds, ib) * zd, pmfds)
    pmfdq = jnp.where(c1, kget(pmfdq, ib) * zd, pmfdq)
    dn = jnp.concatenate([pmfd[:1], pmfd[:-1]])                  # PMFD(JK-1)
    c2 = l2 & (ib != kcbot + 1) & (lev == ib + 1)
    pmfdde_rate = jnp.where(c1 | c2, -(dn - pmfd), pmfdde_rate)

    # precipitation fluxes, melting, freezing, :363-412
    st = dict(prain=jnp.zeros((), pten.dtype), pqsen=pqsen, pdpmel=pdpmel, plglac=plglac,
              pdmfdp=pdmfdp, pdmfup=pdmfup, pmflxr=pmflxr, pmflxs=pmflxs)

    def fall(i, s):
        jk = ktdia + 1 + i
        s = dict(s)
        g = lambda nm, k: kget(s[nm], k)  # noqa: E731
        on = ldcum & (jk >= kctop - 1)
        up_, dp_ = g("pdmfup", jk), g("pdmfdp", jk)
        t, q, qs, pf = kget(pten, jk), kget(pqen, jk), g("pqsen", jk), kget(pap, jk)
        s["prain"] = jnp.where(on, s["prain"] + up_, s["prain"])
        zten = t - ZWETB * _p0(sm, qs - q, _W_QDEF) * (ZTW1 + ZTW2 * (pf - ZTW3) - ZTW4 * (t - ZTW5))
        fs = g("pmflxs", jk)
        zcons1 = zcons1a * (1.0 + ZMELT_T * (zten - rtt))
        wmelt = sm.on(fs, 0.0, _W_PFLX) * sm.on(zten, rtt, _W_TFRZ)
        if sm.hard:
            melt = on & (wmelt > 0.5)
            zfac = zcons1 * (kget(paph, jk + 1) - kget(paph, jk))
            zfac = jnp.where(melt, zfac, 1.0)
            zsnmlt = sm.min(fs, zfac * (zten - rtt), _W_PFLX)
            mel = jnp.where(melt, zsnmlt, g("pdpmel", jk))
            qsn = foeewmcu(th, zten - zsnmlt / zfac) / pf
        else:   # bounded 0 <= melt <= snow flux, zero without snow or at T <= RTT (IFS form)
            zfac = zcons1 * (kget(paph, jk + 1) - kget(paph, jk))
            mel = cap_min(sm, zfac * sm.pos(zten - rtt, _W_TFRZ), fs, _W_PFLX)
            melt = wmelt
            # mel > 0 only where zfac > 0 (division guard)
            qsn = foeewmcu(th, zten - mel / jnp.where(zfac > 0.0, zfac, 1.0), ts) / pf
        s["pdpmel"] = kset(s["pdpmel"], jk, mel, on)
        s["pqsen"] = kset(s["pqsen"], jk, sm.sel(melt, qsn, g("pqsen", jk)), on)
        zalfaw = foealfcu(th, zten, ts)
        wfrz = sm.lt(t, rtt, _W_TFRZ)
        if sm.hard:
            frz = on & (wfrz > 0.5) & (zalfaw > 0.0)
            s["plglac"] = kset(s["plglac"], jk, g("plglac", jk) + ZGLAC * zalfaw * up_ + zalfaw * dp_, frz)
            zalfaw = jnp.where(t < rtt, jnp.where(zalfaw > 0.0, 0.0, zalfaw), zalfaw)
        else:   # the ZALFAW > 0 conjunct only skips adding zero: one switch, T < RTT
            frz = wfrz
            s["plglac"] = kset(s["plglac"], jk,
                               g("plglac", jk) + frz * (ZGLAC * zalfaw * up_ + zalfaw * dp_), on)
            zalfaw = (1.0 - frz) * zalfaw
        fr = g("pmflxr", jk)
        r1 = fr + zalfaw * (up_ + dp_) + mel - 0.0
        s1 = fs + (1.0 - zalfaw) * (up_ + dp_) - mel - 0.0
        if sm.hard:
            tot_neg = r1 + s1 < 0.0
            dp_n = jnp.where(tot_neg, -(fr + fs + up_), dp_)
            r1n = jnp.where(tot_neg, 0.0, jnp.where(r1 < 0.0, 0.0, jnp.where(s1 < 0.0, r1 + s1, r1)))
            s1n = jnp.where(tot_neg, 0.0, jnp.where(r1 < 0.0, s1 + r1, jnp.where(s1 < 0.0, 0.0, s1)))
            mel = jnp.where(tot_neg, 0.0, mel)
        else:   # conservative: the amount added to the total comes from PDMFDP, as ICON's reset
            r1n, s1n, deficit, mel = nonneg_precip(sm, r1, s1, mel, w=_W_PFLX)
            dp_n = dp_ + deficit
        s["pdmfdp"] = kset(s["pdmfdp"], jk, dp_n, on)
        s["pdpmel"] = kset(s["pdpmel"], jk, mel, on)
        s["pmflxr"] = kset(s["pmflxr"], jk + 1, r1n, on)
        s["pmflxs"] = kset(s["pmflxs"], jk + 1, s1n, on)
        return s

    st = jax.lax.fori_loop(0, max(K - ktdia, 0), fall, st)

    # evaporation below cloud base, :414-472
    zshalfac = jnp.where(ktype == 2, ZSHAL_FAC, 1.0)

    def evap(i, s):
        jk = ktdia + 1 + i
        s = dict(s)
        g = lambda nm, k: kget(s[nm], k)  # noqa: E731
        on = ldcum & (jk >= kcbot)
        fr, fs = g("pmflxr", jk), g("pmflxs", jk)
        zrfl = fr + fs
        wet = on & (zrfl > ZRFL_MIN)
        t, q, qs = kget(pten, jk), kget(pqen, jk), g("pqsen", jk)
        dpk = kget(paph, jk + 1) - kget(paph, jk)
        arg = jnp.sqrt(kget(paph, jk) / paph[K + 1]) / ZEVAP_RFL * zrfl / zrcucov
        arg = jnp.where(wet, arg, 1.0)
        zdrfl1 = (p["rcpecons"] * _p0(sm, qs - q, _W_QDEF) * zrcucov
                  * T._exp(ZEVAP_EXP * jnp.log(arg)) * dpk)
        zrnew = zrfl - zdrfl1
        zrmin = zrfl - zrcucov * _p0(sm, zrhebc * qs - q, _W_QDEF) * zshalfac * zcons2 * dpk
        zrnew = sm.max(zrnew, zrmin, _W_PFLX)
        zrfln = sm.pos(zrnew, _W_PFLX)
        zdrfl = sm.min(0.0, zrfln - zrfl, _W_PFLX) if sm.hard else -sm.pos(zrfl - zrfln, _W_PFLX)
        zalfaw = sm.sel(sm.lt(t, rtt, _W_TFRZ), 0.0, foealfcu(th, t, ts))
        dp_ = g("pdmfdp", jk)
        zpdr = zalfaw * dp_
        zpds = (1.0 - zalfaw) * dp_
        zdenom = 1.0 / jnp.maximum(ZRFL_MIN, fr + fs)
        mel = g("pdpmel", jk)
        r1 = fr + zpdr + mel + zdrfl * fr * zdenom
        s1 = fs + zpds - mel + zdrfl * fs * zdenom
        up_ = g("pdmfup", jk) + zdrfl
        if sm.hard:
            tot_neg = r1 + s1 < 0.0
            up_ = jnp.where(tot_neg, up_ - (r1 + s1), up_)
            r1n = jnp.where(tot_neg, 0.0, jnp.where(r1 < 0.0, 0.0, jnp.where(s1 < 0.0, r1 + s1, r1)))
            s1n = jnp.where(tot_neg, 0.0, jnp.where(r1 < 0.0, s1 + r1, jnp.where(s1 < 0.0, 0.0, s1)))
            mel = jnp.where(tot_neg, 0.0, mel)
        else:   # conservative: the amount added to the total comes from PDMFUP, as ICON
            r1n, s1n, deficit, mel = nonneg_precip(sm, r1, s1, mel, w=_W_PFLX)
            up_ = up_ + deficit
        dry = on & ~wet
        s["pmflxr"] = kset(s["pmflxr"], jk + 1, jnp.where(wet, r1n, 0.0), on)
        s["pmflxs"] = kset(s["pmflxs"], jk + 1, jnp.where(wet, s1n, 0.0), on)
        s["pdmfup"] = kset(s["pdmfup"], jk, up_, wet)
        s["pdmfdp"] = kset(s["pdmfdp"], jk, 0.0, dry)
        s["pdpmel"] = kset(s["pdpmel"], jk, jnp.where(wet, mel, 0.0), on)
        return s

    st = jax.lax.fori_loop(0, max(K - ktdia, 0), evap, st)
    return dict(st, ktype=ktype, lddraf=lddraf, pmfu=pmfu, pmfd=pmfd, pmfus=pmfus, pmfds=pmfds,
                pmfuq=pmfuq, pmfdq=pmfdq, pmful=pmful, plude=plude, pmfdde_rate=pmfdde_rate)


def _cubidiag(ktdia, kctop, mask, pa, pb, pr):
    """ICON CUBIDIAG: lower-bidiagonal solve from KCTOP-1 down (mask = LLCUMBAS).

    The Fortran starts the sweep at MAX(KTDIA+1, MINVAL(KCTOP)) over the block and
    tests JK >= KCTOP(JL) inside; per column that equals the sweep from KTDIA+1 with
    the same test, given the KCTOP-1 row is seeded under KTDIA+1 <= KCTOP-1 <= KLEV in
    both (mo_cuflxtends.f90 cubidiag)."""
    K = pr.shape[0] - 1
    j0 = kctop - 1
    ok0 = (j0 >= ktdia + 1) & (j0 <= K) & kget(mask, j0)
    pu = kset(jnp.zeros_like(pr), j0, kget(pr, j0) * (1.0 / (kget(pb, j0) + ZBIDIAG_EPS)), ok0)

    def row(i, pu):
        jk = ktdia + 1 + i
        on = (jk >= kctop) & mask[jk]
        v = (pr[jk] - pa[jk] * pu[jk - 1]) * (1.0 / (pb[jk] + ZBIDIAG_EPS))
        return kset(pu, jk, v, on)

    return jax.lax.fori_loop(0, max(K - ktdia, 0), row, pu)


def _implicit(th, K, ktdia, ptsphy, kctop, ldcum, zdp, mf, tend, x0):
    """Implicit mass-flux solve shared by CUDTDQN/CUDUDV (RMFSOLTQ = RMFSOLUV = 1):
    returns LLCUMBAS and the new state ZR for each tendency in ``tend``."""
    lev = jnp.arange(K + 1)
    rng = (lev >= ktdia + 1) & (lev <= K)
    mask = rng & ldcum & (lev >= kctop - 1)
    zzp = RMFSOL * zdp * ptsphy
    pa = jnp.where(mask, -zzp * mf, 0.0)
    mfn = jnp.concatenate([mf[1:], mf[-1:]])
    pb = jnp.where(mask & (lev < K), 1.0 + zzp * mfn, 1.0)
    return mask, [_cubidiag(ktdia, kctop, mask, pa, pb, jnp.where(mask, t * ptsphy + x, t))
                  for t, x in zip(tend, x0)]


def icon_cudtdqn(th, K, ktdia, ptsphy, kctop, kdtop, ldcum, lddraf, paph, pgeoh, pgeo, pten, ptenh,
                 pqen, pqenh, pqsen, plglac, plude, pmfu, pmfd, pmfus, pmfds, pmfuq, pmfdq, pmful,
                 pdmfup, pdpmel, ptent, ptenq, penth, *, sm=None):
    """ICON CUDTDQN (RMFSOLTQ = 1, LEPCLD, not LPHYLIN; PSNDE = 0 as LMFDSNOW is off).
    PENTH is INTENT(OUT) and written on KTDIA..KLEV only; above KTDIA (JK < KTDIA) the
    port passes its input through (undefined in the Fortran).
    KNOWN DIFFERENCE: FOELHMCU uses the C1 cold-side liquid-fraction clip
    (0.0187 K, R5) in smooth mode. The temperature tendency gaps are banked
    in smooth_gaps.json. With sm=None or hard switches the clip is exact.
    Returns dict: ptent, ptenq, penth."""
    rg, rcpd, rlmlt = th.RG, th.RCPD, th.RLMLT
    lev = jnp.arange(K + 1)
    zimp = 1.0 - RMFSOL
    zorcpd = 1.0 / rcpd
    zdp = rg / (paph[1:] - paph[:-1])
    dn = lambda a: jnp.concatenate([a[:1], a[:-1]])   # noqa: E731  a(JK-1)
    nx = lambda a: jnp.concatenate([a[1:], a[-1:]])   # noqa: E731  a(JK+1)
    rng = (lev >= ktdia + 1) & (lev <= K)
    on = rng & ldcum & (lev >= kctop - 1)
    zgq = (pqenh - dn(pqen)) / jnp.where(on, pqsen, 1.0)  # G4: SATUR leaves pqsen 0 above its range
    zgh = rcpd * pten + pgeo
    zgs = (rcpd * (ptenh - dn(pten)) + pgeoh[:K + 1] - dn(pgeo)) / zgh
    zs = rcpd * (zimp * dn(pten) + zgs * pten) + dn(pgeo) + zgs * pgeo
    zq = zimp * dn(pqen) + zgq * pqsen
    zmfus = jnp.where(on, pmfus - pmfu * zs, pmfus)
    zmfuq = jnp.where(on, pmfuq - pmfu * zq, pmfuq)
    dd = on & lddraf & (lev >= kdtop)
    zmfds = jnp.where(dd, pmfds - pmfd * zs, pmfds)
    zmfdq = jnp.where(dd, pmfdq - pmfd * zq, pmfdq)
    zalv = foelhmcu(th, pten, None if sm is None or sm.hard else sm)
    dtdt = zdp * zorcpd * (nx(zmfus) - zmfus + nx(zmfds) - zmfds
                           + (rlmlt * plglac - rlmlt * pdpmel
                              - zalv * (nx(pmful) - pmful - plude - pdmfup)))
    dqdt = zdp * (nx(zmfuq) - zmfuq + nx(zmfdq) - zmfdq + nx(pmful) - pmful - plude - pdmfup)
    dtdt_b = -zdp * zorcpd * (zmfus + zmfds + (rlmlt * pdpmel - zalv * (pmful + pdmfup)))
    dqdt_b = -zdp * (zmfuq + zmfdq + (pmful + pdmfup))
    bot = lev == K
    dtdt = jnp.where(bot, dtdt_b, dtdt)
    dqdt = jnp.where(bot, dqdt_b, dqdt)
    mask, (zr1, zr2) = _implicit(th, K, ktdia, ptsphy, kctop, ldcum, zdp, pmfu + pmfd,
                                 (dtdt, dqdt), (pten, pqen))
    ztsphy = 1.0 / ptsphy
    return dict(ptent=jnp.where(mask, ptent + (zr1 - pten) * ztsphy, ptent),
                ptenq=jnp.where(mask, ptenq + (zr2 - pqen) * ztsphy, ptenq),
                penth=jnp.where(mask, (zr1 - pten) * ztsphy * rcpd,
                                jnp.where(lev >= ktdia, 0.0, penth)))


def icon_cududv(th, K, ktdia, ptsphy, kctop, ldcum, paph, puen, pven, pmfu, pmfd, puu, pud, pvu,
                pvd, ptenu, ptenv):
    """ICON CUDUDV (RMFSOLUV = 1).  Returns dict: ptenu, ptenv."""
    lev = jnp.arange(K + 1)
    zimp = 1.0 - RMFSOL
    zdp = th.RG / (paph[1:] - paph[:-1])
    dn = lambda a: jnp.concatenate([a[:1], a[:-1]])   # noqa: E731
    nx = lambda a: jnp.concatenate([a[1:], a[-1:]])   # noqa: E731
    on = (lev >= ktdia + 1) & (lev <= K) & ldcum
    zmfuu = jnp.where(on, pmfu * (puu - zimp * dn(puen)), 0.0)
    zmfuv = jnp.where(on, pmfu * (pvu - zimp * dn(pven)), 0.0)
    zmfdu = jnp.where(on, pmfd * (pud - zimp * dn(puen)), 0.0)
    zmfdv = jnp.where(on, pmfd * (pvd - zimp * dn(pven)), 0.0)
    bot = lev == K
    dudt = jnp.where(bot, -zdp * (zmfuu + zmfdu), zdp * (nx(zmfuu) - zmfuu + nx(zmfdu) - zmfdu))
    dvdt = jnp.where(bot, -zdp * (zmfuv + zmfdv), zdp * (nx(zmfuv) - zmfuv + nx(zmfdv) - zmfdv))
    mask, (zr1, zr2) = _implicit(None, K, ktdia, ptsphy, kctop, ldcum, zdp, pmfu + pmfd,
                                 (dudt, dvdt), (puen, pven))
    ztsphy = 1.0 / ptsphy
    return dict(ptenu=jnp.where(mask, ptenu + (zr1 - puen) * ztsphy, ptenu),
                ptenv=jnp.where(mask, ptenv + (zr2 - pven) * ztsphy, ptenv))
