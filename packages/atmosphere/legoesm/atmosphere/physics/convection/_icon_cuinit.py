"""ICON Tiedtke-Bechtold updraught initialisation: CUININ and CUBASEN.

Port of ICON 2026.10 (7de853356c) ``src/atm_phy_schemes/mo_cuinit.f90`` in
the configuration ICON's default NWP physics runs it: LPHYLIN = .FALSE.,
itype_parcel_ascent = 1, lgrayzone_deepconv = lvv_shallow_deep = .FALSE.
(non-default static switches raise).  ICON's CUININ/CUBASEN descend from an
older IFS cycle than the OpenIFS 48r1 port in :mod:`._ifs_cuascent` and differ
from it (half-level dry-static-energy smoothing and KLWMIN in CUININ; surface
parcel, 1/z and RH-dependent test-parcel mixing, ocean-only excess carry-over,
virtual-temperature CAPE and no PTENQA term in CUBASEN), so they are separate
functions; the oracle-identical pieces (CUADJTQ, the FOE* functions) are
reused from :mod:`.._ifs_thermo` unchanged (vote D1, bitwise in the
thermo stage).

Layout: ONE column, 1-based padded arrays exactly as the Fortran indexes them
-- full levels ``a[1..K]`` (``a[0]`` unused), half levels ``a[1..K+1]``.
``ktdia`` is static. ``njkt1``/``njkt2`` may be static ICON phy_params or
traced column indices. The latter use static loop bounds and per-column masks.

Differentiability (RULE 5, vote R1-R8).  ``sm`` (an
:class:`.._ifs_smooth.IfsSmooth`, None = exact) selects ICON's exact switches
(``hard``, the oracle form) or the C1 forms of the value switches on traced state:
CUININ's dry-static-energy maxima and half-level humidity clamp; CUBASEN's surface
and ocean parcel-excess bounds, the RH and test-parcel mixing clips, the
condensation increment, the shallow condensate cap, the per-level CAPE increment and
the cloud-base velocity floor.  Windows 0.01 x the 2nd percentile of the switched
operand's distance to its switch point over the ICON oracle fixtures (``_S_*``),
O(1) ratios 0.01 x the threshold.  KNOWN DIFFERENCE, kept hard in both modes: the
level/flag structure -- departure-level search, surface-parcel launch (buoyancy
flux sign), mixed-layer selection, cloud base/top labels, the cloud-depth tests
(LDCUM against RDEPTHS, the deep departure), KLWMIN, the CAPE maximum over
departure levels, the QSAT cap and the exact cloud-base estimate (it only picks a
level).  CUADJTQ/FOE* take their own (IFS-measured) windows (vote R5).

Not ported (dead in ICON 2026.10): CUBASEN's ZUU/ZVU momentum accumulation
(local, never written back), LDSC/KBOTSC (commented out of the interface),
ZDTVTRIG and LL_LDBASE (feed only those).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from legoesm.core.smooth import sqrt_c1

from .._ifs_smooth import IfsSmooth
from .._ifs_thermo import QSAT_CAP, RKAP, cuadjtq, foealfa, foealfcu, foeewm
from ._ifs_cuascent import (
    RLMIN, ZMIXL_DEPTH, ZMIXL_DP, ZWS_EXP, ZWS_FAC, ZWS_SCALE, kget, kset, mixing_fraction,
)

__physics_contract__ = {
    "summary": (
        "ICON TB updraught initialisation: half-level environment with dry-static-energy "
        "smoothing and lowest-omega level (CUININ); departure-level / cloud-base search with "
        "a test parcel and test-parcel CAPE (CUBASEN); one column."
    ),
    "inputs": {"T": "K", "q": "kg kg-1", "p_half": "Pa", "geopotential": "m2 s-2",
               "surface fluxes": "ICON/IFS sign (negative = upward)"},
    "outputs": {"half-level T/q": "K, kg kg-1", "test-parcel T/q/l": "K, kg kg-1",
                "cloud base/top, departure level": "level index", "CAPE": "J kg-1"},
    "sign_convention": "levels top-down, surface = K; fluxes negative upward",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_cuinit.f90 (cuinin, cubasen)",
    "idealized_test": "tests/atmosphere/test_icon_tiedtke_bechtold_oracle.py",
}

# --- mo_cuinit.f90 cubasen fixed numbers (ICON 2026.10) ---
ZWS_SFC0 = 0.001       # :671  surface sigma_w offset [m/s]
ZTEXC_SFC_FRAC = 0.5   # :678  floor of the surface T excess, fraction of texc
ZTEXC_OCEAN_MAX = 3.0  # :702  [K]
ZQEXC_OCEAN_MAX = 2.0e-3  # :704  [kg/kg]
ZMIX_RH0 = 1.3         # :734,:754  RH-dependent mixing offset
ZMIX_OCEAN = 0.3       # :754  ocean test-parcel mixing factor
ZMIX_QS_MIN = 0.2      # :755  floor of the (qs/qs_sfc)**2 factor
ZLU_SHALLOW_MAX = 5.0e-3  # :795  shallow test-parcel condensate cap [kg/kg]
ZLU_DEEP_FAC = 0.5     # :797

# libm hooks (default jnp; the oracle comparison swaps in glibc, vote D7)
_pow = jnp.power

# --- RULE 5 smooth-window widths (IfsSmooth, smooth mode; votes R1-R8): w = 0.01 x
# the 2nd percentile of |x| (x = distance to the switch point) per class over the
# ICON oracle fixtures, measured with switch_scales.measure on the exact run
# (compare_port.py --stage cumastrn --smooth scales); discarded lanes included. ---
_W_REL = 0.01
# _S_*: 2nd percentile of |distance to the switch| over the fixtures, measured
# by switch_scales.measure (compare_port --smooth scales) at pin 4dd0bc1757 (vote R4)
_S_SE = 121.0       # [J/kg] dry static energy
_S_VAP = 2.13e-6      # [kg/kg] vapour / test-parcel humidity excess
_S_TEX = 3.43e-3      # [K] test-parcel temperature excess
_S_COND = 3.13e-7     # [kg/kg] condensate
_S_CAPEL = 7.06e-3    # [J/kg] per-level CAPE increment
_S_KE = 0.423       # [m2 s-2] cloud-base w**2
_W_SE, _W_VAP, _W_TEX, _W_COND, _W_CAPEL, _W_KE = (
    _W_REL * v for v in (_S_SE, _S_VAP, _S_TEX, _S_COND, _S_CAPEL, _S_KE))
_W_ONE = _W_REL                    # O(1) ratios against 1
_W_QSMIN = _W_REL * ZMIX_QS_MIN    # (qs/qs_sfc)**2 against its floor


def _ex(sm):
    """The IfsSmooth for this call (None = exact) and the argument handed to the reused
    _ifs_thermo routines (None when exact: their exact branch is the oracle form)."""
    sm = IfsSmooth(True) if sm is None else sm
    return sm, (None if sm.hard else sm)


def _defaults(itype_parcel_ascent, lgrayzone_deepconv, lvv_shallow_deep):
    if (itype_parcel_ascent, lgrayzone_deepconv, lvv_shallow_deep) != (1, False, False):
        raise ValueError("ICON cubasen port: only itype_parcel_ascent=1, "
                         "lgrayzone_deepconv=lvv_shallow_deep=False are ported")


# ---------------------------------------------------------------------------
# CUININ (mo_cuinit.f90:49-320), LPHYLIN = .FALSE.
# ---------------------------------------------------------------------------
def icon_cuinin(th, K, ktdia, njkt2, pten, pqen, pqsen, puen, pven, pvervel, pgeo, paph, pgeoh,
                sm=None):
    """Returns dict: ptenh, pqenh, pqsenh, klwmin, ptu, pqu, ptd, pqd, puu, pvu,
    pud, pvd, plu, klab.  Levels CUININ does not write (above KTDIA, except
    level 1 of ptenh/pqenh) are 0 -- the oracle pins that initialisation."""
    sm, ts = _ex(sm)
    f = pten.dtype
    lev = jnp.arange(K + 1)
    rcpd = th.RCPD
    zorcpd = 1.0 / rcpd
    up = jnp.concatenate([pten[:1], pten[:-1]])     # PTEN(JK-1)
    gup = jnp.concatenate([pgeo[:1], pgeo[:-1]])
    qup = jnp.concatenate([pqen[:1], pqen[:-1]])
    qsup = jnp.concatenate([pqsen[:1], pqsen[:-1]])
    loop1 = lev >= ktdia + 1
    ptenh = jnp.where(loop1, (sm.max(rcpd * up + gup, rcpd * pten + pgeo, _W_SE)
                              - pgeoh[:K + 1]) * zorcpd, 0.0)
    pqenh = jnp.where(loop1, qup, 0.0)
    pqsenh = jnp.where(loop1, qsup, 0.0)
    adj = loop1 & (lev < K - 1) & (lev >= njkt2)
    # unadjusted levels get a finite pressure so the discarded lane stays finite
    ta, qsa = cuadjtq(th, 3, jnp.where(adj, paph[:K + 1], paph[K]), ptenh, pqsenh, sm=ts)
    ptenh = jnp.where(adj, ta, ptenh)
    pqsenh = jnp.where(adj, qsa, pqsenh)
    pqenh = jnp.where(adj, sm.pos(sm.min(qup, qsup, _W_VAP) + (pqsenh - qsup), _W_VAP), pqenh)
    ptenh = ptenh.at[K].set((rcpd * pten[K] + pgeo[K] - pgeoh[K]) * zorcpd)
    pqenh = pqenh.at[K].set(pqen[K])
    ptenh = ptenh.at[1].set(pten[1])
    pqenh = pqenh.at[1].set(pqen[1])

    # dry static energy non-decreasing downward, sequential (:236-242)
    def smooth(i, t):
        jk = K - 1 - i
        zzs = sm.max(rcpd * t[jk] + pgeoh[jk], rcpd * t[jk + 1] + pgeoh[jk + 1], _W_SE)
        return t.at[jk].set((zzs - pgeoh[jk]) * zorcpd)
    ptenh = jax.lax.fori_loop(0, max(K - 1 - ktdia, 0), smooth, ptenh)

    # KLWMIN: lowest level of the most negative omega below KTDIA+2 (:246-253)
    rng = (lev >= ktdia + 2) & (lev >= 1)
    w = jnp.where(rng, pvervel, jnp.inf)
    wmin = jnp.min(w)
    klwmin = jnp.where(wmin < 0.0, jnp.max(jnp.where(w == wmin, lev, 0)), K)

    ik = jnp.maximum(lev - 1, ktdia)
    out = lev >= ktdia
    puu = jnp.where(out, puen[ik], 0.0)
    pvu = jnp.where(out, pven[ik], 0.0)
    return dict(ptenh=ptenh, pqenh=pqenh, pqsenh=pqsenh, klwmin=klwmin.astype(jnp.int32),
                ptu=jnp.where(out, ptenh, 0.0), pqu=jnp.where(out, pqenh, 0.0),
                ptd=jnp.where(out, ptenh, 0.0), pqd=jnp.where(out, pqenh, 0.0),
                puu=puu, pvu=pvu, pud=puu, pvd=pvu, plu=jnp.zeros(K + 1, f),
                klab=jnp.zeros(K + 1, jnp.int32))


# ---------------------------------------------------------------------------
# CUBASEN (mo_cuinit.f90:323-1215)
# ---------------------------------------------------------------------------
def icon_cubasen(th, K, ktdia, njkt1, njkt2, ptenh, pqenh, pgeoh, paph, pqhfl_sfc, pahfs_sfc,
                 pten, pqen, pqsen, ptu, pqu, plu, klab, *, entrorg, fac_entrorg, entstpc1,
                 entstpc2, rdepths, texc, qexc, mtnmask, ldland, ldlake,
                 itype_parcel_ascent=1, lgrayzone_deepconv=False, lvv_shallow_deep=False, sm=None):
    """Returns dict: ptu, pqu, plu, klab, ldcum, kcbot, kctop (ICTOP0), kdpl,
    pwubase, pcape.  ``ptu..klab`` are CUININ's (INOUT); ``pqhfl_sfc``/
    ``pahfs_sfc`` the surface (KLEV+1) fluxes, the only level CUBASEN reads."""
    _defaults(itype_parcel_ascent, lgrayzone_deepconv, lvv_shallow_deep)
    sm, ts = _ex(sm)
    rg, rcpd, rd, retv = th.RG, th.RCPD, th.RD, th.RETV
    zrg = 1.0 / rg
    zrcpd = 1.0 / rcpd
    f = pten.dtype
    i32 = jnp.int32
    lev = jnp.arange(K + 1)
    zsenh = rcpd * ptenh + pgeoh[:K + 1]
    zqenh = pqenh
    zero = jnp.zeros(K + 1, f)
    ldocean = ~(ldland | ldlake)
    zredfac = 1.0 / (1.0 + mtnmask)
    inner_static = isinstance(njkt2, int)
    jkt2 = max(ktdia, njkt2) if inner_static else ktdia

    st = dict(
        ztu=ptu, zqu=pqu, zlu=plu, ilab=klab, zsuh=zero, zwu2h=zero, zbuoh=zero, zcape=zero,
        ztvu1=zero, ztven1=zero,
        go=jnp.bool_(True), first=jnp.bool_(True), deep=jnp.bool_(False),
        ztex=jnp.zeros((), f), zqex=jnp.zeros((), f),
        idpl=i32(K), icbot=i32(K), ictop=i32(K - 1), lldcum=jnp.bool_(False),
        ptu=ptu, pqu=pqu, plu=plu, klab=klab, ldcum=jnp.bool_(False), kcbot=i32(-1),
        kctop=i32(-1), kdpl=i32(K), pwubase=jnp.zeros((), f),
    )

    def outer(i, st):
        jkk = K - i
        st = dict(st)
        go0 = st["go"]
        st["idpl"] = jnp.where(go0, jkk, st["idpl"])
        st["icbot"] = jnp.where(go0, jkk, st["icbot"])
        st["ictop"] = jnp.where(go0, K - 1, st["ictop"])
        st["lldcum"] = jnp.where(go0, False, st["lldcum"])
        st["deep"] = jnp.where(go0, False, st["deep"])
        surf = jkk == K
        # --- surface departure (JKK == KLEV), :667-692
        zrho = paph[K + 1] / (rd * (pten[K] * (1.0 + retv * pqen[K])))
        zkhvfl = (pahfs_sfc * zrcpd + retv * pten[K] * pqhfl_sfc) / zrho
        zws0 = ZWS_SFC0 - ZWS_FAC * RKAP * zkhvfl * (pgeoh[K] - pgeoh[K + 1]) / pten[K]
        unst = zkhvfl < 0.0
        zws = ZWS_SCALE * _pow(jnp.where(unst, zws0, 1.0), ZWS_EXP)
        ztex = sm.max(-ZWS_FAC * pahfs_sfc / (zrho * zws * rcpd), ZTEXC_SFC_FRAC * texc, _W_TEX) * zredfac
        zqex = sm.pos(-ZWS_FAC * pqhfl_sfc / (zrho * zws), _W_VAP) * zredfac
        s_qu = zqenh[K] + zqex
        s_suh = zsenh[K] + rcpd * ztex
        s_tu = (zsenh[K] - pgeoh[K]) * zrcpd + ztex
        s_wu2 = zws ** 2
        # --- elevated departure (JKK < KLEV), :694-743
        ztexc = texc * zredfac
        zqexc = qexc * kget(pqenh, jkk) * zredfac
        oc = (jkk == K - 1) & ldocean
        ztexc = jnp.where(oc, sm.min(sm.max(ztexc, st["ztex"], _W_TEX), ZTEXC_OCEAN_MAX, _W_TEX), ztexc)
        zqexc = jnp.where(oc, sm.min(sm.max(zqexc, st["zqex"], _W_VAP), ZQEXC_OCEAN_MAX, _W_VAP), zqexc)
        e_qu = kget(zqenh, jkk) + zqexc
        e_suh = kget(zsenh, jkk) + rcpd * ztexc
        e_tu = (kget(zsenh, jkk) - kget(pgeoh, jkk)) * zrcpd + ztexc
        mixl = paph[K + 1] - kget(paph, jkk - 1) < ZMIXL_DP
        zw1 = jnp.zeros((), f)
        sq = jnp.zeros((), f)
        ss = jnp.zeros((), f)
        for d in (1, 0, -1):                               # JK = JKK+1, JKK, JKK-1
            jkm = jkk + d
            take = zw1 < ZMIXL_DEPTH
            zw2 = kget(paph, jkm) - kget(paph, jkm - 1)
            zw1 = jnp.where(take, zw1 + zw2, zw1)
            sq = jnp.where(take, sq + kget(zqenh, jkm) * zw2, sq)
            ss = jnp.where(take, ss + kget(zsenh, jkm) * zw2, ss)
        zw1s = jnp.where(mixl, zw1, 1.0)
        m_qu = sq / zw1s + zqexc
        m_suh = ss / zw1s + rcpd * ztexc
        m_tu = (m_suh - kget(pgeoh, jkk)) * zrcpd + ztexc
        e_qu = jnp.where(mixl, m_qu, e_qu)
        e_suh = jnp.where(mixl, m_suh, e_suh)
        e_tu = jnp.where(mixl, m_tu, e_tu)
        setp = go0 & (unst | ~surf)
        qu0 = jnp.where(surf, s_qu, e_qu)
        suh0 = jnp.where(surf, s_suh, e_suh)
        tu0 = jnp.where(surf, s_tu, e_tu)
        wu20 = jnp.where(surf, s_wu2, 1.0)
        ztvenh = (1.0 + retv * kget(zqenh, jkk)) * (kget(zsenh, jkk) - kget(pgeoh, jkk)) * zrcpd
        ztvuh = (1.0 + retv * qu0) * tu0
        buo0 = (ztvuh - ztvenh) * rg / ztvenh
        st["ilab"] = kset(st["ilab"], jkk, 1, setp)
        st["zqu"] = kset(st["zqu"], jkk, qu0, setp)
        st["zsuh"] = kset(st["zsuh"], jkk, suh0, setp)
        st["ztu"] = kset(st["ztu"], jkk, tu0, setp)
        st["zlu"] = kset(st["zlu"], jkk, 0.0, setp)
        st["zwu2h"] = kset(st["zwu2h"], jkk, wu20, setp)
        st["zbuoh"] = kset(st["zbuoh"], jkk, buo0, setp)
        st["ztex"] = jnp.where(go0 & surf, jnp.where(unst, ztex, 0.0), st["ztex"])
        st["zqex"] = jnp.where(go0 & surf, jnp.where(unst, zqex, 0.0), st["zqex"])
        st["go"] = jnp.where(go0 & surf & ~unst, False, st["go"])

        # ascent JK = JKK-1 .. MAX(KTDIA, NJKT2), :745-856
        def inner(i2, s):
            jk = K - 1 - i2
            s = dict(s)
            on = s["go"] & (jk <= jkk - 1)
            if not inner_static:
                on = on & (jk >= njkt2)
            zdz = (kget(pgeoh, jk) - kget(pgeoh, jk + 1)) * zrg
            zqf = (kget(pqenh, jk + 1) + kget(pqenh, jk)) * 0.5
            zsf = (kget(zsenh, jk + 1) + kget(zsenh, jk)) * 0.5
            qu1 = kget(s["zqu"], jk + 1)
            suh1 = kget(s["zsuh"], jk + 1)
            rh = sm.min(1.0, kget(pqen, jk) / kget(pqsen, jk), _W_ONE)
            # shallow (JKK == KLEV): 1/z mixing, :748-760
            zeps = entstpc1 / ((kget(pgeoh, jk) - pgeoh[K + 1]) * zrg) + entstpc2
            mix_s = (ZMIX_RH0 - rh) * zdz * zeps
            ztmp = 1.0 / (1.0 + mix_s)
            qu_s = (qu1 * (1.0 - mix_s) + 2.0 * mix_s * zqf) * ztmp
            suh_s = (suh1 * (1.0 - mix_s) + 2.0 * mix_s * zsf) * ztmp
            # deep (itype_parcel_ascent = 1), :766-774
            mix_d = (jnp.where(ldocean, ZMIX_OCEAN, ZMIX_RH0 - rh) * entrorg * fac_entrorg * zdz
                     * sm.max(ZMIX_QS_MIN, sm.min(1.0, (kget(pqsen, jk) / pqsen[K]) ** 2, _W_ONE),
                              _W_QSMIN))
            mix_d = mixing_fraction(sm, mix_d)
            qu_d = qu1 * (1.0 - mix_d) + zqf * mix_d
            suh_d = suh1 * (1.0 - mix_d) + zsf * mix_d
            zmix = jnp.where(surf, mix_s, mix_d)
            qu = jnp.where(surf, qu_s, qu_d)
            suh = jnp.where(surf, suh_s, suh_d)
            zqold = qu
            tu = (suh - kget(pgeoh, jk)) * zrcpd
            # non-ascending lanes: evaluated on the environment (value-identical)
            tu = jnp.where(on, tu, kget(ptenh, jk))
            qu = jnp.where(on, qu, kget(pqenh, jk))
            tu, qu = cuadjtq(th, 1, kget(paph, jk), tu, qu, on, sm=ts)
            zdq = sm.pos(zqold - qu, _W_COND)
            lu = kget(s["zlu"], jk + 1) + zdq
            zlglac = zdq * ((1.0 - foealfcu(th, tu, ts)) - (1.0 - foealfcu(th, kget(s["ztu"], jk + 1), ts)))
            lu = jnp.where(surf, sm.min(lu, ZLU_SHALLOW_MAX, _W_COND), ZLU_DEEP_FAC * lu)
            suh = rcpd * (tu + th.RALFDCP * zlglac) + kget(pgeoh, jk)
            ztvuh = (1.0 + retv * qu - lu) * tu + th.RALFDCP * zlglac
            ztvenh = (1.0 + retv * kget(zqenh, jk)) * (kget(zsenh, jk) - kget(pgeoh, jk)) * zrcpd
            buoh = (ztvuh - ztvenh) * rg / ztvenh
            zbuof = (buoh + kget(s["zbuoh"], jk + 1)) * 0.5
            ztmp = 1.0 / (1.0 + 2.0 * zmix)
            wu2 = (kget(s["zwu2h"], jk + 1) * (1.0 - 2.0 * zmix) + 2.0 * zbuof * zdz) * ztmp
            # test-parcel CAPE from virtual temperatures (:820-833); ZTVU1/ZTVEN1(JK)
            # hold the previous departure level's values except at JK = JKK-1
            ztvu2 = tu * (1.0 + retv * qu)
            ztven2 = kget(ptenh, jk) * (1.0 + retv * kget(pqenh, jk))
            first_lev = jk + 1 == jkk
            ztvu1 = jnp.where(first_lev, ztvu2, kget(s["ztvu1"], jk))
            ztven1 = jnp.where(first_lev, ztven2, kget(s["ztven1"], jk))
            zb = (ztvu2 + ztvu1 - ztven1 - ztven2) / ztven2
            zb = zb * zdz * rg
            zbp = sm.max(0.0, zb, _W_CAPEL) if sm.hard else sm.pos(zb, _W_CAPEL)  # MAX(0, ZBUOF)
            s["zcape"] = kset(s["zcape"], jkk, kget(s["zcape"], jkk) + zbp, on)
            s["ztvu1"] = kset(s["ztvu1"], jk, ztvu2, on)
            s["ztven1"] = kset(s["ztven1"], jk, ztven2, on)
            # exact cloud base, :834-866
            ik = jk + 1
            tuk = kget(s["ztu"], ik)
            pk = kget(paph, ik)
            zqsu = foeewm(th, tuk) / pk
            zqsu = jnp.minimum(QSAT_CAP, zqsu)
            zcor = 1.0 / (1.0 - retv * zqsu)
            zqsu = zqsu * zcor
            zdqb = jnp.minimum(0.0, kget(s["zqu"], ik) - zqsu)
            zalfaw = foealfa(th, tuk)
            zfacw = th.R5LES / ((tuk - th.R4LES) ** 2)
            zfaci = th.R5IES / ((tuk - th.R4IES) ** 2)
            zfac = zalfaw * zfacw + (1.0 - zalfaw) * zfaci
            zesdp = foeewm(th, tuk) / pk
            zcor = 1.0 / (1.0 - retv * zesdp)
            zdqsdt = zfac * zcor * zqsu
            zdtdp = rd * tuk / (rcpd * pk)
            zdp = zdqb / (zdqsdt * zdtdp)
            zcbase = pk + zdp
            ztop = zcbase - kget(paph, jk)
            zbot = kget(paph, jk + 1) - zcbase
            cb = on & (lu > 0.0) & (kget(s["ilab"], jk + 1) == 1)
            c1 = cb & (ztop > zbot) & (kget(s["zwu2h"], jk + 1) > 0.0)
            c2 = cb & ~c1 & (ztop <= zbot) & (wu2 > 0.0)
            jkb = jnp.minimum(K - 1, jk + 1)
            s["zqu"] = kset(s["zqu"], jk, qu, on)
            s["zsuh"] = kset(s["zsuh"], jk, suh, on)
            s["ztu"] = kset(s["ztu"], jk, tu, on)
            s["zlu"] = kset(s["zlu"], jk, lu, on)
            s["zbuoh"] = kset(s["zbuoh"], jk, buoh, on)
            s["zwu2h"] = kset(s["zwu2h"], jk, wu2, on)
            s["ilab"] = kset(s["ilab"], jkb, 2, c1)
            s["ilab"] = kset(s["ilab"], jk, 2, c1 | c2)
            s["icbot"] = jnp.where(c1, jkb, jnp.where(c2, jk, s["icbot"]))
            s["zlu"] = kset(s["zlu"], jk + 1, RLMIN, c1)
            stop = on & (wu2 < 0.0)
            hasl = kget(s["zlu"], jk + 1) > 0.0
            s["ictop"] = jnp.where(stop & hasl, jk, s["ictop"])
            s["lldcum"] = jnp.where(stop, hasl, s["lldcum"])
            s["go"] = jnp.where(stop, False, s["go"])
            s["ilab"] = kset(s["ilab"], jk, jnp.where(lu > 0.0, 2, 1), on & ~stop)
            return s

        st = jax.lax.fori_loop(0, max(K - jkt2, 0), inner, st)

        jkt, jkb = st["ictop"], st["icbot"]
        dp_cloud = kget(paph, jkb) - kget(paph, jkt)
        # surface departure bookkeeping, :868-916
        lldcum = st["lldcum"] & ~(dp_cloud > rdepths)
        if sm.hard:
            w2 = sm.pos(kget(st["zwu2h"], jkb), _W_KE)
            wub = jnp.where(w2 > 0.0, jnp.sqrt(jnp.where(w2 > 0.0, w2, 1.0)), w2)  # vote H8
        else:   # sqrt of a C1 positive part is only C0 at its lower join: C1 sqrt of the raw
            wub = sqrt_c1(kget(st["zwu2h"], jkb), _W_KE)
        cp = surf & (lev >= jkt) & (lev >= ktdia)
        for nm, src in (("klab", "ilab"), ("ptu", "ztu"), ("pqu", "zqu"), ("plu", "zlu")):
            st[nm] = jnp.where(cp, st[src], st[nm])
        st["kcbot"] = jnp.where(surf, jnp.where(lldcum, jkb, -1), st["kcbot"])
        st["kctop"] = jnp.where(surf, jnp.where(lldcum, jkt, -1), st["kctop"])
        st["kdpl"] = jnp.where(surf, jnp.where(lldcum, st["idpl"], K - 1), st["kdpl"])
        st["ldcum"] = jnp.where(surf, lldcum, st["ldcum"])
        st["pwubase"] = jnp.where(surf, jnp.where(lldcum, wub, 0.0), st["pwubase"])
        st["lldcum"] = jnp.where(surf, lldcum, st["lldcum"])
        st["go"] = jnp.where(surf, True, st["go"])
        # deep departure selection, :918-968
        el = ~surf
        deep = jnp.where(el & ~st["deep"], dp_cloud >= rdepths, st["deep"])
        reset = el & deep & st["first"]
        inc = (lev <= st["idpl"]) & (lev >= jkt)
        rl = reset & (lev >= ktdia)
        st["klab"] = jnp.where(rl, jnp.where(lev < jkt, 0, jnp.where(inc, st["ilab"], 1)), st["klab"])
        st["ptu"] = jnp.where(rl, jnp.where(inc, st["ztu"], ptenh), st["ptu"])
        st["pqu"] = jnp.where(rl, jnp.where(inc, st["zqu"], pqenh), st["pqu"])
        st["plu"] = jnp.where(rl, jnp.where(inc, st["zlu"], 0.0), st["plu"])
        st["kdpl"] = jnp.where(reset, st["idpl"], st["kdpl"])
        st["kctop"] = jnp.where(reset, jkt, st["kctop"])
        st["kcbot"] = jnp.where(reset, jkb, st["kcbot"])
        st["ldcum"] = jnp.where(reset, st["lldcum"], st["ldcum"])
        st["pwubase"] = jnp.where(reset, wub, st["pwubase"])
        st["first"] = jnp.where(reset, False, st["first"])
        st["go"] = jnp.where(el, ~deep, st["go"])
        st["deep"] = jnp.where(el, deep, st["deep"])
        return st

    if isinstance(njkt1, int):
        st = jax.lax.fori_loop(0, K + 1 - max(ktdia, njkt1), outer, st)
    else:
        def masked_outer(i, state):
            return jax.lax.cond(K - i >= njkt1, lambda s: outer(i, s), lambda s: s, state)

        st = jax.lax.fori_loop(0, K + 1 - ktdia, masked_outer, st)
    pcape = jnp.maximum(0.0, jnp.max(jnp.where(lev >= ktdia, st["zcape"], 0.0)))
    return dict(ptu=st["ptu"], pqu=st["pqu"], plu=st["plu"], klab=st["klab"],
                ldcum=st["ldcum"], kcbot=st["kcbot"], kctop=st["kctop"], kdpl=st["kdpl"],
                pwubase=st["pwubase"], pcape=pcape)
