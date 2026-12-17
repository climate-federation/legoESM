"""ICON Tiedtke-Bechtold updraught ascent: CUASCN.

Port of ICON 2026.10 (7de853356c) ``src/atm_phy_schemes/mo_cuascn.f90::cuascn`` in
ICON's default configuration: LPHYLIN = .FALSE., lmfglac = .TRUE., lstochdetr =
.FALSE. (PARAMETER), icpl_aero_conv = 0 with ltuning_kessler = .TRUE. (PARAMETER),
lgrayzone_deepconv = .FALSE. (non-default static switches raise).  ICON's CUASCN is
an older IFS cycle than :func:`._ifs_cuascent.cuascn` (no CUBASMCN/CUENTR calls, the
mid-level initiation and organised entrainment inline, RH-shaped detrainment), so it
is a separate function; CUADJTQ and FOEALFCU are reused from :mod:`.._ifs_thermo`.

Layout as :mod:`._icon_cuinit`: one column, 1-based padded arrays (full levels
``a[1..K]``, half levels ``a[1..K+1]``), ``ktdia`` static.  Hard form only.

Column coupling: on CPU the source enters a level's ascent block once ANY column of
the NPROMA block has had KLAB(JK+1) > 0 (LLO3); under _OPENACC the block is always
entered.  Inside, all work is gated per column except the reset of PTU/PQU/PLU below
the departure level (JK > KDPL), which then hits every column.  The port takes the
block as always entered (ICON GPU semantics; equal to CPU at every level at or
above the lowest level where any column of the block has had KLAB(JK+1) > 0; vote V1
in RULES.md).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .. import _ifs_thermo as T
from .._ifs_thermo import cuadjtq, foealfcu
from ._ifs_cuascent import RLMIN, kget, kset

__physics_contract__ = {
    "summary": (
        "ICON TB entraining/detraining updraught: mass flux, in-cloud T/q/l, "
        "mid-level initiation, kinetic energy, in-plume precipitation and rain fall-out "
        "(CUASCN); one column."
    ),
    "inputs": {"T": "K", "q": "kg kg-1", "p_full": "Pa", "p_half": "Pa",
               "geopotential": "m2 s-2", "omega": "Pa s-1"},
    "outputs": {"updraught T/q/l": "K, kg kg-1", "mass flux": "kg m-2 s-1",
                "detrainment, precipitation fluxes": "kg m-2 s-1"},
    "sign_convention": "mass fluxes positive upward; levels top-down, surface = K",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_cuascn.f90 (cuascn)",
    "idealized_test": "tests/atmosphere/test_icon_tiedtke_bechtold_oracle.py",
}

# --- mo_cuascn.f90 cuascn fixed numbers (ICON 2026.10) ---
ZKCTOP0_P = 4.0e4        # :524  first-guess cloud-top pressure [Pa]
ZDRAIN_LAND = 1.0e4      # :571  min. cloud depth for precipitation over land [Pa]
ZDNOPRC_LAND = 2.25e-4   # :572  autoconversion threshold over land [kg/kg]
ZDRAIN_SEA = 0.4e4       # :574
ZDNOPRC_SEA = 1.0e-4     # :575
ZMID_GEO_MIN = 5000.0    # :608  mid-level initiation height window [m2 s-2]
ZMID_GEO_MAX = 1.0e5     # :608
ZMID_RH = 0.80           # :609
ZDETR_MAX = 0.75         # :677
ZOENTR_MAX = 0.4         # :682,:922
ZDETR_RH = 1.6           # :697
ZDETR_C = 0.9            # :698
ZTU_MIN = 100.0          # :724
ZTU_MAX = 400.0          # :725
ZBUO_MID = -0.5          # :803
ZKE_FLOOR = 1.0e-10      # :893
ZKEDKE_FLOOR = 1.0e-30   # :894
ZBUO_ORG = -0.2          # :916
ZBUO_TOP = -2.0          # :934
ZLAPSE_TOP = -3.0e-3     # :935  [K/m]
ZWU_MAX = 15.0           # :970,:1022
ZKE_PRC_MIN = 0.1        # :970,:1022
ZPRC_W = 0.75            # :971
Z_CLDMAX = 5.0e-3        # :340
Z_CWIFRAC = 0.5          # :341
Z_CPRC2 = 0.5            # :342
Z_CWDRAG = (3.0 / 8.0) * 0.506 / 0.2   # :343
ZFACBUO = 0.5 / (1.0 + 0.5)            # :336
ZVW_COEF = 21.18         # :1015
ZVW_EXP = 0.2            # :1015
ZPWMEAN_MIN = 1.0e-2     # :1050
ZGLAC = 0.5              # :345  lmfglac = .TRUE.


def icon_cuascn(th, K, ktdia, ptsphy, p, ptenh, pqenh, pten, pqen, pqsen, plitot, pgeo,
                pgeoh, pap, paph, pvervel, pwubase, ldland, ldlake, ldcum, ktype, klab,
                ptu, pqu, plu, pmfub, pcape, kcbot, kctop0, kdpl, fac_entrorg,
                *, lgrayzone_deepconv=False):
    """``p``: ICON phy_params/yoecumf values (mfcfl, entrorg, detrpen, rprcon, lmfmid,
    rmflic, rmflia, rmfcmin, rmfcmax, entshalp, rdetrain, rentrain, capethresh).
    Returns dict of the INOUT/OUT arguments: ptenh, pqenh, ldcum, ktype, klab, ptu,
    pqu, plu, plrain, pmfu, pmfub, plglac, pmfus, pmfuq, pmful, plude, pdmfup, pdmfen,
    kcbot, kctop, kctop0, pmfude_rate, pkineu, pwmean."""
    if lgrayzone_deepconv:
        raise ValueError("ICON cuascn port: lgrayzone_deepconv=True is not ported")
    rg, rcpd, retv = th.RG, th.RCPD, th.RETV
    f = pten.dtype
    lev = jnp.arange(K + 1)
    zero = jnp.zeros(K + 1, f)
    zcons2 = p["mfcfl"] / (rg * ptsphy)
    zrg = 1.0 / rg
    zprcdgw = p["rprcon"] / rg
    rmfcmin = p["rmfcmin"]
    land = ldland | ldlake

    # --- initialisation, :352-470
    kcbot = jnp.where(ldcum, kcbot, -1)
    pmfub = jnp.where(ldcum, pmfub, 0.0)
    pqu = jnp.where(ldcum, pqu, pqu.at[K].set(0.0))
    ktype = jnp.where(ldcum, ktype, 0)
    llklab = ~ldcum | (ktype == 3)
    rng = lev >= ktdia
    plu = jnp.where(rng & (lev != kcbot), 0.0, plu)
    klab = jnp.where(rng & llklab, 0, klab)
    top = rng & ~ldcum & (paph[:K + 1] < ZKCTOP0_P)
    kctop0 = jnp.where(jnp.any(top), jnp.maximum(jnp.max(jnp.where(top, lev, 0)), 2), kctop0)
    ldcum = ldcum & (ktype != 3)
    zcapethresh = p["capethresh"] / jnp.maximum(1.0, jnp.sqrt(fac_entrorg))
    hi = pcape > zcapethresh
    zentrorg = jnp.where(hi,  # G4: finite pcape in the discarded lane
                         p["entrorg"] * jnp.maximum(0.5, fac_entrorg * (zcapethresh / jnp.where(hi, pcape, 1.0)) ** 2),
                         p["entrorg"] * fac_entrorg)
    zdrain = jnp.where(land, ZDRAIN_LAND, ZDRAIN_SEA)
    zdnoprc = jnp.where(land, ZDNOPRC_LAND, ZDNOPRC_SEA)
    kctop = kcbot
    ikb = kcbot
    pkineu = kset(zero, ikb, 0.5 * pwubase ** 2, ldcum)
    pmfu = kset(zero, ikb, pmfub, ldcum)
    pmfus = kset(zero, ikb, pmfub * (rcpd * kget(ptu, ikb) + kget(pgeoh, ikb)), ldcum)
    pmfuq = kset(zero, ikb, pmfub * kget(pqu, ikb), ldcum)
    pmful = kset(zero, ikb, pmfub * kget(plu, ikb), ldcum)

    st = dict(ptenh=ptenh, pqenh=pqenh, ldcum=ldcum, ktype=ktype, klab=klab, ptu=ptu, pqu=pqu,
              plu=plu, plrain=zero, pmfu=pmfu, pmfub=pmfub, plglac=zero, pmfus=pmfus,
              pmfuq=pmfuq, pmful=pmful, plude=zero, pdmfup=zero, pdmfen=zero, kcbot=kcbot,
              kctop=kctop, pmfude_rate=zero, pkineu=pkineu, zbuo=zero,
              pwmean=jnp.zeros((), f), zdpmean=jnp.zeros((), f), zoentr=jnp.zeros((), f),
              zluold=jnp.zeros((), f), zpbase=jnp.zeros((), f), zptop0=jnp.zeros((), f))

    def level(i, s):
        jk = K - 1 - i
        s = dict(s)
        g = lambda nm, k: kget(s[nm], k)  # noqa: E731
        # mid-level initiation at JK+1, :603-627
        mid = (~s["ldcum"] & (g("klab", jk + 1) == 0) & p["lmfmid"]
               & (kget(pgeo, jk) > ZMID_GEO_MIN) & (kget(pgeo, jk) < ZMID_GEO_MAX)
               & (kget(pqen, jk) > ZMID_RH * kget(pqsen, jk)))
        tu_m = (rcpd * kget(pten, jk) + kget(pgeo, jk) - kget(pgeoh, jk + 1)) / rcpd
        zzzmb = jnp.minimum(jnp.maximum(rmfcmin, -kget(pvervel, jk) / rg), p["rmfcmax"])
        s["ptu"] = kset(s["ptu"], jk + 1, tu_m, mid)
        s["pqu"] = kset(s["pqu"], jk + 1, kget(pqen, jk), mid)
        s["plu"] = kset(s["plu"], jk + 1, 0.0, mid)
        s["pmfub"] = jnp.where(mid, zzzmb, s["pmfub"])
        s["pmfu"] = kset(s["pmfu"], jk + 1, zzzmb, mid)
        s["pmfus"] = kset(s["pmfus"], jk + 1, zzzmb * (rcpd * tu_m + kget(pgeoh, jk + 1)), mid)
        s["pmfuq"] = kset(s["pmfuq"], jk + 1, zzzmb * kget(pqen, jk), mid)
        s["pmful"] = kset(s["pmful"], jk + 1, 0.0, mid)
        s["pdmfup"] = kset(s["pdmfup"], jk + 1, 0.0, mid)
        s["plrain"] = kset(s["plrain"], jk + 1, 0.0, mid)
        s["kcbot"] = jnp.where(mid, jk, s["kcbot"])
        s["klab"] = kset(s["klab"], jk + 1, 1, mid)
        s["ktype"] = jnp.where(mid, 3, s["ktype"])
        # flags, :629-655
        kl1 = g("klab", jk + 1)
        s["klab"] = kset(s["klab"], jk, 0, kl1 == 0)
        llflag = (s["ldcum"] & (kl1 == 2)) | ((s["ktype"] == 3) & (kl1 == 1))
        zph = kget(paph, jk)
        capm = (s["ktype"] == 3) & (jk == s["kcbot"])
        zmfmax = (kget(paph, jk) - kget(paph, jk - 1)) * zcons2 * p["rmflic"] + p["rmflia"]
        capm = capm & (s["pmfub"] > zmfmax)
        zfac = zmfmax / jnp.where(capm, s["pmfub"], 1.0)
        for nm in ("pmfu", "pmfus", "pmfuq"):
            s[nm] = kset(s[nm], jk + 1, g(nm, jk + 1) * zfac, capm)
        s["pmfub"] = jnp.where(capm, zmfmax, s["pmfub"])
        llo3 = True   # LLO3 block always entered (vote V1)
        # turbulent entrainment/detrainment, :657-672
        ik = jnp.maximum(1, s["kcbot"])
        upd = llo3 & s["ldcum"]
        s["zpbase"] = jnp.where(upd, kget(paph, ik), s["zpbase"])
        s["zptop0"] = jnp.where(upd, kget(paph, kctop0), s["zptop0"])
        zdz = (kget(pgeoh, jk) - kget(pgeoh, jk + 1)) * zrg
        zmf = g("pmfu", jk + 1) * zdz
        below = upd & (jk < s["kcbot"])
        zdmfen = jnp.where(below, 0.0 * zmf, 0.0)
        zdmfde = jnp.where(below, p["detrpen"] * zmf, 0.0)
        # organised entrainment/detrainment and the mixed plume, :674-743
        on = llo3 & llflag
        mfu1 = g("pmfu", jk + 1)
        zdmfde = jnp.minimum(zdmfde, ZDETR_MAX * mfu1)
        # G4: finite denominators in discarded lanes (SATUR leaves pqsen 0 above its range)
        rh = jnp.minimum(1.0, kget(pqen, jk) / jnp.where(on, kget(pqsen, jk), 1.0))
        zo = -zentrorg * (rh - 1.0) * (kget(pgeoh, jk) - kget(pgeoh, jk + 1)) * zrg
        zo = jnp.minimum(ZOENTR_MAX, zo) * mfu1
        zoentr = jnp.where(on & (jk == s["kcbot"]), zo, s["zoentr"])
        bel = jk < s["kcbot"]
        zmfmax2 = zmfmax * jnp.where(s["ktype"] == 2, 0.5, 1.0)
        zxs = jnp.maximum(mfu1 - zmfmax2, 0.0)
        s["pwmean"] = jnp.where(on & bel, s["pwmean"] + g("pkineu", jk + 1)
                                * (kget(pap, jk + 1) - kget(pap, jk)), s["pwmean"])
        s["zdpmean"] = jnp.where(on & bel, s["zdpmean"] + kget(pap, jk + 1) - kget(pap, jk),
                                 s["zdpmean"])
        en = zoentr
        de = zdmfde
        sh = s["ktype"] >= 2
        en = jnp.where(sh, p["entshalp"] * en, en)
        de = jnp.where(sh, en, de)
        zc = ZDETR_RH - rh
        de = de * jnp.maximum(ZDETR_C * zc, zc ** 4)
        zmftest = mfu1 + en - de
        zchange = jnp.maximum(zmftest - zmfmax2, 0.0)
        zxe = jnp.maximum(zchange - zxs, 0.0)
        en = en - zxe
        zchange = zchange - zxe
        de = de + zchange
        zdmfen = jnp.where(on & bel, en, zdmfen)
        zdmfde = jnp.where(on & bel, de, zdmfde)
        mfu = mfu1 + zdmfen - zdmfde
        zqeen = g("pqenh", jk + 1) * zdmfen
        zseen = (rcpd * g("ptenh", jk + 1) + kget(pgeoh, jk + 1)) * zdmfen
        zleen = jnp.where(kget(plitot, jk) > RLMIN, kget(plitot, jk) * zdmfen, 0.0)
        zscde = (rcpd * g("ptu", jk + 1) + kget(pgeoh, jk + 1)) * zdmfde
        zqude = g("pqu", jk + 1) * zdmfde
        lude = g("plu", jk + 1) * zdmfde
        zmfusk = g("pmfus", jk + 1) + zseen - zscde
        zmfuqk = g("pmfuq", jk + 1) + zqeen - zqude
        zmfulk = g("pmful", jk + 1) + zleen - lude
        rmf = 1.0 / jnp.maximum(rmfcmin, mfu)
        lu = zmfulk * rmf
        qu = zmfuqk * rmf
        tu = (zmfusk * rmf - kget(pgeoh, jk)) / rcpd
        tu = jnp.minimum(ZTU_MAX, jnp.maximum(ZTU_MIN, tu))
        lrain = g("plrain", jk + 1) * (mfu1 - zdmfde) * rmf
        s["pdmfen"] = kset(s["pdmfen"], jk, zdmfen - zdmfde, on)
        s["pmfu"] = kset(s["pmfu"], jk, mfu, on)
        s["plude"] = kset(s["plude"], jk, lude, on)
        s["plu"] = kset(s["plu"], jk, lu, on)
        s["pqu"] = kset(s["pqu"], jk, qu, on)
        s["ptu"] = kset(s["ptu"], jk, tu, on)
        s["plrain"] = kset(s["plrain"], jk, lrain, on)
        s["zoentr"] = zoentr
        zqold = jnp.where(on, qu, 0.0)
        s["zluold"] = jnp.where(on, lu, s["zluold"])
        # below the departure level, :745-752
        dpl = llo3 & (jk > kdpl)
        s["ptu"] = kset(s["ptu"], jk, kget(s["ptenh"], jk), dpl)
        s["pqu"] = kset(s["pqu"], jk, kget(s["pqenh"], jk), dpl)
        s["plu"] = kset(s["plu"], jk, 0.0, dpl)
        s["zluold"] = jnp.where(dpl, 0.0, s["zluold"])
        # condensation, :754-758
        ta, qa = cuadjtq(th, 1, zph, g("ptu", jk), g("pqu", jk), on)
        s["ptu"] = kset(s["ptu"], jk, ta, on)
        s["pqu"] = kset(s["pqu"], jk, qa, on)
        cond = on & (qa != zqold)
        # freezing in the updraught, :772-784
        tu = g("ptu", jk)
        zlg = g("plu", jk) * ((1.0 - foealfcu(th, tu)) - (1.0 - foealfcu(th, g("ptu", jk + 1))))
        sgn = jnp.where(jnp.signbit(th.RTT - kget(pten, jk)), -0.5, 0.5)
        zlg = zlg + (foealfcu(th, kget(pten, jk)) * g("pdmfup", jk + 1)
                     / jnp.maximum(rmfcmin, mfu1) * (0.5 + sgn) * ZGLAC)
        s["plglac"] = kset(s["plglac"], jk, zlg, cond)
        tu = jnp.where(cond, tu + th.RALFDCP * zlg, tu)
        s["ptu"] = kset(s["ptu"], jk, tu, cond)
        # buoyancy, kinetic energy, organised entrainment, cloud top, :786-944
        s["klab"] = kset(s["klab"], jk, 2, cond)
        lu = g("plu", jk) + zqold - qa
        s["plu"] = kset(s["plu"], jk, lu, cond)
        zbc = tu * (1.0 + retv * qa - g("plu", jk + 1) - g("plrain", jk + 1))
        zbe = g("ptenh", jk) * (1.0 + retv * g("pqenh", jk))
        zbuo = zbc - zbe
        m3 = cond & (s["ktype"] == 3) & (kl1 == 1)
        b3 = zbuo > ZBUO_MID
        s["ldcum"] = jnp.where(m3 & b3, True, s["ldcum"])
        s["kctop"] = jnp.where(m3 & b3, jk, s["kctop"])
        s["pkineu"] = kset(s["pkineu"], jk, 0.5, m3 & b3)
        k3 = m3 & ~b3
        s["klab"] = kset(s["klab"], jk, 0, k3)
        s["pmfu"] = kset(s["pmfu"], jk, 0.0, k3)
        s["plude"] = kset(s["plude"], jk, 0.0, k3)
        s["plu"] = kset(s["plu"], jk, 0.0, k3)
        inc = cond & (kl1 == 2)
        neg = zbuo < 0.0
        th_new = 0.5 * (kget(pten, jk) + kget(pten, jk - 1))
        qh_new = 0.5 * (kget(pqen, jk) + kget(pqen, jk - 1))
        s["ptenh"] = kset(s["ptenh"], jk, th_new, inc & neg)
        s["pqenh"] = kset(s["pqenh"], jk, qh_new, inc & neg)
        zbuo = jnp.where(inc & neg, zbc - th_new * (1.0 + retv * qh_new), zbuo)
        s["zbuo"] = kset(s["zbuo"], jk, zbuo, cond)
        teh, qeh = g("ptenh", jk), g("pqenh", jk)
        zbuoc = (zbuo / jnp.where(inc, teh * (1.0 + retv * qeh), 1.0)
                 + g("zbuo", jk + 1)
                 / jnp.where(inc, g("ptenh", jk + 1) * (1.0 + retv * g("pqenh", jk + 1)), 1.0)) * 0.5
        zdkbuo = (kget(pgeoh, jk) - kget(pgeoh, jk + 1)) * ZFACBUO * zbuoc
        zdken = jnp.minimum(1.0, (1.0 + Z_CWDRAG) * jnp.where(zdmfen > 0.0, zdmfen, zdmfde)
                            / jnp.maximum(rmfcmin, mfu1))
        ke = (g("pkineu", jk + 1) * (1.0 - zdken) + zdkbuo) / (1.0 + zdken)
        neg = zbuo < 0.0
        zkedke = ke / jnp.maximum(ZKE_FLOOR, g("pkineu", jk + 1))
        zkedke = jnp.maximum(ZKEDKE_FLOOR, jnp.minimum(1.0, zkedke))
        zmfun = (p["rdetrain"][0] - p["rdetrain"][1] * rh) * jnp.sqrt(zkedke)
        de_n = jnp.maximum(zdmfde, mfu1 * (1.0 - zmfun))
        zdmfde = jnp.where(inc & neg, de_n, zdmfde)
        mfu_k = jnp.where(neg, mfu1 + zdmfen - zdmfde, g("pmfu", jk))
        lude_k = jnp.where(neg, g("plu", jk + 1) * zdmfde, g("plude", jk))
        org = zbuo > ZBUO_ORG
        prof = (kget(pqsen, jk) / jnp.where(inc, kget(pqsen, s["kcbot"]), 1.0)) ** 3
        rhm = jnp.minimum(1.0, kget(pqen, jk - 1) / jnp.where(inc, kget(pqsen, jk - 1), 1.0))
        zo = (zentrorg * (p["rentrain"][0] - p["rentrain"][1] * rhm)
              * (kget(pgeoh, jk - 1) - kget(pgeoh, jk)) * zrg * jnp.minimum(1.0, prof))
        zo = jnp.minimum(ZOENTR_MAX, zo) * mfu_k
        s["zoentr"] = jnp.where(inc, jnp.where(org, zo, 0.0), s["zoentr"])
        bdp = jk > kdpl
        mfu_k = jnp.where(bdp, mfu1, mfu_k)
        ke = jnp.where(bdp, 0.5, ke)
        lapse = (kget(pten, jk - 1) - kget(pten, jk)) / (zrg * (kget(pgeo, jk - 1) - kget(pgeo, jk)))
        alive = (ke > 0.0) & (mfu_k > 0.0) & ((zbuo > ZBUO_TOP) | (lapse < ZLAPSE_TOP))
        s["kctop"] = jnp.where(inc & alive, jk, s["kctop"])
        llo1 = inc & alive
        dead = inc & ~alive
        zdmfde = jnp.where(dead, mfu1, zdmfde)
        lude_k = jnp.where(dead, g("plu", jk + 1) * zdmfde, lude_k)
        s["klab"] = kset(s["klab"], jk, 0, dead)
        s["pmfu"] = kset(s["pmfu"], jk, jnp.where(dead, 0.0, mfu_k), inc)
        s["pkineu"] = kset(s["pkineu"], jk, jnp.where(dead, 0.0, ke), inc)
        s["plude"] = kset(s["plude"], jk, lude_k, inc)
        s["pmfude_rate"] = kset(s["pmfude_rate"], jk, zdmfde, inc & (mfu1 > 0.0))
        # shallow parcel without condensation stops, :947-958
        sh0 = on & (s["ktype"] == 2) & (g("pqu", jk) == zqold)
        s["klab"] = kset(s["klab"], jk, 0, sh0)
        s["pmfu"] = kset(s["pmfu"], jk, 0.0, sh0)
        s["pkineu"] = kset(s["pkineu"], jk, 0.0, sh0)
        s["plude"] = kset(s["plude"], jk, g("plu", jk + 1) * mfu1, sh0)
        s["pmfude_rate"] = kset(s["pmfude_rate"], jk, mfu1, sh0)
        # in-plume precipitation, :960-990
        lu = g("plu", jk)
        prc = llo1 & (lu > zdnoprc) & ((s["zpbase"] - jnp.minimum(s["zptop0"], kget(paph, jk))) > zdrain)
        zwu = jnp.minimum(ZWU_MAX, jnp.sqrt(2.0 * jnp.maximum(ZKE_PRC_MIN, g("pkineu", jk + 1))))
        zprcon = zprcdgw / (ZPRC_W * zwu)
        zdt = jnp.minimum(th.RTBERCU - th.RTICECU, jnp.maximum(th.RTBER - g("ptu", jk), 0.0))
        # zdt >= 0 (max-clipped): returning zdt where it is not > 0 keeps the forward bytewise
        # and gives the one-sided derivative 0 instead of 0 * inf = NaN (vote H8)
        zcbf = 1.0 + Z_CPRC2 * jnp.where(zdt > 0.0, jnp.sqrt(jnp.where(zdt > 0.0, zdt, 1.0)), zdt)
        zzco = zprcon * zcbf
        zlcrit = zdnoprc / zcbf
        zdfi = kget(pgeoh, jk) - kget(pgeoh, jk + 1)
        zluold = s["zluold"]
        zc = lu - zluold
        zd = zzco * (1.0 - T._exp(-(lu / zlcrit) ** 2)) * zdfi
        zd = jnp.where(prc, zd, 1.0)
        zint = T._exp(-zd)
        zlnew = zluold * zint + zc / zd * (1.0 - zint)
        zlnew = jnp.maximum(0.0, jnp.minimum(lu, zlnew))
        zlnew = jnp.minimum(Z_CLDMAX, zlnew)
        zprecip = jnp.where(prc, jnp.maximum(0.0, zluold + zc - zlnew), 0.0)
        s["pdmfup"] = kset(s["pdmfup"], jk, zprecip * g("pmfu", jk), prc)
        s["plrain"] = kset(s["plrain"], jk, g("plrain", jk) + zprecip, prc)
        s["plu"] = kset(s["plu"], jk, zlnew, prc)
        # rain fall-out, :1010-1027
        lr = g("plrain", jk)
        fall = llo1 & (lr > 0.0)
        lrs = jnp.where(fall, lr, 1.0)
        zvw = ZVW_COEF * T._exp(ZVW_EXP * jnp.log(lrs))
        zvi = Z_CWIFRAC * zvw
        zalfaw = foealfcu(th, g("ptu", jk))
        zvv = zalfaw * zvw + (1.0 - zalfaw) * zvi
        zrold = lr - zprecip
        zwu = jnp.minimum(ZWU_MAX, jnp.sqrt(2.0 * jnp.maximum(ZKE_PRC_MIN, g("pkineu", jk))))
        zd = zvv / zwu
        zint = T._exp(-zd)
        zrnew = zrold * zint + zprecip / zd * (1.0 - zint)
        zrnew = jnp.maximum(0.0, jnp.minimum(lr, zrnew))
        s["plrain"] = kset(s["plrain"], jk, zrnew, fall)
        # fluxes, :1030-1036
        mf = g("pmfu", jk)
        s["pmful"] = kset(s["pmful"], jk, g("plu", jk) * mf, on)
        s["pmfus"] = kset(s["pmfus"], jk, (rcpd * g("ptu", jk) + kget(pgeoh, jk)) * mf, on)
        s["pmfuq"] = kset(s["pmfuq"], jk, g("pqu", jk) * mf, on)
        return s

    st = jax.lax.fori_loop(0, max(K - 1 - (ktdia + 2) + 1, 0), level, st)
    ldcum = st["ldcum"] & (st["kctop"] != -1)
    kcbot = jnp.maximum(st["kcbot"], st["kctop"])
    pw = jnp.maximum(ZPWMEAN_MIN, st["pwmean"] / jnp.maximum(1.0, st["zdpmean"]))
    pwmean = jnp.where(ldcum, jnp.sqrt(2.0 * pw), st["pwmean"])
    out = {k: st[k] for k in ("ptenh", "pqenh", "ktype", "klab", "ptu", "pqu", "plu", "plrain",
                              "pmfu", "pmfub", "plglac", "pmfus", "pmfuq", "pmful", "plude",
                              "pdmfup", "pdmfen", "kctop", "pmfude_rate", "pkineu")}
    return dict(out, ldcum=ldcum, kcbot=kcbot, kctop0=kctop0, pwmean=pwmean)
