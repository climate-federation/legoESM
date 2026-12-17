"""ICON Tiedtke-Bechtold updraught ascent: CUASCN.

Port of ICON 2026.10 (7de853356c) ``src/atm_phy_schemes/mo_cuascn.f90::cuascn`` in
ICON's default configuration: LPHYLIN = .FALSE., lmfglac = .TRUE., lstochdetr =
.FALSE. (PARAMETER), icpl_aero_conv = 0 with ltuning_kessler = .TRUE. (PARAMETER),
lgrayzone_deepconv = .FALSE. (non-default static switches raise).  ICON's CUASCN is
an older IFS cycle than :func:`._ifs_cuascent.cuascn` (no CUBASMCN/CUENTR calls, the
mid-level initiation and organised entrainment inline, RH-shaped detrainment), so it
is a separate function; CUADJTQ and FOEALFCU are reused from :mod:`.._ifs_thermo`.

Layout as :mod:`._icon_cuinit`: one column, 1-based padded arrays (full levels
``a[1..K]``, half levels ``a[1..K+1]``), ``ktdia`` static.

Differentiability (RULE 5, votes R1-R8).  ``sm`` (an :class:`.._ifs_smooth.IfsSmooth`,
None = exact) gives ICON's exact switches (``hard``) or the C1 forms of the value
switches on traced state: mid-level mass flux and its cloud-base cap, detrainment and
organised-entrainment caps, RH clips, the mass-flux limiter's positive parts, the RH
detrainment shape, the cloud-ice entrainment threshold, the freezing switch, the
buoyancy-sign selections (environment re-initialisation, detrainment branch,
organised-entrainment trigger), the drag/KE-ratio clips, the precipitation onset (cloud
water against ZDNOPRC and cloud depth against ZDRAIN), the Bergeron and updraught
velocity bounds, the cloud-water and rain clamps, the rain fall-out onset, the
mean-velocity floor and the CAPE-dependent organised entrainment.  Windows ``_S_*``
(0.01 x the 2nd percentile over the ICON fixtures; O(1) ratios 0.01 x threshold).
KNOWN DIFFERENCE, kept hard in both modes (level/flag structure): the condensation
test (KLAB = 2), mid-level initiation and survival, cloud-top survival (KE, mass flux,
buoyancy or lapse rate), the shallow no-condensation stop, the first-guess top, the
T clamp [ZTU_MIN, ZTU_MAX], the division guards and the ZKEDKE_FLOOR/ZKE_FLOOR floors.

KNOWN DIFFERENCE at the smooth default (votes W1-W2; banked/smooth_gaps.json, per column,
pin ffb623c462): every smooth-vs-oracle gap above 1e-3 comes from this module's MF class
(CONFIRMED by making one class hard at a time).  (a) The detrainment bound de_n = sm.max(zdmfde,
mfu1*(1 - zmfun)) sits up to ~w/4 above the hard max near a tie, so mfu1 + zdmfen - zdmfde can
reach <= 0 and the hard survival test ends the cloud: three marginal clouds per arm lose
convection (L32 c12, ktype 3; L137 c1, a one-level shallow cloud; L137 c3, ktype 3 with
kctop = kcbot), gap 1.0 on their ldcum/ktype/tendencies, and the test-parcel PTU/PQU of
non-convecting L32 c5/c6/c11 move by up to 0.61 of max |PTU|.  (b) Another MF-class site
(positive part or select, not de_n) changes two convecting columns' tendencies by 15-28 % of
the case maximum (L32 c10, STRESS c1).  ``hard=True`` recovers ICON bitwise.  Water still
closes to <= 1e-10 in both modes.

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
from legoesm.core.smooth import sqrt_c1

from .. import _ifs_thermo as T
from .._ifs_smooth import IfsSmooth
from .._ifs_thermo import cuadjtq, foealfcu
from ._ifs_cuascent import RLMIN, cloud_to_rain, kget, kset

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
ZENTR_MIN = 0.5          # :430  floor of the CAPE-dependent entrainment factor

# --- RULE 5 smooth-window widths (IfsSmooth, smooth mode; votes R1-R8): w = 0.01 x
# the 2nd percentile of |x| (x = distance to the switch point) per class over the
# ICON oracle fixtures (switch_scales.measure on the exact run, compare_port.py
# --stage cumastrn --smooth scales); discarded lanes included. ---
_W_REL = 0.01
# _S_*: 2nd percentile of |distance to the switch| over the fixtures, measured
# by switch_scales.measure (compare_port --smooth scales) at pin 4dd0bc1757 (vote R4)
_S_MF = 2.87e-3       # [kg m-2 s-1] mass flux, entrainment/detrainment per level
_S_COND = 1.0e-8     # [kg/kg] cloud water, rain, cloud ice
_S_T = 1.12        # [K] temperature against RTT / RTBER
_S_BUO = 0.02      # [K] virtual-temperature buoyancy
_S_PRES = 2.69e3     # [Pa] cloud depth against ZDRAIN
_S_CAPE = 6.76e3     # [J/kg] CAPE against its threshold
_S_KE = 0.1       # [m2 s-2] updraught kinetic energy
_S_VEL = 10.9      # [m/s] updraught velocity
_W_MF, _W_COND, _W_T, _W_BUO, _W_PRES, _W_CAPE, _W_KE, _W_VEL = (
    _W_REL * v for v in (_S_MF, _S_COND, _S_T, _S_BUO, _S_PRES, _S_CAPE, _S_KE, _S_VEL))
_W_ONE = _W_REL                     # O(1) ratios against 1 (and the RH shape)
_W_OENTR = _W_REL * ZOENTR_MAX      # organised entrainment against its cap
_W_ENTR = _W_REL * ZENTR_MIN        # entrainment factor against its floor


def icon_cuascn(th, K, ktdia, ptsphy, p, ptenh, pqenh, pten, pqen, pqsen, plitot, pgeo,
                pgeoh, pap, paph, pvervel, pwubase, ldland, ldlake, ldcum, ktype, klab,
                ptu, pqu, plu, pmfub, pcape, kcbot, kctop0, kdpl, fac_entrorg,
                *, lgrayzone_deepconv=False, sm=None):
    """``p``: ICON phy_params/yoecumf values (mfcfl, entrorg, detrpen, rprcon, lmfmid,
    rmflic, rmflia, rmfcmin, rmfcmax, entshalp, rdetrain, rentrain, capethresh).
    Returns dict of the INOUT/OUT arguments: ptenh, pqenh, ldcum, ktype, klab, ptu,
    pqu, plu, plrain, pmfu, pmfub, plglac, pmfus, pmfuq, pmful, plude, pdmfup, pdmfen,
    kcbot, kctop, kctop0, pmfude_rate, pkineu, pwmean."""
    if lgrayzone_deepconv:
        raise ValueError("ICON cuascn port: lgrayzone_deepconv=True is not ported")
    sm = IfsSmooth(True) if sm is None else sm
    ts = None if sm.hard else sm   # the reused _ifs_thermo routines: None = their exact form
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
    hi = sm.gt(pcape, zcapethresh, _W_CAPE)
    # G4: finite pcape where the weight is exactly 0 (below the centred window's lower edge;
    # the guard switches there, never inside the blend, for zcapethresh > _W_CAPE / 2;
    # zcapethresh <= _W_CAPE / 2 (non-default tune) is OPEN: (zc/pc)**2 unbounded near 0)
    pc = jnp.where(pcape > zcapethresh - 0.5 * _W_CAPE, pcape, 1.0)
    zentrorg = sm.sel(hi, p["entrorg"] * sm.max(ZENTR_MIN, fac_entrorg * (zcapethresh / pc) ** 2, _W_ENTR),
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
        zzzmb = sm.min(sm.max(rmfcmin, -kget(pvervel, jk) / rg, _W_MF), p["rmfcmax"], _W_MF)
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
        if sm.hard:
            capm = capm & (s["pmfub"] > zmfmax)
            zfac = zmfmax / jnp.where(capm, s["pmfub"], 1.0)
            newmfub = zmfmax
        else:   # rescale by min(pmfub, zmfmax) / pmfub (the IFS port's smooth form)
            capm = capm & (s["pmfub"] > 0.0)
            newmfub = sm.min(s["pmfub"], zmfmax, _W_MF)
            zfac = newmfub / jnp.where(capm, s["pmfub"], 1.0)
        for nm in ("pmfu", "pmfus", "pmfuq"):
            s[nm] = kset(s[nm], jk + 1, g(nm, jk + 1) * zfac, capm)
        s["pmfub"] = jnp.where(capm, newmfub, s["pmfub"])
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
        zdmfde = sm.min(zdmfde, ZDETR_MAX * mfu1, _W_MF)
        # G4: finite denominators in discarded lanes (SATUR leaves pqsen 0 above its range)
        rh = sm.min(1.0, kget(pqen, jk) / jnp.where(on, kget(pqsen, jk), 1.0), _W_ONE)
        zo = -zentrorg * (rh - 1.0) * (kget(pgeoh, jk) - kget(pgeoh, jk + 1)) * zrg
        zo = sm.min(ZOENTR_MAX, zo, _W_OENTR) * mfu1
        zoentr = jnp.where(on & (jk == s["kcbot"]), zo, s["zoentr"])
        bel = jk < s["kcbot"]
        zmfmax2 = zmfmax * jnp.where(s["ktype"] == 2, 0.5, 1.0)
        zxs = sm.pos(mfu1 - zmfmax2, _W_MF)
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
        de = de * sm.max(ZDETR_C * zc, zc ** 4, _W_ONE)
        zmftest = mfu1 + en - de
        zchange = sm.pos(zmftest - zmfmax2, _W_MF)
        zxe = sm.pos(zchange - zxs, _W_MF)
        en = en - zxe
        zchange = zchange - zxe
        de = de + zchange
        zdmfen = jnp.where(on & bel, en, zdmfen)
        zdmfde = jnp.where(on & bel, de, zdmfde)
        mfu = mfu1 + zdmfen - zdmfde
        zqeen = g("pqenh", jk + 1) * zdmfen
        zseen = (rcpd * g("ptenh", jk + 1) + kget(pgeoh, jk + 1)) * zdmfen
        zleen = sm.sel(sm.on(kget(plitot, jk), RLMIN, _W_COND), kget(plitot, jk) * zdmfen, 0.0)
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
        ta, qa = cuadjtq(th, 1, zph, g("ptu", jk), g("pqu", jk), on, sm=ts)
        s["ptu"] = kset(s["ptu"], jk, ta, on)
        s["pqu"] = kset(s["pqu"], jk, qa, on)
        cond = on & (qa != zqold)
        # freezing in the updraught, :772-784
        tu = g("ptu", jk)
        zlg = g("plu", jk) * ((1.0 - foealfcu(th, tu, ts)) - (1.0 - foealfcu(th, g("ptu", jk + 1), ts)))
        frz = sm.ge(th.RTT, kget(pten, jk), _W_T)   # (0.5 + SIGN(0.5, RTT - T)): T <= RTT
        zlg = zlg + (foealfcu(th, kget(pten, jk), ts) * g("pdmfup", jk + 1)
                     / jnp.maximum(rmfcmin, mfu1) * frz * ZGLAC)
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
        th_new = 0.5 * (kget(pten, jk) + kget(pten, jk - 1))
        qh_new = 0.5 * (kget(pqen, jk) + kget(pqen, jk - 1))
        wre = sm.lt(zbuo, 0.0, _W_BUO)
        if sm.hard:
            neg = wre > 0.5
            s["ptenh"] = kset(s["ptenh"], jk, th_new, inc & neg)
            s["pqenh"] = kset(s["pqenh"], jk, qh_new, inc & neg)
            zbuo = jnp.where(inc & neg, zbc - th_new * (1.0 + retv * qh_new), zbuo)
        else:   # environment re-initialised with weight of zbuo < 0
            teh = sm.sel(wre, th_new, g("ptenh", jk))
            qeh = sm.sel(wre, qh_new, g("pqenh", jk))
            s["ptenh"] = kset(s["ptenh"], jk, teh, inc)
            s["pqenh"] = kset(s["pqenh"], jk, qeh, inc)
            zbuo = jnp.where(inc, zbc - teh * (1.0 + retv * qeh), zbuo)
        s["zbuo"] = kset(s["zbuo"], jk, zbuo, cond)
        teh, qeh = g("ptenh", jk), g("pqenh", jk)
        zbuoc = (zbuo / jnp.where(inc, teh * (1.0 + retv * qeh), 1.0)
                 + g("zbuo", jk + 1)
                 / jnp.where(inc, g("ptenh", jk + 1) * (1.0 + retv * g("pqenh", jk + 1)), 1.0)) * 0.5
        zdkbuo = (kget(pgeoh, jk) - kget(pgeoh, jk + 1)) * ZFACBUO * zbuoc
        ent = sm.sel(sm.on(zdmfen, 0.0, _W_MF), zdmfen, zdmfde)
        zdken = sm.min(1.0, (1.0 + Z_CWDRAG) * ent / jnp.maximum(rmfcmin, mfu1), _W_ONE)
        ke = (g("pkineu", jk + 1) * (1.0 - zdken) + zdkbuo) / (1.0 + zdken)
        neg = sm.lt(zbuo, 0.0, _W_BUO)
        zkedke = ke / jnp.maximum(ZKE_FLOOR, g("pkineu", jk + 1))
        zkedke = jnp.maximum(ZKEDKE_FLOOR, sm.min(1.0, zkedke, _W_ONE))
        zmfun = (p["rdetrain"][0] - p["rdetrain"][1] * rh) * jnp.sqrt(zkedke)
        de_n = sm.max(zdmfde, mfu1 * (1.0 - zmfun), _W_MF)
        zdmfde = jnp.where(inc, sm.sel(neg, de_n, zdmfde), zdmfde)
        mfu_k = sm.sel(neg, mfu1 + zdmfen - zdmfde, g("pmfu", jk))
        lude_k = sm.sel(neg, g("plu", jk + 1) * zdmfde, g("plude", jk))
        org = sm.gt(zbuo, ZBUO_ORG, _W_BUO)
        prof = (kget(pqsen, jk) / jnp.where(inc, kget(pqsen, s["kcbot"]), 1.0)) ** 3
        rhm = sm.min(1.0, kget(pqen, jk - 1) / jnp.where(inc, kget(pqsen, jk - 1), 1.0), _W_ONE)
        zo = (zentrorg * (p["rentrain"][0] - p["rentrain"][1] * rhm)
              * (kget(pgeoh, jk - 1) - kget(pgeoh, jk)) * zrg * sm.min(1.0, prof, _W_ONE))
        zo = sm.min(ZOENTR_MAX, zo, _W_OENTR) * mfu_k
        s["zoentr"] = jnp.where(inc, sm.sel(org, zo, 0.0), s["zoentr"])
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
        zdepth = s["zpbase"] - jnp.minimum(s["zptop0"], kget(paph, jk))   # cloud depth [Pa]
        # onset weight: cloud water above ZDNOPRC and cloud deeper than ZDRAIN
        wpr = sm.on(lu, zdnoprc, _W_COND) * sm.on(zdepth, zdrain, _W_PRES)
        zwu = sm.min(ZWU_MAX, jnp.sqrt(2.0 * sm.max(ZKE_PRC_MIN, g("pkineu", jk + 1), _W_KE)), _W_VEL)
        zprcon = zprcdgw / (ZPRC_W * zwu)
        if sm.hard:
            zdt = sm.min(th.RTBERCU - th.RTICECU, sm.pos(th.RTBER - g("ptu", jk), _W_T), _W_T)
            # zdt >= 0 (max-clipped): returning zdt where it is not > 0 keeps the forward
            # bytewise and gives the one-sided derivative 0 instead of 0 * inf = NaN (vote H8)
            sq = jnp.where(zdt > 0.0, jnp.sqrt(jnp.where(zdt > 0.0, zdt, 1.0)), zdt)
        else:   # sqrt of a C1 positive part is only C0 at its lower join: C1 sqrt of the raw
            sq = sqrt_c1(sm.min(th.RTBERCU - th.RTICECU, th.RTBER - g("ptu", jk), _W_T), _W_T)
        zcbf = 1.0 + Z_CPRC2 * sq
        zzco = zprcon * zcbf
        zlcrit = zdnoprc / zcbf
        zdfi = kget(pgeoh, jk) - kget(pgeoh, jk + 1)
        zluold = s["zluold"]
        zc = lu - zluold
        zd = zzco * (1.0 - T._exp(-(lu / zlcrit) ** 2)) * zdfi
        if sm.hard:
            prc = llo1 & (wpr > 0.5)
            zd = jnp.where(prc, zd, 1.0)
            zint = T._exp(-zd)
            zlnew = zluold * zint + zc / zd * (1.0 - zint)
            zlnew = sm.max(0.0, sm.min(lu, zlnew, _W_COND), _W_COND)
            zlnew = sm.min(Z_CLDMAX, zlnew, _W_COND)
            zprecip = jnp.where(prc, sm.max(0.0, zluold + zc - zlnew, _W_COND), 0.0)
            pr, zlu = prc, zlnew
        else:
            zd = jnp.where(llo1 & (lu > zdnoprc), zd, 1.0)   # division guard (weight 0 elsewhere)
            zint = T._exp(-zd)
            zlnew = zluold * zint + zc / zd * (1.0 - zint)
            zlnew, zprecip, pr = cloud_to_rain(sm, llo1, lu, zluold, zc, zlnew, wpr, zdnoprc,
                                               w=_W_COND)
            zlu = sm.sel(wpr, zlnew, lu)
        s["pdmfup"] = kset(s["pdmfup"], jk, zprecip * g("pmfu", jk), pr)
        s["plrain"] = kset(s["plrain"], jk, g("plrain", jk) + zprecip, pr)
        s["plu"] = kset(s["plu"], jk, zlu, pr)
        # rain fall-out, :1010-1027
        lr = g("plrain", jk)
        wrf = sm.on(lr, 0.0, _W_COND)
        fall = llo1 & (wrf > 0.5)
        # smooth: the weight wrf is > 0 for every lr > 0, so the fall speed must see lr there
        lrs = jnp.where(fall if sm.hard else llo1 & (lr > 0.0), lr, 1.0)
        zvw = ZVW_COEF * T._exp(ZVW_EXP * jnp.log(lrs))
        zvi = Z_CWIFRAC * zvw
        zalfaw = foealfcu(th, g("ptu", jk), ts)
        zvv = zalfaw * zvw + (1.0 - zalfaw) * zvi
        zrold = lr - zprecip
        zwu = sm.min(ZWU_MAX, jnp.sqrt(2.0 * sm.max(ZKE_PRC_MIN, g("pkineu", jk), _W_KE)), _W_VEL)
        zd = zvv / zwu
        zint = T._exp(-zd)
        zrnew = zrold * zint + zprecip / zd * (1.0 - zint)
        if sm.hard:
            zrnew = sm.max(0.0, sm.min(lr, zrnew, _W_COND), _W_COND)
            s["plrain"] = kset(s["plrain"], jk, zrnew, fall)
        else:   # fall-out onset weight of lr > 0; clamps from below (<= lr, then >= 0)
            zrnew = sm.pos(lr - sm.pos(lr - zrnew, _W_COND), _W_COND)
            s["plrain"] = kset(s["plrain"], jk, sm.sel(wrf, zrnew, lr), llo1)
        # fluxes, :1030-1036
        mf = g("pmfu", jk)
        s["pmful"] = kset(s["pmful"], jk, g("plu", jk) * mf, on)
        s["pmfus"] = kset(s["pmfus"], jk, (rcpd * g("ptu", jk) + kget(pgeoh, jk)) * mf, on)
        s["pmfuq"] = kset(s["pmfuq"], jk, g("pqu", jk) * mf, on)
        return s

    st = jax.lax.fori_loop(0, max(K - 1 - (ktdia + 2) + 1, 0), level, st)
    ldcum = st["ldcum"] & (st["kctop"] != -1)
    kcbot = jnp.maximum(st["kcbot"], st["kctop"])
    pw = sm.max(ZPWMEAN_MIN, st["pwmean"] / jnp.maximum(1.0, st["zdpmean"]), _W_KE)
    pwmean = jnp.where(ldcum, jnp.sqrt(2.0 * pw), st["pwmean"])
    out = {k: st[k] for k in ("ptenh", "pqenh", "ktype", "klab", "ptu", "pqu", "plu", "plrain",
                              "pmfu", "pmfub", "plglac", "pmfus", "pmfuq", "pmful", "plude",
                              "pdmfup", "pdmfen", "kctop", "pmfude_rate", "pkineu")}
    return dict(out, ldcum=ldcum, kcbot=kcbot, kctop0=kctop0, pwmean=pwmean)
