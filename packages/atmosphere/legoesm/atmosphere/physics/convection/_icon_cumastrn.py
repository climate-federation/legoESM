"""ICON Tiedtke-Bechtold driver: CUMASTRN (glue, closures, limiters) over the callee ports.

Port of ICON 2026.10 (7de853356c) ``src/atm_phy_schemes/mo_cumaster.f90::cumastrn`` in
ICON's default NWP configuration (mo_nwp_phy_nml / mo_cuparameters defaults):
icapdcycl = 0, lmfit = lmfwstar = .FALSE., lmfdd = lmfdudv = LMFUVDIS = lmfscv = lmfpen
= .TRUE., rmfsoltq = rmfsoluv = 1, no stochastic/SPP/tracer/MS-GWaM paths,
lgrayzone_deepconv = lvv_shallow_deep = lvvcouple = lmfdsnow = lconv_cdnc_interp =
.FALSE.; any other value of those static switches raises.  Callees: CUININ/CUBASEN
(:mod:`._icon_cuinit`), CUASCN (:mod:`._icon_cuascn`), CUDLFSN/CUDDRAFN
(:mod:`._icon_cudescn`), CUFLXN/CUDTDQN/CUDUDV (:mod:`._icon_cuflxn`); SATUR from
:mod:`.._ifs_thermo`.

One column per call (vmap over columns); arrays 1-based with an unused index 0, full
levels ``a[1..K]``, half levels ``a[1..K+1]``.  ``x`` is a dict keyed by the Fortran
argument names; every INOUT array the Fortran does not write keeps its input value
(vote G2; ICON passes persistent fields there).  ``hard_switches`` selects the exact
(oracle) or RULE 5 smooth switches of the glue AND every callee (one IfsSmooth passed
down, vote R3; the callees' smooth sites and kept-hard structure are listed in their
module docstrings).
The smooth forms are C1 (second derivatives jump at window edges) and exact outside
their windows up to the round-off of IfsSmooth's a - (a - b) reconstruction, except the
downdraught cap, whose 1e-15 regularising gate stays hard (vote G2): where the gate opens,
the cap ratio is rho = lim / (lim + 1e-15) and the scale s drops from s to about min(s, rho),
so the jump is <= max(w/2, 1 - rho) of s: <= w/2 once rho >= 1 - w/2 (lim >= ~2e-15/w),
half of s at lim = 1e-15, all of s as lim / 1e-15 -> 0; the
sequential caps never exceed their cap (smooth_min_c1), the other smoothed bounds may
by <= 4/27 of their window (vote F2).  Discarded lanes get finite operands before any
division so smooth gradients stay finite (G4). Optional lightning diagnostics
run with the column's switch mode. KNOWN DIFFERENCES on the full CUMASTRN
bank at default widths include maximum absolute gaps of 271.333 J/kg (LPI
and MLPI), 2.726e-5 K (KOI), and 2.566 flashes/day/km² (LFD). The diagnostic
docstrings report gaps on fixed inputs. The host convection and
driver interfaces do not expose the diagnostic flags.

Preconditions (as the callee ports): ZDGEOH != 0 on KTDIA..KLEV (layer thickness);
KCBOT <= KLEV-1 and KCTOP0 >= 1 in convecting
columns; MSEE is defined only on MAX(KTDIA,KCON2)..KLEV, so K700/K950 must lie there
(the port leaves MSEE NaN elsewhere so a violation is visible, not a plausible number).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from legoesm.core.smooth import smooth_min_c1

from .. import _ifs_thermo as T
from .._ifs_smooth import IfsSmooth
from .._ifs_thermo import foealfcu
from ._icon_cuascn import icon_cuascn
from ._icon_cucalclfd import icon_cucalclfd
from ._icon_cucalclpi import icon_cucalclpi, icon_cucalcmlpi
from ._icon_cudescn import icon_cuddrafn, icon_cudlfsn
from ._icon_cuflxn import icon_cudtdqn, icon_cududv, icon_cuflxn
from ._icon_cuinit import icon_cubasen, icon_cuinin
from ._ifs_cuascent import kget, kset

__physics_contract__ = {
    "summary": (
        "ICON TB deep/shallow/mid-level mass-flux convection driver: updraught base "
        "and type, CAPE and PBL moisture-convergence closures, mass-flux limiters, "
        "downdraught, fluxes and implicit T/q/u/v tendencies, detrained condensate; "
        "one column."
    ),
    "inputs": {
        "T": "K",
        "q": "kg kg-1",
        "u/v": "m s-1",
        "omega": "Pa s-1",
        "p_full/p_half": "Pa",
        "geopotential": "m2 s-2",
        "surface fluxes": "W m-2, kg m-2 s-1 (negative up)",
    },
    "outputs": {
        "T/q/u/v tendencies": "K s-1, kg kg-1 s-1, m s-2",
        "rho q/l/i tendencies": "kg m-3 s-1",
        "mass fluxes": "kg m-2 s-1",
        "rain/snow fluxes": "kg m-2 s-1",
    },
    "sign_convention": "mass flux positive upward (updraught), negative (downdraught)",
    # column water closes to round-off in both modes; enthalpy (cp dT + Lv dq - Lf ice)
    # does not close at ICON's default (no enthalpy fixer): 0.4-1.9 % of column heating
    # on the fixtures, a finding pinned in the tests (vote E2)
    "conserves": ["moisture"],
    "differentiable": True,  # hard_switches=False: glue and callees smooth (RULE 5, votes R1-R8)
    "reference": "ICON 2026.10 mo_cumaster.f90 (cumastrn)",
    "idealized_test": "tests/atmosphere/test_icon_tiedtke_bechtold_oracle.py",
}

# --- mo_cumaster.f90 fixed numbers (ICON 2026.10) ---
RVTMP2 = 0.0  # mo_cuparameters :1537  cp,moist neglected
ZMSEE_LIQ = 5.87  # :782   EIS moist static energy condensate factor
ZCAPLIM = 0.05  # :547   lgrayzone_deepconv = .FALSE.
ZDQMIN_FAC = 0.01  # :883,:1191
ZDQMIN_FLOOR = 1.0e-10  # :883,:1191
ZDH_FAC = 1.0e5  # :885,:1204
ZMF_EPS = 1.0e-10  # :1187,:1520
ZWMEAN_MAX = 15.0  # :1134
ZSATFR_CRIT = 0.94  # :1160
ZCAPE_FAC2 = 2.5  # :1162
ZCAPE_MAX = 5000.0  # :1166
ZHEAT_MIN = 1.0e-4  # :1167
ZTAU_MIN = 720.0  # :1168
ZMFUB1_MIN = 0.001  # :1170
ZKINEU_CORE = 0.25  # :1647
ZDD_LIM = 0.98  # :1787  downdraught / updraught stability limit
ZDD_LIM_EPS = 1.0e-15  # :1788
ZDD_TOP = 0.3  # :1844
ZMFU_EPS = 1.0e-15  # :1986,:1992,:2225
CONV_GUST_MAX = 30.0  # :488

# --- RULE 5 smooth-window widths (IfsSmooth, hard_switches=False; votes S1-S11):
# w = 0.01 x the 2nd percentile of |x| (x = distance to the switch point) per quantity
# class over the ICON oracle fixtures, measured with the IFS port's recorder
# (scripts/validate/oracle/bechtold_ifs/switch_scales.py, ICON mode); sequential
# ratio caps use 0.01 x the ratio, an O(1) threshold 0.01 x the threshold.  Measured
# 2026-12-16, pin 9eb5c8fc2d, 4 arms x 3 sets (compare_port.py --stage cumastrn
# --smooth scales); values of discarded lanes included, as the IFS port. ---
_W_REL = 0.01
_S_MF = 0.00609  # [kg m-2 s-1] mass flux
_S_DH = 18.9  # [J/kg] moist static energy excess / MSE difference
_S_CAPE = 17.9  # [J/kg]
_S_HEAT = 1.0e-4  # [kg m-1 s-3] ZHEAT
_S_TIME = 66.3  # [s] adjustment time scale
_S_VEL = 1.59  # [m/s] updraught velocity, momentum excess
_S_RATE = 4.41e-7  # [kg m-2 s-1] detrainment-rate consistency
_S_DDQF = 2.1e-6  # [kg m-2 s-1] downdraught-top moisture flux test
_S_QLIM = 8.77e-7  # [kg/kg] detrained-condensate limiter: q + flux divergence step
_S_LUDE = 4.61e-11  # [kg m-2 s-1] detrained condensate
_W_MF, _W_DH, _W_CAPE, _W_HEAT, _W_TIME, _W_VEL, _W_RATE, _W_DDQF, _W_QLIM, _W_LUDE = (
    _W_REL * v
    for v in (_S_MF, _S_DH, _S_CAPE, _S_HEAT, _S_TIME, _S_VEL, _S_RATE, _S_DDQF, _S_QLIM, _S_LUDE)
)
_W_SATFR = _W_REL * ZSATFR_CRIT  # O(1) ratio: 0.01 x the threshold


def _sqrt(sm, x):
    """Exact sqrt with hard switches (the oracle path, NaN on negative input kept);
    smooth: finite derivative at 0 (votes S4, F6)."""
    if sm.hard:
        return jnp.sqrt(x)
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def _seq_cap(sm, on, s, lim, mf):
    """``s = MIN(s, lim/mf)`` where ``on & mf*s > lim`` (the Fortran's sequential cap);
    smooth: C1 min with a 0.01 x ratio window wherever ``on & mf > 0``, never above the
    cap (core.smooth.smooth_min_c1, vote F1; IfsSmooth.min overshoots inside its window)."""
    if sm.hard:
        return jnp.where(on & (mf * s > lim), jnp.minimum(s, lim / mf), s)
    ok = on & (mf > 0.0)
    r = lim / jnp.where(ok, mf, 1.0)
    pos = r > 0.0  # the window is relative to the ratio: min(s, r) = r * min(s/r, 1)
    rs = jnp.where(pos, r, 1.0)
    big = s > 2.0 * rs  # far above the cap: q = 2 (result exactly r), no s/r overflow (G3)
    q = jnp.where(big, 2.0, s / jnp.where(big, 1.0, rs))
    val = jnp.where(q <= 1.0 - 0.5 * _W_REL, s, rs * smooth_min_c1(q, 1.0, _W_REL))
    return jnp.where(ok, jnp.where(pos, val, 0.0), s)


def _check_defaults(sw, p, x):
    """Static switches, whether passed as keywords or carried in ``p``; SPP is on in the
    Fortran whenever PERTB is present (mo_cumaster.f90:589)."""
    if "pertb" in x:
        raise ValueError("ICON cumastrn port: SPP (pertb) is not ported")
    if "lmsgwam" in x:  # a static switch: keyword or p only, never a (traced) x leaf (G6)
        raise ValueError("ICON cumastrn port: lmsgwam belongs in the keywords or p, not x")
    ok = dict(
        icapdcycl=0,
        lmfit=False,
        lmfwstar=False,
        lmfdd=True,
        lmfdudv=True,
        lmfuvdis=True,
        lmfscv=True,
        lmfpen=True,
        rmfsoltq=1.0,
        rmfsoluv=1.0,
        lgrayzone_deepconv=False,
        lvv_shallow_deep=False,
        lvvcouple=False,
        lmfdsnow=False,
        lconv_cdnc_interp=False,
        lstoch=False,
        lspp=False,
        ltrac=False,
        llconscheck=False,
        itype_parcel_ascent=1,
        lstoch_expl=False,
        lstoch_sde=False,
        lstoch_deep=False,
        lmsgwam=False,
    )
    bad = {k: v for k, v in sw.items() if k not in ok or ok[k] != v}  # keywords
    bad.update({f"p[{k}]": v for k, v in p.items() if k in ok and ok[k] != v})  # vote F3
    if bad:
        raise ValueError(f"ICON cumastrn port: non-default static switches not ported: {bad}")


# --- SUCUMF (mo_cuparameters.f90:1063-1516): ICON namelist defaults of the tune_* values
# it reads (mo_nwp_tuning_nml.f90:482-591; the values the oracle wrapper sets) ---
ICON_TUNE_DEFAULTS = dict(
    entrorg=1.95e-3, rprcon=1.4e-3, rdepths=2.0e4, capethresh=7000.0, rhebc_land=0.75,
    rhebc_ocean=0.85, rmfdeps_land=0.25, rmfdeps_ocean=0.15, detrainment_profile=(1.0, 0.0),
    entrainment_profile=(1.3, 1.0), rcucov=0.05, texc=0.125, qexc=1.25e-2, rcapqadv=0.0,
    rhebc_land_trop=0.70, rhebc_ocean_trop=0.76, rcucov_trop=0.03, eiscrit=1000.0,
)
# --- SUCUMF fixed values on its default path (line numbers in mo_cuparameters.f90) ---
SUCUMF_FIXED = dict(
    detrpen=0.75e-4,          # :1147
    entshalp=2.0,             # :1164
    entstpc1=0.55,            # :1173
    entstpc2=1.0e-4,          # :1174
    entrdd=3.0e-4,            # :1182
    rmfcmax=1.0,              # :1189
    rmfcmin=1.0e-10,          # :1194
    rtaumel=5.0 * 3.6e3 * 1.5,  # :1228
    tau0=1.0,                 # :1333 (icapdcycl < 2)
    tune_grzdc_offset=0.0,    # :1357
    rmflic=1.0,               # :1439
    rmflia=0.0,               # :1440
    rmflmax=1.75,             # :1441
    rmfdef=0.1,               # :1442
    ruvper=0.3,               # :1459
)
RCPECONS_G = 5.44e-4      # :1227  RCPECONS = 5.44e-4 / RG
ZRES_THRESH = 20.0e3      # :1232  [m]
ZRES_THRESH_TROP = 20.0e3  # :1233  [m]
ZTRANS_END = 1.0e3        # :1234  [m]
ZTAU_RES = 120.0e3        # :1311  [m]
ZTAU_MAX = 3.0            # :1314
ZTAU_RES_FINE = 10.0e3    # :1320  [m]
ZTAU_ADD_MAX = 0.25       # :1320
ZMFCFL_MAX = 2.0          # :1427
ZMFCFL_RES = 2.5e-5       # :1427  [1/m]
ZKCON1_P = 350.0e2        # :1474  [Pa]
ZKCON2_P = 60.0e2         # :1475  [Pa]
_SUCUMF_FLAGS = ("lshallow_only", "lshallowconv_off", "lgrayzone_deepconv", "lconv_cdnc_interp",
                 "ldetrain_conv_prec", "lrestune_off", "lmflimiter_off", "lstoch_expl",
                 "lstoch_sde", "lstoch_deep", "lvvcouple", "lvv_shallow_deep")


def icon_kcon_levels(p_full, *, static=False):
    """SUCUMF's descending PMEAN search, using a column's full-level pressure."""
    def update(jlev, pressure, levels, select):
        return tuple(select(pressure > threshold, jlev, level)
                     for threshold, level in zip((ZKCON1_P, ZKCON2_P), levels))

    if static:
        # SUCUMF's scalar setup predates the per-step column search.
        def select(test, level, old):
            return level if test else old

        levels = (2, 2)
        for jlev in range(len(p_full), 1, -1):
            levels = update(jlev, p_full[jlev - 1], levels, select)
        return levels

    p_full = jnp.asarray(p_full)
    nlev = p_full.shape[-1]
    initial = jnp.full(p_full.shape[:-1], 2, dtype=jnp.int32)
    return jax.lax.fori_loop(
        0, nlev - 1,
        lambda i, levels: update(nlev - i, p_full[..., nlev - i - 1], levels, jnp.where),
        (initial, initial),
    )


def icon_sucumf(rsltn_m, pmean, rg, *, icapdcycl=0, itype_parcel_ascent=1, tune=None, **flags):
    """ICON SUCUMF on its default path (every logical flag .FALSE., icapdcycl = 0, PMEAN
    present; vote U3: any other value raises), in Fortran operation order with python
    floats and math.log (glibc, as gfortran; vote U4).  Static setup, not traced state.
    ``rsltn_m``: grid resolution [m]; ``pmean``: the reference full-level pressure profile
    [Pa], PMEAN(1:KLEV) as a length-KLEV sequence (top first), giving KCON1/KCON2; ``rg``:
    gravity of the run's constants (RCPECONS). Pass ``pmean=None`` when supplying
    per-column levels to CUMASTRN. ``tune``: overrides of ICON_TUNE_DEFAULTS
    (unknown keys raise).  Returns the ``p`` dict icon_cumastrn reads."""
    import math

    bad = {k: v for k, v in flags.items() if k not in _SUCUMF_FLAGS or v is not False}
    if icapdcycl != 0:
        bad["icapdcycl"] = icapdcycl
    if itype_parcel_ascent != 1:
        bad["itype_parcel_ascent"] = itype_parcel_ascent
    if bad:
        raise ValueError(f"ICON sucumf port: only the default path is ported, got {bad}")
    unknown = set(tune or {}) - set(ICON_TUNE_DEFAULTS)
    if unknown:
        raise ValueError(f"ICON sucumf port: unknown tune keys {sorted(unknown)}")
    t = dict(ICON_TUNE_DEFAULTS, **(tune or {}))
    rsltn = float(rsltn_m)
    p = dict(SUCUMF_FIXED, rmfdeps=t["rmfdeps_land"], rmfdeps_ocean=t["rmfdeps_ocean"],
             rdepths=t["rdepths"], rprcon=t["rprcon"], entrorg=t["entrorg"], eiscrit=t["eiscrit"])
    p["rcpecons"] = RCPECONS_G / rg
    for sfx, thr in (("", ZRES_THRESH), ("_trop", ZRES_THRESH_TROP)):   # :1236-1281
        hl, ho, cv = t["rhebc_land" + sfx], t["rhebc_ocean" + sfx], t["rcucov" + sfx]
        if rsltn < thr:
            r = math.log(thr / rsltn) / math.log(thr / ZTRANS_END)
            hl = hl + (1.0 - hl) * math.log(thr / rsltn) / math.log(thr / ZTRANS_END)
            ho = ho + (1.0 - ho) * math.log(thr / rsltn) / math.log(thr / ZTRANS_END)
            cv = cv + (1.0 - cv) * (r * r)   # **2: gfortran powi = r * r (rule T3)
            hl, ho, cv = min(1.0, hl), min(1.0, ho), min(1.0, cv)
        p["rhebc_land" + sfx], p["rhebc_ocean" + sfx], p["rcucov" + sfx] = hl, ho, cv
    p["rdetrain"], p["rentrain"] = tuple(t["detrainment_profile"]), tuple(t["entrainment_profile"])
    zfac = min(1.0, math.log(max(1.0, rsltn / ZTRANS_END)) / math.log(ZRES_THRESH / ZTRANS_END))
    p["texc"], p["qexc"] = zfac * t["texc"], zfac * t["qexc"]
    tau = min(ZTAU_MAX, 1.0 + rsltn / ZTAU_RES)
    if rsltn < ZTAU_RES_FINE:
        lg = math.log(ZTAU_RES_FINE / rsltn)
        tau = tau + min(ZTAU_ADD_MAX, lg * lg)
    p["tau"] = tau
    p["lmfscv"] = p["lmfmid"] = p["lmfpen"] = True
    p["mfcfl"] = 2.0 * min(ZMFCFL_MAX, 1.0 + ZMFCFL_RES * rsltn)
    if pmean is not None:
        p["kcon1"], p["kcon2"] = icon_kcon_levels(pmean, static=True)
    p["capethresh"], p["rcapqadv"] = t["capethresh"], t["rcapqadv"]
    return p


def icon_cumastrn(
    th, K, ktdia, ptsphy, p, x, *, ltkecon=True, hard_switches=None,
    l_lpi=False, l_lfd=False, **switches,
):
    """``p``: phy_params/yoecumf/tuning values (kcon1, kcon2, mfcfl, entrorg, detrpen,
    rprcon, lmfmid, entstpc1, entstpc2, rdepths, texc, qexc, tau, rhebc_*, rcucov*,
    eiscrit, entrdd, rmfdeps*, rmfcmin, rmfcmax, rmflic, rmflia, rmflmax, rmfdef,
    rcpecons, rtaumel, entshalp, ruvper, rdetrain, rentrain, capethresh, rcapqadv).
    ``x``: CUMASTRN arguments by name (ldland, ldlake, ldshcv, ldcum as bool).
    ``hard_switches`` (static bool): True = ICON's exact switches (the oracle form);
    False = the RULE 5 C1 forms of the glue's value switches (structural level / type /
    flag switches stay exact either way: KNOWN DIFFERENCE, as the IFS port).
    ``l_lpi`` and ``l_lfd`` are static optional lightning diagnostics. They
    use the same switch mode as the rest of the column. If no switch mode is
    supplied, enabling either diagnostic selects the smooth column. Legacy
    calls without diagnostics keep their exact default.
    Returns ``x`` updated with every INOUT/OUT the Fortran writes.  INTENT(OUT) arrays the
    Fortran leaves undefined at the default (MF_BULK, MF_PERTURB, MF_NUM; PDTKE_CON with
    ``ltkecon`` False) come back as passed in: not compared, not a result."""
    _check_defaults(switches, p, x)
    if hard_switches is None:
        hard_switches = not (l_lpi or l_lfd)
    if not isinstance(hard_switches, bool):
        raise ValueError(f"hard_switches must be a python bool (static), got {hard_switches!r}")
    sm = IfsSmooth(hard_switches)
    rg, rcpd, retv, rlvtt, rlstt = th.RG, th.RCPD, th.RETV, th.RLVTT, th.RLSTT
    f = x["pten"].dtype
    lev = jnp.arange(K + 1)
    i32 = jnp.int32
    zero = jnp.zeros(K + 1, f)
    dn = lambda a: jnp.concatenate([a[:1], a[:-1]])  # noqa: E731  a(JK-1)
    up = lambda a: jnp.concatenate([a[1:], a[-1:]])  # noqa: E731  a(JK+1)
    zcons2 = p["mfcfl"] / (rg * ptsphy)
    zcons = 1.0 / (rg * ptsphy)
    zorcpd = 1.0 / rcpd
    pten, pqen, puen, pven = x["pten"], x["pqen"], x["puen"], x["pven"]
    pap, paph, pgeo, pgeoh = x["pap"], x["paph"], x["pgeo"], x["pgeoh"]
    ldland, ldlake = x["ldland"], x["ldlake"]
    ptent, ptenq, ptenu, ptenv = x["ptent"], x["ptenq"], x["ptenu"], x["ptenv"]
    mfmax = lambda k: (kget(paph, k) - kget(paph, k - 1)) * zcons2 * p["rmflic"] + p["rmflia"]  # noqa: E731

    # --- SATUR, CUININ, CUBASEN (:600-748)
    wr = lev >= ktdia  # discarded lanes (padding included) get finite operands (G4)
    pqsen = jnp.where(
        wr,
        T.icon_satur_qsat(th, jnp.where(wr, pten, pten[K]), jnp.where(wr, pap, pap[K]), pqen),
        pqen,
    )
    a = icon_cuinin(
        th, K, ktdia, p["kcon2"], pten, pqen, pqsen, puen, pven, x["pvervel"], pgeo, paph, pgeoh,
        sm=sm,
    )
    wr = lev >= ktdia
    ptu = jnp.where(wr, a["ptu"], x["ptu"])
    pqu = jnp.where(wr, a["pqu"], x["pqu"])
    plu = jnp.where(wr, a["plu"], x["plu"])
    ztenh, zqenh = a["ptenh"], a["pqenh"]
    ztd, zqd, zuu, zvu, zud, zvd = a["ptd"], a["pqd"], a["puu"], a["pvu"], a["pud"], a["pvd"]
    b = icon_cubasen(
        th,
        K,
        ktdia,
        p["kcon1"],
        p["kcon2"],
        ztenh,
        zqenh,
        pgeoh,
        paph,
        x["pqhfl"][K + 1],
        x["pahfs"][K + 1],
        pten,
        pqen,
        pqsen,
        ptu,
        pqu,
        plu,
        a["klab"],
        entrorg=p["entrorg"],
        fac_entrorg=x["fac_entrorg"],
        entstpc1=p["entstpc1"],
        entstpc2=p["entstpc2"],
        rdepths=p["rdepths"],
        texc=p["texc"],
        qexc=p["qexc"],
        mtnmask=x["mtnmask"],
        ldland=ldland,
        ldlake=ldlake,
        sm=sm,
    )
    ptu, pqu, plu, ilab = b["ptu"], b["pqu"], b["plu"], b["klab"]
    ldcum, kcbot, ictop0, idpl, pcape = b["ldcum"], b["kcbot"], b["kctop"], b["kdpl"], b["pcape"]

    # --- PBL moisture convergence, EIS (:763-791)
    zkhfl = -x["pahfs"][K + 1] - rlvtt * x["pqhfl"][K + 1]
    kcon2 = p["kcon2"]
    scalar_kcon = isinstance(kcon2, int)
    k0 = max(ktdia, kcon2) if scalar_kcon else jnp.maximum(ktdia, kcon2)
    pbl_start = k0 if scalar_kcon else ktdia

    def pbl(i, s):  # ZDHPBL; ZCAPPBL/ZKHVFL are read only by icapdcycl /= 0 / lmfwstar
        jk = pbl_start + i
        on = ldcum & (jk >= kcbot)
        if not scalar_kcon:
            on = on & (jk >= k0)
        return jnp.where(
            on, s + (rlvtt * ptenq[jk] + rcpd * ptent[jk]) * (paph[jk + 1] - paph[jk]), s
        )

    zdhpbl = jax.lax.fori_loop(0, max(K + 1 - pbl_start, 0), pbl, f.type(0.0))
    msee = (
        pgeo
        + pten * rcpd * (1.0 + RVTMP2 * pqen)
        - rlvtt * x["plen"]
        - rlstt * x["pien"]
        + rcpd * pten * ZMSEE_LIQ * (pqen + x["plitot"])
    )
    msee = jnp.where(lev >= k0, msee, jnp.nan)
    m950 = kget(msee, x["k950"])
    peis = sm.max(kget(msee, x["k700"]) - m950, m950 - msee[K], _W_DH) / rcpd

    # --- cloud type and first closure (:807-902)
    zpbmpt = kget(paph, kcbot) - kget(paph, ictop0)
    ktype = jnp.where(ldcum, jnp.where(zpbmpt >= p["rdepths"], 1, 2), 0).astype(i32)
    ikb = kcbot
    zmfmax = mfmax(ikb)
    zdqmin = jnp.maximum(ZDQMIN_FAC * kget(zqenh, ikb), ZDQMIN_FLOOR)
    zqumqe = kget(pqu, ikb) + kget(plu, ikb) - kget(zqenh, ikb)
    zdh = rcpd * (kget(ptu, ikb) - kget(ztenh, ikb)) + rlvtt * zqumqe
    zdh = rg * sm.max(zdh, ZDH_FAC * zdqmin, _W_DH)
    shal = ldcum & (ktype == 2) & (zdhpbl > 0.0)
    zmfub = jnp.where(
        ldcum & (ktype == 1),
        (kget(paph, ikb) - kget(paph, ikb - 1)) * p["rmfdef"] / (rg * ptsphy),
        jnp.where(shal, sm.min(zdhpbl / zdh, 0.5 * zmfmax, _W_MF), 0.0),
    )
    ldcum = ldcum & ~((ktype == 2) & ~(zdhpbl > 0.0))

    # --- updraught (:923-984)
    u = icon_cuascn(
        th,
        K,
        ktdia,
        ptsphy,
        p,
        ztenh,
        zqenh,
        pten,
        pqen,
        pqsen,
        x["plitot"],
        pgeo,
        pgeoh,
        pap,
        paph,
        x["pvervel"],
        b["pwubase"],
        ldland,
        ldlake,
        ldcum,
        ktype,
        ilab,
        ptu,
        pqu,
        plu,
        zmfub,
        pcape,
        kcbot,
        ictop0,
        idpl,
        x["fac_entrorg"],
        sm=sm,
    )
    ztenh, zqenh, ldcum, ktype = u["ptenh"], u["pqenh"], u["ldcum"], u["ktype"]
    ptu, pqu, plu, pmfu, zmfub = u["ptu"], u["pqu"], u["plu"], u["pmfu"], u["pmfub"]
    zlglac, zmfus, zmfuq, zmful, plude = u["plglac"], u["pmfus"], u["pmfuq"], u["pmful"], u["plude"]
    zdmfup, zdmfen, kcbot, kctop = u["pdmfup"], u["pdmfen"], u["kcbot"], u["kctop"]
    pmfude_rate, zkineu, pwmean = u["pmfude_rate"], u["pkineu"], u["pwmean"]
    zpbmpt = kget(paph, kcbot) - kget(paph, kctop)
    kt = jnp.where((ktype == 1) & (zpbmpt < p["rdepths"]), 2, ktype)
    kt = jnp.where((kt == 2) & (zpbmpt >= p["rdepths"]), 1, kt)
    kt = jnp.where(pcape > p["capethresh"], 1, kt)
    ktype = jnp.where(ldcum, kt, ktype).astype(i32)
    zrfl = jax.lax.fori_loop(ktdia + 1, K + 1, lambda jk, s: s + zdmfup[jk], zdmfup[1])

    # --- downdraught (:987-1044)
    wr = lev >= ktdia
    pmfd = jnp.where(wr, 0.0, x["pmfd"])
    zmfds = zmfdq = zdmfdp = zdpmel = zero
    ztenu, ztenv = jnp.where(wr, ptenu, 0.0), jnp.where(wr, ptenv, 0.0)
    d = icon_cudlfsn(
        th,
        K,
        ktdia,
        p,
        kcbot,
        kctop,
        ldcum,
        ztenh,
        zqenh,
        pten,
        pqsen,
        pgeo,
        pgeoh,
        paph,
        ptu,
        pqu,
        zmfub,
        zrfl,
        ztd,
        zqd,
        pmfd,
        zmfds,
        zmfdq,
        zdmfdp,
        ldland,
        ldlake,
        x["fac_rmfdeps"],
        sm=sm,
    )
    idtop, llddraf = d["kdtop"], d["lddraf"]
    d = icon_cuddrafn(
        th,
        K,
        ktdia,
        p,
        x["k950"],
        llddraf,
        ztenh,
        zqenh,
        pgeo,
        pgeoh,
        paph,
        d["prfl"],
        d["ptd"],
        d["pqd"],
        pmfu,
        d["pmfd"],
        d["pmfds"],
        d["pmfdq"],
        d["pdmfdp"],
        sm=sm,
    )
    ztd, zqd, pmfd, zmfds, zmfdq, zdmfdp = (
        d["ptd"],
        d["pqd"],
        d["pmfd"],
        d["pmfds"],
        d["pmfdq"],
        d["pdmfdp"],
    )
    pmfdde_rate, zkined = d["pmfdde_rate"], d["pkined"]

    # --- deep closure, CAPE adjustment (:1061-1175), icapdcycl = 0
    llo1 = ldcum & (ktype == 1)

    def cape(jk, c):
        zheat, zcape, zcape2, zdqcv, zsatfr = c
        o3 = llo1 & (jk <= kcbot) & (jk > kctop)
        zdz = pgeo[jk - 1] - pgeo[jk]
        th3 = jnp.where(o3, ztenh[jk], 1.0)  # G4: ztenh is 0 above the levels CUININ fills
        zheat = jnp.where(
            o3,
            zheat
            + (
                (pten[jk - 1] - pten[jk] + zdz * zorcpd) / th3
                + retv * (pqen[jk - 1] - pqen[jk])
            )
            * (rg * (pmfu[jk] + pmfd[jk])),
            zheat,
        )
        zdz = pap[jk] - pap[jk - 1]
        zcape = jnp.where(
            o3,
            zcape
            + ((ptu[jk] - ztenh[jk]) / th3 + retv * (pqu[jk] - zqenh[jk]) - plu[jk]) * zdz,
            zcape,
        )
        t2 = ztenh[jk] - 0.5 * (x["ptenta"][jk] + x["ptenta"][jk - 1]) * ptsphy
        q2 = zqenh[jk] - 0.5 * (x["ptenqa"][jk] + x["ptenqa"][jk - 1]) * ptsphy
        o3q = o3 & (p["rcapqadv"] > 0.0)
        zcape2 = jnp.where(
            o3q,
            zcape2 + ((ptu[jk] - t2) / jnp.where(o3q, t2, 1.0) + retv * (pqu[jk] - q2) - plu[jk]) * zdz,
            zcape2,
        )
        zdz = paph[jk + 1] - paph[jk]
        rh = pqen[jk] / jnp.where(llo1, pqsen[jk], 1.0)  # G4: SATUR leaves pqsen 0 above its range
        zdqcv = jnp.where(llo1, zdqcv + x["ptenqa"][jk] * zdz * rh, zdqcv)
        zsatfr = jnp.where(llo1 & (jk >= kctop), zsatfr + rh * zdz, zsatfr)
        return zheat, zcape, zcape2, zdqcv, zsatfr

    z0 = f.type(0.0)
    zheat, zcape, zcape2, zdqcv, zsatfr = jax.lax.fori_loop(ktdia, K + 1, cape, (z0,) * 5)
    ztau = (
        (kget(pgeoh, kctop) - kget(pgeoh, kcbot))
        / ((2.0 + sm.min(ZWMEAN_MAX, pwmean, _W_VEL)) * rg)
        * p["tau"]
    )
    zcapdcycl = 0.0
    zcape2 = p["rcapqadv"] * zcape2 + (1.0 - p["rcapqadv"]) * zcape
    zcapdcycl = sm.max(zcapdcycl, -2.0 * zcape2, _W_CAPE)
    zcape = sm.sel(
        sm.le(zsatfr, ZSATFR_CRIT, _W_SATFR),
        sm.min(
            ZCAPE_FAC2 * zcape2,
            sm.max(ZCAPLIM * zcape, zcape2 - zcapdcycl + zdqcv, _W_CAPE),
            _W_CAPE,
        ),
        sm.max(ZCAPLIM * zcape, zcape - zcapdcycl, _W_CAPE),
    )
    zcape = sm.max(0.0, sm.min(zcape, ZCAPE_MAX, _W_CAPE), _W_CAPE)
    zheat = sm.max(ZHEAT_MIN, zheat, _W_HEAT)
    ztau = sm.max(ZTAU_MIN, ztau, _W_TIME)
    deep = sm.max((zcape * zmfub) / (zheat * ztau), ZMFUB1_MIN, _W_MF)
    zmfub1 = jnp.where(llo1, sm.min(deep, mfmax(kcbot), _W_MF), zmfub)

    # --- shallow / mid-level closure (:1183-1232)
    ikb = kcbot
    smid = ldcum & ((ktype == 2) | (ktype == 3))
    pd = kget(pmfd, ikb)
    if sm.hard:
        zeps = jnp.where(pd < 0.0, -pd / jnp.maximum(zmfub, ZMF_EPS), 0.0)
    else:
        zeps = sm.pos(-pd, _W_MF) / jnp.maximum(zmfub, ZMF_EPS)
    zdqmin = jnp.maximum(ZDQMIN_FAC * kget(zqenh, ikb), ZDQMIN_FLOOR)
    zmfmax = mfmax(ikb)
    zqumqe = (
        kget(pqu, ikb) + kget(plu, ikb) - zeps * kget(zqd, ikb) - (1.0 - zeps) * kget(zqenh, ikb)
    )
    zdh = (
        rcpd * (kget(ptu, ikb) - zeps * kget(ztd, ikb) - (1.0 - zeps) * kget(ztenh, ikb))
        + rlvtt * zqumqe
    )
    zdh = rg * sm.max(zdh, ZDH_FAC * zdqmin, _W_DH)
    s2 = smid & (ktype == 2)
    pos = zdhpbl > 0.0
    m2 = sm.min(jnp.where(pos, zdhpbl / zdh, 0.0), 0.5 * zmfmax, _W_MF)
    gb = jnp.where(smid & (ktype == 3), kget(pgeoh, ikb), 1.0)  # G4
    m3 = sm.min(sm.max(zmfub, zkhfl / gb, _W_MF) * (1.0 + zeps), zmfmax, _W_MF)
    zmfub1 = jnp.where(s2, m2, jnp.where(smid & (ktype == 3), m3, zmfub1))
    ldcum = ldcum & ~(s2 & ~pos)
    ktype = jnp.where(s2 & ~pos, 0, ktype).astype(i32)

    # --- downdraught rescale (:1516-1529)
    on = wr & llddraf & ((ktype == 1) | (ktype == 2))
    zfac = zmfub1 / jnp.maximum(zmfub, ZMF_EPS)
    pmfd, zmfds, zmfdq, zdmfdp, pmfdde_rate = (
        jnp.where(on, v * zfac, v) for v in (pmfd, zmfds, zmfdq, zdmfdp, pmfdde_rate)
    )

    # --- updraught rescale, lmfit = .FALSE. (:1602-1653)
    zmfs = jnp.where(ldcum, zmfub1 / jnp.maximum(p["rmfcmin"], zmfub), 0.0)
    r1 = (lev >= ktdia + 1) & ldcum & (lev >= kctop - 1)
    zdz = (paph[K + 1] - paph[: K + 1]) / jnp.where(ldcum, paph[K + 1] - kget(paph, kcbot), 1.0)  # G4
    pmfu = jnp.where(r1 & (lev > kcbot), kget(pmfu, kcbot) * zdz, pmfu)
    lim = sm.min(
        p["rmflmax"],
        (paph[: K + 1] - dn(paph[: K + 1])) * zcons2 * p["rmflic"] + p["rmflia"],
        _W_MF,
    )

    def cap(jk, s):
        return _seq_cap(sm, r1[jk], s, lim[jk], pmfu[jk])

    zmfs = jax.lax.fori_loop(ktdia + 1, K + 1, cap, zmfs)
    on = r1 & (lev <= kcbot)
    pmfu, zmfus, zmfuq, zmful, zdmfup, zdmfen, plude, pmfude_rate = (
        jnp.where(on, v * zmfs, v)
        for v in (pmfu, zmfus, zmfuq, zmful, zdmfup, zdmfen, plude, pmfude_rate)
    )
    core = on & (zkineu > ZKINEU_CORE) & (ktype == 2)
    pcore = jnp.where(
        core, jnp.maximum(0.0, pmfu / (2.0 * jnp.sqrt(jnp.where(core, zkineu, 1.0)))), x["pcore"]
    )

    # --- switch-offs (:1668-1693), lmfscv = lmfpen = .TRUE., lvvcouple = .FALSE.
    off = (ktype == 2) & (kcbot == kctop) & (kcbot >= K - 1)
    ldcum = ldcum & ~off
    ktype = jnp.where(off, 0, ktype).astype(i32)
    ldcum = ldcum & ~((peis > p["eiscrit"]) & (ktype == 2))
    ldcum = ldcum & ~(~x["ldshcv"] & (ktype == 2) & (idpl == K))

    # --- downdraught top (:1730-1752)
    idtop = jnp.where(llddraf & (idtop <= kctop), kctop + 1, idtop)
    r2 = (lev >= ktdia + 1) & llddraf
    pmfd, zmfds, zmfdq, zdmfdp = (
        jnp.where(r2 & (lev < idtop), 0.0, v) for v in (pmfd, zmfds, zmfdq, zdmfdp)
    )
    pmfdde_rate = jnp.where(r2 & (lev <= idtop), 0.0, pmfdde_rate)

    # --- fluxes (:1755)
    fl = icon_cuflxn(
        th,
        K,
        ktdia,
        ptsphy,
        p,
        x["trop_mask"],
        pten,
        pqen,
        pqsen,
        ztenh,
        zqenh,
        paph,
        pap,
        pgeoh,
        ldland,
        ldlake,
        ldcum,
        kcbot,
        kctop,
        idtop,
        ktype,
        llddraf,
        pmfu,
        pmfd,
        zmfus,
        zmfds,
        zmfuq,
        zmfdq,
        zmful,
        plude,
        zdmfup,
        zdmfdp,
        zdpmel,
        zlglac,
        x["pmflxr"],
        x["pmflxs"],
        pmfdde_rate,
        sm=sm,
    )
    pqsen, ktype, llddraf, pmfu, pmfd = (
        fl["pqsen"],
        fl["ktype"],
        fl["lddraf"],
        fl["pmfu"],
        fl["pmfd"],
    )
    zmfus, zmfds, zmfuq, zmfdq, zmful = (
        fl["pmfus"],
        fl["pmfds"],
        fl["pmfuq"],
        fl["pmfdq"],
        fl["pmful"],
    )
    plude, zdmfup, zdmfdp, zdpmel, zlglac = (
        fl["plude"],
        fl["pdmfup"],
        fl["pdmfdp"],
        fl["pdpmel"],
        fl["plglac"],
    )
    pmflxr, pmflxs, prain, pmfdde_rate = fl["pmflxr"], fl["pmflxs"], fl["prain"], fl["pmfdde_rate"]

    # --- downdraught stability limit (:1777-1813)
    r3 = (lev >= ktdia + 1) & llddraf & (lev >= idtop - 1)
    zmfmx = pmfu * ZDD_LIM

    def ddlim(jk, s):
        if sm.hard:
            return jnp.where(
                r3[jk] & (pmfd[jk] + zmfmx[jk] + ZDD_LIM_EPS < 0.0),
                jnp.minimum(s, -zmfmx[jk] / pmfd[jk]),
                s,
            )
        # the 1e-15 gate is a regulariser: hard in both modes (G2)
        on = r3[jk] & (pmfd[jk] + zmfmx[jk] + ZDD_LIM_EPS < 0.0)
        return _seq_cap(sm, on, s, zmfmx[jk], -pmfd[jk])

    zmfs = jax.lax.fori_loop(ktdia + 1, K + 1, ddlim, f.type(1.0))
    r4 = (lev >= ktdia + 1) & (lev >= idtop - 1)
    if sm.hard:  # smooth: rescaling by zmfs = 1 is the identity (G7)
        r4 = r4 & (zmfs < 1.0)

    def ddflx(jk, c):
        zmfuub, flx = c
        zmfuub = jnp.where(r4[jk], zmfuub - (1.0 - zmfs) * zdmfdp[jk], zmfuub)
        return zmfuub, flx.at[jk + 1].set(jnp.where(r4[jk], flx[jk + 1] + zmfuub, flx[jk + 1]))

    _, pmflxr = jax.lax.fori_loop(ktdia + 1, K + 1, ddflx, (f.type(0.0), pmflxr))
    pmfd, zmfds, zmfdq, pmfdde_rate, zdmfdp = (
        jnp.where(r4, v * zmfs, v) for v in (pmfd, zmfds, zmfdq, pmfdde_rate, zdmfdp)
    )

    # --- detrainment-rate and precipitation-flux consistency (:1816-1852)
    r5 = (lev >= ktdia + 1) & (lev <= K - 1)
    od = r5 & llddraf & (lev >= idtop - 1)
    zerate = -pmfd + dn(pmfd) + pmfdde_rate
    if sm.hard:
        pmfdde_rate = jnp.where(od & (zerate < 0.0), pmfdde_rate - zerate, pmfdde_rate)
    else:
        pmfdde_rate = jnp.where(od, pmfdde_rate + sm.pos(-zerate, _W_RATE), pmfdde_rate)
    ou = r5 & ldcum & (lev >= kctop - 1)
    zerate = pmfu - up(pmfu) + pmfude_rate
    if sm.hard:
        pmfude_rate = jnp.where(ou & (zerate < 0.0), pmfude_rate - zerate, pmfude_rate)
    else:
        pmfude_rate = jnp.where(ou, pmfude_rate + sm.pos(-zerate, _W_RATE), pmfude_rate)
    zdmfup = jnp.where(ou, pmflxr[1:] + pmflxs[1:] - pmflxr[:-1] - pmflxs[:-1], zdmfup)
    zdmfdp = jnp.where(ou, 0.0, zdmfdp)
    ik = jnp.minimum(idtop + 1, K)
    tl = sm.lt(kget(zmfdq, idtop), ZDD_TOP * kget(zmfdq, ik), _W_DDQF)
    pmfd = kset(pmfd, idtop, sm.sel(tl, ZDD_TOP * kget(pmfd, ik), kget(pmfd, idtop)), llddraf)

    # --- detrained-condensate limiter (:1868-1890)
    r6 = lev >= ktdia + 1
    ol = r6 & ldcum & (lev >= kctop - 1) & (lev < kcbot)
    zdz = ptsphy * rg / jnp.where(r6, paph[1:] - paph[:-1], 1.0)  # G4: padding level 0
    zmfa = up(zmfuq) + up(zmfdq) - zmfuq - zmfdq + up(zmful) - zmful + zdmfup
    zmfa = (zmfa - plude) * zdz
    if sm.hard:
        plude = jnp.where(ol & (pqen + zmfa < 0.0), plude + 2.0 * (pqen + zmfa) / zdz, plude)
        plude = jnp.where(ol & (plude < 0.0), 0.0, plude)
    else:
        plude = jnp.where(ol, plude - 2.0 * sm.pos(-(pqen + zmfa), _W_QLIM) / zdz, plude)
        plude = jnp.where(ol, sm.pos(plude, _W_LUDE), plude)
    pmfude_rate = jnp.where(r6 & ~ldcum, 0.0, pmfude_rate)
    pmfdde_rate = jnp.where(r6 & (dn(pmfd) == 0.0), 0.0, pmfdde_rate)

    # --- convective TKE source (:1934-1948)
    pdtke_con = x["pdtke_con"]
    if ltkecon:
        ph = jnp.where(r6, paph[: K + 1], 1.0)  # G4: padding level 0
        tke = jnp.maximum(
            0.0,
            rg
            * th.RD
            / ph
            * ((1.0 + retv * zqenh) * (zmfus + zmfds) / rcpd + retv * ztenh * (zmfuq + zmfdq)),
        )
        tke = jnp.where(r6 & ldcum, tke, 0.0)
        pdtke_con = jnp.concatenate([tke, jnp.zeros(1, f)])

    # --- fluxes from the final mass fluxes, rmfsoltq > 0 (:1970-2008)
    ztenq_sv = ptenq
    below = r6 & ldcum & (lev > kcbot)
    incl = r6 & ldcum & (lev <= kcbot) & (lev >= kctop)
    gh = pgeoh[: K + 1]
    zmfa = 1.0 / jnp.maximum(ZMFU_EPS, pmfu)
    pqu = jnp.where(below, zqenh + zmfuq * zmfa, pqu)
    ptu = jnp.where(below, ztenh + zmfus * zmfa * zorcpd, ptu)
    zmfa = 1.0 / jnp.minimum(-ZMFU_EPS, pmfd)
    bd = below & llddraf
    zqd = jnp.where(bd, zqenh + zmfdq * zmfa, zqd)
    ztd = jnp.where(bd, ztenh + zmfds * zmfa * zorcpd, ztd)
    zmfus = jnp.where(below | incl, pmfu * (rcpd * ptu + gh), zmfus)
    zmfuq = jnp.where(below | incl, pmfu * pqu, zmfuq)
    zmfds = jnp.where(bd | incl, pmfd * (rcpd * ztd + gh), zmfds)
    zmfdq = jnp.where(bd | incl, pmfd * zqd, zmfdq)

    # --- T/q tendencies (:2012)
    t = icon_cudtdqn(
        th,
        K,
        ktdia,
        ptsphy,
        kctop,
        idtop,
        ldcum,
        llddraf,
        paph,
        pgeoh,
        pgeo,
        pten,
        ztenh,
        pqen,
        zqenh,
        pqsen,
        zlglac,
        plude,
        pmfu,
        pmfd,
        zmfus,
        zmfds,
        zmfuq,
        zmfdq,
        zmful,
        zdmfup,
        zdpmel,
        ptent,
        ptenq,
        zero,
        sm=sm,
    )
    ptent, ptenq = t["ptent"], t["ptenq"]

    # --- momentum transport, lmfdudv (:2029-2234)
    def uup(i, c):
        zuu, zvu = c
        jk = K - 1 - i
        ik = jk + 1
        base = ldcum & (jk == kcbot)
        kb = jnp.where(ktype < 3, idpl, jk)
        zuu = kset(zuu, jk, kget(puen, kb - 1), base)
        zvu = kset(zvu, jk, kget(pven, kb - 1), base)
        o = ldcum & (jk < kcbot) & (jk >= kctop)
        zfac = jnp.where((ktype == 1) | (ktype == 3), 2.0, 0.0)
        zfac = jnp.where((ktype == 1) & (jk <= kctop + 2), 3.0, zfac)
        zerate = pmfu[jk] - pmfu[ik] + (1.0 + zfac) * pmfude_rate[jk]
        zderate = (1.0 + zfac) * pmfude_rate[jk]
        zmfa = 1.0 / jnp.maximum(p["rmfcmin"], pmfu[jk])
        zuu = kset(zuu, jk, (zuu[ik] * pmfu[ik] + zerate * puen[jk] - zderate * zuu[ik]) * zmfa, o)
        zvu = kset(zvu, jk, (zvu[ik] * pmfu[ik] + zerate * pven[jk] - zderate * zvu[ik]) * zmfa, o)
        return zuu, zvu

    zuu, zvu = jax.lax.fori_loop(0, max(K - 1 - ktdia, 0), uup, (zuu, zvu))

    def ddn(jk, c):
        zud, zvd = c
        ik = jk - 1
        top = ldcum & (jk == idtop)
        o = ldcum & (jk > idtop)
        zerate = -pmfd[jk] + pmfd[ik] + pmfdde_rate[jk]
        zmfa = 1.0 / jnp.minimum(-p["rmfcmin"], pmfd[jk])
        nu = (zud[ik] * pmfd[ik] - zerate * puen[ik] + pmfdde_rate[jk] * zud[ik]) * zmfa
        nv = (zvd[ik] * pmfd[ik] - zerate * pven[ik] + pmfdde_rate[jk] * zvd[ik]) * zmfa
        zud = zud.at[jk].set(jnp.where(top, 0.5 * (zuu[jk] + puen[ik]), jnp.where(o, nu, zud[jk])))
        zvd = zvd.at[jk].set(jnp.where(top, 0.5 * (zvu[jk] + pven[ik]), jnp.where(o, nv, zvd[jk])))
        return zud, zvd

    zud, zvd = jax.lax.fori_loop(ktdia + 2, K + 1, ddn, (zud, zvd))
    lim = (paph[: K + 1] - dn(paph[: K + 1])) * zcons
    r7 = r6 & ldcum & (lev >= kctop - 1)

    def uvcap(jk, s):
        on = r7[jk] & (jk >= kctop)
        if sm.hard:
            return jnp.where(on & (pmfu[jk] > lim[jk]), jnp.minimum(s, lim[jk] / pmfu[jk]), s)
        return _seq_cap(sm, on, s, lim[jk], pmfu[jk])

    zmfs = jax.lax.fori_loop(ktdia + 1, K + 1, uvcap, f.type(1.0))
    r8 = (lev >= ktdia) & ldcum & (lev >= kctop - 1)
    zmfuus = jnp.where(lev >= ktdia, jnp.where(r8, pmfu * zmfs, pmfu), 0.0)
    zmfdus = jnp.where(lev >= ktdia, jnp.where(r8, pmfd * zmfs, pmfd), 0.0)
    zmfuub = kget(zmfuus, kcbot) * (kget(zuu, kcbot) - kget(puen, kcbot - 1))
    zmfuvb = kget(zmfuus, kcbot) * (kget(zvu, kcbot) - kget(pven, kcbot - 1))
    bl = r6 & ldcum & (lev > kcbot)
    zdz = (paph[K + 1] - paph[: K + 1]) / jnp.where(ldcum, paph[K + 1] - kget(paph, kcbot), 1.0)  # G4
    zdz = jnp.where(ktype == 3, zdz * zdz, zdz)
    zmfa = 1.0 / jnp.maximum(p["rmfcmin"], zmfuus)
    zuu = jnp.where(bl, dn(puen) + zmfuub * zdz * zmfa, zuu)
    zvu = jnp.where(bl, dn(pven) + zmfuvb * zdz * zmfa, zvu)
    zmfdus = jnp.where(bl, kget(zmfdus, kcbot) * zdz, zmfdus)
    zud = jnp.where(bl, dn(puen) + kget(zud, kcbot) - kget(puen, kcbot - 1), zud)
    zvd = jnp.where(bl, dn(pven) + kget(zvd, kcbot) - kget(pven, kcbot - 1), zvd)
    rp = r6 & ldcum & (lev >= kctop)

    def uvper(a):  # a - MIN(ABS(a), ruvper) * SIGN(1, a) = a - clip(a, -ruvper, ruvper)
        if sm.hard:
            return a - jnp.minimum(jnp.abs(a), p["ruvper"]) * jnp.copysign(1.0, a)
        return a - sm.max(sm.min(a, p["ruvper"], _W_VEL), -p["ruvper"], _W_VEL)

    zuu = jnp.where(rp, uvper(zuu), zuu)
    zvu = jnp.where(rp, uvper(zvu), zvu)
    zmaxkined = jnp.maximum(jnp.maximum(zkined[K - 2], zkined[K - 1]), zkined[K])
    pvddraf = jnp.minimum(_sqrt(sm, 2.0 * zmaxkined), CONV_GUST_MAX)
    m = icon_cududv(
        th,
        K,
        ktdia,
        ptsphy,
        kctop,
        ldcum,
        paph,
        puen,
        pven,
        zmfuus,
        zmfdus,
        zuu,
        zud,
        zvu,
        zvd,
        ptenu,
        ptenv,
    )
    ptenu, ptenv = m["ptenu"], m["ptenv"]
    # kinetic energy dissipation heating, LMFUVDIS (:2191-2232)
    od = (lev >= ktdia) & ldcum & (lev >= kctop - 1)
    zdz = paph[1:] - paph[:-1]
    zduten, zdvten = ptenu - ztenu, ptenv - ztenv
    zuv2 = _sqrt(sm, zduten * zduten + zdvten * zdvten)

    def dis(jk, c):
        s12, s22 = c
        return (
            jnp.where(od[jk], s12 - (puen[jk] * zduten[jk] + pven[jk] * zdvten[jk]) * zdz[jk], s12),
            jnp.where(od[jk], s22 + zuv2[jk] * zdz[jk], s22),
        )

    zsum12, zsum22 = jax.lax.fori_loop(ktdia, K + 1, dis, (z0, z0))
    dtdt_uvdis = jnp.where(od, zorcpd * zsum12 * zuv2 / jnp.maximum(ZMFU_EPS, zsum22), 0.0)
    ptent = jnp.where(od, ptent + dtdt_uvdis, ptent)

    # --- per-metre detrainment rates, cloud-free updraught values (:2392-2405)
    rr = r6 & ldcum
    zro = rg / (pgeoh[: K + 1] - pgeoh[1:])
    pmfude_rate = jnp.where(rr, pmfude_rate * zro, pmfude_rate)
    pmfdde_rate = jnp.where(rr, pmfdde_rate * zro, pmfdde_rate)
    ab = rr & (lev < kctop)
    plu = jnp.where(ab, 0.0, plu)
    ptu = jnp.where(ab, pten, ptu)
    pqu = jnp.where(ab, pqen, pqu)

    # --- condensate tendencies (:2482-2490)
    wr = lev >= ktdia
    dgeoh = jnp.where(wr, x["zdgeoh"], 1.0)  # G4
    rhol = plude * rg / dgeoh
    rhoi = (1.0 - foealfcu(th, pten, None if sm.hard else sm)) * rhol  # G5
    # --- optional lightning diagnostics (mo_cumaster.f90:2512–2533)
    diagnostics = {}
    if l_lpi:
        lpi = icon_cucalclpi(th, ktype, ptu, plu, zkineu, pmflxs, pten, pap, x["zdgeoh"], ldland, sm=sm)
        koi, mlpi = icon_cucalcmlpi(th, lpi, pten, pqen, pap, paph, sm=sm)
        diagnostics.update(lpi=lpi, koi=koi, mlpi=mlpi)
    if l_lfd:
        diagnostics["lfd"] = icon_cucalclfd(
            th, ktype, ptu, plu, kcbot, pcape, pmflxs, pten, pap, x["zdgeoh"], pgeoh, ldland, sm=sm,
        )
    return dict(
        x,
        **diagnostics,
        ptent=ptent,
        ptenq=ptenq,
        ptenu=ptenu,
        ptenv=ptenv,
        ptenrhoq=jnp.where(wr, (ptenq - ztenq_sv) * (x["zdph"] / dgeoh), x["ptenrhoq"]),
        ptenrhol=jnp.where(wr, rhol - rhoi, x["ptenrhol"]),
        ptenrhoi=jnp.where(wr, rhoi, x["ptenrhoi"]),
        ldcum=ldcum,
        ktype=ktype,
        kcbot=kcbot,
        kctop=kctop,
        pmfu=pmfu,
        pmfd=pmfd,
        pmfude_rate=pmfude_rate,
        pmfdde_rate=pmfdde_rate,
        ptu=ptu,
        pqu=pqu,
        plu=plu,
        pcore=pcore,
        pmflxr=pmflxr,
        pmflxs=pmflxs,
        prain=prain,
        pdtke_con=pdtke_con,
        pcape=pcape,
        pvddraf=pvddraf,
        peis=peis,
        dtdt_uvdis=dtdt_uvdis,  # diagnostic, not a Fortran argument: LMFUVDIS heating [K/s]
    )
