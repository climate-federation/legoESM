"""Port vs banked ICON Tiedtke-Bechtold oracle, bitwise (vote D7).

usage: XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
       JAX_ENABLE_X64=1 python compare_port.py FIX_DIR [--libm-exp] [--mutant NAME]

Stage "thermo": the oracle's constants (sucst/su_yoethf, or the legoESM overwrite)
against icon_thermo() / lego_thermo(); the mo_cufunctions functions; SATUR (KFLAG 1);
CUADJTQ KCALL 1, 2, 3 at every level.  --libm-exp swaps _ifs_thermo._exp for glibc
exp.  --mutant runs a deliberately broken port that must NOT be bitwise.
Prints one 'RESULT' line; exit 0 iff every array is bitwise (or, with --mutant, iff
at least one is not).
"""
import argparse
from functools import lru_cache
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from legoesm.atmosphere.physics import _ifs_thermo as T  # noqa: E402
from legoesm.atmosphere.physics.convection import _icon_cuascn as A  # noqa: E402
from legoesm.atmosphere.physics.convection import _icon_cudescn as D  # noqa: E402
from legoesm.atmosphere.physics.convection import _icon_cuflxn as F  # noqa: E402
from legoesm.atmosphere.physics.convection import _icon_cucalclpi as LPI  # noqa: E402
from legoesm.atmosphere.physics.convection import _icon_cucalclfd as LFD  # noqa: E402
from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth  # noqa: E402
from legoesm.atmosphere.physics.convection import _icon_cuinit as C  # noqa: E402
from legoesm.atmosphere.physics.convection import _icon_cumastrn as M  # noqa: E402
from legoesm.core import transcendentals  # noqa: E402

SETS = ("L32", "L137", "STRESS")
REPO = Path(__file__).resolve().parents[4]
FOE = {"foealfa": T.foealfa, "foeewm": T.foeewm, "foedem": T.foedem, "foeldcpm": T.foeldcpm,
       "foealfcu": T.foealfcu, "foeewmcu": T.foeewmcu, "foedemcu": T.foedemcu,
       "foeldcpmcu": T.foeldcpmcu, "foelhmcu": T.foelhmcu, "foeewl": T.foeeliq,
       "foeewi": T.foeeice}
CONST = {"rg": "RG", "rd": "RD", "rv": "RV", "rcpd": "RCPD", "retv": "RETV", "rlvtt": "RLVTT",
         "rlstt": "RLSTT", "rlmlt": "RLMLT", "rtt": "RTT", "r2es": "R2ES", "r3les": "R3LES",
         "r3ies": "R3IES", "r4les": "R4LES", "r4ies": "R4IES", "r5les": "R5LES", "r5ies": "R5IES",
         "r5alvcp": "R5ALVCP", "r5alscp": "R5ALSCP", "ralvdcp": "RALVDCP", "ralsdcp": "RALSDCP",
         "ralfdcp": "RALFDCP", "rtwat": "RTWAT", "rtice": "RTICE", "rticecu": "RTICECU",
         "rtwat_rtice_r": "RTWAT_RTICE_R", "rtwat_rticecu_r": "RTWAT_RTICECU_R"}


GAP = [0.0]   # largest max|port - oracle| / max|oracle| over the non-bitwise arrays


def same(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ok = a.shape == b.shape and a.tobytes() == b.tobytes()
    if not ok and a.shape == b.shape:
        GAP[0] = max(GAP[0], float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300)))
    return ok


def thermo_stage(fix, mutant):
    satur = T.icon_satur_qsat
    if mutant == "satur_openifs":   # OpenIFS virtual correction (ZQS, not Q): must fail
        satur = lambda th, t, p, q: T.satur_qsat(th, t, p, kflag=1)  # noqa: E731
    checks = []
    for arm in ("N13", "L13"):
        th = T.icon_thermo() if arm.startswith("N") else T.lego_thermo()
        st = json.loads(str(np.load(fix / f"{arm}_L32.npz")["state"]))
        for k, a in CONST.items():
            checks.append((f"{arm} const {k}", same(st[k], getattr(th, a))))
        o = np.load(fix / f"{arm}_thermo.npz")
        t = jnp.asarray(o["foe_t"])
        for k, f in FOE.items():
            checks.append((f"{arm} {k}", same(jax.jit(lambda x, f=f: f(th, x))(t), o[f"foe_{k}"])))
        for s in SETS:
            c = np.load(fix / f"{arm}_{s}.npz")
            p, tt, q = c["in_pap"], c["in_pten"], c["in_pqen"]
            qs = jax.jit(lambda t_, p_, q_: satur(th, t_, p_, q_))(tt, p, q)
            checks.append((f"{arm} satur {s}", same(qs, o[f"satur_{s}"])))
            qin = o[f"adj_qin_{s}"]
            n = tt.shape[0]
            for kcall in (1, 2, 3):
                for fl_name in (("all", "alt") if kcall != 3 else ("all",)):
                    fl = np.ones(n, bool) if fl_name == "all" else (np.arange(n) % 2 == 1)
                    f = jax.jit(jax.vmap(jax.vmap(lambda p_, t_, q_, g_: T.cuadjtq(th, kcall, p_, t_, q_, flag=g_),
                                                  in_axes=(0, 0, 0, None)), in_axes=(0, 0, 0, 0)))
                    t2, q2 = f(p, tt, qin, fl)
                    checks.append((f"{arm} cuadjtq{kcall}_{fl_name} {s} t", same(t2, o[f"adj{kcall}_{fl_name}_{s}_t"])))
                    checks.append((f"{arm} cuadjtq{kcall}_{fl_name} {s} q", same(q2, o[f"adj{kcall}_{fl_name}_{s}_q"])))
    return checks


ARMS = ("N13", "N40", "L13", "L40")
CUININ = {"ptenh": "ptenh", "pqenh": "pqenh", "pqsenh": "pqsenh", "klwmin": "klwmin", "ptu": "ptu0",
          "pqu": "pqu0", "ptd": "ptd", "pqd": "pqd", "puu": "puu0", "pvu": "pvu0", "pud": "pud",
          "pvd": "pvd", "plu": "plu0", "klab": "klab0"}
CUBASEN = {"ptu": "ptu", "pqu": "pqu", "plu": "plu", "klab": "klab", "ldcum": "ildcum",
           "kcbot": "kcbot", "kctop": "kctop", "kdpl": "kdpl", "pwubase": "pwubase", "pcape": "pcape"}


def need(ok, msg="fixture outside the ported configuration"):
    """Harness precondition that survives python -O."""
    if not ok:
        raise SystemExit(msg)


def pad(a):
    """(klon, n) Fortran-1-based -> (klon, n+1) with an unused column 0."""
    return np.concatenate([np.zeros_like(a[:, :1]), a], axis=1)


def cuinit_stage(fix, mutant, sets=SETS):
    """SATUR + CUININ + CUBASEN chained on the port's own outputs, every arm and set."""
    if mutant == "cubasen_zmix":   # RH offset of the test-parcel mixing 1.3 -> 1.25: must fail
        C.ZMIX_RH0 = 1.25
    checks = []
    for arm in ARMS:
        th = T.icon_thermo() if arm.startswith("N") else T.lego_thermo()
        for s in sets:
            c = np.load(fix / f"{arm}_{s}.npz")
            st = json.loads(str(c["state"]))
            K = c["in_pten"].shape[1]
            ktdia, k1, k2 = int(c["in_ktdia"]), st["kcon1"], st["kcon2"]
            P = {k: jnp.asarray(pad(c[f"in_{k}"])) for k in
                 ("pten", "pqen", "puen", "pven", "pvervel", "pgeo", "paph", "pgeoh", "pap")}
            lev = jnp.arange(K + 1)
            qs = jnp.where(lev >= ktdia, T.icon_satur_qsat(th, P["pten"], P["pap"], P["pqen"]), P["pqen"])
            checks.append((f"{arm} {s} pqsen", same(qs[:, 1:], c["pqsen"])))

            def col(pten, pqen, pqsen, puen, pven, pvervel, pgeo, paph, pgeoh, qhfl, ahfs, fac, mtn, land, lake):
                a = C.icon_cuinin(th, K, ktdia, k2, pten, pqen, pqsen, puen, pven, pvervel, pgeo, paph, pgeoh)
                b = C.icon_cubasen(th, K, ktdia, k1, k2, a["ptenh"], a["pqenh"], pgeoh, paph, qhfl, ahfs,
                                   pten, pqen, pqsen, a["ptu"], a["pqu"], a["plu"], a["klab"],
                                   entrorg=st["entrorg"], fac_entrorg=fac, entstpc1=st["entstpc1"],
                                   entstpc2=st["entstpc2"], rdepths=st["rdepths"], texc=st["texc"],
                                   qexc=st["qexc"],
                                   # CUBASEN uses mtnmask solely in zredfac = 1 / (1 + mtnmask).
                                   mtnmask=0.0 if mutant == "cubasen_zredfac" else mtn,
                                   ldland=land, ldlake=lake)
                return a, b
            a, b = jax.jit(jax.vmap(col))(
                P["pten"], P["pqen"], qs, P["puen"], P["pven"], P["pvervel"], P["pgeo"], P["paph"],
                P["pgeoh"], jnp.asarray(c["in_pqhfl"][:, -1]), jnp.asarray(c["in_pahfs"][:, -1]),
                jnp.asarray(c["in_fac_entrorg"]), jnp.asarray(c["in_mtnmask"]),
                jnp.asarray(c["in_ildland"] != 0), jnp.asarray(c["in_ildlake"] != 0))
            for k, o in CUININ.items():
                v = a[k] if a[k].ndim == 1 else a[k][:, 1:]
                checks.append((f"{arm} {s} cuinin {k}", same(v, c[f"cb_{o}"])))
            for k, o in CUBASEN.items():
                v = b[k] if b[k].ndim == 1 else b[k][:, 1:]
                checks.append((f"{arm} {s} cubasen {k}", same(v, c[f"cb_{o}"])))
    return checks


# mo_nwp_tuning_config defaults (tune_detrainment_profile, tune_entrainment_profile)
RDETRAIN, RENTRAIN = (1.0, 0.0), (1.3, 1.0)
ASCN_OUT = {"ptenh": "ztenh", "pqenh": "zqenh", "ldcum": "ldcum", "ktype": "ktype", "klab": "ilab",
            "ptu": "ptu", "pqu": "pqu", "plu": "plu", "plrain": "zlrain", "pmfu": "pmfu",
            "pmfub": "zmfub", "plglac": "zlglac", "pmfus": "zmfus", "pmfuq": "zmfuq",
            "pmful": "zmful", "plude": "plude", "pdmfup": "zdmfup", "pdmfen": "zdmfen",
            "kcbot": "kcbot", "kctop": "kctop", "kctop0": "ictop0", "pmfude_rate": "pmfude_rate",
            "pkineu": "zkineu", "pwmean": "pwmean"}


def trace_cases(tdir):
    for arm in ARMS:
        th = T.icon_thermo() if arm.startswith("N") else T.lego_thermo()
        for s in SETS:
            yield arm, s, th, np.load(tdir / f"{arm}_{s}_trace.npz")


def cuascn_stage(tdir, state_dir, mutant):
    """Each CUASCN call of CUMASTRN on the oracle's own inputs (trace dumps), every arm/set."""
    if mutant == "cuascn_detr":   # RH-shaped detrainment offset 1.6 -> 1.5: must fail
        A.ZDETR_RH = 1.5
    checks = []
    for arm, s, th, tr in trace_cases(tdir):
        st = json.loads(str(np.load(state_dir / f"{arm}_{s}.npz")["state"]))
        if "cuascn_1_pre.klev" not in tr.files:
            raise SystemExit(f"{arm} {s}: CUASCN call 1 missing from trace")
        for call in [c for c in (1, 2) if f"cuascn_{c}_pre.klev" in tr.files]:
            pre = lambda k: tr[f"cuascn_{call}_pre.{k}"]  # noqa: E731
            post = lambda k: tr[f"cuascn_{call}_post.{k}"]  # noqa: E731
            K, ktdia = int(pre("klev")), int(pre("ktdia"))
            p = dict(mfcfl=float(pre("phy_params.mfcfl")), entrorg=float(pre("phy_params.entrorg")),
                     detrpen=float(pre("phy_params.detrpen")), rprcon=float(pre("phy_params.rprcon")),
                     lmfmid=bool(pre("phy_params.lmfmid")), rmflic=st["rmflic"], rmflia=st["rmflia"],
                     rmfcmin=st["rmfcmin"], rmfcmax=st["rmfcmax"], entshalp=st["entshalp"],
                     rdetrain=RDETRAIN, rentrain=RENTRAIN, capethresh=float(pre("tune_capethresh")))
            need(not pre("phy_params.lgrayzone_deepconv"))
            arr = {k: jnp.asarray(pad(pre(k))) for k in
                   ("ztenh", "zqenh", "pten", "pqen", "pqsen", "plitot", "pgeo", "pgeoh", "pap",
                    "paph", "pvervel", "ptu", "pqu", "plu")}
            arr["ilab"] = jnp.asarray(pad(pre("ilab")))
            sc = {k: jnp.asarray(pre(k)) for k in ("zwubase", "zmfub", "pcape", "kcbot", "ictop0",
                                                   "idpl", "ktype", "fac_entrorg")}
            for k in ("ldland", "ldlake", "ldcum"):
                sc[k] = jnp.asarray(pre(k) != 0)

            def col(a, c):
                return A.icon_cuascn(th, K, ktdia, float(pre("ptsphy")), p, a["ztenh"], a["zqenh"],
                                     a["pten"], a["pqen"], a["pqsen"], a["plitot"], a["pgeo"],
                                     a["pgeoh"], a["pap"], a["paph"], a["pvervel"], c["zwubase"],
                                     c["ldland"], c["ldlake"], c["ldcum"], c["ktype"], a["ilab"],
                                     a["ptu"], a["pqu"], a["plu"], c["zmfub"], c["pcape"], c["kcbot"],
                                     c["ictop0"], c["idpl"], c["fac_entrorg"])
            o = jax.jit(jax.vmap(col))(arr, sc)
            for k, nm in ASCN_OUT.items():
                v = o[k] if o[k].ndim == 1 else o[k][:, 1:]
                checks.append((f"{arm} {s} cuascn{call} {k}", same(v, post(nm))))
    return checks


DLFS_OUT = {"ptd": "ztd", "pqd": "zqd", "pmfd": "pmfd", "pmfds": "zmfds", "pmfdq": "zmfdq",
            "pdmfdp": "zdmfdp", "prfl": "zrfl", "kdtop": "idtop", "lddraf": "llddraf"}
DDRAF_OUT = {"ptd": "ztd", "pqd": "zqd", "pmfd": "pmfd", "pmfds": "zmfds", "pmfdq": "zmfdq",
             "pdmfdp": "zdmfdp", "prfl": "zrfl", "pmfdde_rate": "pmfdde_rate", "pkined": "zkined",
             "pvbuo": "zvbuo"}


def cudescn_stage(tdir, state_dir, mutant):
    """CUDLFSN and CUDDRAFN on the oracle's own inputs (trace dumps), every arm/set."""
    if mutant == "cuddrafn_entr":   # downdraught entrainment floor 0.3 -> 0.31: must fail
        D.ZDD_ENTR_MIN = 0.31
    checks = []
    for arm, s, th, tr in trace_cases(tdir):
        st = json.loads(str(np.load(state_dir / f"{arm}_{s}.npz")["state"]))
        pre = lambda r, k: tr[f"{r}_1_pre.{k}"]  # noqa: E731
        post = lambda r, k: tr[f"{r}_1_post.{k}"]  # noqa: E731
        K, ktdia = int(pre("cudlfsn", "klev")), int(pre("cudlfsn", "ktdia"))
        need(not pre("cudlfsn", "phy_params.lconv_cdnc_interp"))
        P = lambda r, ks: {k: jnp.asarray(pad(pre(r, k))) for k in ks}  # noqa: E731
        a = P("cudlfsn", ("ztenh", "zqenh", "pten", "pqsen", "pgeo", "pgeoh", "paph", "ptu", "pqu",
                          "ztd", "zqd", "pmfd", "zmfds", "zmfdq", "zdmfdp"))
        c = {k: jnp.asarray(pre("cudlfsn", k)) for k in ("kcbot", "kctop", "zmfub", "zrfl", "fac_rmfdeps")}
        for k in ("ldcum", "ldland", "ldlake"):
            c[k] = jnp.asarray(pre("cudlfsn", k) != 0)
        pd = dict(rmfdeps=st["rmfdeps"], rmfdeps_ocean=st["rmfdeps_ocean"])

        def lfs(a, c):
            return D.icon_cudlfsn(th, K, ktdia, pd, c["kcbot"], c["kctop"], c["ldcum"], a["ztenh"],
                                  a["zqenh"], a["pten"], a["pqsen"], a["pgeo"], a["pgeoh"], a["paph"],
                                  a["ptu"], a["pqu"], c["zmfub"], c["zrfl"], a["ztd"], a["zqd"],
                                  a["pmfd"], a["zmfds"], a["zmfdq"], a["zdmfdp"], c["ldland"],
                                  c["ldlake"], c["fac_rmfdeps"])
        o = jax.jit(jax.vmap(lfs))(a, c)
        for k, nm in DLFS_OUT.items():
            v = o[k] if o[k].ndim == 1 else o[k][:, 1:]
            checks.append((f"{arm} {s} cudlfsn {k}", same(v, post("cudlfsn", nm))))
        a = P("cuddrafn", ("ztenh", "zqenh", "pgeo", "pgeoh", "paph", "ztd", "zqd", "pmfu", "pmfd",
                           "zmfds", "zmfdq", "zdmfdp"))
        c = {k: jnp.asarray(pre("cuddrafn", k)) for k in ("k950", "zrfl")}
        c["llddraf"] = jnp.asarray(pre("cuddrafn", "llddraf") != 0)
        pq = dict(entrdd=float(pre("cuddrafn", "phy_params.entrdd")), rmfcmin=st["rmfcmin"])

        def dd(a, c):
            return D.icon_cuddrafn(th, K, ktdia, pq, c["k950"], c["llddraf"], a["ztenh"], a["zqenh"],
                                   a["pgeo"], a["pgeoh"], a["paph"], c["zrfl"], a["ztd"], a["zqd"],
                                   a["pmfu"], a["pmfd"], a["zmfds"], a["zmfdq"], a["zdmfdp"])
        o = jax.jit(jax.vmap(dd))(a, c)
        for k, nm in DDRAF_OUT.items():
            v = o[k] if o[k].ndim == 1 else o[k][:, 1:]
            checks.append((f"{arm} {s} cuddrafn {k}", same(v, post("cuddrafn", nm))))
    return checks


FLX_OUT = {"pqsen": "pqsen", "ktype": "ktype", "lddraf": "llddraf", "pmfu": "pmfu", "pmfd": "pmfd",
           "pmfus": "zmfus", "pmfds": "zmfds", "pmfuq": "zmfuq", "pmfdq": "zmfdq", "pmful": "zmful",
           "plude": "plude", "pdmfup": "zdmfup", "pdmfdp": "zdmfdp", "pdpmel": "zdpmel",
           "plglac": "zlglac", "pmflxr": "pmflxr", "pmflxs": "pmflxs", "prain": "prain",
           "pmfdde_rate": "pmfdde_rate"}


def cuflxn_stage(tdir, state_dir, mutant):
    """CUFLXN on the oracle's own inputs (trace dumps), every arm/set."""
    if mutant == "cuflxn_wetb":   # wet-bulb fit coefficient 40.637 -> 40.0: must fail
        F.ZTW4 = 40.0
    checks = []
    for arm, s, th, tr in trace_cases(tdir):
        st = json.loads(str(np.load(state_dir / f"{arm}_{s}.npz")["state"]))
        pre = lambda k: tr[f"cuflxn_1_pre.{k}"]  # noqa: E731
        post = lambda k: tr[f"cuflxn_1_post.{k}"]  # noqa: E731
        K, ktdia = int(pre("klev")), int(pre("ktdia"))
        need(not pre("phy_params.lmfdsnow") and not pre("phy_params.lconv_cdnc_interp"))
        p = {k: float(pre(f"phy_params.{k}")) for k in
             ("mfcfl", "rhebc_land", "rhebc_ocean", "rcucov", "rhebc_land_trop", "rhebc_ocean_trop",
              "rcucov_trop")}
        p.update(rtaumel=st["rtaumel"], rcpecons=st["rcpecons"])
        AR = ("pten", "pqen", "pqsen", "ztenh", "zqenh", "paph", "pap", "pgeoh", "pmfu", "pmfd", "zmfus",
              "zmfds", "zmfuq", "zmfdq", "zmful", "plude", "zdmfup", "zdmfdp", "zdpmel", "zlglac",
              "pmflxr", "pmflxs", "pmfdde_rate")
        a = {k: jnp.asarray(pad(pre(k))) for k in AR}
        c = {k: jnp.asarray(pre(k)) for k in ("trop_mask", "kcbot", "kctop", "idtop", "ktype")}
        for k in ("ldland", "ldlake", "ldcum", "llddraf"):
            c[k] = jnp.asarray(pre(k) != 0)

        def col(a, c):
            return F.icon_cuflxn(th, K, ktdia, float(pre("ptsphy")), p, c["trop_mask"], a["pten"],
                                 a["pqen"], a["pqsen"], a["ztenh"], a["zqenh"], a["paph"], a["pap"],
                                 a["pgeoh"], c["ldland"], c["ldlake"], c["ldcum"], c["kcbot"],
                                 c["kctop"], c["idtop"], c["ktype"], c["llddraf"], a["pmfu"], a["pmfd"],
                                 a["zmfus"], a["zmfds"], a["zmfuq"], a["zmfdq"], a["zmful"], a["plude"],
                                 a["zdmfup"], a["zdmfdp"], a["zdpmel"], a["zlglac"], a["pmflxr"],
                                 a["pmflxs"], a["pmfdde_rate"])
        o = jax.jit(jax.vmap(col))(a, c)
        for k, nm in FLX_OUT.items():
            v = o[k] if o[k].ndim == 1 else o[k][:, 1:]
            checks.append((f"{arm} {s} cuflxn {k}", same(v, post(nm))))
        checks.append((f"{arm} {s} cuflxn itopm2", int(post("itopm2")) == 2))
    return checks


def cutend_stage(tdir, state_dir, mutant):
    """CUDTDQN and CUDUDV (with CUBIDIAG) on the oracle's own inputs, every arm/set."""
    if mutant == "cutend_rmfsol":   # implicit-solver weight 1 -> 0.999: must fail
        F.RMFSOL = 0.999
    checks = []
    for arm, s, th, tr in trace_cases(tdir):
        for r, ar, sc, outs in (
                ("cudtdqn", ("paph", "pgeoh", "pgeo", "pten", "ztenh", "pqen", "zqenh", "pqsen", "zlglac",
                             "plude", "pmfu", "pmfd", "zmfus", "zmfds", "zmfuq", "zmfdq", "zmful", "zdmfup",
                             "zdpmel", "ptent", "ptenq", "penth"), ("kctop", "idtop"), ("ptent", "ptenq", "penth")),
                ("cududv", ("paph", "puen", "pven", "zmfuus", "zmfdus", "zuu", "zud", "zvu", "zvd", "ptenu",
                            "ptenv"), ("kctop",), ("ptenu", "ptenv"))):
            if f"{r}_1_pre.klev" not in tr.files:
                raise SystemExit(f"{arm} {s}: {r} missing from trace")
            pre = lambda k: tr[f"{r}_1_pre.{k}"]  # noqa: E731
            K, ktdia, dt = int(pre("klev")), int(pre("ktdia")), float(pre("ptsphy"))
            a = [jnp.asarray(pad(pre(k))) for k in ar]
            c = [jnp.asarray(pre(k)) for k in sc] + [jnp.asarray(pre("ldcum") != 0)]
            if r == "cudtdqn":
                c.append(jnp.asarray(pre("llddraf") != 0))
                # CUDTDQN reads PSNDE only where LDCUM and KTDIA+1 <= JK < KLEV (:847-899)
                need(not np.any(pre("psnde")[pre("ldcum") != 0, ktdia:K - 1]),
                     "psnde nonzero where read: lmfdsnow path")
                f = lambda c, a: F.icon_cudtdqn(th, K, ktdia, dt, *c, *a)  # noqa: E731
            else:
                f = lambda c, a: F.icon_cududv(th, K, ktdia, dt, *c, *a)  # noqa: E731
            o = jax.jit(jax.vmap(f))(c, a)
            for k in outs:
                checks.append((f"{arm} {s} {r} {k}", same(o[k][:, 1:], tr[f"{r}_1_post.{k}"])))
    return checks


# oracle_wrapper.f90 set_tuning_defaults: tune_rcapqadv
RCAPQADV = 0.0
BOOLS = {"ildland": "ldland", "ildlake": "ldlake", "ildshcv": "ldshcv", "ildcum": "ldcum"}


def cumastrn_cases(fix, tdir, sets):
    """(name, th, K, ktdia, ptsphy, p, x, outs) for every arm and set: CUMASTRN inputs and
    outputs as banked; the parameters from the ported SUCUMF (vote U5c), checked bitwise
    against the oracle state and trace first (sucumf_check)."""
    for arm in ARMS:
        th = T.icon_thermo() if arm.startswith("N") else T.lego_thermo()
        for s in sets:
            c = np.load(fix / f"{arm}_{s}.npz")
            tr = np.load(tdir / f"{arm}_{s.split('_')[0]}_trace.npz")
            p, bad = sucumf_check(th, c, tr)
            if bad:
                raise SystemExit(f"SUCUMF port differs from the oracle state on {arm} {s}: {bad}")
            x, outs = {}, {}
            for k in c.files:
                if k.startswith("in_") and k not in ("in_ktdia", "in_pmean"):
                    v = c[k]
                    nm = BOOLS.get(k[3:], k[3:])
                    v = v != 0 if k[3:] in BOOLS else v
                    x[nm] = jnp.asarray(pad(v) if v.ndim == 2 else v)
                elif k.startswith("out_"):
                    outs[k[4:]] = c[k]
            yield (f"{arm} {s}", th, c["in_pten"].shape[1], int(c["in_ktdia"]), float(c["ptsphy"]),
                   p, x, outs)


def sucumf_check(th, c, tr):
    """Vote U5a: the ported SUCUMF on the fixture's rsltn/pmean vs every SUCUMF scalar of the
    oracle state (bitwise), lmfmid/capethresh vs the trace and the profiles/rcapqadv vs the
    wrapper's values.  Returns (port p, list of differing keys)."""
    st = json.loads(str(c["state"]))
    p = M.icon_sucumf(float(c["rsltn"]), np.asarray(c["in_pmean"]), th.RG)
    ref = {k: st[k] for k in STATE_R[STATE_R.index("tau"):] + ["kcon1", "kcon2"]}
    ref.update(lmfmid=bool(tr["cuascn_1_pre.phy_params.lmfmid"]), rdetrain=RDETRAIN,
               rentrain=RENTRAIN, capethresh=float(tr["cuascn_1_pre.tune_capethresh"]),
               rcapqadv=RCAPQADV)
    same_bits = lambda a, b: (np.asarray(a, np.float64).tobytes() == np.asarray(b, np.float64).tobytes())  # noqa: E731
    return p, [k for k, v in ref.items() if k not in p or not same_bits(p[k], v)]


def sucumf_stage(fix, tdir, mutant):
    """Vote U5a/b: SUCUMF scalars, every fixture file (4 arms x 3 pmean profiles)."""
    if mutant == "sucumf_zres":   # 20 km resolution threshold -> 19 km
        M.ZRES_THRESH = 19.0e3
    checks = []
    for arm in ARMS:
        th = T.icon_thermo() if arm.startswith("N") else T.lego_thermo()
        for s in SETS:
            c = np.load(fix / f"{arm}_{s}.npz")
            _, bad = sucumf_check(th, c, np.load(tdir / f"{arm}_{s}_trace.npz"))
            checks.append((f"{arm} {s} sucumf {bad}", not bad))
    return checks


INV = []
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_oracle import UNDEFINED  # noqa: E402  shared with the oracle controls (vote F5)
from oracle import STATE_R  # noqa: E402  the oracle state's names (SUCUMF check)


def invariants(name, K, ktdia, p, x, o):
    """Vote H1: structural invariants of the port's CUMASTRN outputs."""
    o = {k: np.asarray(v) for k, v in o.items()}
    ld, kt, kc, kb = o["ldcum"], o["kctop"], o["kcbot"], o["ktype"]
    k0 = max(ktdia, p["kcon2"])
    return [
        (f"{name} inv levels", bool(np.all(~ld | ((ktdia + 1 <= kt) & (kt <= kc) & (kc <= K - 1))))),
        (f"{name} inv ktype", bool(np.all(~ld | np.isin(kb, (1, 2, 3))))),
        (f"{name} inv pmfu>=0", bool(np.all(o["pmfu"][:, ktdia:] >= 0.0))),
        (f"{name} inv pmfd<=0", bool(np.all(o["pmfd"][:, ktdia:] <= 0.0))),
        (f"{name} inv precip fluxes>=0", bool(np.all(o["pmflxr"][:, ktdia + 1:] >= 0.0)
                                              and np.all(o["pmflxs"][:, ktdia + 1:] >= 0.0)
                                              and np.all(o["prain"] >= 0.0))),
        (f"{name} inv finite", all(bool(np.all(np.isfinite(v))) for v in o.values()
                                   if v.dtype.kind == "f")),
        (f"{name} inv k700/k950 in MSEE range",
         all(bool(np.all((np.asarray(x[k]) >= k0) & (np.asarray(x[k]) <= K))) for k in ("k700", "k950"))),
    ]


BUD = []


def budgets(name, th, K, ktdia, x, o):
    """Votes S11/H7/E1-E3: per-case column budgets of the port's CUMASTRN (fp64).
    Returns (name, water residual / max column drying, enthalpy residuals per column,
    max column heating, KE pairing residual / max column dissipation heating).
    Water: vapour tendency + detrained condensate (rho tendencies x dz) + surface
    rain/snow flux.  Enthalpy (frame cp dT + Lv dq - Lf (detrained ice + surface snow)):
    does not close (finding, E2).  KE pairing: column cp x LMFUVDIS heating + column
    u du + v dv (E3)."""
    a = {k: np.asarray(v) for k, v in o.items()}
    xi = {k: np.asarray(v) for k, v in x.items()}
    g = th.RG
    lv = np.arange(K + 1) >= ktdia
    sl = (slice(None), slice(1, K + 1))
    dp = np.diff(xi["paph"][:, 1:], axis=1)
    dz = xi["zdgeoh"][sl] / g
    w = lambda f: (f[sl] * lv[1:])  # noqa: E731
    dq = w(a["ptenq"] - xi["ptenq"])
    dt = w(a["ptent"] - xi["ptent"])
    du, dv = w(a["ptenu"] - xi["ptenu"]), w(a["ptenv"] - xi["ptenv"])
    col_q = np.sum(dq * dp, 1) / g
    liq = np.sum(w(a["ptenrhol"] - xi["ptenrhol"]) * dz, 1)
    ice = np.sum(w(a["ptenrhoi"] - xi["ptenrhoi"]) * dz, 1)
    rain, snow = a["pmflxr"][:, K + 1], a["pmflxs"][:, K + 1]
    water = col_q + liq + ice + rain + snow
    heat = np.sum(th.RCPD * dt * dp, 1) / g
    ke = np.sum((xi["puen"][sl] * du + xi["pven"][sl] * dv) * dp, 1) / g
    enth = heat + th.RLVTT * col_q - (th.RLSTT - th.RLVTT) * (ice + snow)
    dis = np.sum(th.RCPD * w(a["dtdt_uvdis"]) * dp, 1) / g
    r = lambda res, sc: float(np.max(np.abs(res)) / max(np.max(np.abs(sc)), 1e-300))  # noqa: E731
    return name, r(water, col_q), enth, float(np.max(np.abs(heat))), r(dis + ke, dis)


def cumastrn_gaps(fix, tdir, sets=SETS):
    """RULE 5 smooth glue (hard_switches=False) vs the oracle, per case, output and column
    (vote G8): max over levels |port - oracle| / max(max |oracle| over the case, 1e-300)."""
    out = []
    for name, th, K, ktdia, dt, p, x, outs in cumastrn_cases(fix, tdir, sets):
        o = jax.jit(jax.vmap(lambda x: M.icon_cumastrn(th, K, ktdia, dt, p, x, hard_switches=False)))(x)
        INV.extend(invariants(name + " smooth", K, ktdia, p, x, o))
        BUD.append(("smooth",) + budgets(name, th, K, ktdia, x, o))
        for k, ref in outs.items():
            if k in UNDEFINED:
                continue
            v = np.asarray(o[BOOLS.get(k, k)])
            v = (v.astype(np.int32) if k in BOOLS else v)
            v = v if v.ndim == 1 else v[:, 1:]
            sc = max(float(np.max(np.abs(ref))) if ref.size else 0.0, 1e-300)
            d = np.abs(v.astype(float) - ref).reshape(ref.shape[0], -1).max(axis=1)
            out.extend((f"{name} {k} c{c}", float(dc) / sc) for c, dc in enumerate(d))
    return out


GLUE_FLOATS = ("ptent", "ptenq", "ptenu", "ptenv", "ptenrhoq", "ptenrhol", "ptenrhoi", "pmfu",
               "pmfd", "pmfude_rate", "pmfdde_rate", "ptu", "pqu", "plu", "pcore", "pmflxr",
               "pmflxs", "prain", "pdtke_con", "pcape", "pvddraf", "peis", "dtdt_uvdis")


def cumastrn_grads(fix, tdir, sets=SETS, eps=1e-6, hard=False):
    """Votes S10/G9, whole glue at the smooth default: reverse-mode gradient of
    L = sum over every float output (GLUE_FLOATS) of its sum / its max |value| w.r.t.
    (T, q, u, v), finite in every case, nonzero in convecting ones; and a central finite difference of
    L along a fixed random relative direction (step eps x |field|) vs the gradient, rel.
    error reported per case (the structural level/flag switches stay hard, so a step crossing one of them
    may disagree: reported, not asserted)."""
    out = []
    rng = np.random.default_rng(0)
    for name, th, K, ktdia, dt, p, x, outs in cumastrn_cases(fix, tdir, sets):
        keys = ("pten", "pqen", "puen", "pven")

        def run(v, x=x, th=th, K=K, ktdia=ktdia, dt=dt, p=p):
            return jax.vmap(lambda xx: M.icon_cumastrn(th, K, ktdia, dt, p, xx, hard_switches=hard))(
                dict(x, **dict(zip(keys, v))))
        o0 = jax.jit(run)(tuple(x[k] for k in keys))
        # every float output the glue writes, each scaled by its own max (vote G9)
        wts = {k: 1.0 / max(float(jnp.max(jnp.abs(o0[k]))), 1e-30) for k in GLUE_FLOATS}

        def loss(v, run=run, wts=wts):
            o = run(v)
            return sum(jnp.sum(o[k]) * c for k, c in wts.items())
        v0 = tuple(x[k] for k in keys)
        L, gr = jax.jit(jax.value_and_grad(loss))(v0)
        # model levels 1..K only: index 0 is the 1-based padding, not a model variable
        fin = all(bool(jnp.all(jnp.isfinite(g[:, 1:]))) for g in gr)
        nz = any(bool(jnp.any(g[:, 1:] != 0.0)) for g in gr)
        if not fin:   # localise: which outputs carry a non-finite gradient
            for k in GLUE_FLOATS:
                gk = jax.jit(jax.grad(lambda v, k=k: jnp.sum(run(v)[k])))(v0)
                bad = [kk for kk, g in zip(keys, gk) if not bool(jnp.all(jnp.isfinite(g[:, 1:])))]
                if bad:
                    print(f"GRAD-NONFINITE {name} d {k} / d {bad}")
        # relative perturbation (q stays positive); padding index 0 untouched
        d = tuple((v * jnp.asarray(rng.normal(size=v.shape)) * eps).at[:, 0].set(0.0) for v in v0)
        fl = jax.jit(loss)
        fd = (fl(tuple(a + b for a, b in zip(v0, d))) - fl(tuple(a - b for a, b in zip(v0, d)))) / 2.0
        ad = sum(jnp.sum(g[:, 1:] * b[:, 1:]) for g, b in zip(gr, d))
        rel = float(jnp.abs(fd - ad) / jnp.maximum(jnp.abs(ad), 1e-300))
        conv = bool(np.any(outs["ildcum"]))
        out.append((name, fin, nz, conv, rel))
    return out


def cumastrn_scales(fix, tdir, sets=SETS):
    """Per-class smooth-window scales of the glue (vote S2) and the callees (vote R4), by the
    IFS port's recorder; callee classes are tagged [module]."""
    sys.path.insert(0, str(REPO / "scripts" / "validate" / "oracle" / "bechtold_ifs"))
    import switch_scales as S

    def run():
        for name, th, K, ktdia, dt, p, x, outs in cumastrn_cases(fix, tdir, sets):
            jax.vmap(lambda x: M.icon_cumastrn(th, K, ktdia, dt, p, x))(x)
    mods = {"": M, "[_icon_cuinit]": C, "[_icon_cuascn]": A, "[_icon_cudescn]": D,
            "[_icon_cuflxn]": F}
    samples = S.measure(None, run=run, modules=tuple(mods.values()), main=M)
    for c, (v, n) in sorted(S.p2(samples).items()):
        base, _, tag = c.partition("[")
        w = getattr(mods["[" + tag if tag else ""], "_W_" + base)
        print(f"_S_{c} = {v:.3g}  (n = {n}); samples inside the current window "
              f"(|x| < {w:.3g}): {int(np.sum(samples[c] < w))}")


def cumastrn_stage(fix, tdir, mutant, sets=SETS):
    """CUMASTRN chained end to end (every callee the port's own) vs the oracle outputs."""
    if mutant == "cumastrn_ddlim":   # downdraught/updraught stability limit 0.98 -> 0.97
        M.ZDD_LIM = 0.97
    checks = []
    for name, th, K, ktdia, dt, p, x, outs in cumastrn_cases(fix, tdir, sets):
        o = jax.jit(jax.vmap(lambda x: M.icon_cumastrn(th, K, ktdia, dt, p, x)))(x)
        INV.extend(invariants(name, K, ktdia, p, x, o))
        BUD.append(("hard",) + budgets(name, th, K, ktdia, x, o))
        for k, ref in outs.items():
            if k in UNDEFINED:
                continue
            v = o[BOOLS.get(k, k)]
            v = np.asarray(v).astype(np.int32) if k in BOOLS else np.asarray(v)
            checks.append((f"{name} cumastrn {k}", same(v if v.ndim == 1 else v[:, 1:], ref)))
    return checks


def use_libm():
    T._exp = transcendentals._libm_exp
    C._pow = transcendentals._libm_pow
    LPI._pow = lambda a, b: transcendentals._libm_pow(*jnp.broadcast_arrays(a, b))
    LPI._tanh = transcendentals._libm_tanh


def lightning_glue_cases(fix, tdir, *, hard):
    """Run optional diagnostics on the existing in-block, alone and fuzz banks."""
    from run_oracle import lightning_cases

    @lru_cache(None)
    def compile_case(th, k, ktdia, dt, params):
        def column(x):
            out = M.icon_cumastrn(th, k, ktdia, dt, dict(params), x, l_lpi=True, l_lfd=True,
                                  hard_switches=True if hard else None)
            return out if hard else {key: out[key] for key in ("lpi", "koi", "mlpi", "lfd")}

        return jax.jit(jax.vmap(column))

    paths = list(lightning_cases(fix.parent))
    for folder in (fix, fix.parent / "extra"):
        sets = sorted({case.stem.split("_", 1)[1] for case in paths if case.parent == folder})
        for name, th, k, ktdia, dt, p, x, outs in cumastrn_cases(folder, tdir, sets):
            result = compile_case(th, k, ktdia, dt, tuple(p.items()))(x)
            yield name.replace(" ", "_"), result, outs


def lightning_e2e(bank, fix, tdir):
    """Check both diagnostics and all original outputs with lightning enabled."""
    from run_oracle import same as strict_same

    checks = {"lightning": [], "other": []}
    with np.load(bank / "lightning_e2e.npz") as data:
        diagnostics = set(data.files)
        for label, result, outs in lightning_glue_cases(fix, tdir, hard=True):
            for key, expected in outs.items():
                if key in UNDEFINED:
                    continue
                target = f"{label}.{key}"
                diagnostic = target in diagnostics
                if diagnostic:
                    expected = data[target]
                v = np.asarray(result[BOOLS.get(key, key)])
                if key in BOOLS:
                    v = v.astype(np.int32)
                checks["lightning" if diagnostic else "other"].append(
                    (target, strict_same(v if v.ndim == 1 else v[:, 1:], expected))
                )
    return checks


def lightning_direct_cases(bank):
    from oracle import LIGHTNING_OUT

    with np.load(bank / "lightning_direct.npz") as data:
        for label in sorted({key.split(".")[0] for key in data.files}):
            th = T.icon_thermo() if label.startswith("N") else T.lego_thermo()
            ins = {k.split(".in_")[1]: data[k] for k in data.files if k.startswith(label + ".in_")}
            ins = {key: jnp.asarray(pad(v) if v.ndim == 2 else v) for key, v in ins.items()}
            outs = {key: data[f"{label}.out_{key}"] for keys in LIGHTNING_OUT.values() for key in keys}
            yield label, th, ins, outs


def lightning_direct_run(th, ins, *, hard, widths=None):
    from oracle import LIGHTNING_ARGS, LIGHTNING_OUT

    widths = {} if widths is None else widths
    sm = IfsSmooth(hard)
    stages = {"lpi": LPI.icon_cucalclpi, "mlpi": LPI.icon_cucalcmlpi, "lfd": LFD.icon_cucalclfd}
    result = {}
    for stage, fn in stages.items():
        args = [ins[name] for name in LIGHTNING_ARGS[stage]]
        out = jax.vmap(lambda *x: fn(th, *x, sm=sm, **widths.get(stage, {})))(*args)
        result.update(zip(LIGHTNING_OUT[stage], out if isinstance(out, tuple) else (out,)))
    return result


def lightning_direct(bank):
    return [
        (f"{name}.{key}", same(v, expected[key]))
        for name, th, ins, expected in lightning_direct_cases(bank)
        for key, v in lightning_direct_run(th, ins, hard=True).items()
    ]


def foe_v_cases(bank):
    with np.load(bank / "foe_v.npz") as data:
        for arm in ARMS:
            th = T.icon_thermo() if arm.startswith("N") else T.lego_thermo()
            yield arm, th, jnp.asarray(data[f"{arm}.t"]), {
                key.split(".")[1]: data[key] for key in data.files
                if key.startswith(arm + ".") and not key.endswith(".t")
            }


def foe_v_run(th, t, *, hard, mutant=None):
    sm = None if hard else IfsSmooth(False)
    el = T.foeles_v(th._replace(R4LES=th.R4IES) if mutant == "foeles_r4ies" else th, t)
    ei = T.foeies_v(th, t)
    exp1, exp2 = T._exp(el), T._exp(ei)
    return dict(foedelta=T.foedelta(th, t, sm), foeldcp=T.foeldcp(th, t, sm),
                foeles_v=el, foeies_v=ei, foeewm_v=T.foeewm_v(th, t, exp1, exp2, sm),
                foeewmcu_v=T.foeewmcu_v(th, t, exp1, exp2, sm))


def foe_v_stage(bank, mutant):
    return [(f"{arm}.{key}", same(v, expected[key]))
            for arm, th, t, expected in foe_v_cases(bank)
            for key, v in jax.jit(lambda t: foe_v_run(th, t, hard=True, mutant=mutant))(t).items()]


def lightning_scales(bank):
    """R4 recorder on banked direct operands, including the added branch cases."""
    sys.path.insert(0, str(REPO / "scripts/validate/oracle/bechtold_ifs"))
    from switch_scales import measure, p2

    # The exported width defaults are Python keyword defaults. Pass the recorder's
    # temporary widths explicitly while tracing, so each site keeps its own class.
    def run():
        widths = {
            "lpi": dict(t_low_width=LPI._W_T_LPI_LOW, t_high_width=LPI._W_T_LPI_HIGH,
                        snow_root_width=LPI._W_SNOW, ice_root_width=LPI._W_ICE,
                        liquid_root_width=LPI._W_LIQUID),
            "mlpi": dict(p800_width=LPI._W_P_800, p500_width=LPI._W_P_500, p700_width=LPI._W_P_700,
                         surface800_width=LPI._W_PS_800, surface500_width=LPI._W_PS_500,
                         lpi_width=LPI._W_LPI, min_width=LPI._W_AB, power_width=LPI._W_POWER),
            "lfd": dict(t_low_width=LFD._W_T_LFD_LOW, t_high_width=LFD._W_T_LFD_HIGH,
                        cape_width=LFD._W_CAPE, base_width=LFD._W_BASE),
        }
        # An infinitesimal transition retains hard operands except at exact ties.
        # Measure thresholds independently of accumulated end-to-end smooth changes.
        for name, th, ins, _ in lightning_direct_cases(bank):
            if name.endswith("_EDGES"):
                # The final eight columns probe widths after calibration.
                ins = {key: value[:12] for key, value in ins.items()}
            lightning_direct_run(th, ins, hard=False, widths=widths)

    samples = measure(None, run=run, modules=(LPI, LFD), main=LPI,
                      unary=((LPI, "sqrt_c1", 1), (LPI, "_power_c1", 2), (LFD, "sqrt_c1", 1)))
    return p2(samples)


def _column_gaps(v, hard):
    diff = np.abs(np.asarray(v) - hard)
    rel = np.divide(diff, np.abs(hard), out=np.zeros_like(diff), where=hard != 0.0)
    return {"abs": diff.tolist(), "rel": rel.tolist()}


def lightning_gaps(bank):
    """Smooth-minus-hard gaps for direct calls per column and FOE temperature."""
    table = {}
    for case, th, x, expected in lightning_direct_cases(bank):
        values = lightning_direct_run(th, x, hard=False)
        table[case] = {k: _column_gaps(values[k], v) for k, v in expected.items()}
    for arm, th, t, expected in foe_v_cases(bank):
        values = jax.jit(lambda t: foe_v_run(th, t, hard=False))(t)
        table[arm] = {k: _column_gaps(values[k], v) for k, v in expected.items()}
    return table


def lightning_glue_gaps(bank, fix, tdir):
    """Default smooth CUMASTRN diagnostics minus the hard oracle, column by column."""
    with np.load(bank / "lightning_e2e.npz") as data:
        return {label: {k: _column_gaps(v, data[f"{label}.{k}"]) for k, v in result.items()}
                for label, result, _ in lightning_glue_cases(fix, tdir, hard=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fix", type=Path)
    ap.add_argument("--libm-exp", action="store_true")
    ap.add_argument("--mutant", choices=["satur_openifs", "cubasen_zmix", "cubasen_zredfac",
                                        "cuascn_detr", "cuddrafn_entr", "cuflxn_wetb",
                                        "cutend_rmfsol", "cumastrn_ddlim", "sucumf_zres", "vgraup", "foeles_r4ies"])
    ap.add_argument("--stage", default="thermo", choices=["thermo", "cuinit", "cuascn", "cudescn", "cuflxn", "cutend", "cumastrn", "sucumf", "lightning-e2e", "lightning-direct", "foe-v", "lightning-gaps", "lightning-scales"])
    ap.add_argument("--trace", type=Path, default=None, help="trace dir (default FIX/../trace)")
    ap.add_argument("--sets", default=",".join(SETS), help="cuinit and cumastrn stages: fixture set names")
    ap.add_argument("--smooth", choices=["gaps", "scales", "grads", "grads-hard"], default=None,
                    help="cumastrn stage, RULE 5: per-case gaps of the smooth glue, or its window scales")
    ap.add_argument("--lightning-bank", type=Path, help="lightning bank directory (default FIX/..)")
    ap.add_argument("--gap-output", type=Path, help="optional output for lightning smooth gaps")
    a = ap.parse_args()
    bank = a.lightning_bank or a.fix.parent
    if a.libm_exp:
        use_libm()
    if a.mutant == "vgraup":
        LPI._VGRAUP = 3.1
    if a.stage == "lightning-scales":
        for name, (scale, n) in sorted(lightning_scales(bank).items()):
            print(f"SCALE {name}: P2={scale:.12g} n={n} width={.01 * scale:.12g}")
        return
    if a.stage == "lightning-gaps":
        table = {"direct": lightning_gaps(bank),
                 "cumastrn": lightning_glue_gaps(bank, a.fix, a.trace or a.fix.parent / "trace")}
        if a.gap_output:
            a.gap_output.write_text(json.dumps(table, separators=(",", ":")) + "\n")
        for name, group in table.items():
            count = sum(len(v["abs"]) for case in group.values() for v in case.values())
            print(f"RESULT lightning gaps ({name}): {count} per-column or temperature entries")
        return
    if a.stage == "lightning-e2e":
        groups = lightning_e2e(bank, a.fix, a.trace or a.fix.parent / "trace")
        for name, checks in groups.items():
            bad = [k for k, ok in checks if not ok]
            print(f"RESULT CUMASTRN diagnostics enabled ({name}): {len(checks) - len(bad)}/{len(checks)} bitwise")
            for k in bad[:20]:
                print("NOT BITWISE", k)
        sys.exit(0 if all(ok for checks in groups.values() for _, ok in checks) else 1)
    if a.stage == "cumastrn" and a.smooth == "scales":
        cumastrn_scales(a.fix, a.trace or a.fix.parent / "trace", a.sets.split(","))
        print("RESULT scales done")
        return
    if a.stage == "cumastrn" and a.smooth in ("grads", "grads-hard"):
        g = cumastrn_grads(a.fix, a.trace or a.fix.parent / "trace", a.sets.split(","),
                           hard=a.smooth == "grads-hard")
        for n, fin, nz, conv, rel in g:
            print(f"GRAD {n}: finite {fin} nonzero {nz} convecting {conv} fd-vs-ad rel {rel:.3e}")
        ok = all(f and (z or not c) for _, f, z, c, _ in g)
        print(f"RESULT smooth grads: {sum(f for _, f, *_ in g)}/{len(g)} cases finite; "
              f"{sum(z for _, _, z, c, _ in g if c)}/{sum(c for *_, c, _ in g)} convecting cases nonzero; "
              f"fd-vs-ad rel <= 1e-3 in {sum(r <= 1e-3 for *_, r in g)}/{len(g)}")
        sys.exit(0 if ok else 1)
    if a.stage == "cumastrn" and a.smooth == "gaps":
        g = cumastrn_gaps(a.fix, a.trace or a.fix.parent / "trace", a.sets.split(","))
        for n, v in g:
            print(f"GAP {n} {v:.6e}")
        hard = {}
        for name, th, K, ktdia, dt, p, x, outs in cumastrn_cases(a.fix, a.trace or a.fix.parent / "trace",
                                                                 a.sets.split(",")):
            o = jax.jit(jax.vmap(lambda x: M.icon_cumastrn(th, K, ktdia, dt, p, x)))(x)
            hard[name] = budgets(name, th, K, ktdia, x, o)
        for m, n, wr, en, hs, kr in BUD:
            h = hard[n]
            print(f"BUDGET {m} {n}: water {wr:.3e} KE-pairing {kr:.3e} enthalpy {np.max(np.abs(en)) / hs:.9e}"
                  f" |smooth-hard| enthalpy {np.max(np.abs(en - h[2])) / h[3]:.3e}"
                  f" hard: water {h[1]:.3e} KE-pairing {h[4]:.3e} enthalpy {np.max(np.abs(h[2])) / h[3]:.9e}")
        bad_inv = [n for n, ok in INV if not ok]
        for n in bad_inv:
            print("INVARIANT FAILS", n)
        print(f"RESULT smooth gaps: {len(g)} arrays, max rel gap {max(v for _, v in g):.3e}; "
              f"invariants {len(INV) - len(bad_inv)}/{len(INV)} hold")
        sys.exit(0 if not bad_inv else 1)
    if a.stage == "lightning-direct":
        checks = lightning_direct(bank)
    elif a.stage == "foe-v":
        checks = foe_v_stage(bank, a.mutant)
    elif a.stage == "sucumf":
        checks = sucumf_stage(a.fix, a.trace or a.fix.parent / "trace", a.mutant)
    elif a.stage == "cumastrn":
        checks = cumastrn_stage(a.fix, a.trace or a.fix.parent / "trace", a.mutant,
                                a.sets.split(","))
    elif a.stage in ("cuascn", "cudescn", "cuflxn", "cutend"):
        stage = {"cuascn": cuascn_stage, "cudescn": cudescn_stage, "cuflxn": cuflxn_stage,
                 "cutend": cutend_stage}[a.stage]
        checks = stage(a.trace or a.fix.parent / "trace", a.fix, a.mutant)
    elif a.stage == "cuinit":
        checks = cuinit_stage(a.fix, a.mutant, a.sets.split(","))
    else:
        checks = thermo_stage(a.fix, a.mutant)
    bad = [n for n, ok in checks if not ok]
    for n in bad[:40]:
        print("NOT BITWISE", n)
    tag = f"stage={a.stage} libm_exp={a.libm_exp} mutant={a.mutant}"
    if a.mutant:
        print(f"RESULT mutant {tag}: {len(bad)}/{len(checks)} arrays differ ({'CAUGHT' if bad else 'NOT CAUGHT'})")
        sys.exit(0 if bad else 1)
    for m, n, wr, en, hs, kr in BUD:
        print(f"BUDGET {m} {n}: water {wr:.3e} KE-pairing {kr:.3e} enthalpy {np.max(np.abs(en)) / hs:.9e}")
    bad_inv = [n for n, ok in INV if not ok]
    if INV:
        for n in bad_inv:
            print("INVARIANT FAILS", n)
        print(f"RESULT invariants: {len(INV) - len(bad_inv)}/{len(INV)} hold")
    print(f"RESULT {a.stage} port-vs-oracle {tag}: {len(checks) - len(bad)}/{len(checks)} bitwise"
          + (" ALL BITWISE" if not bad else f" (max rel gap {GAP[0]:.3e})"))
    sys.exit(0 if not bad and not bad_inv else 1)


if __name__ == "__main__":
    main()
