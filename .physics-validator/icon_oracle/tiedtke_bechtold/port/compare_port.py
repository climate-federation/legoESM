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
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
from legoesm.atmosphere.physics import _ifs_thermo as T  # noqa: E402
from legoesm.core import transcendentals  # noqa: E402

SETS = ("L32", "L137", "STRESS")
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fix", type=Path)
    ap.add_argument("--libm-exp", action="store_true")
    ap.add_argument("--mutant", default=None, choices=[None, "satur_openifs"])
    a = ap.parse_args()
    if a.libm_exp:
        T._exp = transcendentals._libm_exp
    checks = thermo_stage(a.fix, a.mutant)
    bad = [n for n, ok in checks if not ok]
    for n in bad[:40]:
        print("NOT BITWISE", n)
    tag = f"libm_exp={a.libm_exp} mutant={a.mutant}"
    if a.mutant:
        print(f"RESULT mutant {tag}: {len(bad)}/{len(checks)} arrays differ ({'CAUGHT' if bad else 'NOT CAUGHT'})")
        sys.exit(0 if bad else 1)
    print(f"RESULT thermo port-vs-oracle {tag}: {len(checks) - len(bad)}/{len(checks)} bitwise"
          + (" ALL BITWISE" if not bad else f" (max rel gap {GAP[0]:.3e})"))
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
