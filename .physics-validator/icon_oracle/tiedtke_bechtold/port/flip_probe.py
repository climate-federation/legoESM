"""Localise which smoothed callee class flips ldcum vs the oracle (arm N13, sets L32/L137).
Usage (repo root, x64): flip_probe.py SPEC...  SPEC = 'none' (full smooth), 'all' (every width of the
four ICON callee modules 1e-200 ~ hard; the reused IFS thermodynamics stays smooth, so this is
not a glue-only control), 'mod' or 'mod:CLS' (that module / class ~ hard).
Prints, per SPEC and case, the columns whose ldcum/ktype differ from the oracle."""
import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np

PV = Path(".physics-validator/icon_oracle/tiedtke_bechtold")
spec = importlib.util.spec_from_file_location("cp", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)
MODS = {"cuinit": cp.C, "cuascn": cp.A, "cudescn": cp.D, "cuflxn": cp.F}
ORIG = {(m, n): getattr(mod, n) for m, mod in MODS.items() for n in dir(mod)
        if n.startswith("_W_") and n != "_W_REL"}
cases = [c for c in cp.cumastrn_cases(PV / "banked/fixtures", PV / "banked/trace", ["L32", "L137", "STRESS"])
         if c[0].startswith("N13")]
from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth
HARD = IfsSmooth(True)
SAVED = {n: getattr(IfsSmooth, n) for n in ("min", "max", "pos", "on")}
for sp in sys.argv[1:]:
    for n, f in SAVED.items():
        setattr(IfsSmooth, n, f)
    if sp.startswith("mfsite:"):   # one IfsSmooth method made hard for the cuascn MF width only
        meth = sp.split(":")[1]
        wmf = ORIG[("cuascn", "_W_MF")]

        def g(self, *a, _f=SAVED[meth], _m=meth, **k):
            w = a[2] if _m == "on" else a[-1]
            return (_f(HARD, *a, **k) if (isinstance(w, float) and w == wmf) else _f(self, *a, **k))
        setattr(IfsSmooth, meth, g)
    for (m, n), v in ORIG.items():
        hit = sp == "all" or sp == m or sp == f"{m}:{n[3:]}"
        setattr(MODS[m], n, 1e-200 if hit else v)
    for name, th, K, ktdia, dt, p, x, outs in cases:
        o = jax.jit(jax.vmap(lambda xx: cp.M.icon_cumastrn(th, K, ktdia, dt, p, xx,
                                                          hard_switches=False)))(x)
        ld = np.asarray(o["ldcum"]).astype(int)
        kt = np.asarray(o["ktype"])
        bad = [int(c) for c in np.nonzero((ld != outs["ildcum"]) | (kt != outs["ktype"]))[0]]
        fin = all(bool(np.all(np.isfinite(np.asarray(o[k])))) for k in ("ptent", "ptenq", "pmfu"))
        big = {}
        for k in ("ptu", "pqu", "ptent", "pmfd", "pmfu"):
            ref = outs[k]
            v = np.asarray(o[k])[:, 1:]
            gcol = np.abs(v - ref).max(axis=1) / max(np.abs(ref).max(), 1e-300)
            big[k] = [int(c) for c in np.nonzero(gcol > 1e-3)[0]]
        print(f"FLIP {sp} {name}: columns {bad} finite={fin} gap>1e-3 {big}", flush=True)
