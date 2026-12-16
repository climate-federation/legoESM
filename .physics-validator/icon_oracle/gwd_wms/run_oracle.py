"""ICON 2026.10 non-orographic GWD (mo_gwd_wms) compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_gwd_oracle.sbatch).

  fixtures LIB OUT_DIR   run every fixture, bank inputs before and outputs after each call
                         (OUT_DIR/<name>.npz + meta.json)
  compare DIR_A DIR_B    bitwise comparison of every banked output of two runs

Fixture columns: the 24 tier-2 audit columns of the IFS WMS oracle
(tests/atmosphere/oracle_fixtures/ifs_wms_ozone.npz: L32, L137, STRESS) with their standard
pressures as ICON's pref, at ptstep 1200 s (ICON dt_gwd) and 3600 s, and launch flux
2.5e-3 Pa (ICON tune_gfluxlaun) and 2.5e-2 Pa (x10, drives the 0.05 m/s2 tendency cap).
Precipitation is zero (read only behind lozpr, off at icpl_gwd_prec = 0).
Verdict lines start with RESULT.  Bitwise = identical bytes."""
import argparse
import ctypes as C
import json
import sys
from pathlib import Path

import numpy as np

_FIX = Path(__file__).resolve().parents[3] / "tests/atmosphere/oracle_fixtures/ifs_wms_ozone.npz"
GROUPS = ("L32", "L137", "STRESS")
PTSTEPS = (1200.0, 3600.0)
FLUXES = (2.5e-3, 2.5e-2)
GCSTAR = 1.0
_D, _I = C.c_double, C.c_int
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
IN = ("T", "u", "v", "p_full", "p_half", "geo_full")
OUT = ("tenu", "tenv", "fluxu", "fluxv", "tenu_post", "tenv_post")


def _f(a):
    return np.array(a, dtype=np.float64, order="F", copy=True)


class Oracle:
    def __init__(self, lib):
        self.lib = C.CDLL(str(lib))
        self.lib.oracle_constants.argtypes = [_PD]
        self.lib.oracle_gwd.argtypes = ([_I, _I, _D, _D, _D] + [_PD] * 9 + [C.POINTER(_I)]
                                        + [_PD] * 6)

    def constants(self):
        c = _f(np.zeros(4))
        self.lib.oracle_constants(c)
        return dict(zip(("g", "R_d", "c_pd", "pi"), c.tolist()))

    def gwd(self, a, pref, ptstep, flux):
        ncol, nlev = a["T"].shape
        ins = {k: _f(a[k]) for k in IN}
        ins.update(pref=_f(pref), lat=_f(a["lat"]), precip=_f(np.zeros(ncol)))
        before = {k: v.copy() for k, v in ins.items()}
        out = {k: _f(np.full((ncol, nlev + (k.startswith("flux"))), np.nan)) for k in OUT}
        kl = _I(-1)
        self.lib.oracle_gwd(ncol, nlev, ptstep, flux, GCSTAR, ins["pref"], ins["T"], ins["u"],
                            ins["v"], ins["p_full"], ins["p_half"], ins["geo_full"], ins["lat"],
                            ins["precip"], C.byref(kl), *(out[k] for k in OUT))
        changed = [k for k in ins if ins[k].tobytes() != before[k].tobytes()]
        if changed:
            raise RuntimeError(f"INTENT(IN) arrays modified by the oracle: {changed}")
        out["klaunch"] = np.array(kl.value, np.int32)
        return before, out


def fixtures():
    z = np.load(_FIX)
    for g in GROUPS:
        a = {k: z[f"{g}_{k}"] for k in IN + ("lat",)}
        for dt in PTSTEPS:
            for fl in FLUXES:
                yield f"{g.lower()}_dt{int(dt)}_f{fl:.0e}".replace("-", "m"), a, z[f"{g}_stpre"], dt, fl


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    meta, bad, capped = {"constants": o.constants()}, [], 0
    for name, a, pref, dt, fl in fixtures():
        before, out = o.gwd(a, pref, dt, fl)
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in before.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        meta[name] = dict(ptstep=dt, fluxlaun=fl, gcstar=GCSTAR, klaunch=int(out["klaunch"]))
        if not all(np.isfinite(out[k]).all() for k in OUT):
            bad.append(name)
        capped += int((np.abs(out["tenu_post"]) == 0.05).sum() + (np.abs(out["tenv_post"]) == 0.05).sum())
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"RESULT fixtures {out_dir}: {len(meta) - 1} calls banked; cells at the 0.05 cap: {capped};"
          f" non-finite outputs in: {bad or 'none'}")
    return 1 if bad else 0


def cmd_compare(a, b):
    bad, n = 0, 0
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not na or na != nb:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or empty")
        return 1
    for fa in sorted(a.glob("*.npz")):
        za, zb = np.load(fa), np.load(b / fa.name)
        for k in sorted(x for x in za.files if x.startswith("out_")):
            n += 1
            if not same(za[k], zb[k]):
                bad += 1
                print(f"  {fa.stem} {k}: NOT bitwise")
    print(f"RESULT compare {a.name} vs {b.name}: {n - bad}/{n} output arrays bitwise equal")
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir))
    return cmd_compare(Path(a.a), Path(a.b))


if __name__ == "__main__":
    sys.exit(main())
