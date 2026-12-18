"""ICON 2026.10 non-orographic GWD (mo_gwd_wms) compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_gwd_oracle.sbatch).

  fixtures LIB OUT_DIR   run every fixture, bank inputs before and outputs after each call
                         (OUT_DIR/<name>.npz + meta.json)
  compare DIR_A DIR_B    bitwise comparison of every banked output of two runs

Fixture columns: the 24 tier-2 audit columns of the IFS WMS oracle
(tests/atmosphere/oracle_fixtures/ifs_wms_ozone.npz: L32, L137, STRESS) with their standard
pressures as ICON's pref, in four (ptstep, launch flux) arms (vote G10): ICON's default
(1200 s, 2.5e-3 Pa), (3600 s, 2.5e-3), (1200 s, 2.5e-2) and a synthetic STRESS arm
(86400 s, 4.0 Pa; votes G10, G13) that drives the 0.05 m/s2 tendency cap and the deposition limiter.
The STRESS group's columns carry one superadiabatic layer above the launch level
(T(k) = T(k-1) + 1.5 |geo(k) - geo(k-1)| / cpd at the full level nearest 200 hPa) so
the N^2 floor is reached.  Synthetic stress, not climate.
One extra single-column fixture (BAND; votes G15-G19) puts a pre-cap tendency inside the
default-width C1 cap band: L137 column 3 at 86400 s with the launch flux found by
port/compare_port.py --band-flux (job 11797783: peak pre-cap 0.0498999535 m/s2).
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
ARMS = ((1200.0, 2.5e-3), (3600.0, 2.5e-3), (1200.0, 2.5e-2), (86400.0, 4.0))
BAND = ("L137", 3, 86400.0, 1.09231)   # (group, column, ptstep [s], launch flux [Pa])
UNSTABLE_P = 2.0e4      # [Pa] level of the STRESS group's superadiabatic layer
UNSTABLE_FAC = 1.5      # x the dry-adiabatic dT across it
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


def fixtures(cpd):
    z = np.load(_FIX)
    for g in GROUPS:
        a = {k: np.array(z[f"{g}_{k}"]) for k in IN + ("lat",)}
        if g == "STRESS":
            for c in range(a["T"].shape[0]):
                k = int(np.argmin(np.abs(a["p_full"][c] - UNSTABLE_P)))
                a["T"][c, k] = a["T"][c, k - 1] + UNSTABLE_FAC * abs(
                    a["geo_full"][c, k] - a["geo_full"][c, k - 1]) / cpd
        for dt, fl in ARMS:
            yield f"{g.lower()}_dt{int(dt)}_f{fl:.1e}".replace("-", "m"), a, z[f"{g}_stpre"], dt, fl
        if g == BAND[0]:
            c = BAND[1]
            yield (f"band_{g.lower()}c{c}_dt{int(BAND[2])}", {k: v[c:c + 1] for k, v in a.items()},
                   z[f"{g}_stpre"], BAND[2], BAND[3])


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    meta, bad, capped = {"constants": o.constants()}, [], 0
    for name, a, pref, dt, fl in fixtures(meta["constants"]["c_pd"]):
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
