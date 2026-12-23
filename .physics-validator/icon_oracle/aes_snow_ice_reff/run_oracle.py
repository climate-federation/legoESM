"""Compiled ICON oracle of mo_snow_ice_reff: fixture generator, runner and comparisons
(compute node, via scripts/cluster/icon_physics/build_run_snow_ice_reff_oracle.sbatch).

  fixtures LIB OUT_DIR   generate the inputs, run every case, write OUT_DIR/<case>.npz
                         (inputs ``in_*`` captured before the call, outputs ``out_*`` after)
                         and OUT_DIR/meta.json
  compare DIR_A DIR_B    every input and output array of two runs must be bitwise equal
  r8diff ORACLE R8       the plain -fdefault-real-8 control: count where it differs and
                         gate what can be predicted without redoing ICON's arithmetic
                         (RULES.md "Oracle", votes D5/E6, review round 1): coefficients and
                         helper traces bitwise; Moss and direct Fu radii differ exactly in
                         the else-branch cells; ice_x differs only below tmelt; a public Fu
                         radius differs only where its x differs or x <= 0
  coverage GCOV_DIR      never-executed lines and untaken branches of mo_snow_ice_reff.f90
                         and of the three mo_aes_graupel helpers (gcov -b -c files; vote E4)

Verdict lines start with RESULT. Bitwise = identical bytes (sign of zero included).
Design of the cases: RULES.md "Fixture design" (votes D6, D7, E1, E5)."""
import argparse
import ctypes as C
import json
import re
import sys
from pathlib import Path

import numpy as np

_PD = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
SEED = 20261223
EPS32, EPS64 = float(np.float32(1.0e-8)), 1.0e-8      # the literal as ICON builds it / under -fdefault-real-8
TINY = np.finfo(np.float64).tiny
QMIN, RHO_S_MN = 1.0e-15, 2.0e-7                      # mo_aes_graupel.f90:66, :459 (tie targets, inputs only)
NI_A, NI_B, NI_MAX = 5.0, 0.304, 250.0e3              # mo_aes_graupel.f90:526-528 (tie target, inputs only)
SUBNORMAL_CASES = ("subnormal", "fu_x_subnormal")     # the only cases that may hold subnormal values (vote E1)
REFF_OUT = ("ice_x", "ice_reff_moss", "ice_reff_funeedles", "snow_x", "snow_reff_funeedles")
HELPER_OUT = ("ice_number", "snow_number", "snow_lambda")
FU_OUT = ("reff_funeedles_ice", "reff_funeedles_snow")
R8_BITWISE = ("reff_coeff_fu_ice", "reff_coeff_fu_snow") + HELPER_OUT   # no default-kind literal involved
R8_ELSE_ONLY = ("ice_reff_moss",) + FU_OUT            # differ exactly where the else-branch literal is returned
R8_PUBLIC_FU = {"ice_reff_funeedles": "ice_x", "snow_reff_funeedles": "snow_x"}   # radius -> its mean mass x
# gcov report: file -> (first, last) source line reported; helpers = snow_number .. ice_number
COVERAGE_SPANS = {"mo_snow_ice_reff.f90.gcov": (1, 10**9), "mo_aes_graupel.f90.gcov": (451, 533)}


def _a(x):
    return np.ascontiguousarray(x, dtype=np.float64)


class Oracle:
    """ctypes binding. Each call works on copies; INTENT(IN) arrays are checked unchanged."""

    def __init__(self, libpath):
        lib = self.lib = C.CDLL(str(libpath))
        lib.oracle_wp_ok.restype = lib.oracle_default_real_kind.restype = C.c_int
        lib.oracle_tmelt.restype = C.c_double
        lib.oracle_init.restype = lib.oracle_coeff.restype = None
        lib.oracle_coeff.argtypes = [_PD, _PD]
        lib.oracle_reff.argtypes = [C.c_int] + [_PD] * 8
        lib.oracle_fu_x.argtypes = [C.c_int] + [_PD] * 3
        lib.oracle_helpers.argtypes = [C.c_int] + [_PD] * 6
        for f in (lib.oracle_reff, lib.oracle_fu_x, lib.oracle_helpers):
            f.restype = None
        if lib.oracle_wp_ok() != 1:
            raise RuntimeError("ICON wp is not c_double")
        lib.oracle_init()                              # init_reff_funeedles (as mo_rte_rrtmgp_setup.f90:75)
        self.tmelt = float(lib.oracle_tmelt())
        self.default_real_kind = int(lib.oracle_default_real_kind())   # 4, or 8 under -fdefault-real-8

    def _call(self, fn, ins, out_names):
        ins = {k: _a(v).copy() for k, v in ins.items()}
        before = {k: v.copy() for k, v in ins.items()}
        n = len(next(iter(ins.values())))
        outs = {k: np.full(n, np.nan) for k in out_names}
        fn(n, *ins.values(), *outs.values())
        for k in ins:
            if ins[k].tobytes() != before[k].tobytes():
                raise RuntimeError(f"INTENT(IN) {k} modified")
        return outs

    def coeff(self):
        ci, cs = np.full(5, np.nan), np.full(5, np.nan)
        self.lib.oracle_coeff(ci, cs)
        return dict(reff_coeff_fu_ice=ci, reff_coeff_fu_snow=cs)

    def reff(self, temp, rho, q):
        return self._call(self.lib.oracle_reff, dict(temp=temp, rho=rho, q=q), REFF_OUT)

    def helpers(self, temp, rho, rho_s):
        return self._call(self.lib.oracle_helpers, dict(temp=temp, rho=rho, rho_s=rho_s), HELPER_OUT)

    def fu_x(self, x):
        return self._call(self.lib.oracle_fu_x, dict(x=x), FU_OUT)


def _pv(x):
    return float(np.nextafter(x, -np.inf))


def _nx(x):
    return float(np.nextafter(x, np.inf))


def _product(temps, rhos, qs):
    t, r, q = np.meshgrid(_a(temps), _a(rhos), _a(qs), indexing="ij")
    return t.ravel(), r.ravel(), q.ravel()


def make_inputs(tmelt):
    """All fixture inputs: {case: (kind, {name: array}, description)}; kind "trq" or "x"."""
    rng = np.random.default_rng(SEED)                  # draw order: random temp, rho, q; then fu_x
    cases = {}

    temps = [180.0, tmelt - 60.0, _pv(tmelt - 40.0), tmelt - 40.0, _nx(tmelt - 40.0), 240.0, tmelt - 20.0,
             tmelt - 10.0, 270.0, _pv(tmelt), tmelt, _nx(tmelt), 275.0, 290.0, 310.0, 330.0]
    rhos = [1.0e-3, 1.0e-2, 0.05, 0.1, 0.3, 0.6, 1.0, 1.225, 1.5]
    qs = [-1.0e-6, -0.0, 0.0, 1e-290, 1e-200, 1e-30, 1e-18, 1e-15, 1e-13, 1e-10, 1e-9, 1e-8, 2e-7, 1e-6,
          1e-5, 1e-4, 1e-3, 5e-3, 2e-2, 0.1]
    cases["grid"] = ("trq", _product(temps, rhos, qs), "tensor product 16 temp x 9 rho x 20 q")

    n = 4096
    t = rng.uniform(185.0, 305.0, n)
    r = 10.0 ** rng.uniform(np.log10(0.01), np.log10(1.5), n)
    q = 10.0 ** rng.uniform(-14.0, -2.0, n)
    q[::20] = 0.0
    cases["random"] = ("trq", (t, r, q), "4096 random points, every 20th q = 0")

    pts = []
    for tt in (250.0, tmelt - 10.0, 280.0):            # rho*q at qmin and at rho_s_mn, one ulp either side
        for rho, q0 in ((1.0, QMIN), (0.5, 2.0 * QMIN), (1.0, RHO_S_MN), (0.5, 2.0 * RHO_S_MN)):
            pts += [(tt, rho, _pv(q0)), (tt, rho, q0), (tt, rho, _nx(q0))]
    t_nimax = tmelt - np.log(NI_MAX / NI_A) / NI_B     # where a EXP(b (tmelt - t)) crosses nimax
    for rho, q0 in ((1.0, 1.0e-4), (0.3, 1.0e-6)):
        for t0 in (tmelt - 40.0, tmelt):               # snow_number clamp ends, ice_x `temp < tmelt`
            pts += [(_pv(t0), rho, q0), (t0, rho, q0), (_nx(t0), rho, q0)]
        pts += [(tt, rho, q0) for tt in (237.5, 237.55, _pv(t_nimax), t_nimax, _nx(t_nimax), 237.56, 237.6)]
    cases["thresholds"] = ("trq", tuple(_a(c) for c in zip(*pts)), "hand-built ties of the helper thresholds")

    cases["eps_observable"] = ("trq", _product(
        [200.0, 230.0, 237.5, 250.0, 265.0, 272.0, _pv(tmelt), 280.0],
        [1e2, 1e4, 1e6, 1e8, 1e10, 1e12], [1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2]),
        "unphysical rho so that ncn + eps in ice_x depends on the single-precision eps")

    cases["subnormal"] = ("trq", _product(
        [200.0, 250.0, 270.0, 280.0], [1e-5, 1e-3, 0.3, 1.0, 1.5], [5e-324, 1e-320, 1e-310, TINY, 1e-300]),
        "subnormal inputs / intermediates / outputs; includes iwc = +0 with q > 0")

    x = np.concatenate([[0.0, -0.0, -1e-12, 1e-300], np.logspace(-18.0, -2.0, 400),
                        10.0 ** rng.uniform(-18.0, -2.0, 600)])
    cases["fu_x"] = ("x", (x,), "direct sweep of reff_funeedles_ice / _snow over the mean mass x")
    cases["fu_x_subnormal"] = ("x", (_a([5e-324, 1e-320, 1e-315, 1e-310]),), "subnormal mean mass x")
    return cases


def _n_subnormal(a):
    a = np.abs(a)
    return int(((a > 0) & (a < TINY)).sum())


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    meta, bad = {"tmelt": o.tmelt, "seed": SEED, "cases": {}}, []
    coeff = o.coeff()
    np.savez_compressed(out_dir / "coeff.npz", **{f"out_{k}": v for k, v in coeff.items()})
    if not all(np.isfinite(v).all() and not _n_subnormal(v) for v in coeff.values()):
        bad.append("coeff: non-finite or subnormal coefficient")
    for name, (kind, arrs, desc) in make_inputs(o.tmelt).items():
        if kind == "trq":
            temp, rho, q = arrs
            ins = dict(temp=temp, rho=rho, q=q, rho_s=rho * q)
            out = {**o.reff(temp, rho, q), **o.helpers(temp, rho, ins["rho_s"])}
            probe = dict(iwc_recomputed=1000.0 * q * rho)   # subnormal count only (ice_reff_moss intermediate)
            arms = dict(temp_lt_tmelt=int((temp < o.tmelt).sum()), iwc_else=int((out["ice_reff_moss"] == EPS32).sum()),
                        ice_x_le0=int((out["ice_x"] <= 0).sum()), snow_x_le0=int((out["snow_x"] <= 0).sum()),
                        rho_s_gt_qmin=int((ins["rho_s"] > QMIN).sum()))
        else:
            ins = dict(x=arrs[0])
            out = o.fu_x(arrs[0])
            probe = {}
            arms = dict(x_le0=int((arrs[0] <= 0).sum()))
        ins = {k: _a(v) for k, v in ins.items()}
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in ins.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        sub = {k: _n_subnormal(v) for k, v in {**ins, **out, **probe}.items() if _n_subnormal(v)}
        meta["cases"][name] = dict(kind=kind, n=int(len(next(iter(ins.values())))), description=desc,
                                   arms=arms, subnormal_counts=sub)
        if not all(np.isfinite(v).all() for v in {**ins, **out}.values()):
            bad.append(f"{name}: non-finite value")
        if sub and name not in SUBNORMAL_CASES:
            bad.append(f"{name}: subnormal values {sub}")
        if not sub and name in SUBNORMAL_CASES:
            bad.append(f"{name}: no subnormal value")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    cells = sum(c["n"] for c in meta["cases"].values())
    print(f"RESULT fixtures {out_dir.name}: {len(meta['cases'])} cases, {cells} points and the coefficient arrays "
          f"written; refused: {bad or 'none'}; default real kind {o.default_real_kind}")
    return 1 if bad else 0


def _pairs(a, b):
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not na or na != nb:
        return None
    return [(f, np.load(a / f), np.load(b / f)) for f in na]


def _bits_differ(x, y):
    return x.view(np.uint64) != y.view(np.uint64)


def cmd_compare(a, b):
    pairs = _pairs(a, b)
    if pairs is None:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or empty")
        return 1
    n = bad = cells = 0
    for f, za, zb in pairs:
        if sorted(za.files) != sorted(zb.files) or not any(k.startswith("out_") for k in za.files):
            print(f"  {f}: key sets differ or no output")
            n, bad = n + 1, bad + 1
            continue
        for k in sorted(za.files):
            n, cells = n + 1, cells + za[k].size
            if za[k].shape != zb[k].shape or za[k].tobytes() != zb[k].tobytes():
                bad += 1
                d = _bits_differ(za[k], zb[k]) if za[k].shape == zb[k].shape else np.array([True])
                print(f"  {f} {k}: NOT bitwise ({int(d.sum())} cells)")
    verdict = "BITWISE" if bad == 0 else f"NOT BITWISE ({bad} arrays differ)"
    print(f"RESULT compare {a.name} vs {b.name}: {verdict}; {n - bad}/{n} input and output arrays equal, {cells} values")
    return 0 if bad == 0 else 1


def cmd_r8diff(a, b):
    pairs = _pairs(a, b)
    if pairs is None:
        print(f"RESULT r8diff {a.name} vs {b.name}: FILE SETS DIFFER or empty")
        return 1
    tmelt = json.loads((a / "meta.json").read_text())["tmelt"]
    fails, total, ncell, n_eps = [], 0, 0, {"ice_x": 0, "snow_x": 0}
    for f, za, zb in pairs:
        case = f[:-4]
        if sorted(za.files) != sorted(zb.files) or any(za[k].shape != zb[k].shape for k in za.files):
            fails.append(f"{case}: key sets or shapes differ")
            continue
        diff = {k: _bits_differ(za[k], zb[k]) for k in za.files}
        for k in sorted(za.files):
            x, y, name, d = za[k], zb[k], k[4:], diff[k]
            ncell += x.size
            if k.startswith("in_"):
                if d.any():
                    fails.append(f"{case} {k}: inputs differ")
                continue
            total += int(d.sum())
            if d.any():
                rel = np.abs(x[d] - y[d]) / np.maximum(np.abs(x[d]), TINY)
                print(f"  {case} {name}: {int(d.sum())} of {x.size} cells differ, max relative difference {rel.max():.3e}")
            if name in R8_BITWISE and d.any():
                fails.append(f"{case} {name}: expected bitwise under -fdefault-real-8")
            if name in R8_ELSE_ONLY:
                els = x == EPS32
                if not np.array_equal(d, els) or not (y[els] == EPS64).all():
                    fails.append(f"{case} {name}: differences are not exactly the else-branch cells "
                                 f"({int(d.sum())} differ, {int(els.sum())} else-branch)")
            if name == "ice_x" and d[za["in_temp"] >= tmelt].any():
                fails.append(f"{case} ice_x: differs at temp >= tmelt, where eps is not read")
            if name in R8_PUBLIC_FU:
                xk = "out_" + R8_PUBLIC_FU[name]
                xa, xb = za[xk], zb[xk]
                els = (xa <= 0) & (xb <= 0)
                if ((xa > 0) != (xb > 0)).any():
                    fails.append(f"{case} {name}: its x changes branch between the builds")
                if d[~diff[xk] & (xa > 0)].any():
                    fails.append(f"{case} {name}: differs although its x is identical and > 0")
                if not ((x[els] == EPS32).all() and (y[els] == EPS64).all()):
                    fails.append(f"{case} {name}: an else-branch cell is not the literal")
            if name in n_eps and (case == "eps_observable" or name == "snow_x") and case not in SUBNORMAL_CASES:
                n_eps[name] += int(d.sum())
    for name, n in n_eps.items():
        if n == 0:
            fails.append(f"{name}: no cell depends on the kind of eps"
                         + (" (case eps_observable)" if name == "ice_x" else ""))
    for m in fails:
        print(f"  GATE FAILED: {m}")
    print(f"RESULT r8diff {a.name} vs {b.name}: plain -fdefault-real-8 {'NOT bitwise' if total else 'bitwise'}, "
          f"{total} of {ncell} values differ; "
          f"{'every gated prediction holds' if not fails else 'PREDICTION FAILED'}")
    return 1 if fails else 0


def cmd_coverage(gcov_dir):
    rc = 0
    for fname, (lo, hi) in COVERAGE_SPANS.items():
        f = gcov_dir / fname
        if not f.exists():
            print(f"RESULT coverage {fname}: MISSING")
            rc = 1
            continue
        never, untaken, branches, src, n_exec, n_run, n_outside = [], [], {}, None, 0, 0, 0
        for ln in f.read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                cnt, src = m.group(1).strip(), (int(m.group(2)), m.group(3).strip())
                n_outside += cnt == "#####" and not lo <= src[0] <= hi
                if lo <= src[0] <= hi and cnt != "-":
                    n_exec += 1
                    n_run += cnt != "#####"
                    if cnt == "#####":
                        never.append(src)
                continue
            m = re.match(r"branch\s+\d+ (never executed|taken (\d+))", ln)
            if m and src and lo <= src[0] <= hi:
                branches.setdefault(src, []).append(int(m.group(2) or 0))
                if not int(m.group(2) or 0):
                    untaken.append(src)
        mod = fname.split(".")[0]
        rc = rc or int(n_exec == 0)                    # nothing parsed: not a report
        print(f"RESULT coverage {mod} lines {lo}-{min(hi, 99999)}: {n_run}/{n_exec} executable lines executed, "
              f"{len(never)} never executed, {len(set(untaken))} lines with an untaken branch")
        for (n, t), c in sorted(branches.items()):
            print(f"  branch-counts {mod}:{n}: {c}  | {t[:90]}")
        for n, t in sorted(set(untaken)):
            print(f"  untaken-branch {mod}:{n}: {t[:110]}")
        for n, t in never:
            print(f"  never-executed {mod}:{n}: {t[:110]}")
        if hi < 10**9:      # control: the rest of that file is not called here, the parser must see it
            print(f"  control {mod}: {n_outside} never-executed lines outside lines {lo}-{hi} (code this oracle does not call)")
            rc = rc or int(n_outside == 0)
    return rc


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    for c in ("compare", "r8diff"):
        s = sp.add_parser(c); s.add_argument("a"); s.add_argument("b")
    s = sp.add_parser("coverage"); s.add_argument("gcov_dir")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir))
    if a.cmd == "coverage":
        return cmd_coverage(Path(a.gcov_dir))
    return (cmd_compare if a.cmd == "compare" else cmd_r8diff)(Path(a.a), Path(a.b))


if __name__ == "__main__":
    sys.exit(main())
