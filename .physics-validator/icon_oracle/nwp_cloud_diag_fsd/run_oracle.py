"""Compiled ICON oracle harness for cloud_diag and calculate_fsd_mod (compute node, via
scripts/cluster/icon_physics/build_run_cloud_diag_fsd_oracle.sbatch).

  fixtures LIB OUT_DIR      run every variant of fixtures.py; bank the inputs as they were
                            before and the outputs after each call in OUT_DIR/<name>.npz,
                            the call options in meta.json, the MIN/MAX census in census.txt
  compare DIR_A DIR_B       bitwise comparison of every array (inputs and outputs) of two runs
  coverage GCOV_DIR         unreached lines / branches of the ported routines from *.gcov
  sites OBJ_DIR NAME...     every minsd / maxsd and every libm call of the -g objects, by source line

Verdict lines start with RESULT.  Bitwise = identical bytes.
"""
import argparse
import ctypes as C
import json
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as fx  # noqa: E402

_D, _I = C.c_double, C.c_int
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
CD_IN, CD_OUT = ["t", "qv", "qc", "pp", "p0", "rcld", "ps"], ["clc", "clwc"]
FSD_IN = ["deltaz", "qv", "qi", "cc_tot", "qv_tot", "qc_tot", "qi_tot", "qx_conv", "stratocumulus"]
FSD_OUT = ["fsd"]
INT_ARRAYS = {"stratocumulus"}
# source spans of the routines the port covers (ICON 7de853356c); gcov lines outside are not reported
SPANS = {"mo_cloud_diag.f90": [(47, 235, "cloud_diag")], "mo_fsd.f90": [(39, 263, "calculate_fsd_mod")],
         "mo_thdyn_functions.f90": [(94, 108, "sat_pres_water"), (130, 140, "spec_humi"), (203, 221, "dqsatdT")]}


class Oracle:
    """Every call works on fresh Fortran-ordered COPIES; INTENT(IN) arrays are checked
    unchanged after the call, the INOUT buffers are read back (ForTress protocol)."""

    def __init__(self, libpath):
        self.lib = lib = C.CDLL(str(libpath))
        lib.oracle_kinds_ok.restype = _I
        if lib.oracle_kinds_ok() != 1:
            raise RuntimeError("ICON wp / rp / i4 are not C double / double / int")
        lib.oracle_satpres.restype = _I
        lib.oracle_satpres.argtypes = [_I]
        lib.oracle_cloud_diag.restype = None
        lib.oracle_cloud_diag.argtypes = [_I] * 7 + [_D] * 2 + [_PD] * 9
        lib.oracle_fsd.restype = None
        lib.oracle_fsd.argtypes = [_I] * 6 + [_D] * 3 + [_PD] * 8 + [_PI, _PD]

    @staticmethod
    def _call(fn, scalars, names_in, names_out, arrays):
        buf = {k: np.array(arrays[k], dtype=np.int32 if k in INT_ARRAYS else np.float64, order="F", copy=True)
               for k in names_in + names_out}
        before = {k: v.copy(order="F") for k, v in buf.items()}
        fn(*scalars, *[buf[k] for k in names_in + names_out])
        for k in names_in:
            if buf[k].tobytes() != before[k].tobytes():
                raise RuntimeError(f"INTENT(IN) {k} modified by the oracle")
        return before, {k: buf[k] for k in names_out}

    def cloud_diag(self, a, o):
        if self.lib.oracle_satpres(o["itype_satpres"]) != 0:       # before every call
            raise RuntimeError(f"init_satpres_coeffs({o['itype_satpres']}) failed")
        ie, ke = a["t"].shape
        return self._call(self.lib.oracle_cloud_diag,
                          (ie, ke, o["iis"], o["iie"], o["iks"], o["ike"], o["itype_wcld"], o["clc_diag"],
                           o["q_crit"]), CD_IN, CD_OUT, a)

    def fsd(self, a, o):
        klon, klev = a["qv"].shape
        return self._call(self.lib.oracle_fsd,
                          (klon, klev, o["kidia"], o["kfdia"], o["kstart"], o["lcalculate_ice_fsd"],
                           o["fsd_background"], o["fsd_gridlen"], o["zcldlim"]), FSD_IN, FSD_OUT, a)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def _save(out_dir, name, before, out):
    np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in before.items()},
                        **{f"out_{k}": v for k, v in out.items()})


def _merge(total, part):
    for site, sides in part.items():
        t = total.setdefault(site, {})
        for k, v in sides.items():
            t[k] = t.get(k, 0) + v


def _unassigned_ok(before, out, key, cols, levs, above=None):
    """Cells ICON does not assign must come back as they went in (cols / levs: assigned
    slices).  above: value ICON writes in the assigned columns above the first level."""
    exp = before[key].copy()
    exp[cols, levs] = out[key][cols, levs]
    if above is not None:
        exp[cols, :levs.start] = above
    return same(exp, out[key])


def check_ties(out_dir):
    """cd_gauss_base: the exact-tie cells of fixtures.TIE_GROUPS (votes A6, B2).  Input
    side: the numpy replica of dq equals the target at the tie and lies one qv-ulp either
    side of it in the neighbours.  Output side: the oracle's values below / at / above."""
    z = np.load(out_dir / "cd_gauss_base.npz")
    a = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    clc, clwc = z["out_clc"][fx.TIE_COL], z["out_clwc"][fx.TIE_COL]
    checks = {f"{name} input dq below < target == tie < above": lo < target == tie < hi
              for name, lo, tie, hi, target in fx.cd_tie_inputs_ok(a)}
    for name, k0, rc, _ in fx.TIE_GROUPS:      # the other inputs of the cells are the designed ones
        cells = (fx.TIE_COL, slice(k0, k0 + 3))
        checks[f"{name} inputs T = tmelt, qc = 0, rcld = {rc!r}"] = bool(
            (a["t"][cells] == fx.TMELT).all() and (a["qc"][cells] == 0.0).all() and (a["rcld"][cells] == rc).all())

    def zero(x, negative):
        return bool(x == 0.0 and np.signbit(x) == negative)

    checks.update({
        "sig0_dq0 clc 0 / 1 / 1": tuple(clc[0:3]) == (0.0, 1.0, 1.0),
        "sig0_dq0 clwc -0 / +0 / > 0": zero(clwc[0], True) and zero(clwc[1], False) and clwc[2] > 0.0,
        "gauss_dq0 clc < clc_diag / == / >": bool(clc[3] < fx.CLC_DIAG == clc[4] < clc[5]),
        "gauss_q_lower clc 0 / 0 / > 0": bool(clc[6] == 0.0 and clc[7] == 0.0 and clc[8] > 0.0),
        "gauss_q_lower clwc +0 / +0 / > 0": zero(clwc[6], False) and zero(clwc[7], False) and clwc[8] > 0.0,
        "gauss_q_upper clc < 1 / 1 / 1": bool(clc[9] < 1.0 and clc[10] == 1.0 and clc[11] == 1.0),
    })
    for k, v in checks.items():
        print(f"  tie {k}: {'ok' if v else 'MISSED'}")
    return all(checks.values())


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    meta, census, bad = {}, {}, []
    for name, over in fx.CD_VARIANTS:
        opts = dict(fx.CD_BASE, **over)
        before, out = o.cloud_diag(fx.cd_arrays(split=opts["split"]), opts)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="cloud_diag", opts=opts)
        _merge(census.setdefault(f"cloud_diag itype_wcld={opts['itype_wcld']}", {}), fx.cd_census(before, out, opts))
        cols, levs = slice(opts["iis"] - 1, opts["iie"]), slice(opts["iks"] - 1, opts["ike"])
        if not all(_unassigned_ok(before, out, k, cols, levs) for k in CD_OUT):
            bad.append(f"{name}: a cell outside iis:iie, iks:ike changed")
    for name, over in fx.FSD_VARIANTS:
        opts = dict(fx.FSD_BASE, **over)
        if opts["source"] != "synthetic":
            a = fx.fsd_chain_arrays(opts["source"])
        else:
            a = fx.fsd_flipped_arrays() if opts["flip"] else fx.fsd_arrays()
        before, out = o.fsd(a, opts)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="calculate_fsd_mod", opts=opts)
        _merge(census.setdefault("calculate_fsd_mod", {}), fx.fsd_census(before, out, opts))
        cols, levs = slice(opts["kidia"] - 1, opts["kfdia"]), slice(opts["kstart"] - 1, None)
        if not _unassigned_ok(before, out, "fsd", cols, levs, above=opts["fsd_background"]):
            bad.append(f"{name}: fsd outside kidia:kfdia changed, or not fsd_background above kstart")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    for nm in meta:
        z = np.load(out_dir / f"{nm}.npz")
        if any(not np.isfinite(z[k]).all() for k in z.files):
            bad.append(f"{nm}: non-finite value")
    lines = []
    for kind, sites in census.items():
        for site, sides in sites.items():
            empty = [k for k, v in sides.items() if v == 0 and k != "tie"]   # a MIN/MAX tie has one value
            lines.append(f"census {kind} | {site} | " + " ".join(f"{k}={v}" for k, v in sides.items())
                         + (f" | UNCOVERED arm: {', '.join(empty)}" if empty else ""))
            if empty and not site.startswith("152 sign"):   # negative ratios are excluded (vote A12), gated below
                bad.append(f"no cell on a reachable arm: {kind} | {site} | {', '.join(empty)}")
    (out_dir / "census.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    order = census["calculate_fsd_mod"]
    cols = [v["cells"] for k, v in order.items() if k.startswith("136 ")]
    if len(cols) != 2 or min(cols) == 0:
        bad.append("no column tells the qsum_col accumulation orders apart")
    if [v["below"] for k, v in order.items() if k.startswith("152 sign")] != [0]:
        bad.append("negative qx_conv / qsum_col: NaN under **0.4, outside the domain ICON defines (vote A12)")
    base, flipped = np.load(out_dir / "fsd_base.npz"), np.load(out_dir / "fsd_flipped.npz")
    for k in (k for k in base.files if k.startswith("in_")):       # same cells, levels reversed, nothing else
        if not same(base[k], flipped[k][:, ::-1] if base[k].ndim == 2 else flipped[k]):
            bad.append(f"fsd_flipped: {k} is not the reversed fsd_base input")
    moved = int((base["out_fsd"] != flipped["out_fsd"][:, ::-1]).sum())
    print(f"RESULT order: {moved} of {base['out_fsd'].size} fsd cells differ between fsd_base and fsd_flipped "
          "(levels reversed back): the qsum_col accumulation order reaches the output")
    if moved == 0:
        bad.append("reversing the levels changes no fsd output")
    if not check_ties(out_dir):
        bad.append("an exact-tie cell was missed")
    nbytes = sum(f.stat().st_size for f in out_dir.glob("*.npz"))
    print(f"RESULT fixtures {out_dir.name}: {len(meta)} calls banked, {nbytes} bytes of npz; "
          f"problems: {bad or 'none'}")
    return 1 if bad else 0


KINDS = {"cloud_diag": (CD_IN, CD_OUT), "calculate_fsd_mod": (FSD_IN, FSD_OUT)}


def _expected_keys(kind):
    if kind not in KINDS:
        raise ValueError(f"unknown call kind {kind!r} in meta.json")
    ins, outs = KINDS[kind]
    return sorted([f"in_{k}" for k in ins + outs] + [f"out_{k}" for k in outs])


def cmd_compare(a, b):
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    meta = json.loads((a / "meta.json").read_text())
    if not na or na != nb or na != sorted(f"{k}.npz" for k in meta):
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER, are empty or do not match meta.json")
        return 1
    bad, n = 0, 0
    if (a / "meta.json").read_text() != (b / "meta.json").read_text():
        bad += 1
        print("  meta.json differs")
    for name in na:
        za, zb = np.load(a / name), np.load(b / name)
        want = _expected_keys(meta[name[:-4]]["kind"])
        if sorted(za.files) != want or sorted(zb.files) != want or any(za[k].size == 0 for k in want):
            print(f"  {name}: not the expected arrays of a {meta[name[:-4]]['kind']} call, or an empty array")
            n, bad = n + 1, bad + 1
            continue
        for k in sorted(za.files):
            n += 1
            if not same(za[k], zb[k]):
                bad += 1
                print(f"  {name} {k}: NOT bitwise")
    verdict = "BITWISE" if bad == 0 else "NOT BITWISE"
    print(f"RESULT compare {a.name} vs {b.name}: {n - bad}/{n} arrays of {len(na)} calls equal, {verdict}")
    return 0 if bad == 0 else 1


def cmd_coverage(gcov_dir):
    """Lines never executed and lines with a never-taken branch inside SPANS.  gfortran 10.2
    -O0 compiles MIN / MAX without a branch: their arms are in census.txt, not here."""
    rc = 0
    for fname, spans in SPANS.items():
        f = gcov_dir / f"{fname}.gcov"
        if not f.exists():
            print(f"RESULT coverage {fname}: NO GCOV FILE")
            rc = 1
            continue
        never, untaken, src, nexec = [], [], None, 0
        for ln in f.read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                src = (int(m.group(2)), m.group(3).strip())
                inside = any(lo <= src[0] <= hi for lo, hi, _ in spans)
                count = m.group(1).strip()
                if inside and count == "#####":
                    never.append(src)
                elif inside and count not in ("-", "====="):
                    nexec += 1
            elif src and any(lo <= src[0] <= hi for lo, hi, _ in spans) and re.match(
                    r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken.append(src)
        names = ", ".join(f"{nm} :{lo}-{hi}" for lo, hi, nm in spans)
        if nexec == 0:                     # no executed line inside the spans: not a coverage result
            rc = 1
        print(f"RESULT coverage {fname} ({names}): {nexec} lines executed, {len(never)} lines never "
              f"executed, {len(set(untaken))} lines with a never-taken branch")
        for n, t in never:
            print(f"  UNCOVERED never-executed {fname}:{n}: {t[:110]}")
        for n, t in sorted(set(untaken)):
            print(f"  UNCOVERED never-taken-branch {fname}:{n}: {t[:110]}")
    return rc


def cmd_sites(obj_dir, names):
    """objdump -dlr of objects compiled with the oracle flags plus -g.  AT&T operand order:
    'maxsd src,dst' = (dst > src) ? dst : src;  'minsd src,dst' = (dst < src) ? dst : src."""
    print("# gfortran 10.2 -O0 -ffp-contract=off -g objects (instruction stream identical to the oracle")
    print("# objects, checked in the job), inside the source spans of the ported routines: every maxsd /")
    print("# minsd with the 24 preceding lines, and every external call (pow, exp, __powidf2 = integer")
    print("# power), each with the source line objdump -l attributes it to.")
    print("# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src.")
    for name in names:
        txt = subprocess.run(["objdump", "-dlr", "--no-show-raw-insn", f"{name}.o"], cwd=obj_dir, check=True,
                             capture_output=True, text=True).stdout
        func, line, inside, last, calls = "?", "?", False, deque(maxlen=24), {}
        for ln in txt.splitlines():
            m = re.match(r"[0-9a-f]+ <(\S+)>:", ln)
            if m:
                func = m.group(1)
                continue
            m = re.match(r"\S+/([^/\s]+\.[fF]90):(\d+)", ln)
            if m:
                line = f"{m.group(1)}:{m.group(2)}"
                inside = any(lo <= int(m.group(2)) <= hi for lo, hi, _ in SPANS.get(m.group(1), []))
                continue
            m = re.search(r"R_X86_64_PLT32\s+(\w+)", ln)
            if m and inside and not m.group(1).startswith("_gfortran"):
                calls[(func, line, m.group(1))] = calls.get((func, line, m.group(1)), 0) + 1
            if inside and re.search(r"\b(maxsd|minsd)\b", ln):
                print(f"== {name}.o <{func}> {line}")
                print("\n".join(last))
                print(ln)
            if re.match(r"\s+[0-9a-f]+:\s", ln):
                last.append(ln)
        for (fn, li, sym), n in calls.items():
            print(f"call {name}.o <{fn}> {li}: {sym} x{n}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    s = sp.add_parser("coverage"); s.add_argument("gcov_dir")
    s = sp.add_parser("sites"); s.add_argument("obj_dir"); s.add_argument("names", nargs="+")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir))
    if a.cmd == "compare":
        return cmd_compare(Path(a.a), Path(a.b))
    if a.cmd == "coverage":
        return cmd_coverage(Path(a.gcov_dir))
    return cmd_sites(Path(a.obj_dir), a.names)


if __name__ == "__main__":
    sys.exit(main())
