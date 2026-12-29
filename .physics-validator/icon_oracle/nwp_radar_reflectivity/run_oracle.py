"""ICON radar reflectivity compiled-oracle harness (compute node, through
scripts/cluster/icon_physics/build_run_reflectivity_oracle.sbatch).

  fixtures LIB OUT_DIR        run every set of fixtures.py, each in its own process (ICON caches coefficients at the
                              first call); bank inputs as passed (in_*) and results (out_*) in OUT_DIR/<set>_<case>.npz
  set LIB OUT_DIR SET         one set (called by `fixtures`)
  abort LIB OUT_FILE          the CALL finish arms: each must stop the process with ICON's message
  compare DIR_A DIR_B [--sp]  bitwise comparison of every banked output; file sets, key sets and inputs must agree.
                              With --sp the arrays that differ must be exactly those tagged sp in fixtures.py
  coverage GCOV SCHEME_JSON   never-executed lines and untaken branches per routine

Verdict lines start with RESULT.  Bitwise = identical bytes, shape and dtype."""
import argparse
import ctypes as C
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as fx  # noqa: E402

# Arguments in Fortran order as name:kind[:shape]; i / d = integer / double by value, in = array ICON must not
# change, io / ioi = double / integer array read back.  Shapes are checked before the call.
_RANGE = "npr:i nlev:i nblks:i startblk:i endblk:i jk_start:i startidx1:i endidx2:i light:i full:i "
_CONST = "rho_w:d rho_ice:d k_w:d k_ice:d t_melt:d q_crit:d "
_CELL = "npr,nlev,nblks"
ENTRIES = {
    "info": "ok:ioi:1 c:io:5",
    "init_1mom": "igscp:i mu_rain:d",
    "params_1mom": "isnow:ioi:1 p:io:8 mma:io:10 mmb:io:10",
    "dbz_1mom": _RANGE + "igscp:i igscpaer:i has_aer:i has_qg:i has_ncs:i has_nc3:i " + _CONST
                + " ".join(f"{a}:in:{_CELL}" for a in ("t", "rho", "qc", "qr", "qi", "qs", "qg"))
                + f" ncs:in:npr,nblks nc3:in:{_CELL} z:io:{_CELL}",
    "params_2mom": "part:io:5,6 geo:io:2 cmu:io:5 cmu5:ioi:1",
    "mue": "n:i d:in:n mue:io:n",
    "dbz_2mom": _RANGE + "mu_dm:i has_lg:i has_lh:i " + _CONST
                + " ".join(f"{a}:in:{_CELL}" for a in ("t", "rho", *("q" + s for s in fx.TWO), *("n" + s for s in fx.TWO),
                                                       "qlg", "qlh")) + f" z:io:{_CELL}",
}
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
_CT = {"i": C.c_int, "d": C.c_double, "in": _PD, "io": _PD, "ioi": _PI}


class Oracle:
    def __init__(self, libpath, setname):
        self.lib, self.spec = C.CDLL(str(libpath)), {}
        for name, s in ENTRIES.items():
            self.spec[name] = [(a.split(":") + [None])[:3] for a in s.split()]
            fn = getattr(self.lib, "oracle_" + name)
            fn.restype, fn.argtypes = None, [_CT[kind] for _, kind, _ in self.spec[name]]
        i = self.read("info")
        if i["ok"][0] != 1:
            raise RuntimeError("wp is not a C double")
        self.info, s = dict(c=i["c"]), fx.SETS[setname]
        if s["kind"] == 1:
            self.call("init_1mom", igscp=s["igscp"], mu_rain=s["mu_rain"])
            self.params = self.read("params_1mom")
        else:
            txt = s["nml"].encode()
            self.lib.oracle_init_2mom.restype = None
            self.lib.oracle_init_2mom(C.c_int(s["gscp"]), C.c_int(len(txt)), C.c_char_p(txt))
            self.params = self.read("params_2mom")
        self.info.update(self.params)

    def read(self, name):
        """An entry without inputs: NaN / -999 filled buffers in, values out."""
        buf = {a: np.full(eval(f"({sh},)"), np.nan if k == "io" else -999) for a, k, sh in self.spec[name]}  # noqa: S307
        return self.call(name, **buf)[1]

    def call(self, name, **kw):
        """Returns (inputs as passed, io arrays after the call); works on Fortran-ordered copies."""
        spec = self.spec[name]
        if set(kw) != {a for a, _, _ in spec}:
            raise TypeError(f"{name}: arguments {sorted(set(kw) ^ {a for a, _, _ in spec})} missing or unknown")
        scal = {a: int(kw[a]) for a, kind, _ in spec if kind == "i"}
        args, buf, before = [], {}, {}
        for a, kind, shape in spec:
            if kind in ("i", "d"):
                args.append(int(kw[a]) if kind == "i" else float(kw[a]))
                before[a] = np.asarray(args[-1])
                continue
            buf[a] = np.array(kw[a], dtype=np.int32 if kind == "ioi" else np.float64, order="F", copy=True)
            want = tuple(eval(d, {}, scal) for d in shape.split(","))  # noqa: S307 (own spec strings)
            if buf[a].shape != want:
                raise ValueError(f"{name}: {a} has shape {buf[a].shape}, the wrapper declares {want}")
            before[a] = buf[a].copy(order="F")
            args.append(buf[a])
        getattr(self.lib, "oracle_" + name)(*args)
        for a, kind, _ in spec:
            if kind == "in" and buf[a].tobytes() != before[a].tobytes():
                raise AssertionError(f"{name}: INTENT(IN) {a} modified")
        return before, {a: buf[a] for a, kind, _ in spec if kind in ("io", "ioi")}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def cmd_set(lib, out_dir, name):
    o = Oracle(lib, name)
    meta, z = {}, {}

    def bank(case, entry, before, out, sp):
        np.savez_compressed(out_dir / f"{name}_{case}.npz", **{f"in_{k}": v for k, v in before.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        meta[f"{name}_{case}"] = dict(set=name, init=fx.SETS[name], entry=entry, sp=list(sp))
        for k, v in out.items():
            if not np.isfinite(v).all():
                raise AssertionError(f"{name}_{case}: non-finite {k}")
    bank("params", "params", {"c": o.info["c"]}, o.params, ("part", "geo") if "part" in o.params else ())
    if "part" in o.params:
        d = fx.mue_diameters(o.params["cmu"][3])
        bank("mue", "mue", *o.call("mue", n=d.size, d=d, mue=np.full(d.size, fx.SENT)), ())
    first = None
    for case, entry, kw, sp in fx.cases(name, o.info):
        before, out = o.call(entry, **kw)
        first = first or (case, entry, kw)
        z[case] = out["z"]
        bank(case, entry, before, out, sp)
        mask = np.zeros(out["z"].shape, bool)     # the cells of ICON's loop range
        s, e = kw["startblk"] - 1, kw["endblk"] - 1
        for jb in range(s, e + 1):
            mask[kw["startidx1"] - 1 if jb == s else 0:kw["endidx2"] if jb == e else kw["npr"], kw["jk_start"] - 1:, jb] = True
        ok = (out["z"][~mask] == fx.SENT).all() and (out["z"][mask] >= 0.0).all()
        print(f"RESULT {name}_{case}: {int(mask.sum())} cells computed, {int((out['z'][mask] > 0).sum())} with z > 0,"
              f" max {out['z'][mask].max():.3e} mm6/m3, untouched cells kept and none negative: {ok}")
        if not ok:
            return 1
        for line in fx.reach(case, entry, kw, o.info):
            print(f"  reach {name}_{case} (below/at/above): {line}")
    ok = same(o.call(first[1], **first[2])[1]["z"], z[first[0]])
    print(f"RESULT {name}: {first[0]} as the first call vs repeated as the last call: {'BITWISE' if ok else 'DIFFERENT'}")
    if not ok:
        return 1
    if "verbose" in z:
        ok = same(z["verbose"], z["mix"])
        print(f"RESULT {name}: printing on (first call) vs off (later call): {'BITWISE' if ok else 'DIFFERENT'}")
        if not ok:
            return 1
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta))
    return 0


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in fx.SETS:
        rc = subprocess.run([sys.executable, __file__, "set", str(lib), str(out_dir), name], timeout=600).returncode
        if rc:
            print(f"RESULT fixtures {out_dir}: SET {name} FAILED (exit {rc})")
            return 1
    meta = {}
    for name in fx.SETS:
        part = out_dir / f"{name}.meta.json"
        meta.update(json.loads(part.read_text()))
        part.unlink()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    size = sum(f.stat().st_size for f in out_dir.glob("*"))
    print(f"RESULT fixtures {out_dir}: {len(meta)} calls banked in {len(fx.SETS)} processes, {size} bytes")
    return 0


def cmd_abort(lib, out_file, child):
    if child:
        o = Oracle(lib, "g2m0" if child == "no_graupel" else "g1m0")
        kw = next(k for lab, _, k, _ in fx.abort_calls(o.info) if lab == child)
        o.call("dbz_1mom", **kw)
        return 0
    c = Oracle(lib, "g1m0").info
    lines, bad = [], 0
    for label, _, _, want in fx.abort_calls(c):
        r = subprocess.run([sys.executable, __file__, "abort", str(lib), str(out_file), "--child", label],
                           capture_output=True, text=True, timeout=600)
        hit = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if want in ln]
        ok = r.returncode == 7 and bool(hit)             # 7 = ERROR STOP of oracle_abort, not a crash
        bad += not ok
        lines.append(f"{label}: exit {r.returncode}; ICON message: {hit[0] if hit else 'NOT FOUND'}")
        print(f"RESULT abort {lines[-1]} -> {'STOPS AS EXPECTED' if ok else 'WRONG'}")
    out_file.write_text("\n".join(lines) + "\n")
    return 1 if bad else 0


def cmd_compare(a, b, sp):
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    text, text_b = ((d / "meta.json").read_text() for d in (a, b))
    meta = json.loads(text)
    if not na or na != nb or text != text_b or sorted(meta) != [f[:-4] for f in na]:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS OR META DIFFER")
        return 1
    n, differ, wrong = 0, set(), []
    for f in na:
        za, zb = np.load(a / f), np.load(b / f)
        keys = [k for k in za.files if k.startswith("out_")]
        if set(za.files) != set(zb.files) or not keys:
            wrong.append(f)
            continue
        # the inputs of the two-moment sets are built from the compiled particle table: same rule as the outputs
        for k in za.files:
            if k.startswith("in_") and not same(za[k], zb[k]):
                wrong.append(f"{f}:{k}")
        for k in keys:
            n += 1
            x, y = za[k], zb[k]
            if x.shape != y.shape or x.dtype != y.dtype:     # never an expected difference
                wrong.append(f"{f}:{k}")
            elif not same(x, y):
                differ.add(f"{f[:-4]}:{k[4:]}")
                cells = x != y
                rel = (np.abs(x - y)[cells] / np.maximum(np.abs(x[cells]), np.abs(y[cells]))).max() if cells.any() else 0.0
                print(f"  {f[:-4]} {k}: NOT bitwise ({int(cells.sum())} of {x.size} cells differ, max rel diff {rel:.3e})")
    head = (f"RESULT compare {a.name} vs {b.name}: {n - len(differ)}/{n} output arrays bitwise equal"
            + (f"; STRUCTURE OR INPUT MISMATCH in {wrong}" if wrong else ""))
    if not sp:
        ok = not differ and not wrong
        print(head + (" -> BITWISE" if ok else " -> NOT BITWISE"))
        return 0 if ok else 1
    want = {f"{c}:{k}" for c, m in meta.items() for k in m["sp"]}
    ok = differ == want and not wrong
    print(head + (f"; {len(differ)} arrays differ, all of them the declared single-precision set -> SP SET MATCHES" if ok
                  else f" -> SP SET MISMATCH (undeclared {sorted(differ - want)}; declared but equal {sorted(want - differ)})"))
    return 0 if ok else 1


def cmd_coverage(gcov, scheme):
    rows = sorted(json.loads(scheme.read_text())["routines"], key=lambda r: r["line"])
    never, untaken, ran, src = {}, {}, set(), None
    for ln in gcov.read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m.group(2)), m.group(3).strip())
            if m.group(1).strip() == "#####":
                never[src[0]] = src[1]
            elif m.group(1).strip()[0].isdigit():
                ran.add(src[0])
        elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
            untaken[src[0]] = src[1]
    for r, end in zip(rows, [x["line"] for x in rows[1:]] + [10**9]):
        nv = {k: v for k, v in never.items() if r["line"] <= k < end}
        ut = {k: v for k, v in untaken.items() if r["line"] <= k < end and k not in nv}
        done = sum(r["line"] <= k < end for k in ran)
        if done < 50:                                     # an empty or foreign gcov file must not look like full coverage
            print(f"RESULT coverage {r['name']}: only {done} executed lines found -> NO COVERAGE DATA")
            return 1
        print(f"RESULT coverage {r['name']} (:{r['line']}): {done} lines executed, {len(nv)} never executed,"
              f" {len(ut)} executed lines with an untaken branch")
        for lab, d in (("never-executed", nv), ("untaken-branch", ut)):
            for k, v in sorted(d.items()):
                print(f"  UNCOVERED {lab} :{k}: {v[:120]}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for cmd, names in (("fixtures", "lib out"), ("set", "lib out name"), ("abort", "lib out"), ("compare", "a b"),
                       ("coverage", "gcov scheme")):
        s = sp.add_parser(cmd)
        for n in names.split():
            s.add_argument(n, type=str if n == "name" else Path)
        if cmd == "compare":
            s.add_argument("--sp", action="store_true")
        if cmd == "abort":
            s.add_argument("--child")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, a.out)
    if a.cmd == "set":
        return cmd_set(a.lib, a.out, a.name)
    if a.cmd == "abort":
        return cmd_abort(a.lib, a.out, a.child)
    if a.cmd == "compare":
        return cmd_compare(a.a, a.b, a.sp)
    return cmd_coverage(a.gcov, a.scheme)


if __name__ == "__main__":
    sys.exit(main())
