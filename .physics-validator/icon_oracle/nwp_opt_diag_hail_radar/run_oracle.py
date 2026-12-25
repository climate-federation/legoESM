"""ICON hydrometeor, hail and radar diagnostics compiled-oracle harness (compute node, through
scripts/cluster/icon_physics/build_run_opt_diag_hail_radar_oracle.sbatch).

  fixtures LIB OUT_DIR         run every set of fixtures.py, each in its own process; bank the inputs (in_*) and the results
                               (out_<call>__<output>) of every case in OUT_DIR/<set>_<case>.npz, the calls in OUT_DIR/meta.json
  replay LIB IN_DIR OUT_DIR    the same calls on the banked inputs of IN_DIR
  mutant LIB REF_DIR OUT_DIR SET,SET   a library with one planted change must change at least one output of these sets
  abort LIB OUT_FILE           the CALL finish arms: each must stop the process with ICON's message
  compare DIR_A DIR_B [--sp]   bitwise comparison of all banked arrays; with --sp the outputs that differ must be exactly those
                               tagged sp in fixtures.py
  coverage SCHEME_JSON GCOV..  never-executed lines and untaken branches per routine; fails if a line never ran, or if a
                               branch outside the argument prologue and the text of an abort message was not taken

Every call is made twice: all columns in one block, and spread over blocks 2 to 4 of 5 with a start and an end index
inside a block and NaN in every input cell outside the loop range.  Both must agree bitwise, and the cells outside
the range must hold what ICON leaves there.  Verdict lines start with RESULT.  Bitwise = identical bytes, shape, dtype."""
import argparse
import ctypes as C
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SENT = -999.0        # content of an INTENT(OUT) argument before the call
TIE_REL = 1.0e-6     # the two results of a tie pair must differ by more than this, relative
# buffers of oracle_state in Fortran order; the level dimension is that of the array
FIELDS = "tracer rho w temp pres u v dz z_mc z_ifc acdnc cloud_num hail_rate kef_in wdur dhail".split()
LEVELS = dict(w=1, z_ifc=1)                          # levels more than nlev
FLAT = ("cloud_num", "hail_rate", "kef_in", "wdur")  # no level dimension
# entry -> state arrays ICON reads (every other buffer is NaN), arguments after the dimensions, outputs.  Arguments: i, d =
# integer, double by value; s = text; l = integer list; a = input array.  Outputs name:shape:fill; shape c = column,
# k = column x level, e = column x threshold; fill = content of the cells outside the loop range after the call:
# zero / nhuge (ICON's init), old (INTENT(INOUT)), sent (INTENT(OUT), never written).
ENTRIES = {
    "twater": ("tracer rho dz", "np nblks", "list:l slev:i", "twater:c:zero"),
    "q_sedim": ("tracer", "np nlev nblks", "", "q_sedim:k:zero"),
    "tcond_max": ("tracer rho dz temp", "np nblks", "want:i want10:i", "tcond_max:c:old tcond10_max:c:old"),
    "dmean": ("tracer", "np nlev nblks", "name:s", "dm:k:zero"),
    "dmhail": ("tracer", "np nblks", "", "dmean:c:zero"),
    "demaxhail": ("tracer rho hail_rate kef_in", "np nblks", "tune_fac:d prhthresh:d kefthresh:d qnhthresh:d", "demax:c:zero"),
    "kef": ("tracer u v w", "np nblks", "lwindeffect:i", "kef:c:zero"),
    "hailstats": ("dhail", "np nblks", "topo:a", "dhail_mx:c:sent dhail_av:c:sent dhail_sd:c:sent"),
    "dbz3d": ("tracer rho temp cloud_num acdnc", "np nlev nblks", "", "z:k:sent"),
    "dbzcmax": ("", "np nlev nblks", "z:a", "dbz_cmax:c:nhuge"),
    "dbz850": ("", "np nlev nblks", "k850:a z:a", "dbz_850:c:zero"),
    "dbzlmx": ("z_mc z_ifc", "np nlev nblks", "z_low:d z_up:d z:a", "dbzlmx:c:zero"),
    "echotop": ("pres", "np nlev nblks necho", "z:a", "echotop_p:e:old"),
    "echotopinm": ("z_mc", "np nlev nblks necho", "z:a", "echotop_z:e:old"),
}
FILL = dict(zero=0.0, nhuge=-np.finfo(np.float64).max, sent=SENT, old=np.nan)


def load_fixtures():
    import importlib.util
    spec = importlib.util.spec_from_file_location("nwp_opt_diag_hail_radar_fixtures", HERE / "fixtures.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Layout:
    """Columns 0..ncol-1 as blocks of np: one full block, or blocks 2-4 of 5 with cells outside the loop range."""

    def __init__(self, ncol, split):
        if split:
            self.np, self.nblks, self.sb, self.eb, self.si = ncol // 3 + 2, 5, 2, 4, 2
        else:
            self.np, self.nblks, self.sb, self.eb, self.si = ncol, 1, 1, 1, 1
        slot = np.arange(ncol) + self.si - 1
        self.jc, self.jb = slot % self.np, slot // self.np + self.sb - 1
        self.ei = int(self.jc[-1]) + 1
        if self.jb[-1] != self.eb - 1:
            raise ValueError(f"{ncol} columns do not fill the blocks {self.sb}-{self.eb}")

    def scatter(self, x, fill=np.nan):
        """(column, ...) -> Fortran (np, second axis, nblks, ...); fill in the cells outside the loop range."""
        mid = x.shape[1:2]
        b = np.full((self.np, *mid, self.nblks, *x.shape[2:]), fill, dtype=x.dtype, order="F")
        b[(self.jc, slice(None), self.jb) if mid else (self.jc, self.jb)] = x
        return b

    def gather(self, b):
        x = b[self.jc, :, self.jb] if b.ndim == 3 else b[self.jc, self.jb]
        out = np.ones((self.np, self.nblks), bool)
        out[self.jc, self.jb] = False
        return np.array(x, order="C"), (b.transpose(0, 2, 1) if b.ndim == 3 else b)[out]


class Oracle:
    def __init__(self, libpath, gscp, nml):
        self.lib, self.info = C.CDLL(str(libpath)), {}
        txt, ok, num = nml.encode(), C.c_int(), C.c_double()
        self.lib.oracle_init(C.c_int(gscp), C.c_int(len(txt)), C.c_char_p(txt), C.byref(ok), C.byref(num))
        if ok.value != 1:
            raise RuntimeError("wp is not a C double")
        if gscp > 3:
            part, kef = np.zeros((8, 6), order="F"), np.zeros(3)
            self.lib.oracle_params_2mom(part.ctypes.data_as(C.c_void_p), kef.ctypes.data_as(C.c_void_p))
            self.info = dict(part=part, kef_coeff=kef)
        elif gscp > 0:
            self.info = dict(cloud_num=np.array([num.value]))

    def run(self, arrays, call, split):
        needs, dims, argspec, outs = ENTRIES[call["entry"]]
        st, arg = call["state"], call["arg"]
        ncol = len(next(iter(arrays.values())))
        lay = Layout(ncol, split)
        nlev = next(arrays[f].shape[1] - LEVELS.get(f, 0) for f in ("z", *needs.split()) if f in arrays and f not in FLAT)
        size = dict(np=lay.np, nlev=nlev, nblks=lay.nblks, necho=len(st["thresh"]))
        shapes = {f: (ncol,) if f in FLAT else (ncol, 5) if f == "dhail" else (ncol, nlev + LEVELS.get(f, 0)) for f in FIELDS}
        shapes["tracer"] = (ncol, nlev, 15)
        for f in needs.split():
            if arrays[f].shape != shapes[f] or arrays[f].dtype != np.float64:
                raise ValueError(f"{call['label']}: {f} has shape {arrays[f].shape}, dtype {arrays[f].dtype}, not {shapes[f]}")
        buf = {f: lay.scatter(arrays[f] if f in needs.split() else np.full(shapes[f], np.nan)) for f in FIELDS}
        before = {f: b.copy(order="K") for f, b in buf.items()}
        thresh = np.full(10, -999.99)
        thresh[:size["necho"]] = st["thresh"]
        ptr = (C.c_void_p * len(FIELDS))(*[buf[f].ctypes.data for f in FIELDS])
        ints = [lay.np, nlev, lay.nblks, 15, lay.sb, lay.eb, lay.si, lay.ei, *(st[k] for k in (
            "kmoist", "graupel", "twomom", "icpl", "mu_dm", "has_qi", "has_qs")), size["necho"]]
        self.lib.oracle_state(*map(C.c_int, ints), thresh.ctypes.data_as(C.c_void_p), ptr)
        args, keep = [C.c_int(size[d]) for d in dims.split()], []
        for name, kind in (a.split(":") for a in argspec.split()):
            if kind == "i":
                args.append(C.c_int(arg[name]))
            elif kind == "d":
                args.append(C.c_double(arg[name]))
            elif kind == "s":
                args += [C.c_int(len(arg[name])), C.c_char_p(arg[name].encode())]
            elif kind == "l":
                keep.append(np.array(arg[name], np.int32))
                args += [C.c_int(len(keep[-1])), keep[-1].ctypes.data_as(C.c_void_p)]
            else:                                    # an input array; topography is not read (hailcast stub)
                x = np.full(ncol, np.nan) if name == "topo" else arrays[name]
                keep.append(lay.scatter(x.astype(np.int32), 1) if x.dtype.kind == "i" else lay.scatter(x))
                args.append(keep[-1].ctypes.data_as(C.c_void_p))
        keep_before = [k.copy(order="K") for k in keep]
        out = {}
        for name, shape, fill in (o.split(":") for o in outs.split()):
            full = {"c": (ncol,), "k": (ncol, nlev), "e": (ncol, size["necho"])}[shape]
            x = np.asarray(arrays[call["old"][name]], float) if fill == "old" else np.full(full, SENT)
            if x.shape != full:
                raise ValueError(f"{call['label']}: old {name} has shape {x.shape}, not {full}")
            out[name] = (lay.scatter(x, np.nan if fill == "old" else SENT), FILL[fill])
            args.append(out[name][0].ctypes.data_as(C.c_void_p))
        getattr(self.lib, "oracle_" + call["entry"])(*args)
        for f in FIELDS:
            if buf[f].tobytes() != before[f].tobytes():
                raise AssertionError(f"{call['label']}: ICON changed its input {f}")
        if any(a.tobytes() != b.tobytes() for a, b in zip(keep, keep_before)):
            raise AssertionError(f"{call['label']}: ICON changed an input argument")
        res = {}
        for name, (b, fill) in out.items():
            res[name], rest = lay.gather(b)
            # ICON must have written every computed cell; the reflectivity has none above kstart_moist
            due = np.arange(nlev) >= st["kmoist"] - 1 if call["entry"] == "dbz3d" else True
            if name not in call["old"] and not ((res[name] != SENT) == due).all():
                raise AssertionError(f"{call['label']}: {name} is not written exactly on the computed cells")
            # an INTENT(INOUT) output must change somewhere, unless its flag of tcond_max is off: then nowhere
            on = arg.get(dict(tcond_max="want", tcond10_max="want10").get(name), 1) != 0
            if name in call["old"] and same(res[name], arrays[call["old"][name]]) == on:
                raise AssertionError(f"{call['label']}: {name} {'keeps every' if on else 'changes an'} old value")
            if not (np.isnan(rest).all() if np.isnan(fill) else (rest == fill).all()):
                raise AssertionError(f"{call['label']}: {name} outside the loop range is not {fill}")
        return res


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def both(o, arrays, call):
    one, split = o.run(arrays, call, False), o.run(arrays, call, True)
    for k in one:
        if not same(one[k], split[k]):
            raise AssertionError(f"{call['label']}: {k} depends on the block layout")
        if not np.isfinite(one[k]).all():
            raise AssertionError(f"{call['label']}: non-finite {k}")
    return one


def cmd_set(lib, out_dir, name, src):
    fx = load_fixtures()
    o = Oracle(lib, **fx.SETS[name])
    if src:                                          # replay: arrays and calls from the bank
        meta = json.loads((src / "meta.json").read_text())
        todo = []
        for f, m in meta.items():
            if m["set"] == name:
                z = np.load(src / f"{f}.npz")
                todo.append((f, {k[3:]: z[k] for k in z.files if k.startswith("in_")}, m["calls"]))
    else:
        todo = []
        for c, a, calls in fx.cases(name, o.info):
            read = {n for k in calls for n in (*ENTRIES[k["entry"]][0].split(), *k["old"].values(),
                                               *(s.split(":")[0] for s in ENTRIES[k["entry"]][2].split()))}
            todo.append((f"{name}_{c}", {k: np.asarray(v) for k, v in a.items() if k in read}, calls))   # bank what is read
    meta, ncall, nout, ntie, loose = {}, 0, 0, 0, 0
    np.savez_compressed(out_dir / f"{name}_params.npz", **{f"out_params__{k}": v for k, v in o.info.items()})
    meta[f"{name}_params"] = dict(set=name, init=fx.SETS[name], calls=[], sp=[] if fx.SETS[name]["gscp"] <= 3 else
                                  ["params__part"] if name == "t4x" else ["params__part", "params__kef_coeff"])
    first = []                                       # the first call of every case, repeated at the end of the process
    for fname, arrays, calls in todo:
        if fname.endswith("_params"):
            continue
        bank = {f"in_{k}": v for k, v in arrays.items()}
        for call in calls:
            res = both(o, arrays, call)
            if call is calls[0]:
                first.append((arrays, call, res))
            if call["differs"] and all(same(v, bank[f"out_{call['differs']}__{k}"]) for k, v in res.items()):
                print(f"RESULT {fname} {call['label']}: same result as {call['differs']} -> THE CHANGED ARGUMENT DOES NOT SHOW")
                loose += 1
            ncall, nout = ncall + 1, nout + len(res)
            for k, v in res.items():
                bank[f"out_{call['label']}__{k}"] = v
            for k, i, j in call["ties"]:
                a, b = res[k][tuple(i)], res[k][tuple(j)]
                ntie += 1
                if not abs(a - b) > TIE_REL * max(abs(a), abs(b)):
                    print(f"RESULT {fname} {call['label']}: {k}{i} = {a!r} at the tie, {k}{j} = {b!r} beside it -> TIE DOES NOT DECIDE")
                    loose += 1
        np.savez_compressed(out_dir / f"{fname}.npz", **bank)
        meta[fname] = dict(set=name, init=fx.SETS[name], calls=calls, sp=[f"{c['label']}__{k}" for c in calls for k in c["sp"]])
    ok = True
    for arrays, call, res in first:
        again = both(o, arrays, call)
        ok = ok and all(same(again[k], v) for k, v in res.items())
    print(f"RESULT {name}: {ncall} calls, {nout} output arrays, each in two block layouts: BITWISE; {ntie} ties, {loose} ties or changed"
          f" arguments without effect; first call of each case repeated at the end: {'BITWISE' if ok else 'DIFFERENT'}")
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta))
    # a control build may move a threshold off its tie: on a replay the comparison of the outputs decides, not the ties
    return 0 if ok and (src or not loose) else 1


def cmd_mutant(lib, ref, out_dir, sets):
    out_dir.mkdir(parents=True, exist_ok=True)
    differ = []
    for name in sets.split(","):
        log = subprocess.run([sys.executable, __file__, "set", str(lib), str(out_dir), name, str(ref)], capture_output=True,
                             text=True, timeout=900)
        if not (out_dir / f"{name}.meta.json").exists():     # a crash is not a detected change
            print(f"RESULT mutant {out_dir.name}: set {name} stopped: {(log.stdout + log.stderr).strip().splitlines()[-1]} -> NO RESULT")
            return 1
        for f in sorted(out_dir.glob(f"{name}_*.npz")):
            za, zb = np.load(ref / f.name), np.load(f)
            differ += [f"{f.stem}:{k[4:]}" for k in za.files if not same(za[k], zb[k])]
    print(f"RESULT mutant {out_dir.name}: {len(differ)} output arrays change (first: {differ[:3]}) -> {'REJECTED' if differ else 'SURVIVES'}")
    return 0 if differ else 1


def cmd_all(lib, out_dir, src):
    out_dir.mkdir(parents=True, exist_ok=True)
    fx, meta = load_fixtures(), {}
    for name in fx.SETS:
        rc = subprocess.run([sys.executable, __file__, "set", str(lib), str(out_dir), name, *([str(src)] if src else [])],
                            timeout=900).returncode
        if rc:
            print(f"RESULT {out_dir.name}: SET {name} FAILED (exit {rc})")
            return 1
        part = out_dir / f"{name}.meta.json"
        meta.update(json.loads(part.read_text()))
        part.unlink()
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=0) + "\n")
    print(f"RESULT {out_dir.name}: {len(meta)} files, {sum(len(m['calls']) for m in meta.values())} calls,"
          f" {sum(f.stat().st_size for f in out_dir.glob('*'))} bytes")
    return 0


def cmd_abort(lib, out_file, child):
    fx = load_fixtures()
    if child:
        _, name, entry, state, arg, _ = next(a for a in fx.ABORT if a[0] == child)
        o = Oracle(lib, **fx.SETS.get(name, dict(gscp=0, nml="")))
        n = 12
        arrays = {f: np.ones((n,) if f in FLAT else (n, 6 + LEVELS.get(f, 0))) for f in ENTRIES[entry][0].split()}
        arrays.update(tracer=np.ones((n, 6, 15)), zero=np.zeros(n))
        o.run(arrays, fx.call(child, entry, state, arg, dict(tcond_max="zero", tcond10_max="zero")), False)
        return 0
    lines, bad = [], 0
    for label, *_, want in fx.ABORT:
        r = subprocess.run([sys.executable, __file__, "abort", str(lib), str(out_file), "--child", label],
                           capture_output=True, text=True, timeout=600)
        hit = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if want in ln]
        ok = r.returncode == 7 and bool(hit)         # 7 = ERROR STOP of oracle_abort, not a crash
        bad += not ok
        lines.append(f"{label}: exit {r.returncode}; ICON message: {hit[0] if hit else 'NOT FOUND'}")
        print(f"RESULT abort {lines[-1]} -> {'STOPS AS EXPECTED' if ok else 'WRONG'}")
        if not ok:
            print((r.stdout + r.stderr)[-1500:])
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
        if set(za.files) != set(zb.files):
            wrong.append(f)
            continue
        for k in za.files:
            x, y = za[k], zb[k]
            if x.shape != y.shape or x.dtype != y.dtype or (k.startswith("in_") and not same(x, y)):
                wrong.append(f"{f}:{k}")             # never an expected difference
                continue
            if k.startswith("in_"):
                continue
            n += 1
            if not same(x, y):
                differ.add(f"{f[:-4]}:{k[4:]}")
                cells = x != y
                rel = (np.abs(x - y)[cells] / np.maximum(np.abs(x[cells]), np.abs(y[cells]))).max() if cells.any() else 0.0
                print(f"  {f[:-4]} {k}: NOT bitwise ({int(cells.sum())} of {x.size} cells differ, max rel diff {rel:.3e})")
    head = (f"RESULT compare {a.name} vs {b.name}: {n - len(differ)}/{n} output arrays bitwise equal"
            + (f"; STRUCTURE OR INPUT MISMATCH in {wrong}" if wrong else ""))
    if not sp:
        ok = n > 0 and not differ and not wrong
        print(head + (" -> BITWISE" if ok else " -> NOT BITWISE"))
        return 0 if ok else 1
    want = {f"{c}:{k}" for c, m in meta.items() for k in m["sp"]}
    ok = differ == want and not wrong
    print(head + (f"; {len(differ)} arrays differ, all of them the declared single-precision set -> SP SET MATCHES" if ok
                  else f" -> SP SET MISMATCH (undeclared {sorted(differ - want)}; declared but equal {sorted(want - differ)})"))
    return 0 if ok else 1


def cmd_coverage(scheme, gcovs):
    rows = json.loads(scheme.read_text())["routines"]
    bad = 0
    for gcov in gcovs:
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
                untaken.setdefault(src[0], [src[1], 0])[1] += 1
        mine = sorted((r for r in rows if (r["name"] == "calc_qsum") == ("diagnose_pres_temp" in gcov.name)), key=lambda r: r["line"])
        for r, end in zip(mine, [x["line"] for x in mine[1:]] + [10**9]):
            nv = {k: v for k, v in never.items() if r["line"] <= k < end}
            ut = {k: v for k, v in untaken.items() if r["line"] <= k < end and k not in nv}
            done = sum(r["line"] <= k < end for k in ran)
            if r["name"].startswith("maximize_field"):
                print(f"RESULT coverage {r['name']} (:{r['line']}): not compiled (not applicable)")
                continue
            print(f"RESULT coverage {r['name']} (:{r['line']}): {done} lines executed, {len(nv)} never executed,"
                  f" {sum(n for _, n in ut.values())} untaken branches on {len(ut)} executed lines")
            real = [k for k, (v, _) in ut.items() if k > r["line"] + 3 and "//TRIM(chydrotype)//" not in v
                    and not v.startswith("END SUBROUTINE")]
            if nv or real:
                print(f"RESULT coverage {r['name']}: lines {sorted([*nv, *real])} -> UNCOVERED CODE")
                bad = 1
            if done < 2:                             # an empty or foreign gcov file must not look like full coverage
                print(f"RESULT coverage {r['name']} -> NO COVERAGE DATA")
                bad = 1
            for k, v in sorted(nv.items()):
                print(f"  UNCOVERED never-executed :{k}: {v[:120]}")
            for k, (v, n) in sorted(ut.items()):
                print(f"  UNCOVERED {n} untaken :{k}: {v[:120]}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for cmd, names in (("fixtures", "lib out"), ("replay", "lib src out"), ("abort", "lib out"), ("compare", "a b"),
                       ("mutant", "lib src out sets")):
        s = sp.add_parser(cmd)
        for n in names.split():
            s.add_argument(n, type=str if n == "sets" else Path)
        if cmd == "compare":
            s.add_argument("--sp", action="store_true")
        if cmd == "abort":
            s.add_argument("--child")
    s = sp.add_parser("set")
    s.add_argument("lib", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("name")
    s.add_argument("src", type=Path, nargs="?")
    s = sp.add_parser("coverage")
    s.add_argument("scheme", type=Path)
    s.add_argument("gcov", type=Path, nargs="+")
    a = ap.parse_args()
    if a.cmd in ("fixtures", "replay"):
        return cmd_all(a.lib, a.out, getattr(a, "src", None))
    if a.cmd == "mutant":
        return cmd_mutant(a.lib, a.src, a.out, a.sets)
    if a.cmd == "set":
        return cmd_set(a.lib, a.out, a.name, a.src)
    if a.cmd == "abort":
        return cmd_abort(a.lib, a.out, a.child)
    if a.cmd == "compare":
        return cmd_compare(a.a, a.b, a.sp)
    return cmd_coverage(a.scheme, a.gcov)


if __name__ == "__main__":
    sys.exit(main())
