"""ICON hailcast compiled-oracle harness (compute node, through scripts/cluster/icon_physics/build_run_hailcast_oracle.sbatch).

  fixtures LIB OUT [SRC]      run fixtures.py (or, with SRC, the banked inputs of SRC) and write OUT/<case>.npz: in_*, out_*
  trace LIB SRC OUT           the trace build on the banked driver inputs, with different values in the variables that ICON leaves
                              unset: results that change depend on uninitialised memory.  Writes OUT/trace_<case>.npz
  compare A B                 bitwise comparison of all arrays of two directories
  mutant LIB SRC OUT          a library with one planted change must change at least one output
  coverage GCOV               never-executed lines and untaken branches per routine; a line that never ran is a failure

hailstone_driver runs twice per case: all columns in one block, and spread over blocks 2 to 4 of 5 with NaN in every input
cell outside the loop range; both must agree bitwise.  Bitwise = identical bytes, shape, dtype.  Verdicts start with RESULT."""
import ctypes as C
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FX = load("nwp_hailcast_fixtures", HERE / "fixtures.py")
HR = load("nwp_opt_diag_hail_radar_run_oracle", HERE.parent / "nwp_opt_diag_hail_radar" / "run_oracle.py")   # Layout, same
Layout, same = HR.Layout, HR.same
# dummy arguments in ICON's order; o = result, u = updated, i = input
KERNELS = {
    "terminl": "DENSA:i DENSE:i D:i VT:o TC:i",
    "vaporclose": "DELRW:o TS:i TC:i ITYPE:i",
    "massagr": "D:u GM:o GM1:o GMW:o GMI:o DGM:o DGMW:o DGMI:o DGMV:o DI:o ANU:o RE:o AE:o TC:i TS:i P:i DENSE:u DENSA:i FW:i VT:i"
               " XW:i XI:i SEKDEL:i ITYPE:i DELRW:i",
    "heatbud": "TS:u TSm1:i TSm2:i FW:u TC:i DELRW:i D:i DENSA:i GM1:i GM:i DGM:i DGMW:i DGMI:i DI:i RE:i AE:i SEKDEL:i ITYPE:u",
    "breakup": "DENSE:i D:o GM:u FW:u CRIT:i",
    "melt": "D:u TLAYER:i PLAYER:i RLAYER:i LDEPTH:i VT:i",
}
FIELDS = "tracer rho w temp pres z_ifc topo wdur dhail".split()
START = "ifout lev verh wfzlp zfzl rfzl vufzl densafzl".split()
STEP = "ifout lev itype cloudon sec verh p z tc rs vu vt densa xw xi delrw ts d dense fw gm".split()
END = "d fw z p ldepth vt tlayer player rlayer".split()
MAXSTEP = 1441
DRIVER = ("storm", "regime", "levels65", "undefined")          # cases of hailstone_driver


class Oracle:
    def __init__(self, path):
        self.lib = C.CDLL(str(path))
        ok, self.const = C.c_int(), np.zeros(7)
        self.lib.oracle_constants(C.byref(ok), self.const.ctypes.data_as(C.c_void_p))
        if ok.value != 1:
            raise RuntimeError("wp is not a C double")

    def kernel(self, name, inp):
        """One call per point; a result starts as NaN, so ICON may not read it."""
        spec = [s.split(":") for s in KERNELS[name].split()]
        if set(inp) != {a for a, k in spec if k != "o"}:
            raise ValueError(f"{name}: arguments {sorted(inp)}")
        n = len(next(iter(inp.values())))
        buf = {a: np.full(n, np.nan) if k == "o" else np.array(inp[a]) for a, k in spec}
        fn = getattr(self.lib, f"__mo_diag_hailcast_MOD_{name}")
        fn.restype = None
        for i in range(n):
            fn(*(C.c_void_p(b.ctypes.data + i * b.itemsize) for b in buf.values()))
        for a, k in spec:
            if k == "i" and not same(buf[a], inp[a]):
                raise AssertionError(f"{name} changed its input {a}")
        for b in buf.values():                        # one bit pattern for NaN
            if b.dtype.kind == "f":
                b[np.isnan(b)] = np.nan
        return {a: buf[a] for a, k in spec if k != "i"}

    def driver(self, a, split, wdur_min=FX.WDUR_MIN):
        lay = Layout(len(a["wdur"]), split)
        buf = {f: lay.scatter(a[f]) for f in FIELDS}
        old = {f: b.copy(order="K") for f, b in buf.items()}
        ptr = (C.c_void_p * len(FIELDS))(*[buf[f].ctypes.data for f in FIELDS])
        self.lib.oracle_driver(*map(C.c_int, (lay.np, a["temp"].shape[1], lay.nblks, lay.sb, lay.eb, lay.si, lay.ei)), C.c_double(wdur_min), ptr)
        if any(buf[f].tobytes() != old[f].tobytes() for f in FIELDS[:-1]):
            raise AssertionError("hailstone_driver changed an input")
        res, rest = lay.gather(buf["dhail"])
        if not np.isnan(rest).all():
            raise AssertionError("hailstone_driver wrote outside the loop range")
        return res

    def trace(self, a, poison):
        ncol, nlev = a["temp"].shape
        b = dict(col=np.full((ncol, 2 * nlev + 2), np.nan), start=np.full((ncol, 5, 8), np.nan),
                 step=np.full((ncol, 5, MAXSTEP, 21), np.nan), end=np.full((ncol, 5, 9), np.nan), nstep=np.zeros((ncol, 5), np.int32))
        self.lib.hc_set(C.c_double(poison), *map(C.c_int, (nlev, ncol, MAXSTEP)), *(C.c_void_p(b[k].ctypes.data) for k in ("col", "start", "step", "end", "nstep")))
        return self.driver(a, False), b


def save(out, name, inp, res):
    np.savez_compressed(out / f"{name}.npz", **{f"in_{k}": v for k, v in inp.items()}, **{f"out_{k}": v for k, v in res.items()})


def read(src, name):
    z = np.load(src / f"{name}.npz")
    return {k[3:]: z[k] for k in z.files if k.startswith("in_")}


def cmd_fixtures(lib, out, src=None):
    out.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    save(out, "constants", {}, dict(zip("grav rd rv alv als alf pi".split(), o.const)))
    fail = False
    kern = {k: read(src, k) for k in KERNELS} if src else FX.kernels(o.kernel)
    for name, inp in kern.items():
        res = o.kernel(name, inp)
        bad = {k: np.where(np.isnan(v))[0].tolist() for k, v in res.items() if np.isnan(v).any()}
        ok = bad == FX.NAN.get(name, {}) and not any(np.isinf(v).any() for v in res.values())
        fail |= not ok
        print(f"RESULT {name}: {len(next(iter(inp.values())))} points, NaN results: {bad or 'none'} -> {'AS EXPECTED' if ok else 'UNEXPECTED'}")
        save(out, name, inp, res)
    for name, a in [(k, read(src, k)) for k in DRIVER] if src else FX.columns():
        if name == "undefined":                       # the result depends on memory ICON never set: only `trace` runs this case
            save(out, name, a, {})
            continue
        one = o.driver(a, False)
        layout = same(one, o.driver(a, True)) and same(one, o.driver(a, False))
        d = one[a["wdur"] > FX.WDUR_MIN]
        print(f"RESULT {name}: {len(one)} columns, {len(d)} active; two block layouts and a repeated call {'BITWISE' if layout else 'DIFFERENT'};"
              f" diameters {np.nanmin(d):.4g} to {np.nanmax(d):.4g} mm, {int((d == 0).sum())} of {d.size} zero, finite: {bool(np.isfinite(one).all())}")
        if not (layout and np.isfinite(one).all()):
            return 1
        two = o.driver(a, False, FX.WDUR_MIN_2)          # a threshold that is not ICON's default
        moved = (two != one).any(1)
        ok = moved.any() and not moved[(a["wdur"] <= FX.WDUR_MIN) | (a["wdur"] > FX.WDUR_MIN_2)].any()
        fail |= not ok
        print(f"RESULT {name}: with wdur_min = {FX.WDUR_MIN_2:g} s {int(moved.sum())} columns differ, all between the two thresholds: {'yes' if ok else 'NO'}")
        save(out, name, a, dict(dhail=one, dhail_wdur_min_2=two))
    return int(fail)


def pairs(mask):
    return [(int(i), int(h) + 1) for i, h in zip(*np.where(mask))]


def steps_from_kernels(o, s, n):
    """Fall speed and vapour difference of every traced step but the first, recomputed by ICON's routines from the traced
    values of the step before: shows that the trace holds what its column names say."""
    v = {k: s[..., i] for i, k in enumerate(STEP)}
    m = np.arange(1, s.shape[2]) < n[..., None]
    old, new = ({k: x[:, :, sl][m] for k, x in v.items()} for sl in (slice(None, -1), slice(1, None)))
    vt = o.kernel("terminl", dict(DENSA=old["densa"], DENSE=old["dense"], D=old["d"], TC=old["tc"]))["VT"]
    dr = o.kernel("vaporclose", dict(TS=old["ts"], TC=new["tc"], ITYPE=old["itype"].astype(np.int32)))["DELRW"]
    return same(vt, new["vt"]) and same(dr, new["delrw"]), vt.size


def cmd_trace(lib, src, out):
    out.mkdir(parents=True, exist_ok=True)
    o, bad = Oracle(lib), False
    for name in DRIVER:
        a = read(src, name)
        if name == "undefined":                       # finite values only: a NaN start opens reads inside the growth routines
            (d0, t0), (d1, t1) = o.trace(a, 0.0), o.trace(a, 1.0)
            unset, moves = pairs(t0["start"][..., 0] == 1), pairs(d0 != d1)
            ok = unset == FX.UNSET and moves == FX.MOVES
            print(f"RESULT trace {name}: {len(unset)} embryos without a start level, the diameter of {len(moves)} depends on what the unset"
                  f" variables hold (0 or 1) -> {'AS EXPECTED' if ok else f'UNEXPECTED {unset} {moves}'}")
            bad |= not ok
            np.savez_compressed(out / f"trace_{name}.npz", out_dhail_poison0=d0, out_dhail_poison1=d1, out_start=t0["start"], out_nstep=t0["nstep"])
            continue
        runs = [o.trace(a, p) for p in (np.nan, 0.0, 1.0e30)]
        dhail, t = runs[0]
        n, ref = t["nstep"], np.load(src / f"{name}.npz")["out_dhail"]
        p, fw, z = (t["end"][..., END.index(k)] for k in ("p", "fw", "z"))
        melt = (n > 0) & ~(p < a["pres"][:, :1]) & ~(np.abs(fw - 1.0) < 0.001) & (z > 0)      # :517-522: only then ICON sets the layer means
        for _, u in runs[1:]:
            u["end"][..., 6:][(n > 0) & ~melt] = np.nan
        d = t["end"][..., 0]                          # the diameter follows from the traced one as in :552-559
        d = np.where((n > 0) & (np.where(d > 0.254, 0.0, d * 1000.0) > a["dhail"]), np.where(d > 0.254, 0.0, d * 1000.0), a["dhail"])
        cols = FX.TRACED[name]
        nmax = int(n[cols].max())
        ok_kernel, nk = steps_from_kernels(o, t["step"][cols][:, :, :nmax], n[cols])
        checks = {"diameters equal to the unchanged file's": all(same(r, ref) for r, _ in runs), "traced values independent of the unset variables":
                  all(same(t[k], u[k]) for _, u in runs[1:] for k in ("col", "start", "step", "end", "nstep")), "every embryo has a start level":
                  not (t["start"][..., 0] == 1).any(), "active columns are those above the threshold": bool(((n > 0).T == (a["wdur"] > FX.WDUR_MIN)).all()),
                  "layer means set where MELT is due and nowhere else": bool((np.isnan(t["end"][..., 6:]) == ~melt[..., None]).all()), "diameters follow from the traced end": same(d, ref),
                  f"fall speed and vapour difference of {nk} traced steps recomputed by ICON's routines": ok_kernel}
        end = dict(top=(t["end"][..., 3] < a["pres"][:, :1]) & (n > 0), water=np.abs(t["end"][..., 1] - 1) < 1e-3, below_ground=t["end"][..., 2] <= 0, melt=melt)
        print(f"RESULT trace {name}: " + "; ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items())
              + f" -> {'BITWISE' if all(checks.values()) else 'NOT BITWISE'}; steps per embryo {n[n > 0].min()} to {n.max()}; ends " + ", ".join(f"{k} {int(v.sum())}" for k, v in end.items()))
        bad |= not all(checks.values())
        np.savez_compressed(out / f"trace_{name}.npz", out_col=t["col"], out_start=t["start"], out_end=t["end"], out_nstep=n,
                            out_step_columns=np.array(cols), out_step=t["step"][cols][:, :, :nmax])
    return int(bad)


def cmd_compare(a, b, quiet=False):
    na, nb = (sorted(f.name for f in d.glob("*.npz")) for d in (a, b))
    differ, n = [] if na and na == nb else ["FILE SETS"], 0
    for f in na if na == nb else ():
        za, zb = np.load(a / f), np.load(b / f)
        if za.files != zb.files:
            differ.append(f)
            continue
        for k in za.files:
            n += 1
            if not same(za[k], zb[k]):
                differ.append(f"{f[:-4]}:{k}")
    print(f"RESULT compare {a.name} vs {b.name}: {n - len(differ)}/{n} arrays bitwise equal" + (f"; differ: {differ[:6]}" if differ else "")
          + (" -> NOT BITWISE" if differ else " -> BITWISE"))
    return 1 if differ else 0


def cmd_mutant(lib, src, out):
    try:
        cmd_fixtures(lib, out, src)
    except (AssertionError, ValueError) as e:
        print(f"check stopped: {e}")
    d = [f"{f.stem}:{k[4:]}" for f in sorted(out.glob("*.npz")) for za, zb in [(np.load(src / f.name), np.load(f))]
         for k in za.files if k.startswith("out_") and not same(za[k], zb[k])]
    print(f"RESULT mutant {out.name}: {len(d)} output arrays change ({', '.join(d[:4])}) -> {'REJECTED' if d else 'SURVIVES'}")
    return 0 if d else 1


def cmd_coverage(gcov):
    starts = {}
    never, untaken, ran, src = {}, {}, set(), None
    for ln in gcov.read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m[2]), m[3].strip())
            s = re.match(r"SUBROUTINE\s+(\w+)", src[1], re.I)
            if s:
                starts[s[1]] = src[0]
            if m[1].strip() == "#####":
                never[src[0]] = src[1]
            elif m[1].strip()[0].isdigit():
                ran.add(src[0])
        elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
            untaken.setdefault(src[0], [src[1], 0])[1] += 1
    names, bad = sorted(starts, key=starts.get), 0
    for r, end in zip(names, [starts[x] for x in names[1:]] + [10**9]):
        lo = starts[r]
        nv = {k: v for k, v in never.items() if lo <= k < end}
        ut = {k: v for k, v in untaken.items() if lo <= k < end and k not in nv}
        done = sum(lo <= k < end for k in ran)
        bad += done < 5 or bool(nv)
        print(f"RESULT coverage {r} (:{lo}): {done} lines executed, {len(nv)} never executed, {sum(c for _, c in ut.values())} untaken branches on"
              f" {len(ut)} executed lines{'' if done > 1 else ' -> NO COVERAGE DATA'}")
        for k, v in sorted(nv.items()):
            print(f"  UNCOVERED never-executed :{k}: {v[:120]}")
        for k, (v, c) in sorted(ut.items()):
            print(f"  UNCOVERED {c} untaken :{k}: {v[:120]}")
    return 0 if len(names) == 7 and not bad else 1


if __name__ == "__main__":
    sys.exit(dict(fixtures=cmd_fixtures, trace=cmd_trace, compare=cmd_compare, mutant=cmd_mutant, coverage=cmd_coverage)[sys.argv[1]](*map(Path, sys.argv[2:])))
