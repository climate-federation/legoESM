"""ICON upper-atmosphere heating (Schumann-Runge, extreme UV, NO) compiled-oracle harness (compute node, through
scripts/cluster/icon_physics/build_run_upatmo_rad_oracle.sbatch).

  fixtures LIB OUT_DIR        run every case of fixtures.py; bank inputs as passed (in_*), results (out_*) and, for the
                              extreme-UV cases, the Sun-Earth distance [AU] and the seconds since 1990-01-01 that ICON's
                              own mo_orbit and mtime computed for the call (port_*: the plain inputs of the port)
  sensitivity LIB             every real input, the date, the options and the column lists must change the result
  facts DIR EUV_SOURCE        the numbers RULES.md quotes from the bank; the band tables and euv_flux redone in Python must
                              be bitwise equal to the compiled ones
  compare DIR_A DIR_B [--sp]  bitwise comparison of every banked output; file sets, key sets and inputs must agree.
                              With --sp the arrays that differ must be exactly those tagged sp in fixtures.py
  coverage GCOV_DIR SCHEME_JSON ICON_DIR   never-executed lines (must be none) and untaken branches per routine

Verdict lines start with RESULT.  Bitwise = identical bytes, shape and dtype (so a NaN must be the same NaN)."""
import argparse
import ctypes as C
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as fx  # noqa: E402

# Arguments in Fortran order as name:kind[:shape]; i / d = integer / double by value, in / ini = double / integer array
# ICON must not change, io / ioi = double / integer array read back.  Shapes are checked before the call.
_CELL = "kbdim,klev"
_OPT = "nidx:i has_idx:i has_nsun:i nsun:i has_start:i istart:i has_end:i iend:i has_err:i "
_ORBIT = "cecc:d cobld:d clonp:d "


def _fields(names):
    return " ".join(f"{a}:in:{_CELL}" for a in names.split())


ENTRIES = {
    "info": "ok:ioi:1 id:ioi:13 c:io:3",
    "tables": " ".join(f"{t}:io:37" for t in ("al", "so2", "sn2", "so", "f74113", "ai")),
    "sun": "idate:ini:7 orbit_type:i lyr_perp:i yr_perp:i " + _ORBIT + "dist_sun:io:1 seconds:io:1",
    "srbc": "kbdim:i klev:i jcs:i jce:i " + _OPT + f"solvar_type:i solvar_data:i ppf:in:{_CELL} prmu0:in:kbdim "
            + _fields("am cp zo2 tto2") + f" idx:ini:nidx heat:io:{_CELL} ierr:ioi:1",
    "euv": "kbdim:i klev:i jcs:i jce:i " + _OPT + "orbit_type:i solvar_type:i solcyc_type:i lyr_perp:i yr_perp:i " + _ORBIT
           + "idate:ini:7 prmu0:in:kbdim " + _fields("zo2 zn2 zo tto2 ttn2 ttox amu cp") + f" idx:ini:nidx heat:io:{_CELL} ierr:ioi:1",
    "euv_flux": "solvar_type:i solcyc_type:i idate:ini:7 flux:io:37",
    "euv_flux_sq": "solvar_type:i has_err:i flux:io:23 ierr:ioi:1",
    "no": "kbdim:i klev:i jcs:i jce:i has_start:i istart:i has_end:i iend:i " + _fields("zo zno cp tm1 apm1 amu") + f" heat:io:{_CELL}",
}
# undefined outputs (ICON goes on with unset variables): run, never banked
UNDEFINED = {"euv_error": ("euv", "heat"), "euv_flux_sq_error": ("euv_flux_sq", "flux")}
IDS = "norm low high transient rottman lean vsop87 kepler std day27 neuv nsqeuv success".split()
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
_CT = {"i": C.c_int, "d": C.c_double, "in": _PD, "io": _PD, "ini": _PI, "ioi": _PI}


class Oracle:
    def __init__(self, libpath):
        self.lib, self.spec = C.CDLL(str(libpath)), {}
        for name, s in ENTRIES.items():
            self.spec[name] = [(a.split(":") + [None])[:3] for a in s.split()]
            fn = getattr(self.lib, "oracle_" + name)
            fn.restype, fn.argtypes = None, [_CT[kind] for _, kind, _ in self.spec[name]]
        i = self.call("info")[1]
        if i["ok"][0] != 1:
            raise RuntimeError("wp is not a C double")
        self.info = {**dict(zip(IDS, map(int, i["id"]))), **dict(zip(("avo", "ak", "argas"), map(float, i["c"])))}
        if (self.info["neuv"], self.info["nsqeuv"], self.info["success"]) != (37, 23, 0):
            raise RuntimeError(f"unexpected sizes {self.info}")

    def call(self, name, **kw):
        """Returns (inputs as passed, outputs); works on Fortran-ordered copies, outputs start as FILL / NO_ERR."""
        name, drop = UNDEFINED.get(name, (name, None))
        spec = self.spec[name]
        want = {a for a, kind, _ in spec if kind not in ("io", "ioi")}
        if set(kw) != want:
            raise TypeError(f"{name}: arguments {sorted(set(kw) ^ want)} missing or unknown")
        scal = {a: int(kw[a]) for a, kind, _ in spec if kind == "i"}
        args, buf, before = [], {}, {}
        for a, kind, shape in spec:
            if kind in ("i", "d"):
                args.append(int(kw[a]) if kind == "i" else float(kw[a]))
                before[a] = np.asarray(args[-1])
                continue
            dims = tuple(eval(d, {}, scal) for d in shape.split(","))  # noqa: S307 (own spec strings)
            if kind in ("io", "ioi"):
                buf[a] = np.full(dims, fx.FILL, order="F") if kind == "io" else np.full(dims, fx.NO_ERR, dtype=np.int32)
            else:
                buf[a] = np.array(kw[a], dtype=np.int32 if kind == "ini" else np.float64, order="F", copy=True)
                before[a] = buf[a].copy(order="F")
            if buf[a].shape != dims:
                raise ValueError(f"{name}: {a} has shape {buf[a].shape}, the wrapper declares {dims}")
            args.append(buf[a])
        getattr(self.lib, "oracle_" + name)(*args)
        for a, kind, _ in spec:
            if kind in ("in", "ini") and buf[a].tobytes() != before[a].tobytes():
                raise AssertionError(f"{name}: INTENT(IN) {a} modified")
        return before, {a: buf[a] for a, kind, _ in spec if kind in ("io", "ioi") and a != drop}

    def port_inputs(self, entry, kw):
        """What mo_orbit and mtime give ICON for this call."""
        if entry not in ("euv", "euv_flux"):
            return {}
        sun = {k: kw.get(k, d) for k, d in dict(orbit_type=self.info["vsop87"], lyr_perp=0, yr_perp=0, **fx.KEPLER).items()}
        o = self.call("sun", idate=kw["idate"], **sun)[1]
        return o if entry == "euv" else {"seconds": o["seconds"]}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def check_calls(name, entry, kw, calls, out):
    """The option walk: every label of LEVELS and sunlit_calls() must be the full result times ICON's loop ranges."""
    base = out["all_absent" if entry == "no" else "idx_all_columns"]["heat"]
    labels = ["all_absent", *fx.LEVELS, *(() if entry == "no" else fx.sunlit_calls())]      # a missing one is a KeyError
    for c in labels:
        want = np.where(fx.expected_mask(entry, {**kw, **calls[c]}), base, 0.0)
        if not same(out[c]["heat"], np.asfortranarray(want)):
            raise AssertionError(f"{name}: {c} is not the masked full result")
    return len(labels)


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o, meta, first = Oracle(lib), {}, None
    np.savez_compressed(out_dir / "tables.npz", **{f"out_{k}": v for k, v in o.call("tables")[1].items()})
    meta["tables"] = dict(entry="tables", sp=list(ENTRIES["tables"].replace(":io:37", "").split()), calls=None)
    for name, entry, kw, sp, calls in fx.cases(o.info):
        ins, outs, port = {k: np.asarray(v) for k, v in kw.items()}, {}, {}
        for label, over in (calls or {None: {}}).items():
            full = {**kw, **over}
            outs[label] = o.call(entry, **full)[1]
            if "ierr" in outs[label] and outs[label]["ierr"][0] != fx.expected_error(entry, full):
                raise AssertionError(f"{name} {label}: error code {outs[label]['ierr'][0]}, expected {fx.expected_error(entry, full)}")
            port[label] = o.port_inputs(entry, full)
            first = first or (name, entry, full, outs[label])
        if name.endswith("_options"):
            print(f"RESULT {name}: {check_calls(name, entry, kw, calls, outs)} option calls equal the masked full result, zero elsewhere")
        bank = {}
        for pre, d in (("out", outs), ("port", port)):
            for k in next(iter(d.values())):
                bank[f"{pre}_{k}"] = np.stack([d[c][k] for c in d]) if calls else d[None][k]
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": np.ascontiguousarray(v) for k, v in ins.items()}, **bank)
        meta[name] = dict(entry=entry, sp=list(sp), calls=None if calls is None else {
            c: {k: np.asarray(v).tolist() for k, v in over.items()} for c, over in calls.items()})
        if "out_heat" in bank:
            h = bank["out_heat"]
            wrong = (h > 0.0) if entry == "no" else (h < 0.0)
            bad = (~np.isfinite(h)).any() if name not in fx.NOT_FINITE else np.isfinite(h).any()
            if bad or (h == fx.FILL).any() or (name not in fx.MAY_BE_NEGATIVE and wrong.any()):
                raise AssertionError(f"{name}: unwritten, non-finite or wrong-signed values")
            if wrong.any():                                   # srbc_heating only: cancellation in the continuum term
                n2 = np.broadcast_to(kw["tto2"] / np.maximum(fx.MU0_MIN, kw["prmu0"][:, None]), h.shape)
                print(f"RESULT {name}: {int(wrong.sum())} cells with NEGATIVE heating, all at slant columns n2 <= {n2[wrong].max():.1e} per cm2")
            print(f"RESULT {name}: {h.size} cells in {len(outs)} calls, {int((h != 0).sum())} non-zero,"
                  f" {int((~np.isfinite(h)).sum())} not finite, largest |dT/dt| {86400.0 * np.abs(h[np.isfinite(h)]).max(initial=0.0):.4e} K/day")
        if "out_ierr" in bank:
            codes = " ".join(f"{c}={int(e['ierr'][0])}" for c, e in outs.items())
            print(f"  {name} error codes: {codes}")
        for line in fx.reach(entry, kw):
            print(f"  reach {name} (below / at / above): {line}")
    name, entry, full, ref = first
    again = o.call(entry, **full)[1]
    if not all(same(again[k], ref[k]) for k in ref):
        print(f"RESULT {name}: first call vs repeated as the last call: DIFFERENT")
        return 1
    print(f"RESULT {name}: first call vs repeated as the last call: BITWISE")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    size = sum(f.stat().st_size for f in out_dir.glob("*"))
    print(f"RESULT fixtures {out_dir}: {len(meta)} files, {sum(len(m['calls'] or [0]) for m in meta.values())} calls, {size} bytes")
    return 0


def cmd_sensitivity(lib):
    """If a result did not notice one of these changes, the fixtures could not catch a port that ignores or swaps it."""
    o, bad = Oracle(lib), []
    by_name = {c[0]: c for c in fx.cases(o.info)}

    def test(label, name, over, base=()):
        _, entry, kw, _, _ = by_name[name]
        kw = {**kw, **dict(base)}
        ref, new = (o.call(entry, **k)[1]["heat"] for k in (kw, {**kw, **over}))
        n = int((np.isfinite(ref) & np.isfinite(new) & (ref != new)).sum())
        if n == 0:
            bad.append(label)
        print(f"  {label}: {n} of {ref.size} cells change")

    def kw_of(name):
        return by_name[name][2]
    count = 0
    for name in ("srbc_layer_column", "euv_columns", "no_columns"):
        entry, kw = by_name[name][1], kw_of(name)
        for a, kind, _ in o.spec[entry]:
            if kind == "in":
                test(f"{name}: {a} times 1 + 1e-6", name, {a: kw[a] * (1.0 + 1.0e-6)})
                count += 1
    e, s, n = kw_of("euv_columns"), kw_of("srbc_layer_column"), kw_of("no_columns")
    later = e["idate"].copy()
    later[2] += 1
    swaps = [("euv_columns", x, y) for x, y in (("zo2", "zn2"), ("zn2", "zo"), ("zo2", "zo"), ("tto2", "ttn2"), ("ttn2", "ttox"),
                                                ("tto2", "ttox"))]
    # am and cp enter only through their product: swapping those two cannot be seen beyond the last bit
    swaps += [("no_columns", "zo", "zno"), ("no_columns", "tm1", "apm1")]
    for name, x, y in swaps:
        test(f"{name}: {x} and {y} swapped", name, {x: kw_of(name)[y], y: kw_of(name)[x]})
    extra = [("one day later", "euv_columns", dict(idate=later)), ("Kepler orbit", "euv_columns", dict(orbit_type=o.info["kepler"])),
             ("column above instead of layer column", "srbc_layer_column", dict(tto2=kw_of("srbc_column_above")["tto2"])),
             ("last level dropped", "no_columns", dict(has_end=1, iend=n["klev"] - 1)),
             ("first column dropped", "srbc_layer_column", dict(jcs=2)), ("first column dropped", "euv_columns", dict(jcs=2))]
    for label, name, over in extra:
        test(f"{name}: {label}", name, over)
    test("euv_columns without the 27-day cycle: one day later (distance only)", "euv_columns", dict(idate=later),
         base=dict(solcyc_type=o.info["std"]))
    acts = by_name["srbc_layer_column"][4]
    res = {k: o.call("srbc", **{**s, **v})[1]["heat"].tobytes() for k, v in acts.items()}
    if len(set(res.values())) != len(res):
        bad.append("srbc solar activities")
    total = count + len(swaps) + len(extra) + 2
    print(f"RESULT sensitivity: {total - len(bad)} of {total} changes are visible in the result -> {'ALL SEEN' if not bad else 'NOT SEEN: ' + str(bad)}")
    return 1 if bad else 0


def cmd_facts(bank, source):
    z = {n: np.load(bank / f"{n}.npz") for n in ("tables", "euv_flux", "srbc_layer_column", "srbc_column_above", "srbc_edges",
                                                 "euv_columns", "no_columns")}
    calls = json.loads((bank / "meta.json").read_text())["euv_flux"]["calls"]
    # rules T1, T3, T10 of RULES.md, in plain Python floats and the C library's sin
    text, t, good = source.read_text(), z["tables"], []
    for name in ("al", "so2", "sn2", "so", "f74113", "ai"):
        head, body = re.search(rf"PARAMETER :: {name}\(neuv\)=(.*?)\(/(.*?)/\)", text, re.S).groups()
        v = [float(np.float32(x)) for x in re.findall(r"\d+\.\d*(?:e-\d+)?", body)]
        good.append(same(np.array([1.0e-18 * x if "1.e-18_wp" in head else x for x in v]), t["out_" + name]))
    index, fact, n = {1: 150.0, 2: 68.7, 3: 235.1}, 1.0 / 86400.0 / 27.0 * (math.pi * 2.0), 0
    for k, c in enumerate(calls.values()):
        now = mean = index[c["solvar_type"]]
        if c["solcyc_type"] == 2:
            now = now * (1.0 + math.sin(fact * z["euv_flux"]["port_seconds"][k, 0]) * 0.1116)
        p = 1.98648 * (0.5 * (now + mean) - 80.0)
        n += same(t["out_f74113"] * (1.98648 + p * t["out_ai"]) / t["out_al"], z["euv_flux"]["out_flux"][k])
    print(f"RESULT facts: band tables from the single-precision literals {sum(good)}/6 bitwise, euv_flux in Python {n}/{len(calls)} bitwise")
    one, top = z["srbc_layer_column"], z["srbc_column_above"]
    p, lit = one["in_ppf"], top["out_heat"][0] > 0.0
    for lo, hi in ((1e-7, 1e-4), (1e-4, 1e-2), (1e-2, 1.0), (1.0, 200.0)):
        k = lit & (p >= lo) & (p < hi)
        r = one["out_heat"][0][k] / top["out_heat"][0][k]
        print(f"  F1 heating with the layer column / with the column above, {lo:g} to {hi:g} Pa: median {np.median(r):.3f}, {r.min():.3f} to {r.max():.3f}")
    print(f"  smallest O2 column in the srbc column cases: {one['in_tto2'].min():.2e} per cm2")
    e = z["srbc_edges"]
    x = e["out_heat"][0][0] * 1.0e4 * e["in_am"][0] * e["in_cp"][0] / e["in_zo2"][0]              # src + srb at mu0 = 1
    low = e["in_ppf"][0] == 1.0e-6                                                               # one efficiency
    ref = x[low & (e["in_tto2"][0] == 1.0e8)][0]
    print("  F2 src + srb relative to its value at 1e8 per cm2: "
          + ", ".join(f"n2 = {v:g}: {x[low & (e['in_tto2'][0] == v)][0] / ref:.4f}" for v in (0.1, 1.0e3, 1.0e12)))
    # sunlit columns (all columns for NO), zeros included; the euv file holds no pressure: nominal level pressure of fixtures.atmosphere
    x, y = z["euv_columns"], z["no_columns"]
    half = np.linspace(-6.0, 2.0, x["in_zo2"].shape[1] + 1)
    nominal = np.broadcast_to(10.0 ** (0.5 * (half[1:] + half[:-1])), x["in_zo2"].shape)
    q = {"srbc with the column above": (top["in_ppf"], top["out_heat"][0], top["in_prmu0"] > 0.0),
         "euv default": (nominal, x["out_heat"][0], x["in_prmu0"] > 0.0), "no": (y["in_apm1"], y["out_heat"], np.ones(len(y["in_apm1"]), bool))}
    for m in range(-6, 2):
        print(f"  1e{m} to 1e{m + 1} Pa, median [K/day]: " + ", ".join(
            f"{name} {86400.0 * np.median(h[sun][(pr[sun] >= 10.0**m) & (pr[sun] < 10.0 ** (m + 1))]):.3g}" for name, (pr, h, sun) in q.items()))
    return 0 if all(good) and n == len(calls) else 1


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
        keys = [k for k in za.files if not k.startswith("in_")]
        if set(za.files) != set(zb.files) or not keys:
            wrong.append(f)
            continue
        wrong += [f"{f}:{k}" for k in za.files if k.startswith("in_") and not same(za[k], zb[k])]
        for k in keys:
            n += 1
            x, y = za[k], zb[k]
            if x.shape != y.shape or x.dtype != y.dtype:     # never an expected difference
                wrong.append(f"{f}:{k}")
            elif not same(x, y):
                differ.add(f"{f[:-4]}:{k.split('_', 1)[1]}")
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


def cmd_coverage(gcov_dir, scheme, icon):
    rows, missed = json.loads(scheme.read_text())["routines"], 0
    for path in dict.fromkeys(r["file"] for r in rows):
        never, untaken, ran, src = {}, {}, set(), (0, "")
        for ln in (gcov_dir / (Path(path).name + ".gcov")).read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                src = (int(m.group(2)), m.group(3).strip())
                if m.group(1).strip() == "#####":
                    never[src[0]] = src[1]
                elif m.group(1).strip()[0].isdigit():
                    ran.add(src[0])
            elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken[src[0]] = src[1]
        lines = (icon / path).read_text().splitlines()       # the listing must be the whole file, not a piece of it
        if src != (len(lines), lines[-1].strip()):
            print(f"RESULT coverage {path}: the listing ends at line {src[0]} of {len(lines)} -> NO COVERAGE DATA")
            return 1
        mine = sorted((r for r in rows if r["file"] == path), key=lambda r: r["line"])
        for r, end in zip(mine, [x["line"] for x in mine[1:]] + [10**9]):
            nv = {k: v for k, v in never.items() if r["line"] <= k < end}
            ut = {k: v for k, v in untaken.items() if r["line"] <= k < end and k not in nv}
            done = sum(r["line"] <= k < end for k in ran)
            missed += len(nv)
            if not done:
                print(f"RESULT coverage {r['name']}: no executed line found -> NO COVERAGE DATA")
                return 1
            print(f"RESULT coverage {r['name']} (:{r['line']}): {done} lines executed, {len(nv)} never executed,"
                  f" {len(ut)} executed lines with an untaken branch")
            for lab, d in (("never-executed", nv), ("untaken-branch", ut)):
                for k, v in sorted(d.items()):
                    print(f"  UNCOVERED {lab} :{k}: {v[:120]}")
    return 1 if missed else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for cmd, names in (("fixtures", "lib out"), ("sensitivity", "lib"), ("facts", "bank source"), ("compare", "a b"),
                       ("coverage", "gcov_dir scheme icon")):
        s = sp.add_parser(cmd)
        for n in names.split():
            s.add_argument(n, type=Path)
        if cmd == "compare":
            s.add_argument("--sp", action="store_true")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, a.out)
    if a.cmd == "sensitivity":
        return cmd_sensitivity(a.lib)
    if a.cmd == "facts":
        return cmd_facts(a.bank, a.source)
    if a.cmd == "compare":
        return cmd_compare(a.a, a.b, a.sp)
    return cmd_coverage(a.gcov_dir, a.scheme, a.icon)


if __name__ == "__main__":
    sys.exit(main())
