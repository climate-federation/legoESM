"""ICON aerosol / cloud-droplet-number compiled-oracle harness (compute node, through
scripts/cluster/icon_physics/build_run_aerosol_cloud_number_oracle.sbatch).

  fixtures LIB OUT_DIR        run every case of fixtures.py; bank the inputs as passed (in_*) and the
                              buffers read back (out_*) in OUT_DIR/<name>.npz, plus meta.json
  compare DIR_A DIR_B [--sp]  bitwise comparison of every banked output of two runs; the case list,
                              meta.json, the key sets, the inputs, shapes and dtypes must agree.
                              With --sp (plain -fdefault-real-8 control): the set of arrays that
                              differ must be exactly the outputs tagged sp in fixtures.py
  coverage GCOV SCHEME_JSON   never-executed lines and untaken branches per routine of the table

Verdict lines start with RESULT.  Bitwise = identical bytes, shape and dtype."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as fx  # noqa: E402
import oracle as orc  # noqa: E402


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    meta, bad, res = {}, [], {}
    for name, entry, kw, tags in fx.cases():
        before, out = o.call(entry, **kw)
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in before.items()},
                            **{f"out_{k}": v for k, v in out.items()})
        meta[name] = dict(entry=entry, **tags, scalars={k: v.tolist() for k, v in before.items() if v.ndim == 0})
        res[name] = out
        if not all(np.isfinite(v).all() for v in out.values()):
            bad.append(name)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    t = res["tables"]
    if t["nn4"].tolist() != [3, 5, 8, 11] or t["nn2"].tolist() != [8, 11]:
        bad.append(f"table sizes {t['nn4'].tolist()} {t['nn2'].tolist()}")
    # Instrument checks (printed, not gated): on its nodes the 4-D interpolation must give back
    # MIN(table, N_CN), and the default 2-D table must be the 4-D one at (r2_fix, lsigs_fix) = nodes (2, 3).
    tab = np.minimum(np.broadcast_to(np.array(fx.NCN_NODES)[None, None, :, None], (3, 5, 8, 11)), t["tab4"])
    got = res["interp4d_nodes"]["nccn"].reshape(3, 5, 8, 11)
    big = tab > 1.0
    dev4 = np.abs(got[big] / tab[big] - 1.0).max()
    zero = int((got[~big] != 0.0).sum())
    dev2 = np.abs(t["tab2"] - tab[1, 2]).max() / tab[1, 2].max()
    print(f"RESULT instrument: interp4d on the {big.sum()} non-zero table nodes max rel deviation from"
          f" MIN(table, ncn) {dev4:.2e}; {zero} of {(~big).sum()} zero-table nodes not returned as 0;"
          f" default 2-D table vs 4-D slice max rel deviation {dev2:.2e}")
    size = sum(f.stat().st_size for f in out_dir.glob("*"))
    print(f"RESULT fixtures {out_dir}: {len(meta)} calls banked, {size} bytes; non-finite or bad outputs in:"
          f" {bad or 'none'}")
    return 1 if bad else 0


def cmd_compare(a, b, sp):
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not na or na != nb:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or empty")
        return 1
    text, text_b = ((d / "meta.json").read_text() for d in (a, b))
    meta = json.loads(text)
    wrong = []                                   # structural mismatches: always a failure
    if text != text_b or sorted(meta) != sorted(f[:-4] for f in na):   # text: 1 / true, 0.0 / -0.0 are not equal
        print("  meta.json: the two runs differ, or it does not describe exactly the banked cases")
        wrong.append("meta.json")
    n = nbad = 0
    differ = set()                               # arrays of equal shape and dtype whose bytes differ
    for fa in sorted(a.glob("*.npz")):
        za, zb = np.load(fa), np.load(b / fa.name)
        keys = sorted(k for k in za.files if k.startswith("out_"))
        if set(za.files) != set(zb.files) or not keys:
            print(f"  {fa.stem}: key sets differ or no output")
            wrong.append(fa.stem)
            continue
        if any(not same(za[k], zb[k]) for k in za.files if k.startswith("in_")):
            print(f"  {fa.stem}: INPUTS differ")
            wrong.append(fa.stem)
        for k in keys:
            n += 1
            x, y = za[k], zb[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                nbad += 1
                wrong.append(f"{fa.stem}:{k[4:]}")
                print(f"  {fa.stem} {k}: shape or dtype differs ({x.shape} {x.dtype} vs {y.shape} {y.dtype})")
            elif not same(x, y):
                nbad += 1
                differ.add(f"{fa.stem}:{k[4:]}")
                cells = x != y                   # can be empty: signed zeros differ in bytes only
                rel = (np.abs(x - y)[cells] / np.maximum(np.abs(x[cells]), np.abs(y[cells]))).max() if cells.any() else 0.0
                print(f"  {fa.stem} {k}: NOT bitwise ({int(cells.sum())} of {x.size} cells differ in value,"
                      f" max rel diff {rel:.3e})")
    head = f"RESULT compare {a.name} vs {b.name}: {n - nbad}/{n} output arrays bitwise equal"
    if wrong:
        head += f"; STRUCTURE MISMATCH in {wrong}"
    if not sp:
        ok = nbad == 0 and not wrong
        print(head + (" -> BITWISE" if ok else " -> NOT BITWISE"))
        return 0 if ok else 1
    want = {f"{c}:{k}" for c, m in meta.items() for k in m["sp"]}
    ok = differ == want and not wrong
    print(head + f"; arrays that differ: {len(differ)}, arrays tagged single-precision literal: {len(want)}"
          + (" -> SP SET MATCHES" if ok else f" -> SP SET MISMATCH (differ but untagged: {sorted(differ - want)};"
             f" tagged but bitwise: {sorted(want - differ)})"))
    return 0 if ok else 1


def cmd_coverage(gcov, scheme):
    rows = sorted(json.loads(scheme.read_text())["routines"], key=lambda r: r["line"])
    never, untaken, src = {}, {}, None
    for ln in gcov.read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m.group(2)), m.group(3).strip())
            if m.group(1).strip() == "#####":
                never[src[0]] = src[1]
        elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
            untaken[src[0]] = src[1]
    last = max(list(never) + list(untaken) + [rows[-1]["line"]]) + 1
    tot = [0, 0]
    for r, end in zip(rows, [x["line"] for x in rows[1:]] + [last]):
        nv = {k: v for k, v in never.items() if r["line"] <= k < end}
        ut = {k: v for k, v in untaken.items() if r["line"] <= k < end and k not in nv}
        port = not r["note"].startswith("not applicable")
        print(f"RESULT coverage {r['name']} (:{r['line']}, {'port' if port else 'not applicable'}):"
              f" {len(nv)} lines never executed, {len(ut)} executed lines with an untaken branch")
        if port:
            tot[0] += len(nv)
            tot[1] += len(ut)
            for k, v in sorted(nv.items()):
                print(f"  UNCOVERED never-executed :{k}: {v[:120]}")
            for k, v in sorted(ut.items()):
                print(f"  UNCOVERED untaken-branch :{k}: {v[:120]}")
    print(f"RESULT coverage total over the routines to port: {tot[0]} lines never executed,"
          f" {tot[1]} executed lines with an untaken branch")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b"); s.add_argument("--sp", action="store_true")
    s = sp.add_parser("coverage"); s.add_argument("gcov"); s.add_argument("scheme")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir))
    if a.cmd == "compare":
        return cmd_compare(Path(a.a), Path(a.b), a.sp)
    return cmd_coverage(Path(a.gcov), Path(a.scheme))


if __name__ == "__main__":
    sys.exit(main())
