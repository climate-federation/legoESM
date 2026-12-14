"""ICON graupel compiled-oracle harness (run on a compute node via
scripts/cluster/icon_physics/build_run_graupel_oracle.sbatch).

Subcommands
  selfcheck LIB INPUT DRIVER_DIR OUT_DIR
      Replays ICON's standalone driver (graupel_1..4) through the oracle library,
      writes graupel_N.nc in the driver's format (for probtest) and compares every
      output variable BITWISE with the nc files written by ICON's own driver binary.
  fixtures LIB OUT_DIR [--traced] [--input INPUT]
      Runs all synthetic fixture variants (fixtures.py), the satad variants, and (if
      --input) the full ICON input under driver case graupel_2; banks inputs before
      and outputs after each call in OUT_DIR/<variant>.npz (+ trace arrays if traced).
  compare DIR_A DIR_B
      Bitwise comparison of every output array of every variant in two fixture runs.
  coverage TRACED_DIR BRANCH_MAP OUT_JSON
      Union of arm hit counts over all traced runs; lists every arm never taken.

Every verdict line printed starts with 'RESULT'.  Bitwise = identical bytes
(so -0.0 vs +0.0 and NaN payloads count as differences).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixtures as fx  # noqa: E402
import oracle as orc  # noqa: E402

NC_OUT = {"ta": "t", "hus": "qv", "clw": "qc", "cli": "qi", "qr": "qr", "qs": "qs", "qg": "qg",
          "prr": "prr_gsp", "prs": "prs_gsp", "pri": "pri_gsp", "prg": "prg_gsp", "qrsflux": "qrsflux",
          "ddt_ta": "ddt_tend_t", "ddt_hus": "ddt_tend_qv", "ddt_clw": "ddt_tend_qc",
          "ddt_cli": "ddt_tend_qi", "ddt_qr": "ddt_tend_qr", "ddt_qs": "ddt_tend_qs"}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def write_driver_nc(path, out, opts):
    """Same variables/dims as microphysics_1mom_driver.f90 write_fields for igscp=2."""
    import netCDF4

    n, nlev = out["t"].shape
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("ncells", n)
        ds.createDimension("height", nlev)
        for nc, k in NC_OUT.items():
            if nc.startswith("ddt_ta") and not opts["ldiag_ttend"]:
                continue
            if nc.startswith("ddt_") and nc != "ddt_ta" and not opts["ldiag_qtend"]:
                continue
            a = out[k]
            v = ds.createVariable(nc, "f8", ("height", "ncells") if a.ndim == 2 else ("ncells",))
            v[:] = a.T if a.ndim == 2 else a


def cmd_selfcheck(lib, inp, driver_dir, out_dir):
    import netCDF4

    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    fields = orc.read_driver_input(inp)
    ok_all = True
    for case in orc.DRIVER_CASES:
        o.init(**orc.DRIVER_INIT)
        nvec = fields["t"].shape[0]
        opts = orc.driver_opts(case, nvec)
        _, out = o.graupel(orc.driver_arrays(fields), opts)
        write_driver_nc(out_dir / case, out, opts)
        ref = driver_dir / case
        case_ok = True
        with netCDF4.Dataset(ref) as ds:
            ds.set_auto_mask(False)
            names = list(ds.variables)
            expect = [nc for nc in NC_OUT if not (nc == "ddt_ta" and not opts["ldiag_ttend"])
                      and not (nc.startswith("ddt_") and nc != "ddt_ta" and not opts["ldiag_qtend"])]
            if sorted(names) != sorted(expect):
                print(f"  {case}: driver variables {sorted(names)} != expected {sorted(expect)}")
                case_ok = False
            for nc in names:
                d = np.asarray(ds.variables[nc][:])
                mine = out[NC_OUT[nc]]
                mine = mine.T if mine.ndim == 2 else mine
                eq = same(d, mine)
                case_ok &= eq
                if not eq:
                    print(f"  {case} {nc}: NOT bitwise; max|diff|={np.nanmax(np.abs(d - mine)):.3e}")
        ok_all &= case_ok
        print(f"RESULT selfcheck {case}: {len(names)} driver variables, "
              f"{'all bitwise equal' if case_ok else 'MISMATCH'}")
    print(f"RESULT selfcheck harness-vs-ICON-driver: {'BITWISE_EQUAL' if ok_all else 'MISMATCH'}")
    return 0 if ok_all else 1


def run_graupel(o, arrays, opts, init, traced, cellwise=True):
    if traced:
        o.reset_trace(*arrays["t"].shape, cellwise=cellwise)
    coefs = o.init(**init)
    before, out = o.graupel({k: v for k, v in arrays.items() if k != "w_half"}, opts)
    rec = {f"in_{k}": v for k, v in before.items()}
    rec.update({f"out_{k}": v for k, v in out.items()})
    rec["coefs"] = np.array([coefs[k] for k in orc.COEF_NAMES])
    if traced:
        counts, amap, snaps = o.trace()
        rec.update(trace_counts=counts, trace_armmap=amap, trace_snaps=snaps)
    return rec


def cmd_fixtures(lib, out_dir, traced, inp):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib, traced=traced)
    arr = fx.synthetic()
    base_opts, variants = fx.variants()
    meta = {}
    for name, init_over, opt_over in variants:
        init = dict(orc.DRIVER_INIT, **init_over)
        opts = dict(base_opts, **opt_over)
        rec = run_graupel(o, arr, opts, init, traced)
        np.savez_compressed(out_dir / f"{name}.npz", **rec)
        meta[name] = dict(init=init, opts=opts)
    for name, kw, over in fx.SATAD_VARIANTS:
        ncol, ke = arr["t"].shape
        a = dict(te=arr["t"], qve=arr["qv"], qce=arr["qc"], rhotot=arr["rho"], w=arr["w_half"])
        a.update({k: np.full_like(a[k], v) for k, v in over.items()})
        if traced:
            o.reset_trace(ncol, ke, cellwise=False)
        res = o.satad(**a, ilo=1, iup=ncol, klo=1, kup=ke, **kw)
        rec = dict(**{f"in_{k}": v for k, v in a.items()}, **{f"out_{k}": v for k, v in res.items()})
        if traced:
            rec["trace_counts"] = o.trace()[0]
        np.savez_compressed(out_dir / f"{name}.npz", **rec)
        meta[name] = dict(satad=kw, input_overrides=over)
    if inp:
        fields = orc.read_driver_input(inp)
        nvec = fields["t"].shape[0]
        opts = orc.driver_opts("graupel_2.nc", nvec)
        rec = run_graupel(o, orc.driver_arrays(fields), opts, orc.DRIVER_INIT, traced, cellwise=False)
        digest = {k: sha(v) for k, v in rec.items() if k.startswith(("in_", "out_"))}
        np.savez_compressed(out_dir / "icon_input_graupel_2.npz",
                            **{k: v for k, v in rec.items() if not k.startswith("in_")})
        meta["icon_input_graupel_2"] = dict(init=orc.DRIVER_INIT, opts=opts, sha256=digest)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"RESULT fixtures {out_dir}: {len(meta)} variants written (traced={traced})")
    return 0


def cmd_compare(a, b):
    bad, n = 0, 0
    names_a, names_b = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not names_a or names_a != names_b:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or empty: {names_a} vs {names_b}")
        return 1
    for fa in sorted(a.glob("*.npz")):
        fb = b / fa.name
        za, zb = np.load(fa), np.load(fb)
        ka = {k for k in za.files if k.startswith(("out_", "coefs"))}
        kb = {k for k in zb.files if k.startswith(("out_", "coefs"))}
        if ka != kb or not any(k.startswith("out_") for k in ka):
            print(f"  {fa.stem}: output key sets differ or hold no out_ arrays: {sorted(ka ^ kb)}")
            n += 1
            bad += 1
        for k in sorted(ka & kb):
            n += 1
            if not same(za[k], zb[k]):
                bad += 1
                print(f"  {fa.stem} {k}: NOT bitwise; max|diff|={np.nanmax(np.abs(za[k] - zb[k])):.3e}")
    print(f"RESULT compare {a.name} vs {b.name}: {n - bad}/{n} output arrays bitwise equal")
    return 0 if bad == 0 else 1


# Compile-time constants: LOGICAL/INTEGER PARAMETERs (gscp_graupel, gscp_data) and the local
# lpres_pri, assigned .TRUE. unconditionally at graupel entry.  An arm whose chain conditions
# reference only these (and literals) can never change outcome at run time.
STATIC = {"lsuper_coolw", "lstickeff", "lsedi_ice", "lred_depgrow", "lpres_pri", "iautocon",
          "isnow_n0temp"}


def static_chain(arms):
    import re
    names = set()
    for a in arms:
        if ": " in a:
            names |= {w.lower() for w in re.findall(r"[A-Za-z_]\w*", a.split(": ", 1)[1])}
    names -= {"and", "or", "not"}
    return bool(names) and names <= STATIC


# gscp_data / gscp_graupel temperature thresholds compared against tg (= input t(iv,k) at the test)
T_THRESH = {"zthn": 236.15, "zthet": 248.15, "ztrfrz": 271.15, "t0": 273.15, "267.15_wp": 267.15}


def edge_check(tdir, bmap):
    """Show that inputs sitting exactly on a threshold reach the chain and which arm they take."""
    import re
    z = np.load(tdir / "base.npz")
    t, amap = z["in_t"], z["trace_armmap"]
    lines = []
    for cid, ch in sorted(bmap["chains"].items(), key=lambda x: int(x[0])):
        if not ch["cell_indexed"]:
            continue
        cond = ch["arms"][0].split(": ", 1)[1]
        m = re.search(r"\btg\s*(<=|>=|<|>)\s*(zthn|zthet|ztrfrz|t0|267\.15_wp)\b", cond)
        if not m:
            continue
        on = t == T_THRESH[m.group(2)]
        arms = amap[int(cid) - 1][on]
        visited = arms[arms > 0]
        lines.append(f"  chain {cid} '{cond}': {int(on.sum())} cells exactly at {m.group(2)}, "
                     f"{visited.size} reached the test, arms taken {sorted(set(visited.tolist()))}")
    return lines


def cmd_coverage(tdir, bmap_path, out_json):
    bmap = json.loads(Path(bmap_path).read_text())
    total = None
    per_variant = {}
    for f in sorted(tdir.glob("*.npz")):
        z = np.load(f)
        if "trace_counts" not in z.files:
            continue
        c = z["trace_counts"]
        total = c.copy() if total is None else total + c
        per_variant[f.stem] = c
    uncovered, covered = [], 0
    for cid, ch in sorted(bmap["chains"].items(), key=lambda x: int(x[0])):
        for j, arm in enumerate(ch["arms"]):
            hits = int(total[j, int(cid) - 1])
            if hits:
                covered += 1
            else:
                uncovered.append(dict(chain=int(cid), file=ch["file"], if_line=ch["line"], arm=arm,
                                      static_constant=static_chain(ch["arms"])))
    narms = covered + len(uncovered)
    def n_cov(c):
        return sum(int(c[j, int(cid) - 1] > 0) for cid, ch in bmap["chains"].items() for j in range(len(ch["arms"])))
    per_cov = {v: n_cov(c) for v, c in per_variant.items()}
    res = dict(arms_total=narms, arms_covered=covered, arms_covered_per_variant=per_cov, uncovered=uncovered,
               counts={cid: [int(total[j, int(cid) - 1]) for j in range(len(ch["arms"]))]
                       for cid, ch in bmap["chains"].items()},
               variants=sorted(per_variant))
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(f"RESULT coverage: {covered}/{narms} arms taken at least once (union of all variants); "
          f"{len(uncovered)} UNCOVERED")
    for v, c in sorted(per_cov.items()):
        print(f"  variant {v}: {c}/{narms} arms")
    print("RESULT threshold-equality cells (base variant):")
    for ln in edge_check(tdir, bmap):
        print(ln)
    for u in uncovered:
        tag = " [compile-time constant]" if u["static_constant"] else ""
        print(f"  UNCOVERED chain {u['chain']} {u['file']}:{u['if_line']} arm '{u['arm']}'{tag}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("selfcheck"); s.add_argument("lib"); s.add_argument("input"); s.add_argument("driver_dir"); s.add_argument("out_dir")
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir"); s.add_argument("--traced", action="store_true"); s.add_argument("--input")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    s = sp.add_parser("coverage"); s.add_argument("tdir"); s.add_argument("bmap"); s.add_argument("out_json")
    a = ap.parse_args()
    if a.cmd == "selfcheck":
        return cmd_selfcheck(a.lib, a.input, Path(a.driver_dir), Path(a.out_dir))
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir), a.traced, a.input)
    if a.cmd == "compare":
        return cmd_compare(Path(a.a), Path(a.b))
    return cmd_coverage(Path(a.tdir), a.bmap, a.out_json)


if __name__ == "__main__":
    sys.exit(main())
