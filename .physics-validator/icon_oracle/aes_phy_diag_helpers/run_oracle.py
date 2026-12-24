"""Run the compiled ICON mo_aes_phy_diag oracle on the fixtures, compare two runs, or list coverage.

    python run_oracle.py fixtures <liboracle.so> <outdir>
    python run_oracle.py compare <dirA> <dirB>        # bitwise, every array of every case
    python run_oracle.py mutate <dirA> <dirB>         # copy of <dirA> with one bit of one output flipped
    python run_oracle.py coverage <mo_aes_phy_diag.f90.gcov> <gcov stdout> <out.txt>

Each case writes <outdir>/<case>.npz: the fixture inputs (``in_*``), the settings and
ICON's compiled constants (``set_*``) and the oracle outputs (``out_*``).  Gate (vote G1):
the run stops, and the job fails, at the first case with a non-finite output (cases named
``*_nonfinite`` excepted) or with an input the oracle call changed.
"""
import ctypes
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, P = ctypes.c_int, ctypes.c_void_p
CALLED = ("droplet_number", "get_cvair")     # ICON routines the oracle calls; the other two are not ported


def fcopy(x):
    return np.array(x, dtype=np.float64, order="F", copy=True)


def ptr(a):
    assert a.flags.f_contiguous and a.dtype == np.float64
    return a.ctypes.data_as(P)


def check_unchanged(name, before, passed):
    bad = [k for k, a in passed.items() if a.tobytes() != np.asarray(before[k], dtype=a.dtype).tobytes()]
    if bad:
        raise SystemExit(f"case {name}: the oracle call changed the inputs {bad}; case not written")


def run_dn(lib, name, fx, cn):
    n, k = fx["pfull"].shape
    a = {nm: fcopy(fx[nm]) for nm in ("sftlf", "sftgif", "pfull")}
    acdnc, a["cn"] = np.zeros((n, k), order="F"), fcopy(cn)
    lib.oracle_droplet_number(I(n), I(k), ptr(a["cn"]), ptr(a["sftlf"]), ptr(a["sftgif"]), ptr(a["pfull"]),
                              ptr(acdnc))
    check_unchanged(name, dict(fx, cn=cn), a)
    return dict(acdnc=acdnc)


def run_cv(lib, name, fx, iq):
    n, k, nt = fx["qtrc"].shape
    a = {nm: fcopy(fx[nm]) for nm in ("qtrc", "mair")}
    cvair, iq_c = np.zeros((n, k), order="F"), np.array(iq, dtype=np.intc)
    lib.oracle_get_cvair(I(n), I(k), I(nt), iq_c.ctypes.data_as(P), ptr(a["qtrc"]), ptr(a["mair"]), ptr(cvair))
    check_unchanged(name, dict(fx, iq=iq), dict(a, iq=iq_c))
    return dict(cvair=cvair)


def fixtures_mode(lib_path, outdir):
    lib = ctypes.CDLL(str(lib_path))
    if lib.oracle_wp_ok() != 1:
        raise SystemExit("oracle: wp is not the C double")
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    consts, default_cn = np.zeros(4), np.zeros(4)
    lib.oracle_constants(ptr(consts))
    lib.oracle_cop_defaults(ptr(default_cn))
    icon = dict(zip(("cvd", "cvv", "clw", "ci"), consts), default_cn=default_cn)
    print("ICON compiled constants cvd cvv clw ci:", *(float(c).hex() for c in consts), "=", *consts)
    print("ICON compiled default cn1lnd cn2lnd cn1sea cn2sea:", *default_cn)
    for name, kind, mk, st in fixtures.CASES:
        st = dict(st)
        if kind == "dn":
            fx = fixtures.droplet_inputs(**mk)
            st["cn"] = np.array(default_cn if st["cn"] is None else st["cn"], dtype=np.float64)
            out = run_dn(lib, name, fx, st["cn"])
            land = (fx["sftlf"] > 0) & ~(fx["sftgif"] > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                capped = (fx["pfull"] < 80000.0) & (np.abs(80000.0 / fx["pfull"]) > 8.0)
            shown = capped & (out["acdnc"] != np.where(land, st["cn"][0], st["cn"][2])[:, None] * 1e6)
            note = (f"cells p<80000: {int(np.sum(fx['pfull'] < 80000.0))} of {fx['pfull'].size}, "
                    f"land-and-not-glacier columns: {int(land.sum())} of {land.size}, "
                    f"cells with |80000/p|>8: {int(capped.sum())}, of which the output is not zn1*1e6: "
                    f"{int(shown.sum())} ({np.unique(out['acdnc'][shown]).size} distinct values)")
        else:
            fx = fixtures.cvair_inputs(**mk)
            st.update(iq=np.array(mk["iq"]), ntracer=mk["ntracer"])
            out = run_cv(lib, name, fx, mk["iq"])
            note = f"tracers {mk['ntracer']}, slots {mk['iq']}"
        bad = [k for k, v in out.items() if not np.all(np.isfinite(v))]
        if bad and not name.endswith("_nonfinite"):
            raise SystemExit(f"case {name}: non-finite oracle outputs {bad}; case not written")
        arrs = {f"in_{k}": np.ascontiguousarray(v) for k, v in fx.items()}
        arrs.update({f"set_{k}": np.asarray(v) for k, v in {**icon, **st}.items()})
        arrs.update({f"out_{k}": np.ascontiguousarray(v) for k, v in out.items()})
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
        o = next(iter(out.values()))
        print(f"case {name}: {note}; output min {np.nanmin(o):.6g} max {np.nanmax(o):.6g}, non-finite: {bad}")
    print(f"RESULT fixtures {len(fixtures.CASES)} cases written to {outdir}")


def compare_mode(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    bad = 0
    files = sorted(a.glob("*.npz"))
    if not files or len(files) != len(list(b.glob("*.npz"))):
        print(f"RESULT compare FAILED: {len(files)} vs {len(list(b.glob('*.npz')))} case files")
        return False
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        if sorted(za.files) != sorted(zb.files):
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(za.files) ^ set(zb.files))}")
        for k in za.files:
            if k not in zb.files or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                print(f"DIFF {fa.stem}/{k}: missing / shape / dtype")
                continue
            if za[k].tobytes() != zb[k].tobytes():
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    print(f"RESULT compare {len(files)} cases {'BITWISE' if bad == 0 else f'{bad} arrays differ'}")
    return bad == 0


def mutate_mode(a, b):
    """Self-test input of ``compare``: every case of <a> copied to <b>, with the lowest bit of
    the last value of ONE output array (first case, first ``out_*`` key) flipped."""
    a, b = pathlib.Path(a), pathlib.Path(b)
    b.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(sorted(a.glob("*.npz"))):
        z = dict(np.load(f))
        if i == 0:
            key = sorted(k for k in z if k.startswith("out_"))[0]
            bits = np.ascontiguousarray(z[key]).view(np.uint64)
            bits.flat[-1] ^= np.uint64(1)
            z[key] = bits.view(np.float64)
            print(f"mutant: {f.stem}/{key} last value, lowest bit flipped")
        np.savez_compressed(b / f.name, **z)


def coverage_mode(gcov_file, gcov_stdout, out_txt):
    """Per ICON routine: source lines never executed and branch outcomes never taken (vote V1)."""
    lines, branches, spans, start = {}, [], {}, {}
    lineno = 0
    for raw in pathlib.Path(gcov_file).read_text().splitlines():
        m = re.match(r"\s*([^:\s]+):\s*(\d+):(.*)$", raw)
        if m:
            lineno = int(m.group(2))
            if lineno:
                lines[lineno] = (m.group(1), m.group(3))
                s = re.match(r"\s*(END\s+)?SUBROUTINE\s+(\w+)", m.group(3), re.I)
                if s and s.group(1):
                    spans[s.group(2)] = (start[s.group(2)], lineno)
                elif s:
                    start[s.group(2)] = lineno
            continue
        m = re.match(r"branch\s+(\d+)\s+(never executed|taken\s+(\d+))", raw)
        if m and (m.group(3) is None or int(m.group(3)) == 0):
            branches.append((lineno, int(m.group(1)), m.group(2)))
    if sorted(spans) != ["droplet_number", "get_cvair", "initialize", "surface_fractions"]:
        raise SystemExit(f"coverage: routines found {sorted(spans)}")
    text = pathlib.Path(gcov_stdout).read_text().splitlines()
    at = [i for i, l in enumerate(text) if l.startswith("File ") and "mo_aes_phy_diag.f90" in l]
    out = ["gcov -b -c of the --coverage build after one run of every fixture case", *text[at[0]:at[0] + 5]]
    uncovered = 0
    for name, (b, e) in sorted(spans.items(), key=lambda kv: kv[1]):
        execd = [n for n in range(b, e + 1) if lines[n][0] != "-"]
        never = [n for n in execd if lines[n][0] in ("#####", "=====")]
        br = [x for x in branches if b <= x[0] <= e]
        if name in CALLED:
            uncovered += len(never) + len(br)
            out.append(f"routine {name} :{b}-{e} CALLED: {len(execd)} executable lines, never executed "
                       f"{len(never)}, branch outcomes never taken {len(br)}")
            out += [f"  UNCOVERED line {n}: {lines[n][1].strip()}" for n in never]
            out += [f"  UNCOVERED line {n} branch {i} ({what}): {lines[n][1].strip()}" for n, i, what in br]
        else:
            out.append(f"routine {name} :{b}-{e} NOT CALLED (not ported): {len(execd)} executable lines, "
                       f"never executed {len(never)}")
            if len(never) != len(execd):
                raise SystemExit(f"coverage: {name} is labelled not called but has executed lines")
    out.append(f"RESULT coverage: {uncovered} UNCOVERED lines / branch outcomes in the called routines")
    pathlib.Path(out_txt).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "fixtures":
        fixtures_mode(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "compare":
        sys.exit(0 if compare_mode(sys.argv[2], sys.argv[3]) else 1)
    elif sys.argv[1] == "mutate":
        mutate_mode(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "coverage":
        coverage_mode(*sys.argv[2:5])
    else:
        raise SystemExit(f"unknown mode {sys.argv[1]!r}")
