"""Run the compiled ICON CAPE/CIN parcel oracle, or compare / inspect its results.

    python run_oracle.py fixtures <liboracle.so> <libtrace.so> <outdir>   # build inputs (fixtures.py), run, write
    python run_oracle.py replay <liboracle.so> <indir> <outdir>           # rerun the inputs stored in <indir>
    python run_oracle.py replay <liboracle.so> <indir> <outdir> <libtrace.so>      # ... including the traces
    python run_oracle.py compare <dirA> <dirB> [controls|r8]              # bitwise, every array of every case
    python run_oracle.py uncovered <extract_manifest> <x.gcov>            # unexecuted lines, never-taken branches

Each case is one <case>.npz: inputs ``in_*`` (one row per column, level index 0 = model top), settings ``set_*``,
ICON outputs ``out_*`` and per-level traces ``tr_*`` of three ascents (``free``: the direct call, ``ml``: inside
cal_cape_cin, ``mu``: inside cal_cape_cin_mu).  Level indices are ICON's own 1-based values.

Every case runs in two layouts (vote Q10): one block whose first two and last slots are NaN guard columns outside
i_startidx..i_endidx, and every column alone; the per-column outputs must be bitwise equal and the guard slots
must keep the caller's pre-fill, except where ICON sets the whole array.
"""
import ctypes
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
NAN = float("nan")
POISON = np.iinfo(np.int32).min
MISSING = -999.9                      # ICON's missing_value; ICON presets asi with it (:3166, :3219)
LEVEL_IN = ("te", "qve", "prs", "u", "v", "clc", "h", "hhl")
COLUMN_IN = LEVEL_IN + ("kstart", "te_start", "qvp_start")
INT_SET = ("itype", "kmoist", "kmoist_mu", "vi_kstart")
SETTINGS = INT_SET + ("z_limit", "wbl", "hhlr", "vi")
TR_REAL = ("tp", "qvp", "buo", "cape", "cin", "cin_help")
TR_INT = ("lcllev", "lfclev", "lfcfound", "icount")
CONSTANTS = ("grav", "rd_o_cpd", "rdv", "o_m_rdv", "vtmpc1", "alvdcp", "tmelt", "c1es", "c3les", "c4les")


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32)
    return a.ctypes.data_as(P)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


class Icon:
    """The compiled library: ICON's constants and elemental functions for one saturation coefficient set."""

    def __init__(self, path, itype=1):
        self.lib = ctypes.CDLL(str(path))
        if self.lib.oracle_init(I(itype)) != 0:
            raise SystemExit("oracle_init failed: wp is not c_double, or ICON refused the coefficient set")
        c = np.zeros(10)
        self.lib.oracle_constants(ptr(c))
        self.c = dict(zip(CONSTANTS, c.tolist()))

    def functions(self, t, e, p, q):
        t, e, p, q = (np.array(x, dtype=np.float64).ravel() for x in np.broadcast_arrays(t, e, p, q))
        out = [np.full(t.size, NAN) for _ in range(4)]
        self.lib.oracle_functions(I(t.size), ptr(t), ptr(e), ptr(p), ptr(q), *(ptr(o) for o in out))
        return dict(zip(("esat_water", "fqvs", "fthetae", "dewpoint_water"), out))

    def qsat(self, t, p):
        es = self.functions(t, 0.0, 1.0e5, 0.0)["esat_water"].reshape(np.shape(t))
        return self.functions(273.15, es, p, 0.0)["fqvs"].reshape(np.shape(t))

    def thetae(self, t, p, q):
        return self.functions(t, 0.0, p, q)["fthetae"].reshape(np.shape(t))


def run_block(lib, fx, cols, guard, trace):
    """All column routines on the columns ``cols``, with ``guard`` = (before, after) NaN columns around them."""
    n, (lo, hi) = len(cols), guard
    np_, nlev = n + lo + hi, fx["te"].shape[1]
    dims = (I(np_), I(nlev), I(lo + 1), I(lo + n))
    b = {}
    for k in COLUMN_IN:
        a = np.asarray(fx[k])
        full = np.full((np_,) + a.shape[1:], POISON if a.dtype.kind == "i" else NAN, dtype=a.dtype, order="F")
        full[lo:lo + n] = a[cols]
        b[k] = full
    env = [ptr(b[k]) for k in ("te", "qve", "prs", "hhl")]
    out, tr = {}, {}

    def call(name, args, fields, whole_array=None):
        """fields: output name -> pre-fill; whole_array: the value ICON writes outside the columns, if any."""
        arrs = [np.full(np_, v, dtype=np.int32 if v == POISON else np.float64) for v in fields.values()]
        getattr(lib, name)(*dims, *args, *(ptr(a) for a in arrs))
        for (key, fill), a in zip(fields.items(), arrs):
            edge = np.concatenate([a[:lo], a[lo + n:]])
            if not same(edge, np.full_like(edge, fill if whole_array is None else whole_array)):
                raise SystemExit(f"{name}/{key}: guard columns are {edge}")
            out[key] = a[lo:lo + n].copy()

    def traced(tag, *args):
        if trace:
            lib.oracle_trace_on(I(np_), I(nlev))
        call(*args)
        if trace:
            r, i = np.zeros((np_, nlev, 6), order="F"), np.zeros((np_, nlev, 4), dtype=np.int32, order="F")
            lib.oracle_trace_off(I(np_), I(nlev), ptr(r), ptr(i))
            tr.update({f"{tag}_{k}": r[lo:lo + n, :, j].copy() for j, k in enumerate(TR_REAL)})
            tr.update({f"{tag}_{k}": i[lo:lo + n, :, j].copy() for j, k in enumerate(TR_INT)})

    km, kmu = I(fx["kmoist"]), I(fx["kmoist_mu"])
    hhlr = np.array(fx["hhlr"], dtype=np.float64)
    te, qve, prs, hhl = env
    call("oracle_snowlmt", (D(fx["wbl"]), te, prs, qve, hhl, ptr(hhlr)), {"snowlmt": NAN}, whole_array=-999.0)
    traced("ml", "oracle_cape_cin", (km, *env), {k: NAN for k in ("cape_ml", "cin_ml", "cape_3km", "lcl_ml", "lfc_ml")})
    full_form = {k: out[k] for k in ("cape_ml", "cin_ml")}
    call("oracle_cape_cin_short", (km, *env), {"cape_ml": NAN, "cin_ml": NAN})
    if not all(same(out[k], full_form[k]) for k in full_form):
        raise SystemExit("cal_cape_cin: the forms with and without optional outputs differ")
    traced("mu", "oracle_cape_cin_mu", (kmu, D(fx["z_limit"]), *env), {"cape_mu": NAN, "cin_mu": NAN})
    call("oracle_cape_cin_mu_cosmo", (km, *env), {"cape_mu_cosmo": NAN, "cin_mu_cosmo": NAN})
    call("oracle_si_sli_swiss", (km, *env, ptr(b["u"]), ptr(b["v"])), {k: NAN for k in ("si", "sli", "swiss12", "swiss00")})
    call("oracle_cloudtop", (km, ptr(b["clc"]), ptr(b["h"])), {"cloudtop": NAN})
    traced("free", "oracle_ascent", (km, *env, ptr(b["kstart"]), ptr(b["qvp_start"]), ptr(b["te_start"])),
           {"asc_cape": NAN, "asc_cape3km": NAN, "asc_cin": NAN, "asc_klcl": POISON, "asc_klfc": POISON, "asc_si": MISSING})
    fint = []
    for zlow, zup, agl, mean, rescale in np.asarray(fx["vi"]):
        call("oracle_vert_integral", (I(fx["vi_kstart"]), ptr(b["hhl"]), ptr(b["u"]), D(zlow), D(zup), I(int(agl)),
                                      I(int(mean)), I(int(rescale))), {"vert_integral": NAN}, whole_array=0.0)
        fint.append(out["vert_integral"])
    out["vert_integral"] = np.stack(fint, axis=1)
    return out, tr


def run_case(lib, fx, trace=False):
    ncol = fx["te"].shape[0]
    block, tr = run_block(lib, fx, np.arange(ncol), (2, 1), trace)
    alone = [run_block(lib, fx, np.array([i]), (0, 0), False)[0] for i in range(ncol)]
    for k in block:
        if not same(block[k], np.concatenate([a[k] for a in alone])):
            raise SystemExit(f"output {k}: one block with guard columns and single columns differ")
    return block, tr


TIES = (   # (column on the threshold, its neighbours, outputs that must tell them apart)
    ("base", ("p 500 hPa +ulp",), ("si", "sli", "asc_si")),
    ("base", ("p 850 hPa -ulp",), ("si",)),
    ("base", ("p psfc-50 hPa +ulp",), ("cape_ml",)),
    ("base", ("p psfc-25 hPa +ulp",), ("cin_ml",)),
    ("600 hPa between levels, tie", ("600 hPa between levels, upper nearer",), ("swiss00",)),
    ("650 hPa between levels, tie", ("650 hPa between levels, upper nearer",), ("swiss12",)),
    ("p(nlev) 850 hPa =", ("p(nlev) 850 hPa -ulp",), ("si", "swiss00")),
    ("z 3000 m between levels, tie", ("z 3000 m between levels, -",), ("cape_3km", "swiss12", "swiss00")),
    ("z 6000 m between levels, tie", ("z 6000 m between levels, -",), ("swiss00",)),
    ("clc = 0.5", ("clc = 0.5 +ulp",), ("cloudtop",)),
    ("moist level at 3000 m, 700 hPa =", ("moist level at 3000 m, 700 hPa z +",), ("cape_mu",)),
    ("moist level at 3000 m, 700 hPa =", ("moist level at 3000 m, 700 hPa p +ulp",), ("cape_mu_cosmo",)),
    ("start qv at saturation =", ("start qv at saturation -ulp",), ("asc_klcl",)),
    ("wet bulb wbl =", ("wet bulb wbl -ulp",), ("snowlmt",)),
)


MU_COLUMN = "theta_e maximum at 900 hPa, last increase at the surface"


def check_ties(fx, out):
    """Designed ties of ``thresholds``: ICON's outputs on the threshold and one ulp beside it must differ visibly (vote Q11)."""
    at = {str(label): i for i, label in enumerate(fx["label"])}
    failed = 0
    for tie, neighbours, keys in TIES:
        for other in neighbours:
            for k in keys:
                a, b = float(out[k][at[tie]]), float(out[k][at[other]])
                ok = abs(a - b) > 1.0e-6 * max(abs(a), abs(b))
                failed += not ok
                print(f"  tie [{tie}] vs [{other}]: {k} {a:.9g} / {b:.9g}{'' if ok else '  NOT VISIBLE'}")
    if failed:
        raise SystemExit(f"{failed} designed ties are not visible in ICON's output")
    print(f"RESULT ties: all {len(TIES)} designed ties visible in ICON's output")


def check_mu_start(fx, out, tr):
    """cal_cape_cin_mu starts at the lowest level where theta_e increases downwards, not at its maximum (RULES.md C13)."""
    i = [str(x) for x in fx["label"]].index(MU_COLUMN)
    start = int(np.nonzero(tr["mu_icount"][i] >= 0)[0].max()) + 1
    print(f"RESULT cal_cape_cin_mu, column [{MU_COLUMN}]: start level {start} of {fx['te'].shape[1]}, cape_mu "
          f"{out['cape_mu'][i]:.2f}, cape_mu_cosmo {out['cape_mu_cosmo'][i]:.2f} J/kg")
    if start != fx["te"].shape[1]:
        raise SystemExit("the theta_e column does not start at the lowest level")


def census(tr, out):
    it = tr["free_icount"], tr["ml_icount"], tr["mu_icount"]
    moist = np.concatenate([x[x > 0] for x in it])
    print(f"  census: CAPE > 0 in {np.sum(out['cape_ml'] > 0)} ml / {np.sum(out['cape_mu'] > 0)} mu / "
          f"{np.sum(out['cape_mu_cosmo'] > 0)} mu_cosmo / {np.sum(out['asc_cape'] > 0)} free columns; second LFC in "
          f"{[int(np.sum(tr[f'{t}_lfcfound'].max(axis=1) == 1)) for t in ('ml', 'mu', 'free')]}; "
          f"Newton iterations 1..{moist.max() if moist.size else 0}, 21 on {int(np.sum(moist == 21))} of {moist.size} moist levels; "
          f"snowlmt found in {np.sum(out['snowlmt'] > -999.0)}, cloud top in {np.sum(out['cloudtop'] > MISSING)}, "
          f"si/sli/swiss12/swiss00 defined in {[int(np.sum(~(out[k] < -900.0))) for k in ('si', 'sli', 'swiss12', 'swiss00')]}")


def process(name, fx, lib_path, trace_path):
    out, _ = run_case(Icon(lib_path, fx["itype"]).lib, fx)
    tr = {}
    if trace_path:
        traced, tr = run_case(Icon(trace_path, fx["itype"]).lib, fx, trace=True)
        diff = [k for k in out if not same(out[k], traced[k])]
        if diff:
            raise SystemExit(f"case {name}: the traced build differs in {diff}")
    bad = [k for k, v in {**out, **tr}.items() if v.dtype == np.float64 and not np.all(np.isfinite(v))]
    unexpected = [k for k in bad if k not in fixtures.NONFINITE_OK.get(name, ())]
    if unexpected:
        raise SystemExit(f"case {name}: non-finite {unexpected}; nothing written")
    ncol, nlev = fx["te"].shape
    print(f"case {name}: {ncol} columns x {nlev} levels, one block with guards == single columns"
          f"{' == traced build' if tr else ''}: BITWISE; {len(out)} outputs, non-finite: {bad}")
    if tr:
        census(tr, out)
    if name == "nonconverged" and tr and max(tr[f"{t}_icount"].max() for t in ("free", "ml", "mu")) != 21:
        raise SystemExit("nonconverged: no Newton loop reached 21 iterations")
    if name == "thresholds":
        check_ties(fx, out)
        if tr:
            check_mu_start(fx, out, tr)
    arrs = {f"in_{k}": np.asarray(fx[k]) for k in COLUMN_IN + ("label",)}
    arrs.update({f"set_{k}": np.asarray(fx[k], dtype=np.int32 if k in INT_SET else np.float64) for k in SETTINGS})
    arrs.update({f"out_{k}": v for k, v in out.items()})
    arrs.update({f"tr_{k}": v for k, v in tr.items()})
    return arrs


def process_functions(name, fx, lib_path):
    arrs = {f"in_{k}": v for k, v in fx.items()}
    for itype, tag in ((1, "dwd"), (2, "ifs")):
        for k, v in Icon(lib_path, itype).functions(**fx).items():
            if not np.all(np.isfinite(v)):
                raise SystemExit(f"{name}/{k}: non-finite")
            arrs[f"out_{k}_{tag}"] = v
    for k in ("fqvs", "fthetae"):                       # do not read the coefficient set
        if not same(arrs[f"out_{k}_dwd"], arrs.pop(f"out_{k}_ifs")):
            raise SystemExit(f"{k} depends on the saturation coefficients")
        arrs[f"out_{k}"] = arrs.pop(f"out_{k}_dwd")
    print(f"case {name}: {fx['t'].size} points, {sum(k.startswith('out_') for k in arrs)} outputs, all finite")
    return arrs


def load_case(path):
    with np.load(path) as z:
        fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        fx.update({k[4:]: int(z[k]) if k[4:] in INT_SET else (float(z[k]) if z[k].ndim == 0 else z[k])
                   for k in z.files if k.startswith("set_")})
    return fx


def write_mode(lib_path, outdir, trace_path=None, indir=None):
    outdir = pathlib.Path(outdir)
    if list(outdir.glob("*.npz")):
        raise SystemExit(f"{outdir} already holds fixture files")
    for itype in (1, 2):
        print(f"ICON constants, itype_satpres_coeffs {itype}: {Icon(lib_path, itype).c}")
    done = {}
    for name in fixtures.COLUMN_CASES:
        if indir is None:
            fx = fixtures.make(name, Icon(lib_path, 2 if name == "alt" else 1))
        else:
            fx = load_case(pathlib.Path(indir) / f"{name}.npz")
        done[name] = process(name, fx, lib_path, trace_path)
    for name in fixtures.FUNCTION_CASES:
        fx = fixtures.functions(name) if indir is None else load_case(pathlib.Path(indir) / f"{name}.npz")
        done[name] = process_functions(name, fx, lib_path)
    outdir.mkdir(parents=True, exist_ok=True)       # no file is written unless every case passed
    for name, arrs in done.items():
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
    print(f"RESULT {'replay' if indir else 'fixtures'} {len(done)} cases written to {outdir}")


R8_DIFFERS = ["eps_literal/out_asc_cape", "eps_literal/out_asc_si"]


def compare_mode(a, b, mode="all"):
    """Bitwise, identical sets of arrays.  controls: <dirB> comes from a build without the trace, tr_* are left out.
    r8: as controls, and the -fdefault-real-8 build reads eps = 0.03 in double precision, so exactly the arrays
    R8_DIFFERS (CAPE and lifted index of the direct ascent in eps_literal) must differ, and nothing else."""
    a, b = pathlib.Path(a), pathlib.Path(b)
    files = sorted(a.glob("*.npz"))
    if sorted(f.name for f in files) != sorted(f.name for f in b.glob("*.npz")) or \
            {f.stem for f in files} != set(fixtures.COLUMN_CASES + fixtures.FUNCTION_CASES):
        print(f"RESULT compare FAILED: case files {[f.name for f in files]} vs {[f.name for f in b.glob('*.npz')]}")
        return False
    diff, broken, count = [], [], 0          # value differences; arrays missing on one side or of another shape or dtype
    for fa in files:
        with np.load(fa) as za, np.load(b / fa.name) as zb:
            keys_a = {k for k in za.files if mode == "all" or not k.startswith("tr_")}
            count += len(keys_a)
            broken += [f"{fa.stem}/{k}" for k in sorted(keys_a ^ set(zb.files))]
            for k in sorted(keys_a & set(zb.files)):
                x, y = za[k], zb[k]
                if not same(x, y):
                    (diff if x.shape == y.shape and x.dtype == y.dtype else broken).append(f"{fa.stem}/{k}")
    for k in broken:
        print(f"MISSING OR OF ANOTHER SHAPE {k}")
    if mode == "r8":
        ok = diff == R8_DIFFERS and not broken
        print(f"RESULT r8 control: differs in {diff} -> {'AS DESIGNED, BITWISE elsewhere' if ok else 'FAILED'} ({count} arrays)")
        return ok
    for k in diff:
        print(f"DIFF {k}")
    bad = len(diff) + len(broken)
    print(f"RESULT compare {a} vs {b}: {'BITWISE' if not bad else f'{bad} arrays differ'} ({count} arrays, {mode})")
    return not bad


def uncovered_mode(manifest, gcov):
    """Every unexecuted line and never-taken branch outcome of the twelve routines, with ICON line numbers."""
    icon_line = {m[0]: int(m[1]) for m in re.findall(r"routine (\w+) line (\d+)", pathlib.Path(manifest).read_text())}
    rows = []                                                              # [count, lineno, text, [branch outcomes]]
    for line in pathlib.Path(gcov).read_text().splitlines():
        m = re.match(r"\s*([-#=\d*]+):\s*(\d+):(.*)$", line)
        if m and m[2] != "0":
            rows.append([m[1], int(m[2]), m[3], []])
        elif line.startswith("branch") and rows:
            rows[-1][3].append(line.split(None, 2)[2])
    start = re.compile(r"\s*(?:ELEMENTAL\s+)?(?:SUBROUTINE|FUNCTION)\s+(\w+)\s*\(", re.I)
    total, found = 0, []
    for i, r in enumerate(rows):
        m = start.match(r[2])
        if not m:
            continue
        name = m[1]
        end = next(j for j in range(i, len(rows)) if re.match(r"\s*END\s+(SUBROUTINE|FUNCTION)\b", rows[j][2], re.I))
        body, shift = rows[i:end + 1], icon_line[name] - r[1]
        found.append(name)
        executable = [x for x in body if x[0] != "-"]
        dead_lines = [x for x in body if x[0].startswith(("#", "="))]
        branches = [(x, n, o) for x in body for n, o in enumerate(x[3])]
        dead = [(x, n, o) for x, n, o in branches if o.startswith(("never executed", "taken 0"))]
        if not any(x[0][0].isdigit() for x in executable) or (not branches and name not in ("fqvs", "fthetae")):
            raise SystemExit(f"{name}: no executed line or no branch data (missing .gcda?)")
        total += len(dead_lines) + len(dead)
        print(f"== {name} (mo_opt_nwp_diagnostics.f90:{icon_line[name]}-{body[-1][1] + shift}): {len(dead_lines)} of "
              f"{len(executable)} executable lines not executed; {len(dead)} of {len(branches)} branch outcomes never taken")
        for x in dead_lines:
            print(f"  LINE   {x[1] + shift}: not executed |{x[2].rstrip()}")
        for x, n, o in dead:
            print(f"  BRANCH {x[1] + shift}#{n}: {o} |{x[2].rstrip()}")
    if sorted(found) != sorted(icon_line) or len(found) != 12:
        raise SystemExit(f"gcov file holds the routines {found}, the manifest {sorted(icon_line)}")
    print(f"RESULT uncovered: {total} entries in {len(found)} routines")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fixtures":
        write_mode(args[0], args[2], trace_path=args[1])
    elif mode == "replay":
        write_mode(args[0], args[2], trace_path=args[3] if len(args) > 3 else None, indir=args[1])
    elif mode == "compare":
        if args[2:] not in ([], ["controls"], ["r8"]):
            raise SystemExit(f"unknown compare mode {args[2:]}")
        sys.exit(0 if compare_mode(*args) else 1)
    elif mode == "uncovered":
        uncovered_mode(args[0], args[1])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
