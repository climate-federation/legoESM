"""Run the compiled ICON mean-sea-level-pressure oracle, or compare / inspect its results.

    python run_oracle.py fixtures <liboracle.so> <outdir>          # build inputs (fixtures.py), run, write
    python run_oracle.py replay <liboracle.so> <indir> <outdir>    # rerun the inputs stored in <indir>
    python run_oracle.py levels <liboracle.so> <outdir>            # the same two for the level-search cases
    python run_oracle.py levels-replay <liboracle.so> <indir> <outdir>
    python run_oracle.py compare <dirA> <dirB>                     # bitwise, every array of every case
    python run_oracle.py aborts <liboracle.so>                     # ICON's two finish() paths, in subprocesses
    python run_oracle.py uncovered <extract_manifest> <x.gcov>...  # unexecuted lines, never-taken branches

Each case is written to <outdir>/<case>.npz: fixture inputs ``in_*``, settings ``set_*`` and
oracle outputs ``out_*``, one row per column (level index 0 = model top).  Level indices
(``kextrap*``, ``kpbl*``) are ICON's own 1-based values (vote Q12).

Every case runs in three block layouts: blocks of ``fixtures.NPROMA`` columns with a short
last block, one full block, and every column alone in its block (votes Q3, Q11, Q25); the
per-column outputs must be bitwise equal.  Padded input slots hold NaN (indices: the most
negative int32), outputs are pre-filled the same way.

The level-search cases (``fixtures.LEVEL_CASES``) hold heights only: their outputs are the indices and
weights of prepare_extrap / prepare_extrap_ifspp, and in ``scan_start`` the result of one direct call of
start_idx_diff_threshold per row.
"""
import ctypes
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
NAN = float("nan")
POISON = np.iinfo(np.int32).min
REAL_IN = ("z_ifc", "z_mc", "temp", "tempv", "pres", "pres_sfc")
COEF_IN = ("kextrap", "wfac_extrap", "zextrap", "kpbl1", "wfacpbl1", "kpbl2", "wfacpbl2")
SETTINGS = ("zpbl1", "zpbl2", "z_target", "extrapol_dist")
PMSL = ("pmsl_gme", "pmsl_ifs", "pmsl_ifs_corr", "pmsl_dwd", "pmsl_sai")
# itype_pres_msl, mo_impl_constants.f90:522-527
GME, SAI, METHODS = 1, 2, ((3, "ifs"), (4, "ifs_corr"), (5, "dwd"))
FINISH = "icon_pmsl_oracle: ICON called finish()"


def load(path):
    lib = ctypes.CDLL(str(path))
    if lib.oracle_init() != 0:
        raise SystemExit("oracle_init failed: wp is not c_double")
    return lib


def constants(lib):
    g, r, d = D(), D(), D()
    lib.oracle_constants(ctypes.byref(g), ctypes.byref(r), ctypes.byref(d))
    return g.value, r.value, d.value


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32)
    return a.ctypes.data_as(P)


def to_blocks(a, nproma):
    """(ncol, ...) -> column-major (nproma, ..., nblks); padding NaN, or POISON for indices."""
    a = np.asarray(a)
    nblks = -(-a.shape[0] // nproma)
    full = np.full((nblks * nproma,) + a.shape[1:], POISON if a.dtype.kind == "i" else NAN, dtype=a.dtype)
    full[:a.shape[0]] = a
    return np.asfortranarray(np.moveaxis(full.reshape((nblks, nproma) + a.shape[1:]), 0, -1))


def from_blocks(b, ncol):
    """(nproma, nblks) -> the ncol columns and the padding slots."""
    flat = np.moveaxis(b, -1, 0).reshape(-1)
    return np.ascontiguousarray(flat[:ncol]), flat[ncol:]


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def run_case(lib, fx, nproma):
    ncol, nlev = fx["z_mc"].shape
    nblks = -(-ncol // nproma)
    dims = (I(nproma), I(nlev), I(nblks), I(ncol - (nblks - 1) * nproma))
    hand, pressures = "kextrap" in fx, "temp" in fx          # level cases: ICON's coefficients, no pressures
    b = {k: to_blocks(fx[k], nproma) for k in REAL_IN + COEF_IN if k in fx}
    out = {}

    def new(kind=np.float64):
        return np.full((nproma, nblks), POISON if kind is np.int32 else NAN, dtype=kind, order="F")

    def config(itype):
        lib.oracle_set(I(nproma), D(fx["zpbl1"]), D(fx["zpbl2"]), I(itype))

    def take(name, blocks, padding):
        cols, pad = from_blocks(blocks, ncol)
        if padding is not None and not same(pad, np.full_like(pad, padding)):
            raise SystemExit(f"{name}: padding of the last block is {pad}, expected {padding}")
        if cols.dtype == np.int32 and not np.all((cols >= 1) & (cols <= nlev - 1)):
            raise SystemExit(f"{name}: level index outside 1..nlev-1: {cols}")
        out[name] = cols

    # ICON zero-fills the pressure padding of the last block (mo_nh_diagnose_pmsl.f90:110, :261, :389)
    if pressures:
        config(GME)
        p = new()
        lib.oracle_pmsl_gme(*dims, ptr(b["pres"]), ptr(b["pres_sfc"]), ptr(b["temp"]), ptr(b["z_ifc"]), ptr(p))
        take("pmsl_gme", p, 0.0)

    for method, tag in METHODS:
        config(method)
        if hand:
            k, zx, w = b["kextrap"], b["zextrap"], b["wfac_extrap"]
        else:       # padding: kextrap = nlev, wfac_extrap = 0.5 (mo_nh_vert_interp.f90:1205-1208); the zextrap
            # padding is never set by ICON (INTENT(OUT), undefined): not checked, not banked (vote Q26)
            k, zx, w = new(np.int32), new(), new()
            lib.oracle_prepare_extrap_ifspp(*dims, ptr(b["z_ifc"]), ptr(b["z_mc"]), ptr(k), ptr(zx), ptr(w))
            take(f"kextrap_{tag}", k, nlev)
            take(f"zextrap_{tag}", zx, None)
            take(f"wfac_extrap_{tag}", w, 0.5)
        if not pressures:
            continue
        p = new()
        lib.oracle_pmsl_ifs(*dims, I(method), ptr(b["pres_sfc"]), ptr(b["temp"]), ptr(b["z_ifc"]), ptr(w), ptr(k),
                            ptr(zx), ptr(p))
        take(f"pmsl_{tag}", p, 0.0)
    if not hand:    # prepare_extrap_ifspp does not distinguish methods 3 and 4 (:1183): banked once as *_ifs
        for name in ("kextrap", "zextrap", "wfac_extrap"):
            if not same(out[f"{name}_ifs"], out.pop(f"{name}_ifs_corr")):
                raise SystemExit(f"{name}: itype_pres_msl 3 and 4 give different coefficients")

    config(SAI)
    if hand:
        k1, w1, k2, w2 = b["kpbl1"], b["wfacpbl1"], b["kpbl2"], b["wfacpbl2"]
    else:           # padding: kpbl = nlev, wfacpbl = 0.5 (mo_nh_vert_interp.f90:1088-1094)
        k1, w1, k2, w2 = new(np.int32), new(), new(np.int32), new()
        lib.oracle_prepare_extrap(*dims, ptr(b["z_mc"]), ptr(k1), ptr(w1), ptr(k2), ptr(w2))
        for name, arr, pad in (("kpbl1", k1, nlev), ("wfacpbl1", w1, 0.5), ("kpbl2", k2, nlev), ("wfacpbl2", w2, 0.5)):
            take(name, arr, pad)
    if not pressures:
        return out
    p = new()
    lib.oracle_pmsl_sai(*dims, D(fx["z_target"]), D(fx["extrapol_dist"]), ptr(b["pres"]), ptr(b["tempv"]),
                        ptr(b["z_mc"]), ptr(w1), ptr(k1), ptr(w2), ptr(k2), ptr(p))
    take("pmsl_sai", p, 0.0)
    return out


def nan_report(fx, out):
    """Which outputs each one-NaN column poisons, and what the SAI clamp site returns for NaN."""
    labels = list(fx["label"])
    for i, label in enumerate(labels):
        state = " ".join(f"{k[5:]}={'nan' if np.isnan(out[k][i]) else 'finite'}" for k in PMSL)
        print(f"  nan_probe {label}: {state}")
    twins = [x for x in labels if x.startswith("sai:twin")]
    for probe in ("sai:tempv(kpbl2)=nan", "sai:wfacpbl2=nan"):
        v = out["pmsl_sai"][labels.index(probe)]
        match = [t for t in twins if out["pmsl_sai"][labels.index(t)].tobytes() == v.tobytes()]
        print(f"RESULT nan_probe {probe}: pmsl_sai {'NaN' if np.isnan(v) else 'finite'}, "
              f"bitwise equal to {match if match else 'no twin'}")


def scan_start(lib, fx):
    """start_idx_diff_threshold called directly, one block per row of the case."""
    start = np.empty(fx["nlen"].size, dtype=np.int32)
    for i, nlen in enumerate(fx["nlen"]):
        z, ref = np.asfortranarray(fx["z"][i]), np.asfortranarray(fx["z_reference"][i])
        start[i] = lib.oracle_scan_start(I(z.shape[0]), I(z.shape[1]), I(int(nlen)), D(fx["threshold"][i]), ptr(z),
                                         ptr(ref))
    print(f"case scan_start: {start.size} calls, results {sorted(set(start.tolist()))}")
    return {**{f"in_{k}": v for k, v in fx.items()}, "out_start": start}


def process(lib, name, fx):
    """Run one case in the three layouts; returns the arrays of its .npz (the caller writes them)."""
    if name == "scan_start":
        return scan_start(lib, fx)
    ncol, nlev = fx["z_mc"].shape
    out = run_case(lib, fx, fixtures.NPROMA)
    for nproma in (ncol, 1):                 # one full block; every column alone in its block
        other = run_case(lib, fx, nproma)
        diff = [k for k in out if not same(out[k], other[k])]
        if diff or sorted(out) != sorted(other):
            raise SystemExit(f"case {name}: nproma {fixtures.NPROMA} and {nproma} differ in {diff}; nothing written")
    nan_in = np.char.startswith(fx["label"], "nan:")         # columns of the level cases with a NaN height
    bad = [k for k, v in out.items() if v.dtype == np.float64 and not np.all(np.isfinite(v) | nan_in)]
    if name == "nan_probe":
        nan_report(fx, out)
    elif bad:
        raise SystemExit(f"case {name}: non-finite oracle outputs {bad}; nothing written")
    arrs = {f"in_{k}": np.asarray(fx[k]) for k in fx if k not in SETTINGS}
    arrs.update({f"set_{k}": np.float64(fx[k]) for k in SETTINGS if k in fx}, set_nproma=np.int32(fixtures.NPROMA))
    arrs.update({f"out_{k}": v for k, v in out.items()})
    nblks = -(-ncol // fixtures.NPROMA)
    print(f"case {name}: {ncol} columns x {nlev} levels, {nblks} blocks of {fixtures.NPROMA} "
          f"(last {ncol - (nblks - 1) * fixtures.NPROMA}) == 1 block of {ncol} == {ncol} blocks of 1: BITWISE; "
          f"{len(out)} outputs, non-finite: {bad}")
    return arrs


def fixtures_mode(lib_path, outdir, indir=None, names=fixtures.CASES):
    lib = load(lib_path)
    outdir = pathlib.Path(outdir)
    if list(outdir.glob("*.npz")):
        raise SystemExit(f"{outdir} already holds fixture files")
    grav, rd, dtdz = constants(lib)
    print(f"ICON constants grav={grav!r} rd={rd!r} dtdz_standardatm={dtdz!r}")
    done = {}
    for name in names:
        if indir is None:
            fx = fixtures.make(name, grav, dtdz)
        else:
            with np.load(pathlib.Path(indir) / f"{name}.npz") as z:
                fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
                fx.update({k: float(z[f"set_{k}"]) for k in SETTINGS if f"set_{k}" in z.files})
        done[name] = process(lib, name, fx)
    outdir.mkdir(parents=True, exist_ok=True)       # no file is written unless every case passed
    for name, arrs in done.items():
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
    print(f"RESULT {'replay' if indir else 'fixtures'} {len(done)} cases written to {outdir}")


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
            if k not in zb.files or not same(za[k], zb[k]):
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    print(f"RESULT compare {a} vs {b}: {'BITWISE' if bad == 0 else f'{bad} arrays differ'}")
    return bad == 0


# ---------------------------------------------------------------- ICON's finish() paths (vote Q6)
ABORTS = {   # name: (ICON message or None for the surviving control, source)
    "ifs_method_2": ("invalid value for itype_pres_msl! must be >= 3", "mo_nh_diagnose_pmsl.f90:247-250"),
    "ifs_method_3_control": (None, "same call with method 3"),
    "prepare_extrap_no_kpbl": ("No kpbl found, check vertical coordinate input data.",
                               "mo_nh_vert_interp.f90:1133-1136"),
    "prepare_extrap_control": (None, "same call without the NaN height"),
}


def abort_child(which, lib_path):
    lib = load(lib_path)
    fx = fixtures.make("icon_default", *constants(lib)[::2])
    nlev = fx["temp"].shape[1]
    col = {k: np.asfortranarray(fx[k][:1].reshape((1,) + fx[k].shape[1:] + (1,))) for k in REAL_IN}   # one column
    dims = (I(1), I(nlev), I(1), I(1))
    lib.oracle_set(I(1), D(fx["zpbl1"]), D(fx["zpbl2"]), I(3))
    out = np.full((1, 1), NAN, order="F")
    if which.startswith("ifs_method"):
        k = np.full((1, 1), nlev - 1, dtype=np.int32, order="F")
        w, zx = np.ones((1, 1), order="F"), np.zeros((1, 1), order="F")
        lib.oracle_pmsl_ifs(*dims, I(2 if which == "ifs_method_2" else 3), ptr(col["pres_sfc"]), ptr(col["temp"]),
                            ptr(col["z_ifc"]), ptr(w), ptr(k), ptr(zx), ptr(out))
    else:
        z = col["z_mc"]
        if which == "prepare_extrap_no_kpbl":
            # NaN at the first level below z(nlev) + zpbl2: no bracket for kpbl2, and the level
            # search (start_idx_diff_threshold) still starts below the model top
            z[0, int(np.argmax(z[0, :, 0] < z[0, -1, 0] + fx["zpbl2"])), 0] = NAN
        k1, k2 = (np.full((1, 1), POISON, dtype=np.int32, order="F") for _ in range(2))
        w1, w2 = (np.full((1, 1), NAN, order="F") for _ in range(2))
        lib.oracle_prepare_extrap(*dims, ptr(z), ptr(k1), ptr(w1), ptr(k2), ptr(w2))
    print("RETURNED")


def aborts_mode(lib_path):
    ok = True
    for which, (message, where) in ABORTS.items():
        r = subprocess.run([sys.executable, __file__, "abort-child", which, str(lib_path)],
                           capture_output=True, text=True)
        text = r.stdout + r.stderr
        if message is None:
            good = r.returncode == 0 and "RETURNED" in text and FINISH not in text
            print(f"RESULT abort control {which} ({where}): rc={r.returncode} -> {'RETURNED' if good else 'FAILED'}")
        else:
            good = r.returncode != 0 and message in text and FINISH in text and "RETURNED" not in text
            print(f"RESULT abort {which} ({where}): rc={r.returncode}, ICON message "
                  f"{'found' if message in text else 'MISSING'} -> {'DIED AS EXPECTED' if good else 'FAILED'}")
        if not good:
            print(text)
        ok &= good
    return ok


# ---------------------------------------------------------------- coverage listing (vote Q15)
ROUTINES = ("diagnose_pmsl_gme", "diagnose_pmsl_ifs", "diagnose_pmsl",
            "start_idx_diff_threshold", "prepare_extrap", "prepare_extrap_ifspp")


def uncovered_mode(manifest, gcov_files):
    """Every unexecuted line and never-taken branch inside the six routines, from gcov -b -c output."""
    icon_start = {m[2]: (m[0], int(m[1])) for m in re.findall(r"span (\S+):(\d+)-\d+ (\w+) sha256",
                                                             pathlib.Path(manifest).read_text())}
    total, found = 0, set()
    for path in gcov_files:
        rows, source = [], "?"                                       # [count, lineno, text, [branch outcomes]]
        for line in pathlib.Path(path).read_text().splitlines():
            m = re.match(r"\s*([-#=\d*]+):\s*(\d+):(.*)$", line)
            if m and m[2] == "0":
                source = m[3].split("Source:")[-1] if "Source:" in m[3] else source
            elif m:
                rows.append([m[1], int(m[2]), m[3], []])
            elif line.startswith("branch") and rows:
                rows[-1][3].append(line.split(None, 2)[2])
        for name in ROUTINES:
            beg = [i for i, r in enumerate(rows) if re.match(rf"\s*(SUBROUTINE|FUNCTION)\s+{name}\s*\(", r[2], re.I)]
            end = [i for i, r in enumerate(rows) if re.match(rf"\s*END\s+(SUBROUTINE|FUNCTION)\s+{name}\b", r[2], re.I)]
            if not beg:
                continue
            found.add(name)
            rel, first = icon_start.get(name, (pathlib.Path(source).name, rows[beg[0]][1]))
            shift = first - rows[beg[0]][1]                          # generated extract -> ICON line numbers
            body = rows[beg[0]:end[0] + 1]
            lines = [r for r in body if r[0].startswith(("#", "="))]
            executable = [r for r in body if r[0] != "-"]
            if len(end) != 1 or not any(r[0][0].isdigit() for r in body) or not any(r[3] for r in body):
                raise SystemExit(f"{path}: no executed line or no branch data for {name} (missing .gcda?)")
            branches = [(r, i, o) for r in body for i, o in enumerate(r[3])]
            dead = [(r, i, o) for r, i, o in branches if o.startswith(("never executed", "taken 0"))]
            total += len(lines) + len(dead)
            print(f"== {name} ({rel}:{first}-{body[-1][1] + shift}): {len(lines)} of {len(executable)} "
                  f"executable lines not executed; {len(dead)} of {len(branches)} branch outcomes never taken")
            for r in lines:
                print(f"  LINE   {r[1] + shift}: not executed |{r[2].rstrip()}")
            for r, i, o in dead:
                print(f"  BRANCH {r[1] + shift}#{i}: {o} |{r[2].rstrip()}")
    if found != set(ROUTINES):
        raise SystemExit(f"gcov files lack the routines {sorted(set(ROUTINES) - found)}")
    print(f"RESULT uncovered: {total} entries in {len(found)} routines")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fixtures":
        fixtures_mode(args[0], args[1])
    elif mode == "replay":
        fixtures_mode(args[0], args[2], indir=args[1])
    elif mode == "levels":
        fixtures_mode(args[0], args[1], names=fixtures.LEVEL_CASES)
    elif mode == "levels-replay":
        fixtures_mode(args[0], args[2], indir=args[1], names=fixtures.LEVEL_CASES)
    elif mode == "compare":
        sys.exit(0 if compare_mode(args[0], args[1]) else 1)
    elif mode == "aborts":
        sys.exit(0 if aborts_mode(args[0]) else 1)
    elif mode == "abort-child":
        abort_child(args[0], args[1])
    elif mode == "uncovered":
        uncovered_mode(args[0], args[1:])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
