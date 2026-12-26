"""Run the compiled ICON non-LTE CO2 / O3 infrared oracle, or compare / inspect its results.

    python run_oracle.py fixtures <lib> <outdir>                # build the inputs (fixtures.py), run, write
    python run_oracle.py replay <lib> <indir> <outdir> [heat]   # rerun stored inputs; heat: nlte_heating cases only
    python run_oracle.py compare <dirA> <dirB> [heat]           # bitwise
    python run_oracle.py r8 <dir> <dir_r8>                      # <dir_r8>: replay of <dir> by the default-real build
    python run_oracle.py literals <mo_upatmo_phy_nlte.f90> <dir> <dir_r8>   # Fortran text vs compiled tables
    python run_oracle.py uncovered <x.gcov>                     # unexecuted lines, never-taken branches
    python run_oracle.py undefined <lib with -fcheck=all>       # inputs for which ICON reads outside its arrays

Each case is written to <outdir>/<case>.npz: inputs ``in_*`` and oracle outputs ``out_*``.  heat_* cases: one row
per column, level index 0 = model top, ``in_idx`` is ICON's own 1-based list.  Other cases: one row per call,
profiles from the bottom up.  Tables and coefficient matrices keep ICON's index order (first index first).
heat_* cases run in two layouts, tight (jcs = 1, jce = kbdim) and padded (jcs = 3, two extra columns after jce,
their input NaN); the columns must agree bitwise.
"""
import ctypes
import math
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
NAN = float("nan")
K2, KM, KRF = 30, 14, 17                                  # klco2, klm, klrf
# module arrays by the number oracle_table knows them by
TABLES = {1: ("xmb", (37,)), 2: ("xm", (14,)), 3: ("xco2", (30,)), 4: ("xma", (6,)), 5: ("xrf", (17,)), 6: ("xnir", (49,)),
          7: ("ig", (9,)), 8: ("co2bas", (4,)), 9: ("uco2ro", (51,)), 10: ("alo", (51,)),
          **{11 + i: (f"cor{c}", (6,)) for i, c in enumerate((150, 360, 540, 720))}, 15: ("co2col360_full", (59,)),
          **{16 + i: (f"{s}{c}_full", (43, 9)) for i, (s, c) in enumerate((s, c) for s in "ab" for c in (150, 360, 540, 720))},
          24: ("ao3_full", (35, 9)), 25: ("nir_refcol", (10, 49)), 26: ("nir_heat", (10, 49)), 27: ("refcol", (4, 14, 9)),
          28: ("co2inta", (4, 14, 9)), 29: ("co2intb", (4, 14, 9)),
          **{30 + i: (f"co2col{c}", (30,)) for i, c in enumerate((150, 360, 540, 720))},
          **{34 + i: (f"{s}{c}", (14, 9)) for i, (s, c) in enumerate((s, c) for s in "ab" for c in (150, 360, 540, 720))},
          42: ("ao3", (6, 9)), 43: ("constants", (10,))}
CONSTANTS = ("xzerofir", "xonefir", "co2coltop", "xzeronir", "xonenir", "one_third", "avo", "amco2", "grav", "argas")
COLUMNS = ("p", "t", "co2", "co2col", "o3", "o2", "o", "n2", "am", "cp")      # argument order of nlte_heating
# cases whose routines hold no default-real literal and read no table made of them
R8_SAME = ("intp_lin", "intp_spl", "intp_coeffs", "recurrence", "escape")


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32)
    return a.ctypes.data_as(P)


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def load(path):
    lib = ctypes.CDLL(str(path))
    if lib.oracle_init() != 0:
        raise SystemExit("oracle_init failed: kind or array sizes not as documented")
    return lib


def tables(lib):
    out = {}
    for i, (name, shape) in TABLES.items():
        buf = np.full(int(np.prod(shape)), NAN)
        if lib.oracle_table(I(i), I(buf.size), ptr(buf)) != buf.size:
            raise SystemExit(f"oracle_table {i} ({name}) is not of shape {shape}")
        out[name] = np.ascontiguousarray(buf.reshape(shape, order="F"))
    out.update({f"const_{k}": np.float64(v) for k, v in zip(CONSTANTS, out.pop("constants"))})
    return out


def constants(lib, indir=None):
    """ICON's constants; the library with ICON's unchanged file cannot show them, they come from the stored tables then."""
    t = tables(lib) if hasattr(lib, "oracle_table") else {k[4:]: v for k, v in arrays(indir, "tables").items()}
    return {k[6:]: float(v) for k, v in t.items() if k.startswith("const_")}


# ---------------------------------------------------------------- the routines
def vec(a):
    return np.array(a, dtype=np.float64, order="F")


def run_heating(lib, fx, lo, hi):
    n, nlev = fx["p"].shape

    def lay(a):
        full = np.full((lo + n + hi,) + a.shape[1:], NAN, order="F")
        full[lo:lo + n] = a
        return full
    out = {k: lay(np.full((n, nlev), NAN)) for k in ("phnlte", "sclrlw")}
    idx = np.where(fx["idx"] > 0, fx["idx"] + lo, 0).astype(np.int32)      # ICON's 1-based list; 0 only after the count
    if np.any(idx[:int(fx["nsun"]) if fx["nsun"] >= 0 else None] < 1):
        raise SystemExit("nlte_heating: the list holds an unset entry that ICON would use")
    lib.oracle_heating(I(lo + 1), I(lo + n), I(lo + n + hi), I(nlev), *(ptr(lay(fx[k])) for k in COLUMNS),
                       ptr(lay(fx["prmu0"])), I(int(fx["have_idx"])), I(idx.size), ptr(idx), I(int(fx["nsun"])),
                       I(int(fx["offline"])), *map(ptr, out.values()))
    pad = {k: np.concatenate([v[:lo], v[lo + n:]]) for k, v in out.items()}
    if np.any(pad["phnlte"] != 0.0) or np.any(pad["sclrlw"] != 1.0):      # ICON initialises the whole block, :1795-1796
        raise SystemExit("nlte_heating changed a column outside jcs..jce")
    return {k: np.array(v[lo:lo + n], order="C") for k, v in out.items()}


def run_set_co2(lib, x, logco2, logco2col, opt):
    o = [np.full(K2, NAN) for _ in range(4)] + [np.full((KM, 9), NAN, order="F") for _ in range(2)] + [np.full(KRF, NAN)]
    lib.oracle_set_co2(I(x.size), ptr(vec(x)), ptr(vec(logco2)), ptr(vec(logco2col)), I(opt), *map(ptr, o))
    if opt and not (same(o[0], o[2]) and same(o[1], o[3])):
        raise SystemExit("nlte_set_co2: the optional outputs differ from the module arrays")
    return dict(zip(("co2x", "co2colx", "amat", "bmat", "al"), o[2:]))


def set_co2_rows(lib, fx):
    rows = []
    for i in range(fx["x"].shape[0]):
        a, b = (run_set_co2(lib, fx["x"][i], fx["logco2"][i], fx["logco2col"][i], opt) for opt in (1, 0))
        if not all(same(a[k], b[k]) for k in a):
            raise SystemExit("nlte_set_co2: result depends on the optional arguments")
        rows.append(a)
    return {k: np.stack([np.ascontiguousarray(r[k]) for r in rows]) for k in rows[0]}


def run_case(lib, name, fx):
    if name == "tables":
        return tables(lib)
    if name == "intp_lin":
        y = np.full(fx["x"].size, NAN)
        lib.oracle_intp_lin(I(y.size), I(fx["xn"].shape[1]), ptr(vec(fx["x"])), ptr(vec(fx["xn"].T)), ptr(vec(fx["yn"].T)),
                            ptr(np.asfortranarray(fx["bounds"])), ptr(vec(fx["below"])), ptr(vec(fx["above"])), ptr(y))
        return {"y": y}
    if name == "intp_spl":
        y = np.full(fx["x2"].size, NAN)
        lib.oracle_intp_spl(I(y.size), I(fx["x1"].shape[1]), ptr(vec(fx["x1"].T)), ptr(vec(fx["y1"].T)), ptr(vec(fx["x2"])),
                            ptr(y))
        return {"y": y}
    if name == "intp_coeffs":
        m = fx["x"].size
        f, y, k = np.full(m, NAN), np.full(m, NAN), np.full(m, -99, np.int32)
        lib.oracle_intp_coeffs(I(m), I(fx["xn"].shape[1]), ptr(vec(fx["x"])), ptr(vec(fx["xn"].T)), ptr(vec(fx["yn"].T)),
                               ptr(f), ptr(k), ptr(y))
        if np.any(k == -99):
            raise SystemExit("intp_coeffs left an index unset")
        return {"f": f, "k": k, "y": y}
    if name == "set_co2":
        return set_co2_rows(lib, fx)
    n = fx["t"].shape[0] if "t" in fx else fx["x"].shape[0]
    if name == "matrix":                                  # coefficients of the same column from ICON's nlte_set_co2
        h = np.full((n, KM), NAN)
        for i in range(n):
            lib.oracle_matrix(ptr(np.asfortranarray(fx["amat"][i])), ptr(np.asfortranarray(fx["bmat"][i])),
                              *(ptr(vec(fx[k][i])) for k in ("tb", "t", "ta", "o3")), ptr(h[i]))
        return {"h": h}
    if name == "recurrence":
        h, flux = np.full((n, KRF), NAN), np.full(n, NAN)
        for i in range(n):
            f = np.full(1, NAN)
            lib.oracle_recurrence(ptr(vec(fx["al"][i])), D(fx["hb"][i]),
                                  *(ptr(vec(fx[k][i])) for k in ("xrf", "t", "am", "o2", "o", "co2", "n2")), ptr(h[i]), ptr(f))
            flux[i] = f[0]
        return {"h": h, "flux": flux}
    if name == "escape":
        h = np.full(fx["x"].shape, NAN)
        for i in range(n):
            lib.oracle_escape(I(h.shape[1]), D(fx["flux"][i]), *(ptr(vec(fx[k][i])) for k in
                                                                 ("x", "t", "am", "o2", "o", "co2", "n2")), ptr(h[i]))
        return {"h": h}
    if name in ("nir", "nir_bands"):
        return {"hnir": nir_rows(lib, fx)}
    a, b = run_heating(lib, fx, 0, 0), run_heating(lib, fx, 2, 2)
    if not all(same(a[k], b[k]) for k in a):
        raise SystemExit(f"{name}: tight and padded layouts differ")
    if name == "heat_call_other":                         # the near-infrared part follows the list, not the cosine
        own = run_heating(lib, dict(fx, have_idx=0, nsun=-1), 0, 0)
        listed = np.isin(np.arange(1, 9), fx["idx"][:int(fx["nsun"])])
        if not np.array_equal(np.any(own["phnlte"] != a["phnlte"], axis=1), listed != (fx["prmu0"] > 0.0)):
            raise SystemExit("heat_call_other: other columns are heated than the list says")
    return a


def nir_rows(lib, fx):
    """hnir is INTENT(INOUT): levels outside x = 2 to 14 must keep what came in, the others must not depend on it."""
    rows = []
    for i in range(fx["x"].shape[0]):
        r = {}
        for opt, given in ((1, True), (0, True), (1, False)):
            h = np.array(fx["hnir"][i]) if given else np.full(fx["x"].shape[1], NAN)
            lib.oracle_nir(I(h.size), D(fx["prmu0"][i]), *(ptr(vec(fx[k][i])) for k in ("x", "logco2", "logco2col")), I(opt),
                           ptr(vec(fx["co2x"][i])), ptr(vec(fx["co2colx"][i])), ptr(h))
            r[opt, given] = h
        inside = (fx["x"][i] >= 2.0) & (fx["x"][i] <= 14.0)
        if not (same(r[1, True], r[0, True]) and np.array_equal(np.isfinite(r[1, False]), inside)
                and same(np.where(inside, r[1, False], fx["hnir"][i]), r[1, True])):
            raise SystemExit("nlte_nir: optional arguments, or the range of written levels, not as documented")
        rows.append(r[1, True])
    return np.stack(rows)


# ---------------------------------------------------------------- cases
def complete(lib, name, fx):
    """Inputs that come from ICON's nlte_set_co2: the arrays ICON keeps in the module."""
    if name in ("matrix", "recurrence", "nir", "nir_bands"):
        c = set_co2_rows(lib, fx)
        fx.update({k: c[k] for k in {"matrix": ("amat", "bmat"), "recurrence": ("al",)}.get(name, ("co2x", "co2colx"))})
    if name in ("matrix", "recurrence"):
        for k in ("x", "logco2", "logco2col"):
            del fx[k]
    return fx


def xgrid(p):
    return np.array([math.log(100000.0 / q) for q in p.ravel()]).reshape(p.shape)      # glibc's logarithm, as ICON


def check(name, fx, out, K):
    """No unwritten slot, no NaN except where stated."""
    nans = {k: int(np.isnan(v).sum()) for k, v in out.items() if np.asarray(v).dtype.kind == "f"}
    if name in fixtures.HEAT and fx["offline"] != 1:
        # sclrlw shows ICON's x = log(100000/p) where the weight is between 0 and 1: there it is Python's x bit for bit
        w = np.maximum(np.minimum((xgrid(fx["p"]) - K["xzerofir"]) / (K["xonefir"] - K["xzerofir"]), 1.0), 0.0)
        if not same(1.0 - w, out["sclrlw"]):
            raise SystemExit(f"{name}: sclrlw is not 1 - weight(x)")
        print(f"  {name}: x bit for bit ICON's on the {int(np.sum((w > 0.0) & (w < 1.0)))} levels between x = 9.25 and 10.57")
    if name == "set_co2":                                 # information: how near the uniform profiles come to the basis amounts
        b = K["co2bas"][:, None]                          # this build's table
        print(f"  set_co2: the four uniform CO2 profiles are the basis amounts to {np.max(np.abs(out['co2x'][-4:] - b) / b):.1e} "
              f"(relative), {int(np.sum(out['co2x'][-4:] == b))} of 120 values exactly")
    if name == "tables":
        # nlte_set_co2_pre skips j = 2 for i <= 5 (:1261); refcol also has no value where both levels coincide (:1266)
        i, j = np.indices((14, 9))
        skipped = (i < 5) & (j == 1)
        coincide = np.maximum(i + 1 + out["ig"].astype(int), 1) == i + 1
        want = {"refcol": skipped | coincide, "co2inta": skipped, "co2intb": skipped}
        if {k for k, v in nans.items() if v} != set(want) or not all(
                np.array_equal(np.isnan(out[k]), np.broadcast_to(v, (4, 14, 9))) for k, v in want.items()):
            raise SystemExit(f"tables: other unwritten entries than expected {nans}")
        print(f"  tables: unwritten entries {({k: nans[k] for k in want})}, at the expected places")
        for k in ("xmb", "xm", "xma", "xrf", "xco2"):
            if not np.array_equal(out[k], getattr(fixtures, k.upper())):
                raise SystemExit(f"fixtures.py holds another grid than ICON: {k}")
        icon = (out["xm"][0], out["const_xonefir"], out["xm"][-1], out["xrf"][-1], out["xnir"][0], out["xnir"][-1],
                out["const_xzeronir"], out["const_xonenir"])
        have = {k: float(np.float32(v)) for k, v in zip(fixtures.THRESHOLDS, icon)}     # float32: also for the r8 build
        if have != fixtures.THRESHOLDS:
            raise SystemExit(f"fixtures.py holds other thresholds than ICON: {have}")
    elif name == "heat_probe":
        heat, scl = out["phnlte"], out["sclrlw"]
        count = dict(zip(map(str, fx["label"]), np.isnan(heat).sum(axis=1).tolist()))
        print(f"  heat_probe NaN levels per column: {count}")
        if np.isnan(scl).any() or count["control"] or count["nan:prmu0"] or count["nan:cp"] != 1 or not all(
                0 < v < heat.shape[1] for k, v in count.items() if k not in ("control", "nan:prmu0")):
            raise SystemExit("heat_probe: NaN in other places than expected")
    elif any(nans.values()) or any(np.isinf(v).any() for v in out.values() if np.asarray(v).dtype.kind == "f"):
        raise SystemExit(f"{name}: unwritten or non-finite outputs {nans}")


def census(title, cases):
    """Levels of the nlte_heating cases below / at / above each threshold on x, and the same for the columns' tops."""
    print(f"census of {title}")
    x = np.concatenate([xgrid(fx["p"]).ravel() for fx in cases])
    top = np.concatenate([xgrid(fx["p"][:, 0]) for fx in cases])
    lacking = []
    for name, c in fixtures.THRESHOLDS.items():
        n, m = ([int(np.sum(v < c)), int(np.sum(v == c)), int(np.sum(v > c))] for v in (x, top))
        print(f"census {name:10s} = {c!r:18}: levels < {n[0]:5d}  = {n[1]:3d}  > {n[2]:5d};  column tops < {m[0]:3d}  = {m[1]:2d}  > {m[2]:3d}")
        lacking += [name] if min(n + m) == 0 else []
    return lacking


def fixtures_mode(lib_path, outdir, indir=None, heat=False):
    lib, outdir = load(lib_path), pathlib.Path(outdir)
    if list(outdir.glob("*.npz")):
        raise SystemExit(f"{outdir} already holds fixture files")
    if indir and sorted(p.stem for p in pathlib.Path(indir).glob("*.npz")) != sorted(fixtures.CASES):
        raise SystemExit(f"{indir}: not the {len(fixtures.CASES)} cases of fixtures.py")
    K = constants(lib, indir)
    done = {}
    for name in fixtures.HEAT if heat else fixtures.CASES:
        if indir:
            with np.load(pathlib.Path(indir) / f"{name}.npz") as z:
                fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        else:
            fx = complete(lib, name, fixtures.make(name, K))
        out = run_case(lib, name, fx)
        if name == "tables":
            K["co2bas"] = out["co2bas"]
        check(name, fx, out, K)
        done[name] = fx, out
        print(f"RESULT {name}: {({k: np.shape(v) for k, v in out.items() if name != 'tables'}) or 'module arrays'}"
              + ("; 2 layouts BITWISE" if name in fixtures.HEAT else ""))
    if not heat:
        # the gate must be able to fail: without the columns made for the thresholds some sides are missing
        if not census("heat_deep alone (self-test: the gate must see missing sides)", [done["heat_deep"][0]]):
            raise SystemExit("census: the gate does not see a missing side")
        lacking = census("all nlte_heating cases", [done[k][0] for k in fixtures.HEAT])
        if lacking:
            raise SystemExit(f"census: one side never reached: {lacking}")
        print("RESULT census: levels and column tops below, at and above all 8 thresholds")
    outdir.mkdir(parents=True, exist_ok=True)             # nothing is written unless every case passed
    for name, (fx, out) in done.items():
        np.savez_compressed(outdir / f"{name}.npz", **{f"in_{k}": np.asarray(v) for k, v in fx.items()},
                            **{f"out_{k}": np.asarray(v) for k, v in out.items()})
    print(f"RESULT {'replay' if indir else 'fixtures'} {len(done)} cases written to {outdir}")


def arrays(d, name):
    with np.load(pathlib.Path(d) / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def compare_mode(a, b, heat=False):
    names = fixtures.HEAT if heat else fixtures.CASES
    bad = total = 0
    for name in names:
        za, zb = arrays(a, name), arrays(b, name)
        if sorted(za) != sorted(zb):
            bad += 1
            print(f"DIFF {name}: keys {sorted(set(za) ^ set(zb))}")
        for k in sorted(set(za) & set(zb)):
            total += 1
            if not same(za[k], zb[k]):
                bad += 1
                print(f"DIFF {name}/{k}")
    print(f"RESULT compare {a} vs {b}: {'BITWISE' if bad == 0 else f'{bad} arrays differ'} ({len(names)} cases, {total} arrays)")
    return bad == 0


def r8_mode(a, b):
    """The default-real build reads the tables in double precision: report by how much every output moves."""
    ok = True
    for name in fixtures.CASES:
        za, zb = arrays(a, name), arrays(b, name)
        moved = {}
        for k in za:
            if same(za[k], zb[k]):
                continue
            x, y = za[k], zb[k]
            good = np.isfinite(x) & np.isfinite(y)
            if k.startswith("in_") or not np.array_equal(np.isfinite(x), np.isfinite(y)):
                ok = False
                print(f"DIFF {name}/{k}: an input, or the places of the NaN, differ")
            moved[k[4:]] = float(np.max(np.abs(x - y)[good]) / np.max(np.abs(x[good])))
        ok &= bool(moved) != (name in R8_SAME)
        print(f"r8 {name:16s}: " + ("BITWISE" if not moved else ", ".join(f"{k} {v:.1e}" for k, v in moved.items())))
    print(f"RESULT r8: {', '.join(R8_SAME)} BITWISE, all other cases move with their tables: {'yes' if ok else 'NO'} "
          "(numbers: largest change / largest value of the array)")
    return ok


# ---------------------------------------------------------------- Fortran text vs compiled tables
def literals_mode(src, a, b):
    """Every table: the literals of the Fortran text, rounded to single precision, are the compiled values of the oracle
    build; rounded to double precision they are the values of the -fdefault-real-8 build."""
    strtof = ctypes.CDLL(None).strtof
    strtof.restype = ctypes.c_float
    strtof.argtypes = [ctypes.c_char_p, P]
    code = "\n".join(line.split("!")[0] for line in pathlib.Path(src).read_text().splitlines()).replace("&", " ")
    number = r"[-+]?\d+\.\d*(?:[eE][-+]?\d+)?"
    raw = {}
    names = [n for n, _ in TABLES.values() if n not in ("ig", "constants", "refcol", "co2inta", "co2intb", "ao3")
             and not re.fullmatch(r"[ab]\d+|co2col\d+", n)] + ["co2o360"]
    for name in names:
        found = re.findall(rf"\b{name}\s*(?:\([\w:,]*\))?\s*=\s*(?:RESHAPE\(\s*)?\(/(.*?)/\)", code, re.S)
        if len(found) != 1 or re.sub(rf"{number}|[\s,]", "", found[0]):
            raise SystemExit(f"{name}: {len(found)} definitions, or something else than plain literals")
        raw[name] = re.findall(number, found[0])
    for name in ("xonefir", "co2coltop", "xzeronir", "xonenir", "logco2coltop"):
        raw[name] = re.findall(rf"\b{name}\s*=\s*({number})(?![\d_])", code)
        if len(raw[name]) != 1:
            raise SystemExit(f"{name}: {len(raw[name])} definitions")
    ok, ntab = True, 0
    for label, d, conv in (("single", a, lambda s: strtof(s.encode(), None)), ("double", b, float)):
        z = {k[4:]: v for k, v in arrays(d, "tables").items()}
        v = {k: np.array([conv(s) for s in t]) for k, t in raw.items()}
        v["nir_refcol"] = v["nir_refcol"] * z["const_avo"] / z["const_amco2"]                       # :1120
        v["nir_heat"] = (v["nir_heat"].reshape(49, 10) / 86400.0 / v["co2o360"][:, None]).ravel()   # :1227
        for k in names[:-1]:
            ntab += v[k].size
            if not same(v[k], z[k].ravel(order="F")):
                ok = False
                print(f"DIFF {label} {k}")
        for k in ("xonefir", "co2coltop", "xzeronir", "xonenir"):
            ok &= float(v[k][0]) == float(z[f"const_{k}"])
        s = arrays(d, "set_co2")                          # a local constant: seen where the column ends below x = 16.5
        low = s["in_x"][:, -1] < 16.5
        ok &= bool(low.any()) and bool(np.all(s["out_co2colx"][low, -1] == math.exp(float(v["logco2coltop"][0]))))
        if label == "single":
            single = v
    changed = sum(int(np.sum(single[k] != v[k])) for k in v)
    print(f"RESULT literals: {len(names) - 1} tables and 5 scalars, single and double: {'BITWISE' if ok else 'DIFFER'} "
          f"({ntab // 2} table values); {changed} values are not the same number in the two precisions")
    return ok


# ---------------------------------------------------------------- inputs ICON does not handle
UNDEFINED = {    # name: the line of mo_upatmo_phy_nlte.f90 at which the bounds check stops, or None if ICON returns
    "control": None,
    "no level in the matrix range": 1950,                 # jexm is set only at :1915, jsxrf = jexm + 1
    "no level in the recurrence range": 1971,             # jexrf is set only at :1952, jsxes = jexrf + 1
    "no CO2": 2262,                                       # log(0): NaN argument, MAXLOC finds nothing, yn(0) is read
}


def undefined_child(which, lib_path):
    lib = load(lib_path)
    x = np.arange(0.0, 19.0, 0.4)
    if "matrix" in which:
        x = x[(x < 9.25) | (x > 12.5)]
    if "recurrence" in which:
        x = x[(x <= 12.5) | (x > 16.5)]
    c = fixtures.column(np.random.default_rng(1), x, constants(lib))
    if which == "no CO2":
        c["co2"] = 0.0 * c["co2"]
    run_heating(lib, fixtures.block([c], [0.5]), 0, 0)
    print("RETURNED")


def undefined_mode(lib_path):
    ok = True
    for which, line in UNDEFINED.items():
        r = subprocess.run([sys.executable, __file__, "undefined-child", which, str(lib_path)], capture_output=True, text=True)
        text = r.stdout + r.stderr
        at = re.search(r"At line (\d+) of file .*?\n(Fortran runtime error: .*)", text)
        if line is None:
            good = r.returncode == 0 and "RETURNED" in text and at is None
        else:
            good = r.returncode != 0 and at is not None and int(at[1]) == line and "RETURNED" not in text
        print(f"RESULT undefined, {which}: " + (f"line {at[1]}: {at[2]}" if at else "ICON returns") + ("" if good else "  UNEXPECTED"))
        if not good:
            print(text)
        ok &= good
    return ok


# ---------------------------------------------------------------- coverage listing
def uncovered_mode(path):
    """Every unexecuted line and never-taken branch (the open copy keeps ICON's line numbers)."""
    rows = []                                             # [count, line number, text, [branch outcomes]]
    for line in pathlib.Path(path).read_text().splitlines():
        m = re.match(r"\s*([-#=\d*]+):\s*(\d+):(.*)$", line)
        if m and m[2] != "0":
            rows.append([m[1], int(m[2]), m[3], []])
        elif line.startswith("branch") and rows:
            rows[-1][3].append(line.split(None, 2)[2])
    starts = [i for i, r in enumerate(rows) if re.match(r"\s*(SUBROUTINE|FUNCTION)\s+\w+", r[2], re.I)]
    total = 0
    for beg in starts:
        name = re.match(r"\s*\w+\s+(\w+)", rows[beg][2])[1]
        end = next(i for i in range(beg, len(rows)) if re.match(r"\s*END\s+(SUBROUTINE|FUNCTION)\b", rows[i][2], re.I))
        body = rows[beg:end + 1]
        executable = [r for r in body if r[0] != "-"]
        if not any(r[0][0].isdigit() for r in executable):
            raise SystemExit(f"{path}: no executed line in {name} (missing .gcda?)")
        lines = [r for r in body if r[0].startswith(("#", "="))]
        branches = [(r, i, o) for r in body for i, o in enumerate(r[3])]
        dead = [(r, i, o) for r, i, o in branches if o.startswith(("never executed", "taken 0"))]
        total += len(lines) + len(dead)
        print(f"== {name} (:{rows[beg][1]}): {len(lines)} of {len(executable)} executable lines not executed; "
              f"{len(dead)} of {len(branches)} branch outcomes never taken")
        for r in lines:
            print(f"  LINE   {r[1]}: not executed |{r[2].rstrip()}")
        for r, i, o in dead:
            print(f"  BRANCH {r[1]}#{i}: {o} |{r[2].rstrip()}")
    if len(starts) != 12:
        raise SystemExit(f"{path}: {len(starts)} routines, expected 12")
    print(f"RESULT uncovered: {total} entries in {len(starts)} routines")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    only_heat = args[-1] == "heat"
    args = args[:-1] if only_heat else args
    if mode == "fixtures":
        fixtures_mode(args[0], args[1])
    elif mode == "replay":
        fixtures_mode(args[0], args[2], indir=args[1], heat=only_heat)
    elif mode == "compare":
        sys.exit(0 if compare_mode(args[0], args[1], only_heat) else 1)
    elif mode == "r8":
        sys.exit(0 if r8_mode(args[0], args[1]) else 1)
    elif mode == "literals":
        sys.exit(0 if literals_mode(*args) else 1)
    elif mode == "uncovered":
        uncovered_mode(args[0])
    elif mode == "undefined":
        sys.exit(0 if undefined_mode(args[0]) else 1)
    elif mode == "undefined-child":
        undefined_child(*args)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
