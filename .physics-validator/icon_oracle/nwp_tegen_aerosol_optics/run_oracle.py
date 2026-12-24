"""Run the compiled ICON Tegen / CAMS / Kinne aerosol oracle, or compare / inspect its results.

    python run_oracle.py fixtures <lib> <lib_inline> <outdir>          # build the inputs (fixtures.py), run, write
    python run_oracle.py replay <lib> <lib_inline> <indir> <outdir>    # rerun the inputs stored in <indir>
    python run_oracle.py compare <dirA> <dirB> [<key> ...]             # bitwise; only the named keys may differ
    python run_oracle.py aborts <lib>                                  # ICON's finish() paths, in subprocesses
    python run_oracle.py tables-text <icon_src_dir> <tables.npz>       # Fortran literals vs the compiled tables
    python run_oracle.py uncovered <extract_manifest> <x.gcov>...      # unexecuted lines, never-taken branches

Each case is written to <outdir>/<case>.npz: inputs ``in_*`` and oracle outputs ``out_*``, one row per
column (level index 0 = model top).  ``k850`` is ICON's own 1-based index.  Column cases run in two
layouts, tight (istart = 1, iend = nproma) and padded (istart = 3, two extra slots after iend); the
padding is NaN on input and must come back untouched, the columns must agree bitwise (vote Q9).

``out_absorption``, ``out_scattering``, ``out_asymmetry`` of the band cases are ICON's matmul as compiled at -O0
(libgfortran); ``*_inline`` the same source with the products expanded into loops (<lib_inline>; vote Q3).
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
FINISH = "icon_tegen_oracle: ICON called finish()"
CONSTANTS = ("rd", "grav", "cpd", "rdv", "o_m_rdv", "rad2deg", "tmelt", "c1es", "c3les", "c4les")
OPTICS = ("absorption", "scattering", "asymmetry")
WAVENUMBERS = ("wn1_lw", "wn2_lw", "wn1_sw", "wn2_sw")


def load(path):
    lib = ctypes.CDLL(str(path))
    if lib.oracle_init() != 0:
        raise SystemExit("oracle_init failed: kind or index order not as documented")
    satpres(lib, 1)
    return lib


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32)
    return a.ctypes.data_as(P)


def constants(lib):
    c = np.zeros(len(CONSTANTS))
    lib.oracle_constants(ptr(c))
    c = dict(zip(CONSTANTS, c.tolist()))
    if not all(np.isfinite(v) and v != 0.0 for v in c.values()):
        raise SystemExit(f"ICON constant not initialised: {c}")
    return c


def satpres(lib, itype):
    if lib.oracle_satpres(I(int(itype))) != 0:
        raise SystemExit(f"init_satpres_coeffs({itype}) failed")


def sat_pres_water(lib):
    def es(temp):
        t = np.ascontiguousarray(temp, dtype=np.float64).ravel()
        out = np.full(t.shape, NAN)
        lib.oracle_sat_pres_water(I(t.size), ptr(t), ptr(out))
        return out.reshape(np.shape(temp))
    return es


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


# ---------------------------------------------------------------- one layout of the column routines
def lay(a, lo, hi):
    """(ncol, ...) -> column-major (lo + ncol + hi, ...); padding NaN, or POISON for indices."""
    a = np.asarray(a)
    full = np.full((lo + a.shape[0] + hi,) + a.shape[1:], POISON if a.dtype.kind == "i" else NAN, dtype=a.dtype,
                   order="F")
    full[lo:lo + a.shape[0]] = a
    return full


def unlay(name, b, lo, ncol):
    pad = np.concatenate([b[:lo], b[lo + ncol:]])
    if not np.all(np.isnan(pad)):
        raise SystemExit(f"{name}: ICON wrote outside istart..iend")
    return np.array(b[lo:lo + ncol], order="C")


def run_tegen(lib, fx, lo, hi):
    n, nlev = fx["temp"].shape
    b = {k: lay(fx[k], lo, hi) for k in ("k850", "temp", "pres", "pres_ifc", "qv", "aer_mo1", "aer_mo2", "pref_aerdis",
                                         "latitude", "dpres_mc")}
    io = {k: lay(fx[k], lo, hi) for k in ("aerosol", "aercl")}
    io["zaeq"] = lay(np.full((n, nlev, 5), NAN), lo, hi)
    lib.oracle_tegen(I(lo + n + hi), I(lo + 1), I(lo + n), I(nlev), *(I(int(fx[f"i2daero_{s}"])) for s in
                                                                     ("dust", "seas", "anthro")),
                     *map(ptr, b.values()), D(float(fx["time_weight"])), *map(ptr, io.values()))
    return {k: unlay(k, v, lo, n) for k, v in io.items()}


def run_vinterp(lib, fx, lo, hi):
    n, nlev = fx["pres"].shape
    out = lay(np.full((n, nlev), float(fx["prefill"])), lo, hi)
    lib.oracle_vinterp(I(lo + n + hi), I(lo + 1), I(lo + n), I(nlev), I(fx["cams"].shape[1]),
                       *(ptr(lay(fx[k], lo, hi)) for k in ("pres", "pres_sfc", "cams_pres", "cams")), ptr(out))
    return {"camsaermr": unlay("camsaermr", out, lo, n)}


def run_aod550(lib, fx, lo, hi):
    n, nlev = fx["od_sw_band10"].shape
    out = lay(np.full(n, NAN), lo, hi)
    lib.oracle_aod550(I(lo + n + hi), I(lo + 1), I(lo + n), I(nlev), ptr(lay(fx["od_sw_band10"], lo, hi)), ptr(out))
    return {"aod_550nm": unlay("aod_550nm", out, lo, n)}


def run_tune_dust(lib, fx, lo, hi):                       # no istart argument: padding after iend only
    n = fx["lat"].shape[0]
    out = lay(np.full((n, 16), NAN), 0, hi)
    lib.oracle_tune_dust(I(n + hi), I(n), D(float(fx["tune_dust_abs"])), ptr(lay(fx["lat"], 0, hi)),
                         ptr(lay(fx["lon"], 0, hi)), ptr(out))
    return {"tunefac": unlay("tunefac", out, 0, n)}


# ---------------------------------------------------------------- tables and band mapping
def run_tables(lib):
    out = {k: np.full((30, 5), NAN, order="F") for k in OPTICS}
    out.update({k: np.full(16 if k.endswith("lw") else 14, NAN) for k in WAVENUMBERS})
    lib.oracle_tables(*map(ptr, out.values()))
    out.update({f"const_{k}": np.float64(v) for k, v in constants(lib).items()})
    satpres(lib, 2)                                       # the IFS set, itype_satpres_coeffs = 2
    out.update({f"const_{k}_ifs": np.float64(constants(lib)[k]) for k in ("c1es", "c3les", "c4les")})
    satpres(lib, 1)
    return out


def run_bands(lib, fx, n):
    out = {k: np.full((n, 5), NAN, order="F") for k in OPTICS}
    wn = {k: np.full(16 if k.endswith("lw") else 14, NAN) for k in WAVENUMBERS}
    seen = np.full(7, POISON, dtype=np.int32)
    flags = ("l_rrtm", "do_lw", "do_sw", "per_g_lw", "per_g_sw", "n_bands_lw", "n_bands_sw", "ng_lw", "nband_lw",
             "ng_sw", "nband_sw")
    maps = [np.asfortranarray(fx[k]) for k in ("map_lw", "map_sw")]
    lib.oracle_bands(*(I(int(fx[k])) for k in flags), *(I(m.shape[1]) for m in maps), I(n), *map(ptr, maps),
                     *map(ptr, out.values()), ptr(seen), *map(ptr, wn.values()))
    if seen[0] != n:
        raise SystemExit(f"ICON built {seen[0]} bands, the caller expected {n}")
    mapped = [int(fx[f"do_{w}"] and not fx["l_rrtm"]) for w in ("lw", "sw")]
    counts = [int(fx[f"do_{w}"]) * int(fx[f"ng_{w}"] if fx[f"per_g_{w}"] else fx[f"nband_{w}"]) for w in ("lw", "sw")]
    expect = [n, *counts, *mapped, *(1 - int(fx[f"per_g_{w}"]) if m else -1 for w, m in zip(("lw", "sw"), mapped))]
    if seen.tolist() != expect:
        raise SystemExit(f"ICON's band counts, calls or use_bands {seen.tolist()} are not {expect}")
    tables = run_tables(lib)                              # each spectrum was asked for with its own band limits
    for k, v in wn.items():
        if not same(v, tables[k] if mapped[k.endswith("sw")] else np.full_like(v, NAN)):
            raise SystemExit(f"ICON passed other wavenumbers than {k}")
    out["seen"] = seen                                    # n_bands, get_nbands lw/sw, calls lw/sw, use_bands lw/sw
    out.update({f"seen_{k}": v for k, v in wn.items()})
    return out


def ulps(a, b):
    return float(np.max(np.abs(a - b) / np.spacing(np.maximum(np.abs(a), np.abs(b)))))


def process_bands(lib, lib_inline, name, fx):
    used = [w for w in ("lw", "sw") if fx[f"do_{w}"]]
    n = 30 if fx["l_rrtm"] else sum(fx[f"map_{w}"].shape[1] for w in used)
    out, inl = run_bands(lib, fx, n), run_bands(lib_inline, fx, n)
    if fx["l_rrtm"]:
        if not all(same(out[k], inl[k]) and same(np.asarray(out[k]), run_tables(lib)[k]) for k in OPTICS):
            raise SystemExit(f"{name}: the RRTM arm is not a copy of the tables")
        print(f"RESULT {name}: ICON's copy equals the tables: BITWISE")
        return out
    tables = run_tables(lib)
    worst = 0.0
    for k in OPTICS:
        rows = []                                         # c = c + map(:, i) * table(i), i = 1, 2, ...; no fused multiply-add
        for w in used:
            t = tables[k][:16] if w == "lw" else tables[k][16:]
            acc = np.zeros((fx[f"map_{w}"].shape[1], 5))
            for i in range(t.shape[0]):
                acc = acc + fx[f"map_{w}"][i][:, None] * t[i]
            rows.append(acc)
        if not same(np.concatenate(rows), np.array(inl[k], order="C")):
            raise SystemExit(f"{name}/{k}: the inline build is not the plain ordered loop")
        if not np.all(np.abs(out[k] - inl[k]) <= 1e-12 * np.max(np.abs(inl[k]))):      # false for NaN and infinity
            raise SystemExit(f"{name}/{k}: the library matmul is not the product of the mapping and the table")
        out[f"{k}_inline"] = inl[k]
        worst = max(worst, ulps(out[k], inl[k]))
    print(f"RESULT {name}: inline matmul == ordered loop without fused multiply-add: BITWISE; "
          f"libgfortran matmul differs by at most {worst:.2f} ulp")
    return out


# ---------------------------------------------------------------- cases
RUNNERS = {"tegen": run_tegen, "vinterp": run_vinterp, "aod550": run_aod550, "tune": run_tune_dust}


def process(lib, lib_inline, name, fx, census):
    if name == "tables":
        return run_tables(lib)
    if name in fixtures.BANDS:
        return process_bands(lib, lib_inline, name, fx)
    if name.startswith("tegen"):
        satpres(lib, fx["itype_satpres"])
    run = RUNNERS[name.split("_")[0]]
    out, padded = run(lib, fx, 0, 0), run(lib, fx, 2, 2)
    if any(not same(out[k], padded[k]) for k in out):
        raise SystemExit(f"case {name}: tight and padded layouts differ")
    if any(np.isinf(v).any() for v in out.values()):
        raise SystemExit(f"case {name}: infinite values")
    if name.endswith("nan_probe"):
        for i, label in enumerate(fx["label"]):
            print(f"  {name} {label}: " + ", ".join(
                f"{k} {np.count_nonzero(np.isnan(v[i]))}/{v[i].size} NaN" for k, v in out.items()))
        key = "zaeq" if name.startswith("tegen") else "camsaermr"
        nans = {str(label): int(np.isnan(out[key][i]).sum()) for i, label in enumerate(fx["label"])}
        if nans != fixtures.PROBE_NANS[name]:
            raise SystemExit(f"{name}: NaN counts {nans}, expected {fixtures.PROBE_NANS[name]}")
        if name.startswith("vinterp"):                    # a second prefill shows which slots ICON leaves unwritten
            other = run(lib, dict(fx, prefill=-1.0), 0, 0)["camsaermr"]
            out["unwritten"] = (other == -1.0) & (out["camsaermr"] == 0.0)
            if not same(np.where(out["unwritten"], 0.0, other), out["camsaermr"]):
                raise SystemExit(f"{name}: a written slot depends on the prefill")
            left = dict(zip(map(str, fx["label"]), out["unwritten"].sum(axis=1).tolist()))
            print(f"  {name}: slots left unwritten {left}")
            if not np.array_equal(out["unwritten"], ~fixtures.vinterp_fires(fx)):
                raise SystemExit(f"{name}: ICON leaves other slots unwritten than its IF conditions say")
        else:                                             # sea salt and dust are climatologies here (001)
            bad_mo1 = np.array([str(s) == "nan:aer_mo1" for s in fx["label"]])[:, None] & (np.arange(5) == 0)
            untouched = np.broadcast_to(np.isin(np.arange(5), (0, 4)), out["aercl"].shape)
            if not (np.array_equal(np.isnan(out["aerosol"]), bad_mo1) and np.array_equal(np.isnan(out["aercl"]), untouched)):
                raise SystemExit(f"{name}: NaN in other aerosol / aercl slots than expected")
        print(f"RESULT {name}: 2 layouts BITWISE")
        return out
    ref = fixtures.mirror(name, fx, constants(lib), sat_pres_water(lib), census)
    err = 0.0
    for k, v in out.items():
        poison = np.isnan(v)                              # slots ICON must not touch: aercl of a species without
        if k == "aercl":                                  # the 2-D scheme
            on = np.array([fx["i2daero_seas"]] + [fx["i2daero_anthro"]] * 3 + [fx["i2daero_dust"]]) == 1
            if not np.array_equal(poison, np.broadcast_to(~on, v.shape)):
                raise SystemExit(f"case {name}: aercl written for the wrong species")
        elif poison.any() or not np.isfinite(v).all():
            raise SystemExit(f"case {name}: {k} has unwritten or non-finite slots")
        if not np.array_equal(poison, np.isnan(ref[k])):
            raise SystemExit(f"case {name}: {k}: mirror and oracle disagree on the untouched slots")
        good = ~poison
        if good.any():
            e = float(np.max(np.abs(v - ref[k])[good]) / max(np.max(np.abs(v[good])), 1e-300))
            err = e if not e <= err else err              # a NaN stays
    if not err <= 1e-12:
        raise SystemExit(f"case {name}: numpy mirror differs from the oracle by {err:.2e} of the largest value")
    print(f"RESULT {name}: 2 layouts BITWISE; outputs {({k: v.shape for k, v in out.items()})}; mirror within {err:.1e}")
    return out


def fixtures_mode(lib_path, lib_inline_path, outdir, indir=None):
    lib, lib_inline = load(lib_path), load(lib_inline_path)
    outdir = pathlib.Path(outdir)
    if list(outdir.glob("*.npz")):
        raise SystemExit(f"{outdir} already holds fixture files")
    if indir is not None and sorted(p.stem for p in pathlib.Path(indir).glob("*.npz")) != sorted(fixtures.CASES):
        raise SystemExit(f"{indir}: not the {len(fixtures.CASES)} cases of fixtures.py")
    es = sat_pres_water(lib)
    print("ICON constants", constants(lib))
    done, census, first = {}, {}, None
    for name in fixtures.CASES:
        satpres(lib, fixtures.satpres_type(name))
        if indir is None:
            fx = fixtures.make(name, constants(lib), es)
        else:
            with np.load(pathlib.Path(indir) / f"{name}.npz") as z:
                fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        out = process(lib, lib_inline, name, fx, census)
        if first is None and name == "tegen_000":
            first = fixtures.missing({k: list(v) for k, v in census.items()})
        done[name] = {**{f"in_{k}": np.asarray(v) for k, v in fx.items()},
                      **{f"out_{k}": np.ascontiguousarray(v) if np.ndim(v) else v for k, v in out.items()}}
    for site in fixtures.SITES:
        print("  arms %-42s <: %6d  =: %4d  >: %6d" % (site, *census.get(site, (0, 0, 0))))
    # the gate itself must be able to fail: before the 2-D aerosol cases ran, the humidity sites were unreached
    if "tegen rh vs 1" not in first:
        raise SystemExit("arm census: the gate does not see an unreached site")
    lacking = fixtures.missing(census)
    if lacking:
        raise SystemExit(f"arm census: one side never reached: {lacking}")
    print(f"RESULT arm census: both sides of all {len(fixtures.SITES)} sites reached")
    outdir.mkdir(parents=True, exist_ok=True)             # no file is written unless every case passed
    for name, arrs in done.items():
        np.savez_compressed(outdir / f"{name}.npz", **arrs)
    print(f"RESULT {'replay' if indir else 'fixtures'} {len(done)} cases written to {outdir}")


def compare_mode(a, b, allowed=()):
    a, b = pathlib.Path(a), pathlib.Path(b)
    bad, seen, arrays = 0, set(), 0
    names = sorted(p.name for p in a.glob("*.npz"))
    if not names or names != sorted(p.name for p in b.glob("*.npz")):
        print("RESULT compare FAILED: different case files")
        return False
    for name in names:
        with np.load(a / name) as za, np.load(b / name) as zb:
            if sorted(za.files) != sorted(zb.files):
                bad += 1
                print(f"DIFF {name}: keys {sorted(set(za.files) ^ set(zb.files))}")
            for k in set(za.files) & set(zb.files):
                arrays += 1
                if same(za[k], zb[k]):
                    continue
                if k in allowed and f"{k}_inline" in za.files:      # the mapped band cases only
                    seen.add(k)
                else:
                    bad += 1
                    print(f"DIFF {name}/{k}")
    print(f"RESULT compare {a} vs {b}: {'BITWISE' if bad == 0 else f'{bad} arrays differ'} ({arrays} arrays"
          + (f"; allowed to differ and differing: {sorted(seen)}" if allowed else "") + ")")
    return bad == 0


# ---------------------------------------------------------------- ICON's finish() paths
ABORTS = {   # name: (ICON message or None for the surviving control, source)
    "bands_sw_mismatch": ("ecRad wavelength bands / gas model mismatch.", "mo_aerosol_util.f90, l_rrtm_gas_model arm"),
    "bands_lw_mismatch": ("ecRad wavelength bands / gas model mismatch.", "mo_aerosol_util.f90, l_rrtm_gas_model arm"),
    "bands_control": (None, "same call with 16 + 14 bands"),
    "vinterp_61": ("number of levels is currently not supported", "mo_nwp_aerosol.f90:900-903"),
    "vinterp_control": (None, "same call with 60 levels"),
}


def abort_child(which, lib_path):
    lib = load(lib_path)
    if which.startswith("bands"):
        fx = fixtures.make("bands_rrtm", None, None)
        fx["n_bands_sw"] = np.int32(13 if "sw" in which else 14)
        fx["n_bands_lw"] = np.int32(15 if "lw" in which else 16)
        run_bands(lib, fx, 30)
    else:
        fx = fixtures.make("vinterp_60", None, None)
        if which == "vinterp_61":
            for k in ("cams", "cams_pres"):
                fx[k] = np.concatenate([fx[k], fx[k][:, -1:]], axis=1)
        run_vinterp(lib, fx, 0, 0)
    print("RETURNED")


def aborts_mode(lib_path):
    ok = True
    for which, (message, where) in ABORTS.items():
        r = subprocess.run([sys.executable, __file__, "abort-child", which, str(lib_path)], capture_output=True, text=True)
        text = r.stdout + r.stderr
        if message is None:
            good = r.returncode == 0 and "RETURNED" in text and FINISH not in text
        else:
            good = r.returncode != 0 and message in text and FINISH in text and "RETURNED" not in text
        verdict = ("RETURNED" if message is None else "DIED WITH ICON'S MESSAGE") if good else "FAILED"
        print(f"RESULT abort {which} ({where}): rc={r.returncode} -> {verdict}")
        if not good:
            print(text)
        ok &= good
    return ok


# ---------------------------------------------------------------- Fortran text vs compiled tables (vote Q11)
def tables_text(src, npz):
    text = (pathlib.Path(src) / "atm_phy_schemes/mo_aerosol_util.f90").read_text()
    code = "\n".join(line.split("!")[0] for line in text.splitlines()).replace("&", " ")
    number = r"([0-9.]+(?:[eE][-+]?\d+)?)_[wr]p"
    names = {"absorption": "zaea_rrtm", "scattering": "zaes_rrtm", "asymmetry": "zaeg_rrtm", "wn1_lw": "rrtm_wavenum1_lw",
             "wn2_lw": "rrtm_wavenum2_lw", "wn1_sw": "rrtm_wavenum1_sw", "wn2_sw": "rrtm_wavenum2_sw"}
    bad = total = 0
    with np.load(npz) as z:
        for key, name in names.items():
            found = re.findall(rf"\b{name}\s*(?:\(\w+\))?\s*=\s*(?:RESHAPE\(\s*)?\(/(.*?)/\)", code, re.S)
            values = np.array([float(v) for v in re.findall(number, found[0])]) if len(found) == 1 else np.empty(0)
            compiled = z[f"out_{key}"].ravel(order="F")
            total += compiled.size
            if not same(values, compiled):
                bad += 1
                print(f"DIFF {name}: {len(found)} definitions, {values.size} literals, {compiled.size} compiled values")
    print(f"RESULT tables compiled vs Fortran literals: {'BITWISE' if bad == 0 else f'{bad} arrays differ'} ({total} values)")
    return bad == 0


# ---------------------------------------------------------------- coverage listing
def uncovered_mode(manifest, gcov_files):
    """Every unexecuted line and never-taken branch inside the extracted routines, with ICON's line numbers."""
    icon = {m[2]: (m[0], int(m[1])) for m in re.findall(r"span (\S+):(\d+)-\d+ (\w+) sha256",
                                                       pathlib.Path(manifest).read_text()) if m[2] != "declarations"}
    total, found = 0, set()
    for path in gcov_files:
        rows = []                                         # [count, lineno, text, [branch outcomes]]
        for line in pathlib.Path(path).read_text().splitlines():
            m = re.match(r"\s*([-#=\d*]+):\s*(\d+):(.*)$", line)
            if m and m[2] != "0":
                rows.append([m[1], int(m[2]), m[3], []])
            elif line.startswith("branch") and rows:
                rows[-1][3].append(line.split(None, 2)[2])
        for name, (rel, first) in icon.items():
            beg = [i for i, r in enumerate(rows) if re.match(rf"\s*(SUBROUTINE|FUNCTION)\s+{name}\b", r[2], re.I)]
            if not beg:
                continue
            end = next(i for i in range(beg[0], len(rows)) if re.match(r"\s*END\s+(SUBROUTINE|FUNCTION)\b", rows[i][2], re.I))
            found.add(name)
            shift = first - rows[beg[0]][1]               # generated extract -> ICON line numbers
            body = rows[beg[0]:end + 1]
            executable = [r for r in body if r[0] != "-"]
            if not any(r[0][0].isdigit() for r in executable):
                raise SystemExit(f"{path}: no executed line in {name} (missing .gcda?)")
            lines = [r for r in body if r[0].startswith(("#", "="))]
            branches = [(r, i, o) for r in body for i, o in enumerate(r[3])]
            dead = [(r, i, o) for r, i, o in branches if o.startswith(("never executed", "taken 0"))]
            total += len(lines) + len(dead)
            print(f"== {name} ({rel}:{first}): {len(lines)} of {len(executable)} executable lines not executed; "
                  f"{len(dead)} of {len(branches)} branch outcomes never taken")
            for r in lines:
                print(f"  LINE   {r[1] + shift}: not executed |{r[2].rstrip()}")
            for r, i, o in dead:
                print(f"  BRANCH {r[1] + shift}#{i}: {o} |{r[2].rstrip()}")
    if found != set(icon):
        raise SystemExit(f"gcov files lack the routines {sorted(set(icon) - found)}")
    print(f"RESULT uncovered: {total} entries in {len(found)} routines")


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fixtures":
        fixtures_mode(args[0], args[1], args[2])
    elif mode == "replay":
        fixtures_mode(args[0], args[1], args[3], indir=args[2])
    elif mode == "compare":
        sys.exit(0 if compare_mode(args[0], args[1], args[2:]) else 1)
    elif mode == "aborts":
        sys.exit(0 if aborts_mode(args[0]) else 1)
    elif mode == "abort-child":
        abort_child(args[0], args[1])
    elif mode == "tables-text":
        sys.exit(0 if tables_text(args[0], args[1]) else 1)
    elif mode == "uncovered":
        uncovered_mode(args[0], args[1:])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
