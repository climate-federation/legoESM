"""Run the compiled ICON oracle of mo_radiation.f90 (radheat + the two zenith routines).

    python run_oracle.py fixtures <liboracle.so> <outdir>     # every case, each in a FRESH process
    python run_oracle.py case <liboracle.so> <outdir> <name>  # one case (used by `fixtures`)
    python run_oracle.py compare <dirA> <dirB> [--r8]         # bitwise, every array of every case
    python run_oracle.py coverage <x.f90.gcov> <linemap.json> # UNCOVERED lines / branches, ICON line numbers

Each case writes <outdir>/<case>.npz: ``in_*`` fixture inputs, ``set_*`` settings, ``out_*``
oracle outputs, ``wrt_*`` expected-written masks, ``dgn_*`` design diagnostics (not oracle
output).  Zenith cases are sequences: per-call arrays carry a leading call axis.
Outputs are prefilled as ICON's call site does (zeros for the six net-flux fields) or
with NaN, and the NaN pattern must equal the expected "ICON does not write this" mask.
``compare --r8``: the arrays of fixtures.R8_DIFF MUST differ, all others must be bitwise.
"""
import ctypes
import json
import pathlib
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
CONST = ("pi", "rpi", "rad2deg", "grav", "stbo", "cvd", "cvv", "cosmu0_dark")
NSUB = 6                                    # date decoding is banked for sub-steps 1..NSUB (max nsteps of the cases)
RADHEAT_IN = (                              # oracle_radheat arguments after the 8 integers, wrapper order
    ("pmair", "a"), ("pqv", "a"), ("pcd", "D"), ("pcv", "D"), ("pi0", "a"), ("pemiss", "a"), ("ptsfc", "a"),
    ("ptsfc_t", "a"), ("ptsfctrad", "a"), ("pqc", "a"), ("pqi", "a"), ("ppres_ifc", "a"), ("albedo", "a"),
    ("albedo_t", "a"), ("lwflx_up_sfc_rs", "a"), ("trsol_up_toa", "a"), ("trsol_up_sfc", "a"),
    ("trsol_nir_sfc", "a"), ("trsol_vis_sfc", "a"), ("trsol_par_sfc", "a"), ("trsol_dn_sfc_diff", "a"),
    ("trsol_clr_sfc", "a"), ("list_land_count", "i"), ("list_land_idx", "ia"), ("list_seawtr_count", "i"),
    ("list_seawtr_idx", "ia"), ("list_seaice_count", "i"), ("list_seaice_idx", "ia"), ("list_lake_count", "i"),
    ("list_lake_idx", "ia"), ("gp_count_t", "ia"), ("idx_lst_t", "ia"), ("cosmu0", "a"), ("cosmu0_slp", "a"),
    ("shading_mask", "a"), ("opt_nh_corr", "i"), ("use_trsolclr_sfc", "i"), ("ptrmsw", "a"), ("pflxlw", "a"))


def F(x):
    return np.asfortranarray(x, dtype=np.float64)


def ptr(a):
    assert a.flags.f_contiguous
    return a.ctypes.data_as(P)


def load(lib_path):
    lib = ctypes.CDLL(str(lib_path))
    assert lib.oracle_wp_ok() == 1
    c = np.zeros(len(CONST))
    lib.oracle_constants(ptr(c))
    return lib, dict(zip(CONST, map(float, c)))


def set_config(lib, s):
    lib.oracle_set_config(I(s["izenith"]), I(s["islope_rad"]), I(s["isolrad"]), D(s["tsi_radt"]),
                          D(s["cos_zenith_fixed"]), D(s["zenithang"]), I(s["scm"]), D(s["lat_scm"]),
                          D(s["lon_scm"]), I(s.get("isub_water", 0)), I(s.get("isub_lake", 0)),
                          I(s.get("isub_seaice", 0)), I(s["nhori"]))


def check_written(name, key, a, w, zero_prefill=False):
    """Unwritten elements keep the prefill; written ones are finite unless the case is a nan_ case."""
    keep = (a[~w] == 0.0) if zero_prefill else np.isnan(a[~w])
    fin = name.startswith("nan_") or bool(np.all(np.isfinite(a[w])))
    if not (np.all(keep) and fin):
        raise SystemExit(f"case {name}: output {key} violates the expected written mask "
                         f"(prefill kept {int(keep.sum())}/{keep.size}, written finite {fin}); no fixture written")


def run_radheat(lib, const, name):
    case = fixtures.radheat_case(const, **fixtures.RADHEAT[name])
    fx, st = case["fx"], case["st"]
    set_config(lib, dict(fixtures.SETTINGS, **st))
    n, k, nt = st["kbdim"], st["klev"], st["nt"]
    shape = dict(n=(n,), nk=(n, k), nk1=(n, k + 1), nt=(n, nt))
    keep, args = [], [I(st[x]) for x in ("jcs", "jce", "kbdim", "klev", "klevp1", "ntiles", "ntiles_wtr", "nt")]
    for nm, kind in RADHEAT_IN:
        if kind == "D":
            args.append(D(st[nm]))
        elif nm not in fx:
            args.append(None)                                  # absent OPTIONAL
        elif kind == "i":
            keep.append(I(int(fx[nm])))
            args.append(ctypes.byref(keep[-1]))
        else:
            keep.append(np.asfortranarray(fx[nm], dtype=np.int32 if kind == "ia" else np.float64))
            args.append(ptr(keep[-1]))
    out = {}
    for nm, sk in fixtures.OUTPUTS.items():
        if nm in case["absent"]:
            args.append(None)
            continue
        out[nm] = np.full(shape[sk], 0.0 if nm in fixtures.ZERO_PREFILL else np.nan, order="F")
        args.append(ptr(out[nm]))
    lib.oracle_radheat(*args)
    undefined = () if case["nh"] else fixtures.UNDEFINED_LW
    w = fixtures.radheat_written(case)
    for nm, a in out.items():
        if nm not in undefined:
            check_written(name, nm, a, w[nm], nm in fixtures.ZERO_PREFILL)
    arrs = {f"in_{key}": np.asarray(v) for key, v in fx.items()}
    arrs.update({f"set_{key}": np.asarray(v) for key, v in st.items()})
    arrs.update(set_absent=np.array(sorted(case["absent"]), dtype="U32"),
                set_undefined=np.array(sorted(undefined), dtype="U32"),
                dgn_tqv=case["tqv"], dgn_path=case["path"])
    if "pflxsfcsw_t" in out:                                   # no mask for tile fields that are not passed
        arrs["wrt_tiles"] = w["pflxsfcsw_t"]
    arrs.update({f"out_{key}": np.ascontiguousarray(v) for key, v in out.items() if key not in undefined})
    # census of switch sides (design check from the inputs; the tile floor from the oracle output)
    r = slice(st["jcs"] - 1, st["jce"])
    tqv, path = case["tqv"][r], case["path"][r]
    cen = {"tqv>15": tqv > 15.0, "tqv<=15": tqv <= 15.0, "tqv<1": tqv < 1.0, "tqv>10": tqv > 10.0,
           "path<1.008e-3": path < 1.008e-3, "path>0.30119": path > 0.30119,
           "path_between": (path >= 1.008e-3) & (path <= 0.30119),
           "ptrmsw_sfc<1e-3": fx["ptrmsw"][r, -1] < 1.0e-3, "3cosmu0<0.25": 3.0 * fx["cosmu0"][r] < 0.25,
           "night": fx["pi0"][r] == 0.0, "tsfc=tsfctrad": fx["ptsfc"][r] == fx["ptsfctrad"][r]}
    if "trsol_clr_sfc" in fx:
        cen["trsol_clr<1e-3"] = fx["trsol_clr_sfc"][r] < 1.0e-3
    if st["islope_rad"] > 0:
        dn = fx["ptrmsw"][r, -1] / (1.0 - fx["albedo"][r])
        df = fx["trsol_dn_sfc_diff"][r]
        cen.update({"solrad=0.1": (dn <= 0.1) & (df <= 0.1), "solrad=diff": (df > dn) & (df > 0.1),
                    "solrad=dn": (dn >= df) & (dn > 0.1), "cosmu0<1e-5": fx["cosmu0"][r] < 1.0e-5,
                    "ratio>10": fx["cosmu0_slp"][r] / np.maximum(1.0e-5, fx["cosmu0"][r]) > 10.0,
                    "shaded": fx["shading_mask"][r] == 0.0})
    elif "pflxsfcsw_t" in out and case["nh"] and st["ntiles"] > 1 and "pflxsfcsw" in out:
        t, day = w["pflxsfcsw_t"], (fx["pi0"] > 0.0)[:, None]
        floor = out["pflxsfcsw_t"] == 0.1 * out["pflxsfcsw"][:, None]      # MAX returned its first operand
        cen.update({"tile_floor": t & day & floor, "tile_no_floor": t & day & ~floor})
    if name.startswith("nan_"):                    # non-finite values ICON WROTE (the NaN prefill does not count)
        cen["nonfinite_written"] = sum(int(np.sum(~np.isfinite(a[w[nm]]))) for nm, a in out.items())
    print(f"CENSUS {name}: " + " ".join(f"{key}={int(np.sum(v))}" for key, v in cen.items()))
    return arrs, len(out) - len(undefined)


def run_zenith(lib, const, name):
    kind, start, seed, calls = fixtures.ZENITH[name]
    sets = [dict(fixtures.SETTINGS, **c["over"]) for c in calls]
    (nhori,) = {s["nhori"] for s in sets}
    g = {key: F(v) for key, v in fixtures.zenith_grid(seed, nhori).items()}
    n = fixtures.NZEN
    lib.oracle_set_startdate(start.encode())
    rec = {key: [] for key in ("in_t", "in_inc_rad", "in_inc_heat", "set_with_zsct", "out_zsmu0", "out_zsct",
                               "dgn_time")}
    for c, s in zip(calls, sets):
        set_config(lib, s)
        zsmu0, slp, shd = (np.full((n, 1), np.nan, order="F") for _ in range(3))
        zsct = D(np.nan)
        zref = ctypes.byref(zsct) if c["zsct"] else None
        # ICON decodes the date only for izenith 3/4 (steps: nsteps sub-steps) resp. izenith 3/4/5 (heat);
        # rows ICON does not compute stay NaN (vote G2).  nsteps comes from ICON's own line (:322).
        if kind == "steps":
            nsub = lib.oracle_nsteps(D(c["inc_rad"]), D(c["inc_heat"])) if s["izenith"] in (3, 4) else 0
            assert nsub <= NSUB, (name, nsub)
        else:
            nsub = int(s["izenith"] not in (0, 1, 2, 6))
        tim = np.full((NSUB if kind == "steps" else 1, 4), np.nan)
        for j in range(nsub):
            tr, zs, jj, it = D(), D(), I(), I()
            if kind == "steps":
                lib.oracle_time_steps(D(c["t"]), D(c["inc_heat"]), I(j + 1), *map(ctypes.byref, (tr, jj, it, zs)))
            else:
                lib.oracle_time_heat(D(c["t"]), D(c["inc_rad"]), *map(ctypes.byref, (tr, jj, it, zs)))
            tim[j] = tr.value, jj.value, it.value, zs.value
        if kind == "steps":
            lib.oracle_zenith_steps(I(n), D(const["cosmu0_dark"]), D(c["inc_rad"]), D(c["inc_heat"]), D(c["t"]),
                                    ptr(g["lat"]), ptr(g["lon"]), ptr(zsmu0), zref)
            outs = dict(zsmu0=zsmu0)
        else:
            lib.oracle_zenith_heat(I(n), I(nhori), D(c["inc_rad"]), D(c["t"]), ptr(g["lat"]), ptr(g["lon"]),
                                   ptr(g["slope_ang"]), ptr(g["slope_azi"]), ptr(g["horizon"]), ptr(zsmu0),
                                   ptr(slp), ptr(shd), zref)
            outs = dict(zsmu0=zsmu0, cosmu0_slp=slp, shading_mask=shd)
        w = fixtures.zenith_written(kind, s)
        for key, a in outs.items():
            check_written(name, key, a, w[key])
            rec.setdefault(f"out_{key}", []).append(a[:, 0].copy())
            rec.setdefault(f"wrt_{key}", []).append(w[key][:, 0])
        if np.isfinite(zsct.value) != c["zsct"]:
            raise SystemExit(f"case {name}: zsct present={c['zsct']} but value {zsct.value}; no fixture written")
        for key, v in (("in_t", c["t"]), ("in_inc_rad", c["inc_rad"]), ("in_inc_heat", c["inc_heat"]),
                       ("set_with_zsct", c["zsct"]), ("out_zsct", zsct.value), ("dgn_time", tim),
                       ("dgn_nsteps", nsub)):
            rec.setdefault(key, []).append(v)
        for key, v in s.items():
            rec.setdefault(f"set_{key}", []).append(v)
    arrs = {key: np.asarray(v) for key, v in rec.items()}
    arrs.update({f"in_{key}": np.ascontiguousarray(v) for key, v in g.items()})
    arrs.update(set_start=np.array(start), set_kind=np.array(kind), set_cosmu0_dark=np.array(const["cosmu0_dark"]))
    z = arrs["out_zsmu0"]
    cen = {"calls": len(calls), "dark": int(np.sum(z == const["cosmu0_dark"])), "floor0.05": int(np.sum(z == 0.05)),
           "zsmu0<0": int(np.sum(z < 0.0))}
    if kind == "heat":
        cen.update({"slp=0": int(np.sum(arrs["out_cosmu0_slp"] == 0.0)), "slp>0": int(np.sum(arrs["out_cosmu0_slp"] > 0.0)),
                    "shade=0": int(np.sum(arrs["out_shading_mask"] == 0.0)),
                    "shade=1": int(np.sum(arrs["out_shading_mask"] == 1.0))})
    print(f"CENSUS {name}: " + " ".join(f"{key}={v}" for key, v in cen.items()))
    return arrs, sum(key.startswith("out_") for key in arrs)


def case_mode(lib_path, outdir, name):
    lib, const = load(lib_path)
    arrs, nout = (run_radheat if name in fixtures.RADHEAT else run_zenith)(lib, const, name)
    arrs.update({f"const_{key}": np.asarray(v) for key, v in const.items()})
    np.savez_compressed(pathlib.Path(outdir) / f"{name}.npz", **arrs)
    print(f"case {name}: {nout} outputs written")


def fixtures_mode(lib_path, outdir):
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    names = list(fixtures.RADHEAT) + list(fixtures.ZENITH)
    failed = []
    for name in names:                       # fresh process per case: ICON's SAVE state starts at its initial values
        r = subprocess.run([sys.executable, __file__, "case", str(lib_path), str(outdir), name],
                           capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        if r.returncode:
            failed.append(name)
            print(f"CASE FAILED {name} rc={r.returncode}: {r.stderr.strip()[-1500:]}")
    if failed:
        print(f"RESULT fixtures FAILED: {failed}")
        return False
    print(f"RESULT fixtures {len(names)} cases written to {outdir}")
    return True


def compare_mode(a, b, r8=False):
    a, b = pathlib.Path(a), pathlib.Path(b)
    files = sorted(a.glob("*.npz"))
    if not files or [f.name for f in files] != sorted(f.name for f in b.glob("*.npz")):
        print(f"RESULT compare FAILED: case files differ ({len(files)} vs {len(list(b.glob('*.npz')))})")
        return False
    bad = same = diff_ok = 0
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        if sorted(za.files) != sorted(zb.files):
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(za.files) ^ set(zb.files))}")
            continue
        expect = fixtures.R8_DIFF.get(fa.stem, ()) if r8 else ()
        for key in za.files:
            eq = za[key].shape == zb[key].shape and za[key].dtype == zb[key].dtype \
                and za[key].tobytes() == zb[key].tobytes()
            if key in expect:
                if eq:
                    bad += 1
                    print(f"NOT DIFFERENT {fa.stem}/{key}: expected to change with the kind of 0.15")
                else:
                    d = np.abs(za[key] - zb[key])
                    rel = d / np.maximum(np.abs(za[key]), 1e-300)
                    diff_ok += 1
                    print(f"expected difference {fa.stem}/{key}: {int(np.sum(d > 0))} of {d.size} elements, "
                          f"max rel {np.nanmax(rel):.3e}")
            elif eq:
                same += 1
            else:
                bad += 1
                print(f"DIFF {fa.stem}/{key}")
    need = sum(len(v) for v in fixtures.R8_DIFF.values()) if r8 else 0
    if diff_ok != need:                      # an allow-listed array that was never seen is a failure too
        bad += 1
        print(f"MISSING expected-different arrays: {diff_ok} seen, {need} listed in fixtures.R8_DIFF")
    tag = "compare-r8" if r8 else "compare"
    extra = f"; {diff_ok} expected-different arrays differ" if r8 else ""
    print(f"RESULT {tag} {'BITWISE' if bad == 0 else 'FAILED'}: {same} arrays of {len(files)} cases equal, "
          f"{bad} unexpected{extra}")
    return bad == 0


def coverage_mode(gcov_file, linemap_file):
    linemap = {int(key): v for key, v in json.loads(pathlib.Path(linemap_file).read_text()).items()}
    nexec = nline = 0
    unc, br, cur = [], [], None
    for raw in pathlib.Path(gcov_file).read_text().splitlines():
        head = raw.split(":", 2)
        if len(head) == 3 and head[1].strip().isdigit():
            cnt, no, src = head[0].strip(), int(head[1]), head[2]
            cur = (linemap.get(no), src.strip()) if no in linemap else None
            if cur and cnt != "-":
                nline += 1
                nexec += cnt != "#####"
                if cnt == "#####":
                    unc.append(cur)
        elif cur and raw.startswith("branch") and re.search(r"never executed|taken 0(\s|$)", raw):
            if not br or br[-1][0] != cur:
                br.append([cur, 0])
            br[-1][1] += 1
    print(f"COVERAGE mo_radiation.f90 (three extracted routines): {nexec} of {nline} executable lines executed")
    print(f"UNCOVERED lines ({len(unc)}):")
    for no, src in unc:
        print(f"  :{no}  {src}")
    print(f"lines with gcov branches never taken ({len(br)}; includes compiler-generated loop/descriptor branches):")
    for (no, src), k in br:
        print(f"  :{no} [{k}]  {src}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fixtures":
        sys.exit(0 if fixtures_mode(sys.argv[2], sys.argv[3]) else 1)
    elif mode == "case":
        case_mode(*sys.argv[2:5])
    elif mode == "compare":
        sys.exit(0 if compare_mode(sys.argv[2], sys.argv[3], r8="--r8" in sys.argv[4:]) else 1)
    elif mode == "coverage":
        coverage_mode(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
