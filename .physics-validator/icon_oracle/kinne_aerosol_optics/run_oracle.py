"""Run the compiled ICON Kinne aerosol optics oracle on the fixtures, or compare two banks.

    python run_oracle.py fixtures <liboracle.so> <outdir>          # every case, each in its own process
    python run_oracle.py case <liboracle.so> <name> <outdir>       # one case, in this process
    python run_oracle.py compare <dirA> <dirB> [in]                # bitwise, every array ("in": inputs only)
    python run_oracle.py coverage <file.gcov> <shift_after> <label>:<first>-<last> ...

ICON's module keeps its tables, the year read and the calendar as SAVEd state, so every case needs a fresh
image of the library: ``fixtures`` starts one python process per case (vote 1 Q11).

Each case writes <outdir>/<case>.npz:
    set_*        settings of the case
    in_*         what the fixture generator supplied: dates, zf, dz (ICON order, index 0 = model top),
                 the in-memory file records ``in_file_<file>__<variable>`` (ncol, band or level, 12)
                 or the coupled fields ``in_coupler_<field>``
    out_tiw_*    ICON's month weights and month slots for every date (calculate_time_interpolation_weights)
    out_tab_*    ICON's tables after its own reader ran, exactly as the kernel indexes them:
                 (ncol, band or level, month slot) with slots out_state_month_beg..out_state_month_end;
                 out_dz_clim, out_rdz_clim.  These, zf, dz and out_tiw_* are the inputs of a port.
    out_tau_sw, out_piz_sw, out_cg_sw (ndate, ncol, klev, nb_sw), out_tau_lw (ndate, ncol, klev, nb_lw)
                 the kernel's results, vertically reversed as ICON returns them (index 0 = lowest level).
                 Columns outside set_jcs..set_jce (1-based, per block) keep set_prefill (-999).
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
TABLES = ("aod_c_s", "ssa_c_s", "asy_c_s", "aod_f_s", "ssa_f_s", "asy_f_s", "aod_c_f", "ssa_c_f", "asy_c_f",
          "z_km_aer_c_mo", "z_km_aer_f_mo")       # order of oracle_kinne_state_tables


def ptr(a):
    assert a.flags.f_contiguous and a.dtype == np.float64
    return a.ctypes.data_as(P)


def date(d):
    return (I * 7)(*(int(v) for v in d))


def to_blocks(a, nblks):
    """(columns, n, ...) -> ICON's memory layout (nproma, n, blocks, ...), columns block by block."""
    a = np.asarray(a, dtype=np.float64)
    return np.asfortranarray(np.moveaxis(a.reshape((nblks, a.shape[0] // nblks) + a.shape[1:]), 0, 2))


def from_blocks(a):
    """(nproma, n, blocks, m) -> (columns, n, m)."""
    return np.ascontiguousarray(np.moveaxis(a, 2, 0).reshape((-1, a.shape[1], a.shape[3])))


def weights(lib, dates):
    out = dict(weight1=np.zeros(len(dates)), weight2=np.zeros(len(dates)))
    out.update({k: np.zeros(len(dates), dtype=np.int32) for k in ("month1_index", "month2_index", "month1", "month2")})
    out.update(year1=np.zeros(len(dates), dtype=np.int64), year2=np.zeros(len(dates), dtype=np.int64))
    for i, d in enumerate(dates):
        w1, w2, m1i, m2i, m1, m2 = D(), D(), I(), I(), I(), I()
        y1, y2 = ctypes.c_int64(), ctypes.c_int64()
        lib.oracle_kinne_tiw(date(d), *map(ctypes.byref, (w1, w2, m1i, m2i, m1, m2, y1, y2)))
        for k, v in zip(out, (w1, w2, m1i, m2i, m1, m2, y1, y2)):
            out[k][i] = v.value
    return {f"tiw_{k}": v for k, v in out.items()}


def expected_tables(case, beg, end):
    """The slot layout ICON's reader is understood to produce (mo_bc_aeropt_kinne.f90:327-349, :750-801);
    used only to check the stubs: the bank keeps what ICON holds."""
    if case["from_coupler"] == 1:
        exp = {k: case["coupler"][k][:, :, None] for k in fixtures.COUPLER_FIELDS}
        exp["asy_c_f"] = np.zeros((case["zf"].shape[0], case["nb_lw"], 1))      # allocated, never coupled
        return exp
    by_name = {f["name"]: f for f in case["files"]}
    year = case["read_date"][0]

    def slots(stem, var, yearly=False):
        def rec(y, r):
            return by_name[f"{stem}_{y}.nc" if yearly else f"{stem}.nc"][var][:, :, r - 1]
        return np.stack([rec(year - 1, 12) if s == 0 else rec(year + 1, 1) if s == 13 else rec(year, s)
                         for s in range(beg, end + 1)], axis=-1)

    yearly = bool(case["filename_year"])
    exp = {f"{v}_c_s": slots(fixtures.SW_COA, v) for v in ("aod", "ssa", "asy")}
    exp.update({f"{v}_f_s": slots(fixtures.SW_FIN, v, yearly) for v in ("aod", "ssa", "asy")})
    exp.update({f"{v}_c_f": slots(fixtures.LW_COA, v) for v in ("aod", "ssa", "asy")})
    exp["z_km_aer_c_mo"] = slots(fixtures.LW_COA, "profile")                    # read last (:336-342)
    exp["z_km_aer_f_mo"] = slots(fixtures.SW_FIN, "profile", yearly)
    return exp


def run_case(lib, name, case):
    lib.oracle_set_calendar(I(case["calendar"]))
    dates = np.array(case["dates"], dtype=np.int32)
    out = weights(lib, dates)
    arrs = dict(set_calendar=np.int32(case["calendar"]), in_dates=dates)
    if "zf" not in case:
        return arrs, out

    zf, dz = (np.array(case[k], dtype=np.float64) for k in ("zf", "dz"))
    nblks, nsw, nlw, ic = case["nblks"], case["nb_sw"], case["nb_lw"], case["from_coupler"]
    ncol, klev, nlevc = zf.shape[0] // nblks, zf.shape[1], fixtures.NLEVC
    arrs.update(in_zf=zf, in_dz=dz, **{f"set_{k}": np.asarray(case[k]) for k in (
        "nblks", "nb_sw", "nb_lw", "run_start", "run_stop", "read_date", "filename_year", "from_coupler",
        "jcs", "jce", "prefill")})
    lib.oracle_kinne_run(I(ncol), I(nblks), date(case["run_start"]), date(case["run_stop"]))
    if ic == 1:
        fields = [to_blocks(case["coupler"][k], nblks) for k in fixtures.COUPLER_FIELDS]
        lib.oracle_kinne_coupler_fields(I(ncol), I(nsw), I(nlw), I(nlevc), I(nblks), *map(ptr, fields))
        arrs.update({f"in_coupler_{k}": case["coupler"][k] for k in fixtures.COUPLER_FIELDS})
    else:
        for f in case["files"]:
            fname, pname = f["name"].encode(), f["profile_name"].encode()
            recs = [to_blocks(f[k], nblks) for k in ("aod", "ssa", "asy", "profile")]
            lib.oracle_kinne_add_file(fname, I(len(fname)), pname, I(len(pname)), I(ncol), I(f["aod"].shape[1]),
                                      I(nlevc), I(nblks), *map(ptr, recs), D(f["delta_z"]))
            stem = f["name"][:-3]
            arrs.update({f"in_file_{stem}__{k}": f[k] for k in ("aod", "ssa", "asy", "profile")})
            arrs[f"in_file_{stem}__delta_z"] = np.float64(f["delta_z"])
    lib.oracle_kinne_read(date(case["read_date"]), I(case["filename_year"]), I(nlw), I(nsw), I(ic))

    beg, end, levels, transient = I(), I(), I(), I()
    year_read, dzc, rdzc = ctypes.c_int64(), D(), D()
    lib.oracle_kinne_state_info(*map(ctypes.byref, (beg, end, levels, transient, year_read, dzc, rdzc)))
    assert levels.value == nlevc
    nmon = end.value - beg.value + 1
    tabs = {k: np.full((ncol, nlevc if k.startswith("z_") else nlw if k.endswith("_c_f") else nsw, nblks, nmon),
                       np.nan, order="F") for k in TABLES}
    lib.oracle_kinne_state_tables(I(ncol), I(nsw), I(nlw), I(nlevc), I(nblks), I(nmon), *map(ptr, tabs.values()))
    tabs = {k: from_blocks(v) for k, v in tabs.items()}
    for k, v in expected_tables(case, beg.value, end.value).items():
        if tabs[k].tobytes() != np.ascontiguousarray(v, dtype=np.float64).tobytes():
            raise SystemExit(f"case {name}: ICON's table {k} is not the supplied records in the expected slots")
    out.update({f"tab_{k}": v for k, v in tabs.items()})
    out.update(state_month_beg=np.int32(beg.value), state_month_end=np.int32(end.value),
               state_transient=np.int32(transient.value), state_year_read=np.int64(year_read.value),
               dz_clim=np.float64(dzc.value), rdz_clim=np.float64(rdzc.value))

    shape = (len(dates), nblks * ncol, klev)
    res = {k: np.full(shape + (nlw if k == "tau_lw" else nsw,), np.nan)
           for k in ("tau_sw", "piz_sw", "cg_sw", "tau_lw")}
    for i, d in enumerate(dates):
        for jb in range(1, nblks + 1):
            cols = slice((jb - 1) * ncol, jb * ncol)
            zf_b, dz_b = np.asfortranarray(zf[cols]), np.asfortranarray(dz[cols])
            before = zf_b.tobytes(), dz_b.tobytes()
            o = [np.full((ncol, klev, res[k].shape[-1]), case["prefill"], order="F") for k in res]
            lib.oracle_kinne_set(date(d), I(case["jcs"]), I(case["jce"]), I(ncol), I(klev), I(jb), I(nsw), I(nlw),
                                 I(ic), ptr(zf_b), ptr(dz_b), *map(ptr, o))
            if before != (zf_b.tobytes(), dz_b.tobytes()):
                raise SystemExit(f"case {name}: the oracle modified its inputs")
            for k, v in zip(res, o):
                res[k][i, cols] = v
    if ic == 1 and any(v[i].tobytes() != v[0].tobytes() for v in res.values() for i in range(len(dates))):
        raise SystemExit(f"case {name}: coupler-path results depend on the date")
    active = slice(case["jcs"] - 1, case["jce"])
    assert np.isfinite(case["prefill"])
    for k, v in res.items():
        v = v.reshape((len(dates), nblks, ncol) + v.shape[2:])
        outside = np.delete(v, np.r_[active], axis=2)
        if (v[:, :, active] == case["prefill"]).any() or not (outside == case["prefill"]).all():
            raise SystemExit(f"case {name}: {k} unwritten inside jcs:jce or written outside it")
    out.update(res)
    return arrs, out


def check_finite(name, out):
    """No fixture is written with a non-finite value, except the designed 0/0 of the nan_* cases:
    there cg_sw must be NaN exactly where ICON's tau_sw is not 0 and its piz_sw is 0."""
    nan = {k for k, v in out.items() if v.dtype.kind == "f" and not np.isfinite(v).all()}
    if name.startswith("nan_"):
        mask = (out["tau_sw"] != 0.0) & (out["piz_sw"] == 0.0)
        if not mask.any() or not np.array_equal(np.isnan(out["cg_sw"]), mask) or np.isinf(out["cg_sw"]).any():
            raise SystemExit(f"case {name}: cg_sw is not NaN exactly where tau_sw /= 0 and piz_sw = 0")
        nan.discard("cg_sw")
    if nan:
        raise SystemExit(f"case {name}: non-finite {sorted(nan)}; no fixture written")


def case_mode(lib_path, name, outdir):
    lib = ctypes.CDLL(str(lib_path))
    assert lib.oracle_wp_ok() == 1
    arrs, out = run_case(lib, name, fixtures.CASES[name]())
    check_finite(name, out)
    arrs.update({f"out_{k}": v for k, v in out.items()})
    np.savez_compressed(pathlib.Path(outdir) / f"{name}.npz", **arrs)
    nan = sorted(k for k, v in out.items() if v.dtype.kind == "f" and np.isnan(v).any())
    kernel = f"{out['tau_sw'].shape} tau_sw, month slots {out['state_month_beg']}..{out['state_month_end']}, " \
             f"dz_clim {out['dz_clim']}" if "tau_sw" in out else "weights only"
    print(f"case {name}: {len(arrs['in_dates'])} dates, {kernel}, arrays with NaN: {nan}", flush=True)


def fixtures_mode(lib_path, outdir):
    pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
    for name in fixtures.CASES:
        rc = subprocess.run([sys.executable, __file__, "case", str(lib_path), name, str(outdir)]).returncode
        if rc:
            raise SystemExit(f"case {name}: exit {rc}; fixtures incomplete")
    print(f"RESULT fixtures {len(fixtures.CASES)} cases written to {outdir}")


def compare_mode(a, b, only=""):
    a, b = pathlib.Path(a), pathlib.Path(b)
    files = sorted(a.glob("*.npz"))
    if not files or len(files) != len(list(b.glob("*.npz"))):
        print(f"RESULT compare FAILED: {len(files)} vs {len(list(b.glob('*.npz')))} case files")
        return False
    bad = n = 0
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        if sorted(za.files) != sorted(zb.files):
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(za.files) ^ set(zb.files))}")
        for k in za.files:
            if only and not k.startswith(only):
                continue
            n += 1
            if k not in zb.files or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                print(f"DIFF {fa.stem}/{k}: missing / shape / dtype")
            elif za[k].tobytes() != zb[k].tobytes():
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    what = f"{len(files)} cases, {n} arrays{' (' + only + '*)' if only else ''}"
    print(f"RESULT compare {a.name} vs {b.name}: {'BITWISE' if bad == 0 else f'{bad} DIFFER'} ({what})")
    return bad == 0


def coverage_mode(gcov, shift_after, spans):
    """Lines never executed and lines with a never-taken branch inside the given ICON line spans.
    Line numbers above ``shift_after`` are reported minus one (the build inserts one line there)."""
    spans = [(s.split(":")[0], *map(int, s.split(":")[1].split("-"))) for s in spans]
    rows = {label: dict(lines=0, never=[], untaken=[]) for label, _, _ in spans}
    cur = None
    for ln in pathlib.Path(gcov).read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            n = int(m.group(2)) - (int(m.group(2)) > shift_after)
            cur = next((rows[label] for label, a, b in spans if a <= n <= b), None)
            src = (n, m.group(3).strip())
            count = m.group(1).strip()
            if cur is not None and count != "-":
                cur["lines"] += 1
                if count in ("#####", "====="):
                    cur["never"].append(src)
        elif cur is not None and re.match(r"branch\s+\d+ (never executed|taken 0( |$))", ln):
            if src not in cur["untaken"]:
                cur["untaken"].append(src)
    for label, a, b in spans:
        r = rows[label]
        if r["lines"] == 0:
            raise SystemExit(f"coverage {label}: no executable line of ICON lines {a}-{b} in {gcov}")
        print(f"RESULT coverage {label} (ICON lines {a}-{b}): {r['lines']} executable lines, "
              f"{len(r['never'])} never executed, {len(r['untaken'])} lines with a branch never taken")
        for n, t in r["never"]:
            print(f"  never-executed {n}: {t[:100]}")
        for n, t in r["untaken"]:
            print(f"  untaken-branch {n}: {t[:100]}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fixtures":
        fixtures_mode(sys.argv[2], sys.argv[3])
    elif mode == "case":
        case_mode(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "compare":
        sys.exit(0 if compare_mode(*sys.argv[2:5]) else 1)
    elif mode == "coverage":
        coverage_mode(sys.argv[2], int(sys.argv[3]), sys.argv[4:])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
