"""Run the compiled ICON GEMS/MACC ozone oracle (RULES.md).

    python run_oracle.py tables   <liboracle.so> <extracted.npz> <committed.npz>
    python run_oracle.py fixtures <liboracle.so> <extracted.npz> <outdir>
    python run_oracle.py compare  <dirA> <dirB>              # bitwise, every array of every file
    python run_oracle.py probe    <liboracle.so> <guard liboracle.so>
    python run_oracle.py coverage <mo_o3_util.f90.gcov> <tune_ozone.inc.gcov> <out.txt>
    python run_oracle.py digest   <dir>                      # content sha256 of every fixture file

``fixtures`` writes one .npz per family: inputs under their own names, ``case_*`` arrays with one
row per case, oracle outputs as ``out_*`` (leading axis = case). With O3_SKIP_ABORT=1 the cases in
which ICON calls finish are left out (used to tell which lines only the aborted cases reach).
"""
import ctypes
import hashlib
import os
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

I, D, P = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
TABLES = ("rghg7", "rghg7_macc", "zrefp", "zmday", "zytime")
# 1-based line ranges of the ported routines in mo_o3_util.f90 (o3_timeint, o3_pl2ml, calc_o3_gems)
PORTED = {"o3_timeint": (258, 292), "o3_pl2ml": (294, 521), "calc_o3_gems": (1097, 1807)}


def F(x, dtype=np.float64):
    return np.asfortranarray(x, dtype=dtype)


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32)
    return a.ctypes.data_as(P)


def load(path):
    lib = ctypes.CDLL(str(path))
    assert lib.oracle_wp_ok() == 1
    lib.oracle_set_calendar(I(1))
    return lib


def tune(lib, irad, itune, vct_a, lat):
    """mo_atm_phy_nwp_config.f90:588-699 -> (itune_o3 after the reset, fac_ozone, shapefunc_ozone, maxinc)."""
    a, la = F(vct_a), F(lat)
    nlev, ncol = a.size - 1, la.size
    fac, shape, maxinc, it = F(np.full(nlev, np.nan)), F(np.full(ncol, np.nan)), D(np.nan), I(itune)
    lib.oracle_tune_setup(I(ncol), I(nlev), I(irad), ctypes.byref(it), ptr(a), ptr(la), ptr(fac), ptr(shape),
                          ctypes.byref(maxinc))
    return it.value, fac, shape, maxinc.value


def gems(lib, fx, date, irad, itune, icpl, scm, fac, shape, maxinc):
    """calc_o3_gems -> (o3, number of finish calls)."""
    ncol, nlev = fx["pres"].shape
    ins = [F(fx[k]) for k in ("lat", "lon", "pres_ifc", "pres", "temp", "dpres_mc")]
    k850, dt = F(fx["k850"], np.int32), F(date, np.int32)
    before = [a.tobytes() for a in ins + [k850]]
    o3, nfin = F(np.full((ncol, nlev), np.nan)), I(-9)
    lib.oracle_calc_o3_gems(I(ncol), I(nlev), I(irad), I(itune), I(icpl), ptr(dt), I(scm), D(fx["lat_scm"]),
                            D(fx["lon_scm"]), *map(ptr, ins), ptr(k850), D(maxinc), ptr(F(fac)), ptr(F(shape)),
                            ptr(o3), ctypes.byref(nfin))
    if before != [a.tobytes() for a in ins + [k850]]:
        raise SystemExit("oracle modified its inputs")
    return o3, nfin.value


def gems_family(lib, fx):
    """Every case of one calc_o3_gems family; itune_o3, fac_ozone, shapefunc_ozone and ozone_maxinc
    always come from ICON's own set-up, run on the family's vct_a and latitudes."""
    out = {k: [] for k in ("o3", "nfinish", "itune_eff", "fac_ozone", "shapefunc_ozone", "ozone_maxinc")}
    for name, d, irad, itune, icpl, scm, *cal in fx["cases"]:
        it, fac, shape, maxinc = tune(lib, irad, itune, fx["vct_a"], fx["lat"])
        lib.oracle_set_calendar(I(cal[0] if cal else 1))      # the date must exist in the case's calendar
        o3, nfin = gems(lib, fx, fixtures.DATES[d], irad, it, icpl, scm, fac, shape, maxinc)
        lib.oracle_set_calendar(I(1))
        if nfin != (1 if name in fx.get("abort", ()) else 0):
            raise SystemExit(f"case {name}: finish count {nfin} is not the expected one")
        if nfin != 0:                 # ICON aborted: what it computed is not defined (vote V5)
            o3 = np.full_like(o3, np.nan)
        elif not np.isfinite(o3).all():
            raise SystemExit(f"case {name}: non-finite ozone without a finish call")
        for k, v in zip(out, (o3, nfin, it, fac, shape, maxinc)):
            out[k].append(v)
    arrs = {k: np.asarray(v) for k, v in fx.items() if k not in ("cases", "abort")}
    arrs["case_name"] = np.array([c[0] for c in fx["cases"]])
    if any(len(c) > 6 for c in fx["cases"]):      # mtime calendar per case, only where one differs from 1
        arrs["case_calendar"] = np.array([c[6] if len(c) > 6 else 1 for c in fx["cases"]], dtype=np.int32)
    arrs["case_date"] = fixtures.DATES[[c[1] for c in fx["cases"]]]
    for j, k in enumerate(("irad_o3", "itune_o3", "icpl_o3_tp", "l_scm_mode"), start=2):
        arrs[f"case_{k}"] = np.array([c[j] for c in fx["cases"]], dtype=np.int32)
    arrs.update({f"out_{k}": np.ascontiguousarray(np.stack(v)) for k, v in out.items()})
    return arrs


def fixtures_mode(lib_path, tables_path, outdir):
    lib = load(lib_path)
    outdir = pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    zrefp = np.load(tables_path)["zrefp"]

    for fam, fx in (("gems_columns", fixtures.gems_columns()), ("gems_low_top", fixtures.gems_low_top()),
                    ("gems_near_top", fixtures.gems_near_top()), ("gems_table_grid", fixtures.gems_table_grid(zrefp)),
                    ("gems_bands", fixtures.gems_bands())):
        if os.environ.get("O3_SKIP_ABORT"):       # coverage pass without the cases ICON aborts in
            fx["cases"] = [c for c in fx["cases"] if c[0] not in fx.get("abort", ())]
        arrs = gems_family(lib, fx)
        if fam == "gems_table_grid" and arrs["out_fac_ozone"].any():
            raise SystemExit("table grid: ICON's set-up returned a non-zero fac_ozone")
        np.savez_compressed(outdir / f"{fam}.npz", **arrs)
        o3, nfin, name = arrs["out_o3"], arrs["out_nfinish"], list(arrs["case_name"])
        print(f"family {fam}: {len(name)} cases x {o3.shape[1]} columns x {o3.shape[2]} levels, "
              f"finish counts {sorted(set(nfin.tolist()))}, itune_o3 after set-up {sorted(set(arrs['out_itune_eff'].tolist()))}")
        for d in ("d00", "d05"):      # how many columns each coupling variant changes
            if all(f"{d}_79_2_{i}" in name for i in (0, 1, 2)) and not nfin.any():
                base = o3[name.index(f"{d}_79_2_0")]
                for c in (f"{d}_79_2_1", f"{d}_79_2_2"):
                    ch = np.any(o3[name.index(c)] != base, axis=1)
                    print(f"  {c}: tropopause coupling changes columns {np.flatnonzero(ch).tolist()} "
                          f"({int(ch.sum())} of {ch.size}), kinds {sorted(set(arrs['kind'][ch].tolist()))}; unchanged "
                          f"kinds poleward of 25.1 deg {sorted(set(arrs['kind'][~ch & (np.abs(arrs['lat']) > np.deg2rad(25.1))].tolist()))}")

    ts = fixtures.tune_setup()
    res = [tune(lib, int(irad), int(itune), ts["vct_a"], ts["lat"]) for irad, itune in ts["cases"]]
    np.savez_compressed(outdir / "tune_setup.npz", vct_a=ts["vct_a"], lat=ts["lat"], case_irad_o3=ts["cases"][:, 0],
                        case_itune_o3=ts["cases"][:, 1], out_itune_eff=np.array([r[0] for r in res], dtype=np.int32),
                        out_fac_ozone=np.stack([r[1] for r in res]), out_shapefunc_ozone=np.stack([r[2] for r in res]),
                        out_ozone_maxinc=np.array([r[3] for r in res]))
    print(f"family tune_setup: {len(res)} cases x {ts['vct_a'].size - 1} levels x {ts['lat'].size} latitudes")

    pl = fixtures.pl2ml()
    ppf, pph = F(pl["ppf"]), F(pl["pph"])
    ncol, klev = ppf.shape
    arrs = dict(ppf=pl["ppf"], pph=pl["pph"], case_name=np.array([c[0] for c in pl["cases"]]),
                case_grid=np.array([c[1] for c in pl["cases"]]),
                case_jcs=np.array([c[2] for c in pl["cases"]], dtype=np.int32),
                case_jce=np.array([c[3] for c in pl["cases"]], dtype=np.int32),
                case_use_initval=np.array([c[4] is not None for c in pl["cases"]]),
                case_initval=np.array([0.0 if c[4] is None else c[4] for c in pl["cases"]]))
    outs = []
    for name, grid, jcs, jce, initval in pl["cases"]:
        pfoz, phoz, clim = (F(a) for a in pl["grids"][grid])
        arrs.update({f"{grid}_pfoz": pl["grids"][grid][0], f"{grid}_phoz": pl["grids"][grid][1],
                     f"{grid}_o3_time_int": pl["grids"][grid][2]})
        o3 = F(np.full((ncol, klev), -999.0))       # rows outside jcs..jce keep this unless initval is given
        lib.oracle_o3_pl2ml(I(ncol), I(jcs), I(jce), I(pfoz.size), I(klev), ptr(pfoz), ptr(phoz), ptr(ppf),
                            ptr(pph), ptr(clim), I(initval is not None), D(initval or 0.0), ptr(o3))
        if not np.isfinite(o3).all():
            raise SystemExit(f"o3_pl2ml case {name}: non-finite output")
        outs.append(o3)
    arrs["out_o3_clim"] = np.ascontiguousarray(np.stack(outs))
    np.savez_compressed(outdir / "pl2ml.npz", **arrs)
    print(f"family pl2ml: {len(outs)} cases x {ncol} columns x {klev} levels")

    ti = fixtures.timeint()
    ext = F(ti["ext_o3"])
    arrs = dict(ext_o3=ti["ext_o3"])
    for cal, dates in ti["dates"].items():
        lib.oracle_set_calendar(I(cal))
        o3s, ws, ms = [], [], []
        for date in dates:
            o3, w, m, ierr = F(np.full(ext.shape[:2], np.nan)), F(np.full(2, np.nan)), F(np.zeros(6), np.int32), I(-9)
            lib.oracle_o3_timeint(I(ext.shape[0]), I(ext.shape[1]), ptr(F(date, np.int32)), ptr(ext), ptr(o3),
                                  ptr(w), ptr(m), ctypes.byref(ierr))
            if ierr.value != 0 or not np.isfinite(o3).all():
                raise SystemExit(f"o3_timeint calendar {cal} date {date.tolist()}: ierr {ierr.value}")
            o3s.append(o3), ws.append(w), ms.append(m)
        arrs.update({f"cal{cal}_date": dates, f"out_cal{cal}_o3_time_int": np.ascontiguousarray(np.stack(o3s)),
                     f"out_cal{cal}_weights": np.stack(ws), f"out_cal{cal}_month": np.stack(ms)})
    lib.oracle_set_calendar(I(1))
    np.savez_compressed(outdir / "timeint.npz", **arrs)
    print(f"family timeint: {sum(len(d) for d in ti['dates'].values())} dates over {len(ti['dates'])} calendars")
    print(f"RESULT fixtures 8 families written to {outdir}")


def tables_mode(lib_path, extracted, committed):
    """Every table value: compiled ICON == text extraction == committed package file."""
    lib = load(lib_path)
    comp = dict(rghg7=F(np.full((64, 91, 12), np.nan)), rghg7_macc=F(np.full((64, 91, 12), np.nan)),
                zrefp=F(np.full(91, np.nan)), zmday=F(np.full(12, np.nan)), zytime=F(np.full(12, np.nan)))
    lib.oracle_tables(*(ptr(comp[k]) for k in TABLES))
    ext = np.load(extracted)
    bad = [k for k in TABLES if comp[k].shape != ext[k].shape
           or np.ascontiguousarray(comp[k]).tobytes() != np.ascontiguousarray(ext[k]).tobytes()]
    n = sum(comp[k].size for k in TABLES)
    print(f"RESULT tables compiled vs extracted: {'BITWISE' if not bad else f'DIFFER {bad}'} ({n} values)")
    ok = not bad
    if not pathlib.Path(committed).exists():
        print(f"RESULT tables committed file MISSING: {committed}")
        return False
    com = np.load(committed)
    bad = [k for k in TABLES if k not in com.files or com[k].dtype != np.float64 or com[k].shape != ext[k].shape
           or np.ascontiguousarray(com[k]).tobytes() != np.ascontiguousarray(ext[k]).tobytes()]
    bad += [k for k in com.files if k not in TABLES]
    side = [pathlib.Path(p).with_suffix(".json") for p in (extracted, committed)]
    if not side[1].exists() or side[0].read_bytes() != side[1].read_bytes():
        bad.append("json sidecar")
    print(f"RESULT tables committed vs extracted: {'BITWISE' if not bad else f'DIFFER {bad}'} (5 arrays + sidecar)")
    return ok and not bad


def compare_mode(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    bad = 0
    files = sorted(a.glob("*.npz"))
    if not files or [f.name for f in files] != sorted(f.name for f in b.glob("*.npz")):
        print(f"RESULT compare FAILED: files {[f.name for f in files]} vs {sorted(f.name for f in b.glob('*.npz'))}")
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
            elif za[k].tobytes() != zb[k].tobytes():
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    print(f"RESULT compare {'BITWISE' if bad == 0 else f'{bad} arrays differ'} ({len(files)} files)")
    return bad == 0


def digest_mode(d):
    """One reproducible sha256 per fixture file (the .npz bytes themselves carry zip time stamps)."""
    for f in sorted(pathlib.Path(d).glob("*.npz")):
        z, h, nbytes = np.load(f), hashlib.sha256(), 0
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(f"{k} {a.dtype.str} {a.shape}".encode())
            h.update(a.tobytes())
            nbytes += a.nbytes
        print(f"fixture {f.name} arrays {len(z.files)} bytes {nbytes} file_bytes {f.stat().st_size} content_sha256 {h.hexdigest()}")


def probe_mode(lib_path, guard_path):
    """Positive control of the guard build (vote V6): a surface at or above 110000 Pa makes ICON
    read the unassigned zviozo; the guard build (-finit-real=snan) must show it as NaN and must
    agree bitwise with the plain build everywhere else."""
    fx = fixtures.gems_probe()
    res = []
    for path in (lib_path, guard_path):
        lib = load(path)
        name, d, irad, itune, icpl, scm = fx["cases"][0]
        it, fac, shape, maxinc = tune(lib, irad, itune, fx["vct_a"], fx["lat"])
        o3, nfin = gems(lib, fx, fixtures.DATES[d], irad, it, icpl, scm, fac, shape, maxinc)
        if nfin != 0:
            raise SystemExit(f"probe: finish count {nfin}")
        res.append(o3)
    plain, guard = res
    nan = np.isnan(guard)
    ok = (np.isfinite(plain[0]).all() and np.isfinite(guard[~nan]).all()
          and plain[~nan].tobytes() == guard[~nan].tobytes())
    for c, what in ((1, "above"), (2, "exactly at")):
        low = fx["pres_ifc"][c, 1:] >= 110000.0
        # NaN in exactly the undefined layers, and only because of the guard flags: the plain build
        # must return its (arbitrary) numbers there, not NaN
        ok = ok and bool(low.any()) and np.array_equal(nan[c], low) and not np.isnan(plain[c][low]).any()
        print(f"probe column {c} (surface {what} 110000 Pa): layers with lower interface >= 110000 Pa "
              f"{np.flatnonzero(low).tolist()}, guard build NaN in layers {np.flatnonzero(nan[c]).tolist()} "
              f"(0-based), plain build there {plain[c][nan[c]].tolist()}")
    print(f"RESULT probe guard build {'VALIDATED' if ok else 'NOT VALIDATED'}: ordinary column finite and "
          f"bitwise equal in both builds = {bool(np.isfinite(guard[0]).all()) and plain[0].tobytes() == guard[0].tobytes()}")
    return ok


def coverage_mode(gcov_util, gcov_tune, out):
    """Unexecuted lines and never-taken branches of the ported routines, from gcov -b -c.
    Fails when a gcov file is missing or shows no executed line for a routine."""
    rows, summary, ok = [], [], True
    for path, ranges in ((gcov_util, PORTED), (gcov_tune, {"tune_ozone (mo_atm_phy_nwp_config.f90:588-699)": (1, 10**9)})):
        cur, lines = None, {}
        if not pathlib.Path(path).exists():
            summary.append(f"MISSING gcov file {path}")
            ok = False
            continue
        for raw in pathlib.Path(path).read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)$", raw)
            if m:
                cur = int(m.group(2))
                lines[cur] = [m.group(1).strip(), m.group(3), []]
            elif raw.startswith("branch") and cur:
                lines[cur][2].append(raw.strip())
        for name, (a, b) in ranges.items():
            sel = {n: v for n, v in lines.items() if a <= n <= b and v[0] != "-"}
            miss = [n for n, v in sel.items() if v[0] in ("#####", "=====")]
            br = [(n, [i for i, x in enumerate(v[2]) if "never executed" in x or re.search(r"taken 0\b", x)],
                   len(v[2])) for n, v in sel.items() if v[2]]          # (line, never-taken outcomes, outcomes)
            nbr, nmiss = sum(t for _, _, t in br), sum(len(u) for _, u, _ in br)
            ok = ok and len(sel) > len(miss) and nbr > nmiss
            summary.append(f"{name}: {len(sel) - len(miss)} of {len(sel)} executable lines executed; "
                           f"{nbr - nmiss} of {nbr} branch outcomes taken")
            rows += [f"UNEXECUTED {name}:{n}: {sel[n][1].strip()}" for n in miss]
            rows += [f"BRANCH {name}:{n}: outcomes {u} of {t} never taken: {sel[n][1].strip()}"
                     for n, u, t in br if u and n not in miss]
    pathlib.Path(out).write_text("\n".join(summary + rows) + "\n")
    print("\n".join(summary))
    print(f"RESULT coverage: {sum(r.startswith('UNEXECUTED') for r in rows)} unexecuted lines, "
          f"{sum(r.startswith('BRANCH') for r in rows)} executed lines with a branch outcome never taken -> {out}")
    return ok


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fixtures":
        fixtures_mode(*args)
    elif mode == "digest":
        digest_mode(*args)
    elif mode in ("tables", "compare", "probe", "coverage"):
        sys.exit(0 if {"tables": tables_mode, "compare": compare_mode, "probe": probe_mode,
                       "coverage": coverage_mode}[mode](*args) else 1)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
