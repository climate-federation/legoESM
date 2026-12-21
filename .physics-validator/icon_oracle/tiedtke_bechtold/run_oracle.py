"""ICON Tiedtke-Bechtold compiled-oracle harness (compute node only, via
scripts/cluster/icon_physics/build_run_tb_oracle.sbatch).

  fixtures LIB OUT_DIR   every arm (fixtures.ARMS): oracle state (constants, phy_params),
                         the mo_cufunctions functions on a T grid, SATUR (kflag 1) and
                         CUADJTQ (KCALL 1, 2, 3 at every level, flag all-true and alternating)
                         on every fixture set, and CUMASTRN on every set (l_lpi/l_lfd off,
                         ltkecon_cmp on).  Banks OUT_DIR/<arm>_thermo.npz, <arm>_<set>.npz.
  compare DIR_A DIR_B    bitwise comparison of every banked array.
  trace LIB FIX OUT      instrumented library (instrument.py): rerun CUMASTRN on every arm/set,
                         assert its outputs equal the banked FIX ones bitwise (the dumps are
                         write-only), bank the stage dumps as OUT/<arm>_<set>_trace.npz
                         (keys '<routine>_<n>_<pre|post>.<argument>').
  extra LIB FIX OUT       (votes G3a/G3b) per arm and set: <arm>_<set>_RND.npz = CUMASTRN with
                         every harness-OUT array started from random values (floats N(0,1),
                         integers = the FIX outputs); <arm>_<set>_ALONE.npz = each column run
                         alone (KLON = 1), inputs as FIX; <arm>_<set>_LLO3.npz = blocks
                         [deep column, cooled column] (lowest 3 levels cooled by 2..10 K)
                         whose cooled column differs alone vs in block, with its alone result.
  trace-alone ILIB FIX TRACE OUT  instrumented library, every column alone: per column, whether
                         CUASCN's post-call PTU/PQU/PLU differ from the in-block trace (output
                         equality of the call; the LLO3 gate itself is not instrumented) and
                         whether CUMASTRN's outputs
                         still equal the in-block ones; banks OUT/llo3_alone_paths.npz.
  fuzz LIB OUT            (vote H2) per arm/set 3 draws, seed fixed: T + N(0, 1 K),
                         q * exp(N(0, 0.1)), u, v + N(0, 2 m/s); banks <arm>_<set>_FUZZ<i>.npz.
  lightning LIB BANK OUT  (votes C1–C5) opt-in CUMASTRN, direct lightning and FOE* banks.
Verdict lines start with 'RESULT'.  Bitwise = identical bytes.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixtures as fx  # noqa: E402
import oracle as orc  # noqa: E402


def thermo(o, sets):
    out = {f"foe_{k}": v for k, v in o.foe(fx.thermo_temperatures()).items()}
    out["foe_t"] = fx.thermo_temperatures()
    for s, d in sets.items():
        out[f"satur_{s}"] = o.satur(d["pap"], d["pten"], d["pqen"], ktdia=1, kflag=1)
        n, nlev = d["pten"].shape
        # parcel-like inputs: environment T, q scaled to sub/supersaturation per column
        scale = np.linspace(0.6, 1.4, n)[:, None]
        q = d["pqen"] * scale + 1e-4 * (scale > 1.0)
        for kcall in (1, 2, 3):
            for fl_name, fl in (("all", np.ones(n, np.int32)), ("alt", (np.arange(n) % 2).astype(np.int32))):
                if kcall == 3 and fl_name == "alt":
                    continue               # KCALL 3 has no flag
                T2, Q2 = np.zeros((n, nlev)), np.zeros((n, nlev))
                for kk in range(1, nlev + 1):
                    t, qq = o.cuadjtq(kk, kcall, d["pap"][:, kk - 1], d["pten"], q, fl)
                    T2[:, kk - 1], Q2[:, kk - 1] = t[:, kk - 1], qq[:, kk - 1]
                    other = np.ones(nlev, bool); other[kk - 1] = False
                    assert np.array_equal(t[:, other], d["pten"][:, other]), "cuadjtq touched another level"
                out[f"adj{kcall}_{fl_name}_{s}_t"], out[f"adj{kcall}_{fl_name}_{s}_q"] = T2, Q2
                out[f"adj_qin_{s}"] = q
    return out


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    sets = {s: fx.build(s) for s in (*fx.SETS, *fx.MOUNTAIN_SETS)}
    lego = fx.lego_consts()
    for arm, (mode, rsltn) in fx.ARMS.items():
        for s, d in sets.items():
            st = o.init(mode, rsltn, d["pmean"], lego if mode == 2 else None)
            pqsen = o.satur(d["pap"], d["pten"], d["pqen"], ktdia=d["ktdia"], kflag=1)
            stage = o.cuinin_cubasen(d, pqsen)
            before, res = o.cumastrn(d, fx.PTSPHY)
            np.savez(out_dir / f"{arm}_{s}.npz", state=json.dumps(st), ptsphy=fx.PTSPHY, rsltn=rsltn,
                     mode=mode, **{f"in_{k}": v for k, v in before.items()},
                     **{f"in_{k}": d[k] for k in ("ktdia", "pmean")},
                     **{f"out_{k}": v for k, v in res.items()},
                     pqsen=pqsen, **{f"cb_{k}": v for k, v in stage.items()})
            print(f"{arm} {s}: ldcum={res['ildcum'].tolist()} ktype={res['ktype'].tolist()} "
                  f"kcon=({st['kcon1']},{st['kcon2']}) tau={st['tau']:.4g}")
        o.init(mode, rsltn, sets["L137"]["pmean"], lego if mode == 2 else None)
        np.savez(out_dir / f"{arm}_thermo.npz", **thermo(o, {s: sets[s] for s in fx.SETS}))
    print(f"RESULT fixtures banked: {len(list(out_dir.glob('*.npz')))} files in {out_dir}")


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def cmd_compare(a_dir, b_dir):
    n = bad = 0
    files = sorted(p.name for p in a_dir.glob("*.npz"))
    assert files and files == sorted(p.name for p in b_dir.glob("*.npz")), "file sets differ"
    for f in files:
        A, B = np.load(a_dir / f), np.load(b_dir / f)
        assert sorted(A.files) == sorted(B.files), f
        for k in A.files:
            n += 1
            if not same(A[k], B[k]):
                bad += 1
                print(f"DIFF {f}:{k}")
    print(f"RESULT compare {a_dir.name} vs {b_dir.name}: {n - bad}/{n} arrays bitwise")
    return bad == 0


_DT = {"f8": np.float64, "i4": np.int32, "b4": np.int32}


def read_dumps(d):
    out = {}
    for ln in (d / "index.txt").read_text().splitlines():
        stage, nm, typ, *shp = ln.split()
        a = np.fromfile(d / f"{stage}__{nm}.bin", dtype=_DT[typ])
        out[f"{stage}.{nm}"] = a.reshape([int(x) for x in shp], order="F") if shp else a[0]
    return out


def cmd_trace(lib, fix_dir, out_dir):
    import shutil
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    sets = {s: fx.build(s) for s in fx.SETS}
    lego = fx.lego_consts()
    n = bad = 0
    for arm, (mode, rsltn) in fx.ARMS.items():
        for s, d in sets.items():
            o.init(mode, rsltn, d["pmean"], lego if mode == 2 else None)
            dd = out_dir / f"dump_{arm}_{s}"
            shutil.rmtree(dd, ignore_errors=True)
            dd.mkdir()
            o.set_dump(dd)
            _, res = o.cumastrn(d, fx.PTSPHY)
            o.set_dump("")
            ref = np.load(fix_dir / f"{arm}_{s}.npz")
            for k, v in res.items():
                n += 1
                if not same(v, ref[f"out_{k}"]):
                    bad += 1
                    print(f"DIFF {arm}_{s}:{k}")
            tr = read_dumps(dd)
            np.savez_compressed(out_dir / f"{arm}_{s}_trace.npz", **tr)
            shutil.rmtree(dd)
            print(f"{arm} {s}: {len(tr)} dumped arrays")
    print(f"RESULT trace control: instrumented CUMASTRN outputs {n - bad}/{n} bitwise vs {fix_dir}")
    return bad == 0


def _cols(d, idx):
    n = d["pten"].shape[0]
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n else v)
            for k, v in d.items()}


def _bank(path, st, d, before, res, rsltn, mode, **extra):
    np.savez(path, state=json.dumps(st), ptsphy=fx.PTSPHY, rsltn=rsltn, mode=mode,
             **{f"in_{k}": v for k, v in before.items()},
             **{f"in_{k}": d[k] for k in ("ktdia", "pmean")},
             **{f"out_{k}": v for k, v in res.items()}, **extra)


# INTENT(OUT) the Fortran leaves undefined at the default (stochastic convection off);
# one list for the oracle controls and port/compare_port.py (vote F5)
UNDEFINED = ("mf_bulk", "mf_perturb", "mf_num")


def _differs(a, b):
    return [k for k in a if k not in UNDEFINED and not same(a[k], b[k])]


def cmd_extra(lib, fix_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    sets = {s: fx.build(s) for s in fx.SETS}
    lego = fx.lego_consts()
    rng = np.random.default_rng(20261216)
    ints = {n for n, k, _, it in orc.CU_ARGS if it == "out" and k == "i"}
    for arm, (mode, rsltn) in fx.ARMS.items():
        for s, d in sets.items():
            st = o.init(mode, rsltn, d["pmean"], lego if mode == 2 else None)
            ref = np.load(fix_dir / f"{arm}_{s}.npz")
            # G3a: random start values
            init = {n: (ref[f"out_{n}"] if n in ints else rng.standard_normal(ref[f"out_{n}"].shape))
                    for n, _, _, it in orc.CU_ARGS if it == "out"}
            before, res = o.cumastrn(d, fx.PTSPHY, init=init)
            _bank(out_dir / f"{arm}_{s}_RND.npz", st, d, before, res, rsltn, mode)
            # G3b: every column alone
            n = d["pten"].shape[0]
            alone = [o.cumastrn(_cols(d, [c]), fx.PTSPHY)[1] for c in range(n)]
            res = {k: np.concatenate([a[k] for a in alone]) for k in alone[0]}
            blk = {k: ref[f"out_{k}"] for k in res}
            diff = sorted({c for c in range(n) if _differs({k: v[c] for k, v in res.items()},
                                                          {k: v[c] for k, v in blk.items()})})
            before = {k[3:]: ref[k] for k in ref.files if k.startswith("in_") and k[3:] not in ("ktdia", "pmean")}
            _bank(out_dir / f"{arm}_{s}_ALONE.npz", st, d, before, res, rsltn, mode)
            # G3b: cooled columns next to a deep one
            deep = [c for c in range(n) if ref["out_ktype"][c] == 1]
            cases = []
            for c in range(n):
                if not deep or c in deep or len(cases) >= 4:
                    continue
                for dt in (2.0, 4.0, 6.0, 8.0, 10.0):
                    e = _cols(d, [deep[0], c])
                    e["pten"] = e["pten"].copy()
                    e["pten"][1, -3:] -= dt
                    b2, r2 = o.cumastrn(e, fx.PTSPHY)
                    _, r1 = o.cumastrn(_cols(e, [1]), fx.PTSPHY)
                    if _differs({k: v[1:] for k, v in r2.items()}, r1):
                        cases.append((c, dt, e, b2, r2, r1))
                        break
            for i, (c, dt, e, b2, r2, r1) in enumerate(cases):
                _bank(out_dir / f"{arm}_{s}_LLO3_{i}.npz", st, e, b2, r2, rsltn, mode,
                      cooled_col=c, cooling_K=dt, deep_col=deep[0],
                      **{f"alone_{k}": v for k, v in r1.items()})
            print(f"{arm} {s}: alone-vs-block differing columns {diff}; deep {deep[:1]}; "
                  f"LLO3 cases (col, K) {[(c, dt) for c, dt, *_ in cases]}")
    print(f"RESULT extra fixtures banked: {len(list(out_dir.glob('*.npz')))} files in {out_dir}")


def cmd_trace_alone(lib, fix_dir, tr_dir, out_dir):
    import shutil
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    sets = {s: fx.build(s) for s in fx.SETS}
    lego = fx.lego_consts()
    bank, n_int, n_out = {}, 0, 0
    for arm, (mode, rsltn) in fx.ARMS.items():
        for s, d in sets.items():
            o.init(mode, rsltn, d["pmean"], lego if mode == 2 else None)
            ref, tr = np.load(fix_dir / f"{arm}_{s}.npz"), np.load(tr_dir / f"{arm}_{s}_trace.npz")
            n = d["pten"].shape[0]
            internal, outdiff = np.zeros(n, bool), np.zeros(n, bool)
            for c in range(n):
                dd = out_dir / "dump"
                shutil.rmtree(dd, ignore_errors=True)
                dd.mkdir()
                o.set_dump(dd)
                _, res = o.cumastrn(_cols(d, [c]), fx.PTSPHY)
                o.set_dump("")
                t1 = read_dumps(dd)
                internal[c] = any(not same(t1[f"cuascn_1_post.{k}"][0], tr[f"cuascn_1_post.{k}"][c])
                                  for k in ("ptu", "pqu", "plu"))
                outdiff[c] = any(not same(v[0], ref[f"out_{k}"][c]) for k, v in res.items()
                                 if k not in UNDEFINED)
            shutil.rmtree(out_dir / "dump", ignore_errors=True)
            bank[f"{arm}_{s}_internal"], bank[f"{arm}_{s}_outdiff"] = internal, outdiff
            n_int += int(internal.sum())
            n_out += int(outdiff.sum())
            print(f"{arm} {s}: CUASCN PTU/PQU/PLU alone != in block in columns "
                  f"{np.flatnonzero(internal).tolist()}; CUMASTRN outputs differ in "
                  f"{np.flatnonzero(outdiff).tolist()}")
    np.savez(out_dir / "llo3_alone_paths.npz", **bank)
    print(f"RESULT trace-alone: {n_int} columns whose post-CUASCN PTU/PQU/PLU differ alone vs in block "
          "(output equality of the call, the LLO3 gate itself is not instrumented); "
          f"{n_out} columns' CUMASTRN outputs differ alone vs in block")


def cmd_fuzz(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    sets = {s: fx.build(s) for s in fx.SETS}
    lego = fx.lego_consts()
    rng = np.random.default_rng(20261217)
    for arm, (mode, rsltn) in fx.ARMS.items():
        for s, d0 in sets.items():
            st = o.init(mode, rsltn, d0["pmean"], lego if mode == 2 else None)
            for i in range(3):
                d = dict(d0)
                d["pten"] = d0["pten"] + rng.normal(0.0, 1.0, d0["pten"].shape)
                d["pqen"] = d0["pqen"] * np.exp(rng.normal(0.0, 0.1, d0["pqen"].shape))
                d["puen"] = d0["puen"] + rng.normal(0.0, 2.0, d0["puen"].shape)
                d["pven"] = d0["pven"] + rng.normal(0.0, 2.0, d0["pven"].shape)
                before, res = o.cumastrn(d, fx.PTSPHY)
                _bank(out_dir / f"{arm}_{s}_FUZZ{i}.npz", st, d, before, res, rsltn, mode)
                print(f"{arm} {s} FUZZ{i}: ldcum={res['ildcum'].tolist()} ktype={res['ktype'].tolist()}")
    print(f"RESULT fuzz fixtures banked: {len(list(out_dir.glob('*FUZZ*.npz')))} files in {out_dir}")


def lightning_cases(bank):
    """Use the existing in-block, single-column, random-start and fuzz inputs."""
    for folder in ("fixtures", "extra"):
        for path in sorted((bank / folder).glob("[NL][0-9][0-9]_*.npz")):
            if not path.stem.endswith("_thermo"):
                yield path


def _lightning_edges(th):
    """Direct branch and tie cases in addition to the in-situ trace columns."""
    n = 20
    # The first 12 columns supply the synthetic part of the R4 calibration.
    # Include strict pressure ties, both high-terrain overrides and a missing mid band.
    pap = np.tile([48000., 50000., 57000., 70000., 80000., 95000.], (n, 1))
    pap[1, -2:] = [72500., 80000.]
    pap[2] = [10000., 20000., 30000., 40000., 45000., 50000.]
    pap[3] = [10000., 20000., 30000., 40000., 45000., 49000.]
    pap[4] = [10000., 20000., 30000., 40000., 75000., 95000.]
    pap[5, -1] = 80000. - 0.125
    pap[6, 1] += 0.125
    pap[7, 3] -= 0.125
    pap[8, 4] += 0.125
    # Post-calibration probes land inside the default surface overrides.
    pap[18, -2:] = [79999.9, 80000.000125]
    pap[19] = [10000., 20000., 30000., 40000., 49999., 50001.]
    paph = np.column_stack((pap[:, 0] - 1000., 0.5 * (pap[:, :-1] + pap[:, 1:]),
                            pap[:, -1] + 1000.))
    ztu = np.tile([248.15, 253.15, 261., 269., 273.15, 274.], (n, 1))
    zten = np.tile([245., 256., 264., 272., 281., 291.], (n, 1))
    zgeoh = np.tile(th["rg"] * np.array([12000., 9000., 7000., 4000., 1800., 1000., 0.]), (n, 1))
    zgeoh[1, 4] = 1790. * th["rg"]
    zgeoh[2, 4] = 1810. * th["rg"]
    zgeoh[3, 4] = 1799. * th["rg"]
    zmflxs = np.tile([0., 1.e-5, 5.e-4, 1.e-3, 1.e-3, 1.e-3, 1.e-3], (n, 1))
    zmflxs[4, :] = 0.
    # Small positive snow in the SQRT bands for snow, ice and mixed condensate.
    zmflxs[15:18, 3] = [6.e-7, 2.e-9, 3.e-7]
    zlu = np.full_like(ztu, 8.e-4)
    zlu[17, 3] = 1.e-6
    # Probe both sides of the fitted-power and MIN joins after calibration.
    fit_crossing = (15.52337 / .04240491) ** (1. / (1.709239 - .3845962))
    return dict(
        ktype=np.array([1] * 10 + [2, 0] + [1] * 8, dtype=np.int32),
        kcbot=np.array([5] * 9 + [0, 5, 0] + [5] * 8, dtype=np.int32),
        land=np.arange(n, dtype=np.int32) % 2,
        ztu=ztu, zten=zten, pap=pap, paph=paph, zgeoh=zgeoh,
        zdgeoh=zgeoh[:, :-1] - zgeoh[:, 1:],
        zqen=np.tile([.001, .0015, .002, .003, .005, .01], (n, 1)),
        zlu=zlu, zmflxs=zmflxs, zkineu=np.full_like(ztu, 10.),
        zcape=np.array([600., 800., 900., 700., 1., 0., -2., .1, 500., 500., 500., 0.,
                       .00025, 600., 600., 600., 600., 600., 600., 600.]),
        lpi=np.array([0., 86.15723, 86., 86.2, 100., 1.e-4, 1., 15., 20., 30., 40., 50.,
                      20., 2.5e-7, fit_crossing - 2.e-7, 20., 20., 20., 20., 20.]),
    )


def cmd_lightning(lib, bank, out):
    """Re-run CUMASTRN with diagnostics, check the off bank, and store only new outputs."""
    from legoesm import constants

    out.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    e2e, direct, foe = {}, {}, {}
    names = ("lpi", "mlpi", "koi", "lfd")
    old_count = 0
    reach = {key: [0, 0] for key in ("lpi", "lfd")}
    for path in lightning_cases(bank):
        label = path.stem
        with np.load(path) as base:
            mode, rsltn, dt = int(base["mode"]), float(base["rsltn"]), float(base["ptsphy"])
            d = {key[3:]: base[key] for key in base.files if key.startswith("in_")}
            d["ktdia"] = int(d["ktdia"])
            o.init(mode, rsltn, d["pmean"], fx.lego_consts() if mode == 2 else None)
            if label.endswith("_ALONE"):
                columns = [o.cumastrn(_cols(d, [c]), dt, l_lpi=True, l_lfd=True)[1]
                           for c in range(len(d["pten"]))]
                result = {key: np.concatenate([c[key] for c in columns]) for key in columns[0]}
            else:
                result = o.cumastrn(d, dt, l_lpi=True, l_lfd=True)[1]
            for key in result.keys() - set(names) - set(UNDEFINED):
                assert same(result[key], base[f"out_{key}"]), (label, key)
                old_count += 1
            for key in names:
                assert np.all(np.isfinite(result[key])), (label, key)
                if key != "koi":
                    assert np.all(result[key] >= 0.0), (label, key)
                e2e[f"{label}.{key}"] = result[key]
            for key, below in (("lpi", 20.), ("lfd", 25.)):
                t = result["ptu"]
                deep = result["ktype"] == 1
                window = (t >= constants.T_freeze - below) & (t <= constants.T_freeze)
                reach[key][0] += int(np.count_nonzero(deep & np.any(window, axis=1)))
                reach[key][1] += int(np.count_nonzero(result[key]))
            trace = bank / "trace" / f"{label}_trace.npz"
            if trace.is_file():
                with np.load(trace) as tr:
                    inputs = dict(
                        ktype=result["ktype"], ztu=result["ptu"], zlu=result["plu"],
                        zkineu=tr["cuascn_1_post.zkineu"], zmflxs=result["pmflxs"],
                        zten=result["pten"], pap=d["pap"], zdgeoh=d["zdgeoh"], land=d["ildland"],
                        zqen=result["pqen"], paph=d["paph"], kcbot=result["kcbot"],
                        zcape=result["pcape"], zgeoh=d["pgeoh"], lpi=result["lpi"],
                    )
                for stage in orc.LIGHTNING_ARGS:
                    for key, value in o.lightning(stage, inputs).items():
                        assert same(value, result[key]), (label, stage, key)
                        direct[f"{label}.out_{key}"] = value
                direct.update({f"{label}.in_{key}": value for key, value in inputs.items()})
    for arm, (mode, rsltn) in fx.ARMS.items():
        with np.load(bank / "fixtures" / f"{arm}_L32.npz") as case:
            st = o.init(mode, rsltn, case["in_pmean"], fx.lego_consts() if mode == 2 else None)
        full_grid = fx.thermo_temperatures()
        # Bank every kelvin, all 24 float-neighbour switch samples, and R5 interiors.
        t = np.unique(np.r_[full_grid[::100], full_grid[-24:],
                            st["rtt"] + np.array([-.01, -.004, 0., .004, .01]), st["rtwat"] - .004])
        foe[f"{arm}.t"] = t
        foe.update({f"{arm}.{key}": value for key, value in o.foe_v(t).items()})
        inputs = _lightning_edges(st)
        label = f"{arm}_EDGES"
        direct.update({f"{label}.in_{key}": v for key, v in inputs.items()})
        for stage in orc.LIGHTNING_ARGS:
            direct.update({f"{label}.out_{key}": v for key, v in o.lightning(stage, inputs).items()})

    np.savez_compressed(out / "lightning_e2e.npz", **e2e)
    np.savez_compressed(out / "lightning_direct.npz", **direct)
    np.savez_compressed(out / "foe_v.npz", **foe)
    assert all(nonzero and reached for reached, nonzero in reach.values()), reach
    print(f"RESULT enabled/disabled Fortran controls: {old_count}/{old_count} other arrays bitwise")
    print(f"RESULT banked {len(e2e) // len(names)} CUMASTRN sets; deep columns in window / nonzero: {reach}")
    print(f"RESULT direct bank: {len(direct) // (len(inputs) + len(names))} sets; FOE vector bank: {len(fx.ARMS)} arms")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "fixtures":
        cmd_fixtures(Path(args[0]), Path(args[1]))
    elif cmd == "compare":
        sys.exit(0 if cmd_compare(Path(args[0]), Path(args[1])) else 1)
    elif cmd == "trace":
        sys.exit(0 if cmd_trace(Path(args[0]), Path(args[1]), Path(args[2])) else 1)
    elif cmd == "trace-alone":
        cmd_trace_alone(Path(args[0]), Path(args[1]), Path(args[2]), Path(args[3]))
    elif cmd == "fuzz":
        cmd_fuzz(Path(args[0]), Path(args[1]))
    elif cmd == "lightning":
        cmd_lightning(Path(args[0]), Path(args[1]), Path(args[2]))
    elif cmd == "extra":
        cmd_extra(Path(args[0]), Path(args[1]), Path(args[2]))
    else:
        raise SystemExit(f"unknown subcommand {cmd}")
