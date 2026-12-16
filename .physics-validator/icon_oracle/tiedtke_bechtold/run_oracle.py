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
    sets = {s: fx.build(s) for s in fx.SETS}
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
        np.savez(out_dir / f"{arm}_thermo.npz", **thermo(o, sets))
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


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "fixtures":
        cmd_fixtures(Path(args[0]), Path(args[1]))
    elif cmd == "compare":
        sys.exit(0 if cmd_compare(Path(args[0]), Path(args[1])) else 1)
    elif cmd == "trace":
        sys.exit(0 if cmd_trace(Path(args[0]), Path(args[1]), Path(args[2])) else 1)
    else:
        raise SystemExit(f"unknown subcommand {cmd}")
