"""ICON effective-radius compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_reff_oracle.sbatch).

  fixtures LIB OUT_DIR   run every variant (fixtures.py), bank inputs before and
                         outputs after each call in OUT_DIR/<name>.npz + meta.json
  compare DIR_A DIR_B    bitwise comparison of every banked output of two runs

Verdict lines start with RESULT.  Bitwise = identical bytes."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as fx  # noqa: E402
import oracle as orc  # noqa: E402


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def _save(out_dir, name, before, out):
    np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in before.items()},
                        **{f"out_{k}": v for k, v in out.items()})


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    meta, bad, wrong_rc = {}, [], []
    a = fx.base_arrays()
    for name, igscp, q, qtot, n3, n2, opt, rng in fx.REFF_VARIANTS:
        o.init(igscp, orc.GRAUPEL_INIT)
        before, out = o.reff(fx.reff_inputs(a, q, qtot, n3, n2), dict(opt, has_qtot=qtot is not None,
                             has_ncn3d=n3 is not None, has_ncn2d=n2), rng)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="reff", igscp=igscp, q=q, qtot=qtot, ncn3d=n3, ncn2d=n2, opt=opt,
                          rng=rng, rc=out["rc"].tolist())
        ok = bool(out["rc"].all())
        if ok == name.startswith("e_"):
            wrong_rc.append(f"{name} rc={out['rc'].tolist()}")
        if ok and not all(np.isfinite(out[k]).all() for k in ("mask", "ncn", "reff", "coef")):
            bad.append(name)
    for name, r in fx.COMBINE_VARIANTS:
        before, out = o.combine(fx.combine_arrays(), r)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="combine", rng=r)
        if not all(np.isfinite(v).all() for v in out.values()):
            bad.append(name)
    for name, reff_max, r in fx.SETMAX_VARIANTS:
        before, out = o.set_max(fx.setmax_arrays(), r, reff_max)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="set_max", rng=r, reff_max=reff_max)
        if not all(np.isfinite(v).all() for v in out.values()):
            bad.append(name)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"RESULT fixtures {out_dir}: {len(meta)} calls banked; non-finite outputs in: {bad or 'none'};"
          f" unexpected return codes: {wrong_rc or 'none'}")
    return 1 if (bad or wrong_rc) else 0


def cmd_compare(a, b):
    bad, n, diff = 0, 0, []
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not na or na != nb:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or empty")
        return 1
    for fa in sorted(a.glob("*.npz")):
        za, zb = np.load(fa), np.load(b / fa.name)
        ka = {k for k in za.files if k.startswith("out_")}
        if ka != {k for k in zb.files if k.startswith("out_")} or not ka:
            print(f"  {fa.stem}: output key sets differ or empty")
            n, bad = n + 1, bad + 1
            continue
        for k in sorted(ka):
            n += 1
            if not same(za[k], zb[k]):
                bad += 1
                d = np.abs(za[k].astype(float) - zb[k].astype(float))
                diff.append(f"{fa.stem}:{k}")
                print(f"  {fa.stem} {k}: NOT bitwise (max abs diff {np.nanmax(d):.3e}, {int((d != 0).sum())} cells)")
    print(f"RESULT compare {a.name} vs {b.name}: {n - bad}/{n} output arrays bitwise equal")
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures"); s.add_argument("lib"); s.add_argument("out_dir")
    s = sp.add_parser("compare"); s.add_argument("a"); s.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, Path(a.out_dir))
    return cmd_compare(Path(a.a), Path(a.b))


if __name__ == "__main__":
    sys.exit(main())
