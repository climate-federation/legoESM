"""ICON cloud-cover compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_cloud_cover_oracle.sbatch).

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
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig  # noqa: E402


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


def _save(out_dir, name, before, out):
    np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in before.items()},
                        **{f"out_{k}": v for k, v in out.items()})


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = orc.Oracle(lib)
    meta = {}
    ka = fx.koe_arrays()
    for name, over, call in fx.KOE_VARIANTS:
        cfg = IconCloudCoverConfig()._replace(**over)
        opts = dict(fx.KOE_BASE_OPTS, **call)
        before, out = o.koe(ka, cfg, opts, fx.KOE_REINIT_VALUES)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="koe", config=over, opts=opts, reinit_values=list(fx.KOE_REINIT_VALUES))
    ca = fx.cosmo_arrays()
    for name, call in fx.COSMO_VARIANTS:
        opts = dict(fx.COSMO_BASE_OPTS, **call)
        before, out = o.cover_cosmo(ca, opts)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="cosmo", opts=opts)
    b = fx.base_columns(2)
    n, L = b["qc"].shape
    sa = dict(qv=b["qv"], qc=b["qc"], qi=b["qi"], cc_tot=np.full((n, L), -1.0),
              qv_tot=np.full((n, L), -2.0), qc_tot=np.full((n, L), -3.0), qi_tot=np.full((n, L), -4.0))
    zcldlim = IconCloudCoverConfig().zcldlim
    for name, opts in fx.SIMPLE_VARIANTS:
        before, out = o.simple(sa, opts, zcldlim)
        _save(out_dir, name, before, out)
        meta[name] = dict(kind="simple", opts=opts, zcldlim=zcldlim)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    bad = []
    for nm in meta:
        z = np.load(out_dir / f"{nm}.npz")
        if any(not np.isfinite(z[k]).all() for k in z.files if k.startswith("out_")):
            bad.append(nm)
    print(f"RESULT fixtures {out_dir}: {len(meta)} calls banked; non-finite outputs in: {bad or 'none'}")
    return 1 if bad else 0


def cmd_compare(a, b):
    bad, n = 0, 0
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
                print(f"  {fa.stem} {k}: NOT bitwise")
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
