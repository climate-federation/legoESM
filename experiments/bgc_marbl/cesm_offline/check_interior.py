"""Interior oxygen and nitrate of one model year against the atlas, by latitude band and depth layer.

    JAXOFF_FULLDEPTH=1 /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/check_interior.py full4 2014

Uses the same volume-weighted means and tolerances as the interior targets of the ensemble
calibration (ensemble.py), so the last column is each target's distance from the atlas in sigma.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from jax_offline import build, ensemble as E  # noqa: E402


def main():
    tag, year = (sys.argv + ["full4", "2014"])[1:3]
    build.setup_paths(verbose=False)
    w = build.World(res=1.0, nz=None, verbose=False)
    g = w.g
    geo = (np.asarray(g.zc, float), np.asarray(g.dz, float), np.asarray(w.masks["wet3"], bool), np.asarray(w.area, float),
           np.asarray(g.lat_c, float))
    path = os.path.join(build.OUT, f"jaxglobal_cesm2_1deg_{tag}_{year}.npz")
    z = np.load(path)
    print(f"\n{path}\n{'quantity, layer, band':<52s}{'atlas':>9s}{'model':>9s}{'sigma':>8s}{'(m-o)/s':>9s}")
    total = 0.0
    for t, (frac, floor) in E.INTERIOR.items():
        obs, mod = E.interior_means(np.asarray(w.woa[t], float), *geo), E.interior_means(np.asarray(z[f"{t}_3d"], float), *geo)
        for (lay, b), o in obs.items():
            s = max(frac * abs(o), floor); r = (mod[(lay, b)] - o) / s
            total += 0.5 * r * r if abs(r) <= 3 else 3 * (abs(r) - 1.5)
            print(f"{t + '  ' + lay + '  ' + b:<52s}{o:>9.2f}{mod[(lay, b)]:>9.2f}{s:>8.2f}{r:>+9.2f}")
    print(f"cost of the interior targets: {total:.1f}")
    vol = geo[1][:, None, None] * geo[3][None] * geo[2]
    print("\nwhole-domain means by layer [mmol m-3]            atlas    model")
    for t in E.INTERIOR:
        A, M = np.asarray(w.woa[t], float), np.asarray(z[f"{t}_3d"], float)
        for lo, hi in ((0.0, 100.0),) + E.LAYERS:
            k = (geo[0] > lo) & (geo[0] <= hi)
            ok = geo[2][k] & np.isfinite(A[k])
            print(f"  {t:<4s}{lo:>5.0f}-{hi:<5.0f} m                         {float((A[k] * vol[k])[ok].sum() / vol[k][ok].sum()):>9.2f}"
                  f"{float((M[k] * vol[k])[ok].sum() / vol[k][ok].sum()):>9.2f}")


if __name__ == "__main__":
    main()
