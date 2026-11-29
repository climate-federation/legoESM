"""Score one year of the JAX offline run against observations.

    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/evaluate_jax.py --res 1 --year 1995

Reads /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/jaxglobal_cesm2_<res>deg_<year>.npz
and prints, for the five latitude bands of the calibration, the model against
WOA (0-100 m NO3, PO4, SiO3, O2) and satellite chlorophyll, with the same
standardised Huber cost as
/work/bb1596/b384036/b384036/CESM_1dcolumn/calibrate_global.py.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from jax_offline import build  # noqa: E402


def main(observations=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--nz", type=int, default=None)
    ap.add_argument("--year", type=int, default=1995)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    build.setup_paths(verbose=False)
    import jax.numpy as jnp
    import numpy as np
    from jax_offline import cost as K

    w = build.World(res=a.res, nz=a.nz, synthetic=a.synthetic, verbose=False)
    path = os.path.join(build.OUT, f"jaxglobal_cesm2_{a.res:g}deg_{os.environ.get('TAG','')}{a.year}.npz")
    z = np.load(path)
    names = list(w.names)
    C = np.zeros(w.Ctar.shape)
    for t in K.FIT_TRACERS:
        C[names.index(t)] = z[f"{t}_3d"]
    acc = {"chl_surf": jnp.asarray(z["chl_surf"].mean(axis=0))}
    predict, keys, _ = K.make_predict(w)
    ym = np.asarray(predict(jnp.asarray(C), acc))
    y, sig = (observations or K.observations)(w, keys, ym) if observations else K.observations(w, keys, verbose=False)
    r = (ym - y) / sig
    J = np.asarray(K.huber(jnp.asarray(r)))
    print(f"\n{path}")
    print(f"{'quantity, band':<36s}{'observed':>10s}{'model':>10s}{'sigma':>8s}{'(m-o)/s':>9s}{'cost':>8s}")
    for i, k in enumerate(keys):
        print(f"{k.replace('::', '  '):<36s}{y[i]:>10.3f}{ym[i]:>10.3f}{sig[i]:>8.3f}{r[i]:>+9.2f}{J[i]:>8.2f}")
    print("\ncost by quantity: " + "  ".join(
        f"{q} {J[[i for i, k in enumerate(keys) if k.startswith(q + '::')]].sum():.1f}"
        for q in ("chl",) + K.FIT_TRACERS))
    print(f"total cost J = {J.sum():.1f} over {len(keys)} quantities "
          f"(NumPy model, same quantities: 451.5 at its prior, 122.6 after the Nelder-Mead fit)")
    mon = lambda k: np.asarray(z[k], float)                                        # noqa: E731
    gm = lambda f: float((f * w.area).sum() / w.area.sum())                        # noqa: E731
    tot = lambda k: float((mon(k).mean(axis=0) * w.area).sum() * 12e-18 * 365.0)   # noqa: E731
    print(f"global: NPP {tot('NPP'):.1f} PgC/yr (observed about 50), export at 100 m {tot('POC_100'):.1f} "
          f"(about 5-10), air-sea CO2 {tot('fco2'):+.2f} PgC/yr (about +2 into the ocean), "
          f"surface Fe {gm(mon('Fe_surf').mean(axis=0)):.3f} nM, surface chl {gm(mon('chl_surf').mean(axis=0)):.3f} mg/m3")


if __name__ == "__main__":
    main()
