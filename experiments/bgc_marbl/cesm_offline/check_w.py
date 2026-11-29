"""Vertical velocity derived by the model from U, V against CESM2's own wo (1995).

    cd /work/bb1596/b384036/b384036/CESM_1dcolumn && /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/check_w.py
Measured on 20 Nov 2026: the derived W is 1.5 (50 m) to 3.8 (500 m) times stronger than CESM2's, correlation 0.61 to 0.21.
"""
import os, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
sys.path.insert(0, "/work/bb1596/b384036/b384036/jax_marbl")
from jax_offline import build
build.setup_paths(verbose=False)
import marbl_global as mg, marbl_cesm2 as c2
from jax_offline import cesm2_fields as cf
g = mg.global_grid(res=1.0)
masks = mg.build_masks(c2.ocean_mask(g, verbose=False))
d = np.load(os.path.join(mg.OUT, "cesm2_glob_1deg_1995.npz"))
W = np.stack([mg.continuity_w(np.asarray(d["U"][m], float), np.asarray(d["V"][m], float), g, masks) for m in range(12)])
wc = np.asarray(cf.climatology("wo", g, 1995, 1995, build.OUT, verbose=False), float)
area = np.cos(np.deg2rad(g.lat_c))[:, None] * np.ones((1, g.nx))
print(f"{'depth':>7s}{'rms model':>12s}{'rms CESM2':>12s}{'ratio':>8s}{'correlation':>13s}")
for z in (50.0, 100.0, 200.0, 500.0):
    k = int(np.argmin(np.abs(g.zc - z)))
    wm = 0.5 * (W[:, k] + W[:, k + 1])
    ok = masks["wet3"][min(k + 1, g.nz - 1)] & np.isfinite(wc[:, k]).all(axis=0)
    a = area[ok] / area[ok].sum()
    x, y = wm[:, ok], wc[:, k][:, ok]
    rms = lambda f: float(np.sqrt((f ** 2 * a).sum(axis=-1).mean()))
    print(f"{g.zc[k]:>6.0f}m{rms(x):>12.3f}{rms(y):>12.3f}{rms(x) / rms(y):>8.1f}"
          f"{float((x * y * a).sum() / np.sqrt((x * x * a).sum() * (y * y * a).sum())):>13.2f}")
