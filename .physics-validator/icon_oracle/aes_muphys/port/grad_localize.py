"""Localise a failing FD-vs-AD gradient check of the smoothed ICON AES graupel port
(test_icon_aes_graupel_smooth.test_gradients_at_the_default): per test field, the
FD error ladder per output array with every width at default and with each width
set to 0 in turn, then the worst element and f along the line around it.
Measures, prints no verdict.

    python grad_localize.py FIELD [FIELD ...]
"""
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

T = Path(__file__).resolve().parents[4] / "tests" / "atmosphere" / "microphysics" / "unit"
sys.path.insert(0, str(T))
import test_icon_aes_graupel_smooth as ts  # noqa: E402

EPS = (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
NAMES = ts.STATE + ts.DIAG


def ladder(cols, widths):
    f, shp = ts._relative_fn(cols, widths)
    f = jax.jit(f)
    u = jnp.zeros((len(ts.STATE),) + shp)
    v = jax.random.normal(jax.random.PRNGKey(1), u.shape)
    ad = np.asarray(jax.jit(lambda u, v: jax.jvp(f, (u,), (v,))[1])(u, v))
    n = shp[0] * shp[1]
    sizes = [n if k in ts.STATE + ("pflx",) else shp[0] for k in NAMES]
    edges = np.cumsum([0] + sizes)
    fds = [(np.asarray(f(u + e * v)) - np.asarray(f(u - e * v))) / (2 * e) for e in EPS]
    out = {}
    for name, lo, hi in zip(NAMES, edges[:-1], edges[1:]):
        scale = max(np.abs(ad[lo:hi]).max(), np.abs(fds[-1][lo:hi]).max())
        if scale == 0.0:
            continue
        errs = [np.abs(fd[lo:hi] - ad[lo:hi]).max() / scale for fd in fds]
        if min(errs) > 1e-5:
            j = int(np.argmax(np.abs(fds[-1][lo:hi] - ad[lo:hi])))
            out[name] = (errs, j, shp, lo, f, u, v, ad[lo + j])
    return out


def main(fields):
    d = ts.DEFAULTS
    for field in fields:
        cols = ts._cols(field)
        print(f"== {field} cols {cols}")
        for label, w in [("all_default", d)] + [(f"{k}=0", dict(d, **{k: 0.0})) for k in d]:
            res = ladder(cols, w)
            print(f"  {label:28s} " + "; ".join(f"{k} min {min(r[0]):.2e} last {r[0][-1]:.2e}"
                                                   for k, r in res.items()))
            if label == "all_default":
                for k, (errs, j, shp, lo, f, u, v, adj) in res.items():
                    loc = np.unravel_index(j, shp) if k in ts.STATE + ("pflx",) else (j,)
                    line = [float(np.asarray(f(u + e * v))[lo + j]) for e in (-1e-6, -1e-8, -1e-10, 0.0, 1e-10, 1e-8, 1e-6)]
                    print(f"    {k} errs {[f'{e:.2e}' for e in errs]} worst (col,lev) {loc} ad {adj:.4e} "
                          f"f(e) at e=-1e-6..1e-6 {[f'{x:.10e}' for x in line]}")


if __name__ == "__main__":
    main(sys.argv[1:])
