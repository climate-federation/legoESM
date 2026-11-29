"""Compare the JAX transport operators with the NumPy model, cell by cell.

Run on Levante (login node is fine, CPU, about one minute):

    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/test_transport.py

Uses the synthetic global test case of
/work/bb1596/b384036/b384036/CESM_1dcolumn/marbl_global.py (idealised
continents, shelf, analytic flow), so no forcing files are needed.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NUMPY_MODEL = os.environ.get("NUMPY_MODEL_DIR", "/work/bb1596/b384036/b384036/CESM_1dcolumn")
sys.path.insert(0, NUMPY_MODEL)
sys.path.insert(0, os.path.dirname(HERE))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import marbl3d as m3  # noqa: E402
import marbl_global as mg  # noqa: E402
from jax_offline import transport as tr  # noqa: E402


def main(res=4.0, nz=20):
    g = mg.global_grid(res=res, nz=nz)
    masks = mg.build_masks(mg.synthetic_mask(g))
    solver = mg.BarotropicSolver(g, masks, verbose=False)
    f = mg.synthetic_global(g, masks)
    U, V = solver.correct(f["U"], f["V"])
    W = mg.continuity_w(U, V, g, masks)
    geo = tr.geometry_from_numpy(g, masks)
    rng = np.random.default_rng(0)
    ntr = 4
    C = (1.0 + rng.random((ntr, g.nz, g.ny, g.nx))
         + np.sin(np.deg2rad(g.lon_c))[None, None, None, :]) * masks["wet3"][None]
    dt, Kh = 0.4, 800.0 * mg.SECS
    ok = True

    def report(name, a, b, tol):
        nonlocal ok
        err = float(np.max(np.abs(np.asarray(a) - b)) / (np.max(np.abs(b)) + 1e-300))
        good = err < tol
        ok &= good
        print(f"  {name:<46s} max rel diff {err:9.2e}  {'ok' if good else 'FAIL'}")

    print(f"grid {g.ny} x {g.nx} x {g.nz}, {int(masks['col'].sum())} wet columns")
    report("continuity W", tr.continuity_w(jnp.asarray(U), jnp.asarray(V), geo), W, 1e-12)
    report("Courant number", tr.max_courant(jnp.asarray(U), jnp.asarray(V), jnp.asarray(W), geo, dt),
           np.asarray(m3.max_courant(U, V, W, g, dt)), 1e-12)
    for kh in (0.0, Kh):
        ref = mg.transport(C, U, V, W, g, masks, dt, Kh=kh)
        got = tr.transport(jnp.asarray(C), jnp.asarray(U), jnp.asarray(V), jnp.asarray(W), geo, dt, kh)
        report(f"transport tendency, Kh = {kh / mg.SECS:.0f} m2/s", got, ref, 1e-12)
    Kz = mg.kz_global(g, f["mld"], masks, 8.64e2, 8.64e-1)
    report("Kz from mixed-layer depth", tr.kz_global(geo, jnp.asarray(f["mld"]), 8.64e2, 8.64e-1), Kz, 1e-12)
    ref = C.reshape(ntr, g.nz, -1).copy()
    ref = mg.vertical_mixing_cols(ref, Kz.reshape(g.nz - 1, -1), g, dt, slice(None)).reshape(C.shape)
    report("implicit vertical mixing", tr.vertical_mixing(jnp.asarray(C), jnp.asarray(Kz), geo, dt), ref, 1e-12)

    # 50 steps of advection + mixing, with the clipping and masking of the NumPy model
    step = jax.jit(lambda c: tr.vertical_mixing(
        tr.advect(c, jnp.asarray(U), jnp.asarray(V), jnp.asarray(W), geo, dt, 1, Kh),
        jnp.asarray(Kz), geo, dt) * geo.wet3[None])
    Cn, Cj = C.copy(), jnp.asarray(C)
    inv0 = float((C * g.V[None]).sum())
    for _ in range(50):
        Cn = np.maximum(Cn + dt * mg.transport(Cn, U, V, W, g, masks, dt, Kh=Kh), 0.0)
        Cn = mg.vertical_mixing_cols(Cn.reshape(ntr, g.nz, -1), Kz.reshape(g.nz - 1, -1), g, dt,
                                     slice(None)).reshape(C.shape) * masks["wet3"][None]
        Cj = step(Cj)
    report("50 steps (20 days) advection + mixing", Cj, Cn, 1e-11)
    inv = float((np.asarray(Cj) * g.V[None]).sum())
    print(f"  tracer inventory drift over 50 steps: {abs(inv / inv0 - 1):.1e}")
    ok &= abs(inv / inv0 - 1) < 1e-12

    # the transport step is differentiable: d(sum of tracer 0 in one box)/d(initial field)
    box = np.zeros(C.shape); box[0, :3, 5:10, 10:20] = 1.0
    loss = lambda c: jnp.sum(step(step(c)) * box)  # noqa: E731
    gr = jax.grad(loss)(jnp.asarray(C))
    d = rng.standard_normal(C.shape) * masks["wet3"][None]
    eps = 1e-6
    fd = (float(loss(jnp.asarray(C + eps * d))) - float(loss(jnp.asarray(C - eps * d)))) / (2 * eps)
    ad = float(jnp.sum(gr * d))
    print(f"  directional derivative: AD {ad:.10e}  FD {fd:.10e}  rel diff {abs(ad - fd) / abs(fd):.1e}")
    ok &= abs(ad - fd) / abs(fd) < 1e-6
    print("ALL TRANSPORT CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
