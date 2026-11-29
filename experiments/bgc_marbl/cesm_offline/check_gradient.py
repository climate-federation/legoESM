"""Reverse-mode gradients of the 3-D offline model against finite differences.

    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/check_gradient.py \
        --res 1 --days 2 --dt 0.2

Differentiates global diagnostics of a model window (transport + ecosystem +
mixing, every step) with respect to the twelve calibration parameters, in one
reverse sweep per diagnostic, and compares with central differences
(two extra model runs per parameter). Writes
/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/gradient_check_<res>deg_<days>d.{json,png}.

Repeat with --days 5, 10, 30 to find the window over which the gradient is
usable: where the ecosystem is locally unstable (bloom cells) the exact
derivative grows exponentially with the window and stops describing the
finite response that a calibration needs.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from jax_offline import build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=float, default=1.0)
    ap.add_argument("--nz", type=int, default=None)
    ap.add_argument("--dt", type=float, default=0.2)
    ap.add_argument("--days", type=float, default=2.0)
    ap.add_argument("--bgc-substeps", type=int, default=2)
    ap.add_argument("--inner", type=int, default=0, help="steps per checkpoint block (0 = sqrt of the window)")
    ap.add_argument("--init", default="auto")
    ap.add_argument("--eps", type=float, default=1e-5, help="finite-difference step in log parameter")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--tracer-chunk", type=int, default=4)
    ap.add_argument("--n-iter", type=int, default=50)
    ap.add_argument("--positive", default="patankar", choices=("clip", "patankar"))
    ap.add_argument("--tol", type=float, default=1e-4)
    a = ap.parse_args()

    build.setup_paths()
    import jax
    import jax.numpy as jnp
    import numpy as np
    from legoesm.ocean.biogeochemistry.marbl.config import MarblConfig
    from jax_offline import cost as K
    from jax_offline import model as M

    os.makedirs(build.OUT, exist_ok=True)
    w = build.World(res=a.res, nz=a.nz, synthetic=a.synthetic)
    cfg0 = MarblConfig()
    spec = K.Spec(cfg0)
    clim = w.climatology()
    st = w.settings(clim, a.dt, nbgc=a.bgc_substeps, batch=a.batch, n_iter=a.n_iter, positive=a.positive, tracer_chunk=a.tracer_chunk)
    n = int(round(a.days / a.dt))
    inner = a.inner or max(1, int(round(n ** 0.5)))
    n = (n // inner) * inner
    run = M.make_runner_nested(w.static, st, inner)
    C0 = jnp.asarray(w.initial(a.init)[0])
    area = jnp.asarray(w.area / w.area.sum())
    names = ["surface Chl", "surface NO3", "O2 at 200 m", "NPP", "POC export 100 m", "air-sea CO2 flux"]
    logref = jnp.asarray(np.log(spec.ref))

    def outputs(x):
        cfg = M.with_params(cfg0, {k: jnp.exp(x[i]) for i, k in enumerate(spec.keys)})
        C, acc = run(C0, cfg, clim, 380.0, 0.0, n)
        return jnp.stack([jnp.sum(acc[k] * area) for k in ("chl_surf", "NO3_surf", "O2_200", "NPP", "POC_100", "fco2")])

    fwd = jax.jit(outputs)
    rev = jax.jit(lambda x: jax.lax.map(lambda ct: jax.vjp(outputs, x)[1](ct)[0], jnp.eye(len(names))))
    print(f"window: {n} steps of {a.dt} d = {n * a.dt:.0f} days, {st.nbgc} ecosystem sub-steps each, "
          f"checkpoint blocks of {inner} steps; {len(spec.keys)} parameters, {len(names)} diagnostics")
    t = time.time(); y0 = np.asarray(fwd(logref)); t_c = time.time() - t
    t = time.time(); fwd(logref).block_until_ready(); t_f = time.time() - t
    t = time.time(); J = np.asarray(rev(logref)); t_cr = time.time() - t
    t = time.time(); rev(logref).block_until_ready(); t_r = time.time() - t
    print(f"forward run {t_f:.1f} s (first call {t_c:.0f} s); all reverse-mode gradients {t_r:.1f} s "
          f"(first call {t_cr:.0f} s) = {t_r / t_f:.1f} x one forward run")
    FD = np.zeros_like(J)
    t = time.time()
    for j in range(len(spec.keys)):
        e = np.zeros(len(spec.keys)); e[j] = a.eps
        FD[:, j] = (np.asarray(fwd(logref + e)) - np.asarray(fwd(logref - e))) / (2 * a.eps)
    t_fd = time.time() - t
    print(f"finite differences: {2 * len(spec.keys)} forward runs, {t_fd:.0f} s")
    scale = np.maximum(np.abs(FD), 1e-6 * np.abs(y0)[:, None] + 1e-300)
    rel = np.abs(J - FD) / scale
    print(f"\n{'d / d ln(parameter)':<24s}" + "".join(f"{nm:>18s}" for nm in names))
    for j, k in enumerate(spec.keys):
        print(f"{k:<24s}" + "".join(f"{J[i, j]:>+11.3e}{'' if rel[i, j] < a.tol else '!':1s}{rel[i, j]:6.0e}" for i in range(len(names))))
    npass = int((rel < a.tol).sum())
    print(f"\n{npass} of {rel.size} derivatives agree with finite differences to {a.tol:g} "
          f"(largest relative difference {rel.max():.1e})")
    stem = os.path.join(build.OUT, f"gradient_check_{a.res:g}deg_{n * a.dt:g}d")
    json.dump(dict(res=a.res, days=n * a.dt, dt=a.dt, steps=n, params=spec.keys, outputs=names, y0=y0.tolist(),
                   reverse=J.tolist(), fd=FD.tolist(), rel=rel.tolist(), t_forward=t_f, t_reverse=t_r,
                   n_pass=npass, n_total=int(rel.size), wet_columns=int(w.masks["col"].sum()),
                   levels=int(w.g.nz), device=str(jax.devices()[0])), open(stem + ".json", "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
        nrm = np.abs(y0)[:, None] + 1e-300
        for i, nm in enumerate(names):
            ax[0].loglog(np.abs(FD[i]) / nrm[i], np.abs(J[i]) / nrm[i], "o", ms=5, label=nm)
        lim = [1e-9, 1e1]
        ax[0].plot(lim, lim, "k-", lw=0.6)
        ax[0].set(xlabel="finite difference  |d ln y / d ln p|", ylabel="reverse-mode AD  |d ln y / d ln p|",
                  title=f"{rel.size} derivatives, {n * a.dt:.0f}-day window, {a.res:g}$^\\circ$ global")
        ax[0].legend(fontsize=7, frameon=False)
        ax[1].semilogy(np.sort(rel.ravel()), "o", ms=3)
        ax[1].axhline(a.tol, color="k", lw=0.6, ls="--")
        ax[1].set(xlabel="derivative (sorted)", ylabel="relative difference AD vs FD",
                  title=f"{npass} of {rel.size} within {a.tol:g}")
        fig.tight_layout(); fig.savefig(stem + ".png", dpi=200)
        print(f"wrote {stem}.png")
    except Exception as exc:                                  # the numbers matter more than the figure
        print(f"figure skipped ({exc})")
    print(f"wrote {stem}.json")


if __name__ == "__main__":
    main()
