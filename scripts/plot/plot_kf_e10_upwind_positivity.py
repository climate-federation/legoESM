"""KF-Eta E10 (smooth upwind side of the compensating-subsidence advection):
one advection step of a unit tracer pulse next to empty levels, minimum of the
column vs OMG across the smoothing band, for the oracle's hard upwind choice
(main: positive but with a kink in OMG), the face-weight blend first tried for the
smooth default (never merged: goes negative) and the directional flux split
adopted (#2280).

Idealized column (synthetic): 8 levels, 10 hPa layers, 25 km grid, 600 s step,
uniform OMG.  Usage: python plot_kf_e10_upwind_positivity.py OUT.png
"""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.convection import _kf_eta as kfe

jax.config.update("jax_enable_x64", True)

_N, _DP_PA, _DX_M, _DT_S = 8, 1000.0, 25.0e3, 600.0


def compute(n_omg: int = 201):
    """(omg, results, P, M, w) over |OMG| <= 0.75 w; results hold the column
    minimum and the mass change of the hard, blend and split steps, and the
    tracer moved into the level below the pulse (smoothness of the step)."""
    w = _width()
    kk = jnp.arange(_N)
    inc = (kk >= 1) & (kk <= 6)
    dxsq, g = _DX_M ** 2, constants.g
    emsd = jnp.where(inc, g / (_DP_PA * dxsq), 0.0)
    X = jnp.zeros(_N).at[3].set(1.0)
    ems = jnp.where(inc, _DP_PA * dxsq / g, 0.0)
    keep = lambda fin, fout: fin - fout  # noqa: E731
    sh = lambda a: jnp.concatenate([a[1:], a[-1:]])  # noqa: E731
    a_rng, b_rng = inc & (kk >= 2), inc & (kk + 1 <= 6)
    dn = jnp.concatenate([X[:1], X[:-1]])
    omgs = np.linspace(-0.75 * w, 0.75 * w, n_omg)
    out = {k: [] for k in ("min_old", "min_new", "min_hard", "net_old", "net_new",
                           "below_new", "below_hard")}
    for o in omgs:
        omg = jnp.full(_N, o)
        fxm = jnp.where(inc, omg * dxsq / g, 0.0)
        new = kfe._upstream_step(X, omg, fxm, inc, 6, kk, keep, _DT_S, emsd, (w, dxsq, g))
        hard = kfe._upstream_step(X, omg, fxm, inc, 6, kk, keep, _DT_S, emsd, None)
        le = kfe._step_c(-omg, w)
        fin = a_rng * le * (-fxm) * dn + b_rng * (1 - sh(le)) * sh(fxm) * sh(X)
        fout = a_rng * (1 - le) * fxm * X + b_rng * sh(le) * (-sh(fxm)) * X
        old = jnp.where(inc, X + (fin - fout) * _DT_S * emsd, X)
        out["min_old"].append(float(jnp.min(old)))
        out["min_new"].append(float(jnp.min(new)))
        out["min_hard"].append(float(jnp.min(hard)))
        out["below_new"].append(float(new[2]))
        out["below_hard"].append(float(hard[2]))
        out["net_old"].append(float(jnp.sum(ems * (old - X))))
        out["net_new"].append(float(jnp.sum(ems * (new - X))))
    P, M = kfe._upwind_split_c1(jnp.asarray(omgs), w)
    return omgs, {k: np.asarray(v) for k, v in out.items()}, np.asarray(P), np.asarray(M), w


def _width() -> float:
    from legoesm.atmosphere.physics.convection.config import KainFritschConfig

    return float(KainFritschConfig().wrf_omg_upwind_width_pas)


def main(path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    omgs, r, P, M, w = compute()
    ok = {"orange": "#E69F00", "blue": "#0072B2", "green": "#009E73", "verm": "#D55E00"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(omgs * 1e3, r["min_hard"], color="k", lw=1.5, label="hard upwind (main, oracle)")
    ax[0].plot(omgs * 1e3, r["min_old"], color=ok["verm"], lw=2, label="face-weight blend (first try, never merged)")
    ax[0].plot(omgs * 1e3, r["min_new"], color=ok["blue"], lw=2, ls="--", label="directional flux split (this PR)")
    ax[0].axhline(0.0, color="k", lw=0.6)
    for s in (-0.5, 0.5):
        ax[0].axvline(s * w * 1e3, color="0.5", lw=0.6, ls=":")
    ax[0].set_xlabel("OMG at every face [mPa/s]")
    ax[0].set_ylabel("column minimum after one step [tracer units]")
    ax[0].set_title("positivity: unit pulse next to empty levels")
    ax[0].legend(fontsize=8)
    ax[2].plot(omgs * 1e3, np.asarray(r["below_hard"]) * 1e6, color="k", lw=1.5, label="hard upwind (main)")
    ax[2].plot(omgs * 1e3, np.asarray(r["below_new"]) * 1e6, color=ok["blue"], lw=2, ls="--", label="flux split (this PR)")
    ax[2].set_xlabel("OMG [mPa/s]")
    ax[2].set_ylabel("tracer in the level below the pulse [1e-6 units]")
    ax[2].set_title("smoothness: kink (hard) vs C1 (split)")
    ax[2].legend(fontsize=8)
    ax[1].plot(omgs * 1e3, P * 1e3, color=ok["orange"], lw=2, label="downward part S")
    ax[1].plot(omgs * 1e3, M * 1e3, color=ok["green"], lw=2, label="upward part Sm")
    ax[1].plot(omgs * 1e3, (P - M) * 1e3, color="k", lw=1, ls="--", label="S - Sm = OMG")
    ax[1].set_xlabel("OMG [mPa/s]")
    ax[1].set_ylabel("directional flux / (DXSQ/G) [mPa/s]")
    ax[1].set_title("split parts (both >= 0, C1, exact outside band)")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"KF-Eta E10, synthetic 8-level column, 10 hPa layers, 25 km, 600 s step; "
                 f"{len(omgs)} OMG samples, band w = {w:g} Pa/s; "
                 f"max |mass change| old {np.max(np.abs(r['net_old'])):.1e}, "
                 f"new {np.max(np.abs(r['net_new'])):.1e} kg", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("min hard", r["min_hard"].min(), "min old", r["min_old"].min(), "min new", r["min_new"].min(),
          "net old", np.abs(r["net_old"]).max(), "net new", np.abs(r["net_new"]).max())


if __name__ == "__main__":
    main(sys.argv[1])
