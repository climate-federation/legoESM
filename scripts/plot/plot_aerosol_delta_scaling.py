"""Clear-sky TOA reflected shortwave vs column aerosol optical depth, with and
without delta-scaling of the aerosol optics (issue #2824).

Synthetic idealised column (10 layers, 210-290 K, q_v 2 g/kg, surface albedo
0.06, grey aerosol at the RRTMGP config SSA/g spread by air mass), two sun
angles.  Not model output.

Usage: python scripts/plot/plot_aerosol_delta_scaling.py OUT.png
"""

import sys

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

OKABE = {"off": "#E69F00", "on": "#0072B2"}


def reflected(aod, mu0s, delta):
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    nlev, ncol = 10, len(mu0s)
    T = jnp.broadcast_to(jnp.linspace(210.0, 290.0, nlev)[None, :], (ncol, nlev))
    p_half = jnp.broadcast_to(jnp.geomspace(5.0e2, 1.0e5, nlev + 1)[None, :],
                              (ncol, nlev + 1))
    dp = p_half[:, 1:] - p_half[:, :-1]
    solver = RRTMGP.from_legoesm_config(
        RRTMGPConfig(sfc_albedo=0.06, aerosol_delta_scaling=delta))
    o = solver.solve_columns(
        T=T, p_full=0.5 * (p_half[:, 1:] + p_half[:, :-1]), p_half=p_half,
        sfc_temperature=jnp.full((ncol,), 295.0),
        q_v=jnp.full((ncol, nlev), 2.0e-3), cos_zenith=jnp.asarray(mu0s),
        aerosol_optical_depth=aod * dp / jnp.sum(dp, axis=1, keepdims=True))
    return np.asarray(o.sw_flux_up[:, 0])


def main(out):
    mu0s = [0.8, 0.4]
    aods = np.linspace(0.0, 0.5, 11)
    res = {d: np.array([reflected(a, mu0s, d) for a in aods]) for d in (False, True)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for j, mu in enumerate(mu0s):
        ax = axes[0]
        ls = "-" if j == 0 else "--"
        ax.plot(aods, res[False][:, j], ls, color=OKABE["off"],
                label=f"no delta-scaling (main), mu0={mu}")
        ax.plot(aods, res[True][:, j], ls, color=OKABE["on"],
                label=f"delta-scaled aerosol, mu0={mu}")
        axes[1].plot(aods, res[True][:, j] - res[False][:, j], ls,
                     color=OKABE["on"], label=f"mu0={mu}")
    axes[0].set(xlabel="column aerosol optical depth [1]",
                ylabel="clear-sky TOA reflected SW [W/m2]",
                title="Reflected SW, SSA 0.93 g 0.70")
    axes[1].set(xlabel="column aerosol optical depth [1]",
                ylabel="delta-scaled minus main [W/m2]",
                title="Change from delta-scaling")
    axes[1].axhline(0.0, color="k", lw=0.5)
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.suptitle("Issue #2824: SYNTHETIC idealised column, RRTMGP clear sky, "
                 f"{len(aods)} AODs x {len(mu0s)} sun angles, albedo 0.06")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    for j, mu in enumerate(mu0s):
        print(f"mu0={mu}: " + " ".join(
            f"aod={a:.2f} off={res[False][i, j]:.3f} on={res[True][i, j]:.3f}"
            for i, a in enumerate(aods) if i in (0, 2, 5, 10)))


if __name__ == "__main__":
    main(sys.argv[1])
