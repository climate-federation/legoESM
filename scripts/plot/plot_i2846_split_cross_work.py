"""Issue #2846: per-column energy residual of ZM momentum transport on the
cube PhysicsPipeline with Louis turbulence (CMT on minus off), fp64.

``dump OUT.npz`` runs the synthetic C4 L8 test fixture with whatever code is
on PYTHONPATH (run once on the fix tree, once with the fix reverted);
``plot BEFORE.npz AFTER.npz OUT.png`` overlays the two.  Residual = column
integral of (heating + end-of-step KE change) [W/m2], should be 0.
"""
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np


def dump(out):
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from legoesm import constants
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.grids.vertical import make_hybrid_levels
    sys.path.insert(0, os.getcwd())
    from tests.unit.test_pipeline_profile_convection import (
        DT, NLEV, _make_setup, _zm_pipeline_land_step)
    set_policy(PrecisionPolicy.fp64())
    grid, _, f, _ = _make_setup(NLEV)
    # same sheared state as the test's zm_land fixture
    shear = jnp.linspace(2.0, -0.5, NLEV)
    f = dict(f, u=f["u"] * shear, v=f["v"] * shear[::-1])
    f_land = jnp.where(jnp.asarray(grid.grid_lon) > np.pi, 1.0, 0.0)
    pblh = jnp.full(f["p_s"].shape, 3000.0)
    sigma = make_hybrid_levels(NLEV)
    run = lambda cmt: _zm_pipeline_land_step(  # noqa: E731
        grid, sigma, f, f_land, pblh, enable_cmt=cmt, turbulence="louis")
    on, off = run(True), run(False)
    dp = sigma.layer_thickness_dp(f["p_s"])
    u, v = f["u"], f["v"]

    def ke(a, b):
        return ((u + DT * a) ** 2 + (v + DT * b) ** 2) / (2 * DT)

    heat = constants.c_pd * (on.dT_dt - off.dT_dt)
    dke = ke(on.du_dt, on.dv_dt) - ke(off.du_dt, off.dv_dt)
    res = jnp.sum((heat + dke) * dp, axis=-1) / constants.g
    np.savez(out, res=np.asarray(res).ravel(),
             area=np.asarray(grid.area).ravel())


def plot(before, after, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for path, lab, col, mk in ((before, "fix reverted", "#E69F00", "o"),
                               (after, "with fix", "#0072B2", "s")):
        d = np.load(path)
        r = np.abs(d["res"])
        gm = np.sum(d["res"] * d["area"]) / np.sum(d["area"])
        print(f"{lab}: max |col| {r.max():.3e} W/m2, global mean {gm:.3e} W/m2")
        ax.semilogy(np.arange(r.size), np.maximum(r, 1e-18), mk, ms=3,
                    color=col, label=f"{lab} (max {r.max():.1e}, "
                    f"glob. mean {gm:.1e} W/m2)")
    ax.set_xlabel("column index (C4 cube, 96 columns)")
    ax.set_ylabel("|column energy residual| [W/m2]")
    ax.set_title("#2846 ZM CMT on-off + Louis, 1 step dt=600 s, fp64\n"
                 "synthetic test fixture (not a run), 2026-12-14, N=96")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[2])
    else:
        plot(*sys.argv[2:5])
