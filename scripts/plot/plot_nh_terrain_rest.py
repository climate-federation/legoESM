"""Resting atmosphere over a mountain, MPAS non-hydrostatic core (#2821).

``--run``: integrate a physically resting, hydrostatic atmosphere (theta on
the 280 K isothermal profile at PHYSICAL height) over the DCMIP-2025 TC2b
2 km mountain (level-4 small-earth mesh, 30 levels, dt 6 s), from whatever
legoESM is on PYTHONPATH, and save max|u| and max|w| after every step.  The
state is built per column by ``compute_reference_state`` on the physical
full-level heights, from the common anchor height, so it is the same
physical state on every code version; it is expressed relative to the
model's own reference (3-D base state if the core has one, else the 1-D z*
reference).  Settings match the rest-state regression test.

``--plot``: overlay every ``*.npz`` in a directory.

  python scripts/plot/plot_nh_terrain_rest.py --run --label fix --out DIR
  python scripts/plot/plot_nh_terrain_rest.py --plot DIR
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

N_STEPS = 150
DT = 6.0


def run(label: str, out: Path) -> None:
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig, MPASCompressibleEulerModel)
    from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import isothermal_theta_ref
    from legoesm.grids.vertical import compute_reference_state
    from legoesm.grids.voronoi import create_voronoi_mesh
    from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_2_mpas import (
        dcmip25_tc2_init_mpas)

    init = dcmip25_tc2_init_mpas(create_voronoi_mesh(4), n_levels=30,
                                 subcase="b", params={"u0": 0.0})
    state, hc, tm, mesh = init[:4]
    base = init[4] if len(init) > 4 else None
    theta_fn = isothermal_theta_ref(T0=280.0)
    z_cols = np.asarray(tm.z_full_3d)
    z_ext = np.concatenate(
        [np.full((z_cols.shape[0], 1), float(hc.z_full[0])), z_cols], axis=-1)
    rho, theta, _ = jax.vmap(lambda z: compute_reference_state(z, theta_fn))(
        jnp.asarray(z_ext))
    rho, theta = rho[:, 1:], theta[:, 1:]
    ref_rho = hc.rho_ref if base is None else base.rho
    ref_th = hc.theta_ref if base is None else base.theta
    state = state._replace(
        u=state.u.replace(data=jnp.zeros_like(state.u.data)),
        w=state.w.replace(data=jnp.zeros_like(state.w.data)),
        theta_prime=state.theta_prime.replace(data=theta - ref_th),
        rho_prime=state.rho_prime.replace(data=rho - ref_rho))
    dx = float(jnp.sqrt(4 * jnp.pi * mesh.radius ** 2 / mesh.nCells))
    cfg = MPASCompressibleEulerConfig(
        n_acoustic_substeps=20, sponge_width=15000.0,
        sponge_coeff=1.0 / (0.1 * 86400.0),
        nu_del4=dx ** 4 / (12.0 * 3600.0), fix_mass=False)
    model = MPASCompressibleEulerModel(
        mesh, hc, tm, cfg, **({} if base is None else {"base_state": base}))
    m0 = float(model.compute_dry_mass(state))
    umax, wmax = [], []
    for k in range(N_STEPS):
        state = model.step(state, DT)
        u, w = np.asarray(state.u.data), np.asarray(state.w.data)
        if not (np.isfinite(u).all() and np.isfinite(w).all()):
            raise SystemExit(f"{label}: non-finite at step {k + 1}")
        umax.append(np.abs(u).max())
        wmax.append(np.abs(w[:, :-1]).max())   # interior + top; ground w is kinematic
    rel_dm = (float(model.compute_dry_mass(state)) - m0) / m0
    sha = subprocess.run(["git", "-c", "safe.directory=*", "rev-parse", "--short",
                          "HEAD"], capture_output=True, text=True).stdout.strip()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{label}.npz", t=DT * np.arange(1, N_STEPS + 1),
             umax=np.array(umax), wmax=np.array(wmax), rel_dmass=rel_dm,
             label=label, sha=sha)
    print(f"{label} sha={sha} final max|u|={umax[-1]:.4g} m/s "
          f"max|w|={wmax[-1]:.4g} m/s rel dmass={rel_dm:.3e}", flush=True)


def plot(d: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ["#D55E00", "#E69F00", "#0072B2", "#009E73", "#CC79A7"]
    runs = sorted(d.glob("*.npz"))
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for c, p in zip(colours, runs):
        r = np.load(p)
        lab = f"{r['label']} ({r['sha']}), end {r['umax'][-1]:.3g} m/s"
        axs[0].plot(r["t"] / 60, r["umax"], color=c, label=lab)
        axs[1].plot(r["t"] / 60, r["wmax"], color=c, label=str(r["label"]))
    axs[0].axhline(0.1, color="k", ls=":", lw=1, label="test limit 0.1 m/s")
    for a, name in zip(axs, ("max|u| [m/s]", "max|w| above ground [m/s]")):
        a.set_yscale("log")
        a.set_xlabel("time [min]")
        a.set_ylabel(name)
    axs[0].legend(fontsize=7)
    fig.suptitle("MPAS NH, resting 280 K atmosphere over 2 km TC2b mountain "
                 f"(real model runs, level-4 mesh, L30, {N_STEPS} x {DT:.0f} s)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(d / "nh_terrain_rest.png", dpi=130)
    print("plot:", d / "nh_terrain_rest.png", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--label")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--plot", type=Path)
    a = ap.parse_args()
    if a.plot:
        return plot(a.plot)
    if not (a.run and a.label and a.out):
        raise SystemExit("--run needs --label and --out")
    run(a.label, a.out)


if __name__ == "__main__":
    main()
