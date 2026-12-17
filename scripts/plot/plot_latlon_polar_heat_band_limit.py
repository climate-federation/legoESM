#!/usr/bin/env python3
"""Issue #2819 figure: T power above the polar-filter cutoff under the
lat-lon C-grid frictional heating, heat off vs heat on, from a state
band-limited to the polar masks (48x96 CAM-L32, dt = 450 s, the production
lat-lon deck's polar filter, del-4 div damping, energy fixer, fp64).

``--run OUT.npz``  integrate with the legoesm on PYTHONPATH and save the
                   per-step above-cutoff T amplitude [K] (rows 42/43).
``--plot A.npz B.npz --labels LA LB --png OUT.png``  plot the saved series.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")

N_LAT, N_LON, DT, CUTOFF_DEG = 48, 96, 450.0, 35.9041
ROWS = ((42, 1), (43, 0))       # (lat row, level) probed, as in the issue


def above_cutoff(T, mask, j, k):
    """Largest single-sided Fourier amplitude [K] of T[j, :, k] above the
    row's cutoff."""
    n = T.shape[1]
    w = np.full(n // 2 + 1, 2.0 / n)
    w[0] = 1.0 / n
    if n % 2 == 0:
        w[-1] = 1.0 / n                      # Nyquist: no mirrored twin
    hat = np.fft.rfft(T[j, :, k]) * (1.0 - mask[j])
    return float((np.abs(hat) * w).max())


def run(out, n_steps):
    import jax.numpy as jnp
    import legoesm
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as M
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    print("legoesm", list(legoesm.__path__), "module", M.__file__)
    set_policy(PrecisionPolicy.fp64())
    grid = create_latlon_grid(N_LAT, N_LON)
    coord = make_cam6_l32_levels()
    dx_min = float(np.min(np.asarray(grid.dx))) * 0.5
    A_h = 0.375 * 3.0e-3 * dx_min ** 2 / DT        # the issue's reproducer
    lon, lat = np.asarray(grid.lon), np.asarray(grid.lat)
    lon_u = np.concatenate([lon - 0.5 * grid.dlon, [lon[-1] + 0.5 * grid.dlon]])
    nlev = 32
    u0 = np.zeros((N_LAT, N_LON + 1, nlev))
    v0 = np.zeros((N_LAT + 1, N_LON, nlev))
    jet = np.exp(-((np.rad2deg(lat) - 68.0) / 10.0) ** 2)[:, None]
    for k in range(6):
        u0[:, :, k] = 60.0 * jet * (1.0 + 0.25 * np.cos(lon_u))[None, :]
    u0[:, -1] = u0[:, 0]
    for k in range(3):    # inside the v-face band, above the cell band
        v0[42, :, k] = 10.0 * (np.cos(25 * lon) + np.cos(26 * lon))
        v0[43, :, k] = 10.0 * (np.cos(21 * lon) + np.cos(22 * lon))
    st0 = M.CGridLatLonHydrostaticState(
        u=jnp.asarray(u0), v=jnp.asarray(v0),
        T=jnp.full((N_LAT, N_LON, nlev), 230.0),
        p_s=jnp.full((N_LAT, N_LON), 1.0e5), phis=jnp.zeros((N_LAT, N_LON)),
        tracers={})
    res = {}
    for heat in (False, True):
        cfg = M.CGridLatLonPrimitiveEquationConfig(
            A_h=A_h, nu_div4_scale=1.0, sponge_coeff=0.0, use_polar_filter=True,
            polar_filter_cutoff_deg=CUTOFF_DEG, vertical_form="as83",
            energy_fixer=True, frictional_heating=heat)
        m = M.CGridLatLonPrimitiveEquationModel(grid, coord, cfg, dt=DT)
        mask = np.asarray(m._polar_mask)
        step = m.step
        s, ser = st0, []
        for _ in range(n_steps):
            s = step(s, DT)
            T = np.asarray(s.T)
            ser.append([above_cutoff(T, mask, j, k) for j, k in ROWS])
        res["heat_on" if heat else "heat_off"] = np.asarray(ser)
    src = os.path.dirname(M.__file__)
    sha = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    with open(M.__file__, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    np.savez(out, dt=DT, sha=sha, module=M.__file__, module_sha256=digest,
             **res)
    print("provenance", sha, M.__file__, digest)
    print("saved", out, {k: v[-1] for k, v in res.items()})


def plot(npzs, labels, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    oi = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#0072B2"]
    fig, axes = plt.subplots(1, len(ROWS), figsize=(11, 4.2), sharey=True)
    floor = 1e-16
    c = 0
    for path, lab in zip(npzs, labels, strict=True):
        d = np.load(path)
        for key, ls in (("heat_off", ":"), ("heat_on", "-")):
            ser = d[key]
            hours = np.arange(1, ser.shape[0] + 1) * float(d["dt"]) / 3600.0
            for i, ax in enumerate(axes):
                ax.semilogy(hours, np.maximum(ser[:, i], floor), ls,
                            color=oi[c], lw=2,
                            label=f"{lab}, {key.replace('_', ' ')}")
            c += 1
    for ax, (j, k) in zip(axes, ROWS):
        ax.set_xlabel("model time [h]")
        ax.set_title(f"lat row {j}, level {k}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("max T amplitude above polar cutoff [K]")
    axes[0].legend(fontsize=8)
    n = np.load(npzs[0])["heat_on"].shape[0]
    fig.suptitle("Issue 2819: lat-lon 48x96 L32 synthetic band-limited IC, "
                 f"dt=450 s, {n} steps; T power above polar cutoff")
    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print("wrote", png)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run")
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--plot", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--png")
    a = p.parse_args(argv)
    if a.run:
        run(a.run, a.steps)
    if a.plot:
        plot(a.plot, a.labels, a.png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
