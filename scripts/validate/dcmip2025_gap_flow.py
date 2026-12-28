"""DCMIP-2025 gap flow (case 2a) as published, on the MPAS nonhydrostatic core.

``run`` integrates the case of Andrews et al. (2026, Geosci. Model Dev., 19,
12089-12119) and saves, every hour, the paper's fields at 300 m on its 0.5
degree grid, together with the dry mass; ``plot`` draws the last fields and
prints the paper's measures beside the numbers its four models give.

    python scripts/validate/dcmip2025_gap_flow.py run --level 7 --output run.npz
    python scripts/validate/dcmip2025_gap_flow.py plot run.npz --figure gap.png

Level 7 has the paper's half-degree spacing (about 3 km on the small Earth).
Run on a GPU node; the vertical sound waves are explicit, so the 100 m layers
need acoustic substeps of 0.2 s.  The mass fixer is off: the mass closes, or
fails to, by the core itself.
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

# Paper, half a degree, after 12 h at 300 m: figure titles (u', T' [K]) and
# Table 4 (T' of the lee vortices, N / S, and their longitude, |latitude|).
PAPER = {
    True: {
        "CAM-SE": dict(u=(-2.38, 2.37), T=(-2.51, 6.44), vortex=(6.44, 6.44, 238.0, 24.0)),
        "CAM-FV3": dict(u=(-2.48, 2.34), T=(-2.71, 6.74), vortex=(6.74, 6.74, 231.0, 23.5)),
        "CAM-MPAS": dict(u=(-2.54, 2.51), T=(-2.59, 7.91), vortex=(7.91, 7.86, 237.5, 25.0)),
        "GungHo": dict(u=(-1.56, 2.24), T=(-2.78, 6.14), vortex=(6.14, 6.14, 231.0, 27.0)),
    },
    False: {
        "CAM-SE": dict(u=(-2.35, 1.18)), "CAM-FV3": dict(u=(-2.03, 1.11)),
        "CAM-MPAS": dict(u=(-2.13, 1.14)), "GungHo": dict(u=(-2.19, 1.67)),
    },
}
LON = np.arange(140.0, 280.01, 0.5)
LAT = np.arange(-50.0, 50.01, 0.5)


def at_height(field, z_full, z):
    """Linear interpolation of ``field (n, nlev)`` to height ``z``; levels run
    from the top down.  Below the lowest level the lowest value is used."""
    z_up, f_up = z_full[:, ::-1], field[:, ::-1]
    k = np.clip((z_up < z).sum(1), 1, z_up.shape[1] - 1)
    i = np.arange(z_up.shape[0])
    w = np.clip((z - z_up[i, k - 1]) / (z_up[i, k] - z_up[i, k - 1]), 0.0, 1.0)
    return (1.0 - w) * f_up[i, k - 1] + w * f_up[i, k]


def measures(u, T, inside):
    """The paper's measures from ``u'`` and ``T'`` on ``(LAT, LON)``; ``inside``
    marks the orography at 300 m."""
    from scipy.ndimage import binary_dilation

    # Extrema leave out the orography and its nearest neighbours.
    far = ~binary_dilation(inside, np.ones((3, 3)))
    eq = LAT.size // 2
    out = {"u_min": u[far].min(), "u_max": u[far].max(),
           "T_min": T[far].min(), "T_max": T[far].max(),
           "jet_max": u[eq].max(), "jet_lon": LON[u[eq].argmax()],
           "upstream_min": u[eq, LON < 180.0].min()}
    wake = (LON >= 220.0) & (LON <= 260.0)
    for name, half in (("N", LAT > 0.0), ("S", LAT < 0.0)):
        box = T[np.ix_(half, wake)]
        j, i = np.unravel_index(box.argmax(), box.shape)
        out[f"vortex_{name}"] = (box[j, i], LON[wake][i], LAT[half][j])
    both = ~(inside | inside[::-1])
    for name, f in (("u", u), ("T", T)):      # Eq. 23
        out[f"asymmetry_{name}"] = np.abs(f - f[::-1])[both].mean()
    return out


def run(args):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import Delaunay

    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig, MPASCompressibleEulerModel,
        mpas_nh_energy_terms)
    from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import DCMIP2025_GAP_FLOW_PARAMS
    from legoesm.atmosphere.idealized.dcmip2025_tc2_mpas import (
        dcmip2025_gap_flow_damping, dcmip2025_gap_flow_init_mpas)
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.grids.voronoi import create_voronoi_mesh, reconstruct_cell_velocity

    set_policy(PrecisionPolicy.fp64())
    p = {**DCMIP2025_GAP_FLOW_PARAMS, "rotating": not args.no_rotation}
    state, hc, tm, mesh, base = dcmip2025_gap_flow_init_mpas(
        create_voronoi_mesh(args.level), p)
    dx = float(jnp.sqrt(4.0 * jnp.pi * mesh.radius ** 2 / mesh.nCells))
    config = MPASCompressibleEulerConfig(
        n_acoustic_substeps=args.substeps, sponge_coeff=0.0,
        nu_del4=dx ** 4 / (args.del4_hours * 3600.0), fix_mass=False)
    model = MPASCompressibleEulerModel(mesh, hc, tm, config, base_state=base)
    damping = dcmip2025_gap_flow_damping(state, mesh, tm, p)
    print(f"level {args.level}, {mesh.nCells} cells, dx {dx:.0f} m, {hc.n_levels} "
          f"layers to {hc.H:.1f} m, dt {args.dt} s, {config}", flush=True)

    z = np.asarray(tm.z_full_3d)
    lat, lon = (np.degrees(np.asarray(a, np.float64)) for a in (mesh.latCell, mesh.lonCell))
    lon = lon % 360.0
    window = (np.abs(lat) < 60.0) & (lon > 125.0) & (lon < 295.0)
    tri = Delaunay(np.c_[lon, lat][window])
    grid = np.meshgrid(LON, LAT)
    u_ref = p["u0"] * np.cos(np.radians(grid[1]))

    def remap(cells):
        return LinearNDInterpolator(tri, cells[window])(*grid)

    @jax.jit
    def cell_fields(s):
        u, _ = reconstruct_cell_velocity(s.u.data, mesh)
        fields = (s.u.data, s.w.data, s.theta_prime.data, s.rho_prime.data, s.tracers.data)
        phi, _, rho, theta, T = mpas_nh_energy_terms(fields, model._hc_dyn, tm, mesh, config)
        area = tm.jacobian[:, None] * hc.dz * mesh.areaCell[:, None]
        energy = jnp.sum(area * rho * (phi + constants.c_vd * T))
        # Overturning (wave breaking): theta falls with height, below the damping.
        falls = (theta[:, :-1] < theta[:, 1:]) & (tm.z_half_3d[:, 1:-1] < p["damping_base"])
        return u, T, jnp.max(jnp.abs(s.w.data)), jnp.sum(falls), energy

    out = {k: [] for k in ("hour", "mass", "energy", "w_max", "overturning", "u", "T")}

    def record(step):
        u, T, w_max, falls, energy = cell_fields(state)
        assert bool(jnp.isfinite(w_max)), f"not finite at step {step}"
        out["hour"].append(step * args.dt / 3600.0)
        out["mass"].append(float(model.compute_dry_mass(state)))
        out["energy"].append(float(energy))
        out["w_max"].append(float(w_max))
        out["overturning"].append(int(falls))
        u300, T300 = (remap(at_height(np.asarray(f), z, p["z_diagnostic"])) for f in (u, T))
        out["u"].append((u300 - u_ref) / u_ref)
        out["T"].append(T300 - p["T0"])
        print(f"{out['hour'][-1]:6.2f} h  mass-1 {out['mass'][-1] / out['mass'][0] - 1:+.2e}  "
              f"energy-1 {out['energy'][-1] / out['energy'][0] - 1:+.2e}  "
              f"max|w| {w_max:6.2f} m/s  overturning {int(falls)}  "
              f"{time.time() - start:7.0f} s", flush=True)

    start = time.time()
    n_steps, every = round(args.hours * 3600.0 / args.dt), round(3600.0 / args.dt)
    record(0)
    for step in range(1, n_steps + 1):
        state = model.step(state, args.dt, physics_fn=damping)
        if step % every == 0 or step == n_steps:
            record(step)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                         capture_output=True, text=True).stdout.strip()
    np.savez_compressed(
        args.output, z_s=remap(np.asarray(tm.z_s)), dx=dx, rotating=p["rotating"],
        config=str(config), args=str(vars(args)), sha=sha,
        **{k: np.asarray(v) for k, v in out.items()})


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm

    d = np.load(args.runs[0])
    rotating = bool(d["rotating"])
    fig = plt.figure(figsize=(13, 9), layout="constrained")
    axes = fig.subplots(2, 2)
    inside = d["z_s"] > 300.0
    # The paper's contour steps; blue-orange instead of its blue-red.
    for ax, key, levels, cmap, label in (
            (axes[0, 0], "u", np.arange(-2.0, 2.01, 0.5), "PuOr_r", "(u - u0) / u0"),
            (axes[0, 1], "T", np.arange(-1.0, 6.01, 1.0), "cividis", "T - 288 K [K]")):
        cm = plt.get_cmap(cmap)
        im = ax.contourf(LON, LAT, np.where(inside, np.nan, d[key][-1]), levels, cmap=cm,
                         norm=BoundaryNorm(levels, cm.N, extend="both"), extend="both")
        ax.contourf(LON, LAT, inside.astype(float), [0.5, 1.5], colors="0.5")
        fig.colorbar(im, ax=ax, label=label)
        ax.set(xlabel="longitude [deg]", ylabel="latitude [deg]",
               title=f"{label} at 300 m, hour {d['hour'][-1]:.0f}")
    colours = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
    ax = axes[1, 0]
    for path, colour in zip(args.runs, colours):
        r = np.load(path)
        ax.plot(LON, r["u"][-1][LAT.size // 2], color=colour,
                label=f"legoESM, {float(r['dx']) / 1000:.1f} km")
    if rotating:
        ax.axhspan(1.40, 1.56, color="0.8", label="largest value of the 4 models (read off Fig. 7b)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set(xlabel="longitude [deg]", ylabel="(u - u0) / u0", title="Along the equator at 300 m")
    ax.legend()
    rows = []
    for path in args.runs:
        r = np.load(path)
        m = measures(r["u"][-1], r["T"][-1], r["z_s"] > 300.0)
        n, s = m["vortex_N"], m["vortex_S"]
        rows.append([f"legoESM {float(r['dx']) / 1000:.1f} km",
                     f"{m['u_min']:.2f} / {m['u_max']:.2f}", f"{m['T_min']:.2f} / {m['T_max']:.2f}",
                     f"{n[0]:.2f} ({n[1]:.0f}, {n[2]:.0f})", f"{s[0]:.2f} ({s[1]:.0f}, {s[2]:.0f})"])
        print(path, str(r["sha"])[:10], "dry mass change",
              f"{r['mass'][-1] / r['mass'][0] - 1:+.2e}", m)
    for name, v in PAPER[rotating].items():
        t, x = v.get("T"), v.get("vortex")
        rows.append([name, "%.2f / %.2f" % v["u"], "%.2f / %.2f" % t if t else "",
                     f"{x[0]:.2f} ({x[2]:.0f}, {x[3]:.0f})" if x else "",
                     f"{x[1]:.2f} ({x[2]:.0f}, -{x[3]:.0f})" if x else ""])
    ax = axes[1, 1]
    ax.axis("off")
    table = ax.table(rows, colLabels=["model", "u' min / max", "T' min / max [K]",
                                      "N vortex T' (lon, lat)", "S vortex T' (lon, lat)"],
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.7)
    ax.set_title("Same measures: ours and the paper's half-degree models")
    fig.suptitle(f"DCMIP-2025 gap flow {'with' if rotating else 'without'} rotation, one run, "
                 f"dry mass change {d['mass'][-1] / d['mass'][0] - 1:+.1e} without a fixer")
    fig.savefig(args.figure, dpi=130)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--level", type=int, default=7, help="icosahedral bisection level")
    r.add_argument("--no-rotation", action="store_true", help="the paper's Omega = 0 configuration")
    r.add_argument("--hours", type=float, default=12.0)
    r.add_argument("--dt", type=float, default=6.0, help="time step [s]")
    r.add_argument("--substeps", type=int, default=30, help="acoustic substeps per stage")
    r.add_argument("--del4-hours", type=float, default=12.0,
                   help="del4 viscosity of the wind as dx^4 / this time")
    r.add_argument("--output", required=True)
    f = sub.add_parser("plot")
    f.add_argument("runs", nargs="+", help="run files; the maps show the first")
    f.add_argument("--figure", required=True)
    args = parser.parse_args(argv)
    {"run": run, "plot": plot}[args.command](args)


if __name__ == "__main__":
    main()
