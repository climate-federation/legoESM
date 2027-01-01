"""Heat, salt and volume drift of the cube ocean conservation fixer per call.

Steps an unforced, moving C12 duo-core ocean and records the fixer's input and
output on every step.  The budget of each call, ``out - old - expected``, is
computed here in NumPy float64 from the stored arrays, independent of the
model's own thickness and reduction code.

    JAX_ENABLE_X64=1 python ocean_fixer_storage_drift.py run --mode mixed --out a.npz
    JAX_ENABLE_X64=0 python ocean_fixer_storage_drift.py run --mode fp32  --out b.npz
    python ocean_fixer_storage_drift.py plot --main m.npz ... --fix f.npz ... --out fig.png
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

TRACERS = ("T", "S")


def content(eta, H, x, dz_ref, H_max, weight):
    """Global integral of ``x`` over z* layers [x m^3], float64."""
    f8 = np.float64
    h = np.asarray(dz_ref, f8) * ((np.asarray(eta, f8) + np.asarray(H, f8)) / f8(H_max))[..., None]
    return float(np.sum(np.asarray(weight, f8)[..., None] * h * np.asarray(x, f8)))


def sign_stats(err):
    """Mean, RMS, share of the majority sign, and |sum| / sum|.| (1 = one sign)."""
    err = np.asarray(err, np.float64)
    tot = np.sum(np.abs(err))
    return dict(mean=float(err.mean()), rms=float(np.sqrt(np.mean(err**2))),
                same_sign=float(max(np.mean(err > 0), np.mean(err < 0))),
                coherence=float(abs(err.sum()) / tot) if tot else 0.0)


def run(a):
    import jax
    import jax.numpy as jnp

    import legoesm.ocean.dynamics.ocean_model as om
    from legoesm.core.precision import PrecisionPolicy, set_module_override, set_policy
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    if jax.config.jax_enable_x64 != (a.mode != "fp32"):
        raise SystemExit("fp32 needs JAX_ENABLE_X64=0; the other modes need 1")
    # fp32_x64: policy fp32 with x64 on; fp32_omip: plus run_omip.py's fp64 sums
    base = a.mode.split("_")[0]
    set_policy(getattr(PrecisionPolicy, base)())
    if a.mode == "fp32_omip":
        set_module_override("ocean_diagnostics", accumulate="fp64")
    store = jnp.float64 if a.mode == "fp64" else jnp.float32
    grid = create_cubed_sphere(a.n, gnomonic="ed",
                               dtype=jnp.float32 if base == "fp32" else jnp.float64)
    z = create_ocean_z_star(a.nlev, H_max=4000.0)
    cfg = OceanConfig(barotropic_staggering="fv3_duo", n_barotropic_substeps=30,
                      use_conservation_fixer=a.fixer == "on")
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    lat, lon = np.asarray(grid.lat, np.float64), np.asarray(grid.lon, np.float64)
    m = np.asarray(st.land_mask.data, np.float64)
    wave = (np.cos(lat) ** 2 * np.sin(3 * lon) * m)[..., None]
    surf = np.linspace(1.0, 0.0, a.nlev)
    st = st._replace(
        T=st.T.replace(data=jnp.asarray(np.asarray(st.T.data, np.float64) + 2.0 * wave * surf)),
        S=st.S.replace(data=jnp.asarray(np.asarray(st.S.data, np.float64) + 0.3 * wave * surf)),
        eta=st.eta.replace(data=jnp.asarray(0.1 * wave[..., 0])))
    st = jax.tree.map(lambda x: x.astype(store) if isinstance(x, jax.Array)
                      and jnp.issubdtype(x.dtype, jnp.floating) else x, st)

    weight = np.asarray(grid.area, np.float64) * m
    dz = np.asarray(z.dz_ref, np.float64)
    H = np.asarray(st.H_bathy.data, np.float64)
    calls, real = [], om.ocean_conservation_fixer

    def recorded(new, old, *args, expected_dHeat=0.0, expected_dSalt=0.0):
        out = real(new, old, *args, expected_dHeat=expected_dHeat,
                   expected_dSalt=expected_dSalt)
        jax.debug.callback(lambda *v: calls.append(v),
                           old.eta.data, old.T.data, old.S.data,
                           out.eta.data, out.T.data, out.S.data,
                           jnp.asarray(expected_dHeat), jnp.asarray(expected_dSalt))
        return out

    def total(s, name):
        q, lo = getattr(s, name).data, getattr(s, f"{name}_lo")
        if lo is not None:      # what fp32 could not hold
            q = np.asarray(q, np.float64) + np.asarray(lo.data, np.float64)
        return content(s.eta.data, H, q, dz, z.H_max, weight)

    def integrate():
        model, s, rows = om.OceanModel(grid, z, cfg), st, []
        for _ in range(a.steps + 1):
            res = 0.0 if s.heat_residual is None else float(np.sum(
                weight * np.asarray(s.heat_residual.data, np.float64)))
            rows.append((total(s, "T"), total(s, "S"), res,
                         float(np.sum(weight * np.asarray(s.eta.data, np.float64)))))
            final, s = s, model.step(s, a.dt)
            jax.block_until_ready(s.T.data)
        return final, np.array(rows)

    plain, series = integrate()          # uninstrumented run
    om.ocean_conservation_fixer = recorded
    seen, _ = integrate()
    jax.effects_barrier()
    for f in ("T", "S", "eta"):          # recording must not change the answer
        if not np.array_equal(getattr(plain, f).data, getattr(seen, f).data):
            raise SystemExit(f"recording changed {f}")
    if not np.isfinite(series).all():
        raise SystemExit("run went non-finite")
    err = []
    for e0, T0, S0, e1, T1, S1, dH, dS in calls[:a.steps]:
        c = lambda e, x: content(e, H, x, dz, z.H_max, weight)  # noqa: E731
        err.append((c(e1, T1) - c(e0, T0) - float(dH), c(e1, S1) - c(e0, S0) - float(dS),
                    float(np.sum(weight * (np.asarray(e1, np.float64) - np.asarray(e0, np.float64))))))
    sha = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(Path(om.__file__).parent),
                          "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    err = np.array(err).reshape(-1, 3)
    np.savez(a.out, err=err, series=series, area=weight.sum(), dt=a.dt, n=a.n, nlev=a.nlev,
             mode=a.mode,
             fixer=a.fixer, sha=sha, dtype=str(plain.T.data.dtype),
             umax=float(np.max(np.abs(np.asarray(plain.u.data)))))
    print(f"{a.mode} fixer={a.fixer} sha={sha[:10]} T={plain.T.data.dtype} module={om.__file__}")
    print(f"  |u|max={np.max(np.abs(np.asarray(plain.u.data))):.3g} m/s calls={len(err)}")
    d = series[-1] - series[0]
    print(f"  {a.steps}-step change: T {d[0]:+.3e}  T+residual {d[0] + d[2]:+.3e} K m^3"
          f"  S {d[1]:+.3e}  eta {d[3]:+.3e} m^3")
    for i, n in enumerate(("heat", "salt", "volume")):
        if len(err):
            s = sign_stats(err[:, i])
            print(f"  fixer {n}: " + "  ".join(f"{k}={v:+.3e}" for k, v in s.items())
                  + f"  sum={err[:, i].sum():+.3e}")


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from legoesm import constants

    colour = {"fp64": "#000000", "mixed": "#0072B2", "fp32": "#D55E00",
              "fp32_x64": "#E69F00", "fp32_omip": "#009E73"}
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True, constrained_layout=True)
    runs = set()
    for files, ls, tag in ((a.main, "-", "main"), (a.fix, "--", "this PR")):
        for f in files:
            d = np.load(f)
            mode, err = str(d["mode"]), d["err"]
            n = len(d["series"]) - 1
            runs.add((int(d["n"]), int(d["nlev"]), float(d["dt"]), n))
            x = np.arange(1, n + 1)
            wm2 = constants.rho_ocean * constants.c_sw / (float(d["area"]) * float(d["dt"]))
            gm2 = constants.rho_ocean / float(d["area"])          # psu m^3 -> g salt / m^2
            for j, scale in enumerate((wm2, gm2)):
                kw = dict(color=colour[mode], ls=ls, lw=1.5, label=f"{tag}, {mode}")
                if len(err):            # no calls with the fixer off
                    ax[0, j].plot(x, err[:, j] * scale, **kw)
                ser = d["series"][:, j] + (d["series"][:, 2] if j == 0 else 0.0)
                ax[1, j].plot(x, np.abs(ser[1:] - ser[0]) * scale, **kw)
    ax[0, 0].set(title="Heat: error of each fixer call", ylabel="W m$^{-2}$ (ocean mean)")
    ax[0, 1].set(title="Salt: error of each fixer call", ylabel="g m$^{-2}$ per step")
    ax[1, 0].set(title="Heat: |change of stored T + residual| (friction included)", ylabel="W m$^{-2}$ x steps", xlabel="step")
    ax[1, 1].set(title="Salt: |change of the stored state|", ylabel="g m$^{-2}$", xlabel="step")
    for p in ax[0]:
        p.axhline(0, color="0.7", lw=0.8, zorder=0)
    for p in ax[1]:
        p.set_yscale("log")
    ax[0, 0].legend(fontsize=8)
    if len(runs) != 1:
        raise SystemExit(f"runs differ in (n, nlev, dt, steps): {sorted(runs)}")
    n, nlev, dt, steps = runs.pop()
    fig.suptitle(f"Ocean conservation fixer, synthetic unforced C{n} L{nlev} ocean, dt {dt:g} s, {steps} steps")
    fig.savefig(a.out, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=("fp64", "mixed", "fp32", "fp32_x64", "fp32_omip"),
                   required=True)
    r.add_argument("--fixer", choices=("on", "off"), default="on")
    r.add_argument("--n", type=int, default=12)
    r.add_argument("--nlev", type=int, default=8)
    r.add_argument("--steps", type=int, default=100)
    r.add_argument("--dt", type=float, default=600.0)
    r.add_argument("--out", required=True)
    q = sub.add_parser("plot")
    q.add_argument("--main", nargs="+", required=True)
    q.add_argument("--fix", nargs="+", required=True)
    q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    (run if a.cmd == "run" else plot)(a)


if __name__ == "__main__":
    main()
