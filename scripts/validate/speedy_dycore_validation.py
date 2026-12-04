"""SPEEDY dycore validation runs (docs/speedy_dycore.md), fp64 CPU.

    held_suarez  : T30L8 Held-Suarez (1994) climate; zonal-mean u/T over a window
    jw_steady    : JW-family steady state (DCMIP-2016 / Ullrich 2014, unperturbed)
    jw_baroclinic: the same with its 1 m/s perturbation (baroclinic wave)

Writes ``<out>/<case>.npz`` + ``<case>.json`` with git SHA and every flag.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (  # noqa: E402
    isothermal_rest_state_spectral, spectral_pe_to_grid)


def _sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _zonal(gp):
    return {k: np.asarray(gp[k]).mean(axis=1) for k in ("u", "v", "T")} | {
        "p_s": np.asarray(gp["p_s"]).mean(axis=1)}


def run_held_suarez(days, spinup, out, n_max=30):
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_forcing_spectral)
    grid = sp.create_speedy_grid(n_max)
    sigma = sp.speedy_sigma_coordinate(8)
    model = sp.SpeedyPrimitiveEquationModel(grid, sigma)
    dt = sp.SPEEDY_T30_DT
    # SPEEDY's own rest atmosphere (stratosphere 216 K) + the HS lanes' 1 K
    # lowest-level noise.  NOT the matrix's isothermal 300 K start: 83 K above
    # SPEEDY's top-level Tref (217 K), which the semi-implicit scheme cannot
    # take (Simmons, Hoskins & Burridge 1978 instability; docs/speedy_dycore.md).
    s = sp.speedy_rest_state(grid, sigma)
    noise = isothermal_rest_state_spectral(grid, sigma, T_init=0.0)
    s = s._replace(T_hat=s.T_hat.replace(data=s.T_hat.data + noise.T_hat.data))
    n = int(round(days * 86400 / dt))
    every = int(round(86400 / dt))
    if not any(i * dt / 86400 > spinup for i in range(every, n + 1, every)):
        raise ValueError(f"no daily sample after spinup={spinup} d in {days} d")
    acc, n_acc, series = None, 0, []
    t0 = time.time()
    m0 = float(sp.speedy_global_mass(s, grid))
    for i in range(1, n + 1):
        s = model.step(s, dt, physics_fn=held_suarez_forcing_spectral)
        if i % every == 0:
            gp = spectral_pe_to_grid(s, grid, sigma)
            day = i * dt / 86400
            vmax = float(jnp.sqrt(gp["u"] ** 2 + gp["v"] ** 2).max())
            if not np.isfinite(vmax):
                raise RuntimeError(f"non-finite at day {day}")
            series.append((day, vmax, float(sp.speedy_global_mass(s, grid)) / m0 - 1))
            if day > spinup:
                z = _zonal(gp)
                acc = z if acc is None else {k: acc[k] + z[k] for k in z}
                n_acc += 1
            if int(day) % 50 == 0:
                print(f"day {day:.0f} max|v| {vmax:.1f} mass {series[-1][2]:.2e} "
                      f"wall {time.time() - t0:.0f}s", flush=True)
    clim = {k: v / n_acc for k, v in acc.items()}
    lat = np.degrees(np.asarray(grid.lat))
    u = clim["u"]
    k, j = np.unravel_index(np.argmax(u), u.shape)
    summary = dict(case="held_suarez", config=model.config._asdict(),
                   radius=grid.radius, omega=grid.omega, days=days, spinup=spinup, n_avg=n_acc,
                   u_max=float(u.max()), u_max_lat=float(lat[k]),
                   u_max_sigma=float(np.asarray(sigma.sigma_full)[j]),
                   T_sfc_eq=float(clim["T"][np.argmin(abs(lat)), -1]),
                   T_sfc_pole=float(clim["T"][0, -1]),
                   mass_drift_end=series[-1][2],
                   mass_drift_max=float(max(abs(x[2]) for x in series)))
    np.savez(out / "held_suarez.npz", lat=lat, sigma=np.asarray(sigma.sigma_full),
             series=np.asarray(series), **{f"zm_{k}": v for k, v in clim.items()})
    return summary


def run_jw(out, baroclinic, days):
    """The repo's Jablonowski-Williamson-family case: the DCMIP-2016
    (Ullrich et al. 2014) balanced jet, unperturbed (steady) or perturbed
    (baroclinic wave), built by the atmosphere matrix's SPEEDY lane
    (``_speedy_lane``: legoESM constants, in which the analytic state is
    balanced; SPEEDY numerics unchanged)."""
    import importlib.util
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "_atm_matrix", root / "scripts/matrix/run_atmosphere_test_matrix.py")
    mx = importlib.util.module_from_spec(spec)
    sys.modules["_atm_matrix"] = mx       # dataclasses resolve their module
    spec.loader.exec_module(mx)
    case = "baroclinic" if baroclinic else "baroclinic_steady"
    tc = next(t for t in mx._build_test_matrix()
              if t.grid_type == "speedy" and t.case == case)
    (grid, sigma, dt, model, s0, step_fn, _, _, _) = mx._speedy_lane(tc)
    cfg = model.config
    s = s0
    n = int(round(days * 86400 / dt))
    every = int(round(86400 / dt))
    g0 = spectral_pe_to_grid(s0, grid, sigma)
    rows = []
    for i in range(1, n + 1):
        s = step_fn(s, dt)
        if i % every == 0:
            gp = spectral_pe_to_grid(s, grid, sigma)
            w = np.asarray(grid.weights)[:, None] / 2 / grid.n_lon
            du = np.asarray(gp["u"] - g0["u"])
            l2u = float(np.sqrt((w[..., None] * du ** 2).sum() / sigma.n_levels))
            ps = np.asarray(gp["p_s"])
            rows.append((i * dt / 86400, l2u, float(ps.min()), float(ps.max()),
                         float(np.asarray(gp["u"]).max())))
            print(f"day {rows[-1][0]:.0f} l2(u-u0) {l2u:.3e} ps [{ps.min():.1f}, "
                  f"{ps.max():.1f}]", flush=True)
    name = "jw_baroclinic" if baroclinic else "jw_steady"
    np.savez(out / f"{name}.npz", rows=np.asarray(rows),
             ps=np.asarray(spectral_pe_to_grid(s, grid, sigma)["p_s"]),
             lat=np.degrees(np.asarray(grid.lat)), lon=np.degrees(np.asarray(grid.lon)))
    return dict(case=name, days=days, final=rows[-1], u0_max=float(np.asarray(g0["u"]).max()),
                config=cfg._asdict(), radius=grid.radius, omega=grid.omega)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["held_suarez", "jw_steady", "jw_baroclinic"])
    p.add_argument("--days", type=float, required=True)
    p.add_argument("--spinup", type=float, default=200.0)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.case == "held_suarez" and not a.days > a.spinup:
        p.error("held_suarez needs --days > --spinup (empty averaging window)")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.case == "held_suarez":
        summ = run_held_suarez(a.days, a.spinup, a.out)
    else:
        summ = run_jw(a.out, a.case == "jw_baroclinic", a.days)
    summ |= dict(git_sha=_sha(), argv=vars(a) | {"out": str(a.out)})
    (a.out / f"{a.case}.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, default=str))


if __name__ == "__main__":
    main()
