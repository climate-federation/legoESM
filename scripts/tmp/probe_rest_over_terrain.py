"""Resting atmosphere over the DeepMIP Eocene terrain: spurious wind from the
pressure-gradient error of the deck's own MPAS dycore, ALL physics off.

Start: u = 0, tracers 0, isothermal T0, p_s = p_ref*exp(-phis/(R_d*T0)) (the
exact continuous rest state).  Prints, each model day, the max |edge-normal u|
over all edges and levels and where it sits (lat, lon, level, edge terrain).
Arms: 'max_s0' (the deck: binned_max, no smoothing), 'mean_s4' (binned, 4
passes, pre-binned_max), 'flat' (control: phis = 0, must stay at rest);
diagnostics on max_s0: '_nodiff' (every horizontal/vertical damping off),
'_sigma' (pure sigma levels), '_L6' (production mesh + dt); 'present_L5/L6'
(production present-day terrain on the deck / production mesh).

Pass/fail, fixed before running (votes me/GLM/codex, 2026-12-16): FAIL if
max_s0 day-5 max > 1.10 x its day-4 max, or > 2 x mean_s4's day-5 max, or
> 5 m/s.  T0 = 300 K.

Usage (one GPU): python scripts/tmp/probe_rest_over_terrain.py ARM DECK DAYS
"""
import importlib.util
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants

T0 = 300.0
_NODIFF = ["--a-h-scale", "0", "--hyperdiff-scale", "0", "--k-h-scale", "0",
           "--div-damp-scale", "0", "--mpas-div-damp4-scale", "0", "--mpas-nu-vert4-t", "0",
           "--mpas-sponge-del2-top-layers", "0"]
_L6 = ["--resolution", "6", "--dt", "112.5"]          # the production MPAS mesh and dt
ARMS = {"max_s0": [], "mean_s4": ["--geography-regrid", "binned", "--topo-smoothing", "4"],
        "flat": [], "max_s0_nodiff": _NODIFF, "max_s0_sigma": ["--vertical-coord", "sigma"],
        "max_s0_L6": _L6, "max_s0_sigma_nodiff": ["--vertical-coord", "sigma"] + _NODIFF,
        "max_s0_sb81": ["--vertical-form", "sb81_theta"],
        "max_s0_sb81_nodiff": ["--vertical-form", "sb81_theta"] + _NODIFF,
        "max_s0_nohyper": ["--hyperdiff-scale", "0"],
        "max_s0_nops": [], "max_s0_sb81_nops": ["--vertical-form", "sb81_theta"],
        "max_s0_logmean_nodiff": ["--vertical-form", "as83_logmean"] + _NODIFF,
        "max_s0_logmean_nohyper": ["--vertical-form", "as83_logmean", "--hyperdiff-scale", "0"], "present_L5": [], "present_L6": _L6}
# production present-day terrain (amip_production.ginsburg.sh ETOPO + AMIP_LAND_MASK,
# topo_smoothing default 4), through the driver's own --topography loader
ETOPO = "/burg-archive/glab/users/ac5006/legoESM/data/amip/etopo_0p25deg.nc"
SFTLF = "/burg-archive/glab/users/pg2328/legoESM/data/clm/sftlf_clm_1.9x2.5.nc"


def main(arm, deck, days):
    print("devices", jax.devices(), flush=True)
    spec = importlib.util.spec_from_file_location("rc", "scripts/run/run_coupled.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    d = rc.main(["--config", deck, "--output", tempfile.mkdtemp(), "--days", "1"] + ARMS[arm],
                build_only=True)
    d._atm.setup()
    a = d._atm
    model, s, mesh = a.model, a.state, a.grid
    dt = float(a.config.dycore.dt)
    if arm.endswith("_nops"):   # surface-pressure del4 off ONLY (no CLI flag; read at first trace)
        model.config = model.config._replace(nu_del4_ps=0.0)
    print(f"ARM {arm}: nu_del4 {model.config.nu_del4:.3e} nu_del4_ps {model.config.nu_del4_ps:.3e} "
          f"vertical_form {model.config.vertical_form}", flush=True)
    phis = s.phis.data if arm != "flat" else jnp.zeros_like(s.phis.data)
    if arm.startswith("present"):
        from legoesm.grids.topography import TopographyConfig, load_real_topography
        phis, _ = load_real_topography(mesh, config=TopographyConfig(
            source="file", path=ETOPO, smoothing_passes=4, land_mask_path=SFTLF))
        phis = jnp.asarray(phis, dtype=s.phis.data.dtype).reshape(s.phis.data.shape)
    s = s._replace(
        u=s.u.replace(data=jnp.zeros_like(s.u.data)),
        T=s.T.replace(data=jnp.full_like(s.T.data, T0)),
        p_s=s.p_s.replace(data=constants.p_ref * jnp.exp(-phis / (constants.R_d * T0))),
        phis=s.phis.replace(data=phis),
        tracers=None if s.tracers is None else {k: v.replace(data=jnp.zeros_like(v.data))
                                                 for k, v in s.tracers.items()})
    zc = np.asarray(phis) / constants.g
    coe = np.asarray(mesh.cellsOnEdge)
    z_edge = zc[coe].mean(axis=0) if coe.shape[0] == 2 else zc[coe].mean(axis=1)
    lat_e, lon_e = np.rad2deg(np.asarray(mesh.latEdge)), np.rad2deg(np.asarray(mesh.lonEdge))
    print(f"ARM {arm}: terrain max {zc.max():.1f} m, dt {dt:g} s, u shape {s.u.data.shape}, "
          f"nEdges {lat_e.size}, min p_s {float(jnp.min(s.p_s.data)) / 100:.1f} hPa", flush=True)
    per_day = int(round(86400.0 / dt))
    for n in range(1, int(days) * per_day + 1):
        s = model.step(s, dt)
        if n in (1, 10, 100, int(round(3600.0 / dt))) or n % per_day == 0:
            u = np.asarray(s.u.data)
            if not np.all(np.isfinite(u)):
                raise SystemExit(f"NaN/inf in u at step {n}")
            e_ax = 0 if u.shape[0] == lat_e.size else 1
            i = np.unravel_index(np.argmax(np.abs(u)), u.shape)
            e, k = i[e_ax], i[1 - e_ax]
            print(f"ARM {arm} step {n:5d} day {n * dt / 86400:6.3f}: max|u| {np.abs(u).max():.4e} m/s "
                  f"rms {np.sqrt(np.mean(u ** 2)):.3e} at lat {lat_e[e]:6.1f} lon {lon_e[e]:6.1f} "
                  f"level {k} edge terrain {z_edge[e]:6.0f} m", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
