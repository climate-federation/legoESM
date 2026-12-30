"""Dynamics-only advance of ERA5 states on the MPAS, lat-lon or spectral core.

The same measurement as ``bench_fv3_duo_era5_nh_3h.py`` (the FV3 cube) for the
three hydrostatic cores that take any hybrid level table: physics off, water
vapour a passive tracer, FV3's 64-level GFS table, one device.

* Numerics: each core's PRODUCTION set.  Its AMIP deck is resolved by
  ``run_amip``'s own parser and the dycore block goes through the driver's
  factory, which scales the diffusion with the grid and ``--dt``.
* Start: the training converters (``era5_to_state``) on ERA5's own surface
  height, smoothed by ``era5_terrain_product``; built in fp64 and rounded once,
  so both precisions start from the same state.
* Vapour is carried as ``TRACER``, not as ``q_v``: all three cores tie
  buoyancy and the dry-mass fixer to the NAME ``q_v``, so only another name is
  passive (the FV3 runner's ``zvir = 0``).

Several ``--date`` / ``--era5-zarr`` pairs share one compiled step; each prints
its own lines and gets its own file.

Prints ``[CONFIG] [ADVANCE] [MEMORY] [BUDGET]`` lines and writes ``--out``, an
npz (several dates: a directory of ``<date>.npz``) with one row per cell and
levels top-down: ``lat_deg``, ``lon_deg``, ``area_m2``, ``surface_height_m``,
``ak_pa``, ``bk``; ``in_*`` (start) and ``out_*`` (end) of ``ps`` [Pa],
``u``/``v`` (eastward/northward at the cell centre) [m/s], ``T`` [K], ``q``
[kg/kg] as float32; ``settings`` as JSON.
Two things to know when scoring:

* The cell-centre wind AT a pole is not usable (the states are right): MPAS gives
  zero cross-polar wind in the pole cell, lat-lon half of ``v`` in the first row.
* On the spectral core ``in_q`` still holds scales finer than the truncation (T,
  u, v and ps do not); the core's tracer filter removes them in the first step,
  so ``out_q - in_q`` is not a 3 h tendency.

A non-finite state writes nothing and makes the exit code 2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # ``scripts`` is a package of the checkout only

DECKS = {
    "mpas_h": "amip_production.yaml",
    "latlon": "amip_production_latlon48.yaml",
    "spectral_h": "amip_production_spectral_t31.yaml",
}
# Non-water name that every core still treats as a per-mass tracer (conserving
# borrow; on MPAS eligible for the log-form vertical filter q_v runs).
TRACER = "o3_ifs"
KM = 64
REAL = {"fp32": jnp.float32, "fp64": jnp.float64}


def set_precision(core, precision):
    """Policy and x64 flag.  x64 stays on in fp32 (fp64 mass sums; the Gaussian
    grid requires it) except on lat-lon, whose mass fixer would then promote
    p_s and the tracers to fp64 (``runtime.config.bootstrap`` does not turn x64
    on for fp32 either)."""
    from legoesm.runtime.precision import apply_precision

    jax.config.update("jax_enable_x64", (core, precision) != ("latlon", "fp32"))
    apply_precision(precision)


def levels(dtype):
    """FV3's 64-level GFS table, p = ak + bk ps, as the cores' coordinate."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import duo_eta_table
    from legoesm.grids.vertical import create_hybrid_coordinate

    from legoesm import constants

    ak, bk, _ = duo_eta_table("fv3_l64_gfs", KM)
    return create_hybrid_coordinate(KM, ak / constants.p_ref, bk, dtype=dtype)


def make_config(core, resolution, dt, precision):
    """The core's production deck, physics and column lane off."""
    from legoesm.driver.config import normalize_grid_type
    from legoesm.driver.run_config_yaml import load_yaml_config

    from scripts.run.run_amip import build_arg_parser, build_config_from_args

    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(ROOT / "config" / "amip" / DECKS[core], parser))
    deck = build_config_from_args(parser.parse_args([]))
    dycore = deck.dycore._replace(dt=dt, column_lane=False)
    if core == "mpas_h":
        dycore = dycore._replace(mpas_vert4_log_form_tracers=(TRACER,))  # deck: (q_v,)
    if core == "spectral_h":
        # The bare core has no energy fixer (only its column lane does).  The
        # deck's top sponge is stated as a rule ~ dx^2/dt; carry it by that rule.
        dx_ratio = (deck.grid.resolution + 1) / (resolution + 1)
        dycore = dycore._replace(
            energy_fixer=False,
            spectral_sponge_nu_top_m2s=deck.dycore.spectral_sponge_nu_top_m2s
            * dx_ratio**2 * deck.dycore.dt / dt,
        )
    grid = deck.grid._replace(
        grid_type=normalize_grid_type(deck.grid.grid_type), resolution=resolution, nlev=KM
    )
    off = ("radiation", "convection", "microphysics", "turbulence", "gravity_wave_drag")
    return deck._replace(
        grid=grid, dycore=dycore, precision=precision, **dict.fromkeys(off, "none")
    )


def make_grid(config, precision):
    """The core's grid in the active policy's precision (``set_precision``)."""
    from legoesm.grids.factory import create_grid

    kind = config.grid.grid_type
    kw = {"run_dtype": REAL[precision]} if kind == "gaussian" else {}
    return create_grid(kind, config.grid.resolution, **kw)


def cast(state, precision):
    real = REAL[precision]
    cplx = jnp.result_type(real, jnp.complex64)
    return jax.tree.map(lambda a: a.astype(cplx if jnp.iscomplexobj(a) else real), state)


def start_state(core, era5, grid, sigma):
    """ERA5 on the core's own grid, winds and variables."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import hydrostatic_to_facewind
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState
    from legoesm.training import era5_to_state as ingest
    from legoesm.training.neural_gcm_spectral import carry_to_spectral_state

    convert = {
        "mpas_h": ingest.era5_to_mpas_carry,
        "latlon": ingest.era5_to_latlon_carry,
        "spectral_h": ingest.era5_to_spectral_carry,
    }[core]
    carry = convert(era5, grid, sigma, target_phis=ingest.era5_terrain_product(era5, grid))
    tracers = {TRACER: Field(data=carry.q_v, name=TRACER, units="kg/kg")}
    if core == "spectral_h":
        state = carry_to_spectral_state(carry, grid, include_tracers=False)
        state = state._replace(tracers=tracers)
    else:
        names = ("u", "T", "p_s", "phis") + (("v",) if core == "latlon" else ())
        state = HydrostaticState(
            **{k: Field(data=getattr(carry, k), name=k) for k in names}, tracers=tracers
        )
        if core == "latlon":  # native face winds, lifted once
            state = hydrostatic_to_facewind(state, grid)
    return state


def check_dtypes(state, precision, when):
    """Refuse unless every state array carries the requested precision."""
    real = REAL[precision]
    ok = {np.dtype(real), np.dtype(jnp.result_type(real, jnp.complex64))}
    leaves = jax.tree_util.tree_leaves_with_path(state)
    bad = {jax.tree_util.keystr(p).removesuffix("[<flat index 0>]"): str(a.dtype)
           for p, a in leaves if a.dtype not in ok}
    if bad or not leaves:
        raise SystemExit(f"[DTYPE] {precision} is not supported by this core: {when} its state "
                         f"holds {bad}")
    return sorted({str(a.dtype) for _, a in leaves})


def cell_fields(core, state, grid, sigma):
    """Fields at the cell centres, one row per cell: ``ps, u, v, T, q, phis``
    and ``ke`` [J/kg], the kinetic energy in the core's own discrete form."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import latlon_trisk_kinetic_energy
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        face_to_cell_winds,
        latlon_face_ke_weights,
    )
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    from legoesm.grids.voronoi import reconstruct_cell_velocity

    if core == "spectral_h":
        g = spectral_pe_to_grid(state, grid, sigma)
        f = {k: g[k] for k in ("u", "v", "T", "phis")} | {"ps": g["p_s"]}
        f["ke"] = 0.5 * (f["u"] ** 2 + f["v"] ** 2)
    else:
        f = {"T": state.T.data, "phis": state.phis.data, "ps": state.p_s.data}
        if core == "mpas_h":
            f["u"], f["v"] = reconstruct_cell_velocity(state.u.data, grid)
            f["ke"] = kinetic_energy_cell_3d(state.u.data, grid)
        else:
            face = state.u_f.data, state.v_f.data
            f["u"], f["v"] = face_to_cell_winds(*face)
            f["ke"] = latlon_trisk_kinetic_energy(*face, *latlon_face_ke_weights(grid), grid.area)
    f["q"] = state.tracers[TRACER].data
    ndim = f["ps"].ndim
    return {k: np.asarray(a).reshape((-1,) + a.shape[ndim:]) for k, a in f.items()}


def budgets(f, area):
    """fp64 totals over the grid's own cell areas, whatever the run's precision:
    dry-air and vapour mass [kg], total energy [J] (the energy fixers' form)."""
    from legoesm.core.column_integrals import column_mass_integral
    from legoesm.core.conservation import dry_surface_pressure, dycore_column_energy

    from legoesm import constants

    with jax.enable_x64(True):
        sigma, w = levels(jnp.float64), jnp.asarray(area, jnp.float64)
        f = {k: jnp.asarray(a, jnp.float64) for k, a in f.items()}
        dp = sigma.layer_thickness_dp(f["ps"])
        column = {
            "dry_mass": dry_surface_pressure(f["ps"], {"q_v": f["q"]}, sigma) / constants.g,
            "vapour_mass": column_mass_integral(f["q"], f["ps"], None, dp=dp),
            "energy": dycore_column_energy(f["T"], f["ke"], dp, f["phis"], f["ps"]),
        }
        return {k: float(jnp.sum(c * w)) for k, c in column.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--core", choices=sorted(DECKS), required=True)
    ap.add_argument("--era5-zarr", required=True, nargs="+", help="one store per --date")
    ap.add_argument("--date", required=True, nargs="+", help="YYYY-MM-DDTHH, a time in its store")
    ap.add_argument("--resolution", type=int, required=True,
                    help="mpas_h: subdivision level; latlon: n_lat; spectral_h: truncation")
    ap.add_argument("--dt", type=float, required=True, help="time step [s]")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--hybrid-implicit", action="store_true",
                    help="experimental dry fp64 hybrid Rosenbrock step; enables energy return")
    ap.add_argument("--precision", choices=sorted(REAL), required=True)
    ap.add_argument("--out", required=True, help="npz to write; several dates: a directory")
    args = ap.parse_args(argv)
    if args.hybrid_implicit and (args.core != "spectral_h" or args.precision != "fp64"):
        ap.error("--hybrid-implicit requires --core spectral_h --precision fp64")
    many = len(args.date) > 1
    if len(args.date) != len(args.era5_zarr) or len(set(args.date)) != len(args.date):
        ap.error("give one --era5-zarr per --date, and every date once")
    n_steps = round(args.hours * 3600.0 / args.dt)
    if n_steps < 1 or abs(n_steps * args.dt - args.hours * 3600.0) > 1e-9:
        raise SystemExit(f"--dt {args.dt} does not divide {args.hours} h")
    (Path(args.out) if many else Path(args.out).parent).mkdir(parents=True, exist_ok=True)
    set_precision(args.core, "fp64")

    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.io.git_provenance import git_provenance
    from legoesm.training.era5_to_state import load_era5_ic, open_era5_zarr

    config = make_config(args.core, args.resolution, 60. if args.hybrid_implicit else args.dt, args.precision)
    grid = make_grid(config, "fp64")
    starts, read_s, start_s = [], [], []
    for date, store in zip(args.date, args.era5_zarr):
        when = np.datetime64(f"{date}:00")
        if when not in open_era5_zarr(store).time.values:
            raise SystemExit(f"{date} is not a time in {store}; the loader would "
                             "silently take the nearest one")
        t0 = time.perf_counter()
        era5 = load_era5_ic(store, *when.astype("datetime64[s]").item().timetuple()[:4])
        t1 = time.perf_counter()
        starts.append(jax.device_get(
            cast(start_state(args.core, era5, grid, levels(jnp.float64)), args.precision)))
        read_s.append(t1 - t0)
        start_s.append(time.perf_counter() - t1)
    t2 = time.perf_counter()
    set_precision(args.core, args.precision)
    if args.precision != "fp64":
        grid = make_grid(config, args.precision)
    sigma = levels(REAL[args.precision])
    model = create_atmosphere_dycore(config, grid, sigma)
    if args.hybrid_implicit:
        from legoesm.atmosphere.dynamics.gcm.spectral_pe import SpectralPrimitiveEquationModel
        model = SpectralPrimitiveEquationModel(grid, sigma, model.config._replace(energy_fixer=True))
    if getattr(model, "effective_dt", args.dt) != args.dt:
        raise SystemExit(f"the core clamps --dt {args.dt} to {model.effective_dt} s on this grid")
    t3 = time.perf_counter()

    prov = git_provenance(sys.modules[type(model).__module__].__file__)
    if prov.root != git_provenance(__file__).root:
        raise SystemExit(f"the imported core comes from another checkout, {prov.root}")
    settings = {
        **vars(args), "steps": n_steps, "levels": KM, "deck": DECKS[args.core],
        "cells": int(np.size(grid.grid_area)), "tracer": TRACER,
        "x64": bool(jax.config.jax_enable_x64), "commit": prov.commit, "dirty": prov.dirty,
        "device": jax.devices()[0].device_kind, "jax": jax.__version__,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("JAX_", "LEGOESM_", "XLA_"))},
        "config": model.config._asdict(),
        "read_s": read_s, "start_state_s": start_s, "model_s": t3 - t2,
    }
    print("[CONFIG]", json.dumps(settings, default=str), flush=True)

    area = np.asarray(grid.grid_area).reshape(-1)
    failed = 0
    for i, (date, state) in enumerate(zip(args.date, starts)):
        out = Path(args.out) / f"{date}.npz" if many else Path(args.out)
        failed += advance(args, model, grid, sigma, area, jax.device_put(state),
                          {**settings, "start": date}, n_steps, out, compile_step=i == 0)
    return 2 if failed else 0


def advance(args, model, grid, sigma, area, state, settings, n_steps, out, compile_step):
    """Advance one start, print its lines, write ``out``.  True = non-finite."""
    from legoesm import constants
    from scripts.bench.metadata import state_all_finite

    step = model.step_hybrid_implicit if args.hybrid_implicit else model.step
    settings["dtypes_start"] = check_dtypes(state, args.precision, "at the start")
    first = cell_fields(args.core, state, grid, sigma)
    before = budgets(first, area)

    def peak():
        return (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use")

    peak_start = peak()  # the fp64 start states count too: the process keeps one maximum
    if model.config.anchor_mass_to_initial:  # else the fixer keeps the first start's air mass
        model.reset_target_mass()
    compile_s = None
    if compile_step:
        t0 = time.perf_counter()
        check_dtypes(jax.block_until_ready(step(state, args.dt)), args.precision,
                     "after 1 step")
        compile_s = time.perf_counter() - t0
    steps_s = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        state = jax.block_until_ready(step(state, args.dt))
        steps_s.append(time.perf_counter() - t0)
    settings["dtypes_end"] = check_dtypes(state, args.precision, "at the end")
    if not state_all_finite(state):
        print(f"[ADVANCE] {settings['start']} NONFINITE after {n_steps} steps", flush=True)
        return True
    last = cell_fields(args.core, state, grid, sigma)
    after = budgets(last, area)
    drift = {k: after[k] / before[k] - 1.0 for k in before}
    settings.update(compile_and_first_step_s=compile_s, steps_s=steps_s, totals_start=before,
                    relative_change=drift, peak_bytes_before_steps=peak_start,
                    peak_bytes_in_use=peak())

    compiled = "compiled before" if compile_s is None else f"compile+first step {compile_s:.1f} s"
    print(f"[ADVANCE] {settings['start']} model={args.core} resolution={args.resolution} "
          f"cells={settings['cells']} levels={KM} precision={args.precision} "
          f"{settings['dtypes_start']} -> {settings['dtypes_end']} device={settings['device']} "
          f"dt={args.dt} steps={n_steps}: {sum(steps_s):.3f} s wall per {args.hours:g} h "
          f"simulated ({compiled}, excluded); per step p50 {1e3 * np.median(steps_s):.2f} "
          f"max {1e3 * max(steps_s):.2f} ms", flush=True)
    print(f"[MEMORY] peak bytes in use {settings['peak_bytes_in_use']}, before the first step "
          f"{peak_start} (None = the backend reports none)", flush=True)
    print("[BUDGET] relative change start -> end: "
          + " ".join(f"{k} {v:+.3e}" for k, v in drift.items()), flush=True)

    ak_pa, bk = (np.asarray(a, np.float64) for a in (sigma.A_half * sigma.p_ref, sigma.B_half))
    np.savez(
        out,
        lat_deg=np.rad2deg(np.asarray(grid.grid_lat, np.float64)).reshape(-1),
        lon_deg=np.rad2deg(np.asarray(grid.grid_lon, np.float64)).reshape(-1),
        area_m2=area, surface_height_m=(first["phis"] / constants.g).astype(np.float32),
        ak_pa=ak_pa, bk=bk, settings=json.dumps(settings, default=str),
        **{f"{tag}_{k}": f[k].astype(np.float32)
           for tag, f in (("in", first), ("out", last)) for k in ("ps", "u", "v", "T", "q")},
    )
    print(f"[OUT] {out}", flush=True)
    return False


if __name__ == "__main__":
    raise SystemExit(main())
