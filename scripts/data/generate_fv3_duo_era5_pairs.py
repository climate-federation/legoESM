#!/usr/bin/env python
"""Dycore-only training pairs for the SFNO emulator: an ERA5 analysis on the
FV3 duo cube, advanced by the non-hydrostatic core alone (no physics).

One Zarr store per start time, ``<out-dir>/<YYYY-MM-DDTHH>.zarr``:

* ``in_*`` / ``out_*``  (cell, plev): the state at t0 and at t0 + ``--hours``
  on pressure levels (``ps`` z t u v w q; NaN outside the column), fp32;
* ``in_state_*`` / ``state_*``: the full native model-level state at t0 and at
  t0 + ``--hours`` exactly as the dycore carries it (halo included), fp32; the
  sha256 of the input's fp64 bytes is in the attrs;
* ``grid_static.npz`` (once per directory): cell longitude, latitude, area,
  surface height and the level table;
* attrs: fp64 global budgets (mass, vapour, energy, angular momentum) at
  both ends, per-stage wall times, the configuration and the git sha.

The run is fp64.  Reader, state build, budgets and interpolation are the
3 h probe's (``scripts/bench/bench_fv3_duo_era5_nh_3h.py``).  Start times
are ``--first`` + k ``--gap-hours``; a job array splits them with
``--shard i --n-shards N`` (every N-th time, so each shard spans all years);
``--years`` keeps only the start times in those years (before sharding).
Existing stores are skipped, so a resubmitted array resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent


def _script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


probe = _script(_HERE.parent / "bench" / "bench_fv3_duo_era5_nh_3h.py")


def start_times(first, last, gap_hours, years=None):
    """``first``, ``first`` + gap, ... up to and excluding ``last``; only those
    in ``years`` when given."""
    t = np.arange(np.datetime64(first, "h"), np.datetime64(last, "h"),
                  np.timedelta64(int(gap_hours), "h"))
    return t if years is None else t[np.isin(t.astype("datetime64[Y]").astype(int) + 1970, years)]


def manifest_times(path, delta_t_k):
    """Pinned, arbitrary training starts; shifts retain their base parents.

    Accept the reviewed round-3 ``rows`` format, including held-out entries
    for split auditing; only training entries of the requested shift run.
    The whole file's bytes are part of the output-directory identity.
    """
    from scripts.validate.sfno_round3_controls import validate_dates
    raw = Path(path).read_bytes()
    rows = json.loads(raw)["rows"]
    for row in rows:
        value = row['start']
        t = np.datetime64(value, 'h')
        if np.isnat(t) or str(t) != value:
            raise ValueError('manifest starts must be canonical YYYY-MM-DDTHH')
    validate_dates(rows)
    times = np.asarray([np.datetime64(r['start'], 'h') for r in rows
                        if r['split'] == 'train' and r['shift_k'] == delta_t_k])
    if not len(times):
        raise ValueError('manifest has no training starts for requested shift')
    return np.sort(times), hashlib.sha256(raw).hexdigest()


def select_times(args):
    """Resolve one explicit schedule before writing files or building a model."""
    if args.date_manifest is not None:
        if any(v is not None for v in (args.first, args.last, args.gap_hours, args.years)):
            raise ValueError('date manifest cannot be combined with lattice/year options')
        times, sha = manifest_times(args.date_manifest, args.delta_t_k)
        return times, {'date_manifest_sha256': sha, 'manifest_starts': times.astype(str).tolist()}
    if any(v is None for v in (args.first, args.last, args.gap_hours)):
        raise ValueError('supply date manifest OR first/last/gap-hours')
    return start_times(args.first, args.last, args.gap_hours, args.years), {}


def make_sample(dyn, view, ic, dt, n_steps, plevs_pa, *, native_budget_audit=False):
    """Advance ``ic`` and return ``(dataset, attrs)``; None when the run goes
    non-finite."""
    import jax
    import xarray as xr
    t0 = time.perf_counter()
    b0, p0 = probe.budgets(dyn, ic, view), probe.pressure_levels(dyn, ic, view, plevs_pa)
    digest = hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves({"state": ic["state"], "q": ic["q"]}):
        digest.update(np.ascontiguousarray(np.asarray(leaf, dtype=np.float64)).tobytes())
    t1 = time.perf_counter()
    b = ic
    audit = []
    if native_budget_audit:
        from scripts.validate.sfno_round4_controls import native_step_budget, precision_receipt
        precision = precision_receipt(dyn, ic)
    previous = b0
    for step in range(n_steps):
        b = dyn.step(b, dt)
        if native_budget_audit:
            current = probe.budgets(dyn, b, view)
            audit.append(native_step_budget(dyn, b, view, previous, current, step + 1, dt))
            previous = current
    jax.block_until_ready(b)
    t2 = time.perf_counter()
    if not probe._finite(b, jax):
        return None
    b1, p1 = probe.budgets(dyn, b, view), probe.pressure_levels(dyn, b, view, plevs_pa)
    f32 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    dims = lambda a: ("cell", "plev")[:np.ndim(a)]  # noqa: E731
    data = {f"{tag}_{k}": (dims(v), f32(v))
            for tag, p in (("in", p0), ("out", p1)) for k, v in p.items()}
    for tag, end in (("in_state", ic), ("state", b)):
        data.update({f"{tag}_{k}": (tuple(f"{k}_dim{i}" for i in range(np.ndim(v))), f32(v))
                     for k, v in {**end["state"], "q": end["q"][0]}.items()})
    ds = xr.Dataset(data, coords={"plev": np.asarray(plevs_pa, dtype=np.float64)})
    ds["plev"].attrs["units"] = "Pa"
    ds.attrs["missing"] = ("NaN in in_*/out_* = the pressure level is below the "
                           "surface or above the model top in that column")
    attrs = {"budgets_start": {k: float(v) for k, v in b0.items()},
             "budgets_end": {k: float(v) for k, v in b1.items()},
             "input_state_sha256_fp64": digest.hexdigest(),
             "seconds": {"diagnostics_start": t1 - t0, "advance": t2 - t1,
                         "diagnostics_end": time.perf_counter() - t2}}
    if native_budget_audit:
        attrs['native_budget_audit'] = audit
        attrs['precision'] = precision
        attrs['conservation_verdict'] = 'UNMEASURED: physical torque sources and upstream KE removal'
    return ds, attrs


def _write_static(grid, dyn, tmp, out):
    """``grid_static.npz``, once per directory: what every sample shares.
    Cell order is the stores' ``cell`` axis (face-major, then i, j)."""
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    ci = slice(grid.ng, grid.ng + grid.n)
    cell = lambda key, src="gs6": np.stack(  # noqa: E731
        [np.asarray(g[key] if src == "gs6" else g)[ci, ci]
         for g in (grid.ctx_np["gs6"] if src == "gs6" else grid.ctx_np[src])]).ravel()
    np.savez(tmp / "grid_static.npz",
             lon_deg=np.rad2deg(cell("agrid_lon")), lat_deg=np.rad2deg(cell("agrid_lat")),
             area_m2=cell("area"), surface_height_m=cell(None, "hs6") / FV3_GRAV,
             ak_pa=np.asarray(dyn.ak), bk=np.asarray(dyn.bk), ptop_pa=float(dyn.ptop))
    try:
        os.link(tmp / "grid_static.npz", out / "grid_static.npz")
    except FileExistsError:
        pass


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("--out-dir", "--eta"):
        ap.add_argument(name, required=True)
    for name in ("--first", "--last", "--date-manifest"):
        ap.add_argument(name)
    ap.add_argument('--gap-hours', type=int)
    ap.add_argument('--native-budget-audit', action='store_true',
                    help='record native per-step budgets; unresolved torque forbids a pass')
    for name in ("--resolution", "--km", "--k-split", "--n-split",
                 "--terrain-filter-iter", "--shard", "--n-shards"):
        ap.add_argument(name, type=int, required=True)
    ap.add_argument("--dt", type=float, required=True)
    ap.add_argument("--d-con", type=float, required=True,
                    help="FV3 dissipative heating (0 = off)")
    ap.add_argument("--d-con-nh-closure", choices=("fortran", "energy", "none"),
                    required=True, help="how the heat enters the non-hydrostatic "
                    "temperature; 'none' only with --d-con 0")
    ap.add_argument("--consv-te", type=float, choices=(0.0, 1.0), required=True,
                    help="fraction of the step's energy change the global fixer returns")
    for name, what in (("--consv-te-adiabatic", "let the fixer heat a dry NH run"),
                       ("--consv-te-include-lid", "fix energy plus the lid's p*V"),
                       ("--w-limiter-heat-return", "return the w limiter's energy as heat")):
        ap.add_argument(name, action=argparse.BooleanOptionalAction, required=True, help=what)
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--delta-t-k", type=float, required=True,
                    help="ERA5 temperature shift [K], same at every level, at "
                    "fixed relative humidity and fixed surface pressure (0 = ERA5)")
    ap.add_argument("--plevs-hpa", type=float, nargs="+", required=True)
    ap.add_argument("--years", type=int, nargs="+", default=None,
                    help="keep only start times in these years (absent: every year)")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after this many start times of the shard (dry run)")
    args = ap.parse_args(argv)

    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig, FV3DuoDynamicsModel)
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.io.git_provenance import git_provenance
    from legoesm.training.era5_to_state import (
        era5_to_fv3_duo_bundle, load_era5_ic, open_era5_zarr)
    prep = _script(_HERE / "prep_levante_era5_ic.py")

    n_steps = round(args.hours * 3600.0 / args.dt)
    if abs(n_steps * args.dt - args.hours * 3600.0) > 1e-9:
        raise SystemExit(f"--dt {args.dt} does not divide {args.hours} h")
    if not 0 <= args.shard < args.n_shards:
        raise SystemExit(f"--shard {args.shard} is not in 0..{args.n_shards - 1}")
    times, schedule_identity = select_times(args)
    times = times[args.shard::args.n_shards]
    times = times[:args.limit]
    out = Path(args.out_dir)
    tmp = out / f"tmp_shard{args.shard}"
    tmp.mkdir(parents=True, exist_ok=True)
    # one directory = one configuration: a resumed or sibling shard with
    # other settings would mix incompatible samples under the same names
    settings_dict = {k: v for k, v in sorted(vars(args).items())
                     if k not in ('shard', 'limit', 'out_dir', 'date_manifest')
                     and not (k in ('years', 'first', 'last', 'gap_hours') and v is None)
                     and not (k == 'native_budget_audit' and not v)}
    settings = json.dumps({**settings_dict, **schedule_identity,
                           'precision_policy': 'fp64', 'native_storage_dtype': 'float32'}, sort_keys=True)
    stage = tmp / "settings.json"
    stage.unlink(missing_ok=True)        # never write through a link to the published file
    stage.write_text(settings)
    try:                                 # atomic: a sibling shard never sees it half-written
        os.link(stage, out / "settings.json")
    except FileExistsError:
        if (out / "settings.json").read_text() != settings:
            raise SystemExit(f"{out}/settings.json holds other settings than this run")
    finally:
        stage.unlink()
    plevs_pa = [100.0 * p for p in args.plevs_hpa]
    prov = git_provenance(Path(__file__))
    if prov.dirty or not prov.commit:
        raise SystemExit("generate from a clean checkout: the stores are stamped with "
                         "the commit, and uncommitted changes would make that a lie")
    sha = prov.commit
    if (args.d_con_nh_closure == "none") != (args.d_con == 0.0):
        raise SystemExit("--d-con-nh-closure is 'none' exactly when --d-con is 0")
    common = dict(km=args.km, eta=args.eta, k_split=args.k_split, n_split=args.n_split,
                  d_con=args.d_con,
                  d_con_nh_closure=None if args.d_con == 0.0 else args.d_con_nh_closure)
    nh = dict(consv_te=args.consv_te, consv_te_adiabatic=args.consv_te_adiabatic,
              consv_te_include_lid=args.consv_te_include_lid,
              w_limiter_heat_return=args.w_limiter_heat_return)
    if args.native_budget_audit:
        if args.k_split != 1:
            raise SystemExit('native budget audit currently requires k_split=1')
        common.update(pre_remap_diag=True)
    dyn = col = view = None
    failed = 0
    for t in times:
        tag = str(t)
        store = out / f"{tag}.zarr"
        if store.exists():
            continue
        if (out / f"{tag}.NONFINITE").exists():      # deterministic: no retry
            failed += 1
            continue
        tic = time.perf_counter()
        day = t.astype("datetime64[D]").astype(object)
        hour = int((t - t.astype("datetime64[D]")) / np.timedelta64(1, "h"))
        src = prep.build_era5_ic_zarr(day.year, day.month, day.day, tmp / f"era5_{tag}.zarr",
                                      hour=hour, grid="gaussian", with_geopotential=True)
        held = np.atleast_1d(open_era5_zarr(str(src)).time.values)
        if held.size != 1 or held[0] != t:
            raise SystemExit(f"{src} does not hold exactly {tag}")
        t_prep = time.perf_counter()
        era5 = load_era5_ic(str(src), day.year, day.month, day.day, hour)
        try:
            if dyn is None:              # ERA5's orography is time-invariant
                grid = probe.make_grid(era5, args.resolution, args.terrain_filter_iter)
                cfg = FV3DuoConfig(hydrostatic=False, **common, **nh)
                dyn = FV3DuoDynamicsModel(grid, cfg)
                print(f"[CONFIG] {dyn.config} dt={args.dt}", flush=True)   # resolved
                col = FV3DuoColumnModel(FV3DuoDynamicsModel(
                    grid, FV3DuoConfig(hydrostatic=True, **common)))
                view = probe.make_view(dyn, stack_held_suarez_metrics(grid.ctx_np)[0])
                _write_static(grid, dyn, tmp, out)
            ic = era5_to_fv3_duo_bundle(era5, col, n_tracers=1, nh_dyn=dyn,
                                        delta_t_k=args.delta_t_k)
            jax.block_until_ready(ic)
            t_ic = time.perf_counter()
            made = make_sample(dyn, view, ic, args.dt, n_steps, plevs_pa,
                               native_budget_audit=args.native_budget_audit)
        finally:
            shutil.rmtree(src)
        if made is None:
            failed += 1
            (out / f"{tag}.NONFINITE").write_text(f"sha {sha}\n")
            print(f"[SAMPLE] {tag} NONFINITE, not written", flush=True)
            continue
        ds, attrs = made
        attrs["seconds"].update(era5_from_pool=t_prep - tic, read_and_state_build=t_ic - t_prep)
        ds.attrs.update(time=tag, hours=args.hours, dt=args.dt, n_steps=n_steps,
                        resolution=args.resolution, config=str(cfg), git_sha=sha,
                        era5_source=f"{prep.ERA5_ROOT} hourly analysis, 37 pressure "
                                    f"levels, grid=gaussian, via {prep.CDO}",
                        units="dt s, hours h, plev Pa, fields SI",
                        terrain_filter_iter=args.terrain_filter_iter,
                        delta_t_k=args.delta_t_k,
                        sample=json.dumps(attrs))
        part = tmp / f"{tag}.zarr"
        t_w = time.perf_counter()
        ds.to_zarr(str(part), mode="w")
        part.rename(store)
        attrs["seconds"]["write"] = time.perf_counter() - t_w   # log only
        e0, e1 = attrs["budgets_start"], attrs["budgets_end"]
        print(f"[SAMPLE] {tag} total {time.perf_counter() - tic:.1f} s "
              f"{json.dumps({k: round(v, 1) for k, v in attrs['seconds'].items()})}; "
              f"relative change dry mass {e1['dry_mass'] / e0['dry_mass'] - 1:+.1e} "
              f"vapour {e1['vapour_mass'] / e0['vapour_mass'] - 1:+.1e} "
              f"energy {e1['energy'] / e0['energy'] - 1:+.2e}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
