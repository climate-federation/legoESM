#!/usr/bin/env python
"""Remap FV3 duo sample pairs from the cubed sphere to a Gaussian grid.

Reads the stores ``generate_fv3_duo_era5_pairs.py`` writes (one per start
time, ``in_*`` / ``out_*`` on the cube's cells at pressure levels, NaN where
a level is below ground or above the model top) and writes, per start time,
``<out-dir>/<YYYY-MM-DDTHH>.zarr`` with

* ``x`` and ``y`` ``(lat, lon, channel)`` fp32: the state at the start and
  after the step.  Channels: ``ps``, then ``z t u v w q`` at every level.
  NaN = no value (see below).

With ``--native`` the channels are instead the model-level state the dycore
integrates (``remap_native``): ``ps``, then ``u v t delz w q`` at every model
level, top first, no missing values; ``plev_pa`` is then empty and the hybrid
coordinate ``ak_pa``/``bk`` is stored with the grid.

and once per directory ``grid_static.npz`` (Gaussian latitudes and longitudes
in degrees, the remapped surface height, the channel names, the truncation).

Method: the shared first-order conservative cube -> lat-lon weights
(``make_cube_to_latlon_weights``), which sum to one per Gaussian cell.
Where some of a Gaussian cell's source cells have no value, the cell takes
the weighted mean over those that do, provided they carry at least
``MIN_VALID_WEIGHT`` of the weight; otherwise it is NaN.  Winds are remapped
as the three Cartesian components of the wind vector and projected back on
the Gaussian cell's east and north, so the poles need no special case.

The target grid is an argument (``--n-max``, ``--dealiasing``); nothing here
depends on which one is chosen.

Run it on a finished directory.  Each shard ends with the number of stores that
are still missing in ``--out-dir``; a rerun does those and skips the finished ones.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

LEVEL_VARS = ("z", "t", "u", "v", "w", "q")
NATIVE_VARS = ("u", "v", "t", "delz", "w", "q")
# Vote (author / GLM / codex), 2-1: a Gaussian cell is valid when at least
# half of its source weight is.
MIN_VALID_WEIGHT = 0.5


def channel_names(plev_pa):
    return ["ps"] + [f"{v}{int(round(p / 100.0))}" for v in LEVEL_VARS for p in plev_pa]


def source_settings(src):
    """The generator's settings (its ``settings.json``) as canonical text, less
    ``n_shards``, which only says how the work was split."""
    settings = json.loads((Path(src) / "settings.json").read_text())
    settings.pop("n_shards", None)
    return json.dumps(settings, sort_keys=True)


def build_remap(lon_deg, lat_deg, n_max, dealiasing):
    """``(gaussian_grid, weights)`` for cube cells at ``lon_deg``/``lat_deg``
    (flat, face-major, as in the samples' ``grid_static.npz``)."""
    from legoesm.grids.conservative_regrid_cubedsphere import make_cube_to_latlon_weights
    from legoesm.grids.gaussian import create_gaussian_grid
    n = int(round((lon_deg.size / 6) ** 0.5))
    if 6 * n * n != lon_deg.size:
        raise ValueError(f"{lon_deg.size} cells is not a cubed sphere (6 n n)")
    cube = SimpleNamespace(grid_shape_2d=(6, n, n),
                           grid_lat=np.deg2rad(lat_deg).reshape(6, n, n),
                           grid_lon=np.deg2rad(lon_deg).reshape(6, n, n))
    grid = create_gaussian_grid(n_max, dealiasing=dealiasing)
    return grid, make_cube_to_latlon_weights(cube, grid)


def _remap(fields, ok, weights):
    """Weighted mean of ``fields`` ``(k, ..., 6, n, n)`` over the source cells
    where ``ok`` ``(..., 6, n, n)``; NaN below ``MIN_VALID_WEIGHT``."""
    import jax.numpy as jnp
    from legoesm.grids.conservative_regrid import apply_conservative_regrid
    den = np.asarray(apply_conservative_regrid(jnp.asarray(ok, dtype=jnp.float64), weights))
    num = np.asarray(apply_conservative_regrid(
        jnp.asarray(np.where(ok, fields, 0.0), dtype=jnp.float64), weights))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den >= MIN_VALID_WEIGHT, num / den, np.nan)


def remap_scalar(field, weights):
    """``(..., 6, n, n)`` with NaN -> ``(..., n_lat, n_lon)`` with NaN."""
    return _remap(field[None], np.isfinite(field), weights)[0]


def remap_wind(u, v, cube_lon, cube_lat, lon, lat, weights):
    """Eastward/northward wind ``(..., 6, n, n)`` -> the same on the Gaussian
    grid (``lon`` ``(n_lon,)``, ``lat`` ``(n_lat,)``, radians), through the
    Cartesian components of the vector."""
    sl, cl, sp, cp = np.sin(cube_lon), np.cos(cube_lon), np.sin(cube_lat), np.cos(cube_lat)
    xyz = np.stack([-u * sl - v * sp * cl, u * cl - v * sp * sl, v * cp])
    vx, vy, vz = _remap(xyz, np.isfinite(u) & np.isfinite(v), weights)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    sl, cl, sp, cp = np.sin(lon2), np.cos(lon2), np.sin(lat2), np.cos(lat2)
    return -vx * sl + vy * cl, -vx * sp * cl - vy * sp * sl + vz * cp


def remap_state(get, n_plev, cube_lon, cube_lat, grid, weights):
    """One state -> ``(n_lat, n_lon, 1 + 6 n_plev)`` fp32.  ``get(name)`` returns
    ``ps`` ``(cell,)`` or a level variable ``(cell, plev)``."""
    shape = cube_lon.shape
    lev = lambda name: np.asarray(get(name), dtype=np.float64).T.reshape((n_plev,) + shape)  # noqa: E731
    ps = np.asarray(get("ps"), dtype=np.float64).reshape(shape)
    out = {"ps": remap_scalar(ps, weights)[None]}
    for name in ("z", "t", "w", "q"):
        out[name] = remap_scalar(lev(name), weights)
    out["u"], out["v"] = remap_wind(lev("u"), lev("v"), cube_lon, cube_lat,
                                    np.asarray(grid.lon), np.asarray(grid.lat), weights)
    # What the trainer's level flags rely on: t, u, v, w, q share one validity
    # pattern, and z is valid wherever they are (it is, further down too).
    ok = np.isfinite(out["t"])
    if any(not np.array_equal(np.isfinite(out[k]), ok) for k in ("u", "v", "w", "q")) \
            or np.any(ok & ~np.isfinite(out["z"])):
        raise ValueError("level variables do not share the temperature's validity pattern")
    stacked = np.concatenate([out[k] for k in ("ps",) + LEVEL_VARS])
    return np.moveaxis(stacked, 0, -1).astype(np.float32)


def remap_native(state, winds, ptop, cube_lon, cube_lat, grid, weights):
    """The native model-level state on the Gaussian grid, fp64, for the
    64-level emulator: ``ps`` (lat, lon); ``u v t delz w q`` (lat, lon, level).

    ``state``: ``delp delz pt w q`` (6, n, n, level) without halos; ``winds``:
    eastward, northward cell-centre winds likewise.  Thickness is area
    weighted, everything per unit mass is mass weighted: the layer mass that
    the remapped ``ps`` implies is then the remapped layer mass, and vapour and
    internal energy are conserved as well as the weights conserve area.
    """
    lev = lambda a: np.moveaxis(np.asarray(a, dtype=np.float64), -1, 0)  # noqa: E731
    back = lambda a: np.moveaxis(a, 0, -1)  # noqa: E731
    delp = lev(state["delp"])
    mass = remap_scalar(delp, weights)
    out = {"ps": ptop + mass.sum(0), "delz": back(remap_scalar(lev(state["delz"]), weights))}
    for name, key in (("t", "pt"), ("w", "w"), ("q", "q")):
        out[name] = back(remap_scalar(delp * lev(state[key]), weights) / mass)
    u, v = remap_wind(delp * lev(winds[0]), delp * lev(winds[1]), cube_lon, cube_lat,
                      np.asarray(grid.lon), np.asarray(grid.lat), weights)
    out["u"], out["v"] = back(u / mass), back(v / mass)
    return out


def native_channel_names(km):
    return ["ps"] + [f"{v}_{k:02d}" for v in NATIVE_VARS for k in range(km)]


def native_reader(src):
    """``(dyn, view, read)`` for the cube samples in ``src``: the dycore they were
    made with, its wind view, and ``read(ds, tag)`` -> ``(full, inner, winds)``,
    the stored native state in fp64 with halos, without, and its eastward and
    northward cell-centre winds."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig, FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.grids.factory import create_fv3_duo_grid
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    spec = importlib.util.spec_from_file_location(
        "bench_fv3_duo_era5_nh_3h",
        Path(__file__).resolve().parents[1] / "bench/bench_fv3_duo_era5_nh_3h.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    settings = json.loads((Path(src) / "settings.json").read_text())
    n, ng = settings["resolution"], 3
    height = np.asarray(np.load(Path(src) / "grid_static.npz")["surface_height_m"],
                        dtype=np.float64).reshape(6, n, n)
    cube = create_fv3_duo_grid(n, ng, phis6=FV3_GRAV * np.pad(
        height, ((0, 0), (ng, ng), (ng, ng)), mode="edge"))
    dyn = FV3DuoDynamicsModel(cube, FV3DuoConfig(hydrostatic=False, km=settings["km"],
                                                 eta=settings["eta"]))
    view = probe.make_view(dyn, stack_held_suarez_metrics(cube.ctx_np)[0])
    ci = slice(cube.ng, cube.ng + n)

    def read(ds, tag):
        full = {k: np.asarray(ds[f"{tag}_{k}"].values, dtype=np.float64)
                for k in ("delp", "delz", "pt", "w", "q", "u", "v")}
        inner = {k: full[k] if k == "delz" else full[k][:, ci, ci]
                 for k in ("delp", "delz", "pt", "w", "q")}
        return full, inner, [np.asarray(x)[:, ci, ci] for x in view(full)[:2]]

    return dyn, view, read


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", required=True, help="directory of cube sample stores")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-max", type=int, required=True, help="Gaussian grid truncation")
    ap.add_argument("--dealiasing", required=True, help="create_gaussian_grid's dealiasing")
    ap.add_argument("--shard", type=int, required=True, help="this task's index")
    ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--native", action="store_true",
                    help="the model-level state instead of the pressure-level fields")
    args = ap.parse_args(argv)

    import jax
    import xarray as xr
    jax.config.update("jax_enable_x64", True)

    src, out = Path(args.samples), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    static = np.load(src / "grid_static.npz")
    grid, weights = build_remap(static["lon_deg"], static["lat_deg"], args.n_max, args.dealiasing)
    n = int(round((static["lon_deg"].size / 6) ** 0.5))
    cube_lon = np.deg2rad(static["lon_deg"]).reshape(6, n, n)
    cube_lat = np.deg2rad(static["lat_deg"]).reshape(6, n, n)
    lat_deg, lon_deg = np.rad2deg(np.asarray(grid.lat)), np.rad2deg(np.asarray(grid.lon))

    stores = sorted(p for p in src.glob("*.zarr"))
    if not stores:
        raise SystemExit(f"no sample stores in {src}")
    tmp = out / f"tmp_shard{args.shard}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    plev = np.asarray(xr.open_zarr(str(stores[0]))["plev"].values, dtype=np.float64)
    if args.native:
        from legoesm.core.precision import PrecisionPolicy, set_policy
        set_policy(PrecisionPolicy.fp64())
        read = native_reader(src)[2]
        names = native_channel_names(static["ak_pa"].size - 1)
        extra = {k: np.asarray(static[k], dtype=np.float64) for k in ("ak_pa", "bk")}

        def state(ds, tag):
            _, inner, winds = read(ds, {"in": "in_state", "out": "state"}[tag])
            s = remap_native(inner, winds, float(static["ptop_pa"]), cube_lon, cube_lat, grid,
                             weights)
            return np.concatenate([s["ps"][..., None], *(s[v] for v in NATIVE_VARS)],
                                  axis=-1).astype(np.float32)
    else:
        names, extra = channel_names(plev), {}

        def state(ds, tag):
            return remap_state(lambda v: ds[f"{tag}_{v}"].values, plev.size,
                               cube_lon, cube_lat, grid, weights)
    # The directory's identity: a rerun or another shard must describe the same
    # dataset (grid, levels, channels, surface height, the generator's
    # settings), or it is refused before
    # any store is skipped or written.
    ident = dict(lat_deg=lat_deg, lon_deg=lon_deg,
                 surface_height_m=remap_scalar(
                     np.asarray(static["surface_height_m"], dtype=np.float64).reshape(6, n, n),
                     weights).astype(np.float32),
                 channels=np.array(names), plev_pa=plev[:0] if args.native else plev, **extra,
                 n_max=np.asarray(args.n_max), dealiasing=np.asarray(args.dealiasing),
                 source_settings=np.asarray(source_settings(src)))
    np.savez(tmp / "grid_static.npz", **ident)
    try:                                   # first writer publishes; nobody overwrites
        os.link(tmp / "grid_static.npz", out / "grid_static.npz")
    except FileExistsError:
        pass
    have = np.load(out / "grid_static.npz")
    # exact, but for the remapped height (fp32 round-off between devices)
    same = lambda k: have[k].shape == ident[k].shape and (  # noqa: E731
        np.allclose(have[k], ident[k], rtol=1e-5, atol=1e-3) if k == "surface_height_m"
        else np.array_equal(have[k], ident[k]))
    if set(have.files) != set(ident) or not all(same(k) for k in ident):
        raise SystemExit(f"{out} holds a different dataset (grid_static.npz differs)")
    for k, store in enumerate(stores):
        if k % args.n_shards != args.shard:
            continue
        done = out / store.name
        if done.exists():
            continue
        ds = xr.open_zarr(str(store))
        if not np.array_equal(ds["plev"].values, plev):
            raise SystemExit(f"{store}: pressure levels differ from {stores[0]}")
        data = {name: (("lat", "lon", "channel"),
                       state(ds, tag))
                for name, tag in (("x", "in"), ("y", "out"))}
        new = xr.Dataset(data, coords={"lat": lat_deg, "lon": lon_deg,
                                       "channel": names})
        new.attrs.update(ds.attrs, remapped_from=str(store), n_max=args.n_max,
                         dealiasing=args.dealiasing, min_valid_weight=MIN_VALID_WEIGHT)
        if args.native and not all(np.isfinite(new[v].values).all() for v in "xy"):
            raise SystemExit(f"{store}: non-finite native state")
        new.to_zarr(str(tmp / store.name), mode="w")
        os.rename(tmp / store.name, done)
        print(f"[REMAP] {store.name} -> {done}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    # shards split the stores by their position in the list each one read: a source
    # still growing, or a sibling shard still running, shows here
    left = [p.name for p in src.glob("*.zarr") if not (out / p.name).exists()]
    print(f"[REMAP] shard {args.shard} done, {len(left)} stores of {src} not remapped yet",
          flush=True)


if __name__ == "__main__":
    main()
