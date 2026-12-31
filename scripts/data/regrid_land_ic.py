"""Regrid a spun-up land soil state onto another model grid.

WHY.  The published LMIP soil state (PR #1624, Zenodo record 21986853) is ten
years of spun-up soil moisture, temperature and snow on the 2-degree lat-lon
grid.  The coupled AMIP runs on an MPAS mesh, and its land otherwise COLD
STARTS: soil moisture seeded from the atmosphere's own humidity, which is both
a spin-up shock and least realistic exactly where the land matters most.  The
strict restart loader (rightly) refuses a state whose column count is not the
run's own, so the state must be regridded once, offline, and the result is a
normal land IC any run can name with --land-ic-path.

HOW.  Nearest LAND neighbour on the sphere.  Soil state is a per-column
quantity, not a conserved flux, so nearest-neighbour is the right operation;
what matters is never mixing ocean placeholders into land columns.  "Land" on
the source is the spin-up's OWN definition — the surfdata's land+lake+glacier
cover on the source grid, through the same loader the spin-up used — not a
re-derived mask.  Every target column receives its nearest land source column;
target ocean columns carry coastal values the land model never reads (the
driver applies its own mask downstream).

The output carries the soil-column stamp (layer thicknesses) so the loader can
refuse it on any run whose soil column differs — the source file predates the
stamp, and adding it here is what makes the strict check able to work.

KNOWN CARRIED DEFECTS of the published state, documented in its runbook and
deliberately NOT altered here: episodic runoff spikes in ~12% of land cells
(finite values), and an unbounded ice-sheet snowpack.  Altering data in a
regridder would be a hidden choice; if those need fixing it happens upstream,
visibly.

Usage:
    regrid_land_ic.py --source data/lmip_soil_ic/restart_1985_d000h00.npz \
        --surfdata data/legoesm_surfdata_c260716.nc \
        --target-grid mpas --target-resolution 4 --out <path.npz> \
        --source-soil-column 10,3.0,2.0 \
        --source-soil-hydraulics clapp_hornberger surfdata_cosby \
            data/legoesm_surfdata_c260716.nc

    The soil-hydraulics attestation is needed while the source predates the
    stamp.  To stamp an IC already on its grid without regridding it (arrays
    unchanged), add --stamp-only and give only --source, --out and
    --source-soil-hydraulics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess

import numpy as np

_STATE_FIELDS = ("T_soil", "psi_soil", "theta_soil", "runoff_surface",
                 "runoff_subsurface", "snow_depth", "snow_age")
# Per-file fields copied unchanged.  Anything else a source carries (the optional
# water reservoirs, canopy water, TgC, carbon pools, frozen fraction) is
# per-column state this script does not remap, so such a source is refused
# rather than written with another grid's columns attached.
_COPIED_FIELDS = ("restart_version", "land_mode", "t_end_s", "n_steps_completed",
                  "metadata_json", "soil_dz", "soil_z_interface",
                  "soil_hydraulics_json")
# Belongs to the SOURCE grid's columns; a regridded state is converted in full
# on load, so it is dropped rather than attached to the wrong columns.  The
# canopy solver's warm start holds no water or energy: the first step rebuilds it.
_DROPPED_FIELDS = ("soil_hydraulics_column_sig", "canopy_x")

# ERA5 (IFS) soil layer interfaces [m]: 0-7, 7-28, 28-100, 100-289 cm (IFS
# documentation Part IV, land surface).  The GRIB stamps layer 4 as 100-255 cm
# (8-bit field limit); the model's base is 2.89 m.  Below it the column takes
# layer 4's value.
_ERA5_SOIL_BOUNDS_M = (0.0, 0.07, 0.28, 1.0, 2.89)
_ERA5_LAND_LSM_MIN = 0.5
_DONOR_FAR_KM = 100.0
# cdo names a GRIB field varNNN after its parameter id: stl1..stl4, lsm.
_ERA5_STL_VARS = ("var139", "var170", "var183", "var236")
_ERA5_LSM_VAR = "var172"
# Refuse a soil temperature outside this range [K]: catches degC or a wrong param.
_ERA5_STL_RANGE_K = (180.0, 340.0)


def overlap_weights(soil_dz, bounds=_ERA5_SOIL_BOUNDS_M) -> np.ndarray:
    """(n_model, n_src) depth-overlap weights, rows summing to 1.

    Each model layer takes the thickness-weighted mean of the source layers it
    overlaps; the part of a model layer below the deepest source interface is
    credited to the deepest source layer.
    """
    z = np.concatenate([[0.0], np.cumsum(np.asarray(soil_dz, np.float64))])
    lo = np.asarray(bounds[:-1], np.float64)
    hi = np.asarray(bounds[1:], np.float64).copy()
    hi[-1] = np.inf
    top, bot = z[:-1, None], z[1:, None]
    w = np.clip(np.minimum(bot, hi) - np.maximum(top, lo), 0.0, None)
    return w / w.sum(axis=1, keepdims=True)


def era5_soil_temperature(T_ic, soil_dz, dst_lat, dst_lon, replace,
                          src_lat, src_lon, stl, src_land):
    """Replace ``T_ic`` on ``replace`` columns with depth-mapped ERA5 soil T.

    ``stl`` is (4, n_src) = stl1..stl4 [K] on source points (radians lat/lon);
    each replaced column takes its nearest ERA5 LAND point.  Returns the new
    (ncol, n_layers) temperature and the donor great-circle distance [km] for
    every column (NaN where not replaced).
    """
    from legoesm import constants
    from legoesm.coupler.grid_remap import nearest_column_map
    idx = np.flatnonzero(replace)
    near = nearest_column_map(src_lat, src_lon, dst_lat[idx], dst_lon[idx],
                              src_valid=src_land)
    T = np.array(T_ic, dtype=np.float64, copy=True)
    T[idx] = np.asarray(stl, np.float64)[:, near].T @ overlap_weights(soil_dz).T
    cosd = (np.sin(dst_lat[idx]) * np.sin(src_lat[near])
            + np.cos(dst_lat[idx]) * np.cos(src_lat[near])
            * np.cos(dst_lon[idx] - src_lon[near]))
    dist = np.full(T.shape[0], np.nan)
    dist[idx] = np.arccos(np.clip(cosd, -1.0, 1.0)) * constants.R_earth / 1e3
    return T, dist


def _metadata(src) -> dict:
    """Metadata of a state, whose grid must begin at 0 degrees east like every grid built here."""
    meta = json.loads(str(src["metadata_json"]))
    if meta.get("lon_start"):
        raise SystemExit(f"a state on a grid that begins at {meta['lon_start']} degrees east (grid.lon_start) is not supported")
    return meta


def _cols_rad(grid) -> tuple[np.ndarray, np.ndarray]:
    """Per-column (lat, lon) in radians, in the surfdata loader's order.

    Mirrors run_lmip_biophys.grid_latlon_rad — the function that defined the
    source state's column order — so source and target are addressed the same
    way. Duplicated here rather than imported because run scripts are not
    importable modules; a drift test pins the two (test_regrid_land_ic.py).
    """
    if hasattr(grid, "lat2d") and hasattr(grid, "lon2d"):
        lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    elif hasattr(grid, "latCell") and hasattr(grid, "lonCell"):
        lat, lon = np.asarray(grid.latCell), np.asarray(grid.lonCell)
    else:
        lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    return lat.ravel().astype(np.float64), lon.ravel().astype(np.float64)


def _ic_grid(grid_type: str, resolution: int):
    """The grid an IC's columns live on (target or source), in that run's order.

    ``fv3_duo`` is the FV3 duo COLUMN lane: its columns are the duo's six-face
    A-grid centres, face-major -- the mesh the driver builds for that lane
    (create_fv3_duo_grid + build_duo_column_mesh) -- not the generic cubed
    sphere, which has the same column count at the same C number (so the
    loader's count check cannot tell them apart) but other centres (up to
    1.6 deg away) in another order (same-index centres median 273 km apart at
    C24, measured 2026-10-10).
    """
    if grid_type == "fv3_duo":
        from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import (
            build_duo_column_mesh)
        from legoesm.grids.factory import create_fv3_duo_grid
        bnd = create_fv3_duo_grid(resolution)
        return build_duo_column_mesh(bnd.ctx_np, bnd.n, bnd.ng)
    from legoesm.grids.factory import create_grid
    return create_grid(grid_type, resolution=resolution)


def _target_grid(grid_type: str, resolution: int):
    """The target grid with float64 coordinates, as the production decks build
    it (``precision: fp64``).  The default float32 storage moves centres off
    exact values (3.75 deg -> 3.7500001), and a centre exactly halfway between
    two CLM cells then picks the other cell than the run (159 of 2427 lat-lon
    land columns)."""
    import jax
    import jax.numpy as jnp
    from legoesm.core.precision import get_policy, set_policy
    if not jax.config.jax_enable_x64:
        raise SystemExit("regridding needs JAX_ENABLE_X64=1: the run builds its "
                         "grid in float64.")
    old = get_policy()
    set_policy(old._replace(storage=jnp.float64))
    try:
        return _ic_grid(grid_type, resolution)
    finally:
        set_policy(old)


def _source_land_mask(surfdata: str, grid, land_ncol: int) -> np.ndarray:
    """The spin-up's own land definition on its own grid.

    f_land + f_lake + f_glacier > 0 from the harmonized surfdata regridded by
    the SAME loader the spin-up used (run_lmip_biophys.py's no-mask-file
    branch), so the mask cannot disagree with the state it selects from.
    """
    return _land_and_glacier(surfdata, grid, land_ncol)[0]


def _land_and_glacier(surfdata: str, grid, ncol: int):
    """(land, glacier) masks from the harmonized surfdata on ``grid``.

    land = f_land + f_lake + f_glacier > 0 through the spin-up's own loader;
    glacier = the builders' dominant-glacier mask (ice-sheet columns).
    """
    from legoesm.land.boundary_data import init_land_surface_data
    from legoesm.land.boundary_data.builders import glacier_mask
    from legoesm.land.config import MultiLayerLandConfig

    _, _, gsd = init_land_surface_data(
        surfdata, grid, MultiLayerLandConfig(), 0.0)

    def cover1d(a):
        a = np.asarray(a)
        return a[0] if a.ndim == 2 else a

    frac = (cover1d(gsd.f_land) + cover1d(gsd.f_lake)
            + cover1d(gsd.f_glacier)).ravel()
    if frac.size != ncol:
        raise SystemExit(
            f"surfdata mask has {frac.size} columns but the soil state has "
            f"{ncol}: wrong grid.")
    return frac > 0.0, np.asarray(glacier_mask(gsd)).ravel()


def _era5_field(path, var):
    """(values (n,), lat_rad (n,), lon_rad (n,), times) of a one-step ERA5 nc.

    ``var`` is the cdo name the file must carry (varNNN = GRIB param id), so a
    file in the wrong slot is refused instead of permuting the profile.
    """
    import xarray as xr
    ds = xr.open_dataset(path)
    names = [k for k in ds.data_vars if k.startswith("var")]
    if names != [var]:
        raise SystemExit(f"{path}: expected field {var}, got {names}.")
    a = ds[var]
    if a.dims[-2:] != ("lat", "lon"):
        raise SystemExit(f"{path}: expected (..., lat, lon) dims, got {a.dims}.")
    if a.size != ds.sizes["lat"] * ds.sizes["lon"]:
        raise SystemExit(f"{path}: expected ONE time step on one level.")
    lat, lon = np.meshgrid(np.deg2rad(ds["lat"].values),
                           np.deg2rad(ds["lon"].values), indexing="ij")
    times = [str(t) for t in np.atleast_1d(ds["time"].values)] if "time" in ds else []
    return np.asarray(a.values, np.float64).ravel(), lat.ravel(), lon.ravel(), times


def main_era5_soil_t(args) -> int:
    """Replace ONLY the soil temperature of an IC already on the target grid.

    Non-glacier land columns take ERA5 stl1-4 from the files' single time step
    (nearest ERA5 land point, lsm >= 0.5; depth-overlap onto the IC's stamped
    soil column).  Glacier columns and every other field stay byte-identical:
    ERA5 stl under an ice sheet is not a soil temperature.
    """
    src = np.load(args.source, allow_pickle=False)
    if "soil_dz" not in src.files:
        raise SystemExit("source IC has no soil_dz stamp; regrid it first.")
    if "soil_hydraulics_json" not in src.files:
        raise SystemExit(
            "source IC has no soil-hydraulics stamp, so the output would be "
            "refused by the model; stamp it first (--stamp-only).")
    ncol = src["T_soil"].shape[0]
    grid = _target_grid(args.target_grid, args.target_resolution)
    lat, lon = _cols_rad(grid)
    if lat.size != ncol:
        raise SystemExit(f"grid has {lat.size} columns, the IC has {ncol}.")
    land, glacier = _land_and_glacier(args.surfdata, grid, ncol)
    replace = land & ~glacier

    fields = [_era5_field(f, v) for f, v in zip(args.era5_soil_t, _ERA5_STL_VARS)]
    lsm, llat, llon, _ = _era5_field(args.era5_lsm, _ERA5_LSM_VAR)
    glat, glon = fields[0][1], fields[0][2]
    for _, a, o, _ in fields[1:] + [(None, llat, llon, None)]:
        if not (np.array_equal(a, glat) and np.array_equal(o, glon)):
            raise SystemExit("ERA5 soil layers / land-sea mask are not on one grid.")
    times = {tuple(f[3]) for f in fields}
    if len(times) != 1:
        raise SystemExit(f"ERA5 soil layers are at different times: {times}.")
    ftime = next(iter(times))
    if (len(ftime) != 1
            or np.datetime64(ftime[0]) != np.datetime64(args.era5_time)):
        raise SystemExit(f"ERA5 soil layers are at {list(ftime)}, not the "
                         f"requested --era5-time {args.era5_time}.")
    stl = np.stack([f[0] for f in fields])
    if not np.all(np.isfinite(stl)):
        raise SystemExit("ERA5 soil temperature has non-finite values; refusing.")
    lo, hi = _ERA5_STL_RANGE_K
    if stl.min() < lo or stl.max() > hi:
        raise SystemExit(f"ERA5 soil temperature spans {stl.min():.1f}-"
                         f"{stl.max():.1f} K, outside {lo}-{hi} K; refusing.")
    if not replace.any():
        raise SystemExit("no non-glacier land column to replace; wrong surfdata?")

    T, dist = era5_soil_temperature(src["T_soil"], src["soil_dz"], lat, lon,
                                    replace, glat, glon, stl,
                                    lsm >= _ERA5_LAND_LSM_MIN)
    d = dist[replace]
    far = int(np.sum(d > _DONOR_FAR_KM))
    print(f"replaced {int(replace.sum())} land columns, kept "
          f"{int((land & glacier).sum())} glacier columns; donor distance max "
          f"{d.max():.1f} km, p99 {np.percentile(d, 99):.1f} km, "
          f"{far} columns > {_DONOR_FAR_KM:.0f} km")

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except Exception:
        sha = "unknown"
    md5 = lambda p: hashlib.md5(pathlib.Path(p).read_bytes()).hexdigest()
    meta = _metadata(src)
    meta.update({
        "soil_t_source": "ERA5 stl1-4 (GRIB params 139,170,183,236)",
        "soil_t_time": list(ftime),
        "soil_t_files": {v: {"path": str(f), "md5": md5(f)}
                         for f, v in zip(args.era5_soil_t, _ERA5_STL_VARS)},
        "soil_t_lsm": {_ERA5_LSM_VAR: {"path": str(args.era5_lsm),
                                       "md5": md5(args.era5_lsm)}},
        "soil_t_surfdata": {"path": str(args.surfdata), "md5": md5(args.surfdata)},
        "soil_t_target_grid": f"{args.target_grid} {args.target_resolution}",
        "soil_t_from_ic": pathlib.Path(args.source).name,
        "soil_t_from_ic_md5": md5(args.source),
        "soil_t_choices": (
            "T_soil only (moisture/snow/runoff from the source IC); nearest ERA5 "
            "land point lsm>=0.5; depth-overlap on 0,.07,.28,1.0,2.89 m, layer 4 "
            "below; stl1 for the top layer (not skt); glacier columns keep the "
            "source IC"),
        "soil_t_donor_km_max": float(d.max()),
        "soil_t_donor_km_p99": float(np.percentile(d, 99)),
        "soil_t_donor_n_over_100km": far,
        "soil_t_git_sha": sha,
        "soil_t_script": "scripts/data/regrid_land_ic.py --era5-soil-t",
    })
    out = {k: src[k] for k in src.files}
    out["T_soil"] = T.astype(src["T_soil"].dtype)
    out["metadata_json"] = np.str_(json.dumps(meta))
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}")
    return 0


def lift_to_dry_floor(theta, soil_dz, hydraulics):
    """Columns whose TOTAL water is below the run's Richards dry floor (the
    loader refuses them rather than create water) are set to that floor in
    every layer: the least water that makes them loadable.  Every other column
    is returned unchanged.  The floor is the loader's own
    (``theta_from_psi(psi_dry_floor(h), h)``).  Returns ``(theta, lifted,
    added_m)``: lifted column mask and water added per column [m]."""
    import jax
    from legoesm.land.richards import psi_dry_floor
    from legoesm.land.soil_hydraulics import theta_from_psi
    if not jax.config.jax_enable_x64:
        # a float32 floor sits below the float64 run's and is refused there
        raise SystemExit("lift_to_dry_floor needs JAX_ENABLE_X64=1: the run "
                         "computes its dry floor in float64.")
    theta = np.asarray(theta, dtype=np.float64)
    dz = np.asarray(soil_dz, dtype=np.float64).reshape(1, -1)
    lo = np.broadcast_to(np.asarray(
        theta_from_psi(psi_dry_floor(hydraulics), hydraulics),
        dtype=np.float64), theta.shape)
    added = (lo * dz).sum(1) - (theta * dz).sum(1)
    lifted = added > 0.0
    return (np.where(lifted[:, None], lo, theta), lifted,
            np.where(lifted, added, 0.0))


def floor_and_saturation(hydraulics, shape):
    """``(lo, sat)``: the loader's Richards dry floor and ``theta_sat`` per
    (col, layer), float64.  Needs x64: a float32 floor sits below the float64
    run's and is refused there."""
    import jax
    from legoesm.land.richards import dry_floor
    if not jax.config.jax_enable_x64:
        raise SystemExit("the soil-water rebuild needs JAX_ENABLE_X64=1: the run "
                         "computes its dry floor in float64.")
    lo = np.broadcast_to(np.asarray(dry_floor(hydraulics)[1], np.float64), shape)
    sat = np.broadcast_to(np.asarray(hydraulics.theta_sat, np.float64), shape)
    return lo, sat


def rebuild_relative_wetness(theta, lo_src, sat_src, lo_tgt, sat_tgt):
    """Carry each layer's wetness from the donor's soil onto the target's.

    ``w = (theta - lo_src) / (sat_src - lo_src)``, clipped to [0, 1] (vote
    2026-11-12), then ``lo_tgt + w (sat_tgt - lo_tgt)``: every rebuilt layer
    lies between the target soil's dry floor and saturation.  Where floor and
    saturation agree the layer is copied unchanged (bit-identical).  Returns
    ``(theta, n_clipped)``."""
    theta = np.asarray(theta, dtype=np.float64)
    if np.any(sat_src <= lo_src) or np.any(sat_tgt <= lo_tgt):
        raise SystemExit("a soil layer has theta_sat at or below its dry floor; "
                         "relative wetness is undefined there.")
    raw = (theta - lo_src) / (sat_src - lo_src)
    w = np.clip(raw, 0.0, 1.0)
    same = (lo_src == lo_tgt) & (sat_src == sat_tgt)
    out = np.where(same, theta, lo_tgt + w * (sat_tgt - lo_tgt))
    return out, int(((w != raw) & ~same).sum())


def check_above_dry_floor(theta, soil_dz, lo):
    """Refuse a file the run's loader would refuse: a column holding less
    water than its dry floor in every layer (vote 2026-11-12: a hard check,
    not a silent lift)."""
    dz = np.asarray(soil_dz, dtype=np.float64).reshape(1, -1)
    short = ((lo - theta) * dz).sum(1)
    if np.any(short > 0.0):
        raise SystemExit(
            f"{int((short > 0).sum())} column(s) below the target dry floor "
            f"after the rebuild (largest {1e3 * float(short.max()):.3g} mm).")


def _target_hydraulics(args, lat, lon):
    """The hydraulics the RUN builds from ``--target-clm-surfdata`` with
    air-entry head ``--vg-air-entry-m`` (the run's
    ``land_soil_vg_air_entry_m``: the dry floor depends on it)."""
    from legoesm.land.clm_surface_map import clm_hydraulics_config, load_clm_surface
    h_a = args.vg_air_entry_m
    return clm_hydraulics_config(load_clm_surface(
        args.target_clm_surfdata, np.degrees(lat), np.degrees(lon),
        vg_air_entry_m=h_a))._replace(vg_air_entry_m=h_a)


def _lift_against_surfdata(theta, soil_dz, args, lat, lon):
    """:func:`lift_to_dry_floor` against the hydraulics the RUN builds from
    ``--target-clm-surfdata`` with air-entry head ``--vg-air-entry-m`` (the
    run's ``land_soil_vg_air_entry_m``: the dry floor depends on it).
    Returns ``(theta, floor_report)``."""
    from legoesm.land.restart import file_md5
    h_a = args.vg_air_entry_m
    theta, lifted, added = lift_to_dry_floor(
        theta, soil_dz, _target_hydraulics(args, lat, lon))
    return theta, {
        "checked_against": pathlib.Path(args.target_clm_surfdata).name,
        "checked_against_md5": file_md5(args.target_clm_surfdata),
        "vg_air_entry_m": h_a,
        "n_lifted": int(lifted.sum()),
        "floor_precision": "float64",
        "lifted_columns_water_added_mm": {
            str(int(i)): 1e3 * float(added[i]) for i in np.flatnonzero(lifted)},
    }


def main_lift_only(args) -> int:
    """Lift an IC ALREADY on its target grid to the run's dry floor: only
    ``theta_soil`` of the columns below the floor in total changes; every other
    array is copied unchanged.  For an IC built before the floor moved."""
    src = np.load(args.source, allow_pickle=False)
    if "soil_dz" not in src.files:
        raise SystemExit("source IC has no soil_dz stamp; regrid it first.")
    if "soil_hydraulics_json" not in src.files:
        raise SystemExit("source IC has no soil-hydraulics stamp; the loader "
                         "would refuse the output (stamp it first).")
    if "soil_hydraulics_column_sig" in src.files:
        # a matching signature lets the loader skip conversion, leaving psi
        # stale on the lifted columns (codex)
        raise SystemExit("source IC carries soil_hydraulics_column_sig; "
                         "--lift-only would leave psi_soil stale on load.")
    if src["theta_soil"].dtype != np.float64:
        raise SystemExit("source theta_soil is not float64: the lifted floor "
                         "would be rounded below the run's float64 floor.")
    meta_src = _metadata(src)
    if (meta_src.get("grid_type"), str(meta_src.get("resolution"))) != (
            args.target_grid, str(args.target_resolution)):
        raise SystemExit(
            f"source IC is on {meta_src.get('grid_type')} "
            f"{meta_src.get('resolution')}, not {args.target_grid} "
            f"{args.target_resolution}.")
    lat, lon = _cols_rad(_target_grid(args.target_grid, args.target_resolution))
    if lat.size != src["theta_soil"].shape[0]:
        raise SystemExit(f"grid has {lat.size} columns, the IC has "
                         f"{src['theta_soil'].shape[0]}.")
    out = {k: src[k] for k in src.files}
    theta, report = _lift_against_surfdata(
        src["theta_soil"], src["soil_dz"], args, lat, lon)
    out["theta_soil"] = theta.astype(src["theta_soil"].dtype)
    print(f"dry-floor lift: {report}")
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except Exception:
        sha = "unknown"
    from legoesm.land.restart import file_md5
    meta = meta_src
    meta["dry_floor_lift_only"] = dict(
        report, from_ic=pathlib.Path(args.source).name,
        from_ic_md5=file_md5(args.source), git_sha=sha,
        script="scripts/data/regrid_land_ic.py --lift-only",
        target_grid=f"{args.target_grid} {args.target_resolution}")
    out["metadata_json"] = np.str_(json.dumps(meta))
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="spun-up land restart .npz")
    ap.add_argument("--surfdata", default=None,
                    help="harmonized surfdata that defines the source land mask")
    ap.add_argument("--target-grid", default=None,
                    help="target grid type (e.g. mpas, latlon; fv3_duo = the "
                         "FV3 duo column lane's own mesh, not cubed_sphere)")
    ap.add_argument("--target-resolution", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--era5-soil-t", nargs=4, metavar="STL",
                    help="ERA5 stl1..stl4 netCDFs (one time step, regular "
                         "grid, e.g. cdo -f nc -setgridtype,regular "
                         "-seltimestep,1). Switches to SOIL-T mode: --source is "
                         "an IC already on the target grid and ONLY its soil "
                         "temperature is replaced on non-glacier land columns.")
    ap.add_argument("--era5-time", help="the instant the --era5-soil-t files "
                                       "must hold (e.g. 1979-01-01T00:00); "
                                       "required with --era5-soil-t")
    ap.add_argument("--era5-lsm", help="ERA5 land-sea mask netCDF (param 172), "
                                       "same grid; required with --era5-soil-t")
    ap.add_argument("--source-soil-column", default=None,
                    help="attest the SOURCE state's soil column as "
                         "'n_layers,depth_m,growth' (e.g. '10,3.0,2.0'). The "
                         "source file predates the soil-column stamp, so its "
                         "column cannot be read off the file; the operator "
                         "must state it, it is checked against the calibrated "
                         "column, and it is recorded in provenance. Without "
                         "this a source on a same-layer-count but different-"
                         "depth column would be silently certified as "
                         "calibrated (codex).")
    ap.add_argument("--source-soil-hydraulics", nargs=3, default=None,
                    metavar=("CURVE", "SOURCE", "PARAMETER_FILE"),
                    help="attest the soil hydraulics an UNSTAMPED source was "
                         "evolved under, e.g. clapp_hornberger surfdata_cosby "
                         "data/legoesm_surfdata_c260716.nc. Refused when the "
                         "source already carries a stamp. Recorded as attested, "
                         "with the source's md5.")
    ap.add_argument("--target-clm-surfdata", default=None,
                    help="the CLM surfdata the RUN builds its soil hydraulics "
                         "from (its clm_surfdata_path).  A regridded column's "
                         "water came from another soil, so each layer's "
                         "wetness between the donor soil's dry floor and "
                         "saturation is rebuilt on this soil (user "
                         "2026-11-12); a column still below its dry floor is "
                         "refused.  Without this flag the water is copied "
                         "as is and the metadata says so.")
    ap.add_argument("--vg-air-entry-m", type=float, default=None,
                    help="the run's land_soil_vg_air_entry_m [m]; the dry floor "
                         "depends on it.  Required with --target-clm-surfdata.")
    ap.add_argument("--lift-only", action="store_true",
                    help="do not regrid: --source is an IC already on "
                         "--target-grid/--target-resolution; only its columns "
                         "below the run's dry floor are lifted (needs "
                         "--target-clm-surfdata and --vg-air-entry-m).")
    ap.add_argument("--stamp-only", action="store_true",
                    help="do not regrid: write --source unchanged plus the "
                         "attested soil-hydraulics stamp to --out (for an IC "
                         "already on its target grid).")
    args = ap.parse_args(argv)
    if args.target_clm_surfdata and args.vg_air_entry_m is None:
        ap.error("--target-clm-surfdata needs --vg-air-entry-m (the run's "
                 "land_soil_vg_air_entry_m)")
    if args.lift_only:
        missing = [f for f in ("target_clm_surfdata", "target_grid",
                               "target_resolution") if getattr(args, f) is None]
        if missing:
            ap.error("--lift-only needs " + ", ".join(
                "--" + m.replace("_", "-") for m in missing))
        if args.era5_soil_t or args.stamp_only or args.source_soil_hydraulics:
            ap.error("--lift-only takes a stamped IC on its target grid; "
                     "--era5-soil-t / --stamp-only / --source-soil-hydraulics "
                     "do not apply")
        return main_lift_only(args)
    if args.era5_soil_t:
        missing = [f for f in ("era5_lsm", "era5_time", "surfdata", "target_grid",
                               "target_resolution") if getattr(args, f) is None]
        if missing:
            ap.error("--era5-soil-t needs " + ", ".join(
                "--" + m.replace("_", "-") for m in missing))
        if args.stamp_only or args.source_soil_hydraulics:
            ap.error("--era5-soil-t takes a stamped --source; --stamp-only / "
                     "--source-soil-hydraulics apply to regridding or stamping")
        return main_era5_soil_t(args)
    if not args.stamp_only:
        missing = [f for f in ("surfdata", "target_grid", "target_resolution",
                               "source_soil_column")
                   if getattr(args, f) is None]
        if missing:
            ap.error("regridding needs " + ", ".join(
                "--" + m.replace("_", "-") for m in missing))

    src = np.load(args.source, allow_pickle=False)
    extra = sorted(set(src.files) - set(_STATE_FIELDS) - set(_COPIED_FIELDS)
                   - set(_DROPPED_FIELDS))
    if extra and not args.stamp_only:
        raise SystemExit(
            f"source carries per-column fields this script does not remap: "
            f"{extra}. Refusing rather than attaching them to the wrong columns.")
    from legoesm.land.restart import file_md5, soil_hydraulics_stamp
    hyd_json = None
    if "soil_hydraulics_json" in src.files:
        if args.source_soil_hydraulics:
            raise SystemExit(
                "the source already records its soil hydraulics; "
                "--source-soil-hydraulics would overrule the file.")
    else:
        if not args.source_soil_hydraulics:
            raise SystemExit(
                "the source records no soil hydraulics; state them with "
                "--source-soil-hydraulics CURVE SOURCE PARAMETER_FILE.")
        curve, source, pfile = args.source_soil_hydraulics
        stamp = soil_hydraulics_stamp(curve, source, pfile)
        stamp.update(attested=True, attested_source_md5=file_md5(args.source))
        hyd_json = np.array(json.dumps(stamp))
    if args.stamp_only:
        if hyd_json is None:
            raise SystemExit("--stamp-only: the source is already stamped.")
        out = {k: src[k] for k in src.files}
        out["soil_hydraulics_json"] = hyd_json
        np.savez_compressed(args.out, **out)
        print(f"wrote {args.out}: {args.source} unchanged plus its "
              "soil-hydraulics stamp")
        return 0
    meta = _metadata(src)
    ncol_src = src["T_soil"].shape[0]

    src_grid = _ic_grid(meta["grid_type"], int(meta["resolution"]))
    src_lat, src_lon = _cols_rad(src_grid)
    if src_lat.size != ncol_src:
        raise SystemExit(
            f"reconstructed source grid has {src_lat.size} columns, the state "
            f"has {ncol_src}: the metadata does not describe this file.")

    dst_grid = _target_grid(args.target_grid, args.target_resolution)
    dst_lat, dst_lon = _cols_rad(dst_grid)

    from legoesm.coupler.grid_remap import nearest_column_map
    land = _source_land_mask(args.surfdata, src_grid, ncol_src)
    n_land = int(land.sum())
    nearest = nearest_column_map(src_lat, src_lon, dst_lat, dst_lon,
                                 src_valid=land)

    out = {k: src[k] for k in src.files
           if k not in _STATE_FIELDS and k not in _DROPPED_FIELDS}
    if hyd_json is not None:
        out["soil_hydraulics_json"] = hyd_json
    for k in _STATE_FIELDS:
        out[k] = np.asarray(src[k])[nearest]

    # Refuse to write garbage rather than stamp it as an IC.
    for k in ("T_soil", "psi_soil", "theta_soil"):
        if not np.all(np.isfinite(out[k])):
            raise SystemExit(f"{k}: non-finite values after regrid; refusing.")

    # The soil-column stamp: her template's own column, computed by the model's
    # own grid builder, never typed in by hand.
    from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    cal_grid = biophysics_lmip_two_leaf_setup()["soil_grid"]
    n_str, d_str, g_str = args.source_soil_column.split(",")
    attested = SoilGridConfig(n_layers=int(n_str), total_depth=float(d_str),
                              growth_factor=float(g_str))
    if (attested.n_layers != cal_grid.n_layers
            or attested.total_depth != cal_grid.total_depth
            or attested.growth_factor != cal_grid.growth_factor):
        raise SystemExit(
            f"attested source column {args.source_soil_column} is not the "
            f"calibrated column ({cal_grid.n_layers},{cal_grid.total_depth},"
            f"{cal_grid.growth_factor}): refusing to stamp a state as a "
            "column it is not on.")
    if src["T_soil"].shape[1] != attested.n_layers:
        raise SystemExit(
            f"source has {src['T_soil'].shape[1]} layers but the attestation "
            f"says {attested.n_layers}.")
    out["soil_dz"] = np.asarray(make_soil_grid(cal_grid).dz, dtype=np.float64)

    if args.target_clm_surfdata:
        import jax.numpy as jnp
        from legoesm.land.boundary_data import init_land_surface_data
        from legoesm.land.config import MultiLayerLandConfig
        from legoesm.land.restart import (
            HYDRAULICS_SOURCE_CLM_MAP, HYDRAULICS_SOURCE_SURFDATA_COSBY)
        from legoesm.land.richards import psi_dry_floor
        from legoesm.land.soil_hydraulics import psi_from_theta
        src_stamp = json.loads(str(hyd_json if hyd_json is not None
                                   else src["soil_hydraulics_json"]))
        if (src_stamp.get("parameter_source") != HYDRAULICS_SOURCE_SURFDATA_COSBY
                or src_stamp.get("parameter_md5") != file_md5(args.surfdata)):
            raise SystemExit(
                "the relative-wetness rebuild rebuilds the source soil from "
                "--surfdata (Cosby); the source's stamp names other hydraulics: "
                f"{src_stamp}")
        h_a = args.vg_air_entry_m
        cfg_src = MultiLayerLandConfig(soil_grid=cal_grid)
        cfg_src = cfg_src._replace(
            hydraulics=cfg_src.hydraulics._replace(vg_air_entry_m=h_a))
        h_src = init_land_surface_data(args.surfdata, src_grid, cfg_src,
                                       0.0)[0].hydraulics
        if src_stamp.get("retention_curve") != h_src.retention_curve:
            raise SystemExit(
                f"the source's stamp names a {src_stamp.get('retention_curve')} "
                f"retention curve; the rebuilt Cosby soil is "
                f"{h_src.retention_curve}.")
        h_tgt = _target_hydraulics(args, dst_lat, dst_lon)
        shape_src = np.shape(src["theta_soil"])
        theta = out["theta_soil"]
        lo_s, sat_s = (a[nearest] for a in floor_and_saturation(h_src, shape_src))
        lo_t, sat_t = floor_and_saturation(h_tgt, np.shape(theta))
        theta_new, n_clipped = rebuild_relative_wetness(theta, lo_s, sat_s,
                                                        lo_t, sat_t)
        check_above_dry_floor(theta_new, out["soil_dz"], lo_t)
        dz = np.asarray(out["soil_dz"], np.float64).reshape(1, -1)
        dw = ((theta_new - np.asarray(theta, np.float64)) * dz).sum(1)
        t64 = np.asarray(theta, np.float64)    # donor water the [0, 1] clip set aside
        clip_m = ((np.clip(t64, lo_s, sat_s) - t64) * dz).sum(1)
        out["theta_soil"] = theta_new
        out["psi_soil"] = np.asarray(jnp.maximum(
            psi_from_theta(jnp.asarray(theta_new), h_tgt), psi_dry_floor(h_tgt)),
            dtype=np.float64)
        out["soil_hydraulics_json"] = np.array(json.dumps(soil_hydraulics_stamp(
            h_tgt.retention_curve, HYDRAULICS_SOURCE_CLM_MAP,
            args.target_clm_surfdata)))
        floor_report = {
            "method": "relative wetness between dry floor and saturation, "
                      "donor soil -> target soil (user 2026-11-12)",
            "target_soil": pathlib.Path(args.target_clm_surfdata).name,
            "target_soil_md5": file_md5(args.target_clm_surfdata),
            "source_soil_hydraulics": src_stamp,
            "vg_air_entry_m": h_a,
            "precision": "float64",
            "n_layers_clipped": n_clipped,
            "clipped_donor_water_mm_max_per_column": 1e3 * float(
                np.abs(clip_m).max()),
            "column_water_change_mm": {
                "min": 1e3 * float(dw.min()), "max": 1e3 * float(dw.max()),
                "mean": 1e3 * float(dw.mean())},
        }
    else:
        floor_report = "not rebuilt (no --target-clm-surfdata)"
    print(f"soil-water rebuild: {floor_report}")

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
    except Exception:
        sha = "unknown"
    meta.update({
        "grid_type": args.target_grid,
        "resolution": args.target_resolution,
        "regridded_from": pathlib.Path(args.source).name,
        "regridded_from_md5": hashlib.md5(
            pathlib.Path(args.source).read_bytes()).hexdigest(),
        "regrid_script": "scripts/data/regrid_land_ic.py",
        "regrid_git_sha": sha,
        "regrid_n_source_land": n_land,
        "source_soil_column_attested": args.source_soil_column,
        "soil_water_rebuild": floor_report,
    })
    out["metadata_json"] = np.str_(json.dumps(meta))

    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}: {dst_lat.size} columns from {n_land} source land "
          f"columns ({meta['grid_type']} {meta['resolution']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
