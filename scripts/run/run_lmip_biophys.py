#!/usr/bin/env python
"""Global **biophysics-only** land driver forced by CRU-JRA reanalysis (LMIP).

Operational runbook: ``docs/land/lmip_biophys_runbook.md``.
It is a copy of the ``run_lmip_smoke.py`` template with the *idealised* per-step
forcing replaced by **real CRU-JRA reanalysis** (CLM datm format), disaggregated
from 6-hourly to the model timestep and streamed through ``lax.scan`` as an
explicit per-step input (SegmentForcing doctrine).  ``run_lmip_smoke.py`` is kept
untouched as the synthetic-forcing smoke test.

By default the configuration matches ``run_lmip_smoke`` exactly:
``MultiLayerLandConfig`` with prescribed seasonal LAI (CLM5 monthly climatology,
one-year cycle) and **carbon disabled** (``carbon="none"``) — energy + water +
snow + soil temperature only.  No NBP; the carbon cycle is a later workstream.

``physics.calibrated_land_physics`` REPLACES that default with the land model
the baked per-plant-type tables were fitted under: MOST exchange, big-leaf
surface energy balance, Farquhar stomata on a PRESCRIBED (time-constant) leaf
carbon rather than the seasonal LAI climatology, and the calibration soil column
(8 layers over 3 m, growth 1.5).  The carbon pools are still not spun up — they
are re-derived and discarded every step, exactly as the offline calibrator does,
so the fitted conductance acts on the leaf area it was fitted with.  Use it when
the resulting soil state will initialise a coupled run on that same land model;
see ``docs/land/land_dual_target_calibration_runbook.md``.

Default timestep is **1 h** (``--dt 3600``); pass ``--dt 1800`` for 30-min steps.
Default grid is **latlon ~2°** (``--grid-type latlon --resolution 90`` -> 90x180).

Usage::

    # synthetic forcing (no data needed), quick CI-scale smoke
    JAX_ENABLE_X64=1 python scripts/run/run_lmip_biophys.py \\
        --surfdata data/legoesm_surfdata_v1.nc --resolution 24 --n-steps 48

    # real CRU-JRA on Derecho
    JAX_ENABLE_X64=1 python scripts/run/run_lmip_biophys.py \\
        --surfdata data/legoesm_surfdata_v1.nc --resolution 90 \\
        --forcing-dir $SCRATCH/crujra --year 2023 --start-doy 196 \\
        --n-steps 240 --dt 3600 --output lmip_biophys
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from legoesm.land.config import MultiLayerLandConfig, LandConfig, resolve_land_config
from legoesm.surface_albedo import LandAlbedoConfig
from legoesm.land.soil_grid import SoilGridConfig
from legoesm.land.soil_thermal import SoilThermalConfig
from legoesm.land.canopy import CanopyConfig
from legoesm.land.surface_scheme import SimpleSEBConfig
from legoesm.land.stomata import StomataConfig
from legoesm import constants
from legoesm.land.multilayer_land import (
    step_multilayer_land,
    step_multilayer_land_with_diagnostics,
    init_multilayer_land_state,
)
from legoesm.land.slab_land import step_land
from legoesm.land.boundary_data import init_land_surface_data, make_step_land_params_updater
from legoesm.land.forcing import stage_forcing, stage_forcing_years
from legoesm.land.output_tapes import (
    accumulate_tape_step, build_slot_indices, finalize_tape,
    init_tape_accumulator, load_output_config,
)
from legoesm.land.restart import (
    HYDRAULICS_SOURCE_SURFDATA_COSBY, convert_ic_soil_water, load_land_restart,
    merge_land_restart_into_template, save_land_restart, soil_hydraulics_stamp,
)

U_MIN = 1.0
_SEC_PER_DAY = 86400.0


def make_grid(grid_type: str, resolution: int):
    """Model grid with the ModelDriver/run_amip ``--resolution N`` convention
    (latlon -> N x 2N; cubed_sphere -> CN; gaussian -> TN).  Mirrors
    ``run_lmip_smoke.make_grid`` (kept separate so that smoke driver is untouched).
    """
    from legoesm.driver.config import normalize_grid_type
    gt = normalize_grid_type(grid_type)
    if gt == "cubed_sphere":
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        return create_cubed_sphere(resolution)
    if gt == "gaussian":
        from legoesm.grids.gaussian import create_gaussian_grid
        return create_gaussian_grid(resolution)
    if gt == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        return create_latlon_grid(resolution)
    if gt == "mpas":                                  # voronoi / icosahedral
        from legoesm.grids.voronoi import create_voronoi_mesh
        return create_voronoi_mesh(resolution)       # N = SCVT subdivision level
    raise ValueError(f"unsupported grid_type {grid_type!r}")


def grid_latlon_rad(grid):
    """Per-column ``(lat, lon)`` in radians (the surfdata loader's order)."""
    if hasattr(grid, "lat2d") and hasattr(grid, "lon2d"):
        lat, lon = np.asarray(grid.lat2d), np.asarray(grid.lon2d)
    elif hasattr(grid, "latCell") and hasattr(grid, "lonCell"):
        lat, lon = np.asarray(grid.latCell), np.asarray(grid.lonCell)
    else:
        lat, lon = np.asarray(grid.lat), np.asarray(grid.lon)
    return jnp.asarray(lat.ravel()), jnp.asarray(lon.ravel())


def build_model_times(start_doy: float, dt: float, n_steps: int, *, synthetic: bool):
    """Model step times in seconds since the forcing-year start.

    Synthetic forcing starts its clock at 0, so synthetic runs start at day 0
    regardless of ``--start-doy`` (a warning is printed)."""
    t0 = 0.0 if synthetic else float(start_doy) * _SEC_PER_DAY
    return t0 + dt * np.arange(n_steps, dtype=np.float64)


def _args_from_config(cfg, cli_args) -> argparse.Namespace:
    """Build the internal argument namespace from a validated LMIPConfig.
    CLI still supplies ``--output-dir`` and (optional) ``--restart-from``
    overrides so a chained run doesn't need a config edit."""
    ns = argparse.Namespace(
        output=cli_args.output_dir,
        n_devices=int(getattr(cli_args, "n_devices", 1)),
        no_pack_land=bool(getattr(cli_args, "no_pack_land", False)),
        grid_type=cfg.grid["type"],
        resolution=int(cfg.grid["resolution"]),
        land_mode=cfg.physics["land_mode"],
        surface_scheme=cfg.physics["surface_scheme"],
        bulk=cfg.physics["bulk_scheme"],
        # Composable physics knobs (defaults = the AMIP-consistent multilayer
        # canopy).  See lmip_config.validate_config for bounds/validation.
        stomatal_model=cfg.physics.get("stomatal_model", "ball_berry"),
        stomata_enabled=bool(cfg.physics.get("stomata_enabled", False)),
        calibrated_land_physics=bool(
            cfg.physics.get("calibrated_land_physics", False)),
        carbon_prognostic=bool(cfg.physics.get("carbon_prognostic", False)),
        vc_max25=cfg.physics.get("vc_max25", None),
        g1=cfg.physics.get("g1", None),
        gs_max=cfg.physics.get("gs_max", None),
        snow_albedo=bool(cfg.physics.get("snow_albedo_feedback", True)),
        enable_freeze_thaw=bool(cfg.physics.get("enable_freeze_thaw", False)),
        soil_ice_impedance_exponent=cfg.physics.get("soil_ice_impedance_exponent"),
        albedo=cfg.physics.get("albedo") or {},
        glacier_albedo_vis=cfg.physics.get("glacier_albedo_vis", None),
        glacier_albedo_nir=cfg.physics.get("glacier_albedo_nir", None),
        root_depth_per_pft=cfg.physics.get("root_depth_per_pft", None),
        theta_wp_per_pft=cfg.physics.get("theta_wp_per_pft", None),
        theta_fc_per_pft=cfg.physics.get("theta_fc_per_pft", None),
        soil_n_layers=int(cfg.physics.get("soil_n_layers", 8)),
        soil_depth_m=float(cfg.physics.get("soil_depth_m", 0.0)),
        soil_growth_factor=float(cfg.physics.get("soil_growth_factor", 2.0)),
        surfdata=cfg.surfdata["path"],
        forcing_dir=cfg.forcing.get("data_dir", ""),
        prefix=cfg.forcing.get("prefix", ""),
        suffix=cfg.forcing.get("suffix", ""),
        year=int(cfg.forcing["year_start"]),
        year_end=int(cfg.forcing["year_end"]),
        start_doy=float(cfg.time["start_doy"]),
        dt=float(cfg.time["dt"]),
        n_steps=int(cfg.time["n_steps"]),
        k_neighbors=int(cfg.forcing.get("k_neighbors", 4)),
        land_mask_file=cfg.land_mask_file,
        land_frac_min=cfg.land_frac_min,
        # CLI overrides the config here for chaining ergonomics.
        restart_from=cli_args.restart_from or cfg.restart.get("from", ""),
        carbon_ic=cfg.restart.get("carbon_ic", ""),
        output_config="",                        # embedded output block is used directly
        _cfg_output_tapes=cfg.output,            # -> load_output_config indirection below
        _cfg_luc=cfg.raw.get("land_use_change") or {},   # E_LUC bookkeeping block
        _cfg_land_cover_dataset=cfg.surfdata.get("land_cover_dataset", "clm5"),
    )
    return ns


# CF-style metadata for every output variable (long_name, UDUNITS ``units``, and a
# CF ``standard_name`` where one exists).  Single source of truth for the tape and
# revert-map writers; sign / positive direction is stated in the long_name.
_VAR_META = {
    "T_sfc":          {"long_name": "surface skin temperature", "units": "K",
                       "standard_name": "surface_temperature"},
    "T_soil_top":     {"long_name": "top soil-layer temperature", "units": "K",
                       "standard_name": "soil_temperature"},
    "theta_soil_top": {"long_name": "top soil-layer volumetric water content",
                       "units": "m3 m-3",
                       "standard_name": "volume_fraction_of_condensed_water_in_soil"},
    "snow_depth":     {"long_name": "snow water equivalent", "units": "kg m-2",
                       "standard_name": "surface_snow_amount"},
    "albedo":         {"long_name": "surface broadband shortwave albedo", "units": "1",
                       "standard_name": "surface_albedo"},
    "shflx":          {"long_name": "surface sensible heat flux (positive up, into atmosphere)",
                       "units": "W m-2", "standard_name": "surface_upward_sensible_heat_flux"},
    "lhflx":          {"long_name": "surface latent heat flux (positive up, into atmosphere)",
                       "units": "W m-2", "standard_name": "surface_upward_latent_heat_flux"},
    "Rnet":           {"long_name": "net radiation into the surface (SW absorbed + net LW)",
                       "units": "W m-2", "standard_name": "surface_net_downward_radiative_flux"},
    "runoff":         {"long_name": "total runoff (surface + subsurface freshwater flux)",
                       "units": "kg m-2 s-1", "standard_name": "runoff_flux"},
    "precip":         {"long_name": "total precipitation rate", "units": "kg m-2 s-1",
                       "standard_name": "precipitation_flux"},
    "LAI":            {"long_name": "leaf area index", "units": "m2 m-2",
                       "standard_name": "leaf_area_index"},
    "GPP":            {"long_name": "gross primary production (carbon uptake)",
                       "units": "gC m-2 day-1",
                       "standard_name": "gross_primary_productivity_of_biomass_expressed_as_carbon"},
    "ET":             {"long_name": "evapotranspiration (latent-heat-equivalent, lhflx / L_v)",
                       "units": "mm day-1", "standard_name": "water_evapotranspiration_flux"},
    "transp":         {"long_name": "canopy transpiration (LE_canopy / L_v)", "units": "mm day-1",
                       "standard_name": "transpiration_flux"},
    "soil_evap":      {"long_name": "soil / ground evaporation (LE_soil / L_v)", "units": "mm day-1",
                       "standard_name": "water_evaporation_flux_from_soil"},
    "NBP":            {"long_name": "net biome production (d(total column carbon)/dt; "
                                    "positive = land gaining carbon). Prognostic "
                                    "carbon only; 0 when the pools are prescribed",
                       "units": "gC m-2 day-1",
                       "standard_name": "surface_net_downward_mass_flux_of_carbon_dioxide_"
                                        "expressed_as_carbon_due_to_all_land_processes"},
    "C_total":        {"long_name": "total column carbon (8 pools summed)",
                       "units": "gC m-2"},
    "C_soil":         {"long_name": "soil organic carbon (active + slow + passive)",
                       "units": "gC m-2", "standard_name": "soil_mass_content_of_carbon"},
    "C_veg":          {"long_name": "live vegetation carbon (labile + foliage + root + wood)",
                       "units": "gC m-2", "standard_name": "vegetation_mass_content_of_carbon"},
    "reverted":       {"long_name": "NaN-revert guard rate (fraction of steps reverted; "
                                    ">0 = numerically diverging cell)", "units": "1"},
    "land_fraction":  {"long_name": "surfdata land fraction (land + lake + glacier)", "units": "1",
                       "standard_name": "land_area_fraction"},
    "revert_count":   {"long_name": "count of steps the NaN-revert guard fired for this cell",
                       "units": "1"},
}


def _apply_cf_metadata(ds):
    """Attach per-variable long_name/units/standard_name + coordinate units +
    the CF Conventions flag to an output ``xarray.Dataset`` (in place)."""
    for v in ds.data_vars:
        ds[v].attrs.update(_VAR_META.get(v, {}))
    if "lat" in ds.coords or "lat" in ds:
        ds["lat"].attrs.update({"long_name": "latitude", "units": "degrees_north",
                                "standard_name": "latitude"})
    if "lon" in ds.coords or "lon" in ds:
        ds["lon"].attrs.update({"long_name": "longitude", "units": "degrees_east",
                                "standard_name": "longitude"})
    if "time" in ds.coords or "time" in ds:
        # NB: use a plain UDUNITS duration ("days"), NOT "days since ...year_start",
        # which xarray would try to CF-decode into a datetime and fail (year_start
        # is not a real reference date).  The reference is stated in long_name.
        ds["time"].attrs.update({
            "long_name": "time (days since Jan 1 of the run's first year, noleap calendar)",
            "units": "days"})
    ds.attrs.setdefault("Conventions", "CF-1.8")
    return ds


def _column_carbon(carbon):
    """Total column carbon [gC/m2] = the eight CarbonState pools summed.

    Summed over ``_fields`` rather than a hand-listed set, so a pool added to
    CarbonState later cannot silently drop out of NBP.
    """
    return sum(getattr(carbon, f) for f in carbon._fields)


def _nonfinite_per_col(tree, ncol: int):
    """Per-column bool ``(ncol,)``: True where ANY state leaf is non-finite in
    that column.  Columns are independent in the offline land model, so this
    lets the driver revert only the failing columns (not the whole grid).
    Assumes every per-column leaf has axis 0 = the column axis; non-column
    leaves (wrong leading dim / scalars) are skipped.
    """
    flags = []
    for leaf in jax.tree_util.tree_leaves(tree):
        if getattr(leaf, "ndim", 0) < 1 or leaf.shape[0] != ncol:
            continue
        nf = ~jnp.isfinite(leaf)
        if leaf.ndim > 1:
            nf = jnp.any(nf, axis=tuple(range(1, leaf.ndim)))
        flags.append(nf)
    if not flags:
        return jnp.zeros(ncol, dtype=bool)
    return jnp.any(jnp.stack(flags, axis=0), axis=0)


def resolve_lulcc(land_cover_dataset: str, n_cover_years: int, cover_years) -> str:
    """Validate the declared land-cover dataset against the loaded surfdata and
    return a one-line transient-cover status for the run banner.

    ``land_cover_dataset`` (from ``surfdata.land_cover_dataset``) is the config's
    declared cover source: ``clm5`` = the static single-year base; any of
    ``luh2|luh3|hyde|pongratz|kk10`` = a transient anthropogenic reconstruction.

    The transient-cover engine (``make_step_land_params_updater`` +
    per-step ``year`` threading) keys off the surfdata's NUMBER OF COVER YEARS,
    not off this field — so a run that *declares* a reconstruction but is handed a
    single-year surfdata would SILENTLY apply no land-use change.  That is the
    "no silent no-op" failure the codebase forbids, so raise instead: the
    reconstruction must first be baked into a transient surfdata
    (``scripts/data/build_anthropogenic_surfdata.py --dataset <name>`` for
    HYDE/Pongratz/KK10, or ``build_luh2_transient_surfdata`` for LUH2/3) and
    ``surfdata.path`` pointed at it.  ``clm5`` + a multi-year surfdata is allowed
    (transient cover still applies) but the banner flags the provenance mismatch.
    """
    from legoesm.land.surface_data.datasets import validate_land_cover_dataset
    validate_land_cover_dataset(land_cover_dataset)          # known-name guard (raises)
    transient = n_cover_years > 1
    if land_cover_dataset != "clm5" and not transient:
        raise SystemExit(
            f"land_cover_dataset={land_cover_dataset!r} declares a transient LULCC "
            f"reconstruction, but the surfdata carries a single cover year — no "
            f"land-use change would be applied (silent no-op).  Build a transient "
            f"surfdata first (scripts/data/build_anthropogenic_surfdata.py "
            f"--dataset {land_cover_dataset}) and set surfdata.path to it, or use "
            f"land_cover_dataset=clm5 for a static-cover run.")
    if transient:
        y0, y1 = int(cover_years[0]), int(cover_years[-1])
        prov = "" if land_cover_dataset != "clm5" else " [dataset=clm5 but surfdata is transient]"
        return f"transient LULCC ON ({land_cover_dataset}, {n_cover_years} cover years {y0}-{y1}){prov}"
    return f"static cover ({land_cover_dataset})"


def _gather_gsd_columns(gsd, idx: np.ndarray):
    """Subset every per-column field of GlobalSurfaceData to ``idx``."""
    _ax0 = ("sand_frac", "clay_frac", "organic", "bulk_density",
            "soil_color", "cell_area")
    _cover = ("f_land", "f_lake", "f_glacier")
    _monthly = ("lai_monthly", "sai_monthly", "htop_monthly", "hbot_monthly")
    upd = {}
    for fn in _ax0:
        upd[fn] = np.take(np.asarray(getattr(gsd, fn)), idx, axis=0)
    for fn in _cover:
        raw = np.asarray(getattr(gsd, fn))
        ax = 0 if raw.ndim == 1 else 1
        upd[fn] = np.take(raw, idx, axis=ax)
    pft_raw = np.asarray(gsd.pft_frac)
    pft_ax = 0 if pft_raw.ndim == 2 else 1
    upd["pft_frac"] = np.take(pft_raw, idx, axis=pft_ax)
    for fn in _monthly:
        upd[fn] = np.take(np.asarray(getattr(gsd, fn)), idx, axis=1)
    return gsd._replace(**upd)


def _pad_gsd_columns(gsd, ncol_active: int, n_devices: int, pad_fn):
    """Repeat-pad every per-column field of GlobalSurfaceData to a multiple of
    ``n_devices``."""
    _ax0 = ("sand_frac", "clay_frac", "organic", "bulk_density",
            "soil_color", "cell_area")
    _cover = ("f_land", "f_lake", "f_glacier")
    _monthly = ("lai_monthly", "sai_monthly", "htop_monthly", "hbot_monthly")
    upd = {}
    col_pad = 0
    for fn in _ax0:
        arr, col_pad, _ = pad_fn(getattr(gsd, fn), ncol_active, n_devices, axis=0)
        upd[fn] = arr
    for fn in _cover:
        raw = getattr(gsd, fn)
        ax = 0 if getattr(raw, "ndim", 0) == 1 else 1
        arr, _, _ = pad_fn(raw, ncol_active, n_devices, axis=ax)
        upd[fn] = arr
    pft_raw = gsd.pft_frac
    pft_ax = 0 if getattr(pft_raw, "ndim", 0) == 2 else 1
    pft_arr, _, _ = pad_fn(pft_raw, ncol_active, n_devices, axis=pft_ax)
    upd["pft_frac"] = pft_arr
    for fn in _monthly:
        arr, _, _ = pad_fn(getattr(gsd, fn), ncol_active, n_devices, axis=1)
        upd[fn] = arr
    return gsd._replace(**upd), col_pad


def _gather_tree_col(tree, idx: np.ndarray, orig_ncol: int):
    """Subset every array leaf whose leading axis equals ``orig_ncol``.
    Returns JAX arrays for JAX/NumPy array leaves so per-column config leaves
    never slip into static closures unsharded when ``col_pad == 0``."""
    idx_j = jnp.asarray(idx)

    def _f(x):
        if hasattr(x, "shape") and getattr(x, "ndim", 0) >= 1 and int(x.shape[0]) == orig_ncol:
            return jnp.asarray(x)[idx_j]
        return x

    return jax.tree_util.tree_map(_f, tree)


def _scatter_tree_col(base_tree, active_tree, idx: np.ndarray, orig_ncol: int):
    """Scatter ``active_tree`` back into ``base_tree`` at leading indices ``idx``
    on host NumPy (consumed directly by ``save_land_restart``, avoiding a
    redundant device upload)."""
    def _f(base, act):
        if hasattr(base, "shape") and getattr(base, "ndim", 0) >= 1 and int(base.shape[0]) == orig_ncol:
            out = np.array(base, copy=True)
            out[idx] = np.asarray(act)
            return out
        return np.asarray(act) if isinstance(act, jax.Array) else act

    return jax.tree_util.tree_map(_f, base_tree, active_tree)


def _updater_leaf_specs(pre):
    """Explicit per-field PartitionSpecs for CanopyUpdaterInputs / SEBUpdaterInputs.

    Keyed by field name (not array shape) so tiny grids with ``ncol == 12`` or
    ``17`` can never mis-shard lookup tables or monthly axes.
    """
    from jax.sharding import PartitionSpec as P

    _ax0 = frozenset(("soil_color", "glacier_col", "covered", "dom_idx"))
    _ax1 = frozenset(("lai_monthly", "htop_monthly", "sai_monthly",
                      "hbot_monthly", "pft_years"))
    vals = {}
    for fn in pre._fields:
        val = getattr(pre, fn)
        if val is None:
            vals[fn] = None
        elif fn in _ax0:
            vals[fn] = P("col")
        elif fn in _ax1:
            vals[fn] = P(None, "col")
        elif fn == "bare_fb":
            vals[fn] = jax.tree_util.tree_map(
                lambda x: None if x is None else (P("col") if getattr(x, "ndim", 0) >= 1 else P()),
                val,
                is_leaf=lambda x: x is None,
            )
        else:
            vals[fn] = P()
    return type(pre)(**vals)


def _place_with_specs(tree, specs, mesh):
    """Device-put every non-None leaf of ``tree`` with its matching PartitionSpec."""
    from jax.sharding import NamedSharding

    def _put(x, sp):
        if x is None or sp is None:
            return x
        return jax.device_put(jnp.asarray(x), NamedSharding(mesh, sp))

    return jax.tree_util.tree_map(_put, tree, specs, is_leaf=lambda x: x is None)


def _build_year_scan_runner(
    step_body_fn,
    *,
    col_mesh,
    config_step,
    updater_inputs,
    lat_rad_step,
    carbon_state,
    carbon_phi,
    state_template,
    tape_accums_template,
    revert_count_template,
    carbon_carry_template,
    forcing_template,
    doy_template,
    year_xs_template,
    slot_xs_template,
    ncol_step: int,
):
    """Build the compiled year-scan callable.

    When ``col_mesh`` is provided (``--n-devices > 1``), wraps the scan inside
    explicit ``shard_map`` over the ``"col"`` axis so every device runs its own
    independent columns with ZERO inter-device collectives (no cross-GPU
    ``while_loop`` sync or spurious all-gathers).  When ``col_mesh is None``
    (``--n-devices == 1``), wraps the scan in ``@jax.jit`` so multi-year runs
    compile once instead of re-tracing every year.
    """
    from jax.sharding import PartitionSpec as P
    from legoesm.parallel.shard_map_compat import shard_map

    def _is_arr_leaf(x):
        return isinstance(x, (jax.Array, np.ndarray))

    cfg_arr = jax.tree_util.tree_map(
        lambda x: jnp.asarray(x) if _is_arr_leaf(x) else None, config_step
    )
    cfg_static = jax.tree_util.tree_map(
        lambda x: None if _is_arr_leaf(x) else x, config_step
    )

    if col_mesh is None:
        @jax.jit
        def _run_serial(carry, xs, cfg_a, upd_in, lat_in, cstate_in, cphi_in):
            cfg_in = jax.tree_util.tree_map(
                lambda a, s: s if a is None else a,
                cfg_a, cfg_static, is_leaf=lambda x: x is None,
            )
            return jax.lax.scan(
                lambda c, x: step_body_fn(c, x, cfg_in, upd_in, lat_in, cstate_in, cphi_in),
                carry, xs,
            )

        def _runner(carry, xs):
            return _run_serial(
                carry, xs, cfg_arr, updater_inputs, lat_rad_step, carbon_state, carbon_phi
            )

        _runner.jitted = _run_serial
        _runner.static_args = (cfg_arr, updater_inputs, lat_rad_step, carbon_state, carbon_phi)
        return _runner

    def _ax0_spec(tree):
        return jax.tree_util.tree_map(
            lambda x: (
                None if x is None else (
                    P("col")
                    if (hasattr(x, "shape") and getattr(x, "ndim", 0) >= 1 and int(x.shape[0]) == ncol_step)
                    else P()
                )
            ),
            tree,
            is_leaf=lambda x: x is None,
        )

    def _tape_spec(accums):
        return {
            name: {
                k: (P() if k == "count" else P(None, "col"))
                for k in acc.keys()
            }
            for name, acc in accums.items()
        }

    carry_specs = (
        _ax0_spec(state_template),
        _tape_spec(tape_accums_template),
        P("col"),
        _ax0_spec(carbon_carry_template),
    )
    xs_specs = (
        jax.tree_util.tree_map(
            lambda x: (
                None if x is None else (
                    P(None, "col")
                    if (hasattr(x, "shape") and getattr(x, "ndim", 0) >= 2 and int(x.shape[1]) == ncol_step)
                    else P()
                )
            ),
            forcing_template,
            is_leaf=lambda x: x is None,
        ),
        P(),
        P(),
        jax.tree_util.tree_map(lambda _: P(), slot_xs_template),
    )
    cfg_specs = _ax0_spec(cfg_arr)
    upd_specs = _updater_leaf_specs(updater_inputs)
    lat_spec = P("col")
    cstate_specs = _ax0_spec(carbon_state)
    cphi_spec = None if carbon_phi is None else P("col")

    cfg_arr_sh = _place_with_specs(cfg_arr, cfg_specs, col_mesh)
    upd_sh = _place_with_specs(updater_inputs, upd_specs, col_mesh)
    lat_sh = _place_with_specs(lat_rad_step, lat_spec, col_mesh)
    cstate_sh = _place_with_specs(carbon_state, cstate_specs, col_mesh)
    cphi_sh = _place_with_specs(carbon_phi, cphi_spec, col_mesh)

    def _sharded_body(carry, xs, cfg_a, upd_in, lat_in, cstate_in, cphi_in):
        cfg_in = jax.tree_util.tree_map(
            lambda a, s: s if a is None else a,
            cfg_a, cfg_static, is_leaf=lambda x: x is None,
        )
        return jax.lax.scan(
            lambda c, x: step_body_fn(c, x, cfg_in, upd_in, lat_in, cstate_in, cphi_in),
            carry, xs,
        )

    _run_sharded = jax.jit(
        shard_map(
            _sharded_body,
            mesh=col_mesh,
            in_specs=(carry_specs, xs_specs, cfg_specs, upd_specs, lat_spec, cstate_specs, cphi_spec),
            out_specs=(carry_specs, None),
            check_vma=False,
        )
    )

    def _runner(carry, xs):
        return _run_sharded(carry, xs, cfg_arr_sh, upd_sh, lat_sh, cstate_sh, cphi_sh)

    _runner.jitted = _run_sharded
    _runner.static_args = (cfg_arr_sh, upd_sh, lat_sh, cstate_sh, cphi_sh)
    _runner.carry_specs = carry_specs
    _runner.xs_specs = xs_specs
    return _runner


def _report_eluc(args, gsd) -> None:
    """Compute + report annual E_LUC when land-use-change bookkeeping is enabled.

    A post-run diagnostic: the bookkeeping is annual and independent of the
    biophysics scan, so it runs once over the transient cover series (no effect
    on the physics run).  No-op unless ``land_use_change.scheme == "bookkeeping"``.
    """
    luc_block = getattr(args, "_cfg_luc", None) or {}
    if luc_block.get("scheme", "none") != "bookkeeping":
        return
    from legoesm.land.land_use_change import (
        LandUseChangeConfig, annual_eluc_series, validate_luc_config)

    fields = LandUseChangeConfig._fields
    luc_cfg = LandUseChangeConfig(**{k: v for k, v in luc_block.items() if k in fields})
    validate_luc_config(luc_cfg)
    nyear = int(np.asarray(gsd.pft_frac).shape[0])
    if nyear <= 1:
        print("E_LUC: bookkeeping enabled but surfdata is single-year (static "
              "cover) — no land-use transitions to bookkeep.")
        return

    eluc_pgc, _ = annual_eluc_series(gsd.pft_frac, gsd.cell_area, luc_cfg)
    years = np.asarray(gsd.years).astype(int)
    eluc = np.asarray(eluc_pgc)
    print(f"E_LUC (bookkeeping): {int(years[0])}-{int(years[-1])} | "
          f"cumulative {eluc.sum():.4f} PgC | mean {eluc.mean():.4f} PgC/yr | "
          f"final year {eluc[-1]:.4f} PgC/yr")
    # Fidelity: the bookkeeping is driven by NET year-to-year cover change. For a
    # dataset that natively carries gross transitions (LUH2/LUH3) this understates
    # shifting-cultivation emissions until the gross-transition path is wired.
    from legoesm.land.surface_data.datasets import has_gross_transitions
    dataset = getattr(args, "_cfg_land_cover_dataset", "clm5")
    if has_gross_transitions(dataset):
        print(f"  NOTE: {dataset} carries native gross transitions, but E_LUC here "
              f"uses NET cover change — gross-transition emissions are understated.")
    out = Path(f"{args.output}.eluc_annual.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, np.column_stack([years, eluc]),
               header="year  E_LUC_PgC_per_yr", fmt=["%d", "%.6e"])
    print(f"  wrote {out}")


def run(args) -> int:
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    grid = make_grid(args.grid_type, args.resolution)
    lat_rad, lon_rad = grid_latlon_rad(grid)
    ncol = lat_rad.shape[0]

    # Estimate the PEAK forcing pytree memory (ONE year at a time — chunked
    # scan runs per-year).  Fail fast with a concrete size + suggested fix if
    # a single year's forcing wouldn't fit in a soft budget (24 GiB —
    # comfortable on a 40 GB A100).  1 year of hourly at 2° ≈ 16 GiB float64.
    _ATM_TO_SURFACE_N_FIELDS = 14                # T, q, p, wind, sw, lw, precip, snow, cos_z, ρ, CO2, ...
    _BYTES_PER_ELEM = 8                           # float64
    _STEPS_PER_YEAR_MAX = int(365.0 * 86400.0 / max(float(args.dt), 1.0))
    peak_year_steps = min(int(args.n_steps), _STEPS_PER_YEAR_MAX)
    est_bytes = peak_year_steps * ncol * _ATM_TO_SURFACE_N_FIELDS * _BYTES_PER_ELEM
    est_gib = est_bytes / (1024 ** 3)
    _FORCING_BUDGET_GIB = 24.0
    if est_gib > _FORCING_BUDGET_GIB:
        print(f"ERROR: per-year forcing pytree ({est_gib:.1f} GiB) exceeds the "
              f"soft budget ({_FORCING_BUDGET_GIB} GiB).", file=sys.stderr)
        print(f"  peak_year_steps={peak_year_steps} x ncol={ncol} x "
              f"~{_ATM_TO_SURFACE_N_FIELDS} fields x {_BYTES_PER_ELEM} B\n",
              file=sys.stderr)
        print("Options:", file=sys.stderr)
        print("  - Coarser grid (e.g. biophysics/smoke_4deg template)",
              file=sys.stderr)
        print("  - Larger dt (fewer steps per year)", file=sys.stderr)
        print("  - CPU with more host RAM: qsub -l select=…:mem=128GB",
              file=sys.stderr)
        return 2

    # --- land config: SAME as run_lmip_smoke (carbon stays at its default
    #     "none"); --surface-scheme picks two-leaf canopy or SimpleSEB. ---
    # Explicit dispatch — raise on an unknown selector rather than silently
    # defaulting (dispatch hardening; validate_config also restricts these, so
    # this is the defense that catches a NEW scheme wired in without touching
    # the driver).
    if args.surface_scheme == "two_leaf_canopy":
        # The two-leaf canopy carries its OWN mechanistic Ball-Berry/Medlyn
        # stomata (selected by CanopyConfig.stomatal_model); per-column Vcmax25
        # comes from the surfdata PFT map.
        surf = CanopyConfig(max_iters=50, tol=1e-2, stomatal_model=args.stomatal_model)
    elif args.surface_scheme == "simple_seb":
        surf = SimpleSEBConfig()
    else:
        raise ValueError(
            f"unknown surface_scheme {args.surface_scheme!r} "
            "(expected 'two_leaf_canopy' or 'simple_seb')")
    # StomataConfig governs the SimpleSEB interactive-stomata path (the Jarvis
    # beta amip_sota disabled for over-transpiration, #730); the two-leaf canopy
    # ignores it (it has its own leaf conductance).  Only override a scalar the
    # user actually set (None -> land default / per-PFT surfdata value).
    _stom = {"enabled": bool(args.stomata_enabled), "stomata_model": args.stomatal_model}
    if args.vc_max25 is not None:
        _stom["Vc_max25"] = float(args.vc_max25)
    if args.gs_max is not None:
        _stom["gs_max"] = float(args.gs_max)
    if args.g1 is not None:
        _stom["g1_bb" if args.stomatal_model == "ball_berry" else "g1_med"] = float(args.g1)
    stomata = StomataConfig(**_stom)

    # --- Surface albedo + root-zone parameters, straight from the config ------
    # Generic values under generic names: ``physics.albedo`` carries
    # LandAlbedoConfig field values (absent field = the existing default, so an
    # empty block is bit-identical to every pre-existing LMIP run);
    # ``physics.glacier_albedo_vis``/``_nir`` set the ice-sheet base albedo pair
    # (absent = the uncalibrated module default); the three ``*_per_pft`` lists
    # (length-17, CLM5 PFT order) set per-column root-zone water uptake at the
    # dominant PFT (absent = the scalar MultiLayerLandConfig values).  All
    # values were validated by lmip_config.validate_config.
    _land_albedo = LandAlbedoConfig()._replace(
        **{k: float(v) for k, v in (args.albedo or {}).items()})
    if args.albedo and isinstance(surf, CanopyConfig):
        # The two-leaf canopy computes the sunlight it ABSORBS from the CLM
        # soil-colour albedo pair (a moisture-dependent visible/near-infrared
        # pair per column), not from this block: nothing here reaches the
        # canopy radiative transfer, so a brighter snow albedo set here does
        # not brighten the surface the radiation sees, and does not slow
        # snowmelt.  It still sets the albedo the run REPORTS below 1 W/m2 of
        # sunlight and the value handed to a coupled atmosphere.  The ice-sheet
        # pair (``glacier_albedo_vis``/``_nir``) DOES reach the canopy.  Say so
        # out loud rather than let a calibration look applied when it is not.
        warnings.warn(
            "physics.albedo is set and the surface scheme is the two-leaf "
            "canopy: these values change the REPORTED albedo only. The canopy "
            "takes its absorbed sunlight from the soil-colour albedo pair, so "
            "the snow and dry-soil calibration here does not alter absorbed "
            "shortwave or snowmelt on this lane.", RuntimeWarning, stacklevel=2)
    _glacier_alb = None
    if args.glacier_albedo_vis is not None:
        _glacier_alb = (float(args.glacier_albedo_vis),
                        float(args.glacier_albedo_nir))
    _pft_root = None
    if args.root_depth_per_pft is not None:
        _pft_root = {
            "root_depth": np.asarray(args.root_depth_per_pft, dtype=np.float64),
            "theta_wp": np.asarray(args.theta_wp_per_pft, dtype=np.float64),
            "theta_fc": np.asarray(args.theta_fc_per_pft, dtype=np.float64),
        }

    if args.land_mode == "multilayer":
        # Vertical soil grid.  ``init_land_surface_data`` now remaps the surfdata
        # soil profile onto THIS grid (it forwards it to the loader), so a
        # non-default discretisation can no longer desync from the (ncol, n_layer)
        # Cosby hydraulics.  Defaults reproduce SoilGridConfig(); AMIP parity is
        # 10 layers / 3.0 m.
        # UNDER ``calibrated_land_physics`` this is REPLACED further down: the
        # soil grid becomes the calibration column (8 layers, 3 m, growth 1.5 —
        # same layer COUNT, so the loader still matches) and the carbon scheme
        # becomes ``differland`` rather than staying off.
        _soil_grid_cfg = SoilGridConfig(
            n_layers=int(args.soil_n_layers),
            growth_factor=float(args.soil_growth_factor),
            total_depth=float(args.soil_depth_m))
        base_cfg = MultiLayerLandConfig(
            surface_scheme=surf, soil_grid=_soil_grid_cfg,
            bulk_scheme=args.bulk, snow_albedo_feedback=bool(args.snow_albedo),
            stomata=stomata,
            land_albedo=_land_albedo,
            # Soil-water latent zero-curtain: off is bit-identical sensible-only
            # heat; on stabilises freezing boreal/Arctic columns.  Preserved
            # through init_land_surface_data (which only _replace()s hydraulics).
            thermal=SoilThermalConfig(enable_freeze_thaw=bool(args.enable_freeze_thaw)))
        # A land initial condition is only meaningful for the model it was
        # equilibrated under, so a spin-up feeding a calibrated coupled run has to
        # use the same one — including its soil column, which this driver
        # otherwise leaves at the loader default.  ONE shared definition, so the
        # calibration, the spin-up and the coupled run cannot drift apart.
        if getattr(args, "calibrated_land_physics", False):
            from legoesm.land.config import apply_calibrated_multilayer
            base_cfg = apply_calibrated_multilayer(base_cfg)
        # Prognostic pools need the carbon scheme ON even when the calibrated
        # physics bundle (which also sets it) is not selected.  _replace on the
        # nested CarbonConfig: nothing else about the scheme changes, so with the
        # flag off this line never runs and every existing run is byte-identical.
        if getattr(args, "carbon_prognostic", False):
            base_cfg = base_cfg._replace(
                carbon=base_cfg.carbon._replace(scheme="differland"))
        _e_ice = getattr(args, "soil_ice_impedance_exponent", None)
        if _e_ice is not None:
            base_cfg = base_cfg._replace(richards=base_cfg.richards._replace(
                ice_impedance_exponent=float(_e_ice)))
        # Diagnostics variant so the scan can tape GPP (the canopy's surface_out.gpp
        # is dropped from the TileResponse when carbon is off).  Same _impl as
        # step_multilayer_land — the 4th return (SurfaceFluxOutput) is already
        # computed, so this adds no cost.
        step_fn = step_multilayer_land_with_diagnostics
    elif args.land_mode == "slab":
        base_cfg = LandConfig(surface_scheme=surf)
        step_fn = step_land
    else:
        raise ValueError(
            f"unknown land_mode {args.land_mode!r} (expected 'multilayer' or 'slab')")
    base_cfg = resolve_land_config(args.land_mode, base_cfg)
    is_multilayer = (args.land_mode == "multilayer")

    config, _params_nominal, gsd = init_land_surface_data(
        args.surfdata, grid, base_cfg, args.start_doy, glacier_alb=_glacier_alb,
        pft_root_params=_pft_root)

    # --- CRU-JRA forcing: load -> regrid -> disaggregate to the model steps. ---
    # Year range: --year-end defaults to --year (single-year, backward-compat).
    # A larger --year-end triggers multi-year contiguous forcing.
    year_start = int(args.year)
    year_end = int(args.year_end) if args.year_end is not None else year_start
    if year_end < year_start:
        raise SystemExit(f"--year-end ({year_end}) < --year ({year_start})")
    multi_year = year_end > year_start

    # Per-year forcing-file check.  When a data_dir is set, EVERY year in the
    # range must have its Solr file staged.  Silent fallback to synthetic for
    # a missing intermediate year would load a fake full-year climatology and
    # blow up device memory (~30 GB on GPU for one year of 6h global fake
    # forcing).  Fail fast with a clean list + the exact fix command.
    if args.forcing_dir:
        missing = []
        for y in range(year_start, year_end + 1):
            p = Path(args.forcing_dir) / f"{args.prefix}.Solr.{y}{args.suffix}.nc"
            if not p.exists():
                missing.append((y, p))
        if missing:
            print("ERROR: CRU-JRA forcing not staged for the requested years:",
                  file=sys.stderr)
            for y, p in missing:
                print(f"  year {y}: missing {p}", file=sys.stderr)
            print("\nStage them first from a login node (repo root):",
                  file=sys.stderr)
            for y, _ in missing:
                print(f"  ./scripts/data/download_lmip_data.sh --year {y}",
                      file=sys.stderr)
            return 2
        synthetic = False
    else:
        synthetic = True
        if args.start_doy != 0.0:
            print("(synthetic forcing starts at day 0; --start-doy ignored)")

    dt = float(args.dt)
    model_times_s = build_model_times(args.start_doy, dt, args.n_steps, synthetic=synthetic)
    forcing_desc = ("synthetic" if synthetic
                    else f"CRU-JRA {year_start}"
                    + (f"-{year_end}" if multi_year else ""))
    _ft = bool(getattr(getattr(config, "thermal", None), "enable_freeze_thaw", False))
    # --- LULCC option: validate the declared land-cover dataset against the loaded
    # surfdata (fail fast on a declared-reconstruction / static-surfdata mismatch),
    # and validate the E_LUC bookkeeping config UP FRONT so a bad knob fails before
    # the run instead of in the post-run _report_eluc. ---
    _lc_dataset = getattr(args, "_cfg_land_cover_dataset", "clm5")
    _n_cover_years = int(np.asarray(gsd.pft_frac).shape[0])
    _lulcc_status = resolve_lulcc(_lc_dataset, _n_cover_years, np.asarray(gsd.years))
    _luc_block = getattr(args, "_cfg_luc", None) or {}
    _eluc_on = _luc_block.get("scheme", "none") == "bookkeeping"
    if _eluc_on:
        from legoesm.land.land_use_change import LandUseChangeConfig, validate_luc_config
        _fields = LandUseChangeConfig._fields
        validate_luc_config(
            LandUseChangeConfig(**{k: v for k, v in _luc_block.items() if k in _fields}))
    print(f"grid={args.grid_type} | {ncol} columns | surface={args.surface_scheme} | "
          f"carbon={config.carbon.scheme} | freeze_thaw={'on' if _ft else 'off'} | "
          f"cover={_lulcc_status} | E_LUC={'on' if _eluc_on else 'off'} | "
          f"dt={dt:.0f}s | n_steps={args.n_steps} | forcing={forcing_desc}")

    # Precompute per-year masks over model_times_s.  We stage forcing +
    # scan ONE YEAR AT A TIME in a Python loop below, so peak device memory
    # is one year's forcing pytree — not all N years concatenated (which
    # OOM'd the A100 at 5-yr × 2° hourly).
    tq = np.asarray(model_times_s, dtype=np.float64)
    _SEC_PER_YEAR = _SEC_PER_DAY * 365.0                    # noleap
    year_masks = []                                          # list[(year, mask)]
    for k, y in enumerate(range(year_start, year_end + 1)):
        t_lo, t_hi = k * _SEC_PER_YEAR, (k + 1) * _SEC_PER_YEAR
        mask = (tq >= t_lo) & (tq < t_hi)
        if mask.any():
            year_masks.append((y, mask))
    if not year_masks:
        raise SystemExit(
            f"no model times fall within years [{year_start}, {year_end}]")

    # T0 seed for cold-start soil temperature: stage just the first year's
    # first step (one AtmToSurface slice, ~100 KB) and extract T_lowest[0].
    # --restart-from overrides this anyway.
    allow_syn = synthetic
    _first_year, _first_mask = year_masks[0]
    _tq0_local = tq[_first_mask][:1]                          # already relative to year_start
    _seed_forcing = stage_forcing(
        lat_rad, lon_rad, _tq0_local,
        year=_first_year, data_dir=(None if synthetic else args.forcing_dir),
        prefix=args.prefix, suffix=args.suffix,
        k_neighbors=args.k_neighbors, allow_synthetic=allow_syn)
    T0 = _seed_forcing.T_lowest[0]
    del _seed_forcing                                          # free before real staging
    # Prognostic-carbon state carried out of a restart, bound on EVERY path
    # (slab mode and cold start included) so the carbon block below cannot hit
    # an UnboundLocalError.  None = no resumed pools.
    _restart_carbon = None
    _restart_phi = None
    # Hashes the surfdata once; every restart this run reads or writes uses it.
    _hyd_stamp = (soil_hydraulics_stamp(
        config.hydraulics.retention_curve, HYDRAULICS_SOURCE_SURFDATA_COSBY,
        args.surfdata) if args.land_mode == "multilayer" else None)
    def _cover1d(a):
        a = np.asarray(a)
        return a[0] if a.ndim == 2 else a
    if args.land_mask_file:
        from legoesm.grids.topography import load_land_fraction
        land_fraction = np.asarray(load_land_fraction(grid, args.land_mask_file)).ravel()
    else:
        land_fraction = (_cover1d(gsd.f_land) + _cover1d(gsd.f_lake)
                         + _cover1d(gsd.f_glacier))
    # A cell is "land" if the surfdata assigns it ANY land cover (land_frac_min
    # default 0.0).  This is the surfdata's own land definition, not an arbitrary
    # majority-land cutoff; the actual ``land_fraction`` is emitted in every output
    # so analysis can area-weight or threshold as it sees fit.  (Forcing is now
    # finite on every land column -- CRU-JRA regrids from land-only source -- so no
    # threshold is needed to dodge unforced coastal cells.)
    land = land_fraction > args.land_frac_min

    if args.land_mode == "slab":
        from legoesm.core.field import Field
        from legoesm.land.state import LandState
        z = lambda: jnp.zeros(ncol)
        state = LandState(
            T_soil=Field(T0, name="T_soil", units="K"),
            W_bucket=Field(jnp.full(ncol, 100.0), name="W_bucket", units="kg/m2"),
            snow_depth=Field(z(), name="snow_depth", units="kg/m2"),
            snow_age=Field(z(), name="snow_age", units="s"),
            runoff=z(),
        )
    else:
        if args.restart_from:
            # Warm start from a prior end-state — bypass the cold-init T_soil
            # broadcast so the loaded profile survives verbatim.
            # Layer thicknesses, not just the count: 8 layers can span 3 m or
            # 6.375 m, and only the thicknesses tell a restart's soil profile
            # apart from one placed at different depths.
            from legoesm.land.soil_grid import make_soil_grid as _make_soil_grid
            loaded, restart_meta = load_land_restart(
                args.restart_from,
                expected_land_mode="multilayer",
                expected_ncol=ncol,
                expected_n_layers=config.soil_grid.n_layers,
                expected_soil_dz=_make_soil_grid(config.soil_grid).dz,
                # The calibration column is not this driver's historical
                # default, so an older restart carrying no stamp is almost
                # certainly on the wrong one: refuse rather than warn,
                # otherwise the chain re-saves that profile under the new
                # column's label.
                require_soil_dz=bool(getattr(
                    args, "calibrated_land_physics", False)))
            # A restart round-trips only the prognostic fields, leaving the
            # optional structural ones (surface_water, snow/ice bands,
            # canopy_state) as None — but step_multilayer_land returns them as
            # arrays, so feeding the bare loaded state into the lax.scan below
            # raises a carry pytree-structure mismatch.  Graft onto a canonical
            # cold-start template, as model_driver and run_land_spinup do.
            state = merge_land_restart_into_template(
                loaded, init_multilayer_land_state(ncol, config, T_init=288.0))
            # A restart evolved on other soil hydraulics keeps its water, not
            # its matric potential.
            state, _conv = convert_ic_soil_water(
                state, restart_meta, config.hydraulics, _hyd_stamp,
                _make_soil_grid(config.soil_grid).dz, land_mask=land,
                file_column_sig=restart_meta.get("soil_hydraulics_column_sig"),
                path=args.restart_from)
            if _conv is not None:
                print(f"restart: soil water converted to this run's hydraulics "
                      f"({_conv['stamp']['retention_curve']} -> "
                      f"{_conv['run_stamp']['retention_curve']}); psi re-derived")
            print(f"restart: loaded state from {args.restart_from} "
                  f"(t_end_s={restart_meta['t_end_s']:.1f}, "
                  f"steps_completed={restart_meta['n_steps_completed']})")
            # Carbon pools + permafrost phi if the writer had them (None for a
            # biophysics-only restart).  Consumed by the seeding block below,
            # where a RESUMED state takes precedence over a fresh finidat seed.
            _restart_carbon = restart_meta.get("carbon_state")
            _restart_phi = restart_meta.get("soil_frozen_fraction")
            # A restart that CARRIES pools, resumed with the pools switched off,
            # would run prescribed physics and then write the next restart with
            # no carbon at all -- the evolved pools would be destroyed by a
            # chained run that merely forgot a flag.  Refuse instead.
            if (_restart_carbon is not None
                    and not bool(getattr(args, "carbon_prognostic", False))):
                raise SystemExit(
                    f"{args.restart_from} carries prognostic carbon pools but "
                    "physics.carbon_prognostic is false. Resuming would run the "
                    "prescribed lane and then write a restart WITHOUT them, "
                    "discarding the evolved carbon. Set physics.carbon_prognostic="
                    "true to continue the run, or resume from a biophysics-only "
                    "restart.")
            # Pools without phi = the high-latitude SOM protection the seed was
            # equilibrated under is gone, and the Arctic carbon will decay.  It
            # is legitimate (an unprotected run writes exactly this), so warn
            # rather than fail -- but never let it pass unremarked.
            if _restart_carbon is not None and _restart_phi is None:
                warnings.warn(
                    f"{args.restart_from} carries carbon pools but no "
                    "soil_frozen_fraction: resuming UNPROTECTED. If these pools "
                    "came from a permafrost-protected seed, their high-latitude "
                    "SOM will now decay toward the unprotected equilibrium.",
                    RuntimeWarning, stacklevel=2)
        else:
            state = init_multilayer_land_state(ncol, config, T_init=288.0)
            state = state._replace(T_soil=jnp.broadcast_to(T0[:, None], state.T_soil.shape))

    # PRESCRIBED carbon state (fixed leaf carbon -> fixed LAI = C_fol/LCMA).  The
    # Farquhar branch of compute_effective_beta needs BOTH the differland scheme
    # and a non-None carbon state; with the scheme set and the state missing the
    # same dispatch silently runs JARVIS instead, a different stomatal model from
    # the one the baked conductance was fitted under.  The evolved pools are
    # discarded each step, exactly as the offline calibrator does, so no carbon
    # spin-up is needed.  None whenever the scheme is not differland, which keeps
    # every existing run byte-identical.
    _carbon_state = None
    if is_multilayer and config.stomata.enabled and config.carbon.scheme == "differland":
        from legoesm.land.carbon.carbon_cycle import init_carbon_state
        _carbon_state = init_carbon_state((ncol,), config.carbon)

    # --- PROGNOSTIC pools (opt-in): evolve them instead of discarding ---------
    # With physics.carbon_prognostic the pools become part of the scan CARRY, so
    # C_fol -> LAI feeds back on the conductance.  That is a different experiment
    # from the calibrated lane above, which is why it is opt-in and off by
    # default; with the flag off nothing below runs.
    _carbon_prognostic = bool(getattr(args, "carbon_prognostic", False))
    _carbon_phi = None
    if _carbon_prognostic:
        if _carbon_state is None:
            raise SystemExit(
                "physics.carbon_prognostic needs the multilayer land with "
                "stomata enabled and the differland carbon scheme; got "
                f"land_mode={args.land_mode!r}, stomata_enabled="
                f"{config.stomata.enabled}, carbon={config.carbon.scheme!r}.")
        _cic = getattr(args, "carbon_ic", "")
        if _restart_carbon is not None:
            # Resuming: the restart's pools ARE the current state.  Re-seeding
            # from the finidat here would silently rewind the carbon to t=0
            # while the physics carried on, so the restart wins and says so.
            _carbon_state = _restart_carbon
            _carbon_phi = _restart_phi
            if _cic:
                print(f"carbon IC: IGNORING restart.carbon_ic={_cic} — the "
                      "restart already carries evolved pools (a seed here would "
                      "rewind them)")
            else:
                print("carbon: resumed prognostic pools from the restart "
                      f"(permafrost phi {'threaded' if _carbon_phi is not None else 'absent'})")
        elif _cic:
            # STRICT whole-grid match: the pools are per-area stocks pinned to
            # the finidat's own cells, so the finidat must have been built on
            # THIS grid.  Passing the run's coordinates makes a same-count but
            # differently-ordered grid fail loudly instead of scrambling cells.
            from legoesm.land.carbon.global_init import load_finidat_carbon_ic
            _seed, _carbon_phi = load_finidat_carbon_ic(
                _cic, expect_ncol=ncol,
                target_lat_deg=np.rad2deg(np.asarray(lat_rad, dtype=np.float64)),
                target_lon_deg=np.rad2deg(np.asarray(lon_rad, dtype=np.float64)))
            if _seed is None:
                raise SystemExit(
                    f"restart.carbon_ic={_cic!r} is not a carbon finidat (one or "
                    "more of the eight pools is missing).")
            _carbon_state = _seed
            print(f"carbon IC: seeded {ncol} columns from {_cic} "
                  f"(permafrost phi {'threaded' if _carbon_phi is not None else 'absent'})")
        else:
            print(f"carbon: PROGNOSTIC from cold pools ({ncol} columns) — "
                  "soil carbon needs centuries to equilibrate, so seed with "
                  "restart.carbon_ic for anything but a mechanism test")

    # ----- land-only column packing (skip ~70% ocean cells) -----
    # Offline land columns are independent; ocean cells (land_fraction <=
    # land_frac_min) are masked to NaN in every tape and never read by land
    # cells.  Packing to land_idx cuts GPU compute, memory, and forcing staging
    # by ~3x while matching unpacked land cells to round-off.  Global-grid
    # templates are kept so restarts preserve exact global ncol shape, and
    # restart metadata stamps ``packed_land_columns`` / ``land_frac_min``.
    land_idx = np.flatnonzero(land)
    pack_land = (
        not bool(getattr(args, "no_pack_land", False))
        and 0 < int(land_idx.size) < ncol
    )
    _state_full_template = state
    _carbon_full_template = _carbon_state
    _phi_full_template = _carbon_phi
    if pack_land:
        ncol_active = int(land_idx.size)
        gsd_active = _gather_gsd_columns(gsd, land_idx)
        config_active = _gather_tree_col(config, land_idx, ncol)
        lat_rad_active = np.asarray(lat_rad)[land_idx]
        lon_rad_active = np.asarray(lon_rad)[land_idx]
        state = _gather_tree_col(state, land_idx, ncol)
        if _carbon_state is not None:
            _carbon_state = _gather_tree_col(_carbon_state, land_idx, ncol)
        if _carbon_phi is not None:
            _carbon_phi = _gather_tree_col(_carbon_phi, land_idx, ncol)
        print(f"[land-pack] packed {ncol_active}/{ncol} active land columns "
              f"(skipping {ncol - ncol_active} ocean columns)")
    else:
        ncol_active = ncol
        gsd_active = gsd
        config_active = config
        lat_rad_active = lat_rad
        lon_rad_active = lon_rad

    # ----- optional multi-device column sharding (--n-devices > 1) -----
    # Offline land columns are independent, so padding with repeat-column
    # semantics (no zeros -> no NaN in soil/canopy) and sharding along the
    # column axis via explicit shard_map across ``create_column_mesh(n_devices)``
    # scales linearly with zero inter-device communication.
    n_devices = int(getattr(args, "n_devices", 1))
    if n_devices < 1:
        raise ValueError(f"--n-devices must be >= 1, got {n_devices}")
    col_mesh = None
    col_pad = 0
    _state_pmask = None
    _carbon_pmask = None
    if n_devices > 1:
        from legoesm.parallel.column_shard import (
            create_column_mesh,
            pad_columns_repeat,
            pad_columns_repeat_axis,
            shard_columns_axis,
            unpad_columns,
        )
        local_avail = jax.local_device_count()
        if n_devices > local_avail:
            raise ValueError(
                f"--n-devices={n_devices} exceeds local JAX device count "
                f"({local_avail}); single-host column sharding requires "
                f"n_devices <= local_device_count()"
            )
        col_mesh = create_column_mesh(n_devices=n_devices)
        gsd_step, col_pad = _pad_gsd_columns(
            gsd_active, ncol_active, n_devices, pad_columns_repeat_axis
        )
        config_step, _, _ = pad_columns_repeat(config_active, ncol_active, n_devices)
        lat_rad_step, _, _ = pad_columns_repeat(lat_rad_active, ncol_active, n_devices)
        state, _, _state_pmask = pad_columns_repeat(state, ncol_active, n_devices)
        if _carbon_state is not None:
            _carbon_state, _, _carbon_pmask = pad_columns_repeat(
                _carbon_state, ncol_active, n_devices
            )
        if _carbon_phi is not None:
            _carbon_phi, _, _ = pad_columns_repeat(
                _carbon_phi, ncol_active, n_devices
            )
        ncol_step = ncol_active + col_pad
        ncol_body = ncol_step // n_devices
        print(
            f"[column-shard] shard_map over {ncol_active} columns across {n_devices} devices "
            f"(repeat-padded to {ncol_step}, pad={col_pad}, {ncol_body}/device)"
        )
    else:
        gsd_step = gsd_active
        config_step = config_active
        lat_rad_step = jnp.asarray(lat_rad_active)
        ncol_step = ncol_active
        ncol_body = ncol_step

    update_land_params = make_step_land_params_updater(
        gsd_step, config.surface_scheme, glacier_alb=_glacier_alb,
        pft_root_params=_pft_root)
    updater_inputs = update_land_params.updater_inputs
    apply_updater = update_land_params.apply_updater

    # ----- output tapes (CLM-style history streams; see output_tapes.py) -----
    if getattr(args, "_cfg_output_tapes", None) is not None:
        # Config-driven path: build TapeSpec list from the embedded output block.
        from legoesm.land.output_tapes import TapeSpec
        tape_specs = [TapeSpec(name=t["name"], freq=t["freq"],
                                average=t.get("average", "mean"),
                                vars=tuple(t["vars"]))
                      for t in args._cfg_output_tapes["tapes"]]
    else:
        tape_specs = load_output_config(args.output_config or None)
    tape_slots = {}                                # (slot_idx, n_slots, slot_times) per tape
    tape_accums = {}
    for tape in tape_specs:
        slot_idx, n_slots, slot_times = build_slot_indices(model_times_s, tape.freq)
        tape_slots[tape.name] = (jnp.asarray(slot_idx), n_slots, slot_times)
        tape_accums[tape.name] = init_tape_accumulator(tape, n_slots, ncol_step)
    print("tapes: " + " | ".join(
        f"{t.name}(freq={t.freq},avg={t.average},vars={len(t.vars)})" for t in tape_specs))

    # ----- scan body: (state, tape_accums, revert_count, carbon) -> next. -----
    def _step_body_with_static(carry, xs, cfg_in, upd_in, lat_in, cstate_in, cphi_in):
        state, accums, revert_count, carbon = carry
        forcing_t, doy_t, year_t, per_tape_slot = xs
        _zeros_body = jnp.zeros(ncol_body)
        theta_top_t = (state.theta_soil[:, 0] if is_multilayer else jnp.full(ncol_body, 0.2))
        land_params_t, lai_diag = apply_updater(upd_in, theta_top_t, doy_t, year_t)
        # Multilayer uses the diagnostics variant (4-tuple) so surface_out.gpp is
        # reachable; slab keeps the 3-tuple.  ``is_multilayer`` is static.
        if is_multilayer:
            # Prognostic: the pools come from the CARRY and the evolved pools are
            # kept.  Prescribed (default): the closure constant goes in and the
            # returned pools are discarded, exactly as before.
            new_state, resp, carbon_new, surf_out = step_fn(
                state, forcing_t, cfg_in, U_MIN, dt,
                lat=lat_in, land_params=land_params_t, doy=doy_t,
                carbon_state=(carbon if _carbon_prognostic else cstate_in),
                soil_frozen_fraction=cphi_in)
        else:
            new_state, resp, carbon_new = step_fn(
                state, forcing_t, cfg_in, U_MIN, dt,
                lat=lat_in, land_params=land_params_t, doy=doy_t)
            surf_out = None
        if surf_out is not None and surf_out.gpp is not None:
            gpp_day = surf_out.gpp * _SEC_PER_DAY
        else:
            gpp_day = _zeros_body
        et_mmday = resp.surface_mass_flux * _SEC_PER_DAY   # the land's own water flux
        if surf_out is not None and surf_out.LE_canopy is not None:
            from legoesm.thermo import latent_heat_vaporization as _lv_T
            _L_charge = _lv_T(state.T_soil[:, 0])
            transp = surf_out.LE_canopy / _L_charge * _SEC_PER_DAY
            soil_evap = surf_out.LE_soil / _L_charge * _SEC_PER_DAY
        else:
            transp = _zeros_body
            soil_evap = _zeros_body
        rnet = (forcing_t.sw_down * (1.0 - resp.albedo)
                + forcing_t.lw_down - resp.lw_up)
        # Available variables per step -> selected by each tape's spec.
        values = {
            "T_sfc": resp.T_sfc, "albedo": resp.albedo,
            "shflx": resp.shflx, "lhflx": resp.lhflx,
            "runoff": resp.freshwater_flux,
            "precip": forcing_t.precip_total,
            "LAI": lai_diag,
            "GPP": gpp_day,
            "ET": et_mmday,
            "transp": transp,
            "soil_evap": soil_evap,
            "Rnet": rnet,
        }
        if is_multilayer:
            values["T_soil_top"] = new_state.T_soil[:, 0]
            values["theta_soil_top"] = new_state.theta_soil[:, 0]
            values["snow_depth"] = new_state.snow_depth
        else:
            values["T_soil_top"] = _zeros_body
            values["theta_soil_top"] = _zeros_body
            values["snow_depth"] = _zeros_body
        reverted = _nonfinite_per_col(new_state, ncol_body)     # (ncol_body,) bool
        reverted_carbon = (reverted | _nonfinite_per_col(carbon_new, ncol_body)
                           if _carbon_prognostic else reverted)
        def _revert_with(mask):
            def _f(n, o):
                if getattr(n, "ndim", 0) < 1 or n.shape[0] != ncol_body:
                    return n
                m = mask.reshape((ncol_body,) + (1,) * (n.ndim - 1))
                return jnp.where(m, o, n)
            return _f
        _revert = _revert_with(reverted)
        new_state = jax.tree_util.tree_map(_revert, new_state, state)
        carbon_next = (jax.tree_util.tree_map(
                           _revert_with(reverted_carbon), carbon_new, carbon)
                       if _carbon_prognostic else carbon)
        revert_count = revert_count + reverted.astype(revert_count.dtype)
        values = {k: jnp.where(reverted, jnp.nan, v) for k, v in values.items()}
        values["reverted"] = reverted.astype(jnp.float64)
        if _carbon_prognostic:
            _c_tot = _column_carbon(carbon_next)
            values["C_total"] = _c_tot
            values["C_soil"] = (carbon_next.C_som_active + carbon_next.C_som_slow
                                + carbon_next.C_som_passive)
            values["C_veg"] = (carbon_next.C_lab + carbon_next.C_fol
                               + carbon_next.C_root + carbon_next.C_wood)
            values["NBP"] = (_c_tot - _column_carbon(carbon)) / dt * _SEC_PER_DAY
        else:
            values["C_total"] = _zeros_body
            values["C_soil"] = _zeros_body
            values["C_veg"] = _zeros_body
            values["NBP"] = _zeros_body
        new_accums = {}
        for tape in tape_specs:                    # unrolled at trace time
            new_accums[tape.name] = accumulate_tape_step(
                accums[tape.name], tape, per_tape_slot[tape.name],
                {v: values[v] for v in tape.vars})
        return (new_state, new_accums, revert_count, carbon_next), None

    # ----- CHUNKED SCAN: stage forcing + lax.scan one year at a time.  --------
    # Tape accumulators are sized for the WHOLE run and threaded across chunks;
    # slot indices are already global (build_slot_indices returns indices into
    # the whole run's slot count), so slicing by year_mask keeps the accumulation
    # naturally aligned.  Peak forcing memory = ONE year (not N × N years).
    # JAX caches the scan compilation on shape+function, so year 2+ reuse the
    # compiled artifact from year 1 (partial-year edges may recompile once).
    # Global slot indices — computed once, sliced per year.
    slot_idx_global = {name: t[0] for name, t in tape_slots.items()}
    total_steps = int(sum(m.sum() for _, m in year_masks))
    # Every requested step MUST fall inside a staged forcing year.  A step whose
    # time lands past the last year's window would be silently DROPPED (fewer
    # steps integrated than asked), and the auto-saved restart still records
    # n_steps_completed=n_steps / t_end from the FULL clock -> a chained warm
    # start would resume at the wrong model time.  Fail fast instead.
    if total_steps != int(args.n_steps):
        raise SystemExit(
            f"{int(args.n_steps) - total_steps} of {args.n_steps} model steps fall "
            f"outside the forcing years [{year_start}, {year_end}] "
            f"({total_steps} would be integrated).  Extend --year-end, or reduce "
            f"--n-steps / --dt so the run fits the staged years "
            f"(1 noleap year = {int(_SEC_PER_YEAR / dt)} steps at dt={dt:.0f}s).")
    print(f"stepping {total_steps} timestep(s) across {len(year_masks)} year chunk(s) "
          f"(lax.scan per year) ...")

    # ---- output setup + per-year flush helpers ----
    # A multi-year run flushes each COMPLETED year to its own annual NetCDF
    # (lmip_biophys.<tape>.<year>.nc) + a resumable restart right after that
    # year's scan, so a wall-clock timeout keeps every finished year instead of
    # losing the whole run.  The final combined file (lmip_biophys.<tape>.nc) is
    # still written at the end for a run that finishes.
    lat_deg = np.rad2deg(np.asarray(lat_rad)); lon_deg = np.rad2deg(np.asarray(lon_rad))
    is_latlon = args.grid_type == "latlon"
    if is_latlon:
        nlat, nlon = args.resolution, 2 * args.resolution
        assert nlat * nlon == ncol, f"latlon reshape mismatch: {nlat}*{nlon} != {ncol}"
        lat_1d = lat_deg.reshape(nlat, nlon)[:, 0]
        lon_1d = lon_deg.reshape(nlat, nlon)[0, :]


    def _flush_tapes(accums, slot_ids_by_tape, label):
        """Write each tape's selected slots to ``lmip_biophys.<tape>[.<label>].nc``.
        ``label`` empty -> the combined whole-run file; a year string -> that
        year's annual file.  Latlon uses the (time, lat, lon) rectangular layout;
        other grids fall back to (time, ncol)."""
        import xarray as xr
        masked = lambda a: np.where(land, np.asarray(a, np.float64), np.nan)
        dims = ("time", "lat", "lon") if is_latlon else ("time", "ncol")
        for tape in tape_specs:
            ids = np.asarray(slot_ids_by_tape[tape.name])
            if ids.size == 0:
                continue
            # Select requested slots and real columns on device BEFORE host transfer
            # (avoids gathering padded tail or unneeded annual slots).
            ids_j = jnp.asarray(ids)
            acc_sel = {
                k: (v[ids_j] if k == "count" else v[ids_j, :ncol_active])
                for k, v in accums[tape.name].items()
            }
            finalized = finalize_tape(acc_sel, tape)   # var -> (ids.size, ncol_active)
            _, _, slot_times = tape_slots[tape.name]
            st = np.asarray(slot_times)[ids]

            def pack(arr):
                arr_np = np.asarray(arr, np.float64)
                if pack_land:
                    full = np.full((ids.size, ncol), np.nan, dtype=np.float64)
                    full[:, land_idx] = arr_np
                else:
                    full = np.stack([masked(arr_np[i]) for i in range(ids.size)])
                return full.reshape(ids.size, nlat, nlon) if is_latlon else full

            data_vars = {v: (dims, pack(finalized[v])) for v in tape.vars}
            # Emit the per-cell land fraction so analysis can area-weight / mask
            # without relying on a hard threshold at run time.
            _lf = np.asarray(land_fraction, np.float64)
            data_vars["land_fraction"] = (
                (("lat", "lon"), _lf.reshape(nlat, nlon)) if is_latlon
                else (("ncol",), _lf))
            coords = {"time": (("time",), st / _SEC_PER_DAY)}
            if is_latlon:
                coords.update({"lat": (("lat",), lat_1d), "lon": (("lon",), lon_1d)})
            else:
                coords.update({"lat": (("ncol",), lat_deg), "lon": (("ncol",), lon_deg)})
            attrs = {
                "forcing": "synthetic" if synthetic else f"CRU-JRA {year_start}"
                           + (f"-{year_end}" if year_end > year_start else ""),
                "dt": dt, "start_doy": args.start_doy,
                "grid_type": args.grid_type, "surface_scheme": args.surface_scheme,
                "carbon": config.carbon.scheme,
                "n_devices": n_devices,
                "packed_land_columns": int(pack_land),
                "n_land_columns": int(ncol_active),
                "tape_name": tape.name, "tape_freq": tape.freq, "tape_average": tape.average,
                "time_units": "days since year_start Jan 1 (noleap)",
                "year_label": label or "all",
            }
            ds = _apply_cf_metadata(xr.Dataset(data_vars, coords=coords, attrs=attrs))
            suffix = f".{label}" if label else ""
            nc = out_dir / f"lmip_biophys.{tape.name}{suffix}.nc"
            ds.to_netcdf(nc)
            print(f"wrote {nc} ({ids.size} {tape.freq} slots, "
                  f"layout={'lat,lon' if is_latlon else 'ncol'})")

    def _save_restart(cur_state, t_end_s, n_completed, cur_carbon=None):
        """Save a chained-run seed named by the model time it represents
        (restart_<YEAR>_d<DDD>h<HH>.npz, noleap).  Multilayer only.

        ``cur_carbon`` (prognostic lane only) is written alongside the physics,
        with the permafrost phi, so a chained run resumes the pools it evolved
        instead of silently rewinding them to the seed."""
        if not is_multilayer:
            return
        # Unpad outside the I/O try-block so a padding/mask bug never gets
        # silently swallowed as "(restart write skipped)".
        cur_state_out = (
            unpad_columns(cur_state, ncol_active, col_pad, padded_mask=_state_pmask)
            if col_pad > 0 else cur_state
        )
        cur_carbon_out = (
            unpad_columns(cur_carbon, ncol_active, col_pad, padded_mask=_carbon_pmask)
            if (col_pad > 0 and cur_carbon is not None) else cur_carbon
        )
        _phi_out = (
            _carbon_phi[:ncol_active]
            if (col_pad > 0 and _carbon_phi is not None) else _carbon_phi
        )
        if pack_land:
            cur_state_out = _scatter_tree_col(_state_full_template, cur_state_out, land_idx, ncol)
            if cur_carbon_out is not None:
                cur_carbon_out = _scatter_tree_col(_carbon_full_template, cur_carbon_out, land_idx, ncol)
            if _phi_out is not None:
                _phi_out = _scatter_tree_col(_phi_full_template, _phi_out, land_idx, ncol)
        try:
            days_since_start = t_end_s / _SEC_PER_DAY
            year_offset = int(days_since_start // 365)
            year_final = year_start + year_offset
            doy_float = days_since_start - year_offset * 365.0
            doy_int = int(doy_float)
            hour_of_day = int(round((doy_float - doy_int) * 24.0)) % 24
            restart_name = f"restart_{year_final:04d}_d{doy_int:03d}h{hour_of_day:02d}.npz"
            restart_meta = {
                "grid_type": args.grid_type, "resolution": args.resolution,
                "surface_scheme": args.surface_scheme, "bulk_scheme": args.bulk,
                # Sourced from the CONSTRUCTED config (not args) so provenance
                # reflects the physics actually run.
                "enable_freeze_thaw": bool(config.thermal.enable_freeze_thaw),
                "soil_ice_impedance_exponent": float(
                    config.richards.ice_impedance_exponent),
                "year": year_start, "year_end": year_end, "dt": dt,
                "n_steps": args.n_steps, "start_doy": args.start_doy,
                "n_devices": n_devices,
                "packed_land_columns": bool(pack_land),
                "n_land_columns": int(ncol_active),
                "land_frac_min": float(args.land_frac_min),
                "forcing": ("synthetic" if synthetic else "CRU-JRA"),
                "carbon_prognostic": _carbon_prognostic,
                "carbon": config.carbon.scheme,
                "year_final": year_final, "doy_final": doy_int, "hour_final": hour_of_day,
            }
            from legoesm.land.soil_grid import make_soil_grid as _msg
            rp = save_land_restart(
                out_dir / restart_name, cur_state_out,
                land_mode="multilayer", t_end_s=t_end_s,
                n_steps_completed=n_completed, metadata=restart_meta,
                soil_grid=config.soil_grid,
                soil_hydraulics=_hyd_stamp,
                hydraulics=config.hydraulics,
                carbon_state=cur_carbon_out,
                soil_frozen_fraction=(_phi_out if cur_carbon_out is not None else None))
            print(f"wrote {rp}")
        except Exception as e:  # noqa: BLE001
            print(f"(restart write skipped: {e})")

    steps_done = 0
    revert_count = jnp.zeros(ncol_step)             # per-cell NaN-revert tally
    _carbon_carry = _carbon_state if _carbon_prognostic else None
    _run_year_scan = None

    for k, (year, mask) in enumerate(year_masks):
        # Year-local model times: the year's forcing clock resets to 0 at Jan 1.
        tq_year = tq[mask]
        n_step_year = tq_year.size
        tq_local = tq_year - k * _SEC_PER_YEAR
        forcing_year = stage_forcing(
            lat_rad_active, lon_rad_active, tq_local,
            year=year, data_dir=(None if synthetic else args.forcing_dir),
            prefix=args.prefix, suffix=args.suffix,
            k_neighbors=args.k_neighbors, allow_synthetic=allow_syn)
        if col_mesh is not None and col_pad > 0:
            forcing_year, _, _ = pad_columns_repeat_axis(
                forcing_year, ncol_active, n_devices, axis=1
            )
        doy_year = jnp.asarray(tq_year / _SEC_PER_DAY)
        # Transient cover: broadcast this chunk's calendar year across its steps as
        # a TRACED scan input (not a Python constant baked into the closure) so
        # interp_annual selects the right LUH2 slice WITHOUT recompiling the scan
        # each year (SegmentForcing doctrine).
        year_xs = jnp.full(n_step_year, float(year))
        # Slice each tape's GLOBAL slot indices to just this year's steps.
        slot_year_xs = {name: idx[mask] for name, idx in slot_idx_global.items()}
        if _run_year_scan is None:
            _run_year_scan = _build_year_scan_runner(
                _step_body_with_static,
                col_mesh=col_mesh,
                config_step=config_step,
                updater_inputs=updater_inputs,
                lat_rad_step=lat_rad_step,
                carbon_state=_carbon_state,
                carbon_phi=_carbon_phi,
                state_template=state,
                tape_accums_template=tape_accums,
                revert_count_template=revert_count,
                carbon_carry_template=_carbon_carry,
                forcing_template=forcing_year,
                doy_template=doy_year,
                year_xs_template=year_xs,
                slot_xs_template=slot_year_xs,
                ncol_step=ncol_step,
            )
            if col_mesh is not None:
                (state, tape_accums, revert_count, _carbon_carry) = _place_with_specs(
                    (state, tape_accums, revert_count, _carbon_carry),
                    _run_year_scan.carry_specs,
                    col_mesh,
                )
        if col_mesh is not None:
            (forcing_year, doy_year, year_xs, slot_year_xs) = _place_with_specs(
                (forcing_year, doy_year, year_xs, slot_year_xs),
                _run_year_scan.xs_specs,
                col_mesh,
            )
        print(f"  year {year} ({n_step_year} steps) ...")
        # Only the PROGNOSTIC pools ride in the carry; in the prescribed lane the
        # carry slot is None (an empty pytree) and the step reads the closure
        # constant, so that lane's traced graph and its numbers are unchanged.
        # A separate name is load-bearing: assigning the scan's output back to
        # _carbon_state would overwrite the prescribed closure constant with the
        # carry (None) and break the NEXT year chunk.
        (state, tape_accums, revert_count, _carbon_carry), _ = _run_year_scan(
            (state, tape_accums, revert_count, _carbon_carry),
            (forcing_year, doy_year, year_xs, slot_year_xs))
        del forcing_year, doy_year, year_xs, slot_year_xs      # free before next year
        steps_done += n_step_year
        # Flush THIS year's completed tape slots + a resumable restart, so a
        # wall-clock timeout keeps every finished year (annual output).  Only for
        # multi-year runs; a single-year run gets the combined file below.
        if multi_year:
            try:
                year_ids = {
                    t.name: np.unique(np.asarray(slot_idx_global[t.name])[np.asarray(mask)])
                    for t in tape_specs}
                _flush_tapes(tape_accums, year_ids, f"{year:04d}")
                _save_restart(state, float(tq_year[-1] + dt), steps_done, _carbon_carry)
            except Exception as e:  # noqa: BLE001
                print(f"(year {year} annual flush skipped: {e})")

    # --- E_LUC land-use-change bookkeeping (post-run annual diagnostic). ---
    _report_eluc(args, gsd)

    # --- PASS/FAIL: final soil top-layer T must be finite over land (uses the
    #     ``land`` mask computed before the year loop). ---
    # Multilayer T_soil is a raw (ncol, n_layers) array; slab T_soil is a 1-D
    # Field (.data holds the (ncol,) array).  Validate the REAL slab state, not a
    # zeros placeholder — otherwise a slab NaN blow-up would silently PASS.
    # Strip any repeat-padded tail columns before host diagnostics / summaries.
    if col_pad > 0:
        state_out = unpad_columns(state, ncol_active, col_pad, padded_mask=_state_pmask)
        rc = np.asarray(revert_count)[:ncol_active]
    else:
        state_out = state
        rc = np.asarray(revert_count)
    land_sel = slice(None) if pack_land else land
    T_final = np.asarray(
        state_out.T_soil[:, 0] if is_multilayer else state_out.T_soil.data).ravel()
    nan_land = int(np.isnan(T_final[land_sel]).sum())
    finite = np.all(np.isfinite(T_final[land_sel]))
    status = "PASS" if (nan_land == 0 and finite) else "FAIL"
    print(f"land cells: {int(land.sum())} | NaN final T_soil_top over land: {nan_land} -> {status}")
    if is_multilayer and int(land.sum()) > 0:
        def rng(a):
            return f"[{np.nanmin(a[land_sel]):.2f}, {np.nanmax(a[land_sel]):.2f}]"
        print(f"  final T_soil_top {rng(T_final)} K | "
              f"theta_top {rng(np.asarray(state_out.theta_soil[:, 0]))} | "
              f"snow_depth {rng(np.asarray(state_out.snow_depth))} kg/m2")

    n_reverted_cells = int((rc[land_sel] > 0).sum())
    if n_reverted_cells:
        print(f"NaN-revert guard: {n_reverted_cells}/{int(land.sum())} land cells "
              f"reverted >=1 step | {int(rc[land_sel].sum())} total cell-steps | "
              f"worst cell {int(rc[land_sel].max())} steps (fluxes masked; tape var "
              f"'reverted' = per-cell revert fraction).")
    else:
        print("NaN-revert guard: no land cell required a revert (fully finite).")
    try:
        import xarray as xr
        if pack_land:
            rc_map = np.full(ncol, np.nan, dtype=np.float64)
            rc_map[land_idx] = rc
        else:
            rc_map = np.where(land, rc, np.nan)
        if is_latlon:
            rc_da = xr.DataArray(rc_map.reshape(nlat, nlon), dims=("lat", "lon"),
                                 coords={"lat": lat_1d, "lon": lon_1d})
        else:
            rc_da = xr.DataArray(rc_map, dims=("ncol",), coords={
                "lat": (("ncol",), lat_deg), "lon": (("ncol",), lon_deg)})
        _apply_cf_metadata(xr.Dataset(
            {"revert_count": rc_da},
            attrs={"desc": "per-cell count of NaN-revert-guard steps (0 = fully finite)"}),
        ).to_netcdf(out_dir / "lmip_biophys.reverts.nc")
        print(f"wrote {out_dir / 'lmip_biophys.reverts.nc'}")
    except Exception as e:  # noqa: BLE001
        print(f"(revert-map write skipped: {e})")

    # --- final COMBINED whole-run NetCDF (lmip_biophys.<tape>.nc) + end-of-run
    #     restart.  A multi-year run already flushed per-year annual files +
    #     restarts inside the loop; this combined file is the convenience output
    #     for a finished run (and the sole output for a single-year run). ---
    try:
        all_ids = {t.name: np.arange(tape_slots[t.name][1]) for t in tape_specs}
        _flush_tapes(tape_accums, all_ids, "")
    except Exception as e:  # noqa: BLE001
        print(f"(netcdf write skipped: {e})")
    _save_restart(state, float(model_times_s[-1] + dt), args.n_steps, _carbon_carry)

    return 0 if status == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    """Minimal CLI: --config points at a fully-resolved YAML config (typically
    generated by scripts/run/init_experiment.py).  --output-dir + optional
    --restart-from are the only knobs kept outside the YAML — they change every
    run and belong on the command line for chaining ergonomics."""
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", required=True,
                    help="resolved YAML config (see templates/land/ + "
                         "scripts/run/init_experiment.py)")
    ap.add_argument("--output-dir", required=True,
                    help="experiment output directory (auto-created)")
    ap.add_argument("--restart-from", default="",
                    help="override the config's restart.from field — the most "
                         "common per-run change (chained warm starts)")
    ap.add_argument("--n-devices", type=int, default=1,
                    help="number of devices to shard land columns across via "
                         "shard_map on create_column_mesh (1 = unsharded default)")
    ap.add_argument("--no-pack-land", action="store_true",
                    help="disable land-only column packing (solve ocean cells too; "
                         "for A/B timing or parity verification)")
    return ap


def main(argv=None) -> int:
    """Public driver entry point.

    Parses ``argv`` (or ``sys.argv[1:]`` if None), loads the config, and
    returns the driver's integer exit code.  Callers who want the classic
    "sys.exit on failure" behaviour should wrap: ``sys.exit(main())``.

    Suitable for direct use from tests — no need to reach into
    ``_args_from_config`` or ``run`` privately.
    """
    from legoesm.land.lmip_config import load_config
    cli_args = build_parser().parse_args(argv)
    cfg = load_config(cli_args.config)
    # Persistent cross-process XLA compile cache (GPU/TPU; CPU-gated off unless
    # LEGOESM_ALLOW_CPU_COMPILE_CACHE=1; opt-out via LEGOESM_JIT_CACHE_DIR="").
    from legoesm.runtime.backend import enable_persistent_compile_cache
    enable_persistent_compile_cache()
    return run(_args_from_config(cfg, cli_args))


if __name__ == "__main__":
    sys.exit(main())
