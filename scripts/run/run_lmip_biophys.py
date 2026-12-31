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
import os
import sys
import warnings
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import jax
jax.config.update("jax_enable_x64", True)
if __name__ == "__main__" and "--multicontroller" in sys.argv:          # before the imports below, which ask for a device
    from legoesm.parallel.early_init import init_multicontroller_distributed
    init_multicontroller_distributed()
    if jax.process_index():
        sys.stdout = open(os.devnull, "w")          # one log
import jax.numpy as jnp
import numpy as np
from jax.experimental.multihost_utils import process_allgather, sync_global_devices

from legoesm.land.config import MultiLayerLandConfig, LandConfig, resolve_land_config
from legoesm.surface_albedo import LandAlbedoConfig
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_thermal import SoilThermalConfig
from legoesm.land.canopy import CanopyConfig
from legoesm.land.canopy.interception import InterceptionConfig
from legoesm.land.lmip_config import CANOPY_SWITCHES
from legoesm.land.surface_scheme import SimpleSEBConfig
from legoesm.land.stomata import StomataConfig
from legoesm import constants
from legoesm.land.multilayer_land import (
    step_multilayer_land,
    step_multilayer_land_with_diagnostics,
    init_multilayer_land_state,
    land_skin_temperature,
)
from legoesm.land.slab_land import step_land
from legoesm.land.snow_column import CLM5_LAYERS
from legoesm.land.boundary_data import cover_fracs, init_land_surface_data, make_step_land_params_updater
from legoesm.land.carbon.fire import burning_at, clm5_fire_params
from legoesm.land.carbon_diagnostics import multilayer_step_carbon_diagnostics
from legoesm.land.forcing import (
    CRUJRA_V4_SOURCE, PREPARED_SOURCE, keep_forcing_columns, load_annual_co2, load_burned_area, load_dead_trees,
    prepared_columns_file, stage_forcing, stage_forcing_years)
from legoesm.land.observation_operators import lai_grid_mean, total_water_storage
from legoesm.land.forcing.wood_harvest import load_wood_harvest
from legoesm.land.land_use_change import LandProducts, clear_plants, harvest, release_products, yearly_harvest
from legoesm.land.surface_params import woody_share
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


def make_grid(grid_type: str, resolution: int, lon_start: float = 0.0):
    """Model grid with the ModelDriver/run_amip ``--resolution N`` convention
    (latlon -> N x 2N; cubed_sphere -> CN; gaussian -> TN).  Mirrors
    ``run_lmip_smoke.make_grid`` (kept separate so that smoke driver is untouched).
    ``lon_start``: degrees east of the first cell centre of a latlon grid.
    """
    from legoesm.driver.config import normalize_grid_type
    gt = normalize_grid_type(grid_type)
    if lon_start and gt != "latlon":
        raise ValueError(f"lon_start is for a latlon grid, not {grid_type!r}")
    if gt == "cubed_sphere":
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        return create_cubed_sphere(resolution)
    if gt == "gaussian":
        from legoesm.grids.gaussian import create_gaussian_grid
        return create_gaussian_grid(resolution)
    if gt == "latlon":
        from legoesm.grids.latlon import build_uniform_latlon_grid_from_axes, create_latlon_grid
        grid = create_latlon_grid(resolution)
        return grid if not lon_start else build_uniform_latlon_grid_from_axes(
            grid.lat, grid.lon + np.deg2rad(lon_start), grid.dlat, grid.dlon)._replace(global_poles=True)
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


def args_from_config(cfg, cli_args) -> argparse.Namespace:
    """Build the internal argument namespace from a validated LMIPConfig.
    CLI still supplies ``--output-dir`` and (optional) ``--restart-from``
    overrides so a chained run doesn't need a config edit."""
    ns = argparse.Namespace(
        output=cli_args.output_dir,
        n_devices=int(getattr(cli_args, "n_devices", 1)),
        multicontroller=bool(getattr(cli_args, "multicontroller", False)),
        grid_type=cfg.grid["type"],
        resolution=int(cfg.grid["resolution"]),
        lon_start=float(cfg.grid["lon_start"]),
        land_mode=cfg.physics["land_mode"],
        surface_scheme=cfg.physics["surface_scheme"],
        bulk=cfg.physics["bulk_scheme"],
        # Composable physics knobs (defaults = the AMIP-consistent multilayer
        # canopy).  See lmip_config.validate_config for bounds/validation.
        stomatal_model=cfg.physics.get("stomatal_model", "ball_berry"),
        canopy_compaction={k: cfg.physics[k] for k in ("compact_batch_size", "compact_initial_passes")
                           if cfg.physics.get(k) is not None},
        **{k: cfg.physics[k] for k in CANOPY_SWITCHES},
        vcmax25_scale_per_pft=cfg.physics["vcmax25_scale_per_pft"],
        growth_temperature=cfg.physics["growth_temperature"],
        stomata_enabled=bool(cfg.physics.get("stomata_enabled", False)),
        calibrated_land_physics=bool(
            cfg.physics.get("calibrated_land_physics", False)),
        carbon_prognostic=bool(cfg.physics.get("carbon_prognostic", False)),
        carbon_parameters=cfg.physics["carbon_parameters"],
        leaf_allocation=cfg.physics["leaf_allocation"],
        use_prognostic_lai=cfg.physics.get("use_prognostic_lai", False),
        vc_max25=cfg.physics.get("vc_max25", None),
        g1=cfg.physics.get("g1", None),
        gs_max=cfg.physics.get("gs_max", None),
        snow_albedo=bool(cfg.physics.get("snow_albedo_feedback", True)),
        snow_scheme=cfg.physics.get("snow_scheme", "single"),
        interception=cfg.physics["interception"],
        ground_exchange=cfg.physics["ground_exchange"],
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
        recycled_weather=cfg.forcing.get("recycled_weather"),
        recycled_until=cfg.forcing.get("recycled_until"),
        k_neighbors=int(cfg.forcing.get("k_neighbors", 4)),
        co2_file=cfg.forcing.get("co2_file", ""),
        co2_fixed_ppm=cfg.forcing.get("co2_fixed_ppm"),
        burned_area_file=cfg.forcing.get("burned_area_file", ""),
        burned_area_year=cfg.forcing.get("burned_area_year"),
        forcing_source=cfg.forcing["source"],
        forcing_cache_dir=cfg.forcing.get("cache_dir", ""),
        land_mask_file=cfg.land_mask_file,
        land_frac_min=cfg.land_frac_min,
        land_lat_min=cfg.land_lat_min,
        # CLI overrides the config here for chaining ergonomics.
        restart_from=cli_args.restart_from or cfg.restart.get("from", ""),
        carbon_ic=cfg.restart.get("carbon_ic", ""),
        output_config="",                        # embedded output block is used directly
        _cfg_output_tapes=cfg.output,            # -> load_output_config indirection below
        _cfg_luc=cfg.raw.get("land_use_change") or {},
        _cfg_land_cover_dataset=cfg.surfdata.get("land_cover_dataset", "clm5"),
        cover_year=cfg.surfdata.get("cover_year"),       # one plant cover for the whole run
    )
    return ns


_SLOW_POOL_FLUXES = ("a_wood", "wood_litter", "lit_to_som", "som_active_loss",
                     "som_slow_loss", "som_passive_loss", "wood_deficit_draw",
                     "wood_fire", "som_active_fire", "leaf_litter", "root_litter", "wood_to_som",
                     "r_het_lit", "r_het_som", "r_het_cwd")
_POOLS = ("C_lab", "C_fol", "C_root", "C_wood", "C_lit", "C_som_active", "C_som_slow", "C_som_passive")
# Whole-column carbon budget terms from the same per-step carbon diagnostics, for
# the INDEPENDENT closure check dC_total == sum(c_gpp - c_r_auto - c_r_het - c_fire
# + c_unmet_npp_deficit) (scripts/validate/land_carbon_flux_closure.py): unlike
# NBP, which is the pool difference itself, these come from the process fluxes.
_CARBON_BUDGET_FLUXES = {"c_gpp": "gpp", "c_r_auto": "r_auto", "c_r_het": "r_het",
                         "c_fire": "fire", "c_unmet_npp_deficit": "unmet_npp_deficit"}
# What people take (land_use_change.harvest) moves carbon to litter and products and is no part of that budget.
_HARVEST_FLUXES = ("wood_harvest", "wood_not_found", "crop_harvest")


# CF-style metadata for every output variable (long_name, UDUNITS ``units``, and a
# CF ``standard_name`` where one exists).  Single source of truth for the tape and
# revert-map writers; sign / positive direction is stated in the long_name.
_VAR_META = {
    "T_sfc":          {"long_name": "surface skin temperature", "units": "K",
                       "standard_name": "surface_temperature"},
    "T_soil_top":     {"long_name": "top soil-layer temperature", "units": "K",
                       "standard_name": "soil_temperature"},
    "sunlit":         {"long_name": "hours with sunlight", "units": "1"},
    "respiration_warmth": {"long_name": "temperature factor of the plants' maintenance respiration, from the ground", "units": "1"},
    "respiration_warmth_sunlit": {"long_name": "the same in hours with sunlight, 0 in the dark", "units": "1"},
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
    "runoff_surface": {"long_name": "surface runoff (part of runoff)", "units": "kg m-2 s-1",
                       "standard_name": "surface_runoff_flux"},
    "soil_water":     {"long_name": "water in all soil layers, frozen water included", "units": "kg m-2",
                       "standard_name": "mass_content_of_water_in_soil"},
    "water_storage":  {"long_name": "water in the soil and in snow, on leaves and standing on the ground", "units": "kg m-2",
                       "standard_name": "land_water_amount"},
    "T_air":          {"long_name": "air temperature of the forcing", "units": "K", "standard_name": "air_temperature"},
    "sw_down":        {"long_name": "downward shortwave radiation of the forcing", "units": "W m-2",
                       "standard_name": "surface_downwelling_shortwave_flux_in_air"},
    "precip":         {"long_name": "total precipitation rate", "units": "kg m-2 s-1",
                       "standard_name": "precipitation_flux"},
    "LAI":            {"long_name": "leaf area index", "units": "m2 m-2",
                       "standard_name": "leaf_area_index"},
    "GPP":            {"long_name": "gross primary production (carbon uptake)",
                       "units": "gC m-2 day-1",
                       "standard_name": "gross_primary_productivity_of_biomass_expressed_as_carbon"},
    "ET":             {"long_name": "evapotranspiration (net water vapour flux to the atmosphere)",
                       "units": "mm day-1", "standard_name": "water_evapotranspiration_flux"},
    "transp":         {"long_name": "transpiration (part of ET)", "units": "mm day-1",
                       "standard_name": "transpiration_flux"},
    "canopy_evap":    {"long_name": "evaporation of rain and snow from the canopy, less its dew (part of ET)",
                       "units": "mm day-1", "standard_name": "water_evaporation_flux_from_canopy"},
    "soil_evap":      {"long_name": "evaporation from the ground, snow included (part of ET)", "units": "mm day-1",
                       "standard_name": "water_evaporation_flux_from_soil"},
    "NBP":            {"long_name": "net biome production (d(total column carbon)/dt; "
                                    "positive = land gaining carbon). Prognostic "
                                    "carbon only; 0 when the pools are prescribed",
                       "units": "gC m-2 day-1",
                       "standard_name": "surface_net_downward_mass_flux_of_carbon_dioxide_"
                                        "expressed_as_carbon_due_to_all_land_processes"},
    "C_total":        {"long_name": "total column carbon (8 pools, and the products of cleared and harvested plants)",
                       "units": "gC m-2"},
    "C_soil":         {"long_name": "soil organic carbon (active + slow + passive)",
                       "units": "gC m-2", "standard_name": "soil_mass_content_of_carbon"},
    "C_veg":          {"long_name": "live vegetation carbon (labile + foliage + root + wood)",
                       "units": "gC m-2", "standard_name": "vegetation_mass_content_of_carbon"},
    # Slow-pool turnover inputs for the analytic spin-up reset (k = mean loss /
    # mean pool over a forcing cycle).  Fluxes are 0 on carbon-reverted steps
    # (the pools were held); pools are the START-of-step pools the losses act on.
    **{f: {"long_name": f"carbon flux {f} (DifferLand diagnostic; 0 on steps "
                        "whose carbon was held)", "units": "gC m-2 day-1"}
       for f in _SLOW_POOL_FLUXES},
    **{f: {"long_name": f"carbon pool {f} at the START of each step", "units": "gC m-2"}
       for f in _POOLS},
    **{f: {"long_name": f"carbon budget flux {d} (DifferLand diagnostic; 0 on steps "
                        "whose carbon was held)", "units": "gC m-2 day-1"}
       for f, d in _CARBON_BUDGET_FLUXES.items()},
    "f_luc":          {"long_name": "carbon released by the products of cleared and harvested plants (positive up, "
                                    "into atmosphere; part of NBP)", "units": "gC m-2 day-1"},
    "wood_harvest":   {"long_name": "carbon of the trees that people cut, coarse roots included (from the live wood to "
                                    "litter and products)", "units": "gC m-2 day-1"},
    "wood_not_found": {"long_name": "the same that land_use_change.harvest_file asks for, but the live wood cannot give",
                       "units": "gC m-2 day-1"},
    "crop_harvest":   {"long_name": "carbon that leaves the fields (from the litter to products)", "units": "gC m-2 day-1"},
    "C_product":      {"long_name": "carbon in the products of cleared and harvested plants (part of C_total)",
                       "units": "gC m-2", "standard_name": "carbon_mass_content_of_forestry_and_agricultural_products"},
    "reverted":       {"long_name": "NaN-revert guard rate (fraction of steps reverted; "
                                    ">0 = numerically diverging cell)", "units": "1"},
    "reverted_carbon": {"long_name": "carbon NaN-revert rate (fraction of steps the "
                                     "column's carbon pools were held, dC = 0, from a "
                                     "non-finite carbon OR physics update; >= reverted)",
                        "units": "1"},
    "n_steps":        {"long_name": "number of model steps in this slot (a run may cover a year or month in part)",
                       "units": "1"},
    "land_fraction":  {"long_name": "surfdata land fraction (land + lake + glacier), 0 for land south of land_lat_min", "units": "1",
                       "standard_name": "land_area_fraction"},
    "revert_count":   {"long_name": "count of steps the NaN-revert guard fired for this cell",
                       "units": "1"},
    "step_held_count": {"long_name": "count of steps the land step kept this cell's state (non-finite update)",
                        "units": "1"},
    "step_held":      {"long_name": "in-step hold rate (fraction of steps the land step "
                                    "kept the column's state: non-finite)", "units": "1"},
    "step_fallback":  {"long_name": "surface fallback rate (fraction of steps accepted "
                                    "unsolved; carbon kept, GPP 0)", "units": "1"},
    "held_water":     {"long_name": "precipitation a held column did not take (RULE 0 residual)",
                       "units": "kg m-2 s-1"},
    "held_energy":    {"long_name": "inert-surface net radiation a held column did not take "
                                    "(RULE 0 residual, + into surface)", "units": "W m-2"},
    "held_water_kg_m2": {"long_name": "run total precipitation not taken by held steps",
                         "units": "kg m-2"},
    "held_energy_J_m2": {"long_name": "run total net radiation not taken by held steps",
                         "units": "J m-2"},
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


def _land_state_failed_per_col(state, ncol: int):
    """Per-column bool: the land step failed (a non-finite state leaf).

    The canopy warm-start cache is NaN by design until a column's canopy solve
    converges (cold start, or a restart without the cache), so only Inf there
    is a failure -- the same test as the in-step hold.  Testing NaN froze
    healthy columns for hours after every restart (91 cell-steps in 19
    columns, Jan 2001; vote 2026-12-12 codex/GLM/author A/A/A).
    """
    if getattr(state, "canopy_x", None) is None:          # slab state: no cache
        return _nonfinite_per_col(state, ncol)
    failed = _nonfinite_per_col(state._replace(canopy_x=None), ncol)
    return failed | jnp.any(jnp.isinf(state.canopy_x), axis=-1)


def held_residuals(held, forcing_t, T_skin_prev, albedo, emissivity, config):
    """(water [kg m-2 s-1], energy [W m-2]) a column reverted by this driver did not take.

    Its state did not advance, so the step's precipitation and net radiation
    never entered the land.  Booked, not routed (vote 2026-12-12 A/A/A):
    sw*(1-albedo) + eps*(lw - sigma*T_skin_prev^4), positive INTO the surface, with
    the albedo and emissivity the step reported (``config``'s where not finite).
    A column the land step itself held needs no booking: its response already
    returns the rain as runoff and the energy as sensible heat.
    """
    water = jnp.where(held, forcing_t.precip_total, 0.0)
    albedo = jnp.where(jnp.isfinite(albedo), albedo, config.albedo_land)
    emissivity = jnp.where(jnp.isfinite(emissivity), emissivity, config.emissivity_land)
    rn = (forcing_t.sw_down * (1.0 - albedo)
          + emissivity * (forcing_t.lw_down - constants.sigma_sb * T_skin_prev ** 4))
    return water, jnp.where(held, rn, 0.0)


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


def build_physics(args):
    """Land model of a validated configuration: ``(land config, step function,
    is_multilayer, glacier albedo pair or None, per-PFT root tables or None)``.
    Shared by every driver that steps this model, so they cannot drift apart."""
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
        surf = CanopyConfig(max_iters=50, tol=1e-2, stomatal_model=args.stomatal_model,
                            use_prognostic_lai=getattr(args, "use_prognostic_lai", False),
                            **args.canopy_compaction,
                            vcmax25_scale_per_pft=args.vcmax25_scale_per_pft and tuple(args.vcmax25_scale_per_pft),
                            **{k: getattr(args, k) for k in CANOPY_SWITCHES}).validate()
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
    _stom = {"enabled": bool(args.stomata_enabled),
             "stomata_model": args.stomatal_model.removesuffix("_clm")}
    if args.vc_max25 is not None:
        _stom["Vc_max25"] = float(args.vc_max25)
    if args.gs_max is not None:
        _stom["gs_max"] = float(args.gs_max)
    if args.g1 is not None:
        _stom["g1_bb" if _stom["stomata_model"] == "ball_berry" else "g1_med"] = float(args.g1)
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
    # The slab reads nothing of this block.  The multilayer land takes the colour of plants
    # and ground from the surface map and gives snow no account of the sun's height; under
    # the two-leaf canopy the map also says how much dry soil brightens.
    _inert = ("",) if args.land_mode == "slab" else ("alpha_veg", "veg_", "snow_zenith") + (
        ("soil_dry",) if args.surface_scheme == "two_leaf_canopy" else ())
    _unread = [k for k in args.albedo or {} if k.startswith(_inert)]
    if _unread:
        warnings.warn(f"physics.albedo: {', '.join(_unread)} change nothing with land_mode={args.land_mode} "
                      f"and surface_scheme={args.surface_scheme}", RuntimeWarning, stacklevel=2)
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
            # through init_land_surface_data (which only _replace()s hydraulics and the woody share).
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
            base_cfg = base_cfg._replace(carbon=base_cfg.carbon._replace(
                scheme="differland", leaf_allocation=getattr(args, "leaf_allocation", "fixed")))
        _e_ice = getattr(args, "soil_ice_impedance_exponent", None)
        if _e_ice is not None:
            base_cfg = base_cfg._replace(richards=base_cfg.richards._replace(
                ice_impedance_exponent=float(_e_ice)))
        if getattr(args, "snow_scheme", "single") == "layered":
            base_cfg = base_cfg._replace(
                snow_scheme="layered", snow_column=base_cfg.snow_column._replace(**CLM5_LAYERS))
        if getattr(args, "interception", False):
            base_cfg = base_cfg._replace(interception=InterceptionConfig())
        base_cfg = base_cfg._replace(ground_exchange=getattr(args, "ground_exchange", "sellers"))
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
    return base_cfg, step_fn, is_multilayer, _glacier_alb, _pft_root


def build_land_model(args, grid):
    """:func:`build_physics` with the surface map on ``grid``, for the run and the fit:
    config, nominal params, surfdata, glacier pair and root tables."""
    base_cfg, _, _, glacier_alb, pft_root = build_physics(args)
    config, params, gsd = init_land_surface_data(
        args.surfdata, grid, base_cfg, args.start_doy, year=float(cover_year_of(args, args.year)),
        glacier_alb=glacier_alb, pft_root_params=pft_root)
    first, last = (int(np.asarray(gsd.years)[i]) for i in (0, -1))
    if args.cover_year is not None and not first <= args.cover_year <= last:
        raise SystemExit(f"surfdata.cover_year={args.cover_year}, but {args.surfdata} has the plant cover of {first}-{last}")
    return config, params, gsd, glacier_alb, pft_root


def land_fraction_of(args, grid, gsd):
    """Share of land (lakes and glaciers included) of every column; 0 south of ``land_lat_min``."""
    if args.land_mask_file:
        from legoesm.grids.topography import load_land_fraction
        share = np.asarray(load_land_fraction(grid, args.land_mask_file)).ravel()
    else:
        first = lambda a: a[0] if a.ndim == 2 else a  # noqa: E731
        share = sum(first(np.asarray(a)) for a in (gsd.f_land, gsd.f_lake, gsd.f_glacier))
    return np.where(np.rad2deg(np.asarray(grid_latlon_rad(grid)[0])) < args.land_lat_min, 0.0, share)


def cover_year_of(args, year):
    """Year whose plant cover the model year ``year`` has: its own, or ``surfdata.cover_year`` for all."""
    return year if args.cover_year is None else args.cover_year


def weather_year_of(args, year):
    """Year whose weather the model year ``year`` has: its own, or one of ``forcing.recycled_weather``, in step with the calendar."""
    if args.recycled_weather is None or (args.recycled_until is not None and year > args.recycled_until):
        return year
    first, last = args.recycled_weather
    return first + (year - first) % (last - first + 1)


def physics_step(step_fn, is_multilayer, state, forcing_t, cfg, dt, lat,
                 land_params, lai_diag, doy, carbon, *, carbon_prognostic=False,
                 cstate=None, cphi=None, slow_pools=False, burning=None):
    """One model step with its diagnostics and the per-column NaN-revert guard:
    ``(state, carbon, reverted, values, surf_out)``.  JAX-pure; columns are
    independent.  ``surf_out`` is the land step's own SurfaceFluxOutput (None for
    the slab): what the step itself absorbed, solved and held.  ``slow_pools``
    adds the carbon budget and slow-pool fluxes (prognostic pools only).
    ``burning`` is the step's burned area, for a run with fire."""
    ncol = forcing_t.sw_down.shape[0]
    zeros = jnp.zeros(ncol)                  # placeholder for multilayer-only values
    # Multilayer uses the diagnostics variant (4-tuple) so surface_out.gpp is
    # reachable; slab keeps the 3-tuple.  ``is_multilayer`` is static.
    if is_multilayer:
        # Prognostic: the pools come from the CARRY and the evolved pools are
        # kept.  Prescribed (default): the closure constant goes in and the
        # returned pools are discarded, exactly as before.
        new_state, resp, carbon_new, surf_out = step_fn(
            state, forcing_t, cfg, U_MIN, dt,
            lat=lat, land_params=land_params, doy=doy,
            carbon_state=(carbon if carbon_prognostic else cstate),
            soil_frozen_fraction=cphi, burning=burning)
    else:
        new_state, resp, carbon_new = step_fn(
            state, forcing_t, cfg, U_MIN, dt,
            lat=lat, land_params=land_params, doy=doy)
        surf_out = None
    # GPP [gC/m2/day]: the canopy's gross primary production (surface_out.gpp,
    # gC/m2/s).  None for schemes that don't produce it (simple_seb biophysics)
    # -> reported as 0.  ET [mm/day]: the land's own water flux
    # (positive = surface -> atmosphere), sublimation and dew included.
    if surf_out is not None and surf_out.gpp is not None:
        gpp_day = surf_out.gpp * _SEC_PER_DAY
    else:
        gpp_day = zeros
    et_mmday = resp.surface_mass_flux * _SEC_PER_DAY   # the land's own water flux
    # Its parts [mm/day], which add up to it: from the roots, from the leaves' own water,
    # and the rest from the ground (soil, standing water, snow).  0 for simple_seb, whose
    # single skin has no parts.  Net radiation [W/m2], positive INTO the surface = absorbed
    # SW + net LW = sw_down*(1-albedo) + lw_down - lw_up (scheme-agnostic; the
    # reported albedo/lw_up already reflect the canopy RT).
    if surf_out is not None and surf_out.LE_canopy is not None:
        transp = surf_out.transpiration * _SEC_PER_DAY
        canopy_evap = surf_out.canopy_evaporation * _SEC_PER_DAY
        soil_evap = et_mmday - transp - canopy_evap
    else:
        transp = canopy_evap = soil_evap = zeros
    rnet = (forcing_t.sw_down * (1.0 - resp.albedo)
            + forcing_t.lw_down - resp.lw_up)
    # Available variables per step -> selected by each tape's spec.
    values = {
        "T_sfc": resp.T_sfc, "albedo": resp.albedo,
        "shflx": resp.shflx, "lhflx": resp.lhflx,
        "runoff": resp.freshwater_flux,
        "precip": forcing_t.precip_total,
        "T_air": forcing_t.T_lowest, "sw_down": forcing_t.sw_down,
        "sunlit": jnp.where(forcing_t.sw_down > 0.0, 1.0, 0.0),
        "LAI": lai_diag,
        "GPP": gpp_day,
        "ET": et_mmday,
        "transp": transp,
        "canopy_evap": canopy_evap,
        "soil_evap": soil_evap,
        "Rnet": rnet,
    }
    if is_multilayer:
        values["T_soil_top"] = new_state.T_soil[:, 0]
        values["respiration_warmth"] = jnp.exp(cfg.carbon.Q10_exp * (new_state.T_soil[:, 0] - cfg.carbon.T_ref_ra))
        values["respiration_warmth_sunlit"] = values["sunlit"] * values["respiration_warmth"]
        values["theta_soil_top"] = new_state.theta_soil[:, 0]
        values["snow_depth"] = new_state.snow_depth
        dz = make_soil_grid(cfg.soil_grid).dz
        values["soil_water"] = jnp.sum(new_state.theta_soil * dz, axis=1) * constants.rho_water
        values["water_storage"] = total_water_storage(new_state, dz)
        values["runoff_surface"] = new_state.runoff_surface
    else:
        values["T_soil_top"] = values["respiration_warmth"] = values["respiration_warmth_sunlit"] = zeros
        values["theta_soil_top"] = zeros
        values["snow_depth"] = zeros
        values["soil_water"] = values["water_storage"] = values["runoff_surface"] = zeros
    # --- atomic per-column NaN-revert guard (ported from run_ec_site) ---
    # Columns are independent, so if a column's state update goes non-finite,
    # revert THAT column to its previous state (jnp.where): a diverging boreal
    # cell can no longer poison its own future steps (it holds a finite state
    # and may recover from a transient), and it never corrupts the run-level
    # PASS/FAIL.  The reverted step's diagnostics are untrustworthy, so mask
    # them to NaN; ``reverted`` (0/1) is tape-able as a per-cell failure-rate
    # map and ``revert_count`` accumulates a per-cell total for the summary.
    # TWO masks, because the dependency is one-way.  Carbon consumes the
    # physics (C_fol -> LAI -> conductance), the physics does not consume a
    # pool within the step, so a diverging litter pool must NOT freeze that
    # column's soil temperature and moisture as well.  Carbon reverts when
    # EITHER it or the physics it ate went bad; physics reverts only on its
    # own.  Within carbon the revert stays all-or-nothing per column —
    # reverting one pool and not another would break mass closure.
    reverted = _land_state_failed_per_col(new_state, ncol)     # (ncol,) bool
    reverted_carbon = (reverted | _nonfinite_per_col(carbon_new, ncol)
                       if carbon_prognostic else reverted)
    def _revert_with(mask):
        def _f(n, o):
            if getattr(n, "ndim", 0) < 1 or n.shape[0] != ncol:
                return n
            m = mask.reshape((ncol,) + (1,) * (n.ndim - 1))
            return jnp.where(m, o, n)
        return _f
    _revert = _revert_with(reverted)
    new_state = jax.tree_util.tree_map(_revert, new_state, state)
    carbon_next = (jax.tree_util.tree_map(
                       _revert_with(reverted_carbon), carbon_new, carbon)
                   if carbon_prognostic else carbon)
    values = {k: jnp.where(reverted, jnp.nan, v) for k, v in values.items()}
    # Prognostic leaf area: tape the accepted pool, not the prescribed map
    # nor a pool the carbon revert above threw away.
    if getattr(cfg.surface_scheme, "use_prognostic_lai", False):
        values["LAI"] = lai_grid_mean(
            carbon_next.C_fol, cfg.carbon.LCMA, 1 - land_params.FNonVeg)
    # RULE 0 residuals of a column reverted HERE (its response was lost with
    # its state).  The in-step hold returns what it received by itself.
    if is_multilayer:
        # The step's internal masks, tape-able: in-step hold (non-finite,
        # state kept) and surface fallback (unsolved, accepted, carbon kept).
        values["step_held"] = surf_out.held.astype(jnp.float64)
        values["step_fallback"] = surf_out.fallback.astype(jnp.float64)
        # GPP on the same mask as the carbon it feeds: 0 where the column's
        # carbon was held (the fallback GPP is not physics), NaN if reverted.
        values["GPP"] = jnp.where(
            reverted, jnp.nan,
            jnp.where(reverted_carbon | surf_out.held | surf_out.fallback,
                      0.0, gpp_day))
        values["held_water"], values["held_energy"] = held_residuals(
            reverted, forcing_t, land_skin_temperature(state, cfg), resp.albedo, resp.emissivity, cfg)
    else:
        # ponytail: slab lane books the held water only; its held energy is
        # NOT booked (no inert-surface response defined for the slab).
        values["held_water"] = jnp.where(reverted, forcing_t.precip_total, 0.0)
        values["held_energy"] = zeros
        values["step_held"] = zeros
        values["step_fallback"] = zeros
    values["reverted"] = reverted.astype(jnp.float64)
    values["reverted_carbon"] = reverted_carbon.astype(jnp.float64)
    # Carbon diagnostics come from the POST-revert carry, and are deliberately
    # NOT NaN-masked like the fluxes above.  Two reasons.  (1) After a revert
    # the trajectory this run actually reports has dC = 0 for that column, so
    # NBP = 0 is the CONSISTENT tendency -- it reconciles with the monthly
    # change in C_total, where NaN would assert "unknown" about a state that
    # is known.  (2) accumulate_tape_step sums with a plain `.at[].add()`, so
    # it is NOT NaN-aware: one reverted step would turn that column's whole
    # averaging window -- and any global mean taken from it -- into NaN.
    # The `reverted` tape above carries the fraction of the window that was
    # reverted, which is the honest flag; a zero without that flag would be
    # the misleading combination, and it is available on every tape.
    # Differencing is exact for whatever the pools hold (it cannot miss a
    # sink the way NPP - Rh can), and this driver runs float64, so the
    # large-stock cancellation that would swamp a float32 difference does
    # not bite here.
    if carbon_prognostic:
        _c_tot = _column_carbon(carbon_next)
        values["C_total"] = _c_tot
        values["C_soil"] = (carbon_next.C_som_active + carbon_next.C_som_slow
                            + carbon_next.C_som_passive)
        values["C_veg"] = (carbon_next.C_lab + carbon_next.C_fol
                           + carbon_next.C_root + carbon_next.C_wood)
        values["NBP"] = (_c_tot - _column_carbon(carbon)) / dt * _SEC_PER_DAY
    else:
        values["C_total"] = zeros
        values["C_soil"] = zeros
        values["C_veg"] = zeros
        values["NBP"] = zeros
    if slow_pools:
        _cd = multilayer_step_carbon_diagnostics(
            new_state, forcing_t, carbon, cfg, land_params, lat, doy, dt,
            soil_frozen_fraction=cphi, gpp_override=surf_out.gpp, burning=burning)
        # Pools did not advance on a reverted column, nor on a column the
        # step held (non-finite) or accepted on the surface fallback (carbon
        # kept): its fluxes are 0 there.
        _c_held = reverted_carbon | surf_out.held | surf_out.fallback
        # Wood also pays unmet respiration (NPP deficit draw), which no
        # diagnostic carries: take it as the step's wood budget residual.
        _cd = _cd._asdict()
        _cd["wood_deficit_draw"] = (
            _cd["a_wood"] - _cd["wood_litter"] - _cd["wood_fire"]
            - (carbon_next.C_wood - carbon.C_wood) / (dt / _SEC_PER_DAY))
        for f in _SLOW_POOL_FLUXES:
            values[f] = jnp.where(_c_held, 0.0, _cd[f])
        for f, d in _CARBON_BUDGET_FLUXES.items():
            values[f] = jnp.where(_c_held, 0.0, _cd[d])
        for f in _POOLS:
            values[f] = getattr(carbon, f)
    return new_state, carbon_next, reverted, values, surf_out


def run(args) -> int:
    if args.multicontroller and not jax.distributed.is_initialized():
        raise SystemExit("--multicontroller is for this script started by srun; other code that calls main() has to start jax.distributed itself")
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    grid = make_grid(args.grid_type, args.resolution, args.lon_start)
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
    n_devices = int(getattr(args, "n_devices", 1))
    if n_devices < 1:
        raise ValueError(f"--n-devices must be >= 1, got {n_devices}")

    def share_of(columns):
        """Columns that each process steps, and stages the weather of: an equal share for each of its devices."""
        return -(-columns // (jax.process_count() * n_devices)) * n_devices
    share = share_of(ncol)
    est_bytes = peak_year_steps * share * _ATM_TO_SURFACE_N_FIELDS * _BYTES_PER_ELEM
    est_gib = est_bytes / (1024 ** 3)
    _FORCING_BUDGET_GIB = 24.0
    if est_gib > _FORCING_BUDGET_GIB:
        print(f"ERROR: per-year forcing pytree ({est_gib:.1f} GiB) exceeds the "
              f"soft budget ({_FORCING_BUDGET_GIB} GiB).", file=sys.stderr)
        print(f"  peak_year_steps={peak_year_steps} x {share} columns of a process x "
              f"~{_ATM_TO_SURFACE_N_FIELDS} fields x {_BYTES_PER_ELEM} B\n",
              file=sys.stderr)
        print("Options:", file=sys.stderr)
        print("  - Coarser grid (e.g. biophysics/smoke_4deg template)",
              file=sys.stderr)
        print("  - Larger dt (fewer steps per year)", file=sys.stderr)
        print("  - CPU with more host RAM: qsub -l select=…:mem=128GB",
              file=sys.stderr)
        return 2

    config, _params_nominal, gsd, _glacier_alb, _pft_root = build_land_model(args, grid)
    carbon_parameters = "default"
    if args.carbon_parameters:
        from legoesm.land.carbon.global_init import with_fitted_parameters
        _default_carbon, _degrees = config.carbon, [np.rad2deg(np.asarray(v, dtype=np.float64)) for v in (lat_rad, lon_rad)]
        _carbon, _md5 = with_fitted_parameters(_default_carbon, args.carbon_parameters, *_degrees)
        config = config._replace(carbon=_carbon)
        carbon_parameters = f"{args.carbon_parameters} md5 {_md5}"
        fitted = [k for k in _carbon._fields if getattr(_carbon, k) is not getattr(_default_carbon, k)]
        print(f"carbon parameters per place: {', '.join(fitted)} from {carbon_parameters}")
    is_multilayer = args.land_mode == "multilayer"
    step_fn = step_multilayer_land_with_diagnostics if is_multilayer else step_land

    # --- CRU-JRA forcing: load -> regrid -> disaggregate to the model steps. ---
    # Year range: --year-end defaults to --year (single-year, backward-compat).
    # A larger --year-end triggers multi-year contiguous forcing.
    year_start = int(args.year)
    year_end = int(args.year_end) if args.year_end is not None else year_start
    if year_end < year_start:
        raise SystemExit(f"--year-end ({year_end}) < --year ({year_start})")
    multi_year = year_end > year_start
    # Fire: the share of the land that burns, (year, month, column), and CLM5's combustion and
    # mortality for the plants of each column.  burned_area_year holds one year for the whole run.
    burned_area, dead_trees, _burned_area_of_run = None, None, ""
    if args.burned_area_file:
        if not (is_multilayer and args.carbon_prognostic):
            raise SystemExit("burned_area_file needs the multilayer land and physics.carbon_prognostic")
        burned_area = jnp.asarray(load_burned_area(
            args.burned_area_file, [args.burned_area_year] if args.burned_area_year else range(year_start, year_end + 1),
            np.rad2deg(np.asarray(lat_rad)), np.rad2deg(np.asarray(lon_rad))))
        dead_trees = load_dead_trees(args.burned_area_file, np.rad2deg(np.asarray(lat_rad)), np.rad2deg(np.asarray(lon_rad)))
        config = config._replace(carbon=config.carbon._replace(
            fire=clm5_fire_params(np.nan_to_num(np.asarray(cover_fracs(gsd, cover_year_of(args, year_start)))), dead_trees)))
        _burned_area_of_run = f"{args.burned_area_file}, year {args.burned_area_year or 'of the run'}"
        print(f"fire from the burned area of {_burned_area_of_run}")
    # Empty co2_file keeps the loader's fixed default CO2; otherwise one value per
    # calendar year, checked for every run year before any forcing is staged.
    _co2_by_year = (load_annual_co2(args.co2_file, range(year_start, year_end + 1))
                    if getattr(args, "co2_file", "") else None)
    _co2_kw = (lambda y: {"co2_ppmv": _co2_by_year[y]}) if _co2_by_year else (lambda y: {})
    _co2_fixed = getattr(args, "co2_fixed_ppm", None)
    if _co2_fixed is not None:
        if _co2_by_year:
            raise SystemExit("co2_fixed_ppm and co2_file are exclusive")
        _co2_kw = lambda y: {"co2_ppmv": float(_co2_fixed)}  # noqa: E731
    # Forcing reader selection, passed to every staging call below.
    _src = getattr(args, "forcing_source", "cru_jra")
    _stage_kw = ({"source": _src, "cache_dir": args.forcing_cache_dir}
                 if _src == CRUJRA_V4_SOURCE else {"source": _src} if _src == PREPARED_SOURCE else {})
    _weather = "CRU-JRA" if _src != PREPARED_SOURCE else f"{args.forcing_dir}/columns_*.npz"

    # Per-year forcing-file check.  When a data_dir is set, EVERY year in the
    # range must have its Solr file staged.  Silent fallback to synthetic for
    # a missing intermediate year would load a fake full-year climatology and
    # blow up device memory (~30 GB on GPU for one year of 6h global fake
    # forcing).  Fail fast with a clean list + the exact fix command.
    weather_years = sorted({weather_year_of(args, y) for y in range(year_start, year_end + 1)})
    if args.forcing_dir:
        missing = []
        for y in weather_years:
            p = (Path(args.forcing_dir) / f"crujra3/crujra.v4.10.5d.tmp.{y}.365d.noc.nc.gz"
                 if _src == CRUJRA_V4_SOURCE
                 else prepared_columns_file(args.forcing_dir, y) if _src == PREPARED_SOURCE
                 else Path(args.forcing_dir) / f"{args.prefix}.Solr.{y}{args.suffix}.nc")
            if not p.exists():
                missing.append((y, p))
        if missing:
            print(f"ERROR: {_weather} forcing not staged for the requested years:",
                  file=sys.stderr)
            for y, p in missing:
                print(f"  year {y}: missing {p}", file=sys.stderr)
            if _src == PREPARED_SOURCE:
                return 2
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
                    else f"{_weather}{' v4.10' if _src == CRUJRA_V4_SOURCE else ''} {year_start}"
                    + (f"-{year_end}" if multi_year else "")
                    + ("" if args.recycled_weather is None else f" (weather of {weather_years[0]}-{weather_years[-1]})")
                    + (f" CO2 {float(_co2_fixed)} ppm" if _co2_fixed is not None else ""))
    _ft = bool(getattr(getattr(config, "thermal", None), "enable_freeze_thaw", False))
    _snow = "layered" if getattr(config, "snow_scheme", "") == "layered" else "single"
    _leaf_water = getattr(config, "interception", None) is not None
    # --- LULCC option: validate the declared land-cover dataset against the loaded
    # surfdata (fail fast on a declared-reconstruction / static-surfdata mismatch),
    # and validate the E_LUC bookkeeping config UP FRONT so a bad knob fails before
    # the run instead of in the post-run _report_eluc. ---
    _lc_dataset = getattr(args, "_cfg_land_cover_dataset", "clm5")
    _n_cover_years = int(np.asarray(gsd.pft_frac).shape[0])
    _lulcc_status = resolve_lulcc(_lc_dataset, _n_cover_years, np.asarray(gsd.years))
    _luc_block = getattr(args, "_cfg_luc", None) or {}
    _luc_scheme, _harvest_file = _luc_block.get("scheme", "none"), _luc_block.get("harvest_file") or ""
    if _luc_scheme != "none":
        from legoesm.land.land_use_change import LandUseChangeConfig, validate_luc_config
        _fields = LandUseChangeConfig._fields
        validate_luc_config(
            LandUseChangeConfig(**{k: v for k, v in _luc_block.items() if k in _fields}))
    print(f"grid={args.grid_type} | {ncol} columns | surface={args.surface_scheme} | "
          f"carbon={config.carbon.scheme} | freeze_thaw={'on' if _ft else 'off'} | "
          f"snow={_snow} | rain on leaves={'on' if _leaf_water else 'off'} | "
          f"ground evaporation={getattr(config, 'ground_exchange', 'none')} | "
          f"cover={_lulcc_status}{'' if args.cover_year is None else f', held at {args.cover_year}'} | "
          f"land-use change={_luc_scheme}{', with harvest' if _harvest_file else ''} | "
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

    def weather_of(year, times, **kw):
        """The weather at ``times`` [s] of a year.  Several processes take it from a file that the first one makes:
        if each regridded the globe, a node would run out of memory."""
        source = dict(year=weather_year_of(args, year), data_dir=None if synthetic else args.forcing_dir, k_neighbors=args.k_neighbors)
        if jax.process_count() > 1 and _src == CRUJRA_V4_SOURCE and not synthetic:
            if jax.process_index() == 0:
                keep_forcing_columns(lat_rad, lon_rad, cache_dir=args.forcing_cache_dir, **source)
            sync_global_devices(f"weather {year}")
        return stage_forcing(lat_rad, lon_rad, times, prefix=args.prefix, suffix=args.suffix, allow_synthetic=synthetic,
                             **source, **_co2_kw(year), **_stage_kw, **kw)

    # T0 seed for cold-start soil temperature: stage just the first year's
    # first step (one AtmToSurface slice, ~100 KB) and extract T_lowest[0].
    # A restart brings its own.
    _first_year, _first_mask = year_masks[0]
    T0 = (None if args.restart_from and is_multilayer
          else weather_of(_first_year, tq[_first_mask][:1]).T_lowest[0])     # times are already relative to year_start
    # Prognostic-carbon state carried out of a restart, bound on EVERY path
    # (slab mode and cold start included) so the carbon block below cannot hit
    # an UnboundLocalError.  None = no resumed pools.
    _restart_carbon = None
    _restart_phi = None
    _products, _cover_year = None, None         # carbon of cleared plants; year whose plants the pools hold
    # Hashes the surfdata once; every restart this run reads or writes uses it.
    _hyd_stamp = (soil_hydraulics_stamp(
        config.hydraulics.retention_curve, HYDRAULICS_SOURCE_SURFDATA_COSBY,
        args.surfdata) if args.land_mode == "multilayer" else None)
    land_fraction = land_fraction_of(args, grid, gsd)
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
            _its_start = (restart_meta.get("metadata") or {}).get("lon_start", 0.0)
            if _its_start != args.lon_start:                # as many columns, at other places
                raise SystemExit(f"{args.restart_from}: of a grid that begins at {_its_start} degrees east, this run's at {args.lon_start}")
            # A restart round-trips only the prognostic fields, leaving the
            # optional structural ones (surface_water, snow/ice bands,
            # canopy_state) as None — but step_multilayer_land returns them as
            # arrays, so feeding the bare loaded state into the lax.scan below
            # raises a carry pytree-structure mismatch.  Graft onto a canonical
            # cold-start template, as model_driver and run_land_spinup do.
            state = merge_land_restart_into_template(
                loaded, init_multilayer_land_state(ncol, config, T_init=288.0), config)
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
            _before = (restart_meta.get("metadata") or {}).get("carbon_parameters", carbon_parameters)
            if _before != carbon_parameters:
                print(f"restart: written with carbon parameters {_before}; this run uses {carbon_parameters}")
            # Carbon pools + permafrost phi if the writer had them (None for a
            # biophysics-only restart).  Consumed by the seeding block below,
            # where a RESUMED state takes precedence over a fresh finidat seed.
            _restart_carbon = restart_meta.get("carbon_state")
            _restart_phi = restart_meta.get("soil_frozen_fraction")
            _products, _cover_year = restart_meta["land_products"], restart_meta["cover_year"]
            if _products is not None and _luc_scheme != "clearing":
                raise SystemExit(f"{args.restart_from} carries carbon of cleared plants, which this run would lose: "
                                 "set land_use_change.scheme=clearing")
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
        if not args.growth_temperature:
            state = state._replace(TgC=None)       # also when a restart carries one
        elif state.TgC is None:
            # The 30-day mean forgets this start within a season.
            state = state._replace(TgC=state.T_soil[:, 0] - constants.T_freeze)

    # ----- the columns that are stepped: land, dealt out to the processes and filled up to equal shares of their devices -----
    # Columns do not see each other, so ocean stays out: half of the columns, and of the forcing on the device,
    # at 2 degrees.  Tapes are blank there, and the restart file keeps the state this run started from.  The
    # last land column of a process, repeated, fills its shares.
    rank, ranks = jax.process_index(), jax.process_count()
    n_all = int(land.sum())
    if n_all < ranks:
        raise SystemExit(f"{n_all} columns have more land than land_frac_min={args.land_frac_min}: fewer than processes ({ranks})")
    stepped = np.flatnonzero(land)[rank::ranks]
    n_land = stepped.size
    ncol_step = share_of(n_all)
    stepped = np.append(stepped, np.full(ncol_step - n_land, stepped[-1]))

    def everyone(a, axis=0):
        """``a`` of all processes, joined along ``axis`` (host array)."""
        return np.asarray(a) if ranks == 1 else np.concatenate(process_allgather(np.asarray(a)), axis=axis)

    real = everyone(np.arange(ncol_step) < n_land)
    stepped_real = everyone(stepped)[real]

    def pick(tree, axis=0, columns=stepped):
        """The stepped columns of every leaf with columns on ``axis``."""
        return jax.tree.map(lambda a: a.take(columns, axis=axis)
                            if getattr(a, "ndim", 0) > axis and a.shape[axis] == ncol else a, tree)

    def spread(tree, start):
        """The stepped columns of ``tree`` back in the grid, the others as in ``start`` (host arrays)."""
        def put(a, b):
            if getattr(b, "ndim", 0) < 1 or b.shape[0] != ncol:
                return a
            whole = np.array(b)
            whole[stepped_real] = everyone(a)[real]
            return whole
        return jax.tree.map(put, tree, start)

    # Columns are the first axis of the soil, the last of the covers and of the wet ground, and the last but one of the fields
    # by plant type or by soot and dust.
    first = ("sand_frac", "clay_frac", "organic", "bulk_density", "soil_color", "cell_area")
    by_type = ("pft_frac", "lai_monthly", "sai_monthly", "htop_monthly", "hbot_monthly", "soot_dust_monthly")

    def land_cover_of(columns):
        return gsd._replace(
            **{k: pick(getattr(gsd, k), 0, columns) for k in first},
            **{k: pick(getattr(gsd, k), np.ndim(getattr(gsd, k)) - 1, columns)
               for k in ("f_land", "f_lake", "f_glacier", "saturated_area_monthly", "slope_deg")},
            **{k: pick(getattr(gsd, k), np.ndim(getattr(gsd, k)) - 2, columns) for k in by_type})

    gsd_step = land_cover_of(stepped)
    config_axes = jax.tree.map(lambda a: 0 if getattr(a, "ndim", 0) and a.shape[0] == ncol else -1, config)
    config_step, lat_rad_step, dead_trees = pick(config), pick(lat_rad), pick(dead_trees)
    burned_area = pick(burned_area, 2)
    _state_start = jax.device_get(state)
    state = pick(state)
    print(f"stepping {n_all} land columns of {ncol}"
          + (f" in {ranks} processes with {n_devices} devices, each filled up to {ncol_step}" if ranks * n_devices > 1 else ""))
    if n_devices > jax.local_device_count():
        raise ValueError(f"--n-devices={n_devices} exceeds the devices of this process ({jax.local_device_count()})")

    def land_params_updater(cover):
        return make_step_land_params_updater(cover, config.surface_scheme, glacier_alb=_glacier_alb, pft_root_params=_pft_root)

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

    _taped = {v for t in tape_specs for v in t.vars}
    _slow_pool_taped = bool(_harvest_file or _taped & (set(_SLOW_POOL_FLUXES + _POOLS)
                                                       | set(_CARBON_BUDGET_FLUXES)))
    if _taped & {"f_luc", "C_product", *_HARVEST_FLUXES} and _luc_scheme != "clearing":
        raise SystemExit(f"the tapes f_luc, C_product and {', '.join(_HARVEST_FLUXES)} need land_use_change.scheme=clearing")
    if _slow_pool_taped and not (is_multilayer and getattr(args, "carbon_prognostic", False)):
        raise SystemExit("slow-pool flux/pool tapes need multilayer land with "
                         "physics.carbon_prognostic")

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

    _carbon_start, _phi_start = jax.device_get((_carbon_state, _carbon_phi))
    _carbon_state, _carbon_phi = pick((_carbon_state, _carbon_phi))

    # Land use: the living pools of a run that starts without a record belong to its first year's plants.
    if _luc_scheme == "clearing":
        if _products is None:
            _products, _cover_year = LandProducts(*(jnp.zeros(ncol) for _ in LandProducts._fields)), cover_year_of(args, year_start)

    _products_start = jax.device_get(_products)
    _products = pick(_products)

    # Where the map has yearly plant cover, the woody share, the fire values and the fitted parameters follow
    # it as the canopy does: taken from the cover (the main plant type) of every year of the run.
    _carbon_by_year = None
    if _carbon_prognostic and gsd_step.pft_frac.shape[0] > 1:
        _covers = [np.asarray(cover_fracs(gsd, cover_year_of(args, y))) for y in range(year_start, year_end + 1)]
        _carbon_by_year = jax.tree.map(lambda *years: jnp.asarray(years), *(
            {"woody": woody_share(cover), **({} if burned_area is None else {"fire": clm5_fire_params(np.nan_to_num(cover), dead_trees)})}
            for cover in map(pick, _covers)))
        if args.carbon_parameters:
            _of_type, _again = with_fitted_parameters(_default_carbon, args.carbon_parameters, *_degrees,
                                                      main_type=np.argmax(_covers, axis=-1))
            if _again != _md5:
                raise SystemExit(f"{args.carbon_parameters} changed while it was read: use a copy of a running fit's file")
            _carbon_by_year |= {k: pick(getattr(_of_type, k), 1) for k in fitted}

    # Harvest: what LUH2 takes in the year of the plant cover, for every year of the run.
    _harvest = None
    if _harvest_file:
        _cover_years = [cover_year_of(args, y) for y in range(year_start, year_end + 1)]
        _wood = load_wood_harvest(_harvest_file, _cover_years, np.rad2deg(np.asarray(lat_rad)),
                                  np.rad2deg(np.asarray(lon_rad)), land_fraction)
        _harvest = jax.tree.map(lambda *years: jnp.stack(years), *(
            yearly_harvest(**{k: pick(v[i]) for k, v in _wood.items()}, cover=cover_fracs(gsd_step, y))
            for i, y in enumerate(_cover_years)))
        print(f"harvest of {_cover_years[0]}-{_cover_years[-1]} from {_harvest_file}")

    # ----- scan body: (state, tape_accums, ledger, carbon) -> next. -----
    # What the step needs beside its carry and the weather.
    given = dict(config=config_step, lat=lat_rad_step, carbon=_carbon_state, phi=_carbon_phi, land_params=land_params_updater(gsd_step),
                 by_year=_carbon_by_year, harvest=_harvest, burned_area=burned_area)

    def _step_body(carry, xs, given):
        state, accums, ledger, carbon, products = carry
        forcing_t, doy_t, (year_t, cover_year_t), per_tape_slot = xs
        cfg_in, n = given["config"], given["lat"].shape[0]
        theta_top_t = (state.theta_soil[:, 0] if is_multilayer else jnp.full(n, 0.2))
        land_params_t, lai_diag = given["land_params"](theta_top_t, doy_t, cover_year_t)
        run_year = (year_t - year_start).astype(int)
        if given["by_year"] is not None:
            cfg_in = cfg_in._replace(carbon=cfg_in.carbon._replace(**jax.tree.map(lambda v: v[run_year], given["by_year"])))
        new_state, carbon_next, _, values, _ = physics_step(
            step_fn, is_multilayer, state, forcing_t, cfg_in, dt, given["lat"],
            land_params_t, lai_diag, doy_t, carbon,
            carbon_prognostic=_carbon_prognostic, cstate=given["carbon"], cphi=given["phi"],
            slow_pools=_slow_pool_taped, burning=None if given["burned_area"] is None else burning_at(
                given["burned_area"][0 if args.burned_area_year else run_year], doy_t, dt))
        if products is not None:
            products, released = release_products(products, dt)
            released = released / dt * _SEC_PER_DAY
            taken = [jnp.zeros(n)] * len(_HARVEST_FLUXES)
            if given["harvest"] is not None:
                litter = (1.0 - cfg_in.carbon.leaf_c_resorption_frac) * values["leaf_litter"] + values["root_litter"]
                carbon_next, products, *taken = harvest(
                    carbon_next, products, jax.tree.map(lambda v: v[run_year], given["harvest"]), litter * dt / _SEC_PER_DAY, dt)
                values["C_veg"] = values["C_veg"] - taken[0]
            values |= {k: v / dt * _SEC_PER_DAY for k, v in zip(_HARVEST_FLUXES, taken, strict=True)}
            values |= {"f_luc": released, "C_product": sum(products),
                       "NBP": values["NBP"] - released, "C_total": _column_carbon(carbon_next) + sum(products)}
        ledger = {"revert_count": ledger["revert_count"] + values["reverted"],
                  "step_held_count": ledger["step_held_count"] + values["step_held"],
                  "held_water_kg_m2": ledger["held_water_kg_m2"] + values["held_water"] * dt,
                  "held_energy_J_m2": ledger["held_energy_J_m2"] + values["held_energy"] * dt}
        new_accums = {}
        for tape in tape_specs:                    # unrolled at trace time
            new_accums[tape.name] = accumulate_tape_step(
                accums[tape.name], tape, per_tape_slot[tape.name],
                {v: values[v] for v in tape.vars})
        return (new_state, new_accums, ledger, carbon_next, products), None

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
        dims = ("time", "lat", "lon") if is_latlon else ("time", "ncol")
        for tape in tape_specs:
            ids = np.asarray(slot_ids_by_tape[tape.name])
            if ids.size == 0:
                continue
            # Select requested slots on device BEFORE host transfer (avoids gathering unneeded annual slots).
            ids_j = jnp.asarray(ids)
            acc_sel = {k: v[ids_j] for k, v in accums[tape.name].items()}
            finalized = {v: everyone(a, 1)[:, real] for v, a in finalize_tape(acc_sel, tape).items()}
            if rank:
                continue
            _, _, slot_times = tape_slots[tape.name]
            st = np.asarray(slot_times)[ids]

            def pack(arr):
                whole = np.full((ids.size, ncol), np.nan)
                whole[:, stepped_real] = arr
                return whole.reshape(ids.size, nlat, nlon) if is_latlon else whole

            data_vars = {v: (dims, pack(finalized[v])) for v in tape.vars}
            data_vars["n_steps"] = (("time",), np.asarray(acc_sel["count"]))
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
                "forcing": forcing_desc,
                "dt": dt, "start_doy": args.start_doy,
                "grid_type": args.grid_type, "surface_scheme": args.surface_scheme,
                "carbon": config.carbon.scheme, "carbon_parameters": carbon_parameters, "leaf_allocation": config.carbon.leaf_allocation,
                "burned_area": _burned_area_of_run,
                "land_use_change": _luc_scheme, "cover_year": args.cover_year or "of the run", "harvest": _harvest_file,
                "n_devices": n_devices,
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

    def _save_restart(cur_state, t_end_s, n_completed, cur_carbon=None, cur_products=None):
        """Save a chained-run seed named by the model time it represents
        (restart_<YEAR>_d<DDD>h<HH>.npz, noleap).  Multilayer only.

        ``cur_carbon`` (prognostic lane only) is written alongside the physics,
        with the permafrost phi, so a chained run resumes the pools it evolved
        instead of silently rewinding them to the seed."""
        if not is_multilayer:
            return
        # Spread outside the I/O try-block so a bug in it never gets silently
        # swallowed as "(restart write skipped)".
        cur_state_out = spread(cur_state, _state_start)
        cur_carbon_out = None if cur_carbon is None else spread(cur_carbon, _carbon_start)
        cur_products_out = spread(cur_products, _products_start)
        if rank:
            return
        try:
            days_since_start = t_end_s / _SEC_PER_DAY
            year_offset = int(days_since_start // 365)
            year_final = year_start + year_offset
            doy_float = days_since_start - year_offset * 365.0
            doy_int = int(doy_float)
            hour_of_day = int(round((doy_float - doy_int) * 24.0)) % 24
            restart_name = f"restart_{year_final:04d}_d{doy_int:03d}h{hour_of_day:02d}.npz"
            restart_meta = {
                "grid_type": args.grid_type, "resolution": args.resolution, "lon_start": args.lon_start,
                "surface_scheme": args.surface_scheme, "bulk_scheme": args.bulk,
                # Sourced from the CONSTRUCTED config (not args) so provenance
                # reflects the physics actually run.
                "enable_freeze_thaw": bool(config.thermal.enable_freeze_thaw),
                "snow_scheme": _snow,
                "interception": _leaf_water,
                "ground_exchange": getattr(config, "ground_exchange", None),
                "soil_ice_impedance_exponent": float(
                    config.richards.ice_impedance_exponent),
                "year": year_start, "year_end": year_end, "dt": dt,
                "n_steps": args.n_steps, "start_doy": args.start_doy,
                "n_devices": n_devices,
                "forcing": ("synthetic" if synthetic else _weather),
                "carbon_prognostic": _carbon_prognostic,
                "carbon": config.carbon.scheme, "carbon_parameters": carbon_parameters, "leaf_allocation": config.carbon.leaf_allocation,
                "burned_area": _burned_area_of_run, "harvest": _harvest_file,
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
                soil_frozen_fraction=(_phi_start if cur_carbon_out is not None else None),
                land_products=cur_products_out, cover_year=_cover_year)
            print(f"wrote {rp}")
        except Exception as e:  # noqa: BLE001
            print(f"(restart write skipped: {e})")

    steps_done = 0
    # per-cell tallies of reverted and in-step held steps + the water/energy reverted columns did not take
    ledger = {k: jnp.zeros(ncol_step) for k in
              ("revert_count", "step_held_count", "held_water_kg_m2", "held_energy_J_m2")}
    _carbon_carry = _carbon_state if _carbon_prognostic else None

    def _run_steps(carry, xs, given):
        return jax.lax.scan(lambda c, x: _step_body(c, x, given), carry, xs)[0]

    if n_devices == 1:
        _run_year_scan = lambda carry, xs: _run_steps(carry, xs, given)  # noqa: E731
    else:
        from legoesm.parallel.column_shard import create_column_mesh, on_each_device
        is_array = lambda x: isinstance(x, (jax.Array, np.ndarray))  # noqa: E731
        given_arrays, given_fixed = (jax.tree.map(lambda x: x if is_array(x) == wanted else None, given) for wanted in (True, False))
        # In the tables of the canopy the columns' axis is the one that gets shorter with a column less.
        land_params_axes = jax.tree.map(
            lambda a, b: next((i for i, (m, n) in enumerate(zip(np.shape(a), np.shape(b), strict=True)) if m != n), -1),
            given["land_params"], land_params_updater(land_cover_of(stepped[:-1])))
        given_axes = dict(config=config_axes, lat=0, carbon=0, phi=0, land_params=land_params_axes, by_year=1, harvest=1, burned_area=2)
        carry_axes = 0, {name: {k: -1 if k == "count" else 1 for k in accum} for name, accum in tape_accums.items()}, 0, 0, 0
        on_devices = on_each_device(
            lambda carry, xs, arrays: _run_steps(carry, xs, jax.tree.map(
                lambda a, b: b if a is None else a, arrays, given_fixed, is_leaf=lambda x: x is None)),
            create_column_mesh(n_devices, devices=jax.local_devices()), (carry_axes, (1, -1, -1, -1), given_axes), carry_axes)
        _run_year_scan = lambda carry, xs: on_devices(carry, xs, given_arrays)  # noqa: E731

    for k, (year, mask) in enumerate(year_masks):
        # Year-local model times: the year's forcing clock resets to 0 at Jan 1.
        tq_year = tq[mask]
        n_step_year = tq_year.size
        tq_local = tq_year - k * _SEC_PER_YEAR
        forcing_year = weather_of(year, tq_local, columns=stepped)
        # Day of THIS year: the leaf phenology repeats every 365.25 days, so a day count that
        # runs on over the years would move the leaf flush by a quarter day per year.
        doy_year = jnp.asarray(tq_local / _SEC_PER_DAY)
        # Transient cover: broadcast this chunk's calendar year across its steps as
        # a TRACED scan input (not a Python constant baked into the closure) so
        # interp_annual selects the right LUH2 slice WITHOUT recompiling the scan
        # each year (SegmentForcing doctrine).
        year_xs = tuple(jnp.full(n_step_year, float(y)) for y in (year, cover_year_of(args, year)))
        # Slice each tape's GLOBAL slot indices to just this year's steps.
        slot_year_xs = {name: idx[mask] for name, idx in slot_idx_global.items()}
        print(f"  year {year} ({n_step_year} steps) ...")
        # Only the PROGNOSTIC pools ride in the carry; in the prescribed lane the
        # carry slot is None (an empty pytree) and the step reads the closure
        # constant, so that lane's traced graph and its numbers are unchanged.
        # A separate name is load-bearing: assigning the scan's output back to
        # _carbon_state would overwrite the prescribed closure constant with the
        # carry (None) and break the NEXT year chunk.
        if _products is not None and _cover_year != cover_year_of(args, year):
            _carbon_carry, _products = clear_plants(_carbon_carry, _products, *(
                cover_fracs(gsd_step, y) for y in (_cover_year, cover_year_of(args, year))))
            _cover_year = cover_year_of(args, year)
        state, tape_accums, ledger, _carbon_carry, _products = _run_year_scan(
            (state, tape_accums, ledger, _carbon_carry, _products),
            (forcing_year, doy_year, year_xs, slot_year_xs))
        del forcing_year, doy_year, year_xs, slot_year_xs      # free before next year
        steps_done += n_step_year
        # Flush THIS year's completed tape slots + a resumable restart, so a
        # wall-clock timeout keeps every finished year (annual output).  A run
        # within one year gets the combined file below only.
        if multi_year or n_step_year * dt == _SEC_PER_YEAR:
            try:
                year_ids = {
                    t.name: np.unique(np.asarray(slot_idx_global[t.name])[np.asarray(mask)])
                    for t in tape_specs}
                _flush_tapes(tape_accums, year_ids, f"{year:04d}")
                _save_restart(state, float(tq_year[-1] + dt), steps_done, _carbon_carry, _products)
            except Exception as e:  # noqa: BLE001
                if ranks > 1:                              # the others would wait for this process
                    raise
                print(f"(year {year} annual flush skipped: {e})")

    # --- E_LUC land-use-change bookkeeping (post-run annual diagnostic). ---
    if rank == 0:
        _report_eluc(args, gsd)

    # --- PASS/FAIL: final soil top-layer T must be finite over land (uses the
    #     ``land`` mask computed before the year loop). ---
    # Multilayer T_soil is a raw (ncol, n_layers) array; slab T_soil is a 1-D
    # Field (.data holds the (ncol,) array).  Validate the REAL slab state, not a
    # zeros placeholder — otherwise a slab NaN blow-up would silently PASS.
    state_out = spread(state, _state_start)
    ledger = {k: spread(v, np.zeros(ncol)) for k, v in ledger.items()}
    rc = ledger["revert_count"]
    T_final = np.asarray(
        state_out.T_soil[:, 0] if is_multilayer else state_out.T_soil.data).ravel()
    nan_land = int(np.isnan(T_final[land]).sum())
    finite = np.all(np.isfinite(T_final[land]))
    status = "PASS" if (nan_land == 0 and finite) else "FAIL"
    print(f"land cells: {int(land.sum())} | NaN final T_soil_top over land: {nan_land} -> {status}")
    if is_multilayer:
        def rng(a):
            return f"[{np.nanmin(a[land]):.2f}, {np.nanmax(a[land]):.2f}]"
        print(f"  final T_soil_top {rng(T_final)} K | "
              f"theta_top {rng(np.asarray(state_out.theta_soil[:, 0]))} | "
              f"snow_depth {rng(np.asarray(state_out.snow_depth))} kg/m2")

    # --- NaN-revert diagnostics: how many land cells needed the atomic revert
    #     guard, and where.  A non-zero count = the physics diverged on those cells
    #     (boreal/Arctic; see docs/land/boreal_nan_diagnosis_plan.md).  The run
    #     still finishes with a finite state instead of NaN-poisoning. ---
    n_reverted_cells = int((rc[land] > 0).sum())
    if n_reverted_cells:
        print(f"NaN-revert guard: {n_reverted_cells}/{int(land.sum())} land cells "
              f"reverted >=1 step | {int(rc[land].sum())} total cell-steps | "
              f"worst cell {int(rc[land].max())} steps (fluxes masked; tape var "
              f"'reverted' = per-cell revert fraction).")
    else:
        print("NaN-revert guard: no land cell required a revert.")
    _held = ledger["step_held_count"][land]
    print(f"Land step's own hold: {int((_held > 0).sum())} land cells kept their state for "
          f"{int(_held.sum())} cell-steps (non-finite update; rain and energy returned).")
    # Held-column residuals, land-area integrated (lat-lon: cos-lat cell area).
    _hw, _he = ledger["held_water_kg_m2"], ledger["held_energy_J_m2"]
    if is_latlon:
        _a = (np.cos(np.asarray(lat_rad, dtype=np.float64)).reshape(-1)
              * np.asarray(land_fraction, np.float64))[land]
        print(f"held-column residuals (not taken by the land): water "
              f"{np.sum(_hw[land] * _a) / np.sum(_a):.6g} kg/m2, energy "
              f"{np.sum(_he[land] * _a) / np.sum(_a):.6g} J/m2 (land-area means over "
              f"the run) | {int((_hw[land] != 0).sum())} cells held water")
    else:
        print(f"held-column residuals (not taken by the land): water "
              f"{np.sum(_hw[land]):.6g} kg/m2, energy {np.sum(_he[land]):.6g} J/m2 "
              f"(column sums over land)")
    # --- final COMBINED whole-run NetCDF (lmip_biophys.<tape>.nc) + end-of-run
    #     restart.  A multi-year run already flushed per-year annual files +
    #     restarts inside the loop; this combined file is the convenience output
    #     for a finished run (and the sole output for a single-year run). ---
    try:
        all_ids = {t.name: np.arange(tape_slots[t.name][1]) for t in tape_specs}
        _flush_tapes(tape_accums, all_ids, "")
    except Exception as e:  # noqa: BLE001
        if ranks > 1:
            raise
        print(f"(netcdf write skipped: {e})")
    _save_restart(state, float(model_times_s[-1] + dt), args.n_steps, _carbon_carry, _products)

    code = 0 if status == "PASS" else 1
    if rank:
        sync_global_devices("files written")
        return code
    try:
        import xarray as xr
        rc_map = np.where(land, rc, np.nan)
        if is_latlon:
            rc_da = xr.DataArray(rc_map.reshape(nlat, nlon), dims=("lat", "lon"),
                                 coords={"lat": lat_1d, "lon": lon_1d})
        else:
            rc_da = xr.DataArray(rc_map, dims=("ncol",), coords={
                "lat": (("ncol",), lat_deg), "lon": (("ncol",), lon_deg)})
        _apply_cf_metadata(xr.Dataset(
            {"revert_count": rc_da,
             "step_held_count": rc_da.copy(data=np.where(land, ledger["step_held_count"], np.nan).reshape(rc_da.shape)),
             "held_water_kg_m2": rc_da.copy(data=np.where(land, _hw, np.nan).reshape(rc_da.shape)),
             "held_energy_J_m2": rc_da.copy(data=np.where(land, _he, np.nan).reshape(rc_da.shape))},
            attrs={"desc": "per-cell count of NaN-revert-guard steps (0 = fully finite)"}),
        ).to_netcdf(out_dir / "lmip_biophys.reverts.nc")
        print(f"wrote {out_dir / 'lmip_biophys.reverts.nc'}")
    except Exception as e:  # noqa: BLE001
        print(f"(revert-map write skipped: {e})")

    if ranks > 1:
        sync_global_devices("files written")
    return code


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
                    help="devices (cards, or processor cores) of each process; every one steps its own columns")
    ap.add_argument("--multicontroller", action="store_true",
                    help="several processes, started by srun, share the land columns; the first one writes the files")
    return ap


def main(argv=None) -> int:
    """Public driver entry point.

    Parses ``argv`` (or ``sys.argv[1:]`` if None), loads the config, and
    returns the driver's integer exit code.  Callers who want the classic
    "sys.exit on failure" behaviour should wrap: ``sys.exit(main())``.

    Suitable for direct use from tests — no need to reach into
    ``args_from_config`` or ``run`` privately.
    """
    from legoesm.land.lmip_config import load_config
    cli_args = build_parser().parse_args(argv)
    cfg = load_config(cli_args.config)
    # Persistent cross-process XLA compile cache (GPU/TPU; CPU-gated off unless
    # LEGOESM_ALLOW_CPU_COMPILE_CACHE=1; opt-out via LEGOESM_JIT_CACHE_DIR="").
    from legoesm.core.backend import enable_persistent_compile_cache
    enable_persistent_compile_cache()
    return run(args_from_config(cfg, cli_args))


if __name__ == "__main__":
    sys.exit(main())
