#!/usr/bin/env python
"""Offline single-point multilayer land spin-up driver (LMIP).

Runs the multi-layer soil land model at a single latitude/longitude point
with synthetic diurnal+seasonal atmospheric forcing.  Designed for 10-year
soil spin-up studies before coupling to ERA5.

Usage::

    # Quick smoke test (10 days):
    JAX_ENABLE_X64=1 python scripts/run_lmip.py \\
      --lat 45.5 --lon -93.1 --days 10 \\
      --soil-texture loam --veg-type c3_grass --output /tmp/lmip_test

    # Seasonal cycle (1 year):
    JAX_ENABLE_X64=1 python scripts/run_lmip.py \\
      --lat 45.5 --lon -93.1 --days 365 \\
      --soil-texture loam --veg-type c3_grass --output /tmp/lmip_1yr

    # Full 10-year spin-up:
    JAX_ENABLE_X64=1 python scripts/run_lmip.py \\
      --lat 45.5 --lon -93.1 --days 3650 \\
      --soil-texture loam --veg-type c3_grass --output lmip_output/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import NamedTuple

sys.stdout.reconfigure(line_buffering=True)

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
# Insert src/ directory so legoesm can be found regardless of install state.
_SRC_ROOT = str(Path(__file__).resolve().parents[2] / "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

import jax
# x64 is enabled BEFORE the legoesm imports because some land modules build
# module-level constants at import (e.g. canopy/solver.py::_LM_XSCALE), whose
# dtype is frozen at import time — so the default fp64 path must have x64 on
# here to stay byte-identical.  --precision {fp32,fp64,mixed} still selects the
# policy in main() (fp64/mixed both need x64; both work now).
# ponytail: true all-fp32 LMIP additionally needs those import-time constants
# (_LM_XSCALE and siblings) made policy-aware — deferred; fp64/mixed unaffected.
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

# ===========================================================================
# legoESM imports
# ===========================================================================

from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.canopy.config import CLMMLCanopyConfig
# Importing the interface does NOT import clm-ml-jax: the backend is imported
# lazily inside the call, so run_lmip still runs without it installed.
from legoesm.land.canopy.clm_ml_interface import extract_clm_ml_grid_info
from legoesm.land.soil_grid import VALID_FILL_DEPTH_BY, SoilGridConfig
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
from legoesm.land.soil_thermal import SoilThermalConfig
from legoesm.land.richards import RichardsConfig
from legoesm.land.carbon.config import CarbonConfig, som_total
from legoesm.land.carbon.carbon_cycle import init_carbon_state
from legoesm.land.lmip_forcing import make_synthetic_lmip_forcing
from legoesm import constants
from legoesm.land.p_model import PModelAcclimState, init_pmodel_acclim
from legoesm.land.multilayer_land import (
    step_multilayer_land,
    init_multilayer_land_state,
)
from legoesm.land.soil_grid import exponential_root_fraction, make_soil_grid
from legoesm.land.carbon.spinup import (
    SlowPoolFluxes,
    analytic_slow_pool_equilibrium,
)
from legoesm.land.carbon_diagnostics import reconstruct_carbon_diagnostics
from legoesm.land.surface_params import (
    CLM5_PFT_NAMES,
    _CLM5_PFT_TABLE_RAW,
    PARAM_NAMES,
)

# ===========================================================================
# Constants
# ===========================================================================

U_MIN = 1.0  # m/s — wind speed floor
_SECS_PER_DAY = 86400.0
_DEFAULT_LAND_CONFIG = MultiLayerLandConfig()
_VALID_CARBON_SCHEMES = ("none", "differland", "seasonal")


class LMIPRunConfig(NamedTuple):
    """CLI-resolved LMIP config and run controls."""

    land: MultiLayerLandConfig
    max_wallclock_seconds: float
    restart_buffer_seconds: float
    seed: int


from legoesm.driver.checkpoint import wallclock_exhausted as _wallclock_exhausted


# ===========================================================================
# Soil texture presets (Carsel & Parrish 1988, Table 1)
# Van Genuchten parameters for 11 USDA texture classes.
# Keys: theta_r, theta_sat, alpha_vg [1/m], n_vg, K_sat [m/s]
# ===========================================================================

# USDA texture van-Genuchten presets (Carsel & Parrish 1988) — shared with the
# global CLM reference-soil-map provider (no duplicated soil constants).
from legoesm.land.soil_texture import SOIL_TEXTURE_VG as _SOIL_TEXTURE_PRESETS


# ===========================================================================
# PFT parameter extraction
# ===========================================================================

def _get_pft_row(veg_type: str, calibrated: bool = True) -> dict:
    """Look up CLM5 PFT parameters by name.

    Returns a dict with albedo_veg, emissivity, z0, root_depth, theta_wp, theta_fc.
    ``calibrated`` (the DEFAULT) overrides the raw CLM5 values with the 2026-07
    ERA5-calibrated per-PFT MULTILAYER parameters baked in ``clm_surface_map`` — the
    SAME land-parameter defaults the AMIP / CMIP multilayer land uses (via
    ``clm_multilayer_setup``), so an offline LMIP point runs the production land.
    ``calibrated=False`` returns the untuned CLM5 table (reproduces the old default).
    """
    if veg_type not in CLM5_PFT_NAMES:
        valid = ", ".join(CLM5_PFT_NAMES)
        raise ValueError(
            f"Unknown veg_type {veg_type!r}. Valid choices: {valid}"
        )
    idx = CLM5_PFT_NAMES.index(veg_type)
    row = {name: val for name, val in zip(PARAM_NAMES, _CLM5_PFT_TABLE_RAW[idx])}
    if calibrated:
        # CLM5_PFT_NAMES is the same 17-PFT order as the baked _MULTILAYER tuples.
        from legoesm.land import clm_surface_map as _csm
        row["albedo_veg"] = _csm._TUNED_PFT_ALBEDO_MULTILAYER[idx]
        row["emissivity"] = _csm._TUNED_PFT_EMISSIVITY_MULTILAYER[idx]
        row["z0"] = _csm._TUNED_PFT_Z0_MULTILAYER[idx]
        row["root_depth"] = _csm._TUNED_PFT_ROOT_DEPTH_MULTILAYER[idx]
        row["theta_wp"] = _csm._TUNED_PFT_WP_MULTILAYER[idx]
        row["theta_fc"] = _csm._TUNED_PFT_FC_MULTILAYER[idx]
    return row


def _build_surface_scheme(args: argparse.Namespace):
    """Resolve ``--land-surface-scheme`` to the scheme config NamedTuple.

    ``step_multilayer_land`` dispatches on the TYPE of ``surface_scheme``, so the
    CLI string maps to one of the three scheme configs.  Unknown values raise
    (dispatch-hardening) rather than silently falling back to SimpleSEB —
    argparse ``choices`` already rejects them, this is the second line.
    """
    from legoesm.land.surface_scheme import SimpleSEBConfig, TwoLeafCanopyConfig
    name = getattr(args, "land_surface_scheme", "simple_seb")
    _cap = getattr(args, "canopy_capacity_scheme", "prescribed")
    _g1s = getattr(args, "canopy_g1_source", "table")
    _vp = getattr(args, "canopy_vcmax_profile", "kn")
    if _vp != "kn" and name != "two_leaf":
        raise ValueError(
            "--canopy-vcmax-profile applies to the two-leaf canopy only "
            f"(got --land-surface-scheme {name!r}); the CLM-ML backend has "
            "its own nitrogen profile and the big-leaf stomata have no "
            "canopy depth profile.")
    if name == "simple_seb":
        # simple_seb routes the P-model switches onto StomataConfig in
        # build_config_from_args (they live with the big-leaf stomata there).
        return SimpleSEBConfig()
    if name == "two_leaf":
        overrides = {}
        if getattr(args, "canopy_stomatal_model", None) is not None:
            overrides["stomatal_model"] = args.canopy_stomatal_model
        if _cap != "prescribed":
            overrides["capacity_scheme"] = _cap
        if _g1s != "table":
            overrides["g1_source"] = _g1s
        if _vp != "kn":
            overrides["vcmax_profile"] = _vp
        overrides.update({k: v for k in ("implicit_ground_flux", "fallback_from_last_iterate")
                          if (v := getattr(args, f"land_canopy_{k}", None)) is not None})
        overrides["solve_group"] = getattr(args, "land_canopy_solve_group",
            TwoLeafCanopyConfig._field_defaults["solve_group"])
        overrides["sw_scheme"] = getattr(args, "land_canopy_sw_scheme",
            TwoLeafCanopyConfig._field_defaults["sw_scheme"])
        cfg = TwoLeafCanopyConfig()._replace(**overrides)
        # Fail-early on invalid combos (e.g. g1_source=p_model without medlyn).
        return cfg.validate()
    if name == "clm_ml":
        from legoesm.land.canopy.config import CLMMLCanopyConfig
        cfg = CLMMLCanopyConfig()
        overrides = {}
        if getattr(args, "clm_ml_pft", None) is not None:
            overrides["pft_clm"] = int(args.clm_ml_pft)
        if getattr(args, "clm_ml_turbulence_scheme", None) is not None:
            overrides["turbulence_scheme"] = args.clm_ml_turbulence_scheme
        if getattr(args, "clm_ml_stomatal_model", None) is not None:
            overrides["stomatal_model"] = args.clm_ml_stomatal_model
        if _cap != "prescribed":
            overrides["capacity_scheme"] = _cap
        if _g1s != "table":
            overrides["g1_source"] = _g1s
        if getattr(args, "clm_ml_dtime_target", None) is not None:
            overrides["dtime_ml_target_s"] = float(args.clm_ml_dtime_target)
        cfg = cfg._replace(**overrides) if overrides else cfg
        return cfg.validate()
    raise ValueError(
        f"Unknown --land-surface-scheme {name!r}; "
        "expected one of 'simple_seb', 'two_leaf', 'clm_ml'.")


def build_config_from_args(args: argparse.Namespace) -> LMIPRunConfig:
    """Resolve LMIP CLI arguments into the land config and run controls."""
    texture_kwargs = _SOIL_TEXTURE_PRESETS[args.soil_texture]
    _calibrated = getattr(args, "pft_params", "calibrated") == "calibrated"
    pft_row = _get_pft_row(args.veg_type, calibrated=_calibrated)
    # Snow albedo: the calibrated feedback (cover threshold + fresh/aged brightness +
    # age decay) baked in clm_surface_map, matching the AMIP/CMIP multilayer default;
    # raw uses the LandAlbedoConfig defaults.
    if _calibrated:
        from legoesm.land import clm_surface_map as _csm
        from legoesm.surface_albedo import LandAlbedoConfig
        _land_albedo = LandAlbedoConfig(
            alpha_snow_max=_csm.TUNED_SNOW_ALBEDO_MAX_MULTILAYER,
            alpha_snow_min=_csm.TUNED_SNOW_ALBEDO_MIN_MULTILAYER,
            snow_depth_crit=_csm.TUNED_SNOW_DCRIT_MULTILAYER,
            tau_snow_decay=_csm.TUNED_SNOW_TAU_DAYS_MULTILAYER * 86400.0,
            soil_dry_albedo_boost=_csm.TUNED_SOIL_DRY_BOOST_MULTILAYER)
    else:
        from legoesm.surface_albedo import LandAlbedoConfig
        _land_albedo = LandAlbedoConfig()
    land = MultiLayerLandConfig(
        surface_scheme=_build_surface_scheme(args),
        albedo_land=pft_row["albedo_veg"],
        emissivity_land=pft_row["emissivity"],
        land_albedo=_land_albedo,
        z0_land=(
            args.z0_land
            if args.z0_land is not None
            else pft_row["z0"]
        ),
        Cd_land=(
            args.cd_land
            if args.cd_land is not None
            else _DEFAULT_LAND_CONFIG.Cd_land
        ),
        Ch_land=(
            args.ch_land
            if args.ch_land is not None
            else _DEFAULT_LAND_CONFIG.Ch_land
        ),
        beta_min=(
            args.beta_min
            if args.beta_min is not None
            else _DEFAULT_LAND_CONFIG.beta_min
        ),
        bulk_scheme=args.bulk_scheme,
        root_depth=pft_row["root_depth"],
        theta_wp=pft_row["theta_wp"],
        theta_fc=pft_row["theta_fc"],
        snow_albedo_feedback=args.snow_albedo_feedback,
        soil_grid=SoilGridConfig(
            n_layers=args.n_layers,
            total_depth=args.soil_depth,
            # Keep the historical LMIP top-layer thickness.
            growth_factor=1.5,
            fill_depth_by=args.soil_fill_depth_by,
        ),
        hydraulics=SoilHydraulicsConfig(**texture_kwargs),
        thermal=SoilThermalConfig(enable_freeze_thaw=args.freeze_thaw),
        snow_scheme=args.snow_scheme,
        # Land tables were calibrated with the drainage limiter at 0.5 (#862).
        richards=RichardsConfig(fc_drain_saturation=0.5),
        carbon=CarbonConfig(
            scheme=args.carbon_scheme,
            woody=args.carbon_woody,
            cwd_humification_eff=args.cwd_humification_eff,
            Q10_het_exp=args.carbon_q10_het,
            nsc_gated_respiration=args.nsc_gated_respiration,
            nsc_reserve_days=args.nsc_reserve_days,
            r_maint_floor_frac=args.r_maint_floor_frac,
            leaf_c_resorption_frac=args.leaf_c_resorption_frac,
            cold_deciduous_dormancy=args.cold_deciduous_dormancy,
            cold_deciduous=args.cold_deciduous,
            freeze_dormancy_threshold_K=args.freeze_dormancy_threshold_k,
        ),
    )
    # Big-leaf stomatal throttle (simple_seb only): the two-leaf / CLM-ML
    # canopies carry their OWN stomata, so enabling the separate StomataConfig
    # beta under them would down-regulate the same conductance twice (see the
    # biophysics_lmip_two_leaf_setup rationale) — refuse rather than trap.
    _stomata_on = getattr(args, "stomata_enabled", False)
    _stomata_model = getattr(args, "stomata_model", None)
    if (_stomata_on or _stomata_model is not None) and \
            args.land_surface_scheme != "simple_seb":
        raise ValueError(
            "--stomata-enabled / --stomata-model configure the big-leaf "
            "StomataConfig and are only meaningful with --land-surface-scheme "
            f"simple_seb (got {args.land_surface_scheme!r}); the two_leaf and "
            "clm_ml canopies carry their own stomatal models "
            "(--canopy-stomatal-model / --clm-ml-stomatal-model).")
    _cap = getattr(args, "canopy_capacity_scheme", "prescribed")
    _g1s = getattr(args, "canopy_g1_source", "table")
    _seb_pm = (args.land_surface_scheme == "simple_seb"
               and (_cap, _g1s) != ("prescribed", "table"))
    if _stomata_on or _stomata_model is not None or _seb_pm:
        _sto = land.stomata
        if _stomata_on:
            _sto = _sto._replace(enabled=True)
        if _stomata_model is not None:
            _sto = _sto._replace(stomata_model=_stomata_model)
        if _seb_pm:
            _sto = _sto._replace(capacity_scheme=_cap, g1_source=_g1s)
        land = land._replace(stomata=_sto.validate())
    if getattr(args, "transpiration_stress", "beta_theta") != "beta_theta":
        if args.land_surface_scheme == "clm_ml":
            raise ValueError(
                "--transpiration-stress phydro is not supported with "
                "--land-surface-scheme clm_ml (CLM-ML has its own plant "
                "hydraulics).")
        land = land._replace(
            transpiration_stress=args.transpiration_stress)
    # Sub-grid elevation-band snow (opt-in): for an offline column, the sub-grid
    # relief std [m] is supplied directly (--elev-std-m); a coarse gridded run gets
    # it per cell from the CLM STD_ELEV map instead (coupled driver).
    if getattr(args, "elev_bands", False):
        from legoesm.land.snow_bands import (
            ElevationSnowBandConfig, band_elevation_anomalies)
        band_dz = band_elevation_anomalies(jnp.asarray([float(args.elev_std_m)]))
        land = land._replace(elev_bands=ElevationSnowBandConfig(band_dz=band_dz))
    return LMIPRunConfig(
        land=land,
        max_wallclock_seconds=args.max_wallclock_seconds,
        restart_buffer_seconds=args.restart_buffer_seconds,
        seed=args.seed,
    )


# ===========================================================================
# Output helpers
# ===========================================================================

def _append_netcdf(
    out_path: Path,
    days: np.ndarray,
    T_soil: np.ndarray,
    theta_soil: np.ndarray,
    psi_soil: np.ndarray,
    snow_depth: np.ndarray,
    shflx: np.ndarray,
    lhflx: np.ndarray,
    runoff_surface: np.ndarray,
    runoff_subsurface: np.ndarray,
    attrs: dict,
) -> None:
    """Append daily diagnostics to a NetCDF file.

    Creates the file with correct dimensions on first call; appends
    along the time axis on subsequent calls.

    Parameters
    ----------
    out_path : Path
        Path to the NetCDF output file.
    days : np.ndarray, shape (n_days,)
        Day index of each record.
    T_soil : np.ndarray, shape (n_days, n_layers)
    theta_soil : np.ndarray, shape (n_days, n_layers)
    psi_soil : np.ndarray, shape (n_days, n_layers)
    snow_depth : np.ndarray, shape (n_days,)
    shflx : np.ndarray, shape (n_days,)
    lhflx : np.ndarray, shape (n_days,)
    runoff_surface : np.ndarray, shape (n_days,)
    runoff_subsurface : np.ndarray, shape (n_days,)
    attrs : dict
        Global attributes (lat, lon, soil_texture, etc.).
    """
    try:
        import netCDF4 as nc  # type: ignore
    except ImportError:
        # Fall back to scipy.io.netcdf if netCDF4 not available
        _append_netcdf_scipy(
            out_path, days, T_soil, theta_soil, psi_soil, snow_depth,
            shflx, lhflx, runoff_surface, runoff_subsurface, attrs,
        )
        return

    n_days, n_layers = T_soil.shape
    file_exists = out_path.exists()

    with nc.Dataset(str(out_path), "a" if file_exists else "w") as ds:
        if not file_exists:
            ds.createDimension("time", None)   # unlimited
            ds.createDimension("layer", n_layers)

            t_var = ds.createVariable("time", "f8", ("time",))
            t_var.units = "days since model start"
            t_var.long_name = "simulation day"

            for name, shape, units, long_name in [
                ("T_soil",            ("time", "layer"), "K",       "Soil temperature"),
                ("theta_soil",        ("time", "layer"), "m3 m-3",  "Volumetric water content"),
                ("psi_soil",          ("time", "layer"), "m",       "Soil matric potential"),
                ("snow_depth",        ("time",),         "kg m-2",  "Snow water equivalent"),
                ("shflx",             ("time",),         "W m-2",   "Sensible heat flux (up+)"),
                ("lhflx",             ("time",),         "W m-2",   "Latent heat flux (up+)"),
                ("runoff_surface",    ("time",),         "kg m-2 s-1", "Surface runoff"),
                ("runoff_subsurface", ("time",),         "kg m-2 s-1", "Subsurface runoff"),
            ]:
                v = ds.createVariable(name, "f4", shape, zlib=True, complevel=4)
                v.units = units
                v.long_name = long_name

            for k, v in attrs.items():
                setattr(ds, k, str(v))

        # Append
        t0 = len(ds.variables["time"])
        ds.variables["time"][t0:t0 + n_days] = days
        ds.variables["T_soil"][t0:t0 + n_days, :] = T_soil
        ds.variables["theta_soil"][t0:t0 + n_days, :] = theta_soil
        ds.variables["psi_soil"][t0:t0 + n_days, :] = psi_soil
        ds.variables["snow_depth"][t0:t0 + n_days] = snow_depth
        ds.variables["shflx"][t0:t0 + n_days] = shflx
        ds.variables["lhflx"][t0:t0 + n_days] = lhflx
        ds.variables["runoff_surface"][t0:t0 + n_days] = runoff_surface
        ds.variables["runoff_subsurface"][t0:t0 + n_days] = runoff_subsurface


def _append_netcdf_scipy(
    out_path: Path,
    days: np.ndarray,
    T_soil: np.ndarray,
    theta_soil: np.ndarray,
    psi_soil: np.ndarray,
    snow_depth: np.ndarray,
    shflx: np.ndarray,
    lhflx: np.ndarray,
    runoff_surface: np.ndarray,
    runoff_subsurface: np.ndarray,
    attrs: dict,
) -> None:
    """Fallback NetCDF writer using numpy .npz when no NetCDF library available.

    Writes one .npz file per checkpoint segment (overwritten at each call).
    A lightweight index file ``land_spinup_index.json`` tracks all chunks.
    """
    import json as _json

    # Write npz chunk
    chunk_id = int(days[0])
    chunk_path = out_path.parent / f"land_spinup_chunk_{chunk_id:07d}.npz"
    np.savez_compressed(
        str(chunk_path),
        time=days,
        T_soil=T_soil,
        theta_soil=theta_soil,
        psi_soil=psi_soil,
        snow_depth=snow_depth,
        shflx=shflx,
        lhflx=lhflx,
        runoff_surface=runoff_surface,
        runoff_subsurface=runoff_subsurface,
    )

    # Update index
    index_path = out_path.parent / "land_spinup_index.json"
    if index_path.exists():
        with open(index_path) as f:
            index = _json.load(f)
    else:
        index = {"attrs": {k: str(v) for k, v in attrs.items()}, "chunks": []}
    index["chunks"].append(str(chunk_path.name))
    with open(index_path, "w") as f:
        _json.dump(index, f, indent=2)


def _save_restart(
    restart_path: Path,
    step: int,
    day: float,
    state,
    carbon_state=None,
    soil_frozen_fraction=None,
) -> None:
    """Save a restart checkpoint as .npz.

    ``soil_frozen_fraction`` (the permafrost phi that came with a ``--carbon-ic``
    seed) round-trips too: it is not part of the land state, so without it a
    restart would silently resume UNPROTECTED and the seeded high-latitude SOM
    would decay away — the seed would hold for the first leg of a run and quietly
    stop holding after the first restart.
    """
    payload = {
        "step": np.array(step, dtype=np.int64),
        "day": np.array(day, dtype=np.float64),
        "T_soil": np.asarray(state.T_soil),
        "theta_soil": np.asarray(state.theta_soil),
        "psi_soil": np.asarray(state.psi_soil),
        "snow_depth": np.asarray(state.snow_depth),
        "snow_age": np.asarray(state.snow_age),
        "surface_water": np.asarray(
            state.surface_water if state.surface_water is not None
            else np.zeros_like(np.asarray(state.snow_depth))),
    }
    # Elevation-band SWE/age (present iff the band scheme is enabled) round-trip so a
    # restart keeps the perennial-snow distribution.
    if state.snow_bands is not None:
        payload["snow_bands"] = np.asarray(state.snow_bands)
        payload["snow_age_bands"] = np.asarray(state.snow_age_bands)
        if state.ice_bands is not None:
            payload["ice_bands"] = np.asarray(state.ice_bands)
    # Layered snowpack (present iff snow_scheme == "layered").
    for _f in _SNOW_LAYER_FIELDS:
        if getattr(state, _f) is not None:
            payload[_f] = np.asarray(getattr(state, _f))
    if carbon_state is not None:
        for field in carbon_state._fields:
            payload[f"carbon_{field}"] = np.asarray(
                getattr(carbon_state, field)
            )
    if soil_frozen_fraction is not None:
        payload["soil_frozen_fraction"] = np.asarray(soil_frozen_fraction)
    if getattr(state, "pmodel_acclim", None) is not None:
        for _fname, _val in zip(PModelAcclimState._fields, state.pmodel_acclim):
            payload[f"pmodel_{_fname}"] = np.asarray(_val)
    np.savez_compressed(str(restart_path), **payload)


_SNOW_LAYER_FIELDS = ("snow_ice_layers", "snow_liq_layers", "snow_T_layers",
                      "snow_rho_layers")


def _load_restart(restart_path: Path, config: MultiLayerLandConfig,
                  allow_pmodel_cold_start: bool = False):
    """Load a restart checkpoint and reconstruct MultiLayerLandState."""
    from legoesm.land.state import MultiLayerLandState
    data = np.load(str(restart_path))
    state = MultiLayerLandState(
        T_soil=jnp.asarray(data["T_soil"]),
        psi_soil=jnp.asarray(data["psi_soil"]),
        theta_soil=jnp.asarray(data["theta_soil"]),
        runoff_surface=jnp.zeros(1),
        runoff_subsurface=jnp.zeros(1),
        snow_depth=jnp.asarray(data["snow_depth"]),
        snow_age=jnp.asarray(data["snow_age"]),
        # Backward-compat: old checkpoints predate surface ponding -> start dry.
        surface_water=jnp.asarray(data["surface_water"]) if "surface_water" in data
        else jnp.zeros_like(jnp.asarray(data["snow_depth"])),
    )
    # Elevation-band SWE/age: restore from the checkpoint when present, else (band
    # scheme newly enabled on an old restart) seed empty bands so the step has state.
    if config.elev_bands is not None:
        nb = config.elev_bands.band_dz.shape[-1]
        ncol = state.snow_depth.shape[0]
        if "snow_bands" in data:
            state = state._replace(snow_bands=jnp.asarray(data["snow_bands"]),
                                   snow_age_bands=jnp.asarray(data["snow_age_bands"]))
        else:
            # Bands newly enabled on a legacy restart: seed the bands from the EXISTING
            # cell snowpack (distribute snow_depth equally across the equal-area bands,
            # mean_k == snow_depth; broadcast the cell age) so accumulated snow is not
            # discarded — zero-seeding would silently drop it.
            state = state._replace(
                snow_bands=jnp.broadcast_to(state.snow_depth[:, None], (ncol, nb)),
                snow_age_bands=jnp.broadcast_to(state.snow_age[:, None], (ncol, nb)))
        # Firn/ice reservoir (gap 4): restore when present, else seed empty (an old
        # banded restart predating the reservoir starts with no perennial ice).
        state = state._replace(
            ice_bands=jnp.asarray(data["ice_bands"]) if "ice_bands" in data
            else jnp.zeros((ncol, nb)))
    # P-model acclimation state: restore when present; a P-model-active config
    # resuming an archive WITHOUT it is a scientific reset of the acclimated
    # capacities and is refused unless --pmodel-cold-restart made it explicit.
    from legoesm.land.p_model import pmodel_switches_active
    _ss = config.surface_scheme
    _pm_active = pmodel_switches_active(_ss, config.stomata)
    _pm_keys = [f"pmodel_{f}" for f in PModelAcclimState._fields]
    if all(k in data for k in _pm_keys):
        state = state._replace(pmodel_acclim=PModelAcclimState(
            *[jnp.asarray(data[k]) for k in _pm_keys]))
    elif _pm_active:
        if not allow_pmodel_cold_start:
            raise ValueError(
                f"restart {restart_path} has no P-model acclimation state but "
                "a P-model switch is active; resuming would silently "
                "cold-start the acclimated capacities. Pass "
                "--pmodel-cold-restart to accept the reset explicitly.")
        state = state._replace(pmodel_acclim=init_pmodel_acclim(
            int(state.snow_depth.shape[0]),
            t_init_K=state.T_soil[:, 0],
            ps_init_pa=constants.p_atm_std,
            cfg=config.p_model))
    _have = [_f for _f in _SNOW_LAYER_FIELDS if _f in data]
    if config.snow_scheme == "layered" and len(_have) == len(_SNOW_LAYER_FIELDS):
        state = state._replace(**{_f: jnp.asarray(data[_f])
                                  for _f in _SNOW_LAYER_FIELDS})
    elif config.snow_scheme == "layered" or _have:
        raise ValueError(
            f"Restart {restart_path} carries snow-layer fields {_have} but the run "
            f"selects --snow-scheme {config.snow_scheme}: a layered restart needs "
            "all four and a bulk run cannot drop them. Restart with the scheme "
            "the checkpoint was written with.")
    start_step = int(data["step"])
    start_day = float(data["day"])
    carbon_state = None
    if config.carbon.scheme == "differland":
        carbon_fields = [
            "C_lab", "C_fol", "C_root", "C_wood", "C_lit",
            "C_som_active", "C_som_slow", "C_som_passive",
        ]
        if all(f"carbon_{field}" in data for field in carbon_fields):
            from legoesm.land.carbon.config import CarbonState
            carbon_state = CarbonState(**{
                field: jnp.asarray(data[f"carbon_{field}"])
                for field in carbon_fields
            })
        else:
            carbon_state = init_carbon_state(
                tuple(state.T_soil.shape[:-1]), config.carbon
            )
    # The permafrost phi of a --carbon-ic seed, if this restart carries one.
    # None (a restart written before this field existed, or an unseeded run) =
    # unprotected, i.e. exactly the previous behaviour.
    soil_frozen_fraction = (jnp.asarray(data["soil_frozen_fraction"])
                            if "soil_frozen_fraction" in data else None)
    return state, carbon_state, start_step, start_day, soil_frozen_fraction


# ===========================================================================
# Semi-analytic soil-carbon spin-up (standard practice; Xia et al. 2012)
# ===========================================================================

def semi_analytic_carbon_spinup(state, carbon_state, config, lat_rad, lon_rad,
                                lat_jnp, dt, start_doy, precip_rate,
                                clm_ml_grid_info=None,
                                soil_frozen_fraction=None):
    """Finish a land-carbon spin-up with the semi-analytic soil-C equilibrium.

    A single soil-C pool (~68-270-yr turnover) needs millennia to equilibrate
    by brute-force integration.  After the transient spin-up has stationarised
    the fast pools + wood, run ONE more stationary year to accumulate the mean
    slow-pool fluxes, then reset wood + SOM to their analytic linear-pool
    steady state via ``legoesm.land.carbon.spinup`` (Xia et al. 2012, GMD;
    cf. accelerated decomposition, Thornton & Rosenbloom 2005; Koven 2013).

    ``start_doy`` must be the day-of-year the transient ENDED on (so the
    diagnostic year is in seasonal phase with the state).

    Returns ``(state_after_diagnostic_year, equilibrated_carbon_state)`` — BOTH
    must be persisted together: the reset only touches the slow carbon pools
    (wood/SOM, which do not feed back into the land state within a step), so the
    advanced land state and the reset carbon are mutually consistent.
    """
    import jax

    grid = make_soil_grid(config.soil_grid)
    root_frac = exponential_root_fraction(grid.z_interface, config.root_depth)
    steps_per_year = int(round(_SECS_PER_DAY * 365.0 / dt))
    dt_days = dt / _SECS_PER_DAY

    def _diag_body(grid_info, state, carbon, doy, hour):
        forcing = make_synthetic_lmip_forcing(
            lat_rad, lon_rad, doy, hour, precip_rate=precip_rate)
        new_state, _resp, carbon_new = step_multilayer_land(
            state, forcing, config, U_MIN, dt,
            lat=lat_jnp, carbon_state=carbon, doy=doy,
            clm_ml_grid_info=grid_info,
            soil_frozen_fraction=soil_frozen_fraction)
        # The analytic SOM reset is built from THESE diagnostics, so the
        # protection must be applied on both sides or the reset would target an
        # unprotected equilibrium and undo the seed.
        diag = reconstruct_carbon_diagnostics(
            new_state, forcing, carbon, config, root_frac, config.theta_wp,
            config.theta_fc, config.beta_min, lat_jnp, doy, dt, spatial=False,
            soil_frozen_fraction=soil_frozen_fraction)
        return new_state, carbon_new, diag

    # CLM-ML needs a concrete GridInfo threaded into the jit (same warm-start
    # doctrine as the transient loop).  Normally the caller passes the one it
    # extracted from the transient, but a spin-up requested after ZERO transient
    # steps (e.g. --days 0) arrives with a cold canopy and grid_info=None: build
    # it here from one EAGER step (concrete doy/hour) so the jitted body below
    # never has to trace the non-traceable cold path.  Non-CLM-ML schemes just
    # jit straight away with grid_info=None.
    _needs_warm = (isinstance(config.surface_scheme, CLMMLCanopyConfig)
                   and clm_ml_grid_info is None)
    _jit_diag = None if _needs_warm else jax.jit(
        lambda st, cb, d, h: _diag_body(clm_ml_grid_info, st, cb, d, h))

    # Accumulate per-column (works for any ncol) annual fluxes [gC/m2/yr].  The
    # three ``som_*_loss`` fields are each SOM pool's total decomposition D_X,
    # the denominators of the forward-substitution cascade equilibrium.
    zeros = jnp.zeros_like(carbon_state.C_wood)
    acc = {k: zeros for k in ("a_wood", "wood_litter", "lit_to_som",
                              "som_active_loss", "som_slow_loss",
                              "som_passive_loss")}
    for s in range(steps_per_year):
        if _jit_diag is None:
            # First CLM-ML step: eager cold start with CONCRETE doy/hour, then
            # jit the rest closing over the extracted GridInfo.
            doy = float((start_doy + s * dt_days) % 365.0)
            hour = float((s * dt / 3600.0) % 24.0)
            state, carbon_state, diag = _diag_body(
                None, state, carbon_state, doy, hour)
            _gi = extract_clm_ml_grid_info(state.canopy_state)
            _jit_diag = jax.jit(lambda st, cb, d, h: _diag_body(_gi, st, cb, d, h))
        else:
            doy = jnp.asarray((start_doy + s * dt_days) % 365.0)
            hour = jnp.asarray((s * dt / 3600.0) % 24.0)
            state, carbon_state, diag = _jit_diag(state, carbon_state, doy, hour)
        for k in acc:
            acc[k] = acc[k] + getattr(diag, k) * dt_days

    fluxes = SlowPoolFluxes(
        a_wood=acc["a_wood"], wood_litter=acc["wood_litter"],
        lit_to_som=acc["lit_to_som"], som_active_loss=acc["som_active_loss"],
        som_slow_loss=acc["som_slow_loss"],
        som_passive_loss=acc["som_passive_loss"])
    carbon_eq = analytic_slow_pool_equilibrium(
        carbon_state, fluxes, config.carbon.cwd_humification_eff,
        config.carbon.f_active_to_slow, config.carbon.f_slow_to_passive)
    return state, carbon_eq


# ===========================================================================
# Main driver
# ===========================================================================

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline single-point multilayer land spin-up (LMIP)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", type=str, default=None,
                   help="YAML config file supplying argument defaults (keys are "
                        "argument dests; explicit CLI flags still override). "
                        "See config/lmip/*.yaml. (issue #691)")
    p.add_argument("--require-config", action="store_true",
                   help="Strict mode: fail unless a --config file is given, so "
                        "the run is fully specified by a committed config (no "
                        "hidden parser defaults). (issue #691)")
    p.add_argument("--params", type=str, default=None,
                   help="YAML calibration file of tuned parameters keyed by "
                        "param_collector qualified name 'scheme_key.field', "
                        "validated against each scheme's __param_spec__ bounds "
                        "and spliced into the nested land *Config NamedTuples "
                        "(soil thermal/hydraulics, carbon, stomata...). (#691)")
    p.add_argument("--precision", type=str, default="fp64",
                   # fp32 omitted: x64 is enabled before imports (canopy
                   # _LM_XSCALE and siblings freeze their dtype there), so a
                   # true all-fp32 land run needs those constants made
                   # policy-aware first — deferred. fp64/mixed both work.
                   choices=["fp64", "mixed"],
                   help="Precision mode: fp32 (all float32), fp64 (all "
                        "float64, the default — preserves prior behaviour), or "
                        "mixed (float32 storage/compute, float64 "
                        "accumulate/control). Applied before model build.")
    p.add_argument("--lat", type=float, default=None,
                   help="Latitude [deg] (required — via CLI or the --config file)")
    p.add_argument("--lon", type=float, default=0.0,
                   help="Longitude [deg] (used for local solar hour angle)")
    p.add_argument("--days", type=int, default=3650,
                   help="Total simulation length [days]")
    p.add_argument("--dt", type=float, default=1800.0,
                   help="Timestep [s]")
    p.add_argument("--soil-texture", default="loam",
                   choices=sorted(_SOIL_TEXTURE_PRESETS),
                   help="USDA soil texture class")
    p.add_argument("--veg-type", default="c3_grass",
                   choices=list(CLM5_PFT_NAMES),
                   help="CLM5 plant functional type")
    p.add_argument("--pft-params", choices=("calibrated", "raw"), default="calibrated",
                   help="per-PFT land parameters: 'calibrated' (default) = the 2026-07 "
                        "ERA5-tuned MULTILAYER defaults shared with AMIP/CMIP (albedo, "
                        "z0, root, water-stress + snow albedo); 'raw' = untuned CLM5 table")
    p.add_argument("--t-init", type=float, default=278.0,
                   help="Initial uniform soil temperature [K]. "
                        "Should be close to the local annual-mean atmospheric "
                        "temperature to avoid large initial flux transients. "
                        "For 45.5N use ~278 K; for tropics use ~290 K.")
    p.add_argument("--n-layers", type=int, default=10,
                   help="Number of soil layers")
    p.add_argument("--soil-depth", type=float, default=3.0,
                   help="Total soil depth [m]")
    p.add_argument("--soil-fill-depth-by", choices=VALID_FILL_DEPTH_BY, default="dz_top",
                   help="What --soil-depth solves: the top-layer thickness "
                        "(dz_top, default) or the layer growth factor.")
    p.add_argument("--freeze-thaw", action="store_true",
                   help="Enable soil-water freeze/thaw (apparent-heat-capacity "
                        "zero-curtain) in the soil thermal solver.")
    p.add_argument("--snow-scheme", choices=("bulk", "layered"), default="bulk",
                   help="Snowpack: bulk (one SWE reservoir) or layered (5-layer "
                        "pack solved implicitly with the soil column).")
    p.add_argument("--bulk-scheme", default="most",
                   choices=["constant", "most"],
                   help="Bulk flux scheme")
    p.add_argument("--land-surface-scheme", default="two_leaf",
                   choices=["simple_seb", "two_leaf", "clm_ml"],
                   dest="land_surface_scheme",
                   help="Surface energy-balance scheme. 'simple_seb' (default) = "
                        "bulk SEB with the beta_soil moisture path; 'two_leaf' = "
                        "DifferBESS two-leaf canopy; 'clm_ml' = the CLM-ML-JAX "
                        "multilayer canopy (needs the clm-ml-jax backend). "
                        "Matches run_amip's --land-surface-scheme.")
    p.add_argument("--clm-ml-pft", type=int, default=None,
                   dest="clm_ml_pft",
                   help="CLM PFT index (1-based, 0=bare) for --land-surface-scheme "
                        "clm_ml; controls Vcmax25, plant hydraulics and the PAD "
                        "shape. Default = CLMMLCanopyConfig.pft_clm (7, BDT).")
    p.add_argument("--clm-ml-turbulence-scheme", default=None,
                   choices=["rsl_bonan", "most"],
                   dest="clm_ml_turbulence_scheme",
                   help="Canopy-airspace turbulence for --land-surface-scheme "
                        "clm_ml. Default = CLMMLCanopyConfig.turbulence_scheme.")
    p.add_argument("--clm-ml-dtime-target", type=float, default=None,
                   dest="clm_ml_dtime_target",
                   help="Target CLM-ML canopy sub-step [s] (default 300 s, the "
                        "upstream design value). num_ml_steps is derived from it, "
                        "so the canopy air budget stays at its design sub-step "
                        "whatever host --dt is used.")
    p.add_argument("--clm-ml-stomatal-model", default=None,
                   choices=["medlyn", "ball_berry", "wue", "leuning"],
                   dest="clm_ml_stomatal_model",
                   help="CLM-ML leaf stomatal-conductance model for "
                        "--land-surface-scheme clm_ml. Unset keeps the "
                        "CLMMLCanopyConfig default (wue).")
    p.add_argument("--stomata-enabled", action="store_true",
                   dest="stomata_enabled",
                   help="simple_seb only: enable the big-leaf coupled "
                        "Farquhar stomatal beta (StomataConfig.enabled). "
                        "Refused with two_leaf/clm_ml, whose canopies carry "
                        "their own stomata (enabling both would down-regulate "
                        "the same conductance twice).")
    p.add_argument("--stomata-model", default=None,
                   choices=["ball_berry", "medlyn", "leuning"],
                   dest="stomata_model",
                   help="Big-leaf (simple_seb) stomatal conductance model "
                        "(StomataConfig.stomata_model). Unset keeps the "
                        "config default (ball_berry). The Jarvis fallback is "
                        "selected structurally (stomata enabled + carbon "
                        "scheme none), not by name.")
    p.add_argument("--canopy-stomatal-model", default=None,
                   choices=["ball_berry", "medlyn", "leuning"],
                   dest="canopy_stomatal_model",
                   help="Two-leaf stomatal conductance model. Unset keeps the "
                        "CanopyConfig default (ball_berry). Required as "
                        "'medlyn' when --canopy-g1-source p_model.")
    p.add_argument("--canopy-capacity-scheme", default="prescribed",
                   choices=["prescribed", "p_model"],
                   dest="canopy_capacity_scheme",
                   help="Source of the two-leaf C3 leaf capacities: "
                        "'prescribed' (default, PFT tables) or 'p_model' "
                        "(acclimated optimality Vcmax25 + Jmax25/Vcmax25 for "
                        "C3 and the rpmodel-c4 optimum for C4 columns).")
    p.add_argument("--canopy-vcmax-profile", default="kn",
                   choices=["kn", "coordination"],
                   dest="canopy_vcmax_profile",
                   help="Two-leaf canopy Vcmax25 depth profile: 'kn' "
                        "(default, exponential nitrogen profile) or "
                        "'coordination' (profile follows a tunable fraction "
                        "of the diffuse-PAR light envelope; "
                        "land.two_leaf_canopy.vcmax_light_frac via --params).")
    p.add_argument("--canopy-g1-source", default="table",
                   choices=["table", "p_model"],
                   dest="canopy_g1_source",
                   help="Source of the Medlyn slope g1: 'table' (default, "
                        "per-PFT) or 'p_model' (least-cost xi; requires "
                        "--canopy-stomatal-model medlyn). Two-leaf only.")
    p.add_argument("--transpiration-stress", default="beta_theta",
                   choices=["beta_theta", "phydro"],
                   dest="transpiration_stress",
                   help="Water-stress source for transpiration/photosynthesis: "
                        "'beta_theta' (default, empirical root-zone theta "
                        "multiplier) or 'phydro' (Joshi-2022 profit optimum "
                        "on the SPA plant-hydraulics supply; REPLACES the "
                        "multiplier; needs a p_model switch and a "
                        "two_leaf/simple_seb scheme).")
    p.add_argument("--pmodel-cold-restart", action="store_true",
                   dest="pmodel_cold_restart",
                   help="Allow resuming a P-model run from a restart that has "
                        "no P-model acclimation state (an archive written "
                        "before the switches were on). The acclimation "
                        "restarts from the configured cold-start values - an "
                        "explicit, recorded reset. Without this flag such a "
                        "resume is refused.")
    p.add_argument("--land-canopy-solve-group", type=int, default=0,
                   dest="land_canopy_solve_group",
                   help="Two-leaf canopy: columns per batch of the Newton solve, "
                        "0 = one batch per GPU (the AMIP production value). "
                        "Read only with --land-surface-scheme two_leaf.")
    p.add_argument("--land-canopy-implicit-ground-flux",
                   action=argparse.BooleanOptionalAction, default=None,
                   dest="land_canopy_implicit_ground_flux",
                   help="Two-leaf canopy: semi-implicit ground heat flux (CLM5 "
                        "eqs. 2.5.123-2.5.124, 2.6.15). Default: the CanopyConfig "
                        "value (on). Read only with --land-surface-scheme two_leaf.")
    p.add_argument("--land-canopy-fallback-from-last-iterate",
                   action=argparse.BooleanOptionalAction, default=None,
                   dest="land_canopy_fallback_from_last_iterate",
                   help="Two-leaf canopy: a column stopped at the iteration cap "
                        "keeps its last admissible iterate (CLM5 2.5.3.2). Default: "
                        "the CanopyConfig value (on). Read only with "
                        "--land-surface-scheme two_leaf.")
    p.add_argument("--land-canopy-sw-scheme", choices=("ryu", "two_stream"), default="ryu",
                   dest="land_canopy_sw_scheme",
                   help="Two-leaf canopy shortwave partition: ryu (default, Ryu 2011 "
                        "closed forms) or two_stream (Sellers two-stream, CLM5 per-PFT "
                        "leaf optics; needs per-column leaf optics, which only the "
                        "EC-site driver builds today). Read only with "
                        "--land-surface-scheme two_leaf.")
    p.add_argument("--output", default="lmip_output",
                   help="Output directory")
    p.add_argument("--checkpoint-days", type=int, default=100,
                   help="Save restart every N days")
    p.add_argument("--max-wallclock-seconds", type=float, default=0.0,
                   help="Wallclock budget [s] for clean checkpoint+exit")
    p.add_argument("--restart-buffer-seconds", type=float, default=600.0,
                   help="Wallclock buffer [s] reserved for restart writes")
    p.add_argument("--seed", type=int, default=0,
                   help="Master RNG seed for reproducibility metadata")
    p.add_argument("--diag-interval", type=int, default=1,
                   help="Save diagnostics every N days")
    p.add_argument("--start-day", type=float, default=0.0,
                   help="Starting day of year for seasonal forcing [0, 365)")
    p.add_argument("--restart-from", default=None,
                   help="Path to .npz restart file to resume from")
    p.add_argument("--precip-rate", type=float, default=2e-5,
                   help="Constant precipitation rate [kg/m2/s]")
    p.add_argument("--cd-land", type=float, default=None,
                   help="Land drag coefficient for the constant bulk scheme")
    p.add_argument("--ch-land", type=float, default=None,
                   help="Land heat transfer coefficient")
    p.add_argument("--z0-land", type=float, default=None,
                   help="Override PFT roughness length [m]")
    p.add_argument("--beta-min", type=float, default=None,
                   help="Minimum soil moisture availability")
    p.add_argument("--carbon-scheme", default="none",
                   choices=_VALID_CARBON_SCHEMES,
                   help="Land carbon cycle scheme")
    p.add_argument("--carbon-ic", dest="carbon_ic", type=str, default="",
                   help="Initialise the carbon pools from a GLOBAL carbon "
                        "finidat (global_carbon_ic.npz from "
                        "scripts/data/build_global_carbon_ic.py, or the prebuilt "
                        "land-carbon-ic-v1 release) instead of cold-starting "
                        "them, so the run starts near a spun-up state rather "
                        "than centuries away from one.  The nearest LAND cell to "
                        "--lat/--lon is used: the pools are per-area densities "
                        "[gC/m2], so no regridding is involved.  This is a "
                        "nearest-cell initialisation, NOT an equilibrium of this "
                        "site -- the cell is a PFT mixture under its own "
                        "grid-mean climate, so expect some drift (mismatches are "
                        "warned about at startup).  Requires --carbon-scheme "
                        "differland; ignored when resuming from a --restart-from "
                        "that already carries carbon pools.  See "
                        "docs/land/global_carbon_ic_spinup.md.")
    p.add_argument("--carbon-woody",
                   action=argparse.BooleanOptionalAction,
                   default=CarbonConfig().woody,
                   help="Woody PFT (allocate structural C to wood). Use "
                        "--no-carbon-woody for herbaceous PFTs (grass/crop): "
                        "the wood fraction is invested in roots instead.")
    p.add_argument("--cwd-humification-eff", type=float,
                   default=CarbonConfig().cwd_humification_eff,
                   help="Fraction of coarse-woody-debris turnover that "
                        "humifies to stable SOM (the rest respires).")
    p.add_argument("--carbon-q10-het", type=float,
                   default=CarbonConfig().Q10_het_exp,
                   help="Soil heterotrophic-decomposition temperature "
                        "sensitivity exp(Q10_het_exp*(T-T_ref)); higher = "
                        "faster warm-soil SOM turnover (Q10~2.5 at 0.09).")
    # --- High-latitude productivity rescue (opt-in; carbon_cycle gates) ---
    p.add_argument("--nsc-gated-respiration",
                   action=argparse.BooleanOptionalAction,
                   default=CarbonConfig().nsc_gated_respiration,
                   help="Throttle maintenance respiration as the labile reserve "
                        "depletes (Atkin & Tjoelker 2003), breaking the boreal/"
                        "tundra death spiral. Default off (byte-identical).")
    p.add_argument("--nsc-reserve-days", type=float,
                   default=CarbonConfig().nsc_reserve_days,
                   help="NSC gate: days of maintenance-respiration demand the "
                        "labile reserve must cover before R_maint throttles "
                        "(selective; a healthy tree's inert wood does not trigger it).")
    p.add_argument("--r-maint-floor-frac", type=float,
                   default=CarbonConfig().r_maint_floor_frac,
                   help="Basal fraction of R_maint retained at full NSC "
                        "depletion (the f_nsc floor).")
    p.add_argument("--leaf-c-resorption-frac", type=float,
                   default=CarbonConfig().leaf_c_resorption_frac,
                   help="Fraction of shed foliage carbon resorbed into the "
                        "labile reserve (C_fol->C_lab) at leaf-fall instead of "
                        "lost to litter (deciduous leaf-C recovery; refills the "
                        "reserve whose depletion drives the cold leaf-out lock). "
                        "Default 0 (off).")
    p.add_argument("--cold-deciduous-dormancy",
                   action=argparse.BooleanOptionalAction,
                   default=CarbonConfig().cold_deciduous_dormancy,
                   help="Enable cold-deciduous freeze dormancy: zero foliar GPP "
                        "and foliar R_maint below the freeze threshold for "
                        "cold-deciduous PFTs (larch leaf-drop). Default off.")
    p.add_argument("--cold-deciduous",
                   action=argparse.BooleanOptionalAction,
                   default=CarbonConfig().cold_deciduous,
                   help="Mark this column's PFT as cold-deciduous (the per-PFT "
                        "trait the dormancy gate scopes on; set automatically "
                        "from is_cold_deciduous in the global-IC build).")
    p.add_argument("--freeze-dormancy-threshold-k", type=float,
                   default=CarbonConfig().freeze_dormancy_threshold_K,
                   help="Air temperature [K] below which a cold-deciduous PFT "
                        "enters winter dormancy (~0 degC).")
    p.add_argument("--carbon-spinup", default="none",
                   choices=("none", "semi_analytic"),
                   help="Soil-carbon spin-up mode after the transient run. "
                        "semi_analytic: solve the linear slow-pool (wood/SOM) "
                        "steady state analytically (Xia et al. 2012) instead of "
                        "the millennia a ~270-yr pool would need by brute force.")
    p.add_argument("--snow-albedo-feedback",
                   action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Enable/disable snow albedo feedback")
    p.add_argument("--elev-bands", action="store_true",
                   help="Sub-grid elevation-band snow (banded precip phase / melt / "
                        "perennial-snow cap): keeps bright snow on cold high fractions "
                        "of a coarse cell.  Set --elev-std-m for the column's sub-grid "
                        "relief.")
    p.add_argument("--elev-std-m", type=float, default=0.0,
                   help="Sub-grid elevation std [m] for the column when --elev-bands "
                        "(0 = flat = no-op).")
    # Two-pass parse so a --config file supplies defaults that explicit CLI
    # flags still override (precedence: CLI > config file > parser default).
    # Shared loader (single source of truth) — same mechanism as run_amip /
    # run_coupled (issue #691).
    pre, _ = p.parse_known_args(argv)
    if pre.config is not None:
        from legoesm.driver.run_config_yaml import load_yaml_config
        p.set_defaults(**load_yaml_config(
            pre.config, p,
            example_keys="'lat', 'lon', 'days', 'dt', 'soil_texture', "
                         "'veg_type', 'carbon_scheme'"))
    args = p.parse_args(argv)
    if getattr(args, "require_config", False):
        from legoesm.driver.run_config_yaml import require_config
        require_config(args.config, driver="run_lmip")
    # --lat is mandatory but may come from CLI or the config file (so it can be
    # config-driven); enforce it after both sources are merged.
    if args.lat is None:
        raise SystemExit(
            "run_lmip: --lat is required (pass --lat or set 'lat:' in --config)."
        )
    return args


def main() -> None:
    args = _parse_args()

    # Apply the precision policy BEFORE any model state is built (enables JAX
    # x64 for the fp64/mixed roles).
    from legoesm.runtime.precision import apply_precision
    apply_precision(args.precision)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Latitude/longitude in radians ---
    lat_rad = float(args.lat * jnp.pi / 180.0)
    lon_rad = float(args.lon * jnp.pi / 180.0)
    lat_jnp = jnp.asarray([lat_rad])   # shape (1,) for snow_albedo_feedback

    run_config = build_config_from_args(args)
    # Apply the --params calibration layer (tuned scheme parameters) into the
    # built config's nested land *Config NamedTuples (issue #691).
    if getattr(args, "params", None):
        from legoesm.driver.run_config_yaml import (
            apply_params_to_config,
            load_params_config,
        )
        _params = load_params_config(args.params)
        run_config = apply_params_to_config(
            run_config, _params, driver="run_lmip")
    config = run_config.land

    # Run manifest (failed write aborts the run).  Forcing is synthetic, so the
    # resolved land config + every CLI control define the experiment.
    from legoesm.driver.restart import (
        collective_version_drift_gate,
        dataset_provenance_entry,
        record_final_state_digest,
        restart_version_drift,
        write_run_manifest_on_root,
    )
    # Continuing from a restart needs the code that wrote it (its manifest
    # sits beside it).  Checked BEFORE this run writes its own manifest, which
    # would otherwise sit beside a restart copied into a fresh directory.
    if args.restart_from is not None:
        _restart = Path(args.restart_from)
        collective_version_drift_gate(
            lambda: restart_version_drift(_restart, [_restart.parent]),
            f"restart {_restart}")
    manifest_path = write_run_manifest_on_root(
        out_dir,
        {"runner": "run_lmip", "run_config": run_config._asdict(),
         "cli_args": vars(args)},
        config_kind="land",
        runner_tag="run_lmip",
        rng_seeds={"master": int(run_config.seed)},
        params_applied=_params if getattr(args, "params", None) else None,
        dataset_provenance=[
            dataset_provenance_entry(pth, dataset_id=did)
            for did, pth in (("restart_from", args.restart_from),
                             ("carbon_ic", getattr(args, "carbon_ic", "")))
            if pth
        ],
    )

    dt = args.dt
    n_total_steps = int(args.days * _SECS_PER_DAY / dt)
    steps_per_day = int(_SECS_PER_DAY / dt)
    # steps_per_day must divide evenly for clean daily accumulation
    if steps_per_day * args.days < n_total_steps:
        n_total_steps = steps_per_day * args.days

    # --- Initialise state ---
    # Per-cell permafrost/anaerobic SOM protection.  None = unprotected (the
    # historical behaviour, bit-identical); a --carbon-ic seed sets it below to
    # the SAME phi the spin-up used, so the seeded high-latitude SOC is held by
    # the same protection that produced it instead of decaying away.
    carbon_phi = None
    if args.restart_from is not None:
        print(f"Loading restart from {args.restart_from}")
        state, carbon_state, start_step, start_day_abs, carbon_phi = _load_restart(
            Path(args.restart_from), config,
            allow_pmodel_cold_start=getattr(args, "pmodel_cold_restart", False),
        )
        print(f"  Resumed at step {start_step}, day {start_day_abs:.2f}")
        # The LMIP restart format persists only soil/snow/carbon, not the CLM-ML
        # canopy's prognostic sub-state (leaf/air temperatures, the 10-day t_a10
        # running mean).  Resuming clm_ml therefore COLD-starts the canopy: the
        # run continues correctly (the first resumed step rebuilds the vertical
        # structure) but the canopy's minutes-to-days memory is lost, so the
        # first ~10 days after a restart differ from an uninterrupted run.  Warn
        # rather than silently diverge.  (Full canopy_state serialization is a
        # separate task — the transient soil spin-up is unaffected beyond ~10 d.)
        if isinstance(config.surface_scheme, CLMMLCanopyConfig):
            print("  WARNING: clm_ml canopy sub-state (leaf/air T, t_a10) is not "
                  "in the restart; the canopy cold-starts and the first ~10 days "
                  "differ from an uninterrupted run.", file=sys.stderr)
    else:
        state = init_multilayer_land_state(1, config, T_init=args.t_init)
        carbon_state = (
            init_carbon_state((1,), config.carbon)
            if config.carbon.scheme == "differland"
            else None
        )
        # --- optional: start AT the spun-up equilibrium instead of cold ---------
        # Only on a cold start; a --restart-from that carries carbon pools has
        # already set carbon_state above and must not be overwritten.
        carbon_ic = getattr(args, "carbon_ic", "")
        if carbon_ic:
            if config.carbon.scheme != "differland":
                raise SystemExit(
                    f"--carbon-ic {carbon_ic!r} needs --carbon-scheme differland "
                    f"(got {config.carbon.scheme!r}); there are no carbon pools "
                    "to seed otherwise.")
            from legoesm.land.carbon.global_init import (
                load_finidat_carbon_ic_at_point)
            carbon_state, carbon_phi, _match = load_finidat_carbon_ic_at_point(
                carbon_ic, args.lat, args.lon)
            print(f"  carbon IC: seeded from {carbon_ic} cell {_match.index} "
                  f"({_match.lat_deg:.3f}, {_match.lon_deg:.3f}), "
                  f"{_match.distance_deg:.3f} deg from the site"
                  + ("" if carbon_phi is None
                     else f", permafrost phi={float(carbon_phi[0]):.3f}"))
            # This is a nearest-cell INITIALISATION, not an equilibrium of this
            # site: report every way the seed's provenance differs from the run
            # so the mismatch is visible rather than implied away.
            if ((_match.n_layers is not None and _match.n_layers != args.n_layers)
                    or (_match.soil_depth_m is not None
                        and abs(_match.soil_depth_m - args.soil_depth) > 1e-6)):
                print(
                    f"  WARNING: the carbon IC was spun up on "
                    f"{_match.n_layers} layers / {_match.soil_depth_m} m but this "
                    f"run uses {args.n_layers} / {args.soil_depth} m; the pools "
                    "load (they are per-area stocks) but they equilibrated under "
                    "a different soil column.", file=sys.stderr)
            # A finidat cell is a cover-weighted PFT MIXTURE; this run is one
            # veg_type.  Even when they agree by name the seed carries the
            # mixture's equilibrium, so print the cover fraction either way.
            if _match.dominant_pft is not None:
                if _match.dominant_pft != args.veg_type:
                    print(
                        f"  WARNING: the seeded cell's dominant cover is "
                        f"{_match.dominant_pft!r}"
                        + ("" if _match.dominant_pft_weight is None
                           else f" ({_match.dominant_pft_weight:.0%} of the cell)")
                        + f" but this run is {args.veg_type!r}; the pools "
                        "equilibrated under different vegetation and will drift "
                        "toward this site's own equilibrium.", file=sys.stderr)
                elif _match.dominant_pft_weight is not None:
                    print(f"  cell cover: {_match.dominant_pft} "
                          f"{_match.dominant_pft_weight:.0%} (the rest of the "
                          "cell is other PFTs, whose equilibria are mixed into "
                          "the seed)")
        start_step = 0
        start_day_abs = 0.0

    # --- JIT-compile step function ---
    # Config, lat, dt captured in closure (compile-time constants per CLAUDE.md).
    # doy is a traced argument (changes every step → prevents recompile).
    def _make_step(grid_info):
        @jax.jit
        def _s(state, carbon_state, forcing, doy):
            return step_multilayer_land(
                state, forcing, config, U_MIN, dt,
                lat=lat_jnp, carbon_state=carbon_state, doy=doy,
                clm_ml_grid_info=grid_info,
                soil_frozen_fraction=carbon_phi,
            )
        return _s

    # The CLM-ML multilayer canopy cannot trace its FIRST (cold) step: that step
    # builds the canopy vertical structure host-side (ncan/ntop/nbot) and the
    # traceable path needs those as concrete ints.  So run one EAGER step, read
    # the structure out of the resulting canopy_state, then jit with that
    # GridInfo CLOSED OVER — passing it as a jit ARG would trace the ints away.
    # Every other scheme jits straight away.  A restart whose canopy_state is
    # cold takes the same one-off eager step.
    _needs_warm_start = isinstance(config.surface_scheme, CLMMLCanopyConfig) and (
        state.canopy_state is None or state.canopy_state.mlcanopy is None)
    _jitted = {"fn": None if _needs_warm_start else _make_step(None),
               "grid_info": None}

    def _step(state, carbon_state, forcing, doy):
        if _jitted["fn"] is None:
            # CLM-ML cold start: eager, and with a CONCRETE doy (the non-traceable
            # path writes the CLM time manager from round(doy * 86400 / dt)).
            out = step_multilayer_land(
                state, forcing, config, U_MIN, dt,
                lat=lat_jnp, carbon_state=carbon_state, doy=float(doy),
                soil_frozen_fraction=carbon_phi,
            )
            _jitted["grid_info"] = extract_clm_ml_grid_info(out[0].canopy_state)
            _jitted["fn"] = _make_step(_jitted["grid_info"])
            return out
        return _jitted["fn"](state, carbon_state, forcing, doy)

    # --- Diagnostic accumulators (daily means) ---
    T_soil_acc = np.zeros(args.n_layers, dtype=np.float64)
    theta_soil_acc = np.zeros(args.n_layers, dtype=np.float64)
    psi_soil_acc = np.zeros(args.n_layers, dtype=np.float64)
    snow_depth_acc = 0.0
    shflx_acc = 0.0
    lhflx_acc = 0.0
    runoff_sfc_acc = 0.0
    runoff_sub_acc = 0.0
    acc_count = 0

    # Buffered daily diagnostics between checkpoint flushes
    diag_days: list[float] = []
    diag_T_soil: list[np.ndarray] = []
    diag_theta_soil: list[np.ndarray] = []
    diag_psi_soil: list[np.ndarray] = []
    diag_snow_depth: list[float] = []
    diag_shflx: list[float] = []
    diag_lhflx: list[float] = []
    diag_runoff_sfc: list[float] = []
    diag_runoff_sub: list[float] = []

    nc_path = out_dir / "land_spinup.nc"
    nc_attrs = {
        "lat": args.lat,
        "lon": args.lon,
        "soil_texture": args.soil_texture,
        "veg_type": args.veg_type,
        "dt_s": dt,
        "start_day": args.start_day,
        "n_layers": args.n_layers,
        "soil_depth_m": args.soil_depth,
    }

    t_wall_start = time.time()
    status = "PASS"
    error_msg = ""

    def _flush_buffered_diagnostics() -> None:
        if len(diag_days) == 0:
            return
        _append_netcdf(
            nc_path,
            days=np.array(diag_days),
            T_soil=np.stack(diag_T_soil),
            theta_soil=np.stack(diag_theta_soil),
            psi_soil=np.stack(diag_psi_soil),
            snow_depth=np.array(diag_snow_depth),
            shflx=np.array(diag_shflx),
            lhflx=np.array(diag_lhflx),
            runoff_surface=np.array(diag_runoff_sfc),
            runoff_subsurface=np.array(diag_runoff_sub),
            attrs=nc_attrs,
        )
        diag_days.clear()
        diag_T_soil.clear()
        diag_theta_soil.clear()
        diag_psi_soil.clear()
        diag_snow_depth.clear()
        diag_shflx.clear()
        diag_lhflx.clear()
        diag_runoff_sfc.clear()
        diag_runoff_sub.clear()

    try:
        for global_step in range(start_step, start_step + n_total_steps):
            step_in_run = global_step - start_step
            # Absolute simulation time from t=0 of this run segment
            t_sim = start_day_abs * _SECS_PER_DAY + step_in_run * dt

            # Day of year (seasonal cycle wraps every 365 days)
            doy = (args.start_day + t_sim / _SECS_PER_DAY) % 365.0
            hour = (t_sim / 3600.0) % 24.0

            forcing = make_synthetic_lmip_forcing(
                lat_rad, lon_rad, doy, hour,
                precip_rate=args.precip_rate,
            )

            state, response, carbon_state = _step(
                state, carbon_state, forcing, jnp.asarray(doy)
            )

            # Accumulate
            T_soil_acc += np.asarray(state.T_soil[0])
            theta_soil_acc += np.asarray(state.theta_soil[0])
            psi_soil_acc += np.asarray(state.psi_soil[0])
            snow_depth_acc += float(np.asarray(state.snow_depth[0]))
            shflx_acc += float(np.asarray(response.shflx[0]))
            lhflx_acc += float(np.asarray(response.lhflx[0]))
            runoff_sfc_acc += float(np.asarray(state.runoff_surface[0]))
            runoff_sub_acc += float(np.asarray(state.runoff_subsurface[0]))
            acc_count += 1

            # End of day: store daily mean if within diag_interval cadence
            is_end_of_day = (step_in_run + 1) % steps_per_day == 0
            if is_end_of_day:
                day_idx = (step_in_run + 1) // steps_per_day  # 1-based day number
                abs_day = start_day_abs + day_idx

                if day_idx % args.diag_interval == 0:
                    n = acc_count
                    diag_days.append(abs_day)
                    diag_T_soil.append(T_soil_acc / n)
                    diag_theta_soil.append(theta_soil_acc / n)
                    diag_psi_soil.append(psi_soil_acc / n)
                    diag_snow_depth.append(snow_depth_acc / n)
                    diag_shflx.append(shflx_acc / n)
                    diag_lhflx.append(lhflx_acc / n)
                    diag_runoff_sfc.append(runoff_sfc_acc / n)
                    diag_runoff_sub.append(runoff_sub_acc / n)

                # Reset accumulators
                T_soil_acc[:] = 0.0
                theta_soil_acc[:] = 0.0
                psi_soil_acc[:] = 0.0
                snow_depth_acc = 0.0
                shflx_acc = 0.0
                lhflx_acc = 0.0
                runoff_sfc_acc = 0.0
                runoff_sub_acc = 0.0
                acc_count = 0

                # Checkpoint: flush diagnostics + save restart
                if day_idx % args.checkpoint_days == 0:
                    _flush_buffered_diagnostics()

                    restart_path = out_dir / f"restart_day{int(abs_day):06d}.npz"
                    _save_restart(
                        restart_path, global_step + 1, abs_day, state,
                        carbon_state, soil_frozen_fraction=carbon_phi,
                    )
                    elapsed = time.time() - t_wall_start
                    print(
                        f"  day {abs_day:7.1f} / {args.days:d}  "
                        f"T_sfc={float(np.asarray(state.T_soil[0, 0])):.2f} K  "
                        f"theta={float(np.asarray(state.theta_soil[0, 0])):.3f}  "
                        f"snow={float(np.asarray(state.snow_depth[0])):.3f} kg/m2  "
                        f"wall={elapsed:.0f}s",
                        flush=True,
                    )

                if _wallclock_exhausted(
                    time.time() - t_wall_start,
                    run_config.max_wallclock_seconds,
                    run_config.restart_buffer_seconds,
                ):
                    _flush_buffered_diagnostics()
                    restart_path = out_dir / f"restart_day{int(abs_day):06d}.npz"
                    _save_restart(
                        restart_path, global_step + 1, abs_day, state,
                        carbon_state, soil_frozen_fraction=carbon_phi,
                    )
                    print(
                        f"  Wallclock budget "
                        f"{run_config.max_wallclock_seconds:.0f}s nearly "
                        f"reached at day {abs_day:.2f}; restart saved: "
                        f"{restart_path.name}.",
                        flush=True,
                    )
                    sys.exit(0)

        # --- Flush remaining diagnostics ---
        _flush_buffered_diagnostics()

        # --- Validation: check for NaN in final state ---
        final_T = np.asarray(state.T_soil)
        final_theta = np.asarray(state.theta_soil)
        if np.any(np.isnan(final_T)):
            status = "FAIL"
            error_msg = "NaN in final T_soil"
        elif np.any(np.isnan(final_theta)):
            status = "FAIL"
            error_msg = "NaN in final theta_soil"
        elif np.any(final_T < 150.0) or np.any(final_T > 380.0):
            status = "FAIL"
            error_msg = f"T_soil out of physical range: [{final_T.min():.1f}, {final_T.max():.1f}] K"
        elif np.any(final_theta < 0.0):
            status = "FAIL"
            error_msg = f"theta_soil negative: min={final_theta.min():.4f}"

    except Exception:  # noqa: BLE001
        status = "FAIL"
        error_msg = traceback.format_exc()
        print(f"\nERROR:\n{error_msg}", file=sys.stderr)

    # --- Semi-analytic soil-carbon equilibrium (standard spin-up practice) ---
    if (status == "PASS" and args.carbon_spinup == "semi_analytic"
            and config.carbon.scheme == "differland" and carbon_state is not None):
        c_wood0 = float(np.asarray(carbon_state.C_wood).reshape(-1)[0])
        c_som0 = float(np.asarray(som_total(carbon_state)).reshape(-1)[0])
        # Diagnostic year must be in seasonal phase with the state, i.e. start
        # on the day-of-year the transient ended (state advances through the
        # diagnostic year, so the returned state is saved with the reset carbon).
        _final_doy = (args.start_day + args.days) % 365.0
        state, carbon_state = semi_analytic_carbon_spinup(
            state, carbon_state, config, lat_rad, lon_rad, lat_jnp, dt,
            _final_doy, args.precip_rate,
            clm_ml_grid_info=_jitted["grid_info"],
            soil_frozen_fraction=carbon_phi)
        c_wood1 = float(np.asarray(carbon_state.C_wood).reshape(-1)[0])
        c_som1 = float(np.asarray(som_total(carbon_state)).reshape(-1)[0])
        print(f"[semi-analytic spin-up] C_wood {c_wood0:.0f}->{c_wood1:.0f}, "
              f"C_som {c_som0:.0f}->{c_som1:.0f} gC/m2 (analytic slow-pool "
              f"equilibrium; Xia et al. 2012)", flush=True)

    # --- Save final restart ---
    final_restart = out_dir / "restart_final.npz"
    _save_restart(final_restart, start_step + n_total_steps,
                  start_day_abs + args.days, state, carbon_state,
                  soil_frozen_fraction=carbon_phi)
    if status == "PASS":
        record_final_state_digest(manifest_path, state, carbon_state)

    # --- Summary JSON ---
    wall_time = time.time() - t_wall_start
    final_T_arr = np.asarray(state.T_soil)
    final_theta_arr = np.asarray(state.theta_soil)
    summary = {
        "status": status,
        "error": error_msg,
        "wall_time_s": round(wall_time, 1),
        "lat": args.lat,
        "lon": args.lon,
        "days": args.days,
        "dt_s": dt,
        "soil_texture": args.soil_texture,
        "veg_type": args.veg_type,
        "n_layers": args.n_layers,
        "soil_depth_m": args.soil_depth,
        "bulk_scheme": args.bulk_scheme,
        # Record the surface scheme next to every number: a flux from clm_ml is
        # not comparable to one from two_leaf without it.
        "land_surface_scheme": args.land_surface_scheme,
        "seed": run_config.seed,
        "Cd_land": config.Cd_land,
        "Ch_land": config.Ch_land,
        "z0_land": config.z0_land,
        "beta_min": config.beta_min,
        "snow_albedo_feedback": config.snow_albedo_feedback,
        "carbon_scheme": config.carbon.scheme,
        "t_init_K": args.t_init,
        "start_day": args.start_day,
        "final_T_soil_K": final_T_arr[0].tolist(),
        "final_theta_soil": final_theta_arr[0].tolist(),
        "final_snow_depth_kg_m2": float(np.asarray(state.snow_depth[0])),
        "output_nc": str(nc_path),
        "final_restart": str(final_restart),
    }
    json_path = out_dir / "results.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nStatus : {status}")
    if error_msg:
        print(f"Error  : {error_msg}")
    print(f"Runtime: {wall_time:.1f} s")
    print(f"Output : {out_dir}/")
    print(f"  land_spinup.nc  — daily diagnostics")
    print(f"  results.json    — run summary")
    print(f"  restart_final.npz")

    if status == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
