"""AMIP experiment configuration and restart I/O.

Provides:
- AMIPExperimentConfig: serializable experiment configuration
- save_checkpoint / load_checkpoint: restart I/O for long integrations
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics._warm_rain import (
    SEGMENT_SAT_ADJUST_RH_WIDTH)


class AMIPExperimentConfig(NamedTuple):
    """Complete AMIP experiment configuration.

    Serializable to JSON for reproducibility. All fields have defaults
    so a minimal config only needs forcing_path.
    """
    # Grid
    resolution: int = 16
    nlev: int = 40
    dt: float = 600.0

    # Vertical coordinate
    vertical_coord: str = "hybrid"  # "sigma" or "hybrid"
    p_top_Pa: float = 200.0  # model top pressure [Pa] (hybrid only)
    stretching: float = 2.0  # sinh stretching for BL resolution (hybrid only)
    # sigma-only tropopause layer redistribution (1.0 = uniform).  Carried
    # here so the ExperimentConfig <-> AMIP round trip at the checkpoint /
    # legacy-factory boundary cannot silently launder a refined grid back to
    # uniform — the profiles would be reinterpreted on the wrong levels.
    tropopause_refine: float = 1.0

    # Integration
    start_day: float = 0.0
    days: int = 200
    diag_days: float = 5.0
    checkpoint_days: int = 0  # 0 = no checkpointing

    # Forcing
    dataset: str = "cobe"
    forcing_path: str = ""
    sic_path: str = ""
    sst_var: str = ""     # empty = use preset
    sic_var: str = ""
    time_var: str = ""
    lat_var: str = ""
    lon_var: str = ""
    sst_offset: float = 0.0  # only used if sst_var is set (custom)
    sic_scale: float = 1.0

    # Atmosphere
    hyperdiff_scale: float = 5e16
    T_init: float = 280.0
    rh_init: float = 0.6

    # Radiation
    radiation: str = "gray"  # "gray" or "rrtmg"
    rad_update_steps: int = 1  # recompute radiation every N steps (1 = every step)
    physics_update_steps: int = 1  # run the whole physics every N steps, hold its tendencies between (MPAS)
    diurnal_cycle: bool = False  # use instantaneous solar zenith angle
    solar_source: str = "constant"  # "constant", "file", or "spectral_file"
    solar_file: str = ""
    solar_tsi_var: str = "tsi"  # NetCDF var for total solar irradiance in solar_file
    solar_spectral_var: str = "solar_fraction_by_gpt"
    # Band ordering of a per-band (14-band) solar file (issue #322):
    # "auto" rotates to RRTMGP order only for the unambiguous MPI-M
    # CMIP6 signature (SSI_frac / swflux_14band) and leaves generic
    # files untouched; "rrtmg_sw" always rotates; "as_is" never does.
    solar_spectral_band_order: str = "auto"

    # Physics — gray radiation
    tau_equator: float = 7.2
    tau_pole: float = 1.8
    S_0: float = constants.S_0
    sbm_tau_c: float = 7200.0
    sbm_RH_ref: float = 0.7
    sbm_cape_threshold: float = 70.0
    # Bechtold convection knobs (to_amip_config round-trip; bechtold_cape_threshold
    # predates this and was never mirrored here — #821 — so the round-trip
    # crashed; add both).
    bechtold_cape_threshold: float = 70.0
    bechtold_conv_top_pa: float = 15000.0
    # Convection scalars that the round-trip used to DROP (found by codex
    # 2026-08-13): a run that set any of these from --params got the
    # default back after a legacy-format restart, silently, mid-run.
    # test_amip_round_trip_keeps_every_convection_scalar now fails if a
    # new one is added here without being mirrored.
    bechtold_epsilon_deep: float = 1.75e-3
    bechtold_delta_deep: float = 0.75e-4
    bechtold_capdcycl_land_tau_scale: float = 1.0
    bechtold_subcloud_evap_scale: float = 1.0
    bechtold_rhebc_land: float = 0.75
    bechtold_rhebc_land_deep: float = 0.70
    bechtold_rprcon: float = 1.4e-3
    bechtold_dnoprc: float = 3.0e-4
    bechtold_downdraft_entrain_rate: float = 3.0e-4
    bechtold_downdraft_detrain_scale_m: float = 700.0
    bechtold_downdraft_transport: bool = False
    bechtold_subsidence_solve: str = "implicit_flux"
    convective_cloud: bool = False
    # Bechtold convective-downdraft strength (marine humid-BL evaporation lever).
    bechtold_downdraft_evap: float = 0.05
    bechtold_downdraft_alpha: float = 0.3
    bechtold_downdraft_rh_min: float = 0.2
    # Full IFS deep CAPE closure (PR #1095; default ON 2026-07-16).  Present in
    # the flat schema so the to_amip_config/from_amip_config round-trip cannot
    # silently drop an explicit selection across a checkpoint/restart boundary.
    bechtold_use_ifs_cape_closure: bool = True
    # Faithful CUMASTRN path (BechtoldConfig.use_ifs_ascent); flat schema so
    # the AMIP round-trip carries it across a restart.
    bechtold_use_ifs_ascent: bool = False
    # OpenIFS 49r1 methane oxidation water source (flat schema, round-trip).
    tofd_beljaars: bool = False
    tofd_sgh30_path: str = ""
    tofd_sgh30_sha256: str = ""
    tofd: dict | None = None
    ifs_methox: bool = False
    # OpenIFS 49r1 Cariolle ozone tracer (flat schema, round-trip).
    ifs_ozone_chem: bool = False
    ozone_chem_variant: str = "ifs"
    # IFS Kessler sub-cloud rain evaporation (cuflxn.F90; default ON
    # 2026-07-16) — in the flat schema so round-trips cannot drop it.
    bechtold_use_ifs_subcloud_evap: bool = True
    # IFS in-updraft precipitation formation (cuascn.F90; default ON
    # 2026-07-16) — in the flat schema so round-trips cannot drop it.
    bechtold_use_ifs_inplume_precip: bool = True
    # Grid spacing [m] for the IFS ZTAURES factor (0 = legacy).
    bechtold_dx_m: float = 0.0
    # IFS convective downdraft (default ON since 2026-07-17).
    bechtold_use_ifs_downdraft: bool = True  # flipped 2026-07-17
    # IFS shallow PBL-equilibrium closure (HELD OFF by the 2026-07-17 flip campaign).
    bechtold_use_ifs_shallow_closure: bool = False
    bechtold_use_ifs_capdcycl: bool = True
    bechtold_use_ifs_land_rhebc: bool = True
    bechtold_use_ifs_snow_melt: bool = True
    bechtold_ifs_shallow_nosupply: str = "zero"
    bechtold_ifs_hard_switches: bool = False
    bechtold_ifs_openifs_cloud_top_fixer: bool = False
    bechtold_ifs_enthalpy_correction: str = "exact"
    # Convective in-updraft rain-split efficiency [0,1] (shared across the
    # mass-flux schemes); 0 = disabled (legacy no split).
    convective_precip_efficiency: float = 0.0
    # Convective precip-split scheme (Bechtold / Tiedtke): "constant" uses the
    # fixed convective_precip_efficiency above; "autoconversion" derives the
    # precip fraction PHYSICALLY from the plume updraft cloud water via the
    # Sundqvist-1978 split (autoconv_q_c_crit / autoconv_pe_max).
    convective_precip_split: str = "constant"
    autoconv_q_c_crit: float = 5.0e-4   # [kg/kg] Sundqvist critical updraft cloud water
    autoconv_pe_max: float = 0.9        # [1] ceiling on the emergent precip fraction
    C_H: float = 1.5e-3
    C_E: float = 1.5e-3
    k_free_per_day: float = 0.1
    k_BL_max_per_day: float = 1.0
    sigma_b: float = 0.7

    # Physics — RRTMG gas concentrations
    co2_ppmv: float = 415.0
    ch4_ppbv: float = 1900.0
    n2o_ppbv: float = 332.0
    ozone_source: str = "standard"  # "standard", "analytical", or "none"
    ozone_forcing: str = "inline"  # "inline", "external", or "off"
    ozone_file: str = ""
    ghg_forcing: str = "constant"  # "constant" or "external"
    ghg_file: str = ""
    aerosol_forcing: str = "off"  # "off" or "external"
    aerosol_file: str = ""
    aerosol_reference_aod: float = 0.03
    volcanic_aerosol_file: str = ""
    volcanic_aerosol_scale: float = 1.0
    cloud_scheme: str = "none"  # "none", "sundqvist", or "xu_randall"
    sfc_emissivity: float = 0.98
    emissivity_ice: float = 0.99

    # Microphysics
    microphysics: str = "none"  # "none", "kessler", "sundqvist"

    # Subgrid physics selection
    convection: str = "sbm"
    turbulence: str = "none"
    gravity_wave_drag: str = "none"
    fix_moisture: bool = False
    # Issue #323: the q_v floor also books each cell's latent heat (per-cell
    # moist-static-energy-conserving borrow).  Opt-in for kessler+sbm.
    energy_consistent_moisture_clip: bool = False

    # Topography
    topography: str = "flat"  # "flat", "gaussian", or path to NetCDF file
    topo_smoothing: int = 4  # Laplacian smoothing passes

    # Sea ice.  ``T_ice`` is the seawater freezing point used as the
    # SST floor / SIC ramp threshold — NOT the ice surface
    # temperature.  Legacy name preserved for AMIP config
    # compatibility.
    T_ice: float = constants.T_freeze_ocean
    albedo_ice: float = 0.65
    albedo_ocean: float = 0.06

    # Surface albedo improvements (Task 10)
    dynamic_albedo: bool = False  # Enable temperature/zenith-dependent albedo

    # Monthly-mean diagnostics (Task 12)
    monthly_means: bool = False  # Accumulate zonal/global monthly means

    # Carbon cycle

    # CMIP experiment
    experiment: str = ""  # "piControl", "historical", "ssp245", "ssp585", "amip", "1pctCO2"
    start_year: int = 1979  # calendar start year (for GHG trajectory lookup)
    cmip_output: bool = False  # write CF/CMOR NetCDF files during the run
    clear_sky_diag: bool = False  # run clear-sky radiation pass for rsutcs/rlutcs

    # Distributed execution
    distributed: bool = False
    ensemble_size: int = 1

    # Output
    output_dir: str = ""

    # Held-Suarez forcing
    held_suarez_forcing: bool = False

    # Joint ML physics parameterization
    physics_parameterization: str = "none"
    physics_parameterization_checkpoint: str = ""
    physics_parameterization_stats: str = ""
    physics_parameterization_hidden_dim: int = 128
    physics_parameterization_layers: int = 3
    physics_parameterization_seed: int = 0

    # --- CAM6 macro/micro sub-cycle + MG2 CFL sedimentation (tuple END, so
    # a positional construction or a pickle written earlier keeps binding the
    # same fields) ---
    cld_macmic_num_steps: int = 1  # CAM6 macro/micro sub-cycles per physics step
    morrison_sed_cfl_substeps: bool = True  # MG2 CFL sub-stepped sedimentation (user 2026-09-22)
    morrison_sed_cfl_substeps_max: int = 256  # static bound of that loop (cost is linear in it)
    morrison_sed_cfl_substeps_strict: bool = False  # error when a column exceeds the cap
    morrison_do_graupel: bool = True  # Morrison graupel category (CAM6 MG2 has none)
    zm_land_fraction: str = "required"  # ZM land mask policy: "required" | "none" (aquaplanet)
    zm_transport_cloud_tracers: bool = True  # ZM convtran of carried cloud/precip tracers (CAM6)
    kain_fritsch_variant: str = "smooth"  # KF: "smooth" (default) | "wrf_kfeta" (opt-in WRF port, #2280)
    positivity_after_zm: bool = False  # column-conserving water borrow right after ZM (where CAM6 runs qneg3)
    # minor halogens [pptv] (RRTMGP global means), appended at the tuple end
    hcfc22_pptv: float = 240.0
    ccl4_pptv: float = 75.0
    cf4_pptv: float = 85.0
    cfc11_pptv: float = 220.0
    cfc12_pptv: float = 500.0
    # Appended to preserve the positional flat config and checkpoint ABI.
    bechtold_ifs_variant: str = "openifs"  # openifs | icon
    bechtold_icon_lpi: bool = False
    bechtold_icon_lfd: bool = False
    cam_dry_adjustment: bool = False  # CAM6 dadadj, top 3 layers, first in the physics
    cam_dry_adjustment_gate_width_K: float = 0.1  # RULE 5 width [K]; 0 = CAM's hard test
    cam_dew_limiter: bool = False  # CAM6 qneg4 on the land-coupled MPAS surface flux
    cam_dew_limiter_rel_width: float = 0.01  # RULE 5 band, fraction of |limit|; 0 = CAM
    morrison_sed_cfl_substeps_width: float = 0.1  # RULE 5 width of the fall sub-step counts; 0 = MG2
    # Segment-tail saturation adjustment switch width (microphysics none);
    # mirrors ExperimentConfig.sat_adjust_rh_width.
    sat_adjust_rh_width: float = SEGMENT_SAT_ADJUST_RH_WIDTH
    morrison_sed_cfl_substeps_trace: float = 1.0e-14  # kg/kg; smaller amounts follow the fall sub-step count; 0 = MG2


def config_to_dict(config) -> dict:
    """Generic config -> JSON-safe dict codec.

    Thin delegator to the canonical home ``legoesm.driver.config.config_to_dict``
    (federation carve, Step 3): a single implementation, kept here as a back-compat
    entry point for callers that import it from ``forcing.amip_config``. Deferred
    import avoids a forcing<->driver module-init cycle.
    """
    from legoesm.driver.config import config_to_dict as _impl
    return _impl(config)


def config_from_dict(d: dict):
    """Reconstruct a config from a dict written by :func:`config_to_dict`.

    Thin delegator to the canonical ``legoesm.driver.config.config_from_dict``
    (auto-detects ExperimentConfig vs legacy flat AMIPExperimentConfig). Deferred
    import avoids a forcing<->driver module-init cycle.
    """
    from legoesm.driver.config import config_from_dict as _impl
    return _impl(d)


def save_config(config: AMIPExperimentConfig, path: Path) -> None:
    """Save experiment config to JSON."""
    with open(path, "w") as f:
        json.dump(config_to_dict(config), f, indent=2)


def load_config(path: Path) -> AMIPExperimentConfig:
    """Load experiment config from JSON."""
    with open(path) as f:
        return config_from_dict(json.load(f))


# ==============================================================================
# Checkpoint / Restart
# ==============================================================================

def save_checkpoint(
    path: Path,
    state,
    q_v: jnp.ndarray,
    step: int,
    day: float,
    config,
    diag_accumulators: dict | None = None,
    q_c: jnp.ndarray | None = None,
    q_r: jnp.ndarray | None = None,
    carry_aux: dict | None = None,
) -> None:
    """Save a checkpoint for restart.

    Parameters
    ----------
    path : Path
        Output file path (.npz).
    state : HydrostaticState
        Atmospheric state (NamedTuple with Field members).
    q_v : jax.Array
        Moisture field, shape (6, n, n, nlev).
    step : int
        Current time step number.
    day : float
        Current simulation day.
    config : ExperimentConfig or AMIPExperimentConfig
        Experiment configuration (saved alongside for reproducibility).
    diag_accumulators : dict, optional
        Any accumulated diagnostic arrays to preserve across restart.
    q_c : jax.Array, optional
        Cloud water field, shape (6, n, n, nlev).
    q_r : jax.Array, optional
        Rain water field, shape (6, n, n, nlev).
    """
    # Extract state arrays
    arrays = {
        "T": np.asarray(state.T.data),
        "u": np.asarray(state.u.data),
        "v": np.asarray(state.v.data),
        "p_s": np.asarray(state.p_s.data),
        "phis": np.asarray(state.phis.data),
        "q_v": np.asarray(q_v),
        "step": np.array(step),
        "day": np.array(day),
    }

    # Save hydrometeor fields if provided
    if q_c is not None:
        arrays["q_c"] = np.asarray(q_c)
    if q_r is not None:
        arrays["q_r"] = np.asarray(q_r)

    # Save config as JSON string inside npz
    arrays["config_json"] = np.array(json.dumps(config_to_dict(config)))

    # Save diagnostic accumulators if provided
    if diag_accumulators:
        for k, v in diag_accumulators.items():
            arrays[f"diag_{k}"] = np.asarray(v)

    # Save carry auxiliary fields (held radiation, target_moisture, etc.)
    if carry_aux:
        for k, v in carry_aux.items():
            arrays[f"carry_{k}"] = np.asarray(v)

    np.savez(str(path), **arrays)


def load_checkpoint(
    path: Path,
    grid,
    sigma,
) -> tuple:
    """Load a checkpoint and reconstruct state.

    Parameters
    ----------
    path : Path
        Checkpoint file path (.npz).
    grid : CubedSphereGrid
        Grid (must match checkpoint resolution).
    sigma : SigmaCoordinate
        Vertical coordinate (must match checkpoint nlev).

    Returns
    -------
    state : HydrostaticState
    q_v : jax.Array
    step : int
    day : float
    config : AMIPExperimentConfig
    diag_accumulators : dict
    q_c : jax.Array or None
    q_r : jax.Array or None
    """
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState

    from legoesm.core.precision import get_policy
    _storage_dtype = get_policy().storage

    data = np.load(str(path), allow_pickle=True)

    T = jnp.array(data["T"], dtype=_storage_dtype)
    u = jnp.array(data["u"], dtype=_storage_dtype)
    v = jnp.array(data["v"], dtype=_storage_dtype)
    p_s = jnp.array(data["p_s"], dtype=_storage_dtype)
    phis = jnp.array(data["phis"], dtype=_storage_dtype)
    q_v = jnp.array(data["q_v"], dtype=_storage_dtype)

    step = int(data["step"])
    day = float(data["day"])

    dims_3d = ("face", "x", "y", "level")
    dims_2d = ("face", "x", "y")

    state = HydrostaticState(
        u=Field(data=u, name="u", dims=dims_3d, units="m/s"),
        v=Field(data=v, name="v", dims=dims_3d, units="m/s"),
        T=Field(data=T, name="T", dims=dims_3d, units="K"),
        p_s=Field(data=p_s, name="p_s", dims=dims_2d, units="Pa"),
        phis=Field(data=phis, name="phis", dims=dims_2d, units="m^2/s^2"),
    )

    # Restore config
    config_str = str(data["config_json"])
    config = config_from_dict(json.loads(config_str))

    # Restore diagnostic accumulators
    diag_accumulators = {}
    for key in data.files:
        if key.startswith("diag_"):
            diag_accumulators[key[5:]] = data[key]

    # Restore hydrometeor fields if present
    q_c = jnp.array(data["q_c"], dtype=_storage_dtype) if "q_c" in data.files else None
    q_r = jnp.array(data["q_r"], dtype=_storage_dtype) if "q_r" in data.files else None

    # Restore carry auxiliary fields (held radiation, etc.).  The
    # stateful-physics carries (issue #413) keep their STORED dtype:
    # the prognostic-spectral GWD spectrum is persisted at the default
    # float dtype (its kernel's internal scan breaks on a storage-
    # downcast carry), and a storage cast here would also make the
    # restart non-bit-exact for the physics memory.  Everything else
    # (held radiation, conv_prog, T_land, …) keeps the legacy storage
    # cast.  The mass/moisture fixer targets are global totals (~5e19 kg)
    # saved in float64; a float32 cast moves the target by ~1e12 kg, so the
    # fixer pulls a restarted run off the straight run.
    _keep_stored_dtype = ("tke", "qke", "gwd_spectrum",
                          "target_dry_mass", "target_moisture")
    carry_aux = {}
    for key in data.files:
        if key.startswith("carry_"):
            _name = key[6:]
            if (_name in ("conv_prog_scheme", "dmtr_number_convention")
                    or _name.endswith("_sha256")):
                # Checkpoint metadata is a plain string.
                carry_aux[_name] = str(data[key])
            elif f"{key}_sha256" in data.files:
                # digest-protected: kept as the stored numpy bytes (a jnp
                # array would drop float64 to float32 with x64 off), verified,
                # then cast by the consumer
                carry_aux[_name] = np.asarray(data[key])
            elif _name in _keep_stored_dtype:
                carry_aux[_name] = jnp.array(data[key])
            else:
                carry_aux[_name] = jnp.array(data[key], dtype=_storage_dtype)

    return state, q_v, step, day, config, diag_accumulators, q_c, q_r, carry_aux
