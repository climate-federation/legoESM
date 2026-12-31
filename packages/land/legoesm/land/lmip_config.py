"""LMIP experiment configuration — the single source of truth for run_lmip_biophys.

An experiment is fully described by a YAML file with this schema::

    grid:
      type: latlon | gaussian | cubed_sphere
      resolution: int
      lon_start: float                 # degrees east of the first cell centre of a latlon grid (default 0;
                                       # 0.25 puts a 0.5-degree grid on that of CRU-JRA, ERA5 and LUH2)

    physics:
      land_mode: multilayer | slab
      surface_scheme: two_leaf_canopy | simple_seb
      bulk_scheme: most | constant
      enable_freeze_thaw: bool         # soil-water latent zero-curtain (default false)
      soil_ice_impedance_exponent: float  # CLM5 e_ice in [0, 10], active with freeze/thaw
                                       #   (absent = RichardsConfig default 6)
      compact_batch_size: int          # two-leaf canopy solver: columns per follow-up batch
      compact_initial_passes: int      #   and full-grid passes before it (both or neither;
                                       #   absent = one full-grid batch)
      use_prognostic_lai: bool         # C_fol / LCMA; requires prognostic carbon
      leaf_allocation: fixed | by_leaf_area   # share of the growth that goes into leaves and reserve
                                       #   (CarbonConfig.leaf_allocation); by_leaf_area requires prognostic carbon
      carbon_parameters: <path or "">  # .npz of carbon parameters fitted at single places of this
                                       #   grid; requires prognostic carbon ("" = the defaults everywhere)
      vcmax25_scale_per_pft: [17 floats]  # factor on each plant type's leaf capacity, two_leaf_canopy
                                       #   only (absent = the table's values), CLM5 PFT order
      albedo: {field: value}           # LandAlbedoConfig field values (absent = default)
      glacier_albedo_vis: float        # ice-sheet base albedo pair (both or neither;
      glacier_albedo_nir: float        #   absent = uncalibrated module default)
      soil_n_layers: int               # Richards soil layers (default 8)
      soil_depth_m: float              # total soil column depth [m] (0 = geometric default ~6.375)
      soil_growth_factor: float        # layer thickness ratio (2.0 = default geometric)
      root_depth_per_pft: [17 floats]  # per-PFT root-zone uptake, CLM5 PFT order
      theta_wp_per_pft: [17 floats]    #   (all three together; absent = the scalar
      theta_fc_per_pft: [17 floats]    #   MultiLayerLandConfig values)

    forcing:
      source: cru_jra | crujra_v4_trendy | prepared_columns | synthetic
      data_dir: <path or "">           # "" -> synthetic; crujra_v4_trendy: GCB forcing root; prepared_columns:
                                       #   folder of columns_<year>.npz (scripts/data/prepare_daily_weather.py), for a run from a restart
      cache_dir: <path>                # crujra_v4_trendy only: where the .gz files are decompressed
      prefix: <cru-jra filename prefix>
      suffix: <optional after-year suffix>
      year_start: int
      year_end: int                    # >= year_start; == year_start for single-year
      recycled_weather: [int, int]     # optional: the weather of these years (first, last) over and over,
      recycled_until: <int or null>    #   in step with the calendar, up to this model year (null -> the whole run)
      k_neighbors: int                 # forcing regrid IDW neighbours (default 4)
      co2_file: <path or "">           # annual "year ppmv" text (TRENDY global_co2_ann); "" -> fixed CO2
      co2_fixed_ppm: <float or null>   # one CO2 for every year (spin-up); exclusive with co2_file
      burned_area_file: <path or "">   # monthly burned share of the land on the run's grid; "" -> no fire
      burned_area_year: <int or null>  # one year of that file for the whole run (spin-up); null -> the run's years

    surfdata:
      path: <path to a surfdata NetCDF (static CLM5 or transient LUH2/HYDE/...)>
      land_cover_dataset: clm5 | luh2 | luh3 | hyde | pongratz | kk10  # default clm5
      cover_year: int             # optional: the plant cover of this year for the whole run

    land_use_change:                   # optional
      scheme: none | clearing | bookkeeping
      harvest_file: <path or "">       # with clearing: what people take in the year of the plant cover, on the run's grid; "" -> nothing

    time:
      dt: float                        # seconds
      n_steps: int
      start_doy: float

    restart:
      from: <path to a .npz or "">     # "" -> cold start
      carbon_ic: <path to a global_carbon_ic.npz or "">   # "" -> cold pools

    land_frac_min: float                # surfdata land threshold (default 0.0 = any land)
    land_lat_min: float                 # degrees north: land south of it is left out, as ocean (default -90 = none)
    land_mask_file: <optional CMIP6 sftlf path>

    output:
      tapes: [ {name, freq, average, vars}, ... ]

Templates live in ``templates/land/*.yaml``; ``init_experiment.py`` deep-merges
overrides into a template and writes the resolved config to
``<expt_dir>/config.yaml``.  ``run_lmip_biophys.py --config <path>`` consumes it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from legoesm.land.canopy.config import validate_vcmax25_scale
from legoesm.land.soil_grid import SoilGridConfig

# --- Schema keys, validated at load time ---
# The SCVT Voronoi aliases are here because the DRIVER already builds that mesh
# (``run_lmip_biophys.make_grid`` branches on it) and only this list stood in
# the way of asking for one. That gap mattered: a coupled AMIP run on the
# Voronoi mesh needs its land state spun up on the SAME mesh, because the
# restart loader compares column counts and refuses a mismatch rather than
# interpolating. Without the aliases the only offline spin-up reachable for
# such a run was a different grid whose output it would then reject.
_GRID_TYPES = ("latlon", "gaussian", "cubed_sphere",
               "voronoi", "icosahedral", "ico", "mpas", "mpas_voronoi")
_LAND_MODES = ("multilayer", "slab")
_SURFACE_SCHEMES = ("two_leaf_canopy", "simple_seb")
_BULK_SCHEMES = ("most", "constant")
_STOMATA_MODELS = ("ball_berry", "medlyn", "ball_berry_clm")
# Switches of the two-leaf canopy (CanopyConfig fields of the same name).
CANOPY_SWITCHES = ("photoperiod_capacity", "stems_in_canopy", "plant_mixture")
# Option of the land state, not of the canopy: leaf capacity acclimates to the
# running 30-day mean air temperature (state.TgC); off = 25 degC everywhere.
_GROWTH_TEMPERATURE = "growth_temperature"
# Factor on each plant type's leaf capacity (CanopyConfig field of the same name).
_VCMAX25_SCALE = "vcmax25_scale_per_pft"
# "single": one store of snow water without heat of its own, melted at the skin of the
# soil, which it does not insulate.  "layered": five layers as in CLM5
# (``snow_column.CLM5_LAYERS``), solved together with the soil.
_SNOW_SCHEMES = ("single", "layered")
# Per-PFT root tables are indexed by the CLM5 17-PFT axis (bare + 16 veg).
_N_PFT_CLM5 = 17
# The three per-PFT root-zone lists travel together (the builders gather all
# three at the dominant PFT); partial specification is a config error.
_PFT_ROOT_KEYS = ("root_depth_per_pft", "theta_wp_per_pft", "theta_fc_per_pft")
# Retired 2026-08 selector keys: values now go in the config directly
# (physics.albedo / glacier_albedo_vis+nir / the *_per_pft lists).  Rejected
# loudly so an old config cannot silently run uncalibrated.
_RETIRED_SELECTOR_KEYS = ("albedo_calibration", "root_calibration")
# Vertical soil grid defaults = SoilGridConfig() (8 geometric layers from
# dz_top 0.025 m, growth 2 -> 6.375 m total).  Kept as named module constants so
# the schema default and the SoilGridConfig default cannot silently diverge.
_SOIL_N_LAYERS_DEFAULT = SoilGridConfig().n_layers
_SOIL_DEPTH_M_DEFAULT = SoilGridConfig().total_depth
_SOIL_GROWTH_FACTOR_DEFAULT = SoilGridConfig().growth_factor
_FORCING_SOURCES = ("cru_jra", "crujra_v4_trendy", "prepared_columns", "synthetic")

# --- Schema SANITY bounds for user-supplied stomatal overrides (name, lo, hi) ---
# NOT physics coefficients: these only bracket obvious typos at config-load time.
# The authoritative physical ranges are the scheme's StomataConfig.__param_spec__,
# which is enforced downstream; these are deliberately wider.
_STOMATA_SANITY_BOUNDS = (
    ("vc_max25", 10.0, 200.0),     # umol m-2 s-1
    ("g1", 0.5, 30.0),             # ball_berry slope / medlyn g1
    ("gs_max", 0.05, 1.5),         # mol m-2 s-1
)

# The public CESM inputdata naming, which is what `download_lmip_data.sh`
# stages off-site and what the reader itself defaults to
# (`cru_jra.CRUJRA_FILE_PREFIX`).  It used to be the glade-only
# `_filled_antarct_and_grnlnd_` variant, so the two defaults in this repo
# disagreed and every template asked for files no download could produce.
_DEFAULT_PREFIX = "clmforc.CRUJRAv2.5_0.5x0.5"


class LMIPConfig(NamedTuple):
    """Resolved LMIP run configuration (validated).  Direct dict-access on the
    nested sub-dicts intentionally — YAML shape ↔ dict is 1-to-1."""
    grid: dict
    physics: dict
    forcing: dict
    surfdata: dict
    time: dict
    restart: dict
    output: dict
    land_frac_min: float
    land_lat_min: float
    land_mask_file: str
    raw: dict                          # the un-merged dict, for provenance


def load_config(path: str | Path) -> LMIPConfig:
    """Load and validate a resolved config.yaml."""
    import yaml
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return validate_config(data)


def validate_config(data: dict) -> LMIPConfig:
    """Fail-fast schema check.  Missing sub-dicts get sensible defaults where
    the meaning is unambiguous (e.g. ``restart.from = ""`` = cold start)."""

    def req(section: str, keys: Iterable[str]) -> None:
        d = data.get(section) or {}
        for k in keys:
            if k not in d:
                raise ValueError(f"config: missing {section}.{k}")

    req("grid", ("type", "resolution"))
    grid = data["grid"]
    if grid["type"] not in _GRID_TYPES:
        raise ValueError(f"grid.type={grid['type']!r} not in {_GRID_TYPES}")
    grid = {"lon_start": 0.0, **grid}
    spacing = 180.0 / int(grid["resolution"])
    if grid["lon_start"] and not (grid["type"] == "latlon" and 0.0 < grid["lon_start"] < spacing):
        raise ValueError(f"grid.lon_start={grid['lon_start']} must be from 0 to below the {spacing} degrees of a cell, and the grid latlon")

    req("physics", ("land_mode", "surface_scheme", "bulk_scheme"))
    physics = data["physics"]
    if physics["land_mode"] not in _LAND_MODES:
        raise ValueError(f"physics.land_mode={physics['land_mode']!r} not in {_LAND_MODES}")
    if physics["surface_scheme"] not in _SURFACE_SCHEMES:
        raise ValueError(f"physics.surface_scheme={physics['surface_scheme']!r} not in {_SURFACE_SCHEMES}")
    if physics["bulk_scheme"] not in _BULK_SCHEMES:
        raise ValueError(f"physics.bulk_scheme={physics['bulk_scheme']!r} not in {_BULK_SCHEMES}")
    # NOTE: simple_seb + MOST is now SUPPORTED — land/stable fixed SimpleSEB
    # cold-start stability and amip_sota runs exactly this pairing, so the prior
    # blanket rejection has been removed.

    # --- Composable physics knobs (optional; defaults = the AMIP-consistent
    #     multilayer two-leaf canopy).  None means "use the land default / the
    #     per-PFT surfdata value". ------------------------------------------------
    physics.setdefault("stomatal_model", "ball_berry")
    if physics["stomatal_model"] not in _STOMATA_MODELS:
        raise ValueError(
            f"physics.stomatal_model={physics['stomatal_model']!r} not in {_STOMATA_MODELS}")
    _switches = (*CANOPY_SWITCHES, _GROWTH_TEMPERATURE)
    for _k in _switches:
        if not isinstance(physics.setdefault(_k, False), bool):
            raise ValueError(f"physics.{_k} must be a bool (got {physics[_k]!r})")
    _scale = physics.setdefault(_VCMAX25_SCALE, None)
    validate_vcmax25_scale(tuple(_scale) if isinstance(_scale, list) else _scale)
    _canopy_only = [k for k in (*_switches, _VCMAX25_SCALE) if physics[k]]
    if physics["stomatal_model"] == "ball_berry_clm":
        _canopy_only.append("stomatal_model")
    if _canopy_only and physics["surface_scheme"] != "two_leaf_canopy":
        raise ValueError(f"physics.{'/'.join(_canopy_only)}: surface_scheme two_leaf_canopy only")
    for _k in ("photoperiod_capacity", _GROWTH_TEMPERATURE):
        if physics[_k] and physics["land_mode"] != "multilayer":
            raise ValueError(f"physics.{_k}: land_mode multilayer only")
    physics.setdefault("stomata_enabled", False)
    physics.setdefault("use_prognostic_lai", False)
    if not isinstance(physics["use_prognostic_lai"], bool):
        raise ValueError("physics.use_prognostic_lai must be a bool")
    if physics["use_prognostic_lai"]:
        # These are actual dependencies of this driver's carbon carry and
        # canopy config, not restrictions of compute_prognostic_lai itself.
        if physics.get("carbon_prognostic") is not True:
            raise ValueError("physics.use_prognostic_lai needs physics.carbon_prognostic=true")
        if physics["land_mode"] != "multilayer":
            raise ValueError("physics.use_prognostic_lai needs physics.land_mode=multilayer")
        if physics["surface_scheme"] != "two_leaf_canopy":
            raise ValueError("physics.use_prognostic_lai needs physics.surface_scheme=two_leaf_canopy")
        if physics["stomata_enabled"] is not True:
            raise ValueError("physics.use_prognostic_lai needs physics.stomata_enabled=true")
    physics.setdefault("snow_albedo_feedback", True)
    # Soil-water freeze/thaw (apparent-heat-capacity zero-curtain, off by
    # default = bit-identical sensible-only soil heat).  Enabling it stabilises
    # boreal/Arctic winter columns whose energy budget otherwise diverges once
    # the top layer crosses the freezing point.  Multilayer-only (the slab land
    # has no soil column); harmlessly ignored for land_mode='slab'.
    physics.setdefault("enable_freeze_thaw", False)
    if not isinstance(physics["enable_freeze_thaw"], bool):
        raise ValueError(
            f"physics.enable_freeze_thaw must be a bool "
            f"(got {physics['enable_freeze_thaw']!r})")
    # Frozen-soil ice impedance exponent (CLM5 e_ice); absent = library default.
    _e = physics.get("soil_ice_impedance_exponent")
    if _e is not None and (isinstance(_e, bool) or not isinstance(_e, (int, float))
                           or not 0.0 <= float(_e) <= 10.0):
        raise ValueError(
            "physics.soil_ice_impedance_exponent must be a number in [0, 10] "
            f"(got {_e!r})")
    # Canopy solver scheduling: both keys or neither, and only where the canopy
    # solver runs, so a setting is never silently ignored.
    _compact = {k: physics[k] for k in ("compact_batch_size", "compact_initial_passes")
                if physics.get(k) is not None}
    for _k, _v in _compact.items():
        if not isinstance(_v, int) or isinstance(_v, bool) or _v < 0:
            raise ValueError(f"physics.{_k} must be an int >= 0 (got {_v!r})")
    if len(_compact) == 1:
        raise ValueError(
            "physics.compact_batch_size and compact_initial_passes must be given together")
    if _compact.get("compact_initial_passes") and not _compact["compact_batch_size"]:
        raise ValueError(
            "physics.compact_initial_passes > 0 needs compact_batch_size > 0")
    if _compact.get("compact_batch_size") and (
            physics["surface_scheme"] != "two_leaf_canopy" or physics["land_mode"] != "multilayer"):
        raise ValueError(
            "physics.compact_batch_size needs surface_scheme two_leaf_canopy and "
            "land_mode multilayer")
    physics.setdefault("snow_scheme", "single")
    if physics["snow_scheme"] not in _SNOW_SCHEMES:
        raise ValueError(
            f"physics.snow_scheme={physics['snow_scheme']!r} not in {_SNOW_SCHEMES}")
    if physics["snow_scheme"] == "layered" and physics["land_mode"] != "multilayer":
        raise ValueError("physics.snow_scheme=layered needs land_mode multilayer")
    # Leaves hold rain, which evaporates from them (CLM5's canopy water); off = all of it falls through.
    physics.setdefault("interception", False)
    if not isinstance(physics["interception"], bool):
        raise ValueError(f"physics.interception must be a bool (got {physics['interception']!r})")
    if physics["interception"] and (physics["land_mode"], physics["surface_scheme"]) != ("multilayer", "two_leaf_canopy"):
        raise ValueError("physics.interception needs land_mode multilayer and surface_scheme two_leaf_canopy")
    # Evaporation of the ground under the canopy: sellers = resistance of Sellers (1992) and litter, clm5 = CLM5's
    # dry surface layer and its exchange below the canopy (``MultiLayerLandConfig.ground_exchange``).
    physics.setdefault("ground_exchange", "sellers")
    if physics["ground_exchange"] not in ("sellers", "clm5"):
        raise ValueError(f"physics.ground_exchange={physics['ground_exchange']!r} not in ('sellers', 'clm5')")
    if physics["ground_exchange"] == "clm5" and (physics["land_mode"], physics["surface_scheme"]) != ("multilayer", "two_leaf_canopy"):
        raise ValueError("physics.ground_exchange=clm5 needs land_mode multilayer and surface_scheme two_leaf_canopy")
    # Retired selector keys fail loudly: silently ignoring them would run an
    # old calibrated config with the uncalibrated defaults.
    for _rk in _RETIRED_SELECTOR_KEYS:
        if _rk in physics:
            raise ValueError(
                f"physics.{_rk} was retired: give the parameter VALUES instead "
                "(physics.albedo: {LandAlbedoConfig field: value}, "
                "physics.glacier_albedo_vis/_nir, and the three "
                "physics.*_per_pft lists).  See templates/land/biophysics/"
                "lmip_biophys_2deg.yaml for the calibrated values.")
    # --- Surface albedo: generic field values, generic names -----------------
    # ``physics.albedo`` is an optional {field: value} block over
    # LandAlbedoConfig's own field names; an absent field keeps that field's
    # default, and an absent/empty block is bit-identical to every pre-existing
    # LMIP run.  Bounds live with the scheme (__param_spec__); here we only
    # reject unknown names and non-finite values.
    physics.setdefault("albedo", {})
    _alb = physics["albedo"]
    if not isinstance(_alb, dict):
        raise ValueError(f"physics.albedo must be a mapping (got {_alb!r})")
    if _alb:
        from legoesm.surface_albedo import LandAlbedoConfig
        _bad = set(_alb) - set(LandAlbedoConfig._fields)
        if _bad:
            raise ValueError(
                f"physics.albedo: unknown field(s) {sorted(_bad)}; valid fields "
                f"are {sorted(LandAlbedoConfig._fields)}")
        for _k, _v in _alb.items():
            if not isinstance(_v, (int, float)) or isinstance(_v, bool) \
                    or not math.isfinite(float(_v)):
                raise ValueError(
                    f"physics.albedo.{_k} must be a finite number (got {_v!r})")
    # Ice-sheet base albedo pair: both or neither, each a fraction in [0, 1].
    _gv = physics.setdefault("glacier_albedo_vis", None)
    _gn = physics.setdefault("glacier_albedo_nir", None)
    if (_gv is None) != (_gn is None):
        raise ValueError(
            "physics.glacier_albedo_vis and glacier_albedo_nir must be given "
            "together (the canopy consumes a (vis, nir) pair).")
    for _k, _v in (("glacier_albedo_vis", _gv), ("glacier_albedo_nir", _gn)):
        if _v is not None and (not isinstance(_v, (int, float))
                               or isinstance(_v, bool)
                               or not (0.0 <= float(_v) <= 1.0)):
            raise ValueError(
                f"physics.{_k} must be an albedo fraction in [0, 1] (got {_v!r})")
    # Vertical soil discretisation.  Defaults reproduce SoilGridConfig() (8
    # geometric layers, dz_top 0.025 m -> ~6.375 m); AMIP parity is 10 / 3.0 m.
    # The surfdata soil profile is remapped onto THIS grid (init_land_surface_data
    # passes it to the loader), so the two can never desync.
    physics.setdefault("soil_n_layers", _SOIL_N_LAYERS_DEFAULT)
    physics.setdefault("soil_depth_m", _SOIL_DEPTH_M_DEFAULT)
    _nl = physics["soil_n_layers"]
    if not isinstance(_nl, int) or isinstance(_nl, bool) or not (1 <= _nl <= 50):  # coeff-ok: schema sanity bound on a layer COUNT, not a physics coefficient
        raise ValueError(
            f"physics.soil_n_layers must be an int in [1, 50] (got {_nl!r})")
    _sd = physics["soil_depth_m"]
    if not isinstance(_sd, (int, float)) or isinstance(_sd, bool) or _sd < 0.0:
        raise ValueError(
            f"physics.soil_depth_m must be a non-negative float "
            f"(0 = geometric default; got {_sd!r})")
    if 0.0 < float(_sd) < 0.1:  # coeff-ok: schema sanity floor on column depth [m]; 0 means "geometric default"
        raise ValueError(
            f"physics.soil_depth_m={_sd} is implausibly shallow for a land column "
            "(< 0.1 m); use 0 for the geometric default.")
    # --- Per-PFT root-zone water uptake (optional; all three lists together) --
    # Length-17 (CLM5 PFT order) values for the root e-folding depth [m] and
    # the PLANT wilting-point / field-capacity thresholds [m3/m3], applied per
    # column at the dominant PFT.  Absent -> the scalar MultiLayerLandConfig
    # values (bit-identical to the pre-existing behaviour).
    _given = [k for k in _PFT_ROOT_KEYS if physics.setdefault(k, None) is not None]
    if _given and len(_given) != len(_PFT_ROOT_KEYS):
        raise ValueError(
            f"physics.{_PFT_ROOT_KEYS} must be given together (got only "
            f"{_given}); the builders gather all three at the dominant PFT.")
    if _given:
        for _k in _PFT_ROOT_KEYS:
            _v = physics[_k]
            if (not isinstance(_v, (list, tuple)) or len(_v) != _N_PFT_CLM5
                    or not all(isinstance(x, (int, float))
                               and not isinstance(x, bool)
                               and math.isfinite(float(x)) for x in _v)):
                raise ValueError(
                    f"physics.{_k} must be a list of {_N_PFT_CLM5} finite "
                    f"numbers (CLM5 PFT order)")
            physics[_k] = [float(x) for x in _v]
        for _x in physics["root_depth_per_pft"]:
            if not (0.01 <= _x <= 10.0):  # coeff-ok: schema sanity bound on a root depth [m]
                raise ValueError(
                    f"physics.root_depth_per_pft entry {_x} outside sane "
                    "range [0.01, 10] m")
        for _w, _f in zip(physics["theta_wp_per_pft"],
                          physics["theta_fc_per_pft"]):
            if not (0.0 < _w < _f < 1.0):
                raise ValueError(
                    f"per-PFT theta_wp={_w} / theta_fc={_f} must satisfy "
                    "0 < wp < fc < 1")
    # --- Prognostic carbon (opt-in) ------------------------------------------
    # Default false = the pools stay PRESCRIBED: a fixed leaf carbon, re-derived
    # and discarded every step, which is what the baked conductance was fitted
    # under.  True makes them evolve, which changes LAI and therefore the
    # conductance -- so it is a different experiment, never a silent upgrade.
    physics.setdefault("carbon_prognostic", False)
    _cp = physics["carbon_prognostic"]
    if not isinstance(_cp, bool):
        raise ValueError(
            f"physics.carbon_prognostic must be a bool (got {_cp!r})")
    if _cp and data.get("physics", {}).get("land_mode", "multilayer") != "multilayer":
        raise ValueError(
            "physics.carbon_prognostic requires land_mode 'multilayer' (the slab "
            "land has no carbon pools).")
    # The pools only exist on the interactive-stomata path (the Farquhar branch
    # needs both the differland scheme and a carbon state).  Catch it HERE, at
    # config load, instead of letting the driver die after staging forcing.
    if _cp and not physics.get("stomata_enabled", False):
        raise ValueError(
            "physics.carbon_prognostic requires stomata_enabled=true: the carbon "
            "pools are only stepped on the interactive-stomata path, so with "
            "stomata off there is nothing to evolve.")
    if physics.setdefault("leaf_allocation", "fixed") not in ("fixed", "by_leaf_area"):
        raise ValueError(f"physics.leaf_allocation={physics['leaf_allocation']!r} not in ('fixed', 'by_leaf_area')")
    if physics["leaf_allocation"] != "fixed" and not _cp:
        raise ValueError("physics.leaf_allocation=by_leaf_area needs physics.carbon_prognostic=true")
    if not isinstance(physics.setdefault("carbon_parameters", ""), str):
        raise ValueError("physics.carbon_parameters must be a path string")
    if physics["carbon_parameters"] and not _cp:
        raise ValueError("physics.carbon_parameters needs physics.carbon_prognostic=true")
    physics.setdefault("soil_growth_factor", _SOIL_GROWTH_FACTOR_DEFAULT)
    _gf = physics["soil_growth_factor"]
    if not isinstance(_gf, (int, float)) or isinstance(_gf, bool) or not (1.0 <= _gf <= 4.0):  # coeff-ok: schema sanity bound on a layer-thickness RATIO
        raise ValueError(
            f"physics.soil_growth_factor must be a float in [1.0, 4.0] (got {_gf!r})")
    physics["soil_growth_factor"] = float(_gf)
    physics["soil_depth_m"] = float(_sd)
    # Stomatal calibration scalars (None = land default / per-PFT): sanity bounds
    # (StomataConfig.__param_spec__ enforces tighter physical ranges downstream).
    for _k, _lo, _hi in _STOMATA_SANITY_BOUNDS:
        _v = physics.get(_k)
        if _v is not None and not (_lo <= float(_v) <= _hi):
            raise ValueError(f"physics.{_k}={_v} out of sane range [{_lo}, {_hi}]")

    req("forcing", ("source", "year_start", "year_end"))
    forcing = data["forcing"]
    if forcing["source"] not in _FORCING_SOURCES:
        raise ValueError(f"forcing.source={forcing['source']!r} not in {_FORCING_SOURCES}")
    if forcing["year_end"] < forcing["year_start"]:
        raise ValueError(
            f"forcing.year_end ({forcing['year_end']}) "
            f"< forcing.year_start ({forcing['year_start']})")
    forcing.setdefault("data_dir", "")
    forcing.setdefault("prefix", _DEFAULT_PREFIX)
    forcing.setdefault("suffix", "")
    forcing.setdefault("k_neighbors", 4)
    forcing.setdefault("co2_file", "")
    forcing.setdefault("co2_fixed_ppm", None)
    forcing.setdefault("cache_dir", "")
    forcing.setdefault("burned_area_file", "")
    forcing.setdefault("burned_area_year", None)
    if forcing["burned_area_year"] is not None and not forcing["burned_area_file"]:
        raise ValueError("forcing.burned_area_year needs forcing.burned_area_file")
    if forcing["co2_fixed_ppm"] is not None:
        if forcing["co2_file"]:
            raise ValueError("forcing.co2_fixed_ppm and forcing.co2_file are exclusive "
                             "(one CO2 source per run)")
        if not float(forcing["co2_fixed_ppm"]) > 0.0:
            raise ValueError(f"forcing.co2_fixed_ppm={forcing['co2_fixed_ppm']} must be > 0")
    again = forcing.setdefault("recycled_weather", None)
    if again is not None and not (isinstance(again, list) and [type(y) for y in again] == [int, int] and again[0] <= again[1]):
        raise ValueError(f"forcing.recycled_weather must be [first year, last year] (got {again!r})")
    if forcing.setdefault("recycled_until", None) is not None and again is None:
        raise ValueError("forcing.recycled_until needs forcing.recycled_weather")
    if (forcing["source"] == "crujra_v4_trendy") != bool(forcing["cache_dir"]):
        raise ValueError("forcing.cache_dir is required for, and only for, "
                         "source='crujra_v4_trendy'")
    # source must agree with data_dir: the driver decides real-vs-synthetic from
    # data_dir non-emptiness, so a mismatch would silently run the OTHER forcing
    # than declared (source='cru_jra' + empty data_dir -> silent synthetic).
    _data_dir = str(forcing.get("data_dir") or "")
    if forcing["source"] != "synthetic" and not _data_dir:
        raise ValueError(
            f"forcing.source={forcing['source']!r} requires a non-empty forcing.data_dir "
            "(the directory of the weather); use source='synthetic' for a "
            "no-data smoke run.")
    if forcing["source"] == "synthetic" and _data_dir:
        raise ValueError(
            f"forcing.source='synthetic' must not set forcing.data_dir "
            f"(got {_data_dir!r}); use source='cru_jra' to run real forcing.")

    req("surfdata", ("path",))
    surfdata = data["surfdata"]
    # Which reconstruction built the surfdata: provenance, and (Phase 2) selects
    # E_LUC's gross-vs-net transition handling.  Default = static CLM5 base.
    from legoesm.land.surface_data.datasets import validate_land_cover_dataset
    surfdata.setdefault("land_cover_dataset", "clm5")
    validate_land_cover_dataset(surfdata["land_cover_dataset"])

    # Land-use change (optional block).
    luc = data.get("land_use_change") or {}
    from legoesm.land.land_use_change import LUC_SCHEMES, LandUseChangeConfig, validate_luc_config
    if luc.get("scheme", "none") not in LUC_SCHEMES:
        raise ValueError(
            f"land_use_change.scheme={luc.get('scheme')!r} not in {LUC_SCHEMES}")
    if luc.get("scheme") == "clearing" and not data["physics"].get("carbon_prognostic"):
        raise ValueError("land_use_change.scheme=clearing needs physics.carbon_prognostic")
    # The plant cover of this year for the whole run: a run without land-use change on a yearly map.
    cover_year = surfdata.get("cover_year")
    if cover_year is not None and (isinstance(cover_year, bool) or not isinstance(cover_year, int)):
        raise ValueError(f"surfdata.cover_year must be a year (got {cover_year!r})")
    # A typo'd knob (e.g. clear_brun_frac) would otherwise be silently dropped and
    # the bookkeeping would run with defaults — a hard error instead.
    _luc_unknown = set(luc) - set(LandUseChangeConfig._fields)
    if _luc_unknown:
        raise ValueError(
            f"land_use_change: unknown key(s) {sorted(_luc_unknown)}; "
            f"valid keys: {sorted(LandUseChangeConfig._fields)}")
    validate_luc_config(LandUseChangeConfig(**luc))

    req("time", ("dt", "n_steps", "start_doy"))
    time = data["time"]
    if time["n_steps"] <= 0:
        raise ValueError(f"time.n_steps must be > 0 (got {time['n_steps']})")
    if time["dt"] <= 0:
        raise ValueError(f"time.dt must be > 0 (got {time['dt']})")

    restart = data.get("restart") or {}
    restart.setdefault("from", "")
    # Seed the carbon pools from a global finidat instead of cold-starting them.
    # STRICT whole-grid match (the pools are per-area stocks pinned to the
    # finidat's own cells), so the finidat must be built on the run's grid --
    # see docs/land/global_carbon_ic_spinup.md.  Only meaningful when the pools
    # actually evolve, so it requires physics.carbon_prognostic.
    restart.setdefault("carbon_ic", "")
    _cic = restart["carbon_ic"]
    if not isinstance(_cic, str):
        raise ValueError(f"restart.carbon_ic must be a path string (got {_cic!r})")
    if _cic and not physics.get("carbon_prognostic", False):
        raise ValueError(
            "restart.carbon_ic is set but physics.carbon_prognostic is false: the "
            "seeded pools would be overwritten by the prescribed leaf carbon every "
            "step, so the seed would do nothing.  Enable carbon_prognostic or drop "
            "the seed.")

    output = data.get("output") or {}
    if "tapes" not in output or not output["tapes"]:
        raise ValueError("output.tapes: at least one tape must be declared")

    # Run the multilayer land under the PHYSICS the baked per-PFT tables were
    # calibrated under (legoesm.land.config.calibrated_multilayer_setup): MOST
    # exchange, big-leaf SEB, Farquhar stomata on a prescribed leaf carbon, and
    # the calibration soil column.  A land INITIAL CONDITION is only meaningful
    # for the model it was equilibrated under, so a spin-up feeding a calibrated
    # coupled run has to be on this too.  Off (default) = unchanged.
    #
    # NAMED "_physics" DELIBERATELY, and it is the whole promise: this driver
    # builds its per-plant-type PARAMETERS from its own surface dataset, NOT
    # from the tuned tables the coupled run uses, so the schemes and the soil
    # column match while the parameter values do not.  Closing that gap means
    # changing which surface dataset this driver reads — a separate decision.
    physics.setdefault("calibrated_land_physics", False)
    if not isinstance(physics["calibrated_land_physics"], bool):
        raise ValueError(
            f"physics.calibrated_land_physics must be a bool "
            f"(got {physics['calibrated_land_physics']!r})")
    if physics["calibrated_land_physics"]:
        if physics["land_mode"] != "multilayer":
            raise ValueError(
                "physics.calibrated_land_physics=true requires physics.land_mode="
                "'multilayer' — the calibrated tables are a multilayer bake with "
                "no slab equivalent."
            )
        # EVERY field the calibrated setup replaces, plus freeze/thaw, which
        # this driver applies AFTER the setup and would otherwise survive into
        # the run.  Checked, never silently overridden, so a config can never
        # read as one land model while running another.
        from legoesm.land.config import calibrated_multilayer_setup
        _cal = calibrated_multilayer_setup()
        for _key, _exp in (
                ("surface_scheme", "simple_seb"),
                ("bulk_scheme", _cal["bulk_scheme"]),
                ("stomata_enabled", _cal["stomata"].enabled),
                ("stomatal_model", _cal["stomata"].stomata_model),
                ("snow_albedo_feedback", _cal["snow_albedo_feedback"]),
                ("enable_freeze_thaw", False),
        ):
            if physics[_key] != _exp:
                raise ValueError(
                    f"physics.calibrated_land_physics=true requires "
                    f"physics.{_key}={_exp!r} (the value the baked tables were "
                    f"fitted under); got {physics[_key]!r}. Set it or drop "
                    "calibrated_land_physics — these are not silently overridden."
                )
        for _stom_key in ("gs_max", "vc_max25", "g1"):
            if physics.get(_stom_key) is not None:
                raise ValueError(
                    f"physics.calibrated_land_physics=true cannot be combined "
                    f"with physics.{_stom_key}: the calibrated setup replaces the "
                    "whole stomatal configuration, so the value would vanish "
                    "without a word. Drop one of the two.")

    land_lat_min = float(data.get("land_lat_min", -90.0))  # coeff-ok: latitude of the South Pole in degrees
    if not -90.0 <= land_lat_min < 90.0:  # coeff-ok: latitudes of the poles in degrees
        raise ValueError(f"land_lat_min must be a latitude from -90 to below 90 degrees north (got {land_lat_min})")

    return LMIPConfig(
        grid=grid,
        physics=physics,
        forcing=forcing,
        surfdata=surfdata,
        time=time,
        restart=restart,
        output=output,
        land_frac_min=float(data.get("land_frac_min", 0.0)),
        land_lat_min=land_lat_min,
        land_mask_file=str(data.get("land_mask_file", "")),
        raw=data,
    )

def apply_overrides(base: dict, overrides: Iterable[str]) -> dict:
    """Apply ``-o dot.notation=value`` overrides in place on a deep-copied
    ``base``.  Values are YAML-parsed so ``x=3`` -> int, ``x=1.5`` -> float,
    ``x=true`` -> bool, ``x=[a,b]`` -> list, ``x=hello`` -> str.
    """
    import copy
    import yaml
    out = copy.deepcopy(base)
    for spec in overrides:
        if "=" not in spec:
            raise ValueError(f"override {spec!r}: expected KEY.PATH=VALUE")
        key, raw_val = spec.split("=", 1)
        try:
            val = yaml.safe_load(raw_val)
        except yaml.YAMLError:
            val = raw_val
        _set_dotted(out, key.strip().split("."), val)
    return out


def _set_dotted(d: dict, path: list[str], value: Any) -> None:
    for p in path[:-1]:
        if p not in d or not isinstance(d[p], dict):
            d[p] = {}
        d = d[p]
    d[path[-1]] = value


__all__ = [
    "LMIPConfig",
    "apply_overrides",
    "load_config",
    "validate_config",
]
