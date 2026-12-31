#!/usr/bin/env python
"""Run a fully coupled Earth System Model simulation.

Supports multiple configuration presets:
  aquaplanet    — Slab ocean everywhere, no land, no carbon
  slab_simple   — Slab ocean + slab bucket land
  slab_pft      — Slab ocean + PFT-weighted land parameters
  slab_richards — Slab ocean + Richards' equation soil hydrology
  slab_carbon   — + DifferLand carbon + atmospheric CO2 tracer
  full_coupled  — + ocean biogeochemistry CO2

Example usage::

    JAX_ENABLE_X64=1 python scripts/run_coupled.py \\
        --preset aquaplanet --days 365 --resolution 16

    JAX_ENABLE_X64=1 python scripts/run_coupled.py \\
        --preset slab_carbon --days 730 --resolution 16 --nlev 20
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path
from typing import NamedTuple

# Ensure the project root is on sys.path for test_cases imports
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import jax

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_coupled")

_LAND_SCHEMES = ("slab", "multilayer")
#: LandConfig.runoff_scheme literals (slab land only); the dispatch in
#: land/slab_land.py raises on anything else.
_LAND_RUNOFF_SCHEMES = ("bucket", "topmodel")

def _check_params_clobber(params: dict, land_params: str) -> None:
    """Refuse --params overrides that ``CoupledESMDriver.setup()`` would clobber.

    The coupled driver REBUILDS several component sub-configs during setup from
    external maps / scheme-forcing, discarding a ``--params`` override on them:

    * the **ocean** config is rebuilt from the mesh/preset — calibrate the ocean
      via ``run_omip.py --params`` (0 ocean params are coupled-only);
    * the **land carbon** config is rebuilt regardless of the land path (carbon-
      active + differland, and the multilayer diurnal-surface force-upgrade to
      differland) — calibrate via ``run_lmip.py --params``;
    * under ``--land-params clm`` (the default) the CLM reference surfdata maps
      and the per-PFT parameter provider override essentially ALL config-level
      land parameters (drag, soil hydraulics/thermal, surface + material fields),
      so no ``land.*`` override is effective — pass ``--land-params analytical``
      (or use ``run_lmip.py``) to calibrate land via ``--params``.

    Refuse each loudly (dispatch-hardening), pointing at the effective path, so a
    ``--params`` override is never silently dropped.  Everything run_coupled owns
    and passes through unchanged — atmosphere scalars, sea-ice, coupler, and the
    non-carbon land config under ``--land-params analytical`` — still applies.
    """
    if not params:
        return
    keys = set(params)

    ocean = sorted(k for k in keys if k.split(".")[0] == "ocean")
    if ocean:
        raise SystemExit(
            f"run_coupled --params: ocean parameter(s) {ocean} are not settable "
            "here — the coupled driver rebuilds the ocean config from the "
            "mesh/preset during setup.  Calibrate the ocean via "
            "`run_omip.py --params`."
        )

    carbon = sorted(k for k in keys if k.startswith("land.carbon."))
    if carbon:
        raise SystemExit(
            f"run_coupled --params: land carbon parameter(s) {carbon} are not "
            "settable here — the coupled driver rebuilds the carbon config "
            "during setup (carbon-active / differland, and the multilayer "
            "diurnal-surface force-upgrade).  Calibrate land carbon via "
            "`run_lmip.py --params`."
        )

    if land_params == "clm":
        land = sorted(k for k in keys if k.split(".")[0] == "land")
        if land:
            raise SystemExit(
                f"run_coupled --params: land parameter(s) {land} are not settable "
                "under --land-params clm (the default) — the CLM reference "
                "surfdata maps and the per-PFT parameter provider override the "
                "config-level land parameters during setup.  Pass --land-params "
                "analytical to calibrate land via --params, or use "
                "`run_lmip.py --params`."
            )

class _CoupledParamsBundle(NamedTuple):
    """--params routing bundle: every non-atmosphere component config
    run_coupled passes explicitly to ``CoupledESMDriver``.  A single bundle
    application keeps the loader's absent/ambiguous detection exact."""

    coupled: object
    coupler: object
    ice: object
    lake: object

def build_params_bundle(coupled_cfg, coupler_config=None,
                        ice_config=None) -> _CoupledParamsBundle:
    """The exact --params bundle ``apply_coupled_params`` routes into: the
    coupled config plus the coupler / sea-ice / lake configs (defaults when
    None — ``CoupledESMDriver`` builds the identical defaults, so a no-params
    run is unchanged).  The reachability audit
    (tests/unit/test_params_reachability_audit.py) walks THIS bundle, so the
    audited routing surface cannot drift from what main() applies."""
    from legoesm.coupler.config import CouplerConfig
    from legoesm.coupler.lake.config import LakeConfig
    from legoesm.ice.config import SeaIceConfig

    return _CoupledParamsBundle(
        coupled=coupled_cfg,
        coupler=coupler_config or CouplerConfig(),
        ice=ice_config or SeaIceConfig(),
        lake=LakeConfig(),
    )

#: SeaIceConfig scheme literals; each dispatch raises on anything else.
_ICE_SHORTWAVE_SCHEMES = ("constant", "maykut_untersteiner", "delta_eddington")
#: sea_ice._bulk_flux_dispatch accepts all four (the ICE tile runs genuine
#: MOST with ice roughness -- unlike the ATMOSPHERE, where "most" silently
#: degrades to constant, which is why VALID_SURFACE_BULK omits it).
_ICE_BULK_SCHEMES = ("constant", "most", "coare3", "large_yeager")
_ICE_MOST_SCHEMES = ("most", "coare3", "large_yeager")

def build_sea_ice_config(args):
    """The ``SeaIceConfig`` for this run.

    Every sea-ice sub-model was UNREACHABLE before this. ``SeaIceConfig()`` was
    built with NO arguments here and run_coupled had no ``--ice*`` flag at all,
    so:

      * snow-on-ice, bulk salinity/brine, Lipscomb-2007 mechanical RIDGING and
        CESM melt PONDS are each gated by a ``bool = False``, and bools are not
        ``:float``-spec-eligible -- so ``--params`` can never reach them either.
        Ridging is oracle-pinned; nothing could switch it on.
      * shortwave_scheme / bulk_scheme / stability_scheme are `str`,
        which ``--params`` also cannot carry.

    Returns ``None`` when nothing was requested, so the driver builds its own
    identical default and an untouched run stays byte-identical.
    """
    from legoesm.ice.config import SeaIceConfig

    base = SeaIceConfig()
    changed = {}
    for flag, sub in (("ice_snow", "snow"), ("ice_brine", "brine"),
                      ("ice_ponds", "ponds")):
        if getattr(args, flag, False):
            changed[sub] = getattr(base, sub)._replace(enabled=True)
    for flag, field in (("ice_shortwave_scheme", "shortwave_scheme"),
                        ("ice_bulk_scheme", "bulk_scheme"),
                        ("ice_stability_scheme", "stability_scheme"),
                        ("ice_unstable_scheme", "unstable_scheme")):
        v = getattr(args, flag, None)
        if v is not None and v != getattr(base, field):
            changed[field] = v
    # Multi-category ITD thermodynamics: n_categories > 1 builds the coupled
    # DynamicSeaIceState (dynamics stays the default "none").
    _ncat = int(getattr(args, "ice_categories", 1))
    if _ncat != base.n_categories:
        changed["n_categories"] = _ncat
    _reject_unreachable_sea_ice_options(args, changed, base)
    if not changed:
        return None
    return base._replace(**changed)

def _reject_unreachable_sea_ice_options(args, changed, base) -> None:
    """Refuse an option this driver cannot actually run, and say why.

    Two DIFFERENT gaps, deliberately not conflated:

    * MULTI-CATEGORY (ridging, lipscomb2001 ITD remap) is unreachable from
      THIS driver (its coupler tile is a scalar-slab SeaIceState, and
      ``step_sea_ice`` RAISES for n_categories>1 without a
      DynamicSeaIceState).  It IS reachable from run_omip_core2 via
      --ice-categories / --ice-ridging (which builds the multi-category
      DynamicSeaIceState via init_dynamic_ice_state +
      distribute_dynamic_state_to_categories) — use that runner for ITD
      studies; wiring the coupled tile onto a dynamic state is a separate
      feature.
    * DYNAMICS is reachable, just not HERE: run_omip_core2 offers
      --prognostic-ice-dynamics {free_drift,evp,mevp} and builds the
      DynamicSeaIceState via init_dynamic_ice_state. run_coupled's
      init_surface_state builds a scalar-slab SeaIceState instead.

    There is deliberately NO --ice-itd-remap flag either: its only non-default
    value is lipscomb2001, which dispatches only inside the multi-category
    branch this driver's slab tile cannot reach, so the flag could only ever
    accept the default you already get.

    An earlier draft "fixed" both by adding --ice-categories/--ice-dynamics
    here. That was WORSE than the gap: every accepted value crashed on the
    first step (``_step_dynamic`` reads a ``u_ice`` the slab state lacks;
    multi-category explicitly rejects the slab state) -- a PHANTOM, the exact
    shape of ``--surface-bulk-scheme most``, which parsed fine and then died at
    construction and which this branch exists to remove (codex). Offer nothing
    that cannot run.
    """
    bulk = changed.get("bulk_scheme", base.bulk_scheme)
    if getattr(args, "ice_unstable_scheme", None) and bulk not in _ICE_MOST_SCHEMES:
        raise SystemExit(
            f"--ice-unstable-scheme is only read by the MOST bulk branch; "
            f"--ice-bulk-scheme {bulk!r} uses simple_bulk_fluxes and never "
            f"consults stability functions. Use one of {_ICE_MOST_SCHEMES}."
        )
    if getattr(args, "ice_stability_scheme", None) and bulk not in _ICE_MOST_SCHEMES:
        raise SystemExit(
            f"--ice-stability-scheme is only read by the MOST bulk branch; "
            f"--ice-bulk-scheme {bulk!r} uses simple_bulk_fluxes and never "
            f"consults stability functions. Use one of {_ICE_MOST_SCHEMES}."
        )
    # Multi-category ITD THERMODYNAMICS is now wired into the coupled tile
    # (n_categories > 1 -> DynamicSeaIceState, dynamics="none").  What remains
    # OMIP-only is anything needing the ice VELOCITY / grid-global momentum
    # solve: EVP/mEVP dynamics and mechanical RIDGING (its convergence term
    # reads the strain rate).  n_categories must be a positive int.
    ncat = int(getattr(args, "ice_categories", 1))
    if ncat < 1:
        raise SystemExit(
            f"--ice-categories must be a positive integer; got {ncat}.")

def build_coupler_config(args):
    """The ``CouplerConfig`` for this run, or ``None`` to take the driver's
    defaults.

    Exposed (not inlined in ``main``) so a test can assert the CONSTRUCTED
    config rather than re-deriving it -- a mirror in the test would pass even if
    this function were wrong, which is exactly how the ``bulk_scheme`` omission
    below survived parser-only coverage.

    Keeps the coupler ocean-tile bulk-flux scheme consistent with the atmosphere
    surface layer (interface energy balance: the flux leaving the ocean must
    match the flux entering the atmosphere).

    Returns ``None`` -- letting the driver build the identical default
    CouplerConfig, so the run stays byte-identical -- whenever the requested
    settings cannot reach the tile's physics: the ocean tile consults
    thermo_convention/stability_scheme/gustiness ONLY on a MOST scheme, so under
    the default "constant" closure those flags are inert on BOTH sides and the
    default CouplerConfig is already consistent.  NOTE this is a weaker claim
    than "the user stays on the defaults" (the earlier wording, which was
    literally false: --gustiness-zi 300 or --bulk-thermo-convention aerobulk
    still return None here) -- the guard in
    driver/air_sea_consistency.validate_air_sea_consistency is what actually
    enforces consistency, and it applies the same MOST gating.
    """
    if (args.surface_bulk_scheme == "constant"
            and args.surface_stability_scheme == "dyer1974"
            and args.surface_unstable_scheme == "native"):
        return None
    from legoesm.coupler.config import CouplerConfig

    # ``bulk_scheme`` was OMITTED here, so it stayed at its "constant" default
    # while the atmosphere ran the requested MOST scheme: the air-sea interface
    # silently SPLIT (atmosphere coare3 vs ocean tile constant) -- the very
    # inconsistency the --surface-bulk-scheme NOTE warns about, created by
    # omission rather than by offering "most".  The omission also made the
    # gustiness inert on the tile: w* is a COARE3 term and the "constant" scheme
    # has no gustiness at all, so the energy-consistency this block exists to
    # enforce could not hold.  The flag's help and main()'s log line both
    # already claimed the tile used this scheme.
    # ``gustiness_w_zi`` threads the --gustiness-zi BL depth onto the ocean tile
    # so an EXPLICIT setting reaches both sides: the latent heat the ocean loses
    # == the moisture flux the atmosphere gains.  Without it the 3D-ocean q_net
    # used the non-gusty tile flux -> weak evaporation -> dry atmosphere -> cold
    # collapse (cmip_air_sea_decoupling).
    #
    # None passes THROUGH (no `or 0.0` coercion): CouplerConfig.gustiness_w_zi
    # is nullable with the same scheme-native semantics as the atmosphere's
    # SurfaceLayerConfig (None -> 600 m for coare3 via
    # bulk_flux.resolve_gustiness_w_zi, off otherwise), so the DEFAULT coare3
    # run carries the SAME gustiness on both sides.  The old `or 0.0` coerced
    # an omitted --gustiness-zi to tile-OFF while the atmosphere ran 600 m —
    # the default-path split the strict xfail in
    # tests/unit/test_air_sea_scheme_consistency.py pinned; that test now
    # asserts consistency.
    return CouplerConfig(
        bulk_scheme=args.surface_bulk_scheme,
        gustiness_w_zi=args.surface_gustiness_zi,
        thermo_convention=args.bulk_thermo_convention,
        stability_scheme=args.surface_stability_scheme,
        unstable_scheme=args.surface_unstable_scheme,
        large_yeager_neutral_width=args.surface_large_yeager_neutral_width,
        large_yeager_dthv_width=args.surface_large_yeager_dthv_width,
        large_yeager_cd_cutoff_width=args.surface_large_yeager_cd_cutoff_width,
        most_zeta_cap_width=args.surface_most_zeta_cap_width,
        gfs_unstable_join_width=args.surface_gfs_unstable_join_width,
    )

def apply_coupled_params(params_path, land_params, atm_config, coupled_cfg,
                         coupler_config, ice_config=None):
    """Apply the --params calibration layer (issue #691) across EVERY component
    config this driver builds: atmosphere params route to the flattened
    ExperimentConfig scalars (scalar map); land params route into the
    coupled_cfg's nested land_config; coupler/ice/lake params route into the
    coupler/sea-ice/lake configs (built here with their defaults and passed
    explicitly — CoupledESMDriver builds the identical defaults when they are
    None, so a no-params run is unchanged).

    Returns ``(atm_config, coupled_cfg, coupler_config, ice_config,
    lake_config)``; ice/lake stay ``None`` when no non-atmosphere params are
    given.  Single source of truth for the split-and-bundle application:
    ``main()`` calls this, and the unit tests exercise it directly
    (tests/unit/test_run_coupled_config_yaml.py)."""
    from legoesm.driver.run_config_yaml import (
        apply_params_to_config,
        build_atm_scalar_param_map,
        load_params_config,
    )

    # Seed from the CLI-built config (build_sea_ice_config) rather than None:
    # returning None here would DISCARD --ice-snow & friends whenever
    # --params was also passed, and silently drop them when it was not.
    lake_config = None
    params = load_params_config(params_path)
    _check_params_clobber(params, land_params)
    amap = build_atm_scalar_param_map()
    atm_params = {k: v for k, v in params.items() if k in amap}
    rest_params = {k: v for k, v in params.items() if k not in amap}
    if atm_params:
        atm_config = apply_params_to_config(
            atm_config, atm_params, driver="run_coupled",
            scalar_param_map=amap)
    if rest_params:
        bundle = apply_params_to_config(
            build_params_bundle(coupled_cfg, coupler_config, ice_config),
            rest_params, driver="run_coupled")
        coupled_cfg = bundle.coupled
        coupler_config = bundle.coupler
        ice_config = bundle.ice
        lake_config = bundle.lake
    return atm_config, coupled_cfg, coupler_config, ice_config, lake_config

def land_scheme_overrides(land_scheme: str) -> dict:
    """CoupledConfig overrides selecting the land surface model.

    The coupler dispatches on the land-config TYPE, so the (land_mode,
    land_config) pair must agree: ``MultiLayerLandConfig`` -> 8-layer soil
    thermal + Richards soil-moisture column tile; ``LandConfig`` -> 1-layer slab.
    Raises on an unknown scheme (dispatch hardening).

    Runoff selection is NOT handled here -- see apply_land_runoff_scheme, which
    resolves it against the EFFECTIVE land config after the preset is built.
    Gating it on --land-scheme meant `run_coupled --land-runoff-scheme topmodel`
    alone was SILENTLY IGNORED (codex), the exact inert-flag failure this branch
    exists to remove.
    """
    from legoesm.land.config import LandConfig, MultiLayerLandConfig
    if land_scheme == "multilayer":
        return {"land_mode": "multilayer", "land_config": MultiLayerLandConfig()}
    if land_scheme == "slab":
        return {"land_mode": "slab", "land_config": LandConfig()}
    raise ValueError(
        f"land_scheme must be one of {_LAND_SCHEMES}, got {land_scheme!r}.")

def apply_couple_surface_radiation(coupled_cfg, args):
    """--couple-surface-radiation on the EFFECTIVE configuration (preset, land
    scheme and ocean start resolved).  Not given, it is on for a dynamic ocean
    started from WOA only.  Asked for, it acts wherever the coupler steps the
    land.  Where it cannot act it is off and the log says why."""
    asked = args.couple_surface_radiation
    if asked is None:
        asked = args.ocean == "dynamic" and args.ocean_ic == "woa"
    why = None
    if coupled_cfg.atm_owns_surface or coupled_cfg.land_mode == "none":
        why = "the coupler steps no land"
    elif args.grid_type != "latlon":
        why = (f"on --grid {args.grid_type} the radiation keeps the atmosphere's "
               "own surface albedo and skin temperature")
    elif args.dynamic_albedo:
        why = "--dynamic-albedo is built on the atmosphere's own surface albedo"
    if asked and why:
        logger.warning("  --couple-surface-radiation is off: %s", why)
    return coupled_cfg._replace(
        couple_surface_radiation=asked and why is None)

def apply_land_runoff_scheme(coupled_cfg, runoff_scheme):
    """Select LandConfig.runoff_scheme on the EFFECTIVE land configuration.

    Runs AFTER the preset resolves, so it sees what the run will ACTUALLY use --
    whether that came from a preset, --land-scheme, or the woa branch's implicit
    slab. Gating it on `if args.land_scheme is not None` meant
    `--land-runoff-scheme topmodel` alone, or with --preset slab_simple, was
    silently dropped (codex). Same doctrine as air_sea_consistency: resolve
    through the production path, never re-read the declared field.

    TOPMODEL is implemented in slab_land, param-spec'd as ``land.topmodel``, and
    dispatch-guarded -- it was simply unselectable.

    ``runoff_scheme is None`` means the user never asked, which is the ONLY
    no-op. Comparing against LandConfig's default instead would let an EXPLICIT
    `--land-runoff-scheme bucket` pass silently on a configuration that cannot
    honour runoff at all (codex) -- an explicit request must be honoured or
    refused, never ignored.

    Refuses where the flag cannot take effect:

    * NO LAND AREA -- the land FRACTION, not the land model, decides whether any
      land runs, and EITHER field can zero it. Both are needed, and each caught
      a case the other missed (codex, twice):
        - ``f_land_mode == "zero"``: `--preset aquaplanet --land-scheme slab`
          gives land_mode='slab' and a real LandConfig while f_land_mode stays
          'zero', so the driver builds f_land = 0 everywhere.
        - ``land_mode == "none"``: with f_land_mode='analytical' the driver
          only generates its analytical mask when land_mode != "none"
          (coupled_esm_driver.py), so f_land stays 0 here too. Not reachable
          from the current CLI, but this helper takes any CoupledConfig and
          must not accept-then-ignore one.
    * a non-slab land config -- MultiLayerLandConfig resolves runoff through its
      Richards column and has no runoff_scheme field.

    LIMIT, stated rather than overclaimed (codex): this guard is CONFIG-level,
    so it cannot be complete. ``f_land_mode='from_ocean'`` derives f_land from
    the WOA wet mask at RUNTIME, and the analytical branch falls back to zeros
    when the grid has no latitude -- either can yield f_land == 0 with
    land_mode='slab', which no config predicate can see. Every CLI-reachable
    normal path is covered (codex confirmed, incl. --ocean woa, which forces
    from_ocean + slab); the residue needs an all-wet ocean mask or a degenerate
    grid. In those cases the ENTIRE land tile is silently dead, which is a
    bigger and pre-existing problem than runoff selection, and the right fix is
    a driver-level invariant on the materialized f_land -- tracked separately,
    not smuggled into a CLI helper.
    """
    if runoff_scheme is None:
        return coupled_cfg                     # never requested
    land_cfg = _require_slab_land(
        coupled_cfg, f"--land-runoff-scheme {runoff_scheme!r}",
        "it selects LandConfig.runoff_scheme; the multilayer model resolves "
        "runoff through its Richards soil column and has no such field",
        "--land-runoff-scheme")
    return coupled_cfg._replace(
        land_config=land_cfg._replace(runoff_scheme=runoff_scheme))


def _require_slab_land(coupled_cfg, flag_text, why, flag):
    """The EFFECTIVE slab LandConfig a slab-only flag applies to, or SystemExit.

    Shared guard of the slab-land flags (apply_land_runoff_scheme,
    apply_land_two_layer_soil): refuses a configuration with NO land area
    (f_land_mode 'zero' or land_mode 'none') or a non-slab land model.  See
    apply_land_runoff_scheme for why both land-area predicates are needed and
    for the runtime f_land == 0 residue this config-level guard cannot see.
    """
    from legoesm.land.config import LandConfig

    if (getattr(coupled_cfg, "f_land_mode", None) == "zero"
            or getattr(coupled_cfg, "land_mode", None) == "none"):
        raise SystemExit(
            f"{flag_text} cannot take effect: the "
            f"resolved configuration has NO land area (f_land_mode="
            f"{getattr(coupled_cfg, 'f_land_mode', None)!r}, land_mode="
            f"{getattr(coupled_cfg, 'land_mode', None)!r} -> the driver builds "
            f"f_land = 0 everywhere), whatever the land model. Use a preset "
            f"with land (e.g. --preset slab_simple)."
        )
    land_cfg = getattr(coupled_cfg, "land_config", None)
    if not isinstance(land_cfg, LandConfig):
        raise SystemExit(
            f"{flag_text} applies to the SLAB land model only ({why}); the "
            f"resolved land model is {type(land_cfg).__name__}. Use "
            f"--land-scheme slab, or drop {flag}."
        )
    return land_cfg


def apply_land_two_layer_soil(coupled_cfg, two_layer_soil):
    """Select LandConfig.two_layer_soil on the EFFECTIVE slab land config.

    Same doctrine as apply_land_runoff_scheme: ``None`` (flag not given) is the
    only no-op; an explicit choice is honoured on a slab land model or refused
    (no land area, multilayer land), never ignored.  The lower layer depth and
    conductivity (``LandConfig.d_top`` / ``k_soil``) are ``__param_spec__``
    floats set through ``--params`` (``land.slab.d_top``, ``land.slab.k_soil``).
    """
    if two_layer_soil is None:
        return coupled_cfg                     # never requested
    flag = "--land-two-layer-soil" if two_layer_soil else "--no-land-two-layer-soil"
    if getattr(coupled_cfg, "atm_owns_surface", False):
        # That driver branch never calls the coupler's slab land step.
        raise SystemExit(
            f"{flag} cannot take effect with atm_owns_surface=True: the "
            f"atmosphere steps its own land surface, not the slab land model.")
    land_cfg = _require_slab_land(
        coupled_cfg, flag,
        "it selects LandConfig.two_layer_soil; the multilayer model has its "
        "own layered soil thermal column", flag)
    return coupled_cfg._replace(
        land_config=land_cfg._replace(two_layer_soil=bool(two_layer_soil)))

#: Max atm-ocean coupling interval [days] for the dynamic 3D ocean.  diag_days
#: sets the integration segment length and the coupler fires once per segment,
#: so diag_days IS the coupling interval; looser than this overheats the atm on
#: stale SST and goes unstable (see clamp_coupling_diag_days).
_MAX_COUPLED_DIAG_DAYS = 10

def clamp_coupling_diag_days(ocean: str, diag_days: int) -> int:
    """Clamp diag_days to a tight coupling cadence for the dynamic 3D ocean.

    Returns ``min(diag_days, _MAX_COUPLED_DIAG_DAYS)`` when ``ocean == "dynamic"``
    (diag_days is the atm-ocean coupling interval there), else ``diag_days``
    unchanged.  Pure + side-effect-free so it is unit-testable.
    """
    if ocean == "dynamic" and diag_days > _MAX_COUPLED_DIAG_DAYS:
        return _MAX_COUPLED_DIAG_DAYS
    return diag_days

# The --config YAML loader is the shared single source of truth
# (legoesm.driver.run_config_yaml) reused by run_amip.py — see main(), which
# imports it deferred.  run_coupled-specific example dests for the unknown-key
# error hint:
def _run_amip():
    """``run_amip.py`` as a module.  The coupled driver shares its argument
    parser and its atmosphere-config builder (composable physics P5a), so
    every atmosphere key an AMIP deck carries is a coupled key too."""
    import importlib.util
    mod = sys.modules.get("run_amip") or sys.modules.get("scripts.run.run_amip")
    if mod is None:
        spec = importlib.util.spec_from_file_location(
            "run_amip", Path(__file__).with_name("run_amip.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["run_amip"] = mod
        spec.loader.exec_module(mod)
    return mod

def _alias(parser, dest, *option_strings, store_true=False, store_false=False):
    """Extra option strings for the existing argument *dest*.  A bare alias
    shares the action (same type/choices/default); ``store_true``/``store_false``
    add the opposite spelling of a one-sided boolean flag without touching its
    default (``SUPPRESS``: the original action's default still applies)."""
    if store_true or store_false:
        parser.add_argument(*option_strings, dest=dest, default=argparse.SUPPRESS,
                            action="store_true" if store_true else "store_false",
                            help=argparse.SUPPRESS)
        return
    action = next(a for a in parser._actions if a.dest == dest)
    for s in option_strings:
        if s in parser._option_string_actions:
            raise ValueError(f"alias {s} already an option of this parser")
        parser._option_string_actions[s] = action
        action.option_strings.append(s)

# run_coupled's parser defaults where they differ from run_amip's.  Committed
# decks and launchers were written against these; changing any is a run
# decision, not a refactor (CLAUDE.md RULE 3).
_COUPLED_PARSER_DEFAULTS = dict(
    grid_type="latlon",         # user decision 2026-12-05 (#2782): cube refused
    nlev=20,
    dt=450.0,
    days=30,
    ic=None,                    # grid-aware default resolved in main()
    radiation="rrtmgp",
    rad_update_steps=4,
    unfused_radiation=True,
    rrtmgp_gpoint_batch_size=0,
    convection="sbm",
    turbulence="holtslag_boville",
    gravity_wave_drag="hines",
    clouds="sundqvist",
    microphysics=None,          # per-grid default: resolve_coupled_microphysics
    use_polar_filter=True,
    output="results/coupled",
)

# YAML keys the coupled lane spelled differently before it shared run_amip's
# parser (P5a); old spellings stay accepted.
_COUPLED_RENAMED_KEYS = {
    "grid": "grid_type",
    "polar_filter": "use_polar_filter",
    "cloud_conv_cloud_max": "conv_cloud_max",
    "cloud_conv_cloud_condensate": "conv_cloud_condensate",
}

def _amip_main_only_dests(parser):
    """run_amip dests that neither run_amip.build_config_from_args nor this
    script read.  Their effect lives in run_amip's own main / post-parse step
    (--truncation, --land-model, --restart-from, --profile, ...), so on the
    coupled lane they would be accepted and silently ignored; main() refuses
    them instead."""
    import inspect
    import re
    from legoesm.driver.config import (
        CLUBB_SCALAR_FIELDS, ZM_CHOICE_FIELDS, ZM_SCALAR_FIELDS, ZM_TRIGGER_FIELDS, ZM_WIDTH_FIELDS,
    )
    pat = r"(?:args|pre)\.(\w+)|getattr\((?:args|pre),\s*\"(\w+)\""
    read = {m[0] or m[1] for m in re.findall(
        pat, inspect.getsource(_run_amip().build_config_from_args)
        + Path(__file__).read_text())}
    read |= (set(ZM_SCALAR_FIELDS) | set(ZM_TRIGGER_FIELDS) | set(ZM_WIDTH_FIELDS) | set(ZM_CHOICE_FIELDS)
             | set(CLUBB_SCALAR_FIELDS))
    amip = {a.dest for a in _run_amip().build_arg_parser()._actions}
    return sorted((amip - read) - {"help"})


# The coupler's land tile owns land on this lane (decision D4); these three
# select that tile and never reached the atmosphere config before P5a.
_LAND_TILE_ONLY = ("transient_land_cover", "land_cover_surfdata",
                   "snow_albedo_feedback")
# ...except under --atm-owns-surface, where the atmosphere's own land model
# owns land (the coupler never steps its land tile), so its snow albedo follows
# the deck as in the AMIP decks.
_ATM_OWNED_LAND_KEEPS = ("snow_albedo_feedback",)

# Grid -> hydrostatic-dycore discretization when the deck names none.  lat-lon
# uses the Arakawa C-grid so the atm co-locates with the C-grid 3-D ocean
# (--ocean dynamic); cube uses fv3_duo; voronoi -> MPAS; gaussian -> spectral.  voronoi/gaussian couple to the (grid-agnostic) slab ocean.
_COUPLED_DISCRETIZATION = {
    "latlon": "latlon_cgrid", "cubed_sphere": "fv3_duo", "gaussian": "spectral",
    "voronoi": "mpas",
}

# Values the coupled CLI accepted before it shared run_amip's parser
# (run_amip excludes them; main's coupled CLI did not).  --clouds resolved is
# in the shared choices; only run_amip restricts it to ifs_cloudsc (vote VC31b).
_COUPLED_EXTRA_CHOICES = {"microphysics": ("ml_emulator",)}
# ...and values it refused (reasons in tests/unit/_scheme_reachability_baseline.py).
_COUPLED_REFUSED_CHOICES = {"surface_bulk_scheme": ("none",),
                            "radiation": ("none", "ecrad_ifs")}
# ecRad's between-call carry and McICA seed clock are verified on the MPAS
# column lane only (vote R1a); refused here, also when a deck sets it.
_ECRAD_IFS_REFUSAL = (
    "radiation='ecrad_ifs' is refused by run_coupled: the coupled loop is not "
    "verified to carry ecRad's between-call state (PhysicsState.ecrad_carry, "
    "RADHEATN between full calls) or its McICA seed clock; run it with "
    "run_amip on the MPAS column lane.")


def _coupled_atm_config(args):
    """The atmosphere ``ExperimentConfig`` through run_amip's builder, then the
    rows the coupled lane sets itself (discretization, polar filter on lat-lon
    only, wallclock budget in hours, device count)."""
    explicit_discretization = args.discretization
    if args.radiation == "ecrad_ifs":
        raise SystemExit(_ECRAD_IFS_REFUSAL)
    cfg = _run_amip().build_config_from_args(args)
    if args.max_wallclock_hours and cfg.output.max_wallclock_seconds:
        raise SystemExit("--max-wallclock-hours and --max-wallclock-seconds both "
                         "set; pass one.")
    from legoesm.driver.config import ExperimentConfig
    return cfg._replace(
        **{f: getattr(ExperimentConfig(), f) for f in _LAND_TILE_ONLY
           if not (args.atm_owns_surface and f in _ATM_OWNED_LAND_KEEPS)},
        # Pinned kk2000: an unset law resolves to kk2000_cam6 under mg (needs CLUBB relvar).
        morrison_warm_rain_scheme=(
            args.morrison_warm_rain_scheme
            or ("kk2000" if args.microphysics == "morrison" else None)),
        dycore=cfg.dycore._replace(
            model_type="hydrostatic",
            discretization=(explicit_discretization
                            or _COUPLED_DISCRETIZATION[args.grid_type]),
            # Fourier polar filter (lat-lon only): lets the factory/CFL clamp dt
            # by the equatorial CFL instead of the ~60x-smaller pole-cell dx.
            use_polar_filter=(args.grid_type == "latlon" and args.use_polar_filter),
        ),
        output=cfg.output._replace(
            # The driver gets the output root itself; the coupled manifest
            # records the atmosphere without it, so a rerun elsewhere replays.
            output_dir="",
            max_wallclock_seconds=(args.max_wallclock_hours * 3600.0
                                   if args.max_wallclock_hours
                                   else cfg.output.max_wallclock_seconds),
        ),
        n_devices=args.n_devices if args.n_devices is not None else "auto",
    )

_COUPLED_EXAMPLE_KEYS = (
    "'surface_bulk_scheme', 'ocean', 'surface_gustiness_zi', "
    "'bulk_thermo_convention', 'cloud_q_c_diagnostic', "
    "'ocean_restore_sst_tau_days'"
)

def _find_latest_checkpoint(output_dir):
    """Return ``(atm_checkpoint_path, day_token)`` for the highest-day
    ``checkpoint_day_NNNN.npz`` in ``output_dir``, or ``(None, None)`` if none
    exists.  Used by ``--resume`` to chain multi-segment equilibration jobs.
    Pure + side-effect-free so it is unit-testable."""
    import glob
    import os
    import re
    best, best_day = None, None
    for p in glob.glob(os.path.join(str(output_dir), "checkpoint_day_*.npz")):
        m = re.search(r"checkpoint_day_(\d+)\.npz$", os.path.basename(p))
        if m is None:
            continue
        d = int(m.group(1))
        if best_day is None or d > best_day:
            best, best_day = p, d
    return best, best_day


def _atm_lane_counts_days_this_job(atm_config):
    """True when ``ModelDriver.run`` dispatches to ``_run_column`` (the MPAS
    loop and the column lane), whose ``days`` is days THIS job advances from
    the loaded state; the other lanes read ``days`` as the total.  Mirrors
    the dispatch order in ``ModelDriver.run``."""
    if atm_config.dycore.column_lane:
        return True
    return (atm_config.dycore.discretization != "fv3_duo"
            and atm_config.grid.grid_type == "mpas")


def _resume_days_this_job(target_days, elapsed_days, dt,
                          counts_days_this_job):
    """``--days`` on run_coupled is the ABSOLUTE target (days since the
    atmosphere's start day) on every lane.  Return the ``days`` the
    atmosphere config must carry for a resume ``elapsed_days`` after the start
    day (counted from the checkpoint's day; each lane's own clock check still
    refuses a checkpoint written at another ``dt``):
    the target itself on total-days lanes, the days left on the MPAS/column
    loop.  A checkpoint AT the target leaves zero steps, so the run still
    passes through the lane's clock checks and end-of-run finalization (a
    chain killed after its last checkpoint completes there).  A checkpoint past
    the target raises: a launcher still passing days REMAINING (the old
    run_coupled convention on MPAS) must fail loudly, not end its chain."""
    steps_left = (int(target_days * 86400.0 / dt)
                  - round(elapsed_days * 86400.0 / dt))
    if steps_left < 0:
        raise ValueError(
            f"--resume: the checkpoint (elapsed day {elapsed_days:g}) is "
            f"past --days {target_days}.  run_coupled "
            f"--days is the ABSOLUTE target day on every lane; a launcher "
            f"passing days remaining (the old MPAS convention) must pass the "
            f"target instead.")
    if not counts_days_this_job:
        return target_days
    # _run_column takes int(days * 86400 / dt) steps: nudge the float up until
    # that truncation gives exactly steps_left (a one-step shortfall would
    # leave the next link a fraction of a step that truncates to zero).
    days = steps_left * dt / 86400.0
    while int(days * 86400.0 / dt) < steps_left:
        days = math.nextafter(days, math.inf)
    return days


def _resume_from_checkpoint(driver, args, ckpt, atm_start_day):
    """Load ``ckpt`` (atmosphere + coupled state) into a set-up ``driver`` and
    set the atmosphere's ``days`` for this job from the absolute ``args.days``.
    Returns the loaded ``(step, day)``."""
    import os
    step, day = driver._atm.load_checkpoint(ckpt)
    elapsed = day - atm_start_day
    driver.load_coupled_checkpoint(float(elapsed), checkpoint_dir=args.output,
                                   required=True, atm_step=step)
    logger.info("  RESUME from %s: step=%d, day=%.1f (elapsed %.1f) -> "
                "integrating to day %d", os.path.basename(ckpt),
                step, day, elapsed, args.days)
    acfg = driver._atm.config
    driver._atm.config = acfg._replace(days=_resume_days_this_job(
        args.days, elapsed, acfg.dycore.dt,
        _atm_lane_counts_days_this_job(acfg)))
    return step, day

def build_parser():
    """Build the run_coupled argument parser (exposed for CLI round-trip tests)."""

    from legoesm.core.bulk_flux import VALID_UNSTABLE_SCHEMES
    parser = _run_amip().build_arg_parser()
    parser.description = "Run a fully coupled ESM simulation"
    # Coupled defaults where they differ from run_amip's: committed decks and
    # launchers were written against these, so they stay (P5a: parity only).
    parser.set_defaults(**_COUPLED_PARSER_DEFAULTS)
    # Spellings the coupled CLI always had, on the shared dests.
    _alias(parser, "grid_type", "--grid")
    # The coupled lane couples these four atmosphere grids (its ocean/remap
    # branches are keyed on them); run_amip's other spellings stay refused.
    next(a for a in parser._actions if a.dest == "grid_type").choices = list(
        _COUPLED_DISCRETIZATION)
    next(a for a in parser._actions if a.dest == "days").help = (
        "ABSOLUTE target day (days since the start day) on every grid, also "
        "with --resume: a resumed link runs only the days left (none at the "
        "target) and refuses a checkpoint past it.  Do not pass days "
        "remaining.")
    _alias(parser, "resolution", "-n")
    _alias(parser, "output", "-o")
    _alias(parser, "use_polar_filter", "--polar-filter", "--no-polar-filter")
    _alias(parser, "conv_cloud_max", "--conv-cloud-max")
    _alias(parser, "rrtmgp_gpoint_checkpoint", "--rrtmgp-gpoint-checkpoint",
           store_true=True)
    _alias(parser, "physics_module_checkpoint", "--physics-module-checkpoint",
           store_true=True)
    _alias(parser, "mpas_rrtmgp_fp32", "--mpas-rrtmgp-fp32", store_true=True)
    _alias(parser, "unfused_radiation", "--no-unfused-radiation", store_false=True)
    acts = {a.dest: a for a in parser._actions}
    for dest, extra in _COUPLED_EXTRA_CHOICES.items():
        acts[dest].choices = [*acts[dest].choices, *extra]
    for dest, drop in _COUPLED_REFUSED_CHOICES.items():
        acts[dest].choices = [c for c in acts[dest].choices if c not in drop]

    # Preset
    parser.add_argument(
        "--preset", default="aquaplanet",
        choices=["aquaplanet", "slab_simple", "slab_pft",
                 "slab_richards", "slab_carbon", "full_coupled"],
        help="Configuration preset (default: aquaplanet)",
    )

    parser.add_argument("--land-bulk-scheme", default="most",
                        choices=["constant", "most", "coare3", "large_yeager"],
                        help="Surface bulk-flux scheme for the LAND tile "
                             "(slab/multilayer land). Default 'most' = "
                             "Monin-Obukhov similarity with a land roughness "
                             "(no ocean Charnock); 'constant' = neutral "
                             "coefficients (legacy). Land already carries dynamic "
                             "water pools + dryness-limited ET (bucket / Richards "
                             "soil moisture), so MOST + soil-moisture stress gives "
                             "a physical land-atmosphere flux.")
    parser.add_argument("--slab-bulk-scheme", default="most",
                        choices=["constant", "most", "coare3", "large_yeager"],
                        help="Surface bulk-flux scheme for the SLAB / two-layer "
                             "ocean heat budget (--ocean slab|two_layer). Default "
                             "'most' (generic MOST). The prognostic 3D ocean "
                             "(--ocean dynamic) instead uses --surface-bulk-scheme "
                             "on the coupler ocean tile (coare3 for air-sea).")
    parser.add_argument(
        "--minimal-physics", action="store_true",
        help="Override the full-physics defaults to a cheap idealized "
             "atmosphere: gray radiation, SBM convection only "
             "(no turbulence / GWD / clouds / microphysics). For fast "
             "aquaplanet / dynamical-core sanity runs.",
    )

    # Ocean.  The coupled driver runs a thermodynamic SLAB ocean (no 3D
    # dynamics — that lives in the standalone OceanModel and is not yet wired
    # into the coupler).  DEFAULT = two_layer: a mixed layer + deep layer with
    # bulk vertical mixing and deep-layer restoring (a cold deep reservoir that
    # damps SST drift), the most ocean physics the coupled slab supports today.
    parser.add_argument("--ocean", default="two_layer",
                        choices=["fixed", "slab", "two_layer", "dynamic"],
                        help="Coupled ocean mode (default: two_layer slab). "
                             "'dynamic' = a prognostic 3D ocean stepped by the "
                             "coupler: the LatLonCGridOceanModel on --grid latlon "
                             "(co-located or --tripole-mesh) or the MPASOceanModel "
                             "on --grid voronoi (co-located on the atm mesh); "
                             "slab/two_layer/fixed = thermodynamic slab")
    parser.add_argument("--ocean-h-mix", type=float, default=50.0,
                        help="Slab ocean mixed-layer depth [m]")
    parser.add_argument("--ocean-qflux-path", type=str, default="",
                        help="Slab/two-layer ocean q-flux (ocean-heat-transport "
                             "convergence) climatology NetCDF [W/m2, +into the "
                             "mixed layer], (time,lat,lon). Empty (default) => "
                             "the scalar Q_flux everywhere. The standard CMIP "
                             "slab BC so regional SSTs are correct; generate one "
                             "with scripts/data/generate_qflux_climatology.py.")
    parser.add_argument("--couple-surface-radiation",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Feed the coupler's tile-blended (land+ocean) skin "
                             "T/albedo back to atmosphere radiation, wherever the "
                             "coupler steps the land on --grid latlon (the log "
                             "says where it cannot act). Not given: on with "
                             "--ocean dynamic --ocean-ic woa, else off. At "
                             "--resolution 18 a run with weather, flag on or "
                             "off, stops within two months unless --a-h-scale "
                             "is raised; 10 ran 90 days, with a jet about a "
                             "third weaker (#3391). "
                             "The land absorbs what the radiation delivers with "
                             "the flag on or off.")
    parser.add_argument("--couple-surface-fluxes",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="Feed the coupler's tile-blended sensible/latent "
                             "heat flux to the atmosphere surface tendency "
                             "(CoupledConfig.couple_surface_fluxes). Default "
                             "off. Closes the air-sea budget only with the "
                             "prognostic 3D ocean; the slab/two-layer ocean "
                             "computes its own fluxes.")
    parser.add_argument("--atm-owns-surface",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="The atmosphere owns the land and open-water "
                             "surface fluxes (CoupledConfig.atm_owns_surface, "
                             "MPAS column loop only): the coupler steps only "
                             "sea ice and lakes and hands their fluxes back; "
                             "the ocean is forced by the atmosphere's "
                             "open-water exchange. Default off.")
    # SLAB-only (LandConfig.runoff_scheme). topmodel = SIMTOP sub-grid saturated
    # fraction + topographic baseflow (Niu 2005 / CLM4.5); it is implemented and
    # param-spec'd but was unreachable -- land_scheme_overrides built
    # LandConfig() with no arguments, pinning the default.
    # --- sea ice -------------------------------------------------------
    # SeaIceConfig had NO cli surface: every sub-model is gated by a bool
    # (unreachable via --params, which is :float-only) and the driver built
    # SeaIceConfig() with no arguments.
    parser.add_argument("--ice-snow", action="store_true",
                        help="Track snow on sea ice (SeaIceConfig.snow).")
    parser.add_argument("--ice-brine", action="store_true",
                        help="Track bulk ice salinity, evolving S_ice via "
                             "brine drainage (SeaIceConfig.brine). NOTE: the "
                             "resulting ocean salt_flux is consumed ONLY by "
                             "--ocean dynamic; the slab/two_layer/fixed oceans "
                             "have no prognostic salinity and deliberately "
                             "discard it (CoupledESMDriver._step_ocean). The "
                             "ice-side salinity still evolves either way.")
    # Multi-category ITD THERMODYNAMICS (2026-07-22): the coupler tile now
    # builds a DynamicSeaIceState when --ice-categories > 1, running the
    # ice-thickness-distribution thermodynamics + inter-category remap in place
    # of a single slab category (step_sea_ice returns an AGGREGATE TileResponse,
    # so the tile-fraction/blend path is transparent).  DYNAMICS (velocity: EVP/
    # mEVP need a grid-global C-grid momentum solve; free_drift needs the
    # diagnostic-velocity + strain-rate plumbing) and RIDGING (needs that
    # velocity) stay OMIP-only (run_omip_core2) — rejected by
    # _reject_unreachable_sea_ice_options.
    parser.add_argument("--ice-categories", type=int, default=1,
                        help="Number of ice-thickness-distribution (ITD) "
                             "categories for the coupled sea-ice tile (default "
                             "1 = single-category slab). >1 runs multi-category "
                             "ITD THERMODYNAMICS (dynamics stays 'none'; EVP/"
                             "mEVP + ridging remain OMIP-only).")
    parser.add_argument("--ice-ponds", action="store_true",
                        help="CESM-style melt ponds (SeaIceConfig.ponds).")
    parser.add_argument("--ice-shortwave-scheme",
                        choices=list(_ICE_SHORTWAVE_SCHEMES), default=None,
                        help="Sea-ice shortwave scheme (default: constant).")
    parser.add_argument("--ice-bulk-scheme", choices=list(_ICE_BULK_SCHEMES),
                        default=None,
                        help="Sea-ice surface bulk-flux algorithm "
                             "(default: constant). The ice tile runs its own "
                             "scheme, like the land and slab tiles.")
    parser.add_argument("--ice-stability-scheme",
                        choices=["dyer1974", "beljaars_holtslag1991",
                                 "grachev2007_sheba", "gryanik2020", "gfs",
                                 "wrf_revmm5", "mynn_sfc", "most_revisit_j3"],
                        default=None,
                        help="Stable-regime MOST functions for the ice tile "
                             "(grachev2007_sheba is the Arctic sea-ice "
                             "reference). Requires a MOST --ice-bulk-scheme "
                             "(most/coare3/large_yeager).")
    parser.add_argument("--ice-unstable-scheme",
                        choices=list(VALID_UNSTABLE_SCHEMES),
                        default=None,
                        help="Unstable-regime MOST form for the ice tile, "
                             "independent of --ice-stability-scheme (native = "
                             "the bulk scheme's own form). Requires a MOST "
                             "--ice-bulk-scheme (most/coare3/large_yeager).")
    parser.add_argument("--land-runoff-scheme", choices=_LAND_RUNOFF_SCHEMES,
                        default=None,
                        help="Slab-land runoff partitioning: 'bucket' (default, "
                             "Green-Ampt Hortonian + Dunne saturation-excess) or "
                             "'topmodel' (SIMTOP saturated fraction + "
                             "topographic baseflow). Applies to whichever SLAB "
                             "land model the run resolves -- a slab preset, "
                             "--land-scheme slab, or --ocean woa's implicit "
                             "slab. Refused (never ignored) on the multilayer "
                             "land model or a run with no land area.")
    parser.add_argument("--land-two-layer-soil", dest="land_two_layer_soil",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Slab-land soil: two layers (a thin top layer the "
                             "surface sees over the rest of the slab, set by "
                             "--params land.slab.d_top / land.slab.k_soil, "
                             "which needs --land-params analytical) or, "
                             "with --no-land-two-layer-soil, the single slab "
                             "(LandConfig default). Unset keeps the preset's "
                             "choice. Refused (never ignored) on the "
                             "multilayer land model or a run with no land area.")
    parser.add_argument("--land-scheme", choices=_LAND_SCHEMES,
                        default=None,
                        help="Override the preset's land surface model. 'slab' = "
                             "1-layer bucket; 'multilayer' = 8-layer soil thermal + "
                             "Richards soil moisture (column land). Both route through "
                             "the coupler land tile. Default (unset): keep the preset's "
                             "land (e.g. full_coupled=multilayer). --ocean-ic woa "
                             "defaults to slab when unset.")
    parser.add_argument("--land-params", choices=("analytical", "clm"),
                        default="clm",
                        help="Spatial land parameters when land is active. 'clm' "
                             "(default) = CLM reference surfdata: real global PFT "
                             "classification + reference soil map (downloaded + "
                             "cached on first use). 'analytical' = latitude-band "
                             "PFT fractions, no soil map.")
    parser.add_argument("--land-diurnal-surface", dest="land_diurnal_surface",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="Coupled diurnal surface model for multilayer land (ON "
                             "by default): physical Monin-Obukhov (MOST) surface "
                             "exchange + Farquhar photosynthesis-stomata coupling.  "
                             "--no-land-diurnal-surface reverts to a constant bulk "
                             "coefficient + soil-only beta.")
    parser.add_argument("--elev-bands", dest="land_elev_bands",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="Sub-grid elevation-band snow for multilayer+CLM land "
                             "(OFF by default): re-partition precip phase / melt over "
                             "sub-grid elevation bands (CLM STD_ELEV) so warm cells "
                             "keep bright snow on cold high fractions -- fixes the "
                             "high-elevation / perennial-snow warm-albedo bias.")
    parser.add_argument("--warm-start-soil", dest="warm_start_soil",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="Warm-start the land soil at the atmosphere's "
                             "lat-structured near-surface air temperature (t=0) "
                             "instead of the uniform 280 K default.  The uniform "
                             "default starts tropical land soil ~18 K too cold, "
                             "and the slow multilayer soil takes months to spin "
                             "up — dragging global near-surface air T down. "
                             "Default off (byte-identical); recommended ON for a "
                             "faster, more realistic land spin-up.")
    parser.add_argument("--carbon-ic", dest="carbon_ic", type=str, default="",
                        help="Spun-up land carbon IC: path to a "
                             "global_carbon_ic.npz finidat "
                             "(scripts/data/build_global_carbon_ic.py).  With "
                             "multilayer + differland carbon, the coupled run "
                             "INGESTS the seeded 8-pool per-cell CarbonState + the "
                             "per-cell permafrost phi INSTEAD of cold-starting "
                             "carbon (starts at the mapped equilibrium; maintains "
                             "the seeded permafrost SOC).  Requires a run grid "
                             "matching the finidat (STRICT grid-match).  Default "
                             "(unset): cold-start carbon.")
    parser.add_argument("--stomata", dest="stomata",
                        action=argparse.BooleanOptionalAction, default=True,
                        help="STOMATAL CONDUCTANCE control of land "
                             "evapotranspiration (StomataConfig.enabled).  DEFAULT "
                             "ON for realistic land ET; --no-stomata => land ET is "
                             "limited only by the bucket/Richards soil-moisture "
                             "beta (no physiological control).  ON => the "
                             "effective beta is further "
                             "limited by stomatal conductance: with the DifferLand "
                             "carbon scheme (--preset slab_carbon) it is the "
                             "CO2-COUPLED Farquhar + Ball-Berry/Medlyn solver "
                             "(transpiration responds to atmospheric CO2 via "
                             "forcing.co2_ppmv); without carbon it is the Jarvis "
                             "multiplicative model (no CO2).  Soil moisture still "
                             "depletes dynamically (bucket dW/dt=P-E / Richards "
                             "theta).  Recommended ON for realistic land ET.")
    parser.add_argument("--ocean-nlev", type=int, default=20,
                        help="3D ocean vertical levels (--ocean dynamic)")
    parser.add_argument("--ocean-dt", type=float, default=300.0,
                        help="3D ocean SUBSTEP dt [s] (--ocean dynamic); the "
                             "coupler substeps the ocean at this dt within each "
                             "coupling_dt (never step the 3D ocean at 3600 s)")
    parser.add_argument("--ocean-H-max", type=float, default=5500.0,
                        help="Max ocean depth [m] (--ocean dynamic)")
    parser.add_argument("--ocean-ic", default="rest",
                        choices=["rest", "woa", "qobs", "deepmip_eocene"],
                        help="3D ocean initial condition (--ocean dynamic): "
                             "'rest' = idealized aquaplanet rest state; 'qobs' = "
                             "rest with the APE Qobs SST profile (MPAS ocean); "
                             "'deepmip_eocene' = DeepMIP Eocene warm deep ocean "
                             "(Lunt et al. 2026 Sect. 2.4; MPAS ocean); 'woa' = "
                             "WOA18 reanalysis T/S + WOA-derived continents "
                             "(realistic cold start; f_land co-derived from the "
                             "same ocean mask, land tile enabled)")
    parser.add_argument("--ocean-vertical-mixing", default=None,
                        choices=["kpp", "tke"],
                        help="3D ocean vertical mixing (--ocean dynamic --grid "
                             "voronoi only). Unset = the lane's own closure "
                             "(KPP on MPAS); 'tke' = the OMIP MPAS production "
                             "NEMO ORCA1 zdftke card (prognostic TKE)")
    parser.add_argument("--ice-freeze-scheme", default=None,
                        choices=["constant", "linear_S", "unesco"],
                        help="Freezing point of the sea for the ice (--ocean "
                             "dynamic only). Unset = unesco, from the surface "
                             "salinity; constant = fixed -1.8 C, the default "
                             "until #3483, to reproduce older runs")
    parser.add_argument("--ocean-tracer-dt-level-ratio", type=float, nargs="+",
                        default=None,
                        help="Depth-dependent tracer time step (--ocean dynamic "
                             "--grid voronoi only; MITgcm dTtracerLev): one "
                             "ratio per ocean level, tracer dt = ocean dt x "
                             "ratio; first value 1, all >= 1. Unset = off. "
                             "Spin-up only: not conservative where the ratio "
                             "varies between levels")
    parser.add_argument("--woa-t-path",
                        default="data/woa18/woa18_decav_t00_01.nc",
                        help="WOA18 temperature file (--ocean-ic woa)")
    parser.add_argument("--woa-s-path",
                        default="data/woa18/woa18_decav_s00_01.nc",
                        help="WOA18 salinity file (--ocean-ic woa)")
    parser.add_argument("--ocean-restore-sst-tau-days", type=float, default=0.0,
                        help="3D ocean (--ocean dynamic --ocean-ic woa): Newtonian "
                             "relaxation timescale [days] for the surface "
                             "temperature toward the WOA initial state. 0 = off. "
                             "Anchors the surface against the cold-start drift "
                             "during the coupled spin-up (the gustiness fix alone "
                             "is insufficient; ~30 d is a moderate start).")
    parser.add_argument("--ocean-restore-sss-tau-days", type=float, default=0.0,
                        help="3D ocean (--ocean dynamic --ocean-ic woa): Newtonian "
                             "relaxation timescale [days] for the surface salinity "
                             "toward the WOA initial state. 0 = off.")
    parser.add_argument("--ocean-grid", default="",
                        help="Give the 3-D dynamic ocean a DISTINCT lat-lon grid "
                             "as 'latlon:<resolution>' (e.g. latlon:48), coupled "
                             "to the atmosphere via the conservative cross-grid "
                             "remap. REQUIRED to run --ocean dynamic on a "
                             "cubed_sphere or gaussian atmosphere (the cube/"
                             "spectral 3-D ocean dycore does not exist, so the "
                             "ocean lives on a lat-lon grid). Empty (default) "
                             "keeps the ocean co-located on the atmosphere grid "
                             "(latlon/voronoi).")
    parser.add_argument("--tripole-mesh", default=None,
                        help="NEMO eORCA mesh_mask file (e.g. "
                             "data/grids/eORCA1.2_mesh_mask.nc).  When set with "
                             "--ocean dynamic, the 3D ocean runs on the TRIPOLE "
                             "grid (a DIFFERENT grid from the lat-lon atmosphere) "
                             "coupled via the Phase-2 cross-grid conservative "
                             "remap, using the OMIP-validated cold-start recipe. "
                             "The land mask + bathymetry come from this file.")
    parser.add_argument("--gm-implicit-k33", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Tripole and MPAS ocean. Vertical part of Redi mixing in the implicit vertical "
                             "solve (default where the vertical mixing is implicit); "
                             "--no-gm-implicit-k33 names the explicit form of runs "
                             "before #3468, which is unstable in thin top layers.")
    parser.add_argument("--ocean-normalize-freshwater", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="MPAS ocean (--grid voronoi). Remove the global mean of the water the "
                             "ocean receives, as in forced ocean runs. In a coupled run this makes "
                             "or destroys water; it names runs before #3438.")
    parser.add_argument(
        "--fold-convention", default="auto",
        choices=["auto", "n_lon-1-i", "(n_lon-i)%n_lon"],
        help="Tripole T-fold seam origin (default auto). 'auto' raises on a "
             "genuinely ambiguous (near-constant) fold row; pass the convention "
             "explicitly for such a mesh ('n_lon-1-i' halo-inclusive eORCA1.2, "
             "'(n_lon-i)%%n_lon' de-haloed eORCA025).")

    # Carbon
    parser.add_argument("--co2-init", type=float, default=415.0,
                        help="Initial CO2 concentration [ppmv]")

    # Devices
    parser.add_argument(
        "--n-devices", type=int, default=None, metavar="N",
        help="Number of GPUs to use (default: auto-select largest valid count)",
    )

    parser.add_argument("--resume", action="store_true",
                        help="Resume from the latest checkpoint in --output "
                             "(atm checkpoint_day_NNNN.npz + coupled "
                             "coupled_day_NNNN.npz), continuing the integration "
                             "from that day instead of the initial condition. "
                             "Enables job-chained multi-month equilibration of "
                             "the dynamic 3D ocean (ckpt v2). No checkpoint "
                             "present => starts fresh.")
    parser.add_argument("--max-wallclock-hours", type=float, default=0.0,
                        help="Wallclock budget (hours): checkpoint and exit "
                             "cleanly before this elapsed time so SLURM does "
                             "not kill the job mid-step (0=off). Set it just "
                             "under the SLURM --time so the next --resume link "
                             "picks up the exact end state.")

    return parser

# Heavy multi-tracer microphysics whose FULLY-FUSED coupled spectral graph
# (scheme + convection + turbulence + GWD + clouds + spectral transforms +
# ocean coupling in one lax.scan at production nlev) overruns XLA-CPU LLVM
# codegen and SIGSEGVs during compile (confirmed 2026-07-22: nlev=10 and
# bare-scheme compile; the full nlev=20 stack crashes). Warm-rain kessler
# stays well under the limit and gives the same equator-to-pole SST structure.
_SPECTRAL_HEAVY_MICRO = frozenset(
    {"morrison", "thompson", "p3", "sdm", "seifert_beheng", "fast_sbm",
     "icon_graupel", "icon_cloudice", "icon_cloudice2mom", "icon_aes_graupel",
     "thompson_aerosol"})

def resolve_coupled_microphysics(grid: str, microphysics: str | None):
    """Resolve the per-grid microphysics default for a coupled run.

    ``microphysics is None`` means the user did not pass ``--microphysics``:
    default to ``kessler`` on the spectral/gaussian path (the heavy
    double-moment default is intractable for XLA-CPU codegen there — see
    ``_SPECTRAL_HEAVY_MICRO``) and ``morrison`` elsewhere.  An explicit choice
    is always honored; a heavy explicit choice on the spectral path returns an
    ``"explicit_heavy_warn"`` action so ``main`` can warn about the codegen
    risk.  Returns ``(resolved_scheme, action)`` where action is one of
    ``"kept"`` / ``"defaulted_kessler"`` / ``"defaulted_morrison"`` /
    ``"explicit_heavy_warn"``.
    """
    if microphysics is None:
        if grid == "gaussian":
            return "kessler", "defaulted_kessler"
        return "morrison", "defaulted_morrison"
    if grid == "gaussian" and microphysics in _SPECTRAL_HEAVY_MICRO:
        return microphysics, "explicit_heavy_warn"
    return microphysics, "kept"

def require_forcing_files(args) -> None:
    """Refuse an external forcing channel with no file, loudly.

    Mirrors run_amip._postprocess_args: the ozone loader substitutes its
    reference profile when the path is empty (``use_reference_if_missing``),
    so an omitted ``--ozone-file`` would run DIFFERENT ozone silently.
    """
    if args.ozone_forcing == "external" and not args.ozone_file:
        raise SystemExit("--ozone-file is required with --ozone-forcing external")
    if args.solar_source != "constant" and not args.solar_file:
        raise SystemExit("--solar-file is required with --solar-source "
                         f"{args.solar_source}")
    if args.ghg_forcing == "external" and not args.ghg_file:
        raise SystemExit("--ghg-file is required with --ghg-forcing external")
    if args.aerosol_forcing == "external" and not args.aerosol_file:
        raise SystemExit("--aerosol-file is required with --aerosol-forcing external")

def main(argv=None, *, build_only=False):
    """Run a coupled experiment.  ``build_only`` stops after the driver is
    constructed and returns it (deck tests build every committed deck this way
    without integrating)."""
    parser = build_parser()
    main_only = _amip_main_only_dests(parser)
    base_defaults = {d: parser.get_default(d) for d in main_only}

    # Two-pass parse so a --config file supplies defaults that explicit CLI
    # flags still override (precedence: CLI > config file > parser default).
    pre, _ = parser.parse_known_args(argv)
    if pre.config is not None:
        from legoesm.driver.run_config_yaml import load_yaml_config
        parser.set_defaults(**load_yaml_config(
            pre.config, parser, example_keys=_COUPLED_EXAMPLE_KEYS,
            renamed_keys=_COUPLED_RENAMED_KEYS))

    args = parser.parse_args(argv)
    if args.turbulence == "icon_vdiff":
        raise ValueError("icon_vdiff: coupled surface handback exports fluxes "
                         "without tile exchange conductances and skin state")
    ignored = [d for d in main_only if getattr(args, d) != base_defaults[d]]
    if ignored:
        raise SystemExit(
            f"run_amip-only option(s) {ignored} have no effect on the coupled "
            "lane (their handling lives in run_amip's own main / post-parse "
            "step); drop them or spell the setting out.")

    if not build_only:
        # Persistent cross-process XLA compile cache (GPU/TPU; CPU-gated off
        # unless LEGOESM_ALLOW_CPU_COMPILE_CACHE=1; opt-out via
        # LEGOESM_JIT_CACHE_DIR="").  Idempotent; runs before any JIT compile.
        from legoesm.core.backend import enable_persistent_compile_cache
        enable_persistent_compile_cache()

    # --minimal-physics: collapse the full-physics defaults to a cheap
    # idealized atmosphere (gray radiation + SBM convection only).  Applied
    # AFTER parsing so it cleanly overrides whatever the per-scheme defaults
    # are, without fighting argparse precedence.
    # Per-grid microphysics default (2026-07-22 audit): see
    # resolve_coupled_microphysics.  Resolve BEFORE --minimal-physics (which
    # forces 'none' regardless).
    args.microphysics, _micro_action = resolve_coupled_microphysics(
        args.grid_type, args.microphysics)
    if _micro_action == "defaulted_kessler":
        logger.info(
            "  Microphysics: defaulting to 'kessler' on the spectral path "
            "(the coupled double-moment graph exceeds XLA-CPU codegen at "
            "production nlev). Pass --microphysics explicitly to override.")
    elif _micro_action == "explicit_heavy_warn":
        logger.warning(
            "  --microphysics %s on the spectral/gaussian coupled path builds "
            "a very large fused graph; it compiles at reduced nlev / physics "
            "but can SIGSEGV in XLA-CPU codegen at production nlev. If it "
            "crashes, lower --nlev, drop physics, use --microphysics kessler, "
            "or run double-moment microphysics on the MPAS/cube backend.",
            args.microphysics)

    if args.minimal_physics:
        args.radiation = "gray"
        args.turbulence = "none"
        args.gravity_wave_drag = "none"
        args.clouds = "none"
        args.microphysics = "none"
        args.unfused_radiation = False
        args.rad_update_steps = 1
        args.ocean = "slab"          # cheap single-layer slab for idealized runs

    # Atmosphere IC default is GRID-AWARE: ic="standard" (the realistic
    # lapse-rate troposphere + cold stratosphere) is wired for BOTH --grid
    # latlon AND cubed_sphere (validated: CWV ~17/30 kg/m2, precip ~1.5/3.3
    # mm/day, stable; vs the uniform ic="default" scaffold's CWV ~84, precip
    # ~0).  spectral has no grid-space T Field; mpas supports ic="standard"
    # (flat topography only) but its default stays the uniform start unless a
    # deck selects it.  An explicit --ic standard on an unsupported grid still raises
    # loudly in ExperimentConfig.validate_strict (no silent degrade).
    if args.ic is None:
        args.ic = ("standard" if args.grid_type in ("latlon", "cubed_sphere")
                   else "default")

    # Coupling-interval guard (dynamic 3D ocean): diag_days sets the integration
    # SEGMENT length, and the atm<->ocean coupler (_segment_hook) — which steps
    # the ocean and refreshes the SST the atmosphere sees — fires ONCE PER
    # SEGMENT.  So diag_days IS the coupling interval.  A large diag_days lets
    # the atmosphere integrate many days on a FIXED (stale) SST, which overheats
    # the column and goes unstable (measured: --diag-days 20 -> column-T 258.9K,
    # max_v 28.6, NaN by ~day 40; --diag-days 10 stays at 252.7K, stable).  Clamp
    # to a tight coupling cadence for the dynamic ocean so infrequent-output runs
    # don't silently loosen the coupling.  (Proper fix: a coupling interval
    # independent of the output interval in model_driver's segment-length calc.)
    _clamped = clamp_coupling_diag_days(args.ocean, args.diag_days)
    if _clamped != args.diag_days:
        logger.warning(
            "--diag-days %d is too loose for --ocean dynamic (diag_days sets the "
            "atm-ocean coupling interval); clamping to %d to keep the coupling "
            "tight and avoid the stale-SST overheating instability.",
            args.diag_days, _clamped)
        args.diag_days = _clamped

    # Unfused radiation only engages when rad_update_steps > 1 (the host-loop
    # dispatch in _run_compiled requires it).  Make the no-op EXPLICIT rather
    # than silently falling back to the fused path.
    if args.unfused_radiation and args.rad_update_steps <= 1:
        logger.warning(
            "--unfused-radiation requires --rad-update-steps>1; got %d. "
            "Disabling unfused radiation (would silently no-op).",
            args.rad_update_steps,
        )
        args.unfused_radiation = False

    logger.info("=" * 60)
    logger.info("  legoESM Coupled ESM")
    logger.info("=" * 60)
    logger.info(f"  Preset:     {args.preset}")
    logger.info(f"  Resolution: C{args.resolution}/L{args.nlev}")
    logger.info(f"  Days:       {args.days}")
    logger.info(f"  Radiation:  {args.radiation}"
                + (" (unfused)" if args.unfused_radiation else ""))
    _full_suite = (
        args.radiation == "rrtmgp" and args.convection != "none"
        and args.turbulence != "none" and args.gravity_wave_drag != "none"
        and args.clouds != "none" and args.microphysics != "none"
    )
    _suite_tag = (
        "  [full CMIP6 suite]" if _full_suite
        else "  [MINIMAL]" if args.minimal_physics else "  [custom]"
    )
    logger.info(
        "  Physics:    conv=%s turb=%s gwd=%s clouds=%s micro=%s%s"
        % (args.convection, args.turbulence, args.gravity_wave_drag,
           args.clouds, args.microphysics, _suite_tag)
    )
    logger.info(f"  Ocean:      slab/{args.ocean}"
                + ("  (deep restoring)" if args.ocean == "two_layer" else ""))
    logger.info(f"  Experiment: {args.experiment or '(idealized/constant)'}"
                f"  start_year={args.start_year}")
    logger.info(f"  CMIP out:   {args.cmip_output}"
                + (f" @ {args.cmip_resolution_deg}deg" if args.cmip_output else ""))
    logger.info(f"  Devices:    {args.n_devices if args.n_devices is not None else 'auto'}")
    logger.info(f"  Backend:    {jax.default_backend()}")
    logger.info(f"  X64:        {jax.config.jax_enable_x64}")
    logger.info("=" * 60)

    # Build configs
    from legoesm.driver.config import (
        DycoreConfig,
        ExperimentConfig,
        GridConfig,
        OutputConfig,
    )
    from legoesm.driver.coupled_config import PRESETS
    from legoesm.ocean.simple_ocean import SimpleOceanConfig

    require_forcing_files(args)
    atm_config = _coupled_atm_config(args)
    # (--params is applied AFTER coupled_cfg / coupler_config are built, just
    # before driver construction, so it can reach every component's config —
    # see the calibration block below; issue #691.)

    # Build coupled config from preset with overrides.  The ocean_config is
    # ALWAYS overridden from --ocean so the coupled default is the two_layer
    # slab (the presets all set a single-layer mode="slab"); two_layer enables
    # deep-layer restoring (a cold reservoir that damps SST drift) — the most
    # ocean physics the coupled slab supports.  Every preset holds a
    # SimpleOceanConfig, so replacing it is type-safe.
    # Coupled slab ocean on gaussian(spectral) IS wired (A2): _build_atm_forcing
    # synthesizes the spectral coefficient state to grid, and _run_spectral
    # recomputes + stashes the surface net radiation at the daily coupling
    # boundary.  A 3-D DYNAMIC ocean on the spectral grid is ALSO wired now, on
    # a DISTINCT lat-lon ocean grid (--ocean-grid latlon:<res>), coupled through
    # the SAME conservative cross-grid remap the cube atm uses: the Gaussian
    # grid exposes quadrature-consistent latitude cell edges (GaussianGrid.lat_v)
    # so make_grid_remapper hits the regular-lat-lon overlap branch.  A
    # co-located spectral 3-D ocean stays idealized; cubed_sphere / latlon /
    # voronoi(MPAS) support the dynamic ocean too.
    overrides = {"couple_surface_fluxes": args.couple_surface_fluxes,
                 "atm_owns_surface": args.atm_owns_surface}
    ocean_grid_obj = None   # None => ocean co-located on the atm grid (no remap)
    # A cubed-sphere OR gaussian(spectral) atmosphere drives a 3-D ocean ONLY on
    # a DISTINCT lat-lon ocean grid (--ocean-grid latlon:<res>), coupled via the
    # conservative cross-grid remap (neither has a co-located 3-D ocean dycore).
    _xgrid_ocean = args.ocean == "dynamic" and args.grid_type in (
        "cubed_sphere", "gaussian")
    if _xgrid_ocean and not args.ocean_grid:
        raise SystemExit(
            f"--ocean dynamic on --grid {args.grid_type} requires a distinct lat-lon "
            "ocean grid: pass --ocean-grid latlon:<resolution> (e.g. "
            f"latlon:48). The {args.grid_type} atmosphere couples to the lat-lon 3-D "
            "ocean via the conservative cross-grid remap; a co-located 3-D "
            f"ocean dycore for --grid {args.grid_type} does not exist.")
    if args.gm_implicit_k33 is not None and not (
            args.ocean == "dynamic" and (args.tripole_mesh or args.grid_type == "voronoi")):
        raise SystemExit("--gm-implicit-k33 is wired for the tripole and the MPAS ocean only "
                         "(--ocean dynamic with --tripole-mesh or --grid voronoi).")
    if args.ocean_normalize_freshwater and not (
            args.ocean == "dynamic" and args.grid_type == "voronoi"):
        raise SystemExit("--ocean-normalize-freshwater is wired for the MPAS dynamic "
                         "ocean only (--ocean dynamic --grid voronoi).")
    if args.ocean_vertical_mixing is not None and not (
            args.ocean == "dynamic" and args.grid_type == "voronoi"):
        raise SystemExit("--ocean-vertical-mixing is wired for the MPAS dynamic "
                         "ocean only (--ocean dynamic --grid voronoi).")
    if args.ocean_tracer_dt_level_ratio is not None and not (
            args.ocean == "dynamic" and args.grid_type == "voronoi"):
        raise SystemExit("--ocean-tracer-dt-level-ratio is wired for the MPAS "
                         "dynamic ocean only (--ocean dynamic --grid voronoi).")
    if args.ice_freeze_scheme is not None and args.ocean != "dynamic":
        raise SystemExit("--ice-freeze-scheme needs --ocean dynamic: a slab ocean has no "
                         "salinity, its ice freezes at the fixed -1.8 C.")
    if args.ocean != "dynamic" and args.ocean_ic in ("qobs", "deepmip_eocene"):
        raise SystemExit(f"--ocean-ic {args.ocean_ic} starts the 3-D ocean; it needs --ocean dynamic.")
    if args.ocean == "dynamic":
        # Prognostic 3D LatLonCGridOceanModel.  Grid configurations:
        #   * SHARED lat-lon (default): the ocean lives on the atmosphere's
        #     lat-lon grid (no remap).  --grid latlon.
        #   * DISTINCT lat-lon (--ocean-grid latlon:<res>): the ocean runs on a
        #     separate lat-lon grid, coupled via the cross-grid conservative
        #     remap — REQUIRED for a cube/spectral atmosphere.
        #   * TRIPOLE (--tripole-mesh): the eORCA tripole ocean grid.
        if args.grid_type not in ("latlon", "voronoi") and not _xgrid_ocean:
            raise SystemExit(
                "--ocean dynamic requires --grid latlon / voronoi (co-located "
                "ocean), or a cube/gaussian atmosphere with an explicit "
                "--ocean-grid latlon:<res>; got --grid "
                f"{args.grid_type} with --ocean-grid {args.ocean_grid!r}.")
        overrides["ocean_mode"] = "dynamic"
        if args.ocean_grid:
            # Build the distinct lat-lon ocean grid (cross-grid coupling).
            if not args.ocean_grid.startswith("latlon:"):
                raise SystemExit(
                    "--ocean-grid must be 'latlon:<resolution>' (the only "
                    f"distinct 3-D ocean grid); got {args.ocean_grid!r}.")
            try:
                _ocean_res = int(args.ocean_grid.split(":", 1)[1])
            except ValueError:
                raise SystemExit(
                    f"--ocean-grid resolution must be an int; got "
                    f"{args.ocean_grid!r}.")
            from legoesm.grids.latlon import create_latlon_grid
            ocean_grid_obj = create_latlon_grid(_ocean_res)
            logger.info(
                "  Ocean grid: DISTINCT lat-lon %dx%d; %s atm -> lat-lon ocean "
                "conservative cross-grid remap",
                ocean_grid_obj.n_lat, ocean_grid_obj.n_lon, args.grid_type)
        if args.tripole_mesh and args.grid_type != "latlon":
            # --tripole-mesh is a lat-lon-atm option (the eORCA tripole ocean
            # couples to a lat-lon atmosphere via the cross-grid remap); reject
            # it up front with a clear message rather than failing later in the
            # cross-family remapper (codex LOW).
            raise SystemExit(
                "--tripole-mesh requires --grid latlon (the tripole ocean "
                f"couples to a lat-lon atmosphere); got --grid {args.grid_type}.  "
                "Drop --tripole-mesh for the co-located voronoi MPAS ocean.")
        if args.grid_type == "voronoi":
            # The MPAS ocean builds its config from the OMIP NEMO-match recipe
            # inside _init_mpas_dynamic_ocean; only the idealized stratified rest
            # cold start is wired (a WOA cold start on the unstructured mesh —
            # woa_ocean_mask/partial cells — is a follow-up).  ocean_config and
            # ocean_ic='woa' are lat-lon-only.
            if args.ocean_ic not in ("rest", "qobs", "deepmip_eocene"):
                raise SystemExit(
                    "--ocean dynamic --grid voronoi is wired for the stratified "
                    "rest cold starts only (--ocean-ic rest|qobs|deepmip_eocene); the WOA cold "
                    "start on the MPAS Voronoi mesh is a follow-up.")
        elif args.ocean_ic in ("qobs", "deepmip_eocene"):
            raise SystemExit(f"--ocean-ic {args.ocean_ic} is wired for the MPAS ocean "
                             "(--grid voronoi) only.")
        else:
            from legoesm.ocean.state import LatLonCGridOceanConfig
            overrides["ocean_config"] = LatLonCGridOceanConfig()
        overrides["ocean_nlev"] = args.ocean_nlev
        overrides["ocean_dt_s"] = args.ocean_dt
        overrides["ocean_H_max_m"] = args.ocean_H_max
        overrides["ocean_ic"] = args.ocean_ic
        overrides["ocean_vertical_mixing"] = args.ocean_vertical_mixing
        if args.gm_implicit_k33 is not None and args.grid_type == "voronoi":
            overrides["mpas_gm_implicit_k33"] = args.gm_implicit_k33
        overrides["mpas_normalize_freshwater"] = args.ocean_normalize_freshwater
        if args.ice_freeze_scheme is not None:
            overrides["ice_freeze_scheme"] = args.ice_freeze_scheme
        if args.ocean_tracer_dt_level_ratio is not None:
            overrides["ocean_tracer_dt_level_ratio"] = tuple(
                args.ocean_tracer_dt_level_ratio)
        # WOA surface restoring (coupled spin-up anchor); 0 => off => unchanged.
        overrides["ocean_restore_sst_tau_days"] = args.ocean_restore_sst_tau_days
        overrides["ocean_restore_sss_tau_days"] = args.ocean_restore_sss_tau_days
        if (args.ocean_restore_sst_tau_days > 0.0
                or args.ocean_restore_sss_tau_days > 0.0):
            if args.ocean_ic != "woa":
                raise SystemExit(
                    "--ocean-restore-*-tau-days requires --ocean-ic woa "
                    "(the restoring target is the WOA climatology).")
            logger.info("  3D-ocean WOA restoring: SST tau=%.1f d, SSS tau=%.1f d",
                        args.ocean_restore_sst_tau_days,
                        args.ocean_restore_sss_tau_days)
        if args.tripole_mesh:
            # Build the tripole geometry from the NEMO mesh and pass it as a
            # DISTINCT ocean grid (make_grid_remapper builds the atm<->tripole
            # cross-grid remap; _init_tripole_dynamic_ocean clones the OMIP
            # cold-start recipe and reads mask+bathy from this same mesh).
            from legoesm.grids.tripole import create_tripole_grid
            ocean_grid_obj = create_tripole_grid(
                args.tripole_mesh, fold_convention=args.fold_convention)
            overrides["tripole_mesh_path"] = args.tripole_mesh
            if args.gm_implicit_k33 is not None:
                overrides["tripole_gm_implicit_k33"] = args.gm_implicit_k33
            logger.info(f"  Ocean grid: TRIPOLE from {args.tripole_mesh} "
                        f"({ocean_grid_obj.n_lat}x{ocean_grid_obj.n_lon}); "
                        f"atm lat-lon -> tripole cross-grid remap")
        if args.ocean_ic == "woa":
            # Realistic WOA cold start: observed T/S + WOA-derived continents.
            overrides["woa_t_path"] = args.woa_t_path
            overrides["woa_s_path"] = args.woa_s_path
            # Co-derive the atmosphere land fraction from the SAME ocean mask
            # and enable a land tile over the continents (f_land>0 with
            # land_mode='none' would try to run an unused land model).  Under
            # --atm-owns-surface the partition is the atmosphere's land mask
            # with the ocean's dry cells as land (the driver's land-fraction
            # hook), read by the coupler as f_land_mode='analytical'.
            if not args.atm_owns_surface:
                overrides["f_land_mode"] = "from_ocean"
            # Select the land surface model (coupler dispatches on the config
            # type: MultiLayerLandConfig -> Richards column tile, else slab).
            # woa defaults to slab when --land-scheme is unset.
            overrides.update(land_scheme_overrides(args.land_scheme or "slab"))
            # With real continents the atmospheric radiative surface boundary
            # SHOULD be the tile-blended (land+ocean) skin T / albedo, not the
            # ocean SST everywhere (else land cells radiate at the dynamic-ocean
            # SST; codex MED): --couple-surface-radiation, on by default here,
            # applied below.
    elif args.ocean == "two_layer":
        overrides["ocean_config"] = SimpleOceanConfig(
            mode="two_layer", h_mix=args.ocean_h_mix, restore_deep=True,
            # The SLAB/two-layer ocean uses its own bulk scheme (default MOST);
            # the prognostic 3D ocean is what gets COARE on the coupler tile.
            # thermo_convention keeps the slab heat-budget turbulent fluxes
            # constant-set-consistent with the atmosphere surface layer.
            bulk_scheme=args.slab_bulk_scheme,
            gustiness_w_zi=args.surface_gustiness_zi,   # None = scheme-native
            thermo_convention=args.bulk_thermo_convention,
            q_flux_path=args.ocean_qflux_path,
        )
        overrides["ocean_mode"] = "two_layer"
    else:
        overrides["ocean_config"] = SimpleOceanConfig(
            mode=args.ocean, h_mix=args.ocean_h_mix,
            bulk_scheme=args.slab_bulk_scheme,
            gustiness_w_zi=args.surface_gustiness_zi,   # None = scheme-native
            thermo_convention=args.bulk_thermo_convention,
            q_flux_path=args.ocean_qflux_path,
        )
        # ocean_mode log label (fixed/slab -> "slab").
        overrides["ocean_mode"] = "slab"
    if args.co2_init != 415.0:
        overrides["co2_ppmv_init"] = args.co2_init

    # Spatial land parameters: CLM reference map (real PFT + soil) by default.
    overrides["land_param_source"] = args.land_params
    if args.land_params == "clm":
        overrides["use_pft"] = True
    overrides["land_diurnal_surface"] = args.land_diurnal_surface
    overrides["land_elev_bands"] = args.land_elev_bands
    # Spun-up land carbon IC (finidat): honoured when land is multilayer +
    # differland (validated in the driver); unset => cold-start carbon.
    if getattr(args, "carbon_ic", ""):
        overrides["carbon_ic_path"] = args.carbon_ic
    overrides["transient_land_cover"] = args.transient_land_cover
    overrides["land_cover_surfdata"] = args.land_cover_surfdata
    if getattr(args, "geography", ""):
        # the geography is the one land mask: the coupler reads the atmosphere's
        overrides["f_land_mode"] = "analytical"

    # Explicit --land-scheme overrides the preset's land model for ANY ocean mode
    # (the woa branch already applied its own default above; re-applying the same
    # explicit value is idempotent). Unset -> keep the preset's land choice.
    if args.land_scheme is not None:
        overrides.update(land_scheme_overrides(args.land_scheme))

    coupled_cfg = apply_couple_surface_radiation(
        PRESETS[args.preset](**overrides), args)
    # Runoff resolves against the EFFECTIVE land config (preset OR --land-scheme).
    coupled_cfg = apply_land_runoff_scheme(coupled_cfg, args.land_runoff_scheme)
    coupled_cfg = apply_land_two_layer_soil(coupled_cfg, args.land_two_layer_soil)

    # Land snow-albedo feedback + lat-varying vegetation albedo (opt-in): the
    # presets build the land config with snow_albedo_feedback=False, which holds
    # land at a constant 0.2 — too dark over snow-covered high-latitude land.
    # Enabling it activates the surface_albedo veg-by-latitude + snow-brightening
    # scheme (both slab and multilayer land read config.snow_albedo_feedback).
    if (getattr(args, "snow_albedo_feedback", False)
            and coupled_cfg.land_mode != "none"
            and coupled_cfg.land_config is not None):
        coupled_cfg = coupled_cfg._replace(
            land_config=coupled_cfg.land_config._replace(
                snow_albedo_feedback=True))
        logger.info("  Land albedo: snow-albedo feedback + lat-varying "
                    "vegetation albedo ENABLED")

    # Land surface bulk-flux scheme (default MOST): wire --land-bulk-scheme onto
    # the LandConfig / MultiLayerLandConfig so the land tile computes its
    # turbulent fluxes with Monin-Obukhov similarity (land roughness, no ocean
    # Charnock) instead of the legacy constant coefficients.  The land model
    # already carries dynamic water pools + dryness-limited ET (bucket / Richards
    # soil moisture), so MOST + the soil-moisture stress gives a physical
    # land-atmosphere flux.  The config-level default stays "constant" (other
    # callers / tests byte-identical); only run_coupled opts into MOST.
    if (coupled_cfg.land_mode != "none"
            and coupled_cfg.land_config is not None
            and hasattr(coupled_cfg.land_config, "bulk_scheme")):
        coupled_cfg = coupled_cfg._replace(
            land_config=coupled_cfg.land_config._replace(
                bulk_scheme=args.land_bulk_scheme))
        logger.info("  Land surface flux scheme: %s (land tile; dynamic water "
                    "pools + dryness-limited ET active)", args.land_bulk_scheme)

    # Stomatal conductance (opt-in): enable physiological control of land ET so
    # transpiration is NOT just soil-moisture-limited.  compute_effective_beta
    # then routes through the CO2-coupled Farquhar+Ball-Berry/Medlyn solver when
    # the DifferLand carbon scheme is active (CO2 via forcing.co2_ppmv), else the
    # Jarvis model.  Default config keeps stomata.enabled=False (byte-identical).
    if (getattr(args, "stomata", False)
            and coupled_cfg.land_mode != "none"
            and coupled_cfg.land_config is not None
            and hasattr(coupled_cfg.land_config, "stomata")):
        coupled_cfg = coupled_cfg._replace(
            land_config=coupled_cfg.land_config._replace(
                stomata=coupled_cfg.land_config.stomata._replace(enabled=True)))
        _co2_coupled = (coupled_cfg.carbon_active
                        and coupled_cfg.carbon_land == "differland")
        logger.info("  Stomatal conductance ENABLED (%s); land ET physiologically "
                    "limited, soil moisture depletes dynamically",
                    "CO2-coupled Farquhar/Ball-Berry" if _co2_coupled
                    else "Jarvis (no CO2 — use --preset slab_carbon for "
                         "CO2-coupling)")
        if not _co2_coupled:
            logger.warning(
                "  --stomata WITHOUT the DifferLand carbon scheme: stomata use "
                "the Jarvis model (no CO2 response).  For CO2-coupled stomatal "
                "conductance use --preset slab_carbon (carbon_active + differland "
                "+ co2_tracer).")

    # Soil warm-start (opt-in): init soil at the atmosphere's lat-structured
    # near-surface air T (t=0) instead of a uniform 280 K cold start.
    if getattr(args, "warm_start_soil", False) and coupled_cfg.land_mode != "none":
        coupled_cfg = coupled_cfg._replace(warm_start_soil=True)
        logger.info("  Soil warm-start ENABLED (atm near-surface air T at t=0)")

    # Create and run driver
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver

    coupler_config = build_coupler_config(args)
    if coupler_config is not None:
        logger.info("  Surface bulk-flux scheme: %s (thermo: %s; stability: %s; "
                    "atmosphere + coupler ocean tile); convective "
                    "gustiness z_i=%s",
                    args.surface_bulk_scheme, args.bulk_thermo_convention,
                    args.surface_stability_scheme,
                    ("scheme-native" if args.surface_gustiness_zi is None
                     else f"{args.surface_gustiness_zi:.0f} m"))

    # Apply the --params calibration layer (issue #691) across EVERY component
    # config this driver builds — see apply_coupled_params (the single source
    # of truth for the atm-scalar-map / coupled-bundle split, exercised
    # directly by the unit tests and the reachability audit).
    # Sea-ice: None unless a flag asked for something, so an untouched run is
    # byte-identical (the driver builds the same default).
    ice_config = build_sea_ice_config(args)
    lake_config = None
    if getattr(args, "params", None):
        (atm_config, coupled_cfg, coupler_config, ice_config,
         lake_config) = apply_coupled_params(
            args.params, args.land_params, atm_config, coupled_cfg,
            coupler_config, ice_config)

    # Under `legoesm reproduce`: the reference run's atmosphere manifest (at
    # its output root) must carry a complete resolved-physics record, which
    # the rerun's atmosphere must resolve to before stepping.
    from legoesm.driver.restart import (
        RESOLVED_PHYSICS_KEYS,
        RUN_MANIFEST_FILENAME,
        collective_root_gate,
        collective_version_drift_gate,
        config_drift_rows,
        format_drift_rows,
        read_run_manifest,
        record_final_state_digest,
        REPRODUCE_REFERENCE_ENV,
        RUNNER_REPLAY_SPECS,
        read_companion_manifest,
        reproduce_reference_root,
        restart_version_drift,
        write_run_manifest_on_root,
    )
    ref_atm = None
    ref = reproduce_reference_root()
    if ref is not None and ref[0]["reproducibility"].get("runner_tag") == "run_coupled":
        import os
        try:
            ref_atm_path, ref_atm = read_companion_manifest(
                os.environ[REPRODUCE_REFERENCE_ENV], ref[0],
                RUNNER_REPLAY_SPECS["run_coupled"], RUN_MANIFEST_FILENAME,
                "atmosphere")
        except ValueError as exc:
            raise RuntimeError(f"reproduce: no atmosphere manifest of the "
                               f"reference run found ({exc}); refusing") from exc
        phys = ref_atm["config"].get("resolved_physics")
        if not (isinstance(phys, dict) and set(phys) == set(RESOLVED_PHYSICS_KEYS)):
            raise RuntimeError(f"reproduce: the reference atmosphere manifest "
                               f"{ref_atm_path} has no complete resolved-physics "
                               f"record; refusing")

    driver = CoupledESMDriver(
        atm_config, coupled_cfg, coupler_config=coupler_config,
        ice_config=ice_config, lake_config=lake_config,
        ocean_grid=ocean_grid_obj, output_dir=args.output,
        expected_resolved_physics=(ref_atm["config"]["resolved_physics"]
                                   if ref_atm is not None else None),
        atm_manifest_runner_tag="run_coupled",
    )
    if build_only:
        return driver

    # --resume continues from the latest checkpoint in --output.  Its code
    # check runs before setup() (it needs only the checkpoint and the
    # manifest beside it), so other code is refused before the model is built.
    ckpt = None
    if getattr(args, "resume", False):
        ckpt, _tok = _find_latest_checkpoint(args.output)
        if ckpt is not None:
            _ck = Path(ckpt)
            collective_version_drift_gate(
                lambda: restart_version_drift(_ck, [_ck.parent]),
                f"checkpoint {_ck}")

    t0 = time.time()
    driver.setup()
    t_setup = time.time() - t0
    logger.info(f"Setup completed in {t_setup:.1f}s")

    # --resume: setup() has already rebuilt the IC + ocean geometry + WOA
    # restoring targets deterministically; the load overwrites the prognostic
    # state with the saved day-N values (the coupled file is named from the
    # loaded atmosphere day).  Before the coupled record is written, so a
    # refused resume (no coupled checkpoint) leaves the directory's record
    # as it was.
    start_step, start_day = 0, None
    if getattr(args, "resume", False):
        if ckpt is None:
            logger.info("  --resume: no checkpoint in %s; starting fresh",
                        args.output)
        else:
            start_step, start_day = _resume_from_checkpoint(
                driver, args, ckpt, getattr(atm_config, "start_day", 0.0))

    # Coupled run manifest, written after setup so it records the component
    # configs the driver resolved there (config.resolved_physics), with every
    # config this driver was built from.  The atmosphere's own manifest,
    # written by its ModelDriver in setup, sits at the output root.  A failed
    # write (or a reproduce / continuation refusal) aborts the run.  The
    # atmosphere entry is the atmosphere's own resolved snapshot (the config
    # its manifest records), so "auto" settings appear as the values setup
    # resolved them to.
    coupled_manifest = write_run_manifest_on_root(
        driver.output_dir / "coupled",
        {"runner": "run_coupled", "atmosphere": driver._atm._input_config,
         "coupled": coupled_cfg, "coupler": coupler_config,
         "sea_ice": ice_config, "lake": lake_config, "cli_args": vars(args)},
        config_kind="coupled",
        runner_tag="run_coupled",
        rng_seeds={"master": int(atm_config.seed)},
        resolved_physics=driver.resolved_component_configs(),
    )
    if ref_atm is not None:
        def _same_atmosphere():
            here = driver.output_dir / RUN_MANIFEST_FILENAME
            rows = config_drift_rows(
                ref_atm["config"]["resolved_config"],
                read_run_manifest(here)["config"]["resolved_config"])
            if rows:
                raise RuntimeError(
                    f"reproduce: the rerun's atmosphere configuration differs "
                    f"from the reference ({len(rows)} fields); refusing:\n"
                    + format_drift_rows(rows))
        collective_root_gate(_same_atmosphere, "reproduce: atmosphere record")

    t0 = time.time()
    status = driver.run(start_step=start_step, start_day=start_day)
    t_run = time.time() - t0
    if coupled_manifest is not None and status == "COMPLETED":
        # Final digest of every non-atmosphere array a coupled checkpoint
        # saves; the atmosphere's own manifest records the atmosphere's.
        # Only for a completed run, as the atmosphere's (a wallclock stop or
        # a blowup must never become a reproducibility reference).  Best
        # effort, like the writer: the run has finished.
        try:
            arrays = driver.coupled_checkpoint_arrays()
        except Exception as exc:  # noqa: BLE001 — provenance after the run
            logger.warning(f"coupled state_digest not recorded: "
                           f"{type(exc).__name__}: {exc}")
        else:
            # Pair it with the atmosphere record's final digest (written by
            # the atmosphere's own run), so --check compares one run's pair.
            # The digest the atmosphere recorded in THIS run (a same-config
            # manifest is preserved across runs, so the file may hold an
            # older one).  Always written ({} = no pair), so a pair from an
            # earlier segment never sits beside this run's digest.
            atm_digest = driver._atm.final_state_digest
            record_final_state_digest(
                coupled_manifest, arrays,
                companion_digests=({RUN_MANIFEST_FILENAME: atm_digest}
                                   if atm_digest else {}))

    # Summary
    logger.info("=" * 60)
    logger.info(f"  Status: {status}")
    logger.info(f"  Wall time: {t_run:.1f}s ({t_run/60:.1f} min)")
    logger.info(f"  Per sim-day: {t_run / max(args.days, 1):.1f}s")

    # Final SST: slab stores T_sfc [K]; the dynamic 3D ocean stores top-level T
    # [degC] -> convert.  Use the driver's grid-agnostic accessor.  For the
    # dynamic ocean with a realistic land mask, reduce over OCEAN cells only
    # (land cells carry an inert abyssal-fill T that would cold-bias the mean).
    import numpy as _np
    sst = _np.asarray(driver._ocean_surface_KuvC()[0])
    _omask = getattr(driver, "_ocean_land_mask", None)  # 1=ocean, 0=land
    if _omask is not None:
        _wet = _np.asarray(_omask) > 0.5
        sst_red = sst[_wet] if _wet.any() else sst
    else:
        sst_red = sst
    logger.info(f"  SST final (ocean): mean={float(_np.nanmean(sst_red)):.1f}K, "
                f"range=[{float(_np.nanmin(sst_red)):.1f}, "
                f"{float(_np.nanmax(sst_red)):.1f}]K")

    if driver.coupled_diagnostics:
        d0 = driver.coupled_diagnostics[0]
        df = driver.coupled_diagnostics[-1]
        drift = df["sst_mean"] - d0["sst_mean"]
        logger.info(f"  SST drift: {drift:.2f}K over {args.days} days "
                    f"({drift / max(args.days, 1) * 365:.1f} K/yr)")
        if "co2_ppmv_mean" in df:
            logger.info(f"  CO2: {df['co2_ppmv_mean']:.1f} ppmv")

    # Ocean-circulation snapshot (dynamic 3D ocean only): the prognostic
    # currents are not in the atmosphere DiagnosticCollector, so dump the final
    # ocean state's C-grid velocities (centred to cell centres), the
    # depth-integrated transport (barotropic-streamfunction proxy), SST, and the
    # wet mask + grid to ocean_circulation.npz for the circulation figure.
    # Defensive: a diagnostic dump must never fail the run.
    if args.ocean == "dynamic" and getattr(driver, "ocean_state", None) is not None:
        try:
            os_ = driver.ocean_state
            z = driver._ocean_z_coord
            if getattr(driver, "_ocean_is_mpas", False):
                # MPAS TRiSK: the prognostic velocity is edge-normal (nEdges,
                # nlev); reconstruct cell-centred (u_east, v_north) via Perot
                # (the SAME reconstruction the coupler uses for surface currents)
                # and read cell lat/lon straight off the mesh.
                from legoesm.grids.voronoi import reconstruct_cell_velocity
                mesh = driver._ocean_grid
                u_east, v_north = reconstruct_cell_velocity(os_.u.data, mesh)
                uc = _np.asarray(u_east)         # (nCells, nlev)
                vc = _np.asarray(v_north)
                T = _np.asarray(os_.T.data)      # (nCells, nlev) [degC]
                dz = _np.asarray(getattr(z, "dz_ref", _np.ones(uc.shape[-1])))
                dz = dz.reshape(1, -1) if dz.ndim == 1 else dz
                lat = _np.degrees(_np.asarray(mesh.latCell))
                lon = _np.degrees(_np.asarray(mesh.lonCell))
            else:
                u = _np.asarray(os_.u.data)      # (nlat, nlon+1, nlev) [m/s]
                v = _np.asarray(os_.v.data)      # (nlat+1, nlon, nlev) [m/s]
                uc = 0.5 * (u[:, :-1, :] + u[:, 1:, :])   # -> cell centres
                vc = 0.5 * (v[:-1, :, :] + v[1:, :, :])
                T = _np.asarray(os_.T.data)      # (nlat, nlon, nlev) [degC]
                dz = _np.asarray(getattr(z, "dz_ref", _np.ones(u.shape[-1])))
                dz = dz.reshape(1, 1, -1) if dz.ndim == 1 else dz
                g = driver._ocean_grid
                lat = _np.degrees(_np.asarray(getattr(g, "lat")))
                lon = _np.degrees(_np.asarray(getattr(g, "lon")))
            Utr = _np.sum(uc * dz, axis=-1)      # depth-integrated zonal transport
            Vtr = _np.sum(vc * dz, axis=-1)
            _np.savez(
                Path(args.output) / "ocean_circulation.npz",
                u_sfc=uc[..., 0], v_sfc=vc[..., 0],
                speed_sfc=_np.hypot(uc[..., 0], vc[..., 0]),
                U_transport=Utr, V_transport=Vtr,
                T_sfc=T[..., 0], land_mask=_np.asarray(driver._ocean_land_mask),
                lat=lat, lon=lon,
            )
            logger.info("  Ocean circulation saved: ocean_circulation.npz "
                        f"(max sfc current {float(_np.nanmax(_np.hypot(uc[...,0], vc[...,0]))):.2f} m/s)")
        except Exception as _e:   # pragma: no cover - diagnostic only
            logger.warning(f"  Ocean-circulation dump skipped: {_e}")

    logger.info("=" * 60)

if __name__ == "__main__":
    main()
