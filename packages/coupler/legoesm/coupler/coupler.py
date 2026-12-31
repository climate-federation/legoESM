"""Main surface coupler: factory and step function.

The coupler steps all surface tiles, blends their responses, and
accumulates fluxes for asynchronous coupling. It never accesses
full atmospheric state — only AtmToSurface.
"""

from __future__ import annotations

import functools
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from legoesm.core.bulk_flux import (
    apply_gustiness,
    compute_most_fluxes,
    compute_sam_oceflx_fluxes,
    ocean_surface_q_sat,
    simple_bulk_fluxes,
    surface_flux_widths,
    surface_reference_state,
)
from legoesm.core.coupling_fields import (
    AtmToSurface,
    SurfaceToAtm,
    TileResponse,
)
from legoesm.core.field import Field
from legoesm.core.precision import get_policy
from legoesm.coupler.accumulator import (
    FluxAccumulator,
    accumulate,
    accumulator_from_flux,
    mean_accumulator,
    reset_accumulator,
)
from legoesm.coupler.config import CouplerConfig, TileConfig
from legoesm.land.canopy.config import CLMMLCanopyConfig
from legoesm.land.multilayer_land import init_multilayer_land_state
from legoesm.land.surface_params import reshape_params
from legoesm.surface_albedo import ocean_albedo as compute_ocean_albedo

from legoesm import constants

# LY09 sea-surface saturation reduction for typical seawater salinity (~35 PSU).
# The saturation vapor pressure over saline water is ~2 % lower than over
# fresh water; q_sat at the air-sea interface is correspondingly reduced.
# Required by OMIP-2 protocol (Griffies 2016 §2.2 → Large & Yeager 2009 §3).
_Q_SAT_SALINE_FACTOR = constants.q_sat_saline_fraction
from legoesm.coupler.lake import LakeConfig, LakeState, step_lake
from legoesm.coupler.lake.two_layer_lake import lake_surface_albedo
from legoesm.coupler.tile_fractions import (
    blend_tiles,
    compute_tile_fractions,
    ice_stress_fraction,
)
from legoesm.ice.config import SeaIceConfig
from legoesm.ice.sea_ice import (
    slab_surface_albedo,
    step_sea_ice,
    uses_new_physics,
)
from legoesm.ice.state import (
    DynamicSeaIceState,
    SeaIceState,
    init_dynamic_ice_state,
)
from legoesm.land.carbon.carbon_cycle import init_carbon_state
from legoesm.land.carbon.config import CarbonState
from legoesm.land.config import LandConfig, MultiLayerLandConfig
from legoesm.land.multilayer_land import step_multilayer_land
from legoesm.land.slab_land import step_land
from legoesm.land.state import LandState
from legoesm.thermo import charged_latent_heat


class SurfaceState(NamedTuple):
    """Combined surface state for all tiles.

    ``ice`` is a scalar-slab :class:`SeaIceState` by default, or a
    :class:`DynamicSeaIceState` when the run requests multi-category ITD
    thermodynamics (``SeaIceConfig.n_categories > 1``) or free-drift dynamics —
    ``step_sea_ice`` dispatches on the state type and returns an AGGREGATE
    single-category :class:`TileResponse` either way, so the tile-fraction and
    blend path is transparent to the choice.
    """
    land: LandState
    ice: SeaIceState | DynamicSeaIceState
    lake: LakeState
    accumulator: FluxAccumulator
    carbon: CarbonState | None = None


class _TileContext(NamedTuple):
    """Per-step inputs shared by every surface-tile step (see :func:`make_coupler`).

    The coupler iterates a uniform catalog of tile-step closures; each closure
    receives this context and returns ``(TileResponse, state_updates)``, so the
    surface tiles are a data-driven set rather than hardcoded inline pairs.
    """

    sfc_state: SurfaceState
    atm_forcing: AtmToSurface
    doy: float
    dt: float
    ocean_sst: jnp.ndarray
    ocean_u: jnp.ndarray
    ocean_v: jnp.ndarray
    land_params: Any  # materialized LandSurfaceParams, or None
    tile_config: TileConfig
    # Freezing point [K] of the sea at its own surface salinity; None: the ice
    # model's fixed value (an ocean without salinity).
    ocean_freezing_temperature_K: jnp.ndarray | None = None


ATM_OWNS_LAND_OCEAN = ("land", "ocean")


class OwnedTileForcing(NamedTuple):
    """Radiation the atmosphere booked for the ice and lake tiles over one
    coupling window, per unit TILE area [W/m2, + into the surface].

    ``sw_net_*`` is absorbed shortwave; ``lw_abs_*`` is absorbed longwave
    (emissivity x downward LW), excluding the tile's own emission.
    """

    sw_net_ice: jnp.ndarray
    lw_abs_ice: jnp.ndarray
    sw_net_lake: jnp.ndarray
    lw_abs_lake: jnp.ndarray


class SurfaceHandback(NamedTuple):
    """Ice + lake exchange H_n handed back to the atmosphere for the next
    coupling window when the atmosphere owns land and open water.

    Turbulent fluxes are per grid cell, already weighted by the tile area the
    ice and lake models debited during this exchange (start-of-step
    fractions): SH/LH [W/m2, + up], evaporation [kg/m2/s, + up], stress [Pa,
    on the atmosphere]; the atmosphere receives them during the next window.

    ``lw_emit`` [W/m2, + up, per grid cell] is the emission the tiles will be
    debited for in the NEXT exchange: both radiate explicitly at their
    start-of-step skin temperature, so it is eps*sigma*T^4 of the post-step
    state weighted by the post-step fractions, and the atmosphere radiates it
    during the very window that exchange integrates (no longwave lag; vote
    V15).  ``f_ice``/``f_lake`` are the post-step fractions, and
    ``albedo_*``/``emissivity_*`` the per-tile values the tiles will apply at
    the start of the next exchange, so the atmosphere books the next window's
    radiation with what the tiles will absorb.

    ``water_heat`` [W/m2, + up, per grid cell]: sensible heat of the water the
    3-D ocean exchanged in this window (evaporation at the SST minus rain and
    snow at the air temperature), written by the driver after the ocean step.
    The atmosphere counts liquid water at zero enthalpy, so it books this at
    its heat lower boundary; zero over a slab ocean, which stores no water.

    ``evap_frozen``: the part of ``evap`` that left the ice, charged L_s there.
    """

    shflx: jnp.ndarray
    lhflx: jnp.ndarray
    evap: jnp.ndarray
    tau_x: jnp.ndarray
    tau_y: jnp.ndarray
    lw_emit: jnp.ndarray
    f_ice: jnp.ndarray
    f_lake: jnp.ndarray
    albedo_ice: jnp.ndarray
    albedo_lake: jnp.ndarray
    emissivity_ice: jnp.ndarray
    emissivity_lake: jnp.ndarray
    water_heat: jnp.ndarray
    evap_frozen: jnp.ndarray


class OwnedOceanExchange(NamedTuple):
    """What the ice and lake hand the OCEAN in the ``atm_owns`` mode, per grid
    cell with the ``blend_tiles`` weights: the ice's per-cell exchange
    channels x f_water, the lake's P-E x f_lake, the ice-ocean stress x the
    start-of-step f_ice (the fraction the handback stress uses, vote K4-V3).
    Signs as ``SurfaceToAtm``: freshwater and salt + into the ocean, heat
    extraction + ocean loses heat, stress the force ON the ocean."""

    ice_lake_freshwater_flux: jnp.ndarray
    ocean_heat_extraction: jnp.ndarray
    salt_flux: jnp.ndarray
    ocean_stress_x: jnp.ndarray
    ocean_stress_y: jnp.ndarray


def _tile_optics(ice, lake, fractions, ice_config: SeaIceConfig,
                 lake_config: LakeConfig) -> dict:
    """The ``SurfaceHandback`` fractions, albedos, emissivities and emission
    of an ice and lake state: what those tiles apply, and the longwave they
    are debited for, in their next step (both radiate at the start-of-step
    skin temperature)."""
    sb = constants.sigma_sb
    return dict(
        lw_emit=(fractions.f_ice * ice_config.emissivity_ice * sb
                 * ice.T_ice.data ** 4
                 + fractions.f_lake * lake_config.emissivity_lake * sb
                 * lake.T_epi.data ** 4),
        f_ice=fractions.f_ice,
        f_lake=fractions.f_lake,
        albedo_ice=slab_surface_albedo(ice.h_ice.data, ice.T_ice.data,
                                       ice_config),
        albedo_lake=lake_surface_albedo(lake.T_epi.data, lake_config),
        emissivity_ice=jnp.full_like(ice.T_ice.data, ice_config.emissivity_ice),
        emissivity_lake=jnp.full_like(lake.T_epi.data,
                                      lake_config.emissivity_lake),
    )


def initial_handback(sfc_state: SurfaceState, tile_config: TileConfig,
                     ice_config: SeaIceConfig,
                     lake_config: LakeConfig) -> SurfaceHandback:
    """H_{-1}, the handback the atmosphere reads during the first coupling
    window: no ice/lake exchange has happened yet, so every turbulent flux is
    zero (nothing was debited from the ice or lake, plan P2); fractions,
    albedos, emissivities and the emitted longwave are those of the initial
    state, which the tiles apply and are debited for in their first step."""
    _validate_atm_owns(ATM_OWNS_LAND_OCEAN, ice_config, lake_config)
    z = jnp.zeros_like(sfc_state.ice.T_ice.data)
    fr = compute_tile_fractions(tile_config,
                                sfc_state.ice.concentration.data)
    return SurfaceHandback(
        shflx=z, lhflx=z, evap=z, tau_x=z, tau_y=z, water_heat=z,
        evap_frozen=z,
        **_tile_optics(sfc_state.ice, sfc_state.lake, fr, ice_config,
                       lake_config))


def _validate_atm_owns(atm_owns, ice_config: SeaIceConfig,
                       lake_config: LakeConfig) -> bool:
    """True for the atmosphere-owns-land-and-open-water mode; raise on anything
    else this coupler cannot run."""
    if tuple(atm_owns) == ():
        return False
    if tuple(atm_owns) != ATM_OWNS_LAND_OCEAN:
        raise ValueError(
            f"atm_owns must be () or {ATM_OWNS_LAND_OCEAN!r}, got {atm_owns!r}")
    # The handback inverts the booked absorption with the albedo the tile
    # applies at the start of its step; only the single-category slab ice
    # exposes that albedo (slab_surface_albedo).
    if (ice_config.thermo_scheme != "zero_layer" or ice_config.dynamics != "none"
            or ice_config.n_categories != 1 or uses_new_physics(ice_config)):
        raise ValueError(
            "atm_owns=('land', 'ocean') supports only the single-category slab "
            "sea ice (thermo_scheme='zero_layer', dynamics='none', "
            "n_categories=1, no snow/brine/ridging/ponds/shortwave scheme)")
    _alb = [ice_config.albedo_ocean, lake_config.albedo_lake,
            lake_config.albedo_lake_ice]
    _alb += ([ice_config.ice_albedo.alpha_ice_cold,
              ice_config.ice_albedo.alpha_ice_warm]
             if ice_config.temp_dependent_albedo else [ice_config.albedo_ice])
    # Checked only where the configuration is concrete: traced overrides (a
    # parameter being trained) keep their gradient and are bounded by their
    # parameter-spec ranges instead.  The runtime albedo is a convex blend of
    # these constituents, so bounding them bounds 1 - albedo away from zero.
    def _concrete(v):
        return isinstance(v, (int, float))

    for a in filter(_concrete, _alb):
        if not 0.0 <= float(a) < 1.0:
            raise ValueError(
                f"atm_owns mode inverts absorbed shortwave by 1 - albedo; "
                f"every ice/lake albedo must be in [0, 1), got {a!r}")
    for e in filter(_concrete, (ice_config.emissivity_ice,
                                lake_config.emissivity_lake)):
        if not 0.0 < float(e) <= 1.0:
            raise ValueError(
                f"atm_owns mode inverts absorbed longwave by the emissivity; "
                f"ice/lake emissivity must be in (0, 1], got {e!r}")
    return True


def _validate_coupler_config(config: CouplerConfig) -> None:
    """Fail fast on clearly invalid coupler parameters."""
    if config.coupling_dt <= 0.0:
        raise ValueError(f"coupling_dt must be > 0, got {config.coupling_dt!r}")
    if config.U_min < 0.0:
        raise ValueError(f"U_min must be >= 0, got {config.U_min!r}")
    if not 0.0 <= config.ocean_albedo <= 1.0:
        raise ValueError(
            "ocean_albedo must be in [0, 1], got "
            f"{config.ocean_albedo!r}",
        )
    if not 0.0 <= config.ocean_emissivity <= 1.0:
        raise ValueError(
            "ocean_emissivity must be in [0, 1], got "
            f"{config.ocean_emissivity!r}",
        )
    if config.ocean_z0 <= 0.0:
        raise ValueError(f"ocean_z0 must be > 0, got {config.ocean_z0!r}")
    if config.Cd_ocean < 0.0:
        raise ValueError(f"Cd_ocean must be >= 0, got {config.Cd_ocean!r}")
    if config.Ch_ocean < 0.0:
        raise ValueError(f"Ch_ocean must be >= 0, got {config.Ch_ocean!r}")


def _apply_carbon_override(cold_start: CarbonState,
                           override: CarbonState,
                           carbon_shape: tuple[int, ...]) -> CarbonState:
    """Replace a cold-start :class:`CarbonState`'s pools with a seeded IC.

    Validates each of the eight pools' shape against the cold-start reference and
    casts to its dtype, so the seeded carry pytree is byte-for-byte structurally
    identical to the cold-start one (same shapes + dtypes) whether or not a carbon
    IC is supplied -- only the values differ.  Any per-pool shape / type mismatch
    RAISES (never a silent broadcast).
    """
    if type(override) is not type(cold_start):
        raise ValueError(
            f"carbon_override must be a {type(cold_start).__name__}; got "
            f"{type(override).__name__}.")
    fields = {}
    for f in cold_start._fields:
        o = jnp.asarray(getattr(override, f))
        ref = getattr(cold_start, f)
        if o.shape != ref.shape:
            raise ValueError(
                f"carbon_override.{f} has shape {o.shape}; expected {ref.shape} "
                f"(the run's carbon column shape {carbon_shape}).")
        fields[f] = o.astype(ref.dtype)
    return cold_start._replace(**fields)


def init_surface_state(
    shape: tuple[int, ...],
    T_soil_init: float = 280.0,  # coeff-ok: initial condition [K]
    W_bucket_init: float = 75.0,  # coeff-ok: initial condition [kg/m^2]
    T_epi_init: float = 285.0,  # coeff-ok: initial condition [K]
    T_hypo_init: float = 278.0,  # coeff-ok: initial condition [K]
    T_ice_init: float = 260.0,  # coeff-ok: initial condition [K]
    land_config: LandConfig | None = None,
    carbon_override: CarbonState | None = None,
    ice_config: SeaIceConfig | None = None,
) -> SurfaceState:
    """Initialize all surface tile states.

    Parameters
    ----------
    shape : tuple
        Spatial shape, typically (6, n, n).
    land_config : LandConfig, optional
        If provided and ``land_config.carbon.scheme == "differland"``,
        initialises prognostic carbon pools.
    carbon_override : CarbonState, optional
        A spun-up per-cell carbon IC (e.g. the finidat ``global_carbon_ic.npz``
        loaded by
        :func:`legoesm.land.carbon.global_init.load_finidat_carbon_ic`) that SEEDS
        the prognostic pools INSTEAD of the cold-start :func:`init_carbon_state`
        defaults, so a coupled run starts carbon at its mapped equilibrium.  Its
        per-pool shape is validated against the run's carbon-column shape and cast
        to the cold-start dtype (a mismatch raises).  ``None`` (default) -> the
        cold-start is byte-identical.  Only honoured when the carbon cycle is
        active (``differland``); supplying it with carbon off raises.
    """
    dims_2d = ("face", "x", "y")
    _sd = get_policy().storage

    # ``T_soil_init`` may be a scalar (uniform; legacy default) OR a spatial
    # array of shape ``shape`` (a warm start, e.g. the lat-varying near-surface
    # air temperature) — removes the artificial tropical cold-soil spin-up of
    # the uniform 280 K default.
    _Tsi = jnp.asarray(T_soil_init)
    if isinstance(land_config, MultiLayerLandConfig):
        # For multi-layer land, ncol = product of spatial dims
        ncol = math.prod(shape)
        T_init_col = T_soil_init if _Tsi.ndim == 0 else _Tsi.reshape(ncol)
        land = init_multilayer_land_state(
            ncol, land_config, T_init=T_init_col, dtype=_sd,
        )
    else:
        T_soil_data = (jnp.full(shape, T_soil_init, dtype=_sd) if _Tsi.ndim == 0
                       else jnp.broadcast_to(_Tsi.astype(_sd), shape))
        land = LandState(
            T_soil=Field(data=T_soil_data,
                         name="T_soil", dims=dims_2d, units="K"),
            W_bucket=Field(data=jnp.full(shape, W_bucket_init, dtype=_sd),
                           name="W_bucket", dims=dims_2d, units="kg/m2"),
            snow_depth=Field(data=jnp.zeros(shape, dtype=_sd),
                             name="snow_depth", dims=dims_2d, units="kg/m2"),
            snow_age=Field(data=jnp.zeros(shape, dtype=_sd),
                           name="snow_age", dims=dims_2d, units="s"),
            # Initialise runoff to zeros so the pytree shape is
            # invariant across timesteps (slab_land sets it to a
            # populated array after every step; matches LakeState.Q_freeze
            # convention).  Audit F13.
            runoff=jnp.zeros(shape, dtype=_sd),
            # Two-layer slab soil: the lower layer starts at the soil
            # temperature (no artificial inter-layer gradient at t=0).
            T_soil_low=(Field(data=jnp.copy(T_soil_data), name="T_soil_low",
                              dims=dims_2d, units="K")
                        if isinstance(land_config, LandConfig) and land_config.two_layer_soil
                        else None),
        )

    # Multi-category ITD thermodynamics (or free-drift) needs the richer
    # DynamicSeaIceState (per-category thickness/T/concentration + the velocity/
    # stress fields step_sea_ice carries); the scalar-slab SeaIceState is the
    # default.  A DynamicSeaIceState with n_categories==1 and dynamics="none" is
    # thermodynamically equivalent to the slab, so only build it when the config
    # actually asks for more (keeps the default coupled run byte-identical).
    _needs_dynamic_ice = ice_config is not None and (
        getattr(ice_config, "n_categories", 1) > 1
        or getattr(ice_config, "dynamics", "none") != "none")
    if _needs_dynamic_ice:
        _ncat = int(getattr(ice_config, "n_categories", 1))
        _ice_shape = shape + (_ncat,) if _ncat > 1 else shape
        ice = init_dynamic_ice_state(
            _ice_shape, n_categories=_ncat, T_ice_init=T_ice_init)
    else:
        ice = SeaIceState(
            h_ice=Field(data=jnp.zeros(shape, dtype=_sd),
                        name="h_ice", dims=dims_2d, units="m"),
            T_ice=Field(data=jnp.full(shape, T_ice_init, dtype=_sd),
                        name="T_ice", dims=dims_2d, units="K"),
            concentration=Field(data=jnp.zeros(shape, dtype=_sd),
                               name="ice_concentration", dims=dims_2d, units="1"),
        )

    # Pin lake temperatures to the same storage precision as the rest
    # of the coupler state (sea-ice / land use ``_sd`` above) so the
    # lake fields don't inadvertently default to f64 under x64 mode.
    lake = LakeState(
        T_epi=Field(data=jnp.full(shape, T_epi_init, dtype=_sd),
                    name="T_epi", dims=dims_2d, units="K"),
        T_hypo=Field(data=jnp.full(shape, T_hypo_init, dtype=_sd),
                     name="T_hypo", dims=dims_2d, units="K"),
        # Initialise Q_freeze to zeros so the pytree shape is
        # invariant across timesteps (two_layer_lake populates this
        # at every step).  Audit F14.
        Q_freeze=Field(data=jnp.zeros(shape, dtype=_sd),
                       name="Q_freeze", dims=dims_2d, units="W/m2"),
    )

    # Pin the accumulator leaves to the SAME storage precision as the rest of
    # SurfaceState (``_sd`` above); without an explicit dtype the zeros follow
    # the global x64 default, so under JAX_ENABLE_X64 the accumulator widens to
    # f64 while land/ice/lake/carbon stay at the storage policy dtype -- a mixed
    # pytree that triggers lax.scan carry-dtype warnings / promotion.
    acc = reset_accumulator(shape, dtype=_sd)

    # Carbon pools (only for differland scheme)
    carbon = None
    if land_config is not None and land_config.carbon.scheme == "differland":
        # Multi-layer land uses columnar (ncol,) shape; slab uses spatial shape
        if isinstance(land_config, MultiLayerLandConfig):
            carbon_shape = (math.prod(shape),)
        else:
            carbon_shape = shape
        carbon = init_carbon_state(carbon_shape, land_config.carbon)
        if carbon_override is not None:
            # Seed the prognostic pools from a spun-up carbon IC (the finidat)
            # instead of the cold-start defaults, so a coupled run starts carbon
            # at its mapped equilibrium.  Shape-validated + dtype-matched to the
            # cold-start reference (None => byte-identical cold-start).
            carbon = _apply_carbon_override(carbon, carbon_override, carbon_shape)
    elif carbon_override is not None:
        raise ValueError(
            "carbon_override was supplied but the land carbon cycle is inactive "
            "(land_config.carbon.scheme != 'differland'); a seeded carbon IC "
            "needs the differland scheme on the land config.")

    return SurfaceState(land=land, ice=ice, lake=lake, accumulator=acc,
                        carbon=carbon)


def ocean_tile_response(
    forcing: AtmToSurface,
    ocean_sst: jnp.ndarray,
    ocean_u: jnp.ndarray,
    ocean_v: jnp.ndarray,
    config: CouplerConfig,
) -> TileResponse:
    """Compute surface response for the ocean tile.

    Ocean provides SST with fixed albedo/emissivity. Bulk fluxes
    are computed using either constant coefficients or stability-dependent
    MOST algorithms (COARE 3.0 or Large & Yeager 2004).
    """
    shape = ocean_sst.shape
    # Resolve the thermodynamic convention ONCE (getattr-safe for any
    # config lacking the field) and validate it, so the q_sat curve and
    # the MOST call below never disagree (#762, codex round-20).
    _thermo_conv = getattr(config, "thermo_convention", "legoesm")
    if _thermo_conv not in ("legoesm", "aerobulk"):
        raise ValueError(
            f"Unknown thermo_convention {_thermo_conv!r}; expected "
            "'legoesm' or 'aerobulk'."
        )
    rho = forcing.rho_lowest

    valid_schemes = ("constant", "most", "coare3", "large_yeager",
                     "large_yeager_cesm")
    if config.bulk_scheme not in valid_schemes:
        raise ValueError(
            f"Unknown coupler bulk_scheme {config.bulk_scheme!r}; "
            f"expected one of {valid_schemes}."
        )
    # The aerobulk convention (SST-dependent L_vap, moist cp_air, Goff
    # q_sat) is the NEMO/AeroBulk MOST set — it engages ONLY on the MOST
    # solver schemes ("most"/"coare3"/"large_yeager").  The 'constant'
    # fixed-coefficient closure is a different closure entirely (constant
    # C_H/C_E, constant L_v/c_pd in simple_bulk_fluxes), so applying Goff
    # q_sat there alone would be a HALF-convention; keep it on Tetens
    # (codex round-20).  ``most`` = iterative MOST at the fixed ``ocean_z0``
    # roughness (parity with the sea-ice/land/lake dispatchers).
    _is_most = config.bulk_scheme in ("most", "coare3", "large_yeager")
    q_sfc = ocean_surface_q_sat(
        ocean_sst, forcing.p_surface,
        thermo_convention=_thermo_conv, bulk_scheme=config.bulk_scheme,
        saline_factor=_Q_SAT_SALINE_FACTOR)

    # Model-level forcing: surface-referenced air T paired with its own height
    # (same convention as land and the atmosphere surface layer, #1818).
    # Observed forcing (z_lowest None) keeps the configured heights.
    T_air, z_air = surface_reference_state(
        forcing.T_lowest, config.z_ref, forcing.z_lowest)
    model_level = forcing.z_lowest is not None
    if config.bulk_scheme == "large_yeager_cesm":
        # CESM/CIME shr_flux_atmOcn: wind relative to the surface current,
        # lowest-level height as CESM's ``zbot``.
        tau_x, tau_y, shflx, lhflx, _ = compute_sam_oceflx_fluxes(
            forcing.u_lowest - ocean_u, forcing.v_lowest - ocean_v,
            T_air, forcing.q_lowest, ocean_sst, q_sfc, rho,
            z_bot=z_air, variant="cesm", t_bot=forcing.T_lowest,
            zeta_cap_width=config.most_zeta_cap_width,
        )
    elif _is_most:
        # Use wind relative to ocean surface current
        u_rel = forcing.u_lowest - ocean_u
        v_rel = forcing.v_lowest - ocean_v
        tau_x, tau_y, shflx, lhflx, _ = compute_most_fluxes(
            u_rel, v_rel,
            T_air, forcing.q_lowest,
            ocean_sst, q_sfc,
            rho,
            z_ref=z_air,
            z_t=z_air if model_level else config.z_t_atm,
            z_q=z_air if model_level else config.z_q_atm,
            z0_init=config.ocean_z0,
            scheme=config.bulk_scheme,
            n_iter=config.bulk_n_iter,
            # COARE free-convection gustiness (w*) on the tile flux: keeps the
            # air-sea interface energy-consistent with the atmosphere surface
            # layer (which already carries gustiness_w_zi) and lets a calm warm
            # ocean evaporate realistically.  0.0 => off => byte-identical.
            gustiness_w_zi=config.gustiness_w_zi,
            thermo_convention=_thermo_conv,
            stability_scheme=config.stability_scheme,
            unstable_scheme=config.unstable_scheme,
            **surface_flux_widths(config),
        )
    else:
        # Constant neutral coefficients (original behavior).  Sub-grid
        # convective gustiness floor (Wing 2018) on the effective wind so
        # light-wind/convective columns evaporate realistically (the dry-column
        # / weak-hydrological-cycle fix); subsumes the U_min numerical floor.
        wind_speed = apply_gustiness(
            forcing.u_lowest, forcing.v_lowest, config.gustiness,
        )
        tau_x, tau_y, shflx, lhflx = simple_bulk_fluxes(
            forcing.u_lowest, forcing.v_lowest,
            forcing.T_lowest, forcing.q_lowest,
            ocean_sst, q_sfc, rho, wind_speed,
            config.Cd_ocean, config.Ch_ocean,
        )

    # Ocean albedo: constant or zenith-dependent
    # Honour CouplerConfig.ocean_albedo for the constant-albedo path by
    # overriding alpha_ocean_const in the OceanAlbedoConfig.
    oac = config.ocean_albedo_config
    if oac.method == "constant":
        oac = oac._replace(alpha_ocean_const=config.ocean_albedo)
    alpha_ocean = compute_ocean_albedo(
        forcing.cos_zenith, oac,
    )
    # Ensure correct shape
    if not hasattr(alpha_ocean, 'shape') or alpha_ocean.shape != shape:
        alpha_ocean = jnp.broadcast_to(jnp.asarray(alpha_ocean), shape)

    # Surface upward longwave: ε σ T⁴ + (1-ε)·lw_down.  Same direct
    # expression as the loop-11 ``two_layer_lake.py`` fix — avoids the
    # full ``surface_radiation_fluxes`` call which recomputes
    # ``sw_net`` and the LW balance only to discard them.
    lw_up = (
        config.ocean_emissivity * constants.sigma_sb * ocean_sst ** 4
        + (1.0 - config.ocean_emissivity) * forcing.lw_down
    )

    # ``jnp.full`` is one ``Broadcast`` HLO op vs the
    # ``broadcast_to(jnp.array(scalar), shape)`` form which adds a
    # ``ConvertElementType`` for the implicit Python-float promotion
    # — same per-coupler-step micro-optimisation as the loop-18 lake
    # rewrite.
    _ssh_dtype = ocean_sst.dtype
    # Ocean tile freshwater: P − E, where evap is back-derived from lhflx
    # with the SAME latent heat the flux used (ocean is liquid, never
    # sublimes): Kirchhoff L_v(SST) for the MOST and constant laws
    # (core.bulk_flux), the constant L_v for the CESM shr_flux_atmOcn port,
    # which charges its oracle's constant (thermo.charged_latent_heat).
    # Positive = freshwater INTO ocean.
    # kg/m²/s, positive = up (ocean → atm)
    evap_rate = lhflx / charged_latent_heat(config.bulk_scheme, ocean_sst)
    freshwater_flux = forcing.precip_total - evap_rate
    return TileResponse(
        T_sfc=ocean_sst,
        albedo=alpha_ocean,
        emissivity=jnp.full(shape, config.ocean_emissivity, dtype=_ssh_dtype),
        z0=jnp.full(shape, config.ocean_z0, dtype=_ssh_dtype),
        q_surface=q_sfc,
        shflx=shflx,
        lhflx=lhflx,
        tau_x=tau_x,
        tau_y=tau_y,
        lw_up=lw_up,
        u_ocean_sfc=ocean_u,
        v_ocean_sfc=ocean_v,
        co2_flux=jnp.zeros(shape, dtype=_ssh_dtype),
        freshwater_flux=freshwater_flux,
        # Ocean tile is itself the source of ocean heat — does not
        # extract from the ocean.  Sea-ice tiles report their
        # extraction; the ocean column treats the sum across tiles
        # (after blending) as a heat-budget sink.
        ocean_heat_extraction=jnp.zeros(shape, dtype=_ssh_dtype),
        # Ocean tile contributes its own wind stress (already in
        # tau_x/tau_y) — back-reaction is the ice tile's job.
        ocean_stress_x=jnp.zeros(shape, dtype=_ssh_dtype),
        ocean_stress_y=jnp.zeros(shape, dtype=_ssh_dtype),
        # Ocean evaporation: evap_rate is the mass flux of lhflx.
        surface_mass_flux=evap_rate,
        # Ocean tile is the salt-budget sink, not a source of salt
        # back to itself — zero flux on this channel.
        salt_flux=jnp.zeros(shape, dtype=_ssh_dtype),
    )


def make_coupler(
    coupler_config: CouplerConfig,
    land_config: LandConfig,
    ice_config: SeaIceConfig,
    lake_config: LakeConfig,
    lat: jnp.ndarray | None = None,
    grid=None,
    land_param_provider=None,
    land_features: jnp.ndarray | None = None,
    land_soil_frozen_fraction: jnp.ndarray | None = None,
    atm_owns: tuple = (),
):
    """Factory that returns step_surface function.

    Parameters
    ----------
    lat : jnp.ndarray, optional
        Latitude [radians], same spatial shape as forcing fields.
        Required when the land carbon cycle is enabled.
    grid : CubedSphereGrid, optional
        Required when ``ice_config.dynamics != "none"`` or
        ``ice_config.transport != "none"``.
    land_param_provider : eqx.Module, optional
        Provider that produces spatially-varying ``LandSurfaceParams``.
        If None, step functions use scalar config values (backward compat).
    land_soil_frozen_fraction : jnp.ndarray, optional
        STATIC per-cell annual frozen fraction ``phi`` in ``[0, 1]`` (same
        spatial shape as ``lat`` / the forcing fields), the perennial-frost
        index that drives the permafrost/anaerobic SOM protection ``f_perma``
        in the multilayer land carbon step (see
        :func:`legoesm.land.carbon.carbon_cycle.perennial_frost_protection`).
        ``phi`` is CLIMATOLOGICAL (permafrost extent is slowly-varying), so a
        static field -- built once from the run's climate, or carried in the
        seeded carbon IC (``global_carbon_ic.npz`` ``soil_frozen_fraction``,
        the SAME cover-weighted ``phi`` that scaled the seeded equilibrium) --
        is the correct source and avoids a prognostic annual diagnostic.
        Captured as a compile-time constant (not a per-step traced arg) since
        it never changes over the run.  ``None`` (default) -> the carbon step
        receives ``soil_frozen_fraction=None`` and is BYTE-IDENTICAL to the
        no-protection path (a static feature gate, not a data-dependent
        branch): a coupled run without a permafrost IC is unchanged.  Only
        meaningful for the multilayer (differland-carbon) land tile; supplying
        it with a slab land config raises (the slab tile has no SOM column).
    land_features : jnp.ndarray, optional
        Static feature matrix ``(ncol, n_input)`` for neural provider.
        Required when ``land_param_provider`` is a ``NeuralParamProvider``.

    atm_owns : tuple, optional
        ``()`` (default): the coupler steps all four tiles and returns their
        blend.  ``("land", "ocean")``: the atmosphere owns the land and
        open-water fluxes; ``step_surface`` then requires ``owned_forcing``
        (an :class:`OwnedTileForcing`), never steps the land tile or computes
        an ocean-tile flux, steps only ice and lake with exactly the booked
        absorbed radiation, and returns a :class:`SurfaceHandback`.

    Returns
    -------
    step_surface : callable
        (SurfaceState, AtmToSurface, TileConfig, ocean_sst, ocean_u,
         ocean_v, dt, doy) -> (SurfaceState, SurfaceToAtm), or
        (SurfaceState, SurfaceHandback, OwnedOceanExchange) in the
        ``atm_owns`` mode.
    """
    _validate_coupler_config(coupler_config)
    _atm_owned = _validate_atm_owns(atm_owns, ice_config, lake_config)
    U_min = coupler_config.U_min
    coupling_dt = float(coupler_config.coupling_dt)
    _lat = lat
    _grid = grid
    _use_multilayer = isinstance(land_config, MultiLayerLandConfig)
    _land_param_provider = land_param_provider
    _land_features = land_features
    # Static per-cell permafrost index phi (climatological, never changes over
    # the run) -> closure constant, threaded into the multilayer carbon step so
    # a coupled run maintains the seeded permafrost SOC.
    _land_soil_frozen_fraction = land_soil_frozen_fraction
    if _land_soil_frozen_fraction is not None:
        # phi only drives the SOM protection in the multilayer (differland) carbon
        # column -- which itself requires lat -- so a slab config or a missing lat
        # is a caller error, not a silent no-op.
        if not _use_multilayer:
            raise ValueError(
                "land_soil_frozen_fraction (permafrost phi) is only supported for "
                "the multilayer land carbon path; got a non-MultiLayerLandConfig "
                f"land_config ({type(land_config).__name__}). Omit it for slab land.")
        if _lat is None:
            raise ValueError(
                "land_soil_frozen_fraction (phi) requires lat (the per-cell carbon "
                "grid the land tile flattens phi against, so its size can be "
                "validated); pass lat.")
        # Fail fast on a malformed STATIC phi so a bad finidat field cannot silently
        # alter protection or scalar-broadcast: finite, in [0, 1] (an annual frozen
        # FRACTION), and EXACTLY the lat/forcing grid size.  phi is a setup-time
        # constant (concrete array), so these host-side checks add no per-step cost
        # and never run under trace.
        _phi0 = jnp.asarray(_land_soil_frozen_fraction)
        if not bool(jnp.all(jnp.isfinite(_phi0))):
            raise ValueError("land_soil_frozen_fraction (phi) must be finite.")
        _phi_lo = float(jnp.min(_phi0)); _phi_hi = float(jnp.max(_phi0))
        if _phi_lo < 0.0 or _phi_hi > 1.0:
            raise ValueError(
                "land_soil_frozen_fraction (phi) must be in [0, 1] (an annual "
                f"frozen fraction); got [{_phi_lo}, {_phi_hi}].")
        if _phi0.size != jnp.asarray(_lat).size:
            raise ValueError(
                "land_soil_frozen_fraction size must match the lat/forcing grid; "
                f"got {_phi0.size} vs {jnp.asarray(_lat).size}.")

    # --- Surface-tile catalog -------------------------------------------------
    # Each tile is a step closure ``(ctx) -> (TileResponse, state_updates)``.  The
    # four Earth-system surface tiles step INDEPENDENTLY of one another (no tile
    # reads another's freshly-stepped state; ice concentration is consumed only
    # afterwards, by tile-fraction blending), so the coupler can iterate this
    # catalog in any order and assemble the result uniformly — replacing the
    # former hardcoded inline land/ice/lake/ocean stepping with a data-driven set.

    # The land step (the canopy Newton solve: lax.map / while_loop over
    # columns) ran EAGERLY on every coupling step, and an eager control-flow
    # primitive built from fresh closures compiles a new executable per call:
    # a coupled run grew ~2000 memory maps per step until it hit the kernel's
    # vm.max_map_count and aborted (measured, job 10330808).  One jit per
    # coupler, built here, compiles once; ``dt`` (the coupling step, concrete
    # -- step_surface refuses a non-positive one in Python) is static, every
    # array argument is traced.  The CLM-ML canopy stays eager: its multi-
    # column forward refuses traced forcing without a per-column GridInfo
    # (clm_ml_interface), which this coupler does not carry.
    def _land_kernel(state, forcing, dt, lat_, carbon, doy, land_params, frozen):
        if _use_multilayer:
            return step_multilayer_land(
                state, forcing, land_config, U_min, dt, lat=lat_,
                carbon_state=carbon, doy=doy, land_params=land_params,
                soil_frozen_fraction=frozen)
        return step_land(state, forcing, land_config, U_min, dt, lat=lat_,
                         carbon_state=carbon, doy=doy, land_params=land_params)

    _land_kernel_jit = (
        _land_kernel
        if isinstance(getattr(land_config, "surface_scheme", None), CLMMLCanopyConfig)
        else jax.jit(_land_kernel, static_argnames=("dt",)))

    def _step_land_tile(ctx: _TileContext):
        if _use_multilayer:
            # Multi-layer land operates on columnar (ncol,) arrays.
            # Flatten (6,n,n) forcing to (ncol,) and unflatten response.
            _spatial_shape = ctx.atm_forcing.sw_down.shape
            _flat_forcing = jax.tree.map(
                lambda x: x.reshape(-1) if hasattr(x, 'reshape') else x,
                ctx.atm_forcing,
            )
            _flat_lat = (_lat.reshape(-1)
                         if _lat is not None and hasattr(_lat, 'reshape')
                         else _lat)
            # Flatten the static (6,n,n) permafrost phi to (ncol,) exactly like
            # lat; None stays None so the carbon step takes its byte-identical
            # no-protection branch (static gate, not jnp.where).
            _flat_frozen = (
                _land_soil_frozen_fraction.reshape(-1)
                if (_land_soil_frozen_fraction is not None
                    and hasattr(_land_soil_frozen_fraction, 'reshape'))
                else _land_soil_frozen_fraction)
            land_new, land_resp_flat, carbon_new = _land_kernel_jit(
                ctx.sfc_state.land, _flat_forcing, ctx.dt, _flat_lat,
                ctx.sfc_state.carbon, ctx.doy, ctx.land_params, _flat_frozen)
            # Unflatten TileResponse fields back to spatial shape
            land_resp = jax.tree.map(
                lambda x: (x.reshape(_spatial_shape)
                           if hasattr(x, 'reshape') and x.ndim == 1
                              and x.shape[0] == math.prod(_spatial_shape)
                           else x),
                land_resp_flat,
            )
        else:
            land_new, land_resp, carbon_new = _land_kernel_jit(
                ctx.sfc_state.land, ctx.atm_forcing, ctx.dt, _lat,
                ctx.sfc_state.carbon, ctx.doy, ctx.land_params, None)
        return land_resp, {"land": land_new, "carbon": carbon_new}

    # Jitted for the same reason: multi-category ice maps its column step over
    # the categories, and the ice dynamics iterate, on fresh closures.
    @functools.partial(jax.jit, static_argnames=("dt",))
    def _ice_kernel(ice, forcing, sst, u, v, dt, T_freeze, tile_config):
        water = compute_tile_fractions(tile_config, 0.0).f_ocean    # the ice is per water area
        return step_sea_ice(ice, forcing, sst, u, v, ice_config, U_min, dt, grid=_grid,
                            ocean_freezing_temperature_K=T_freeze, ocean_mask=water)

    def _step_ice_tile(ctx: _TileContext):
        ice_new, ice_resp = _ice_kernel(
            ctx.sfc_state.ice, ctx.atm_forcing, ctx.ocean_sst, ctx.ocean_u,
            ctx.ocean_v, ctx.dt, ctx.ocean_freezing_temperature_K, ctx.tile_config)
        return ice_resp, {"ice": ice_new}

    def _step_lake_tile(ctx: _TileContext):
        lake_new, lake_resp = step_lake(
            ctx.sfc_state.lake, ctx.atm_forcing, lake_config, U_min, ctx.dt)
        return lake_resp, {"lake": lake_new}

    def _step_ocean_tile(ctx: _TileContext):
        # Diagnostic tile — the ocean model handles its own state, so no update.
        ocean_resp = ocean_tile_response(
            ctx.atm_forcing, ctx.ocean_sst, ctx.ocean_u, ctx.ocean_v,
            coupler_config)
        return ocean_resp, {}

    _tile_catalog = (
        ("ocean", _step_ocean_tile),
        ("ice", _step_ice_tile),
        ("land", _step_land_tile),
        ("lake", _step_lake_tile),
    )

    def _step_owned(sfc_state, atm_forcing, owned, tile_config, ocean_sst,
                    ocean_u, ocean_v, dt, ocean_freezing_temperature_K):
        ice0 = sfc_state.ice
        lake0 = sfc_state.lake
        T_ice0 = ice0.T_ice.data
        T_epi0 = lake0.T_epi.data
        # Albedo/emissivity each tile applies in THIS step (its start state):
        # inverting the booked absorption with them makes the tile absorb
        # exactly what the atmosphere removed.
        a_ice = slab_surface_albedo(ice0.h_ice.data, T_ice0, ice_config)
        a_lake = lake_surface_albedo(T_epi0, lake_config)
        e_ice = ice_config.emissivity_ice
        e_lake = lake_config.emissivity_lake
        f_ice_forcing = atm_forcing._replace(
            sw_down=owned.sw_net_ice / (1.0 - a_ice),
            lw_down=owned.lw_abs_ice / e_ice)
        f_lake_forcing = atm_forcing._replace(
            sw_down=owned.sw_net_lake / (1.0 - a_lake),
            lw_down=owned.lw_abs_lake / e_lake)
        ice1, ice_r = _ice_kernel(ice0, f_ice_forcing, ocean_sst, ocean_u,
                                  ocean_v, dt, ocean_freezing_temperature_K, tile_config)
        lake1, lake_r = step_lake(lake0, f_lake_forcing, lake_config, U_min, dt)

        fr0 = compute_tile_fractions(tile_config, ice0.concentration.data)
        fr1 = compute_tile_fractions(tile_config, ice1.concentration.data)
        fi, fk = fr0.f_ice, fr0.f_lake
        f_water = fr0.f_ocean + fr0.f_ice
        f_stress = ice_stress_fraction(ice_r, fr0)
        # Ice evaporation and its latent heat are per grid cell (already
        # concentration-weighted by the ice model): weight by f_water, never by
        # f_ice again.  Every other ice field is per ice area.
        handback = SurfaceHandback(
            shflx=fi * ice_r.shflx + fk * lake_r.shflx,
            lhflx=f_water * ice_r.lhflx_exchange + fk * lake_r.lhflx,
            evap=f_water * ice_r.surface_mass_flux + fk * lake_r.surface_mass_flux,
            tau_x=f_stress * ice_r.tau_x + fk * lake_r.tau_x,
            tau_y=f_stress * ice_r.tau_y + fk * lake_r.tau_y,
            water_heat=jnp.zeros_like(fi),
            evap_frozen=f_water * ice_r.surface_mass_flux,
            **_tile_optics(ice1, lake1, fr1, ice_config, lake_config),
        )
        to_ocean = OwnedOceanExchange(
            ice_lake_freshwater_flux=(f_water * ice_r.freshwater_flux
                                      + fk * lake_r.freshwater_flux),
            ocean_heat_extraction=f_water * ice_r.ocean_heat_extraction,
            salt_flux=f_water * ice_r.salt_flux,
            ocean_stress_x=f_stress * ice_r.ocean_stress_x,
            ocean_stress_y=f_stress * ice_r.ocean_stress_y,
        )
        new_state = sfc_state._replace(ice=ice1, lake=lake1)
        return new_state, handback, to_ocean

    def step_surface(
        sfc_state: SurfaceState,
        atm_forcing: AtmToSurface,
        tile_config: TileConfig,
        ocean_sst: jnp.ndarray,
        ocean_u_sfc: jnp.ndarray,
        ocean_v_sfc: jnp.ndarray,
        dt: float,
        doy: float = 0.0,
        year: float | None = None,
        owned_forcing: OwnedTileForcing | None = None,
        ocean_freezing_temperature_K: jnp.ndarray | None = None,
    ) -> tuple[SurfaceState, SurfaceToAtm]:
        """Step all surface tiles and return blended response.

        ``ocean_freezing_temperature_K`` is the freezing point of the sea at its own
        surface salinity (``ocean.eos.ice_freezing_temperature_K``) for the sea ice;
        ``None`` (an ocean without salinity) keeps the ice model's fixed value.

        ``year`` (optional calendar year) is forwarded to a year-varying land
        param provider (``year_varying=True``, e.g. transient land-use cover) so
        the vegetation params track the segment's year; ignored by static
        providers, so a normal run is byte-identical."""
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt!r}")
        if tile_config.f_land.shape != atm_forcing.sw_down.shape:
            raise ValueError(
                "tile_config.f_land shape must match forcing shape, got "
                f"{tile_config.f_land.shape!r} vs {atm_forcing.sw_down.shape!r}",
            )
        if tile_config.f_lake.shape != atm_forcing.sw_down.shape:
            raise ValueError(
                "tile_config.f_lake shape must match forcing shape, got "
                f"{tile_config.f_lake.shape!r} vs {atm_forcing.sw_down.shape!r}",
            )

        if _atm_owned:
            if owned_forcing is None:
                raise ValueError(
                    "coupler built with atm_owns=('land', 'ocean'): the "
                    "atmosphere owns the land and open-water fluxes, so a "
                    "blended step would count them twice; pass owned_forcing")
            return _step_owned(sfc_state, atm_forcing, owned_forcing,
                               tile_config, ocean_sst, ocean_u_sfc,
                               ocean_v_sfc, dt, ocean_freezing_temperature_K)
        if owned_forcing is not None:
            raise ValueError(
                "owned_forcing given to a coupler that owns every tile; build "
                "it with atm_owns=('land', 'ocean')")

        # 1. Materialize spatial land params (once per coupler step)
        if _land_param_provider is not None:
            if _land_features is not None:
                _lp = _land_param_provider(_land_features)
            elif year is not None and getattr(_land_param_provider, "year_varying", False):
                # Transient land-use cover: re-weight vegetation params at this
                # segment's year (soil frozen).  Only a year-varying provider opts in.
                _lp = _land_param_provider(year=year)
            else:
                _lp = _land_param_provider()
            # For slab land: reshape (ncol,) -> spatial shape (e.g. (6,n,n))
            if not _use_multilayer:
                _lp = reshape_params(_lp, atm_forcing.sw_down.shape)
        else:
            _lp = None

        # 2. Step every surface tile via the uniform catalog.  Each closure
        # returns its TileResponse and its state updates; the tiles step
        # independently so iteration order does not affect the result.
        ctx = _TileContext(
            sfc_state=sfc_state, atm_forcing=atm_forcing, doy=doy, dt=dt,
            ocean_sst=ocean_sst, ocean_u=ocean_u_sfc, ocean_v=ocean_v_sfc,
            land_params=_lp, tile_config=tile_config,
            ocean_freezing_temperature_K=ocean_freezing_temperature_K,
        )
        responses: dict = {}
        updates: dict = {}
        for _name, _tile_step in _tile_catalog:
            _resp, _upd = _tile_step(ctx)
            responses[_name] = _resp
            updates.update(_upd)

        # 3. Tile fractions (ice concentration from the updated ice state).
        # The ice tile's ice->ocean exchange fluxes are returned per-grid-cell
        # and blended by f_water in blend_tiles (F11), so no pre-step
        # concentration is needed here.
        ice_conc = updates["ice"].concentration.data
        # Multi-category: sum across categories for total concentration
        if ice_conc.ndim > len(atm_forcing.sw_down.shape):
            ice_conc = jnp.sum(ice_conc, axis=-1)
        fracs = compute_tile_fractions(tile_config, ice_conc)

        # 4. Blend the tile responses (area-weighted; conservation unchanged).
        blended = blend_tiles(
            responses["ocean"], responses["ice"], responses["land"],
            responses["lake"], fracs)

        # 7. Accumulate
        acc_new = accumulate(sfc_state.accumulator, blended, dt)
        dt_arr = jnp.asarray(dt, dtype=acc_new.total_dt.dtype)
        coupling_dt_arr = jnp.asarray(coupling_dt, dtype=acc_new.total_dt.dtype)

        # If we crossed the coupling window, emit the window mean and carry any
        # residual dt from this step into the next window.
        def _on_flush(_):
            dt_prev = sfc_state.accumulator.total_dt
            dt_to_close = jnp.clip(coupling_dt_arr - dt_prev, 0.0, dt_arr)
            acc_closed = accumulate(sfc_state.accumulator, blended, dt_to_close)
            blended_out = mean_accumulator(acc_closed)

            # Cast blended_out to match blended's leaf dtypes so both
            # jax.lax.cond branches return the same types.
            blended_out = jax.tree.map(
                lambda a, b: a.astype(b.dtype) if hasattr(b, "dtype") else a,
                blended_out, blended,
            )

            dt_excess = jnp.maximum(dt_arr - dt_to_close, 0.0)
            acc_next = accumulator_from_flux(
                blended,
                dt_excess,
                dtype=acc_new.total_dt.dtype,
            )
            return acc_next, blended_out

        def _no_flush(_):
            return acc_new, blended

        window_full = acc_new.total_dt >= coupling_dt_arr
        if isinstance(window_full, jax.core.Tracer):
            acc_next, blended_out = jax.lax.cond(
                window_full, _on_flush, _no_flush, operand=None)
        else:
            # An eager ``lax.cond`` on these fresh closures is compiled anew,
            # and kept mapped, on every coupling step.
            acc_next, blended_out = (_on_flush if window_full else _no_flush)(None)

        new_state = SurfaceState(
            land=updates["land"], ice=updates["ice"], lake=updates["lake"],
            accumulator=acc_next, carbon=updates["carbon"])

        return new_state, blended_out

    return step_surface
