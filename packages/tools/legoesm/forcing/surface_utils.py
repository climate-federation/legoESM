"""Surface blending utilities for AMIP-style experiments.

Provides common surface-property computations shared across scripts:
- Sea-ice / ocean temperature blending
- Sea-ice / ocean albedo and emissivity blending
- Column AOD distribution to model layers
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants


def blend_surface_temperature(
    sst: jnp.ndarray,
    sic: jnp.ndarray,
    T_ice: "float | jnp.ndarray",
) -> jnp.ndarray:
    """Blend ocean SST and sea-ice temperature by ice concentration.

    Parameters
    ----------
    sst : array
        Sea surface temperature [K].
    sic : array
        Sea-ice concentration [0, 1].
    T_ice : float or array
        Sea-ice temperature [K].  A scalar constant (prescribed-ice default)
        or a per-cell array (the prognostic ice skin); broadcasts against
        ``sst``/``sic`` either way.

    Returns
    -------
    T_sfc : array
        Blended surface temperature [K].
    """
    return sic * T_ice + (1.0 - sic) * sst


def land_lapse_adjusted_surface_temperature(
    T_sfc: jnp.ndarray,
    f_land: jnp.ndarray,
    z_sfc: jnp.ndarray,
    lapse_K_per_m: float,
) -> jnp.ndarray:
    """Lower the LAND fraction of a surface-temperature anchor by a lapse rate.

    AMIP SST loaders fill land cells with the nearest-ocean SST (a sea-level
    temperature).  Anchoring surface fluxes / radiation to that value at an
    elevated cell overheats the surface by ``lapse * z`` (e.g. ~+13 K at 2 km
    for 6.5 K/km), driving spurious surface fluxes and convection over
    highlands.  This applies the standard-atmosphere correction on the land
    fraction only::

        T_eff = T_sfc - f_land * lapse_K_per_m * max(z_sfc, 0)

    Sign convention: ``z_sfc`` positive up [m]; ``lapse_K_per_m > 0`` cools
    with height.  The ocean fraction (``f_land = 0``) is unchanged; negative
    elevations (below-sea-level basins) are clipped to zero rather than
    warmed.

    Parameters
    ----------
    T_sfc : array
        Surface-temperature anchor [K] (ocean/ice blended, land = nearest-
        ocean fill).
    f_land : array
        Land fraction in [0, 1], same shape as ``T_sfc``.
    z_sfc : array
        Surface elevation [m] (e.g. ``phis / g``), same shape.
    lapse_K_per_m : float
        Lapse rate [K/m]; 0 disables (returns ``T_sfc`` unchanged up to
        floating-point identity).

    Returns
    -------
    T_eff : array
        Lapse-adjusted surface temperature [K].
    """
    return T_sfc - f_land * lapse_K_per_m * jnp.maximum(z_sfc, 0.0)


def blend_surface_property(
    sic: jnp.ndarray,
    value_ice: float | jnp.ndarray,
    value_ocean: float | jnp.ndarray,
) -> jnp.ndarray:
    """Blend an ice and ocean surface property by ice concentration.

    Useful for albedo, emissivity, or any linearly-blended quantity.

    Parameters
    ----------
    sic : array
        Sea-ice concentration [0, 1].
    value_ice : float or array
        Property value over ice.
    value_ocean : float or array
        Property value over ocean.

    Returns
    -------
    blended : array
        Ice-concentration-weighted blend.
    """
    return sic * value_ice + (1.0 - sic) * value_ocean


def blended_surface_albedo(
    sic: jnp.ndarray,
    f_land: "jnp.ndarray | None",
    albedo_ice: "float | jnp.ndarray",
    albedo_ocean: "float | jnp.ndarray",
    albedo_land: "jnp.ndarray | None" = None,
) -> jnp.ndarray:
    """Tile-blended surface shortwave albedo (ocean/ice, then land).

    The single place the ocean/ice/land albedo blend is formed for the
    surface-albedo boundary condition handed to radiation::

        alpha_sea  = sic * alpha_ice + (1 - sic) * alpha_ocean
        alpha_sfc  = f_land * alpha_land + (1 - f_land) * alpha_sea

    Both steps are linear area-weighted tile blends, so the result is the
    area-mean albedo of the cell — the quantity a single-column radiation
    solver needs to reproduce the cell-mean reflected shortwave.

    ``albedo_land`` is REQUIRED whenever ``f_land`` is not None: falling back
    to the ocean value over land is the defect this helper exists to prevent
    (it silently applied ``albedo_ocean = 0.06`` to every land column on the
    MPAS lane).  A land fraction with no land albedo therefore raises rather
    than quietly returning an ocean-albedo field.

    Parameters
    ----------
    sic : array
        Sea-ice concentration [0, 1].
    f_land : array or None
        Land area fraction [0, 1].  ``None`` ⇒ pure ocean/ice surface.
    albedo_ice, albedo_ocean : float or array
        Ice / open-ocean shortwave albedo [0, 1].
    albedo_land : array or None
        Land shortwave albedo [0, 1] (snow-brightened by the caller when a
        snow-albedo feedback is active).  Required when ``f_land`` is given.

    Returns
    -------
    albedo : array
        Area-blended surface shortwave albedo [0, 1].

    Raises
    ------
    ValueError
        If a land fraction is supplied without a land albedo.
    """
    albedo = blend_surface_property(sic, albedo_ice, albedo_ocean)
    if f_land is None:
        return albedo
    if albedo_land is None:
        raise ValueError(
            "blended_surface_albedo: f_land was supplied without an "
            "albedo_land field. Refusing to apply the OCEAN albedo over land "
            "— that silently reflects far too little shortwave from every "
            "land column. Provide a land albedo map (--albedo-land-file), a "
            "surfdata-derived albedo, or the latitude-vegetation default "
            "(legoesm.surface_albedo.land_vegetation_albedo)."
        )
    return f_land * albedo_land + (1.0 - f_land) * albedo


def handback_surface_boundary(
    f_land: jnp.ndarray,
    f_ice: jnp.ndarray,
    f_lake: jnp.ndarray,
    T_land: jnp.ndarray,
    sst: jnp.ndarray,
    emissivity: "float | jnp.ndarray",
    emissivity_land: "float | jnp.ndarray",
    lw_emit_ice_lake: jnp.ndarray,
    emissivity_ice: jnp.ndarray,
    emissivity_lake: jnp.ndarray,
    albedo_land: "float | jnp.ndarray",
    albedo_ocean: "float | jnp.ndarray",
    albedo_ice: jnp.ndarray,
    albedo_lake: jnp.ndarray,
) -> dict:
    """Radiative surface boundary of a cell whose land and open water belong
    to the atmosphere and whose ice and lake belong to the coupler (P5c L2').

    Open water is what the four tiles leave, ``f_ow = 1 - f_land - f_ice -
    f_lake``.  Albedo and emissivity are area blends; the emitted longwave is
    the land emission at its radiating pair ``(T_land, emissivity_land)`` (the
    multilayer land's radiating surface, tier-5 U11-1) and the open-water
    emission at the SST this step, plus the ice
    and lake emission the coupler debits for this window (``lw_emit_ice_lake``,
    per grid cell).  ``T_rad`` is the single temperature with
    ``eps_eff * sigma * T_rad^4`` equal to that emission, so a solver given
    ``(eps_eff, T_rad)`` emits exactly it and reflects ``(1 - eps_eff)`` of
    the downward longwave, the blend of the tiles' reflection.

    Returns a dict with ``f_ow``, ``sfc_albedo``, ``sfc_emissivity`` and
    ``T_sfc_rad``.  The root is guarded so a cell with no emission would get
    ``T_rad = 0`` with a finite, zero derivative (vote V5); RRTMGP clips its
    Planck tables at 160 K, so such a cell would still emit, which is why the
    ice/lake emission is never zero (vote V15).
    """
    f_ow = 1.0 - f_land - f_ice - f_lake
    eps_eff = (emissivity_land * f_land + emissivity * f_ow
               + f_ice * emissivity_ice + f_lake * emissivity_lake)
    sb = constants.sigma_sb
    emit = (sb * (emissivity_land * f_land * T_land ** 4
                  + emissivity * f_ow * sst ** 4)
            + lw_emit_ice_lake)
    x = emit / (sb * eps_eff)
    pos = x > 0.0
    return dict(
        f_ow=f_ow,
        sfc_albedo=(f_land * albedo_land + f_ow * albedo_ocean
                    + f_ice * albedo_ice + f_lake * albedo_lake),
        sfc_emissivity=eps_eff,
        T_sfc_rad=jnp.where(pos, jnp.where(pos, x, 1.0) ** 0.25, 0.0),
    )


def handback_tile_radiation(
    sw_down: jnp.ndarray,
    lw_down: jnp.ndarray,
    sw_net: jnp.ndarray,
    lw_net: jnp.ndarray,
    f_land: jnp.ndarray,
    f_ice: jnp.ndarray,
    f_lake: jnp.ndarray,
    albedo_land: "float | jnp.ndarray",
    T_land: jnp.ndarray,
    emissivity: "float | jnp.ndarray",
    emissivity_land: "float | jnp.ndarray",
    lw_emit_ice_lake: jnp.ndarray,
    albedo_ice: jnp.ndarray,
    albedo_lake: jnp.ndarray,
    emissivity_ice: jnp.ndarray,
    emissivity_lake: jnp.ndarray,
    sfc_emissivity: jnp.ndarray,
    T_sfc_rad: jnp.ndarray,
) -> dict:
    """Per-tile split of one radiation solve's surface fluxes [W/m2, + into
    the surface] for the boundary ``handback_surface_boundary`` built (same
    fractions, albedos, emissivities, land skin and ice/lake emission).

    ``booked_*``: what the ice and lake absorb per unit TILE area (SW, and
    LW excluding their own emission) -- the coupler's ``OwnedTileForcing``;
    their albedo, like the land's, is the same for both beams.
    ``ow_sw_net``/``ow_lw_net``: the open-water share per grid cell area, the
    solved net minus the land, ice and lake shares (plus the ice/lake
    emission the coupler debits), so the tiles sum to the net the atmosphere
    applied exactly -- also when the open-water direct beam sees a
    zenith-dependent albedo the diffuse blend does not carry (vote K3-V10).

    The solver emits ``sfc_emissivity * L_down - lw_net`` (its band Planck
    source at ``T_sfc_rad``), not the boundary's broadband
    ``sfc_emissivity * sigma * T_sfc_rad**4``.  The land's share of that
    difference, by broadband emission, is booked on the land: its LW share
    carries it, and ``land_lw_down_corr`` [W/m2] is what the land call adds
    to its downward LW so it absorbs exactly that share (``eps_land *
    land_lw_down_corr`` per land area).  Without it a cell with no water left
    the difference to nobody (-0.02 W/m2 mean, -0.09 max, MPAS level 3).
    Votes 2026-11-19 (author/codex/GLM): land side, as a downward-LW
    adjustment, split before the land call, mixed cells too.
    """
    sb = constants.sigma_sb
    sw_ice, sw_lake = sw_down * (1.0 - albedo_ice), sw_down * (1.0 - albedo_lake)
    lw_ice, lw_lake = emissivity_ice * lw_down, emissivity_lake * lw_down
    emit_bb = sfc_emissivity * sb * T_sfc_rad ** 4
    pos = emit_bb > 0.0
    # land emission per unit land area over the cell's broadband emission
    w_land = jnp.where(pos, sb * T_land ** 4 / jnp.where(pos, emit_bb, 1.0),
                       0.0)
    land_lw_down_corr = -w_land * (sfc_emissivity * lw_down - lw_net - emit_bb)
    return dict(
        ow_sw_net=(sw_net - f_land * sw_down * (1.0 - albedo_land)
                   - f_ice * sw_ice - f_lake * sw_lake),
        ow_lw_net=(lw_net
                   - f_land * emissivity_land * (lw_down + land_lw_down_corr
                                                 - sb * T_land ** 4)
                   - f_ice * lw_ice - f_lake * lw_lake + lw_emit_ice_lake),
        land_lw_down_corr=land_lw_down_corr,
        booked_sw_net_ice=sw_ice,
        booked_lw_abs_ice=lw_ice,
        booked_sw_net_lake=sw_lake,
        booked_lw_abs_lake=lw_lake,
    )


def surface_temperature_for_lw_boundary(
    radiation: str,
    *,
    T_rad: jnp.ndarray,
    lw_up: jnp.ndarray,
) -> jnp.ndarray:
    """Surface temperature to feed a scheme's longwave boundary.

    A scheme reproduces the surface's true upward LW flux ``LW_out`` only if it
    is fed the temperature consistent with its OWN emissivity convention:

    * ``rrtmgp`` / ``rrtmg`` — use the radiative-equivalent ``T_rad`` paired with
      the tile-blended ``eps_col`` (``eps_col*sigma*T_rad^4 = LW_emit``); the
      ``(1-eps_col)*La`` reflection term then completes ``LW_out``.
    * ``gray`` / ``none`` — gray emits as a BLACK surface (``eps = 1``) and
      cannot honour ``eps_col``, so feeding it ``T_rad`` would emit
      ``sigma*T_rad^4 = LW_emit/eps_col`` and OVERSTATE the flux by ``1/eps_col``.
      Instead derive a black-surface BRIGHTNESS temperature from the complete
      upward flux, ``T_bb = (lw_up/sigma)^0.25``, so ``sigma*T_bb^4 = LW_out``
      exactly.

    Parameters
    ----------
    radiation : str
        Active radiation scheme.
    T_rad : array
        Radiative-equivalent skin temperature (``eps_col*sigma*T_rad^4 =
        LW_emit``).
    lw_up : array
        Total upward LW flux at the surface (``LW_out``) [W/m^2].

    Returns
    -------
    T : array
        Surface temperature to hand the LW boundary.
    """
    if radiation in ("rrtmgp", "rrtmg"):
        return T_rad
    # gray / none: black-surface brightness temperature from the full upward flux.
    return (jnp.maximum(lw_up, 1.0e-6) / constants.sigma_sb) ** 0.25


def surface_emissivity_for_lw_inversion(
    radiation: str,
    *,
    dynamic_emissivity: jnp.ndarray | None,
    static_sfc_emissivity: float | jnp.ndarray,
) -> float | jnp.ndarray:
    """Surface emissivity to invert a held ``lw_net`` back to gross ``lw_down``.

    The coupled drivers reconstruct gross ``lw_down`` from the held net surface
    longwave via ``lw_down = (lw_net + eps*sigma*T^4) / eps``.  For that round
    trip to be exact, ``eps`` MUST equal the emissivity the radiation scheme
    actually EMITTED the boundary with — otherwise a persistent O(1 W/m^2)
    surface-energy bias leaks in (the emissivity mismatch is independent of the
    skin temperature used).  This returns that matching emissivity:

    * ``rrtmgp`` / ``rrtmg`` WITH the dynamic surface-radiation feedback — the
      tile-blended ``eps_col`` (``dynamic_emissivity``, not ``None``), exactly
      what ``solve_columns(sfc_emissivity=emis_col)`` used.
    * ``rrtmgp`` / ``rrtmg`` WITHOUT the feedback (or before the first coupler
      response) — the static config surface emissivity it emitted with.
    * ``gray`` / ``none`` — an idealized BLACK surface (``eps = 1.0``).  Gray
      radiation keeps ``GrayRadiationConfig.sfc_emissivity = 1.0`` and the
      dynamic ``emis_col`` is intentionally NOT threaded into it, so the
      reconstruction must also use ``1.0`` regardless of any config emissivity.

    Parameters
    ----------
    radiation : str
        Active radiation scheme (``"rrtmgp"``, ``"rrtmg"``, ``"gray"``,
        ``"none"``, ...).
    dynamic_emissivity : array or None
        The coupler's tile-blended surface emissivity for this segment, or
        ``None`` when the dynamic feedback is off / unavailable.
    static_sfc_emissivity : float or array
        The static config surface emissivity the scheme falls back to.

    Returns
    -------
    eps : float or array
        Emissivity to use for the ``lw_net`` -> ``lw_down`` inversion.
    """
    if radiation in ("rrtmgp", "rrtmg"):
        if dynamic_emissivity is not None:
            return dynamic_emissivity
        return static_sfc_emissivity
    # gray / none: idealized black surface (emit with eps = 1.0).
    return 1.0


def snow_for_albedo_deblend(
    snow: "jnp.ndarray | None",
    ensemble_size: int,
) -> "jnp.ndarray | None":
    """The snow field a coupled driver may pass to ``static_surface_albedo``.

    Shortwave twin of the emissivity selector above, and the single place both
    coupled drivers make this call, so they cannot drift apart.

    The driver's ``_carry_aux["snow"]`` is the raw segment carry.  On an
    ENSEMBLE run (``ensemble_size > 1``) the driver unpacks
    ``ensemble_mean(carry)`` for the state and the held fluxes but stashes the
    snow carry member-shaped — deliberately, since the next segment restarts
    from the full ensemble.  Handing that member-shaped field to the albedo
    blend would make ``albedo`` member-shaped too and broadcast the 2-D mean
    ``sw_net_sfc`` up to 3-D, mis-shaping every downstream surface forcing
    field.  So ensembles fall back to the bare vegetation albedo, matching the
    existing gate that disables the multilayer land tile for ensembles.

    Scope of that fallback, stated narrowly: ensembles lose only the SNOW
    brightening.  They still gain the ocean/ice/land blend itself, which is the
    first-order fix and the whole point — an ensemble run is NOT byte-identical
    to the pre-fix behaviour, it is corrected without the snow term.

    ``<= 1`` rather than ``== 1``, matching ``ModelDriver._create_ensemble``,
    which treats any size at or below one as serial and leaves the carry
    single-member shaped.

    Parameters
    ----------
    snow : array or None
        Snow water equivalent [kg/m^2] from the driver's carry, or ``None``.
    ensemble_size : int
        The atmosphere driver's ``_ensemble_size``.

    Returns
    -------
    snow : array or None
        ``snow`` on a single-member run; ``None`` otherwise.
    """
    if snow is None or int(ensemble_size) > 1:
        return None
    return snow


def snow_fraction(
    T_low: jnp.ndarray,
    T_freeze: float,
    transition_center_offset_K: float = 2.0,
    transition_width_K: float = 4.0,
) -> jnp.ndarray:
    """Smooth rain/snow partition fraction (Wigmosta 1994 / Dai 2008).

    Linear ramp from 0 (all rain) at
    ``T_low = T_freeze + transition_center_offset_K`` down to 1 (all snow)
    at ``T_low = T_freeze + transition_center_offset_K - transition_width_K``.
    Replaces the hard step ``where(T_low < T_freeze, 1, 0)``, which zeroes
    ``d(snow)/d(T_low)`` on training/DA paths and miscounts mixed-phase
    precipitation in the 0–4 °C band. Single source of truth shared by the
    coupled and earth-system drivers so the two cannot silently diverge.

    Parameters
    ----------
    T_low : array
        Lowest-model-level air temperature [K].
    T_freeze : float
        Freezing point [K] (pass ``constants.T_freeze``).
    transition_center_offset_K : float
        Upper edge of the mixed-phase band above freezing [K] (default 2.0).
    transition_width_K : float
        Total width of the linear ramp [K] (default 4.0).

    Returns
    -------
    snow_frac : array
        Snow fraction in [0, 1].
    """
    return jnp.clip(
        (T_freeze + transition_center_offset_K - T_low) / transition_width_K,
        0.0,
        1.0,
    )


def distribute_column_aod_to_layers(
    aod_col: jnp.ndarray,
    p_half_col: jnp.ndarray,
) -> jnp.ndarray:
    """Distribute column aerosol optical depth to layers by pressure thickness.

    Parameters
    ----------
    aod_col : array, shape (ncol,)
        Total column AOD per column.
    p_half_col : array, shape (ncol, nlev+1)
        Half-level pressures.

    Returns
    -------
    aod_layers : array, shape (ncol, nlev)
        Layer-distributed AOD.
    """
    dp = jnp.clip(p_half_col[:, 1:] - p_half_col[:, :-1], 1.0e-12, None)
    w = dp / jnp.sum(dp, axis=1, keepdims=True)
    return jnp.clip(aod_col, 0.0, None)[:, None] * w


def place_stratospheric_aod_profile_to_layers(
    aod_profile: jnp.ndarray,
    p_edges: jnp.ndarray,
    p_half_col: jnp.ndarray,
) -> jnp.ndarray:
    """Conservatively remap a fixed-pressure-edge AOD profile onto model layers.

    Volcanic stratospheric aerosol is supplied as a per-layer absorption
    optical depth on the forcing file's OWN (altitude -> pressure) grid.  This
    bins it onto the model's pressure layers by fractional pressure overlap,
    so the aerosol lands at its true stratospheric pressure -- unlike
    :func:`distribute_column_aod_to_layers`, which spreads a single column AOD
    by full-column pressure mass and thus dumps ~90 % of a stratospheric layer
    into the troposphere.

    Method: the cumulative-OD curve is sampled at each model half level and the
    per-layer OD is the difference of the cumulative at the layer's two edges.
    The cumulative is interpolated in LOG-pressure, because the source OD is
    ``ext*dz`` -- uniform in geometric height (~ log-pressure) within a source
    layer, NOT uniform in pressure; a linear-pressure CDF would misallocate ~1 %
    of a 0.5 km source layer's OD across a cutting model interface (Codex review
    iter-1).  The remap is exact at source-layer edges and conserves the total
    column OD that falls within the model's pressure range (OD above the model
    top or below the surface edge is dropped -- it cannot be represented).

    The op set (searchsorted / gather / clip / min / max) is piecewise-linear:
    a.e.-differentiable in both ``aod_profile`` and ``p_half_col`` with
    well-defined one-sided gradients (kinks at source/model edges), and
    JIT/vmap-safe.

    Sign/units: optical depth is >= 0 and additive; pressure [Pa].

    Parameters
    ----------
    aod_profile : array, shape (ncol, nsrc)
        Per-source-layer absorption optical depth [-] (>= 0).
    p_edges : array, shape (nsrc+1,)
        Source-layer pressure edges [Pa], ASCENDING (index 0 = top / lowest
        pressure), aligned so ``aod_profile[:, j]`` occupies
        ``[p_edges[j], p_edges[j+1]]``.
    p_half_col : array, shape (ncol, nlev+1)
        Model half-level pressures [Pa] (index 0 = top).

    Returns
    -------
    aod_layers : array, shape (ncol, nlev)
        Layer absorption optical depth [-].
    """
    pe = jnp.asarray(p_edges)                                   # (nsrc+1,)
    aod = jnp.clip(jnp.asarray(aod_profile), 0.0, None)         # (ncol, nsrc)
    # Cumulative OD from the top: cum[:, k] = OD in source layers 0..k-1, so
    # cum aligns to the nsrc+1 source edges ``pe``.
    cum = jnp.concatenate(
        [jnp.zeros((aod.shape[0], 1), aod.dtype), jnp.cumsum(aod, axis=1)],
        axis=1,
    )                                                          # (ncol, nsrc+1)
    # Interpolate the CDF in log-pressure (source OD is uniform in geometric
    # height ~ log-pressure within a layer).
    l_edges = jnp.log(jnp.clip(pe, 1.0e-12, None))             # (nsrc+1,)

    ph = jnp.asarray(p_half_col)
    p_lo = jnp.minimum(ph[:, :-1], ph[:, 1:])                  # (ncol, nlev)
    p_hi = jnp.maximum(ph[:, :-1], ph[:, 1:])

    def _cdf_at(p):
        # Per-column log-pressure interp of the shared-edge cumulative at
        # pressures ``p``; clamps to [0, total] outside [pe[0], pe[-1]].
        lp = jnp.log(jnp.clip(p, 1.0e-12, None))
        idx = jnp.clip(jnp.searchsorted(l_edges, lp) - 1, 0, pe.shape[0] - 2)
        l0 = l_edges[idx]
        l1 = l_edges[idx + 1]
        frac = jnp.clip((lp - l0) / jnp.clip(l1 - l0, 1.0e-12, None), 0.0, 1.0)
        c0 = jnp.take_along_axis(cum, idx, axis=1)
        c1 = jnp.take_along_axis(cum, idx + 1, axis=1)
        return c0 + frac * (c1 - c0)

    return jnp.clip(_cdf_at(p_hi) - _cdf_at(p_lo), 0.0, None)


# --- prognostic sea-ice skin temperature (Semtner 1976 zero-layer + thermal
#     inertia; conductivity Untersteiner 1961 via constants.k_ice_default) ---

# Numerics floor for the skin update [K]: below the coldest observed polar
# surface (~185 K is the terrestrial record, Antarctic plateau) — a guard
# against a pathological flux spike, never active in normal operation.
_ICE_SKIN_FLOOR_K = 185.0


def prognostic_ice_skin_temperature(
    T_skin: jnp.ndarray,
    F_net_down_W_m2: jnp.ndarray,
    sic: jnp.ndarray,
    dt_s: float,
    h_ice_m: float,
    T_freeze_K: float = constants.T_freeze_ocean,
    k_ice_W_m_K: float = constants.k_ice_default,
    T_melt_surface_K: float = constants.T_freeze,
    melt_cap_width_K: float = 0.0,
) -> jnp.ndarray:
    """Advance a prescribed-ice AMIP skin temperature one integration step.

    Semtner (1976) zero-layer thermodynamics — conductive flux through a
    climatological ice slab of thickness ``h_ice_m`` toward the seawater
    freezing point ``T_freeze_K`` at the BASE (ice/ocean interface) — plus
    the slab's half thermal inertia (``C = rho_ice * c_pi * h/2``), which
    turns the diagnostic zero-layer balance into a stably integrable
    prognostic skin:

        C dT_s/dt = F_net_down(atm) + (k_i / h) * (T_base - T_s)

    Signs (surface conventions of the exported ``_sfc_diag`` fluxes):
    ``F_net_down_W_m2 = sw_net_sfc + lw_net_sfc - shflx - lhflx`` — sw/lw net
    positive INTO the surface, turbulent fluxes positive UPWARD out of it, so
    ``F_net_down`` is the net energy gain of the skin from the atmosphere.
    Winter polar night: F_net_down < 0, the skin cools below ``T_freeze_K``
    until conduction from the ocean balances the loss — the equilibrium
    ``T_s = T_base + F_net_down * h / k_i`` of the classic zero-layer model.

    Discretization: backward-Euler in the CONDUCTIVE term (unconditionally
    stable for any ``dt_s``; the atmospheric flux is the lagged explicit
    forcing, refreshed by the physics each step):

        T_new = (T_s + (dt/C)*(F_net + (k_i/h)*T_base)) / (1 + (dt/C)*k_i/h)

    The FULL coupled system (skin + atmosphere recomputing F_net at the new
    skin) is only CONDITIONALLY stable, and the threshold depends on WHEN the
    atmosphere sees the new skin.  If the caller refreshes the surface anchor
    at the SAME cadence as this advance — the MPAS driver re-blends T_sfc every
    model step — the per-step amplification is ``|1 - r*lambda|/(1 + r*g)`` for
    a surface-flux feedback ``lambda = -dF_net/dT_s > 0`` (LW + sensible),
    ``r = dt/C``, ``g = k_i/h``; at the short model step ``dt_s = DT`` this
    keeps ``r*lambda << 1``, stable and monotone for any realistic ``lambda``.
    If instead the anchor is HELD while the skin advances sub-cadence (e.g.
    per-step advance under a once-daily anchor), the effective map reverts to
    the coarse-cadence thresholds (order tens of W/m^2/K, tightening as h
    shrinks) and the melt cap only BOUNDS — does not cure — a cap/floor
    oscillation.  Advance and anchor-refresh cadence MUST match.

    Bounds: melt cap ``T_new <= T_melt_surface_K`` — the FRESH-ICE SURFACE
    melting point (``constants.T_freeze``, i.e. 0 C), NOT the basal seawater
    freezing point ``T_freeze_K`` (``constants.T_freeze_ocean``).  Distinct
    boundary conditions: conduction is toward the warmer seawater-freezing
    base, the surface melts at 0 C (mirrors ``ice/sea_ice.py`` ``T_base`` vs
    ``T_melt_surface``).  A melting skin sheds energy at 0 C — Semtner's melt
    branch, whose meltwater bookkeeping a prescribed-ice run does not carry.
    ``_ICE_SKIN_FLOOR_K`` guards a pathological cold spike.  Open water
    (``sic <= 0``) snaps to ``T_freeze_K`` (seawater freezing) so a cell
    freezing later starts from the freezing point, not a stale skin.

    Limitations. (1) Single-tile: ``F_net_down`` is the BLENDED-cell surface
    flux (computed at ``sic*T_skin + (1-sic)*sst``), used here as the ice-tile
    forcing.  Exact only at ``sic=1``; at marginal ice the true ice-tile
    LW/turbulent flux differs — a documented closure error, most consequential
    during seasonal advance/retreat, second-order because the skin enters the
    anchor weighted by ``sic``.  (2) ``h_ice_m`` is a single global
    climatological thickness (no Arctic~2 m / Antarctic~1 m asymmetry).
    (3) Differentiability: the interior is smooth (``dT_new/dF = r/(1+r*g)``,
    exact), but ``clip`` has zero gradient AT the two caps and ``where(sic>0)``
    zeroes the flux gradient over open water — the physically correct
    dead-gradient of a saturated cap / inactive mask, not a defect.

    Parameters
    ----------
    T_skin : (ncol,) current skin temperature [K].
    F_net_down_W_m2 : (ncol,) net downward atmospheric energy flux [W/m^2].
    sic : (ncol,) sea-ice concentration [0-1].
    dt_s : integration step [s] (the model step DT in the MPAS AMIP loop).
    h_ice_m : climatological slab thickness [m] (tunable; ~2 m Arctic mean).
    T_freeze_K : basal seawater freezing point [K] (conduction base +
        open-water snap).
    k_ice_W_m_K : ice thermal conductivity [W/m/K].
    T_melt_surface_K : fresh-ice surface melting point [K] (upper cap).
    melt_cap_width_K : width [K] of the smooth melt cap.  ``0`` = the hard
        ``clip`` cap; ``> 0`` = ``smooth_min(T_new, T_melt_surface_K,
        sharpness=1/width)`` (LogSumExp, never above the melting point), so
        the skin keeps a nonzero gradient at the cap.  KNOWN DIFFERENCE vs the
        hard cap: a melting skin sits slightly below 0 C, by about
        ``width * ln(1 / (1 - exp(-dT/width)))`` for a per-step warming dT
        (measured per case in tests/unit/test_ice_skin_smooth_cap.py).

    Returns
    -------
    (ncol,) updated skin temperature [K].
    """
    C_areal = 0.5 * constants.rho_ice * constants.c_pi * h_ice_m  # [J/m^2/K]
    g_cond = k_ice_W_m_K / h_ice_m                                # [W/m^2/K]
    r = dt_s / C_areal
    T_new = (T_skin + r * (F_net_down_W_m2 + g_cond * T_freeze_K)) \
        / (1.0 + r * g_cond)
    if melt_cap_width_K == 0.0:
        T_new = jnp.clip(T_new, _ICE_SKIN_FLOOR_K, T_melt_surface_K)
    else:
        from legoesm.core.smooth import smooth_min
        T_new = smooth_min(jnp.maximum(T_new, _ICE_SKIN_FLOOR_K),
                           T_melt_surface_K, 1.0 / melt_cap_width_K)
    return jnp.where(sic > 0.0, T_new, T_freeze_K)


def advance_ice_skin(
    T_skin: jnp.ndarray,
    sw_net: jnp.ndarray,
    lw_net: jnp.ndarray,
    shflx: jnp.ndarray | None,
    lhflx: jnp.ndarray | None,
    sic: jnp.ndarray,
    dt_s: float,
    h_ice_m: float,
    melt_cap_width_K: float = 0.0,
) -> jnp.ndarray:
    """One step of the prognostic ice skin from a lane's surface fluxes.

    Grid-agnostic per-column physics shared by every lane: ``F_net_down =
    sw_net + lw_net - shflx - lhflx`` (sw/lw net [W/m^2, +into surface];
    turbulent fluxes [W/m^2, +upward]; an absent turbulent flux contributes
    nothing), then :func:`prognostic_ice_skin_temperature`.  Inputs are
    flattened to columns and the result has the shape of ``T_skin``.
    """
    shape = jnp.shape(T_skin)
    f_net = (jnp.asarray(sw_net).reshape(-1) + jnp.asarray(lw_net).reshape(-1))
    if shflx is not None:
        f_net = f_net - jnp.asarray(shflx).reshape(-1)
    if lhflx is not None:
        f_net = f_net - jnp.asarray(lhflx).reshape(-1)
    out = prognostic_ice_skin_temperature(
        jnp.asarray(T_skin).reshape(-1), f_net, jnp.asarray(sic).reshape(-1),
        dt_s=dt_s, h_ice_m=h_ice_m, melt_cap_width_K=melt_cap_width_K)
    return out.reshape(shape)

# NOTE: the model has OTHER tropopauses (clouds/cloud_fraction.py): the CAM6
# aist cloud switch (rhminis/rhmaxis) uses the analytic 25000 - 15000
# cos^2(lat) Pa surface (cam6_tropopause_analytic), and CLUBB's clubbtop uses
# CAM's chemistry tropopause (cam_chem_tropopause_level: twmo + polar rule,
# that surface as fallback).  This WMO locator places volcanic aerosol only;
# unifying them is an open follow-up.
def wmo_tropopause_pressure(p_full_col: jnp.ndarray, temp_col: jnp.ndarray,
                            p_bot: float = 5.0e4,
                            p_top: float = 5.0e3) -> jnp.ndarray:
    """WMO (1957) lapse-rate tropopause pressure [Pa] per column: the lowest
    full level in [p_top, p_bot] [Pa] whose lapse rate to the next level up
    is <= 2 K/km and whose mean lapse rate to every higher level within 2 km
    (and to 2 km itself) stays <= 2 K/km.
    NaN where no level qualifies -- incl. any NaN T in the column (it
    poisons z above and every within-2-km test below).
    ``p_full_col``/``temp_col`` (ncol, nlev) in either vertical order;
    heights by hypsometric integration of T.

    ponytail: the tropopause snaps to a full level (no sub-layer interpolation
    of the 2 K/km crossing as in CAM's twmo), i.e. it is located to within one
    layer -- all that the 1/0.5/0 layer weighting below resolves; dry T (not
    virtual) in the hypsometric dz (<0.1% at these heights); the within-2-km
    test loops over all nlev level offsets, O(nlev^2) per column (daily).
    """
    order = jnp.argsort(-p_full_col, axis=1)  # surface first
    p = jnp.take_along_axis(p_full_col, order, axis=1)
    temp = jnp.take_along_axis(temp_col, order, axis=1)
    dz = (constants.R_d / constants.g) * 0.5 * (temp[:, :-1] + temp[:, 1:]) \
        * jnp.log(p[:, :-1] / p[:, 1:])
    z = jnp.concatenate([jnp.zeros_like(dz[:, :1]),
                         jnp.cumsum(dz, axis=1)], axis=1)
    z2 = z[:, :-1] + 2000.0
    temp_2km = jax.vmap(jnp.interp)(z2, z, temp)  # T 2 km above each base level
    # Mean lapse rate j->m <= 2 K/km  <=>  s_m >= s_j with s = T + 2 K/km * z.
    s = temp + 2e-3 * z
    ok = (((temp[:, :-1] - temp[:, 1:]) / dz <= 2e-3)
          & (temp_2km + 2e-3 * z2 >= s[:, :-1])
          & (z2 <= z[:, -1:])  # the 2 km test must fit in the column
          & (p[:, :-1] <= p_bot) & (p[:, :-1] >= p_top))
    n = s.shape[1]
    for m in range(2, n):  # level offsets (static nlev), not columns
        hit = (s[:, m:] >= s[:, :-m]) | (z[:, m:] - z[:, :-m] > 2000.0)
        ok = ok & jnp.pad(hit, ((0, 0), (0, m - 1)), constant_values=True)
    k = jnp.argmax(ok, axis=1)  # first True = lowest qualifying level
    p_tp = jnp.take_along_axis(p[:, :-1], k[:, None], axis=1)[:, 0]
    return jnp.where(ok.any(axis=1), p_tp, jnp.nan)


def stratospheric_layer_weight(p_half_col: jnp.ndarray,
                               lat_rad: jnp.ndarray,
                               p_full_col: jnp.ndarray | None = None,
                               temp_col: jnp.ndarray | None = None,
                               ) -> jnp.ndarray:
    """Per-layer weight for CMIP6 stratospheric (volcanic) aerosol at the
    tropopause, as the ETH/SAGE-3lambda data notes prescribe: 1 above the
    tropopause, 0.5 in the layer holding it, 0 below (the file's values below
    the tropopause are an extrapolated matching tail, not tropospheric
    aerosol).  ``p_half_col`` (ncol, nlev+1) [Pa] in either vertical order,
    ``lat_rad`` (ncol,).

    The tropopause is the column's WMO lapse-rate tropopause
    (``wmo_tropopause_pressure``) when ``p_full_col``/``temp_col`` (ncol, nlev)
    are given, falling back per column to the climatological
    p_tp = 300 - 200 cos^2(lat) hPa (100 hPa tropics, 300 hPa poles) where
    none is found or no T is given.

    ponytail: no temporal smoothing -- the ETH notes ask for the
    instantaneous tropopause.  Measured (scripts/validate/
    check_wmo_tropopause_fv3duo.py, code e4d7a50ff, x64) on FV3-duo C24 L32
    daily checkpoints duo_5d days 1-5: 0% of 3456 columns fall back (also 0%
    at duo_60d days 5-30); the tropopause layer moves >=1 level day-to-day in
    30% of columns, >=2 in 4% (30-60 deg 43%/7%, tropics 20%/2%), 24% of
    moves flip back next day -- consistent with synoptic motion at L32 layer
    spacing; threshold chatter is not separately quantified.  Smooth (e.g. a
    running mean of p_tp) only if that proves material.
    """
    p_tp = (300.0 - 200.0 * jnp.cos(lat_rad) ** 2) * 100.0
    if temp_col is not None:
        p_wmo = wmo_tropopause_pressure(p_full_col, temp_col)
        p_tp = jnp.where(jnp.isnan(p_wmo), p_tp, p_wmo)
    p_tp = p_tp[:, None]
    top = jnp.minimum(p_half_col[:, :-1], p_half_col[:, 1:])
    bot = jnp.maximum(p_half_col[:, :-1], p_half_col[:, 1:])
    return jnp.where(bot <= p_tp, 1.0, jnp.where(top >= p_tp, 0.0, 0.5))


# Columns per host-side chunk of the volcanic SW optics interpolation + remap
# (memory bound only; the result does not depend on it).
_VOLC_SW_COL_CHUNK = 4096


def aerosol_layer_fields(acfg, day, lat_col, p_half_col, w_strat, *,
                         active, lw_active, dtype, lon_col=None):
    """Per-layer aerosol forcing for one day: ``(aerosol_od, ccn_aod,
    aerosol_lw_od, aerosol_sw_volc)``, as the AMIP driver feeds radiation and
    the aerosol-CCN droplet number.  ``ccn_aod`` is None when ``active`` is
    off; the two optical-depth fields are zeros (ncol, nlev) when their switch
    is off.  ``aerosol_sw_volc`` is the volcanic SW aerosol with its own
    per-band optics, ``(ncol, nlev, 3, nband)`` moments ``(tau, tau*omega,
    tau*omega*g)`` in ascending-wavenumber band order, kept out of
    ``aerosol_od``; None when volcanic forcing is off or the volcanic file is a
    legacy column ``aod`` file (which then stays in ``aerosol_od`` with the
    grey aerosol SSA/g).  With ``acfg.sw_band_optics`` the tropospheric
    aerosol is added to ``aerosol_sw_volc`` as moments with the file's own
    per-band ssa/asy and ``aerosol_od`` is zero.  ``lon_col`` [rad] reads the
    SW and CCN aerosol at each column's longitude; None reads their zonal
    mean."""
    from legoesm.forcing.external import (
        get_aerosol_at_time,
        get_aerosol_lw_at_time,
        get_aerosol_sw_band_optics_at_time,
        get_aerosol_sw_volcanic_optics_at_time,
    )

    ncol, nlev = p_half_col.shape[0], p_half_col.shape[1] - 1
    ccn_aod = None
    aerosol_sw_volc = None
    aerosol_od = jnp.zeros((ncol, nlev), dtype=dtype)
    if active:
        _acfg = acfg
        # Volcanic SW with the file's own per-band extinction / SSA / g:
        # each moment is placed at its true stratospheric pressure (linear
        # remap + tropopause weight, so mixing the remapped moments is exact)
        # and kept OUT of the grey ``aerosol_od``.
        # Column chunks bound the host interpolation's (chunk, nsrc, 3, nb)
        # float64 temporaries (the full res6 field is ~1 GiB).
        lat_flat = jnp.reshape(jnp.asarray(lat_col), (ncol,))
        chunks = []
        for c0 in range(0, ncol, _VOLC_SW_COL_CHUNK):
            sl = slice(c0, min(c0 + _VOLC_SW_COL_CHUNK, ncol))
            volc_opt = get_aerosol_sw_volcanic_optics_at_time(
                _acfg, day, lat_flat[sl])
            if volc_opt is None:
                break
            mom, p_edges_v, _band_wn = volc_opt          # (nc, nsrc, 3, nb)
            nc, nsrc, n_m, n_b = mom.shape
            flat = jnp.moveaxis(jnp.asarray(mom).reshape(nc, nsrc, n_m * n_b),
                                -1, 0)                   # (3*nb, nc, nsrc)
            placed = jax.vmap(place_stratospheric_aod_profile_to_layers,
                              in_axes=(0, None, None))(
                flat, jnp.asarray(p_edges_v), p_half_col[sl]) * w_strat[sl]
            chunks.append(jnp.moveaxis(placed, 0, -1).reshape(
                nc, nlev, n_m, n_b).astype(dtype))
        if chunks:
            aerosol_sw_volc = jnp.concatenate(chunks, axis=0)
        # A legacy column-only volcanic file (no ext_sun) stays in the column.
        _trop_cfg = _acfg._replace(volcanic_enabled=False)
        aerosol_col = get_aerosol_at_time(
            _acfg if aerosol_sw_volc is None else _trop_cfg,
            day, lat_grid=lat_col, lon_grid=lon_col,
        )
        aerosol_od = distribute_column_aod_to_layers(
            jnp.asarray(aerosol_col), p_half_col,
        )
        # AOD->CCN input: TROPOSPHERIC column in the visible (550 nm)
        # band, volcanic excluded, from ``ccn_path`` if set.  The Andreae 2009
        # fit is local total AOT: a zonal mean gives polluted E China and the
        # clean N Pacific one droplet number.
        ccn_aod = jnp.asarray(get_aerosol_at_time(
            _trop_cfg._replace(path=_acfg.ccn_path or _acfg.path),
            day, lat_grid=lat_col, band="vis", lon_grid=lon_col,
        )).reshape(ncol).astype(dtype)
        if _acfg.sw_band_optics:
            # The file's own per-band ssa/asy: the grey layer optical depth
            # moves into the per-band moments (tau, tau*ssa_b, tau*ssa_b*g_b),
            # the same tau in every band, so ``aerosol_od`` (radiation's grey
            # aerosol) becomes zero and the optical depth is unchanged.
            if lon_col is None:
                raise ValueError(
                    "sw_band_optics reads the aerosol file at each column's "
                    "longitude; lon_col is required.")
            if _acfg.volcanic_enabled and aerosol_sw_volc is None:
                raise ValueError(
                    "sw_band_optics with a column-only volcanic file: the "
                    "volcanic AOD sits in the grey column and would be given "
                    "the tropospheric file's ssa/asy.  Use a volcanic file "
                    "with its own solar-band optics (ext_sun).")
            ssa_b, g_b = get_aerosol_sw_band_optics_at_time(
                _acfg, day, lat_col, lon_col)
            ssa_b = jnp.asarray(ssa_b, dtype=dtype)[:, None, :]
            g_b = jnp.asarray(g_b, dtype=dtype)[:, None, :]
            tau = aerosol_od.astype(dtype)[:, :, None]
            trop = jnp.stack([jnp.broadcast_to(tau, tau.shape[:2] + ssa_b.shape[-1:]),
                              tau * ssa_b, tau * ssa_b * g_b], axis=2)
            aerosol_sw_volc = (trop if aerosol_sw_volc is None
                               else aerosol_sw_volc + trop)
            aerosol_od = jnp.zeros((ncol, nlev), dtype=dtype)

    # Volcanic stratospheric LONGWAVE aerosol (gap #9): same (ncol,
    # nlev) shape as ``aerosol_od``, default zeros so the SegmentForcing
    # / forcing-dict leaf is a concrete fixed-shape array (no retrace)
    # and a run without volcanic LW aerosol is byte-identical (zeros LW
    # od is a RRTMGP no-op).  ``get_aerosol_lw_at_time`` returns the
    # file's height-resolved ABSORPTION profile (ext*(1-omega), Planck-
    # weighted gray band collapse) plus its pressure edges; the profile
    # is placed at its true stratospheric pressure by a conservative
    # overlap remap -- NOT spread by full-column pressure mass, which
    # dumped ~90% of a stratospheric aerosol into the troposphere.
    aerosol_lw_od = jnp.zeros((ncol, nlev), dtype=dtype)
    if lw_active:
        aerosol_lw_prof = get_aerosol_lw_at_time(
            acfg, day, lat_grid=lat_col,
        )
        if aerosol_lw_prof is not None:
            prof_col, p_edges = aerosol_lw_prof
            aerosol_lw_od = (place_stratospheric_aod_profile_to_layers(
                jnp.asarray(prof_col), jnp.asarray(p_edges), p_half_col,
            ) * w_strat
            ).astype(dtype)
    return aerosol_od, ccn_aod, aerosol_lw_od, aerosol_sw_volc
