"""State containers for legoESM components.

All states are registered as JAX pytrees so they work seamlessly with
jit, grad, vmap, scan, and checkpoint.
"""

from __future__ import annotations

from typing import NamedTuple, Protocol, runtime_checkable


from legoesm.core.field import Field


# ==============================================================================
# Shallow Water State (Milestone 1)
# ==============================================================================

class ShallowWaterState(NamedTuple):
    """State for the shallow water equations on the sphere.

    All fields are defined on cell centers of the cubed-sphere grid
    with shape (6, n, n) where 6 is the number of faces.

    Fields
    ------
    h : Field
        Fluid depth [m]. Prognostic.
    u : Field
        Zonal velocity [m/s]. Prognostic.
    v : Field
        Meridional velocity [m/s]. Prognostic.
    h_s : Field
        Surface topography height [m]. Static (not time-stepped).
    """
    h: Field
    u: Field
    v: Field
    h_s: Field


# ==============================================================================
# Hydrostatic Primitive Equations (Milestone 2)
# ==============================================================================

class HydrostaticState(NamedTuple):
    """State for the hydrostatic primitive equations in sigma coordinates.

    Unified state type for all hydrostatic grids: cubed-sphere, lat-lon,
    and MPAS Voronoi mesh.  Field shapes depend on the grid type:

    - Cubed-sphere: 3D = (6, n, n, nlev), 2D = (6, n, n)
    - Lat-lon: 3D = (n_lat, n_lon, nlev), 2D = (n_lat, n_lon)
    - MPAS: u = (nEdges, nlev), T/p_s/phis = (nCells, nlev)/(nCells,)

    Fields
    ------
    u : Field
        Wind component [m/s]. Prognostic.
        Cubed-sphere/lat-lon: zonal wind on cell centres.
        MPAS: normal velocity on edges.
    T : Field
        Temperature [K]. Prognostic.
    p_s : Field
        Surface pressure [Pa]. Prognostic.
    phis : Field
        Surface geopotential [m^2/s^2]. Static (not time-stepped).
    v : Field | None
        Meridional wind [m/s]. Prognostic.
        None for MPAS (edge-based normal velocity has no separate v).
    tracers : dict[str, Field] | None
        Tracer mixing ratios as a dictionary. Keys are tracer names
        (e.g., "q_v", "q_c", "q_r"). None when tracers are not in use.
    """
    u: Field
    T: Field
    p_s: Field
    phis: Field
    v: Field | None = None
    tracers: dict[str, Field] | None = None


class HydrostaticTendencies(NamedTuple):
    """Tendencies (time derivatives) for the hydrostatic primitive equations.

    Unified tendency type for all hydrostatic grids. The phis tendency is
    always zero since surface geopotential is static.

    Fields
    ------
    du_dt : Field
        Wind tendency [m/s^2]. Cubed-sphere/lat-lon: zonal wind. MPAS: normal velocity on edges.
    dT_dt : Field
        Temperature tendency [K/s].
    dp_s_dt : Field
        Surface pressure tendency [Pa/s].
    dphis_dt : Field
        Geopotential tendency [m^2/s^3] — always zero.
    dv_dt : Field | None
        Meridional wind tendency [m/s^2]. None for MPAS.
    tracer_tendencies : dict[str, Field] | None
        Optional tracer tendencies from physics (convection, microphysics).
        Keys match HydrostaticState.tracers (e.g. "q_v", "q_c", "q_r").
        None when no physics scheme produces tracer tendencies.
    """
    du_dt: Field
    dT_dt: Field
    dp_s_dt: Field
    dphis_dt: Field
    dv_dt: Field | None = None
    tracer_tendencies: dict[str, Field] | None = None
    # Surface radiative net fluxes [W/m^2, +into surface], carried on the
    # radiation tendency so the lean MPAS/spectral loops can export them to the
    # coupler (the compiled cube/latlon path exports the equivalent via
    # PhysicsOutput; the lean HydrostaticTendencies had no such channel, which
    # left the coupled-voronoi ocean/land tiles forced with zero shortwave).
    # None on non-radiation tendencies and when radiation is inactive; added at
    # the end with None defaults so every existing constructor is unaffected.
    sw_net_sfc: Field | None = None
    lw_net_sfc: Field | None = None
    # Surface precipitation [kg/m^2/s, +into surface], carried on the
    # microphysics tendency so the lean MPAS/spectral loops can export it to the
    # coupler's ocean P-E / land forcing (the compiled path exports the
    # equivalent via PhysicsOutput.precip). None when microphysics is inactive;
    # this is the SURFACE precip (micro sedimentation), NOT the column vapour
    # sink (which is P-E and would double-count the separately-applied evap).
    precip: Field | None = None
    # TOA radiative fluxes (CMOR sign conventions: *_up positive UPWARD /
    # outgoing, sw_down_toa positive DOWNWARD / incoming) [W/m^2], carried on
    # the radiation tendency so the lean MPAS loop can feed the CMOR
    # rlut/rsut/rsdt accumulators (PhysicsOutput carries the equivalent on the
    # compiled path). None on non-radiation tendencies / radiation off.
    sw_up_toa: Field | None = None
    lw_up_toa: Field | None = None
    sw_down_toa: Field | None = None
    # Surface turbulent fluxes [W/m^2, positive UPWARD out of the surface —
    # the CMOR hfss/hfls convention, matching the surface-layer helpers'
    # shflx/lhflx sign], carried on the turbulence tendency for the same CMOR
    # feed.  None when turbulence is off or a scheme computes no surface
    # fluxes.
    shflx_sfc: Field | None = None
    lhflx_sfc: Field | None = None
    # Surface DOWNWELLING radiative fluxes [W/m^2, +down], carried on the
    # radiation tendency for the lean MPAS/spectral loops: an interactive land
    # tile (multilayer Richards on MPAS) needs sw_down/lw_down forcing, and the
    # NET fluxes above cannot be inverted for them without assuming the
    # radiation code's surface albedo/emissivity at the consumer.  None on
    # non-radiation tendencies; appended at the end with None defaults so every
    # existing (incl. positional) constructor is unaffected.
    sw_down_sfc: Field | None = None
    lw_down_sfc: Field | None = None
    # PER-COLUMN process ledger, shape (ncol, N_LEDGER, 2) — the last axis is
    # [water kg/m^2/s, dry-enthalpy W/m^2] and the middle axis indexes
    # ``core.process_ledger.LEDGER_PROCESSES``.  Carried on the COMBINED
    # tendency so the lean MPAS loop can attribute a column's heating/moistening
    # to a NAMED scheme (#1311: --budget-ledger is an FV compiled-segment
    # diagnostic and refuses on this lane, so MPAS had no per-process
    # attribution at all).  Only the PHYSICS rows are filled here; the
    # dynamics/clips rows are stage deltas the dycore step fills.
    #
    # Deliberately a raw array, not a Field: it is not a model variable and has
    # no grid dims.  It is a per-step DIAGNOSTIC and is never checkpointed —
    # unlike PhysicsState, whose save loop np.asarray()s every field and whose
    # restart completeness-validates the overlay, so a new carry field there
    # would risk rejecting existing checkpoints.
    # None (default) = ledger off, byte-identical; appended at the end so every
    # existing (incl. positional) constructor is unaffected.
    ledger_rows: object | None = None
    # CLEAR-SKY TOA up-fluxes [W/m^2, positive UP/outgoing — same CMOR sign as
    # sw_up_toa/lw_up_toa], from the second clouds-off radiation pass
    # (``RadiationConfig.clear_sky_diag``, #843 lean-lane port) for the CMOR
    # rsutcs/rlutcs feed.  None whenever the diagnostic is off (the default) —
    # appended AFTER ``ledger_rows`` (which main added in the meantime) with
    # None defaults, so every existing (incl. positional) constructor of either
    # field set is unaffected.
    sw_up_toa_clr: Field | None = None
    lw_up_toa_clr: Field | None = None
    # Per-column REQUIRED sedimentation sub-step count (int, unclipped) from
    # MG2-style CFL sub-stepping in the microphysics
    # (``MicrophysicsOutput.sed_substeps_required``); a value above the
    # scheme's static cap means that column's fall was clamped.  None when the
    # sub-stepping is off.  Diagnostic only; appended with a None default.
    sed_substeps_required: Field | None = None
    # Surface water flux [kg/m2/s, positive up]: the water the column actually
    # received (the kernel's moisture BC: tiled / prescribed water, else the
    # bulk L_v(T_sfc) inverse).  CMOR evspsbl and the moisture closure read
    # it -- never lhflx / L_v.  Appended LAST so no field index moves.
    evap_sfc: Field | None = None
    # FROZEN part of ``precip`` [kg/m^2/s, +into surface]: the microphysics'
    # ice + snow + graupel plus convective snow, summed like ``precip``.  The
    # interactive land takes its snow from this (the atmosphere's own phase
    # partition, review 2026-10-10 F29).  None when no module publishes it OR
    # when a precipitating module does not (the sum would be incomplete).
    # Appended LAST so no field index moves.
    precip_frozen: Field | None = None
    # Open-water share of the surface turbulent exchange when the coupler's
    # ice/lake handback is consumed (P5c): f_ow x the bulk law on the SST,
    # per grid cell area -- SH/LH [W/m2, +up], water [kg/m2/s, +up], stress
    # [Pa, on the atmosphere].  The ocean's forcing.  None otherwise.
    shflx_ow: Field | None = None
    lhflx_ow: Field | None = None
    evap_ow: Field | None = None
    taux_ow: Field | None = None
    tauy_ow: Field | None = None
    # Ice tile of the split non-land turbulent exchange (sea_ice_flux_split,
    # #2573): the bulk law on the prognostic ice skin, per unit ICE area,
    # SH/LH [W/m2, +up].  The ice skin is charged these.  None otherwise.
    shflx_ice: Field | None = None
    lhflx_ice: Field | None = None
    # Surface stress ON THE SURFACE [Pa, +eastward/northward, CMOR tauu/tauv]:
    # -(1/g) sum(du/dt dp) of the turbulence momentum tendency, i.e. the
    # surface flux the scheme applied (no momentum flux at the model top).
    # Set by the MPAS turbulence bridge only.  Appended LAST.
    taux_sfc: Field | None = None
    tauy_sfc: Field | None = None
    # Convective part of ``precip`` [kg/m^2/s, +into surface] (CMOR prc), set
    # by the hydrostatic convection bridge.  Appended LAST.
    precip_conv_sfc: Field | None = None
    # Net radiation absorbed ABOVE the model top [W/m^2] (RRTMGP overhead
    # layer, heating discarded as in CAM): the energy budget's explicit sink.
    # Set by the radiation bridge only; None otherwise.  Appended LAST.
    rad_absorbed_above_top: Field | None = None
    # Per-level wind tendency of each physics process [m/s^2], data shape
    # (ncol, N_LEDGER, 2, nlev): rows ``process_ledger.LEDGER_PROCESSES``
    # (physics rows only), components (du, dv).  UNSCALED rates, as the
    # cache keeps them under a physics cadence.  ``make_physics(
    # momentum_rows=True)`` only; None = off.  Appended LAST.
    momentum_rows: Field | None = None
    # Half-level SEDIMENTATION mass fluxes of the water species [kg/m^2/s,
    # +downward], data (ncol, nlev+1, 6) in conservation.WATER_MASS_SPECIES
    # order, step-mean; top 0, bottom = surface precipitation.  Published by
    # microphysics that report it (Kessler, conserving form); read by the
    # ICON-NH column lane to move momentum / enthalpy with falling water.
    # None = not reported.  Appended LAST.
    sed_flux_half: Field | None = None
    # Prescribed land exchange, per unit LAND area, for external accounting.
    shflx_land: Field | None = None
    lhflx_land: Field | None = None
    evap_land: Field | None = None
    taux_land: Field | None = None
    tauy_land: Field | None = None

    # TOFD explicit solid-Earth sink and native energy-adjoint heat diagnostics.
    tauu_tofd: Field | None = None
    tauv_tofd: Field | None = None
    tofd_ke_heat: Field | None = None
    drag_tofd: Field | None = None
    du_tofd: Field | None = None
    dv_tofd: Field | None = None
    dT_tofd: Field | None = None
    tofd_energy_residual: Field | None = None
    tofd_momentum_u_residual: Field | None = None
    tofd_momentum_v_residual: Field | None = None
    tauu_tofd_cam_old: Field | None = None
    tauv_tofd_cam_old: Field | None = None
    tauu_tofd_source: Field | None = None
    tauv_tofd_source: Field | None = None
    # ICON KOE sub-grid condensation heating [K/s], diagnostic only.
    ttend_clcov: Field | None = None


    # Instantaneous ICON convection-scheme output, never fed back to physics.
    lpi: Field | None = None
    mlpi: Field | None = None
    koi: Field | None = None
    lfd: Field | None = None
    cape: Field | None = None
    # Downward SW at the surface [W/m^2] as visible beam, visible diffuse,
    # near-infrared beam and near-infrared diffuse light (SW_DOWN_SFC_BANDS), from
    # a solve with a surface albedo for each; None otherwise.  Appended LAST.
    sw_down_sfc_vis_beam: Field | None = None
    sw_down_sfc_vis_dif: Field | None = None
    sw_down_sfc_nir_beam: Field | None = None
    sw_down_sfc_nir_dif: Field | None = None
    # Part of ``evap_sfc`` that left snow or ice, charged L_s there [kg/m^2/s, +up,
    # frost negative].  The column took it as vapour worth L_v; None = the surface
    # told of none.  Appended LAST.
    evap_frozen_sfc: Field | None = None


# Those four fields, in the order of the surface albedo by band.
SW_DOWN_SFC_BANDS = tuple(
    k for k in HydrostaticTendencies._fields if k.startswith("sw_down_sfc_"))


# Pressure velocity [Pa/s, top first] supplied by the host to column physics.
HOST_OMEGA_FORCING_KEY = "clubb_host_omega"

# Slot contract of the MPAS lean-loop ``sfc_diag`` export tuple, shared by BOTH
# producers — the serial ``MPASPrimitiveEquationModel._step_jit`` and the MPI
# ``parallel.voronoi_mpi._step`` — and by the consumer
# ``ModelDriver._feed_mpas_cmip_accumulators`` / ``_marshal_land_forcing``.
# The tuple is ``(sw_net_sfc, lw_net_sfc, precip) + extras``, so extras key *i*
# is tuple slot *i + 3*: 3 rlut, 4 rsut, 5 rsdt, 6 hfss, 7 hfls, 8/9 the surface
# DOWNWELLING pair the interactive land needs, 10/11 the clear-sky TOA pair for
# CMOR rsutcs/rlutcs.
#
# It lives HERE, imported by both producers, because the two hand-maintained
# copies DID drift: the MPI producer stopped at slot 7 while the consumer read
# slots 10/11, so a ONE-rank Voronoi MPI run — which
# ``_mpas_cmip_feed_enabled`` explicitly enables the CMOR feed for — accepted
# ``--clear-sky-diag`` and silently published no rsutcs/rlutcs.  A shared
# constant makes that class of drift impossible instead of merely tested-for.
# The three fixed leading slots of the same tuple, so a consumer can derive an
# extras index instead of hand-counting the prefix.
MPAS_SFC_DIAG_BASE_KEYS = ("sw_net_sfc", "lw_net_sfc", "precip")
MPAS_SFC_DIAG_EXTRA_KEYS = (
    "lw_up_toa", "sw_up_toa", "sw_down_toa",
    "shflx_sfc", "lhflx_sfc",
    "sw_down_sfc", "lw_down_sfc",
    "sw_up_toa_clr", "lw_up_toa_clr",
    # slot 12: the microphysics' REQUIRED CFL sedimentation sub-step count
    # (int, unclipped).  Appended at the END so every existing slot index is
    # unchanged; the driver logs it so an overflow (the loop clamped, the
    # species fell slower than its terminal speed) is visible in a real run
    # instead of dying only under the strict abort.
    "sed_substeps_required",
    # slot 13: the surface water flux the column received [kg/m2/s, +up]
    # (turbulence ``evap_sfc``); appended at the END so no existing slot
    # index moves.  CMOR evspsbl / moisture closure read this, never hfls/L_v.
    "evap_sfc",
    # slot 14: the FROZEN part of the slot-2 precip [kg/m2/s] (F29): the
    # interactive land's snowfall.  Appended at the END, no index moves.
    "precip_frozen",
    # slots 15-19: the open-water share of the turbulent exchange under the
    # coupler ice/lake handback (P5c), None otherwise.  Appended at the END.
    "shflx_ow", "lhflx_ow", "evap_ow", "taux_ow", "tauy_ow",
    # slots 20-21: the ice tile's turbulent heat fluxes under
    # sea_ice_flux_split (#2573), None otherwise.  Appended at the END.
    "shflx_ice", "lhflx_ice",
    # slots 22-24: surface stress (CMOR tauu/tauv) and convective precip
    # (CMOR prc).  Appended at the END, no index moves.
    "taux_sfc", "tauy_sfc", "precip_conv_sfc",
    # slot 25: net radiation absorbed above the model top [W/m^2] (energy
    # budget sink).  Appended at the END, no index moves.
    "rad_absorbed_above_top",
    # slots 26-31: applied solid-Earth sink: tauu/tauv [Pa], positive SURFACE gain (unlike
    # taux_ow/tauy_ow atmospheric sign). Never reapplied as a boundary stress.
    # CAM old-wind atmospheric-sign diagnostics are NOT exported in this tuple.
    "tauu_tofd", "tauv_tofd", "tofd_ke_heat", "tofd_energy_residual",
    "tofd_momentum_u_residual", "tofd_momentum_v_residual",
    # slots 32-36: prescribed-land tile exchange, atmospheric sign
    "shflx_land", "lhflx_land", "evap_land", "taux_land", "tauy_land",
    # slots 37-40: the sunlight at the surface by band and beam, None without a
    # surface albedo by band.  Appended at the END.
    *SW_DOWN_SFC_BANDS,
    # slot 41: the part of slot 13 that left snow or ice, None where the surface
    # tells of none.  Appended at the END.
    "evap_frozen_sfc",
)

# Extras the MPI producer deliberately leaves EMPTY (published as None at their
# contract slot, so every other slot keeps its index).
#
# EMPTY since #1321.  This used to hold the surface downwelling pair
# ("sw_down_sfc", "lw_down_sfc"), which drives the interactive multilayer land
# tile: the MPI lane published them as None, ``_marshal_land_forcing`` requires
# both, so it returned None every step and the Richards soil silently never
# advanced — no skin temperature, no beta_land.  Filling them was deferred out
# of the CMOR-diagnostic port as "a behaviour change that belongs in its own
# change"; #1321 IS that change, so the pair is now published.
#
# The machinery stays: a future extra that one producer cannot fill belongs
# here rather than being dropped from the tuple, because a SHORTER tuple is
# what misindexes every slot after it.
MPAS_SFC_DIAG_MPI_UNPUBLISHED: tuple[str, ...] = ()

# Optional suffix of the surface diagnostic tuple. The legacy tuple keeps
# its original length when neither lightning diagnostic is enabled.
MPAS_SFC_DIAG_CONVECTIVE_KEYS = ("lpi", "mlpi", "koi", "lfd", "cape")


def convective_sfc_diag_slots(tend) -> tuple:
    """Append ICON's 2-D slots when either flag's diagnostics were exported."""
    if getattr(tend, "lpi", None) is None and getattr(tend, "lfd", None) is None:
        return ()
    return tuple(getattr(tend, key) for key in MPAS_SFC_DIAG_CONVECTIVE_KEYS)


class FV3HydrostaticState(NamedTuple):
    """State for FV3 hydrostatic PE with D-grid prognostic winds.

    Winds are stored at D-grid cell corners (6, n+1, n+1, nlev).
    Scalars at cell centres (6, n, n[, nlev]).
    """
    u_d: Field    # D-grid x-velocity (6, n+1, n+1, nlev)
    v_d: Field    # D-grid y-velocity (6, n+1, n+1, nlev)
    T: Field      # Temperature (6, n, n, nlev)
    p_s: Field    # Surface pressure (6, n, n)
    phis: Field   # Surface geopotential (6, n, n)
    tracers: dict[str, Field] | None = None


class FV3HydrostaticTendencies(NamedTuple):
    """Tendencies for FV3 hydrostatic PE (D-grid winds)."""
    du_d_dt: Field   # (6, n+1, n+1, nlev)
    dv_d_dt: Field   # (6, n+1, n+1, nlev)
    dT_dt: Field     # (6, n, n, nlev)
    dp_s_dt: Field   # (6, n, n)
    dphis_dt: Field  # (6, n, n) — always zero
    tracer_tendencies: dict[str, Field] | None = None
    # Optional advective-form tracer tendencies (6, n, n, nlev) per key, keyed
    # like FV3HydrostaticState.tracers (e.g. "q_v"/"q_c"/"q_r").  None when the
    # state carries no tracers (dry dycore).  Transported consistently with T
    # (the FV3 hydrostatic core advects scalars in advective form).


# PhysicsState is defined in legoesm.atmosphere.physics.physics_state
# (authoritative, concrete-array version).  Import from there directly:
#   from legoesm.atmosphere.physics.physics_state import PhysicsState


# ==============================================================================
# Physics Module Protocol
# ==============================================================================

@runtime_checkable
class PhysicsModuleProtocol(Protocol):
    """Interface contract for all physics parameterization modules.

    Every physics factory (make_radiation_physics, make_turbulence_physics, etc.)
    must return a callable matching this protocol.  The return is a 2-tuple
    of (tendencies, updated_phys_state).
    """
    def __call__(
        self,
        state: HydrostaticState,
        grid,
        coord,
        phys_state=None,
    ) -> tuple: ...

    def set_time(self, day_of_year: float, seconds_of_day: float) -> None: ...
    def reset_state(self) -> None: ...


# ==============================================================================
# Tracer Transport State (Prescribed-wind transport)
# ==============================================================================

class TracerState(NamedTuple):
    """State for prescribed-wind tracer transport.

    Used for DCMIP-2012 transport test cases where the wind field is
    prescribed analytically and only tracers are prognostic.

    Time is included as a prognostic variable so that SSP-RK3 evaluates
    the prescribed wind at the correct intermediate times for each
    Runge-Kutta stage (dtime_dt = 1.0).

    Fields
    ------
    tracers : Field
        Tracer mixing ratios. Shape (6, n, n, nlev, n_tracers).
        The last axis indexes individual tracers.
    time : Field
        Current simulation time [s]. Scalar (shape ()).
    """
    tracers: Field
    time: Field


# ==============================================================================
# Non-Hydrostatic Compressible Euler Equations
# ==============================================================================

class NonHydrostaticState(NamedTuple):
    """State for the fully compressible non-hydrostatic Euler equations.

    Uses reference-state subtraction: prognostic variables are perturbations
    from a 1D hydrostatically balanced reference state rho_0(z), theta_0(z).

    3D fields at full levels: shape (6, n, n, nlev).
    Vertical velocity at interfaces: shape (6, n, n, nlev+1).
    2D surface fields: shape (6, n, n).
    Tracers: shape (6, n, n, nlev, n_tracers).

    Fields
    ------
    u : Field
        Zonal wind [m/s]. Shape (6, n, n, nlev).
    v : Field
        Meridional wind [m/s]. Shape (6, n, n, nlev).
    w : Field
        Vertical velocity [m/s] at half (interface) levels.
        Shape (6, n, n, nlev+1). Lorenz staggering.
        Boundary conditions: w=0 at model top, w=v_h.grad(z_s) at surface.
    theta_prime : Field
        Potential temperature perturbation [K]. theta' = theta - theta_0(z).
        Shape (6, n, n, nlev).
    rho_prime : Field
        Dry density perturbation [kg/m^3]. rho' = rho - rho_0(z).
        Shape (6, n, n, nlev).
    phis : Field
        Surface geopotential [m^2/s^2]. Static (not time-stepped).
        Shape (6, n, n).
    tracers : Field
        Tracer mixing ratios [kg/kg]. Shape (6, n, n, nlev, n_tracers).
        For dry runs: n_tracers=0 (empty last axis).
        For moist runs: tracers[...,0]=q_vapor, [..1]=q_cloud, [..2]=q_rain.
    """
    u: Field
    v: Field
    w: Field
    theta_prime: Field
    rho_prime: Field
    phis: Field
    tracers: Field


class NonHydrostaticTendencies(NamedTuple):
    """Tendencies (time derivatives) for the non-hydrostatic equations.

    Same pytree structure as NonHydrostaticState so that SSP-RK3
    tree_map works correctly. The phis tendency is always zero.
    """
    du_dt: Field
    dv_dt: Field
    dw_dt: Field
    dtheta_prime_dt: Field
    drho_prime_dt: Field
    dphis_dt: Field
    dtracers_dt: Field


# ==============================================================================
# MPAS Voronoi Mesh States
# ==============================================================================

class MPASShallowWaterState(NamedTuple):
    """State for shallow water equations on an MPAS Voronoi mesh.

    Uses the TRiSK C-grid staggering: thickness on cells, normal
    velocity on edges, topography on cells.

    Fields
    ------
    h : Field
        Fluid depth [m]. Shape (nCells,). Prognostic.
    u : Field
        Normal velocity [m/s]. Shape (nEdges,). Prognostic.
        Positive in the direction from cellsOnEdge[0] to cellsOnEdge[1].
    h_s : Field
        Surface topography height [m]. Shape (nCells,). Static.
    """
    h: Field
    u: Field
    h_s: Field


class MPASShallowWaterTendencies(NamedTuple):
    """Tendencies for the MPAS shallow water equations.

    Same pytree structure as MPASShallowWaterState prognostic fields.
    """
    dh_dt: Field
    du_dt: Field


# ==============================================================================
# MPAS Voronoi Mesh Ocean States
# ==============================================================================

# ==============================================================================
# MPAS Voronoi Mesh Atmosphere States
# ==============================================================================

# Backward-compatibility aliases — MPAS uses the unified types with v=None.
MPASHydrostaticState = HydrostaticState
MPASHydrostaticTendencies = HydrostaticTendencies


class MPASNonHydrostaticState(NamedTuple):
    """State for the non-hydrostatic compressible Euler equations on MPAS.

    Uses TRiSK C-grid staggering: normal velocity on edges, all other
    prognostic variables on cells. Vertical velocity w uses Lorenz
    staggering at interface levels.

    Fields
    ------
    u : Field
        Normal velocity [m/s]. Shape (nEdges, nlev). Prognostic.
    w : Field
        Vertical velocity [m/s] at interface levels.
        Shape (nCells, nlev+1). Lorenz staggering.
    theta_prime : Field
        Potential temperature perturbation [K]. Shape (nCells, nlev).
    rho_prime : Field
        Dry density perturbation [kg/m^3]. Shape (nCells, nlev).
    phis : Field
        Surface geopotential [m^2/s^2]. Shape (nCells,). Static.
    tracers : Field
        Tracer mixing ratios [kg/kg]. Shape (nCells, nlev, n_tracers).
    """
    u: Field
    w: Field
    theta_prime: Field
    rho_prime: Field
    phis: Field
    tracers: Field


class MPASNonHydrostaticTendencies(NamedTuple):
    """Tendencies for the MPAS non-hydrostatic equations."""
    du_dt: Field
    dw_dt: Field
    dtheta_prime_dt: Field
    drho_prime_dt: Field
    dphis_dt: Field
    dtracers_dt: Field


# ==============================================================================
# Doubly-periodic Cartesian plane non-hydrostatic state (CRM rollout)
# ==============================================================================
#
# Staged-not-integrated: this state pytree is the prognostic container for
# the future plane non-hydrostatic dycore (CRM rollout, PR2b). PR2a ships
# the state class plus mass-integral helpers consumed by the column-kernel
# refactor; the dycore body that produces and consumes the state lands in
# PR2b. Until then no public factory dispatches into it.
#
# Convention
# ----------
# Vertical-LAST axis layout, matching ``NonHydrostaticState`` (cubed-sphere)
# and ``MPASNonHydrostaticState``. All ``Field`` wrappers carry ``.data``
# JAX arrays of the listed shapes; tendency objects share the same pytree
# shape so ``jax.tree_util.tree_map`` works through SSP-RK3 averaging.
#
# Arakawa-C staggering (matches PR1 ``PlaneGrid`` + ``plane_operators``):
#   - scalar / cell centre: ``(ny, nx, nlev)``
#   - u at x-faces: ``(ny, nx, nlev)`` — no duplicated periodic endpoint
#   - v at y-faces: ``(ny, nx, nlev)`` — no duplicated periodic endpoint
#   - w at z-interfaces (Lorenz): ``(ny, nx, nlev+1)``
#   - phis: ``(ny, nx)``
#   - tracers: ``(ny, nx, nlev, n_tracers)``

class PlaneNonHydrostaticState(NamedTuple):
    """State for the non-hydrostatic compressible Euler equations on a
    doubly-periodic Cartesian plane.

    Uses reference-state subtraction: prognostic variables are
    perturbations from a 1D hydrostatically balanced reference state
    ``rho_0(z)``, ``theta_0(z)``.

    All horizontal arrays have shape ``(ny, nx, ...)`` with no
    duplicated periodic endpoint — periodic neighbours come from
    ``jnp.roll`` / ``jnp.pad(..., mode='wrap')`` in
    ``plane_operators``.

    Fields
    ------
    u : Field
        Zonal wind [m/s] at x-faces (Arakawa-C).
        Shape ``(ny, nx, nlev)``.
    v : Field
        Meridional wind [m/s] at y-faces (Arakawa-C).
        Shape ``(ny, nx, nlev)``.
    w : Field
        Vertical velocity [m/s] at half (interface) levels.
        Shape ``(ny, nx, nlev+1)``. Lorenz staggering.
        Rigid boundary conditions: ``w = 0`` at model top and bottom
        (the plane is flat — surface geopotential ``phis`` is zero).
    theta_prime : Field
        Potential temperature perturbation [K]. ``theta' = theta - theta_0(z)``.
        Shape ``(ny, nx, nlev)``.
    rho_prime : Field
        Dry density perturbation [kg/m^3]. ``rho' = rho - rho_0(z)``.
        Shape ``(ny, nx, nlev)``.
    phis : Field
        Surface geopotential [m^2/s^2]. Static (not time-stepped).
        Shape ``(ny, nx)``. Zero on a flat plane.
    tracers : Field
        Tracer mixing ratios [kg/kg]. Shape ``(ny, nx, nlev, n_tracers)``.
        PR2a accepts ``n_tracers == 0`` only (empty last axis). Tracer
        transport on the plane lands in PR3 together with microphysics.
    """
    u: Field
    v: Field
    w: Field
    theta_prime: Field
    rho_prime: Field
    phis: Field
    tracers: Field


# iter-241: cherry-picked from feature/crm-plane-spectral commit
# edbae138 ("Spectral plane CRM: state pytree + filter wrapper around
# FD dycore", 2026-05-24). That branch was never merged into main,
# leaving src/legoesm/atmosphere/dynamics/les/spectral_plane.py with
# broken ``from legoesm.core.state import SpectralPlanePhysicsState,
# SpectralPlanePhysicsTendencies`` imports. The two pytree classes
# below are the minimum required to unblock the spectral_plane
# import + restore plane_spectral coverage in
# tests/atmosphere/nonhydrostatic/integration/test_run_rcemip_long_cross_grid_smoke.py
# (which still has an xfail-strict marker that will fire as XPASS
# once the runtime ``float(jnp.log(100.0))`` Metal bug in
# spectral_pe.py is also resolved).
class SpectralPlanePhysicsState(NamedTuple):
    """Spectral (2D-Fourier xy + physical z) plane non-hydrostatic state.

    Pseudo-spectral counterpart of :class:`PlaneNonHydrostaticState`.
    Horizontal axes (y, x) are stored as ``rfft2`` complex coefficients
    of shape ``(ny, nx_r)`` with ``nx_r = nx // 2 + 1``; the vertical
    axis is unchanged (physical-space full levels at cell centres,
    half levels for ``w``).

    Fields
    ------
    u_hat, v_hat : Field
        Horizontal-Fourier coefficients of zonal/meridional wind
        components at full levels, shape ``(ny, nx_r, nlev)`` complex.
        Stored at the Arakawa-C ``u``-face / ``v``-face location in
        physical space — but the rfft2 of a face-staggered field is
        the same as the rfft2 of the cell-centred field (the
        face/cell distinction in physical space disappears in the
        spectral representation because the FFT basis functions are
        already located at every position). The factor-of-``i·kx`` /
        ``i·ky`` operators applied below ARE the C-grid PG/divergence
        adjoint pair.
    w_hat : Field
        Vertical velocity coefficients at half levels, shape
        ``(ny, nx_r, nlev+1)`` complex.
    theta_prime_hat, rho_prime_hat : Field
        Perturbation potential temperature / density at full levels,
        shape ``(ny, nx_r, nlev)`` complex.
    phis : Field
        Surface geopotential — kept PHYSICAL (real) and static, shape
        ``(ny, nx)``. Zero on a flat plane; included for parity with
        the FD plane state.
    tracers_hat : Field
        Tracer mixing-ratio coefficients, shape
        ``(ny, nx_r, nlev, n_tracers)`` complex.
    """
    u_hat: Field
    v_hat: Field
    w_hat: Field
    theta_prime_hat: Field
    rho_prime_hat: Field
    phis: Field
    tracers_hat: Field


class SpectralPlanePhysicsTendencies(NamedTuple):
    """Tendencies for the spectral plane non-hydrostatic equations.

    Same pytree shape as :class:`SpectralPlanePhysicsState` so
    ``jax.tree_util.tree_map`` works for SSP-RK3 averaging.
    """
    du_hat_dt: Field
    dv_hat_dt: Field
    dw_hat_dt: Field
    dtheta_prime_hat_dt: Field
    drho_prime_hat_dt: Field
    dphis_dt: Field
    dtracers_hat_dt: Field


class PlaneNonHydrostaticTendencies(NamedTuple):
    """Tendencies (time derivatives) for the plane non-hydrostatic equations.

    Same pytree structure as :class:`PlaneNonHydrostaticState` so
    ``jax.tree_util.tree_map`` works for SSP-RK3 averaging and physics
    coupling. ``dphis_dt`` is always zero because the plane surface is
    static; it is kept for pytree shape compatibility with the existing
    NH tendency interface.
    """
    du_dt: Field
    dv_dt: Field
    dw_dt: Field
    dtheta_prime_dt: Field
    drho_prime_dt: Field
    dphis_dt: Field
    dtracers_dt: Field


# ==============================================================================
# MPAS Voronoi Mesh Ocean States
# ==============================================================================

class MPASOceanState(NamedTuple):
    """State for ocean primitive equations on an MPAS Voronoi mesh.

    Uses TRiSK C-grid staggering: tracers/SSH on cells, normal
    velocity on edges.

    Fields
    ------
    u : Field
        Normal velocity [m/s]. Shape (nEdges, nlev). Prognostic.
    T : Field
        Potential temperature [degC]. Shape (nCells, nlev). Prognostic.
    S : Field
        Salinity [PSU]. Shape (nCells, nlev). Prognostic.
    eta : Field
        Sea surface height [m]. Shape (nCells,). Prognostic.
    w : Field
        Vertical velocity [m/s]. Shape (nCells, nlev+1). Diagnostic field
        computed from flux divergence on half levels (surface first,
        bottom = 0).
    H_bathy : Field
        Bathymetry depth [m]. Shape (nCells,). Positive downward. Static.
    land_mask : Field
        Ocean mask. Shape (nCells,). 1=ocean, 0=land. Static.
    rho_ref_z : Field or None
        Optional horizontally-uniform reference density profile [kg/m³].
        Shape (nlev,). Frozen at init time from ``EOS(T_init, S_init,
        p_hydro)`` averaged over wet cells.  When present, the
        baroclinic PGF uses ``ρ' = ρ − ρ_ref(z)`` instead of
        ``ρ' = ρ − ρ_0``, attacking the partial-cell PGF residual at
        the seed (project_mpas_etopo_instability.md §"Option B").
        Static — never updated during integration.  None disables.
    """
    u: Field
    T: Field
    S: Field
    eta: Field
    w: Field
    H_bathy: Field
    land_mask: Field
    rho_ref_z: Field | None = None
    # Prognostic TKE [m^2/s^2] at the interior interfaces, Field
    # (nCells, nlev-1) — carried across model steps when the prognostic
    # TKE vertical-mixing closure is active (vertical_mixing.tke.prognostic
    # =True), mirroring LatLonCGridOceanState.tke: each step runs ONE
    # backward-Euler TKE solve seeded from this field and stores the update
    # back.  Default None -> inert (the diagnostic quasi-steady Mode-B
    # chain): zero behaviour change for every existing MPAS run/restart.
    # APPENDED LAST so positional/tuple consumers keep their field order.
    tke: Field | None = None
    # Explicit sink/source of the depth-dependent tracer step
    # (MPASOceanConfig.tracer_dt_level_ratio): per column, the cumulative
    # content the acceleration itself added, sum_k h*dT [K m] and sum_k h*dS
    # [psu m] (RULE 0 sink: area * (sum_k h*T - accel_heat) closes wherever
    # the unaccelerated step conserves; see MPASOceanConfig).  Seeded to zero by MPASOceanModel.seed_accel_sink when the
    # ratio is set; None otherwise (no change to any other run's carry).
    accel_heat: Field | None = None
    accel_salt: Field | None = None
    # Frictional heat not yet registered in ``T`` [K m], Field (nCells,): what
    # the storage precision cannot resolve waits here (RULE 0; same slot as
    # the cube ocean).  None: the heat is rounded with ``T`` instead.
    heat_residual: Field | None = None
    # What the storage precision of T and S dropped, cell by cell (fp32 only,
    # ``legoesm.ocean.tracer_remainder``): the tracers are T + T_lo, S + S_lo.
    T_lo: Field | None = None
    S_lo: Field | None = None


class MPASOceanTendencies(NamedTuple):
    """Tendencies for MPAS ocean primitive equations.

    F_slow_u is the depth-mean of the full nonlinear momentum tendency
    (Coriolis via PV flux + PGF + KE).  Passed to the barotropic solver
    as slow forcing (MOM6 pattern, Hallberg & Adcroft 2009).  Issue #160.
    """
    du_dt: Field
    dT_dt: Field
    dS_dt: Field
    deta_dt: Field
    F_slow_u: Field | None = None
    # The friction part of the full momentum tendency (lateral and explicit
    # vertical viscosity, bottom drag, the upwind part of the vertical
    # momentum transport): its work comes back as heat.
    du_dt_friction: Field | None = None
    # -grad(p'/rho_0) of the full momentum tendency: the step compares its work
    # with the potential energy the tracer transport releases.
    du_dt_pressure: Field | None = None
    # share of dT_dt / dS_dt exchanged within the ocean (all mixing); the water it
    # lifts is paid with heat
    dT_mixing: object = None
    dS_mixing: object = None


def with_dyn_tendencies(phys_state, state_before, state_after, dt):
    """Write the dynamics tendencies a process-split step hands to physics.

    ``dyn_tendency_T`` / ``dyn_tendency_qv`` = ``(state_after - state_before)
    / dt`` in the state's own array layout (convection reshapes them like T).
    ``state_before`` is the state just after the previous physics increment
    and ``state_after`` the state physics now receives (post dycore energy
    fixer), so ``dt`` spans the whole interval and only dynamics changes are
    counted.  No-op when ``phys_state`` is None or the state carries no
    ``q_v`` tracer (the consumers then raise).  Duck-typed on
    ``phys_state._replace`` so core needs no physics import.
    """
    if phys_state is None:
        return phys_state
    tr_b, tr_a = state_before.tracers, state_after.tracers
    if tr_b is None or tr_a is None or "q_v" not in tr_b or "q_v" not in tr_a:
        return phys_state
    inv_dt = 1.0 / dt
    dT = (state_after.T.data - state_before.T.data) * inv_dt
    dq = (tr_a["q_v"].data - tr_b["q_v"].data) * inv_dt
    return phys_state._replace(dyn_tendency_T=dT, dyn_tendency_qv=dq)
