"""Kessler warm-rain microphysics as an MPAS operator-split physics forcing.

Adapter that applies the shared column-local Kessler scheme
(:func:`legoesm.atmosphere.physics.microphysics.kessler.kessler_microphysics`)
to an MPAS / Voronoi hydrostatic state and returns physics tendencies in the
operator-split ``physics_fn(state, mesh, sigma_coord, *, phys_state, forcing)``
convention consumed by ``MPASPrimitiveEquationModel._step_jit`` (single rank)
and ``make_voronoi_mpi_step`` (multi rank).  No radiation, no convection — this
is the moisture + condensation forcing for a *moist baroclinic wave*.

Why an adapter and not a new scheme: Kessler itself
(``physics/microphysics/kessler.py``) is purely COLUMN-local — it operates on
``(ncol, nlev)`` arrays with no horizontal coupling.  So this wrapper only has
to (1) pull ``q_v``/``q_c``/``q_r`` out of ``state.tracers``, (2) build the
column thermodynamic inputs Kessler needs (``p_full``, ``p_half``, ``rho``,
``dz``) from the SHARED helpers in ``atmosphere.physics._shared`` and
``grids.vertical`` (nothing re-derived), and (3) repackage the column output as
``MPASHydrostaticTendencies``.  Because the physics is column-local, ``mesh`` is
accepted for signature compliance but unused, and the forcing is correct
per-rank under MPI with NO extra halo exchange — the dycore already
halo-exchanges and advects the tracers mass-consistently.

Operator-split timing: the MPAS step evaluates ``physics_fn`` once on the
post-dynamics state and applies the tendencies forward over ``dt``
(``state += dt · tendency``; see ``_step_jit``).  Kessler defines its
saturation adjustment as an increment/``dt`` rate, so a single forward
application over the SAME ``dt`` recovers the intended adjustment.  ``dt`` is
not part of the ``physics_fn`` signature, so it is bound at build time via
:func:`make_kessler_forcing_mpas`.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants

from legoesm.core.field import Field
from legoesm.core.state import HydrostaticTendencies, MPASHydrostaticTendencies
from legoesm.grids.vertical import (
    HybridSigmaPressureCoordinate,
    pressure_from_sigma,
)
from legoesm.atmosphere.physics._shared import (compute_layer_dz, compute_rho,
                                                virtual_temperature)
from legoesm.atmosphere.physics.microphysics.config import (
    MICROPHYSICS_PRECISION_MODULE, KesslerConfig,
)
from legoesm.core.precision import with_precision_override
from legoesm.atmosphere.physics.microphysics.kessler import kessler_microphysics
from legoesm.atmosphere.physics.microphysics.output import make_zero_hydrometeors

_DIMS_CELL = ("nCells", "level")
_DIMS_EDGE = ("nEdges", "level")
_DIMS_CELL_2D = ("nCells",)
_DIMS_LATLON_3D = ("lat", "lon", "level")
_DIMS_LATLON_2D = ("lat", "lon")
_DIMS_CUBE_3D = ("face", "x", "y", "level")
_DIMS_CUBE_2D = ("face", "x", "y")
_REQUIRED_TRACERS = ("q_v", "q_c", "q_r")


def kessler_column_tendencies(T, p_s, q_v, q_c, q_r, sigma_coord, *, dt, config):
    """Shared column-local Kessler tendencies for every grid adapter.

    The grid-agnostic core of the warm-rain forcing: it lives in ONE place so
    the moisture numerics are identical across the MPAS, spectral and lat-lon
    adapters (each only flattens its horizontal to ``(ncol, nlev)``, calls this,
    and repackages the rates into its grid-specific tendency container).

    Pure ``(ncol, nlev)`` column physics:
      * clips the tracer INPUTS to ``>= 0`` (tracer advection is not
        positive-definite and the dycores apply the prognostic floor only AFTER
        physics, so a tiny post-advection undershoot must not feed a negative
        ``q_c`` into Kessler's accretion);
      * builds the column thermo from the SHARED helpers
        (``pressure_from_sigma`` / ``compute_rho`` / ``compute_layer_dz``);
      * runs the shared ``kessler_microphysics`` core.

    Parameters
    ----------
    T : jax.Array, shape ``(ncol, nlev)``
        Temperature [K].
    p_s : jax.Array, shape ``(ncol,)``
        Surface pressure [Pa].
    q_v, q_c, q_r : jax.Array, shape ``(ncol, nlev)``
        Vapor / cloud / rain mixing ratios [kg/kg] (raw; clipped here).
    sigma_coord : SigmaCoordinate
        Sigma vertical coordinate (callers reject hybrid).
    dt : float
        Physics step [s].
    config : KesslerConfig

    Returns
    -------
    (dT_dt, dq_v_dt, dq_c_dt, dq_r_dt) : tuple of jax.Array ``(ncol, nlev)``
        Latent-heating and vapor / cloud / rain mixing-ratio rates.
    """
    p_full = pressure_from_sigma(sigma_coord.sigma_full, p_s)   # (ncol, nlev)
    p_half = pressure_from_sigma(sigma_coord.sigma_half, p_s)   # (ncol, nlev+1)
    return kessler_column_tendencies_pressure(
        T, p_full, p_half, q_v, q_c, q_r, dt=dt, config=config)


def kessler_column_tendencies_pressure(T, p_full, p_half, q_v, q_c, q_r, *,
                                       dt, config, dz=None, rho=None):
    """Pressure-native body of :func:`kessler_column_tendencies`: the
    tracer floor, the shared rho/dz thermo and the shared Kessler core,
    for a caller that already holds its layer and interface pressures
    (a hybrid-eta dycore such as FV3, where sigma*p_s is not the layer
    pressure).  Same ``(ncol, nlev)`` contract and return tuple; the
    sigma adapter above is this plus ``pressure_from_sigma``.

    ``dz`` (optional, ``(ncol, nlev)``) overrides the shared
    ``compute_layer_dz`` (arithmetic mid-layer pressure).  A dycore whose
    layer mass is ``delp/g`` with ``p_full = delp/dln(p)`` must pass its
    OWN hypsometric thickness so that ``rho*dz == delp/g`` and the
    sedimentation mass the core moves is the mass the dycore removes
    (FV3: 10 % apart on the km=5 deck's thick layers, probe 9963150).
    ``rho`` (optional, ``(ncol, nlev)``) overrides the shared moist
    ``compute_rho`` the same way -- for a caller whose ``dz`` is not the
    vapour-only hypsometric thickness (FV3 ``-DUSE_COND``), so that it
    can keep ``rho*dz == delp/g``.  Both ``None`` = the shared thermo,
    unchanged.
    """
    q_v = jnp.maximum(q_v, 0.0)
    q_c = jnp.maximum(q_c, 0.0)
    q_r = jnp.maximum(q_r, 0.0)
    if rho is None:
        rho = compute_rho(T, p_full, q_v)    # moist ideal-gas density
    if dz is None:
        dz = compute_layer_dz(T, p_half, q_v)  # moist hypsometric thickness

    ncol, nlev = T.shape
    hydro = make_zero_hydrometeors(ncol, nlev, dtype=T.dtype)._replace(
        q_c=q_c, q_r=q_r,
    )
    out = with_precision_override(MICROPHYSICS_PRECISION_MODULE)(
        kessler_microphysics)(
        T=T, q_v=q_v, hydrometeors=hydro,
        p_full=p_full, p_half=p_half, rho=rho, dz=dz,
        dt=dt, config=config,
    )
    return out.dT_dt, out.dq_v_dt, out.dq_c_dt, out.dq_r_dt


def make_kessler_forcing_mpas(dt, config: KesslerConfig | None = None):
    """Build an operator-split MPAS ``physics_fn`` applying Kessler over ``dt``.

    Parameters
    ----------
    dt : float
        Physics step [s].  Bound into the returned closure because the
        dycore's ``physics_fn`` convention passes no timestep.  Must be > 0.

        CONTRACT: the MPAS step applies these tendencies forward with the step's
        OWN ``dt`` (``state += dt_step * tendency``).  Kessler's saturation
        adjustment is an increment/``dt``-here rate, so the caller MUST step the
        model with the SAME ``dt`` used here, or the adjustment is mis-scaled by
        ``dt_step / dt_here``.  (The non-saturation processes are true
        dt-independent rates and are unaffected.)  The benchmark builds and
        steps with one ``dt`` per case, so they always match; the returned
        callable carries ``_bound_dt`` so a wrapper can assert this.
    config : KesslerConfig, optional
        Microphysics configuration (defaults to ``KesslerConfig()``).

    Returns
    -------
    callable
        ``physics_fn(state, mesh, sigma_coord, *, phys_state=None,
        forcing=None) -> MPASHydrostaticTendencies`` carrying ``dT_dt`` (latent
        heating) and ``tracer_tendencies`` for ``q_v``/``q_c``/``q_r``.  Wind
        and surface-pressure tendencies are zero (warm-rain microphysics has no
        direct momentum or surface-pressure source).
    """
    cfg = config if config is not None else KesslerConfig()
    if not (dt > 0.0):
        raise ValueError(f"kessler forcing dt must be > 0, got {dt!r}")
    dt = float(dt)

    def kessler_forcing_mpas(
        state, mesh, sigma_coord, *, phys_state=None, forcing=None,
    ):
        if state.tracers is None or any(
            k not in state.tracers for k in _REQUIRED_TRACERS
        ):
            have = None if state.tracers is None else sorted(state.tracers)
            raise ValueError(
                "kessler_forcing_mpas requires state.tracers with keys "
                f"{_REQUIRED_TRACERS}; got {have}. Initialize the state with "
                "baroclinic_wave_init_mpas(..., moist=True) (or attach the "
                "tracers before stepping)."
            )
        if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
            raise NotImplementedError(
                "kessler_forcing_mpas supports sigma coordinates only "
                "(half-level hybrid pressure is not wired); got "
                f"{type(sigma_coord).__name__}."
            )

        # MPAS state is already (nCells, nlev) = (ncol, nlev): no flatten.
        # The shared column core clips the tracer inputs to >=0 and runs the
        # column thermo + microphysics (see kessler_column_tendencies).
        T = state.T.data                  # (nCells, nlev)
        p_s = state.p_s.data              # (nCells,)
        dT_dt, dq_v_dt, dq_c_dt, dq_r_dt = kessler_column_tendencies(
            T, p_s,
            state.tracers["q_v"].data,
            state.tracers["q_c"].data,
            state.tracers["q_r"].data,
            sigma_coord, dt=dt, config=cfg,
        )

        zeros_edge = jnp.zeros_like(state.u.data)
        zeros_ps = jnp.zeros_like(p_s)
        return MPASHydrostaticTendencies(
            du_dt=Field(data=zeros_edge, name="du_dt_kessler",
                        dims=_DIMS_EDGE, units="m/s^2"),
            dT_dt=Field(data=dT_dt, name="dT_dt_kessler",
                        dims=_DIMS_CELL, units="K/s"),
            dp_s_dt=Field(data=zeros_ps, name="dp_s_dt_kessler",
                          dims=_DIMS_CELL_2D, units="Pa/s"),
            dphis_dt=Field(data=zeros_ps, name="dphis_dt_kessler",
                           dims=_DIMS_CELL_2D, units="m^2/s^3"),
            tracer_tendencies={
                "q_v": Field(data=dq_v_dt, name="dq_v_dt_kessler",
                             dims=_DIMS_CELL, units="kg/kg/s"),
                "q_c": Field(data=dq_c_dt, name="dq_c_dt_kessler",
                             dims=_DIMS_CELL, units="kg/kg/s"),
                "q_r": Field(data=dq_r_dt, name="dq_r_dt_kessler",
                             dims=_DIMS_CELL, units="kg/kg/s"),
            },
        )

    # Introspectable bound timestep so a step wrapper can assert the caller
    # steps with the same dt the saturation-adjustment rate was scaled by.
    kessler_forcing_mpas._bound_dt = dt
    # Warm-rain microphysics is purely column-local (reads only its own column),
    # so the MPI step may SKIP the pre-physics halo exchange for it.
    kessler_forcing_mpas._column_local = True
    return kessler_forcing_mpas


def make_kessler_forcing_spectral(dt, config: KesslerConfig | None = None):
    """Build a spectral-PE ``physics_fn`` applying Kessler warm-rain over ``dt``.

    Mirrors :func:`make_kessler_forcing_mpas` for the global spectral primitive
    equation dycore (:class:`SpectralPrimitiveEquationModel`).  The dycore's
    ``physics_fn`` contract is ``physics_fn(state, grid, sigma_coord,
    forcing_data)`` returning a ``SpectralHydrostaticState`` whose fields are
    *tendencies*: the spectral tendency adds ``.T_hat`` (spectral) and
    ``.tracers[name]`` (grid-space) to the dynamics tendency each RK stage.

    The microphysics is grid-agnostic and column-local, so this adapter only
    bridges representations:
      * inverse-SH ``T_hat`` -> grid temperature and ``p_s = exp(synthesis(
        lnps_hat))`` (tracers ``q_v``/``q_c``/``q_r`` are ALREADY grid-space in
        ``state.tracers``);
      * flatten the horizontal ``(n_lat, n_lon, nlev) -> (ncol, nlev)`` so the
        SAME shared column thermo (``pressure_from_sigma`` / ``compute_rho`` /
        ``compute_layer_dz``) and ``kessler_microphysics`` core used by the MPAS
        adapter apply unchanged;
      * forward-SH the latent-heating rate ``dT/dt`` back to ``T_hat`` (sign as
        produced by Kessler — condensation warms; identical convention to the
        MPAS path which returns ``dT_dt`` directly); tracer rates stay grid-space.

    CONTRACT (same as MPAS): ``dt`` is bound into the closure (the physics_fn
    convention passes no timestep) and the caller MUST step the model with the
    SAME ``dt`` — Kessler's saturation adjustment is an increment/``dt`` rate.
    ``_bound_dt`` carries it for assertion.  Spectral is SINGLE-DEVICE (no MPI);
    this is a physics-capability adapter, not a scaling path.

    Parameters
    ----------
    dt : float
        Physics step [s].  Must be > 0.
    config : KesslerConfig, optional

    Returns
    -------
    callable
        ``physics_fn(state, grid, sigma_coord, forcing_data=None) ->
        SpectralHydrostaticState`` tendency (zero vor/div/lnps/phis tendencies;
        ``T_hat`` latent heating; grid-space ``q_v``/``q_c``/``q_r`` rates).
    """
    cfg = config if config is not None else KesslerConfig()
    if not (dt > 0.0):
        raise ValueError(f"kessler forcing dt must be > 0, got {dt!r}")
    dt = float(dt)

    def kessler_forcing_spectral(state, grid, sigma_coord, forcing_data=None):
        # Deferred imports: SpectralHydrostaticState + the Gaussian SH transforms
        # live in heavier modules; keep them out of module import time and avoid
        # any dynamics<->forcing import cycle.
        from legoesm.grids.gaussian import (
            sh_analysis_3d, sh_synthesis, sh_synthesis_3d,
        )

        if state.tracers is None or any(
            k not in state.tracers for k in _REQUIRED_TRACERS
        ):
            have = None if state.tracers is None else sorted(state.tracers)
            raise ValueError(
                "kessler_forcing_spectral requires state.tracers with keys "
                f"{_REQUIRED_TRACERS}; got {have}. Initialize the spectral state "
                "with a moist q_v (and zero q_c/q_r) before stepping."
            )
        if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
            raise NotImplementedError(
                "kessler_forcing_spectral supports sigma coordinates only "
                "(half-level hybrid pressure is not wired); got "
                f"{type(sigma_coord).__name__}."
            )

        # Spectral -> grid for the prognostics the column scheme needs.
        T_grid = sh_synthesis_3d(grid, state.T_hat.data)   # (n_lat, n_lon, nlev)
        lnps_grid = sh_synthesis(grid, state.lnps_hat.data)  # (n_lat, n_lon)
        p_s_grid = jnp.exp(lnps_grid)
        n_lat, n_lon, nlev = T_grid.shape

        # Flatten the horizontal so the SHARED (ncol, nlev) column core applies
        # unchanged (same contract as the MPAS / lat-lon adapters).  Tracers are
        # grid-space; the core clips the physics INPUT to >=0.
        T = T_grid.reshape(-1, nlev)
        p_s = p_s_grid.reshape(-1)
        dT_dt, dq_v_dt, dq_c_dt, dq_r_dt = kessler_column_tendencies(
            T, p_s,
            state.tracers["q_v"].data.reshape(-1, nlev),
            state.tracers["q_c"].data.reshape(-1, nlev),
            state.tracers["q_r"].data.reshape(-1, nlev),
            sigma_coord, dt=dt, config=cfg,
        )

        # Unflatten back to the spectral grid layout.
        dT_dt_grid = dT_dt.reshape(n_lat, n_lon, nlev)
        dq_v_grid = dq_v_dt.reshape(n_lat, n_lon, nlev)
        dq_c_grid = dq_c_dt.reshape(n_lat, n_lon, nlev)
        dq_r_grid = dq_r_dt.reshape(n_lat, n_lon, nlev)

        # Latent heating -> spectral T tendency; momentum / surface pressure have
        # no warm-rain source (zero spectral tendencies).
        dT_hat = sh_analysis_3d(grid, dT_dt_grid)
        return state.__class__(
            vor_hat=state.vor_hat.replace(data=jnp.zeros_like(state.vor_hat.data)),
            div_hat=state.div_hat.replace(data=jnp.zeros_like(state.div_hat.data)),
            T_hat=state.T_hat.replace(data=dT_hat),
            lnps_hat=state.lnps_hat.replace(
                data=jnp.zeros_like(state.lnps_hat.data)),
            phis_hat=state.phis_hat.replace(
                data=jnp.zeros_like(state.phis_hat.data)),
            tracers={
                "q_v": state.tracers["q_v"].replace(data=dq_v_grid),
                "q_c": state.tracers["q_c"].replace(data=dq_c_grid),
                "q_r": state.tracers["q_r"].replace(data=dq_r_grid),
            },
        )

    kessler_forcing_spectral._bound_dt = dt
    kessler_forcing_spectral._column_local = True
    return kessler_forcing_spectral


def make_kessler_forcing_gridspace(
    dt, *, dims_3d, dims_2d, config: KesslerConfig | None = None,
):
    """Build a cell-centred grid-space Kessler ``physics_fn`` (any FV grid).

    The SHARED warm-rain adapter for every dycore whose ``physics_fn`` receives
    a cell-centred :class:`HydrostaticState` carrying grid-space tracer
    ``Field``\\ s and consumes a :class:`HydrostaticTendencies` — currently the
    lat-lon Arakawa C-grid (:class:`CGridLatLonPrimitiveEquationModel`, dims
    ``("lat","lon","level")``) and the cubed-sphere FV3 C-D grid
    (:class:`CDGridPrimitiveEquationModel`, dims ``("face","x","y","level")``).
    Both call ``physics_fn(state, grid, sigma_coord)`` per RK stage and ADD the
    returned tendency, including ``tracer_tendencies[name]`` for any tracer
    already prognostic in the state; the dynamics advects ``q_v``/``q_c``/``q_r``
    so this adapter supplies only the column microphysics source.

    Grid-agnostic + column-local, so it just flattens the leading horizontal
    axes to ``(ncol, nlev)`` via ``reshape(-1, nlev)`` (works for the lat-lon 3-D
    ``(n_lat,n_lon,nlev)`` and the cube 4-D ``(6,n,n,nlev)`` layouts alike), runs
    the SAME shared column core (:func:`kessler_column_tendencies`), then
    reshapes the rates back to the state's own shape.  The thin
    :func:`make_kessler_forcing_latlon` / :func:`make_kessler_forcing_cube`
    wrappers bind ``dims_3d`` / ``dims_2d`` for their grid.

    CONTRACT (same as MPAS / spectral): ``dt`` is bound into the closure (the
    ``physics_fn`` convention passes no timestep) and the caller MUST step the
    model with the SAME ``dt`` — Kessler's saturation adjustment is an
    increment/``dt`` rate.  ``_bound_dt`` carries it for assertion.  Warm-rain
    is column-local (``_column_local = True``), so an MPI step may skip a
    pre-physics halo exchange for it.

    Parameters
    ----------
    dt : float
        Physics step [s].  Must be > 0.
    dims_3d : tuple[str, ...]
        Dim labels for the returned 3-D tendency Fields (e.g.
        ``("lat","lon","level")`` or ``("face","x","y","level")``).
    dims_2d : tuple[str, ...]
        Dim labels for the returned 2-D tendency Fields.
    config : KesslerConfig, optional

    Returns
    -------
    callable
        ``physics_fn(state, grid, sigma_coord, *, phys_state=None,
        forcing=None) -> HydrostaticTendencies`` carrying ``dT_dt`` (latent
        heating) and ``tracer_tendencies`` for ``q_v``/``q_c``/``q_r``.  Wind
        (``du_dt``/``dv_dt``), surface-pressure and geopotential tendencies are
        zero (warm-rain microphysics has no momentum / surface source).
    """
    cfg = config if config is not None else KesslerConfig()
    if not (dt > 0.0):
        raise ValueError(f"kessler forcing dt must be > 0, got {dt!r}")
    dt = float(dt)

    def kessler_forcing_gridspace(
        state, grid, sigma_coord, *, phys_state=None, forcing=None,
    ):
        if state.tracers is None or any(
            k not in state.tracers for k in _REQUIRED_TRACERS
        ):
            have = None if state.tracers is None else sorted(state.tracers)
            raise ValueError(
                "kessler_forcing requires state.tracers with keys "
                f"{_REQUIRED_TRACERS}; got {have}. Initialize the state with "
                "the moist baroclinic-wave init (baroclinic_wave_init[_latlon]"
                "(..., moist=True)) or attach the tracers before stepping."
            )
        if isinstance(sigma_coord, HybridSigmaPressureCoordinate):
            raise NotImplementedError(
                "kessler_forcing supports sigma coordinates only "
                "(half-level hybrid pressure is not wired); got "
                f"{type(sigma_coord).__name__}."
            )

        T_grid = state.T.data            # (..., nlev) cell-centred
        p_s_grid = state.p_s.data        # (...) cell-centred
        out_shape = T_grid.shape
        nlev = out_shape[-1]

        # Flatten the leading horizontal axes so the SHARED (ncol, nlev) column
        # core applies unchanged (same contract as MPAS / spectral).  The core
        # clips the physics INPUT to >=0.
        T = T_grid.reshape(-1, nlev)
        p_s = p_s_grid.reshape(-1)
        dT_dt_col, dq_v_col, dq_c_col, dq_r_col = kessler_column_tendencies(
            T, p_s,
            state.tracers["q_v"].data.reshape(-1, nlev),
            state.tracers["q_c"].data.reshape(-1, nlev),
            state.tracers["q_r"].data.reshape(-1, nlev),
            sigma_coord, dt=dt, config=cfg,
        )

        # Unflatten the rates back to the state's own grid layout.
        dT_dt = dT_dt_col.reshape(out_shape)
        dq_v = dq_v_col.reshape(out_shape)
        dq_c = dq_c_col.reshape(out_shape)
        dq_r = dq_r_col.reshape(out_shape)

        zeros_3d = jnp.zeros_like(T_grid)
        zeros_2d = jnp.zeros_like(p_s_grid)
        return HydrostaticTendencies(
            du_dt=Field(data=zeros_3d, name="du_dt_kessler",
                        dims=dims_3d, units="m/s^2"),
            dT_dt=Field(data=dT_dt, name="dT_dt_kessler",
                        dims=dims_3d, units="K/s"),
            dp_s_dt=Field(data=zeros_2d, name="dp_s_dt_kessler",
                          dims=dims_2d, units="Pa/s"),
            dphis_dt=Field(data=zeros_2d, name="dphis_dt_kessler",
                           dims=dims_2d, units="m^2/s^3"),
            dv_dt=Field(data=zeros_3d, name="dv_dt_kessler",
                        dims=dims_3d, units="m/s^2"),
            tracer_tendencies={
                "q_v": Field(data=dq_v, name="dq_v_dt_kessler",
                             dims=dims_3d, units="kg/kg/s"),
                "q_c": Field(data=dq_c, name="dq_c_dt_kessler",
                             dims=dims_3d, units="kg/kg/s"),
                "q_r": Field(data=dq_r, name="dq_r_dt_kessler",
                             dims=dims_3d, units="kg/kg/s"),
            },
        )

    kessler_forcing_gridspace._bound_dt = dt
    kessler_forcing_gridspace._column_local = True
    return kessler_forcing_gridspace


def make_kessler_forcing_latlon(dt, config: KesslerConfig | None = None):
    """Lat-lon C-grid Kessler ``physics_fn`` — thin wrapper over
    :func:`make_kessler_forcing_gridspace` binding the lat-lon dim labels.

    The lat-lon C-grid dycore already advects ``q_v``/``q_c``/``q_r`` in
    mass-weighted flux form (``latlon_legacy_pe_tendencies``), so this
    supplies only the column microphysics source.
    """
    return make_kessler_forcing_gridspace(
        dt, dims_3d=_DIMS_LATLON_3D, dims_2d=_DIMS_LATLON_2D, config=config,
    )


def make_kessler_forcing_cube(dt, config: KesslerConfig | None = None):
    """Cubed-sphere FV3 C-D grid Kessler ``physics_fn`` — thin wrapper over
    :func:`make_kessler_forcing_gridspace` binding the cube dim labels.

    The FV3 C-D grid dycore advects ``q_v``/``q_c``/``q_r`` in advective form
    (consistent with its temperature transport); this supplies only the column
    microphysics source.
    """
    return make_kessler_forcing_gridspace(
        dt, dims_3d=_DIMS_CUBE_3D, dims_2d=_DIMS_CUBE_2D, config=config,
    )


def make_kessler_column_physics_fn(sigma_coord, dt,
                                   config: KesslerConfig | None = None):
    """Per-tile Kessler ``column_physics_fn`` for the TILED cube steps.

    The tiled moist steps (``make_tiled_fv3_hydrostatic_moist_step_stage_2d``
    / ``make_tiled_fv3_hydrostatic_step_blocked_2d``) inject column physics
    with the raw-array contract ``fn(T_t, p_s_t, q_v, q_c, q_r) -> (dT,
    dq_v, dq_c, dq_r)`` (each leading-shape-preserving, tile-local).  This
    factory is the Kessler bridge for that contract: it flattens the tile's
    horizontal axes to ``(ncol, nlev)``, runs the SAME shared
    :func:`kessler_column_tendencies` core that
    :func:`make_kessler_forcing_cube` (the np<=6 ``physics_fn`` lane) uses,
    and reshapes back — so the face-sharded and sub-face-tiled lanes run
    IDENTICAL microphysics (the controlled-comparison requirement for the
    cube device ladder).

    Same ``dt`` contract as every Kessler adapter: bound into the closure;
    the caller MUST step with this ``dt`` (saturation adjustment is an
    increment/``dt`` rate).
    """
    if not (float(dt) > 0.0):
        raise ValueError(
            f"make_kessler_column_physics_fn: dt must be a positive physics "
            f"step [s]; got {dt}")
    cfg = config if config is not None else KesslerConfig()

    def fn(T_t, p_s_t, q_v, q_c, q_r):
        shp = T_t.shape
        nlev = shp[-1]
        dT, dq_v, dq_c, dq_r = kessler_column_tendencies(
            T_t.reshape(-1, nlev), p_s_t.reshape(-1),
            q_v.reshape(-1, nlev), q_c.reshape(-1, nlev),
            q_r.reshape(-1, nlev),
            sigma_coord, dt=dt, config=cfg)
        return (dT.reshape(shp), dq_v.reshape(shp), dq_c.reshape(shp),
                dq_r.reshape(shp))

    return fn


KESSLER_TRACER_SLOTS = ("q_v", "q_c", "q_r")   # duo tracer list slots 0, 1, 2


def kessler_tendencies_sixface_jax(state, press, q, *, dt, n, ng, km,
                                   config=None, use_cond=False):
    """The Kessler tendencies of the six-face bundle on the compute
    window: ``(t_dt_c, [dqv, dqc, dqr])`` each ``(6, n, n, km)``, ``t_dt_c``
    the core's own ``L_v*dq/c_pd`` heating (legoESM ``c_pd``, the
    convention every legoESM physics returns; the applier rescales it to
    FV3's ``cp_air``).

    ``use_cond`` (static, default False = the certified program,
    unchanged) is the duo ``-DUSE_COND`` deck (``FV3DuoConfig.use_cond``,
    hydrostatic; Kessler trio = FV3 nwat case 4, so ``q_con = q_c + q_r``
    of slots 1, 2).  ``pt`` is still TEMPERATURE: that lane's close-out
    divides by ``(1+r_vir q_v)(1-q_con)`` (vote V1,
    docs/atmosphere/fv3_duo_use_cond.md), and the Kessler thermodynamics
    use it.  The thickness alone uses Fortran's own input ``T*(1-qd)``
    (vote V7, see below).  What changes is the layer
    thickness FV3 hands physics: ``fv_compute_p_z`` integrates the
    hypsometric height over the CONDENSATE-FREE pressure ``peg``
    (driver/coupled/atmosphere.F90:1203-1225), ``dz = rrg*T_v*dlg``, not
    over ``peln``.  The density is then FV3's column-mass form
    ``den = delp/(grav*dz)`` (fast_sat_adj.F90:167-169, the NH arm; its
    hydrostatic arm :163-165 is the same column mass,
    ``delp/(dpln*rdgas*pt)`` with the density temperature ``pt``) so
    ``rho*dz == delp/grav`` stays EXACT -- the sedimentation the core
    moves is the mass ``fv_update_phys`` removes (no water created or
    lost inside the column, no fixer).  ``q_con`` is ``state["q_con"]``,
    the dynamics' carry (FV3's ``Atm%q_con`` at physics time): on the
    hydrostatic arm the d_sw-transported field, which is NOT the
    post-step tracers' ``qd`` (fv_mapz.F90 does not re-diagnose it
    there); FV3 physics never updates it (fv_update_phys.F90 has no
    q_con), so neither does this bridge.  It is valid as FV3's input only
    right after a dynamics step (the driver's order; the DCMIP IC seeds
    zeros and the dynamics run first).  TWO condensate fields enter the
    thickness, as in Fortran: ``peg`` from this carry (:1212) and ``tvm``
    from FV3's close-out ``pt = T*(1-qd)``, qd of the tracers (:1216)."""
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    n, ng, km = int(n), int(ng), int(km)
    m = n + 2 * ng
    ci = slice(ng, ng + n)
    cfg = config if config is not None else KesslerConfig()
    if len(q) < len(KESSLER_TRACER_SLOTS):
        raise ValueError(
            f"Kessler needs {len(KESSLER_TRACER_SLOTS)} tracers "
            f"{KESSLER_TRACER_SLOTS} in list slots 0..2; the bundle carries "
            f"{len(q)}")
    pt6 = jnp.asarray(state["pt"])
    delp6 = jnp.asarray(state["delp"])
    if pt6.shape != (6, m, m, km):
        raise ValueError(f"pt6 must be (6, m, m, km)={(6, m, m, km)}, got "
                         f"{pt6.shape}")
    peln6 = jnp.transpose(jnp.asarray(press["peln"]), (0, 1, 3, 2))
    pe6 = jnp.transpose(jnp.asarray(press["pe"])[:, 1:n + 1, :, 1:n + 1],
                        (0, 1, 3, 2))
    if pe6.shape != (6, n, n, km + 1) or peln6.shape != (6, n, n, km + 1):
        raise ValueError(f"pe/peln must reach (6, n, n, km+1)="
                         f"{(6, n, n, km + 1)}, got {pe6.shape}/{peln6.shape}")
    T_c = pt6[:, ci, ci]                                  # (6, n, n, km)
    dlnp = peln6[..., 1:] - peln6[..., :-1]
    p_full = delp6[:, ci, ci] / dlnp
    qv_c, qc_c, qr_c = (jnp.asarray(q[i])[:, ci, ci] for i in range(3))
    # FV3's own hypsometric thickness (init_hydro.F90:178-184, delz =
    # -rdgas/grav * T_v * dpeln), with the shared moist rho (same R_d,
    # cancels) this makes rho*dz == delp/FV3_GRAV exactly -- the
    # dycore's column mass -- so the rain the core sediments out is the
    # mass fv_update_phys removes below.  The shared compute_layer_dz
    # (arithmetic mid-layer pressure) is 10 % off on this deck's thick
    # layers (probe 9963150); legoESM's g is 5e-5 off FV3's (codex).
    ncol = 6 * n * n
    rho_c = None
    if use_cond:
        from legoesm.core.fv3_native_physics_coupling import (
            fv3_condensate_free_dlnp, fv3_q_con)
        # :1203-1225: dlg over peg = pe(top) + sum delp*(1-q_con), with
        # q_con = Atm%q_con, the field the dynamics LEFT (atmosphere.F90:
        # 1086-1093 passes Atm%q_con to fv_compute_p_z), carried in
        # state["q_con"] -- NOT re-diagnosed from the tracers: on the
        # hydrostatic arm it is the d_sw-transported q_con (sw_core.F90:
        # 941-955, 1111-1129), which fv_mapz.F90 neither remaps nor
        # re-diagnoses (only :463-470 NH MOIST_CAPPA, :669-674 consv_te)
        if "q_con" not in state:
            raise ValueError(
                "use_cond=True needs state['q_con'], the dynamics' q_con "
                "carry (FV3DuoDynamicsModel under use_cond builds it)")
        qcon6 = jnp.asarray(state["q_con"])
        if qcon6.shape != delp6.shape:
            raise ValueError(f"state['q_con'] must be {delp6.shape}, got "
                             f"{qcon6.shape}")
        dlg = fv3_condensate_free_dlnp(
            pe6[..., 0], delp6[:, ci, ci], qcon6[:, ci, ci])
        # tvm = rrg*pt*(1.+zvir*q_sph) (:1216), FV3's own rdgas/grav/zvir
        # and the RAW q_sph (the tracer floor stays inside the Kessler
        # core); rho below makes R cancel in rho*dz either way.  ``pt``
        # is the pt FV3 hands physics on this (hydrostatic) arm: its
        # close-out divides by (1+r_vir*qv) only (fv_mapz.F90:973-976,
        # `pt = (pt+dtmp/cp*pkz)/(1.+r_vir*q)`; contrast the NH arm
        # :978-982, which also divides by (1.-gz)), leaving T*(1-qd),
        # qd the moist_cp condensate of the REMAPPED tracers -- where the
        # V1 port divides by (1-qd) as well.  So Fortran's tvm input is
        # T_c*(1-qd) with qd = fv3_q_con of these post-dynamics tracers
        # (vote V7: physics geometry reproduces Fortran's input exactly;
        # the Kessler thermodynamics keep the V1 T).
        from legoesm.grids.fv3_native_gridstruct import (FV3_RDGAS,
                                                         FV3_RVGAS)
        zvir = FV3_RVGAS / FV3_RDGAS - 1.0
        pt_fv3 = T_c * (1.0 - fv3_q_con([qv_c, qc_c, qr_c]))
        dz_c = (FV3_RDGAS / FV3_GRAV) * pt_fv3 * (1.0 + zvir * qv_c) * dlg
        rho_c = (delp6[:, ci, ci] / (FV3_GRAV * dz_c)).reshape(ncol, km)
    else:
        dz_c = (constants.R_d
                * virtual_temperature(T_c, jnp.maximum(qv_c, 0.0))
                / FV3_GRAV) * dlnp

    dT, dqv, dqc, dqr = kessler_column_tendencies_pressure(
        T_c.reshape(ncol, km), p_full.reshape(ncol, km),
        pe6.reshape(ncol, km + 1),
        qv_c.reshape(ncol, km), qc_c.reshape(ncol, km), qr_c.reshape(ncol, km),
        dt=dt, config=cfg, dz=dz_c.reshape(ncol, km), rho=rho_c)
    blk = (6, n, n, km)
    return dT.reshape(blk), [d.reshape(blk) for d in (dqv, dqc, dqr)]


def apply_kessler_step_sixface_jax(state, press, q, *, dt, n, ng, km,
                                   ptop, akap, config=None, use_cond=False):
    """One operator-split Kessler warm-rain step on the six-face duo bundle.

    The FV3 duo adapter of the shared column core above
    (``kessler_column_tendencies_pressure``: the same tracer floor, the
    same rho/dz thermo, the same ``kessler_microphysics``) -- a layout
    bridge, not a scheme, living with the other grid adapters because
    ``legoesm.core`` may not import upward.  Column-local, so it needs no halo
    exchange on any lane; the window SPMD lane scatters the owned block
    in and gathers it out exactly as the Held-Suarez twin does.

    Bridge (each read off the code, not assumed):
      * ``state["pt"]`` is TEMPERATURE [K] between steps on BOTH the
        dry and the moist deck: the remap's closing step divides
        ``pt*pkz`` by ``(1 + r_vir*q_sphum)`` (fv_mapz.F90:975,
        ``close_out_pt``), so a moist run hands physics ``T``, not
        ``T_v``.
      * ``p_half`` = ``press["pe"]`` (6, n, n, km+1), sliced and
        transposed as the HS twin does; ``p_full`` = ``delp / d(peln)``,
        FV3's own layer-mean pressure for physics.
      * the tendencies are applied by FV3's OWN moist physics update
        (``fv_update_phys_moist_duo_jax``, fv_update_phys.F90:318-372):
        ``q += dq*dt``; the layer mass follows the net water change
        (``delp *= 1 + dt*sum(dq)``) and the tracers are renormalised to
        it; ``pt += dT*dt*cp_air/cvm`` with the moist heat capacity.  So
        rain that sediments out of the column bottom REMOVES its mass
        (2026-09-24; before this the dry air gained it, GLM HIGH).
        Winds untouched.  The pressures are then rebuilt from the new
        ``delp`` with ``p_var_hydrostatic`` -- the producer that built
        them at the IC -- as the Fortran does at :662-686.
      * tracer list slots ``KESSLER_TRACER_SLOTS`` = q_v, q_c, q_r.
      * ``use_cond`` (static, default False): the ``-DUSE_COND`` layer
        thickness/density of :func:`kessler_tendencies_sixface_jax`;
        the update itself is unchanged (fv_update_phys.F90 has no
        USE_COND/MOIST_CAPPA site).

    Returns ``(state_new, press_new, q_new)`` with the inputs' layouts;
    tracers beyond the three Kessler slots come back renormalised to the
    new layer mass (their mass is conserved), never untouched.
    """
    from legoesm.core.fv3_native_physics_coupling import (
        apply_column_increments_sixface_jax)
    n, ng, km = int(n), int(ng), int(km)
    t_dt_c, q_dt_c = kessler_tendencies_sixface_jax(
        state, press, q, dt=dt, n=n, ng=ng, km=km, config=config,
        use_cond=use_cond)
    # winds untouched (u_dt_c=None): the moist block (c_pd -> cp_air
    # rescale inside) + pressure rebuild only
    st, press2, q2 = apply_column_increments_sixface_jax(
        state, press, q, None, None, None, None, None, t_dt_c,
        dict(enumerate(q_dt_c)), dt=dt, n=n, ng=ng, km=km, ptop=ptop,
        akap=akap)
    return st, press2, q2
