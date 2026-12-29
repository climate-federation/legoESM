"""Single-column model (SCM) driver for legoESM.

Issue #277: a minimal, dycore-free driver that exercises the atmospheric
physics pipeline on a single (lat, lon) column. Intended for
parameterization integration tests, stability sweeps, and idealized
process studies (e.g. radiative-convective equilibrium, GABLS-style
boundary layer cases).

The SCM reuses the canonical hydrostatic physics factory
(`legoesm.atmosphere.physics.combined.make_physics`) so any scheme that
works in the full 3-D model also works here without modification. There
is no horizontal advection from the dynamical core, no pressure-gradient
force, and no intrinsic Coriolis — only column tendencies from
radiation, convection, turbulence, microphysics, and gravity-wave drag,
optionally augmented by a user-supplied :class:`SCMForcing` that
contributes external large-scale forcing (Coriolis + geostrophic wind,
large-scale subsidence, prescribed horizontal-advection tendencies, and
the Phase-B prescribed-surface-flux hooks).  Tendencies are then
combined and integrated with forward Euler, RK2, or RK4.

Example
-------
>>> from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
>>> from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
>>> from legoesm.atmosphere.physics import (
...     PhysicsConfig, RadiationConfig, TurbulenceConfig,
... )
>>> cfg = PhysicsConfig(
...     radiation=RadiationConfig(scheme="gray"),
...     turbulence=TurbulenceConfig(scheme="louis"),
... )
>>> forcing = SCMForcing(
...     f_c=1e-4,
...     u_geo=lambda t: jnp.full(40, 8.0),
... )
>>> scm = SingleColumnModel.create(
...     physics_config=cfg, nlev=40, dt=300.0,
...     latitude_deg=0.0, T_profile=jnp.linspace(220.0, 295.0, 40),
...     forcing=forcing,
... )
>>> final_state, history = scm.run(nsteps=288, save_every=12)
"""

from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.conservation import apply_water_positivity
from legoesm.core.tracers import (
    N_INACT_INFO,
    THOMPSON_AEROSOL_SCHEME,
    make_full_moisture_registry,
    option_tracers,
)
from legoesm.core.field import Field
from legoesm.core.state import HydrostaticState, HydrostaticTendencies
from legoesm.core.column_stepping import (
    ab2_effective_tendency,
    build_explicit_integrators,
    register_integrator,
)
from legoesm.grids.vertical import SigmaCoordinate, create_sigma_coordinate
from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
from legoesm.atmosphere.physics.turbulence.config import refuse_retired_turbulence
from legoesm.atmosphere.physics.microphysics.integration import (
    make_microphysics_physics,
    min_tracer_slots,
)
from legoesm.atmosphere.physics._shared import compute_rho
from legoesm.atmosphere.physics.microphysics.thompson import (
    initial_aerosol_numbers,
    initial_droplet_number,
    require_aerosols,
)
from legoesm.atmosphere.physics.physics_state import (
    PhysicsState,
    init_physics_state,
)
from legoesm.atmosphere.forcing.scm.scm_forcing import (
    SCMForcing,
    add_tendencies,
    compute_forcing_tendencies,
    default_forcing,
    inject_prescribed_T_sfc_into_phys_state,
    inject_prescribed_surface_fluxes_into_phys_state,
    subsidence_w_profile,
    validate_forcing,
    validate_forcing_against_state,
)


_DIMS_3D = ("face", "x", "y", "level")
_DIMS_2D = ("face", "x", "y")
DEFAULT_MICROPHYSICS_SUBSTEPS = 1


class SCMGrid(NamedTuple):
    """Minimal grid object for the single-column model.

    Exposes the ``grid_lat`` / ``grid_lon`` / ``radius`` attributes
    consumed by the radiation and GWD integration helpers. Shape is
    ``(1, 1)`` so column reshapes give ``ncol = 1``.
    """
    grid_lat: jax.Array  # (1, 1, 1) [rad]
    grid_lon: jax.Array  # (1, 1, 1) [rad]
    radius: float
    #: the GCM cell area [m^2] the column stands for, declared by its case;
    #: None = undeclared (area-aware schemes such as Sundqvist then refuse)
    grid_area: jax.Array | None = None
    #: land fraction [0-1] the case declares for the column; None =
    #: undeclared (land-scaled schemes such as CAM6 McFarlane then refuse)
    land_frac: jax.Array | None = None

    @property
    def lat(self) -> jax.Array:
        """Column latitude [rad], the name the turbulence lane reads."""
        return self.grid_lat

    @property
    def grid_coriolis(self) -> jax.Array:
        return 2.0 * constants.Omega * jnp.sin(self.grid_lat)

    @property
    def grid_n_columns(self) -> int:
        return 1

    @property
    def grid_shape_2d(self) -> tuple[int, int, int]:
        return (1, 1, 1)


def make_scm_grid(latitude_deg: float, longitude_deg: float = 0.0,
                  cell_area_m2: float | None = None,
                  land_frac: float | None = None) -> SCMGrid:
    """Build a single-column grid at the given latitude/longitude.

    ``cell_area_m2`` is the GCM cell the column stands for and ``land_frac``
    the column's land fraction, both declared by the case; ``None`` leaves
    either undeclared."""
    lat = jnp.asarray([[[jnp.deg2rad(latitude_deg)]]])
    lon = jnp.asarray([[[jnp.deg2rad(longitude_deg)]]])
    area = None if cell_area_m2 is None else jnp.full((1, 1, 1), cell_area_m2)
    lf = None if land_frac is None else jnp.full((1, 1, 1), land_frac)
    return SCMGrid(grid_lat=lat, grid_lon=lon, radius=constants.R_earth,
                   grid_area=area, land_frac=lf)


def make_column_state(
    nlev: int,
    *,
    T_profile: jax.Array,
    q_v_profile: jax.Array | None = None,
    q_c_profile: jax.Array | None = None,
    u: float | jax.Array = 0.0,
    v: float | jax.Array = 0.0,
    p_s: float = 1.0e5,
    phis: float = 0.0,
    dtype=None,
) -> HydrostaticState:
    """Construct a `HydrostaticState` of shape (1, 1, nlev) for the SCM.

    Profiles are indexed top-to-bottom (k=0 = model top, k=nlev-1 =
    surface), matching `HybridSigmaPressureCoordinate` / `SigmaCoordinate`
    conventions.
    """
    if dtype is None:
        dtype = jnp.float64 if jax.config.read("jax_enable_x64") else jnp.float32

    T_profile = jnp.asarray(T_profile, dtype=dtype)
    if T_profile.size != nlev:
        raise ValueError(
            f"T_profile must have {nlev} elements, got {T_profile.size}"
        )
    T_data = T_profile.reshape(1, 1, 1, nlev)

    def _wind_data(value, name: str):
        arr = jnp.asarray(value, dtype=dtype)
        if arr.ndim == 0:
            return jnp.full((1, 1, 1, nlev), arr, dtype=dtype)
        if arr.size != nlev:
            raise ValueError(f"{name} must be scalar or have {nlev} elements")
        return arr.reshape(1, 1, 1, nlev)

    u_data = _wind_data(u, "u")
    v_data = _wind_data(v, "v")
    p_s_data = jnp.full((1, 1, 1), p_s, dtype=dtype)
    phis_data = jnp.full((1, 1, 1), phis, dtype=dtype)

    tracers = None
    if q_v_profile is not None:
        q_v_arr = jnp.asarray(q_v_profile, dtype=dtype)
        if q_v_arr.size != nlev:
            raise ValueError(
                f"q_v_profile must have {nlev} elements, got {q_v_arr.size}"
            )
        q_v_arr = q_v_arr.reshape(nlev)
        tracers = {
            "q_v": Field(
                data=q_v_arr.reshape(1, 1, 1, nlev),
                name="q_v", dims=_DIMS_3D, units="kg/kg",
            )
        }

    # Optional cloud-liquid IC (a saturated-start moist column: seeding q_c keeps
    # total water q_t = q_v + q_c consistent instead of dropping the cloud mass).
    if q_c_profile is not None:
        q_c_arr = jnp.asarray(q_c_profile, dtype=dtype)
        if q_c_arr.size != nlev:
            raise ValueError(
                f"q_c_profile must have {nlev} elements, got {q_c_arr.size}"
            )
        if tracers is None:
            tracers = {}
        tracers["q_c"] = Field(
            data=q_c_arr.reshape(1, 1, 1, nlev),
            name="q_c", dims=_DIMS_3D, units="kg/kg",
        )

    return HydrostaticState(
        u=Field(data=u_data, name="u", dims=_DIMS_3D, units="m/s"),
        T=Field(data=T_data, name="T", dims=_DIMS_3D, units="K"),
        p_s=Field(data=p_s_data, name="p_s", dims=_DIMS_2D, units="Pa"),
        phis=Field(data=phis_data, name="phis", dims=_DIMS_2D, units="m^2/s^2"),
        v=Field(data=v_data, name="v", dims=_DIMS_3D, units="m/s"),
        tracers=tracers,
    )


def _apply_tendencies(
    state: HydrostaticState,
    tend: HydrostaticTendencies,
    dt: float,
) -> HydrostaticState:
    """Apply scaled tendencies to a column state (used by every integrator).

    Tracer behaviour:
    - Every species present in ``state.tracers`` is carried forward; if
      a matching tendency is returned it is added.
    - Any tracer tendency returned by physics whose species is *not*
      already in ``state.tracers`` is materialised from zero — this is
      what lets microphysics/convection introduce ``q_c``, ``q_r``,
      ``q_i``, etc. without the SCM silently dropping them.
    - No positivity clipping is applied here. Schemes that need positive
      mixing ratios must enforce that themselves (most do). SCM-only
      microphysics substepping, when enabled, reduces the explicit step
      seen by the scheme instead of clipping this generic state update.
    """
    new_u = state.u.replace(data=state.u.data + dt * tend.du_dt.data)
    new_T = state.T.replace(data=state.T.data + dt * tend.dT_dt.data)
    new_p_s = state.p_s.replace(data=state.p_s.data + dt * tend.dp_s_dt.data)
    new_v = state.v
    if state.v is not None and tend.dv_dt is not None:
        new_v = state.v.replace(data=state.v.data + dt * tend.dv_dt.data)

    if tend.tracer_tendencies is None and state.tracers is None:
        new_tracers = None
    else:
        new_tracers = {}
        existing = state.tracers or {}
        tend_tracers = tend.tracer_tendencies or {}
        # Carry every existing species; add tendency if returned.
        for k, fld in existing.items():
            if k in tend_tracers:
                new_tracers[k] = fld.replace(
                    data=fld.data + dt * tend_tracers[k].data
                )
            else:
                new_tracers[k] = fld
        # Materialise any new species introduced by physics tendencies.
        for k, tend_fld in tend_tracers.items():
            if k in new_tracers:
                continue
            zero = jnp.zeros_like(tend_fld.data)
            new_tracers[k] = Field(
                data=zero + dt * tend_fld.data,
                name=k,
                dims=tend_fld.dims if tend_fld.dims else _DIMS_3D,
                units="kg/kg",
            )

    return HydrostaticState(
        u=new_u, T=new_T, p_s=new_p_s, phis=state.phis,
        v=new_v, tracers=new_tracers,
    )


def _start_aerosol_numbers(state, sigma_coord, config, profiles):
    """The state with its first ``nwfa``, ``nifa`` and ``N_c`` [1/kg]: the
    caller's ``(nlev,)`` profiles, else WRF's own start values."""
    p_s = state.p_s.data.reshape(1)
    T, q_v, q_c = (x.data.reshape(1, -1) for x in (
        state.T, state.tracers["q_v"], state.tracers["q_c"]))
    p_full = sigma_coord.pressure_at_full(p_s)
    start = initial_aerosol_numbers(
        T, q_v, q_c, p_full, sigma_coord.pressure_at_half(p_s),
        state.phis.data.reshape(1) / constants.g, config)
    unknown = set(profiles).difference({*start, "N_c"})
    if unknown:
        raise ValueError(f"number_profiles has unknown tracers {sorted(unknown)}; "
                         "microphysics='thompson_aerosol' starts nwfa, nifa and N_c")
    given = {k: jnp.broadcast_to(jnp.asarray(v, T.dtype), T.shape) for k, v in profiles.items()}
    start.update(given)
    require_aerosols(start["nwfa"])
    start.setdefault("N_c", initial_droplet_number(q_c, start["nwfa"], compute_rho(T, p_full, q_v)))
    return state._replace(tracers={**state.tracers, **{
        k: state.tracers[k].replace(data=v.reshape(state.T.data.shape)) for k, v in start.items()}})


def apply_tendencies(
    state: HydrostaticState,
    tend: HydrostaticTendencies,
    dt: float,
) -> HydrostaticState:
    """Apply SCM tendencies to a hydrostatic column state."""
    return _apply_tendencies(state, tend, dt)


def _validate_microphysics_substeps(microphysics_substeps: int) -> int:
    """Return a validated fixed microphysics substep count."""
    if (
        isinstance(microphysics_substeps, bool)
        or int(microphysics_substeps) != microphysics_substeps
    ):
        raise ValueError(
            "microphysics_substeps must be a positive integer; "
            f"got {microphysics_substeps!r}."
        )
    microphysics_substeps = int(microphysics_substeps)
    if microphysics_substeps < 1:
        raise ValueError(
            "microphysics_substeps must be a positive integer; "
            f"got {microphysics_substeps}."
        )
    return microphysics_substeps


def _microphysics_substepped_forward_euler(
    *,
    microphysics_fn: Callable,
    get_grid: Callable[[], SCMGrid],
    get_sigma_coord: Callable[[], SigmaCoordinate],
    microphysics_substeps: int,
    forcing: SCMForcing | None = None,
) -> Callable:
    """Build an SCM-only forward-Euler wrapper with microphysics substeps.

    The supplied outer tendency ``f`` is expected to exclude microphysics.
    It is evaluated once per SCM step, preserving the existing coupling for
    radiation/convection/turbulence/GWD and their ``PhysicsState`` updates.
    The microphysics tendency is re-evaluated on each fixed substep with a
    factory built at ``dt / microphysics_substeps``.
    """
    n_substeps = _validate_microphysics_substeps(microphysics_substeps)

    def step(state, phys_state, f, dt, t):
        nonmicro_tend, phys_out = f(state, phys_state, t)
        sub_dt = dt / n_substeps
        grid = get_grid()
        sigma_coord = get_sigma_coord()

        # read-only phys_state for a fn that advertises it (combined-physics
        # protocol), carrying the prescribed large-scale w the outer tendency
        # sees: WRF Thompson reads it (vote U13a)
        kw = {}
        if getattr(microphysics_fn, "_wants_phys_state_ro", False):
            kw["phys_state"] = with_prescribed_w(phys_state, forcing, t, state)

        def substep(carry, _i):
            sub_state, base_tend = carry
            micro_tend = microphysics_fn(sub_state, grid, sigma_coord, **kw)
            tend = add_tendencies(base_tend, micro_tend)
            sub_state = _apply_tendencies(sub_state, tend, sub_dt)
            return (sub_state, base_tend), None

        (new_state, _), _ = jax.lax.scan(
            substep,
            (state, nonmicro_tend),
            jnp.arange(n_substeps, dtype=jnp.int32),
        )
        return new_state, phys_out

    return step


def with_prescribed_w(phys_state, forcing, t, state):
    """KNOWN DIFFERENCE: the SCM uses prescribed large-scale w in dyn_w_ls.

    ICON and Thompson share this input with the SCM forcing. The SCM has no
    divergence operator. A missing physics state stays None.
    """
    if phys_state is None:
        return None
    _w = subsidence_w_profile(forcing, t, state.T.data.shape[-1],
                              state.T.data.dtype)
    return phys_state._replace(dyn_w_ls=jnp.broadcast_to(_w, state.T.data.shape))


def _tendency_fn(physics_fn, grid, sigma_coord, forcing: SCMForcing | None = None,
                 *, icon_turb=False, sea_ice_frac=None, options=()):
    """Return a closure ``(state, phys_state, t) -> (tend, phys_state_out)``.

    Used by the time-integrator strategies so they all share the same
    physics-evaluation interface regardless of which scheme is active.
    ``t`` is the **stage time** in seconds since model start (RK stages
    pass intermediate values); it is forwarded to ``forcing`` callables
    so time-dependent geostrophic wind, prescribed surface forcing, etc.
    are evaluated at the correct sub-step time.  ``forcing=None`` is a
    no-op.
    """
    def f(state, phys_state, t):
        # For ``prescribe="T_s"``: write the prescribed skin temperature
        # into ``phys_state.surface_T_sfc_override`` so the turbulence
        # scheme's bulk-flux call sees ``T_sfc != T[..., -1]`` and
        # produces a non-zero sensible flux.  Lowest air temperature
        # evolves freely under that flux (do NOT mutate state.T[-1] —
        # collapses the gradient — Phase B codex iter-1 high finding).
        # Also notify radiation via ``physics_fn.set_T_sfc_override`` so
        # surface longwave emission uses the same prescribed value
        # (Phase B v2 codex iter-2 high finding — without this the
        # boundary was silently split between turbulence and radiation).
        #
        # The radiation hook is process-local mutable closure state on
        # ``physics_fn``; wrap the call in try/finally so the override
        # is always cleared, preventing leakage across SCM instances
        # that share a ``physics_fn`` (Phase B v2 codex iter-5 high
        # finding).
        rad_hook = None
        hook_armed = False
        if forcing is not None and forcing.prescribe == "T_s":
            phys_state = inject_prescribed_T_sfc_into_phys_state(
                phys_state, forcing.T_s(t),
            )
            rad_hook = getattr(physics_fn, "set_T_sfc_override", None)
            if callable(rad_hook):
                rad_hook(phys_state.surface_T_sfc_override)
                hook_armed = True

        # For ``prescribe="fluxes"`` with ``flux_to_closure``: hand THIS
        # stage's surface flux to the turbulence closure as its lower boundary
        # condition instead of injecting it as a column tendency.  Evaluated at
        # the stage time ``t``, so an RK stage and a diurnal cycle stay
        # consistent; ``compute_forcing_tendencies`` skips its own injection
        # under the same flag, so the flux is applied exactly once.
        if (forcing is not None and forcing.prescribe == "fluxes"
                and forcing.flux_to_closure):
            # PhysicsState is the ONLY carrier for this flux and the column
            # injection is switched off, so a None carry would drop it
            # silently -- the injector's own None-tolerance is for composing
            # with configurations that have no prescribed flux at all.
            if phys_state is None:
                raise ValueError(
                    "SCMForcing.flux_to_closure=True needs a PhysicsState to "
                    "carry the per-step surface flux, but phys_state is None; "
                    "the flux would be applied nowhere."
                )
            phys_state = inject_prescribed_surface_fluxes_into_phys_state(
                phys_state,
                wth=None if forcing.w_th_s is None else forcing.w_th_s(t),
                wqv=None if forcing.w_qv_s is None else forcing.w_qv_s(t),
            )

        ftend = None
        # The large-scale forcing is the SCM's dynamics: hand its T / q_v
        # tendencies to physics' dynamics-tendency consumers (zero where the
        # SCM has no forcing of that variable).  A prescribed surface flux
        # injected at the lowest cell is surface physics, not dynamics, so it
        # is left out of that hand-off.
        _dT_dyn = _dq_dyn = jnp.zeros_like(state.T.data)
        if forcing is not None:
            ftend = compute_forcing_tendencies(
                state, sigma_coord, forcing, t, option_tracers=options)
            _dyn = ftend
            if forcing.prescribe == "fluxes" and not forcing.flux_to_closure:
                _dyn = compute_forcing_tendencies(
                    state, sigma_coord,
                    forcing._replace(prescribe="none", w_th_s=None,
                                     w_qv_s=None), t)
            if _dyn.dT_dt is not None:
                _dT_dyn = _dyn.dT_dt.data
            _ftr = _dyn.tracer_tendencies
            if _ftr is not None and "q_v" in _ftr:
                _dq_dyn = _ftr["q_v"].data
        if phys_state is not None:
            phys_state = with_prescribed_w(
                phys_state._replace(dyn_tendency_T=_dT_dyn,
                                    dyn_tendency_qv=_dq_dyn),
                forcing, t, state)

        try:
            icon_kwargs = {}
            if icon_turb:
                from legoesm.atmosphere.physics.turbulence.icon_turb import ICON_TURB_KINEMATICS

                # The SCM prescribes horizontal homogeneity. Its two
                # horizontal wind derivative fields are identically zero.
                zero = jnp.zeros_like(state.T.data)
                icon_kwargs = {"forcing": {
                    ICON_TURB_KINEMATICS: (zero, zero),
                    "T_sfc": jnp.broadcast_to(jnp.asarray(forcing.T_s(t)).reshape(-1),
                                              (state.p_s.data.size,)),
                    "sea_ice_frac": sea_ice_frac,
                }}
            tend, phys_out = physics_fn(
                state, grid, sigma_coord, phys_state=phys_state, **icon_kwargs,
            )
        finally:
            if hook_armed:
                rad_hook(None)

        if ftend is not None:
            tend = add_tendencies(tend, ftend)
        return tend, phys_out
    return f


def _average_tendencies(*tends, weights):
    """Linear combination of HydrostaticTendencies with the given weights."""
    if len(weights) != len(tends):
        raise ValueError("weights length must match number of tendencies")

    def combine(field_list):
        return sum(w * f.data for w, f in zip(weights, field_list))

    first = tends[0]
    du = combine([t.du_dt for t in tends])
    dT = combine([t.dT_dt for t in tends])
    dps = combine([t.dp_s_dt for t in tends])
    dphis = combine([t.dphis_dt for t in tends])

    dv_dt = None
    if first.dv_dt is not None and all(t.dv_dt is not None for t in tends):
        dv_dt = first.dv_dt.replace(
            data=combine([t.dv_dt for t in tends])
        )

    tracer_tendencies = None
    if first.tracer_tendencies is not None and all(
        t.tracer_tendencies is not None for t in tends
    ):
        tracer_tendencies = {}
        for k in first.tracer_tendencies:
            if all(k in t.tracer_tendencies for t in tends):
                tracer_tendencies[k] = first.tracer_tendencies[k].replace(
                    data=combine([t.tracer_tendencies[k] for t in tends])
                )

    return HydrostaticTendencies(
        du_dt=first.du_dt.replace(data=du),
        dT_dt=first.dT_dt.replace(data=dT),
        dp_s_dt=first.dp_s_dt.replace(data=dps),
        dphis_dt=first.dphis_dt.replace(data=dphis),
        dv_dt=dv_dt,
        tracer_tendencies=tracer_tendencies,
    )


# Public registry — same naming pattern as PhysicsConfig schemes so that
# swapping integrators feels like swapping a parameterization.  The
# integrator numerics (Euler / RK2 / RK4 stage weights + the AB2 first-
# step fallback) live in :mod:`legoesm.core.column_stepping` and are shared
# with the ocean single-column model; only the atmosphere-specific
# ``_apply_tendencies`` / ``_average_tendencies`` operators are injected
# here.  The true AB2 multistep update lives in
# :meth:`SingleColumnModel.step` to keep its prev-tendency cache isolated
# per SCM instance.
TIME_INTEGRATORS: dict[str, Callable] = build_explicit_integrators(
    _apply_tendencies, _average_tendencies,
)


def register_time_integrator(name: str, step_fn: Callable) -> None:
    """Register a custom time-integrator under ``name`` (atmosphere SCM).

    Thin wrapper over
    :func:`legoesm.core.column_stepping.register_integrator` targeting this
    module's :data:`TIME_INTEGRATORS` registry.  The canonical signature is
    ``step_fn(state, phys_state, f, dt, t)`` where ``f`` is the tendency
    callable returned by :func:`_tendency_fn` and expects
    ``f(state, phys_state, stage_t_seconds)``; the integrator must return
    ``(new_state, new_phys_state)``.  See
    :func:`~legoesm.core.column_stepping.register_integrator` for the 4-arg
    legacy-shim behaviour (sampling forcing at the outer-step time only,
    tagged ``_is_legacy_4arg``) and the full arity-validation rules.
    """
    register_integrator(TIME_INTEGRATORS, name, step_fn)


class SCMHistory(NamedTuple):
    """Stacked time-series of column state along a leading time axis.

    Each field has a leading axis of length ``n_saved``. The vertical
    coordinate convention (top-to-bottom) is preserved.
    """
    time: jax.Array        # (n_saved,) [s]
    T: jax.Array           # (n_saved, nlev)
    u: jax.Array           # (n_saved, nlev)
    v: jax.Array           # (n_saved, nlev)
    p_s: jax.Array         # (n_saved,)
    q_v: jax.Array | None  # (n_saved, nlev) or None
    q_c: jax.Array | None = None  # (n_saved, nlev) cloud liquid, or None


class SingleColumnModel:
    """Driver for a single-column atmospheric physics integration.

    Construct via :meth:`create` (preferred) or by passing pre-built
    `physics_fn`, `state`, `phys_state`, `grid`, and `sigma_coord`.

    Notes
    -----
    Integration is forward Euler. Schemes that are themselves implicit
    in the vertical (e.g. ``"louis"`` turbulence, ``"tke"`` PBL) handle
    their own implicit step inside the physics function — only the
    explicit *remainder* is exposed as a tendency, so forward Euler at
    the SCM level is consistent with the full-model coupling.

    Surface temperature is taken as the lowest-level air temperature
    ``T[..., -1]`` (the convention used throughout the model). To impose
    a prescribed SST, hold ``T[..., -1]`` fixed externally after each
    step (see :meth:`step`'s return value).
    """

    def __init__(
        self,
        *,
        physics_fn: Callable,
        state: HydrostaticState,
        phys_state: PhysicsState,
        grid: SCMGrid,
        sigma_coord: SigmaCoordinate,
        dt: float,
        time_integrator: str = "forward_euler",
        forcing: SCMForcing | None = None,
        t0_seconds: float = 0.0,
        physics_config: PhysicsConfig | None = None,
        microphysics_substeps: int = DEFAULT_MICROPHYSICS_SUBSTEPS,
        microphysics_fn: Callable | None = None,
        physics_fn_init: Callable | None = None,
        _built_by_create: bool = False,
        _icon_sea_ice_frac: float | None = None,
    ):
        # Private marker set ONLY by :meth:`create`.  Direct callers
        # leave it ``False``; used below by the
        # ``prescribe='fluxes'`` validation to guarantee that
        # ``physics_fn`` was built from a single validated
        # ``physics_config`` (which only ``create`` can enforce).
        self._built_by_create = bool(_built_by_create)
        # Direct construction cannot inspect ``physics_fn``; the config is the
        # only record of the scheme it was built from, so it is required.
        if physics_config is None:
            raise ValueError(
                "SingleColumnModel: pass the physics_config physics_fn was "
                "built from, or route through SingleColumnModel.create.")
        refuse_retired_turbulence(
            physics_config.turbulence.scheme, "SingleColumnModel")
        if time_integrator not in TIME_INTEGRATORS:
            raise ValueError(
                f"Unknown time_integrator: {time_integrator!r}. "
                f"Available: {sorted(TIME_INTEGRATORS)}."
            )
        microphysics_substeps = _validate_microphysics_substeps(
            microphysics_substeps,
        )
        if microphysics_substeps > 1:
            if not getattr(self, "_built_by_create", False):
                raise ValueError(
                    "microphysics_substeps > 1 requires construction via "
                    "SingleColumnModel.create(), which builds the split "
                    "non-microphysics and microphysics tendency functions."
                )
            if microphysics_fn is None:
                raise ValueError(
                    "microphysics_substeps > 1 requires a microphysics_fn "
                    "built at dt / microphysics_substeps."
                )
            if time_integrator != "forward_euler":
                raise ValueError(
                    "microphysics_substeps > 1 is currently supported only "
                    "with time_integrator='forward_euler'."
                )
            if getattr(microphysics_fn, "_writes_phys_state", False):
                raise ValueError(
                    "microphysics_substeps > 1 cannot thread a microphysics "
                    "carry (Sundqvist's gscond previous-step state, CAM6's "
                    "CLDO): the reference calls the scheme once per physics "
                    "step.  Use microphysics_substeps=1.")
        step_fn_obj = TIME_INTEGRATORS[time_integrator]
        if forcing is not None:
            validate_forcing(forcing)
            validate_forcing_against_state(forcing, state)
            # Direct ``SingleColumnModel(...)`` construction bypasses
            # :meth:`create`'s ``_validate_prescribed_fluxes_no_double_count``
            # gate.  Re-run it here when ``physics_config`` is supplied;
            # otherwise refuse ``prescribe='fluxes'`` so the user is
            # forced to either pass ``physics_config`` (validatable) or
            # route through :meth:`create` (Phase F fix #2 codex iter-1
            # medium finding).
            if forcing.prescribe == "fluxes":
                # ``physics_config`` is required AND must have been used
                # to build ``physics_fn``.  Direct construction cannot
                # verify the latter from outside, so the only safe path
                # is to refuse direct construction with prescribe='fluxes'
                # unless the caller routed through :meth:`create` (which
                # owns both objects).  ``create()`` sets a private
                # ``_built_by_create`` marker on the returned instance
                # before this check fires — direct constructor calls
                # never set it, so the guard cleanly distinguishes the
                # two paths.  Phase F fix #2 codex iter-2 medium finding.
                if not getattr(self, "_built_by_create", False):
                    raise ValueError(
                        "SCMForcing.prescribe='fluxes' requires that "
                        "``physics_fn`` was built from a validated "
                        "``physics_config`` — direct ``SingleColumnModel"
                        "(...)`` construction cannot enforce that "
                        "physics_fn ≡ make_physics(physics_config), so a "
                        "caller could pass a benign physics_config to "
                        "satisfy validation while running a physics_fn "
                        "that double-counts the prescribed flux.  Route "
                        "through ``SingleColumnModel.create(...)``, "
                        "which owns construction of both objects from a "
                        "single config."
                    )
                if physics_config is None:
                    raise ValueError(
                        "SingleColumnModel.create() must pass "
                        "physics_config through to the constructor for "
                        "no-double-count validation."
                    )
                self._validate_prescribed_fluxes_no_double_count(
                    physics_config, forcing,
                )
            if getattr(step_fn_obj, "_is_legacy_4arg", False):
                raise ValueError(
                    f"time_integrator={time_integrator!r} was registered "
                    "with the legacy 4-arg signature and is wrapped by "
                    "the compatibility shim.  That shim only samples "
                    "forcing at the outer-step time, which would "
                    "silently corrupt time-dependent SCM forcing "
                    "(geostrophic wind drift, prescribed surface T_s "
                    "trajectory, advective tendencies). Migrate the "
                    "integrator to the 5-arg ``(state, phys, f, dt, t)`` "
                    "signature, or drop the forcing argument."
                )
        self.physics_fn = physics_fn
        self.state = state
        self.phys_state = phys_state
        self.grid = grid
        self.sigma_coord = sigma_coord
        self.dt = float(dt)
        self.time_integrator = time_integrator
        self.microphysics_substeps = microphysics_substeps
        self._microphysics_fn = microphysics_fn
        self.forcing = forcing if forcing is not None else default_forcing()
        self.t_seconds = float(t0_seconds)
        if microphysics_substeps > 1:
            self._step_fn = _microphysics_substepped_forward_euler(
                microphysics_fn=microphysics_fn,
                get_grid=lambda: self.grid,
                get_sigma_coord=lambda: self.sigma_coord,
                microphysics_substeps=microphysics_substeps,
                forcing=self.forcing,
            )
        else:
            self._step_fn = step_fn_obj
        # AB2 stores the previous-step tendency to combine with the
        # current step's tendency as ``1.5·tend_n − 0.5·tend_{n-1}``
        # (second-order linear multistep).  Per-instance so multiple
        # SCMs sharing a physics_fn cannot cross-contaminate.
        self._ab2_prev_tend: HydrostaticTendencies | None = None
        self._option_tracers = option_tracers(physics_config.microphysics)
        self._icon_2mom_lwf_bound_width_rel = physics_config.microphysics.seifert_beheng.icon_2mom_lwf_bound_width_rel
        # Pass the *original* forcing arg (not the default sentinel) so
        # _tendency_fn skips the forcing branch entirely when no forcing
        # was supplied — preserves bit-exact behaviour for callers that
        # never use forcing.
        self._tend_fn = _tendency_fn(
            physics_fn, grid, sigma_coord, forcing=forcing,
            icon_turb=(physics_config is not None and physics_config.turbulence.scheme == "icon_turb"),
            sea_ice_frac=_icon_sea_ice_frac,
            options=self._option_tracers,
        )
        # WRF MYNN-EDMF cold start (votes M3/N4): the FIRST step runs the
        # physics built with initflag=True, every later step ``physics_fn``
        # (built with False).  ``_mynn_initialized`` is the host flag.
        _flag = getattr(physics_fn, "_mynn_initflag", None)
        if _flag is not None and (_flag is not False or physics_fn_init is None
                                  or getattr(physics_fn_init, "_mynn_initflag",
                                             None) is not True):
            raise ValueError(
                "turbulence='mynn25': pass physics_fn built with "
                "mynn_initflag=False and physics_fn_init built with "
                "mynn_initflag=True (SingleColumnModel.create does both)")
        if physics_fn_init is not None and time_integrator != "forward_euler":
            # create() rejects these for stateful turbulence; a direct
            # construction must too: a multi-stage step would re-run the
            # cold start on every stage (codex R3 round 4).
            raise ValueError(
                "turbulence='mynn25' runs with time_integrator="
                f"'forward_euler' only; got {time_integrator!r}")
        if _flag is None and physics_fn_init is not None:
            raise ValueError(
                "physics_fn_init is the mynn25 cold-start physics; this "
                "physics_fn does not run mynn25")
        self.physics_fn_init = physics_fn_init
        self._tend_fn_init = (None if physics_fn_init is None else
                              _tendency_fn(physics_fn_init, grid, sigma_coord,
                                           forcing=forcing, options=self._option_tracers))
        self._mynn_initialized = physics_fn_init is None

    @staticmethod
    def _validate_prescribed_fluxes_no_double_count(
        physics_config: PhysicsConfig, forcing,
    ) -> None:
        """Reject configurations that double-count the surface flux.

        ``SCMForcing(prescribe='fluxes')`` injects user-supplied
        kinematic surface fluxes (``w'θ'``, ``w'qv'``) as a lowest-
        cell tendency.  If the active turbulence scheme also runs its
        bulk-flux formula with a non-zero heat-transfer coefficient
        ``Ch_neutral``, the sensible / latent heat flux gets counted
        twice (once via the prescribed-flux tendency, once via the
        turbulence's vertical-diffusion bottom-BC).  Reject at SCM
        construction so the user gets a clear error instead of a
        silently warmed lowest cell.

        Deferred-item #2 from the Phase F summary.  Momentum drag
        (``Cd_neutral``) is *not* checked because the prescribed-flux
        channel injects only ``w'θ'`` / ``w'qv'`` — turbulence
        retains responsibility for surface momentum stress.
        """
        if forcing is None or forcing.prescribe != "fluxes":
            return
        turb = physics_config.turbulence
        if turb.scheme == "icon_turb":
            if not forcing.flux_to_closure:
                raise ValueError("SCM prescribed fluxes with ICON turbulence require "
                                 "flux_to_closure=True")
            return
        if turb.scheme == "none":
            # No closure, so nothing can double-count the column injection --
            # UNLESS the flux was routed to the closure, in which case there
            # is no consumer at all and the prescribed flux is applied ZERO
            # times.  ``make_turbulence_physics`` returns zero tendencies
            # before it ever reads the surface config, so this fails silently
            # rather than loudly: the column simply never feels its surface.
            if forcing.flux_to_closure:
                raise ValueError(
                    "SCMForcing.flux_to_closure=True hands the prescribed "
                    "surface flux to the turbulence closure, but "
                    "turbulence.scheme='none' -- there is no closure to "
                    "receive it and the column-tendency injection is switched "
                    "off, so the flux would be applied NOWHERE.  Select a "
                    "turbulence scheme, or leave flux_to_closure=False to "
                    "keep the flux on the column-tendency channel."
                )
            return
        if turb.scheme == "icon_vdiff" and not forcing.flux_to_closure:
            raise ValueError("SCM icon_vdiff prescribed fluxes need flux_to_closure=True "
                             "to enter the implicit lower boundary exactly once")
        if turb.scheme == "ysu" and not forcing.flux_to_closure:
            raise ValueError(
                "SCMForcing.prescribe='fluxes' with turbulence='ysu' needs "
                "flux_to_closure=True: the WRF surface layer (sfclayrev) "
                "computes its own heat and moisture flux and ignores "
                "Ch_neutral, so a column-tendency injection would be "
                "double-counted.  Set flux_to_closure=True (WRF's "
                "scm_force_flux path) or drop prescribe='fluxes'."
            )
        scheme_sub = getattr(turb, turb.scheme, None)
        if scheme_sub is None:
            return
        surf = getattr(scheme_sub, "surface", None)
        if surf is None:
            return

        # MOST bulk schemes (COARE3, Large-Yeager) compute sensible /
        # latent heat fluxes from iterative MOST scaling parameters
        # and do NOT honour ``Ch_neutral`` — they always produce a
        # non-zero heat flux from any non-zero
        # ``(T_sfc − T_air)`` / ``(q_sfc − q_air)`` gradient.  Setting
        # ``Ch_neutral=0`` does not suppress them, so the only safe
        # combination with ``prescribe='fluxes'`` is the
        # ``bulk_scheme='constant'`` family + ``Ch_neutral=0``.
        # Phase F fix #2 codex iter-1 high finding.
        bulk_scheme = getattr(surf, "bulk_scheme", "constant")
        # "most" belongs here too: surface_layer.compute_surface_fluxes routes
        # ("most", "coare3", "large_yeager") to the SAME compute_most_fluxes
        # path, which derives the heat flux from MOST scaling and ignores
        # Ch_neutral. Omitting it let prescribe="fluxes" + bulk_scheme="most"
        # through, silently double-counting the prescribed surface heat flux --
        # and the Ch_neutral check below cannot catch it, because under MOST
        # Ch_neutral is inert and is legitimately left at 0.
        if bulk_scheme in ("most", "coare3", "large_yeager"):
            raise ValueError(
                "SCMForcing.prescribe='fluxes' is set, but the active "
                f"turbulence scheme {turb.scheme!r} uses "
                f"bulk_scheme={bulk_scheme!r}, which solves MOST "
                "iteratively for sensible / latent heat flux and does "
                "NOT honour Ch_neutral.  The bulk formula would "
                "double-count the prescribed surface flux.  Switch to "
                "bulk_scheme='constant' with Ch_neutral=0, or drop "
                "prescribe='fluxes'."
            )

        Ch = getattr(surf, "Ch_neutral", 0.0)
        if Ch != 0.0:
            raise ValueError(
                "SCMForcing.prescribe='fluxes' is set, but the active "
                f"turbulence scheme {turb.scheme!r} has a non-zero "
                f"surface.Ch_neutral={Ch}.  The prescribed-flux "
                "channel injects ``w'θ'`` / ``w'qv'`` at the lowest "
                "cell; turbulence's bulk-flux formula would inject "
                "the same flux through the implicit-diffusion bottom "
                "BC, double-counting it.  Set "
                f"turbulence.{turb.scheme}.surface.Ch_neutral=0.0 "
                "(retain Cd_neutral for momentum drag) or drop the "
                "prescribed-flux channel."
            )

    @staticmethod
    def _validate_integrator_compatibility(
        physics_config: PhysicsConfig, time_integrator: str,
    ) -> None:
        """Reject integrator/physics combinations that would silently lie.

        Multi-stage integrators (rk2, rk4) reuse the *stage-1* PhysicsState
        and stage-1 calendar time across every stage. That is safe only
        when (a) no scheme carries a prognostic physics state and (b) no
        scheme depends on sub-step time (diurnal radiation). Otherwise
        the integrator label would be misleading: schemes would see a
        stale carry and the result would not be a true RK update of the
        coupled (state, phys_state) system.
        """
        # Forward Euler evaluates physics once per outer step at a
        # single ``t`` and never reuses an in-flight stage carry, so
        # it is compatible with stateful and diurnal physics.
        if time_integrator in ("forward_euler",):
            return
        # AB2 also evaluates ``_tend_fn`` once per outer step (no sub-
        # stages) but the multistep formula only applies to
        # ``HydrostaticState`` tendencies — prognostic ``PhysicsState``
        # carries (MYNN qke, TKE, convective profile, GWD spectrum,
        # AR1 stochastic state) are advanced by the current step's
        # physics call alone, not by any multistep history.  That
        # mismatch silently breaks O(dt²) accuracy and benchmark
        # parity for any scheme with a prognostic carry, so we reject
        # the same combinations as the RK paths until a proper coupled
        # AB2 lands (Phase D codex iter-1 medium finding).
        stateful_turb = physics_config.turbulence.scheme in (
            "tke", "mynn25", "clubb_lite", "clubb", "edmf", "ysu", "icon_turb", "icon_vdiff"
        )
        # Schemes that *read* the previous ``conv_prog_profile`` or
        # ``conv_stoch_state`` — and therefore must not be advanced
        # with a stale stage-1 carry under multi-stage integrators.
        # ``emanuel`` is prognostic: its faithful Emanuel-1991 cloud-base
        # mass-flux (CBMF) closure reads ``conv_prog_profile[:, -1]`` and
        # relaxes it each call, so it must NOT be re-evaluated freely by RK
        # stages.  The remaining schemes (``sbm``, ``dca``, ``kuo``,
        # ``kain_fritsch``) are diagnostic: they emit a fresh profile each
        # call, so RK stages may freely re-evaluate them.
        stateful_conv_schemes = (
            "mass_flux", "edmf",
            "zhang_mcfarlane", "tiedtke", "bechtold", "emanuel",
        )
        stateful_conv = physics_config.convection.scheme in stateful_conv_schemes
        throttled_conv = (
            physics_config.convection.scheme != "none"
            and getattr(physics_config.convection, "update_interval_steps", 1) != 1
        )
        stateful_gwd = physics_config.gravity_wave_drag.scheme == (
            "prognostic_spectral"
        )
        diurnal_rad = bool(
            getattr(physics_config.radiation, "diurnal_cycle", False)
        )
        bad = []
        if stateful_turb:
            bad.append(f"turbulence={physics_config.turbulence.scheme!r}")
        if stateful_conv:
            bad.append(f"convection={physics_config.convection.scheme!r}")
        if throttled_conv:
            bad.append("convection.update_interval_steps != 1")
        if stateful_gwd:
            bad.append("gravity_wave_drag='prognostic_spectral'")
        if diurnal_rad:
            bad.append("radiation.diurnal_cycle=True")
        if bad:
            raise ValueError(
                f"time_integrator={time_integrator!r} is incompatible with "
                f"stateful/non-autonomous physics: {', '.join(bad)}. "
                f"Use 'forward_euler', disable these schemes, or extend "
                f"the SCM integrator interface to advance PhysicsState "
                f"and stage time per stage."
            )

    @classmethod
    def create(
        cls,
        *,
        physics_config: PhysicsConfig,
        nlev: int,
        dt: float,
        T_profile: jax.Array,
        q_v_profile: jax.Array | None = None,
        q_c_profile: jax.Array | None = None,
        u: float | jax.Array = 0.0,
        v: float | jax.Array = 0.0,
        p_s: float = 1.0e5,
        phis: float = 0.0,
        latitude_deg: float = 0.0,
        longitude_deg: float = 0.0,
        cell_area_m2: float | None = None,
        land_frac: float | None = None,
        sea_ice_frac: float | None = None,
        sigma_top: float = 0.01,
        prng_seed: int = 0,
        dtype=None,
        time_integrator: str = "forward_euler",
        forcing: SCMForcing | None = None,
        t0_seconds: float = 0.0,
        microphysics_substeps: int = DEFAULT_MICROPHYSICS_SUBSTEPS,
        number_profiles: dict[str, jax.Array] | None = None,
    ) -> "SingleColumnModel":
        """Build a single-column model with sensible defaults.

        Parameters
        ----------
        physics_config
            Combined physics configuration. Pass schemes with
            ``scheme="none"`` to disable a module.
        nlev
            Number of vertical levels.
        dt
            Physics time step [s].
        T_profile
            Initial temperature profile [K], shape ``(nlev,)``,
            indexed top→bottom.
        q_v_profile
            Optional initial water-vapor mixing ratio [kg/kg], shape
            ``(nlev,)``. When omitted no tracers are carried.
        q_c_profile
            Optional initial cloud-liquid mixing ratio [kg/kg], shape
            ``(nlev,)``, seeding the ``q_c`` tracer at t=0. Used to start a
            moist column from a saturation-adjusted state (a cloudy start)
            so total water ``q_t = q_v + q_c`` is preserved rather than the
            cloud mass being dropped. ``None`` (default) starts cloud-free;
            an active microphysics scheme still pre-allocates ``q_c`` to zero.
        u, v
            Initial wind components [m/s]. Scalars initialize uniform winds;
            ``(nlev,)`` profiles initialize level-varying winds, indexed
            top-to-bottom.
        p_s
            Initial surface pressure [Pa].
        phis
            Surface geopotential [m^2/s^2] (0 for sea-level column).
        latitude_deg, longitude_deg
            Column location. Used by radiation (solar zenith angle) and
            GWD (latitudinal coupling).
        sigma_top
            Top sigma value for the vertical coordinate.
        prng_seed
            Seed for the stochastic-physics PRNG carry.
        dtype
            Optional dtype override for state arrays.
        forcing
            Optional :class:`SCMForcing` carrying time-dependent
            geostrophic wind + Coriolis, large-scale subsidence,
            horizontal-advection tendencies, and prescribed surface
            forcing.  ``None`` (default) reproduces the pre-forcing
            SCM behaviour bit-for-bit.
        t0_seconds
            Initial simulation time (seconds since model start) seen by
            forcing callables.  Defaults to ``0.0``.
        microphysics_substeps
            Fixed SCM-only substep count for active microphysics.  The
            default ``1`` reproduces the original single explicit
            microphysics update.  Values greater than one split the
            combined physics into a once-per-step non-microphysics
            tendency plus re-evaluated microphysics tendencies over
            ``dt / microphysics_substeps``.  This is available for
            ``time_integrator="forward_euler"`` and does not affect the
            plane/CRM path.
        number_profiles
            ``microphysics="thompson_aerosol"`` only: start values of
            ``nwfa``, ``nifa`` and ``N_c`` [1/kg of moist air], each a
            ``(nlev,)`` profile (top to bottom) or a number.  What is left
            out starts as in WRF: its default aerosol profiles and, where
            there is cloud water, its droplet number.
        """
        options = option_tracers(physics_config.microphysics)
        if (options == (N_INACT_INFO,) or physics_config.microphysics.scheme == THOMPSON_AEROSOL_SCHEME
                ) and (forcing is None or forcing.subsidence_w is None):
            raise ValueError(
                f"{physics_config.microphysics.scheme!r} on the SCM requires "
                "a resolved w profile via SCMForcing.subsidence_w.")
        microphysics_substeps = _validate_microphysics_substeps(
            microphysics_substeps,
        )
        if physics_config.microphysics.scheme == "none":
            microphysics_substeps = DEFAULT_MICROPHYSICS_SUBSTEPS
        cls._validate_integrator_compatibility(physics_config, time_integrator)
        if microphysics_substeps > 1 and time_integrator != "forward_euler":
            raise ValueError(
                "microphysics_substeps > 1 is currently supported only with "
                "time_integrator='forward_euler'."
            )
        if microphysics_substeps > 1 and physics_config.turbulence.scheme == "mynn25":
            raise ValueError(
                "turbulence='mynn25' needs microphysics on the post-MYNN state; "
                f"microphysics_substeps={microphysics_substeps} would add the frozen "
                "MYNN tendency inside each microphysics sub-step, so both could "
                "remove the same cloud water. Use microphysics_substeps=1")
        cls._validate_prescribed_fluxes_no_double_count(
            physics_config, forcing,
        )
        grid = make_scm_grid(latitude_deg, longitude_deg,
                             cell_area_m2=cell_area_m2, land_frac=land_frac)
        sigma_coord = create_sigma_coordinate(nlev, sigma_top=sigma_top, dtype=dtype)

        icon_turb = physics_config.turbulence.scheme == "icon_turb"
        if icon_turb and (q_v_profile is None or q_c_profile is None):
            raise ValueError("ICON turbulence requires explicit SCM q_v and q_c profiles")
        needs_moist = (
            physics_config.convection.scheme != "none"
            or physics_config.microphysics.scheme != "none"
            or physics_config.turbulence.scheme != "none"
        )
        if needs_moist and q_v_profile is None:
            q_v_profile = jnp.zeros(nlev)
        state = make_column_state(
            nlev, T_profile=T_profile, q_v_profile=q_v_profile,
            q_c_profile=q_c_profile,
            u=u, v=v, p_s=p_s, phis=phis, dtype=dtype,
        )
        # Allocate the tracers the configured microphysics consumes, taking
        # names, ORDER and units from the same registry the global model uses
        # (`make_full_moisture_registry`) rather than a hand-written list.
        #
        # Why this matters beyond tidiness: the physics bridge substitutes
        # ZEROS for any tracer the state does not carry, silently. The column
        # used to carry the six water masses and nothing else, so a two-moment
        # scheme ran with its rain- and ice-number variables pinned at zero
        # every step. Measured on a fixed column, one field changed at a time:
        # zero rain number switches graupel formation off outright
        # (3.54e-7 -> exactly 0 kg/kg/s) and changes the rain tendency by 2.8x
        # in an ice-free warm column. Rain mass with zero rain number is a
        # degenerate state -- all the water in zero drops -- so what those runs
        # measured was the scheme hitting its own guards. Every other lane
        # (plane, MPAS, LES, the global driver) carries all nine tracers and
        # raises when a state is too small; this brings the column to the same
        # contract.
        if physics_config.microphysics.scheme != "none":
            scheme_name = physics_config.microphysics.scheme
            registry = make_full_moisture_registry()
            if options:
                registry = registry._replace(tracers=registry.tracers + options)
            units = {t.name: t.units for t in registry.tracers}
            mass_names = tuple(t.name for t in registry.tracers
                               if t.units == "kg/kg")
            # SIZE: the number species are per scheme (kessler needs none, the
            # two-moment schemes need all three), but every MASS is allocated
            # whenever microphysics is active. Sizing by min_tracer_slots alone
            # would give kessler only q_v/q_c/q_r, and the bridge's tendency
            # dict carries all six masses for every scheme, so q_i and q_s
            # would reappear at step 1 -- the tracer-set growth this
            # allocation exists to prevent, since a carry whose pytree changes
            # between steps cannot go through lax.scan/lax.cond.
            #
            # The scheme's own sub-config is passed, not just its name: SDM
            # needs two slots for condensation but EIGHT with
            # column_do_coalescence, and the name alone cannot say which.
            n_slots = max(
                int(min_tracer_slots(
                    scheme_name,
                    getattr(physics_config.microphysics, scheme_name, None))),
                len(mass_names),
            )
            wanted = registry.names[:n_slots]
            template = state.tracers["q_v"].data          # (1, 1, 1, nlev)
            new_tracers = dict(state.tracers)
            for name in wanted:
                if name in new_tracers:
                    continue
                # EVERY species starts empty, the numbers included.
                #
                # Zero is not a gap here, it is the documented signal for a
                # SPECIFIED droplet concentration: the cloud optics read
                # N_c <= 1 as "this scheme does not predict droplet number",
                # substitute their own specified value, and reconstruct the
                # IN-CLOUD condensate as q_c / cloud_fraction to pair a
                # specified in-cloud number with in-cloud water. Seeding a
                # large N_c instead would take the PROGNOSTIC branch, pairing
                # that same in-cloud number with GRID-MEAN water: droplets too
                # small by cf^(1/3), optical depth too large by cf^(-1/3), a
                # spurious brightening that grows without bound as a layer
                # breaks up -- worst exactly in the subsiding regimes that
                # should be the dark end of the shortwave contrast.
                #
                # Rain and ice are likewise grown by the model, never
                # prescribed, so zero mass with zero number is the consistent
                # empty state. If a future case ever SUPPLIES initial rain or
                # ice it must supply the matching number too: mass with zero
                # number is degenerate -- all the water in no particles -- and
                # the first step would either hit a guard or sediment the
                # condensate out in one go.
                new_tracers[name] = Field(
                    data=jnp.zeros_like(template), name=name,
                    dims=_DIMS_3D, units=units[name],
                )
            state = state._replace(tracers=new_tracers)
        if physics_config.microphysics.scheme == THOMPSON_AEROSOL_SCHEME:
            state = _start_aerosol_numbers(
                state, sigma_coord, physics_config.microphysics.thompson_aerosol,
                number_profiles or {})
        elif number_profiles is not None:
            raise ValueError("number_profiles requires microphysics='thompson_aerosol'")
        # The bulk surface exchange needs a surface temperature: the SCM's
        # prescribed skin (prescribe="T_s").  Prescribed fluxes are the
        # surface exchange already, and a case with no surface forcing has
        # none.
        _sfc_bulk = ("default" if (not icon_turb and forcing is not None
                                   and forcing.prescribe == "T_s") else None)
        microphysics_fn = None
        _mynn = physics_config.turbulence.scheme == "mynn25"
        if icon_turb:
            from legoesm.atmosphere.physics.turbulence.integration import materialize_sub_config
            from legoesm.grids.protocol import mean_grid_spacing_m

            turbulence = materialize_sub_config(physics_config.turbulence)
            icon_config = turbulence.icon_turb._replace(l_hori=mean_grid_spacing_m(grid))
            physics_config = physics_config._replace(
                turbulence=turbulence._replace(icon_turb=icon_config))

        def _build(cfg):
            # mynn25: the every-step build (initflag False) and the
            # cold-start build (True); any other scheme: one build.
            kw = dict(model_type="hydrostatic", dt=dt,
                      surface_bulk_coeffs=_sfc_bulk)
            if not _mynn:
                return make_physics(cfg, **kw), None
            return (make_physics(cfg, mynn_initflag=False, **kw),
                    make_physics(cfg, mynn_initflag=True, **kw))
        if (
            microphysics_substeps > 1
            and physics_config.microphysics.scheme != "none"
        ):
            nonmicro_config = physics_config._replace(
                microphysics=physics_config.microphysics._replace(scheme="none"),
            )
            physics_fn, physics_fn_init = _build(nonmicro_config)
            microphysics_fn = make_microphysics_physics(
                physics_config.microphysics,
                model_type="hydrostatic",
                dt=dt / microphysics_substeps,
            )
        else:
            physics_fn, physics_fn_init = _build(physics_config)
        icon_turb_initial = None
        if icon_turb:
            from legoesm.atmosphere.physics.turbulence.integration import icon_hydrostatic_initial_inputs

            T_sfc = (forcing.T_s(t0_seconds)
                     if forcing is not None and forcing.T_s is not None else None)
            icon_turb_initial = icon_hydrostatic_initial_inputs(
                physics_config.turbulence, state, grid, sigma_coord, dt, T_sfc=T_sfc,
                forcing={"sea_ice_frac": sea_ice_frac})
        phys_state = init_physics_state(
            ncol=1, nlev=nlev, physics_config=physics_config,
            dtype=dtype, prng_seed=prng_seed, icon_turb_initial=icon_turb_initial,
        )
        return cls(
            physics_fn=physics_fn, state=state, phys_state=phys_state,
            grid=grid, sigma_coord=sigma_coord, dt=dt,
            time_integrator=time_integrator,
            forcing=forcing, t0_seconds=t0_seconds,
            physics_config=physics_config,
            microphysics_substeps=microphysics_substeps,
            microphysics_fn=microphysics_fn,
            physics_fn_init=physics_fn_init,
            _built_by_create=True, _icon_sea_ice_frac=sea_ice_frac,
        )

    def set_time(self, day_of_year: float, seconds_of_day: float) -> None:
        """Propagate calendar time to sub-physics (radiation diurnal cycle)."""
        # both builds: the mynn25 cold-start physics runs step 1 (codex R3)
        for fn in (self.physics_fn, self.physics_fn_init):
            set_time = getattr(fn, "set_time", None)
            if callable(set_time):
                set_time(day_of_year, seconds_of_day)

    def step(self) -> HydrostaticState:
        """Advance the column by one step using the selected integrator.

        Stage time is sampled from ``self.t_seconds`` and the simulation
        clock is advanced by ``self.dt`` after the step.  Time-dependent
        SCM forcing callables are evaluated at the correct stage abscissae
        inside the integrator (see the RK2 / RK4 steps in
        :mod:`legoesm.core.column_stepping`).
        """
        if self.time_integrator == "ab2":
            # Adams-Bashforth 2 — single ``_tend_fn`` evaluation per
            # outer step (no sub-stages, no bootstrap re-evaluation).
            # First step falls back to forward Euler using the *same*
            # tendency that gets cached as ``prev_tend``; evaluating
            # ``_tend_fn`` twice would risk side-effect divergence in
            # forcing callables (iterators, counters, mutable hooks)
            # and could pair the cached tendency with a different
            # ``phys_state`` than the one actually applied — Phase D
            # codex iter-1 high finding.
            tend_n, new_phys = self._current_tend_fn()(
                self.state, self.phys_state, self.t_seconds,
            )
            if self._ab2_prev_tend is None:
                tend_eff = tend_n
            else:
                tend_eff = ab2_effective_tendency(
                    tend_n, self._ab2_prev_tend, _average_tendencies,
                )
            new_state = _apply_tendencies(self.state, tend_eff, self.dt)
            self._ab2_prev_tend = tend_n
        else:
            new_state, new_phys = self._step_fn(
                self.state, self.phys_state, self._current_tend_fn(), self.dt,
                self.t_seconds,
            )
        self._mynn_initialized = True
        self.t_seconds += self.dt
        self.state = self._borrow_option_tracers(new_state)
        if new_phys is not None:
            self.phys_state = new_phys
        # NB: No end-of-step ``forcing.T_s`` re-stamp.  The inject
        # inside ``_tend_fn`` (per-stage) is the single source of
        # truth — calling ``T_s(t)`` again here would double-fire
        # iterator / counter / file-cursor backed forcing callables
        # for every model step (Phase D codex iter-2 high finding).
        # The trade-off: zero-physics runs (no tagged_fns) cannot
        # persist the override on ``self.phys_state`` between steps
        # because ``physics_fn`` returns ``new_phys=None``.  No module
        # reads the persistent override between stages, so this is
        # observationally invisible; tests that need to inspect the
        # persistent override after ``step()`` must use an
        # active-physics config (Louis / gray rad / MYNN).
        return self.state

    def _current_tend_fn(self):
        """The cold-start (mynn25 initflag) tendency on the first step of an
        uninitialised run, else the every-step one."""
        return self._tend_fn if self._mynn_initialized else self._tend_fn_init

    def _borrow_option_tracers(self, state):
        if not self._option_tracers:
            return state
        dp = self.sigma_coord.layer_thickness_dp(state.p_s.data)
        active = {t.name: state.tracers[t.name] for t in self._option_tracers}
        if "qgl" in active:
            active["q_g"] = state.tracers["q_g"]
        fixed, _ = apply_water_positivity(
            active, None, dp, conservative=True, energy_consistent=False, area=None,
            width_rel=self._icon_2mom_lwf_bound_width_rel)
        return state._replace(tracers={**state.tracers, **fixed})

    def pure_step(self, state, phys_state, t_seconds):
        """One integration step returning ``(new_state, new_phys_or_None)`` — exactly what
        :meth:`step` applies for the same stage time — WITHOUT mutating ``self`` or calling
        the calendar ``set_time``. Intended as the body of a ``lax.scan`` free-run (one
        compiled program instead of an ``nsteps`` Python loop; also tractable under
        ``jax.grad``, which UNROLLS the Python loop).

        Reproducibility caveat: it is a pure function of its three arguments ONLY when the
        configured physics + forcing are themselves stateless/JAX-pure — i.e. no
        time-dependent radiation reading ``set_time`` (skipped here), and no
        externally-stateful forcing callable (iterators/counters, or a ``T_s`` override that
        mutates a physics closure via ``set_T_sfc_override``). That holds for the LES-suite
        idealized regimes (constant surface flux, radiation off); a caller outside that
        contract must use :meth:`step`/:meth:`run`. AB2 threads ``_ab2_prev_tend``
        statefully, so it is not a pure step and is rejected (use a single-stage integrator
        for scan)."""
        if self.time_integrator == "ab2":
            raise ValueError(
                "pure_step is undefined for the AB2 integrator (it threads prev_tend "
                "statefully); use forward_euler/rk2/rk4 for a scan rollout.")
        if not self._mynn_initialized:
            raise ValueError(
                "turbulence='mynn25': the cold-start (initflag) step has not "
                "run; call step() once before a pure_step/scan rollout")
        new_state, new_phys = self._step_fn(
            state, phys_state, self._tend_fn, self.dt, t_seconds)
        return self._borrow_option_tracers(new_state), new_phys

    def run(
        self,
        nsteps: int,
        *,
        save_every: int = 1,
        start_day_of_year: float = 0.0,
        start_seconds_of_day: float = 0.0,
    ) -> tuple[HydrostaticState, SCMHistory]:
        """Integrate for ``nsteps`` physics steps and return final state + history.

        ``save_every`` controls the output cadence (1 = every step).
        Calendar time advances by ``dt`` each step so that radiation's
        diurnal cycle is exercised correctly.
        """
        seconds_per_day = 86400.0
        times = []
        Ts, us, vs, p_ss, qvs, qcs = [], [], [], [], [], []
        has_qv = (self.state.tracers is not None
                  and "q_v" in self.state.tracers)
        has_qc = (self.state.tracers is not None
                  and "q_c" in self.state.tracers)

        for k in range(nsteps):
            elapsed = k * self.dt
            doy = start_day_of_year + (start_seconds_of_day + elapsed) / seconds_per_day
            sod = (start_seconds_of_day + elapsed) % seconds_per_day
            self.set_time(doy, sod)
            self.step()
            if k % save_every == 0 or k == nsteps - 1:
                times.append((k + 1) * self.dt)
                Ts.append(self.state.T.data[0, 0, 0])
                us.append(self.state.u.data[0, 0, 0])
                vs.append(self.state.v.data[0, 0, 0])
                p_ss.append(self.state.p_s.data[0, 0, 0])
                if has_qv:
                    qvs.append(self.state.tracers["q_v"].data[0, 0, 0])
                if has_qc:
                    qcs.append(self.state.tracers["q_c"].data[0, 0, 0])

        history = SCMHistory(
            time=jnp.asarray(times),
            T=jnp.stack(Ts),
            u=jnp.stack(us),
            v=jnp.stack(vs),
            p_s=jnp.asarray(p_ss),
            q_v=jnp.stack(qvs) if has_qv else None,
            q_c=jnp.stack(qcs) if has_qc else None,
        )
        return self.state, history
