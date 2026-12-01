"""ICON-NH as a COLUMN model: the driver's first nonhydrostatic lane.

Presents :class:`~.icon_nh.ICONNonhydrostaticModel` to the shared column loop
(``ModelDriver._run_column``) through the
:class:`~legoesm.grids.column_mesh.ColumnModel` contract, like the spectral and
lat-lon column lanes:

* the columns are the ICON triangles (``build_icon_column_mesh``); the driver's
  grid IS this mesh, so every setup-time regrid lands on the model's cells;
* the native state is :class:`~.icon_nh.ICONNHState` (``vn, w, rho, exner,
  theta_v`` + tracers); the column view is ``T = theta_v * exner``, cell
  winds reconstructed from ``(vn, vt)``, the surface pressure the bottom
  hydrostatic half level (``ICONPressureCoord``), ``phis = g z_sfc`` and the tracers
  as a name -> field dict (moisture slots by NAME, the driver's registry);
* the driver's post-step T edits are written back as ISOCHORIC heat at the
  native density (``add_heat_at_fixed_density``: exactly nothing for no
  edit), tracer edits replace the native tracers.

Physics coupling (design vote 2026-12-01, see docs/icon_nh.md): ICON order,
dynamics then ONE physics evaluation on the post-dynamics column view, its
tendencies applied as ICON's slow-physics increments -- cell wind tendencies
projected onto the edge normals (``c_lin_e`` interpolation, as ICON's
``ddt_vn_phy``), heating ``c_p dT/dt`` added as internal energy at fixed
density (energy-exact; the physics' heating rates are isobaric-defined),
tracer tendencies added to the named tracers.  The physics sees ICON's own
column through :class:`ICONPressureCoord` (half levels from the exact layer
masses ``g rho dz`` below a top anchored on the top level's Exner pressure,
full levels the mass midpoints).  Dry lane: a dry deck stores no tracers, the
moist schemes are refused at the factory (ICON's ``theta_v`` moisture coupling
is not wired), and the physics' ``dp_s_dt`` (water mass) is not applied --
zero on a dry deck.  Single device.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core import operators_icon as op
from legoesm.core.field import Field
from legoesm.grids.column_mesh import ColumnMesh

from .icon_nh import ICONNHState, ICONNonhydrostaticModel, add_heat_at_fixed_density


def _pressures(nat, m):
    """(p_full, p_half) [Pa] of an ICON state, one hydrostatic column: the
    half levels from the exact layer masses ``g rho dz`` summed downward from
    the top half level (the top full level's Exner pressure extrapolated
    hydrostatically up to the model top), the full levels the layers'
    mass midpoints -- positive and ordered by construction."""
    p_top_full = constants.p_ref * nat.exner[:, :1] ** (constants.c_pd / constants.R_d)
    T_top = nat.theta_v[:, :1] * nat.exner[:, :1]
    dz_top = m.z_ifc[:, :1] - m.z_mc[:, :1]
    top = p_top_full * jnp.exp(-constants.g * dz_top / (constants.R_d * T_top))
    dp = constants.g * nat.rho * m.ddqz_z_full
    p_half = jnp.concatenate([top, top + jnp.cumsum(dp, axis=1)], axis=1)
    return p_half[:, :-1] + 0.5 * dp, p_half


class ICONPressureCoord:
    """The vertical coordinate the column physics sees on the ICON lane: the
    state's own per-column hydrostatic pressures (``_pressures``), scaled by
    ``p_s / p_s_view`` -- exactly the state's pressures (``x / x == 1``) for
    the view's surface pressure, sigma-like for any other per-column
    ``p_s``; a ``p_s`` not per column is refused.  The 1-D sigma views
    (``sigma_full``, ``dsigma``, ...) are NOT offered (AttributeError): they
    would describe the driver's reference grid, not these columns."""

    def __init__(self, base, p_full, p_half):
        self._base, self._pf, self._ph = base, p_full, p_half
        self.n_levels = int(p_full.shape[1])

    def _scale(self, p_s):
        if jnp.shape(p_s) != self._pf.shape[:1]:
            raise ValueError(f"ICONPressureCoord: p_s of shape {jnp.shape(p_s)}; the "
                             f"ICON lane's pressures are per column {self._pf.shape[:1]}")
        return (p_s / self._ph[:, -1].astype(jnp.result_type(p_s)))[:, None]

    def pressure_at_full(self, p_s):
        return self._pf.astype(jnp.result_type(p_s)) * self._scale(p_s)

    def pressure_at_half(self, p_s):
        return self._ph.astype(jnp.result_type(p_s)) * self._scale(p_s)

    def layer_thickness_dp(self, p_s):
        return jnp.diff(self.pressure_at_half(p_s), axis=1)

    def __getattr__(self, k):
        # the reference sigma views (dsigma, sigma_half, B_range, ...) would
        # describe the driver's reference grid, not these columns: refused,
        # so no consumer mixes the two (codex r10)
        if k.startswith("_"):
            raise AttributeError(k)
        raise AttributeError(
            f"ICONPressureCoord has no {k!r}: the ICON lane's physics sees only "
            "per-column pressures (pressure_at_full/half, layer_thickness_dp)")


def build_icon_column_mesh(grid, omega: float) -> ColumnMesh:
    """Column mesh of the ICON triangles (corners: the 3 vertices, the first
    repeated to fill the 4-slot ring)."""
    c2v = np.asarray(grid.c2v)
    vlat, vlon = np.asarray(grid.vert_lat), np.asarray(grid.vert_lon)
    ring = np.concatenate([c2v, c2v[:, :1]], axis=1)
    lat, lon = jnp.asarray(grid.cell_lat), jnp.asarray(grid.cell_lon)
    return ColumnMesh(
        latCell=lat, lonCell=lon, areaCell=jnp.asarray(grid.cell_area),
        nCells=int(grid.n_cells), grid_lat=lat, grid_lon=lon,
        grid_shape_2d=(int(grid.n_cells),), lat=lat, lon=lon,
        cornerLat=jnp.asarray(vlat[ring]), cornerLon=jnp.asarray(vlon[ring]),
        radius=float(grid.radius), omega=float(omega))


def _cell_basis(g):
    lat, lon = g.cell_lat, g.cell_lon
    east = jnp.stack([-jnp.sin(lon), jnp.cos(lon), jnp.zeros_like(lon)], axis=1)
    north = jnp.stack([-jnp.sin(lat) * jnp.cos(lon), -jnp.sin(lat) * jnp.sin(lon),
                       jnp.cos(lat)], axis=1)
    return east, north


def cell_wind(vn, g):
    """Cell (east, north) wind of the edge winds: the edge velocity vectors
    ``vn n + vt t`` (``vt`` ICON's RBF reconstruction) averaged in 3-D with
    the bilinear ``e_bln_c_s`` weights, projected on the cell's local basis
    (no mixing of the edges' and cell's tangent frames)."""
    vt = op.tangential_wind(vn, g)
    east, north = _cell_basis(g)
    vec = [op.edge_to_cell(vn * g.primal_normal_xyz[:, i:i + 1]
                           + vt * g.tangent_xyz[:, i:i + 1], g) for i in range(3)]
    return (sum(vec[i] * east[:, i:i + 1] for i in range(3)),
            sum(vec[i] * north[:, i:i + 1] for i in range(3)))


def edge_normal_tendency(du, dv, g):
    """ICON's ``ddt_vn_phy``: each adjacent cell's (east, north) tendency
    projected on the edge normal expressed in THAT cell's local frame
    (``primal_normal_cell``), weighted by ``c_lin_e``."""
    def side(j):
        c = g.e2c[:, j]
        return (du[c] * g.primal_normal_cell_x[:, j:j + 1]
                + dv[c] * g.primal_normal_cell_y[:, j:j + 1])
    return g.c_lin_e[:, :1] * side(0) + g.c_lin_e[:, 1:2] * side(1)


class ICONColumnState(NamedTuple):
    """``HydrostaticState`` field order + the native ICON state and the T
    columns the view was built with (the write-back base of T edits)."""

    u: Field
    T: Field
    p_s: Field
    phis: Field
    v: Field | None = None
    tracers: dict | None = None
    native: ICONNHState | None = None
    T_view: Field | None = None


class ICONColumnModel:
    """An :class:`ICONNonhydrostaticModel` behind the column loop's contract."""

    def __init__(self, dyn: ICONNonhydrostaticModel, sigma_coord, mesh: ColumnMesh,
                 tracer_names=(), T_init: float = 300.0):
        self.dyn = dyn
        self.config = dyn.config
        self.grid = dyn.grid
        self.sigma_coord = sigma_coord
        self.mesh = mesh
        self.tracer_names = tuple(tracer_names)
        self.T_init = float(T_init)
        self._state_type = ICONColumnState
        self._phys_state = None
        self._sfc_diag = None
        self._step_diag = None
        self._target_mass = None
        self._fns = {}

    # ------------------------------------------------------------------ view
    def _view(self, nat: ICONNHState) -> ICONColumnState:
        g, m = self.grid, self.dyn.metrics
        T = nat.theta_v * nat.exner
        u, v = cell_wind(nat.vn, g)
        ps = _pressures(nat, m)[1][:, -1]
        tr = None
        if self.tracer_names:
            tr = {nm: Field(data=nat.tracers[:, :, i], name=nm, units="kg/kg")
                  for i, nm in enumerate(self.tracer_names)}
        Tf = Field(data=T, name="T", units="K")
        return ICONColumnState(
            u=Field(data=u, name="u", units="m/s"), T=Tf,
            p_s=Field(data=ps, name="p_s", units="Pa"),
            phis=Field(data=constants.g * m.topography, name="phis", units="m2/s2"),
            v=Field(data=v, name="v", units="m/s"), tracers=tr, native=nat, T_view=Tf)

    def _native_of(self, state: ICONColumnState) -> ICONNHState:
        nat = state.native
        if nat is None or state.T_view is None:
            raise ValueError("ICONColumnModel: column state without its native state "
                             "(build states with from_bundle and thread step's output)")
        dT = state.T.data - state.T_view.data
        th, ex = add_heat_at_fixed_density(nat.theta_v, nat.exner, constants.c_vd * dT)
        nat = nat._replace(theta_v=jnp.where(dT != 0.0, th, nat.theta_v),
                           exner=jnp.where(dT != 0.0, ex, nat.exner))
        if self.tracer_names:
            if state.tracers is None or set(state.tracers) != set(self.tracer_names):
                raise ValueError(f"ICONColumnModel: tracers "
                                 f"{None if state.tracers is None else sorted(state.tracers)}"
                                 f" != the model's {sorted(self.tracer_names)}")
            nat = nat._replace(tracers=jnp.stack(
                [state.tracers[nm].data for nm in self.tracer_names], axis=2))
        return nat

    # ------------------------------------------------------- ColumnModel API
    def column_view(self, native):
        return self._view(native)

    def from_bundle(self, native):
        return self._view(native)

    def to_bundle(self, state):
        return self._native_of(state)

    def init_state(self, driver) -> None:
        """Fresh IC: isothermal (``T_init``) atmosphere at rest over the run's
        terrain, discretely balanced (ICON's adjustment); tracers zero."""
        from .icon_nh_ic import isothermal_rest
        # dry deck: the registry's water names are not carried (the lat-lon /
        # spectral / MPAS lanes' rule); moist schemes are refused at the
        # factory, and a tracer tendency the lane does not carry raises at
        # the first physics trace (apply_tendencies)
        nat = isothermal_rest(self.grid, self.dyn.metrics, T0=self.T_init)
        if self.tracer_names:
            nat = nat._replace(
                tracers=jnp.zeros(nat.rho.shape + (len(self.tracer_names),), nat.rho.dtype),
                marchuk_even=jnp.asarray(0.0, nat.rho.dtype))
        driver.state = self._view(nat)
        driver.tracers = {nm: f.data for nm, f in (driver.state.tracers or {}).items()}
        driver._state_template = driver.state

    def pressure_coord(self, nat):
        return ICONPressureCoord(self.sigma_coord, *_pressures(nat, self.dyn.metrics))

    def apply_tendencies(self, nat, tend, dt):
        """ICON slow-physics increments over ``dt`` (see module docstring)."""
        g = self.grid

        def d(x):
            return None if x is None else jnp.asarray(getattr(x, "data", x))
        du, dv, dT = d(tend.du_dt), d(tend.dv_dt), d(tend.dT_dt)
        if (du is None) != (dv is None):
            raise ValueError("ICONColumnModel: physics returned one wind component only")
        if du is not None:
            nat = nat._replace(vn=nat.vn + dt * edge_normal_tendency(du, dv, g))
        if dT is not None:
            th, ex = add_heat_at_fixed_density(nat.theta_v, nat.exner,
                                               constants.c_pd * dT * dt)
            nat = nat._replace(theta_v=th, exner=ex)
        tt = getattr(tend, "tracer_tendencies", None) or {}
        extra = set(tt) - set(self.tracer_names)
        if extra:
            raise ValueError(f"ICONColumnModel: tendencies for tracers {sorted(extra)} "
                             f"the lane does not carry ({list(self.tracer_names)})")
        if tt:
            nat = nat._replace(tracers=jnp.stack(
                [nat.tracers[:, :, i] + (dt * d(tt[nm]) if nm in tt else 0.0)
                 for i, nm in enumerate(self.tracer_names)], axis=2))
        return nat

    def step(self, state, dt, physics_fn=None, forcing=None, phys_state=None):
        """ICON dynamics step, then one physics evaluation on the column view
        of the result (``physics_fn(columns, mesh, coord, phys_state=,
        forcing=)``, ``coord`` an :class:`ICONPressureCoord`) applied as
        increments.  Stashes ``_phys_state`` / ``_sfc_diag`` (slot-merged)
        like the other column lanes."""
        from legoesm.core.state import MPAS_SFC_DIAG_EXTRA_KEYS
        from legoesm.timestepping.integration import refuse_unthreaded_stateful_physics
        refuse_unthreaded_stateful_physics(physics_fn, phys_state,
                                           where="ICONColumnModel.step()")
        nat = self._native_of(state)
        key = (physics_fn, float(dt))
        fn = self._fns.get(key)
        if fn is None:
            dt_ = float(dt)

            def _step(nat, fo, ps):
                new = self.dyn._step(nat, jnp.asarray(dt_, nat.rho.dtype))[0]
                if physics_fn is None:
                    return self._view(new), ps, None
                pr = physics_fn(self._view(new), self.mesh, self.pressure_coord(new),
                                phys_state=ps, forcing=fo)
                tend, out = (pr[0], pr[1]) if type(pr) is tuple else (pr, ps)
                new = self.apply_tendencies(new, tend, dt_)
                sfc = (getattr(tend, "sw_net_sfc", None), getattr(tend, "lw_net_sfc", None),
                       getattr(tend, "precip", None)) + tuple(
                    getattr(tend, k, None) for k in MPAS_SFC_DIAG_EXTRA_KEYS)
                if all(x is None for x in sfc):
                    sfc = None
                return self._view(new), out, sfc
            fn = jax.jit(_step)
            self._fns[key] = fn
        new, phys_out, sfc = fn(nat, forcing, phys_state)
        if physics_fn is not None:
            self._phys_state = phys_out
        if sfc is not None:
            prev = self._sfc_diag or (None,) * len(sfc)
            self._sfc_diag = tuple(n if n is not None else o for n, o in zip(sfc, prev))
        return new

    def grid_digest(self) -> str:
        """sha256 of the ordered ICON geometry and vertical metrics the native
        arrays are tied to (checkpoint identity)."""
        import hashlib
        h = hashlib.sha256()
        for x in (self.grid.cell_xyz, self.grid.edge_xyz, self.grid.e2c, self.grid.c2e,
                  self.dyn.metrics.z_ifc):
            h.update(np.ascontiguousarray(np.asarray(x)).tobytes())
        return h.hexdigest()

    def compute_dry_mass(self, state) -> jax.Array:
        return self.dyn.compute_dry_mass(state.native)
