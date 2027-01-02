"""ICON-NH as a COLUMN model: the driver's first nonhydrostatic lane.

Presents :class:`~.icon_nh.ICONNonhydrostaticModel` to the shared column loop
(``ModelDriver._run_column``) through the
:class:`~legoesm.grids.column_mesh.ColumnModel` contract, like the spectral and
lat-lon column lanes:

* the columns are the ICON triangles (``build_icon_column_mesh``); the driver's
  grid IS this mesh, so every setup-time regrid lands on the model's cells;
* the native state is :class:`~.icon_nh.ICONNHState` (``vn, w, rho, exner,
  theta_v`` + tracers); the column view is ``T = theta_v exner`` (dry) or
  ``theta_v exner / (1 + (R_v/R_d - 1) q_v - q_cond)`` (moist), cell
  winds reconstructed from ``(vn, vt)``, the surface pressure the bottom
  hydrostatic half level (``ICONPressureCoord``), ``phis = g z_sfc`` and the tracers
  as a name -> field dict (moisture slots by NAME, the driver's registry);
* the driver's post-step T edits are written back as ISOCHORIC heat at the
  native density (``_eos_update``: exactly nothing for no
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
full levels the mass midpoints).  Moist runs (any moist scheme on) carry the
registry's specific tracers: moisture enters ``theta_v`` (virtual
temperature) and the total density; physics water moves ``rho`` (precipitation
leaves the air, dry mass exact) -- the mass tendency the hydrostatic lanes
apply through ``dp_s_dt``.  Water moves between layers only with the
scheme's reported sedimentation fluxes (``apply_with_sedimentation``: mass,
momentum and energy carried); water tendencies without them are refused here
and schemes that cannot report them are refused at build time.  Single device.

KNOWN DIFFERENCE: the ICON two-moment bridges return only bottom fluxes.
The moist ICON-NH column needs per-interface sedimentation fluxes, so both
``seifert_beheng`` with ``icon_2mom`` and ``icon_cloudice2mom`` raise.
"""

from __future__ import annotations

import json
import logging
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core import operators_icon as op
from legoesm.core.conservation import WATER_MASS_SPECIES
from legoesm.core.field import Field
from legoesm.core.precision import match_leaf_dtypes, round_to
from legoesm.core.tracers import option_tracers
from legoesm.grids.column_mesh import ColumnMesh

from .icon_nh import (ICONNHState, ICONNonhydrostaticModel,
                      cell_kinetic_energy_h, cell_kinetic_energy_w, make_state)


def require_interface_sedimentation_fluxes(config):
    """Reject option schemes that report only bottom sedimentation fluxes."""
    if option_tracers(config):
        raise ValueError(
            f"ICON-NH column lane: microphysics={config.microphysics!r} returns "
            "only bottom fluxes. The moist lane needs per-interface sedimentation fluxes."
        )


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


def tv_factor(tracers, names):
    """ICON's ``T_v / T = 1 + (R_v/R_d - 1) q_v - sum(condensate)`` (icon4py
    ``compute_virtual_temperature_and_temperature``) of a ``(nC, nlev, ntr)``
    tracer array, through the repo's SHARED moist-buoyancy path
    (``primitive_eq_generic.moist_density_temperature`` ->
    ``thermo.density_temperature``, the density temperature every dycore's
    hydrostatics / PGF use; #2756) applied to ``T = 1``: one formula and one
    condensate set for all lanes.  No water species carried: exactly 1."""
    from . import primitive_eq_generic as peg
    if not names:
        return 1.0
    one = jnp.ones_like(tracers[:, :, 0])
    return peg.moist_density_temperature(
        one, {nm: tracers[:, :, i] for i, nm in enumerate(names)})


def cv_moist(tracers, names):
    """Isochoric heat capacity of moist air [J kg-1 K-1] (specific species):
    ``c_vd (1 - q_t) + (c_pv - R_v) q_v + c_pw q_liquid + c_pi q_ice``."""
    liquid, ice = ("q_c", "q_r"), ("q_i", "q_s", "q_g")
    cv = constants.c_vd
    for i, nm in enumerate(names):
        q = tracers[:, :, i]
        if nm == "q_v":
            cv = cv + (constants.c_pv - constants.R_v - constants.c_vd) * q
        elif nm in liquid:
            cv = cv + (constants.c_pw - constants.c_vd) * q
        elif nm in ice:
            cv = cv + (constants.c_pi - constants.c_vd) * q
    return cv


def _tv_ratio(dT, T, q, q0, names):
    """``T_v' / T_v = (1 + dT / T) (1 + df / f0)`` with ``f`` the (linear in q)
    :func:`tv_factor`, ``df = f(q - q0) - 1``: built from the increments, so a
    zero edit gives exactly 1 however XLA fuses the products."""
    f0 = tv_factor(q0, names)
    return (1.0 + dT / T) * (1.0 + (tv_factor(q - q0, names) - 1.0) / f0)


def _eos_update(nat, rho_ratio, tv_ratio):
    """``exner`` / ``theta_v`` / ``exner_pr`` after an edit that scales the
    density by ``rho_ratio`` and the virtual temperature by ``tv_ratio``:
    ICON's equation of state (``eos_exner_theta``) gives
    ``exner ~ (rho T_v)^(R_d/c_pd)`` and ``theta_v = T_v / exner``, so the
    native values are scaled by those RATIOS.  The native product moves by
    exactly ``tv_ratio`` (heat and T edits exact on an evolved state, whose
    own EOS residual is carried, not reset); a zero edit has ratios exactly
    1, so it is bitwise the identity, eager or jitted; the update is smooth
    through it (no ``edit != 0`` switch to cut the gradient or jump by the
    residual).  ``exner_pr`` moves with ``exner`` (icon4py
    ``update_exner_theta_v_and_perturbed_exner``)."""
    r_ex = (rho_ratio * tv_ratio) ** (constants.R_d / constants.c_pd)
    # exner_pr's increment as exner (r_ex - 1): exactly zero at r_ex == 1, so
    # no reassociation under jit can move it by an ulp
    return dict(exner=nat.exner * r_ex, theta_v=nat.theta_v * (tv_ratio / r_ex),
                exner_pr=nat.exner_pr + nat.exner * (r_ex - 1.0))


def eos_exner_theta(rho, Tv):
    """``(exner, theta_v)`` of density and virtual temperature from ICON's
    equation of state (icon4py ``update_exner_and_theta_v``):
    ``exner = (R_d rho T_v / p0)^(R_d/c_pd)``, ``theta_v = T_v / exner``."""
    ex = (constants.R_d / constants.p_ref * rho * Tv) ** (constants.R_d / constants.c_pd)
    return ex, Tv / ex


class ICONPressureCoord:
    """The vertical coordinate the column physics sees on the ICON lane: the
    state's own per-column hydrostatic pressures (``_pressures``), scaled by
    ``p_s / p_s_view`` -- exactly the state's pressures (``x / x == 1``) for
    the view's surface pressure, sigma-like for any other per-column
    ``p_s``; a ``p_s`` not per column is refused.  The 1-D sigma views
    (``sigma_full``, ``dsigma``, ...) are NOT offered (AttributeError): they
    would describe the driver's reference grid, not these columns."""

    def __init__(self, base, p_full, p_half, column_rho_dz=None, metrics=None):
        self._base, self._pf, self._ph = base, p_full, p_half
        self.n_levels = int(p_full.shape[1])
        #: the column's actual (rho, dz): microphysics uses them, so its
        #: sedimentation fluxes and the lane's layer masses agree
        #: (rho dz = dp/g exactly)
        self.column_rho_dz = column_rho_dz
        if metrics is not None:
            self.column_z_full = metrics.z_mc
            self.column_z_half = metrics.z_ifc
            self.reference_z_half = metrics.vct_a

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
        radius=float(grid.radius), omega=float(omega),
        cellsOnCell=jnp.asarray(np.asarray(grid.c2e2c).T))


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

    #: temperature change per unit of a physics ``dT``: heat lands at fixed
    #: volume (apply_tendencies).  The driver hands it to the bulk surface
    #: exchange, which then steps implicitly; the moist lane's c_v (>= c_vd)
    #: makes the real gain smaller, so the step over-damps, never crosses
    surface_heat_gain = constants.c_pd / constants.c_vd

    def __init__(self, dyn: ICONNonhydrostaticModel, sigma_coord, mesh: ColumnMesh,
                 tracer_names=(), T_init: float = 300.0, wide_mass: bool = False):
        self.dyn = dyn
        self.config = dyn.config
        #: the grid and metrics of the dynamics' working precision; the fp64
        #: ones of a reduced-precision run are ``dyn.grid`` / ``dyn.metrics``
        self.grid, self.metrics = dyn.work_grid, dyn.work_metrics
        #: ``mixed``: ``rho`` and the tracers, the masses, are stored in fp64
        #: (they change in fp64 in every mode); everything else is fp32
        self.wide_mass = wide_mass
        self.sigma_coord = sigma_coord
        self.mesh = mesh
        self.tracer_names = tuple(tracer_names)
        #: moist thermodynamics (theta_v carries q, rho carries water): set by
        #: init_state from the run's physics, never from the tracer list (a dry
        #: run may carry passive tracers)
        self.moist = False
        #: ``IconTmxConfig`` of ``turbulence='icon_tmx'`` (set by the dycore factory), else None
        self.tmx = None
        self.T_init = float(T_init)
        self._state_type = ICONColumnState
        self._phys_state = None
        self._sfc_diag = None
        self._step_diag = None
        self._target_mass = None
        self._fns = {}

    # ------------------------------------------------------------------ view
    def _view(self, nat: ICONNHState) -> ICONColumnState:
        g, m = self.grid, self.metrics
        T = nat.theta_v * nat.exner                       # virtual temperature
        if self.moist:
            T = T / tv_factor(nat.tracers, self.tracer_names)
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
        if self.moist:
            return self._native_of_moist(nat, state, dT)
        # bitwise the identity at dT = 0, so no equality guard: it would zero
        # the gradient at a zero edit
        nat = nat._replace(**_eos_update(nat, 1.0, 1.0 + dT / (nat.theta_v * nat.exner)))
        if self.tracer_names:
            if state.tracers is None or set(state.tracers) != set(self.tracer_names):
                raise ValueError(f"ICONColumnModel: tracers "
                                 f"{None if state.tracers is None else sorted(state.tracers)}"
                                 f" != the model's {sorted(self.tracer_names)}")
            nat = nat._replace(tracers=jnp.stack(
                [state.tracers[nm].data for nm in self.tracer_names], axis=2))
        return nat

    def _native_of_moist(self, nat, state, dT):
        """Driver post-step edits on the moist lane.  A tracer edit is a
        source/sink of that tracer's mass at the current total density
        (``rho dq_edit``); water edits move the total density exactly as a
        physics water tendency (``rho' = rho (1 + D)``, ``D = sum_water
        dq_edit``, ``q' = q_edit / (1 + D)``: dry mass and every tracer's
        edited mass exact); the edited T and q give the new virtual
        temperature, exner / theta_v from the equation of state at ``rho'``.
        Unedited cells keep the native state bitwise (``_eos_update``)."""
        if state.tracers is None or set(state.tracers) != set(self.tracer_names):
            raise ValueError(f"ICONColumnModel: tracers "
                             f"{None if state.tracers is None else sorted(state.tracers)}"
                             f" != the model's {sorted(self.tracer_names)}")
        q_e = jnp.stack([state.tracers[nm].data for nm in self.tracer_names], axis=2)
        dq = q_e - nat.tracers
        D = sum((dq[:, :, i] for i, nm in enumerate(self.tracer_names)
                 if nm in WATER_MASS_SPECIES), jnp.zeros_like(nat.rho))
        rho = nat.rho * (1.0 + D)
        q = q_e / (1.0 + D)[:, :, None]
        tv_ratio = _tv_ratio(state.T.data - state.T_view.data, state.T_view.data, q,
                             nat.tracers, self.tracer_names)
        return nat._replace(rho=rho, tracers=q, **_eos_update(nat, 1.0 + D, tv_ratio))

    # ------------------------------------------------------- ColumnModel API
    def column_view(self, native):
        return self._view(native)

    def from_bundle(self, native):
        return self._view(native)

    def to_bundle(self, state):
        return self._native_of(state)

    def init_state(self, driver) -> None:
        """Fresh IC over the run's terrain, discretely balanced (ICON's
        adjustment): ``ic="era5"`` the reanalysis (:meth:`_era5_ic`), else an
        isothermal (``T_init``) atmosphere at rest; tracers zero but ERA5's
        vapour."""
        from .icon_nh_ic import isothermal_rest
        # dry deck: the registry's water names are not carried (the lat-lon /
        # spectral / MPAS lanes' rule); moist schemes are refused at the
        # factory, and a tracer tendency the lane does not carry raises at
        # the first physics trace (apply_tendencies)
        cfg = driver.config
        if cfg.ic == "default":
            driver.warn_default_ic_placeholder()
        if (cfg.microphysics != "none" or cfg.convection != "none"
                or cfg.turbulence != "none"):
            # moist: the dycore carries the registry's tracers (the MPAS lane's
            # rule); all must be specific (kg/kg): mass fractions of total air
            bad = [t.name for t in driver.tracer_registry.tracers if t.units != "kg/kg"]
            if bad:
                raise NotImplementedError(
                    f"ICON-NH column lane carries specific (kg/kg) tracers only; "
                    f"{bad} are not (number concentrations are not wired)")
            self.tracer_names = tuple(driver.tracer_registry.names)
            self.moist = True
            self._fns = {}
        if cfg.ic == "era5":
            nat = self._era5_ic(driver)
        elif self.moist:
            nat = self._moist_ic(isothermal_rest(self.dyn.grid, self.dyn.metrics,
                                                 T0=self.T_init), driver)
        else:
            nat = isothermal_rest(self.dyn.grid, self.dyn.metrics, T0=self.T_init)
            if self.tracer_names:
                nat = nat._replace(
                    tracers=jnp.zeros(nat.rho.shape + (len(self.tracer_names),),
                                      nat.rho.dtype),
                    marchuk_even=jnp.asarray(0.0, nat.rho.dtype))
        driver.state = self._view(self._stored(nat))
        driver.tracers = {nm: f.data for nm, f in (driver.state.tracers or {}).items()}
        driver._state_template = driver.state

    def _rounded(self, tree):
        """``tree`` with its fp64 arrays in the working precision."""
        return jax.tree.map(lambda x: round_to(x, self.grid.cell_area.dtype)
                            if getattr(x, "dtype", None) == jnp.float64 else x, tree)

    def _stored(self, nat):
        """A fresh state in the dtypes the run keeps (fp64 run: unchanged)."""
        if self.grid is self.dyn.grid:
            return nat
        kept = dict(rho=nat.rho, tracers=nat.tracers) if self.wide_mass else {}
        nat = self._rounded(nat)
        return nat._replace(heat_lo=jnp.zeros_like(nat.theta_v), **kept)

    def _wide(self, nat):
        """``nat`` with its masses in fp64, for their change by physics: the
        fp32 rounding of ``1 + D`` is the same in all cells with the same water
        source ``D``, and an fp32 run lost dry air by it every step."""
        if self.grid is self.dyn.grid:
            return nat
        return nat._replace(rho=nat.rho.astype(jnp.float64), tracers=None
                            if nat.tracers is None else nat.tracers.astype(jnp.float64))

    def _era5_ic(self, driver):
        """The driver's ERA5 IC on this lane's heights
        (``driver._era5_height_columns``: p_s moved to the dynamics terrain,
        held constant above the store's top level), then
        :func:`state_from_columns`.  Moist: ``T_v`` from ERA5's vapour (the
        ``q_v`` slot), the other species zero; dry: vapour dropped."""
        from .icon_nh_ic import state_from_columns
        g, m = self.dyn.grid, self.dyn.metrics
        col = driver._era5_height_columns(g.cell_lat, g.cell_lon, m.topography, m.z_mc,
                                          moist=self.moist)
        trc, T_v = None, col["T"]
        if self.tracer_names:
            trc = np.zeros(col["T"].shape + (len(self.tracer_names),))
            if self.moist and "q_v" in self.tracer_names:
                trc[:, :, self.tracer_names.index("q_v")] = col["q"]
            trc = jnp.asarray(trc)
            if self.moist:
                T_v = col["T"] * np.asarray(tv_factor(trc, self.tracer_names))
        # cell (east, north) wind to the edges as ICON maps physics winds
        vn = edge_normal_tendency(jnp.asarray(col["u"]), jnp.asarray(col["v"]), g)
        nat = state_from_columns(g, m, T_v=T_v, p=col["p"], vn=vn, tracers=trc)
        # Diagnostic only: the native state is returned unchanged.
        inventory = col["era5_inventory"](g, m, nat, self.tracer_names,
                                          moist=self.moist)
        inventory.update(input_path=driver.config.ic_path,
                         requested_year=driver.config.start_year, dtype=str(nat.rho.dtype))
        logging.getLogger(__name__).info(
            "ERA5_START_INVENTORY %s", json.dumps(inventory, sort_keys=True))
        return nat

    def _moist_ic(self, nat, driver):
        """Moist IC: the driver's humidity rule on this column (``q_v = rh_init
        q_sat(T, p) (p/p_s)^2``, capped at saturation; the driver uses
        ``sigma_full = p/p_s``), the other species zero; then ICON's
        hydrostatic adjustment of the moist ``theta_v`` (``T_v`` kept)."""
        from legoesm.thermo import saturation_mixing_ratio
        from .icon_nh_ic import hydrostatic_adjustment
        m = self.dyn.metrics
        p_full, p_half = _pressures(nat, m)
        T = nat.theta_v * nat.exner
        qsat = saturation_mixing_ratio(T, p_full)
        qv = jnp.minimum(driver.config.rh_init * qsat * (p_full / p_half[:, -1:]) ** 2, qsat)
        trc = jnp.zeros(nat.rho.shape + (len(self.tracer_names),), nat.rho.dtype)
        if "q_v" in self.tracer_names:
            trc = trc.at[:, :, self.tracer_names.index("q_v")].set(qv)
        theta_v = nat.theta_v * tv_factor(trc, self.tracer_names)
        rho, exner, theta_v = hydrostatic_adjustment(np.asarray(nat.exner),
                                                     np.asarray(theta_v), m)
        return make_state(nat.vn, nat.w, jnp.asarray(rho), jnp.asarray(exner),
                          jnp.asarray(theta_v), m, tracers=trc)

    def pressure_coord(self, nat):
        m = self.metrics
        return ICONPressureCoord(self.sigma_coord, *_pressures(nat, m),
                                 column_rho_dz=(nat.rho, m.ddqz_z_full), metrics=m)

    def apply_tendencies(self, nat, tend, dt):
        """ICON slow-physics increments over ``dt`` (see module docstring)."""
        g = self.grid

        def d(x):
            return None if x is None else jnp.asarray(getattr(x, "data", x))
        du, dv, dT = d(tend.du_dt), d(tend.dv_dt), d(tend.dT_dt)
        if (du is None) != (dv is None):
            raise ValueError("ICONColumnModel: physics returned one wind component only")
        tt = getattr(tend, "tracer_tendencies", None) or {}
        sed = d(getattr(tend, "sed_flux_half", None))
        if self.moist and sed is None and any(nm in WATER_MASS_SPECIES for nm in tt):
            # water moved between layers at fixed winds would not carry its
            # momentum (owner decision 2026-12-03; vote B: author, codex, GLM)
            raise ValueError("ICONColumnModel: the moist lane needs the physics' "
                             "sedimentation fluxes with its water tendencies")
        if self.moist and sed is not None:
            return self.apply_with_sedimentation(nat, du, dv, dT, sed, tt, dt, d)[0]
        if du is not None:
            nat = nat._replace(vn=nat.vn + dt * edge_normal_tendency(du, dv, g))
        if self.moist:
            return self._apply_moist(nat, dT, tt, dt, d)
        if dT is not None:
            nat = nat._replace(**_eos_update(
                nat, 1.0, 1.0 + constants.c_pd / constants.c_vd * dT * dt
                / (nat.theta_v * nat.exner)))
        extra = set(tt) - set(self.tracer_names)
        if extra:
            raise ValueError(f"ICONColumnModel: tendencies for tracers {sorted(extra)} "
                             f"the lane does not carry ({list(self.tracer_names)})")
        if tt:
            nat = nat._replace(tracers=jnp.stack(
                [nat.tracers[:, :, i] + (dt * d(tt[nm]) if nm in tt else 0.0)
                 for i, nm in enumerate(self.tracer_names)], axis=2))
        return nat

    def _apply_moist(self, nat, dT, tt, dt, d):
        """Moist slow-physics increments, at fixed volume:

        * water mass (specific on total air; the driver's physics convention,
          ``conservation.apply_physics_water_mass``): ``D = dt sum_water dq``;
          the layer's total density carries it, ``rho' = rho (1 + D)``, and
          every tracer's mass is kept exactly, ``q' = (q + dt dq)/(1 + D)``
          (on a HEIGHT coordinate the layer volume is fixed, so this layer-local
          form is exact; dry mass ``rho (1 - q_t) dz`` is untouched);
        * heat: ``Q = c_pd dt dT/dt`` (the physics' isobaric-defined rate)
          added at fixed volume with the moist isochoric heat capacity,
          ``T' = T + Q / c_v,moist(q)`` (vote V6: codex B, author B);
        * ICON's phy2dyn: ``T_v' = T' (1 + (R_v/R_d - 1) q_v' - q_cond')``,
          exner / theta_v from the equation of state at ``rho'``."""
        # a tendency for a species the state does not carry adds no mass and is
        # dropped (the shared rule of conservation.apply_physics_water_mass:
        # the combined physics always reports all six water species, zero for
        # those the scheme lacks).  KNOWN GAP: a NONZERO tendency for an
        # uncarried species would lose that water (re-vote 2026-12-03, A: author,
        # codex, GLM; a raise broke every Kessler driver run)
        q0 = nat.tracers
        T = nat.theta_v * nat.exner / tv_factor(q0, self.tracer_names)
        heat = jnp.zeros_like(T) if dT is None else constants.c_pd * dt * dT   # J/kg
        rho, q, D = self._mass_update(nat, tt, dt, d)
        # heat at fixed volume with the moist air's isochoric heat capacity
        tv_ratio = _tv_ratio(heat / cv_moist(q0, self.tracer_names), T, q, q0,
                             self.tracer_names)
        return nat._replace(rho=rho, tracers=q, **_eos_update(nat, 1.0 + D, tv_ratio))

    def _mass_update(self, nat, tt, dt, d):
        """``(rho, tracers, D)`` after the tracer tendencies ``tt`` over ``dt``,
        in the dtype of ``nat``'s masses: ``D`` the added water fraction of the
        moist lane (0 on a dry one).  In a reduced-precision run, a tendency
        that takes all of a water species takes too much by its fp32 rounding:
        the species becomes 0 and the cell's other water pays, each species by
        its share.  The water still changes by the sum of ``tt``, and a sink
        beyond rounding still shows as a negative value."""
        q0 = nat.tracers
        # widened first: in fp32 XLA may simplify dt * (x / dt) for one tracer
        # and not for the other, and opposite changes no longer cancel
        dq = [dt * d(tt[nm]).astype(q0.dtype) if nm in tt else jnp.zeros_like(q0[:, :, 0])
              for nm in self.tracer_names]
        water = [i for i, nm in enumerate(self.tracer_names)
                 if self.moist and nm in WATER_MASS_SPECIES]
        D = sum((dq[i] for i in water), jnp.zeros_like(nat.rho))
        new = [q0[:, :, i] + dq[i] for i in range(len(self.tracer_names))]
        if water and self.grid is not self.dyn.grid:
            w = jnp.stack([new[i] for i in water])
            old = jnp.stack([q0[:, :, i] for i in water])
            short = jnp.where((w < 0.0) & (w >= -2.0 ** -22 * jnp.abs(old)), w, 0.0)
            there = jnp.maximum(w, 0.0)
            total = jnp.sum(there, axis=0)
            share = jnp.sum(short, axis=0) / jnp.where(total > 0.0, total, 1.0)
            w = w + jax.lax.stop_gradient(jnp.where(total > 0.0, there * share - short, 0.0))
            for n, i in enumerate(water):
                new[i] = w[n]
        q = jnp.stack([x / (1.0 + D) for x in new], axis=2)
        return nat.rho * (1.0 + D), q, D

    def apply_with_sedimentation(self, nat, du, dv, dT, sed, tt, dt, d):
        """Moist increments when the physics reports its half-level
        sedimentation mass fluxes ``sed`` [kg m-2 s-1, +down, (nC, nlev+1,
        6) in WATER_MASS_SPECIES order].  Returns ``(new_state, ledger)``.

        Masses and tracers: the moist rule unchanged.  ``m = rho dz``, ``F``
        the falling mass of the carried species over the step at the layer's
        top (``F_in``) / bottom (``F_out``), ``S = m' - m - (F_in - F_out)``
        the non-falling water source (a source ``S+``, e.g. surface
        evaporation, arrives at rest and at the layer's pre-step T; a sink
        ``S-`` leaves with the layer's new state).  Implicit donor, solved
        top-down (water leaving a layer carries its NEW state, so every new
        value is a convex combination -- bounded for any through-flow):

        * momentum, on ICON's PROGNOSTIC edge-normal wind, per edge column,
          masses / fluxes interpolated to the edges with ``c_lin_e``:
          ``(m_e + S+_e + F_in,e) vn' = m_e vn + F_in,e vn'_above``, after the
          other physics' wind tendencies (``vn + dt ddt_vn_phy``, their work
          external).  Edge-column momentum closes exactly; precipitation
          exports ``F_sfc,e vn'_b``.
        * internal + potential energy, simplified thermodynamics (one heat
          capacity c_vd for all water, the only form that closes with the
          physics' constant L_v / c_pd heating),
          ``(m + S+ + F_in) c_vd T' = m c_vd T + m Q + S+ c_vd T
          + F_in (c_vd T'_above + g (z_above - z))`` (+ ``F_sfc g (z_b -
          z_sfc)`` in the bottom layer: the falling water's potential energy
          is heat);
        * kinetic energy, ICON's cell KE of the edge winds plus the vertical
          KE ``(w_top^2 + w_bot^2) / 4`` (the energy diagnostic's; ``w`` is
          kept): its change, net of what the water carries in and out,
          is heat, ``m' c_vd dT = -(m' K' - m K) + F_in K'_above - F_out K'
          + S- K'``, applied after the transport.

        ``E = m (c_vd T + L_v q_v + g z + K)`` then closes per column against
        ``m Q + L_v d(m q_v)`` (phase / external heating), the source / sink
        terms and the precipitation export ``F_sfc (c_vd T_b + g z_sfc +
        K_b)``."""
        g, m_ = self.grid, self.metrics
        cvd, grav = constants.c_vd, constants.g
        names = self.tracer_names
        q0 = nat.tracers
        dz = m_.ddqz_z_full
        m0 = nat.rho * dz
        T0 = nat.theta_v * nat.exner / tv_factor(q0, names)
        Q = jnp.zeros_like(T0) if dT is None else constants.c_pd * dt * dT
        rho, q, _ = self._mass_update(nat, tt, dt, d)
        m1 = rho * dz
        falling = [WATER_MASS_SPECIES.index(nm) for nm in names
                   if nm in WATER_MASS_SPECIES and nm != "q_v"]
        P = sum((sed[:, :, i] for i in falling), jnp.zeros_like(sed[:, :, 0]))
        F_in, F_out = dt * P[:, :-1], dt * P[:, 1:]
        S = m1 - m0 - (F_in - F_out)
        Sp, Sm = jnp.maximum(S, 0.0), jnp.minimum(S, 0.0)
        z = m_.z_mc
        z_sfc = m_.z_ifc[:, -1]

        def top_down(f, x0, xs):
            _, ys = jax.lax.scan(f, x0, tuple(a.T for a in xs))
            return ys.T

        # ---- momentum on the edge normals (c_lin_e: linear, so the edge
        # masses obey the same balance m1_e = m0_e + S_e + F_in,e - F_out,e)
        ce = lambda x: op.cell_to_edge(x, g)                    # noqa: E731
        m0e, Spe, Fie = ce(m0), ce(Sp), ce(F_in)
        vn_mid = nat.vn if du is None else nat.vn + dt * edge_normal_tendency(du, dv, g)

        def mom(va, x):
            m0k, vk, fin, Spk = x
            v1 = (m0k * vk + fin * va) / (m0k + Spk + fin)
            return v1, v1
        vn = top_down(mom, jnp.zeros_like(vn_mid[:, 0]), (m0e, vn_mid, Fie, Spe))

        # ---- internal + potential energy (cells)
        h0 = m0 * cvd * T0 + m0 * Q + Sp * cvd * T0
        h0 = h0.at[:, -1].add(F_out[:, -1] * grav * (z[:, -1] - z_sfc))
        dzc = jnp.concatenate([jnp.zeros_like(z[:, :1]), z[:, :-1] - z[:, 1:]], axis=1)

        def ene(Ta, x):
            m0k, h0k, fin, Spk, dzk = x
            T1 = (h0k + fin * (cvd * Ta + grav * dzk)) / ((m0k + Spk + fin) * cvd)
            return T1, T1
        T_tr = top_down(ene, jnp.zeros_like(T0[:, 0]), (m0, h0, F_in, Sp, dzc))

        # ---- kinetic energy of the realized winds -> heat (after transport)
        # + the vertical KE of the energy diagnostic (``w`` is kept: what the
        # water carries of it is converted like the horizontal part)
        Kw = cell_kinetic_energy_w(nat.w)
        K_mid = cell_kinetic_energy_h(vn_mid, g) + Kw
        K1 = cell_kinetic_energy_h(vn, g) + Kw
        K1a = jnp.concatenate([jnp.zeros_like(K1[:, :1]), K1[:, :-1]], axis=1)
        heat_k = -(m1 * K1 - m0 * K_mid) + F_in * K1a - F_out * K1 + Sm * K1
        T1 = T_tr + heat_k / (m1 * cvd)
        ex, th = eos_exner_theta(rho, T1 * tv_factor(q, names))
        new = nat._replace(vn=vn, rho=rho, exner=ex, theta_v=th, tracers=q,
                           exner_pr=nat.exner_pr + (ex - nat.exner))
        iv = names.index("q_v") if "q_v" in names else None
        dmqv = (jnp.zeros_like(T0) if iv is None
                else m1 * q[:, :, iv] - m0 * q0[:, :, iv])
        F_sfc = F_out[:, -1]
        Fse = ce(F_out)[:, -1]
        ledger = dict(
            T=T1, T_transport=T_tr, m=m1, S=S, m_edge=(m0e, ce(m1)), vn_mid=vn_mid,
            K=(K_mid, K1),
            precip_edge_momentum=Fse * vn[:, -1],
            sink_edge_momentum=ce(Sm) * vn,
            precip_energy=F_sfc * (cvd * T_tr[:, -1] + grav * z_sfc + K1[:, -1]),
            phase_energy=m0 * Q + constants.L_v * dmqv,  # latent-ok: reference energy definition
            source_energy=Sp * (cvd * T0 + grav * z) + Sm * (cvd * T_tr + grav * z + K1),
            external_work=m0 * (K_mid - Kw - cell_kinetic_energy_h(nat.vn, g)),
            pre=dict(T=T0, m=m0, Q=Q))
        return new, ledger

    def _apply_tmx(self, nat, tend, dt):
        """ICON TMX after the column physics, with the surface fluxes that physics published."""
        from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
        from legoesm.atmosphere.physics.turbulence.surface_layer import latent_enthalpy_correction

        from .icon_nh_tmx import TmxSurfaceFluxes, tmx_step
        keys = ("shflx_sfc", "lhflx_sfc", "evap_sfc", "taux_sfc", "tauy_sfc")
        missing = [k for k in keys if getattr(tend, k, None) is None]
        if missing:
            raise ValueError(f"icon_tmx: the column physics published no {missing}")
        sh, lh, evap, tx, ty = (getattr(getattr(tend, k), "data", getattr(tend, k)) for k in keys)
        if not self.tmx.icon_exact:
            ice = getattr(tend, "evap_frozen_sfc", None)
            sh = sh + latent_enthalpy_correction(lh, evap, SurfaceLayerConfig(
                prescribed_frozen_evap_kg_m2_s=getattr(ice, "data", ice)))
        # published stress: positive = the surface gains momentum
        # moves mass: on the fp64 grid in every mode, as the transport
        return tmx_step(nat, dt, grid=self.dyn.grid, metrics=self.dyn.metrics, tracer_names=self.tracer_names,
                        cfg=self.tmx, surface=TmxSurfaceFluxes(shflx=sh, evap=evap, tau_x=-tx, tau_y=-ty))

    def step(self, state, dt, physics_fn=None, forcing=None, phys_state=None):
        """ICON dynamics step, then one physics evaluation on the column view
        of the result (``physics_fn(columns, mesh, coord, phys_state=,
        forcing=)``, ``coord`` an :class:`ICONPressureCoord`) applied as
        increments.  Stashes ``_phys_state`` / ``_sfc_diag`` (slot-merged)
        like the other column lanes."""
        from legoesm.core.state import MPAS_SFC_DIAG_EXTRA_KEYS, convective_sfc_diag_slots
        from legoesm.timestepping.integration import refuse_unthreaded_stateful_physics
        refuse_unthreaded_stateful_physics(physics_fn, phys_state,
                                           where="ICONColumnModel.step()")
        nat = self._native_of(state)
        if state.native is not None:    # a T view in fp64 would widen it
            nat = match_leaf_dtypes(nat, state.native)
        key = (physics_fn, float(dt))
        fn = self._fns.get(key)
        if fn is None:
            dt_ = float(dt)

            def _step(nat, fo, ps):
                new = match_leaf_dtypes(self.dyn._step(nat, jnp.asarray(dt_, nat.rho.dtype))[0], nat)
                if physics_fn is None:
                    return self._view(new), ps, None
                kept, new = self._wide(new), self._rounded(new)
                from legoesm.atmosphere.physics.turbulence.icon_turb import with_icon_turb_kinematics

                columns = self._view(new)
                fo = with_icon_turb_kinematics(fo, ps, columns.u.data, columns.v.data, self.grid)
                pr = physics_fn(columns, self.mesh, self.pressure_coord(new),
                                phys_state=ps, forcing=fo)
                tend, out = (pr[0], pr[1]) if type(pr) is tuple else (pr, ps)
                if self.grid is not self.dyn.grid:      # some physics answers in fp64
                    tend = self._rounded(tend)
                new = self.apply_tendencies(new, tend, dt_)
                if kept.rho.dtype != new.rho.dtype:     # the masses, in fp64
                    tt = getattr(tend, "tracer_tendencies", None) or {}
                    rho, q = kept.rho, kept.tracers
                    if tt and q is not None:
                        rho, q, _ = self._mass_update(
                            kept, tt, dt_, lambda x: jnp.asarray(getattr(x, "data", x)))
                    new = new._replace(rho=rho, tracers=q)
                if self.tmx is not None:    # moves mass too: on the kept masses
                    new = self._apply_tmx(new, tend, dt_)
                new = match_leaf_dtypes(new, nat)
                sfc = (getattr(tend, "sw_net_sfc", None), getattr(tend, "lw_net_sfc", None),
                       getattr(tend, "precip", None)) + tuple(
                    getattr(tend, k, None) for k in MPAS_SFC_DIAG_EXTRA_KEYS) + convective_sfc_diag_slots(tend)
                if all(x is None for x in sfc):
                    sfc = None
                return self._view(new), out, sfc
            fn = jax.jit(_step)
            self._fns[key] = fn
        new, phys_out, sfc = fn(nat, forcing, phys_state)
        if physics_fn is not None:
            self._phys_state = phys_out
        if sfc is not None:
            prev = self._sfc_diag or ()
            prev += (None,) * (len(sfc) - len(prev))
            self._sfc_diag = tuple(n if n is not None else o for n, o in zip(sfc, prev))
        return new

    def grid_digest(self) -> str:
        """sha256 of the ordered ICON geometry and vertical metrics the native
        arrays are tied to (checkpoint identity)."""
        import hashlib
        h = hashlib.sha256()
        g = self.dyn.grid
        for x in (g.cell_xyz, g.edge_xyz, g.e2c, g.c2e, self.dyn.metrics.z_ifc):
            h.update(np.ascontiguousarray(np.asarray(x)).tobytes())
        return h.hexdigest()

    def compute_dry_mass(self, state) -> jax.Array:
        """Dry-air mass ``sum(area dz rho (1 - q_water))`` [kg]: the carried
        water species (specific on total air) taken out, so precipitation is
        not dry-air loss; on a dry run (no water carried) the air mass."""
        nat = self._wide(state.native)
        g, m = self.dyn.grid, self.dyn.metrics
        qw = sum((nat.tracers[:, :, i] for i, nm in enumerate(self.tracer_names)
                  if nm in WATER_MASS_SPECIES), jnp.zeros_like(nat.rho))
        return jnp.sum(g.cell_area[:, None] * m.ddqz_z_full * nat.rho * (1.0 - qw))
