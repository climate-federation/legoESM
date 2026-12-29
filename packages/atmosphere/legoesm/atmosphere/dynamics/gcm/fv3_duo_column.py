"""FV3 duo as a COLUMN model: the dycore behind the MPAS lane's step contract.

Route A (docs/architecture/fv3_duo_amip_adapter_plan.md): the CAM6 AMIP
suite is orchestrated by the MPAS lane, whose physics runs on cell columns
``(nCells, nlev)`` and only ever touches the dycore through
``model.step(state, dt, physics_fn=, forcing=, phys_state=)``,
``model.mesh`` (lat/lon/area per column) and ``model.sigma_coord``.  This
wrapper owns an :class:`FV3DuoDynamicsModel` and presents its six-face
bundle as such a column model:

* :class:`FV3DuoColumnState` -- ``u``/``v`` geographic A-grid winds by the
  closed lane's ORDER-4 c2l, ``T``, ``p_s``, ``phis``, tracers, all on
  ``(6*n*n[, km])`` face-major columns; the native bundle rides along as
  ``native`` (the dynamics carry; the columns are a VIEW of it).
* :meth:`FV3DuoColumnModel.step` -- dynamics on the bundle, the column
  view, ``physics_fn`` once on the post-dynamics columns, then the
  increments applied FV3-style (``fv_update_phys``: winds through the
  D-grid lift, water tracers + layer mass + T through the moist block,
  pressures rebuilt).  NO additive surface-pressure fixer: FV3 conserves
  dry mass by construction and the layer mass follows the water.

Layouts (M7): the model runs on whatever layout its dynamics was built
for -- six faces on one device, the FACE-sharded bundle (2/3/6 devices,
``step_out_shardings``) or the WINDOW-stacked bundle (``step_windows``,
one window per device).  The column numerics are always the six-face
ones: under windows the bundle is scattered to faces inside the jit
(``scatter_owned``, the closed lane's Held-Suarez / Kessler window seam),
the view / increments / positivity run on the faces, and the moved
leaves are gathered back (``gather_windows``) and pinned to the step
sharding.  The physics-facing columns stay in FACE order and are pinned
to one contiguous band per device, so physics is sharded without any
per-column structure of the driver being permuted.  Multi-process: the
column leaves the driver holds are gathered to every host each step
(``process_allgather``); the native bundle stays sharded.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.environment import phase_timers_enabled
from legoesm import constants
from legoesm.core.field import Field
from legoesm.core.tracers import needs_host_omega, option_tracers
from legoesm.core.fv3_native_physics_coupling import (
    FV3_WATER_SPECIES, apply_column_increments_sixface_jax,
    column_view_sixface_jax, stack_held_suarez_metrics)
from legoesm.grids.fv3_native_gridstruct import (
    FV3_KAPPA, FV3_OMEGA, FV3_RADIUS_M,
)
from legoesm.grids.column_mesh import ColumnMesh
from legoesm.grids.vertical import create_hybrid_coordinate
from legoesm.timestepping.integration import (
    refuse_unthreaded_stateful_physics)

from .fv3_duo_dynamics import FV3DuoDynamicsModel

# the MPAS lane's tracer names for the duo's list slots: the warm-rain
# trio (nwat = 3); a deck carrying ice/snow/graupel names the six FV3
# water species in order (nwat = 6), passengers (N_*) after them
DUO_COLUMN_TRACER_NAMES = FV3_WATER_SPECIES[:3]

#: the column mesh moved to legoesm.grids.column_mesh (old name kept)
DuoColumnMesh = ColumnMesh


def build_duo_column_mesh(ctx_np, n: int, ng: int) -> ColumnMesh:
    """The column mesh of a duo grid context: the six faces' compute-
    window A-grid centres and areas, flattened ``(6, n, n) -> (6*n*n,)``
    row-major (the model's ``_columns`` order).  Built by the driver at
    grid-creation time so the forcings are regridded onto it, and by the
    model from the same context -- identical by construction."""
    ci = slice(ng, ng + n)
    def cols(key):
        return np.stack([ctx_np["gs6"][t][key][ci, ci]
                         for t in range(6)]).reshape(6 * n * n)
    lat, lon, area = cols("agrid_lat"), cols("agrid_lon"), cols("area")
    jlat, jlon = jnp.asarray(lat), jnp.asarray(lon)

    def corners(key):
        out = []
        for t in range(6):
            g = np.asarray(ctx_np["gs6"][t][key])
            if g.shape != (n + 2 * ng + 1, n + 2 * ng + 1):
                raise ValueError(f"build_duo_column_mesh: {key} has shape {g.shape}, "
                                 f"expected the padded B lattice {(n + 2 * ng + 1,) * 2}")
            sw, se = g[ng:ng + n, ng:ng + n], g[ng + 1:ng + n + 1, ng:ng + n]
            ne, nw = g[ng + 1:ng + n + 1, ng + 1:ng + n + 1], g[ng:ng + n, ng + 1:ng + n + 1]
            out.append(np.stack([sw, se, ne, nw], axis=-1))
        return jnp.asarray(np.stack(out).reshape(6 * n * n, 4))
    return ColumnMesh(
        latCell=jlat, lonCell=jlon, areaCell=jnp.asarray(area),
        nCells=int(lat.shape[0]), grid_lat=jlat, grid_lon=jlon,
        grid_shape_2d=(int(lat.shape[0]),), lat=jlat, lon=jlon,
        cornerLat=corners("grid_lat"), cornerLon=corners("grid_lon"),
        radius=FV3_RADIUS_M, omega=FV3_OMEGA)


class FV3DuoColumnState(NamedTuple):
    """``HydrostaticState`` field order plus the native duo bundle."""
    u: Field
    T: Field
    p_s: Field
    phis: Field
    v: Field | None = None
    tracers: dict | None = None
    native: dict | None = None


class FV3DuoColumnModel:
    def __init__(self, dyn: FV3DuoDynamicsModel, *, tracer_names=None,
                 conservative_tracer_clamp: bool = True,
                 energy_consistent_moisture_clip: bool = False,
                 energy_fixer: bool = False,
                 momentum_budget_diag: bool = False,
                 water_mass_slots=None, microphysics_config=None, icon_2mom_lwf_bound_width_rel=None):
        if dyn.window_layout is not None and dyn.window_layout.nb == 6:
            raise NotImplementedError(
                "FV3DuoColumnModel: kt=1 windows stack like six faces, so a "
                "window bundle could not be told from a face bundle by "
                "shape; use the face layout (step_spmd_mesh over 6 devices)")
        if not dyn.config.hydrostatic:
            raise NotImplementedError(
                "FV3DuoColumnModel: the column increments rebuild the "
                "hydrostatic pressures (p_var_hydrostatic); NH is not wired")
        self.dyn = dyn
        self.config = dyn.config
        # tracer slots (< nwat) that are water MASS: the microphysics
        # scheme's declaration (P3 reuses snow/graupel for rime); None = all
        options = () if microphysics_config is None else option_tracers(microphysics_config)
        if icon_2mom_lwf_bound_width_rel is None and hasattr(microphysics_config, "seifert_beheng"):
            icon_2mom_lwf_bound_width_rel = microphysics_config.seifert_beheng.icon_2mom_lwf_bound_width_rel
        self.icon_2mom_lwf_bound_width_rel = icon_2mom_lwf_bound_width_rel
        self.option_units = {t.name: t.units for t in options}
        self._option_omega = microphysics_config is not None and needs_host_omega(microphysics_config)
        self.water_mass_slots = water_mass_slots
        self.grid = dyn.grid
        self.n, self.ng, self.km = dyn.grid.n, dyn.grid.ng, dyn.config.km
        names = tuple(DUO_COLUMN_TRACER_NAMES if tracer_names is None
                      else tracer_names)
        # nwat = how many leading names are FV3 water species, in FV3's
        # slot order: exactly 3 (warm rain) or 6 (with ice/snow/graupel);
        # a water species out of order or after a passenger would enter
        # the mass block as a passenger and its mass would be dropped
        nwat = 0
        for nm, want in zip(names, FV3_WATER_SPECIES):
            if nm != want:
                break
            nwat += 1
        stray = [nm for nm in names[nwat:] if nm in FV3_WATER_SPECIES]
        if nwat not in (3, 6) or stray or len(set(names)) != len(names):
            raise ValueError(
                f"FV3DuoColumnModel: tracer_names must start with the FV3 "
                f"water species {FV3_WATER_SPECIES[:3]} or "
                f"{FV3_WATER_SPECIES} in that order (the slots the nwat "
                f"mass block reads), then passengers, all unique; got "
                f"{names} (leading water species {nwat}, out-of-place "
                f"water species {stray})")
        self.tracer_names = names
        self.nwat = nwat
        # the MPAS lane's end-of-step positivity stage (#1354/#1515): the
        # SAME shared routine with the SAME two deck knobs -- borrow
        # (conservative_tracer_clamp=True, T untouched) or the hard floor
        # (False; with energy_consistent_moisture_clip the floor carries a
        # latent-heat T correction, which this lane does not plumb into pt:
        # refused rather than silently dropped)
        self.conservative_tracer_clamp = bool(conservative_tracer_clamp)
        self.energy_consistent_moisture_clip = bool(energy_consistent_moisture_clip)
        if self.energy_consistent_moisture_clip and not self.conservative_tracer_clamp:
            raise NotImplementedError(
                "FV3DuoColumnModel: conservative_tracer_clamp=False with "
                "energy_consistent_moisture_clip=True needs the floor's "
                "latent-heat T correction written back into pt, which this "
                "lane does not do; use the borrow (True) or drop the flag")
        # CAM-style dycore energy fixer (F15): the energy the dynamics window
        # loses (d_con=0 damping, B1/B2, numerics) comes back as a uniform
        # pt increment on the post-dynamics state, before physics.  False on
        # the raw model; the driver passes DycoreConfig.energy_fixer.
        self.energy_fixer = bool(energy_fixer)
        # Momentum-budget diagnostic (default False = the same program):
        # per-step wind changes of the Lagrangian dynamics, the remap (the
        # model's vertical advection) and the applied physics, the
        # physics' per-process rows, and the dycore's hydrostatic omega,
        # summed on device; ``pop_momentum_budget`` returns the means.
        self.momentum_budget_diag = bool(momentum_budget_diag)
        if self.momentum_budget_diag and not (
                dyn.config.omega_diag and dyn.config.k_split == 1
                and dyn.window_layout is None
                and dyn.step_spmd_mesh is None):
            raise ValueError(
                "FV3DuoColumnModel(momentum_budget_diag=True) needs the "
                "dynamics built with FV3DuoConfig(omega_diag=True, "
                "k_split=1) on one device (no window layout, no step "
                f"mesh); got omega_diag={dyn.config.omega_diag}, "
                f"k_split={dyn.config.k_split}, windows="
                f"{dyn.window_layout is not None}, mesh="
                f"{dyn.step_spmd_mesh is not None}")
        self._mom_sum = None
        self._mom_n = 0
        self._state_type = FV3DuoColumnState
        self._phys_state = None
        self._sfc_diag = None
        self.surface_water_energy = None
        ctx = dyn.grid.ctx_np
        self._tab = dyn.sixface_halo_tables
        self._amat6, _, self._wv6 = stack_held_suarez_metrics(ctx)
        ci = slice(self.ng, self.ng + self.n)
        self.mesh = build_duo_column_mesh(ctx, self.n, self.ng)
        hs6 = ctx.get("hs6")
        self._phis = (np.zeros(self.mesh.nCells) if hs6 is None else
                      self._columns(np.stack([np.asarray(hs6[t])[ci, ci]
                                              for t in range(6)])))
        # FV3 p = ak + bk*ps [Pa]; the coordinate's A is ak/p_ref.  Its
        # layer pressure is the arithmetic mean of the interfaces (CAM's
        # pmid), not FV3's delp/dln(p): KNOWN DIFFERENCE from the closed
        # lane's Kessler, see kessler_tendencies_sixface_jax
        self.sigma_coord = create_hybrid_coordinate(
            self.km, np.asarray(dyn.ak) / constants.p_ref, np.asarray(dyn.bk),
            p_ref=constants.p_ref, dtype=jnp.float64)
        self._post_fns = {}
        self._last = None      # the column state this model last returned
        # LEGOESM_PHASE_TIMERS=1: dynamics vs physics+apply wall split, each
        # blocked to completion (M7 G0 instrument; off by default)
        self._phase_timers = ({"dynamics": 0.0, "physics": 0.0, "n": 0}
                              if phase_timers_enabled()
                              else None)
        # M7 layout: the dynamics' window layout / step sharding, and the
        # band sharding of the physics columns (one contiguous face-order
        # band per device of the step's mesh)
        self.lay = dyn.window_layout
        self._sh = dyn.step_out_shardings
        self._col_sharding = None
        self._rep_sharding = None
        mesh = dyn.step_spmd_mesh
        if mesh is not None:
            from jax.sharding import NamedSharding, PartitionSpec
            n_dev = int(np.prod(mesh.devices.shape))
            if (6 * self.n * self.n) % n_dev:
                raise ValueError(
                    f"FV3DuoColumnModel: {6 * self.n * self.n} columns do "
                    f"not split evenly over the {n_dev} devices of the step "
                    f"mesh {tuple(mesh.devices.shape)}")
            self._col_sharding = NamedSharding(
                mesh, PartitionSpec(tuple(mesh.axis_names)))
            self._rep_sharding = NamedSharding(mesh, PartitionSpec())

    # ------------------------------------------------------------------
    # layouts
    # ------------------------------------------------------------------

    @property
    def window_layout(self):
        return self.dyn.window_layout

    @property
    def step_out_shardings(self):
        return self.dyn.step_out_shardings

    @property
    def step_spmd_mesh(self):
        return self.dyn.step_spmd_mesh

    def to_flat(self, bundle):
        """Window-stacked -> six-face host bundle (identity on faces)."""
        return self.dyn.to_flat(bundle)

    def to_windows(self, bundle):
        return self.dyn.to_windows(bundle)

    @staticmethod
    def _pin(x, sharding):
        if sharding is None:
            return x
        return jax.lax.with_sharding_constraint(x, sharding)

    def _is_windowed(self, bundle) -> bool:
        return (self.lay is not None
                and int(np.shape(bundle["state"]["pt"])[0]) == self.lay.nb)

    def _faces6(self, bundle):
        """The six-face view of a native bundle for the column numerics:
        identity on the face layouts; under windows every horizontal
        leaf of ``state`` / ``press`` / ``q`` scattered from its owner
        window (``scatter_owned``, inside the jit). Option-tracer microphysics
        also reads the scattered native pressure velocity."""
        if not self._is_windowed(bundle):
            return bundle
        from legoesm.grids.fv3_duo_windows import (horizontal_axes,
                                                   scatter_owned)
        lay = self.lay

        def conv(a):
            if (hasattr(a, "ndim")
                    and horizontal_axes(lay, a.shape, lay.nb) is not None):
                return scatter_owned(lay, a, jnp)
            return a
        return {**bundle,
                "state": {k: conv(v) for k, v in bundle["state"].items()},
                "press": {k: conv(v) for k, v in bundle["press"].items()},
                "q": [conv(v) for v in bundle["q"]],
                **({"omga": conv(bundle["omga"])} if self._option_omega else {})}

    def _rejoin(self, bundle, faces, st, press, q):
        """The moved leaves back onto the native layout (windows:
        ``gather_windows``), pinned to the step sharding; a leaf the
        face numerics returned unchanged (same object) keeps its native
        array, so nothing is gathered for nothing."""
        windowed = self._is_windowed(bundle)
        if windowed:
            from legoesm.grids.fv3_duo_windows import gather_windows

        def back(native, f_in, f_out):
            if f_out is f_in:
                return native
            out = gather_windows(self.lay, f_out, jnp) if windowed else f_out
            return self._pin(out, self._sh)
        return {**bundle,
                "state": {k: back(bundle["state"][k], faces["state"][k], v)
                          for k, v in st.items()},
                "press": {k: back(bundle["press"][k], faces["press"][k], v)
                          for k, v in press.items()},
                "q": [back(bundle["q"][i], faces["q"][i], v)
                      for i, v in enumerate(q)]}

    def _place(self, bundle):
        """A HOST six-face bundle (fresh IC, restart) onto the native
        layout: windows through ``dyn.to_windows`` (host gather, then
        ``make_array_from_callback`` on the window sharding); the face
        sharding through the same callback idiom the driver's multi-
        process reshard uses (every process holds identical host data).
        A bundle already on the layout passes through."""
        if self.lay is not None:
            return bundle if self._is_windowed(bundle) else self.to_windows(bundle)
        sh = self._sh
        if sh is None:
            return bundle

        def put(a):
            if not (hasattr(a, "ndim") and a.ndim >= 3 and a.shape[0] == 6):
                return a
            if isinstance(a, jax.core.Tracer):
                return a            # inside a jit: placement is XLA's
            if isinstance(a, jax.Array) and (
                    not a.is_fully_addressable
                    or a.sharding.is_equivalent_to(sh, a.ndim)):
                return a
            h = np.asarray(a)
            return jax.make_array_from_callback(
                h.shape, sh, lambda idx, h=h: h[idx])
        return {**bundle,
                "state": {k: put(v) for k, v in bundle["state"].items()},
                "press": {k: put(v) for k, v in bundle["press"].items()},
                "q": [put(v) for v in bundle["q"]],
                **({"omga": put(bundle["omga"])} if "omga" in bundle else {})}

    @staticmethod
    def _to_host(tree):
        """Every non-fully-addressable leaf (multi-process) gathered to a
        process-local replicated array (the driver's
        ``_gather_spmd_tree_to_host`` idiom) so the MPAS lane's host
        touchpoints see whole columns; everything else passes through."""
        def leaf(x):
            if isinstance(x, jax.Array) and not x.is_fully_addressable:
                from jax.experimental import multihost_utils as mhu
                return jnp.asarray(np.asarray(mhu.process_allgather(
                    x, tiled=True)))
            return x
        return jax.tree_util.tree_map(leaf, tree)

    def _host_state(self, state):
        """The column leaves of *state* on the host (the native bundle
        stays sharded)."""
        if self._sh is None:
            return state
        return state._replace(
            u=self._to_host(state.u), v=self._to_host(state.v),
            T=self._to_host(state.T), p_s=self._to_host(state.p_s),
            tracers=self._to_host(state.tracers))

    def _columns(self, a6):
        """``(6, n, n[, km])`` compute window -> ``(6*n*n[, km])``."""
        return np.asarray(a6).reshape((6 * self.n * self.n,) + a6.shape[3:])

    def _faces(self, cols):
        """``(6*n*n[, km])`` -> ``(6, n, n[, km])``."""
        return jnp.reshape(cols, (6, self.n, self.n) + cols.shape[1:])

    def _tracer_index(self, name):
        try:
            return self.tracer_names.index(name)
        except ValueError:
            raise KeyError(
                f"FV3DuoColumnModel: physics returned a tendency for tracer "
                f"{name!r}; the bundle carries {self.tracer_names}") from None

    def column_view(self, bundle):
        """The physics-facing columns of a native bundle (and the D-wind
        view the increments need): ``(state, view)``."""
        state, view, _ = self._view3(bundle)
        return state, view

    def _view3(self, bundle):
        """``(state, view, faces)``: the columns, the D-wind view and the
        six-face bundle both were computed on (the increments' input)."""
        faces = self._faces6(bundle)
        view = column_view_sixface_jax(faces["state"], self._tab, self._amat6,
                                       n=self.n, ng=self.ng, km=self.km)
        ci = slice(self.ng, self.ng + self.n)
        _, _, ua6, va6 = view
        cols = lambda a: self._pin(jnp.reshape(  # noqa: E731
            a[:, ci, ci], (self.mesh.nCells,) + a.shape[3:]),
            self._col_sharding)
        fld = lambda a, nm, un: Field(data=a, name=nm, units=un)  # noqa: E731
        q = faces["q"]
        if len(q) < len(self.tracer_names):
            raise ValueError(
                f"FV3DuoColumnModel: {len(self.tracer_names)} tracer names "
                f"{self.tracer_names} for a bundle carrying {len(q)}")
        tracers = {nm: fld(cols(q[i]), nm,
                           self.option_units.get(nm, "1/kg" if nm.startswith("N_")
                                                 else "1" if nm == "cloud_fraction_ifs"
                                                 else "kg/kg"))
                   for i, nm in enumerate(self.tracer_names)}
        state = FV3DuoColumnState(
            u=fld(cols(ua6), "u", "m/s"), v=fld(cols(va6), "v", "m/s"),
            T=fld(cols(faces["state"]["pt"]), "T", "K"),
            p_s=fld(cols(faces["press"]["ps"]), "p_s", "Pa"),
            phis=fld(jnp.asarray(self._phis), "phis", "m^2/s^2"),
            tracers=tracers, native=bundle)
        return state, view, faces

    @property
    def zvir(self) -> float:
        """The dycore's thermodynamic mode (the checkpoint stamps it)."""
        return self.dyn.zvir

    def to_bundle(self, state):
        """The native bundle *state* stands for, with the driver's
        post-step column edits written back (the checkpoint writer's
        entry: what the next step would consume)."""
        return self._native_of(state)

    def from_bundle(self, bundle):
        """The column state of a bundle: a HOST six-face bundle (IC,
        restart) is placed on the native layout first; the step's own
        output passes through.  The column leaves are host-visible on
        every process (``_host_state``)."""
        bundle = self._place(bundle)
        fn = self._post_fns.get("view")
        if fn is None:
            fn = jax.jit(lambda b: self._view3(b)[0])
            self._post_fns["view"] = fn
        self._last = self._host_state(fn(bundle))
        return self._last

    def init_state(self, driver) -> None:
        """ColumnModel fresh IC: the driver's duo builder (terrain-product
        grid rebuild, ERA5 or DCMIP16 through the bundle)."""
        driver._fv3_duo_column_init_state()

    def _native_of(self, state):
        """The bundle a column state stands for, with the driver's
        post-step column edits (T, tracers -- e.g. a hard-saturation
        drain) written back into it.  The columns are a VIEW: an edit
        the bundle does not receive would be a silent no-op, so every
        leaf is checked by object identity against the state this model
        last returned; wind / p_s / phis edits are REFUSED (a wind edit
        needs the D-grid lift, p_s follows the layer mass)."""
        last = self._last
        if last is None or state.native is not last.native:
            raise ValueError(
                "FV3DuoColumnModel.step: the column state is not the one "
                "this model returned (build states with from_bundle and "
                "thread step's output)")
        for nm in ("u", "v", "p_s", "phis"):
            if getattr(state, nm) is not getattr(last, nm):
                raise ValueError(
                    f"FV3DuoColumnModel.step: state.{nm} was edited outside "
                    f"the model; the columns are a view of the duo bundle "
                    f"and only T and the tracers can be written back "
                    f"(a wind edit needs the D-grid lift)")
        bundle = state.native
        if state.T is last.T and state.tracers is last.tracers:
            return bundle
        T = state.T.data if state.T is not last.T else None
        q_cols = {nm: None for nm in self.tracer_names}
        if state.tracers is not last.tracers:
            # key SET, not order: a jitted output dict comes back with
            # its keys sorted (pytree flattening), the driver copies it
            if set(state.tracers) != set(self.tracer_names):
                raise ValueError(
                    f"FV3DuoColumnModel.step: tracers {tuple(state.tracers)} "
                    f"!= the model's {self.tracer_names}")
            for nm in self.tracer_names:
                if state.tracers[nm] is not last.tracers[nm]:
                    q_cols[nm] = state.tracers[nm].data
        fn = self._post_fns.get("writeback")
        if fn is None:
            fn = jax.jit(self._write_back)
            self._post_fns["writeback"] = fn
        return fn(bundle, T, q_cols)

    def _write_back(self, bundle, T, q_cols):
        """The driver's column edits (``T`` / tracers, ``None`` = not
        edited) set into the compute window of the six faces and
        rejoined to the native layout."""
        ci = slice(self.ng, self.ng + self.n)
        faces = self._faces6(bundle)
        st = dict(faces["state"])
        if T is not None:
            st["pt"] = jnp.asarray(st["pt"]).at[:, ci, ci].set(self._faces(T))
        q = list(faces["q"])
        for i, nm in enumerate(self.tracer_names):
            if q_cols.get(nm) is not None:
                q[i] = jnp.asarray(q[i]).at[:, ci, ci].set(
                    self._faces(q_cols[nm]))
        return self._rejoin(bundle, faces, st, faces["press"], q)

    # ------------------------------------------------------------------
    # the MPAS lane's step contract
    # ------------------------------------------------------------------

    def step(self, state, dt, physics_fn=None, forcing=None, phys_state=None):
        """Dynamics, then ``physics_fn(columns, mesh, sigma_coord,
        phys_state=, forcing=)`` once on the post-dynamics columns, its
        tendencies applied over ``dt`` FV3-style.  Returns the new column
        state (native bundle inside); stashes ``_phys_state`` /
        ``_sfc_diag`` eagerly like the MPAS model.  No dry-mass fixer:
        FV3 conserves dry mass by construction."""
        refuse_unthreaded_stateful_physics(
            physics_fn, phys_state, where="FV3DuoColumnModel.step()")
        timers = self._phase_timers
        if timers is not None:
            import time
            t0 = time.perf_counter()
        bundle_pre = self._native_of(state)
        bundle = self.dyn.step(bundle_pre, dt)
        if timers is not None:
            jax.block_until_ready(bundle["state"]["pt"])
            t1 = time.perf_counter()
            timers["dynamics"] += t1 - t0
        #: [J/m^2] of this step, + into the air: energy that crossed the
        #: surface with rain and evaporation (:meth:`_water_move_energy`);
        #: a diagnostic, no other component is charged with it.  None:
        #: physics moved no water
        self.surface_water_energy = None
        # the fixer's window start rides into the jit only when it is on
        pre = bundle_pre if self.energy_fixer else None
        if physics_fn is None and self.momentum_budget_diag:
            raise ValueError(
                "FV3DuoColumnModel: momentum_budget_diag needs a physics_fn "
                "(the budget's physics rows)")
        if physics_fn is None:
            fn = self._post_fns.get(None)
            if fn is None:
                def _pos(b, b_pre):
                    f = self._faces6(b)
                    st = f["state"]
                    if b_pre is not None:
                        st, _ = self._fix_energy(
                            f, self._view3(b)[0], b_pre)
                    return self._rejoin(b, f, st, f["press"],
                                        self._positivity(st, list(f["q"])))
                fn = jax.jit(_pos)
                self._post_fns[None] = fn
            return self.from_bundle(fn(bundle, pre))
        if self.momentum_budget_diag:
            key = (physics_fn, "momentum_budget")
            fn = self._post_fns.get(key)
            if fn is None:
                fn = jax.jit(lambda b, dt_, fo, ps, b_pre, b0, mom: self._physics_and_apply(
                    b, dt_, physics_fn, fo, ps, b_pre, bundle_dyn0=b0,
                    mom_in=mom))
                self._post_fns[key] = fn
            state_new, phys_out, sfc_diag, surface_energy, mdiag = fn(
                bundle, float(dt), forcing, phys_state, pre,
                bundle_pre if phys_state is not None else None,
                (bundle_pre, self.dyn.last_pre_remap))
            self._mom_sum = (mdiag if self._mom_sum is None else
                             jax.tree_util.tree_map(jnp.add, self._mom_sum,
                                                    mdiag))
            self._mom_n += 1
        else:
            fn = self._post_fns.get(physics_fn)
            if fn is None:
                fn = jax.jit(lambda b, dt_, fo, ps, b_pre, b0: self._physics_and_apply(
                    b, dt_, physics_fn, fo, ps, b_pre, bundle_dyn0=b0))
                self._post_fns[physics_fn] = fn
            state_new, phys_out, sfc_diag, surface_energy = fn(
                bundle, float(dt), forcing, phys_state, pre,
                bundle_pre if phys_state is not None else None)
        if timers is not None:
            jax.block_until_ready(state_new.T.data)
            timers["physics"] += time.perf_counter() - t1
            timers["n"] += 1
            if timers["n"] % 24 == 0:        # after THIS step's two samples
                import logging
                logging.getLogger(__name__).info(
                    "  column phase timers (last 24 steps, s/step): dynamics "
                    "%.3f  physics+apply %.3f", timers["dynamics"] / 24,
                    timers["physics"] / 24)
                timers["dynamics"] = timers["physics"] = 0.0
        state_new = self._host_state(state_new)
        phys_out = self._to_host(phys_out)
        sfc_diag = self._to_host(sfc_diag)
        self.surface_water_energy = self._to_host(surface_energy)
        self._last = state_new
        if not any(isinstance(leaf, jax.core.Tracer)
                   for leaf in jax.tree_util.tree_leaves(phys_out)):
            self._phys_state = phys_out
        if sfc_diag is not None and not any(
                isinstance(leaf, jax.core.Tracer)
                for leaf in jax.tree_util.tree_leaves(sfc_diag)):
            # slot-wise merge as the MPAS model does: sw/lw refresh only
            # on a radiation step, precip every step -- keep the last
            # non-None value per slot
            prev = self._sfc_diag or ()
            # pad the shorter tuple (as the MPAS model does): a zip would
            # TRUNCATE to the shorter one and silently drop held slots
            n = max(len(sfc_diag), len(prev))
            prev = prev + (None,) * (n - len(prev))
            sfc_diag = sfc_diag + (None,) * (n - len(sfc_diag))
            self._sfc_diag = tuple(
                new if new is not None else old
                for new, old in zip(sfc_diag, prev))
        return state_new

    def _positivity(self, st, q):
        """The MPAS lane's end-of-step positivity stage, the shared routine
        verbatim (``apply_water_positivity``: column-conserving BORROW
        weighted by the layer mass for every borrow-eligible species and a
        plain floor for the rest, or the hard floor when the borrow is
        off; T untouched on both arms this lane admits), on the compute
        window, EVERY step as on MPAS.  Weight = delp, with the face area
        as ``area=`` (the shared routine applies it to the global residual
        only): the column borrow is per column (a per-column factor
        cancels) but the global residual redistribution sums over cells,
        and duo cells differ 1.4x corner to centre -- delp alone would mis-conserve mass.  Applied
        per tracer only where a negative exists: identity in exact
        arithmetic otherwise, but the global rescale is 1 ulp off under
        jit, and the certified bitwise identities with the closed lane
        (rung 1) must hold on non-negative fields."""
        from legoesm.core.conservation import apply_water_positivity, bound_particle_liquid
        ci = slice(self.ng, self.ng + self.n)
        # the global residual redistribution and its any() gate reduce
        # over every cell: pinned REPLICATED so every device reduces the
        # same full arrays (identical result on every device, so the gate
        # cannot disagree across devices -- both reviewers 2026-10-02: a
        # re-partitioned sum could flip it).  Replication is a PLACEMENT
        # guarantee, not a reduction-order one; parity with one device is
        # measured (test_fv3_duo_column_spmd: 1e-11 of peak).
        rep = self._rep_sharding
        dp_w = self._pin(st["delp"][:, ci, ci, :], rep)
        area_w = self._pin(self._faces(self.mesh.areaCell), rep)
        tr_w = {nm: self._pin(q[i][:, ci, ci, :], rep)
                for i, nm in enumerate(self.tracer_names)}
        fixed, _ = apply_water_positivity(
            tr_w, None, dp_w, conservative=self.conservative_tracer_clamp,
            energy_consistent=False, area=area_w, width_rel=self.icon_2mom_lwf_bound_width_rel)
        corrected = bound_particle_liquid({
            nm: jnp.where(jnp.any(tr_w[nm] < 0.0), fixed[nm], tr_w[nm])
            for nm in self.tracer_names}, width_rel=self.icon_2mom_lwf_bound_width_rel)
        return [q[i].at[:, ci, ci, :].set(corrected[nm])
                for i, nm in enumerate(self.tracer_names)]

    def _fix_energy(self, faces, cols, bundle_pre):
        """The dycore energy fixer on a post-dynamics bundle (F15).

        ``cols`` is the post-dynamics column view of ``faces``.
        Returns ``(state_dict, dT)``: ``faces["state"]`` with ``pt`` raised
        on the compute window by the uniform ``dT`` [K, +warming] of
        :func:`legoesm.core.conservation.energy_fixer_dT`, which restores
        the column energy (``dycore_column_energy``, cell-centre KE of the
        physics-facing A-grid winds) of ``bundle_pre``.  Reductions over
        every column (GSPMD-global).

        The layer masses are the state's own ``delp``, as in FV3's fixer
        (``compute_total_energy``, fv_mapz.F90:1147), not the hybrid
        coordinate's for its ``p_s``: physics that moves water between
        layers (rain) leaves ``bundle_pre`` off the coordinate until the
        next remap.  What those moves change is handled in the physics
        update (:meth:`_water_move_energy`: the internal part returned, the
        surface part named), so this window holds the dynamics alone.

        The per-column deficit ``e_pre - e_post`` is formed BEFORE the
        global reduction (as ``gridded_energy_fixer_dT`` does): the two
        global totals agree to ~3e-8, so differencing them amplified one
        ulp of the layout-dependent reduction order ~3e7x into ``dT``
        (1e-8 relative per step), which grew a 1e-14 seed to 6.5e-11 of
        peak in a day (C24 km5 dt 1920: windows vs one device, and a
        perturbed IC on one device, both; 1.5e-12 without the fixer and
        with this form)."""
        from legoesm.core.conservation import (
            conservation_accumulator, dycore_column_energy, energy_fixer_dT)
        acc = conservation_accumulator()
        area = jnp.asarray(self.mesh.areaCell, dtype=acc)
        ci = slice(self.ng, self.ng + self.n)

        def _col(cols, faces):
            dp = self._pin(jnp.reshape(faces["state"]["delp"][:, ci, ci],
                                       cols.T.data.shape), self._col_sharding)
            ke = 0.5 * (cols.u.data ** 2 + cols.v.data ** 2)
            e = dycore_column_energy(cols.T.data, ke, dp, cols.phis.data,
                                     cols.p_s.data)
            return e, jnp.sum(dp.astype(acc), axis=-1) / constants.g

        cols_pre, _, faces_pre = self._view3(bundle_pre)
        e0, _ = _col(cols_pre, faces_pre)
        e1, m1 = _col(cols, faces)
        dT = energy_fixer_dT(jnp.sum((e0 - e1) * area), 0.0,
                             jnp.sum(m1 * area))
        st = dict(faces["state"])
        st["pt"] = jnp.asarray(st["pt"]).at[:, ci, ci].add(
            dT.astype(st["pt"].dtype))
        return st, dT

    def _water_move_energy(self, cols, delp0, delp1):
        """Energy the physics' water moves changed at unchanged ``T`` [J/m^2
        per column, + = gained]: ``(internal, surface)``.

        FV3's update lets the layer mass follow the water and keeps ``T``
        (fv_update_phys.F90:331-372), so the ``h = c_pd T + KE + phis`` of
        the layer comes and goes with it.  ``surface``: water that left the
        column as rain or entered it by evaporation, through the lowest
        layer, ``h_low * sum(d delp)/g``: what the mass rule exchanges (the
        air's ``h``, not the water's own heat), named and not returned.
        ``internal``: the rest, ``sum((h - h_low) d delp)/g``, energy no
        process released (rain arriving in a warmer layer gets that layer's
        ``h`` for nothing).  ``cols``: before the physics."""
        h = (constants.c_pd * cols.T.data
             + 0.5 * (cols.u.data ** 2 + cols.v.data ** 2)
             + cols.phis.data[:, None])
        dm = jnp.reshape(delp1 - delp0, h.shape) / constants.g
        surface = h[:, -1] * jnp.sum(dm, axis=-1)
        return jnp.sum((h - h[:, -1:]) * dm, axis=-1), surface

    def pop_momentum_budget(self):
        """Window means of the momentum-budget diagnostic since the last
        call (host float64 arrays on the columns, plus ``n_steps``), then
        reset; None when nothing was accumulated.  Keys: ``du_lag``/
        ``dv_lag`` (dynamics before the remap), ``du_remap``/``dv_remap``
        (the remap = vertical advection), ``du_phys``/``dv_phys`` (the
        applied physics increment), ``du_phys_ret``/``dv_phys_ret`` (the
        tendency physics returned), ``momentum_rows`` (ncol, N_LEDGER, 2,
        nlev) per-process unscaled rates [m/s^2], ``dpdt_lagrangian``
        [Pa/s] on the Eulerian full levels (pressure tendency of the
        Lagrangian layers, no V.grad(p): not omega), ``p_s`` [Pa]."""
        if self._mom_sum is None:
            return None
        n = self._mom_n
        out = {k: np.asarray(v, dtype=np.float64) / n
               for k, v in self._mom_sum.items()}
        out["n_steps"] = np.int64(n)
        self._mom_sum, self._mom_n = None, 0
        return out

    def apply_column_physics(self, bundle, dt, physics_fn):
        """Apply stateless microphysics to the closed lane's stepped bundle."""
        key = (physics_fn, "bundle")     # step() keeps its own under physics_fn
        fn = self._post_fns.get(key)
        if fn is None:
            fn = jax.jit(lambda b, step: self._physics_and_apply(
                b, step, physics_fn, None, None)[0].native)
            self._post_fns[key] = fn
        return fn(bundle, dt)

    def _option_pressure_velocity(self, faces, cols):
        """KNOWN DIFFERENCE: native pressure velocity converted to w, not resolved.

        V139 passes post-remap ``omga`` at full levels (fv_mapz.F90:504-523)
        directly to the shared omega-to-w conversion. For icon_2mom, V114
        then averages w to interior interfaces and sets both endpoints to zero.
        ``omga`` is the pressure tendency of the Lagrangian surfaces; FV3's
        ``adv_pe`` part, v . grad p, is added here as B v . grad p_s.
        """
        from legoesm.grids.horizontal_kinematics import horizontal_deformation_divergence
        ci = slice(self.ng, self.ng + self.n)
        p_s = self._faces(cols.p_s.data[:, None])
        u, v = self._faces(cols.u.data), self._faces(cols.v.data)
        v_grad_ps = (horizontal_deformation_divergence(p_s * u, p_s * v, self.grid)[1]
                     - p_s * horizontal_deformation_divergence(u, v, self.grid)[1])
        coord = self.sigma_coord
        b = coord.B_full if hasattr(coord, "B_full") else coord.sigma_full
        omega = (faces["omga"][:, ci, ci, :] + b * v_grad_ps).reshape(self.mesh.nCells, self.km)
        return self._pin(omega, self._col_sharding)

    def _physics_and_apply(self, bundle, dt, physics_fn, forcing, phys_state,
                           bundle_pre=None, bundle_dyn0=None, mom_in=None):
        from legoesm.core.state import MPAS_SFC_DIAG_EXTRA_KEYS, convective_sfc_diag_slots, with_dyn_tendencies
        cols, view, faces = self._view3(bundle)
        st_in = faces["state"]
        if bundle_pre is not None:
            # fixer BEFORE physics (CAM check_energy_fix at the top of
            # tphysbc): physics sees the fixed T, the applier the fixed pt
            st_in, dT_fix = self._fix_energy(faces, cols, bundle_pre)
            cols = cols._replace(T=cols.T.replace(
                data=cols.T.data + dT_fix.astype(cols.T.data.dtype)))
        if bundle_dyn0 is not None:
            phys_state = with_dyn_tendencies(
                phys_state, self._view3(bundle_dyn0)[0], cols, dt)
        from legoesm.atmosphere.physics.turbulence.icon_turb import with_icon_turb_kinematics

        forcing = with_icon_turb_kinematics(
            forcing, phys_state, self._faces(cols.u.data), self._faces(cols.v.data), self.grid)
        if self._option_omega:
            from legoesm.atmosphere.physics.turbulence.integration import HOST_OMEGA_FORCING_KEY
            forcing = {**(forcing or {}), HOST_OMEGA_FORCING_KEY:
                       self._option_pressure_velocity(faces, cols)}
        pr = physics_fn(cols, self.mesh, self.sigma_coord,
                        phys_state=phys_state, forcing=forcing)
        tend, phys_out = (pr[0], pr[1]) if type(pr) is tuple else (pr, phys_state)
        d = lambda x: getattr(x, "data", x)  # noqa: E731
        if tend.dv_dt is None:
            raise ValueError(
                "FV3DuoColumnModel: physics returned dv_dt=None; the column "
                "model carries both cell wind components (make_physics with "
                "model_type='mpas' on a state whose v is present)")
        u_dt_c = self._faces(d(tend.du_dt))
        v_dt_c = self._faces(d(tend.dv_dt))
        # moist deck: legoESM c_pd heating rescaled to cp_air and applied
        # on cvm inside the applier; dry deck (idealized): applied as given
        t_dt_c = self._faces(d(tend.dT_dt))
        # dp_s_dt is NOT consumed: p_s follows the layer mass the water
        # tendencies move (MPAS physics returns zeros there, survey
        # 2026-09-26); there is no other pressure source on this lane
        q_dt_c = {}
        if tend.tracer_tendencies is not None:
            for nm, tq in tend.tracer_tendencies.items():
                if nm not in self.tracer_names:
                    # the MPAS model's contract (primitive_eq_mpas.py:
                    # tracer loop over state.tracers): a tendency for a
                    # tracer the state does not carry is dropped (the
                    # integrations emit the full warm/ice set)
                    continue
                q_dt_c[self._tracer_index(nm)] = self._faces(d(tq))
        if q_dt_c and not self.config.moist:
            raise ValueError(
                "FV3DuoColumnModel: physics returned tracer tendencies on "
                "the DRY deck (FV3DuoConfig.moist=False ignores humidity in "
                "the dycore); run the moist deck")
        hail = self._tracer_index("q_h") if "q_h" in self.option_units else None
        mass = (None if self.water_mass_slots is None else
                tuple(i for i in self.water_mass_slots if i < self.nwat))
        if hail is not None:
            mass = (tuple(range(self.nwat)) if mass is None else mass) + (hail,)
        st, press, q = apply_column_increments_sixface_jax(
            st_in, faces["press"], list(faces["q"]), view,
            self._tab, self._wv6, u_dt_c, v_dt_c, t_dt_c, q_dt_c, dt=dt,
            n=self.n, ng=self.ng, km=self.km, ptop=self.dyn.ptop,
            akap=FV3_KAPPA, moist_cp=self.config.moist, nwat=self.nwat,
            water_mass=mass, hail_slot=hail)
        surface_energy = None
        if q_dt_c:
            ci = slice(self.ng, self.ng + self.n)
            internal, surface_energy = self._water_move_energy(
                cols, faces["state"]["delp"][:, ci, ci],
                st["delp"][:, ci, ci])
        if surface_energy is not None and bundle_pre is not None:
            # KNOWN DIFFERENCE from FV3, whose update leaves this energy in
            # the air (its GFDL microphysics carries the heat of falling
            # rain itself, do_sedi_heat): the energy of water moved INSIDE
            # a column leaves that column again, the same dT in every layer.
            # CAM's fixer takes it back over the whole globe, one step later
            # (its start energy is saved before the mass adjustment,
            # physpkg.F90:1553, :1603).  MEASURED on the CAM6
            # deck, C24 L32, 5 days from ERA5: +0.11 W/m^2 created.  With
            # energy_fixer=False (and in apply_column_physics, the closed
            # lane's rain) this lane is FV3's own update, held against the
            # closed lane to 1e-12, and that energy stays in the air
            air = jnp.sum(st["delp"][:, ci, ci], axis=-1, keepdims=True)
            st["pt"] = st["pt"].at[:, ci, ci].add(
                -internal.reshape(air.shape) * constants.g
                / (constants.c_pd * air))
        q = self._positivity(st, q)
        new_bundle = self._rejoin(bundle, faces, st, press, q)
        sfc = (getattr(tend, "sw_net_sfc", None),
               getattr(tend, "lw_net_sfc", None),
               getattr(tend, "precip", None)) + tuple(
            getattr(tend, k, None) for k in MPAS_SFC_DIAG_EXTRA_KEYS) + convective_sfc_diag_slots(tend)
        sfc_diag = sfc if any(s is not None for s in sfc) else None
        out_cols = self.column_view(new_bundle)[0]
        if mom_in is None:
            return out_cols, phys_out, sfc_diag, surface_energy
        # momentum budget: every term a wind change over THIS step / dt
        # on the same A-grid columns (the lane's c2l view, linear in the
        # D winds), so lag + remap + phys is the step's whole change
        b_start, pre = mom_in
        u0 = self._view3(b_start)[0]
        lag = self._view3({**bundle, "state": {**bundle["state"],
                                               "u": pre["u"],
                                               "v": pre["v"]}})[0]
        dyn_end = self.column_view(bundle)[0]
        rate = lambda a, b: (d(a.data) - d(b.data)) / dt  # noqa: E731
        ci = slice(self.ng, self.ng + self.n)
        mdiag = {
            "du_lag": rate(lag.u, u0.u), "dv_lag": rate(lag.v, u0.v),
            "du_remap": rate(dyn_end.u, lag.u),
            "dv_remap": rate(dyn_end.v, lag.v),
            "du_phys": rate(out_cols.u, dyn_end.u),
            "dv_phys": rate(out_cols.v, dyn_end.v),
            "du_phys_ret": d(tend.du_dt), "dv_phys_ret": d(tend.dv_dt),
            "dpdt_lagrangian": jnp.reshape(jnp.asarray(bundle["omga"])[:, ci, ci],
                               (self.mesh.nCells, self.km)),
            # the window-mean surface pressure the layer weights are taken on
            "p_s": d(dyn_end.p_s.data),
        }
        mr = getattr(tend, "momentum_rows", None)
        if mr is None:
            raise ValueError(
                "FV3DuoColumnModel(momentum_budget_diag=True): the physics "
                "published no momentum_rows; build it with make_physics("
                "momentum_rows=True)")
        mdiag["momentum_rows"] = d(mr)
        return out_cols, phys_out, sfc_diag, surface_energy, mdiag
