"""Cubed-sphere ocean barotropic (free-surface) mode on the FV3 duo SW core.

The barotropic mode of the split ocean step is a 2-D shallow-water problem.
On the cubed sphere it runs on the certified FV3 duo km=1 acoustic stepper
(:mod:`legoesm.core.fv3_duo_stepper`, the JAX twin of ``dyn_core.F90`` /
``sw_core.F90`` ``c_sw``/``d_sw``, Lin 2004) -- the same core the cube
atmosphere uses.  This module carries NO SW numerics: it maps the ocean state
onto the duo's FV3-native gridstruct, runs ``advance_duo_outer_step`` for the
``n_barotropic_substeps`` acoustic substeps of one ocean step, and maps back.

Mapping (codex + author design votes recorded in the introducing commit):

* GRID.  The duo runs on FV3's gnomonic_ed gridstruct, so the ocean must be on
  ``create_cubed_sphere(n, gnomonic="ed")`` (an equiangular grid is REFUSED:
  its cell areas differ by up to 35% and volume could not be conserved).  The
  legoESM ed faces are a permutation/rotation of the duo tiles; the cell map
  is built once by nearest-centre matching and checked to be a bijection with
  equal cell areas (rel. diff < 1e-10), so the volume the duo conserves,
  ``sum(delp * area_duo)``, IS the ocean volume ``sum((H + eta) * area)``.
* SCALARS.  ``delp = g*(H_bathy + eta)``, surface geopotential
  ``hs = -g*H_bathy`` (so the duo PGF ``grad(hs + delp)`` is ``g grad eta``),
  passed as the dynamic :class:`~legoesm.core.fv3_duo_stepper.DuoSWBoundary`
  (its halos by the duo's own ``ext_scalar``).  Land cells hold
  ``h = max(H_bathy, min_water_column_m)`` with ``hs = -g*h`` (eta = 0,
  positive depth for the ``pt`` division in ``d_sw``); every face of a land
  cell is closed, so its depth never changes.
* COASTS (no FV3 counterpart).  C faces / D edges are wet iff both flanking
  cells are wet (mask exchanged by the index-copy
  ``exchange_agrid_scalar_halos`` so both sides of a cube edge agree).  The
  duo kernels zero the C winds on closed faces inside ``c_sw`` and after
  ``p_grad_c``/its exchange (every mass flux through a coast is exactly
  zero) and the D winds on closed edges after every substep (no-slip).
* WINDS.  Depth-mean ``(U, V)`` (ocean grid-aligned basis) -> geographic with
  the grid angle -> A-grid increment lifted to D winds by FV3's
  ``update_dwinds_phys`` (from zero) -> substeps -> D winds back to the A grid
  by FV3's ``c2l_ord4`` (``column_view_sixface_jax``).  The depth mean is
  REPLACED by ``c2l(D1)`` (the baroclinic shear ``u - U`` is untouched; a
  state at rest stays at rest).  The increment form ``U + c2l(D1) -
  c2l(D0)`` was voted first and REFUTED by measurement: the part of ``U``
  the lift turns into D-grid divergence (largest at cube seams) is never
  removed from ``U`` and is re-lifted every step, so eta grew linearly at
  a seam (stommel_gyre_tracer C24: max|eta| 0.46 m at day 5 vs 0.018 m
  replaced, 0.026 m on lat-lon 36x72).  The D winds are carried in the
  state (``OceanState.baro_ud/_vd``) and only the depth-mean change since
  the last barotropic step is lifted onto them, so the lift/c2l round trip
  (a 0.09 % / 0.6 % KE loss per step at C24 for solid-body / wavenumber-4
  flow when the whole field was re-lifted every step) is no longer applied
  each step.
* NO FIXER, NO CLAMP: eta is ``delp/g - H`` exactly.  A wet column must
  stay above ``min_water_column_m`` (the depth-mean uses the floored layer
  thicknesses; a non-positive column would divide by zero in ``d_sw``);
  ``OceanConfig.enable_runtime_checks`` asserts it on host every step.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.field import Field
from legoesm.core.precision import cast
from legoesm.ocean.vertical import compute_layer_thickness

__all__ = ["DuoBarotropicCore", "barotropic_substeps_fv3duo",
           "seed_barotropic_dwinds"]


def _unit_xyz(lon, lat):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon),
                     np.sin(lat)], axis=-1)


def _grid_omega(grid) -> float:
    """The rotation rate the ocean grid's Coriolis ``f = 2 Omega sin(lat)``
    was built with (the duo gridstruct rebuilds ``f0``/``fC`` from it)."""
    f = np.asarray(grid.f, dtype=np.float64).ravel()
    s = np.sin(np.asarray(grid.lat, dtype=np.float64)).ravel()
    om = float(np.sum(f * s) / np.sum(2.0 * s * s))
    if not np.allclose(f, 2.0 * om * s, rtol=1e-6, atol=1e-12):
        raise ValueError(
            "barotropic_duo: grid.f is not 2*Omega*sin(lat) for one Omega; "
            "the duo gridstruct cannot reproduce this Coriolis field")
    return om


class DuoBarotropicCore:
    """Static (host-built) half of the duo barotropic: duo context, the
    legoESM-ed <-> duo-tile cell map, FV3 wind metrics, SW deck.

    Built ONCE per ``OceanModel``; identity-hashed through the model, which is
    a static argument of the jitted ocean step.
    """

    def __init__(self, grid, config):
        from legoesm.core.fv3_duo_stepper import SW_CFG_CASE8, SWConfig
        from legoesm.core.fv3_native_physics_coupling import (
            stack_held_suarez_metrics)
        from legoesm.grids.factory import create_fv3_duo_grid

        n = int(np.asarray(grid.lat).shape[-1])
        if np.asarray(grid.lat).shape != (6, n, n):
            raise ValueError(
                f"barotropic_duo: grid.lat {np.shape(grid.lat)} is not a "
                "six-face (6, n, n) cube.  The cube ocean's barotropic runs "
                "on the six-face FV3 duo core; a single regional cube panel "
                "(create_cubed_sphere_panel) has no duo barotropic and is "
                "not supported by OceanModel")
        if getattr(grid, "gnomonic_form", None) != "ed":
            raise ValueError(
                "barotropic_staggering='fv3_duo' runs the ocean barotropic on "
                "the FV3 duo core, whose cells are FV3's gnomonic_ed cube: "
                "build the ocean grid with create_cubed_sphere(n, "
                "gnomonic='ed') (or create_fv3_native_cubed_sphere(n)); got "
                f"gnomonic_form={getattr(grid, 'gnomonic_form', None)!r}")
        radius = float(grid.radius)
        omega = _grid_omega(grid)
        bundle = create_fv3_duo_grid(n, radius=radius, omega=omega)
        ctx_np, ctx = bundle.ctx_np, bundle.ctx_jax
        ng = int(ctx.ng)
        sl = slice(ng, ng + n)
        gs6 = ctx_np["gs6"]
        dlon = np.stack([np.asarray(g["agrid_lon"])[sl, sl] for g in gs6])
        dlat = np.stack([np.asarray(g["agrid_lat"])[sl, sl] for g in gs6])
        darea = np.stack([np.asarray(g["area"])[sl, sl] for g in gs6])

        # cell map: duo_flat[k] = lego_flat[to_duo[k]].  The legoESM ed faces
        # are the duo tiles up to a face permutation and one of the 8 index
        # symmetries of a square, so the map is found per face (O(n^2)): the
        # tile holding the face's centre cell, then the symmetry with the
        # closest centres; every centre is then checked below.
        for nm, a in (("lon", grid.lon), ("lat", grid.lat),
                      ("area", grid.area)):
            if not np.all(np.isfinite(np.asarray(a))):
                raise ValueError(f"barotropic_duo: grid.{nm} is not finite")
        if not (np.all(np.isfinite(dlon)) and np.all(np.isfinite(dlat))):
            raise ValueError("barotropic_duo: duo cell centres not finite")
        if not (np.all(np.isfinite(darea)) and np.all(darea > 0.0)):
            raise ValueError("barotropic_duo: duo cell areas not finite/positive")
        X = _unit_xyz(grid.lon, grid.lat).reshape(6, n, n, 3)
        Y = _unit_xyz(dlon, dlat).reshape(6, n, n, 3)
        to_duo = np.full(6 * n * n, -1, dtype=np.int64)
        worst = 0.0
        for f in range(6):
            c = X[f, n // 2, n // 2]
            t = int(np.argmax(Y.reshape(-1, 3) @ c) // (n * n))
            L = f * n * n + np.arange(n * n).reshape(n, n)
            best = None
            for k in range(4):
                for flip in (False, True):
                    T = np.rot90(L, k)
                    T = T.T if flip else T
                    d = np.sum(X.reshape(-1, 3)[T] * Y[t], axis=-1)
                    ang = float(np.arccos(np.clip(d.min(), -1.0, 1.0)))
                    if best is None or ang < best[0]:
                        best = (ang, T)
            worst = max(worst, best[0])
            to_duo[t * n * n:(t + 1) * n * n] = best[1].ravel()
        if (to_duo.min() < 0 or to_duo.max() >= to_duo.size
                or np.unique(to_duo).size != to_duo.size):
            raise ValueError("barotropic_duo: the ed-grid -> duo-tile cell map "
                             "is not a bijection")
        spacing = 0.5 * np.pi / n
        if worst > 0.05 * spacing:
            raise ValueError(
                f"barotropic_duo: matched cell centres differ by {worst:.3e} "
                f"rad (> 5% of the {spacing:.3e} rad cell spacing); the grid "
                "is not the FV3 ed cube the duo runs on")
        area_in = np.asarray(grid.area)
        area = area_in.astype(np.float64).reshape(-1)
        rel = np.max(np.abs(area[to_duo] / darea.reshape(-1) - 1.0))
        # the stored areas' own rounding bounds the agreement: 1e-10 for a
        # float64 grid, 100 ulp for a float32 one (whose volume budget is
        # float32-limited anyway)
        tol = max(1e-10, 100.0 * float(np.finfo(area_in.dtype).eps))
        if rel > tol:
            raise ValueError(
                f"barotropic_duo: ocean and duo cell areas differ by {rel:.3e} "
                "relative; the duo's conserved volume would not be the "
                "ocean's (radius mismatch?)")
        to_lego = np.empty_like(to_duo)
        to_lego[to_duo] = np.arange(to_duo.size)

        amat6, _, wv6 = stack_held_suarez_metrics(ctx_np)

        self.n, self.ng, self.m = n, ng, n + 2 * ng
        self.ctx = ctx
        self.tab = ctx.tab
        self.to_duo = jnp.asarray(to_duo)
        self.to_lego = jnp.asarray(to_lego)
        self.amat6 = tuple(jnp.asarray(a) for a in amat6)
        self.wv6 = {k: jnp.asarray(wv6[k]) for k in ("vlon", "vlat", "es1",
                                                    "ew2")}
        self.map_max_centre_offset_rad = worst
        self.map_max_area_rel = float(rel)
        self.sw_cfg = SWConfig.from_mapping({
            **SW_CFG_CASE8._asdict(),
            "d4_bg": float(config.barotropic_duo_d4_bg),
            "nord": int(config.barotropic_duo_nord),
        })
        self.beta = float(config.barotropic_duo_beta)
        self.d_ext = float(config.barotropic_duo_d_ext)

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    # ------------------------------------------------------------------
    # layout helpers (pure jnp)
    # ------------------------------------------------------------------
    def lego_to_duo(self, f):
        """(6, n, n) legoESM-ed cell field -> duo tile layout (6, n, n)."""
        n = self.n
        return jnp.reshape(jnp.reshape(f, (-1,))[self.to_duo], (6, n, n))

    def duo_to_lego(self, f):
        n = self.n
        return jnp.reshape(jnp.reshape(f, (-1,))[self.to_lego], (6, n, n))

    def pad(self, f6):
        """duo compute window (6, n, n) -> (6, m, m), halos zero."""
        ng, n = self.ng, self.n
        out = jnp.zeros((6, self.m, self.m), dtype=f6.dtype)
        return out.at[:, ng:ng + n, ng:ng + n].set(f6)

    def window(self, f6):
        ng, n = self.ng, self.n
        return f6[:, ng:ng + n, ng:ng + n]

    def boundary(self, wet6, hs6c):
        """:class:`DuoSWBoundary` from the duo-layout wet mask and surface
        geopotential (both compute window)."""
        from legoesm.core.fv3_duo_stepper import DuoSWBoundary
        from legoesm.grids.fv3_duo_halos import (
            exchange_agrid_scalar_halos, ext_scalar_sixface)
        m = self.m
        wa = exchange_agrid_scalar_halos(self.pad(wet6), self.tab)
        cx = jnp.zeros((6, m + 1, m), dtype=wa.dtype)
        cx = cx.at[:, 1:m, :].set(wa[:, :-1, :] * wa[:, 1:, :])
        cy = jnp.zeros((6, m, m + 1), dtype=wa.dtype)
        cy = cy.at[:, :, 1:m].set(wa[:, :, :-1] * wa[:, :, 1:])
        hs6 = ext_scalar_sixface(self.pad(hs6c), self.tab, "A")
        # D wind u (6, m, m+1) sits on the y-edge between cells (i, j-1) and
        # (i, j) -- the same edge as vc; v (6, m+1, m) on the x-edge of uc.
        return DuoSWBoundary(hs6=hs6, wet6=wa, cmask_x=cx, cmask_y=cy,
                             dmask_u=cy, dmask_v=cx)

    def lift(self, ue6, vn6):
        """Geographic A-grid winds (duo compute window) -> D winds, by FV3's
        ``update_dwinds_phys`` applied to zero D winds with dt = 1."""
        from legoesm.core.fv3_native_physics_coupling import (
            update_dwinds_phys_duo_jax)
        from legoesm.grids.fv3_duo_halos import exchange_agrid_scalar_halos
        m, n, ng = self.m, self.n, self.ng
        ue = exchange_agrid_scalar_halos(self.pad(ue6), self.tab)
        vn = exchange_agrid_scalar_halos(self.pad(vn6), self.tab)
        z_u = jnp.zeros((m, m + 1), dtype=ue.dtype)
        z_v = jnp.zeros((m + 1, m), dtype=ue.dtype)
        wv = self.wv6

        def one(u_dt, v_dt, vlon, vlat, es1, ew2):
            return update_dwinds_phys_duo_jax(z_u, z_v, u_dt, v_dt, 1.0,
                                              vlon, vlat, es1, ew2, n, ng)
        return jax.vmap(one)(ue, vn, wv["vlon"], wv["vlat"], wv["es1"],
                             wv["ew2"])

    def to_geo(self, u6, v6):
        """D winds -> geographic A-grid winds (duo compute window) by FV3's
        ``c2l_ord4`` after the D-vector halo exchange."""
        from legoesm.core.fv3_native_physics_coupling import (
            column_view_sixface_jax)
        m = self.m
        st = {"u": u6[..., None], "v": v6[..., None],
              "pt": jnp.ones((6, m, m, 1), dtype=u6.dtype)}
        _, _, ua, va = column_view_sixface_jax(st, self.tab, self.amat6,
                                               n=self.n, ng=self.ng, km=1)
        return self.window(ua[..., 0]), self.window(va[..., 0])


def _depth_mean(state, grid, z_coord, config, core):
    """Depth-mean velocity of ``state`` in the ocean's grid-aligned basis
    ``(U, V)`` and as geographic duo-layout ``(ue, vn)``, plus the grid
    angle ``(ca, sa)`` and the wet mask."""
    f64 = jnp.float64
    H = jnp.asarray(state.H_bathy.data, f64)
    wet = jnp.asarray(state.land_mask.data, f64)
    u = jnp.asarray(state.u.data, f64)
    v = jnp.asarray(state.v.data, f64)
    eta = jnp.asarray(state.eta.data, f64) * wet
    min_col = jnp.asarray(config.min_water_column_m, f64)
    h_k = compute_layer_thickness(
        eta, H, z_coord, min_water_column_m=config.min_water_column_m)
    tri = jnp.sum(jnp.stack([h_k, u * h_k, v * h_k], axis=-1), axis=-2)
    H_tot = jnp.maximum(tri[..., 0], min_col)
    U = tri[..., 1] / H_tot * wet
    V = tri[..., 2] / H_tot * wet
    # grid-aligned -> geographic (the ocean's own pad_halo_vector rotation)
    ca = jnp.asarray(grid.cos_angle, f64)
    sa = jnp.asarray(grid.sin_angle, f64)
    ue = core.lego_to_duo(ca * U - sa * V)
    vn = core.lego_to_duo(sa * U + ca * V)
    return U, V, ue, vn, ca, sa, wet


def _dwind_masks(core, wet):
    """No-slip D-edge masks (duo layout) of the wet mask."""
    bnd = core.boundary(core.lego_to_duo(wet), jnp.zeros_like(wet))
    return bnd.dmask_u, bnd.dmask_v


def seed_barotropic_dwinds(state, grid, z_coord, config, core):
    """Cold-start the carried duo D winds (``OceanState.baro_ud/_vd``):
    the full depth mean lifted by FV3's ``update_dwinds_phys``.  A state
    that already carries them is returned unchanged.  Call before a
    ``lax.scan`` over ``OceanModel.step`` (the step turns a ``None`` slot
    into arrays, which a scan carry cannot do)."""
    if state.baro_ud is not None:
        return state
    _, _, ue, vn, _, _, wet = _depth_mean(state, grid, z_coord, config, core)
    mu, mv = _dwind_masks(core, wet)
    ud, vd = core.lift(ue, vn)
    return state._replace(baro_ud=Field(data=ud * mu, name="baro_ud"),
                          baro_vd=Field(data=vd * mv, name="baro_vd"))


def barotropic_substeps_fv3duo(state, dt, n_substeps: int, grid, z_coord,
                               config, core: DuoBarotropicCore):
    """One ocean step's barotropic mode: ``n_substeps`` FV3 duo acoustic
    substeps of ``dt / n_substeps`` (``advance_duo_outer_step``'s cadence:
    the duo ``n_split`` IS the ocean's barotropic substep count).

    ``state`` already carries the slow (baroclinic) momentum/tracer update.
    The duo D winds are PROGNOSTIC (``state.baro_ud/_vd``): the depth-mean
    change since the last barotropic step, ``U - c2l(D_prev)`` (slow
    tendency, fixers, ...), is lifted onto ``D_prev`` with FV3's
    ``update_dwinds_phys`` (the physics-increment path), so a zero change
    leaves ``D`` untouched (no A->D->A round trip per step).  ``None`` =
    cold start (full lift).  Returns ``state`` with ``eta`` (= duo
    ``delp/g - H``), the 3-D velocity's depth mean set to ``c2l(D1)``
    (baroclinic shear kept) and ``D1`` carried.
    """
    from legoesm.core.fv3_duo_stepper import (
        advance_duo_outer_step, full_acoustic_step_sixface)

    f64 = jnp.float64
    g = jnp.asarray(config.g, f64)
    H = jnp.asarray(state.H_bathy.data, f64)
    u = jnp.asarray(state.u.data, f64)
    v = jnp.asarray(state.v.data, f64)
    min_col = jnp.asarray(config.min_water_column_m, f64)
    U, V, ue, vn, ca, sa, wet = _depth_mean(state, grid, z_coord, config, core)
    eta = jnp.asarray(state.eta.data, f64) * wet

    # column depth (land: positive dummy at eta = 0) and bottom geopotential
    h_land = jnp.maximum(H, min_col)
    h_col = jnp.where(wet > 0.0, H + eta, h_land)
    hs = -g * jnp.where(wet > 0.0, H, h_land)
    wet6 = core.lego_to_duo(wet)
    bnd = core.boundary(wet6, core.lego_to_duo(hs))

    if state.baro_ud is None:                       # cold start: full lift
        u0, v0 = core.lift(ue, vn)
    else:                                           # increment onto D_prev
        up = jnp.asarray(state.baro_ud.data, f64)
        vp = jnp.asarray(state.baro_vd.data, f64)
        ue_p, vn_p = core.to_geo(up, vp)
        du, dv = core.lift(ue - ue_p, vn - vn_p)
        u0, v0 = up + du, vp + dv
    u0 = u0 * bnd.dmask_u
    v0 = v0 * bnd.dmask_v
    delp0 = core.pad(g * core.lego_to_duo(h_col))
    states = {"delp": delp0, "pt": jnp.ones_like(delp0), "u": u0, "v": v0}

    out = advance_duo_outer_step(
        core.ctx, states, dt, int(n_substeps), d_ext=core.d_ext,
        sw_cfg=core.sw_cfg, step_fn=full_acoustic_step_sixface,
        beta=core.beta, boundary=bnd, fori=True)

    ue1, vn1 = core.to_geo(out["u"], out["v"])
    # the depth mean becomes the duo's c2l(D1)
    due = core.duo_to_lego(ue1 - ue)
    dvn = core.duo_to_lego(vn1 - vn)
    dU = (ca * due + sa * dvn) * wet
    dV = (-sa * due + ca * dvn) * wet

    h_new = core.duo_to_lego(core.window(out["delp"])) / g
    eta_new = (h_new - H) * wet

    wet3 = wet[..., None]
    u_new = (u + dU[..., None]) * wet3
    v_new = (v + dV[..., None]) * wet3
    _M = "barotropic_solver"
    return state._replace(
        eta=state.eta.replace(data=cast(eta_new, _M, "storage")),
        u=state.u.replace(data=cast(u_new, _M, "storage")),
        v=state.v.replace(data=cast(v_new, _M, "storage")),
        baro_ud=Field(data=cast(out["u"], _M, "storage"), name="baro_ud"),
        baro_vd=Field(data=cast(out["v"], _M, "storage"), name="baro_vd"),
    )
