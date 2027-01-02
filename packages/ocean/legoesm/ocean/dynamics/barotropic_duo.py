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
  (its halos by the duo's own ``ext_scalar``).  Land cells near a coast
  take the wet side's depth and surface by zero-gradient fills, so no duo
  stencil depends on dry bathymetry, and their surface is re-set from the
  CURRENT wet surface at the start of every acoustic substep
  (``fv3_duo_stepper.refill_dry_surface``); every face of a land cell is
  closed, so this moves no wet water.  KNOWN LIMIT: a one-cell land strip
  takes the mean of both sides' surfaces, which the B-grid corner pressure
  stencils of open faces next to it can sample.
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
  replaced, 0.026 m on lat-lon 36x72).  KNOWN COST: the lift/c2l round
  trip is applied once per OCEAN step, a kinetic-energy loss of 0.09 %
  (solid body) / 0.6 % (wavenumber 4) per step at C24, 2.8x / 3.8x below
  the retired legacy core's own round trip.  RULE 0: that loss is not
  discarded -- :func:`round_trip_ke_loss` measures it per column (one
  extra ``c2l`` of the lifted, masked winds) and it is returned to the
  column as frictional heating: ``loss / c_sw`` [K m] is added to the
  column's ``heat_residual`` (``rho_0`` cancels), which ``OceanModel.step``
  moves into ``T`` as far as the storage dtype resolves it, so kinetic +
  heat energy close to round-off across the round trip, also in fp32.
  The loss is signed per column (the round trip may add KE locally).
  Carrying the D winds in the ocean state (lifting only the depth-mean change) removes that loss but
  was REFUTED by measurement: the same gyre blew up (max|eta| 0.12 m at
  day 1, 458 m at day 2; plausibly D-grid modes invisible to c2l, neither
  damped by the A-grid viscosity nor reset).
* NO FIXER, NO CLAMP: eta is ``delp/g - H`` exactly.  A wet column must
  stay above ``min_water_column_m`` (the depth-mean uses the floored layer
  thicknesses; a non-positive column would divide by zero in ``d_sw``);
  ``OceanConfig.enable_runtime_checks`` asserts it on host every step.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.precision import cast
from legoesm.core.field import Field
from legoesm.ocean.dynamics.barotropic import fill_land_cells
from legoesm.ocean.eos import c_sw
from legoesm.ocean.vertical import (
    OceanPartialCellCoordinate, compute_layer_thickness, compute_ocean_jacobian,
)

__all__ = ["DuoBarotropicCore", "barotropic_substeps_fv3duo",
           "round_trip_ke_loss",
           "divergence_damping_ke_loss"]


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
        if n <= 6:
            raise ValueError(
                f"barotropic_duo: C{n} is too coarse for the FV3 duo core "
                "(its 3-cell halos need n > 6, e.g. C8)")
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
        face_maps = _face_maps(to_lego, n)

        amat6, _, wv6 = stack_held_suarez_metrics(ctx_np)

        self.n, self.ng, self.m = n, ng, n + 2 * ng
        self.ctx = ctx
        self.tab = ctx.tab
        self.to_duo = jnp.asarray(to_duo)
        self.to_lego = jnp.asarray(to_lego)
        self.face_maps = tuple(jnp.asarray(a) for a in face_maps)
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

    def faces_to_lego(self, fx6, fy6):
        """Duo-tile face transports ``(6, n+1, n)`` / ``(6, n, n+1)`` -> the
        ocean grid's own x- and y-faces, positive along its +i / +j."""
        flat = jnp.concatenate([jnp.reshape(fx6, (-1,)), jnp.reshape(fy6, (-1,))])
        ix, sx, iy, sy = self.face_maps
        return flat[ix] * sx, flat[iy] * sy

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

    def to_geo_pair(self, u1, v1, u2, v2):
        """Batch two D-wind fields into one ``km=2`` ``column_view_sixface_jax`` call."""
        from legoesm.core.fv3_native_physics_coupling import (
            column_view_sixface_jax)
        m = self.m
        st = {"u": jnp.stack([u1, u2], axis=-1),
              "v": jnp.stack([v1, v2], axis=-1),
              "pt": jnp.ones((6, m, m, 2), dtype=u1.dtype)}
        _, _, ua, va = column_view_sixface_jax(st, self.tab, self.amat6,
                                               n=self.n, ng=self.ng, km=2)
        return (self.window(ua[..., 0]), self.window(va[..., 0]),
                self.window(ua[..., 1]), self.window(va[..., 1]))


def _face_maps(to_lego, n):
    """Where each ocean-grid face sits on the duo tiles: flat indices into
    ``[x-faces (6, n+1, n), y-faces (6, n, n+1)]`` and signs, for the ocean's
    x-faces and y-faces.  ``to_lego`` is the cell map (ocean cell -> flat duo
    cell); a step to the next ocean cell is a unit step along one tile axis."""
    t, a, b = np.unravel_index(np.asarray(to_lego).reshape(6, n, n), (6, n, n))

    def one(axis):
        """Low-side face of every cell along ``axis``, plus the last high side."""
        da = np.diff(a, axis=axis).take([0], axis=axis)   # +-1 or 0, per face
        db = np.diff(b, axis=axis).take([0], axis=axis)
        da, db = (np.broadcast_to(np.asarray(d), a.shape) for d in (da, db))
        if not np.array_equal(np.abs(da) + np.abs(db), np.ones_like(a)):
            raise ValueError("barotropic_duo: ocean and duo cells are not "
                             "aligned; no face map")

        def face(high):
            up_a, up_b = (da > 0) == high, (db > 0) == high
            ix = np.ravel_multi_index((t, a + up_a, np.where(da != 0, b, 0)),
                                      (6, n + 1, n))
            iy = np.ravel_multi_index((t, np.where(db != 0, a, 0), b + up_b),
                                      (6, n, n + 1)) + 6 * (n + 1) * n
            return np.where(da != 0, ix, iy)
        last = face(True).take([n - 1], axis=axis)
        sgn = (da + db).astype(np.float64)
        return (np.concatenate([face(False), last], axis=axis),
                np.concatenate([sgn, sgn.take([n - 1], axis=axis)], axis=axis))
    return (*one(1), *one(2))


def _depth_mean_with_ref(state, grid, z_coord, config, core):
    """Depth-mean velocity plus precomputed 2-D reference-thickness sums
    ``(col, H, ref_H, ref_Hu, ref_Hv)`` for exact 2-D per-substep KE loss."""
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
    col = tri[..., 0]
    H_tot = jnp.maximum(col, min_col)
    U = tri[..., 1] / H_tot * wet
    V = tri[..., 2] / H_tot * wet
    # Exact 2-D reference-thickness moments: compute_layer_thickness(eta_sub, H, z_coord)
    # is strictly J(eta_sub)[..., None] * ref for both OceanZStarCoordinate and
    # OceanPartialCellCoordinate, so sum_k h_k * (u_b - u_a) * (u_b + u_a) collapses
    # identically to 2-D without materializing any 3-D array inside the substep loop.
    ref = jnp.asarray(
        z_coord.h_partial if isinstance(z_coord, OceanPartialCellCoordinate)
        else z_coord.dz_ref,
        f64,
    )
    ref_H = jnp.sum(ref, axis=-1)
    ref_Hu = jnp.sum(ref * u, axis=-1)
    ref_Hv = jnp.sum(ref * v, axis=-1)
    # grid-aligned -> geographic (the ocean's own pad_halo_vector rotation)
    ca = jnp.asarray(grid.cos_angle, f64)
    sa = jnp.asarray(grid.sin_angle, f64)
    ue = core.lego_to_duo(ca * U - sa * V)
    vn = core.lego_to_duo(sa * U + ca * V)
    return U, V, ue, vn, ca, sa, wet, col, H, ref_H, ref_Hu, ref_Hv


def _depth_mean(state, grid, z_coord, config, core):
    """Depth-mean velocity of ``state`` in the ocean's grid-aligned basis
    ``(U, V)`` and as geographic duo-layout ``(ue, vn)``, plus the grid
    angle ``(ca, sa)`` and the wet mask."""
    return _depth_mean_with_ref(state, grid, z_coord, config, core)[:7]


def round_trip_ke_loss(core, h_col, U, V, ue, vn, u0, v0, ca, sa, wet):
    """Column kinetic energy per unit ``rho_0`` [m^3/s^2] that the
    A -> D -> A round trip removes: with ``(ue, vn)`` the geographic A wind
    (duo layout) of the depth mean ``(U, V)`` (grid basis, angle
    ``(ca, sa)``) and ``(u0, v0)`` its masked D lift, the round trip moves
    the depth mean by the same grid-basis increment the step applies,
    ``U_rt = U + ca*d_ue + sa*d_vn`` (likewise ``V``), and the loss is
    ``h_col/2 * (|U|^2 - |U_rt|^2)``.  ``h_col = sum_k h_k`` is the depth
    mean's own (already floored) thickness, so this is the 3-D KE change
    exactly.  Signed per column; legoESM layout, zero on land."""
    ue_rt, vn_rt = core.to_geo(u0, v0)
    due = core.duo_to_lego(ue_rt - ue)
    dvn = core.duo_to_lego(vn_rt - vn)
    U_rt = U + (ca * due + sa * dvn) * wet
    V_rt = V + (-sa * due + ca * dvn) * wet
    return 0.5 * h_col * (U * U + V * V - U_rt * U_rt - V_rt * V_rt) * wet


def _divergence_damping_ke_loss_pre(core, out, z_coord, config, pre):
    """Exact 2-D algebraic form of :func:`divergence_damping_ke_loss` using
    precomputed ``(ue, vn, ca, sa, wet, H, ref_H, ref_Hu, ref_Hv)`` and a
    single ``km=2`` ``to_geo_pair`` call (zero 3-D arrays per substep)."""
    ue, vn, ca, sa, wet, H, ref_H, ref_Hu, ref_Hv = pre
    ua, va, ub, vb = core.to_geo_pair(
        out["u"], out["v"], out["u"] - out["divg_du"], out["v"] - out["divg_dv"])
    dea, dna = core.duo_to_lego(ua - ue), core.duo_to_lego(va - vn)
    deb, dnb = core.duo_to_lego(ub - ue), core.duo_to_lego(vb - vn)
    dUa = (ca * dea + sa * dna) * wet
    dVa = (-sa * dea + ca * dna) * wet
    dUb = (ca * deb + sa * dnb) * wet
    dVb = (-sa * deb + ca * dnb) * wet
    eta = (core.duo_to_lego(core.window(out["delp"])) / config.g - H) * wet
    J = compute_ocean_jacobian(
        eta, H, z_coord, min_water_column_m=config.min_water_column_m)
    du_diff = dUb - dUa
    dv_diff = dVb - dVa
    # Retain wet**3 = (wet from u_before/u_after)**2 * (outer wet) so both
    # fractional masks and d(loss)/d(wet) match the explicit 3-D formula.
    return 0.5 * J * (
        du_diff * (2.0 * ref_Hu + ref_H * (dUb + dUa))
        + dv_diff * (2.0 * ref_Hv + ref_H * (dVb + dVa))
    ) * (wet * wet * wet)


def divergence_damping_ke_loss(
    core, state, out, grid, z_coord, config, *, _pre=None,
):
    """Signed column KE removed by this substep's applied divergence
    damping [m^3/s^2 per rho_0], in the ocean's grid-aligned 3-D norm.

    Compare the returned winds to the same winds minus the shared core's
    actual damping increment, at IDENTICAL resulting thickness. Thus no
    pressure work, mass transport or potential-energy change enters this
    sink. Positive loss heats the column; local KE gains cool it. Both
    sides use the same c2l, coast mask, angle and retained baroclinic shear
    as the ocean update, including non-orthonormal grid-angle factors.
    """
    if _pre is None:
        _, _, ue, vn, ca, sa, wet, _, H, ref_H, ref_Hu, ref_Hv = (
            _depth_mean_with_ref(state, grid, z_coord, config, core))
        _pre = (ue, vn, ca, sa, wet, H, ref_H, ref_Hu, ref_Hv)
    return _divergence_damping_ke_loss_pre(core, out, z_coord, config, _pre)


def _rematerialised_step(ctx, states, dt, *, d_ext, sw_cfg, entry_ascalar,
                         beta=0.0, beta_d=0.0, pg_prev=None, boundary=None,
                         damping_energy, dry_refill_plan=None):
    """``full_acoustic_step_sixface`` under ``jax.checkpoint``: the forward
    values are the step's own; reverse mode stores only each substep's
    inputs and recomputes the rest, so a gradient through the 30-60
    acoustic substeps of an ocean step fits in memory.  The static
    (Python-branching) arguments are bound outside the checkpoint.
    ``batched=True``: the six faces run as one ``vmap``, so a compiled
    gradient carries one copy of each FV3 kernel, not six (six copies
    exhausted the process's memory mappings after a few compiles)."""
    from legoesm.core.fv3_duo_stepper import full_acoustic_step_sixface

    def f(st, pg, bnd, dt_, plan):
        out = full_acoustic_step_sixface(
            ctx, st, dt_, d_ext=d_ext, sw_cfg=sw_cfg,
            entry_ascalar=entry_ascalar, beta=beta, beta_d=beta_d,
            pg_prev=pg, boundary=bnd, batched=True,
            return_divergence_damping=True, return_mass_flux=True,
            unit_pt=True, dry_refill_plan=plan)
        out["damping_heat"] = st["damping_heat"] + damping_energy(out) / c_sw
        out["mfx"], out["mfy"] = st["mfx"] + out["mfx"], st["mfy"] + out["mfy"]
        del out["divg_du"], out["divg_dv"]
        return out
    return jax.checkpoint(f)(states, pg_prev, boundary, dt, dry_refill_plan)


def barotropic_substeps_fv3duo(state, dt, n_substeps: int, grid, z_coord,
                               config, core: DuoBarotropicCore,
                               return_transport: bool = False):
    """One ocean step's barotropic mode: ``n_substeps`` FV3 duo acoustic
    substeps of ``dt / n_substeps`` (``advance_duo_outer_step``'s cadence:
    the duo ``n_split`` IS the ocean's barotropic substep count).

    ``state`` already carries the slow (baroclinic) momentum/tracer update.
    Returns ``state`` with ``eta`` (= duo ``delp/g - H``) and the 3-D
    velocity's depth mean replaced by the duo's ``c2l(D1)`` (baroclinic
    shear kept), and the round trip's kinetic-energy loss
    (:func:`round_trip_ke_loss`, RULE 0 sink) added to ``heat_residual``
    as column heat [K m] (``T`` itself is untouched here).

    Each substep also returns its applied divergence-damping increment.
    Its signed KE loss in the ocean's own 3-D norm is accumulated into the
    same heat residual, without changing the damping or enabling FV3's
    heat_source calculation in d_sw6.
    This replaces the formerly unrouted 0.84 %/step loss on the C12
    dt=0 coastal fixture. At nonzero dt the comparison holds thickness
    fixed and isolates damping from pressure work and transport.

    ``return_transport`` (STATIC) also returns ``(vol_x, vol_y)``: the
    volume [m^3] the duo moved through each face of the ocean grid over
    the step, whose divergence is its thickness change to round-off.
    """
    from legoesm.core.fv3_duo_stepper import (
        advance_duo_outer_step, build_dry_refill_plan,
    )

    f64 = jnp.float64
    g = jnp.asarray(config.g, f64)
    H = jnp.asarray(state.H_bathy.data, f64)
    u = jnp.asarray(state.u.data, f64)
    v = jnp.asarray(state.v.data, f64)
    min_col = jnp.asarray(config.min_water_column_m, f64)
    U, V, ue, vn, ca, sa, wet, col, _, ref_H, ref_Hu, ref_Hv = (
        _depth_mean_with_ref(state, grid, z_coord, config, core))
    eta = jnp.asarray(state.eta.data, f64) * wet

    # Dry cells: depth and surface are the wet side's, extended by
    # zero-gradient fills (fill_land_cells, 4 passes -- deeper than any duo
    # stencil reaches: PPM 2 cells, a2b corners 2 cells), so neither the
    # PPM transport nor the corner pressure-gradient stencils of the duo
    # depend on dry bathymetry, and the wall has no normal surface
    # gradient.  Dry cells further inland keep max(H, h_min) at eta = 0.
    # Dry depth never enters the wet volume (every face of a dry cell is
    # closed), and is re-set from the wet side every ocean step.
    filled3 = fill_land_cells(jnp.stack([H, eta, wet], axis=-1), wet, grid, n_passes=4)
    H_fill, eta_fill, near_f = filled3[..., 0], filled3[..., 1], filled3[..., 2]
    near = near_f > 0.5
    H_dry = jnp.where(near, H_fill, jnp.maximum(H, min_col))
    eta_dry = jnp.where(near, eta_fill, 0.0)
    h_col = jnp.where(wet > 0.0, H + eta, H_dry + eta_dry)
    hs = -g * jnp.where(wet > 0.0, H, H_dry)
    wet6 = core.lego_to_duo(wet)
    bnd = core.boundary(wet6, core.lego_to_duo(hs))

    u0, v0 = core.lift(ue, vn)
    u0 = u0 * bnd.dmask_u
    v0 = v0 * bnd.dmask_v
    delp0 = core.pad(g * core.lego_to_duo(h_col))
    states = {"delp": delp0, "pt": jnp.ones_like(delp0), "u": u0, "v": v0,
              "damping_heat": jnp.zeros_like(wet),
              "mfx": jnp.zeros((6, core.n + 1, core.n), f64),
              "mfy": jnp.zeros((6, core.n, core.n + 1), f64)}
    _pre_damp = (ue, vn, ca, sa, wet, H, ref_H, ref_Hu, ref_Hv)
    _refill_plan = build_dry_refill_plan(bnd.wet6, core.tab)
    step = partial(
        _rematerialised_step,
        damping_energy=lambda out: (
            divergence_damping_ke_loss(
                core, state, out, grid, z_coord, config, _pre=_pre_damp)),
        dry_refill_plan=_refill_plan,
    )

    out = advance_duo_outer_step(
        core.ctx, states, dt, int(n_substeps), d_ext=core.d_ext,
        sw_cfg=core.sw_cfg, step_fn=step,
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

    # RULE 0 sink: the round trip's KE loss (measured on the thickness the
    # depth mean was taken with) becomes column heat [K m] in heat_residual
    loss = round_trip_ke_loss(core, col, U, V, ue, vn, u0, v0, ca, sa, wet)
    q0 = (jnp.zeros_like(loss) if state.heat_residual is None
          else jnp.asarray(state.heat_residual.data, f64))
    q_new = q0 + loss / jnp.asarray(c_sw, f64) + out["damping_heat"]
    res = (Field(data=q_new, name="heat_residual",
                 dims=state.eta.dims, units="K m")
           if state.heat_residual is None
           else state.heat_residual.replace(data=q_new))
    _M = "barotropic_solver"
    state_new = state._replace(
        eta=state.eta.replace(data=cast(eta_new, _M, "storage")),
        heat_residual=res,
        u=state.u.replace(data=cast(u_new, _M, "storage")),
        v=state.v.replace(data=cast(v_new, _M, "storage")),
    )
    if not return_transport:
        return state_new
    vx, vy = core.faces_to_lego(out["mfx"] / g, out["mfy"] / g)
    return state_new, (vx, vy)
