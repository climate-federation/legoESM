"""Depth-limited face walls on the lat-lon C-grid (grid.face_nlev_u/v).

A 1-degree face between two wet cells can still be blocked below a sub-grid
sill; the walls AND an open-level count into every face mask and face thickness.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.grids.latlon import create_latlon_grid, ensure_geometry  # noqa: E402
from legoesm.ocean.dynamics.latlon_cgrid_operators import (  # noqa: E402
    compute_face_masks, compute_face_masks_3d, face_wall_gates, min_cell_to_uface,
    min_cell_to_vface, walled_face_depth,
)

N_LAT, N_LON, NLEV, K_WALL = 6, 8, 6, 2
V_WALL = (3, slice(1, 3))                  # v-faces between rows 2|3, columns 1-2


def _walls():
    fu = np.full((N_LAT, N_LON + 1), NLEV, int)
    fu[:, [0, 4, N_LON]] = K_WALL          # basins: cells 0-3 and 4-7, walled below level 2
    fu[1, 4] = 0                           # one face closed outright
    fv = np.full((N_LAT + 1, N_LON), NLEV, int)
    fv[V_WALL] = K_WALL                    # a meridional sill
    fv[2, 5] = 0                           # one v-face closed outright
    fv[1, 6] = K_WALL                      # a sill at a polar-filtered latitude
    return fu, fv


def _geom(walls=True):
    g = ensure_geometry(create_latlon_grid(N_LAT, N_LON))
    if not walls:
        return g
    fu, fv = _walls()
    return g._replace(face_nlev_u=jnp.asarray(fu), face_nlev_v=jnp.asarray(fv))


def _setup(walls=True, H_east=3000.0, partial=True):
    """(grid, z_coord, rest state) in 64-bit; two zonal basins when ``walls``."""
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.vertical import create_ocean_z_star, create_partial_cell_coordinate
    from legoesm.runtime.precision import apply_precision
    apply_precision("fp64")      # closures to 1e-9 or better need a 64-bit state (fp32 drifts 2e-7)
    grid = _geom(walls)
    H = np.full((N_LAT, N_LON), 3000.0)
    H[:, 4:] = H_east
    z = create_ocean_z_star(n_levels=NLEV, H_max=3000.0)
    if partial:
        z = create_partial_cell_coordinate(z, jnp.asarray(H))
    s = rest_state_latlon_cgrid_ocean(grid, z, H_max=3000.0, land_lat_threshold=89.0,
                                      H_bathy_override=jnp.asarray(H))
    return grid, z, s


def _basin_tracers():
    """T, S uniform above the wall and uniform within each zonal basin below it."""
    T = np.full((N_LAT, N_LON, NLEV), 15.0)
    T[:, :4, K_WALL:], T[:, 4:, K_WALL:] = 10.0, 3.0
    S = np.full((N_LAT, N_LON, NLEV), 35.0)
    S[:, :4, K_WALL:], S[:, 4:, K_WALL:] = 35.5, 34.5
    return T, S


def _model(grid, z, **flat):
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.state import LatLonCGridOceanConfig
    return LatLonCGridOceanModel(grid, z, LatLonCGridOceanConfig.from_flat(
        barotropic_solver="implicit_cn", implicit_vertical_mixing=True,
        enable_runtime_checks=False, **flat))


def test_mask_builders_honour_walls_and_are_identity_without():
    act = jnp.ones((N_LAT, N_LON, NLEV))
    u0, v0 = (np.asarray(m) for m in compute_face_masks_3d(act, _geom(False)))
    u1, v1 = (np.asarray(m) for m in compute_face_masks_3d(act, _geom()))
    assert float(u1[3, 4, K_WALL - 1]) == 1.0 and float(u1[3, 4, K_WALL]) == 0.0
    assert float(u1[3, 0, K_WALL]) == 0.0 and float(u1[3, N_LON, K_WALL]) == 0.0
    assert float(u1[1, 4, 0]) == 0.0 and float(u1[3, 3, NLEV - 1]) == 1.0
    assert (v1[V_WALL][:, :K_WALL] == 1.0).all() and (v1[V_WALL][:, K_WALL:] == 0.0).all()
    assert (v1[2, 5] == 0.0).all() and float(v1[4, 4, NLEV - 1]) == 1.0
    cut = ~(_walls()[1][..., None] > np.arange(NLEV))
    assert np.array_equal(v1[~cut], v0[~cut]) and (v1[cut] == 0.0).all()
    assert (v0[V_WALL] == 1.0).all()                           # the sill faces join wet cells
    m = jnp.ones((N_LAT, N_LON))
    u2, v2 = compute_face_masks(m, _geom())
    assert float(u2[1, 4]) == 0.0 and float(u2[3, 4]) == 1.0
    assert float(v2[2, 5]) == 0.0 and float(v2[3, 1]) == 1.0
    for k in (0, 1):
        assert np.array_equal(compute_face_masks(m, _geom(False))[k], compute_face_masks(m, None)[k])


def test_face_thickness_and_barotropic_depth():
    h = jnp.asarray(np.random.default_rng(0).uniform(50.0, 500.0, (N_LAT, N_LON, NLEV)))
    g0, g1 = _geom(False), _geom()
    hu0, hu1 = min_cell_to_uface(h, g0), min_cell_to_uface(h, g1)
    assert float(hu1[3, 4, K_WALL]) == 0.0 and float(hu1[3, 4, 0]) == float(hu0[3, 4, 0])
    hv0, hv1 = np.asarray(min_cell_to_vface(h, g0)), np.asarray(min_cell_to_vface(h, g1))
    assert (hv1[V_WALL][:, K_WALL:] == 0.0).all() and (hv1[2, 5] == 0.0).all()
    assert np.array_equal(hv1[V_WALL][:, :K_WALL], hv0[V_WALL][:, :K_WALL])
    assert np.array_equal(hv1[4], hv0[4]) and (hv0[V_WALL] > 0.0).all()
    H_u = jnp.sum(hu0, -1) + 1.0          # stand-ins for a min-of-totals depth
    H_v = jnp.asarray(hv0.sum(-1) + 1.0)
    Hu, Hv = walled_face_depth(H_u, H_v, h, g1, 0.5)
    assert float(Hu[3, 4]) == pytest.approx(float(jnp.sum(hu0[3, 4, :K_WALL])))
    assert float(Hu[3, 2]) == float(H_u[3, 2])
    assert float(Hv[3, 1]) == pytest.approx(float(hv0[3, 1, :K_WALL].sum()))
    assert float(Hv[2, 5]) == 0.5 and float(Hv[4, 4]) == float(H_v[4, 4])
    assert np.array_equal(walled_face_depth(H_u, H_v, h, g0, 0.5)[0], H_u)
    assert np.array_equal(walled_face_depth(H_u, H_v, h, g0, 0.5)[1], H_v)


def _run(walls, n_steps=12):
    grid, z, s = _setup(walls, H_east=2600.0)          # unequal partial bottom cells
    T, _ = _basin_tracers()
    T[3:, 1:3, K_WALL:] += 2.0                         # deep contrast across the v-sill too
    eta = np.zeros((N_LAT, N_LON)); eta[2:4, 1:3] = 0.2   # nonzero SSH / z-star stretch
    s = s._replace(T=s.T.replace(data=jnp.asarray(T)), eta=s.eta.replace(data=jnp.asarray(eta)))
    model = _model(grid, z, A_h=1.0e4)
    area = np.asarray(grid.area_T)
    vol0 = float(np.sum(np.asarray(s.eta.data) * area * np.asarray(s.land_mask.data)))
    deep_u, deep_v = [], []
    for _ in range(n_steps):
        s = model.step(s, 1800.0)
        deep_u.append(float(np.max(np.abs(np.asarray(s.u.data)[:, [0, 4, N_LON], K_WALL:]))))
        deep_v.append(float(np.max(np.abs(np.asarray(s.v.data)[V_WALL][:, K_WALL:]))))
    vol1 = float(np.sum(np.asarray(s.eta.data) * area * np.asarray(s.land_mask.data)))
    return max(deep_u), max(deep_v), vol0, vol1, s


def test_two_basin_deep_wall_blocks_flow_and_conserves_volume():
    deep_u, deep_v, vol0, vol1, s = _run(True)
    assert deep_u == 0.0 and deep_v == 0.0
    assert np.isfinite(np.asarray(s.T.data)).all()
    deep_u_open, deep_v_open, _, _, _ = _run(False)
    assert s.eta.data.dtype == jnp.float64
    assert abs(vol1 - vol0) <= 1e-9 * abs(vol0)
    # the deep contrasts do drive flow through both sills without walls
    assert deep_u_open > 1e-4 and deep_v_open > 1e-4


# ---------------------------------------------------------------- lateral tracer mixing

def _lateral_tendencies(walls, T, S, H_east=3000.0, eta=None, land=None, **flat):
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import _bc_tracer_tendencies
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import compute_layer_thickness
    grid, z, s = _setup(walls, H_east=H_east)
    cfg = LatLonCGridOceanConfig.from_flat(implicit_vertical_mixing=True, **flat)
    eta = s.eta.data if eta is None else jnp.asarray(eta)
    h_k = compute_layer_thickness(eta, s.H_bathy.data, z)
    mask = s.land_mask.data if land is None else s.land_mask.data.at[land].set(0.0)
    dT, dS = _bc_tracer_tendencies(jnp.asarray(T), jnp.asarray(S), cfg, grid, mask,
                                   jnp.ones((N_LAT, N_LON)), z, h_k,
                                   compute_face_masks(mask, grid), 1800.0)
    return np.asarray(dT), np.asarray(dS), np.asarray(grid.area_T)[..., None] * np.asarray(h_k)


@pytest.mark.parametrize("coef", [dict(K_h=1.0e3), dict(K_bih=1.0e13),
                                  dict(K_h=1.0e3, K_bih=1.0e13)])
def test_lateral_tracer_diffusion_does_not_cross_walls(coef):
    """Budget: heat and salt.  Laplacian / biharmonic tracer fluxes are zero through a
    closed face level, so a basin-uniform deep tracer does not relax toward the
    neighbour basin.  Global closure is the next test."""
    T, S = _basin_tracers()
    dT, dS, area = _lateral_tendencies(True, T, S, **coef)
    dT0, dS0, _ = _lateral_tendencies(False, T, S, **coef)
    assert np.abs(dT0[:, [3, 4], K_WALL:]).max() > 0.0         # open sill: the basins do mix
    assert np.abs(dS0[:, [3, 4], K_WALL:]).max() > 0.0
    assert np.abs(dT).max() == 0.0 and np.abs(dS).max() == 0.0
    if "K_bih" not in coef:
        # a meridional deep step is held by the v-sill, and mixes where there is none
        # (Laplacian only: the biharmonic reaches these cells through their open neighbours)
        T2, S2 = np.full_like(T, 15.0), np.full_like(S, 35.0)
        T2[3:, :, K_WALL:], S2[3:, :, K_WALL:] = 9.0, 34.0
        dT, dS, _ = _lateral_tendencies(True, T2, S2, **coef)
        assert np.abs(dT[2:4, 1:3, K_WALL:]).max() == 0.0
        assert np.abs(dS[2:4, 1:3, K_WALL:]).max() == 0.0
        assert np.abs(dT[2:4, 6, K_WALL:]).max() > 0.0


@pytest.mark.parametrize("walls", [True, False])
@pytest.mark.parametrize("coef", [dict(K_h=1.0e3), dict(K_bih=1.0e13),
                                  dict(K_h=1.0e3, K_bih=1.0e13)])
def test_lateral_tracer_diffusion_conserves_heat_and_salt(coef, walls):
    """Budget: sum(area * h * dT/dt) = 0 and the same for S (in - out - d(storage) = 0),
    with unequal partial bottom cells, a tilted sea surface, a land cell and random tracers.
    Bound: 1e-12 of the gross sum(area * h * |tendency|)."""
    rng = np.random.default_rng(0)
    T = 10.0 + rng.standard_normal((N_LAT, N_LON, NLEV))
    S = 35.0 + 0.5 * rng.standard_normal((N_LAT, N_LON, NLEV))
    eta = 0.5 * rng.standard_normal((N_LAT, N_LON))
    land = (2, 6)                    # a land cell whose column is still level-active
    T[land], S[land] = 0.0, 0.0
    dT, dS, vol = _lateral_tendencies(walls, T, S, H_east=2600.0, eta=eta, land=land, **coef)
    assert np.abs(dT[land]).max() == 0.0 and np.abs(dS[land]).max() == 0.0
    vol[land] = 0.0
    for d in (dT, dS):
        gross = np.sum(vol * np.abs(d))
        assert gross > 0.0
        assert abs(np.sum(vol * d)) <= 1e-12 * gross


def _gm(walls, T, S, cfg=None):
    from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        gm_redi_tracer_tendency_latlon)
    from legoesm.ocean.vertical import compute_layer_thickness
    grid, z, s = _setup(walls)
    dT, dS = gm_redi_tracer_tendency_latlon(
        jnp.asarray(T), jnp.asarray(S), s.eta.data, s.H_bathy.data, grid, z,
        cfg or GMRediConfig(), mask=s.land_mask.data, u_mask=s.u_mask.data,
        v_mask=s.v_mask.data)
    h = np.asarray(compute_layer_thickness(s.eta.data, s.H_bathy.data, z))
    return np.asarray(dT), np.asarray(dS), h * np.asarray(grid.area_T)[..., None]


def test_gm_redi_triads_do_not_cross_walls():
    """Budget: heat and salt.  The production triad GM/Redi (partial-cell coordinate)
    carries nothing through a closed face level and stays in flux form."""
    T, S = _basin_tracers()
    dT, dS, _ = _gm(True, T, S)
    dT0, dS0, _ = _gm(False, T, S)
    assert np.abs(dT0[:, [3, 4], K_WALL:]).max() > 0.0         # open sill: the basins do mix
    assert np.abs(dT).max() == 0.0 and np.abs(dS).max() == 0.0
    rng = np.random.default_rng(2)
    T3 = T + rng.normal(0, 0.3, T.shape) - 0.5 * np.arange(NLEV)   # stratified, sloping
    S3 = S + rng.normal(0, 0.05, S.shape)
    dT, dS, w = _gm(True, T3, S3)
    for d in (dT, dS):
        assert np.abs(d).max() > 0.0
        assert abs((d * w).sum()) <= 1e-10 * np.abs(d * w).sum()


@pytest.mark.parametrize("scheme", ["centered", "nemo_iso_lap"])
def test_walls_refuse_gm_redi_schemes_that_ignore_them(scheme):
    from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
    grid, z, _ = _setup()
    with pytest.raises(ValueError, match="slope_scheme"):
        _model(grid, z, gm_redi=GMRediConfig(slope_scheme=scheme))
    _model(grid, z, gm_redi=GMRediConfig())                    # triads: accepted
    if scheme == "centered":
        grid0, z0, _ = _setup(False)
        _model(grid0, z0, gm_redi=GMRediConfig(slope_scheme=scheme))   # no walls: unaffected


# ---------------------------------------------------------------- momentum

def _open_velocity(s, grid, seed):
    """Random u, v on open face levels, zero on closed ones."""
    rng = np.random.default_rng(seed)
    gu, gv = (np.asarray(g) for g in face_wall_gates(grid, NLEV, jnp.float64))
    u = rng.normal(0, 0.1, (N_LAT, N_LON + 1, NLEV))
    u[:, -1] = u[:, 0]
    u = u * gu * np.asarray(s.u_mask.data)[..., None]
    v = rng.normal(0, 0.1, (N_LAT + 1, N_LON, NLEV)) * gv * np.asarray(s.v_mask.data)[..., None]
    return u, v, gu, gv


def test_vertical_friction_keeps_open_column_momentum():
    """Budget: momentum.  With no drag and no stress the implicit vertical friction only
    redistributes momentum among a face's OPEN levels (sum_k dz_k u_k unchanged)."""
    grid, z, s = _setup()
    u, v, gu, gv = _open_velocity(s, grid, 3)
    s = s._replace(u=s.u.replace(data=jnp.asarray(u)), v=s.v.replace(data=jnp.asarray(v)))
    n = _model(grid, z, A_v=1.0e-2)._apply_implicit_vertical_mixing(
        s, 1800.0, None, do_tracers=False)
    dz = np.asarray(z.dz_ref)
    for old, new, g in ((u, np.asarray(n.u.data), gu), (v, np.asarray(n.v.data), gv)):
        assert np.abs(new - old).max() > 1e-6
        assert np.abs(new * (1 - g)).max() == 0.0
        assert np.abs(((new - old) * dz).sum(-1)).max() <= 1e-12 * (np.abs(old) * dz).sum(-1).max()


def test_walls_refuse_a_pure_zstar_coordinate():
    grid, z, _ = _setup(partial=False)
    with pytest.raises(ValueError, match="partial-cell"):
        _model(grid, z)
    grid0, z0, _ = _setup(False, partial=False)
    _model(grid0, z0)                                          # no walls: unaffected


def test_polar_filter_keeps_open_face_momentum_and_closed_levels_at_rest():
    """Budget: momentum.  At a filtered latitude the zonal sum of velocity over each
    level's OPEN faces is unchanged, and closed levels stay exactly zero."""
    grid, z, s = _setup()
    u, v, gu, gv = _open_velocity(s, grid, 4)
    s = s._replace(u=s.u.replace(data=jnp.asarray(u)), v=s.v.replace(data=jnp.asarray(v)))
    model = _model(grid, z, use_polar_filter=True, polar_filter_cutoff_lat_deg=50.0)
    n = model._apply_polar_filter(s, 7200.0)
    un, vn = np.asarray(n.u.data), np.asarray(n.v.data)
    for old, new, g, rows in ((u[:, :-1], un[:, :-1], gu[:, :-1], [0, N_LAT - 1]),
                              (v, vn, gv, [1, N_LAT - 1])):
        assert np.abs(new - old)[rows].max() > 1e-6            # the filter does act there
        assert np.abs(new * (1 - g)).max() == 0.0
        assert np.abs((new - old).sum(1)).max() <= 1e-12 * np.abs(old).sum(1).max()


def test_bottom_drag_acts_on_the_last_open_level_of_a_walled_face():
    """Budget: momentum.  Bottom-level drag needs water: below a wall there is none."""
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import _bc_bottom_drag
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import compute_layer_thickness
    grid, z, s = _setup()
    h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z)
    u, v = jnp.full((N_LAT, N_LON + 1, NLEV), 0.1), jnp.full((N_LAT + 1, N_LON, NLEV), 0.1)
    cfg = LatLonCGridOceanConfig.from_flat(bottom_drag_r=1.0e-3)
    _, _, du, dv = _bc_bottom_drag(jnp.zeros_like(u), jnp.zeros_like(v), u, v,
                                   min_cell_to_uface(h, grid), min_cell_to_vface(h, grid),
                                   jnp.ones((N_LAT, N_LON)), z, cfg, grid, h_k=h, dt=1800.0)
    for d in (np.asarray(du)[3, 4], np.asarray(dv)[3, 1]):       # walled below level K_WALL
        assert d[K_WALL - 1] < 0.0 and np.abs(np.delete(d, K_WALL - 1)).max() == 0.0
    assert np.asarray(du)[3, 2, NLEV - 1] < 0.0                  # open face: at the sea floor


# ---------------------------------------------------------------- whole step, per basin

_HALVES = (slice(0, 4), slice(4, 8))
_K_NARROW = 2.0e8        # [m2/s] so large that the rows at 75 degrees mix implicitly


def _separated(walls):
    """Two basins (columns 0-3 and 4-7) with unequal depth, walled off at every level."""
    grid, z, s = _setup(False, H_east=2600.0)
    if walls:
        fu = np.full((N_LAT, N_LON + 1), NLEV, int)
        fu[:, [0, 4, N_LON]] = 0
        grid = grid._replace(face_nlev_u=jnp.asarray(fu),
                             face_nlev_v=jnp.full((N_LAT + 1, N_LON), NLEV))
        um, vm = compute_face_masks(s.land_mask.data, grid)
        s = s._replace(u_mask=s.u_mask.replace(data=um.astype(s.u_mask.data.dtype)),
                       v_mask=s.v_mask.replace(data=vm.astype(s.v_mask.data.dtype)))
    T, S = _basin_tracers()
    rng = np.random.default_rng(5)
    T = T - 0.5 * np.arange(NLEV) + 0.2 * rng.standard_normal(T.shape)
    S = S + 0.02 * np.arange(NLEV) + 0.02 * rng.standard_normal(S.shape)
    eta = np.zeros((N_LAT, N_LON)); eta[2:4, 1:3] = 0.2
    return grid, z, s._replace(T=s.T.replace(data=jnp.asarray(T)), S=s.S.replace(data=jnp.asarray(S)),
                               eta=s.eta.replace(data=jnp.asarray(eta)))


def _contents(grid, z, s):
    """(volume, heat, salt) of each basin, and the gross content of each."""
    from legoesm.ocean.vertical import compute_layer_thickness
    w = np.asarray(compute_layer_thickness(s.eta.data, s.H_bathy.data, z)
                   * s.land_mask.data[..., None] * z.is_active) * np.asarray(grid.area_T)[..., None]
    q = [w, w * np.asarray(s.T.data), w * np.asarray(s.S.data)]
    return np.array([[a[:, half].sum() for a in q] for half in _HALVES])


@pytest.mark.parametrize("walls", [True, False])
def test_step_keeps_volume_heat_and_salt_of_each_walled_basin(walls):
    """Budget: volume, heat and salt of EACH basin, in - out - d(storage) = 0 with nothing
    entering.  Whole step with everything that moves tracer sideways: advection, K_h (explicit
    rows and implicit narrow rows), triad GM/Redi with its implicit vertical part, polar filter."""
    from legoesm.ocean.dynamics.narrow_row_mixing import explicit_row_weight
    from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
    grid, z, s = _separated(walls)
    model = _model(grid, z, A_h=1.0e4, K_h=_K_NARROW, use_conservation_fixer=False,
                   use_polar_filter=True, polar_filter_cutoff_lat_deg=50.0,
                   gm_redi=GMRediConfig(implicit_K33=True))
    row = np.asarray(explicit_row_weight(model.config, grid, 1800.0))
    assert row[0] == 0.0 and row[N_LAT // 2] == 1.0              # both kinds of row are exercised
    c0 = _contents(grid, z, s)
    for _ in range(4):
        s = model.step(s, 1800.0)
    c1 = _contents(grid, z, s)
    rel = np.abs(c1 - c0) / np.abs(c0)
    print("BASIN_RESIDUAL", walls, rel.tolist())
    assert np.isfinite(rel).all() and np.abs(np.asarray(s.u.data)).max() > 1e-4
    np.testing.assert_allclose(c1.sum(0), c0.sum(0), rtol=1e-11)
    if walls:
        assert rel.max() < 1e-11
    else:
        assert rel[:, 1:].min() > 1e-7                           # open: the basins do exchange


@pytest.mark.parametrize("name", ["T", "S"])
def test_narrow_row_mixing_does_not_cross_walls(name):
    """The implicit zonal mixing of the polar rows, below a wall that is open above."""
    out = {}
    for walls in (True, False):
        grid, z, s = _setup(walls)
        T, S = _basin_tracers()
        s = s._replace(T=s.T.replace(data=jnp.asarray(T)), S=s.S.replace(data=jnp.asarray(S)))
        n = _model(grid, z, K_h=_K_NARROW, use_polar_filter=True)._mix_tracers_in_narrow_rows(s, 1800.0)
        out[walls] = np.abs(np.asarray(getattr(n, name).data) - np.asarray(getattr(s, name).data))
    assert out[False][0, :, K_WALL:].max() > 1e-3
    assert out[True].max() <= 1e-12


def test_smagorinsky_friction_does_not_cross_walls():
    """Water moving along a wall does not drag the resting water behind it."""
    dv = {}
    for walls in (True, False):
        grid, z, s = _setup(walls)
        v = np.zeros((N_LAT + 1, N_LON, NLEV)); v[1:-1, :4, K_WALL:] = 0.3
        s = s._replace(v=s.v.replace(data=jnp.asarray(v)))
        on, off = (_model(grid, z, C_smag_lap=c).tendencies(s, dt=1800.0).dv_dt.data for c in (0.15, 0.0))
        dv[walls] = np.abs(np.asarray(on - off))[1:-1, 4:, K_WALL:]
    assert dv[False].max() > 1e-9
    assert dv[True].max() == 0.0


def test_variable_friction_beside_walls_only_removes_energy():
    """sum(u tend_u) + sum(v tend_v) = -sum(A D_T^2) - sum(A D_S^2) for a viscosity that varies in
    space, with the shear closed at the walls."""
    from legoesm.ocean.dynamics.latlon_cgrid_operators import strain_rate_cgrid, viscous_tendency_cgrid
    from tests.test_smagorinsky_biharmonic_comprehensive import compute_dual_areas, vertex_area_1d
    grid = _geom()
    um, vm = (np.asarray(m) for m in compute_face_masks_3d(jnp.ones((N_LAT, N_LON, NLEV), bool), grid))
    rng = np.random.default_rng(8)
    u, v = rng.normal(0.0, 0.3, um.shape), rng.normal(0.0, 0.3, vm.shape)
    u[:, -1] = u[:, 0]
    u, v = jnp.asarray(u * um), jnp.asarray(v * vm)
    A_h, A_q = 1e4 * rng.random((N_LAT, N_LON, NLEV)), 1e4 * rng.random((N_LAT + 1, N_LON + 1, NLEV))
    A_q[:, -1] = A_q[:, 0]
    D_T, D_S = strain_rate_cgrid(u, v, grid)
    tu, tv = viscous_tendency_cgrid(u, v, grid, jnp.asarray(A_h), jnp.asarray(A_q))
    au, av = compute_dual_areas(grid)
    work = (jnp.sum((u * tu)[:, :-1] * au[:, None, None]) + jnp.sum(v * tv * av[:, None, None]))
    loss = (jnp.sum(A_h * D_T ** 2 * grid.area.reshape(N_LAT, -1)[..., None])
            + jnp.sum((A_q * D_S ** 2)[:, :-1] * vertex_area_1d(grid)[:, None, None]))
    assert float(loss) > 0.0
    np.testing.assert_allclose(float(work), -float(loss), rtol=1e-6)     # grid areas are fp32
    assert float(jnp.abs(D_S[:, 4, K_WALL:]).max()) == 0.0 < float(jnp.abs(D_S[1:-1, 2, :K_WALL]).max())


@pytest.mark.parametrize("form", ({}, dict(momentum_advection="flux_form", ke_gradient_scheme="centered")))
def test_momentum_does_not_see_the_basin_behind_a_full_wall(form):
    """With OceanBench's momentum options (or the flux form) and frictions the tendency of the western basin is bit
    for bit the same whatever the current, density and sea level of the eastern basin."""
    from scripts.run.train_ocean_wb_physics import EQ_VISC_TRAIN, MOMENTUM_TRAIN
    grid, z, s = _separated(True)
    rng = np.random.default_rng(6)
    a = {n: np.asarray(getattr(s, n).data).copy() for n in ("u", "v", "T", "S", "eta")}
    a["u"] = rng.normal(0.0, 0.3, a["u"].shape) * np.asarray(s.u_mask.data)[..., None]
    a["v"] = rng.normal(0.0, 0.3, a["v"].shape) * np.asarray(s.v_mask.data)[..., None]
    b = {n: x.copy() for n, x in a.items()}
    b["u"][:, 5:8] *= -2.0
    for n in ("v", "T", "S", "eta"):
        b[n][:, 4:] = -2.0 * b[n][:, 4:] if n == "v" else b[n][:, 4:] + 0.1 * rng.normal(size=b[n][:, 4:].shape)
    model = _model(grid, z, A_h=2e4, B_h=1e15, C_smag_lap=0.08, **{**MOMENTUM_TRAIN, **form}, **EQ_VISC_TRAIN)
    ta, tb = (model.tendencies(s._replace(**{n: getattr(s, n).replace(data=jnp.asarray(x)) for n, x in q.items()}),
                               dt=600.0) for q in (a, b))
    for n, west, east in (("du_dt", slice(1, 4), slice(5, 8)), ("dv_dt", slice(0, 4), slice(4, 8))):
        x, y = (np.asarray(getattr(t, n).data) for t in (ta, tb))
        np.testing.assert_array_equal(x[:, west], y[:, west], err_msg=n)
        assert np.abs(x[:, east] - y[:, east]).max() > 1e-9


def test_depth_mean_friction_does_not_cross_a_full_wall():
    """The biharmonic friction on the depth-mean current: water moving along a wall closed at
    every level does not drag the resting water behind it."""
    grid, z, s = _separated(True)
    v = np.zeros((N_LAT + 1, N_LON, NLEV)); v[1:-1, :4] = 0.3
    s = s._replace(v=s.v.replace(data=jnp.asarray(v) * s.v_mask.data[..., None]))
    on, off = (np.asarray(_model(grid, z, B_h_barotropic=b).step(s, 1800.0).v.data) for b in (1e20, 0.0))
    d = np.abs(on - off).max(axis=(0, 2))
    assert d[:4].max() > 1e-6
    assert d[4:].max() < 1e-13


@pytest.mark.parametrize("flat", [dict(C_smag=0.06), dict(C_leith=1.0), dict(lateral_side_bc="no_slip"),
                                  dict(A_h_merid=1.0e3), dict(A_h=1.0e4, lateral_viscosity_mask_levels="surface"),
                                  dict(lateral_viscosity_operator="flux_divergence",
                                       lateral_viscosity_mask_levels="surface")])
def test_walls_refuse_friction_that_ignores_them(flat):
    grid, z, _ = _setup()
    with pytest.raises(ValueError, match="lateral friction"):
        _model(grid, z, **flat)


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_tvd_faces_do_not_see_water_behind_a_wall(sign):
    """The value carried through an open face does not change with the water behind a closed
    one, for flow in either direction; behind an open face it does."""
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import tvd_to_u_points, tvd_to_v_points
    f = np.random.default_rng(3).normal(10.0, 1.0, (N_LAT, N_LON, NLEV))
    j, i = np.meshgrid(np.arange(N_LAT), np.arange(N_LON), indexing="ij")
    f += (0.8 * j + 3.0 * np.minimum(i, N_LON - i))[..., None]         # slopes the limiter keeps
    seen = {}
    for axis in (0, 1):
        n = (N_LAT, N_LON)[axis]
        for c in range(2, n - 2):                                      # disturb one row of cells ...
            g = f.copy(); g[(slice(None),) * axis + (c,)] += 0.7
            shape = (N_LAT + (axis == 0), N_LON + (axis == 1), NLEV)
            o = np.ones(shape); o[(slice(None),) * axis + ([c, c + 1],)] = 0.0   # ... behind two walls
            for gates in (None, jnp.asarray(o)):
                mf = jnp.full(shape, sign)
                go = lambda q: np.asarray(tvd_to_v_points(jnp.asarray(q), mf, open_faces=gates) if axis == 0
                                          else tvd_to_u_points(jnp.asarray(q), mf, open_faces=gates))
                d = np.abs(go(g) - go(f)) * o                          # open faces only
                seen[axis, gates is None] = max(seen.get((axis, gates is None), 0.0), d.max())
    assert seen[0, False] == seen[1, False] == 0.0 and min(seen[0, True], seen[1, True]) > 1e-3


@pytest.mark.parametrize("sign", (1.0, -1.0))
@pytest.mark.parametrize("pair", (False, True))
def test_advection_in_the_model_does_not_see_water_behind_a_wall(pair, sign, monkeypatch):
    """The same for the model's flux divergence of one tracer and of a tracer pair."""
    from legoesm.ocean.dynamics.latlon_cgrid_operators import face_wall_gates
    from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as M
    monkeypatch.setenv("LEGOESM_TRACER_PAIR", "1")      # the stacked T/S reconstruction
    grid = _geom()
    gu, gv = face_wall_gates(grid, NLEV, jnp.float64)
    h, w = jnp.full((N_LAT, N_LON, NLEV), 500.0), jnp.zeros((N_LAT, N_LON, NLEV + 1))
    args = ("tvd", sign * 50.0 * gu, sign * 50.0 * gv, w, h, 500.0 * gu, 500.0 * gv, grid, 600.0)

    def div(T):
        T = jnp.asarray(T)
        if not pair:
            return np.asarray(M._compute_advection_flux_div(T, *args)[0])
        (a, _), (b, _) = M.compute_advection_flux_div_pair(T, 2.0 * T, *args)
        return np.concatenate([a, b], axis=-1)
    # slopes that keep their sign across every wall, else the limiter is zero there anyway
    ramp = np.add.outer(2.0 * np.arange(N_LAT), [0.0, 2.0, 4.0, 6.0, 8.0, 4.7, 1.3, -2.0])
    T = np.random.default_rng(4).normal(10.0, 0.2, (N_LAT, N_LON, NLEV)) + ramp[..., None]
    east, north, south = T.copy(), T.copy(), T.copy()
    east[:, 4:, K_WALL:] += 0.7                     # the other zonal basin
    north[3, 1, K_WALL:] += 0.7                     # the cell north of the meridional sill
    south[2, 1, K_WALL:] += 0.7                     # and the one south of it
    deep = np.tile(np.arange(NLEV) >= K_WALL, 1 + pair)
    np.testing.assert_array_equal(div(east)[:, :4, deep], div(T)[:, :4, deep])
    np.testing.assert_array_equal(div(north)[1:3, 1][:, deep], div(T)[1:3, 1][:, deep])
    np.testing.assert_array_equal(div(south)[3:5, 1][:, deep], div(T)[3:5, 1][:, deep])
    assert all(np.abs(div(q) - div(T)).max() > 0 for q in (east, north, south))


@pytest.mark.parametrize("scheme", ("ppm", "dst3", "weno5"))
def test_walls_refuse_wide_tracer_stencils(scheme):
    grid, z, _ = _setup()
    with pytest.raises(ValueError, match="tracer_advection"):
        _model(grid, z, tracer_advection=scheme)


@pytest.mark.parametrize("scheme", ("weno5", "weno7", "weno9"))
def test_walls_refuse_wide_momentum_stencils(scheme):
    grid, z, _ = _setup()
    with pytest.raises(ValueError, match="momentum_advection"):
        _model(grid, z, momentum_advection=scheme)


def test_walls_refuse_step_entry_tke_shear():
    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    ph = OceanPhysicsConfig()
    vm = ph.vertical_mixing
    ph = ph._replace(lateral_mixing=ph.lateral_mixing._replace(scheme="none"),
                     vertical_mixing=vm._replace(scheme="tke", tke=vm.tke._replace(
        tke_shear_evaluation_stage="nemo_face_native_now2")))
    grid, z, _ = _setup()
    with pytest.raises(ValueError, match="step-entry TKE shear"):
        _model(grid, z, physics=ph)


# ---------------------------------------------------------------- configuration

def test_walls_refuse_a_folded_or_meridionally_periodic_grid():
    grid, z, _ = _setup()
    with pytest.raises(ValueError, match="walls are not wired into the north fold"):
        _model(grid._replace(fold=grid.fold._replace(is_active=True)), z)
    with pytest.raises(ValueError, match="meridionally periodic seam"):
        _model(grid, z, meridionally_periodic=True)


def test_half_configured_walls_are_refused():
    grid, z, _ = _setup()
    for half in (grid._replace(face_nlev_v=None), grid._replace(face_nlev_u=None)):
        with pytest.raises(ValueError, match="face_nlev_u and face_nlev_v"):
            _model(half, z)


@pytest.mark.parametrize("which", ("face_nlev_u", "face_nlev_v"))
def test_sharded_geometry_refuses_either_wall_array(which):
    """Walls are single-device only: band slicing/widening refuse a geometry carrying
    either per-face count array (each is checked first, before any layout use)."""
    from legoesm.grids.halo_latlon import widen_cgrid_geometry_band
    from legoesm.parallel.latlon_mpi import slice_cgrid_geometry_to_band
    g = _geom()._replace(**{("face_nlev_v" if which == "face_nlev_u" else "face_nlev_u"): None})
    for fn in (lambda: widen_cgrid_geometry_band(g, 1),
               lambda: slice_cgrid_geometry_to_band(g, None)):
        with pytest.raises(NotImplementedError, match="single-device"):
            fn()
