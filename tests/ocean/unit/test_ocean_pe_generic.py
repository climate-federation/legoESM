"""Shared ocean baroclinic core: live-oracle regression, budgets, AD and jit.

The oracle is each model's original tendency code (the lanes the shared core
does not serve still run it) at the same state and config.  The per-grid momentum block (PV flux, advection, viscosity) is the
model's own code in both, so the oracle tests the unified terms: continuity
and w, -grad(KE + p'/rho_0), drag, explicit vertical mixing, tracer diffusion
and the sponge.  Tolerances (fp64, voted): oracle tendencies 1e-13 relative to the
field's max (exact when the reference field is zero); jit vs eager 1e-12 (XLA
fusion reorders sums; measured 1.1e-13 lat-lon, 3.7e-13 MPAS); budgets 1e-13
relative to the gross sum of the budget's terms.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.dynamics import ocean_pe_generic as gen
from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as ll
from legoesm.ocean.dynamics import ocean_pe_mpas as mp
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.sponge import SpongeForcing
from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.vertical import create_ocean_z_star, create_partial_cell_coordinate

TEND_RTOL = 1e-13
JIT_RTOL = 1e-12
NO_LATERAL = dict(K_h=0.0, K_bih=0.0)
BUDGET_RTOL = 1e-13
DT = 300.0
LL_ALL_ON = dict(K_h=1.0e3, K_bih=1.0e13, implicit_vertical_mixing=False, A_v=1.0e-2,
                 K_v=1.0e-3, bottom_drag_r=1.0e-3)
MPAS_ALL_ON = dict(A_h=1.0e3, K_h=1.0e3, K_bih=1.0e13, implicit_vertical_mixing=False,
                   A_v=1.0e-2, K_v=1.0e-3, bottom_drag_r=1.0e-3)


@pytest.fixture(scope="module", autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    saved = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(saved)
    jax.config.update("jax_enable_x64", prev)


@pytest.fixture(scope="module")
def z_coord(_x64):
    return create_ocean_z_star(n_levels=5, H_max=4000.0, dz_surface=50.0, dz_deep=1500.0)


@pytest.fixture(scope="module")
def grid(_x64):
    return create_latlon_grid(n_lat=12, n_lon=24)


@pytest.fixture(scope="module")
def mesh(_x64):
    return create_voronoi_mesh(subdivision_level=2)


def _latlon_state(grid, z_coord):
    s = rest_state_latlon_cgrid_ocean(grid, z_coord, H_max=4000.0, land_lat_threshold=60.0)
    rng = np.random.default_rng(1)
    um, vm, m = s.u_mask.data[..., None], s.v_mask.data[..., None], s.land_mask.data
    nl = s.T.data.shape[-1]
    u = 0.3 * rng.standard_normal(s.u.data.shape)
    u[:, -1] = u[:, 0]   # duplicated periodic face carries the same velocity
    np.testing.assert_array_equal(np.asarray(s.u_mask.data[:, 0]), np.asarray(s.u_mask.data[:, -1]))
    return s._replace(
        u=s.u.replace(data=jnp.asarray(u) * um),
        v=s.v.replace(data=jnp.asarray(0.2 * rng.standard_normal(s.v.data.shape)) * vm),
        T=s.T.replace(data=s.T.data + jnp.asarray(rng.standard_normal(s.T.data.shape))
                      * m[..., None]),
        S=s.S.replace(data=s.S.data + jnp.asarray(0.1 * rng.standard_normal(s.S.data.shape))
                      * m[..., None]),
        eta=s.eta.replace(data=jnp.asarray(0.5 * rng.standard_normal(m.shape)) * m),
    ), nl


def _mpas_state(mesh, z_coord):
    s = rest_state_mpas_ocean(mesh, z_coord, H_max=4000.0, land_lat_threshold=60.0)
    rng = np.random.default_rng(2)
    m = s.land_mask.data
    em = (m[mesh.cellsOnEdge[0]] * m[mesh.cellsOnEdge[1]])[:, None]
    return s._replace(
        u=s.u.replace(data=jnp.asarray(0.3 * rng.standard_normal(s.u.data.shape)) * em),
        T=s.T.replace(data=s.T.data + jnp.asarray(rng.standard_normal(s.T.data.shape))
                      * m[:, None]),
        S=s.S.replace(data=s.S.data + jnp.asarray(0.1 * rng.standard_normal(s.S.data.shape))
                      * m[:, None]),
        eta=s.eta.replace(data=jnp.asarray(0.5 * rng.standard_normal(m.shape)) * m),
    )


def _sponge(T, S, vel_refs, seed):
    rng = np.random.default_rng(seed)
    gamma = jnp.asarray(1e-5 * rng.random(T.shape[:-1]))
    refs = [jnp.asarray(0.1 * rng.standard_normal(v.shape)) for v in vel_refs]
    return SpongeForcing(gamma=gamma, T_ref=T + 1.0, S_ref=S - 0.2, u_ref=refs[0],
                         v_ref=refs[1] if len(refs) > 1 else None)


def _close(new, old, name, rtol=TEND_RTOL):
    new, old = np.asarray(new), np.asarray(old)
    scale = np.max(np.abs(old))
    err = np.max(np.abs(new - old))
    assert np.isfinite(err), name
    if scale == 0.0:
        assert err == 0.0, (name, err)
    else:
        assert err <= rtol * scale, (name, err / scale)


def _latlon_case(grid, z_coord, cname):
    state, _ = _latlon_state(grid, z_coord)
    if cname == "default":
        return state, LatLonCGridOceanConfig.from_flat(), None
    if cname == "c2":
        return state, LatLonCGridOceanConfig.from_flat(ke_gradient_scheme="c2"), None
    sponge = _sponge(state.T.data, state.S.data, (state.u.data, state.v.data), 3)
    kw = dict(LL_ALL_ON, **(NO_LATERAL if cname == "no_lateral" else {}))
    return state, LatLonCGridOceanConfig.from_flat(**kw), sponge


def _mpas_case(mesh, z_coord, cname):
    state = _mpas_state(mesh, z_coord)
    if cname == "default":
        return state, MPASOceanConfig(), None
    if cname in ("smc03", "ahh08"):   # partial-cell PGF schemes: inactive on z*
        return state, MPASOceanConfig(pgf_scheme=cname), None
    sponge = _sponge(state.T.data, state.S.data, (state.u.data,), 4)
    kw = dict(MPAS_ALL_ON, **(NO_LATERAL if cname == "no_lateral" else {}))
    return state, MPASOceanConfig(**kw), sponge


# ------------------------------------------------------------ live oracle

def _check_oracle(new, old, fields, cname):
    if cname in ("all_on", "no_lateral"):   # the tracer terms are active
        for f in ("dT_dt", "dS_dt"):
            assert float(jnp.max(jnp.abs(getattr(old, f).data))) > 0.0, f
    for f in fields:
        _close(getattr(new, f).data, getattr(old, f).data, f)


@pytest.mark.parametrize("cname", ["default", "c2", "no_lateral", "all_on"])
def test_latlon_matches_model_tendency(grid, z_coord, cname):
    state, cfg, sponge = _latlon_case(grid, z_coord, cname)
    new = ll.latlon_ocean_pe_tendencies(state, grid, z_coord, cfg, sponge=sponge, dt=DT)
    old = ll._latlon_tendencies_outside_core(state, grid, z_coord, cfg, sponge=sponge, dt=DT)
    _check_oracle(new, old, ("du_dt", "dv_dt", "dT_dt", "dS_dt", "deta_dt"), cname)


@pytest.mark.parametrize("cname", ["default", "smc03", "ahh08", "no_lateral", "all_on"])
def test_mpas_matches_model_tendency(mesh, z_coord, cname):
    state, cfg, sponge = _mpas_case(mesh, z_coord, cname)
    new = mp.mpas_ocean_pe_tendencies(state, mesh, z_coord, cfg, sponge=sponge)
    old = mp._mpas_tendencies_outside_core(state, mesh, z_coord, cfg, sponge=sponge)
    _check_oracle(new, old, ("du_dt", "dT_dt", "dS_dt", "deta_dt", "F_slow_u"), cname)


# ---------------------------------------------------------------- budgets

def _ops(kind, grid, mesh, z_coord, cname):
    if kind == "latlon":
        state, cfg, sponge = _latlon_case(grid, z_coord, cname)
        ops = ll.latlon_ocean_pe_operators(state, grid, z_coord, cfg, DT)
        return state, ops, sponge, (state.u.data, state.v.data), grid.area
    state, cfg, sponge = _mpas_case(mesh, z_coord, cname)
    ops = mp.mpas_ocean_pe_operators(state, mesh, z_coord, cfg)
    return state, ops, sponge, (state.u.data,), mesh.areaCell


@pytest.mark.parametrize("kind", ["latlon", "mpas"])
def test_volume_budget_closes(kind, grid, mesh, z_coord):
    """sum(area deta/dt) = 0: the flux divergence telescopes through the masks."""
    state, ops, _, vel, area = _ops(kind, grid, mesh, z_coord, "all_on")
    J, h_k, _, _ = ops.geometry_density()
    h_face, _ = ops.face_thickness(h_k, vel)
    div_k, _ = gen.continuity(vel, h_face, ops.face_masks, ops.grid_ops, z_coord)
    deta = -jnp.sum(div_k, axis=-1) * ops.cell_mask
    gross = float(jnp.sum(jnp.abs(div_k * ops.cell_mask[..., None]) * area[..., None]))
    assert gross > 0.0
    assert abs(float(jnp.sum(deta * area))) <= BUDGET_RTOL * gross


@pytest.mark.parametrize("kind", ["latlon", "mpas"])
def test_tracer_budgets_close(kind, grid, mesh, z_coord):
    """Heat and salt: the vertical diffusion conserves sum_k(h dT) per column;
    the thickness-weighted lateral operator conserves sum(area h dT); the
    sponge adds exactly its explicit source."""
    state, ops, sponge, vel, area = _ops(kind, grid, mesh, z_coord, "all_on")
    J, h_k, _, _ = ops.geometry_density()
    c = ops.coeffs
    m3 = ops.cell_mask[..., None]
    for q in (state.T.data, state.S.data):
        vd = gen.vertical_diffusion(q, c.K_v, ops.dz_ref, ops.dz_half_ref, J[..., None])
        col = jnp.sum(vd * h_k, axis=-1)
        assert float(jnp.max(jnp.abs(col))) <= BUDGET_RTOL * float(
            jnp.max(jnp.sum(jnp.abs(vd * h_k), axis=-1)))
        h_face, _ = ops.face_thickness(h_k, vel)
        lap = gen.thickness_weighted_laplacian(q, ops.grid_ops, h_face, ops.face_masks,
                                               h_k, m3)
        w = lap * h_k * area[..., None]
        assert float(jnp.sum(jnp.abs(w))) > 0.0
        assert abs(float(jnp.sum(w))) <= BUDGET_RTOL * float(jnp.sum(jnp.abs(w)))
    t = gen.ocean_baroclinic_tendencies(vel, state.T.data, state.S.data, ops, sponge=sponge)
    t0 = gen.ocean_baroclinic_tendencies(vel, state.T.data, state.S.data, ops)
    src = sponge.gamma[..., None] * (sponge.T_ref - state.T.data) * m3
    resid = (t.dT - t0.dT - src) * area[..., None]
    assert float(jnp.max(jnp.abs(resid))) <= BUDGET_RTOL * float(jnp.max(jnp.abs(src * area[..., None])))


def test_lateral_laplacian_has_no_thickness_floor():
    """A wet cell thinner than the former 1e-10 m floor keeps the budget."""
    class Ring:
        gradient = staticmethod(lambda q: jnp.roll(q, -1, 0) - q)
        divergence = staticmethod(lambda f: f - jnp.roll(f, 1, 0))
    h = jnp.array([[1e-12], [2e-12], [3e-12], [0.0]])
    hf = jnp.minimum(h, jnp.roll(h, -1, 0))
    q = jnp.array([[1.0], [5.0], [2.0], [7.0]])
    lap = gen.thickness_weighted_laplacian(q, Ring, (hf,), (jnp.ones_like(hf),), h, jnp.ones_like(h))
    assert float(jnp.max(jnp.abs(lap))) > 1.0 and float(lap[3, 0]) == 0.0
    assert abs(float(jnp.sum(h * lap))) <= BUDGET_RTOL * float(jnp.sum(jnp.abs(h * lap)))


# Thickness-weighted lateral diffusion (Laplacian + biharmonic) closes heat and
# salt where h varies (z* with a random eta).  Before the fix the models' form
# leaked 1.6e-6 (lat-lon) / 5.3e-6 (MPAS) of the gross on these fixtures.
@pytest.mark.parametrize("kind", ["latlon", "mpas"])
def test_lateral_diffusion_conserves_heat_and_salt(kind, grid, mesh, z_coord):
    state, ops, _, vel, area = _ops(kind, grid, mesh, z_coord, "all_on")
    _, h_k, _, _ = ops.geometry_density()
    assert float(jnp.max(h_k) - jnp.min(jnp.where(ops.cell_mask[..., None] > 0, h_k, jnp.inf))) > 0
    lateral_only = ops._replace(coeffs=ops.coeffs._replace(implicit_vertical_mixing=True))
    t = gen.ocean_baroclinic_tendencies(vel, state.T.data, state.S.data, lateral_only)
    for d in (t.dT, t.dS):
        w = d * h_k * area[..., None]
        assert float(jnp.sum(jnp.abs(w))) > 0.0
        assert abs(float(jnp.sum(w))) <= BUDGET_RTOL * float(jnp.sum(jnp.abs(w)))


# --------------------------------------------------------------- AD / jit

@pytest.mark.parametrize("kind", ["latlon", "mpas"])
def test_gradients_and_jit_parity(kind, grid, mesh, z_coord):
    state, _, sponge, vel, _ = _ops(kind, grid, mesh, z_coord, "all_on")
    cfg = (_latlon_case if kind == "latlon" else _mpas_case)(
        grid if kind == "latlon" else mesh, z_coord, "all_on")[1]

    def tend(vel, T, S):
        # Operators rebuilt from the perturbed state: T and S reach density and p'.
        st = state._replace(T=state.T.replace(data=T), S=state.S.replace(data=S))
        o = (ll.latlon_ocean_pe_operators(st, grid, z_coord, cfg, DT) if kind == "latlon"
             else mp.mpas_ocean_pe_operators(st, mesh, z_coord, cfg))
        return gen.ocean_baroclinic_tendencies(vel, T, S, o, sponge=sponge)

    args = (vel, state.T.data, state.S.data)
    eager = tend(*args)
    # Every output (dvel, dT, dS, deta, MPAS F_slow) weighted to O(1), so none is
    # swamped in the scalar check_grads differentiates.
    leaves = jax.tree.leaves(eager)
    rng = np.random.default_rng(7)
    wts = [jnp.asarray(rng.standard_normal(x.shape)) / float(jnp.max(jnp.abs(x))) for x in leaves]

    def f(*a):
        return sum(jnp.sum(w * x) for w, x in zip(wts, jax.tree.leaves(tend(*a))))

    # eps: the default 1e-4 m/s steps across the upwind switch of the vertical
    # momentum transport (error 4e-3 in its friction part, 2e-11 at 1e-5)
    check_grads(f, args, order=1, modes=("rev",), eps=1e-5)
    jitted = jax.jit(tend)(*args)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted)):
        _close(b, a, "jit", JIT_RTOL)


@pytest.mark.parametrize("kind", ["latlon", "mpas"])
def test_depth_mean_of_the_vertical_term_is_applied_once(kind, grid, mesh, z_coord, monkeypatch):
    """-w du/dz has a column sum, the flux it replaced has none: over one 1-s step the
    change of form must move the depth-mean current by dt * column mean, once."""
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.vertical import flux_form_vertical_momentum_advection
    dt, w = 1.0, np.asarray(z_coord.dz_ref) / np.sum(np.asarray(z_coord.dz_ref))

    def step():
        jax.clear_caches()
        if kind == "latlon":
            state, _ = _latlon_state(grid, z_coord)
            cfg = LatLonCGridOceanConfig.from_flat(barotropic_solver="implicit_cn")
            t = ll.latlon_cgrid_ocean_baroclinic_tendencies(state, grid, z_coord, cfg, dt=dt)
            tend = np.asarray(t.du_dt.data) @ w
            new = LatLonCGridOceanModel(grid, z_coord, cfg).step(state, dt)
        else:
            state, cfg = _mpas_state(mesh, z_coord), MPASOceanConfig()
            tend = np.asarray(
                mp.mpas_ocean_baroclinic_tendencies(state, mesh, z_coord, cfg).F_slow_u.data)
            new = MPASOceanModel(mesh, z_coord, cfg).step(state, dt)
        return tend, np.asarray(new.u.data) @ w

    tend, mean = step()
    with monkeypatch.context() as m:
        m.setattr(ll, "_upwind_advective_vertical_momentum_advection",
                  flux_form_vertical_momentum_advection)
        m.setattr(mp, "upwind_advective_vertical_momentum_advection",
                  flux_form_vertical_momentum_advection)
        tend_flux, mean_flux = step()
    jax.clear_caches()
    want, got = dt * (tend - tend_flux), mean - mean_flux
    assert np.abs(want).max() > 1e-9
    np.testing.assert_allclose(got, want, rtol=0.0, atol=0.02 * np.abs(want).max())


def _jet_over_upwelling(lon, lat):
    """A jet along the equator above water that spreads polewards, zero from 60 degrees."""
    y = np.clip(np.asarray(lat) / np.deg2rad(60.0), -1.0, 1.0)
    return (np.cos(0.5 * np.pi * y) ** 4 * (1.0 + 0.2 * np.sin(2.0 * np.asarray(lon))),
            0.2 * np.sin(np.pi * y))


def _advective_work(kind, grid, mesh, z_coord, sign):
    """(net, gross) work of du/dt on the flow; return flow below, so no depth-mean current."""
    dz, prof = np.asarray(z_coord.dz_ref), np.array([1.0, 0.6, 0.0, -0.5, -0.2])
    prof = sign * (prof - prof @ dz / dz.sum())

    def rest(s):
        return s._replace(T=s.T.replace(data=jnp.full_like(s.T.data, 10.0)),
                          S=s.S.replace(data=jnp.full_like(s.S.data, 35.0)),
                          eta=s.eta.replace(data=jnp.zeros_like(s.eta.data)))

    if kind == "latlon":
        s, n, lat = _latlon_state(grid, z_coord)[0], grid.n_lon, np.asarray(grid.lat)
        d, lat_v = 2.0 * np.pi / n, np.linspace(-0.5 * np.pi, 0.5 * np.pi, lat.size + 1)
        u = _jet_over_upwelling(d * np.arange(n + 1), lat[:, None])[0]
        v = _jet_over_upwelling(d * (np.arange(n) + 0.5), lat_v[:, None])[1] * np.ones((1, n))
        u = (u * np.asarray(s.u_mask.data))[..., None] * prof
        v = (v * np.asarray(s.v_mask.data))[..., None] * prof
        s = rest(s)._replace(u=s.u.replace(data=jnp.asarray(u)), v=s.v.replace(data=jnp.asarray(v)))
        t = ll.latlon_cgrid_ocean_baroclinic_tendencies(
            s, grid, z_coord, LatLonCGridOceanConfig.from_flat(A_h=0.0, ke_gradient_scheme="c2"),
            dt=DT)
        work = [(np.cos(lat)[:, None, None] * dz * u * np.asarray(t.du_dt.data))[:, :-1],
                np.cos(lat_v)[:, None, None] * dz * v * np.asarray(t.dv_dt.data)]
    else:
        s = _mpas_state(mesh, z_coord)
        m, (c1, c2) = np.asarray(s.land_mask.data), np.asarray(mesh.cellsOnEdge)
        jet, out = _jet_over_upwelling(mesh.lonEdge, mesh.latEdge)
        ang = np.asarray(mesh.angleEdge)
        u = ((jet * np.cos(ang) + out * np.sin(ang)) * m[c1] * m[c2])[:, None] * prof
        t = mp.mpas_ocean_baroclinic_tendencies(
            rest(s)._replace(u=s.u.replace(data=jnp.asarray(u))), mesh, z_coord,
            MPASOceanConfig(A_h=0.0))
        du = np.asarray(t.du_dt.data) + np.asarray(t.F_slow_u.data)[:, None]
        work = [(np.asarray(mesh.dcEdge) * np.asarray(mesh.dvEdge))[:, None] * dz * u * du]
    return sum(q.sum() for q in work), sum(np.abs(q).sum() for q in work)


@pytest.mark.parametrize("kind, limit", [("latlon", 0.006), ("mpas", 0.06)])
def test_advection_as_a_whole_creates_no_kinetic_energy(kind, limit, grid, mesh, z_coord):
    """No friction, uniform water, flat surface: only advection and rotation act.  Their terms
    are odd in the velocity and cancel in the total, upwind mixing is even, so the odd part of
    the work is energy created by advection.  With -w du/dz it is a second-order error: 0.0044,
    0.0012, 0.0003 of the gross work at 15, 7.5, 3.75 degrees and -0.042, -0.011, -0.0027, -0.0007
    on MPAS levels 2 to 5.  With a vertical flux it is 0.54 to 0.58 at every resolution."""
    (fwd, gross), (back, _) = (
        _advective_work(kind, grid, mesh, z_coord, sign) for sign in (1.0, -1.0))
    assert fwd + back < 0.0
    assert abs(0.5 * (fwd - back)) < limit * gross


@pytest.mark.parametrize("mask, closes", [("nemo_faithful", True), ("min_rule", False)])
def test_steps_of_the_sea_floor_take_no_kinetic_energy(mask, closes, grid, z_coord):
    """No friction, uniform water, flat surface, a floor with a step at most faces, no transport
    through any face (so the layers keep their thickness): the work of the advection is zero to
    round-off if the vertical flow is kept at a face that ends on a step (NEMO dynzad).  The
    default mask sets it to zero there, and the balance opens."""
    from legoesm.grids.latlon import ensure_geometry
    from legoesm.ocean.dynamics.latlon_cgrid_operators import compute_face_masks_3d
    from legoesm.ocean.vertical import create_partial_cell_coordinate
    grid, dz = ensure_geometry(grid), np.asarray(z_coord.dz_ref)
    rng = np.random.default_rng(3)
    floor = np.cumsum(dz)[rng.integers(2, dz.size, (grid.n_lat, grid.n_lon))]
    s = rest_state_latlon_cgrid_ocean(grid, z_coord, H_max=4000.0, land_lat_threshold=60.0,
                                      H_bathy_override=jnp.asarray(floor))
    zc = create_partial_cell_coordinate(z_coord, s.H_bathy.data)

    def flow(field, face_2d, face_3d):
        m = np.asarray(face_3d) * np.asarray(face_2d)[..., None]
        x = 0.3 * rng.standard_normal(field.data.shape) * m
        mean = (x @ dz) / np.maximum(m @ dz, 1.0)
        return (x - mean[..., None]) * m

    um, vm = compute_face_masks_3d(zc.is_active, grid)
    u, v = flow(s.u, s.u_mask.data, um), flow(s.v, s.v_mask.data, vm)
    u[:, -1] = u[:, 0]
    s = s._replace(T=s.T.replace(data=jnp.full_like(s.T.data, 10.0)),
                   S=s.S.replace(data=jnp.full_like(s.S.data, 35.0)),
                   u=s.u.replace(data=jnp.asarray(u)), v=s.v.replace(data=jnp.asarray(v)))
    t = ll.latlon_cgrid_ocean_baroclinic_tendencies(
        s, grid, zc, LatLonCGridOceanConfig.from_flat(
            A_h=0.0, ke_gradient_scheme="c2", vertical_momentum_scheme="nemo_advective",
            een_metric_weighting="nemo", zad_bottom_face_mask=mask), dt=DT)
    area_u = np.asarray(grid.dx_u * grid.dy_u)[..., None] * dz
    area_v = np.asarray(grid.dx_v * grid.dy_v)[..., None] * dz
    work = [(area_u * u * np.asarray(t.du_dt.data))[:, :-1], area_v * v * np.asarray(t.dv_dt.data)]
    left = abs(sum(q.sum() for q in work)) / sum(np.abs(q).sum() for q in work)
    assert left < 1e-13 if closes else left > 1e-4, left


@pytest.mark.parametrize("momentum", ["vector_invariant", "flux_form"])
def test_the_vertical_form_follows_the_horizontal_one(momentum, grid, z_coord):
    """Next to flux-form horizontal terms the vertical term only moves momentum within the
    column; next to the vector-invariant ones it is -w du/dz, whose column sum is not zero."""
    state, _ = _latlon_state(grid, z_coord)
    _, diag = ll.latlon_cgrid_ocean_baroclinic_tendencies(
        state, grid, z_coord, LatLonCGridOceanConfig.from_flat(momentum_advection=momentum),
        dt=DT, momentum_only=True, diagnose_momentum=True)
    term, dz = np.asarray(diag.vertadv_u.data), np.asarray(z_coord.dz_ref)
    column = np.abs(term @ dz).max() / (np.abs(term) @ dz).max()
    assert column < 1e-12 if momentum == "flux_form" else column > 0.1, column


# --------------------------------------------------------------- refusals

def test_refuses_outside_pilot(grid, mesh, z_coord):
    state, _ = _latlon_state(grid, z_coord)
    for kw in (dict(momentum_advection="flux_form"), dict(coriolis_scheme="explicit_ab2"),
               dict(bottom_drag_r=1e-3, bottom_drag_bbl_thickness=10.0),
               dict(bottom_drag_scheme="nemo_quadratic"), dict(pgf_scheme="smc03"),
               dict(surface_stress_nemo_fold_vector_sign=True)):
        with pytest.raises(ValueError, match="not on the shared core"):
            ll.latlon_ocean_pe_operators(state, grid, z_coord,
                                         LatLonCGridOceanConfig.from_flat(**kw))
    ms = _mpas_state(mesh, z_coord)
    for kw in (dict(pgf_scheme="zero"), dict(pgf_scheme="typo"),
               dict(bottom_drag_scheme="nemo_quadratic")):
        with pytest.raises(ValueError, match="not on the shared core"):
            mp.mpas_ocean_pe_operators(ms, mesh, z_coord, MPASOceanConfig(**kw))
    # cut cells: their pressure force has its own correction, not the z* slope's
    cut_ll = create_partial_cell_coordinate(z_coord, 0.7 * state.H_bathy.data)
    with pytest.raises(ValueError, match="z\\* only"):
        ll.latlon_ocean_pe_operators(state, grid, cut_ll)
    cut_mp = create_partial_cell_coordinate(z_coord, 0.7 * ms.H_bathy.data)
    with pytest.raises(ValueError, match="z\\* only"):
        mp.mpas_ocean_pe_operators(ms, mesh, cut_mp)
    sponge_mp = _sponge(ms.T.data, ms.S.data, (ms.u.data,), 5)
    full_rank = sponge_mp._replace(gamma=jnp.ones_like(ms.T.data) * 1e-5)
    with pytest.raises(ValueError, match="full-rank"):
        mp.mpas_ocean_pe_tendencies(ms, mesh, z_coord, MPASOceanConfig(), sponge=full_rank)


# ------------------------------------------------- routing of the real models

def _gyre_physics():
    from legoesm.ocean.physics.combined import OceanPhysicsConfig
    from legoesm.ocean.physics.surface_forcing.config import (
        PrescribedForcingConfig,
        SurfaceForcingConfig,
    )
    return OceanPhysicsConfig(surface_forcing=SurfaceForcingConfig(
        scheme="prescribed",
        prescribed=PrescribedForcingConfig(wind_profile="single_gyre", tau_max=0.1)))


def test_latlon_routing_and_physics_oracle(grid, z_coord):
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    state, _ = _latlon_state(grid, z_coord)
    phys = _gyre_physics()   # lat-lon: lateral mixing lives in the dynamics, not physics
    phys = phys._replace(lateral_mixing=phys.lateral_mixing._replace(scheme="none"))
    cfg = LatLonCGridOceanConfig.from_flat(physics=phys, **dict(LL_ALL_ON, **NO_LATERAL))
    model = LatLonCGridOceanModel(grid, z_coord, cfg)
    kw = dict(physics_fn=model._physics_fn, dt=DT)
    routed = ll.latlon_cgrid_ocean_baroclinic_tendencies(state, grid, z_coord, cfg, **kw)
    twin = ll.latlon_ocean_pe_tendencies(state, grid, z_coord, cfg, dt=DT,
                                         physics_fn=model._physics_fn)
    old = ll._latlon_tendencies_outside_core(state, grid, z_coord, cfg, **kw)
    for f in ("du_dt", "dv_dt", "dT_dt", "dS_dt", "deta_dt"):
        np.testing.assert_array_equal(np.asarray(getattr(routed, f).data),
                                      np.asarray(getattr(twin, f).data))
    for f in ("du_dt", "dv_dt", "dT_dt", "dS_dt", "deta_dt"):
        _close(getattr(routed, f).data, getattr(old, f).data, f)
    # A NEMO option keeps the original code.
    flux = cfg._replace(momentum_advection="flux_form")
    a = ll.latlon_cgrid_ocean_baroclinic_tendencies(state, grid, z_coord, flux, **kw)
    b = ll._latlon_tendencies_outside_core(state, grid, z_coord, flux, **kw)
    np.testing.assert_array_equal(np.asarray(a.dT_dt.data), np.asarray(b.dT_dt.data))


def test_mpas_routing_physics_freshwater_oracle(mesh, z_coord):
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.freshwater import zero_freshwater
    state = _mpas_state(mesh, z_coord)
    cfg = MPASOceanConfig(physics=_gyre_physics(), **dict(MPAS_ALL_ON, **NO_LATERAL))
    model = MPASOceanModel(mesh, z_coord, cfg)
    n = state.T.data.shape[0]
    fw = zero_freshwater(n)._replace(precip=jnp.full((n,), 1e-4))
    kw = dict(freshwater=fw, physics_fn=model._physics_fn)
    routed = mp.mpas_ocean_baroclinic_tendencies(state, mesh, z_coord, cfg, **kw)
    old = mp._mpas_tendencies_outside_core(state, mesh, z_coord, cfg, **kw)
    for f in ("du_dt", "dT_dt", "dS_dt", "deta_dt", "F_slow_u"):
        _close(getattr(routed, f).data, getattr(old, f).data, f)
    assert float(jnp.max(jnp.abs(old.dS_dt.data))) > 0.0


def test_latlon_momentum_only_routing_oracle(grid, z_coord):
    """Staged momentum sub-steps (momentum_only) route to the core and match
    the original code on every field (both skip the tracer diffusion and both
    still apply the physics / forcing sources)."""
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    state, _ = _latlon_state(grid, z_coord)
    phys = _gyre_physics()
    phys = phys._replace(lateral_mixing=phys.lateral_mixing._replace(scheme="none"))
    cfg = LatLonCGridOceanConfig.from_flat(physics=phys, **LL_ALL_ON)
    model = LatLonCGridOceanModel(grid, z_coord, cfg)
    kw = dict(dt=DT, momentum_only=True, physics_fn=model._physics_fn)
    routed = ll.latlon_cgrid_ocean_baroclinic_tendencies(state, grid, z_coord, cfg, **kw)
    old = ll._latlon_tendencies_outside_core(state, grid, z_coord, cfg, **kw)
    assert float(jnp.max(jnp.abs(routed.du_dt.data))) > 0.0
    assert float(jnp.max(jnp.abs(old.dT_dt.data))) > 0.0   # sources reach dT
    for f in ("du_dt", "dv_dt", "dT_dt", "dS_dt", "deta_dt"):
        _close(getattr(routed, f).data, getattr(old, f).data, f)


@pytest.mark.parametrize("kind", ["latlon", "mpas"])
def test_lateral_on_routing_matches_original_at_uniform_thickness(kind, grid, mesh, z_coord):
    """eta = 0 makes h horizontally uniform, where the thickness-weighted
    lateral diffusion equals the original form: the routed public call then
    matches the original code on every field with lateral mixing ON."""
    if kind == "latlon":
        state, _ = _latlon_state(grid, z_coord)
        state = state._replace(eta=state.eta.replace(data=jnp.zeros_like(state.eta.data)))
        cfg = LatLonCGridOceanConfig.from_flat(**LL_ALL_ON)
        routed = ll.latlon_cgrid_ocean_baroclinic_tendencies(state, grid, z_coord, cfg, dt=DT)
        old = ll._latlon_tendencies_outside_core(state, grid, z_coord, cfg, dt=DT)
        fields = ("du_dt", "dv_dt", "dT_dt", "dS_dt", "deta_dt")
    else:
        state = _mpas_state(mesh, z_coord)
        state = state._replace(eta=state.eta.replace(data=jnp.zeros_like(state.eta.data)))
        cfg = MPASOceanConfig(**MPAS_ALL_ON)
        routed = mp.mpas_ocean_baroclinic_tendencies(state, mesh, z_coord, cfg)
        old = mp._mpas_tendencies_outside_core(state, mesh, z_coord, cfg)
        fields = ("du_dt", "dT_dt", "dS_dt", "deta_dt", "F_slow_u")
    assert float(jnp.max(jnp.abs(old.dT_dt.data))) > 0.0
    for f in fields:
        _close(getattr(routed, f).data, getattr(old, f).data, f)


@pytest.mark.parametrize("kind", ["latlon", "mpas"])
def test_routed_public_tendency_conserves_volume_heat_salt(kind, grid, mesh, z_coord):
    """The real models' public tendency (routed, lateral + explicit vertical
    mixing on, no sponge / physics) closes volume, heat and salt."""
    state, ops, _, _, area = _ops(kind, grid, mesh, z_coord, "all_on")
    cfg = (_latlon_case if kind == "latlon" else _mpas_case)(
        grid if kind == "latlon" else mesh, z_coord, "all_on")[1]
    t = (ll.latlon_cgrid_ocean_baroclinic_tendencies(state, grid, z_coord, cfg, dt=DT)
         if kind == "latlon" else mp.mpas_ocean_baroclinic_tendencies(state, mesh, z_coord, cfg))
    _, h_k, _, _ = ops.geometry_density()
    for d in (t.dT_dt.data, t.dS_dt.data):
        w = d * h_k * area[..., None]
        assert float(jnp.sum(jnp.abs(w))) > 0.0
        assert abs(float(jnp.sum(w))) <= BUDGET_RTOL * float(jnp.sum(jnp.abs(w)))
    deta = t.deta_dt.data * area
    assert float(jnp.sum(jnp.abs(deta))) > 0.0
    assert abs(float(jnp.sum(deta))) <= BUDGET_RTOL * float(jnp.sum(jnp.abs(deta)))


def test_mpas_operators_reject_unknown_freshwater_closure(mesh, z_coord):
    ms = _mpas_state(mesh, z_coord)
    with pytest.raises(ValueError, match="freshwater_closure must be one of"):
        mp.mpas_ocean_pe_operators(ms, mesh, z_coord,
                                   MPASOceanConfig()._replace(freshwater_closure="typo"))
