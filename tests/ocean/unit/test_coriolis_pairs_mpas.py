"""The MPAS ocean's Coriolis force does no work: the pair operator, the centred
time step, and a density front that used to run away."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.operators_voronoi import (
    apply_edge_weights,
    centred_coriolis,
    coriolis_pair_weights,
    coriolis_predictor_corrector,
    tangential_velocity,
    tangential_velocity_3d,
)
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from scripts.matrix.conservation_probes import probe_mesh

NLEV = 5


@pytest.fixture(autouse=True)
def fp64_policy():
    if not jax.config.jax_enable_x64:
        pytest.skip("needs JAX_ENABLE_X64=1")
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


@pytest.fixture(scope="module")
def mesh():
    return probe_mesh(3)


def _random(mesh, dry):
    rng = np.random.default_rng(0)
    h = rng.uniform(20.0, 400.0, (mesh.nEdges, NLEV))
    if dry:
        h[:, 2:] *= rng.uniform(size=(mesh.nEdges, NLEV - 2)) > 0.3
    return jnp.asarray(h), jnp.asarray(rng.normal(size=h.shape) * (h > 0))


@pytest.mark.parametrize("depth_sum", [False, True])
@pytest.mark.parametrize("min_rule", [False, True])
def test_pairs_do_no_work(mesh, min_rule, depth_sum):
    """Work over the energy exchanged below 1e-14 (measured 1e-17), for any
    thickness, dry edges included; with f at the edge 1e-2."""
    h, u = _random(mesh, dry=True)
    c = coriolis_pair_weights(h, mesh, min_rule=min_rule, depth_sum=depth_sum)
    if depth_sum:
        h, u = h.sum(1), u[:, 0]
    area = (mesh.dcEdge * mesh.dvEdge).reshape((-1,) + (1,) * (h.ndim - 1))

    def work(force):
        w = h * area * u * force
        return float(jnp.abs(jnp.sum(w)) / jnp.sum(jnp.abs(w)))

    assert np.all(np.isfinite(np.asarray(c)))
    assert work(apply_edge_weights(c, u, mesh)) < 1e-14
    f_e = mesh.fEdge.reshape(area.shape)
    v_t = tangential_velocity(u, mesh) if depth_sum else tangential_velocity_3d(u, mesh)
    assert work(f_e * v_t) > 1e-3


def test_pairs_are_f_times_the_tangential_velocity(mesh):
    """Equal thickness and constant f: the TRiSK tangential wind times f."""
    f_plane = mesh._replace(fEdge=jnp.full_like(mesh.fEdge, 1e-4))
    _, u = _random(mesh, dry=False)
    h = jnp.full_like(u, 100.0)
    want = 1e-4 * tangential_velocity_3d(u, mesh)
    for min_rule in (False, True):
        got = apply_edge_weights(coriolis_pair_weights(h, f_plane, min_rule=min_rule), u, mesh)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-13 * float(jnp.abs(want).max()))


def test_layers_of_stretched_columns_share_one_weight(mesh):
    """Thickness = column depth times a level fraction: the depth-summed weight
    is the weight of every level (what the model uses on z*)."""
    depth, _ = _random(mesh, dry=False)
    h = depth[:, :1] * jnp.linspace(0.1, 0.3, NLEV)
    three_d = coriolis_pair_weights(h, mesh, min_rule=False)
    two_d = coriolis_pair_weights(h, mesh, min_rule=False, depth_sum=True)
    np.testing.assert_allclose(three_d, jnp.broadcast_to(two_d[..., None], three_d.shape),
                               rtol=1e-13)


def test_pure_rotation_keeps_its_energy(mesh):
    """200 steps at |f| dt = 0.26 lose less than 1e-6 of the energy and gain
    none (two passes, the former Heun step, gain 1e-3)."""
    dt = 0.26 / float(jnp.abs(mesh.fEdge).max())
    h, u = _random(mesh, dry=False)
    c = coriolis_pair_weights(h, mesh, min_rule=False, depth_sum=True)
    weight = h.sum(1) * mesh.dcEdge * mesh.dvEdge
    one = jnp.ones(mesh.nEdges)

    def heun(u):
        a = apply_edge_weights(c, u, mesh)
        return u + 0.5 * dt * (a + apply_edge_weights(c, u + dt * a, mesh))

    def change(step, start=u[:, 0]):
        end = jax.lax.fori_loop(0, 200, lambda _, x: step(x), start)
        return float(jnp.sum(weight * end ** 2) / jnp.sum(weight * start ** 2) - 1.0)

    assert -1e-6 < change(
        lambda x: centred_coriolis(
            x, x, dt, lambda y: apply_edge_weights(c, y, mesh), one)) < 1e-12
    assert change(heun) > 1e-4

    def substep(u):      # the barotropic solver's: may lose a little, never gain
        return coriolis_predictor_corrector(
            u, 0.0, dt, lambda y: apply_edge_weights(c, y, mesh), mesh.fEdge, 1.0)

    polar = (jnp.sin(mesh.latEdge) ** 2 * jnp.cos(mesh.lonEdge + mesh.angleEdge)).astype(u.dtype)
    for start in (u[:, 0], polar):
        assert -0.5 * change(heun, start) - 5e-3 < change(substep, start) < 0.0
    assert change(heun, polar) > 0.05


@pytest.mark.parametrize("min_rule", [False, True])
def test_operator_turns_no_faster_than_the_planet(mesh, min_rule):
    """Largest rate of the weighted operator over max |f| (power iteration;
    0.83-0.97 on levels 3 and 4): the centred solve converges for |f| dt < 2."""
    h, u = _random(mesh, dry=min_rule)
    h, u = h.sum(1, keepdims=True), u[:, :1]
    c = coriolis_pair_weights(h, mesh, min_rule=min_rule)
    weight = h * (mesh.dcEdge * mesh.dvEdge)[:, None]

    def size(x):
        return jnp.sqrt(jnp.sum(weight * x * x))

    def twice(_, x):
        x = apply_edge_weights(c, apply_edge_weights(c, x, mesh), mesh)
        return x / size(x)

    x = jax.lax.fori_loop(0, 1000, twice, u / size(u))
    rate = float(size(apply_edge_weights(c, x, mesh)) / size(x) / jnp.abs(mesh.fEdge).max())
    assert 0.7 < rate <= 1.0


def test_pure_rotation_keeps_its_energy_in_single_precision(mesh):
    """Same 200 steps: within the rounding of the sum over the steps."""
    dt = 0.26 / float(jnp.abs(mesh.fEdge).max())
    h, u = _random(mesh, dry=False)
    c = coriolis_pair_weights(h, mesh, min_rule=False, depth_sum=True).astype(jnp.float32)
    start, one = u[:, 0].astype(jnp.float32), jnp.ones(mesh.nEdges, jnp.float32)
    weight = np.asarray(h.sum(1) * mesh.dcEdge * mesh.dvEdge, np.float64)
    end = jax.lax.fori_loop(0, 200, lambda _, x: centred_coriolis(
        x, x, jnp.float32(dt), lambda y: apply_edge_weights(c, y, mesh), one), start)
    assert end.dtype == jnp.float32
    before, after = (np.sum(weight * np.asarray(x, np.float64) ** 2) for x in (start, end))
    print("fp32 rotation, 200 steps:", after / before - 1.0)
    assert abs(after / before - 1.0) < 5e-6


def test_centred_step_balances_a_steady_force(mesh):
    """A force balanced by the rotation of ``u`` leaves ``u`` as it was, for any
    time step: no energy enters a geostrophic flow."""
    dt = 1800.0
    h, u = _random(mesh, dry=False)
    c = coriolis_pair_weights(h, mesh, min_rule=False)
    force = -apply_edge_weights(c, u, mesh)
    after = centred_coriolis(
        u + dt * force, u, dt, lambda y: apply_edge_weights(c, y, mesh), 1.0)
    np.testing.assert_allclose(after, u, rtol=0, atol=1e-7 * float(jnp.abs(u).max()))


def test_rotation_is_differentiable(mesh):
    h, u = _random(mesh, dry=True)

    def loss(h, u):
        c = coriolis_pair_weights(h, mesh, min_rule=False)
        return jnp.sum(centred_coriolis(
            u, u, 1800.0, lambda y: apply_edge_weights(c, y, mesh), 1.0) ** 3)

    g_h, g_u = jax.grad(loss, argnums=(0, 1))(h, u)
    assert np.all(np.isfinite(np.asarray(g_h))) and np.all(np.isfinite(np.asarray(g_u)))
    assert float(jnp.abs(g_h).max()) > 0
    d = jnp.asarray(np.random.default_rng(1).normal(size=u.shape))
    eps = 1e-5
    fd = (loss(h, u + eps * d) - loss(h, u - eps * d)) / (2 * eps)
    np.testing.assert_allclose(float(jnp.sum(g_u * d)), float(fd), rtol=1e-7)


@pytest.mark.parametrize("solver", ["explicit_substep", "implicit_cn"])
def test_front_across_the_equator_does_not_run_away(mesh, solver):
    """A resting ocean with an 8 K front across the equator, 4 days: the kinetic
    energy stays within 1.25 times the potential energy released (measured 1.14;
    what exceeds it is stratification mixed by the tracer limiter, with centred
    tracers it is 0.95).  With f taken at the edge it was 12 times."""
    from legoesm.ocean.budgets import compute_boussinesq_total_energy
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.eos import make_eos_fn
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    z = create_ocean_z_star(8, H_max=4000.0)
    cfg = MPASOceanConfig(eos="linear", tracer_advection="tvd", K_v=0.0,
                          use_conservation_fixer=False, barotropic_solver=solver)
    model = MPASOceanModel(mesh, z, cfg)
    state = rest_state_mpas_ocean(mesh, z)
    front = 4.0 * jnp.tanh(jnp.degrees(mesh.latCell) / 15.0)[:, None]
    state = state._replace(T=state.T.replace(data=state.T.data + front))

    def energy(s):
        return compute_boussinesq_total_energy(
            s, z, grid_type="mpas", grid=mesh, eos_fn=make_eos_fn(cfg.eos, cfg.eos_linear),
            rho_0=constants.rho_ocean if cfg.rho_0 is None else float(cfg.rho_0),
            g_val=float(cfg.g), min_water_column_m=cfg.min_water_column_m)

    start = energy(state)
    end = jax.lax.fori_loop(0, 192, lambda _, s: model.step(s, 1800.0), state)
    now = energy(end)
    released = (start.PE_interior + start.PE_surface) - (now.PE_interior + now.PE_surface)
    assert 1e19 < float(now.KE) < 1.25 * float(released), (now.KE, released)
