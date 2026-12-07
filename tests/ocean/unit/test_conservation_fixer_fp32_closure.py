"""Heat/salt budget of the ocean conservation fixer under fp32 storage.

A uniform tracer correction rounds identically in every cell of one exponent
binade, so with fp32 storage the fixer used to leave a systematic heat error
(+2.6e11 K m^3 per call on this C12 state).  The fixer must close heat and salt
to within the storage quantum of a couple of cells, and to round-off in fp64.
Run with ``JAX_ENABLE_X64=1``.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.ocean import conservation
from legoesm.ocean.conservation import ocean_conservation_fixer
from legoesm.ocean.init import rest_state_ocean
from legoesm.ocean.state import OceanConfig
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")


@pytest.fixture
def policy():
    old = get_policy()
    yield lambda name: set_policy(getattr(PrecisionPolicy, name)())
    set_policy(old)


def _case(storage):
    grid = create_cubed_sphere(12, dtype=jnp.float64)
    z = create_ocean_z_star(8, H_max=4000.0)
    cfg = OceanConfig(use_conservation_fixer=True)
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    st = jax.tree.map(
        lambda x: x.astype(storage)
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating) else x,
        st)
    kT, kS, ke = jax.random.split(jax.random.PRNGKey(0), 3)
    m3 = st.land_mask.data[..., None]

    def perturb(f, k, m):
        return f.replace(data=(f.data.astype(jnp.float64)
                               + 1e-3 * jax.random.normal(k, f.data.shape) * m).astype(storage))

    new = st._replace(T=perturb(st.T, kT, m3), S=perturb(st.S, kS, m3),
                      eta=perturb(st.eta, ke, st.land_mask.data))
    return grid, z, cfg, st, new


def _budget(grid, z, cfg, st, new, fx, tracer):
    W = (np.asarray(grid.area, np.float64) * np.asarray(st.land_mask.data, np.float64))[..., None]

    def h(s):
        return np.asarray(compute_layer_thickness(
            jnp.asarray(s.eta.data, jnp.float64), jnp.asarray(s.H_bathy.data, jnp.float64),
            z, min_water_column_m=cfg.min_water_column_m))

    def x(s):
        return np.asarray(getattr(s, tracer).data, np.float64)

    err = np.sum(W * h(fx) * x(fx)) - np.sum(W * h(st) * x(st))
    xf = np.asarray(getattr(fx, tracer).data)
    quantum = W * h(fx) * np.spacing(np.abs(xf)).astype(np.float64)
    return err, quantum.max(), np.sum(W * h(st) * x(st))


@pytest.mark.parametrize("tracer", ["T", "S"])
def test_fp32_storage_fixer_closes_tracer_budget(policy, tracer):
    policy("mixed")
    grid, z, cfg, st, new = _case(jnp.float32)
    fx = jax.jit(lambda a, b: ocean_conservation_fixer(a, b, grid, z, cfg))(new, st)
    err, q_max, _ = _budget(grid, z, cfg, st, new, fx, tracer)
    assert abs(err) <= 2.0 * q_max, (err, q_max)


@pytest.mark.parametrize("tracer", ["T", "S"])
def test_fp64_storage_fixer_closes_tracer_budget(policy, tracer):
    policy("fp64")
    grid, z, cfg, st, new = _case(jnp.float64)
    fx = jax.jit(lambda a, b: ocean_conservation_fixer(a, b, grid, z, cfg))(new, st)
    err, _, total = _budget(grid, z, cfg, st, new, fx, tracer)
    assert abs(err) <= 1e-12 * abs(total), (err, total)


def test_closure_leaves_the_gradient_of_the_uniform_correction(policy, monkeypatch):
    policy("mixed")
    grid, z, cfg, st, new = _case(jnp.float32)
    w = jax.random.normal(jax.random.PRNGKey(1), new.T.data.shape, jnp.float32)

    def loss(T):
        fx = ocean_conservation_fixer(new._replace(T=new.T.replace(data=T)), st, grid, z, cfg)
        return jnp.sum(fx.T.data.astype(jnp.float64) * w + fx.S.data.astype(jnp.float64))

    g = jax.jit(jax.grad(loss))(new.T.data)
    monkeypatch.setattr(conservation, "close_uniform_correction",
                        lambda x_corr, *a: x_corr)
    g_uniform = jax.jit(jax.grad(loss))(new.T.data)
    assert np.all(np.isfinite(g)) and np.any(g != 0)
    np.testing.assert_array_equal(g, g_uniform)


def test_closure_is_skipped_without_wider_accumulation():
    """Pure fp32 policy: the deficit is fp32 noise, so no bumps (recorded
    limitation in ``close_uniform_correction``)."""
    x = jnp.linspace(1.0, 20.0, 64, dtype=jnp.float32)
    out = conservation.close_uniform_correction(
        x, x - 1e-3, jnp.float32(1e3), jnp.ones(64, jnp.float32), lambda v: v)
    assert out is x


def test_closure_never_bumps_a_tracer_across_zero():
    x = jnp.array([0.0, 0.0, 1e-30, 35.0], jnp.float32)
    out = conservation.close_uniform_correction(
        x, x.astype(jnp.float64), jnp.float64(-1e3), jnp.ones(4, jnp.float64),
        lambda v: v)
    assert np.all(np.asarray(out)[:2] == 0.0) and np.all(np.asarray(out) >= 0)
    assert out[3] < x[3]


@pytest.mark.parametrize("name, storage, bound", [("mixed", jnp.float32, "quanta"),
                                                  ("fp64", jnp.float64, "rel")])
def test_fixer_closes_volume(policy, name, storage, bound):
    policy(name)
    grid, z, cfg, st, new = _case(storage)
    fx = jax.jit(lambda a, b: ocean_conservation_fixer(a, b, grid, z, cfg))(new, st)
    W = np.asarray(grid.area, np.float64) * np.asarray(st.land_mask.data, np.float64)
    eta_fx = np.asarray(fx.eta.data)
    err = np.sum(W * (eta_fx.astype(np.float64) - np.asarray(st.eta.data, np.float64)))
    if bound == "quanta":
        assert abs(err) <= 2.0 * np.max(W * np.spacing(np.abs(eta_fx)).astype(np.float64)), err
    else:
        assert abs(err) <= 1e-12 * np.sum(W * np.asarray(st.H_bathy.data, np.float64)), err


def test_closure_bumps_tiny_values():
    """Near zero the guard must not underflow (fp32 product of 2**-80 values)."""
    x = jnp.full(64, 2.0 ** -80, jnp.float32)
    q = float(np.spacing(np.float32(2.0 ** -80)))
    out = conservation.close_uniform_correction(
        x, x.astype(jnp.float64), jnp.float64(16 * q), jnp.ones(64, jnp.float64),
        lambda v: v)
    gained = float(np.sum(np.asarray(out, np.float64) - np.asarray(x, np.float64)))
    assert abs(gained - 16 * q) <= q
