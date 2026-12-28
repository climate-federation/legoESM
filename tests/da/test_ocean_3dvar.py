"""Ocean 3D-Var (#2665): ``n_steps=0`` in the shared 4D-Var cost builders.

3D-Var is the no-model special case of the same builders: J_o is evaluated on
the analysis state itself.  Twin experiment on the smallest real ocean state the
DA suite already uses (lat-lon C-grid, 8x16 cells, 3 levels): with diagonal B,
diagonal R and full direct observation of T, S and eta, the minimiser of J is
the per-point BLUE ``x_b + sb^2 / (sb^2 + so^2) (y - x_b)``, known in closed form.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

jax.config.update("jax_enable_x64", True)

from legoesm.da.background_error import DiagonalB  # noqa: E402
from legoesm.da.control_vector import (  # noqa: E402
    build_control_spec,
    control_to_state,
    state_to_control,
)
from legoesm.da.cost_function import (  # noqa: E402
    build_cost_and_grad_fn,
    build_cost_fn,
    build_vspace_cost_fn,
)
from legoesm.da.incremental import IncrementalConfig, incremental_4dvar  # noqa: E402
from legoesm.da.minimizer import minimize_lbfgs  # noqa: E402
from legoesm.da.observation import DirectObsOperator, Observation  # noqa: E402

_FIELDS = ("u", "v", "T", "S", "eta")
_OBSERVED = ("T", "S", "eta")
# Background-error std per field (u, v [m/s], T [K], S [psu], eta [m]); obs error
# is half of it, so the BLUE gain sb^2/(sb^2+so^2) is 0.8 everywhere observed.
_SIGMA_B = {"u": 0.1, "v": 0.1, "T": 0.5, "S": 0.1, "eta": 0.05}
_OBS_TO_B = 0.5
_GAIN = 1.0 / (1.0 + _OBS_TO_B ** 2)


class _ExplodingModel:
    """3D-Var must never call (or trace) the model."""

    def step(self, state, dt):
        raise AssertionError("model.step called with n_steps=0")


@pytest.fixture(scope="module")
def twin():
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.vertical import create_ocean_z_star

    grid = create_latlon_grid(n_lat=8, n_lon=16)
    z = create_ocean_z_star(3, H_max=500.0)
    background = rest_state_latlon_cgrid_ocean(grid, z, land_lat_threshold=90.0)
    spec = build_control_spec(background, fields=_FIELDS)
    assert {e.field_name for e in spec.entries} == set(_FIELDS)
    assert all(e.transform == "identity" for e in spec.entries)

    sigma = jnp.concatenate([
        jnp.full(e.size, _SIGMA_B[e.field_name], dtype=jnp.float64)
        for e in spec.entries])
    B = DiagonalB(sigma=sigma)
    x_b = state_to_control(background, spec).astype(jnp.float64)
    # Truth = background + a known draw from N(0, B).
    x_t = x_b + sigma * jax.random.normal(jax.random.PRNGKey(2665), x_b.shape, jnp.float64)
    truth = control_to_state(x_t, spec, background)

    # Noiseless full-coverage observations of T, S, eta at the analysis time.
    observations = tuple(
        Observation(
            values=getattr(truth, name).data,
            errors=jnp.full(getattr(truth, name).data.shape, _OBS_TO_B * _SIGMA_B[name]),
            time_index=0,
            operator=DirectObsOperator(name, (Ellipsis,)),
        )
        for name in _OBSERVED)
    observed = jnp.concatenate([
        jnp.full(e.size, e.field_name in _OBSERVED) for e in spec.entries])
    x_blue = x_b + jnp.where(observed, _GAIN * (x_t - x_b), 0.0)
    return dict(background=background, spec=spec, B=B, x_b=x_b, x_t=x_t,
                obs=observations, observed=observed, x_blue=x_blue)


def _cost(t, model=None, **kw):
    return build_cost_fn(model, t["x_b"], t["obs"], t["B"], t["spec"],
                         t["background"], dt=0.0, n_steps=0, **kw)


def test_3dvar_twin_recovers_closed_form_blue(twin):
    t = twin
    J_v = build_vspace_cost_fn(None, t["x_b"], t["obs"], t["B"], t["spec"],
                               t["background"], dt=0.0, n_steps=0)
    # The gradient cannot fall below its round-off, 4e-11 here (J = 3e2, measured), so a smaller
    # gtol runs into the line search.  The Hessian of J_v is >= 1, so |grad| < 1e-9 bounds the
    # error of v by 1e-9 and that of the increment by 5e-10 (largest sigma_b = 0.5).
    res = minimize_lbfgs(jax.jit(jax.value_and_grad(J_v)), jnp.zeros_like(t["x_b"]),
                         max_iter=200, gtol=1e-9, ftol=0.0)
    assert bool(res.converged)
    x_a = t["x_b"] + t["B"].sqrt_multiply(res.x)

    # Analysis increment equals the BLUE increment (absolute, x64).
    np.testing.assert_allclose(np.asarray(x_a - t["x_b"]),
                               np.asarray(t["x_blue"] - t["x_b"]), rtol=0, atol=1e-9)
    # Unobserved u, v stay at the background exactly (diagonal B).
    unobs = ~np.asarray(t["observed"])
    assert np.array_equal(np.asarray(x_a)[unobs], np.asarray(t["x_b"])[unobs])
    # Each observed field moves toward the truth: error shrinks by (1 - gain).
    for e in t["spec"].entries:
        if e.field_name not in _OBSERVED:
            continue
        sl = slice(e.offset, e.offset + e.size)
        err_a = float(jnp.linalg.norm(x_a[sl] - t["x_t"][sl]))
        err_b = float(jnp.linalg.norm(t["x_b"][sl] - t["x_t"][sl]))
        assert err_a == pytest.approx((1.0 - _GAIN) * err_b, rel=1e-6), e.field_name


def test_3dvar_xspace_gradient_vanishes_at_blue(twin):
    t = twin
    cost_and_grad = jax.jit(build_cost_and_grad_fn(
        None, t["x_b"], t["obs"], t["B"], t["spec"], t["background"],
        dt=0.0, n_steps=0))
    _, g_b = cost_and_grad(t["x_b"])
    _, g_a = cost_and_grad(t["x_blue"])
    assert float(jnp.linalg.norm(g_b)) > 1.0
    assert float(jnp.linalg.norm(g_a)) <= 1e-9 * float(jnp.linalg.norm(g_b))
    # x-space and v-space costs agree at x = x_b + B^1/2 v.
    J_v = build_vspace_cost_fn(None, t["x_b"], t["obs"], t["B"], t["spec"],
                               t["background"], dt=0.0, n_steps=0)
    v = (t["x_blue"] - t["x_b"]) / t["B"].sigma
    assert float(J_v(v)) == pytest.approx(float(_cost(t)(t["x_blue"])), rel=1e-12)


def test_3dvar_check_grads_second_order(twin):
    t = twin
    x = t["x_b"] + t["B"].sigma * jax.random.normal(
        jax.random.PRNGKey(1), t["x_b"].shape, jnp.float64)
    check_grads(_cost(t), (x,), order=2, modes=("rev",))


@pytest.mark.parametrize("schedule", ["none", "uniform", "binomial"])
def test_3dvar_never_calls_model_and_is_schedule_independent(twin, schedule):
    t = twin
    # At the background every observation residual is non-zero, so a schedule
    # that dropped J_o would change both the value and the gradient.
    ref_val, ref_grad = jax.value_and_grad(_cost(t))(t["x_b"])
    J = _cost(t, model=_ExplodingModel(), checkpoint_schedule=schedule)
    val, grad = jax.jit(jax.value_and_grad(J))(t["x_b"])
    assert float(ref_val) > 1.0  # J_b = 0 at x_b: this is pure J_o
    assert float(val) == pytest.approx(float(ref_val), rel=1e-12)
    np.testing.assert_allclose(np.asarray(grad), np.asarray(ref_grad), rtol=1e-12, atol=0)


@pytest.mark.parametrize("bad", [1, -1, True, jnp.asarray(0)])
def test_3dvar_rejects_nonzero_or_nonstatic_time_index(twin, bad):
    t = twin
    obs = (t["obs"][0]._replace(time_index=bad),)
    with pytest.raises(ValueError, match="n_steps=0"):
        build_cost_fn(None, t["x_b"], obs, t["B"], t["spec"], t["background"],
                      dt=0.0, n_steps=0)


def test_incremental_4dvar_refuses_zero_steps(twin):
    t = twin
    with pytest.raises(ValueError, match="n_steps >= 1"):
        incremental_4dvar(None, t["background"], t["obs"], t["B"], t["spec"],
                          dt=0.0, n_steps=0, config=IncrementalConfig())
