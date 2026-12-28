"""Joint state + parameter estimation with the real ocean step: 3D-Var and 4D-Var twins (#2665).

The parameter is the background vertical diffusivity ``K_v`` [m^2/s].  The truth is the plain
model configured with ``_K_TRUE``; the first guess has a wrong start state AND a ``K_v`` three
times too large.  The control is (u, v, T, S, eta, K_v) through :func:`augment_state`, and the
builders, minimiser and observation operator are the ones state-only estimation uses.

- 4D-Var: the parameter acts through the model; ln K_v is the control (K_v > 0).
- 3D-Var: no model in the cost, so the parameter is seen only through the cross-covariance
  of :class:`ParamResponseB`: the background is a forecast made with the wrong K_v.

Each analysis is an explicit source of heat, salt and volume; its size is reported and the
budget of the run that starts from it closes with that term.
"""
import copy
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.da.background_error import DiagonalB, ParamResponseB
from legoesm.da.control_vector import (
    ParamModel,
    augment_state,
    build_control_spec,
    control_to_state,
    split_state,
    state_to_control,
)
from legoesm.da.cost_function import analysis_injection, build_vspace_cost_fn
from legoesm.da.minimizer import minimize_lbfgs
from legoesm.da.observation import DirectObsOperator, Observation
from tests.da.integration.test_ocean_4dvar_grids import (
    _BUDGET_RTOL,
    _DT,
    _OBSERVED,
    _SIGMA_O,
    _STEPS_PER_DAY,
    _check_gradient,
    _cost,
    _inventory_fn,
    _wet_masks,
    _window,
    ocean,  # noqa: F401  (fixture)
)

# With 1e-3 m^2/s the 16 m surface layer exchanges 6 % of its heat contrast per day with the layer
# below, so daily observations with a 0.1 K error see it.  (With the default, 1e-4, five days are
# too short: the same twin brings the error of ln K_v from 1.10 to 0.25 only.)
_K_TRUE = 1.0e-3
_K_FACTOR = 3.0        # first guess / truth, and the one-sigma prior range


def _truth(o):
    """The fixture with a plain model whose config has K_v = ``_K_TRUE`` (no augmented state)."""
    model = copy.copy(o["model"])
    model.config = model.config._replace(K_v=_K_TRUE)
    return dict(o, model=model)


def _joint(o, transform):
    """The fixture's twin with K_v in the control: first guess ``_K_FACTOR`` times the truth."""
    fields = tuple(e.field_name for e in o["spec"].entries)
    background = augment_state(o["background"], {"K_v": _K_FACTOR * _K_TRUE})
    spec = build_control_spec(background, fields=(*fields, "params"),
                              transforms={"params.K_v": transform},
                              wet_masks=_wet_masks(o["model"], background, fields))
    assert spec.entries[-1].field_name == "params.K_v" and spec.entries[-1].size == 1
    to_p = math.log if transform == "log" else float
    sigma_p = math.log(_K_FACTOR) if transform == "log" else (_K_FACTOR - 1.0) * _K_TRUE
    sigma = jnp.append(o["sigma"], sigma_p)
    return dict(o, model=ParamModel(o["model"]), background=background, spec=spec, sigma=sigma,
                B=DiagonalB(sigma=sigma), x_b=state_to_control(background, spec),
                x_t=jnp.append(o["x_t"], to_p(_K_TRUE)))


def _rmse(j, x, field):
    e = next(e for e in j["spec"].entries if e.field_name == field)
    d = (x - j["x_t"])[e.offset:e.offset + e.size]
    return float(jnp.sqrt(jnp.mean(d ** 2)))


def _check_analysis_budget(o, j, x_a, n_steps, label):
    """Unforced closed basin: inventory(run from the analysis) - inventory(background) = injected."""
    inv = _inventory_fn(o)
    injected = analysis_injection(j["x_b"], x_a, j["spec"], j["background"], inv)
    end, _ = jax.lax.scan(lambda s, _: (j["model"].step(s, _DT), None),
                          control_to_state(x_a, j["spec"], j["background"]), None, length=n_steps)
    before = np.asarray(inv(control_to_state(j["x_b"], j["spec"], j["background"])))
    gap = np.asarray(inv(end)) - before
    tol = _BUDGET_RTOL * np.abs(before)
    print(f"{label} analysis adds energy {injected[0]:.4e} J, salt {injected[1]:.4e} kg, volume "
          f"{injected[2]:.4e} m3 ({np.abs(injected / before)} of storage); residual {gap - injected} tol {tol}")
    assert np.all(np.abs(gap - injected) <= tol)
    assert np.all(np.abs(gap) > tol)       # without the source term the same budget does not close


@pytest.mark.parametrize("ocean, changes", [
    *[(grid, {"implicit_vertical_mixing": m}) for grid in ("latlon", "tripole", "mpas") for m in (True, False)],
    # Outside the shared tendency core (here: another pressure gradient) the lat-lon step tests K_v > 0.
    *[("latlon", {"implicit_vertical_mixing": m, "pgf_scheme": "smc03"}) for m in (True, False)],
], indirect=["ocean"])
def test_parameters_in_the_state_step_like_a_model_built_with_them(ocean, changes):  # noqa: F811
    """K_v and A_v (the default ``fields``) from the state = a model constructed with these values: nothing
    keeps an old copy."""
    model = copy.copy(ocean["model"])
    model.config = model.config._replace(**changes)
    start = control_to_state(ocean["x_t"], ocean["spec"], ocean["background"])

    def run(step, s):
        return jax.lax.scan(lambda c, _: (step(c, _DT), None), s, None, length=3)[0]

    base = run(model.step, start)
    for name, field in (("K_v", "T"), ("A_v", "u")):
        value = _K_FACTOR * getattr(model.config, name)
        joint, params = split_state(run(ParamModel(model).step, augment_state(start, {name: value})))
        built = type(model)(model.mesh if ocean["grid"] == "mpas" else model.grid, ocean["z"],
                            model.config._replace(**{name: value}))
        # Round-off, not bitwise: a traced value is not folded into the compiled step.
        for f, a, b in zip(joint._fields, joint, run(built.step, start), strict=True):
            # heat_residual [K m] is what rounding left out of T: its scale is the column's own heat
            scale = jnp.abs(joint.T.data).max() if f == "heat_residual" else None
            jax.tree.map(lambda x, y: np.testing.assert_allclose(
                x, y, rtol=0, atol=1e-13 * float(jnp.abs(y).max() if scale is None else scale)), a, b)
        assert type(joint) is type(start) and float(params[name]) == value
        a, b = getattr(joint, field).data, getattr(base, field).data
        assert float(jnp.abs(a - b).max()) > 1e-9 * float(jnp.abs(b).max())
    assert model.config.K_v == ocean["model"].config.K_v           # the caller's model is untouched
    with pytest.raises(ValueError, match="not among"):
        ParamModel(model).step(augment_state(start, {"g": 9.0}), _DT)


@pytest.mark.parametrize("days", [1, pytest.param(5, marks=pytest.mark.slow)])
@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_joint_gradient_matches_finite_differences(ocean, days):  # noqa: F811
    """The parameter on its own as well, d J / d ln K_v.  The observations are those of the plain
    model, so J_o = 0 at (true state, true K_v) also checks the augmented rollout."""
    obs, n_steps = _window(_truth(ocean), days)
    j = _joint(ocean, "log")
    J_b = 0.5 * float(jnp.sum(((j["x_t"] - j["x_b"]) / j["sigma"]) ** 2))
    assert abs(float(jax.jit(_cost(j, obs, n_steps))(j["x_t"])) - J_b) <= 1e-12 * J_b
    x0 = j["x_b"] + 0.5 * j["sigma"] * jax.random.normal(jax.random.PRNGKey(3), j["x_b"].shape, jnp.float64)
    only_k = jnp.zeros_like(x0).at[-1].set(j["sigma"][-1])
    _check_gradient(ocean, lambda f: _cost(_joint(f, "log"), obs, n_steps), x0, j["sigma"],
                    {"parameter": only_k})


@pytest.mark.slow
@pytest.mark.parametrize("ocean", ["latlon", "tripole"], indirect=True)
def test_4dvar_recovers_state_and_parameter(ocean):  # noqa: F811
    """On the tripolar grid one trial step of the minimiser blows the model up (K_v far too large, NaN cost)."""
    obs, n_steps = _window(_truth(ocean), 5)
    j = _joint(ocean, "log")
    J_v = jax.jit(jax.value_and_grad(_cost(j, obs, n_steps, build_vspace_cost_fn)))
    res = minimize_lbfgs(J_v, jnp.zeros_like(j["x_b"]), max_iter=50)
    x_a = j["x_b"] + j["B"].sqrt_multiply(res.x)
    k_a = math.exp(float(x_a[-1]))
    print(f"4D-Var J {float(res.history[0]):.4e} -> {float(res.fun):.4e} in {int(res.n_iter)} it; "
          f"K_v {_K_FACTOR * _K_TRUE:.3e} -> {k_a:.4e} (truth {_K_TRUE:.3e})")
    assert abs(math.log(k_a / _K_TRUE)) <= 0.1 * math.log(_K_FACTOR)
    for f in ("T", "S"):
        print(f"4D-Var {f}: rmse {_rmse(j, j['x_b'], f):.4e} -> {_rmse(j, x_a, f):.4e}")
        assert _rmse(j, x_a, f) <= 0.1 * _rmse(j, j["x_b"], f)
    _check_analysis_budget(ocean, j, x_a, n_steps, "4D-Var")


@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_3dvar_recovers_state_and_parameter(ocean):  # noqa: F811
    """The background is a one-day forecast from the true start state with the wrong K_v; over one day
    the state is close to linear in K_v, as the covariance assumes."""
    j, n_steps = _joint(ocean, "identity"), _STEPS_PER_DAY
    start = control_to_state(ocean["x_t"], ocean["spec"], ocean["background"])

    @jax.jit
    def forecast(k):
        s = jax.lax.scan(lambda c, _: (j["model"].step(c, _DT), None),
                         augment_state(start, {"K_v": k}), None, length=n_steps)[0]
        return state_to_control(s, j["spec"])

    k_b, s_p = _K_FACTOR * _K_TRUE, float(j["sigma"][-1])
    x_b = forecast(k_b)
    response = ((forecast(k_b + 0.5 * s_p) - forecast(k_b - 0.5 * s_p)) / s_p)[:-1, None]
    # Truth: the forecast with the true K_v plus a state error e ~ N(0, B_x) on T, S, eta (independent of
    # the start state, whose vertical contrasts set the response).
    sigma_x = 0.1 * j["sigma"][:-1]
    observed = jnp.concatenate([jnp.full(e.size, e.field_name in _OBSERVED) for e in j["spec"].entries[:-1]])
    e = jnp.where(observed, sigma_x, 0.0) * jax.random.normal(jax.random.PRNGKey(7), sigma_x.shape, jnp.float64)
    x_t = forecast(_K_TRUE).at[:-1].add(e)
    truth = control_to_state(x_t, j["spec"], j["background"])
    obs = tuple(Observation(values=getattr(truth, f).data,
                            errors=jnp.full(getattr(truth, f).data.shape, 0.2 * _SIGMA_O[f]),
                            time_index=0, operator=DirectObsOperator(f, (Ellipsis,)))
                for f in _OBSERVED)
    j.update(x_b=x_b, x_t=x_t)

    def analyse(response):
        B = ParamResponseB(DiagonalB(sigma_x), j["sigma"][-1:], response)
        J_v = build_vspace_cost_fn(None, x_b, obs, B, j["spec"], j["background"], dt=0.0, n_steps=0)
        res = minimize_lbfgs(jax.jit(jax.value_and_grad(J_v)), jnp.zeros_like(x_b), max_iter=100, ftol=0.0)
        assert bool(res.converged)
        return x_b + B.sqrt_multiply(res.x), res

    x_a, res = analyse(response)
    print(f"3D-Var J {float(res.history[0]):.4e} -> {float(res.fun):.4e} in {int(res.n_iter)} it; "
          f"K_v {k_b:.3e} -> {float(x_a[-1]):.4e} (truth {_K_TRUE:.3e})")
    assert abs(float(x_a[-1]) - _K_TRUE) <= 0.1 * (k_b - _K_TRUE)
    for f in ("T", "S"):
        print(f"3D-Var {f}: rmse {_rmse(j, x_b, f):.4e} -> {_rmse(j, x_a, f):.4e}")
        assert _rmse(j, x_a, f) <= 0.3 * _rmse(j, x_b, f)
    # Without the cross-covariance the observations carry no information on K_v.
    assert float(analyse(jnp.zeros_like(response))[0][-1]) == float(x_b[-1])
    _check_analysis_budget(ocean, j, x_a, _STEPS_PER_DAY, "3D-Var")
