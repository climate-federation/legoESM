"""Strong-constraint ocean 4D-Var through the REAL ocean step on three grids (#2665).

The generic builders (``build_cost_fn`` / ``build_vspace_cost_fn``) roll out the
model's ``step`` inside ``lax.scan`` with binomial checkpointing.  Grids (owner
ruling): lat-lon and synthetic tripolar (the lat-lon C-grid model, 8x16 cells, from
its own seeded scan carry) and MPAS (Voronoi level 2, 162 cells).  All: 3 levels,
500 m deep (H_bathy equal to the vertical-grid depth), dt = 300 s, unforced, fp64.

Checks (owner ruling: window >= 5 days, AD must match FD over the 5-day window):
- obs-time alignment: J_o vanishes at the truth (noiseless obs);
- adjoint gradient vs central finite differences at x_b + B^1/2 N(0, I)/2 (all
  control fields, so velocities are nonzero), |AD/FD - 1| <= 1e-6 (x64) along the
  steepest descent and two random directions, see ``_check_gradient``;
- twin: truth = background + N(0, B) on T, S, eta; noiseless daily full-field
  T, S, eta observations; v-space L-BFGS must cut J by >= 90 % and bring the
  initial T, S and eta each closer to the truth than the background.
"""
import copy
import math
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.da.background_error import DiagonalB  # noqa: E402
from legoesm.da.control_vector import (  # noqa: E402
    build_control_spec,
    control_to_state,
    state_to_control,
)
from legoesm.da.cost_function import (  # noqa: E402
    analysis_injection,
    build_cost_fn,
    build_vspace_cost_fn,
    build_weak_constraint_cost_fn,
    model_error_injections,
)
from legoesm.da.incremental import incremental_4dvar  # noqa: E402
from legoesm.da.minimizer import minimize_lbfgs  # noqa: E402
from legoesm.da.observation import DirectObsOperator, Observation  # noqa: E402

_DT = 300.0
_STEPS_PER_DAY = int(round(86400.0 / _DT))
_OBSERVED = ("T", "S", "eta")
# Background-error std (u, v [m/s], T [K], S [psu], eta [m]) and obs-error std.
_SIGMA_B = {"u": 0.05, "v": 0.05, "T": 0.5, "S": 0.1, "eta": 0.02}
_SIGMA_O = {"T": 0.1, "S": 0.02, "eta": 0.01}
_FD_TOL = 1e-6      # |FD/AD - 1|


def _make_model(name, z, land_lat=90.0):
    """(model, background carry, control fields) per grid; cells poleward of ``land_lat`` are land.

    ``latlon`` / ``tripole``: the lat-lon C-grid model on a regular lat-lon mesh, or
    on the same mesh with an active tripolar north fold (``create_synthetic_tripole``);
    background = the model's own seeded scan carry.  ``mpas``: the MPAS ocean on the
    level-2 Voronoi mesh (162 cells) with ``MPASOceanConfig()`` defaults; its state
    pytree is stable across a step, so the TKE-seeded rest state is the carry, and
    velocity is the edge-normal ``u`` (no ``v``)."""
    if name in ("latlon", "tripole"):
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.grids.tripole import create_synthetic_tripole
        from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
        from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
        from legoesm.ocean.state import LatLonCGridOceanConfig

        grid = (create_latlon_grid(n_lat=8, n_lon=16) if name == "latlon"
                else create_synthetic_tripole(n_lat=8, n_lon=16))
        config = LatLonCGridOceanConfig.from_flat(
            use_conservation_fixer=False, enable_runtime_checks=False,
            n_barotropic_substeps=2, differentiable_barotropic=True,
        )
        model = LatLonCGridOceanModel(grid, z, config)
        init = rest_state_latlon_cgrid_ocean(grid, z, land_lat_threshold=land_lat, H_max=500.0)
        model.prime_step_caches(init)
        return model, model.seed_scan_carry(init, _DT), ("u", "v", "T", "S", "eta")
    if name == "mpas":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
        from legoesm.ocean.init_mpas import rest_state_mpas_ocean
        from legoesm.ocean.mpas_config import MPASOceanConfig

        mesh = create_voronoi_mesh(subdivision_level=2)
        model = MPASOceanModel(mesh, z, MPASOceanConfig())
        init = rest_state_mpas_ocean(mesh, z, H_max=500.0, land_lat_threshold=land_lat)
        return model, model.seed_tke(init), ("u", "T", "S", "eta")
    raise ValueError(f"unknown grid {name!r}")


def _wet_masks(model, state, fields):
    cell = state.land_mask.data
    if hasattr(state, "u_mask"):
        face = {"u": state.u_mask.data, "v": state.v_mask.data}
    else:
        from legoesm.ocean.dynamics.mpas_partial_cell_helpers import compute_edge_mask
        face = {"u": compute_edge_mask(cell, model.mesh)}
    return {f: face.get(f, cell) for f in fields}


@pytest.fixture(scope="module")
def ocean(request):
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.ocean.vertical import create_ocean_z_star

    # x64 and the fp64 policy are scoped to this module's fixture and restored.
    x64_before = jax.config.jax_enable_x64
    policy_before = get_policy()
    jax.config.update("jax_enable_x64", True)
    set_policy(PrecisionPolicy.fp64())
    try:
        z = create_ocean_z_star(3, H_max=500.0)
        grid, land, _ = request.param.partition("+land")
        # "+land": polar caps poleward of 60 degrees are land (the default is all ocean).
        model, background, fields = _make_model(grid, z, 60.0 if land else 90.0)
        spec = build_control_spec(background, fields=fields,
                                  wet_masks=_wet_masks(model, background, fields))
        assert {e.field_name for e in spec.entries} == set(fields)
        sigma = jnp.concatenate([
            jnp.full(e.size, _SIGMA_B[e.field_name], dtype=jnp.float64)
            for e in spec.entries])
        x_b = state_to_control(background, spec)
        assert x_b.dtype == jnp.float64
        observed = jnp.concatenate([
            jnp.full(e.size, e.field_name in _OBSERVED) for e in spec.entries])
        x_t = x_b + jnp.where(observed, sigma, 0.0) * jax.random.normal(
            jax.random.PRNGKey(2665), x_b.shape, jnp.float64)
        yield dict(grid=grid, z=z, model=model, background=background, spec=spec,
                   B=DiagonalB(sigma=sigma), sigma=sigma, x_b=x_b, x_t=x_t)
    finally:
        set_policy(policy_before)
        jax.config.update("jax_enable_x64", x64_before)


def _window(o, days):
    """Noiseless daily full-field T, S, eta obs of the truth run over ``days``."""
    n_steps = days * _STEPS_PER_DAY
    truth0 = control_to_state(o["x_t"], o["spec"], o["background"])

    def body(c, _):
        c = o["model"].step(c, _DT)
        return c, tuple(getattr(c, f).data for f in _OBSERVED)

    _, traj = jax.lax.scan(body, truth0, None, length=n_steps)
    for f, arr in zip(_OBSERVED, traj):
        assert bool(jnp.all(jnp.isfinite(arr))), f"truth {f} not finite"
    obs = tuple(
        Observation(values=arr[k], errors=jnp.full(arr[k].shape, _SIGMA_O[f]),
                    time_index=k, operator=DirectObsOperator(f, (Ellipsis,)))
        # time_index k = state after k + 1 steps -> end of each day.
        for k in range(_STEPS_PER_DAY - 1, n_steps, _STEPS_PER_DAY)
        for f, arr in zip(_OBSERVED, traj))
    return obs, n_steps


def _cost(o, obs, n_steps, builder=build_cost_fn):
    return builder(o["model"], o["x_b"], obs, o["B"], o["spec"], o["background"],
                   _DT, n_steps, checkpoint_schedule="binomial")


def _check_gradient(o, cost_of, x0, s, extra=None):
    """AD against central differences (best of three steps): |AD/FD - 1| <= 1e-6 along every direction.

    The directions, in units of the error stds ``s``, are the steepest descent s^2 g / |s g| (what the
    minimiser follows, the usual 4D-Var gradient test), ``extra``, and two random ones.  Random direction 1
    is nearly orthogonal to g on the lat-lon grids, and the limiter of the default tracer advection has
    kinks: along x0 + t d (one day) dJ/dt jumps by 7e-6 of its rms |s g| every 2e-6 in t, so no difference
    quotient resolves 1e-6 of that small g.d.  With centred advection the jumps are gone, so the lat-lon
    grids take both random directions there as well and leave out only direction 1 with the limiter.
    MPAS has no centred scheme and needs none.  ``cost_of(o)`` builds J for a fixture.
    """
    missed, coarse, fine = {}, (1e-2, 1e-3, 1e-4), (1e-4, 1e-5, 1e-6)

    def random(*seeds):
        return {f"random {i}": (s * jax.random.normal(jax.random.PRNGKey(i), x0.shape, jnp.float64), fine)
                for i in seeds}

    def check(label, cost, dirs):
        J_jit, (val, g) = jax.jit(cost), jax.jit(jax.value_and_grad(cost))(x0)
        assert bool(jnp.isfinite(val)) and float(val) > 0.0 and bool(jnp.all(jnp.isfinite(g)))
        for name, (d, steps) in {"descent": (s * s * g / jnp.linalg.norm(s * g), coarse), **dirs}.items():
            ad = float(jnp.dot(g, d))
            rel = min(abs((float(J_jit(x0 + e * d)) - float(J_jit(x0 - e * d))) / (2 * e * ad) - 1.0) for e in steps)
            print(f"{o['grid']}{label} {name}: AD={ad:.8e} |FD/AD - 1|={rel:.2e}")
            if not rel <= _FD_TOL:
                missed[name + label] = rel

    extra = {name: (d, coarse) for name, d in (extra or {}).items()}
    if o["grid"] == "mpas":
        check("", cost_of(o), {**extra, **random(1, 2)})
    else:
        check("", cost_of(o), {**extra, **random(2)})
        model = copy.copy(o["model"])
        model.config = model.config._replace(tracer_advection="centered")
        check(", centred advection", cost_of(dict(o, model=model)), random(1, 2))
    assert not missed, missed


@pytest.mark.parametrize("days", [1, pytest.param(5, marks=pytest.mark.slow)])
@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_4dvar_adjoint_matches_finite_differences(ocean, days):
    o = ocean
    obs, n_steps = _window(o, days)
    J = _cost(o, obs, n_steps)
    J_jit = jax.jit(J)
    # Obs-time alignment: noiseless obs of the truth run -> J_o(x_t) ~ 0, which a
    # one-step misalignment between obs labels and the rollout would break.
    J_b_t = 0.5 * float(jnp.sum(((o["x_t"] - o["x_b"]) / o["sigma"]) ** 2))
    J_o_t = float(J_jit(o["x_t"])) - J_b_t
    print(f"{o['grid']} days={days} J(x_b)={float(J_jit(o['x_b'])):.6e} J_o(x_t)={J_o_t:.3e}")
    assert abs(J_o_t) <= 1e-12 * float(J_jit(o["x_b"]))
    # Linearise away from rest: half a B^1/2 draw on every control field (velocity included),
    # so velocities and the J_b gradient are nonzero.
    x0 = o["x_b"] + 0.5 * o["sigma"] * jax.random.normal(
        jax.random.PRNGKey(3), o["x_b"].shape, jnp.float64)
    _check_gradient(o, lambda f: _cost(f, obs, n_steps), x0, o["sigma"])


@pytest.mark.slow
@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_4dvar_twin_5day(ocean):
    o = ocean
    obs, n_steps = _window(o, 5)
    J_v = jax.jit(jax.value_and_grad(_cost(o, obs, n_steps, build_vspace_cost_fn)))
    v0 = jnp.zeros_like(o["x_b"])
    J0, _ = J_v(v0)
    res = minimize_lbfgs(J_v, v0, max_iter=50)
    print(f"{o['grid']} J0={float(J0):.6e} J_a={float(res.fun):.6e} iters={int(res.n_iter)} "
          f"line_search_failed={bool(res.line_search_failed)}")
    assert float(res.fun) <= 0.1 * float(J0)
    x_a = o["x_b"] + o["B"].sqrt_multiply(res.x)
    for e in o["spec"].entries:
        if e.field_name not in _OBSERVED:
            continue
        sl = slice(e.offset, e.offset + e.size)
        rmse_a = float(jnp.sqrt(jnp.mean((x_a[sl] - o["x_t"][sl]) ** 2)))
        rmse_b = float(jnp.sqrt(jnp.mean((o["x_b"][sl] - o["x_t"][sl]) ** 2)))
        print(f"{o['grid']} {e.field_name}: rmse_b={rmse_b:.4e} rmse_a={rmse_a:.4e}")
        assert rmse_a < rmse_b, e.field_name


# --- Weak constraint (lat-lon, 5-day window, K = 5 one-day sub-windows) -----------
_K = 5
_Q_OVER_B = 0.1  # model-error std per sub-window, as a fraction of sigma_b


def _weak_setup(o):
    """Truth with known model-error jumps q_true ~ N(0, Q) at day boundaries; obs
    generated by an independent sub-window loop (not the library's indexed step)."""
    n_state = o["x_b"].size
    sigma_q = _Q_OVER_B * o["sigma"]
    q_true = sigma_q * jax.random.normal(jax.random.PRNGKey(17), (_K - 1, n_state), jnp.float64)
    L = _STEPS_PER_DAY

    def body(c, _):
        c = o["model"].step(c, _DT)
        return c, tuple(getattr(c, f).data for f in _OBSERVED)

    s = control_to_state(o["x_t"], o["spec"], o["background"])
    trajs = []
    for k in range(_K):
        if k:
            s = control_to_state(state_to_control(s, o["spec"]) + q_true[k - 1], o["spec"], s)
        s, tr = jax.lax.scan(body, s, None, length=L)
        trajs.append(tr)
    obs = tuple(
        Observation(values=tr[L - 1], errors=jnp.full(tr[L - 1].shape, _SIGMA_O[f]),
                    time_index=k * L + L - 1, operator=DirectObsOperator(f, (Ellipsis,)))
        for k, tr3 in enumerate(trajs) for f, tr in zip(_OBSERVED, tr3))
    for ob in obs:
        assert bool(jnp.all(jnp.isfinite(ob.values)))
    J = build_weak_constraint_cost_fn(
        o["model"], o["x_b"], obs, o["B"], DiagonalB(sigma=sigma_q), o["spec"],
        o["background"], _DT, _K * L, _K, checkpoint_schedule="binomial")
    return J, obs, q_true, sigma_q, s


@pytest.mark.parametrize("field, copy", [("T", "T_before"), ("u", "uu_b"), ("eta", "eta_rk3_after")])
def test_model_error_refuses_a_state_with_a_second_copy(field, copy):
    from collections import namedtuple

    from legoesm.da.cost_function import apply_model_error
    from legoesm.ocean.state import LatLonCGridOceanState

    assert {field, copy} <= set(LatLonCGridOceanState._fields)
    State = namedtuple("State", (field, copy))
    spec = build_control_spec(State(jnp.zeros(2), None), fields=(field,))
    assert apply_model_error(State(jnp.zeros(2), None), jnp.ones(2), spec)[0].tolist() == [1.0, 1.0]
    with pytest.raises(NotImplementedError, match=copy):
        apply_model_error(State(jnp.zeros(2), jnp.zeros(2)), jnp.ones(2), spec)
    # The initial increment of strong-constraint 4D-Var, for an ocean state (it has H_bathy).
    Ocean = namedtuple("Ocean", (field, copy, "H_bathy"))
    with pytest.raises(NotImplementedError, match=copy):
        build_cost_fn(None, jnp.zeros(2), (), None, spec, Ocean(jnp.zeros(2), jnp.zeros(2), None), _DT, 1)


def test_which_ocean_controls_a_model_run_accepts():
    from collections import namedtuple
    from types import SimpleNamespace

    from legoesm.da.control_vector import augment_state
    from legoesm.da.cost_function import check_ocean_control

    Ocean = namedtuple("Ocean", ("v", "T", "T_before", "land_mask", "v_mask", "H_bathy"))
    state = Ocean(jnp.zeros((3, 1)), jnp.ones((2, 1)), None, jnp.array([[1.0], [0.0]]),
                  jnp.zeros((3, 1)), jnp.ones((2, 1)))
    joint = augment_state(state, {"K_v": 1e-4})
    # Parameters alone need no wet mask, a field on a basin with land does.
    check_ocean_control(build_control_spec(joint, fields=("params",)), joint)
    on_land = build_control_spec(joint, fields=("T", "params"))

    def check():
        check_ocean_control(on_land, joint)

    for run in (check, jax.jit(check)):
        with pytest.raises(ValueError, match="land"):
            run()
    # Cells or faces stored twice: v of a doubly periodic box, cyclic overlap columns, a stored pivot row.
    box = state._replace(land_mask=jnp.ones((2, 1)), v_mask=jnp.ones((3, 1)))
    spec_T = build_control_spec(box, fields=("T",))
    check_ocean_control(spec_T, box)
    for spec, model in ((build_control_spec(box, fields=("v",)), None),
                        (spec_T, SimpleNamespace(config=SimpleNamespace(ew_cyclic_overlap=True))),
                        (spec_T, SimpleNamespace(grid=SimpleNamespace(fold=SimpleNamespace(pivot_row_stored=True))))):
        with pytest.raises(NotImplementedError, match="twice"):
            check_ocean_control(spec, box, model)
    # Topography: column 2 ends at level 1 of 2, so a mask without levels lets increments in below the floor.
    deep = box._replace(T=jnp.ones((2, 2)))
    model = SimpleNamespace(z_coord=SimpleNamespace(is_active=jnp.array([[True, True], [True, False]])))
    for masks in (None, {"T": jnp.ones(2)}):
        with pytest.raises(ValueError, match="sea floor"):
            check_ocean_control(build_control_spec(deep, fields=("T",), wet_masks=masks), deep, model)
    full = build_control_spec(deep, fields=("T",), wet_masks={"T": model.z_coord.is_active})
    check_ocean_control(full, deep, model)
    jax.jit(lambda wet: check_ocean_control(full._replace(wet=wet), deep, model))(full.wet)
    # 3D-Var of a restart that carries T_before runs no step, and its heat source is reported.
    restart = box._replace(T_before=box.T)
    added = analysis_injection(jnp.ones(2), 3.0 * jnp.ones(2), build_control_spec(restart, fields=("T",)),
                               restart, lambda s: (jnp.sum(s.T),))
    assert added.tolist() == [4.0]


def test_one_subwindow_has_no_increment_to_refuse():
    """K = 1 is the strong-constraint cost, also for a state the increments are refused on."""
    from collections import namedtuple
    from types import SimpleNamespace

    State = namedtuple("State", ("T", "T_before"))
    x_b, state = jnp.zeros(2), State(jnp.zeros(2), jnp.zeros(2))
    spec, B = build_control_spec(state, fields=("T",)), DiagonalB(sigma=jnp.ones(2))
    model = SimpleNamespace(step=lambda s, dt: s._replace(T=2.0 * s.T))
    obs = (Observation(values=jnp.ones(2), errors=jnp.ones(2), time_index=1,
                       operator=DirectObsOperator("T", (Ellipsis,))),)
    args = (spec, state, 1.0, 2)
    J_w = build_weak_constraint_cost_fn(model, x_b, obs, B, B, *args, 1)
    x = jnp.array([0.3, -0.2])
    assert float(J_w(x)) == float(build_cost_fn(model, x_b, obs, B, *args)(x)) > 0.0


def test_weak_constraint_rejects_uneven_subwindows():
    with pytest.raises(ValueError, match="multiple of n_subwindows"):
        # Rejected before the model, covariances or spec are touched.
        build_weak_constraint_cost_fn(None, jnp.zeros(3), (), None, None,
                                      None, None, _DT, 10, 3)


@pytest.mark.slow
@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_weak_constraint_q0_equals_strong_constraint(ocean):
    o = ocean
    J_w, obs, _, _, _ = _weak_setup(o)
    J_s = _cost(o, obs, _K * _STEPS_PER_DAY)
    x0 = o["x_b"] + 0.5 * o["sigma"] * jax.random.normal(
        jax.random.PRNGKey(3), o["x_b"].shape, jnp.float64)
    xw = jnp.concatenate([x0, jnp.zeros((_K - 1) * x0.size)])
    vw, gw = jax.jit(jax.value_and_grad(J_w))(xw)
    vs, gs = jax.jit(jax.value_and_grad(J_s))(x0)
    print(f"{o['grid']} weak q=0 J={float(vw):.15e} strong J={float(vs):.15e}")
    assert float(vw) == pytest.approx(float(vs), rel=1e-12)
    rel = float(jnp.linalg.norm(gw[:x0.size] - gs) / jnp.linalg.norm(gs))
    print(f"x0-gradient rel diff = {rel:.3e}")
    assert rel <= 1e-12


@pytest.mark.slow
@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_weak_constraint_truth_has_zero_obs_cost_and_gradient_matches_fd(ocean):
    o = ocean
    J_w, _, q_true, sigma_q, _ = _weak_setup(o)
    J_jit = jax.jit(J_w)
    # Alignment of the library's increment timing with the independent truth loop.
    x_true = jnp.concatenate([o["x_t"], q_true.ravel()])
    J_prior = 0.5 * float(jnp.sum(((o["x_t"] - o["x_b"]) / o["sigma"]) ** 2)
                          + jnp.sum((q_true / sigma_q) ** 2))
    J_o_t = float(J_jit(x_true)) - J_prior
    print(f"{o['grid']} weak J_o(truth)={J_o_t:.3e}")
    assert abs(J_o_t) <= 1e-12 * float(J_jit(jnp.concatenate([o["x_b"], 0 * q_true.ravel()])))
    s_all = jnp.concatenate([o["sigma"], jnp.tile(sigma_q, _K - 1)])
    x0 = jnp.concatenate([
        o["x_b"] + 0.5 * o["sigma"] * jax.random.normal(jax.random.PRNGKey(3), o["x_b"].shape),
        (sigma_q * jax.random.normal(jax.random.PRNGKey(4), q_true.shape)).ravel()])
    _check_gradient(o, lambda f: _weak_setup(f)[0], x0, s_all)


@pytest.mark.slow
@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_weak_constraint_twin_beats_strong(ocean):
    o = ocean
    J_w, obs, q_true, sigma_q, _ = _weak_setup(o)
    n = o["x_b"].size
    s_all = jnp.concatenate([o["sigma"], jnp.tile(sigma_q, _K - 1)])
    x_bw = jnp.concatenate([o["x_b"], jnp.zeros((_K - 1) * n)])

    # Same v-space preconditioning for both: x = x_b + sigma * v, J_prior = |v|^2 / 2.
    def Jv_weak(v):
        return J_w(x_bw + s_all * v)

    J_s = _cost(o, obs, _K * _STEPS_PER_DAY, build_vspace_cost_fn)
    res_w = minimize_lbfgs(jax.jit(jax.value_and_grad(Jv_weak)), jnp.zeros(_K * n), max_iter=50)
    res_s = minimize_lbfgs(jax.jit(jax.value_and_grad(J_s)), jnp.zeros(n), max_iter=50)
    Jo_w = float(res_w.fun) - 0.5 * float(jnp.sum(res_w.x ** 2))
    Jo_s = float(res_s.fun) - 0.5 * float(jnp.sum(res_s.x ** 2))
    q_a = (s_all * res_w.x)[n:].reshape(_K - 1, n)
    rmse_qa = float(jnp.sqrt(jnp.mean((q_a - q_true) ** 2)))
    rmse_q0 = float(jnp.sqrt(jnp.mean(q_true ** 2)))
    print(f"{o['grid']} J_o weak={Jo_w:.6e} strong={Jo_s:.6e}; q rmse analysis={rmse_qa:.4e} zero={rmse_q0:.4e}")
    assert Jo_w < Jo_s
    assert rmse_qa < rmse_q0


# Energy after a start from grid-scale noise swings by up to 4e15 J (8 J/m2, 2.3e-10 of the heat).
# Hypothesis: the moving sea surface stores it, plus the centred flux of a density that is not
# quadratic in T and S.  This caps the swing (and any leak above 2e-5 W/m2 in five days);
# test_energy_of_a_noisy_ocean_has_no_trend bounds a slow drift.  Salt and volume keep _BUDGET_RTOL.
_NOISY_ENERGY_RTOL = 3e-10
_BUDGET_RTOL = 1e-12  # measured own non-conservation over 5 days: 5-6e-14 of storage


def _rho_cp(o):
    """The run's own rho_0 and c_p (MPASOceanConfig carries no heat capacity of its own)."""
    c = o["model"].config
    return (c.rho_0, constants.c_sw) if o["grid"] == "mpas" else (c.constants.rho_0, c.constants.c_sw)


def _noisy_tol(storage):
    """Tolerance of (energy, salt, volume) for a run from a noisy state."""
    return jnp.asarray([_NOISY_ENERGY_RTOL, _BUDGET_RTOL, _BUDGET_RTOL]) * jnp.abs(storage)


def _inventory_fn(o):
    """(energy [J], salt [kg], volume [m^3])."""
    from legoesm.ocean.budgets import ocean_inventory
    from legoesm.ocean.eos import make_eos_fn

    c = o["model"].config

    rho_0, c_p = _rho_cp(o)
    grid = o["model"].mesh if o["grid"] == "mpas" else o["model"].grid
    return lambda s: ocean_inventory(s, o["z"], grid_type=o["grid"], grid=grid,
                                     rho_0=float(rho_0), c_p=float(c_p), g_val=float(c.g),
                                     eos_fn=make_eos_fn(c.eos, c.eos_linear))


@pytest.mark.parametrize("ocean", ["latlon", "mpas"], indirect=True)
def test_energy_of_a_noisy_ocean_has_no_trend(ocean):
    """Unforced ocean from grid-scale noise, four days: the energy of days 3 and 4
    equals that of days 1 and 2 (the swing averages out, a leak does not)."""
    from legoesm import constants
    o = ocean
    model = o["model"]
    noise = jax.random.normal(jax.random.PRNGKey(5), o["x_b"].shape, jnp.float64)
    state = control_to_state(o["x_b"] + o["sigma"] * noise, o["spec"], o["background"])
    inventory, step = _inventory_fn(o), jax.jit(lambda s: model.step(s, _DT))
    every = _STEPS_PER_DAY // 4
    energy = []
    for n in range(4 * _STEPS_PER_DAY):
        state = step(state)
        if (n + 1) % every == 0:
            energy.append(inventory(state)[0])
    energy = jnp.asarray(energy)
    trend = float(jnp.mean(energy[8:]) - jnp.mean(energy[:8])) / (
        2.0 * 86400.0 * 4.0 * jnp.pi * constants.R_earth ** 2)
    print(o["grid"], "energy trend", trend, "W/m2")
    assert abs(trend) < 2e-5


@pytest.mark.slow
@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_weak_constraint_budget_closes_with_injection_as_source(ocean):
    """Unforced, closed basin, fixer off: in = out = 0, so per quantity
    d(storage) = sum_k injected_k to round-off; without the injection term the
    same closure check fails."""
    import numpy as np

    o = ocean
    _, _, q_true, _, s_end_truth = _weak_setup(o)
    inv = _inventory_fn(o)
    x_true = jnp.concatenate([o["x_t"], q_true.ravel()])
    per_sub, s_end = model_error_injections(
        o["model"], x_true, o["spec"], o["background"], _DT, _K * _STEPS_PER_DAY, _K, inv)
    # The diagnostic's trajectory is the independent truth loop's trajectory.
    np.testing.assert_array_equal(np.asarray(s_end.T.data), np.asarray(s_end_truth.T.data))
    store0 = np.asarray(inv(control_to_state(o["x_t"], o["spec"], o["background"])))
    store1 = np.asarray(inv(s_end))
    injected = per_sub.sum(axis=0)
    residual = store1 - store0 - injected          # in - out = 0 here
    without = store1 - store0                       # correction term left out
    tol = np.asarray(_noisy_tol(store0))
    for name, r, w, inj_k, t_ in zip(("energy_J", "salt_kg", "volume_m3"), residual, without,
                                     per_sub.T, tol):
        print(f"{o['grid']} {name}: injected per sub-window {inj_k} total {inj_k.sum():.6e}; "
              f"residual {r:.3e} (tol {t_:.3e}); without injection {w:.3e} "
              f"({abs(w) / t_:.1e} x tol)")
    assert np.all(np.abs(residual) <= tol), residual
    # Leaving the correction term out: the same closure check fails for every quantity.
    assert np.all(np.abs(without) > tol), without


@pytest.mark.parametrize("ocean", ["latlon", "tripole", "mpas"], indirect=True)
def test_analysis_increment_is_an_explicit_budget_source(ocean):
    """Unforced, closed basin: a run from the analysis minus the background inventory is what the
    increment added.  An eta-only increment adds volume at the mean temperature and salinity of the
    column it stretches (z*: every layer grows by the same factor); lifting it is 6e-5 of its heat."""
    import numpy as np

    o, inv = ocean, _inventory_fn(ocean)
    before = np.asarray(inv(control_to_state(o["x_b"], o["spec"], o["background"])))
    # The inventory's own size and units: the whole sphere, 500 m deep, 35 g/kg, T a function of depth.
    (rho_0, c_p), volume = _rho_cp(o), 4.0 * math.pi * constants.R_earth ** 2 * 500.0
    dz, T = o["z"].dz_ref, o["background"].T.data
    T_mean = float(jnp.sum(T.reshape(-1, dz.size)[0] * dz) / jnp.sum(dz))
    np.testing.assert_allclose(before, [rho_0 * c_p * T_mean * volume, 35.0e-3 * rho_0 * volume, volume], rtol=1e-3)
    injected = analysis_injection(o["x_b"], o["x_t"], o["spec"], o["background"], inv)
    end = jax.lax.scan(lambda s, _: (o["model"].step(s, _DT), None),
                       control_to_state(o["x_t"], o["spec"], o["background"]), None, length=12)[0]
    gap = np.asarray(inv(end)) - before
    print(f"{o['grid']} analysis adds (energy J, salt kg, volume m3) {injected}; residual {gap - injected}")
    assert np.all(np.abs(gap - injected) <= _BUDGET_RTOL * before)
    assert np.all(np.abs(gap) > _BUDGET_RTOL * before)      # left out, the budget does not close

    e = next(e for e in o["spec"].entries if e.field_name == "eta")
    only_eta = o["x_b"].at[e.offset:e.offset + e.size].set(o["x_t"][e.offset:e.offset + e.size])
    d_eta = analysis_injection(o["x_b"], only_eta, o["spec"], o["background"], inv)
    np.testing.assert_allclose(d_eta[0] / d_eta[2], before[0] / before[2], rtol=1e-4)
    np.testing.assert_allclose(d_eta[1] / d_eta[2], before[1] / before[2], rtol=1e-6)
    assert abs(d_eta[2]) > 1e-9 * before[2]


@pytest.mark.parametrize("ocean", ["latlon+land", "tripole+land", "mpas+land"], indirect=True)
def test_increments_on_land_never_reach_the_ocean(ocean):
    """The control vector covers land cells and closed faces too.  Through ``wet_masks``, increments there
    change nothing, get a zero gradient, and leave the budget closed (0.5 h windows, K = 2)."""
    import numpy as np

    o, n, K = ocean, 6, 2
    wet = jnp.concatenate([m.ravel() for m in o["spec"].wet]).astype(jnp.float64)
    assert 0 < int(wet.sum()) < wet.size
    noise = o["sigma"] * jax.random.normal(jax.random.PRNGKey(5), (K, wet.size), jnp.float64)
    inv = _inventory_fn(o)

    def run(amp_dry):
        amp = jnp.where(wet > 0, 1.0, amp_dry)
        x = jnp.concatenate([o["x_b"] + amp * noise[0], amp * noise[1]])
        inj, end = model_error_injections(o["model"], x, o["spec"], o["background"], _DT, K * n, K, inv)
        start = control_to_state(x[:wet.size], o["spec"], o["background"])
        return np.asarray(state_to_control(end, o["spec"])), inj.sum(0), np.asarray(inv(start)), np.asarray(inv(end))

    for wet_ in (None, (None,) + o["spec"].wet[1:]):
        spec_ = o["spec"]._replace(wet=wet_)
        for refused in (
                lambda: model_error_injections(o["model"], jnp.tile(o["x_b"], K), spec_,
                                               o["background"], _DT, K * n, K, inv),
                lambda: build_cost_fn(o["model"], o["x_b"], (), o["B"], spec_, o["background"], _DT, n),
                lambda: build_vspace_cost_fn(o["model"], o["x_b"], (), o["B"], spec_, o["background"], _DT, n),
                lambda: incremental_4dvar(o["model"], o["background"], (), o["B"], spec_, _DT, n)):
            with pytest.raises(ValueError, match="land or closed faces"):
                refused()
    (x_dry, inj, s0, s1), (x_ref, *_) = run(1.0), run(0.0)
    w = np.asarray(wet) > 0
    np.testing.assert_array_equal(x_dry[w], x_ref[w])
    residual = s1 - s0 - inj
    print(f"{o['grid']} land budget residual {residual} injected {inj}")
    assert np.all(np.abs(residual) <= _noisy_tol(s0)), residual

    def out(x):
        s = jax.lax.scan(lambda c, _: (o["model"].step(c, _DT), None),
                         control_to_state(x, o["spec"], o["background"]), None, length=n)[0]
        return jnp.vdot(noise[1] / o["sigma"] * wet, state_to_control(s, o["spec"]) / o["sigma"])

    g = np.asarray(jax.jit(jax.grad(out))(o["x_b"] + noise[0]))
    assert np.all(np.isfinite(g)) and np.abs(g[w]).max() > 0.0
    np.testing.assert_array_equal(g[~w], 0.0)
