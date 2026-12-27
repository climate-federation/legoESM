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

from legoesm.core.precision import (
    PrecisionPolicy, clear_module_overrides, get_policy, set_policy)
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.ocean import conservation
from legoesm.ocean.conservation import ocean_conservation_fixer
from legoesm.ocean.dynamics.ocean_model import OceanModel
from legoesm.ocean.init import rest_state_ocean
from legoesm.ocean.state import OceanConfig
from legoesm.ocean.tracer_remainder import whole
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")


@pytest.fixture
def policy():
    old = get_policy()
    yield lambda name: set_policy(getattr(PrecisionPolicy, name)())
    clear_module_overrides()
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
        # the tracer is T + T_lo, S + S_lo: what fp32 dropped counts
        return np.asarray(getattr(whole(s), tracer).data, np.float64)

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


def _moving_ocean(grid_dtype):
    grid = create_cubed_sphere(12, gnomonic="ed", dtype=grid_dtype)
    z = create_ocean_z_star(8, H_max=4000.0)
    cfg = OceanConfig(barotropic_staggering="fv3_duo", n_barotropic_substeps=30,
                      use_conservation_fixer=True)
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    wave = jnp.cos(grid.lat) ** 2 * jnp.sin(3 * grid.lon) * st.land_mask.data
    st = st._replace(S=st.S.replace(data=st.S.data + 0.3 * wave[..., None]),
                     T=st.T.replace(data=st.T.data + 2.0 * wave[..., None]),
                     eta=st.eta.replace(data=0.1 * wave))
    st = jax.tree.map(lambda x: x.astype(jnp.float32) if isinstance(x, jax.Array)
                      and jnp.issubdtype(x.dtype, jnp.floating) else x, st)
    return grid, z, cfg, st


def test_model_step_stores_closed_salt_and_volume(policy):
    """The full cube step, whose S and eta reach the fixer in float64: the
    STORED fp32 state must keep global salt and volume on every step.  Fails if
    the fixer closes in the step's working dtype and the store rounds after it."""
    policy("mixed")
    grid, z, cfg, st = _moving_ocean(jnp.float64)
    model = OceanModel(grid, z, cfg)
    area = np.asarray(grid.area, np.float64) * np.asarray(st.land_mask.data, np.float64)
    for _ in range(5):
        new = model.step(st, 600.0)
        assert new.S.data.dtype == new.eta.data.dtype == jnp.float32
        err, q_max, _ = _budget(grid, z, cfg, st, new, new, "S")
        eta0, eta1 = (np.asarray(s.eta.data) for s in (st, new))
        dvol = np.sum(area * (eta1.astype(np.float64) - eta0.astype(np.float64)))
        q_vol = np.max(area * np.spacing(np.abs(eta1)).astype(np.float64))
        assert abs(err) <= 2.0 * q_max, (err, q_max)
        assert abs(dvol) <= 2.0 * q_vol, (dvol, q_vol)
        st = new
    assert np.max(np.abs(np.asarray(st.u.data))) > 0


def test_wide_heat_is_rounded_only_without_a_residual_slot(policy):
    """float64 T from a wide step: left wide when ``heat_residual`` will bank
    the rounding, closed in the stored fp32 when nothing else would."""
    policy("mixed")
    grid, z, cfg, st, new = _case(jnp.float32)
    wide = new._replace(T=new.T.replace(data=new.T.data.astype(jnp.float64) + 1e-9))
    assert ocean_conservation_fixer(wide, st, grid, z, cfg).T.data.dtype == jnp.float64
    bare_old, bare_new = st._replace(heat_residual=None), wide._replace(heat_residual=None)
    fx = jax.jit(lambda a, b: ocean_conservation_fixer(a, b, grid, z, cfg))(bare_new, bare_old)
    assert fx.T.data.dtype == jnp.float32
    err, q_max, _ = _budget(grid, z, cfg, st, new, fx, "T")
    assert abs(err) <= 2.0 * q_max, (err, q_max)


def test_fp32_policy_budgets_stay_below_one_fp32_step_of_the_total(policy):
    """Policy fp32 with x64 on (``run_omip.py --precision fp32``): eta reaches
    the fixer in float64 and keeps its heat and salt sums there.  Sums done in
    fp32 miss by whole fp32 steps of the global total (~1e12 K m^3, ~9e12 psu
    m^3), so one step bounds every call.  NOT a closure bound: the uniform
    correction's rounding bias remains under this policy (#2985)."""
    policy("fp32")
    grid, z, cfg, st = _moving_ocean(jnp.float32)
    model = OceanModel(grid, z, cfg)
    area = np.asarray(grid.area, np.float64)
    worst = {"T": 0.0, "S": 0.0}
    for _ in range(20):
        new = model.step(st, 600.0)
        for tracer in worst:
            err, _, total = _budget(grid, z, cfg, st, new, new, tracer)
            if tracer == "T":
                err += np.sum(area * (np.asarray(new.heat_residual.data, np.float64)
                                      - np.asarray(st.heat_residual.data, np.float64)))
            worst[tracer] = np.maximum(worst[tracer], abs(err) / float(np.spacing(np.float32(total))))
        st = new
    assert worst["T"] < 1.0 and worst["S"] < 1.0, worst


def test_fp32_policy_keeps_an_unchanged_state_that_arrives_wider(policy):
    """Policy fp32 with x64 on: the step hands in float64 fields.  Nothing
    changed, so the fixer must change nothing; a float32 old thickness against
    a float64 corrected one used to give a false heat and salt target."""
    policy("fp32")
    grid, z, cfg, st, new = _case(jnp.float32)
    st = new                                      # nonzero eta, still float32
    wide = st._replace(**{f: getattr(st, f).replace(
        data=getattr(st, f).data.astype(jnp.float64)) for f in ("T", "S", "eta")})
    fx = ocean_conservation_fixer(wide, st, grid, z, cfg)
    for f in ("T", "S", "eta"):
        np.testing.assert_array_equal(getattr(fx, f).data, getattr(st, f).data, err_msg=f)


def test_fp32_storage_with_fp64_compute_closes(policy):
    """The step casts the state up; the budgets must still close in the
    float32 the model keeps."""
    policy("fp32")
    set_policy(PrecisionPolicy(storage=jnp.float32, compute=jnp.float64,
                               accumulate=jnp.float64, control=jnp.float64))
    worst = _worst_step_errors()
    assert all(w <= 2.0 for w in worst.values()), worst


def _omip_precision(mode):
    from scripts.run.run_omip import apply_run_precision, parse_args
    apply_run_precision(parse_args(["--grid", "cubed_sphere", "--precision", mode]))


def _worst_step_errors(n_steps=5):
    """Largest per-step change of stored heat (T + residual), salt and volume,
    in storage quanta of one cell, computed in NumPy float64."""
    grid, z, cfg, st = _moving_ocean(jnp.float32)
    model = OceanModel(grid, z, cfg)
    area = np.asarray(grid.area, np.float64) * np.asarray(st.land_mask.data, np.float64)
    worst = {"T": 0.0, "S": 0.0, "eta": 0.0}
    for _ in range(n_steps):
        new = model.step(st, 600.0)
        for tracer in ("T", "S"):
            err, q, _ = _budget(grid, z, cfg, st, new, new, tracer)
            if tracer == "T":
                err += np.sum(area * (np.asarray(new.heat_residual.data, np.float64)
                                      - np.asarray(st.heat_residual.data, np.float64)))
            worst[tracer] = np.maximum(worst[tracer], abs(err) / q)
        eta0, eta1 = (np.asarray(s.eta.data) for s in (st, new))
        dvol = np.sum(area * (eta1.astype(np.float64) - eta0.astype(np.float64)))
        worst["eta"] = np.maximum(worst["eta"], abs(dvol) / np.max(
            area * np.spacing(np.abs(eta1)).astype(np.float64)))
        assert new.T.data.dtype == new.S.data.dtype == new.eta.data.dtype == jnp.float32
        st = new
    return worst


def test_omip_fp32_run_closes_heat_salt_and_volume(policy):
    """#2985: with ``run_omip.py --precision fp32`` the stored fp32 state keeps
    global heat, salt and volume to two cell quanta on every step."""
    _omip_precision("fp32")
    worst = _worst_step_errors()
    assert all(w <= 2.0 for w in worst.values()), worst


@pytest.mark.parametrize("grow", [1 + 1e-6, np.nan])
def test_omip_fp32_budget_check_sees_a_planted_leak(policy, monkeypatch, grow):
    """Control for the test above: a few-ulp leak, or a NaN, after the fixer
    must trip every one of its three budgets."""
    import legoesm.ocean.dynamics.ocean_model as om
    real = om.ocean_conservation_fixer

    def leaky(*args, **kwargs):
        out = real(*args, **kwargs)
        return out._replace(
            T=out.T.replace(data=out.T.data * grow),
            S=out.S.replace(data=out.S.data * grow),
            eta=out.eta.replace(data=out.eta.data + (grow - 1) * out.land_mask.data))

    _omip_precision("fp32")
    monkeypatch.setattr(om, "ocean_conservation_fixer", leaky)
    worst = _worst_step_errors(1)
    assert not any(w <= 2.0 for w in worst.values()), worst


def test_omip_fp64_default_step_is_unchanged(policy):
    """The fp64 default must step bit-identically to the plain fp64 policy."""
    grid, z, cfg, _ = _moving_ocean(jnp.float64)
    st = rest_state_ocean(grid, z, land_lat_threshold=60.0)
    st = st._replace(T=st.T.replace(
        data=st.T.data + (jnp.cos(grid.lat) * jnp.sin(3 * grid.lon)
                          * st.land_mask.data)[..., None]))
    policy("fp64")
    plain = OceanModel(grid, z, cfg).step(st, 600.0)
    _omip_precision("fp64")
    run = OceanModel(grid, z, cfg).step(st, 600.0)
    assert run.T.data.dtype == jnp.float64
    jax.tree.map(np.testing.assert_array_equal, run, plain)
