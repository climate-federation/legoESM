"""Leaf-area fit on the real hourly land step: years side by side, gradients, and one place failing."""
import importlib.util
from pathlib import Path
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.land.boundary_data.gap_fill import bare_canopy_params
from legoesm.land.canopy import solver
from legoesm.land.canopy.interception import InterceptionConfig
from legoesm.land.carbon import CarbonConfig, init_carbon_state
from legoesm.land.carbon.fire import clm5_fire_params
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.surface_scheme import TwoLeafCanopyConfig

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/run'))
SPEC = importlib.util.spec_from_file_location('fit_land_carbon_step', ROOT / 'scripts/run/fit_land_carbon.py')
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)
STEPS, BLOCK = 4, 2      # hours.  In blocks of one hour XLA unrolls the loops into one flat program, and its compile time grows with the square of that


@pytest.fixture(autouse=True)
def tight_solver(monkeypatch):
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    # On the squared residual.  Temperatures near 300 K leave some 1e-13 K of rounding in it: a tighter bound is met
    # or missed by chance, and an hour without a certified solution books no carbon uptake.
    monkeypatch.setattr(solver, '_LM_RTOL', 1e-22)
    monkeypatch.setattr(solver, '_LM_ATOL', 1e-24)
    def canopy(pre, theta_top, doy, year):
        n = len(theta_top)
        return bare_canopy_params(n, canopy_structure=True)._replace(
            FNonVeg=jnp.zeros(n), hc=jnp.full(n, 5.), hbot_dom=jnp.full(n, 1.), SAI_dom=jnp.full(n, .5), pft_dom=jnp.full(n, 7.), fC4=jnp.zeros(n), Vcmax25_C3_leaf=jnp.full(n, 60.),
            m_C3=jnp.full(n, 9.), CI=jnp.full(n, .75), TgC=jnp.full(n, 20.)), None
    monkeypatch.setattr(T, 'apply_canopy_updater', canopy)
    yield
    set_policy(old)


def world(T_air, C_fol):
    """One place per entry: a daytime forcing with its own air temperature, and its own leaf carbon.  Rain on the leaves,
    CLM5's evaporation of the ground and fire, as in the carbon project's set-ups: half trees, half grass, a fifth burns in January."""
    n = len(T_air)
    fire = clm5_fire_params(np.where(np.isin(np.arange(17), (4, 14)), .5, 0.) * np.ones((n, 1)), np.full(n, .4))
    model = MultiLayerLandConfig(carbon=CarbonConfig(scheme='differland', leaf_allocation='by_leaf_area', fire=fire), surface_scheme=TwoLeafCanopyConfig(
        max_iters=50, use_prognostic_lai=True, compact_batch_size=1024, compact_initial_passes=3))
    model = model._replace(stomata=model.stomata._replace(enabled=True), interception=InterceptionConfig(), ground_exchange='clm5')
    start = (T.init_multilayer_land_state(n, model, T_init=290., TgC_init=20.),
             init_carbon_state((n,), model.carbon)._replace(C_fol=jnp.asarray(C_fol), C_lab=jnp.full(n, 100.)))
    full = lambda v: jnp.broadcast_to(jnp.asarray(v, float), (STEPS, n))
    forcing = AtmToSurface(sw_down=full(700.), lw_down=full(380.), precip_total=full(1e-4), precip_snow=full(0.), T_lowest=full(T_air),
        q_lowest=full(.012), u_lowest=full(3.), v_lowest=full(.5), p_lowest=full(98000.), p_surface=full(constants.p_ref),
        rho_lowest=full(1.18), cos_zenith=full(.8), co2_ppmv=full(420.), has_radiation=full(1.), has_precipitation=full(1.))
    # Every hour stands for a month: storage is seen as a change from one to the next.
    batch = T.Batch(forcing, None, None, model, jnp.zeros(n), 3600., jnp.arange(STEPS), jnp.ones(12, int), BLOCK, STEPS // BLOCK // 2, 1e-3 * jnp.asarray(T_air),
                    jnp.where(jnp.arange(12)[:, None] == 0, .2, 0.) * jnp.ones(n))
    values = dict(parameters={k: jnp.full(n, getattr(CarbonConfig(), k)) for k in T.PARAMETERS}, initial={k: jnp.zeros(n) for k in T.INITIAL_POOLS})
    return values, batch, start


def test_years_side_by_side_equal_separate_runs():
    run = eqx.filter_jit(T.forward_year)
    together = run(*world([293., 297., 301., 305.], [150., 180., 210., 240.]))
    parts = [run(*world(t, c)) for t, c in (([293., 297.], [150., 180.]), ([301., 305.], [210., 240.]))]
    assert float(together[1]['failed'].max()) == 0 and float(together[1]['unsolved'].max()) == 0
    assert float(together[2][0].W_canopy.min()) > 0
    assert np.ptp(np.asarray(together[0]['GPP'][0])) > 0
    for i in (0, 1):
        for k in together[i]:
            np.testing.assert_allclose(together[i][k], jnp.concatenate([p[i][k] for p in parts], axis=-1), rtol=1e-11, atol=1e-13, err_msg=k)
    for a, b, c in zip(*(jax.tree.leaves(x[2]) for x in (together, *parts)), strict=True):
        np.testing.assert_allclose(a, jnp.concatenate((b, c)), rtol=1e-11, atol=1e-11)


def test_the_fires_of_the_month_take_leaves_and_wood_and_count_as_growth_that_is_missing():
    values, batch, start = world([293., 300.], [150., 220.])
    run = eqx.filter_jit(T.forward_year)
    burnt, _, (_, after) = run(values, batch, start)
    calm, _, (_, unburnt) = run(values, batch._replace(burned_area=batch.burned_area[::-1]), start)         # burns in December only
    hours = STEPS / (31 * 24)
    np.testing.assert_allclose(after.C_wood / unburnt.C_wood, (1 - .2 * .4) ** hours, rtol=1e-8)            # wood is the trees': where it burns four in ten die
    np.testing.assert_allclose(after.C_fol / unburnt.C_fol, (1 - .2 * .5 * (.4 + .96)) ** hours, rtol=1e-6)
    growth = lambda monthly: monthly['biomass'][0] * -np.log1p(-CarbonConfig().tor_wood)                    # after harvest [gC/m2/day]
    np.testing.assert_allclose(growth(calm) - growth(burnt), (unburnt.C_wood - after.C_wood) / (STEPS / 24), rtol=1e-4)


def test_gradient_matches_differences_and_a_failing_place_keeps_its_nan():
    values, batch, start = world([293., 300.], [150., 220.])
    seen = jnp.arange(12)[:, None] < STEPS
    light = jnp.where(seen, .05 + .01 * jnp.arange(12)[:, None], 0.) * jnp.ones(2)                # fluorescence per photosynthesis
    loss = eqx.filter_jit(lambda v, observed, weight: T.misfit(v, batch, start, observed, weight, light))          # one program, compiling takes minutes
    names = [name for name in T.COMPARED if name != 'ET']
    monthly = loss(values, {name: jnp.zeros((1 if name == 'biomass' else 12, 2)) for name in names}, dict.fromkeys(names, jnp.zeros(2)))[1][1]
    model = {name: T.predicted(name, monthly, seen & jnp.ones(2, bool), light) for name in names}
    wrong_by = dict(LAI=1.1, biomass=.9, TROPOMI=.8, gpp_fluxnet=.7, et_fluxnet=1.2, GRACE=.5)
    observed = {name: v * wrong_by[name] if name == 'biomass' else jnp.where(seen, v * wrong_by[name], jnp.nan) for name, v in model.items()}
    # Each over its square: a few bright hours stand for a huge wood, whose rounding would hide the others.
    weight = {name: jnp.array([1., 2.]) / jnp.max(jnp.abs(v[:STEPS]), axis=0) ** 2 for name, v in model.items()}
    assert np.all(np.abs(monthly['biomass']) > 1000.) and float(jnp.min(jnp.abs(model['GRACE'][0]))) > 1e-3
    gradient = eqx.filter_jit(eqx.filter_value_and_grad(T.misfit, has_aux=True))
    (_, aux), g = gradient(values, batch, start, observed, weight, light)
    assert float(aux[2]['unsolved'].max()) == 0
    error = {}
    for group, name, scale in (('parameters', 'LCMA', 60.), ('parameters', 'leaf_lifespan', 1.), ('initial', 'C_fol', 1.), ('parameters', 'f_root', .25),
                               ('initial', 'C_root', 1.), ('parameters', 'leaf_capacity_scale', 1.), ('parameters', 'stomatal_slope_scale', 1.)):
        def moved(h):
            v = {k: dict(x) for k, x in values.items()}
            v[group][name] = v[group][name].at[1].add(h * scale)
            total, (_, _, shares, _) = loss(v, observed, weight)
            assert float(shares['unsolved'].max()) == 0, f'{name}, step {h * scale}: an unsolved hour makes the misfit jump'
            return float(total)
        ad = float(g[group][name][1]) * scale
        errors = [abs((moved(h) - moved(-h)) / (2 * h) - ad) for h in (1e-3, 1e-4, 1e-5)]
        print(f'GRADIENT {name}: {ad:.10g}, difference {errors}', flush=True)
        # Rounding in the solvers leaves 1e-9 in the differences.  Leaves hardly fall in January, so the slope of their
        # lifespan is 2e-6 where the others are .01 to 2: it is held to the same absolute size as a slope of .001.
        error[name] = min(errors) / max(abs(ad), 1e-3) if ad != 0 else np.inf
    assert max(error.values()) < 1e-5, error
    # Place 0 loses its humidity for an hour: it is reported, and place 1 keeps misfit and gradient.
    broken = batch._replace(forcing=batch.forcing._replace(q_lowest=batch.forcing.q_lowest.at[0, 0].set(jnp.nan)))
    (_, aux_b), g_b = gradient(values, broken, start, observed, weight, light)
    assert float(aux_b[2]['failed'][0]) > 0 and float(aux_b[2]['failed'][1]) == 0
    for k in observed:
        np.testing.assert_allclose(aux_b[0][k][1], aux[0][k][1], rtol=1e-11)
    assert any(np.isnan(a[0]) for a in jax.tree.leaves(g_b)), 'the failing place must really have a NaN adjoint here'
    assert all(np.isfinite(b).all() for b in jax.tree.leaves(g))
    for a, b in zip(jax.tree.leaves(g_b), jax.tree.leaves(g), strict=True):
        np.testing.assert_allclose(a[1], b[1], rtol=1e-9, atol=1e-14)
