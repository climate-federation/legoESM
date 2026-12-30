"""The daily stand-in of the hourly carbon pools: agrees with hourly steps, closes its budget, gives back the potential it was made from, and has right slopes."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.land.carbon.carbon_cycle import init_carbon_state, step_carbon
from legoesm.land.carbon.config import CarbonConfig
from legoesm.land.carbon.daily_year import daily_year, leaf_crowding, potential_photosynthesis, water_of_year, water_runs
from legoesm.land.observation_operators import DAYS_IN_MONTH, SECONDS_PER_DAY

LAT = jnp.deg2rad(jnp.array([-3.0, 48.0, 62.0]))
SEASON = -np.cos(2 * np.pi * (np.arange(365) - 15) / 365)[:, None] * np.array([0.0, 1.0, 1.0])
HOUR = (np.arange(24) + 0.5) / 24 - 0.5
LIGHT = np.round(24 * (0.5 + SEASON * np.array([0.0, 0.17, 0.27])) / 2) / 12                                       # even numbers of hours around noon
SUNNY = np.abs(HOUR)[:, None, None] < LIGHT / 2                                                                    # (hour, day, place)
GROUND = 296.0 + np.array([0.0, -14.0, -25.0]) + 11.0 * SEASON + np.where(SUNNY, 9.0, 0.0)                         # [K], warm while the sun shines
SKY = np.random.default_rng(0).uniform(0.4, 1.0, (365, 1))                                                         # another photosynthesis every day
POTENTIAL = jnp.asarray(12.0 * np.clip(0.5 + 0.5 * SEASON, 0.02, None) * SKY)
CROWDING = jnp.asarray(np.linspace(0.1, 0.6, 12)[:, None] * np.array([1.0, 0.0, 0.5]))                              # by month
WEATHER = jnp.asarray(LIGHT), jnp.asarray(np.stack([GROUND.max(0), GROUND.min(0)], 1)), jnp.full((365, 3), 3e-5)   # share of light, temperature in it and in the dark, precipitation
CONFIG = CarbonConfig(scheme="differland", leaf_capacity_scale=jnp.array([0.8, 1.0, 1.3]), stomatal_slope_scale=jnp.array([1.0, 0.9, 1.1]), leaf_lifespan=jnp.array([3.0, 1.2, 1.2]))


def start():
    return init_carbon_state((3,), CONFIG)._replace(C_fol=jnp.array([200.0, 30.0, 15.0]), C_wood=jnp.array([15000.0, 9000.0, 3000.0]))


def test_two_steps_a_day_give_what_hourly_steps_give():
    """Pools after a year, within 1 % of hourly steps with a day's course of light and a ground that is warm in it.  With the
    mean temperature of the day the same test is off by more, so it knows the light from the dark."""
    light, ground, rain = WEATHER
    (leaf, gpp, _), end = daily_year(start(), CONFIG, POTENTIAL, CROWDING, *WEATHER, LAT)
    shine = jnp.asarray(np.where(SUNNY, np.cos(np.pi * HOUR[:, None, None] / LIGHT), 0.0))

    month = jnp.repeat(jnp.arange(12), jnp.asarray(DAYS_IN_MONTH))

    @jax.jit
    def hourly(pools):
        def step(pools, xs):
            d, k = xs
            absorbed = -jnp.expm1(-0.5 * pools.C_fol / CONFIG.LCMA)
            full = POTENTIAL[d] * absorbed / (1 + CROWDING[month[d]] * absorbed) * CONFIG.leaf_capacity_scale ** 0.65 * CONFIG.stomatal_slope_scale ** 0.08
            pools, _ = step_carbon(pools, jnp.zeros(3), jnp.asarray(GROUND)[k, d], jnp.zeros(3), jnp.zeros(3), LAT, d + k / 24, rain[d], CONFIG,
                                   3600.0, gpp_override=full * shine[k, d] / shine[:, d].mean(0) / SECONDS_PER_DAY)
            return pools, None
        return jax.lax.scan(step, pools, (jnp.repeat(jnp.arange(365), 24), jnp.tile(jnp.arange(24), 365)))[0]

    real = hourly(start())
    off = lambda pools: max(float(np.max(np.abs(getattr(pools, k) / getattr(real, k) - 1))) for k in ("C_fol", "C_wood", "C_root"))  # noqa: E731
    mean = (light * ground[:, 0] + (1 - light) * ground[:, 1])[:, None] * jnp.ones((1, 2, 1))
    _, by_mean = daily_year(start(), CONFIG, POTENTIAL, CROWDING, light, mean, rain, LAT)
    print("largest difference from hourly steps: %.4f, with the day's mean temperature %.4f" % (off(end), off(by_mean)))
    assert off(end) < 0.01 < off(by_mean)
    assert np.all(np.abs(end.C_lab - real.C_lab) < 0.02 * end.C_fol + 0.5)          # near nothing in the tropics
    assert leaf.shape == gpp.shape == (12, 3)


def test_what_the_pools_lose_is_the_co2_that_leaves():
    (_, gpp, co2), end = daily_year(start(), CONFIG, POTENTIAL, CROWDING, *WEATHER, LAT)
    total = lambda pools: sum(np.asarray(v) for v in pools)  # noqa: E731
    np.testing.assert_allclose(total(end) - total(start()), -np.asarray(co2) * 1000 * 12 / 44, rtol=1e-9)
    assert np.all(gpp.sum(0) > 0)


def test_the_potential_gives_the_photosynthesis_back():
    lai, capacity, slope, crowding = jnp.array([4.0, 0.3, 1e-6]), jnp.array([0.7, 1.4, 1.0]), jnp.array([1.1, 0.8, 1.0]), jnp.array([-0.4, 1.5, 1.0])
    potential = potential_photosynthesis(jnp.array([7.0, 1.0, 0.0]), lai, capacity, slope, crowding)
    absorbed = -np.expm1(-0.5 * lai)
    np.testing.assert_allclose(potential * absorbed / (1 + crowding * absorbed) * capacity ** 0.65 * slope ** 0.08, [7.0, 1.0, 0.0], rtol=1e-12)
    assert np.all(np.isfinite(jax.grad(lambda a: potential_photosynthesis(jnp.ones(3), a, capacity, slope, crowding).sum())(lai)))


def test_two_runs_with_other_leaves_give_the_crowding():
    """Runs that follow the law give it back, with both signs; it stays finite where more leaves gain nothing, and idle or bare months have none."""
    lai, crowding = np.array([0.4, 2.0, 4.0, 1.0, 0.4, 0.4, 0.4, 0.0]), np.array([0.0, 0.7, 3.0, -0.3, 0.0, 0.0, 0.0, 0.0])
    absorbed = lambda a: -np.expm1(-0.5 * a)  # noqa: E731
    run = lambda a: 9.0 * absorbed(a) / (1 + crowding * absorbed(a))  # noqa: E731
    gpp, dense = run(lai), run(2 * lai)
    dense[4] = 3.0 * gpp[4]                  # far more than by light alone
    dense[5] = 0.9 * gpp[5]                  # less than with half of the leaves
    gpp[6], dense[6] = 0.04, 0.08
    found = np.asarray(leaf_crowding(jnp.asarray(gpp), jnp.asarray(lai), jnp.asarray(dense), jnp.asarray(2 * lai)))
    np.testing.assert_allclose(np.delete(found, (4, 5)), np.delete(crowding, (4, 5)), atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(found[4:6], [-0.5, 0.9 / (0.1 * absorbed(0.8))], rtol=1e-10)             # a tenth of the gain by light is taken to be left


def test_water_follows_the_runs_and_storage_the_leaves_of_the_whole_year():
    rng, light = np.random.default_rng(3), lambda a: -np.expm1(-0.5 * a)
    def run(lai, slope): return rng.uniform(1.0, 3.0, (12, 3)), rng.uniform(300.0, 400.0, (12, 3)), lai, slope
    few = rng.uniform(0.5, 2.0, (12, 3))
    few[4, 0], few[:, 2] = 12.0, 0.0                       # a closed canopy tells nothing in this month, a bare place never
    once, dense, wide = run(few, np.array([1.0, 0.8, 1.0])), run(2 * few, np.array([1.0, 0.8, 1.0])), run(few, np.array([1.5, 1.2, 1.5]))
    runs = water_runs(once, once, dense, wide)
    lai, slope = jnp.asarray(few * np.linspace(0.6, 1.9, 12)[:, None]), jnp.array([1.1, 0.7, 1.4])
    evaporation, storage = water_of_year(runs, lai, slope)
    tells = light(2 * few) - light(few) > 0.02
    assert not tells[4, 0] and not tells[:, 2].any() and tells.sum() == 23
    more = np.where(tells, (light(np.asarray(lai)) - light(few)) / np.where(tells, light(2 * few) - light(few), 1.0), 0.0)
    stomata = np.log(np.array([1.1, 0.7 / 0.8, 1.4])) / np.log(1.5)
    np.testing.assert_allclose(evaporation, once[0] + more * (dense[0] - once[0]) + stomata * (wide[0] - once[0]), rtol=1e-12)
    by = np.where(tells, np.abs(dense[0] - once[0]), 0.0)
    of_year = np.array([np.average(more[:, i], weights=by[:, i]) for i in (0, 1)] + [0.0])
    np.testing.assert_allclose(storage, once[1] + of_year * (dense[1] - once[1]) + stomata * (wide[1] - once[1]), rtol=1e-12)
    check_grads(lambda a, s: water_of_year(runs, a, s), (lai, slope), order=2, modes=["rev"])


@pytest.mark.parametrize("name", ["f_lab", "leaf_lifespan", "Bday", "leaf_capacity_scale", "LCMA"])
def test_slopes_are_those_of_finite_differences(name):
    def july(v):
        (leaf, _, _), _ = daily_year(start(), CONFIG._replace(**{name: v}), POTENTIAL, CROWDING, *WEATHER, LAT)
        return jnp.log(leaf[6]).sum()
    v = jnp.broadcast_to(jnp.asarray(getattr(CONFIG, name), float), (3,))
    h = 1e-5 * v[0]
    slope = jax.jit(jax.grad(july))(v)
    assert np.all(slope != 0)
    np.testing.assert_allclose(slope.sum(), (july(v + h) - july(v - h)) / (2 * h), rtol=1e-4)
