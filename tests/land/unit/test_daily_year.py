"""The daily stand-in of the hourly carbon pools: agrees with hourly steps, closes its budget, gives back the potential it was made from, and has right slopes."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.carbon.carbon_cycle import init_carbon_state, step_carbon
from legoesm.land.carbon.config import CarbonConfig
from legoesm.core.solar import half_day_angle, solar_declination
from legoesm.land.carbon.daily_year import daily_year, potential_photosynthesis
from legoesm.land.observation_operators import DAYS_IN_MONTH, SECONDS_PER_DAY

LAT = jnp.deg2rad(jnp.array([-3.0, 48.0, 62.0]))
SEASON = -np.cos(2 * np.pi * (np.arange(365) - 15) / 365)[:, None] * np.array([0.0, 1.0, 1.0])
WEATHER = jnp.asarray(299.0 + np.array([0.0, -16.0, -27.0]) + 11.0 * SEASON), jnp.full((365, 3), 3e-5)          # temperature, precipitation
MONTH = np.repeat(np.arange(12), DAYS_IN_MONTH)
POTENTIAL = jnp.asarray(np.stack([12.0 * np.clip(0.5 + 0.5 * SEASON[MONTH == m].mean(0), 0.02, None) for m in range(12)]))
CONFIG = CarbonConfig(scheme="differland", leaf_capacity_scale=jnp.array([0.8, 1.0, 1.3]), stomatal_slope_scale=jnp.array([1.0, 0.9, 1.1]), leaf_lifespan=jnp.array([3.0, 1.2, 1.2]))


def start():
    return init_carbon_state((3,), CONFIG)._replace(C_fol=jnp.array([200.0, 30.0, 15.0]), C_wood=jnp.array([15000.0, 9000.0, 3000.0]))


def test_two_steps_a_day_give_what_hourly_steps_give():
    """Leaf carbon, labile carbon and wood after a year, within 2 % of hourly steps with a day's course of light."""
    (leaf, gpp, _), end = daily_year(start(), CONFIG, POTENTIAL, *WEATHER, LAT)
    hour = (np.arange(24) + 0.5) / 24 - 0.5

    @jax.jit
    def hourly(pools):
        def step(pools, xs):
            doy, k = xs
            d = doy.astype(int)
            light = jnp.clip(half_day_angle(LAT, solar_declination(doy + 1.0)) / jnp.pi, 0.05, 0.95)
            shine = jnp.where(jnp.abs(jnp.asarray(hour)[:, None]) < light / 2, jnp.cos(jnp.pi * jnp.asarray(hour)[:, None] / light), 0.0)
            full = POTENTIAL[jnp.asarray(MONTH)[d]] * -jnp.expm1(-0.5 * pools.C_fol / CONFIG.LCMA) * CONFIG.leaf_capacity_scale ** 0.45 * CONFIG.stomatal_slope_scale ** 0.15
            pools, _ = step_carbon(pools, jnp.zeros(3), WEATHER[0][d], jnp.zeros(3), jnp.zeros(3), LAT, doy + k / 24, WEATHER[1][d], CONFIG,
                                   3600.0, gpp_override=full * shine[k] / shine.mean(0) / SECONDS_PER_DAY)
            return pools, None
        return jax.lax.scan(step, pools, (jnp.repeat(jnp.arange(365.0), 24), jnp.tile(jnp.arange(24), 365)))[0]

    real = hourly(start())
    for name in ("C_fol", "C_wood", "C_root"):
        np.testing.assert_allclose(getattr(end, name), getattr(real, name), rtol=0.02, err_msg=name)
    assert np.all(np.abs(end.C_lab - real.C_lab) < 0.02 * end.C_fol + 0.5)          # near nothing in the tropics
    assert leaf.shape == gpp.shape == (12, 3)


def test_what_the_pools_lose_is_the_co2_that_leaves():
    (_, gpp, co2), end = daily_year(start(), CONFIG, POTENTIAL, *WEATHER, LAT)
    total = lambda pools: sum(np.asarray(v) for v in pools)  # noqa: E731
    np.testing.assert_allclose(total(end) - total(start()), -np.asarray(co2) * 1000 * 12 / 44, rtol=1e-9)
    assert np.all(gpp.sum(0) > 0)


def test_the_potential_gives_the_photosynthesis_back():
    lai, capacity, slope = jnp.array([4.0, 0.3, 1e-6]), jnp.array([0.7, 1.4, 1.0]), jnp.array([1.1, 0.8, 1.0])
    potential = potential_photosynthesis(jnp.array([7.0, 1.0, 0.0]), lai, capacity, slope)
    np.testing.assert_allclose(potential * -np.expm1(-0.5 * lai) * capacity ** 0.45 * slope ** 0.15, [7.0, 1.0, 0.0], rtol=1e-12)
    assert np.all(np.isfinite(jax.grad(lambda a: potential_photosynthesis(jnp.ones(3), a, capacity, slope).sum())(lai)))


@pytest.mark.parametrize("name", ["f_lab", "leaf_lifespan", "Bday", "leaf_capacity_scale", "LCMA"])
def test_slopes_are_those_of_finite_differences(name):
    def july(v):
        (leaf, _, _), _ = daily_year(start(), CONFIG._replace(**{name: v}), POTENTIAL, *WEATHER, LAT)
        return jnp.log(leaf[6]).sum()
    v = jnp.broadcast_to(jnp.asarray(getattr(CONFIG, name), float), (3,))
    h = 1e-5 * v[0]
    slope = jax.jit(jax.grad(july))(v)
    assert np.all(slope != 0)
    np.testing.assert_allclose(slope.sum(), (july(v + h) - july(v - h)) / (2 * h), rtol=1e-4)
