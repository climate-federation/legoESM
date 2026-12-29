"""Yearly wood and soil carbon: budget, equilibrium, and agreement with the hourly carbon equations."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.land.carbon.carbon_cycle import step_carbon_differland
from legoesm.land.carbon.config import CarbonConfig, CarbonState
from legoesm.land.carbon.fire import burning_at, clm5_fire_params
from legoesm.land.carbon.slow_pools import (
    DAYS_PER_YEAR, TAPE, SlowPools, cleared_wood_to_soil, slow_equilibrium, slow_flows, slow_history, slow_year)

C = CarbonConfig()


@pytest.fixture(autouse=True)
def x64(monkeypatch):
    with jax.enable_x64(True):
        yield


def tape(n=6, seed=0):
    r = np.random.default_rng(seed)
    t = {k: r.uniform(.05, 1.5, n) for k in TAPE}
    t |= {k: r.uniform(200., 9000., n) for k in ("C_wood", "C_som_active", "C_som_slow", "C_som_passive")}
    t["wood_deficit_draw"] = t["a_wood"] * np.linspace(0., 1.6, n)      # the last places pay more than they grow
    t["som_active_fire"] = .1 * t["wood_fire"]
    return t


def test_every_year_closes_and_the_equilibrium_stays():
    flows = slow_flows(tape())
    start = SlowPools(*(jnp.linspace(10., 5000., 6) * f for f in (1., .1, .5, 2.)))
    end, mean = slow_year(start, flows, 1.7, .6, C)
    lost = start.wood + flows.wood_gain - end.wood
    turnover = 1.7 * flows.wood_turnover
    handed_on = (C.cwd_humification_eff * turnover + flows.other_to_soil * flows.wood_other) / (turnover + flows.wood_other) * lost
    active_lost = start.active + flows.litter_to_soil + handed_on - end.active
    slow_lost = start.slow + C.f_active_to_slow * active_lost - end.slow
    passive_lost = start.passive + C.f_slow_to_passive * slow_lost - end.passive
    left_the_land = lost - handed_on + (1 - C.f_active_to_slow) * active_lost + (1 - C.f_slow_to_passive) * slow_lost + passive_lost
    residual = flows.wood_gain + flows.litter_to_soil - left_the_land - (sum(end) - sum(start))
    np.testing.assert_allclose(residual, 0., atol=1e-10)
    rates = (turnover + flows.wood_other, flows.active, .6 * flows.slow, .6 * flows.passive)
    for loss, rate, average, a, b in zip((lost, active_lost, slow_lost, passive_lost), rates, mean, start, end):
        np.testing.assert_allclose(average, loss / rate, rtol=1e-9)
        assert np.all((np.minimum(a, b) < average) & (average < np.maximum(a, b)))
    for harvest in (0., .4 * flows.wood_gain):
        rest = slow_equilibrium(flows, 1.7, .6, C, harvest)
        for now, later, average in zip(rest, *slow_year(rest, flows, 1.7, .6, C, harvest)):
            np.testing.assert_allclose(later, now, rtol=1e-12)
            np.testing.assert_allclose(average, now, rtol=1e-9)


def test_harvest_takes_its_amount_from_the_wood_or_all_that_grows():
    """The yearly step against the wood equation in hours; where people want more than there is, both end without wood."""
    flows = slow_flows(tape() | {"wood_deficit_draw": np.zeros(6)})
    start = SlowPools(jnp.linspace(300., 5000., 6), *(jnp.full(6, x) for x in (200., 3000., 5000.)))
    harvest = flows.wood_gain * jnp.array([0., .3, .9, 1.5, 3., 80.])
    turnover = 1.7 * flows.wood_turnover + flows.wood_other
    wood, taken, gone, n = start.wood, 0., 0., 8760
    for _ in range(n):
        take = -wood * jnp.expm1(-harvest / n / jnp.maximum(wood, 1e-6))
        lost = turnover / n * wood
        wood, taken, gone = wood + flows.wood_gain / n - lost - take, taken + take, gone + lost
    end, mean = slow_year(start, flows, 1.7, .6, C, harvest)
    np.testing.assert_allclose(end.wood, wood, rtol=1e-3, atol=2.)
    assert end.wood[-1] == 0. and taken[-1] < .2 * harvest[-1] and np.all(end.wood[:3] > 0)
    np.testing.assert_allclose((mean.wood * turnover)[:5], gone[:5], rtol=1e-3, atol=2.)
    assert gone[5] < (mean.wood * turnover)[5] < .03 * start.wood[5]                    # its wood goes in days, here through the year
    # The soil gets its share of what is still lost, and nothing from the harvest: that litter comes with the flows of the hourly run.
    share = (C.cwd_humification_eff * 1.7 * flows.wood_turnover + flows.other_to_soil * flows.wood_other) / turnover
    into, out = flows.litter_to_soil + share * mean.wood * turnover, mean.active * flows.active
    np.testing.assert_allclose(end.active - start.active, into - out, rtol=1e-9)
    np.testing.assert_allclose(slow_equilibrium(flows, 1.7, .6, C, harvest).wood, jnp.maximum(flows.wood_gain - harvest, 0.) / turnover, rtol=1e-12)


def test_equilibrium_is_the_one_of_the_spin_up():
    """Without respiration paid by wood, and with factors 1, the reset of the spin-up gives the same pools."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("reset", Path(__file__).resolve().parents[3] / "scripts/data/spinup_slow_pool_reset.py")
    reset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reset)
    t = tape() | {"wood_deficit_draw": np.zeros(6)}
    harvest = np.array([0., .1, .3, .5, .9, 1.5]) * t["a_wood"]
    want = reset.reset_slow_pools({f: np.full(6, 100.) for f in CarbonState._fields}, t | {"wood_harvest": harvest}, C)
    got = slow_equilibrium(slow_flows(t), 1., 1., C, DAYS_PER_YEAR * harvest)
    assert want["C_wood"][-1] == 0.
    for name, pool in zip(("C_wood", "C_som_active", "C_som_slow", "C_som_passive"), got):
        np.testing.assert_allclose(pool, want[name], rtol=1e-12)


def test_years_in_between_are_interpolated_and_clearing_takes_wood():
    np.testing.assert_allclose(cleared_wood_to_soil(C), .3 / 1.3 * C.decomp_rate / (C.decomp_rate + C.tor_litter), rtol=1e-12)
    known = [slow_flows(tape(seed=s)) for s in (1, 2)]
    left = jnp.ones((3, 6)).at[1].set(.4).at[2].set(.7)
    harvest = jnp.outer(jnp.array([1., 2., 3., 4.]), jnp.linspace(0., 60., 6))
    got = slow_history(jax.tree.map(lambda *a: jnp.stack(a), *known), jnp.array([0., .25, 1.]), left, harvest, .7, .8, 1.3, C)
    more_litter = lambda flows, roots: flows._replace(litter_to_soil=1.3 * (flows.litter_to_soil + roots))
    pools, hourly = slow_equilibrium(more_litter(known[0], 0.), .7, .8, C, harvest[0]), slow_equilibrium(known[0], 1., 1., C, harvest[0])
    for y, now in enumerate((known[0], jax.tree.map(lambda a, b: .75 * a + .25 * b, *known), known[1])):
        # Both lose the same share of their wood; the soil gets the coarse roots of what this model had beyond the hourly run.
        roots = cleared_wood_to_soil(C) * (1. - left[y]) * (pools.wood - hourly.wood)
        assert y == 0 or np.any(roots > 5.)
        hourly = slow_year(hourly._replace(wood=left[y] * hourly.wood), now, 1., 1., C, harvest[1 + y])[0]
        pools, mean = slow_year(pools._replace(wood=left[y] * pools.wood), more_litter(now, roots), .7, .8, C, harvest[1 + y])
        for g, w in zip(got, mean):
            np.testing.assert_allclose(g[y], w, rtol=1e-12, atol=1e-9)          # [gC/m2]: rounding where harvest takes all that grows


def test_gradient():
    flows = jax.tree.map(lambda *a: jnp.stack(a), *(slow_flows(tape(seed=s)) for s in (1, 2)))
    def stock(f):
        end = slow_history(flows, jnp.array([0., .5, 1.]), jnp.full((3, 6), .9), jnp.full((4, 6), 20.), *jnp.exp(f), C)
        return jnp.sum(jnp.log1p(end.wood[-1])) + jnp.sum(jnp.log(end.active[-1] + end.slow[-1] + end.passive[-1]))
    check_grads(stock, (jnp.array([.3 * np.ones(6), -.2 * np.ones(6), .1 * np.ones(6)]),), order=1, modes=["rev"], rtol=1e-6)


def test_roots_that_were_never_there_are_taken_from_the_litter_of_several_years():
    """Clearing with a fifth of the wood of the hourly run: its flows hold more root litter than there was, here three years' worth."""
    c = C._replace(cwd_humification_eff=0.)                    # no other way from wood to soil
    t = tape(seed=3)
    t |= {"wood_deficit_draw": 0. * t["C_wood"], "som_active_fire": 0. * t["C_wood"], "som_active_loss": t["C_som_active"] / DAYS_PER_YEAR}
    flows = slow_flows(t)
    missing = cleared_wood_to_soil(c) * (slow_equilibrium(flows, 1., 1., c).wood - slow_equilibrium(flows, 5., 1., c).wood)
    flows = flows._replace(litter_to_soil=missing / 3.)
    n = 60
    history = lambda n: slow_history(jax.tree.map(lambda f: f[None], flows), jnp.zeros(n), jnp.ones((n, 6)).at[0].set(0.), jnp.zeros((1 + n, 6)), 5., 1., 1., c)
    assert np.all(missing > 1.)
    # First year: no litter for the soil, and two years' worth still to be taken.
    start = slow_equilibrium(flows, 5., 1., c)
    _, mean = slow_year(start._replace(wood=0. * start.wood), flows._replace(litter_to_soil=0. * missing), 5., 1., c)
    np.testing.assert_allclose(history(1).active[0], mean.active - 2. / 3. * missing, rtol=1e-9)
    # In the end: all taken (what is owed after the first and the second year does not decay).
    owed = missing * (2. / 3. + 1. / 3.)
    np.testing.assert_allclose((history(n).active * flows.active).sum(0), n * flows.litter_to_soil - missing - owed * flows.active, rtol=1e-9)


def test_changed_turnover_matches_the_hourly_model():
    """The hourly carbon equations with other turnover rates for 30 and 150 years, from the output of a run with the default ones."""
    woody = np.array([1., .5, .1])
    full = lambda v: jnp.full(3, v)
    fire = clm5_fire_params(np.eye(17)[[4, 6, 14]], np.array([.6, .1, .01]))
    monthly = jnp.asarray(np.outer(np.arange(12) == 7, [.001, .02, .2]))

    def years(config, start, n):
        def hour(s, h):
            doy = (h / 24.) % 365.
            sun, warm = jnp.where((h % 24 >= 6) & (h % 24 < 18), 500., 0.), 293. + 6. * jnp.sin(2 * jnp.pi * doy / 365.)
            new, _, d = step_carbon_differland(s, full(sun), full(warm), full(380.), full(1.), full(0.), doy, full(3e-5), config, 3600.,
                                               burning=burning_at(monthly, doy, 3600.), return_diagnostics=True)
            draw = d.a_wood - d.wood_litter - d.wood_fire - (new.C_wood - s.C_wood) * 24.
            return new, dict(a_wood=d.a_wood, wood_litter=d.wood_litter, wood_deficit_draw=draw, wood_fire=d.wood_fire, lit_to_som=d.lit_to_som,
                             som_active_fire=d.som_active_fire, som_active_loss=d.som_active_loss, som_slow_loss=d.som_slow_loss,
                             som_passive_loss=d.som_passive_loss, C_wood=s.C_wood, C_som_active=s.C_som_active, C_som_slow=s.C_som_slow,
                             C_som_passive=s.C_som_passive)
        def year(s, _):
            s, out = jax.lax.scan(hour, s, jnp.arange(24 * DAYS_PER_YEAR))
            return s, jax.tree.map(lambda a: a.mean(0), out)
        return jax.jit(lambda s: jax.lax.scan(year, s, None, length=n))(start)

    default = CarbonConfig(scheme="differland", woody=jnp.asarray(woody), fire=fire)
    start = CarbonState(full(20.), full(60.), full(200.), jnp.asarray(6000. * woody), full(80.), full(300.), full(3e3), full(6e3))
    start, _ = years(default, start, 6)
    _, known = years(default, start, 150)
    changed = default._replace(tor_wood=2. * default.tor_wood, tor_som_slow=.6 * default.tor_som_slow, tor_som_passive=.6 * default.tor_som_passive,
                               decomp_rate=1.5 * default.decomp_rate, tor_litter=default.tor_litter - .5 * default.decomp_rate)     # litter lasts as long
    _, want = years(changed, start, 150)
    flows = slow_flows(known)
    flows = flows._replace(litter_to_soil=1.5 * flows.litter_to_soil)
    end = SlowPools(start.C_wood, start.C_som_active, start.C_som_slow, start.C_som_passive)
    # Half the wood respires less and so grows 4 % more in the forest, which the yearly model leaves out;
    # active and slow soil get the litter of that wood.
    limits = {29: (.05, .05, .02, .02), 149: (.08, .07, .07, .02)}
    for y in range(150):
        end, mean = slow_year(end, jax.tree.map(lambda f: f[y], flows), 2., .6, default)
        for name, got, limit in zip(("C_wood", "C_som_active", "C_som_slow", "C_som_passive"), mean, limits.get(y, ())):
            assert np.all(np.abs(want[name][y] / known[name][y] - 1.) > .01), f"{name}: the changed rates must matter"
            np.testing.assert_allclose(got, want[name][y], rtol=limit, err_msg=f"{name} after {y + 1} years")
