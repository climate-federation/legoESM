"""Burned-area fire: DALEC993's month, exact closure, gradients, and the path through the carbon step."""
import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm.land.carbon import CarbonConfig, CarbonState, init_carbon_state, step_carbon
from legoesm.land.carbon.config import FireParams, som_total
from legoesm.land.carbon.fire import _CLM5_FIRE, _SERIES_BELOW, Burning, burn, burning_at, clm5_fire_params, tree_mortality
from legoesm.land.surface_params import CLM5_PFT_NAMES

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="requires x64")

HOUR = 3600.
POOLS = CarbonState(C_lab=80., C_fol=150., C_root=300., C_wood=9000., C_lit=400., C_som_active=350., C_som_slow=2500., C_som_passive=6000.)
LEAF, WOOD, SOIL, RESILIENCE = .8, .3, .05, .6                    # DALEC993's four fire parameters


def dalec993_params():
    """DALEC993's four parameters in the form used here (one soil pool: the active one)."""
    litter, killed = (LEAF + WOOD) / 2, 1 - RESILIENCE
    return FireParams(burnt_lab=WOOD, burnt_fol=LEAF, burnt_root=WOOD, burnt_wood=WOOD, burnt_lit=litter, burnt_som_active=SOIL,
                      killed_lab=killed, killed_fol=killed, killed_root=killed, killed_wood=killed, killed_lit=killed)


def dalec993_month(labile, leaf, root, wood, litter, som, area):
    """The fire block of DALEC993.py (lines 556-638): the pools after the month and the carbon burnt."""
    litter_cf = (WOOD + LEAF) * .5
    combust = dict(labile=labile * area * WOOD, leaf=leaf * area * LEAF, root=root * area * WOOD, wood=wood * area * WOOD,
                   litter=litter * area * litter_cf, som=som * area * SOIL)
    transfer = dict(labile=labile * area * (1 - WOOD) * (1 - RESILIENCE), leaf=leaf * area * (1 - LEAF) * (1 - RESILIENCE),
                    root=root * area * (1 - WOOD) * (1 - RESILIENCE), wood=wood * area * (1 - WOOD) * (1 - RESILIENCE),
                    litter=litter * area * (1 - litter_cf) * (1 - RESILIENCE))
    return dict(
        C_lab=labile - combust['labile'] - transfer['labile'], C_fol=leaf - combust['leaf'] - transfer['leaf'],
        C_root=root - combust['root'] - transfer['root'], C_wood=wood - combust['wood'] - transfer['wood'],
        C_lit=litter + transfer['labile'] + transfer['leaf'] + transfer['root'] - combust['litter'] - transfer['litter'],
        C_som_active=som + transfer['wood'] + transfer['litter'] - combust['som']), sum(combust.values())


def total(state):
    return state.C_lab + state.C_fol + state.C_root + state.C_wood + state.C_lit + som_total(state)


@pytest.mark.parametrize("area", [.004, .35, .95])
def test_a_month_in_one_step_is_dalec993s_month(area):
    new, burnt, *_ = burn(POOLS, Burning(area, 1.), dalec993_params(), wood_to_soil=1.)
    expected, air = dalec993_month(*POOLS[:6], area)
    for name, value in expected.items():
        np.testing.assert_allclose(getattr(new, name), value, rtol=1e-13, err_msg=name)
    np.testing.assert_allclose(burnt, air, rtol=1e-13)
    assert (new.C_som_slow, new.C_som_passive) == (POOLS.C_som_slow, POOLS.C_som_passive)


@pytest.mark.parametrize("area", [.004, .35, .95])
def test_the_hours_of_a_month_take_the_same_from_every_live_pool(area):
    params, hours = dalec993_params(), 30 * 24
    state, burnt = jax.lax.scan(lambda s, _: burn(s, Burning(area, 1. / hours), params, wood_to_soil=1.)[:2], jax.tree.map(jnp.asarray, POOLS), None, length=hours)
    expected, air = dalec993_month(*POOLS[:6], area)
    for name in ('C_lab', 'C_fol', 'C_root', 'C_wood'):
        np.testing.assert_allclose(getattr(state, name), expected[name], rtol=1e-11, err_msg=name)
    # Known difference: carbon that fire moved to litter and soil can burn there later in the month.
    moved = sum(getattr(POOLS, n) - expected[n] for n in ('C_lab', 'C_fol', 'C_root', 'C_wood', 'C_lit'))
    extra = float(burnt.sum()) - air
    assert 0 < extra < area * params.burnt_lit * moved


def test_the_column_loses_exactly_what_the_atmosphere_gets():
    rng = np.random.default_rng(1)
    state = CarbonState(*(jnp.asarray(10. ** rng.uniform(-3, 4, 500)) for _ in CarbonState._fields))
    params = FireParams(*(jnp.asarray(rng.uniform(0, 1, 500)) for _ in FireParams._fields))
    burning = Burning(jnp.asarray(np.where(np.arange(500) % 5, rng.uniform(0, .99, 500), 0.)), HOUR / (31 * 86400))
    new, burnt, respired, wood_loss, som_gain = burn(state, burning, params, jnp.asarray(rng.uniform(0, 1, 500)))
    np.testing.assert_allclose(total(state) - total(new), burnt + respired, rtol=1e-6, atol=1e-11)      # a difference of large pools
    np.testing.assert_allclose(total(new) + burnt + respired, total(state), rtol=1e-15 * 4)
    assert np.all(np.asarray(respired) >= 0) and np.asarray(respired).max() > 1
    np.testing.assert_allclose(state.C_wood - new.C_wood, wood_loss, atol=1e-11)
    np.testing.assert_allclose(new.C_som_active - state.C_som_active, som_gain, atol=1e-11)
    assert all(np.all(np.asarray(p) >= 0) for p in new) and np.all(np.asarray(burnt[::5]) == 0)
    for a, b in zip(new, state, strict=True):                                                    # nothing burns, nothing changes
        np.testing.assert_array_equal(a[::5], b[::5])


@pytest.mark.parametrize("area", [0., 1e-9, _SERIES_BELOW, .3, .95])
def test_slopes_are_right_also_where_nothing_burns(area):
    params = jax.tree.map(jnp.asarray, dalec993_params())
    def fluxes(area, burnt, killed, wood):
        new, air, *_ = burn(POOLS._replace(C_wood=wood), Burning(area, .02), params._replace(burnt_wood=burnt, killed_wood=killed), .3)
        return new.C_wood / 1e4, new.C_som_active / 1e4, air / 1e4
    check_grads(fluxes, (jnp.asarray(area), jnp.asarray(.3), jnp.asarray(.4), jnp.asarray(9000.)), order=2, rtol=1e-6, atol=1e-7, eps=1e-5)
    assert abs(float(jax.grad(lambda a: fluxes(a, .3, .4, 9000.)[2])(jnp.asarray(area)))) > 1e-3


def test_the_series_meets_the_exact_loss():
    params = dalec993_params()._replace(burnt_fol=1., killed_fol=0.)
    loss = lambda a: float(burn(POOLS, Burning(a, .02), params, .3)[0].C_fol)
    below, above = POOLS.C_fol - loss(_SERIES_BELOW * (1 - 1e-9)), POOLS.C_fol - loss(_SERIES_BELOW * (1 + 1e-9))
    np.testing.assert_allclose(below, above, rtol=1e-7)


def _step(config, burning, state, diagnostics=True):
    n = 3
    full = lambda v: jnp.full(n, v)
    return step_carbon(state, full(400.), full(295.), full(400.), full(.8), full(.2), 200., full(2e-5), config, HOUR,
                       gpp_override=full(8. / 86400), return_diagnostics=diagnostics, burning=burning)


def test_the_carbon_step_books_the_fire():
    config = CarbonConfig(scheme="differland")
    state = init_carbon_state((3,), config)
    quiet, flux, diag = _step(config, None, state)
    burning = Burning(jnp.array([0., .1, .6]), HOUR / (31 * 86400))
    fire_config = config._replace(fire=dalec993_params())
    new, fire_flux, fire_diag = _step(fire_config, burning, state)
    np.testing.assert_allclose(total(state) - total(new), fire_flux * HOUR * 12e3 / 44, rtol=1e-7)          # kgCO2 to gC
    decay = fire_diag.r_het_cwd - diag.r_het_cwd            # wood that fire killed shares the fate of wood that dies without it
    np.testing.assert_allclose((fire_flux - flux) * 86400 * 12e3 / 44, fire_diag.fire + decay, rtol=1e-9, atol=1e-12)
    fire = fire_config.fire
    killed = (1 - fire.burnt_wood) * fire.killed_wood
    np.testing.assert_allclose(decay, (1 - config.cwd_humification_eff) * fire_diag.wood_fire * killed / (fire.burnt_wood + killed), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(fire_diag.r_het, fire_diag.r_het_lit + fire_diag.r_het_som + fire_diag.r_het_cwd, rtol=1e-12)
    np.testing.assert_allclose(fire_diag.nee, fire_diag.r_auto - fire_diag.unmet_npp_deficit + fire_diag.r_het + fire_diag.fire - fire_diag.gpp, rtol=1e-12)
    np.testing.assert_allclose((quiet.C_wood - new.C_wood) * 24, fire_diag.wood_fire, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose((new.C_som_active - quiet.C_som_active) * 24, fire_diag.som_active_fire, rtol=1e-7, atol=1e-9)
    assert fire_diag.fire[0] == 0 and 0 < fire_diag.fire[1] < fire_diag.fire[2] and not np.any(diag.fire)
    for a, b in zip(new, quiet, strict=True):
        assert a[0] == b[0]
    assert len(_step(fire_config, burning, state, diagnostics=False)) == 2


def test_fire_needs_both_its_parameters_and_its_burned_area():
    config = CarbonConfig(scheme="differland")
    state, burning = init_carbon_state((3,), config), Burning(jnp.zeros(3), .001)
    for c, b in ((config, burning), (config._replace(fire=dalec993_params()), None)):
        with pytest.raises(ValueError, match="fire needs both"):
            _step(c, b, state)
    with pytest.raises(ValueError, match="no pools to burn"):
        _step(CarbonConfig(scheme="seasonal"), burning, None, diagnostics=False)


def test_clm5_values_follow_the_plants_of_a_column():
    names = list(CLM5_PFT_NAMES)
    rows = {"needleleaf_evergreen_boreal": (.80, .30, .50, .80, .15, .15, .50), "broadleaf_evergreen_tropical": (.80, .27, .45, .80, .13, .13, .45),
            "broadleaf_deciduous_tropical": (.80, .27, .45, .80, .10, .10, .35), "broadleaf_deciduous_boreal": (.80, .27, .45, .80, .13, .13, .45),
            "broadleaf_deciduous_boreal_shrub": (.80, .35, .55, .80, .17, .17, .55), "c4_grass": (.80,) * 4 + (.20, .20, .80)}
    for name, row in rows.items():                        # CLM5 Technical Note, Table 2.24.1
        assert _CLM5_FIRE[names.index(name)] == row, name
    cover = np.zeros((4, len(names)))
    cover[0, names.index("c4_grass")] = 1.
    cover[1, names.index("c4_grass")] = cover[1, names.index("broadleaf_deciduous_tropical")] = .3
    cover[1, 0] = .4                                      # bare ground does not count
    cover[2, 0] = 1.                                      # nothing but bare ground: finite, whatever it is
    cover[3, names.index("needleleaf_evergreen_boreal")] = .2
    dead = np.array([.5, .02, .3, .6])
    p = jax.tree.map(np.asarray, clm5_fire_params(cover, dead))
    lost = {q: getattr(p, "burnt_" + q) + (1 - getattr(p, "burnt_" + q)) * getattr(p, "killed_" + q) for q in ("lab", "fol", "root", "wood")}
    np.testing.assert_allclose(p.burnt_wood[[1, 3]], [.02 * .27, .6 * .3])            # wood is the trees' alone
    np.testing.assert_allclose(lost["wood"][[1, 3]], [.02, .6])                       # a dead tree loses everything, a living one nothing
    np.testing.assert_allclose(p.burnt_fol[[0, 1, 3]], [.8, (.8 + .02 * .8) / 2, .6 * .8])
    np.testing.assert_allclose(lost["fol"][[0, 1, 3]], [.96, (.96 + .02) / 2, .6])
    np.testing.assert_allclose(lost["root"][[0, 1, 3]], [.2, (.2 + .02) / 2, .6])
    np.testing.assert_allclose(lost["lab"][[0, 1, 3]], [.96, (.96 + .02) / 2, .6])
    np.testing.assert_allclose((p.burnt_root, p.burnt_som_active, p.killed_lit), 0.)
    np.testing.assert_allclose(p.burnt_lit, .5)
    assert all(np.all(np.isfinite(v)) and np.shape(v) == (4,) for v in p)
    for wrong in (cover[:, :-1], np.where(cover == 0, np.nan, cover), -cover):
        with pytest.raises(ValueError, match="CLM5 plant types"):
            clm5_fire_params(wrong, dead)
    for wrong in (dead[:-1], .5, dead + .5, np.where(dead > .5, np.nan, dead)):
        with pytest.raises(ValueError, match="one share of dead trees per column"):
            clm5_fire_params(cover, wrong)


def test_grass_and_shrubs_burn_with_clm5s_values_however_many_trees_survive():
    others = [k for k, name in enumerate(CLM5_PFT_NAMES) if k and ("shrub" in name or not name.startswith(("needleleaf", "broadleaf")))]
    assert len(others) == 8
    for dead in (0., .7):
        p = jax.tree.map(np.asarray, clm5_fire_params(np.eye(len(CLM5_PFT_NAMES))[others], np.full(8, dead)))
        for got, column in ((p.burnt_fol, 0), (p.burnt_lab, 2), (p.killed_fol, 3), (p.killed_root, 5), (p.killed_lab, 6)):
            np.testing.assert_allclose(got, np.array(_CLM5_FIRE)[others, column], rtol=1e-12)
        shrubs = ["shrub" in CLM5_PFT_NAMES[k] for k in others]
        np.testing.assert_allclose(p.burnt_wood[shrubs], .35), np.testing.assert_allclose(p.killed_wood[shrubs], .17)


def test_trees_die_in_forests_and_survive_in_savannas():
    """GFED3 (van der Werf et al. 2010, sec. 2.4.4): 1 % in savannas, more from 30 % tree cover, 60 % above 70 %."""
    np.testing.assert_allclose(tree_mortality(np.array([0., .1, .5, .9, 1.])), [.01, .01, .01 + .59 / 2, .6, .6], atol=1e-4)
    assert tree_mortality(.3) < .02 and tree_mortality(.7) > .59 and np.all(np.diff(tree_mortality(np.linspace(0, 1, 50))) > 0)


def test_every_hour_reads_its_own_month_and_the_shares_fill_it():
    monthly = jnp.arange(12.)[:, None] / 100
    area, share = jax.vmap(lambda k: burning_at(monthly, k * HOUR / 86400, HOUR))(jnp.arange(8760))
    month = np.round(np.asarray(area[:, 0]) * 100).astype(int)
    np.testing.assert_allclose(np.bincount(month, weights=np.asarray(share)), 1., rtol=1e-12)
    assert (month[31 * 24 - 1], month[31 * 24], month[59 * 24 - 1], month[59 * 24], month[-1]) == (0, 1, 1, 2, 11)
    assert float(burning_at(monthly, 365. + 31., HOUR).area[0]) == .01             # a day count that runs on over the years
