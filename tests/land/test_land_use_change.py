"""Tests for land-use change: clearing with the model's own pools, and the E_LUC bookkeeping.

The correctness anchor is CARBON CONSERVATION: the bookkeeping never creates or
destroys carbon, so the exact accounting identity

    cum_eluc + (product pools) - regrow_debt == (1 - slash) * cleared_C - gained_C

holds at every step (not just at equilibrium), to ~1e-9.
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp
import pytest

from legoesm.land.surface_params import N_PFT_CLM5
from legoesm.land.land_use_change import (
    ELUCState,
    LandProducts,
    LandUseChangeConfig,
    annual_eluc_series,
    clear_plants,
    default_veg_carbon_density,
    eluc_step,
    harvest,
    init_eluc_state,
    release_products,
    validate_luc_config,
    yearly_harvest,
)

_FOREST, _CROP = 1, 15          # two PFT slots with very different biomass
_CFG = LandUseChangeConfig(scheme="bookkeeping")


def _frac(idx):
    f = np.zeros((1, N_PFT_CLM5)); f[0, idx] = 1.0
    return jnp.asarray(f)


def _veg(dens):
    v = np.zeros(N_PFT_CLM5)
    for i, d in dens.items():
        v[i] = d
    return jnp.asarray(v)


def _pool_sum(st):
    return float(st.prod_1yr[0] + st.prod_10yr[0] + st.prod_100yr[0])


def _run(cfg, frac0, frac1, veg_ref, n):
    """Apply a one-step cover pulse (frac0->frac1) then n-1 quiet steps."""
    st = init_eluc_state(1)
    st, _ = eluc_step(st, frac0, frac1, veg_ref, cfg, 1.0)
    for _ in range(n - 1):
        st, _ = eluc_step(st, frac1, frac1, veg_ref, cfg, 1.0)
    return st


def test_exact_carbon_conservation_identity():
    """cum_eluc + pools - regrow_debt == (1-slash)*cleared - gained, every step."""
    Df, Dc = 10000.0, 400.0
    veg = _veg({_FOREST: Df, _CROP: Dc})
    slash = _CFG.clear_slash_frac
    expected = (1.0 - slash) * Df - Dc            # forest cleared, crop gained
    for n in (1, 3, 25, 400):
        st = _run(_CFG, _frac(_FOREST), _frac(_CROP), veg, n)
        lhs = float(st.cum_eluc[0]) + _pool_sum(st) - float(st.regrow_debt[0])
        np.testing.assert_allclose(lhs, expected, rtol=1e-9, atol=1e-6)


def test_deforestation_drains_to_committed_emission():
    """Forest -> bare: cumulative E_LUC -> (1-slash)*forest_C, pools -> 0."""
    Df = 10000.0
    veg = _veg({_FOREST: Df})                     # bare (idx0) density 0
    st = _run(_CFG, _frac(_FOREST), _frac(0), veg, 2000)   # >> 10*tau_100
    np.testing.assert_allclose(float(st.cum_eluc[0]),
                               (1.0 - _CFG.clear_slash_frac) * Df, rtol=1e-4)
    assert _pool_sum(st) < 1e-3                    # products drained


def test_afforestation_is_a_sink():
    """Bare -> forest: E_LUC is negative (uptake); regrow debt drains to 0."""
    Df = 10000.0
    veg = _veg({_FOREST: Df})
    st = _run(_CFG, _frac(0), _frac(_FOREST), veg, 2000)
    np.testing.assert_allclose(float(st.cum_eluc[0]), -Df, rtol=1e-4)
    assert float(st.regrow_debt[0]) < 1e-3
    assert float(st.cum_eluc[0]) < 0.0             # a sink


def test_deforestation_is_a_source_first_step():
    veg = _veg({_FOREST: 10000.0})
    _, eluc = eluc_step(init_eluc_state(1), _frac(_FOREST), _frac(0), veg, _CFG, 1.0)
    assert float(eluc[0]) > 0.0                     # source to atmosphere


def test_no_cover_change_no_flux():
    veg = default_veg_carbon_density()
    st0 = init_eluc_state(1)
    st1, eluc = eluc_step(st0, _frac(_FOREST), _frac(_FOREST), veg, _CFG, 1.0)
    np.testing.assert_allclose(float(eluc[0]), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(st1.cum_eluc), 0.0, atol=1e-12)


def test_product_pools_never_negative():
    veg = _veg({_FOREST: 10000.0})
    st = _run(_CFG, _frac(_FOREST), _frac(0), veg, 500)
    for p in (st.prod_1yr, st.prod_10yr, st.prod_100yr, st.regrow_debt):
        assert float(p[0]) >= 0.0


# --- config validation (dispatch discipline) ---
def test_validate_unknown_scheme_raises():
    with pytest.raises(ValueError, match="unknown land-use-change scheme"):
        validate_luc_config(LandUseChangeConfig(scheme="bogus"))


def test_validate_scheme_none_ok():
    validate_luc_config(LandUseChangeConfig(scheme="none"))     # no raise


def test_validate_burn_plus_slash_over_one_raises():
    with pytest.raises(ValueError, match="clear_burn_frac \\+ clear_slash_frac"):
        validate_luc_config(LandUseChangeConfig(
            scheme="bookkeeping", clear_burn_frac=0.7, clear_slash_frac=0.5))


def test_validate_product_fractions_must_sum_to_one():
    with pytest.raises(ValueError, match="must sum to 1"):
        validate_luc_config(LandUseChangeConfig(
            scheme="bookkeeping", prod_frac_1yr=0.5, prod_frac_10yr=0.5, prod_frac_100yr=0.5))


def test_validate_negative_product_fraction_raises():
    # Sums to 1 but a component is negative -> would drive a pool negative.
    with pytest.raises(ValueError, match="prod_frac_1yr must be >= 0"):
        validate_luc_config(LandUseChangeConfig(
            scheme="bookkeeping", prod_frac_1yr=-1.0, prod_frac_10yr=2.0, prod_frac_100yr=0.0))


def test_validate_nonpositive_tau_raises():
    with pytest.raises(ValueError, match="tau_10yr_years must be > 0"):
        validate_luc_config(LandUseChangeConfig(scheme="bookkeeping", tau_10yr_years=0.0))


def test_annual_eluc_series_deforestation_pulse():
    """3-year cover [forest, forest, bare]: E_LUC is 0, 0, then a source (PgC/yr)."""
    Df = 10000.0
    veg = _veg({_FOREST: Df})
    f_forest, f_bare = np.asarray(_frac(_FOREST)), np.asarray(_frac(0))
    pft = np.stack([f_forest, f_forest, f_bare], axis=0)          # (3, 1, npft)
    area = jnp.asarray([1.0e10])
    eluc_pgc, st = annual_eluc_series(pft, area, _CFG, veg_ref=veg)

    assert eluc_pgc.shape == (3,)
    assert float(eluc_pgc[0]) == 0.0                              # no prior year
    np.testing.assert_allclose(float(eluc_pgc[1]), 0.0, atol=1e-12)  # no cover change
    assert float(eluc_pgc[2]) > 0.0                              # deforestation = source


def test_annual_eluc_series_no_change_is_zero():
    veg = default_veg_carbon_density()
    f = np.asarray(_frac(_FOREST))
    pft = np.stack([f, f, f], axis=0)
    eluc_pgc, _ = annual_eluc_series(pft, jnp.asarray([1.0e10]), _CFG, veg_ref=veg)
    np.testing.assert_allclose(np.asarray(eluc_pgc), 0.0, atol=1e-12)


def test_annual_eluc_series_ocean_nan_area_ignored():
    """A NaN-area (ocean) cell contributes nothing to the global total."""
    Df = 10000.0
    veg = _veg({_FOREST: Df})
    f_forest = np.asarray(_frac(_FOREST))[0]
    f_bare = np.asarray(_frac(0))[0]
    # 2 cells: col0 deforests, col1 is ocean (NaN cover + NaN area).
    land = np.stack([f_forest, f_bare], axis=0)                   # (2, npft) forest->bare
    nan = np.full_like(f_forest, np.nan)
    pft = np.stack([np.stack([f_forest, nan]),                    # year0
                    np.stack([f_bare, nan])], axis=0)             # year1 -> (2,2,npft)
    area = jnp.asarray([1.0e10, np.nan])
    eluc_pgc, _ = annual_eluc_series(pft, area, _CFG, veg_ref=veg)
    # Only the land cell's deforestation flux survives (ocean NaN -> 0), finite.
    assert np.isfinite(float(eluc_pgc[1])) and float(eluc_pgc[1]) > 0.0


def test_default_veg_density_shape_and_ordering():
    v = np.asarray(default_veg_carbon_density())
    assert v.shape == (N_PFT_CLM5,)
    assert v[0] == 0.0                              # bare soil
    assert v[_FOREST] > v[_CROP] > 0.0              # forest >> crop biomass


# --- clearing with the model's own pools --------------------------------------------------------------

def _pools(n):
    from legoesm.land.carbon.config import CarbonState
    return CarbonState(C_lab=jnp.full(n, 100.0), C_fol=jnp.full(n, 300.0), C_root=jnp.full(n, 500.0), C_wood=jnp.full(n, 13000.0),
                       C_lit=jnp.full(n, 50.0), C_som_active=jnp.full(n, 1000.0), C_som_slow=jnp.full(n, 3000.0), C_som_passive=jnp.full(n, 900.0))


def _cover(*columns):
    """(ncol, 17) from one {type: share} per column."""
    f = np.zeros((len(columns), N_PFT_CLM5))
    for row, shares in zip(f, columns):
        for kind, share in shares.items():
            row[kind] = share
    return jnp.asarray(f)


_RAINFOREST, _TEMPERATE, _SHRUB, _GRASS, _MAIZE = 4, 7, 10, 14, 16


def test_clearing_takes_the_cleared_share_of_every_pool_and_loses_no_carbon():
    before = _cover({_RAINFOREST: 0.4, _GRASS: 0.2, 0: 0.2}, {_TEMPERATE: 0.5, _SHRUB: 0.5}, {_GRASS: 0.5, _MAIZE: 0.5}, {_GRASS: 0.6}, {0: 1.0}, {_RAINFOREST: 0.8})
    now = _cover({_RAINFOREST: 0.1, _GRASS: 0.5, 0: 0.2}, {_TEMPERATE: 0.25, _SHRUB: 0.5, _MAIZE: 0.25}, {_GRASS: 0.25, _MAIZE: 0.75}, {_RAINFOREST: 0.6}, {_GRASS: 1.0}, {_RAINFOREST: 0.8})
    pools, old = _pools(6), LandProducts(*(jnp.full(6, x) for x in (1.0, 2.0, 3.0)))
    new, products = clear_plants(pools, old, before, now)
    np.testing.assert_allclose(sum(new) + sum(products), sum(pools) + sum(old), rtol=1e-14)
    wood, plants = np.array([0.75, 0.25, 0.0, 0.0, 0.0, 0.0]), np.array([0.5, 0.25, 0.25, 1.0, 0.0, 0.0])        # cleared shares
    np.testing.assert_allclose(new.C_wood, 13000.0 * (1 - wood), rtol=1e-14)
    for name in ("C_lab", "C_fol", "C_root"):
        np.testing.assert_allclose(getattr(new, name), getattr(pools, name) * (1 - plants), rtol=1e-14, atol=1e-12)
    # 10 of 13 parts of the wood are stems (CLM5's croot_stem 0.3); their fate depends on the tree.
    stems = 10000.0 * wood
    np.testing.assert_allclose(products.C_year, 1.0 + 400.0 * plants + stems * 0.6, rtol=1e-14)
    np.testing.assert_allclose(products.C_decade, 2.0 + stems * np.array([0.4, 0.3, 0, 0, 0, 0]), rtol=1e-14)
    np.testing.assert_allclose(products.C_century, 3.0 + stems * np.array([0.0, 0.1, 0, 0, 0, 0]), rtol=1e-14)
    np.testing.assert_allclose(new.C_lit, 50.0 + 500.0 * plants + 3000.0 * wood, rtol=1e-14)               # fine and coarse roots
    for name in ("C_som_active", "C_som_slow", "C_som_passive"):
        np.testing.assert_array_equal(getattr(new, name), getattr(pools, name))


def test_nothing_moves_where_the_cover_stays():
    cover = _cover({_RAINFOREST: 0.4, _GRASS: 0.2}, {0: 1.0})
    pools, products = _pools(2), LandProducts(*(jnp.ones(2),) * 3)
    for a, b in zip((*pools, *products), sum(map(tuple, clear_plants(pools, products, cover, cover)), ())):
        np.testing.assert_array_equal(a, b)


def test_products_lose_nine_tenths_in_a_year_a_decade_and_a_century():
    start, hour = LandProducts(*(jnp.array([7.0]),) * 3), 3600.0
    year = 365 * 86400.0
    for pool, time in enumerate((year, 10 * year, 100 * year)):
        left, released = release_products(start, time)
        np.testing.assert_allclose(left[pool] / 7.0, 0.1, atol=0.004)                    # exp(-7.2e-8 * 365 d) = 0.103
        np.testing.assert_allclose(sum(left) + released, 21.0, rtol=1e-14)
    left, total = start, 0.0
    for _ in range(100):
        left, released = release_products(left, hour)
        total += released
    np.testing.assert_allclose(left, release_products(start, 100 * hour)[0], rtol=1e-12)
    np.testing.assert_allclose(total, release_products(start, 100 * hour)[1], rtol=1e-9)


# --- harvest ------------------------------------------------------------------------------------------

def test_harvested_wood_goes_where_clm5_and_luh2_send_it():
    """Trees above the ground: 1000 for fuel, 2000 for timber, 400 cleared where as much grows back."""
    cover = _cover({_RAINFOREST: 0.4, _GRASS: 0.4}, {_TEMPERATE: 0.5, _SHRUB: 0.0, 0: 0.5}, {_RAINFOREST: 0.25, _TEMPERATE: 0.25}, {_GRASS: 0.3, _MAIZE: 0.6})
    of = lambda fuel, timber, regrown: np.asarray(yearly_harvest(*(jnp.full(4, x) for x in (fuel, timber, regrown)), cover).wood)
    np.testing.assert_allclose(of(1000.0, 2000.0, 400.0), of(1000.0, 0.0, 0.0) + of(0.0, 2000.0, 0.0) + of(0.0, 0.0, 400.0), rtol=1e-14)
    # Of 1.3 cut 0.3 stays as litter, and 0.3 of coarse roots per stem; nothing is lost, trees in the column or not.
    fuel, timber, regrown = of(1000.0, 0.0, 0.0), of(0.0, 1000.0, 0.0), of(0.0, 0.0, 1000.0)
    np.testing.assert_allclose(fuel, np.tile([300.0 + 300.0 / 1.3, 1000.0 / 1.3, 0.0, 0.0], (4, 1)), rtol=1e-14)
    # CLM5: pprodharv10 = 1 for tropical and 0.75 for other trees; cleared stems 0.6, 0.4, 0 and 0.6, 0.3, 0.1.
    np.testing.assert_allclose(timber[:2, 1:], np.array([[0.0, 1.0, 0.0], [0.0, 0.75, 0.25]]) * 1000.0 / 1.3, rtol=1e-14)
    np.testing.assert_allclose(regrown[:3], [[300.0, 600.0, 400.0, 0.0], [300.0, 600.0, 300.0, 100.0], [300.0, 600.0, 350.0, 50.0]], rtol=1e-14)
    np.testing.assert_allclose(timber[:, 0], fuel[:, 0], rtol=1e-14)
    for x in (fuel, timber, regrown):
        np.testing.assert_allclose(x.sum(-1), 1300.0, rtol=1e-14)
    # 45 % of the growth of crops, which are two thirds of the plants of the last column.
    np.testing.assert_allclose(yearly_harvest(*(jnp.zeros(4),) * 3, cover).crops, [0.0, 0.0, 0.0, 0.3], atol=1e-15)


def test_harvest_takes_what_is_asked_for_never_more_than_there_is_and_loses_no_carbon():
    """A year in hours without growth: 2 % of the wood, five times the wood, no wood at all, and nothing asked for."""
    import jax
    cover = _cover(*({_TEMPERATE: 0.5, _MAIZE: 0.5},) * 4)
    asked = jnp.array([200.0, 50000.0, 200.0, 0.0])
    yearly = yearly_harvest(asked, 0.0 * asked, 0.0 * asked, cover)
    start, old = _pools(4)._replace(C_wood=jnp.array([13000.0, 13000.0, 0.0, 13000.0])), LandProducts(*(jnp.full(4, x) for x in (1.0, 2.0, 3.0)))
    litter = 0.02                                                                                     # gC/m2 an hour

    def hour(now, _):
        carbon, products, wood, not_found, crops = harvest(*now, yearly, litter, 3600.0)
        return (carbon, products), (wood, not_found, crops)
    (new, products), (wood, not_found, crops) = jax.lax.scan(hour, (start, old), None, length=8760)
    np.testing.assert_allclose(sum(new) + sum(products), sum(start) + sum(old), rtol=1e-12)
    for name in ("C_lab", "C_fol", "C_root", "C_som_active", "C_som_slow", "C_som_passive"):
        np.testing.assert_array_equal(getattr(new, name), getattr(start, name))
    np.testing.assert_allclose((wood + not_found).sum(0), 1.3 * asked, rtol=1e-10)
    np.testing.assert_allclose(wood.sum(0), [260.0, 13000.0, 0.0, 0.0], rtol=1e-4)
    assert np.all(np.asarray(wood) >= 0) and np.all(np.asarray(not_found) >= 0) and np.all(np.asarray(new.C_wood) >= 0) and new.C_wood[1] < 13.0
    np.testing.assert_allclose(crops.sum(0), 0.45 * 0.5 * litter * 8760, rtol=1e-10)
    np.testing.assert_allclose(new.C_lit - 50.0, wood.sum(0) * (0.3 + 0.3 / 1.3) / 1.3 - crops.sum(0), rtol=1e-9)
    np.testing.assert_allclose(products.C_year - 1.0, wood.sum(0) / 1.69 + crops.sum(0), rtol=1e-9)


def test_crops_are_taken_from_the_litter_that_is_there():
    yearly = yearly_harvest(*(jnp.zeros(3),) * 3, _cover(*({_MAIZE: 1.0},) * 3))
    pools, products = _pools(3)._replace(C_lit=jnp.array([50.0, 1.0, 0.0])), LandProducts(*(jnp.zeros(3),) * 3)
    new, products, _, _, crops = harvest(pools, products, yearly, 10.0, 3600.0)
    np.testing.assert_allclose(crops, [4.5, 1.0, 0.0], rtol=1e-14)
    np.testing.assert_allclose(new.C_lit, [45.5, 0.0, 0.0], rtol=1e-14)
    np.testing.assert_array_equal(products.C_year, crops)


def test_harvest_has_a_slope_with_and_without_wood():
    import jax
    from jax.test_util import check_grads
    yearly = yearly_harvest(*(jnp.full(3, 500.0),) * 3, _cover(*({_TEMPERATE: 0.5, _MAIZE: 0.5},) * 3))
    def products(wood, litter):
        return sum(harvest(_pools(3)._replace(C_wood=wood), LandProducts(*(jnp.zeros(3),) * 3), yearly, litter, 3600.0)[1])
    check_grads(products, (jnp.array([13000.0, 5.0, 0.05]), jnp.full(3, 0.02)), order=1, modes=["rev"], rtol=1e-6)
    slope = jax.grad(lambda w: products(w, jnp.full(3, 0.02)).sum())(jnp.zeros(3))                    # all of the first wood is taken
    np.testing.assert_allclose(slope, 1.0 - (0.3 * 1000.0 + 0.3 / 1.3 * 1000.0 + 0.3 * 500.0) / 1950.0, rtol=1e-12)


def test_a_harvest_file_needs_clearing():
    validate_luc_config(LandUseChangeConfig(scheme="clearing", harvest_file="wood.nc"))
    for scheme in ("none", "bookkeeping"):
        with pytest.raises(ValueError, match="needs scheme: clearing"):
            validate_luc_config(LandUseChangeConfig(scheme=scheme, harvest_file="wood.nc"))
