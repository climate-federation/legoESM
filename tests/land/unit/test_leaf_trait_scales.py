"""Leaf capacity and stomatal slope per place (``CarbonConfig.leaf_capacity_scale``, ``stomatal_slope_scale``)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.land.canopy.config import PlantTiles
from legoesm.land.multilayer_land import scale_leaf_traits
from tests.land.integration.test_prognostic_lai_interception import _case, _step, fp64_policy  # noqa: F401
from tests.land.integration.test_canopy_carbon_coupling import _canopy_params, _make_forcing

CAPACITY, SLOPE = 0.6, 1.4


def _changed(**scales):
    cfg, state, carbon, params = _case()
    return cfg._replace(carbon=cfg.carbon._replace(**scales)), state, carbon, params


def test_factors_of_one_leave_the_canopy_untouched():
    cfg, _, _, params = _case()
    assert scale_leaf_traits(params, cfg) is params and scale_leaf_traits(None, cfg) is None


def test_each_factor_scales_its_trait_of_both_leaf_types_at_its_own_column():
    cfg, _, _, _ = _case()
    p, capacity, slope = _canopy_params(3), jnp.array([0.5, 1.0, 2.0]), jnp.array([1.5, 1.0, 0.7])
    out = scale_leaf_traits(p, cfg._replace(carbon=cfg.carbon._replace(leaf_capacity_scale=capacity, stomatal_slope_scale=slope)))
    expected = dict(Vcmax25_C3_leaf=capacity, Vcmax25_C4_leaf=capacity, m_C3=slope, m_C4=slope)
    for name, before, after in zip(p._fields, p, out):
        np.testing.assert_array_equal(after, before if name not in expected else before * expected[name], err_msg=name) if before is not None else None
    # The largest types of a column share its factor.
    two = p._replace(**{k: jnp.stack([getattr(p, k), 3.0 * getattr(p, k)], axis=1) for k in expected})
    tiles = scale_leaf_traits(p._replace(tiles=PlantTiles(jnp.full((3, 2), 0.5), two)),
                              cfg._replace(carbon=cfg.carbon._replace(leaf_capacity_scale=capacity, stomatal_slope_scale=slope))).tiles.params
    for name, factor in expected.items():
        np.testing.assert_array_equal(getattr(tiles, name), getattr(two, name) * factor[:, None])


def test_the_land_step_sees_the_scaled_leaf():
    """The step with factors is the step with the leaf changed by hand, and differs from the default one."""
    cfg, state, carbon, params = _changed(leaf_capacity_scale=jnp.array([CAPACITY]), stomatal_slope_scale=jnp.array([SLOPE]))
    by_hand = params._replace(Vcmax25_C3_leaf=params.Vcmax25_C3_leaf * CAPACITY, Vcmax25_C4_leaf=params.Vcmax25_C4_leaf * CAPACITY,
                              m_C3=params.m_C3 * SLOPE, m_C4=params.m_C4 * SLOPE)
    forcing, default = _make_forcing(1, 700.0, 0.8), _case()[0]
    scaled, hand, plain = (_step(state, carbon, c, p, forcing) for c, p in ((cfg, params), (default, by_hand), (default, params)))
    for a, b in zip(jax.tree.leaves(scaled), jax.tree.leaves(hand)):
        np.testing.assert_array_equal(a, b)
    assert float(scaled[3].gpp[0]) < 0.95 * float(plain[3].gpp[0])


@pytest.mark.parametrize("name", ["leaf_capacity_scale", "stomatal_slope_scale"])
def test_gradient_of_photosynthesis_and_latent_heat(name):
    def fluxes(value):
        cfg, state, carbon, params = _changed(**{name: value})
        _, response, _, surface = _step(state, carbon, cfg, params, _make_forcing(1, 700.0, 0.8))
        return surface.gpp[0] * 1e6 + response.lhflx[0]
    check_grads(fluxes, (jnp.array([0.8]),), order=1, modes=["rev"], eps=1e-4, rtol=1e-3)
    assert float(jnp.abs(jax.grad(lambda v: fluxes(v))(jnp.array([0.8]))[0])) > 1e-3


def test_refused_where_no_two_leaf_canopy_would_read_them():
    cfg, _, _, params = _changed(leaf_capacity_scale=0.9)
    with pytest.raises(ValueError, match="two-leaf canopy"):
        scale_leaf_traits(None, cfg)
    with pytest.raises(ValueError, match="two-leaf canopy"):
        scale_leaf_traits(params, cfg._replace(surface_scheme=object()))
