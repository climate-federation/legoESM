"""Leaf capacity and stomatal slope per place (``CarbonConfig.leaf_capacity_scale``, ``stomatal_slope_scale``)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.canopy.config import PlantTiles
from legoesm.land.carbon.global_init import with_fitted_parameters
from legoesm.land.config import LandConfig
from legoesm.land.slab_land import step_land_with_diagnostics
from legoesm.land.surface_scheme.patch_mosaic import flat_plant_types
from legoesm.land.surface_scheme.two_leaf_canopy import scale_leaf_traits
from tests.land.integration.test_prognostic_lai_interception import _case, _step, fp64_policy  # noqa: F401
from tests.land.integration.test_canopy_carbon_coupling import _canopy_params, _make_forcing


def test_factors_of_one_leave_the_canopy_untouched():
    cfg, _, _, params = _case()
    assert scale_leaf_traits(params, cfg) is params and scale_leaf_traits(None, cfg) is None


def test_each_factor_scales_its_trait_of_both_leaf_types_at_its_own_column():
    cfg, _, _, _ = _case()
    p, capacity, slope = _canopy_params(3), jnp.array([0.5, 1.0, 2.0]), jnp.array([1.5, 1.0, 0.7])
    scaled = lambda q, *f: scale_leaf_traits(q, cfg._replace(carbon=cfg.carbon._replace(**dict(zip(("leaf_capacity_scale", "stomatal_slope_scale"), f)))))
    expected = dict(Vcmax25_C3_leaf=capacity, Vcmax25_C4_leaf=capacity, m_C3=slope, m_C4=slope)
    for name, before, after in zip(p._fields, p, scaled(p, capacity, slope)):
        if before is not None:
            np.testing.assert_array_equal(after, before * expected.get(name, 1.0), err_msg=name)
    # The largest types of a column share its factor, on a flat axis and on a grid of faces.
    traits = {k: jnp.stack([getattr(p, k), 3.0 * getattr(p, k)], axis=-1) for k in expected}
    types = lambda **own: p._replace(tiles=PlantTiles(jnp.full((3, 2), 0.5), type(p)(**{**dict.fromkeys(p._fields), **own})))
    grid = lambda x: x.reshape((3, 1, 1) + x.shape[1:])
    on_faces = scaled(jax.tree.map(grid, types(**traits)), grid(capacity), grid(slope)).tiles.params
    for name, factor in expected.items():
        by_hand = traits[name] * factor[:, None]
        np.testing.assert_array_equal(getattr(scaled(types(**traits), capacity, slope).tiles.params, name), by_hand)
        np.testing.assert_array_equal(getattr(on_faces, name), grid(by_hand))
    # A type without a slope of its own has the column's, factor included.
    flat = flat_plant_types(scaled(types(**{k: v for k, v in traits.items() if k != "m_C3"}), capacity, slope))
    np.testing.assert_array_equal(flat.m_C3, jnp.repeat(p.m_C3 * slope, 2))
    np.testing.assert_array_equal(flat.m_C4, (traits["m_C4"] * slope[:, None]).ravel())


def test_the_file_of_a_fit_changes_the_leaf_of_its_place(tmp_path):
    cfg, _, _, _ = _case()
    p = _canopy_params(2)
    np.savez(tmp_path / "fit.npz", place=[1], lat=[45.0], lon=[90.0], leaf_capacity_scale=[0.6], stomatal_slope_scale=[1.4])
    carbon, _ = with_fitted_parameters(cfg.carbon, tmp_path / "fit.npz", np.full(2, 45.0), np.array([0.0, 90.0]))
    out = scale_leaf_traits(p, cfg._replace(carbon=carbon))
    for name, factor in dict(Vcmax25_C3_leaf=0.6, Vcmax25_C4_leaf=0.6, m_C3=1.4, m_C4=1.4).items():
        np.testing.assert_allclose(getattr(out, name), getattr(p, name) * jnp.array([1.0, factor]), rtol=1e-14)


@jax.jit
def _hour(scales, by_hand):
    """One daylight hour; ``scales`` through the configuration, ``by_hand`` on the leaf itself, both (capacity, slope)."""
    cfg, state, carbon, p = _case()
    cfg = cfg._replace(carbon=cfg.carbon._replace(leaf_capacity_scale=scales[:1], stomatal_slope_scale=scales[1:]))
    p = p._replace(Vcmax25_C3_leaf=p.Vcmax25_C3_leaf * by_hand[0], Vcmax25_C4_leaf=p.Vcmax25_C4_leaf * by_hand[0],
                   m_C3=p.m_C3 * by_hand[1], m_C4=p.m_C4 * by_hand[1])
    return _step(state, carbon, cfg, p, _make_forcing(1, 700.0, 0.8))


def test_the_land_step_sees_the_scaled_leaf():
    """The step with factors is the step with the leaf changed by hand, and differs from the default one."""
    one, two = jnp.ones(2), jnp.array([0.6, 1.4])
    scaled, hand, plain = _hour(two, one), _hour(one, two), _hour(one, one)
    for a, b in zip(jax.tree.leaves(scaled), jax.tree.leaves(hand)):
        np.testing.assert_array_equal(a, b)
    assert float(scaled[3].gpp[0]) < 0.95 * float(plain[3].gpp[0])


def test_gradient_of_photosynthesis_and_latent_heat():
    def fluxes(scales):
        _, response, _, surface = _hour(scales, jnp.ones(2))
        return surface.gpp[0] * 1e4 + response.lhflx[0]               # both of order 1 to 100
    at, step = jnp.array([0.8, 1.2]), 1e-4
    slope = np.asarray(jax.jit(jax.grad(fluxes))(at))
    differences = [(fluxes(at.at[i].add(step)) - fluxes(at.at[i].add(-step))) / (2 * step) for i in range(2)]
    np.testing.assert_allclose(slope, differences, rtol=1e-3)
    assert np.all(np.abs(slope) > 1e-2)


def test_refused_where_no_two_leaf_canopy_would_read_them():
    cfg, _, _, params = _case()
    cfg = cfg._replace(carbon=cfg.carbon._replace(leaf_capacity_scale=0.9))
    with pytest.raises(ValueError, match="two-leaf canopy"):
        scale_leaf_traits(None, cfg)
    with pytest.raises(ValueError, match="two-leaf canopy"):
        scale_leaf_traits(params, cfg._replace(surface_scheme=object()))
    with pytest.raises(ValueError, match="leaf capacity and slope"):       # a default slope would drop the factor
        scale_leaf_traits(params._replace(m_C3=None), cfg)
    # The slab land model asks the same function, whatever its surface scheme.
    slab = LandConfig()
    with pytest.raises(ValueError, match="two-leaf canopy"):
        step_land_with_diagnostics(None, None, slab._replace(carbon=slab.carbon._replace(stomatal_slope_scale=1.1)), 1.0, 60.0)
