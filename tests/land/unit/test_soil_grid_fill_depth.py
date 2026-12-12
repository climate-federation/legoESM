"""SoilGridConfig.fill_depth_by: a positive total_depth solves either the top
layer (default, unchanged) or the growth factor (fixed top layer, e.g. CLM5's
2 cm, at a site's column depth)."""
from __future__ import annotations

import jax
import numpy as np
import pytest

from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid

jax.config.update("jax_enable_x64", True)


def test_default_fill_is_unchanged():
    dz = np.asarray(make_soil_grid(SoilGridConfig(total_depth=10.0)).dz)
    np.testing.assert_allclose(dz, 10.0 / 255.0 * 2.0 ** np.arange(8), rtol=1e-14)


@pytest.mark.parametrize("depth", [6.375, 10.0, 0.1600000001])
def test_growth_factor_fill_keeps_top_layer_and_depth(depth):
    g = make_soil_grid(SoilGridConfig(dz_top=0.02, total_depth=depth,
                                      fill_depth_by="growth_factor"))
    dz = np.asarray(g.dz)
    assert dz[0] == 0.02 and dz.size == 8
    np.testing.assert_allclose(dz.sum(), depth, rtol=1e-10)
    r = dz[1:] / dz[:-1]
    np.testing.assert_allclose(r, r[0], rtol=1e-12)
    assert 1.0 < r[0] < 2.3


def test_unknown_fill_and_unreachable_depth_raise():
    with pytest.raises(ValueError, match="fill_depth_by"):
        make_soil_grid(SoilGridConfig(total_depth=5.0, fill_depth_by="dz"))
    with pytest.raises(ValueError, match="no growth factor"):   # needs r <= 1
        make_soil_grid(SoilGridConfig(dz_top=1.0, total_depth=5.0,
                                      fill_depth_by="growth_factor"))
    with pytest.raises(ValueError, match="no growth factor"):   # needs r > 10
        make_soil_grid(SoilGridConfig(dz_top=1e-6, total_depth=1e6,
                                      fill_depth_by="growth_factor"))
