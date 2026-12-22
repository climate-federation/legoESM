"""The projection-cost measurement against drifts of known size."""
from __future__ import annotations

import jax
import numpy as np
import pytest
from legoesm.grids.fv3_native_gridstruct import FV3_CP_AIR, FV3_GRAV, FV3_RDGAS
from legoesm.grids.gaussian import create_gaussian_grid

from scripts.validate.measure_native_projection_cost import projection_cost, worst_cost

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs x64")


def test_a_known_warming_is_reported_and_taken_back():
    area = np.asarray(create_gaussian_grid(10).grid_area, dtype=np.float64)
    rng, km = np.random.default_rng(0), 5
    ak, bk = np.linspace(500.0, 0.0, km + 1), np.linspace(0.0, 1.0, km + 1)
    shape = area.shape + (km,)
    start = dict(ps=rng.uniform(8e4, 1e5, area.shape), t=rng.uniform(220.0, 290.0, shape),
                 u=rng.normal(0, 10, shape), v=rng.normal(0, 10, shape),
                 w=rng.normal(0, 0.1, shape), q=rng.uniform(1e-4, 1e-2, shape),
                 delz=rng.uniform(-900.0, -300.0, shape))
    geometry = (np.zeros(area.shape), ak, bk, area)
    same, cost = projection_cost(start, start, geometry, 1e-8, 3.0)
    assert same["energy_w_m2"] == 0.0 and max(cost["t"] + cost["q"]) < 1e-12
    flat = {**start, "w": np.zeros(shape), "q": np.zeros(shape)}
    _, cost = projection_cost(flat, flat, geometry, 1e-8, 3.0)
    assert cost["w"] == cost["q"] == [None] * km
    warm = {**start, "t": start["t"] + 0.01}
    rec, cost = projection_cost(start, warm, geometry, 1e-8, 3.0)
    mass = ((start["ps"] - ak[0]) * area).sum() / area.sum() / FV3_GRAV
    want = mass * (FV3_CP_AIR - FV3_RDGAS) * 0.01 / 10800.0
    assert rec["energy_w_m2"] == pytest.approx(want, rel=1e-9)
    assert rec["t_increment_k"] == pytest.approx(-0.01, rel=1e-9)
    assert abs(rec["energy_after_w_m2"]) < 1e-6 * want
    assert cost["t"] == pytest.approx(
        [0.01 / np.sqrt(np.average((t - np.average(t, weights=area)) ** 2, weights=area))
         for t in np.moveaxis(warm["t"], -1, 0)], rel=1e-9)
    assert max(cost["u"] + cost["w"] + cost["delz"]) == 0.0


def test_a_level_without_spread_does_not_hide_another_samples_cost():
    got = worst_cost([dict(q=[None, None, 0.1]), dict(q=[0.02, None, 0.3])], "q")
    np.testing.assert_array_equal(got, [0.02, np.nan, 0.3])
