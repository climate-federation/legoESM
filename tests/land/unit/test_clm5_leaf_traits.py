"""CLM5's leaf respiration and the growth temperature its plants need, carried by the land state."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land.canopy import photosynthesis as ph
from legoesm.land.multilayer_land import growth_temperature_of_soil
from legoesm.land.restart import merge_land_restart_into_template
from tests.land.unit import test_plant_types as tpt

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"), reason="written for float64")


@pytest.mark.parametrize("kind, intercept, nitrogen, c4", [
    (1, 1.4995, 1.43, False), (4, 1.756, 1.62, False), (13, 2.1956, 0.86, False), (14, 2.1956, 0.67, True)])
@pytest.mark.parametrize("leaf_area", [0.3, 4.0])
def test_leaf_respiration_as_clm5(kind, intercept, nitrogen, c4, leaf_area):
    """PhotosynthesisMod.F90 by hand: lmr25top, the canopy factors of sunlit plus shaded leaves, the
    response to the leaf's temperature, and less in sparse canopies."""
    growth, T, tf, gas = 17.0, 295.0, constants.T_freeze, constants.R_universal
    top = intercept + nitrogen * 0.2061 - 0.0402 * growth
    by_hand = top * (1.0 - np.exp(-0.30 * leaf_area)) / 0.30 * min(0.2 * np.exp(3.218 * leaf_area), 1.0)
    if c4:
        by_hand *= 2.0 ** ((T - (tf + 25.0)) / 10.0) / (1.0 + np.exp(1.3 * (T - (tf + 55.0))))
    else:
        scale = 1.0 + np.exp((-150650.0 + 490.0 * (tf + 25.0)) / (gas * (tf + 25.0)))
        by_hand *= np.exp(46390.0 / (gas * (tf + 25.0)) * (1.0 - (tf + 25.0) / T))
        by_hand *= scale / (1.0 + np.exp((-150650.0 + 490.0 * T) / (gas * T)))
    rd25 = ph.clm5_leaf_respiration_25(jnp.asarray([kind]), jnp.asarray([growth]), jnp.asarray([leaf_area]))
    leaf = [jnp.asarray([v]) for v in (T, 280.0, 900.0, 60.0)]
    got = (ph.c4_assimilation(*leaf, rd25=rd25) if c4 else
           ph.c3_assimilation(*leaf, jnp.asarray([growth]), rd25=rd25))
    np.testing.assert_allclose(np.asarray(got.rd), by_hand, rtol=2e-5)      # its own gas constant


def test_growth_temperature_is_a_ten_day_mean_from_the_soils():
    cfg, step = tpt._step(3)
    s = tpt._start(cfg, 285.0)
    np.testing.assert_allclose(np.asarray(s.TgC), 285.0 - constants.T_freeze, rtol=1e-12)
    s2 = step(s, tpt._DAY, tpt._lp(3))[0]
    air = np.asarray(tpt._DAY.T_lowest) - constants.T_freeze
    np.testing.assert_allclose(np.asarray(s2.TgC - s.TgC), 1800.0 / (10 * 86400.0) * (air - np.asarray(s.TgC)),
                               rtol=1e-6)


def test_land_restart_without_it_takes_the_soils():
    cfg = tpt._cfg(3)
    old = tpt._start(cfg, 281.0)._replace(TgC=None)
    merged = merge_land_restart_into_template(old, tpt._start(cfg, 295.0), cfg)
    np.testing.assert_allclose(np.asarray(merged.TgC), np.asarray(growth_temperature_of_soil(old.T_soil, cfg)),
                               rtol=1e-12)


def test_sensitivity_to_the_growth_temperature():
    """Reverse mode against differences for the column's evaporation, through respiration and capacity of
    every type, bare ground (no leaves) included."""
    cfg, step = tpt._step(3)
    s, lp = tpt._start(cfg, 290.0), tpt._lp(3)
    assert float(jnp.min(lp.tiles.params.LAI)) == 0.0

    def evaporation(t):
        return jnp.sum(step(s._replace(TgC=t), tpt._DAY, lp)[3].lhflx)
    t = jnp.asarray([14.0, 21.0, 17.0])
    grad = np.asarray(jax.grad(evaporation)(t))
    for c in range(3):
        d = jnp.zeros(3).at[c].set(0.5)
        by_hand = float(evaporation(t + d) - evaporation(t - d))
        assert abs(by_hand) > 1e-2
        np.testing.assert_allclose(grad[c], by_hand, rtol=2e-2)
