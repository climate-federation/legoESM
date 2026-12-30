"""Rain and snow sorted again by the air temperature (``rain_snow_split = "clm5"``)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.land.multilayer_land import (
    resort_precipitation, seed_snow_layers, step_multilayer_land_with_diagnostics)
from tests.land.unit.test_plant_types import _BARE, _COLD, _SPRUCE, _lp, _snowy, _start, _surface

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 budgets; JAX_ENABLE_X64=1")

_WARMTH = np.array([-5.0, -1.0, 0.0, 0.05, 0.7, 1.0, 1.95, 2.0, 2.1, 6.0])      # of the lowest air [K above freezing]
# rounded minus straight ramp at the default width 0.1, rain as a share of the precipitation
_GAP = np.array([0.0, 0.0, 0.0125, 0.003125, 0.0, 0.0, -0.003125, -0.0125, 0.0, 0.0])


def _air(warmth, total=2e-4, snow=5e-5):
    one = jnp.ones(len(warmth))
    return jax.tree.map(lambda x: one * jnp.ravel(x)[0] if x is not None else None, _COLD)._replace(
        T_lowest=constants.T_freeze + jnp.asarray(warmth), precip_total=total * one, precip_snow=snow * one)


def _split(warmth, width=None, firn=None, **kw):
    cfg = _snowy(2)._replace(rain_snow_split="clm5")
    cfg = cfg._replace(thermal=cfg.thermal._replace(firn_ground=firn))
    return resort_precipitation(_air(warmth, **kw), cfg if width is None else cfg._replace(rain_snow_split_width=width))


def _clm5(warmth, all_snow, slope=0.5, rain=1.5e-4, snow=5e-5):
    """repartition_rain_snow_one_col and sens_heat_from_precip_conversion of atm2lndMod.F90."""
    frac_rain = np.minimum(1.0, np.maximum(0.0, (warmth - all_snow) * slope))
    total = rain + snow
    new = total - total * frac_rain
    return new, (new - snow) * constants.L_f


@pytest.mark.parametrize("firn, all_snow", [(None, 0.0), (True, -2.0)])
def test_straight_ramp_is_clm5s(firn, all_snow):
    f, heat = _split(_WARMTH, 0.0, None if firn is None else jnp.ones(len(_WARMTH), bool))
    snow, h = _clm5(_WARMTH, all_snow)
    np.testing.assert_allclose(f.precip_snow, snow, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(heat, h, rtol=1e-12, atol=1e-10)
    np.testing.assert_array_equal(f.precip_total, _air(_WARMTH).precip_total)


def test_gap_of_the_rounded_corners():
    f, _ = _split(_WARMTH)
    gap = 1.0 - np.asarray(f.precip_snow) / 2e-4 - np.clip(_WARMTH / 2.0, 0.0, 1.0)
    np.testing.assert_allclose(gap, _GAP, rtol=1e-6, atol=1e-12)
    assert ((np.asarray(f.precip_snow) >= 0.0) & (np.asarray(f.precip_snow) <= 2e-4)).all()


@pytest.mark.parametrize("warmth", [0.03, 1.0, 1.96])
def test_gradient(warmth):
    def snow_and_heat(w, total):
        f, heat = _split(jnp.array([w]), total=total)
        return 1e4 * f.precip_snow[0], heat[0]
    check_grads(snow_and_heat, (warmth, 2e-4), order=1, rtol=1e-5)
    assert abs(jax.grad(lambda w: snow_and_heat(w, 2e-4)[0])(warmth)) > 0.1


def test_as_delivered_by_default_and_unknown_refused():
    f, cfg = _air(_WARMTH), _snowy(2)
    assert cfg.rain_snow_split == "air" and resort_precipitation(f, cfg) == (f, None)
    with pytest.raises(ValueError, match="rain_snow_split"):
        resort_precipitation(f, cfg._replace(rain_snow_split="clm4"))


@pytest.mark.parametrize("max_iters, heat_of", [(60, "shared"), (1, "shared"), (1, "own")])
def test_the_step_takes_the_sorted_snow_and_gives_the_fusion_heat_to_the_air(max_iters, heat_of):
    """Spruce at 0.5 K with little snow in its rain, bare ground at 1.5 K, and a column whose
    wind is broken (held).  The step is that with the sorted snow as forcing, and the air gets
    the heat of fusion of the change on top: nothing else differs.  So the budgets of the step
    (test_plant_types.py: solved, fallback) hold here too.  With one iteration the canopies are
    not solved and take the fallback."""
    on = _snowy(2)._replace(rain_snow_split="clm5", snow_ground_heat=heat_of)
    on = on._replace(surface_scheme=on.surface_scheme._replace(max_iters=max_iters))
    lp = _lp(2, _surface(({_SPRUCE: 1.0}, {_BARE: 1.0}, {_BARE: 1.0})))
    s = seed_snow_layers(_start(on, 272.0, snow=20.0), on)
    f = _COLD._replace(T_lowest=constants.T_freeze + jnp.array([0.5, 1.5, 0.5]), precip_total=jnp.full(3, 4e-4),
                       precip_snow=jnp.array([1e-4, 3e-4, 0.0]), u_lowest=_COLD.u_lowest.at[2].set(jnp.nan))
    step = lambda f, cfg: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.array([1.0, 1.0, 1.1]), land_params=lp)
    by_hand, heat = resort_precipitation(f, on)
    np.testing.assert_allclose(heat, constants.L_f * np.array([2e-4, -2e-4, 3e-4]), rtol=1e-9)
    (s1, r1, _, d1), (s0, r0, _, _) = step(f, on), step(by_hand, on._replace(rain_snow_split="air"))
    assert np.asarray(d1.held).tolist() == [False, False, True]
    assert bool(d1.fallback[0]) == (max_iters == 1)
    np.testing.assert_allclose(r1.shflx - r0.shflx, heat, rtol=1e-9)
    for a, b in ((s1, s0), (r1._replace(shflx=0.0), r0._replace(shflx=0.0))):
        jax.tree.map(np.testing.assert_array_equal, a, b)
    (s2, _, _, _) = step(f, on._replace(rain_snow_split="air"))
    snow = lambda s: float(s.snow_depth[0] + s.W_canopy_snow[0])               # on the ground and the leaves
    assert snow(s1) > snow(s2) + 0.2                                           # and it does snow more
