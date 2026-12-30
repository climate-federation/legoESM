"""Snow and the bare soil beside it with their own sunlight and heat (``snow_ground_heat = "own"``).
The solve itself: ``tests/land/test_layered_snowpack.py``; budgets: ``test_plant_types.py``."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land import multilayer_land
from legoesm.land.multilayer_land import seed_snow_layers, step_multilayer_land_with_diagnostics
from legoesm.land.snow_column import SnowColumnConfig
from legoesm.surface_albedo import snow_cover_fraction
from tests.land.unit.test_plant_types import _BARE, _COLD, _CROP, _lp, _snowy, _start, _surface

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 budgets; JAX_ENABLE_X64=1")

_LP = lambda: _lp(2, _surface(({_BARE: 1.0}, {_BARE: 1.0}, {_CROP: 1.0})))        # noqa: E731
_SUNNY = _COLD._replace(T_lowest=jnp.full(3, 270.0), sw_down=jnp.full(3, 500.0), cos_zenith=jnp.full(3, 0.6),
                        precip_total=jnp.zeros(3), precip_snow=jnp.zeros(3))


def _step(s, weather, cfg, lp=None):
    return step_multilayer_land_with_diagnostics(s, weather, cfg, 1.0, 1800.0, lat=jnp.full(3, 0.8),
                                                 land_params=_LP() if lp is None else lp)


@functools.lru_cache(maxsize=None)
def _compiled(heat):
    cfg = _snowy(2)._replace(snow_ground_heat=heat)
    lp = _LP()
    return cfg, jax.jit(lambda s, weather: _step(s, weather, cfg, lp))


def _run(heat, snow, steps=1, weather=_SUNNY):
    cfg, step = _compiled(heat)
    s = seed_snow_layers(_start(cfg, 271.0, snow=snow), cfg)
    for _ in range(steps):
        s, _, _, so = step(s, weather)
        assert not np.asarray(so.held).any()
    return s


def test_the_snow_takes_the_light_of_its_own_brightness(monkeypatch):
    """What the solve gets: cover (1 - cover) times the difference of what snow and soil absorb of
    the light on bare ground; the two parts together absorb what the ground absorbs."""
    seen, real = {}, multilayer_land.solve_snow_soil_thermal
    monkeypatch.setattr(multilayer_land, "solve_snow_soil_thermal",
                        lambda *a, **k: seen.update(k) or real(*a, **k))
    light = {}
    keep, bright = multilayer_land.clm5_canopy_light, multilayer_land._ground_albedo
    monkeypatch.setattr(multilayer_land, "clm5_canopy_light", lambda *a: light.setdefault("x", (a, keep(*a)))[1])
    soil = {}
    monkeypatch.setattr(multilayer_land, "_ground_albedo",
                        lambda a, band, *k: soil.setdefault(band, a) * 0.0 + bright(a, band, *k))
    cfg = _snowy(2)._replace(snow_ground_heat="own")
    _step(seed_snow_layers(_start(cfg, 271.0, snow=8.0), cfg), _SUNNY, cfg)
    f = snow_cover_fraction(jnp.full(3, 8.0), cfg.land_albedo)
    (args, x) = light["x"]
    ground, reaches, moved = args[4], [], 0.0
    for got, g, a in zip((x.par_ground, x.sw_ground - x.par_ground), ground, (soil[0], soil[1])):
        down = got[:, 0] / (1.0 - g)
        snow = (g - (1.0 - f) * a) / f
        moved = moved + f * (1.0 - f) * down * (a - snow)
        reaches.append(f * down * (1.0 - snow) + (1.0 - f) * down * (1.0 - a) - got[:, 0])
    np.testing.assert_allclose(reaches, 0.0, atol=1e-9)
    np.testing.assert_allclose(seen["to_snow"][:2], moved[:2], rtol=1e-6)
    assert (seen["to_snow"] < -10.0).all()                             # snow is the brighter by far


def test_patchy_snow_in_the_sun_lasts_longer():
    """Bare ground and a field under 8 kg/m2 of snow at -3 C and 500 W/m2 of sun for four hours:
    less melts, the soil beside it gets warmer.  Under a closed cover both ways agree."""
    own, shared = (_run(h, 8.0, steps=8) for h in ("own", "shared"))
    assert (own.snow_depth > shared.snow_depth + 0.05).all(), (own.snow_depth, shared.snow_depth)
    assert (own.T_soil[:, 0] > shared.T_soil[:, 0]).all()
    deep = [_run(h, 900.0) for h in ("own", "shared")]
    np.testing.assert_allclose(deep[0].snow_T_layers, deep[1].snow_T_layers, atol=1e-5)


def test_slope_through_the_step():
    def left(sun):
        cfg, step = _compiled("own")
        s = step(seed_snow_layers(_start(cfg, 271.0, snow=8.0), cfg), _SUNNY._replace(sw_down=jnp.full(3, sun)))[0]
        return jnp.sum(s.snow_T_layers[:, 0]) + jnp.sum(s.T_soil[:, 0])
    g = float(jax.grad(left)(200.0))
    assert np.isfinite(g) and g > 1e-3
    assert g == pytest.approx(float(left(201.0) - left(199.0)) / 2.0, rel=2e-2)


def test_refused_where_it_would_not_act():
    bulk = _snowy(2)._replace(snow_ground_heat="own", snow_scheme="bulk", snow_column=SnowColumnConfig())
    for cfg, why in ((_snowy(2)._replace(snow_ground_heat="both"), "expected 'shared' or 'own'"),
                     (bulk, "needs snow_scheme='layered'")):
        s = _start(cfg, 271.0, snow=8.0)
        with pytest.raises(ValueError, match=why):
            _step(s if cfg is bulk else seed_snow_layers(s, cfg), _SUNNY, cfg)
