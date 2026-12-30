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
    """What the solve gets on bare ground, from the parts themselves: the light of each band, the
    brightness of the snow (SNICAR's, for the step's beam and diffuse light) and of the soil, and
    the cover: cover (1 - cover) times what a square metre of snow absorbs more than one of soil."""
    seen, soil, real = [], {}, {k: getattr(multilayer_land, k) for k in (
        "solve_snow_soil_thermal", "_pack_albedo", "_ground_albedo")}
    monkeypatch.setattr(multilayer_land, "solve_snow_soil_thermal",
                        lambda *a, **k: seen.append(k["to_snow"]) or real["solve_snow_soil_thermal"](*a, **k))
    monkeypatch.setattr(multilayer_land, "_pack_albedo",
                        lambda *a: soil.setdefault("snow", real["_pack_albedo"](*a)))
    monkeypatch.setattr(multilayer_land, "_ground_albedo",
                        lambda a, band, *k: soil.setdefault(band, a) * 0.0 + real["_ground_albedo"](a, band, *k))
    cfg = _snowy(2)._replace(snow_ground_heat="own")
    _step(seed_snow_layers(_start(cfg, 271.0, snow=8.0), cfg), _SUNNY, cfg)
    f, want = np.asarray(snow_cover_fraction(jnp.full(3, 8.0), cfg.land_albedo)), 0.0
    for band in (0, 1):                                    # half of the light each, ultraviolet in the first
        dif = multilayer_land._diffuse_share(_SUNNY, band)
        snow = (1.0 - dif) * soil["snow"][:, band, 0] + dif * soil["snow"][:, band, 1]
        want = want + f * (1.0 - f) * 0.5 * _SUNNY.sw_down * (soil[band] - snow)
    assert len(seen) > 1                                               # the canopy's trials and the step itself
    for to_snow in seen:
        np.testing.assert_allclose(to_snow[:2], want[:2], rtol=1e-6)
        assert (to_snow < -10.0).all()                                 # snow is the brighter by far


def test_patchy_snow_in_the_sun_lasts_longer():
    """Bare ground and a field under 8 kg/m2 of snow at -3 C and 500 W/m2 of sun for four hours:
    less melts, the soil beside it gets warmer.  Under a closed cover both ways agree."""
    own, shared = (_run(h, 8.0, steps=8) for h in ("own", "shared"))
    assert (own.snow_depth > shared.snow_depth + 0.05).all(), (own.snow_depth, shared.snow_depth)
    assert (own.T_soil[:, 0] > shared.T_soil[:, 0]).all()
    deep = [_run(h, 900.0) for h in ("own", "shared")]
    np.testing.assert_allclose(deep[0].snow_T_layers, deep[1].snow_T_layers, atol=1e-5)


def test_slopes_through_the_step():
    """Against finite differences: in the sunlight, and in the snow, which sets the cover."""
    def left(sun, snow=8.0):
        cfg, step = _compiled("own")
        s = step(seed_snow_layers(_start(cfg, 268.0, snow=snow), cfg), _SUNNY._replace(sw_down=jnp.full(3, sun)))[0]
        return jnp.sum(s.snow_T_layers[:, 0]) + jnp.sum(s.T_soil[:, 0])
    sun, snow = (float(g) for g in jax.grad(left, argnums=(0, 1))(200.0, 8.0))
    assert sun > 1e-3 and sun == pytest.approx(float(left(200.5) - left(199.5)), rel=2e-2)
    assert abs(snow) > 1e-3 and snow == pytest.approx(float(left(200.0, 8.01) - left(200.0, 7.99)) / 0.02, rel=2e-2)


def test_refused_where_it_would_not_act():
    bulk = _snowy(2)._replace(snow_ground_heat="own", snow_scheme="bulk", snow_column=SnowColumnConfig())
    own = _snowy(2)._replace(snow_ground_heat="own")
    explicit = own._replace(surface_scheme=own.surface_scheme._replace(implicit_ground_flux=False))
    ryu = own._replace(surface_scheme=own.surface_scheme._replace(sw_scheme="ryu"))
    for cfg, why in ((own._replace(snow_ground_heat="both"), "expected 'shared' or 'own'"),
                     (bulk, "snow_ground_heat='own' needs"), (explicit, "snow_ground_heat='own' needs"),
                     (ryu, "snow_ground_heat='own' needs"),
                     (own._replace(albedo_by_band=False), "snow_ground_heat='own' needs")):
        s = _start(cfg, 271.0, snow=8.0)
        with pytest.raises(ValueError, match=why):
            _step(s if cfg is bulk else seed_snow_layers(s, cfg), _SUNNY, cfg)
