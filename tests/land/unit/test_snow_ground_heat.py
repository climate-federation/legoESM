"""Snow and the bare soil beside it with their own sunlight and heat (``snow_ground_heat = "own"``).
The solve itself: ``tests/land/test_layered_snowpack.py``; budgets and slopes: ``test_plant_types.py``."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land import multilayer_land
from legoesm.land.multilayer_land import seed_snow_layers, step_multilayer_land_with_diagnostics
from legoesm.land.snow_column import SnowColumnConfig
from legoesm.land.surface_water import covered_fraction
from legoesm.surface_albedo import snow_cover_fraction
from tests.land.test_layered_snowpack import _assert_store_step_closes
from tests.land.unit.test_plant_types import _BARE, _COLD, _CROP, _SPRUCE, _lp, _snowy, _start, _surface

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


@pytest.mark.parametrize("plants", [False, True])
def test_each_part_takes_the_light_of_its_own_brightness(monkeypatch, plants):
    """What the solve gets, from the parts themselves: the light of each band (on bare ground the
    sun's, under plants what they let the ground absorb, over what it absorbs of a unit), what
    each snow layer and the soil beneath absorb of it (SNICAR's, for the step's beam and diffuse
    light), the brightness of the soil beside, and the cover.  In every solve; it adds up to zero.
    And what water on the ground loses to the air by day: less by the light that bare ground takes."""
    seen, own, real = [], {}, {k: getattr(multilayer_land, k) for k in (
        "solve_snow_soil_thermal", "_pack_albedo", "_ground_albedo", "clm5_canopy_light")}
    monkeypatch.setattr(multilayer_land, "solve_snow_soil_thermal",
                        lambda *a, **k: seen.append((k["own_light"], a[10], k)) or real["solve_snow_soil_thermal"](*a, **k))
    monkeypatch.setattr(multilayer_land, "_pack_albedo",
                        lambda *a, **k: own.setdefault("snow", real["_pack_albedo"](*a, layers=True)) if k
                        else real["_pack_albedo"](*a))
    monkeypatch.setattr(multilayer_land, "_ground_albedo",
                        lambda a, band, *k: own.setdefault(band, a) * 0.0 + real["_ground_albedo"](a, band, *k))
    monkeypatch.setattr(multilayer_land, "clm5_canopy_light",
                        lambda *a, **k: own.setdefault("light", real["clm5_canopy_light"](*a, **k)))
    cfg = _snowy(2)._replace(snow_ground_heat="own", surface_water_scheme="clm5")
    lp = _LP() if not plants else _lp(2, _surface(({_SPRUCE: 0.8, _BARE: 0.2}, {_CROP: 1.0}, {_CROP: 1.0})))
    _step(seed_snow_layers(_start(cfg, 271.0, snow=8.0), cfg), _SUNNY, cfg, lp._replace(
        saturated_area=jnp.zeros(3), topographic_slope_deg=jnp.full(3, 0.2)))
    par, both = (np.asarray(jnp.sum(lp.tiles.share * getattr(own["light"], k), 1))[:, None] for k in ("par_ground", "sw_ground"))
    absorbed = (par, both - par)
    f = np.asarray(snow_cover_fraction(jnp.full(3, 8.0), cfg.land_albedo))[:, None]
    bright, takes = map(np.asarray, own["snow"])
    want, bare = np.zeros((3, takes.shape[-1])), 0.0
    for band in (0, 1):                                    # half of the light each, ultraviolet in the first
        dif = np.asarray(multilayer_land._diffuse_share(_SUNNY, band))[:, None]
        mixed = lambda x: (1.0 - dif) * x[:, band, 0] + dif * x[:, band, 1]                    # noqa: E731
        soil = np.asarray(own[band])[:, None]
        mean = 1.0 - f * mixed(bright[..., None]) - (1.0 - f) * soil                           # of the ground
        light = absorbed[band] / mean if plants else 0.5 * np.asarray(_SUNNY.sw_down)[:, None]
        want = want + light * f * mixed(takes)
        want[:, :1] -= light * f * mean
        want[:, -1:] += light * (1.0 - f) * (1.0 - soil - mean)
        bare = bare + (light * (1.0 - soil - mean))[:, 0]
    assert len(seen) > 1                                   # the canopy's trials and the step itself
    _, G, k = seen[-1]
    np.testing.assert_allclose(k["pond"][3][:2], (k["surface_conductance"] * (constants.T_freeze - k["skin_ref"])
                                                  - G - bare)[:2], rtol=1e-6)
    for got, _, _ in seen:
        np.testing.assert_allclose(got[:2], want[:2], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(jnp.sum(got, 1), 0.0, atol=1e-11)
    under = 0.5 * 500.0 * f[:2, 0] * (takes[:2, 0, 1, -1] + takes[:2, 1, 1, -1])
    least = 1.0 if plants else 10.0
    assert (want[:2, 0] < -least).all() and (bare[:2] > least).all() and (under > 2.0).all(), (want, under)   # snow is bright


def test_patchy_snow_in_the_sun_lasts_longer():
    """Bare ground and a field under 8 kg/m2 of snow at -3 C and 500 W/m2 of sun for four hours:
    less melts, the soil beside it gets warmer.  Under a closed cover, below a top layer of
    180 kg/m2 that takes all the light, both ways agree."""
    own, shared = (_run(h, 8.0, steps=8) for h in ("own", "shared"))
    assert (own.snow_depth > shared.snow_depth + 0.05).all(), (own.snow_depth, shared.snow_depth)
    assert (own.T_soil[:, 0] > shared.T_soil[:, 0]).all()
    deep = [_run(h, 900.0) for h in ("own", "shared")]
    np.testing.assert_allclose(deep[0].snow_T_layers, deep[1].snow_T_layers, rtol=0, atol=1e-3)


def test_puddles_freeze_by_the_cold_air():
    """Water on ground just above freezing in air at -8 C: with a surface of its own it freezes into
    the snow (CLM5 ``hs_h2osfc``), else only once the soil is frozen: what that surface loses to the air,
    and up to half as much again into the soil, which cools too.  Water and energy close."""
    lp = _LP()._replace(saturated_area=jnp.zeros(3), topographic_slope_deg=jnp.full(3, 0.2))
    night = _SUNNY._replace(T_lowest=jnp.full(3, 265.0), sw_down=jnp.zeros(3), cos_zenith=jnp.zeros(3),
                            lw_down=jnp.full(3, 220.0), q_lowest=jnp.full(3, 0.0015))
    frozen = {}
    for heat in ("own", "shared"):
        cfg = _snowy(2)._replace(snow_ground_heat=heat, surface_water_scheme="clm5")
        s = seed_snow_layers(_start(cfg, 273.4, snow=4.0)._replace(surface_water=jnp.full(3, 0.01)), cfg)      # const-ok: just above freezing
        s1, r, _, so = _step(s, night, cfg, lp)
        _assert_store_step_closes(cfg, s, s1, r, so, night)
        frozen[heat] = 1000.0 * np.asarray(s.surface_water - s1.surface_water)
        loses = so.surface_conductance * (constants.T_freeze - so.surface_conductance_T_ref) - so.G_soil
    wet = covered_fraction(jnp.full(3, 0.01), jnp.full(3, 0.2)) * (1.0 - snow_cover_fraction(jnp.full(3, 4.0), cfg.land_albedo))
    want = np.asarray(wet * loses) * 1800.0 / constants.L_f
    assert (frozen["own"][:2] > 5.0 * np.abs(frozen["shared"][:2])).all(), frozen
    assert ((frozen["own"] > 0.9 * want) & (frozen["own"] < 1.5 * want))[:2].all(), (frozen, want)


def test_refused_where_it_would_not_act():
    bulk = _snowy(2)._replace(snow_ground_heat="own", snow_scheme="bulk", snow_column=SnowColumnConfig())
    own = _snowy(2)._replace(snow_ground_heat="own")
    explicit = own._replace(surface_scheme=own.surface_scheme._replace(implicit_ground_flux=False))
    ryu = own._replace(surface_scheme=own.surface_scheme._replace(sw_scheme="ryu"))
    for cfg, why in ((own._replace(snow_ground_heat="both"), "expected 'shared' or 'own'"),
                     (bulk, "snow_ground_heat='own' needs"), (explicit, "snow_ground_heat='own' needs"),
                     (ryu, "snow_ground_heat='own' needs"),
                     (own._replace(albedo_by_band=False), "snow_ground_heat='own' needs"),
                     (own._replace(snow_albedo_feedback=False), "canopy_snow_masking is implemented only"),
                     (own._replace(snow_column=own.snow_column._replace(albedo="age")), "snow_ground_heat='own' needs")):
        s = _start(cfg, 271.0, snow=8.0)
        with pytest.raises(ValueError, match=why):
            _step(s if cfg is bulk else seed_snow_layers(s, cfg), _SUNNY, cfg)
