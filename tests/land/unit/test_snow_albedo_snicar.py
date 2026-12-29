"""The land step with CLM5's snow brightness (``SnowColumnConfig.albedo = "snicar"``): grains,
soot and dust of the snow layers, and what the surface reflects and absorbs with them."""
from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land import multilayer_land as ml
from legoesm.land.multilayer_land import seed_snow_layers, step_multilayer_land_with_diagnostics
from legoesm.land.snow_column import SnowColumnConfig, snow_albedo_by_band
from legoesm.surface_albedo import snow_cover_fraction
from tests.land.unit.test_canopy_snow import _N
from tests.land.unit.test_plant_types import _BARE, _COLD, _SPRUCE, _lp, _snowy, _start, _surface

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 budgets; JAX_ENABLE_X64=1")

# spruce, bare ground, an ice sheet
_COVER = ({_SPRUCE: 1.0}, {_BARE: 1.0}, {_BARE: 1.0})
_FALLS = jnp.asarray([[2e-13, 4e-10]] * _N)          # soot and dust [kg/m2/s]
_DRY = _COLD._replace(precip_total=jnp.zeros(_N), precip_snow=jnp.zeros(_N), T_lowest=jnp.full(_N, 262.0))


@lru_cache(maxsize=None)
def _setup():
    cfg = _snowy(2, firn=(False, False, True))
    lp = _lp(2, _surface(_COVER))._replace(ice_sheet=jnp.asarray([0.0, 0.0, 1.0]))
    s = seed_snow_layers(_start(cfg, 262.0, snow=40.0), cfg)
    step = jax.jit(lambda s, f, lp: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.asarray([1.1, 1.0, 1.2]), land_params=lp))
    return cfg, lp, s, step


def _pack_albedo(s, cfg, lp, f=_DRY):
    return np.asarray(snow_albedo_by_band(ml._state_pack(s), f.cos_zenith, jnp.stack(
        [lp.ALB_VIS, lp.ALB_NIR], -1), cfg.snow_column))


def test_soot_and_dust_pile_up_and_darken_and_grains_grow():
    cfg, lp, s0, step = _setup()
    clean = dirty = s0
    for _ in range(4):
        clean, r_clean, _, _ = step(clean, _DRY, lp._replace(soot_dust_deposition=0.0 * _FALLS))
        dirty, r_dirty, _, _ = step(dirty, _DRY, lp._replace(soot_dust_deposition=_FALLS * 1e3))
    for k, falls in (("snow_soot_layers", _FALLS[:, 0]), ("snow_dust_layers", _FALLS[:, 1])):
        assert float(jnp.sum(getattr(clean, k))) == 0.0
        np.testing.assert_allclose(jnp.sum(getattr(dirty, k), -1), 4 * 1800.0 * 1e3 * falls, rtol=1e-12)
        assert (np.asarray(getattr(dirty, k)[:, 0]) > 0.5 * 4 * 1.8e6 * np.asarray(falls)).all()    # most of it on top
    for k in s0._fields:                       # the snow, soil and water are the same but for the sunlight
        if k.startswith("snow_radius"):
            assert (np.asarray(getattr(dirty, k)) > np.asarray(getattr(s0, k))).all()
    a, b = np.asarray(r_clean.albedo_bands), np.asarray(r_dirty.albedo_bands)
    assert (a[1, 0] - b[1, 0] > 0.01).all() and (a[0, 0] - b[0, 0] > 0.0).all()       # visible, less under trees
    np.testing.assert_allclose(a[2], b[2], atol=1e-6)                                 # ice sheets keep their own


def test_the_brightness_handed_out_is_what_the_next_step_absorbs_with():
    """One albedo: the export for the state at the end of a step is that of its snow layers, by
    band, for direct and for diffuse light; the next step under the same sun absorbs the rest."""
    cfg, lp, s, step = _setup()
    lp = lp._replace(soot_dust_deposition=_FALLS)
    s1, r1, _, _ = step(s, _DRY, lp)
    _, _, _, so2 = step(s1, _DRY, lp)
    np.testing.assert_allclose(so2.sw_net, (1.0 - r1.albedo) * _DRY.sw_down, rtol=1e-9)
    # bare ground: soil and snow by the physical cover
    ground = np.asarray([ml.rewet_soil_bands(lp, s1.theta_soil[:, 0]).ALB_VIS[1],
                         ml.rewet_soil_bands(lp, s1.theta_soil[:, 0]).ALB_NIR[1]])
    f = float(snow_cover_fraction(s1.snow_depth, cfg.land_albedo)[1])
    snow = _pack_albedo(s1, cfg, ml.rewet_soil_bands(lp, s1.theta_soil[:, 0]))[1]
    np.testing.assert_allclose(r1.albedo_bands[1].reshape(2, 2), ground[:, None] + f * (snow - ground[:, None]), rtol=1e-9)
    assert snow[0].min() > 0.9 > 0.8 > snow[1].max() > snow[1].min() > 0.5


def test_the_scheme_is_refused_where_nothing_reads_it():
    cfg, lp, s, _ = _setup()
    run = lambda c, s=s: step_multilayer_land_with_diagnostics(  # noqa: E731
        s, _DRY, c, 1.0, 1800.0, lat=jnp.full(_N, 1.0), land_params=lp)
    with pytest.raises(ValueError, match="it needs snow_scheme='layered' and canopy_snow_masking"):
        run(cfg._replace(canopy_snow_masking=False, canopy_two_stream_albedo=False, albedo_by_band=False))
    with pytest.raises(ValueError, match="grains"):
        run(cfg, s._replace(snow_radius_layers=None))
    with pytest.raises(ValueError, match="SnowColumnConfig.albedo"):
        seed_snow_layers(s, cfg._replace(snow_column=SnowColumnConfig(albedo="bright")))
