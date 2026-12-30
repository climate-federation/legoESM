"""The land the coupler steps takes the sunlight the atmosphere's radiation let it
absorb, no more and no less (#3278).

One radiation solution lights many coupling sub-steps.  Before, the land absorbed
with its own albedo of the moment, so the two books parted as soon as its snow
melted or aged, and by up to 114 W/m2 where the atmosphere was never told of the
snow.  Now ``AtmToSurface.sw_net`` carries the segment's net sunlight to the land.
"""
from __future__ import annotations

import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import legoesm.coupler.coupler as coupler
from legoesm.land.config import LandConfig, MultiLayerLandConfig
from legoesm.land.multilayer_land import step_multilayer_land_with_diagnostics
from legoesm.land.slab_land import step_land_with_diagnostics

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="needs JAX_ENABLE_X64=1 (fp64 budgets)")
LANDS = {  # preset, config, the name the coupler steps it by, the same step with its fluxes
    "slab": ("slab_simple", LandConfig, "step_land", step_land_with_diagnostics),
    "layers": ("slab_richards", MultiLayerLandConfig, "step_multilayer_land",
               step_multilayer_land_with_diagnostics)}


def _mask(path):
    """All land poleward of 40 degrees, half land within 15, sea between."""
    import xarray as xr
    lat, lon = np.linspace(-89.5, 89.5, 180), np.linspace(0.5, 359.5, 360)
    land = np.select([np.abs(lat) > 40.0, np.abs(lat) < 15.0], [100.0, 50.0], 0.0)
    xr.Dataset({"sftlf": (("lat", "lon"), land[:, None] * np.ones((1, 360)))},
               coords={"lat": lat, "lon": lon}).to_netcdf(path)
    return str(path)


def _driver(tmp_path, land, told, days):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
    from legoesm.driver.coupled_config import PRESETS
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    preset, config, *_ = LANDS[land]
    atm = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=5),
        dycore=DycoreConfig(energy_fixer=False, dt=600.0, model_type="hydrostatic",
                            discretization="latlon_cgrid"),
        output=OutputConfig(diag_days=1), radiation="gray", days=days,
        rad_update_steps=4,      # held between calls, and over the start of a segment
        land_mask_path=_mask(tmp_path / "mask.nc"))
    drv = CoupledESMDriver(atm, PRESETS[preset](
        couple_surface_radiation=told, land_config=config(snow_albedo_feedback=True)),
        output_dir=str(tmp_path / "out"))
    drv.setup()
    return drv


def _snowy(land):
    """100 kg/m2 of snow on ground 11 K below freezing."""
    def full(x, v):
        return (x.replace(data=jnp.full_like(x.data, v)) if hasattr(x, "data")
                and hasattr(x, "replace") else jnp.full_like(x, v))
    return land._replace(snow_depth=full(land.snow_depth, 100.0),
                         T_soil=full(land.T_soil, 262.0))


@pytest.mark.parametrize("told", [True, False], ids=["told", "not_told"])
@pytest.mark.parametrize("land", list(LANDS))
def test_given_equals_taken_every_hour_while_snow_melts(land, told, tmp_path, monkeypatch):
    *_, name, step = LANDS[land]
    taken, given = [], []

    def with_fluxes(state, forcing, *a, **kw):
        s, resp, carbon, sfc = step(state, forcing, *a, **kw)
        jax.debug.callback(lambda *x: taken.append([np.asarray(v).ravel() for v in x]),
                           sfc.sw_net, resp.albedo, ordered=True)
        return s, resp, carbon

    monkeypatch.setattr(coupler, name, with_fluxes)
    drv = _driver(tmp_path, land, told, days=3)
    drv._sfc_state = drv._sfc_state._replace(land=_snowy(drv._sfc_state.land))
    build = drv._build_atm_forcing

    def recorded(day, **kw):
        jax.effects_barrier()
        aux, forcing = drv._atm._carry_aux, build(day, **kw)
        net = aux.get("seg_sw_net_sfc")
        given.append((np.asarray(aux["held_sw_net_sfc"] if net is None else net).ravel(),
                      np.asarray(forcing.sw_down).ravel(), len(taken)))
        return forcing

    drv._build_atm_forcing = recorded
    assert drv.run() == "COMPLETED"
    jax.effects_barrier()
    assert len(given) == 3 and len(taken) == 72
    f = np.asarray(drv._tile_config.f_land).ravel()
    dry, half = f > 0.999, (f > 0.4) & (f < 0.6)
    assert dry.sum() > 20 and half.sum() > 10
    bare = np.broadcast_to(np.asarray(drv._atm.physics.albedo_land), drv._tile_config.f_land.shape).ravel()
    for k, (net, down, start) in enumerate(given):
        hours = np.stack([x[0] for x in taken[start:start + 24]])
        assert net[dry].max() > 100.0
        tol = 40 * np.finfo(net.dtype).eps * down.max()
        np.testing.assert_allclose(hours[:, dry], np.tile(net[dry], (24, 1)), rtol=0, atol=tol)
        # a cell half sea: the land's part, at the land albedo the radiation was given
        lit_with = taken[start - 1][1] if told and k else bare
        np.testing.assert_allclose(hours[:, half], np.tile(((1.0 - lit_with) * down)[half], (24, 1)),
                                   rtol=0, atol=tol)
    # not trivially so: the land's own albedo moved within the segments
    own = np.stack([x[1] for x in taken])[:, dry]
    assert max(np.abs(own[23 + d] - own[d]).max() for d in (0, 24, 48)) > 0.05


def test_the_land_part_of_a_shared_cell_and_a_land_that_cannot_take_it(tmp_path):
    """The tiles' parts add up to the cell's net sunlight; a coupler that steps no
    land, or the CLM-ML canopy, gets no ``sw_net``."""
    drv = _driver(tmp_path, "slab", True, days=1)
    shape = drv._atm.state.p_s.data.shape
    net, land, sea = jnp.full(shape, 150.0), 0.6, 0.1
    drv._atm._carry_aux = {"held_sw_net_sfc": net, **dict.fromkeys(
        ("held_lw_net_sfc", "seg_precip", "seg_precip_frozen"), 0.0 * net)}
    f = drv._tile_config.f_land
    blank = {k: jnp.full(shape, 280.0) for k in coupler.SurfaceToAtm._fields}
    drv._last_sfc_response = coupler.SurfaceToAtm(**dict(
        blank, albedo=f * land + (1 - f) * sea, albedo_land=jnp.full(shape, land)))
    got = drv._build_atm_forcing(1.0)
    np.testing.assert_allclose(f * got.sw_net + (1 - f) * (1 - sea) * got.sw_down, net, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(got.sw_net)[np.asarray(f) > 0.999], 150.0, rtol=0)

    from legoesm.land.canopy.config import CLMMLCanopyConfig
    cfg, land_cfg = drv.coupled_cfg, drv._land_cfg
    for coupled, own in ((cfg._replace(land_mode="none"), land_cfg),
                         (cfg._replace(atm_owns_surface=True), land_cfg),
                         (cfg, land_cfg._replace(surface_scheme=CLMMLCanopyConfig()))):
        drv.coupled_cfg, drv._land_cfg = coupled, own
        assert drv._build_atm_forcing(1.0).sw_net is None


def test_the_window_mean_keeps_the_land_albedo():
    """Radiation gets the window's mean albedo, so the land's part is its mean too."""
    from legoesm.coupler.accumulator import accumulate, mean_accumulator, reset_accumulator
    from legoesm.core.coupling_fields import SurfaceToAtm
    acc = reset_accumulator((2,))
    for a, dt in ((0.8, 600.0), (0.5, 1200.0)):
        acc = accumulate(acc, SurfaceToAtm(**dict(
            {k: jnp.full(2, 280.0) for k in SurfaceToAtm._fields}, albedo_land=jnp.full(2, a))), dt)
    np.testing.assert_allclose(mean_accumulator(acc).albedo_land, 0.6, rtol=1e-12)


def test_a_loop_that_ignores_the_coupled_albedo_is_refused():
    """The spectral, MPAS and cube loops keep their own surface albedo; the coupler
    would invert the net sunlight with another."""
    from legoesm.driver.model_driver import ModelDriver
    md = types.SimpleNamespace(get_sfc_flux_override=None, get_sfc_override=lambda d: None)
    with pytest.raises(NotImplementedError, match="couple_surface_radiation"):
        ModelDriver._reject_unconsumed_flux_override(md, "the MPAS column loop")
