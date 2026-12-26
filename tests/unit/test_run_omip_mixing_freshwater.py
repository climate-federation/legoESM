"""Issue #2234: the OMIP JRA55-do driver hands vertical mixing the run's
surface freshwater.

With sea ice off, every forcing path of ``run_omip`` used to build
``OceanSurfaceForcing(freshwater=None)``, so KPP dropped the freshwater term
from its surface buoyancy and ePBL refused to run.  The driver now fills that
channel with the same form the sea-ice blend uses when ice is on:
``P - E + R + ice_fw`` with the SSS-restoring term excluded.  The mass and salt
still enter once, through ``model.step(freshwater=fw)``.

A spy on the model step records what each path passes; the expected value is
recomputed from the ``fw`` the same call receives (so the interpolated forcing
on the model grid, not the raw cache).  The synthetic cache carries non-zero
runoff, and the single-step path is given a non-zero restoring term, so a
wrong term set would show.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("zarr")

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_jra55_dispatch_mixing_fw", _HERE / "test_run_omip_jra55_dispatch.py")
_d = importlib.util.module_from_spec(_spec)
sys.modules["_jra55_dispatch_mixing_fw"] = _d
_spec.loader.exec_module(_d)
run_omip = _d.run_omip

jax.config.update("jax_enable_x64", True)

from legoesm.ocean.freshwater import net_freshwater_flux  # noqa: E402

N_LAT, N_LON = 8, 16


def _cache_with_runoff(tmp_path):
    raw = _d._make_synthetic_cache(tmp_path, n_lat=N_LAT, n_lon=N_LON,
                                   n_records=16)
    ds = xr.open_zarr(str(raw)).load()
    rng = np.random.default_rng(1)
    ds["friver"] = (("time", "lat", "lon"),
                    rng.uniform(0.0, 1e-5, ds["prra"].shape))
    out = tmp_path / "with_runoff.zarr"
    ds.to_zarr(str(out), mode="w", consolidated=True)
    return out


def _setup(tmp_path):
    cache = _cache_with_runoff(tmp_path)
    grid, z_coord, _, model, _ = _d._make_tiny_latlon_setup(
        n_lat=N_LAT, n_lon=N_LON)
    state = run_omip._init_rest_state("latlon", grid, z_coord, H_max=1000.0)
    args = _d._argparse_namespace(jra55_cache=str(cache))
    js = run_omip._setup_jra55_forcing_state(args, grid, "latlon")
    assert not js.get("enable_sea_ice", False)
    js["_ocean_mask_2d"] = state.land_mask.data > 0.5
    return model, state, grid, z_coord, js


def _spy(model, attr, rec):
    orig = getattr(model, attr)

    def spy(st, d, **kw):
        sf, fw = kw["surface_forcing"], kw["freshwater"]
        rec["none"].append(sf.freshwater is None)
        if sf.freshwater is not None:
            jax.debug.callback(
                lambda a, b, ab, r: rec["vals"].append(
                    tuple(np.asarray(x) for x in (a, b, ab, r))),
                sf.freshwater, net_freshwater_flux(fw._replace(restoring=None)),
                net_freshwater_flux(fw), fw.runoff)
        return orig(st, d, **kw)

    setattr(model, attr, spy)


@pytest.mark.parametrize("path", ["single_step", "block", "gpu_interp"])
def test_mixing_sees_physical_net_freshwater(tmp_path, monkeypatch, path):
    model, state, grid, z_coord, js = _setup(tmp_path)
    if path == "single_step":
        js["_use_single_step"] = True
        attr = "step"
        # Give the restoring term a non-zero value so its exclusion is tested.
        import legoesm.forcing.jra55_do as jd
        orig_fw = jd.jra55_to_freshwater

        def with_restoring(*a, **k):
            fw = orig_fw(*a, **k)
            return fw._replace(restoring=jnp.full_like(fw.precip, 3e-6))
        monkeypatch.setattr(jd, "jra55_to_freshwater", with_restoring)
    else:
        attr = "_step_impl"
        js["_gpu_interp"] = path == "gpu_interp"
    rec = {"none": [], "vals": []}
    _spy(model, attr, rec)
    _, _, _, ok, _ = run_omip._run_omip_loop(
        model, state, "latlon", grid, z_coord,
        dt=300.0, n_steps=2, diag_every=2, jra55_state=js,
        checkpoint_days=None, checkpoint_dir=None)
    assert ok
    assert rec["none"] and not any(rec["none"]), rec["none"]
    assert rec["vals"]
    for got, want, with_r, runoff in rec["vals"]:
        np.testing.assert_array_equal(got, want)
        assert np.max(np.abs(got)) > 0.0
        assert np.max(np.abs(runoff)) > 0.0
        if path == "single_step":
            assert not np.allclose(got, with_r, rtol=0.0, atol=1e-7)


def test_zero_surface_fluxes_also_zeroes_the_mixing_channel(tmp_path):
    model, state, grid, z_coord, js = _setup(tmp_path)
    js["zero_surface_fluxes"] = True
    rec = {"none": [], "vals": []}
    _spy(model, "_step_impl", rec)
    run_omip._run_omip_loop(
        model, state, "latlon", grid, z_coord,
        dt=300.0, n_steps=2, diag_every=2, jra55_state=js,
        checkpoint_days=None, checkpoint_dir=None)
    assert rec["vals"] and not any(rec["none"])
    for got, *_ in rec["vals"]:
        assert np.all(got == 0.0)


@pytest.mark.parametrize("path", ["single_step", "block", "gpu_interp", "block_ice", "gpu_interp_ice"])
def test_q_net_holds_the_heat_of_the_water_the_ocean_receives(tmp_path, monkeypatch, path):
    """Rain at the air temperature, evaporation at SST, snow with its heat of fusion, for exactly
    the ``fw`` the model gets (after the ice blend), on top of radiation - SH - LH (and ice heat)."""
    from legoesm import constants as c
    import legoesm.coupler.coupler as coupler
    import legoesm.coupler.ocean_forcing as of

    ice = path.endswith("_ice")
    raw = _cache_with_runoff(tmp_path)
    ds = xr.open_zarr(str(raw)).load()
    rng = np.random.default_rng(2)
    ds["prsn"] = (("time", "lat", "lon"), rng.uniform(1e-6, 2e-5, ds["prra"].shape))
    ds["tas"] = ds["tas"] - 20.0                        # 265 to 275 K: both sides of freezing
    cache = tmp_path / "with_snow.zarr"
    ds.to_zarr(str(cache), mode="w", consolidated=True)
    grid, z_coord, _, model, _ = _d._make_tiny_latlon_setup(n_lat=N_LAT, n_lon=N_LON)
    state = run_omip._init_rest_state("latlon", grid, z_coord, H_max=1000.0)
    args = _d._argparse_namespace(jra55_cache=str(cache))
    args.jra55_sea_ice = ice
    js = run_omip._setup_jra55_forcing_state(args, grid, "latlon", z_coord=z_coord)
    js["_ocean_mask_2d"] = state.land_mask.data > 0.5
    if ice:
        i0 = js["ice_state_init"]
        js["ice_state_init"] = i0._replace(
            concentration=i0.concentration.replace(data=jnp.full_like(i0.concentration.data, 0.4)),
            h_ice=i0.h_ice.replace(data=jnp.full_like(i0.h_ice.data, 1.0)))
    js["_use_single_step"] = path == "single_step"
    js["_gpu_interp"] = path.startswith("gpu_interp")

    seen, rec = {}, []
    tile_of, ice_of = coupler.ocean_tile_response, of.omip_sea_ice_surface_forcing

    def tile_spy(atm, sst_K, *a, **k):
        t = tile_of(atm, sst_K, *a, **k)
        seen.update(atm=atm, sst=sst_K, dry=(atm.sw_down * (1.0 - t.albedo) + atm.lw_down
                                             - t.lw_up - t.shflx - t.lhflx))
        return t

    def ice_spy(**k):
        out = ice_of(**k)
        seen["dry"] = out[2].q_net
        return out

    monkeypatch.setattr(coupler, "ocean_tile_response", tile_spy)
    monkeypatch.setattr(of, "omip_sea_ice_surface_forcing", ice_spy)
    attr = "step" if path == "single_step" else "_step_impl"
    orig = getattr(model, attr)

    def step_spy(st, d, **kw):
        sf, fw, atm = kw["surface_forcing"], kw["freshwater"], seen["atm"]
        jax.debug.callback(lambda *a: rec.append([np.asarray(x) for x in a]), sf.q_net, seen["dry"],
                           fw.precip, fw.evap, atm.precip_snow / atm.precip_total, atm.T_lowest, seen["sst"])
        return orig(st, d, **kw)

    setattr(model, attr, step_spy)
    _, _, _, ok, _ = run_omip._run_omip_loop(
        model, state, "latlon", grid, z_coord, dt=300.0, n_steps=2, diag_every=2,
        jra55_state=js, checkpoint_days=None, checkpoint_dir=None)
    assert ok and rec
    for q, dry, precip, evap, share, T_air, sst in rec:
        rain, snow, air = precip * (1 - share), precip * share, T_air - c.T_freeze
        water = (rain * c.c_sw * air - evap * c.c_sw * (sst - c.T_freeze)
                 - snow * (c.L_f - c.c_pi * np.minimum(air, 0.0)))
        assert np.min(snow) > 0.0 and np.max(np.abs(water)) > 1.0       # W/m2: a real signal
        np.testing.assert_allclose(q - dry, water, rtol=0.0, atol=1e-9)
