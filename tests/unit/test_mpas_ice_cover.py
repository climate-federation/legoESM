"""Snow and melt ponds on prescribed sea ice in the MPAS driver
(``sea_ice_albedo_scheme="snow_ponds"``): configuration, start values, and
short runs of the real loop (icosahedral level 3, half land, polar ice).
"""
from __future__ import annotations

import glob

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.state import MPAS_SFC_DIAG_BASE_KEYS, MPAS_SFC_DIAG_EXTRA_KEYS, SW_DOWN_SFC_BANDS
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig, OutputConfig
from legoesm.driver.model_driver import _ICE_CKPT_KEYS as ICE_KEYS
from legoesm.driver.model_driver import (
    ModelDriver,
    ice_cover_step,
    ice_tile_net_radiation,
    land_radiating_surface,
)
from legoesm.ice import prescribed_cover as C
from scripts.validate.shared.mpas_land import DT, MPAS_NLEV, MPAS_RES, _patch_land_loaders

STEPS = 12
SNOW, POND = 40.0, 30.0       # [kg/m2 of ice] start values of the runs below


def _cfg(days=STEPS * DT / 86400.0, **kw):
    kw = dict(sea_ice_albedo_scheme="snow_ponds", sea_ice_tile_law="cice") | kw
    return ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=MPAS_RES, nlev=MPAS_NLEV, vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=DT),
        output=OutputConfig(output_dir="", diag_days=0, checkpoint_days=1),
        # the prescribed cover changes at day 173, four steps into the run
        days=days, start_day=173.0 - 4.0 * DT / 86400.0, dataset="analytical", radiation="gray", convection="none",
        turbulence="louis", precision="fp64", land_mask_path="synthetic.nc", use_multilayer_land=True,
        multilayer_n_layers=4, multilayer_soil_depth=2.0, land_beta_soil=True,
        land_surface_scheme="simple_seb", land_params_refresh=False, **kw)


# --- configuration ---------------------------------------------------------

def _errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as e:
        return str(e)
    return ""


def test_the_option_needs_the_ice_tiles_own_fluxes():
    assert "snow_ponds" not in _errors(_cfg())
    assert "sea_ice_flux_split" in _errors(_cfg(sea_ice_tile_law=None))
    assert "sea_ice_flux_split" in _errors(_cfg(sea_ice_flux_split=False, sea_ice_tile_law=None))
    elsewhere = _errors(ExperimentConfig(sea_ice_albedo_scheme="snow_ponds"))
    assert "sea_ice_flux_split" in elsewhere and "only on the MPAS mesh" in elsewhere


@pytest.mark.parametrize("kw", [{"ice_thickness_m": 1.5}, {"albedo_ice": 0.7}, {"sea_ice_melt_ramp_width_K": 2.0}])
def test_settings_the_option_does_not_read_are_refused(kw):
    assert "silently inert" in _errors(_cfg(**kw))


def test_start_file_without_the_option_is_refused():
    assert "sea_ice_snow_init_file" in _errors(
        _cfg(sea_ice_albedo_scheme="auto", sea_ice_snow_init_file="x.npz"))


# --- the pieces the loop compiles --------------------------------------------

def test_ice_and_water_add_up_to_the_longwave_of_the_solve():
    """The radiation boundary of a partly covered cell emits what its two tiles emit."""
    sic, sst, skin, down = jnp.array([0.0, 0.5, 1.0]), 271.35, jnp.array([243.0, 243.0, 243.0]), 180.0
    T, eps = land_radiating_surface(jnp.full(3, sst), sic, 1.0, skin, 0.95)
    solve = eps * (down - constants.sigma_sb * T ** 4)
    ice = ice_tile_net_radiation(0.0, down, 0.8, skin, 0.95)[1]
    water = ice_tile_net_radiation(0.0, down, 0.06, sst, 1.0)[1]
    np.testing.assert_allclose(solve, sic * ice + (1.0 - sic) * water, rtol=1e-12)
    # a blended temperature, which only the gray scheme gets, does not
    gray = down - constants.sigma_sb * (0.5 * (sst + 243.0)) ** 4
    both = 0.5 * (2.0 * down - constants.sigma_sb * (sst ** 4 + 243.0 ** 4))
    assert 4.0 < gray - both < 5.0


def test_ice_takes_its_own_share_of_the_radiation():
    """With the ice at its share and the rest of the cell at its own, the
    tiles sum to the net of the boundary the solve was given."""
    sw, lw, al_i, al_w, T_i, T_w = 210.0, 280.0, 0.65, 0.06, 268.0, 271.5
    e_i, e_w = 0.95, 1.0
    f = jnp.asarray([0.0, 0.3, 1.0])
    s_i, l_i = ice_tile_net_radiation(sw, lw, al_i, T_i, e_i)
    s_w, l_w = ice_tile_net_radiation(sw, lw, al_w, T_w, e_w)
    np.testing.assert_allclose(f * s_i + (1 - f) * s_w, sw * (1 - (f * al_i + (1 - f) * al_w)), rtol=1e-14)
    sb = constants.sigma_sb
    np.testing.assert_allclose(
        f * l_i + (1 - f) * l_w,
        (f * e_i + (1 - f) * e_w) * lw - f * e_i * sb * T_i**4 - (1 - f) * e_w * sb * T_w**4, rtol=1e-12)


def test_budget_is_per_cell_area():
    cover = C.IceCover(*(jnp.full(2, v) for v in (270.0, 20.0, 0.0)))
    sic = jnp.asarray([0.25, 1.0])
    one = jnp.ones(2)
    n = len(C.IceCoverExchange._fields) + 1
    new, b = ice_cover_step(cover, jnp.zeros((n, 2)), 50.0 * one, -30.0 * one, 5.0 * one, 10.0 * one, 1e-5 * one,
                            sic, 2.0 * one, dt_s=600.0, melt_cap_width_K=0.01)
    t = dict(zip(C.IceCoverExchange._fields, b))
    np.testing.assert_allclose(sic * (new.snow - cover.snow),
                               t["snowfall"] - t["snow_to_air"] - t["snow_melted"] - t["snow_flooded"], atol=1e-13)
    np.testing.assert_allclose(b[-1], 0.0)


# --- the loop ------------------------------------------------------------------

def _patch(monkeypatch):
    """Half land, and ice of cover 0.8 poleward of 60 degrees that shrinks to
    0.5 at the start of day 173."""
    import legoesm.forcing.analytical as an
    _patch_land_loaders(monkeypatch)
    orig = an.analytical_sst_sic

    def icy(lat_deg, day, T_ice=constants.T_freeze_ocean):
        sst, sic = orig(lat_deg, day, T_ice=T_ice)
        polar = np.abs(np.asarray(lat_deg)) >= 60.0
        return (jnp.where(polar, T_ice, sst).astype(sst.dtype),
                jnp.where(polar, 0.8 if day < 173.0 else 0.5, sic).astype(sic.dtype))

    monkeypatch.setattr(an, "analytical_sst_sic", icy)


def _start_file(path):
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(MPAS_RES)
    lat, lon = np.asarray(mesh.latCell), np.asarray(mesh.lonCell)
    one = np.ones((12, lat.size))
    np.savez(path, snow=SNOW * one, pond=POND * one, lat_cell=lat, lon_cell=lon)
    return str(path)


def _run(out, steps, restart=None, **kw):
    d = ModelDriver(_cfg(days=(steps * DT + 1.0) / 86400.0, **kw), output_dir=str(out))
    d.setup()
    at = {} if restart is None else dict(zip(("start_step", "start_day"), d.load_checkpoint(restart)))
    assert d.run(**at) == "COMPLETED"
    return d, sorted(glob.glob(str(out / "checkpoint_day_*.npz")))[-1]


@pytest.mark.usefixtures("allow_version_drift")
def test_the_run_starts_from_the_file_closes_and_restarts_exactly(monkeypatch, tmp_path):
    _patch(monkeypatch)
    kw = dict(sea_ice_snow_init_file=_start_file(tmp_path / "s.npz"))
    full, _ = _run(tmp_path / "full", STEPS, **kw)
    ice = np.abs(np.asarray(full.grid.latCell)) >= np.radians(60.0)
    T, snow, pond = (np.asarray(getattr(full, "_" + k)) for k in ICE_KEYS)
    assert (snow[~ice] == 0.0).all() and (pond[~ice] == 0.0).all()
    np.testing.assert_allclose(snow[ice], SNOW, rtol=0.2)
    assert np.abs(snow[ice] - SNOW).max() > 0.0
    assert (T <= constants.T_freeze).all() and np.ptp(T[ice]) > 0.0

    # the budget closes, the shrinking of the prescribed cover included
    b = np.load(tmp_path / "full" / "prescribed_ice_budget_000000000.npz")
    t = dict(zip(b["names"], b["entries"]))
    np.testing.assert_allclose(
        b["snow_end"] - b["snow_start"],
        t["snowfall"] + t["cover_change"] - t["snow_to_air"] - t["snow_melted"] - t["snow_flooded"], atol=1e-10)
    sea = 1.0 - np.asarray(full._f_land).reshape(-1)          # half land: per CELL area
    np.testing.assert_allclose(sea, 0.5)
    np.testing.assert_allclose(b["snow_end"][ice], (sea * 0.5 * snow)[ice])
    np.testing.assert_allclose(t["cover_change"][ice], -0.3 * 0.5 * SNOW, rtol=0.2)

    # half the run, a checkpoint, the other half: the same ice bit for bit
    _, ck = _run(tmp_path / "half", STEPS // 2, **kw)
    rest, _ = _run(tmp_path / "rest", STEPS // 2, restart=ck, **kw)
    for k in ICE_KEYS:
        np.testing.assert_array_equal(np.asarray(getattr(rest, "_" + k)), np.asarray(getattr(full, "_" + k)), err_msg=k)

    # without the checkpoint's snow the same restart starts from the file: another answer
    with np.load(ck) as z:
        np.savez(tmp_path / "old_checkpoint_day_0000.npz", **{k: z[k] for k in z.files if k not in ICE_KEYS[1:]})
    old, _ = _run(tmp_path / "old", STEPS // 2, restart=str(tmp_path / "old_checkpoint_day_0000.npz"), **kw)
    assert np.abs(np.asarray(old._ice_snow) - snow).max() > 0.0


def test_one_step_is_the_rule_on_the_ice_tiles_own_fluxes(monkeypatch, tmp_path):
    """The driver's first step equals ``advance_ice_cover`` on the ice tile's
    fluxes and the ice's own share of that step's radiation, not the cell's."""
    _patch(monkeypatch)
    d, _ = _run(tmp_path / "one", 1, sea_ice_snow_init_file=_start_file(tmp_path / "s.npz"))
    flux = dict(zip(MPAS_SFC_DIAG_BASE_KEYS + MPAS_SFC_DIAG_EXTRA_KEYS,
                    (None if v is None else jnp.asarray(v.data).reshape(-1) for v in d.model._sfc_diag)))
    lat = jnp.asarray(d.grid.latCell)
    ice = np.abs(np.asarray(lat)) >= np.radians(60.0)
    h = C.prescribed_thickness(lat)
    one = jnp.ones(lat.size)
    old = C.IceCover(constants.T_freeze_ocean * one, SNOW * one, POND * one)
    rad = ice_tile_net_radiation(flux["sw_down_sfc"], flux["lw_down_sfc"],
                                 C.prescribed_ice_albedo(*old, h), old.T_skin, d.config.emissivity_ice)
    snowfall = 0.0 * one if flux["precip_frozen"] is None else flux["precip_frozen"]
    want, _ = C.advance_ice_cover(old, *rad, flux["shflx_ice"], flux["lhflx_ice"], snowfall, one,
                                  dt_s=DT, h_ice_m=h, melt_cap_width_K=d.config.ice_skin_melt_cap_width_K)
    for k, w in zip(ICE_KEYS, want):
        np.testing.assert_allclose(np.asarray(getattr(d, "_" + k))[ice], np.asarray(w)[ice], rtol=1e-12, err_msg=k)
    # the cell's mean radiation would have given another skin temperature
    mean, _ = C.advance_ice_cover(old, flux["sw_net_sfc"], flux["lw_net_sfc"], flux["shflx_ice"], flux["lhflx_ice"],
                                  snowfall, one, dt_s=DT, h_ice_m=h)
    assert np.abs(np.asarray(mean.T_skin - want.T_skin))[ice].max() > 1e-3


def test_the_brightness_reaches_the_radiation(monkeypatch, tmp_path):
    """Bare ice under ponds absorbs more sunlight than ice under deep snow."""
    _patch(monkeypatch)
    f = np.load(_start_file(tmp_path / "s.npz"))
    dark = str(tmp_path / "dark.npz")
    np.savez(dark, **{k: f[k] for k in ("lat_cell", "lon_cell")}, snow=0.0 * f["snow"], pond=20.0 * f["pond"])
    got = [np.asarray(_run(tmp_path / n, 2, sea_ice_snow_init_file=p)[0].model._sfc_diag[0].data).reshape(-1)
           for n, p in (("bright", str(tmp_path / "s.npz")), ("dark", dark))]
    north = np.asarray(f["lat_cell"]) > np.radians(70.0)
    assert (got[1][north] > got[0][north] + 10.0).any() and (got[1][north] >= got[0][north] - 1e-9).all()


def test_the_tiles_absorb_the_solves_sunlight_band_by_band(monkeypatch, tmp_path):
    """``surface_albedo_by_band`` through the loop, half land and ice of cover 0.8:
    what land, ice and water take of each radiation solve adds up to the solver's
    net, with the four albedo values that solve was given.  Radiation runs every
    second step, so the land's own albedo has moved on in between."""
    import jax

    import legoesm.driver.model_driver as md
    import legoesm.forcing.analytical as an
    import legoesm.land.multilayer_land as mll
    from tests._land_surfdata import require_surfdata
    _patch(monkeypatch)
    ice_got, land_got = [], []

    def keep(to):
        return lambda *xs: to.append([np.asarray(x, dtype=float) for x in xs])

    def ice_rad(*a, _real=md.ice_tile_net_radiation):
        out = _real(*a)
        jax.debug.callback(keep(ice_got), a[0], out[0], a[2], ordered=True)
        return out

    def land(state, forcing, *a, _real=mll.step_multilayer_land_with_diagnostics, **k):
        out = _real(state, forcing, *a, **k)
        jax.debug.callback(keep(land_got), forcing.sw_net, out[3].sw_net, out[1].albedo_bands, ordered=True)
        return out

    monkeypatch.setattr(md, "ice_tile_net_radiation", ice_rad)
    monkeypatch.setattr(mll, "step_multilayer_land_with_diagnostics", land)
    cfg = _cfg(days=(4 * DT + 1.0) / 86400.0, sea_ice_snow_init_file=_start_file(tmp_path / "s.npz"))._replace(
        radiation="rrtmg", rad_update_steps=2, surfdata_path=require_surfdata(), land_surface_scheme="two_leaf",
        land_params_refresh=True, snow_albedo_feedback=True, land_canopy_snow_masking=True,
        land_canopy_two_stream_albedo=True, surface_albedo_by_band=True)
    assert "surface_albedo_by_band" not in _errors(cfg)
    d = ModelDriver(cfg, output_dir=str(tmp_path / "run"))
    d.setup()
    assert d.run() == "COMPLETED"
    flux = dict(zip(MPAS_SFC_DIAG_BASE_KEYS + MPAS_SFC_DIAG_EXTRA_KEYS,
                    (None if v is None else np.asarray(v.data).reshape(-1) for v in d.model._sfc_diag)))
    sic = np.asarray(an.analytical_sst_sic(np.degrees(np.asarray(d.grid.latCell)), 172.9)[1])
    f = np.asarray(d._f_land).reshape(-1)
    np.testing.assert_allclose(f, 0.5)
    (parts, ice, a_ice), (given, absorbed, a_land) = ice_got[-1], land_got[-1]
    np.testing.assert_array_equal(parts, np.stack([flux[k] for k in SW_DOWN_SFC_BANDS], axis=-1))
    down = flux["sw_down_sfc"]
    np.testing.assert_allclose(parts.sum(1), down, rtol=1e-6)
    lit = (down > 1.0) & (sic > 0.5)
    for a in (a_ice, a_land):                        # else one albedo would do
        assert np.ptp(a, axis=1)[lit].min() > 0.02
    water = (1.0 - cfg.albedo_ocean) * down
    np.testing.assert_allclose(f * absorbed + (1.0 - f) * (sic * ice + (1.0 - sic) * water),
                               flux["sw_net_sfc"], rtol=2e-6, atol=1e-6)
    np.testing.assert_allclose(given, absorbed, rtol=1e-9, atol=1e-9)
