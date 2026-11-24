"""Tropospheric aerosol with the aerosol file's OWN per-band ssa / asy
(``aerosol_sw_band_optics``, default off).

- reader: the file's 14 RRTMG-SW bands (ascending wavelength, MACv2-SP order)
  mapped 1:1 onto RRTMGP's ascending-wavenumber bands; read at each column's
  longitude; multi-year file interpolated in time; refusals;
- ``aerosol_layer_fields``: off = unchanged; on = grey ``aerosol_od`` moved
  into per-band moments (same tau, file ssa/g), added to the volcanic moments;
- driver ``_setup_external_forcing`` wiring; CLI round-trip; validate_strict;
- RRTMGP: the moments equal the independent ``aerosol_ssa_bands`` /
  ``aerosol_g_bands`` path (band order reaches the solver) and differ from
  the grey scalar optics.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts"))
sys.path.insert(0, str(_REPO))

# RRTMG-SW band edges [um] in the MACv2-SP file's order (ascending wavelength).
_WL1 = np.array([0.2, 0.26316, 0.34483, 0.4415, 0.625, 0.77821, 1.24224,
                 1.2987, 1.62602, 1.94175, 2.15054, 2.5, 3.07692, 3.84615])
_WL2 = np.array([0.26316, 0.34483, 0.4415, 0.625, 0.77821, 1.24224, 1.2987,
                 1.62602, 1.94175, 2.15054, 2.5, 3.07692, 3.84615, 12.19512])
_LAT = np.linspace(-90.0, 90.0, 7)
_LON = np.array([0.0, 120.0, 240.0])
_SSA = np.linspace(0.80, 0.99, 14)      # per file band
_ASY = np.linspace(0.55, 0.75, 14)
_AOD = np.linspace(0.30, 0.02, 14)


def band_file(path, ntime=12, wl=(_WL1, _WL2), ssa_lon_slope=0.0, drop=(),
              time_trend=0.0):
    """(time, lnwl, lat, lon) aod/ssa/asy file; ssa = _SSA + slope*lon_deg
    + trend*record."""
    nb = len(wl[0])
    with netCDF4.Dataset(path, "w") as ds:
        for d, n in (("time", ntime), ("lnwl", nb), ("lat", _LAT.size),
                     ("lon", _LON.size)):
            ds.createDimension(d, n)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 1979-01-01 00:00:00"
        t.calendar = "noleap"
        t[:] = 15.5 + 365.0 / 12.0 * np.arange(ntime)
        ds.createVariable("lat", "f8", ("lat",))[:] = _LAT
        ds.createVariable("lon", "f8", ("lon",))[:] = _LON
        ds.createVariable("wl1_sun", "f8", ("lnwl",))[:] = wl[0]
        ds.createVariable("wl2_sun", "f8", ("lnwl",))[:] = wl[1]
        shape = (ntime, nb, _LAT.size, _LON.size)
        rec = np.arange(ntime)[:, None, None, None]
        lon = _LON[None, None, None, :]
        fields = {
            "aod": np.broadcast_to(_AOD[:nb, None, None], shape),
            "ssa": _SSA[:nb, None, None] + ssa_lon_slope * lon + time_trend * rec
            + np.zeros(shape),
            "asy": np.broadcast_to(_ASY[:nb, None, None], shape),
        }
        dims = ("time", "lnwl", "lat", "lon")
        for k, v in fields.items():
            if k not in drop:
                ds.createVariable(k, "f8", dims)[:] = v
    return str(path)


def _clear():
    from legoesm.forcing import external as ex
    for f in (ex._sw_band_optics_axes, ex._sw_band_optics_record,
              ex._load_monthly_latlon_anchored, ex._load_monthly_zonal_anchored):
        f.cache_clear()


def _acfg(path, **kw):
    from legoesm.forcing.external import AerosolConfig
    return AerosolConfig(enabled=True, path=path, **kw)


# RRTMGP ascending wavenumber = descending wavelength: file index 13 -> 0.
_SRT = np.arange(14)[::-1]


def test_reader_maps_bands_and_reads_column_longitude(tmp_path):
    from legoesm.forcing.external import get_aerosol_sw_band_optics_at_time
    _clear()
    p = band_file(tmp_path / "a.nc", ssa_lon_slope=1.0e-5)
    lat = jnp.radians(jnp.array([0.0, 30.0]))
    lon = jnp.radians(jnp.array([0.0, 120.0]))
    ssa, g = get_aerosol_sw_band_optics_at_time(_acfg(p), 100.0, lat, lon)
    assert ssa.shape == g.shape == (2, 14)
    np.testing.assert_allclose(ssa[0], _SSA[_SRT], rtol=1e-12)
    np.testing.assert_allclose(ssa[1], _SSA[_SRT] + 120.0e-5, rtol=1e-12)
    np.testing.assert_allclose(g[0], _ASY[_SRT], rtol=1e-12)
    # first RRTMGP band (820-2680 cm-1) is the file's 3.85-12.2 um band
    assert ssa[0, 0] == pytest.approx(_SSA[13])


def test_reader_multi_year_interpolates_in_time(tmp_path):
    from legoesm.forcing.external import get_aerosol_sw_band_optics_at_time
    _clear()
    p = band_file(tmp_path / "m.nc", ntime=36, time_trend=-1.0e-3)
    lat = jnp.radians(jnp.array([0.0]))
    lon = jnp.radians(jnp.array([0.0]))
    mid = 15.5 + 365.0 / 12.0 * np.arange(36)
    day = 0.5 * (mid[20] + mid[21])               # halfway between records 20, 21
    ssa, _ = get_aerosol_sw_band_optics_at_time(
        _acfg(p, start_year=1979), day, lat, lon)
    np.testing.assert_allclose(ssa[0], _SSA[_SRT] - 20.5e-3, rtol=1e-10)


@pytest.mark.parametrize("kw, match", [
    ({"drop": ("ssa",)}, "no 'ssa'"),
    ({"drop": ("asy",)}, "no 'asy'"),
    ({"wl": (_WL1[:13], _WL2[:13])}, "map 1:1"),
    ({"wl": (_WL1 * 1.05, _WL2 * 1.05)}, "map 1:1"),
])
def test_reader_refuses(tmp_path, kw, match):
    from legoesm.forcing.external import get_aerosol_sw_band_optics_at_time
    _clear()
    p = band_file(tmp_path / "r.nc", **kw)
    with pytest.raises(ValueError, match=match):
        get_aerosol_sw_band_optics_at_time(
            _acfg(p), 10.0, jnp.zeros(1), jnp.zeros(1))


def _fields(acfg, ncol=3, nlev=8):
    from legoesm.forcing import surface_utils as su
    lat = jnp.radians(jnp.linspace(-30.0, 30.0, ncol))
    lon = jnp.zeros(ncol)
    p_half = jnp.broadcast_to(jnp.geomspace(1.0e2, 1.0e5, nlev + 1), (ncol, nlev + 1))
    w = su.stratospheric_layer_weight(p_half, lat)
    return su.aerosol_layer_fields(acfg, 15.0, lat, p_half, w, active=True,
                                   lw_active=False, dtype=jnp.float64,
                                   lon_col=lon)


def test_layer_fields_off_unchanged_on_moves_grey_into_band_moments(tmp_path):
    _clear()
    p = band_file(tmp_path / "a.nc")
    od0, ccn0, _, volc0 = _fields(_acfg(p))
    assert volc0 is None and float(od0.sum()) > 0.0
    od1, ccn1, _, mom = _fields(_acfg(p, sw_band_optics=True))
    np.testing.assert_array_equal(np.asarray(od1), 0.0)
    np.testing.assert_array_equal(np.asarray(ccn1), np.asarray(ccn0))
    mom = np.asarray(mom)
    assert mom.shape == od0.shape + (3, 14)
    tau = np.asarray(od0)[..., None]
    np.testing.assert_allclose(mom[..., 0, :], np.broadcast_to(tau, mom[..., 0, :].shape),
                               rtol=1e-12)
    np.testing.assert_allclose(mom[..., 1, :], tau * _SSA[_SRT], rtol=1e-12)
    np.testing.assert_allclose(mom[..., 2, :], tau * _SSA[_SRT] * _ASY[_SRT],
                               rtol=1e-12)


def test_layer_fields_on_adds_to_volcanic_moments(tmp_path):
    from tests.unit.test_volcanic_sw_optics import volc_sw_file
    _clear()
    p = band_file(tmp_path / "a.nc")
    v = volc_sw_file(tmp_path / "v.nc")
    base = dict(volcanic_enabled=True, volcanic_path=v)
    od0, _, _, volc = _fields(_acfg(p, **base))
    _, _, _, mom = _fields(_acfg(p, sw_band_optics=True, **base))
    tau = np.asarray(od0)[..., None]
    np.testing.assert_allclose(np.asarray(mom)[..., 1, :],
                               np.asarray(volc)[..., 1, :] + tau * _SSA[_SRT],
                               rtol=1e-12, atol=1e-15)


def test_layer_fields_on_refuses_column_volcanic(tmp_path):
    _clear()
    p = band_file(tmp_path / "a.nc")
    legacy = str(tmp_path / "legacy.nc")
    with netCDF4.Dataset(legacy, "w") as ds:
        ds.createDimension("time", 12)
        ds.createDimension("lat", 3)
        ds.createVariable("lat", "f8", ("lat",))[:] = [-60.0, 0.0, 60.0]
        ds.createVariable("aod", "f8", ("time", "lat"))[:] = 0.01
    with pytest.raises(ValueError, match="column-only volcanic"):
        _fields(_acfg(p, sw_band_optics=True, volcanic_enabled=True,
                      volcanic_path=legacy))


def test_driver_wires_switch(tmp_path):
    from tests.unit.test_aerosol_band_ccn import _cfg, _driver_forcing
    _clear()
    p = band_file(tmp_path / "a.nc")
    f0, aer0, _ = _driver_forcing(_cfg(aerosol_file=p))
    f1, aer1, _ = _driver_forcing(_cfg(aerosol_file=p, aerosol_sw_band_optics=True))
    assert f0._aerosol_config.sw_band_optics is False and f0._aerosol_sw_volc is None
    assert f1._aerosol_config.sw_band_optics is True
    np.testing.assert_array_equal(aer1, 0.0)
    mom = np.asarray(f1._aerosol_sw_volc)
    np.testing.assert_allclose(mom[..., 0, 5], aer0, rtol=1e-12)
    np.testing.assert_allclose(mom[..., 1, 5], aer0 * _SSA[_SRT][5], rtol=1e-12)


def test_cli_round_trip():
    from scripts.run import run_amip
    parser = run_amip.build_arg_parser()
    assert run_amip.build_config_from_args(
        parser.parse_args([])).aerosol_sw_band_optics is False
    assert run_amip.build_config_from_args(parser.parse_args(
        ["--aerosol-sw-band-optics"])).aerosol_sw_band_optics is True
    assert run_amip.build_config_from_args(parser.parse_args(
        ["--no-aerosol-sw-band-optics"])).aerosol_sw_band_optics is False


@pytest.mark.parametrize("kw", [
    dict(radiation="gray"),
    dict(aerosol_forcing="off"),
    dict(aerosol_file=""),
    dict(nc_from_aerosol=True),
])
def test_validate_strict_refuses(kw):
    from legoesm.driver.config import ExperimentConfig
    base = dict(radiation="rrtmgp", aerosol_forcing="external",
                aerosol_file="a.nc", aerosol_sw_band_optics=True)
    with pytest.raises(ValueError, match="aerosol_sw_band_optics=True needs"):
        ExperimentConfig(**{**base, **kw}).validate_strict()


@pytest.mark.parametrize("radiation", ["rrtmgp", "rrtmg"])  # rrtmg = RRTMGP alias
def test_validate_strict_accepts_valid_combination(radiation):
    from legoesm.driver.config import ExperimentConfig
    cfg = ExperimentConfig(radiation=radiation, aerosol_forcing="external",
                           aerosol_file="a.nc", aerosol_sw_band_optics=True)
    try:
        cfg.validate_strict()
    except ValueError as e:      # other, unrelated defaults may complain
        assert "aerosol_sw_band_optics" not in str(e)


def test_moments_reach_solver_in_band_order():
    """Band moments with gray tau and the file's per-band ssa/g == the grey
    aerosol with RRTMGPConfig.aerosol_ssa_bands/aerosol_g_bands (an
    independent path through the solver's g-point -> band map), and differ
    from the scalar grey optics: a wrong band order or dropped moments fail."""
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    from tests.unit.test_volcanic_sw_optics import _columns
    cfg = RRTMGPConfig()
    solver = RRTMGP.from_legoesm_config(cfg)
    kw = _columns()
    tau = jnp.full(kw["T"].shape, 0.05)
    ssa, g = jnp.asarray(_SSA[_SRT]), jnp.asarray(_ASY[_SRT])
    t3 = jnp.broadcast_to(tau[..., None], tau.shape + (14,))
    mom = jnp.stack([t3, t3 * ssa, t3 * ssa * g], axis=2)
    a = solver.solve_columns(**{**kw, "aerosol_optical_depth": jnp.zeros_like(tau)},
                             aerosol_volcanic_moments_sw=mom)
    ref = RRTMGP.from_legoesm_config(cfg._replace(
        aerosol_ssa_bands=tuple(float(x) for x in ssa),
        aerosol_g_bands=tuple(float(x) for x in g))).solve_columns(
        **{**kw, "aerosol_optical_depth": tau})
    grey = solver.solve_columns(**{**kw, "aerosol_optical_depth": tau})
    for f in ("sw_flux_up", "sw_flux_down"):
        np.testing.assert_allclose(getattr(a, f), getattr(ref, f),
                                   rtol=1e-10, atol=1e-10)
    assert float(jnp.max(jnp.abs(a.sw_flux_up - grey.sw_flux_up))) > 0.1
