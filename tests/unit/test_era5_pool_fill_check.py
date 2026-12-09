"""Direct tests for scripts/validate/era5_pool_fill_check.py (pure-python parts)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "scripts" / "validate" / "era5_pool_fill_check.py")
_spec = importlib.util.spec_from_file_location("era5_pool_fill_check", _SCRIPT)
chk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chk)

# a reduced row of 4 points filled to 8: every second regular point is new
_LON_RAW = np.array([0.0, 90.0, 180.0, 270.0])
_PS_RAW = np.array([100000.0, 50000.0, 100000.0, 80000.0])
_Z_RAW = np.array([0.0, 5000.0, 0.0, 1500.0])
_LON_REG = np.arange(8) * 45.0


def _fill(log):
    f = np.log if log else (lambda x: x)
    g = np.exp if log else (lambda x: x)
    return g(np.interp(_LON_REG, _LON_RAW, f(_PS_RAW), period=360.0))


def test_linear_fill_shows_the_known_inconsistency():
    d_lin, d, dz, filled = chk.row_fill_diffs(_LON_RAW[::-1], _PS_RAW[::-1], _Z_RAW[::-1],
                                              _LON_REG, _fill(log=False))
    np.testing.assert_array_equal(filled, [False, True] * 4)
    np.testing.assert_allclose(d_lin, 0.0, atol=1e-9)
    np.testing.assert_allclose(d[~filled], 0.0, atol=1e-9)
    # midpoint: arithmetic minus geometric mean of the two raw neighbours
    np.testing.assert_allclose(d[1], 75000.0 - np.sqrt(100000.0 * 50000.0), rtol=1e-12)
    # the last gap wraps from 270 back to 0 degrees
    np.testing.assert_allclose(d[7], 90000.0 - np.sqrt(80000.0 * 100000.0), rtol=1e-12)
    np.testing.assert_array_equal(dz[filled], [5000.0, 5000.0, 1500.0, 1500.0])


def test_log_linear_fill_is_consistent():
    d_lin, d, _, filled = chk.row_fill_diffs(_LON_RAW, _PS_RAW, _Z_RAW, _LON_REG,
                                             _fill(log=True))
    np.testing.assert_allclose(d, 0.0, atol=1e-9)
    assert (d_lin[filled] < -100.0).all()


def test_collect_keeps_only_filled_points():
    # longitudes rounded as cdo outputtab prints them
    lon_r = np.concatenate([_LON_RAW + 0.004, _LON_REG - 0.004])
    lat_r = np.concatenate([np.full(4, 80.0), np.zeros(8)])
    ps_r = np.concatenate([_PS_RAW, np.full(8, 101325.0)])
    z_r = np.concatenate([_Z_RAW, np.zeros(8)])
    filled = np.stack([_fill(log=False), np.full(8, 101325.0)])
    pts = chk.collect(lon_r, lat_r, ps_r, z_r, _LON_REG, np.array([80.0, 0.0]), filled)
    assert pts.shape == (5, 4)
    np.testing.assert_array_equal(pts[0], 80.0)
    np.testing.assert_array_equal(pts[1], [45.0, 135.0, 225.0, 315.0])
    np.testing.assert_allclose(pts[4], np.array([5000.0, 5000.0, 1500.0, 1500.0])
                               / chk.constants.g)


def test_collect_refuses_a_row_that_is_not_evenly_spaced():
    lon_r = np.array([0.0, 90.0, 180.0, 300.0])
    with pytest.raises(ValueError, match="not evenly spaced"):
        chk.collect(lon_r, np.full(4, 80.0), _PS_RAW, _Z_RAW, _LON_REG,
                    np.array([80.0]), _fill(log=False)[None, :])


def test_region_mask_accepts_signed_longitudes():
    greenland = chk._REGIONS["Greenland"]
    lat = np.array([70.0, 70.0, 70.0, 50.0])
    np.testing.assert_array_equal(
        chk.region_mask(lat, np.array([-40.0, 320.0, 10.0, 320.0]), greenland),
        [True, True, False, False])


def test_row_weighted_mean_is_gaussian_quadrature():
    nodes, weights = np.polynomial.legendre.leggauss(8)
    lat = np.rad2deg(np.arcsin(nodes))[::-1]          # north to south, as the pool
    np.testing.assert_allclose(chk.row_weighted_mean(lat, np.full(8, 3.0)), 3.0, rtol=1e-14)
    # sin^2(lat) integrates to 1/3 over the sphere, exactly for 8 nodes
    np.testing.assert_allclose(chk.row_weighted_mean(lat, nodes[::-1] ** 2), 1.0 / 3.0,
                               rtol=1e-13)
    # an unweighted mean of the same rows is not 1/3
    assert abs(np.mean(nodes ** 2) - 1.0 / 3.0) > 1e-3
    with pytest.raises(ValueError, match="Gaussian latitudes"):
        chk.row_weighted_mean(np.linspace(-80.0, 80.0, 8), np.ones(8))
    with pytest.raises(ValueError, match="Gaussian latitudes"):
        chk.row_weighted_mean(np.where(np.arange(8) == 3, np.nan, lat), np.ones(8))


_PS_FILE = chk.prep.ERA5_ROOT / "sf/an/1H/134/E5sf00_1H_2020-01-01_134.grb"
_Z_FILE = chk.prep.ERA5_ROOT / "sf/an/IV/129/E5sf00_IV_INVARIANT_129.grb"


@pytest.mark.skipif(
    not (Path(chk.prep.CDO).exists() and _PS_FILE.exists() and _Z_FILE.exists()),
    reason="needs CDO and the Levante ERA5 pool")
def test_prep_surface_pressure_is_the_log_linear_fill_of_the_raw_rows(tmp_path):
    """Real CDO on the pool: the p_s the prep script stores agrees with a
    numpy log-linear fill of the raw reduced rows; the plain linear fill does not."""
    import xarray as xr
    lon_r, lat_r, ps_r = chk.read_raw(_PS_FILE, 1)
    _, _, z_r = chk.read_raw(_Z_FILE, 1)
    worst = {}
    for log_fill in (True, False):
        dst = tmp_path / f"ps{int(log_fill)}.nc"
        chk.prep._cdo_to_nc4(_PS_FILE, dst, day_index=1, grid="gaussian", log_fill=log_fill)
        ds = xr.open_dataset(dst)
        name = [v for v in ds.data_vars if ds[v].ndim >= 2][0]
        pts = chk.collect(lon_r, lat_r, ps_r, z_r, ds.lon.values.astype(np.float64),
                          ds.lat.values.astype(np.float64),
                          np.asarray(ds[name].values, dtype=np.float64).squeeze())
        worst[log_fill] = np.abs(pts[3]).max()
    assert worst[True] < 1.0       # Pa
    assert worst[False] > 100.0    # Pa


def test_main_refuses_an_out_of_range_hour(tmp_path):
    with pytest.raises(SystemExit, match="0..23"):
        chk.main(["--year", "2020", "--month", "1", "--day", "1", "--hour", "24",
                  "--workdir", str(tmp_path)])
