"""Direct tests for scripts/validate/era5_pool_fill_check.py (pure-python parts)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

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
    import pytest
    lon_r = np.array([0.0, 90.0, 180.0, 300.0])
    with pytest.raises(ValueError, match="not evenly spaced"):
        chk.collect(lon_r, np.full(4, 80.0), _PS_RAW, _Z_RAW, _LON_REG,
                    np.array([80.0]), _fill(log=False)[None, :])
