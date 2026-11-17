"""Prescribed land boundary (atmosphere-only AMIP): loader + periodic interpolation."""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from legoesm.forcing.prescribed_land import (
    DAYS_PER_YEAR, load_prescribed_land, prescribed_land_at_day,
)

_MID = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0,
                 288.5, 319.0, 349.5])


class _Grid:
    """Minimal grid: 4 columns with lat/lon in radians (what the regridder reads)."""
    grid_lat = np.deg2rad(np.array([-60.0, -10.0, 20.0, 70.0]))
    grid_lon = np.deg2rad(np.array([10.0, 100.0, 200.0, 300.0]))


def _write(tmp_path, positive="up", times=_MID):
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    t = np.asarray(times)
    # ts: annual cycle whose phase differs per column; fluxes constant in space
    month = np.arange(t.size)[:, None, None]
    ts = 280.0 + 10.0 * np.cos(2 * np.pi * month / 12.0) + 0.0 * lat[None, :, None] + 0.0 * lon[None, None, :]
    hfss = np.full((t.size, lat.size, lon.size), 20.0)
    hfls = np.full((t.size, lat.size, lon.size), 60.0)
    ds = xr.Dataset(
        {"ts": (("time", "lat", "lon"), ts, {"units": "K"}),
         "hfss": (("time", "lat", "lon"), hfss, {"units": "W m-2", "positive": positive}),
         "hfls": (("time", "lat", "lon"), hfls, {"units": "W m-2", "positive": positive})},
        coords={"time": t, "lat": lat, "lon": lon})
    p = tmp_path / "presc.nc"
    ds.to_netcdf(p)
    return str(p)


def test_load_regrids_every_month_onto_the_columns(tmp_path):
    pl = load_prescribed_land(_write(tmp_path), _Grid())
    assert pl.ts.shape == (12, 4) and pl.hfss.shape == (12, 4) and pl.hfls.shape == (12, 4)
    np.testing.assert_allclose(pl.hfss, 20.0)
    np.testing.assert_allclose(pl.hfls, 60.0)
    np.testing.assert_allclose(pl.ts[0], 290.0, rtol=1e-12)


def test_interpolation_hits_anchors_and_wraps_the_year(tmp_path):
    pl = load_prescribed_land(_write(tmp_path), _Grid())
    for i, d in enumerate(_MID):
        ts, sh, lh, _ = prescribed_land_at_day(pl, d)
        np.testing.assert_allclose(ts, pl.ts[i], rtol=1e-12)
    # between the December and January anchors across the year boundary
    ts_a, _, _, _ = prescribed_land_at_day(pl, 362.0)
    ts_b, _, _, _ = prescribed_land_at_day(pl, 362.0 + 3 * DAYS_PER_YEAR)
    np.testing.assert_allclose(ts_a, ts_b, rtol=1e-12)
    w = (362.0 - 349.5) / (15.5 + DAYS_PER_YEAR - 349.5)
    np.testing.assert_allclose(ts_a, (1 - w) * pl.ts[11] + w * pl.ts[0], rtol=1e-12)
    # strictly inside the year, on the mid-month grid
    ts_m, _, _, _ = prescribed_land_at_day(pl, 30.0)
    assert np.all(ts_m < pl.ts[0]) and np.all(ts_m > pl.ts[1])


def test_optional_albedo_is_loaded_and_interpolated(tmp_path):
    p = _write(tmp_path)
    ds = xr.open_dataset(p); alb = xr.full_like(ds["hfss"], 0.3); alb.attrs = {"units": "1"}
    ds = ds.assign(albedo=alb); ds.to_netcdf(str(p) + ".alb.nc"); ds.close()
    pl = load_prescribed_land(str(p) + ".alb.nc", _Grid())
    assert pl.albedo.shape == (12, 4)
    ts, sh, lh, a = prescribed_land_at_day(pl, 100.0)
    np.testing.assert_allclose(a, 0.3)
    pl0 = load_prescribed_land(p, _Grid())
    assert pl0.albedo is None and prescribed_land_at_day(pl0, 100.0)[3] is None


def test_refuses_a_downward_flux_convention(tmp_path):
    with pytest.raises(ValueError, match="positive='up'"):
        load_prescribed_land(_write(tmp_path, positive="down"), _Grid())


def test_refuses_anchors_outside_the_year(tmp_path):
    with pytest.raises(ValueError, match="climatological year"):
        load_prescribed_land(_write(tmp_path, times=_MID + 400.0), _Grid())


def _write_transient(tmp_path, y0=1979, y1=1980, units=None, attr="transient"):
    """Dec y0-1 .. Jan y1+1 on the 365-day clock; ts = 300 + record index (known answer)."""
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    t = np.concatenate([(y - y0) * 365.0 + _MID for y in range(y0 - 1, y1 + 2)])[11:-11]
    one = np.ones((t.size, lat.size, lon.size))
    ts = (300.0 + np.arange(t.size))[:, None, None] * one
    attrs = {"units": units if units is not None else f"days since {y0}-01-01", "calendar": "noleap"}
    if units == "":
        attrs = {}
    ds = xr.Dataset(
        {"ts": (("time", "lat", "lon"), ts, {"units": "K"}),
         "hfss": (("time", "lat", "lon"), 20.0 * one, {"units": "W m-2", "positive": "up"}),
         "hfls": (("time", "lat", "lon"), 60.0 * one, {"units": "W m-2", "positive": "up"})},
        coords={"time": ("time", t, attrs), "lat": lat, "lon": lon},
        attrs={} if attr is None else {"time_axis": attr})
    p = tmp_path / "transient.nc"
    ds.to_netcdf(p)
    return str(p), t


def test_transient_file_is_anchored_to_the_start_year_and_not_wrapped(tmp_path):
    p, t = _write_transient(tmp_path)
    pl = load_prescribed_land(p, _Grid(), start_year=1979)
    assert pl.transient and pl.ts.shape == (t.size, 4)
    np.testing.assert_allclose(pl.times_doy, t, rtol=0, atol=1e-9)
    # day 0 = 1 Jan 1979 sits between Dec 1978 (record 0) and Jan 1979 (record 1)
    w = (0.0 - (-15.5)) / 31.0
    np.testing.assert_allclose(prescribed_land_at_day(pl, 0.0)[0], 300.0 + w, rtol=1e-12)
    # mid-January of the SECOND year is record 13, not record 1 (no wrap)
    np.testing.assert_allclose(prescribed_land_at_day(pl, 365.0 + 15.5)[0], 313.0, rtol=1e-12)
    # a run starting one year later reads the same file one year further in
    pl80 = load_prescribed_land(p, _Grid(), start_year=1980)
    np.testing.assert_allclose(prescribed_land_at_day(pl80, 15.5)[0], 313.0, rtol=1e-12)


def test_transient_file_refuses_days_outside_its_range(tmp_path):
    p, t = _write_transient(tmp_path)
    pl = load_prescribed_land(p, _Grid(), start_year=1979)
    prescribed_land_at_day(pl, 2 * 365.0 - 0.5)            # last day of 1980: covered
    with pytest.raises(ValueError, match="outside the transient file's range"):
        prescribed_land_at_day(pl, 2 * 365.0 + 16.0)
    with pytest.raises(ValueError, match="outside the transient file's range"):
        prescribed_land_at_day(pl, -20.0)


def test_transient_file_needs_start_year_units_and_a_known_kind(tmp_path):
    p, _ = _write_transient(tmp_path)
    with pytest.raises(ValueError, match="needs the run's start_year"):
        load_prescribed_land(p, _Grid())
    p2, _ = _write_transient(tmp_path, units="")
    with pytest.raises(ValueError, match="no CF units"):
        load_prescribed_land(p2, _Grid(), start_year=1979)
    p3, _ = _write_transient(tmp_path, attr="yearly")
    with pytest.raises(ValueError, match="expected one of"):
        load_prescribed_land(p3, _Grid(), start_year=1979)


def test_climatology_path_is_unchanged_by_the_transient_option(tmp_path):
    """Same numbers as the pre-transient reader (periodic bracket written out by
    hand), with and without a start_year, and with an explicit climatology tag."""
    p = _write(tmp_path)
    pl = load_prescribed_land(p, _Grid())
    pl_y = load_prescribed_land(p, _Grid(), start_year=1979)
    assert not pl.transient and not pl_y.transient
    ds = xr.open_dataset(p); ds.attrs["time_axis"] = "climatology"; ds.to_netcdf(p + ".tag.nc"); ds.close()
    pl_t = load_prescribed_land(p + ".tag.nc", _Grid())
    for day in (0.0, 7.25, 15.5, 100.0, 349.5, 364.9, 365.0 + 40.0, 3 * 365.0 + 200.0):
        doy = day % DAYS_PER_YEAR
        if doy < _MID[0]:
            t0, t1, i0, i1 = _MID[-1] - DAYS_PER_YEAR, _MID[0], 11, 0
        elif doy >= _MID[-1]:
            t0, t1, i0, i1 = _MID[-1], _MID[0] + DAYS_PER_YEAR, 11, 0
        else:
            i1 = int(np.searchsorted(_MID, doy, side="right")); i0 = i1 - 1; t0, t1 = _MID[i0], _MID[i1]
        w = (doy - t0) / (t1 - t0)
        want = (1.0 - w) * pl.ts[i0] + w * pl.ts[i1]
        for q in (pl, pl_y, pl_t):
            np.testing.assert_array_equal(prescribed_land_at_day(q, day)[0], want)
