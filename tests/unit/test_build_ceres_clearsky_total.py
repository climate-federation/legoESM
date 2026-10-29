"""Direct tests for scripts/data/build_ceres_clearsky_total.py.

Known answers on tiny synthetic files: the builder applied to the raw
cloud-free variable reproduces the obs4MIPs-style template exactly (the
identity the real files were checked against, 2026-10-29), the total-region
variable lands under the obs4MIPs name with the template's axes and range
attributes, and a template month absent from the raw file or a differing grid
is FATAL.
"""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_P = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "data"
      / "build_ceres_clearsky_total.py")
_spec = importlib.util.spec_from_file_location("build_ceres_clearsky_total", _P)
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)

LAT = np.arange(-89.5, 90.0, 30.0)
LON = np.arange(0.5, 360.0, 60.0)


def _raw(path, months, lon=LON):
    rng = np.random.default_rng(0)
    shape = (len(months), LAT.size, lon.size)
    clr_c = (250.0 + 20.0 * rng.random(shape)).astype(np.float32)
    clr_t = (clr_c - 2.0).astype(np.float32)
    t = pd.to_datetime([f"{m}-01" for m in months])
    xr.Dataset({"toa_lw_clr_c_mon": (("time", "lat", "lon"), clr_c),
                "toa_lw_clr_t_mon": (("time", "lat", "lon"), clr_t)},
               coords={"time": t, "lat": LAT.astype(np.float32),
                       "lon": lon.astype(np.float32)}).to_netcdf(path)
    return clr_c, clr_t


def _template(path, months, data):
    t = pd.to_datetime([f"{m}-15" for m in months])
    xr.Dataset({"rlutcs": (("time", "lat", "lon"), data,
                           {"units": "W m-2", "valid_min": np.float32(0.0),
                            "valid_max": np.float32(400.0),
                            "long_name": "TOA Outgoing Clear-Sky Longwave Radiation"})},
               coords={"time": t, "lat": LAT, "lon": LON}).to_netcdf(path)


def test_builder_on_cloud_free_variable_reproduces_the_template(tmp_path):
    raw_months = ["2000-03", "2000-04", "2000-05", "2000-06"]
    clr_c, _ = _raw(tmp_path / "raw.nc", raw_months)
    _template(tmp_path / "tpl.nc", raw_months[:3], clr_c[:3])   # shorter axis
    bc.build(tmp_path / "raw.nc", tmp_path / "tpl.nc", "toa_lw_clr_c_mon",
             "rlutcs", "identity", tmp_path / "out.nc")
    out = xr.open_dataset(tmp_path / "out.nc")
    tpl = xr.open_dataset(tmp_path / "tpl.nc")
    assert out["rlutcs"].shape == tpl["rlutcs"].shape
    assert np.abs(out["rlutcs"].values - tpl["rlutcs"].values).max() <= 1e-6
    assert (out.time.values == tpl.time.values).all()


def test_total_region_variable_is_written_under_the_obs4mips_name(tmp_path):
    months = ["2000-03", "2000-04"]
    clr_c, clr_t = _raw(tmp_path / "raw.nc", months)
    _template(tmp_path / "tpl.nc", months, clr_c)
    raw_var, long_name = bc.TOTAL["rlutcs"]
    bc.build(tmp_path / "raw.nc", tmp_path / "tpl.nc", raw_var, "rlutcs",
             long_name, tmp_path / "out.nc", raw_sha256="abc")
    out = xr.open_dataset(tmp_path / "out.nc")
    np.testing.assert_array_equal(out["rlutcs"].values, clr_t)
    a = out["rlutcs"].attrs
    assert "clear-sky total-region (toa_lw_clr_t_mon)" in a["long_name"]
    assert "CERES-EBAF Ed4.2.1" in a["long_name"]
    assert a["valid_max"] == 400.0 and a["units"] == "W m-2"
    assert "clear-sky total-region" in out.attrs["clearsky_reference"]
    assert out.attrs["source_sha256"] == "abc" and out.attrs["doi"] == bc.DOI
    assert out.attrs["variable_mapping"] == "rlutcs = toa_lw_clr_t_mon"


def test_missing_month_or_other_grid_is_fatal(tmp_path):
    _raw(tmp_path / "raw.nc", ["2000-03"])
    _template(tmp_path / "tpl.nc", ["2000-03", "2000-04"],
              np.zeros((2, LAT.size, LON.size), np.float32))
    with pytest.raises(SystemExit, match="no month 2000-04"):
        bc.build(tmp_path / "raw.nc", tmp_path / "tpl.nc", "toa_lw_clr_t_mon",
                 "rlutcs", "x", tmp_path / "out.nc")
    _raw(tmp_path / "raw2.nc", ["2000-03", "2000-04"], lon=LON + 1.0)
    with pytest.raises(SystemExit, match="lon of"):
        bc.build(tmp_path / "raw2.nc", tmp_path / "tpl.nc", "toa_lw_clr_t_mon",
                 "rlutcs", "x", tmp_path / "out.nc")
