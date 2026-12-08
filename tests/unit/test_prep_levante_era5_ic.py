"""Direct tests for scripts/data/prep_levante_era5_ic.py.

The pure-python parts run anywhere; the conversion test needs CDO and the
Levante ERA5 pool and is skipped elsewhere.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "scripts" / "data" / "prep_levante_era5_ic.py")
_spec = importlib.util.spec_from_file_location("prep_levante_era5_ic", _SCRIPT)
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

_HOURLY_T = prep.ERA5_ROOT / "pl/an/1H/130/E5pl00_1H_2020-01-01_130.grb"
_POOL_FILES = ([prep.ERA5_ROOT / f"pl/an/1H/{c}/E5pl00_1H_2020-01-01_{c}.grb"
                for c in (129, 130, 131, 132, 133)]
               + [prep.ERA5_ROOT / f"sf/an/1H/{c}/E5sf00_1H_2020-01-01_{c}.grb" for c in (134, 235)]
               + [prep.ERA5_ROOT / "sf/an/IV/129/E5sf00_IV_INVARIANT_129.grb"])
_SP_FILE = prep._grib_path(134, 2020, 1, kind="sf", day=1)
_needs_pool = pytest.mark.skipif(
    not (Path(prep.CDO).exists() and all(f.exists() for f in _POOL_FILES)),
    reason="needs CDO and the Levante ERA5 pool")


def test_paths_daily_hourly_invariant():
    root = prep.ERA5_ROOT
    assert prep._grib_path(130, 1979, 1, kind="pl") == (
        root / "pl/an/1D/130/E5pl00_1D_1979-01_130.grb")
    assert prep._grib_path(134, 1979, 1, kind="sf") == (
        root / "sf/an/1D/134/E5sf00_1D_1979-01_134.grb")
    assert prep._grib_path(130, 2020, 1, kind="pl", day=1) == _HOURLY_T
    assert prep._grib_path(134, 2020, 3, kind="sf", day=9) == (
        root / "sf/an/1H/134/E5sf00_1H_2020-03-09_134.grb")
    # the invariant file has no date, with or without a day
    inv = root / "sf/an/IV/129/E5sf00_IV_INVARIANT_129.grb"
    assert prep._grib_path(129, 2020, 1, kind="inv") == inv
    assert prep._grib_path(129, 2020, 1, kind="inv", day=1) == inv


def test_cdo_command_default_is_the_legacy_call():
    cmd = prep._cdo_command(Path("a.grb"), Path("b.nc"), 7)
    assert cmd == [prep.CDO, "-f", "nc4", "-remapnn,r360x180", "-seltimestep,7",
                   "a.grb", "b.nc"]


def test_cdo_command_gaussian():
    cmd = prep._cdo_command(Path("a.grb"), Path("b.nc"), 1, grid="gaussian")
    assert cmd == [prep.CDO, "-f", "nc4", "-setgridtype,regular", "-seltimestep,1",
                   "a.grb", "b.nc"]


def test_cdo_command_log_fill():
    cmd = prep._cdo_command(Path("a.grb"), Path("b.nc"), 1, grid="gaussian", log_fill=True)
    assert cmd == [prep.CDO, "-b", "F64", "-f", "nc4", "-exp", "-setgridtype,regular",
                   "-ln", "-seltimestep,1", "a.grb", "b.nc"]


def test_unknown_grid_raises():
    with pytest.raises(ValueError, match="unknown grid"):
        prep._cdo_command(Path("a.grb"), Path("b.nc"), 1, grid="r1440x721")
    with pytest.raises(ValueError, match="unknown grid"):
        prep.build_era5_ic_zarr(2020, 1, 1, "/nonexistent/x.zarr", grid="bogus")


def test_bad_hour_raises():
    with pytest.raises(ValueError, match=r"hour must be 0\.\.23, got 24"):
        prep.build_era5_ic_zarr(2020, 1, 1, "/nonexistent/x.zarr", hour=24)


def _one_time(stamp):
    return xr.Dataset(coords={"time": [np.datetime64(stamp)]})


def test_check_time_accepts_exact_and_rejects_other():
    prep._check_time(_one_time("2020-01-01T03"), pd.Timestamp("2020-01-01T03"), Path("f"))
    with pytest.raises(ValueError, match="expected the single time"):
        prep._check_time(_one_time("2020-01-01T04"), pd.Timestamp("2020-01-01T03"), Path("f"))
    two = xr.Dataset(coords={"time": pd.date_range("2020-01-01T03", periods=2, freq="h")})
    with pytest.raises(ValueError, match="expected the single time"):
        prep._check_time(two, pd.Timestamp("2020-01-01T03"), Path("f"))


@_needs_pool
def test_hourly_gaussian_build_through_the_builder(tmp_path):
    """Real CDO on the pool, through the builder: hour 3 lands on the regular
    N320 Gaussian grid at the requested time, and the two code-129 fields
    (level geopotential, surface geopotential) stay distinct."""
    out = prep.build_era5_ic_zarr(2020, 1, 1, tmp_path / "snap.zarr", hour=3,
                                  grid="gaussian", with_geopotential=True)
    ds = xr.open_zarr(str(out), chunks=None)
    assert list(pd.DatetimeIndex(ds.time.values)) == [pd.Timestamp("2020-01-01T03")]
    assert (ds.sizes["lat"], ds.sizes["lon"], ds.sizes["level"]) == (640, 1280, 37)
    assert ds["geopotential"].dims == ("time", "level", "lat", "lon")
    assert ds["geopotential_at_surface"].dims == ("time", "lat", "lon")
    z500 = ds["geopotential"].sel(level=500.0).values
    assert 4000.0 * 9.0 < z500.min() and z500.max() < 6500.0 * 10.0  # m2/s2, not surface heights
    # hour 3 is not hour 0: the surface pressure must match step 4 of the file,
    # filled in ln(p_s) -- never above the linear fill, and well below it somewhere
    sp = ds["surface_pressure"].values.squeeze()
    refs = {}
    for log_fill in (True, False):
        ref = tmp_path / f"sp4_{log_fill}.nc"
        prep._cdo_to_nc4(_SP_FILE, ref, day_index=4, grid="gaussian", log_fill=log_fill)
        refs[log_fill] = prep._open_and_rename(
            ref, "surface_pressure")["surface_pressure"].values.squeeze().astype(np.float64)
    np.testing.assert_array_equal(sp, refs[True])
    gap = refs[False] - sp  # Pa; the linear reference is stored in single precision
    assert gap.min() > -1.0 and gap.max() > 100.0
    # only p_s goes through the logarithm
    ref = tmp_path / "skt4.nc"
    prep._cdo_to_nc4(prep._grib_path(235, 2020, 1, kind="sf", day=1), ref, day_index=4,
                     grid="gaussian")
    np.testing.assert_array_equal(
        ds["skin_temperature"].values.squeeze(),
        prep._open_and_rename(ref, "skin_temperature")["skin_temperature"].values.squeeze())
    assert np.isfinite(sp).all() and 45000.0 < sp.min() and sp.max() < 110000.0


def _fake_pool(tmp_path, monkeypatch, *, skip=(), shifted=()):
    """Stand-in for the pool and CDO: every input 'exists' except ``skip``
    (kind, code) pairs, and conversion writes a tiny field; ``shifted`` codes
    come back on other latitudes."""
    def grib_path(code, year, month, kind="pl", day=None):
        f = tmp_path / f"{kind}_{code}.grb"
        if (kind, code) not in skip:
            f.write_text("")
        return f

    def cdo_to_nc4(src, dst, day_index=1, grid="r360x180_nn", log_fill=False):
        kind, code = src.stem.split("_")
        lat = np.array([10.0, -10.0]) + (1.0 if int(code) in shifted else 0.0)
        coords = {"time": [np.datetime64("2020-01-01T03")], "lat": lat,
                  "lon": np.array([0.0, 120.0, 240.0])}
        dims, shape = ("time", "lat", "lon"), (1, 2, 3)
        if kind == "pl":
            coords["plev"] = np.array([50000.0, 85000.0])
            dims, shape = ("time", "plev", "lat", "lon"), (1, 2, 2, 3)
        xr.Dataset({f"var{code}": (dims, np.full(shape, float(code), dtype="float32"))},
                   coords=coords).to_netcdf(dst)

    monkeypatch.setattr(prep, "_grib_path", grib_path)
    monkeypatch.setattr(prep, "_cdo_to_nc4", cdo_to_nc4)


def test_builder_merges_and_replaces_an_existing_store(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch)
    out = tmp_path / "snap.zarr"
    out.mkdir()
    (out / "stale").write_text("x")
    prep.build_era5_ic_zarr(2020, 1, 1, out, hour=3, grid="gaussian", with_geopotential=True)
    assert not (out / "stale").exists()
    ds = xr.open_zarr(str(out), chunks=None)
    assert set(ds.data_vars) == {
        "temperature", "u_component_of_wind", "v_component_of_wind", "specific_humidity",
        "geopotential", "surface_pressure", "skin_temperature", "geopotential_at_surface"}
    assert float(ds["geopotential"].max()) == 129.0 and ds["geopotential"].ndim == 4
    assert list(ds.level.values) == [500.0, 850.0]
    assert not list(tmp_path.glob("era5ic_*"))  # staging directory cleaned up
    assert not list(tmp_path.glob("snap.zarr.previous.*"))  # old store removed


def test_missing_surface_geopotential_raises_and_keeps_the_store(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch, skip={("inv", 129)})
    out = tmp_path / "snap.zarr"
    out.mkdir()
    (out / "keep").write_text("x")
    with pytest.raises(FileNotFoundError, match="surface geopotential"):
        prep.build_era5_ic_zarr(2020, 1, 1, out, hour=3)
    assert (out / "keep").read_text() == "x"


def test_fields_on_different_coordinates_raise(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch, shifted={133})
    with pytest.raises(ValueError, match="exact"):
        prep.build_era5_ic_zarr(2020, 1, 1, tmp_path / "snap.zarr", hour=3)
    assert not (tmp_path / "snap.zarr").exists()


def test_failed_write_keeps_the_existing_store(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch)
    out = tmp_path / "snap.zarr"
    out.mkdir()
    (out / "keep").write_text("x")

    def boom(self, *a, **k):
        raise OSError("disk quota exceeded")
    monkeypatch.setattr(xr.Dataset, "to_zarr", boom)
    with pytest.raises(OSError, match="quota"):
        prep.build_era5_ic_zarr(2020, 1, 1, out, hour=3)
    assert (out / "keep").read_text() == "x"


def test_failed_swap_puts_the_old_store_back(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch)
    out = tmp_path / "snap.zarr"
    out.mkdir()
    (out / "keep").write_text("x")
    real = prep.os.replace

    def replace(src, dst):
        if Path(src).name == "staged.zarr":
            raise OSError("rename failed")
        return real(src, dst)
    monkeypatch.setattr(prep.os, "replace", replace)
    with pytest.raises(OSError, match="rename failed"):
        prep.build_era5_ic_zarr(2020, 1, 1, out, hour=3)
    assert (out / "keep").read_text() == "x"
    assert not list(tmp_path.glob("snap.zarr.previous.*"))


def test_blocked_rollback_keeps_the_old_store_beside_the_target(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch)
    out = tmp_path / "snap.zarr"
    out.mkdir()
    (out / "keep").write_text("x")
    real = prep.os.replace

    def replace(src, dst):
        if Path(dst) == out:           # publish and rollback both blocked
            raise OSError("target blocked")
        return real(src, dst)
    monkeypatch.setattr(prep.os, "replace", replace)
    with pytest.raises(OSError, match="target blocked"):
        prep.build_era5_ic_zarr(2020, 1, 1, out, hour=3)
    kept = list(tmp_path.glob("snap.zarr.previous.*/snap.zarr/keep"))
    assert len(kept) == 1 and kept[0].read_text() == "x"


def test_regular_file_at_the_target_is_refused_and_kept(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch)
    out = tmp_path / "snap.zarr"
    out.write_text("not a store")
    with pytest.raises(NotADirectoryError):
        prep.build_era5_ic_zarr(2020, 1, 1, out, hour=3)
    assert out.read_text() == "not a store"


def test_symlink_at_the_target_is_refused_and_kept(tmp_path, monkeypatch):
    _fake_pool(tmp_path, monkeypatch)
    real = tmp_path / "real.zarr"
    real.mkdir()
    (real / "keep").write_text("x")
    out = tmp_path / "snap.zarr"
    out.symlink_to(real, target_is_directory=True)
    with pytest.raises(NotADirectoryError):
        prep.build_era5_ic_zarr(2020, 1, 1, out, hour=3)
    assert out.is_symlink() and (real / "keep").read_text() == "x"


def test_failed_build_keeps_the_existing_store(tmp_path, monkeypatch):
    """A build that cannot find its inputs must not delete the store it would replace."""
    out = tmp_path / "snap.zarr"
    out.mkdir()
    (out / "keep").write_text("x")
    monkeypatch.setattr(prep, "ERA5_ROOT", tmp_path / "no_pool")
    with pytest.raises(FileNotFoundError):
        prep.build_era5_ic_zarr(2020, 1, 1, out, hour=0, grid="gaussian")
    assert (out / "keep").read_text() == "x"
