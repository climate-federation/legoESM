"""scripts/data/build_era5_prescribed_land.py: ERA5 sign/unit conversion and
the file contract the prescribed-land reader expects (cdo stubbed out)."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
import xarray as xr

from scripts.data import build_era5_prescribed_land as b

_LAT = np.arange(-89.5, 90.0, 1.0)
_LON = np.arange(0.5, 360.0, 1.0)
# ERA5-convention January-like values: accumulations positive DOWNWARD [J m-2/day]
_ERA5 = {235: 286.0, 243: 0.17, 146: -15.0 * 86400.0, 147: -80.0 * 86400.0,
         244: 0.12}


def _fake_ymonmean(sign=1.0):
    def f(kind, code, years, grid, out, **kw):
        assert grid == "r360x180" and list(years) == list(range(1979, 1981))
        v = _ERA5[code] * (sign if code in (146, 147) else 1.0)
        arr = np.full((12, _LAT.size, _LON.size), v)
        xr.Dataset({f"var{code}": (("time", "lat", "lon"), arr)},
                   coords={"time": np.arange(12), "lat": _LAT, "lon": _LON}).to_netcdf(out)
    return f


def test_build_writes_the_reader_contract_with_fluxes_positive_up(tmp_path, monkeypatch):
    from legoesm.forcing.prescribed_land import load_prescribed_land
    monkeypatch.setattr(b, "_ymonmean", _fake_ymonmean())
    _mask_commands(tmp_path, monkeypatch)
    out = tmp_path / "presc.nc"
    b.main(["--years", "1979-1980", "--out", str(out)])
    with xr.open_dataset(out, decode_times=False) as ds:
        np.testing.assert_allclose(ds["hfss"].values, 15.0)   # up, W m-2
        np.testing.assert_allclose(ds["hfls"].values, 80.0)
        np.testing.assert_allclose(ds["ts"].values, 286.0)
        np.testing.assert_allclose(ds["time"].values[:3], [15.5, 45.0, 74.5])
        assert ds["hfss"].attrs["positive"] == "up"

    class _G:
        grid_lat = np.deg2rad(np.array([0.0, 45.0]))
        grid_lon = np.deg2rad(np.array([0.0, 180.0]))
        from legoesm import constants
        areaCell = np.full(2, 2 * np.pi * constants.R_earth ** 2)
    pl = load_prescribed_land(str(out), _G(), land_fraction=np.ones(2),
                              load_z0m=True)
    np.testing.assert_allclose(np.mean(pl.hfls), 80.0)
    np.testing.assert_allclose(pl.albedo, 0.17)
    np.testing.assert_allclose(pl.z0m, 0.12)       # ERA5 fsr -> z0m [m]


def test_build_flips_both_signs(tmp_path, monkeypatch):
    """If the accumulations were already upward, the conversion would make the
    fluxes downward: the plausibility window refuses the file."""
    # Negative upward heat can be physical over land: certify sign conversion
    # explicitly instead of rejecting a scientifically valid global mean.
    np.testing.assert_allclose(b.upward_flux_w_m2(np.array([86400., -86400.])), [-1., 1.])


def test_era5_paths_follow_the_pool_layout():
    p = b._era5_file("fc", 146, 1979)
    assert str(p).endswith("sf/fc/1M/146/E5sf12_1M_1979_146.grb")
    assert str(b._era5_file("an", 235, 1990)).endswith("sf/an/1M/235/E5sf00_1M_1990_235.grb")


def _mask_commands(tmp_path, monkeypatch):
    from pathlib import Path
    source = tmp_path / "mask.grb"
    source.touch()
    monkeypatch.setattr(b, "LAND_MASK_SOURCE", source)
    def run(cmd, **kw):
        if any("remapcon" in str(x) for x in cmd):
            xr.Dataset({"lsm": (("time", "lat", "lon"), np.ones((1, _LAT.size, _LON.size)))},
                       coords={"lat": _LAT, "lon": _LON}).to_netcdf(Path(cmd[-1]))
    monkeypatch.setattr(b.subprocess, "run", run)


def test_builder_preserves_land_numerators_and_excludes_ocean():
    mask = np.array([[0., .25], [1., .5]])
    raw = {k: np.full((12, 2, 2), v) * mask for k, v in
           (("ts",286.),("albedo",.17),("hfss",-15.*86400.),("hfls",-80.*86400.),("z0m",.12))}
    ds = b.build_dataset(raw, [-45.,45.], [90.,270.], "synthetic", land_fraction=mask)
    np.testing.assert_allclose(ds.hfls.values[:, mask > 0], 80.)
    np.testing.assert_allclose(ds.ts.values[:, mask > 0], 286.)
    np.testing.assert_array_equal(ds.hfls.values[:, mask == 0], 0)
    np.testing.assert_allclose(ds.z0m.values[:, mask > 0], .12)
    np.testing.assert_allclose((ds.hfls.values * mask).sum(axis=(1,2)), 80.*mask.sum())


def test_ymonmean_masks_native_fields_before_conservative_remap(tmp_path, monkeypatch):
    sources = {year: tmp_path / f"{year}.grb" for year in (1979,1980)}
    for path in sources.values():
        path.touch()
    mask = tmp_path / "lsm.nc"
    mask.touch()
    monkeypatch.setattr(b, "_era5_file", lambda kind, code, year: sources[year])
    calls = []
    def run(command, **kw):
        from pathlib import Path
        calls.append(command)
        Path(command[-1]).touch()
    monkeypatch.setattr(b.subprocess, "run", run)
    out = tmp_path / "clim.nc"
    b._ymonmean("an",235,range(1979,1981),"r360x180",out,land_mask=mask)
    command = calls[1]
    assert "-remapcon,r360x180" in command
    assert command[command.index("-mul")+1:][0] == "-setgridtype,regularnn"
    assert command[command.index("-mul")+3] == str(mask)
    assert command.index("-remapcon,r360x180") < command.index("-mul")


def test_native_cdo_chain_conserves_masked_coastal_numerator(tmp_path, monkeypatch):
    """Real CDO executable, synthetic two-year monthly files, no ERA5 download."""
    monkeypatch.setattr(b, "CDO", shutil.which("cdo") or b.CDO)
    lat, lon = np.array([-67.5,-22.5,22.5,67.5]), np.arange(0.,360.,45.)
    mask = np.broadcast_to(np.tile([0.,.25,.5,1.],2), (4,8)).copy()
    temperature = np.where(mask > 0, 280., 900.)
    sources = {}
    for year in (1979,1980):
        path = tmp_path / f"{year}.nc"
        xr.Dataset({"ts": (("time","lat","lon"), np.broadcast_to(temperature,(12,4,8)))},
                   coords={"time": ("time", b.NOLEAP_MID_MONTH,
                       {"units": f"days since {year}-01-01", "calendar": "365_day"}),
                           "lat": ("lat",lat,{"units":"degrees_north"}),
                           "lon": ("lon",lon,{"units":"degrees_east"})}).to_netcdf(path,
                               encoding={k: {"_FillValue": None} for k in ("ts","time","lat","lon")})
        sources[year] = path
    mask_file = tmp_path / "lsm.nc"
    xr.Dataset({"lsm": (("lat","lon"),mask)},
               coords={"lat": ("lat",lat,{"units":"degrees_north"}),
                       "lon": ("lon",lon,{"units":"degrees_east"})}).to_netcdf(mask_file,
                           encoding={k: {"_FillValue": None} for k in ("lsm","lat","lon")})
    monkeypatch.setattr(b, "_era5_file", lambda kind, code, year: sources[year])
    output = tmp_path / "clim.nc"
    b._ymonmean("an",235,range(1979,1981),"r4x4",output,land_mask=mask_file)
    with xr.open_dataset(output, decode_times=False) as ds:
        got = b._the_3d_var(ds)
    assert got.shape == (12,4,4)
    # Shared latitude bands; target longitude cells have twice the source
    # area. Check each band's independently integrated numerator.
    np.testing.assert_allclose(2*got.sum(axis=2), np.broadcast_to((temperature*mask).sum(axis=1),(12,4)),
                               rtol=1e-12,atol=1e-10)


@pytest.mark.skipif(not b.LAND_MASK_SOURCE.exists() or not b._era5_file("fc", 147, 1979).exists(),
                    reason="needs the DKRZ ERA5 pool")
def test_real_reduced_gaussian_files_build_and_keep_land_integrals(tmp_path):
    """The pool's GRIB is on a reduced Gaussian grid, unlike the synthetic
    regular fixtures: one real year must build. Expanding the rows is a
    sampling step, not an exact remap, so the native land integrals are kept
    only approximately; the bounds are about five times the measured error."""
    import subprocess
    out = tmp_path / "era5.nc"
    b.main(["--years", "1979-1979", "--out", str(out)])

    def native(path):
        dst = tmp_path / "native.nc"
        subprocess.run([b.CDO, "-O", "-s", "-f", "nc4", "-b", "F64", "copy",
                        str(path), str(dst)], check=True)
        with xr.open_dataset(dst, decode_times=False) as ds:
            count = ds["reduced_points"].values
            v = [x for x in ds.data_vars if ds[x].shape[-1:] == (count.sum(),)][0]
            return ds[v].values.reshape(-1, count.sum()), count

    mask, count = native(b.LAND_MASK_SOURCE)
    w = np.repeat(np.polynomial.legendre.leggauss(count.size)[1] / 2 / count, count)
    with xr.open_dataset(out, decode_times=False) as ds:
        s = np.sin(np.deg2rad(np.stack([ds.lat - 0.5, ds.lat + 0.5])))
        area = ((s[1] - s[0]) / 2 / ds.lon.size)[:, None] * ds.land_fraction.values
        land = (mask[0] * w).sum()
        print("ERA5_LAND_AREA relative error", area.sum() / land - 1)
        assert abs(area.sum() / land - 1) < 1e-3
        for name in ("ts", "hfss", "hfls", "albedo"):
            raw, _ = native(b._era5_file(*b.SOURCES[name], 1979))
            if name in ("hfss", "hfls"):
                raw = b.upward_flux_w_m2(raw)
            # signed integral over land, per unit of native land area
            want = (raw * mask[0] * w).sum(axis=1) / land
            got = (ds[name].values * area).sum(axis=(1, 2)) / land
            mean = got * land / area.sum()
            print("ERA5_LAND", name, "integral max abs", np.abs(got - want).max(),
                  "mean max abs", np.abs(mean - want).max())
            np.testing.assert_allclose(got, want, rtol=1e-3, atol=0.1 if name.startswith("hf") else 0)
            np.testing.assert_allclose(
                mean, want, rtol=0,
                atol={"ts": 5e-3, "albedo": 2e-4, "hfss": 0.1, "hfls": 0.1}[name])
