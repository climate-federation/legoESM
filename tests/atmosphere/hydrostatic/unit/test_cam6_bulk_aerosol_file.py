"""CAM bulk prescribed-aerosol file reader (one cyclic 12-record file) on a synthetic file with known answers."""
import hashlib

import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as clim

NLEV, NLAT, NLON = 4, 7, 8
HYAM, HYBM, P0 = np.array([0.1, 0.2, 0.1, 0.0]), np.array([0.0, 0.1, 0.5, 0.95]), 1.0e5


@pytest.fixture()
def bulk(tmp_path, monkeypatch):
    """Every species = month * a (lat, lon) pattern * file pressure / P0, so time and pressure interpolation are exact."""
    path = tmp_path / clim.BULK_FILE
    lat, lon = np.linspace(-90.0, 90.0, NLAT), np.arange(NLON) * 360.0 / NLON
    pat = 1.0 + 0.1 * np.arange(NLAT)[:, None] + 0.01 * np.arange(NLON)[None, :]
    ps = 9.0e4 + 1.0e3 * pat
    with netCDF4.Dataset(path, "w") as d:
        for n, s in (("time", 12), ("lev", NLEV), ("lat", NLAT), ("lon", NLON)):
            d.createDimension(n, s)
        for n, v in (("lat", lat), ("lon", lon), ("hyam", HYAM), ("hybm", HYBM)):
            d.createVariable(n, "f8", ("lev",) if n.startswith("hy") else (n,))[:] = v
        d.createVariable("P0", "f8", ())[...] = P0
        d.createVariable("date", "i4", ("time",))[:] = [20000015 + 100 * m for m in range(1, 13)]
        d.createVariable("datesec", "i4", ("time",))[:] = 0
        d.createVariable("PS", "f8", ("time", "lat", "lon"))[:] = np.broadcast_to(ps, (12, NLAT, NLON))
        pin = P0 * HYAM[:, None, None] + ps[None] * HYBM[:, None, None]
        for k, (_, v) in enumerate(clim.BULK_SPECIFIER):
            d.createVariable(v, "f8", ("time", "lev", "lat", "lon"))[:] = (
                (k + 1) * np.arange(1, 13)[:, None, None, None] * pat[None, None] * pin[None] / P0)
    monkeypatch.setitem(clim.BULK_SHA256, clim.BULK_FILE, hashlib.sha256(path.read_bytes()).hexdigest())
    return path, lat, lon, pat, ps


def test_reader_returns_the_file_field_at_grid_points_times_and_pressures(bulk):
    path, lat, lon, pat, ps = bulk
    j, i = np.array([1, 3, 5]), np.array([0, 2, 7])
    f = clim.open_bulk_aerosol_file(path, np.deg2rad(lat[j]), np.deg2rad(lon[i]))
    assert f.times[0] == 14.0 and f.times[6] == clim.noleap_days_since_jan1(20000715)
    t = 0.25 * f.times[5] + 0.75 * f.times[6]  # month value 6 + 0.75
    held, aer = clim.bulk_aerosol_forcing(f, t)
    assert held[0] == (5, 6)
    pin = P0 * HYAM[None, :] + ps[j, i][:, None] * HYBM[None, :]
    pmid = jnp.asarray(0.5 * (pin[:, 1:] + pin[:, :-1]))  # between file levels: linear in pressure is exact
    out = clim.bulk_aerosol_at_model_levels(aer, f, pmid)
    assert tuple(out) == tuple(n for n, _ in clim.BULK_SPECIFIER)
    for k, name in enumerate(out):
        np.testing.assert_allclose(out[name], (k + 1) * 6.75 * pat[j, i][:, None] * np.asarray(pmid) / P0, rtol=1e-12)
    # CAM's ends: above the file top the value scales with pressure, below the bottom it is held
    top, bot = clim.bulk_aerosol_at_model_levels(aer, f, jnp.asarray(np.stack([0.5 * pin[:, 0], pin[:, -1] + 500.0], 1)))["sulf"].T
    np.testing.assert_allclose(top, 0.5 * 6.75 * pat[j, i] * pin[:, 0] / P0, rtol=1e-12)
    np.testing.assert_allclose(bot, 6.75 * pat[j, i] * pin[:, -1] / P0, rtol=1e-12)


def test_reader_wraps_the_year_and_reuses_the_held_records(bulk):
    path, lat, lon, _pat, _ps = bulk
    f = clim.open_bulk_aerosol_file(path, np.deg2rad(lat[2:3]), np.deg2rad(lon[1:2]))
    held, aer = clim.bulk_aerosol_forcing(f, 2.0)  # before the first record: December -> January
    assert held[0] == (11, 0)
    want = (f.times[0] - 2.0) / (f.times[0] + clim.NOLEAP_ONE_YR - f.times[11])
    np.testing.assert_allclose(float(aer["fact1"]), want, rtol=1e-12)
    held2, _ = clim.bulk_aerosol_forcing(f, 5.0, held)
    assert held2 is held


def test_reader_refuses_another_file(bulk, monkeypatch):
    path, lat, lon, _pat, _ps = bulk
    monkeypatch.setitem(clim.BULK_SHA256, clim.BULK_FILE, "0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        clim.open_bulk_aerosol_file(path, np.deg2rad(lat[:1]), np.deg2rad(lon[:1]))
