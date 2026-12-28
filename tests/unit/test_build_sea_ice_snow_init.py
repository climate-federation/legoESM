"""scripts/data/build_sea_ice_snow_init.py on small synthetic CICE restarts."""
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import horizontal_weights
from legoesm.ice.prescribed_cover import pond_share
from scripts.data import build_sea_ice_snow_init as B

LAT, LON = np.linspace(-90.0, 90.0, 13), np.arange(0.0, 360.0, 30.0)


def _restart(path, cover, depth, share):
    nc = pytest.importorskip("netCDF4")
    with nc.Dataset(path, "w") as d:
        for n, k in (("ncat", 1), ("nj", LAT.size), ("ni", LON.size)):
            d.createDimension(n, k)
        for n, v in dict(aicen=cover, vsnon=cover * depth, apnd=2.0 * share, alvl=0.5 + 0.0 * cover).items():
            d.createVariable(n, "f8", ("ncat", "nj", "ni"))[:] = v[None]


def test_snow_and_ponds_per_ice_area(tmp_path):
    ice = np.where(np.abs(LAT)[:, None] >= 60.0, 0.5, 0.0) * np.ones(LON.size)
    p = tmp_path / "case.cice.r.1979-07-01-00000.nc"
    _restart(p, ice, 0.2 + 0.0 * ice, 0.4 + 0.0 * ice)
    lat, lon = np.radians([80.0, 65.0, 50.0, 0.0, -75.0]), np.radians([10.0, 200.0, 45.0, 3.0, 359.0])
    snow, pond = B.on_cells(*B.read_ice(p), horizontal_weights(LAT, LON, lat, lon))
    # the edge cell at 50 N holds little ice, with the depth of the ice it has
    np.testing.assert_allclose(snow, constants.rho_snow * 0.2 * np.array([1, 1, 1, 0, 1]), atol=1e-12)
    np.testing.assert_allclose(np.asarray(pond_share(pond)), 0.4 * np.array([1, 1, 1, 0, 1]), atol=1e-5)


def test_pond_water_inverts_pond_share():
    share = np.array([0.0, 0.05, 0.5, 0.9, B.SHARE_MAX])
    np.testing.assert_allclose(np.asarray(pond_share(B.pond_water(share))), share, atol=1e-5)
    np.testing.assert_allclose(np.asarray(pond_share(B.pond_water(np.ones(1)))), B.SHARE_MAX, atol=1e-5)


def test_one_file_per_calendar_month():
    names = [f"c.cice.r.{1980 if m == 1 else 1979}-{m:02d}-01-00000.nc" for m in range(1, 13)]
    assert B.by_month(names[::-1]) == names
    with pytest.raises(ValueError, match="one restart per calendar month"):
        B.by_month(names[1:] + ["c.cice.r.1980-02-01-00000.nc"])
