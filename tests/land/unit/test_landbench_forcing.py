"""LandBench tower forcing reader on a small store with known answers."""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from legoesm import constants
from legoesm.land.forcing import landbench as lb
from legoesm.land.forcing.landbench import TIME_CONVENTION, UNITS, noleap_day, read_co2, tower_forcing
from legoesm.thermo import saturation_vapor_pressure

SITES = ["AA-Eas", "BB-Wes", "CC-Hal"]
LAT, LON, OFFSET = [50.0, -30.0, -23.5], [8.0, -75.0, 133.6], [1.0, -5.0, 9.5]  # off the meridian of their clocks, but the second
TIME = pd.date_range("2000-01-01", "2000-04-01", freq="30min", inclusive="left")
CO2 = {(2000, m): 360.0 + m for m in range(1, 13)}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    n = len(TIME)
    code = np.arange(3)[:, None] * 1e4 + np.arange(n)[None]  # says which site and step a value came from
    x = {"TA": np.full((3, n), 20.0), "VPD": np.full((3, n), 10.0), "PA": 90 + 0 * code, "WS": code / 1e3, "SW_IN": code, "LW_IN": 300 + 0 * code, "P": 0.9 + 0 * code}
    x["TA"][0, 10:13] = [-3.0, 0.5, 5.0]
    x["VPD"][1, 7] = 25.0  # above saturation at 20 degC (23.4 hPa)
    p = tmp_path_factory.mktemp("f") / "met.zarr"
    xr.Dataset({k: (("site", "time"), v.astype("f4"), {"units": UNITS[k]}) for k, v in x.items()},
               coords={"site": SITES, "time": TIME, "lat": ("site", LAT), "lon": ("site", LON), "utc_offset_h": ("site", OFFSET)},
               attrs={"time_convention": TIME_CONVENTION}).to_zarr(p, encoding={"time": {"units": "minutes since 2000-01-01 00:00:00", "dtype": "int64"}})
    return p


def test_values_units_and_order(store):
    f, time = tower_forcing(store, ["CC-Hal", "AA-Eas"], "2000-02-28 12:00", 100, CO2)
    k = (31 + 27) * 48 + 24  # 29 February exists
    assert time[0] == pd.Timestamp("2000-02-28 12:00") and time[-1] == pd.Timestamp("2000-03-01 13:30")
    np.testing.assert_allclose(f.sw_down, np.stack([2e4 + k + np.arange(100), k + np.arange(100)], 1))
    np.testing.assert_allclose(f.u_lowest, np.asarray(f.sw_down) / 1e3, rtol=1e-6)
    assert np.allclose(f.T_lowest, 20 + constants.T_freeze) and np.allclose(f.p_lowest, 9e4) and np.allclose(f.p_surface, 9e4)
    assert np.allclose(f.precip_total, 0.9 / 1800) and np.allclose(f.lw_down, 300) and np.allclose(f.v_lowest, 0)
    assert np.unique(f.co2_ppmv[:72]).tolist() == [362.0] and np.unique(f.co2_ppmv[72:]).tolist() == [363.0]  # March begins at local midnight
    e = float(saturation_vapor_pressure(20 + constants.T_freeze)) - 1000
    q = constants.epsilon * e / (9e4 - (1 - constants.epsilon) * e)
    np.testing.assert_allclose(f.q_lowest, q, rtol=1e-6)
    np.testing.assert_allclose(f.rho_lowest, 9e4 / (constants.R_d * (20 + constants.T_freeze) * (1 + (1 / constants.epsilon - 1) * q)), rtol=1e-6)


def test_snow_and_oversaturation(store):
    f, _ = tower_forcing(store, SITES, "2000-01-01", 20, CO2)
    assert np.allclose(np.asarray(f.precip_snow / f.precip_total)[9:13, 0], [0, 1, 0.75, 0], atol=1e-6)
    assert float(f.q_lowest[7, 1]) == 0 and float(f.q_lowest[8, 1]) > 0


def test_sun_is_highest_at_local_noon(store, monkeypatch):
    monkeypatch.setattr(lb, "noleap_day", lambda t: np.full(len(t), 81))  # equinox: the sun stands over the equator
    f, time = tower_forcing(store, SITES, "2000-03-20", 48, CO2)
    centre = time.hour + time.minute / 60 + 0.25
    c = np.asarray(f.cos_zenith)
    noon = 12 - (np.array(LON) / 15 - OFFSET)  # clock time at which the sun crosses the meridian
    assert np.allclose((c * centre.values[:, None]).sum(0) / c.sum(0), noon, atol=0.05)
    assert np.allclose(c.max(0), np.cos(np.deg2rad(LAT)), atol=0.02) and (c[:10] == 0).all()


def test_leap_years_do_not_shift_the_sun():
    d = noleap_day(pd.DatetimeIndex(["2000-02-28", "2000-02-29", "2000-03-01", "2000-12-31", "2001-03-01", "2001-12-31", "2004-06-21", "2005-06-21"]))
    assert d.tolist() == [59, 59, 60, 365, 60, 365, 172, 172]


def test_model_day():
    d = lb.model_day(pd.DatetimeIndex(["2000-01-01 00:00", "2000-01-01 12:00", "2000-01-16 12:00", "2001-12-31 23:30", "2004-12-31 23:30", "2004-02-29 18:00"]))
    np.testing.assert_allclose(d, [0, 0.5, 15.5, 365 - 1 / 48, 365 - 1 / 48, 58.75])  # 15.5 = centre of January in the monthly maps


def test_refusals(store, tmp_path):
    for kw, match in ((dict(sites=["XX-No"]), "no forcing for"), (dict(start="1999-12-31 23:30"), "does not cover"), (dict(start="2000-03-31 23:00"), "does not cover"),
                      (dict(start="2000-01-01 00:10"), "does not cover")):
        with pytest.raises(ValueError, match=match):
            tower_forcing(store, **{**dict(sites=SITES, start="2000-01-01", n_steps=3, co2=CO2), **kw})
    d = xr.open_zarr(store).load()
    for name, change, match in (("utc", lambda x: x.attrs.update(time_convention="UTC"), "time_convention"), ("k", lambda x: x.TA.attrs.update(units="K"), "units 'K'"),
                                ("gap", lambda x: x.PA.values.__setitem__((2, 1), np.nan), "1 missing values"),
                                *((k, lambda x, k=k: x[k].values.__setitem__(1, np.nan), "without coordinates") for k in ("lat", "lon", "utc_offset_h"))):
        c = d.copy(deep=True)
        change(c)
        c.to_zarr(tmp_path / f"{name}.zarr", encoding={"time": {"units": "minutes since 2000-01-01 00:00:00", "dtype": "int64"}})
        with pytest.raises(ValueError, match=match):
            tower_forcing(tmp_path / f"{name}.zarr", SITES, "2000-01-01", 3, CO2)


    for bad in (np.nan, 0.0):
        with pytest.raises(ValueError, match="CO2 missing"):
            tower_forcing(store, SITES, "2000-01-31 23:00", 3, {**CO2, (2000, 2): bad})


def test_read_co2(tmp_path):
    (tmp_path / "c.csv").write_text("# source\nyear,month,co2_ppm\n2000,1,369.39\n2023,12,421.5\n")
    assert read_co2(tmp_path / "c.csv") == {(2000, 1): 369.39, (2023, 12): 421.5}
