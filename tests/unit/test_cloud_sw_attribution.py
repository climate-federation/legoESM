"""Known-answer controls for the #2202 cover / brightness split
(scripts/validate/amip_bias/cloud_sw_attribution.py) and the opt-in strict
time mean it uses from regional_bias.py."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

_D = Path(__file__).resolve().parents[2] / "scripts/validate/amip_bias"
_spec = importlib.util.spec_from_file_location("csa", _D / "cloud_sw_attribution.py")
csa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(csa)
rb = csa.rb


def test_cover_only_error_is_all_cover_in_both_gauges():
    # obs: half cover reflecting 40 W/m2 (80 per unit cover); model: same clouds, 0.3 cover
    cov, bri, cov_s, bri_s = csa.split(24.0, 40.0, 0.3, 0.5)
    assert cov == pytest.approx(-16.0) and bri == pytest.approx(0.0, abs=1e-12)
    assert cov_s == pytest.approx(-16.0) and bri_s == pytest.approx(0.0, abs=1e-12)


def test_brightness_only_error_is_all_brightness_in_both_gauges():
    cov, bri, cov_s, bri_s = csa.split(30.0, 40.0, 0.5, 0.5)
    assert cov == pytest.approx(0.0, abs=1e-12) and bri == pytest.approx(-10.0)
    assert cov_s == pytest.approx(0.0, abs=1e-12) and bri_s == pytest.approx(-10.0)


def test_gauges_differ_by_the_interaction_term():
    # f 0.5 -> 0.3 (df=-0.2), e 80 -> 60 (de=-20): interaction df*de = +4
    cov, bri, cov_s, bri_s = csa.split(18.0, 40.0, 0.3, 0.5)
    assert cov == pytest.approx(-16.0) and bri == pytest.approx(-6.0)
    assert cov_s == pytest.approx(-14.0) and bri_s == pytest.approx(-8.0)
    assert cov_s - cov == pytest.approx(0.5 * (-0.2) * (-20.0))


def test_year_clim_skips_holes_and_needs_half_the_years():
    nan = np.nan
    acc = np.array([[1.0, nan, nan], [3.0, 4.0, nan], [5.0, nan, nan], [7.0, 8.0, 9.0]])
    out = csa.year_clim(acc)
    assert out[0] == pytest.approx(4.0)       # all 4 years
    assert out[1] == pytest.approx(6.0)       # 2 of 4 years: kept
    assert np.isnan(out[2])                   # 1 of 4 years: NaN


def _write_ref(tmp_path, jan_values):
    """Tiny reference file: 2 x 2 deg global field, one January per value."""
    lat = np.arange(-89.0, 90.0, 2.0)
    lon = np.arange(1.0, 360.0, 2.0)
    times = [np.datetime64(f"{1990 + i}-01-15") for i in range(len(jan_values))]
    data = np.stack([np.full((lat.size, lon.size), v) for v in jan_values])
    d = xr.Dataset({"xv": (("time", "lat", "lon"), data)},
                   coords={"time": times, "lat": lat, "lon": lon})
    (tmp_path / "xv").mkdir()
    d.to_netcdf(tmp_path / "xv" / "xv.nc")
    mlat = np.arange(-88.75, 90.0, 2.5)
    mlon = np.arange(1.25, 360.0, 2.5)
    return mlat, mlon


def test_strict_time_drops_missing_month_and_refuses_partial_hole(tmp_path):
    mlat, mlon = _write_ref(tmp_path, [2.0, np.nan, 4.0])  # 1991 entirely missing
    out = rb._ref_clim("xv", [1], mlat, mlon, src=str(tmp_path), strict_time=True)
    assert np.allclose(out, 3.0)
    # default (legacy) behaviour unchanged
    assert np.allclose(rb._ref_clim("xv", [1], mlat, mlon, src=str(tmp_path)), 3.0)


def test_strict_time_needs_half_the_years(tmp_path):
    lat = np.arange(-89.0, 90.0, 2.0)
    lon = np.arange(1.0, 360.0, 2.0)
    data = np.full((4, lat.size, lon.size), 2.0)
    data[1:, 0, 0] = np.nan                    # cell (0,0): 1 of 4 years
    data[2:, 0, 2] = np.nan                    # cell (0,2): 2 of 4 years
    d = xr.Dataset({"xv": (("time", "lat", "lon"), data)},
                   coords={"time": [np.datetime64(f"{y}-01-15")
                                    for y in (1990, 1991, 1992, 1993)],
                           "lat": lat, "lon": lon})
    (tmp_path / "xv").mkdir()
    d.to_netcdf(tmp_path / "xv" / "xv.nc")
    mlat = np.arange(-88.75, 90.0, 2.5)
    mlon = np.arange(1.25, 360.0, 2.5)
    strict = rb._ref_clim("xv", [1], mlat, mlon, src=str(tmp_path),
                          strict_time=True, allow_gaps=True)
    assert np.isnan(strict[0, 0])              # native (-89, 1): too few years
    assert strict[0, 2] == pytest.approx(2.0)  # native (-89, 5): half the years
    assert np.isfinite(strict[1:, :]).all()
    legacy = rb._ref_clim("xv", [1], mlat, mlon, src=str(tmp_path))
    assert np.isfinite(legacy).all()           # legacy fills the hole silently


def _fake_model(monkeypatch, times, units="days since 1979-01-01", cal="noleap"):
    d = xr.Dataset({"rsut": (("time", "lat", "lon"), np.zeros((len(times), 2, 2)))},
                   coords={"time": ("time", np.asarray(times, float),
                                    {"units": units, "calendar": cal}),
                           "lat": [0.0, 1.0], "lon": [0.0, 1.0]})
    monkeypatch.setattr(rb, "_load_model", lambda run, var: d)


def test_model_month_picks_the_labelled_month(monkeypatch):
    _fake_model(monkeypatch, [15.5, 196.5])
    _, x = csa._model_month("r", "rsut", 7)
    assert x.shape == (2, 2)


@pytest.mark.parametrize("times,units,cal", [
    ([15.5], "hours since 1979-01-01", "noleap"),      # wrong unit
    ([15.5], "days since 1979-07-01", "noleap"),       # non-January origin
    ([15.5], "days since 1979-01-01", "gregorian"),    # leap-year calendar
    ([380.5], "days since 1979-01-01", "noleap"),      # second year
    ([-349.5], "days since 1979-01-01", "noleap"),     # previous year
])
def test_model_month_refuses_unscorable_time_axes(monkeypatch, times, units, cal):
    _fake_model(monkeypatch, times, units, cal)
    with pytest.raises(SystemExit):
        csa._model_month("r", "rsut", 1)
