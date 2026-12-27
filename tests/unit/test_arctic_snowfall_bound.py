"""arctic_snowfall_bound snow budget: trapezoid window and residual arithmetic.

A pack that only gains its snowfall must close with zero residual; a known
sink must come back as a residual of exactly minus that sink.
"""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

_D = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate" / "amip_bias"


@pytest.fixture
def asb():
    sys.path.insert(0, str(_D))
    spec = importlib.util.spec_from_file_location("arctic_snowfall_bound", _D / "arctic_snowfall_bound.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trapezoid_half_weights_end_days(asb):
    assert asb.trapezoid_window(np.array([2.0, 1.0, 1.0, 4.0])) == pytest.approx(5.0)


def test_budget_closes_without_sinks(asb):
    f = np.array([1.0, 3.0, 2.0, 0.5])
    # daily-mean SWE that gains exactly the snowfall between day centres
    swe = 50.0 + np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]))])
    s0, s1, d, fall, res = asb.snow_budget(swe, f)
    assert (s0, d) == pytest.approx((50.0, fall))
    assert res == pytest.approx(0.0, abs=1e-12)


def test_budget_returns_minus_sink(asb):
    f = np.full(5, 2.0)
    swe = 10.0 + np.arange(5) * (2.0 - 0.3)      # 0.3 /day melt
    assert asb.snow_budget(swe, f)[4] == pytest.approx(-1.2)


def test_one_day_window_refused(asb):
    with pytest.raises(SystemExit):
        asb.snow_budget(np.array([10.0]), np.array([2.0]))


def _day_table(t0, lat):
    import xarray as xr
    t = xr.DataArray(np.arange(t0, t0 + 3.0), dims="time", attrs={"units": "days since 1979-01-01"})
    return xr.Dataset(coords={"time": t, "lat": lat, "lon": np.array([0.0, 180.0])})


def test_axes_check_accepts_match_refuses_shift(asb):
    lat = np.array([65.0, 75.0])
    ref = _day_table(0.5, lat)
    dates = asb.dates_of(ref)
    asb.require_same_axes(_day_table(0.5, lat), dates, lat, np.array([0.0, 180.0]), "ok")
    with pytest.raises(SystemExit):
        asb.require_same_axes(_day_table(1.5, lat), dates, lat, np.array([0.0, 180.0]), "shifted")
    with pytest.raises(SystemExit):
        asb.require_same_axes(_day_table(0.5, lat[::-1]), dates, lat, np.array([0.0, 180.0]), "flipped")
