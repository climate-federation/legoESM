"""Builder of the prescribed-land boundary file: the assembly step, both file kinds."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "build_era5_prescribed_land", _ROOT / "scripts/data/build_era5_prescribed_land.py")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["build_era5_prescribed_land"] = _MOD
_SPEC.loader.exec_module(_MOD)

_LAT = np.array([-45.0, 45.0])
_LON = np.array([0.0, 180.0])


def _fields(n):
    one = np.ones((n, _LAT.size, _LON.size))
    return 280.0 * one, 20.0 * one, 60.0 * one, 0.2 * one


def test_transient_axis_runs_from_december_before_to_january_after():
    t = _MOD.transient_time_axis(1979, 1980)
    assert t.size == 2 * 12 + 2
    np.testing.assert_allclose(t[0], -365.0 + 349.5)          # mid-December 1978
    np.testing.assert_allclose(t[1], 15.5)                    # mid-January 1979
    np.testing.assert_allclose(t[13], 365.0 + 15.5)           # mid-January 1980
    np.testing.assert_allclose(t[-1], 2 * 365.0 + 15.5)       # mid-January 1981
    assert np.all(np.diff(t) > 0)


def test_transient_dataset_is_tagged_dated_and_covers_the_whole_range():
    ds = _MOD.build_dataset(*_fields(26), _LAT, _LON, "1979-1980", transient=True)
    assert ds.attrs["time_axis"] == "transient"
    assert ds["time"].attrs["units"] == "days since 1979-01-01" and ds["time"].attrs["calendar"] == "noleap"
    assert ds["time"].values[0] < 0.0 and ds["time"].values[-1] > 2 * 365.0
    assert ds["hfss"].attrs["positive"] == "up" and ds["hfls"].attrs["positive"] == "up"
    assert set(ds.data_vars) == {"ts", "hfss", "hfls", "albedo"}


def test_climatology_dataset_keeps_its_untagged_twelve_month_axis():
    ds = _MOD.build_dataset(*_fields(12), _LAT, _LON, "1979-1998", transient=False)
    assert "time_axis" not in ds.attrs
    np.testing.assert_array_equal(ds["time"].values, _MOD.NOLEAP_MID_MONTH)
    assert ds["time"].attrs["units"] == "days since 0001-01-01"


def test_record_count_must_match_the_file_kind():
    with pytest.raises(ValueError, match="expected 26 monthly records"):
        _MOD.build_dataset(*_fields(24), _LAT, _LON, "1979-1980", transient=True)
    with pytest.raises(ValueError, match="expected 12 monthly records"):
        _MOD.build_dataset(*_fields(26), _LAT, _LON, "1979-1998", transient=False)


def test_era5_accumulation_is_flipped_to_upward_watts():
    # ERA5 Jan 1979 global mean slhf -6.89e6 J m-2 per day (downward) = +79.7 W m-2 upward
    np.testing.assert_allclose(_MOD.upward_wm2(np.array([-6.89e6])), 79.745, rtol=1e-4)
