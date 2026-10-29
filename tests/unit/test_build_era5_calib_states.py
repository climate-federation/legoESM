"""Direct tests of scripts/data/build_era5_calib_states.py and the hourly
option of scripts/data/prep_levante_era5_ic.py (paths only, no CDO)."""
from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load("build_era5_calib_states", "scripts/data/build_era5_calib_states.py")
P = _load("prep_levante_era5_ic", "scripts/data/prep_levante_era5_ic.py")


def test_snapshot_times_start_plus_prefix_plus_windows():
    t = B.snapshot_times("1979-01-05", 1.0, [1, 6, 24])
    assert t == [dt.datetime(1979, 1, 5, 0), dt.datetime(1979, 1, 5, 2),
                 dt.datetime(1979, 1, 5, 7), dt.datetime(1979, 1, 6, 1)]
    assert B.zarr_path(Path("/x"), "1979-01-05", t[-1]) == Path(
        "/x/1979-01-05/era5_1979010601.zarr")


def test_snapshot_times_refuses_a_fractional_hour():
    with pytest.raises(ValueError, match="whole hour"):
        B.snapshot_times("1979-01-05", 0.0, [0.75])


def test_grib_path_daily_vs_hourly():
    assert P._grib_path(130, 1979, 1, "pl").name == "E5pl00_1D_1979-01_130.grb"
    h = P._grib_path(134, 1979, 7, "sf", day=15)
    assert h.parts[-4:] == ("an", "1H", "134", "E5sf00_1H_1979-07-15_134.grb")


def test_build_refuses_an_out_of_range_hour(tmp_path):
    with pytest.raises(ValueError, match="hour"):
        P.build_era5_ic_zarr(1979, 1, 5, tmp_path / "x.zarr", hour=24)
