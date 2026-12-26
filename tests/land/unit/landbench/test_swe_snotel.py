"""Unit tests for scripts/data/landbench/swe_snotel.py on four made-up stations."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import swe_snotel as sw  # noqa: E402

LAND = np.array([180 * 1440 + 960, 180 * 1440 + 961])  # 45 N, 120 W and 119.75 W
STATIONS = {"1:OR:SNTL": (45.12, -120.12, 3937.0), "2:OR:SNTL": (44.9, -119.9, 4000.0), "3:OR:SNTL": (45.0, -119.76, 4593.0), "4:OR:SNTL": (45.0, -119.74, 4596.5),  # feet
            "5:OR:SNTL": (45.0, -119.0, 3937.0)}  # its cell is no land
ROWS = [("1:OR:SNTL", "WTEQ", "2000-01-01", 1.0, "V"), ("1:OR:SNTL", "WTEQ", "2000-01-02", 2.0, "K"), ("1:OR:SNTL", "WTEQ", "2000-01-03", 0.0, "E"),
        ("1:OR:SNTL", "SNWD", "2000-01-04", 9.0, "V"), ("1:OR:SNTL", "WTEQ", "2000-01-05", None, "V"), ("2:OR:SNTL", "WTEQ", "2023-12-31", 3.0, "V"),
        ("3:OR:SNTL", "WTEQ", "2000-01-01", 4.0, "V"), ("4:OR:SNTL", "WTEQ", "2000-01-01", 5.0, "V"), ("5:OR:SNTL", "WTEQ", "2000-01-01", 5.0, "V")]


def write(d, rows):
    x = pd.DataFrame([(s, e, 1, t, v, None if v is None else round(25.4 * v, 4), q) for s, e, t, v, q in rows], columns=["station", "element", "ordinal", "date", "value_in", "value_mm", "qc_flag"])
    for i, part in enumerate((x.iloc[:3], x.iloc[3:])):
        part.to_csv(d / f"raw/snotel/snotel_daily_00{i}.csv", index=False)


@pytest.fixture
def root(tmp_path, monkeypatch):
    (tmp_path / "raw/snotel").mkdir(parents=True)
    write(tmp_path, ROWS)
    (tmp_path / "raw/snotel/stations.json").write_text(json.dumps([{"stationTriplet": k, "stationId": k[0], "latitude": a, "longitude": b, "elevation": h} for k, (a, b, h) in STATIONS.items()]))
    xr.Dataset(coords={"lat": ("cell", 90 - 0.25 * (LAND // 1440)), "lon": ("cell", 0.25 * (LAND % 1440)), "cell_index": ("cell", LAND)}, attrs={"grid_shape": [721, 1440]}).to_zarr(
        tmp_path / "raw/era5_land_hourly.zarr", consolidated=False)
    monkeypatch.setattr(sw, "ROOT", str(tmp_path))
    monkeypatch.setattr(sw, "cell_height", lambda: np.full(721 * 1440, 1200.0))
    return tmp_path


def test_build_and_check(root):
    out = root / "w.zarr"
    sw.main(["build", "--store", str(out)])
    g = xr.open_zarr(out, consolidated=False).load()
    assert g.station.values.tolist() == ["1:OR:SNTL", "2:OR:SNTL", "3:OR:SNTL"]  # 1400 m is within 200 m of 1200 m, 1401 m is not
    assert g.cell_index.values.tolist() == [1, 2, 3] and g.land_cell.values[:, 0].tolist() == [LAND[0], LAND[0], LAND[1]]
    assert g.area.values.tolist() == [0.5, 0.5, 1] and g.swe.attrs["units"] == "mm" and np.isnan(zarr.open_group(out)["swe"].fill_value)
    np.testing.assert_allclose(g.swe.values[:5, 0], [25.4, np.nan, 0, np.nan, np.nan], rtol=1e-6)  # no estimate, no snow depth, no empty value
    assert g.swe.values[-1, 1] == pytest.approx(76.2) and np.isfinite(g.swe.values).sum() == 4
    sw.main(["check", "--store", str(out)])
    z = zarr.open_group(out, mode="r+")
    z["swe"][1, 0] = 50.8  # the estimate that was left out
    with pytest.raises(RuntimeError, match="1:OR:SNTL differs"):
        sw.check(out)
    z["swe"][1, 0], z["land_cell"][2, 0] = np.nan, LAND[0]
    with pytest.raises(RuntimeError, match="outside its cell"):
        sw.check(out)


def test_refused_records(root):
    write(root, [*ROWS, ("2:OR:SNTL", "WTEQ", "2023-12-31", 3.5, "V")])
    with pytest.raises(ValueError, match="duplicate"):
        sw.values()
    write(root, [*ROWS, ("2:OR:SNTL", "WTEQ", "2023-12-30", -0.1, "V")])
    with pytest.raises(ValueError, match="negative"):
        sw.values()
