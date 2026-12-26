"""Unit tests for scripts/data/landbench/soil_moisture_stations.py on made-up station files."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import soil_moisture_stations as sm  # noqa: E402

LAND = np.array([180 * 1440 + 960, 200 * 1440 + 1040])  # 45 N 120 W; 40 N 100 W
SCAN = {"7:OR:SCAN": (45.1, -119.9), "8:NE:SCAN": (40.0, -100.0), "9:PR:SCAN": (18.0, -66.0)}  # the last one in no land cell of the test
A, B, C = SCAN
# station, ordinal, depth, date, per cent, flag
MOIST = [(A, 1, -2, "2000-01-01", 20.0, "V"), (A, 1, -2, "2000-01-02", 21.0, "V"), (A, 1, -2, "2000-01-03", 22.0, "E"), (A, 1, -2, "2000-01-04", 23.0, "K"), (A, 1, -2, "2000-01-05", 0.0, "V"),
         (A, 1, -2, "2000-01-06", 60.0, "V"), (A, 1, -2, "2000-01-07", 60.1, "V"), (A, 1, -2, "2000-01-08", None, "V"), (A, 1, -2, "2000-01-09", 24.0, "V"), (A, 1, -2, "2000-01-10", 25.0, "V"),
         (A, 2, -2, "2000-01-01", 50.0, "V"), (A, 1, -4, "2000-01-01", 51.0, "V"), (B, 1, -2, "2023-12-31", 30.0, "V"), (C, 1, -2, "2000-01-01", 31.0, "V")]
# station, ordinal, date, degF, flag; no value on 2000-01-09, a doubtful one on 2000-01-10
WARM = [(A, 1, f"2000-01-0{i}", f, "V") for i, f in ((1, 33), (2, 32), (3, 40), (4, 40), (5, 40), (6, 40), (7, 40), (8, 40))] + [(A, 1, "2000-01-10", 40, "K"), (A, 2, "2000-01-02", 70, "V"), (B, 1, "2023-12-31", 50, "V"), (C, 1, "2000-01-01", 80, "V")]
STEP = 97  # number of a USCRN station


def crnd(date, moist, temp, number=f"{STEP:05d}", lon=-99.95):
    return " ".join(map(str, [number, date, 2.4, lon, 40.05, *[1.0] * 13, moist, *[-99.0] * 4, temp, *[-9999.0] * 4]))


@pytest.fixture
def root(tmp_path, monkeypatch):
    for k in ("scan", "scan_soil_temperature", "uscrn/2000", "uscrn/2010"):
        (tmp_path / "raw" / k).mkdir(parents=True)
    x = pd.DataFrame(MOIST, columns=["station", "ordinal", "height_depth", "date", "value_pct", "qc_flag"]).assign(element="SMS")
    x[:5].to_csv(tmp_path / "raw/scan/scan_daily_000.csv", index=False), x[5:].to_csv(tmp_path / "raw/scan/scan_daily_001.csv", index=False)
    pd.DataFrame(WARM, columns=["station", "ordinal", "date", "value_degF", "qc_flag"]).to_csv(tmp_path / "raw/scan_soil_temperature/scan_soil_temperature_000.csv", index=False)
    (tmp_path / "raw/scan/stations.json").write_text(json.dumps([{"stationTriplet": k, "stationId": k[0], "latitude": a, "longitude": b} for k, (a, b) in reversed(SCAN.items())]))
    (tmp_path / "raw/uscrn/2000/CRND0103-2000-NC_A.txt").write_text(crnd(20001115, -99.0, -9999.0, "NaN") + "\n")
    (tmp_path / "raw/uscrn/2010/CRND0103-2010-NE_B.txt").write_text("\n".join([crnd(20100101, 0.3, 0.1), crnd(20100102, 0.31, 0.0), crnd(20100103, 0.32, -9999.0), crnd(20100104, -99.0, 5.0)]) + "\n")
    xr.Dataset(coords={"lat": ("cell", 90 - 0.25 * (LAND // 1440)), "lon": ("cell", 0.25 * (LAND % 1440)), "cell_index": ("cell", LAND)}, attrs={"grid_shape": [721, 1440]}).to_zarr(
        tmp_path / "raw/era5_land_hourly.zarr", consolidated=False)
    monkeypatch.setattr(sm, "ROOT", str(tmp_path))
    return tmp_path


def test_build_and_check(root):
    out = root / "w.zarr"
    sm.main(["build", "--store", str(out)])
    g = xr.open_zarr(out, consolidated=False).load()
    assert g.station.values.tolist() == [A, B, f"USCRN:{STEP}"] and g.cell_index.values.tolist() == [7, 8, STEP] and g.sm.attrs["units"] == "m3 m-3"
    assert g.land_cell.values[:, 0].tolist() == [LAND[0], LAND[1], LAND[1]] and np.isnan(zarr.open_group(out)["sm"].fill_value)
    have = {(str(g.station.values[j]), str(g.time.values[i])[:10]): round(float(g.sm.values[i, j]), 6) for i, j in np.argwhere(np.isfinite(g.sm.values))}
    # out: 32 F, an estimate, a zero, above 60 %, empty, no soil temperature, a doubtful soil temperature; second sensor and 4 inches; 0 C and no temperature at USCRN
    assert have == {(A, "2000-01-01"): 0.2, (A, "2000-01-03"): 0.22, (A, "2000-01-06"): 0.6, (B, "2023-12-31"): 0.3, (f"USCRN:{STEP}", "2010-01-01"): 0.3}
    sm.main(["check", "--store", str(out)])
    z = zarr.open_group(out, mode="r+")
    for i, j, name in ((1, 0, A), (3653, 2, f"USCRN:{STEP}")):
        old = z["sm"][i, j]
        z["sm"][i, j] = 0.21  # a frozen day of SCAN; a day of USCRN
        with pytest.raises(RuntimeError, match=f"{name} differs"):
            sm.check(out)
        z["sm"][i, j] = old
    sm.check(out)
    z["land_cell"][1, 0] = LAND[0]
    with pytest.raises(RuntimeError, match="outside its cell"):
        sm.check(out)


def test_numbers_must_differ(root):
    f = root / "raw/uscrn/2010/CRND0103-2010-NE_B.txt"
    f.write_text(f.read_text() + crnd(20100105, 0.3, 5.0, 7) + "\n")
    with pytest.raises(ValueError, match="one number"):
        sm.main(["build", "--store", str(root / "w.zarr")])


def test_a_station_that_moved_is_refused(root):
    (root / "raw/uscrn/2000/CRND0103-2000-NE_B.txt").write_text(crnd(20000101, 0.3, 5.0, lon=-99.7) + "\n")
    with pytest.raises(ValueError, match="several places"):
        sm.values()


def test_fetch(root, monkeypatch, capsys):
    asked = []

    def served(url, params, unit="degF"):
        asked.append(params["stationTriplets"].split(","))
        k = {"elementCode": "STO", "ordinal": 1, "heightDepth": -2, "storedUnitCode": unit}
        return [{"stationTriplet": s, "data": [{"stationElement": k, "values": [{"date": "2000-01-01", "value": 41, "qcFlag": "V"}, {"date": "2000-01-02", "qcFlag": "M"}]}]} for s in asked[-1][:-1]] + [{"stationTriplet": asked[-1][-1]}]
    monkeypatch.setattr(sm, "get_json", served)
    monkeypatch.setattr(sm.awdb, "BATCH", 2)
    out = root / "f"
    sm.fetch(out)
    assert asked == [[C, B], [A]] and (out / "scan_soil_temperature_000.csv").read_text().splitlines() == ["station,ordinal,date,value_degF,qc_flag", f"{C},1,2000-01-01,41,V", f"{C},1,2000-01-02,,M"]
    m = json.loads((out / "manifest.json").read_text())
    assert m["source_unit"] == "degF" and len(m["files"]) == 2
    sm.fetch(out)
    assert len(asked) == 2  # finished files are not asked for again
    monkeypatch.setattr(sm, "get_json", lambda u, p: served(u, p, "degC"))
    with pytest.raises(ValueError, match="degF"):
        sm.fetch(root / "g")
