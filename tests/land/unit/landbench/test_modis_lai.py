"""Unit tests for scripts/data/landbench/download/modis_lai.py (synthetic tiles, mocked CMR / HTTP, no network)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import math
import pathlib
import sys

import numpy as np
import pytest
import zarr

_DL = pathlib.Path(__file__).resolve().parents[4] / "scripts/data/landbench/download"
# real MOD15A2H.A2010193.h12v04 grid block (StructMetadata.0)
_H12V04 = ('GROUP=GRID_1\n\t\tXDim=2400\n\t\tYDim=2400\n\t\tUpperLeftPointMtrs=(-6671703.118000,5559752.598333)\n'
           '\t\tLowerRightMtrs=(-5559752.598333,4447802.078667)\n\t\tProjection=GCTP_SNSOID\n'
           '\t\tProjParams=(6371007.181000,0,0,0,0,0,0,0,0,0,0,0,0)\n')


@pytest.fixture(scope="module")
def ml():
    sys.path.insert(0, str(_DL))
    spec = importlib.util.spec_from_file_location("modis_lai", _DL / "modis_lai.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _period_start(first_day, span):
    """Independent: date of the 14-day period (from 2000-01-01) holding first_day + span/2 days."""
    t0 = dt.datetime.fromisoformat(first_day)
    mid = t0 + dt.timedelta(days=span / 2)
    k = (mid - dt.datetime(2000, 1, 1)).total_seconds() // (14 * 86400)
    return k, dt.date(2000, 1, 1) + dt.timedelta(days=14 * k)


@pytest.mark.parametrize("first,span", [("2000-02-18", 8), ("2010-07-12", 8), ("2020-12-26", 6), ("2023-12-27", 5),
                                        ("2019-12-27", 5), ("2004-01-01", 8)])
def test_composite_goes_to_period_holding_its_midpoint(ml, first, span):
    k, start = _period_start(first, span)
    assert ml.period_index(first) == k
    mid = dt.datetime.fromisoformat(first) + dt.timedelta(days=span / 2)
    assert dt.datetime.combine(start, dt.time()) <= mid < dt.datetime.combine(start, dt.time()) + dt.timedelta(14)


def test_time_axis_starts_at_first_composites_period_and_ends_in_2023(ml):
    t = ml.time_axis("2000-02-18")
    assert str(t[0].date()) == "2000-02-19"  # period 2000-02-12..25 holds the first composite (midpoint 02-22)
    assert str(t[-1].date()) == "2023-12-23"  # period 2023-12-16..29 holds 2023-361 (midpoint 12-29 12:00)
    assert ml.period_index("2023-12-27") == (t[-1] - t[0]).days // 14 + ml.period_index("2000-02-18")
    assert str(ml.time_axis("2000-02-24")[0].date()) == "2000-02-19"  # period 02-12..25 still ends after 02-24


def test_era5_cell_ties_north_and_east(ml):
    cell = lambda la, lo: divmod(int(ml.era5_cell(np.array(la), np.array(lo))), 1440)  # noqa: E731
    assert cell(89.875, 0.0) == (0, 0)          # edge between rows 0 and 1 -> north
    assert cell(-89.875, 0.0) == (719, 0)       # edge between rows 719 and 720 -> north
    assert cell(0.0, 0.125) == (360, 1)         # edge between cols 0 and 1 -> east
    assert cell(0.0, -0.125) == (360, 0)        # edge between cols 1439 and 0 -> east (0)
    assert cell(0.0, 179.875) == (360, 720)
    assert cell(10.1, -10.1) == (320, 1400)


def test_tile_cells_real_h12v04_against_scalar_inverse(ml):
    cells = ml.tile_cells(_H12V04)
    assert cells.shape == (2400, 2400) and (cells >= 0).all()
    x0, y0, size, R = -6671703.118, 5559752.598333, (5559752.598333 - 4447802.078667) / 2400, 6371007.181
    for r, c in ((0, 0), (1199, 1717), (2399, 2399), (37, 2000)):
        lat = (y0 - (r + 0.5) * size) / R
        lon = math.degrees((x0 + (c + 0.5) * size) / (R * math.cos(lat)))
        i, j = round((90 - math.degrees(lat)) / 0.25), round(lon / 0.25) % 1440
        assert divmod(int(cells[r, c]), 1440) == (i, j)
    i, _ = np.divmod(cells, 1440)
    assert 160 <= i.min() and i.max() <= 200  # tile spans 50N..40N
    rr, cc = np.meshgrid(np.arange(2400), np.arange(2400), indexing="ij")  # whole tile, independent nearest point
    la = (y0 - (rr + 0.5) * size) / R
    lo = np.degrees((x0 + (cc + 0.5) * size) / (R * np.cos(la)))
    want = np.rint((90 - np.degrees(la)) / 0.25).astype(int) * 1440 + np.rint(lo / 0.25).astype(int) % 1440
    np.testing.assert_array_equal(cells, want)


def test_tile_cells_off_projection_is_minus_one(ml):
    h00v08 = _H12V04.replace("-6671703.118000,5559752.598333", "-20015109.354000,1111950.519667").replace(
        "-5559752.598333,4447802.078667", "-18903158.834333,0.000000")
    cells = ml.tile_cells(h00v08)
    assert cells[0, 0] == -1        # 10 N, west edge: |lon| > 180
    assert cells[-1, -1] >= 0       # equator, east edge: lon ~ -170
    assert (cells == -1).any() and (cells >= 0).any()


def test_tile_cells_rejects_other_grids(ml):
    with pytest.raises(ValueError, match="GCTP_SNSOID"):
        ml.tile_cells(_H12V04.replace("6371007.181000,0", "6370997.000000,0"))
    with pytest.raises(ValueError, match="2400 x 2400"):
        ml.tile_cells(_H12V04.replace("XDim=2400", "XDim=1200"))


def test_qc_rule_bits(ml):
    q = np.array([0b000_00_0_00, 0b001_00_0_00, 0b010_00_0_00, 0b000_01_0_00, 0b000_10_0_00, 0b000_00_1_00,
                  0b000_00_0_01, 0b100_00_0_01], np.uint8)
    np.testing.assert_array_equal(ml.good({"FparLai_QC": q}), [1, 1, 0, 0, 0, 0, 1, 0])


# ---------------------------------------------------------------- synthetic end-to-end run
_IDX = np.array([10, 20, 30])  # ERA5 flat indices of the 3 store cells
_ATTRS = {"Lai_500m": {"scale_factor": 0.1, "add_offset": 0.0, "valid_range": [0, 100], "_FillValue": 255},
          "Fpar_500m": {"scale_factor": 0.01, "add_offset": 0.0, "valid_range": [0, 100], "_FillValue": 255},
          "FparLai_QC": {"valid_range": [0, 254], "_FillValue": 255}}


def _tile(seed):
    """4 x 4 tile: values, QC (every 3rd pixel cloudy), ERA5 cells (row 0 off-projection, col 3 non-land)."""
    v = ((np.arange(16) * 3 + 7 * seed) % 110).astype(np.uint8).reshape(4, 4)  # some > 100 = class codes
    q = np.where(np.arange(16) % 3 == 0, 0b000_01_000, 0).astype(np.uint8).reshape(4, 4)
    cell = np.array([[-1] * 4, [10, 20, 30, 99], [20, 20, 10, 99], [30, 10, 30, 99]])
    return v, q, cell


def _expect(seeds):
    """Independent per-cell mean (floats, half away from zero) and count over all tiles' good pixels."""
    vals = {10: [], 20: [], 30: []}
    for s in seeds:
        v, q, cell = _tile(s)
        for x, qq, c in zip(v.ravel(), q.ravel(), cell.ravel()):
            if c in vals and qq == 0 and x <= 100:
                vals[c].append(int(x))
    m = [int(sum(x) / len(x) + 0.5) if x else 255 for x in vals.values()]
    return m, [len(x) for x in vals.values()]


def _title(day, tile, prod="2024001000000"):
    return f"MOD15A2H.A{dt.date.fromisoformat(day):%Y%j}.{tile}.061.{prod}.hdf"


@pytest.fixture
def syn(ml, tmp_path, monkeypatch):
    st = {"comps": {"2003-07-04": ["h01v01", "h02v01"], "2003-07-12": ["h01v01"], "2003-07-28": ["h01v01"]},
          "fetched": [], "extra": []}
    monkeypatch.setattr(ml, "PERIOD", ("2003-06-04", "2003-08-31"))  # periods start 06-04, 06-18, 07-02, 07-16, 07-30..
    monkeypatch.setattr(ml.ed, "collection_start", lambda c, session=None: "2003-07-04")
    monkeypatch.setattr(ml, "era5_land", lambda p: (_IDX, {"era5_store": "x"}))

    def granules(concept, start, end, session=None, day_of=None):
        out = list(st["extra"])
        for d, tiles in st["comps"].items():
            for t in tiles:
                name = _title(d, t)
                out.append({"title": name, "url": f"https://h/{name}", "id": f"G{d}{t}",
                            "updated": "u", "time_start": d, "time_end": d})
        parsed = [{**g, "day": day_of(g)} for g in out]
        return [g for g in parsed if start <= g["day"] <= end]

    def fetch(url, dest, session, validate=None):
        st["fetched"].append(dest.name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(ml.ed.HDF4_MAGIC + dest.name.encode())
        validate(dest)
        return dest

    def read_tile(path):
        seed = sum(path.name.encode()) % 50
        v, q, cell = _tile(seed)
        st.setdefault("seeds", {})[path.name] = seed
        return {"Lai_500m": (v, dict(_ATTRS["Lai_500m"])), "Fpar_500m": (v // 2, dict(_ATTRS["Fpar_500m"])),
                "FparLai_QC": (q, dict(_ATTRS["FparLai_QC"]))}, cell

    monkeypatch.setattr(ml.ed, "cmr_granules", granules)
    monkeypatch.setattr(ml.ed, "fetch_granule", fetch)
    monkeypatch.setattr(ml, "read_tile", read_tile)
    st["store"] = tmp_path / "lai" / "MOD15A2H.zarr"
    return st


def test_run_period_means_over_all_tiles_absent_period_and_provenance(ml, syn):
    d = ml.run(syn["store"], "2003-07-01", "2003-08-10", session=object())
    # composite midpoints 07-08, 07-16, 08-01 -> periods 07-02..15, 07-16..29, 07-30..08-12 (middle days below)
    t = ml.time_axis("2003-07-04")
    assert [str(x.date()) for x in t] == ["2003-07-09", "2003-07-23", "2003-08-06", "2003-08-20"]
    assert d == {"ok": ["2003-07-09", "2003-07-23", "2003-08-06"], "absent": []}
    g = zarr.open_group(syn["store"])
    prov = syn["store"].with_name("MOD15A2H.zarr.provenance")
    for k, day in enumerate(["2003-07-09", "2003-07-23", "2003-08-06"]):
        p = json.loads((prov / f"{day}.json").read_text())
        names = [_title(c, t) for c in {0: ["2003-07-04"], 1: ["2003-07-12"], 2: ["2003-07-28"]}[k]
                 for t in syn["comps"][c]]
        assert sorted(f["file"] for f in p["files"]) == sorted(names)
        seeds = [sum(n.encode()) % 50 for n in names]
        m, c = _expect(seeds)
        np.testing.assert_array_equal(g["Lai_500m"][k], m)
        np.testing.assert_array_equal(g["Lai_500m_count"][k], c)
        assert g["day_status"][k] == 1
    p = json.loads((prov / "2003-07-09.json").read_text())
    assert p["composites"] == [{"day": "2003-07-04", "n_tiles": 2, "tiles": ["h01v01", "h02v01"]}]
    assert not list(syn["store"].with_name("MOD15A2H.zarr.raw").glob("*.hdf"))  # tiles deleted after commit
    assert g["Lai_500m"].dtype == np.dtype("int16") and g["Lai_500m"].attrs["scale_factor"] == 0.1


def test_two_composites_in_one_period_and_absent_period(ml, syn):
    syn["comps"] = {"2003-07-04": ["h01v01"], "2003-07-10": ["h01v01"]}  # midpoints 07-08, 07-14: both period 07-02
    d = ml.run(syn["store"], "2003-07-01", "2003-07-31", session=object())
    assert d == {"ok": ["2003-07-09"], "absent": ["2003-07-23"]}
    g = zarr.open_group(syn["store"])
    names = [_title(d, "h01v01") for d in syn["comps"]]
    m, c = _expect([sum(n.encode()) % 50 for n in names])  # same seed rule as the fake reader, not what it read
    np.testing.assert_array_equal(g["Lai_500m"][0], m)
    np.testing.assert_array_equal(g["Lai_500m_count"][0], c)
    np.testing.assert_array_equal(g["Lai_500m"][1], [255] * 3)
    np.testing.assert_array_equal(g["Lai_500m_count"][1], [0] * 3)
    assert list(g["day_status"][:2]) == [1, 2]


def test_adjacent_years_assign_boundary_composites_once(ml, syn, monkeypatch):
    syn["comps"] = dict.fromkeys(["2003-12-19", "2003-12-27", "2004-01-01"], ["h01v01"])
    monkeypatch.setattr(ml, "PERIOD", ("2000-01-01", "2004-12-31"))
    monkeypatch.setattr(ml.ed, "collection_start", lambda c: "2003-12-19")
    monkeypatch.setattr(ml.ed, "session", object)
    store = syn["store"]
    prov = store.with_name("MOD15A2H.zarr.provenance")
    names = [_title(d, "h01v01") for d in ("2003-12-27", "2004-01-01")]

    ml.main(["run", "--store", str(store), "--year", "2003"])
    p = json.loads((prov / "2003-12-20.json").read_text())
    assert [f["file"] for f in p["files"]] == [_title("2003-12-19", "h01v01")]
    assert all(name not in syn["fetched"] for name in names)

    ml.main(["run", "--store", str(store), "--year", "2004"])
    p = json.loads((prov / "2004-01-03.json").read_text())
    assert [f["file"] for f in p["files"]] == names
    assert [syn["fetched"].count(name) for name in names] == [1, 1]
    g = zarr.open_group(store)
    assert list(g["day_status"][:]).count(1) == 2
    k = ml.ed.store_times(g).get_loc("2004-01-03")
    assert g["day_status"][k] == 1
    m, c = _expect([sum(n.encode()) % 50 for n in names])
    np.testing.assert_array_equal(g["Lai_500m"][k], m)
    np.testing.assert_array_equal(g["Lai_500m_count"][k], c)


def test_fpar_field_uses_its_own_values(ml, syn):
    syn["comps"] = {"2003-07-04": ["h01v01"]}
    ml.run(syn["store"], "2003-07-01", "2003-07-10", session=object())
    g = zarr.open_group(syn["store"])
    (name, seed), = syn["seeds"].items()
    v, q, cell = _tile(seed)
    want = [int(np.floor(np.mean([x // 2 for x, qq, cc in zip(v.ravel(), q.ravel(), cell.ravel())
                                  if cc == k and qq == 0 and x // 2 <= 100]) + 0.5)) for k in (10, 20, 30)]
    np.testing.assert_array_equal(g["Fpar_500m"][0], want)


def test_resume_skips_ok_period_and_cleans_leftover_tiles(ml, syn):
    syn["comps"] = {"2003-07-04": ["h01v01"]}
    ml.run(syn["store"], "2003-07-01", "2003-07-10", keep_raw=True, session=object())
    raw = syn["store"].with_name("MOD15A2H.zarr.raw")
    assert list(raw.glob("*.hdf"))
    (raw / _title("2003-07-04", "h02v01")).touch()
    n = len(syn["fetched"])
    ml.run(syn["store"], "2003-07-01", "2003-07-10", session=object())
    assert len(syn["fetched"]) == n and not list(raw.glob("*.hdf"))


def test_retry_cleans_tiles_omitted_by_cmr_after_commit(ml, syn, monkeypatch):
    store = syn["store"]
    raw = store.with_name("MOD15A2H.zarr.raw")
    orphan = raw / _title("2003-07-04", "h02v01")

    def fail(*args):
        raise OSError("interrupted before commit")

    with monkeypatch.context() as patch:
        patch.setattr(ml, "write_atomic", fail)
        with pytest.raises(OSError, match="interrupted before commit"):
            ml.run(store, "2003-07-01", "2003-07-10", session=object())
    assert orphan.exists() and zarr.open_group(store)["day_status"][0] == 0
    other_period = raw / _title("2003-07-12", "h01v01")
    other_period.touch()
    syn["comps"]["2003-07-04"].remove("h02v01")

    ml.run(store, "2003-07-01", "2003-07-10", session=object())
    assert zarr.open_group(store)["day_status"][0] == 1
    assert list(raw.glob("*.hdf")) == [other_period]


def test_duplicate_tile_in_a_composite_raises_before_any_write(ml, syn):
    title = _title("2003-07-04", "h01v01", "2024002000000")
    syn["extra"] = [{"title": title, "url": f"https://h/{title}",
                     "id": "Gdup", "updated": "u", "time_start": "2003-07-04", "time_end": "2003-07-04"}]
    with pytest.raises(ValueError, match="two granules for composite 2003-07-04 tile h01v01"):
        ml.run(syn["store"], "2003-07-01", "2003-07-10", session=object())
    assert not syn["store"].exists() and not syn["fetched"]


def test_differing_scale_attr_raises(ml, syn, monkeypatch):
    syn["comps"] = {"2003-07-04": ["h01v01", "h02v01"]}
    real = ml.read_tile

    def odd(path):
        f, c = real(path)
        if "h02v01" in path.name:
            f["Lai_500m"][1]["scale_factor"] = 0.2
        return f, c
    monkeypatch.setattr(ml, "read_tile", odd)
    with pytest.raises(ValueError, match="scale_factor"):
        ml.run(syn["store"], "2003-07-01", "2003-07-10", session=object())
    assert zarr.open_group(syn["store"])["day_status"][0] == 0


@pytest.mark.parametrize("attr", ["_FillValue", "valid_range"])
@pytest.mark.parametrize("existing", [False, True])
def test_missing_required_sds_attr_raises(ml, syn, monkeypatch, attr, existing):
    store = syn["store"]
    field = "FparLai_QC"
    if existing:
        ml.run(store, "2003-07-01", "2003-07-10", session=object())
        g = zarr.open_group(store)
        source_sds = g.attrs["source_sds"]
        source_sds[field][attr] = None  # A legacy store could record the same missing attribute.
        g.attrs["source_sds"] = source_sds
    real = ml.read_tile

    def missing(path):
        fields, cell = real(path)
        del fields[field][1][attr]
        return fields, cell

    monkeypatch.setattr(ml, "read_tile", missing)
    start, end = ("2003-07-21", "2003-07-25") if existing else ("2003-07-01", "2003-07-10")
    with pytest.raises(ValueError, match=rf"{field}.*{attr}"):
        ml.run(store, start, end, session=object())
    if existing:
        assert g["day_status"][1] == 0
    else:
        assert not store.exists()


def test_run_needs_a_year_or_explicit_window(ml):
    with pytest.raises(SystemExit):
        ml.main(["run"])
