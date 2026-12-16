"""Unit tests for scripts/data/landbench/download/earthdata.py (mocked CMR / HTTP, no network)."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest
import requests

_DL = pathlib.Path(__file__).resolve().parents[4] / "scripts/data/landbench/download"


@pytest.fixture(scope="module")
def ed():
    sys.path.insert(0, str(_DL))
    spec = importlib.util.spec_from_file_location("earthdata", _DL / "earthdata.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _entry(i, day, title=None):
    t = title or f"MOD11C1.A{i:07d}.061"
    return {"id": f"G{i}-X", "title": t, "time_start": f"{day}T00:00:00.000Z", "time_end": f"{day}T23:59:59.000Z",
            "updated": "2020-01-01T00:00:00Z", "granule_size": "44.0",
            "links": [{"rel": "http://esipfed.org/ns/fedsearch/1.1/data#", "href": f"https://h/{t}.hdf"},
                      {"rel": "http://esipfed.org/ns/fedsearch/1.1/s3#", "href": f"s3://b/{t}.hdf"}]}


def _cmr(pages, hits, calls):
    """Fake CMR: page k is served for CMR-Search-After token str(k) (no token = page 0); no paging param allowed."""
    def fake(url, params=None, headers_out=None, headers=None, **kw):
        assert "page_num" not in params
        k = int((headers or {}).get("CMR-Search-After", 0))
        calls.append(k)
        headers_out["CMR-Hits"] = str(hits)
        headers_out["CMR-Search-After"] = str(k + 1)
        return {"feed": {"entry": pages[k] if k < len(pages) else []}}
    return fake


def test_cmr_reads_every_page(ed, monkeypatch):
    calls = []
    pages = [[_entry(1, "2003-07-01"), _entry(2, "2003-07-02")], [_entry(3, "2003-07-03")]]
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 3, calls))
    g = ed.cmr_granules("C1", "2003-07-01", "2003-07-03")
    assert calls == [0, 1]
    assert [x["day"] for x in g] == ["2003-07-01", "2003-07-02", "2003-07-03"]
    assert g[0]["url"] == "https://h/MOD11C1.A0000001.061.hdf" and g[0]["size_mb"] == 44.0


def test_cmr_short_of_hits_raises(ed, monkeypatch):
    monkeypatch.setattr(ed, "get_json", _cmr([[_entry(1, "2003-07-01")]], 2, []))
    with pytest.raises(ed.FetchError, match="1 of 2 hits"):
        ed.cmr_granules("C1", "2003-07-01", "2003-07-03")


def test_cmr_repeated_record_of_one_granule_is_not_a_duplicate(ed, monkeypatch):
    e = _entry(1, "2003-07-01")
    monkeypatch.setattr(ed, "get_json", _cmr([[e], [e]], 2, []))
    g = ed.cmr_granules("C1", "2003-07-01", "2003-07-01")
    assert len(ed.by_day(g)) == 1


def test_cmr_day_of_and_range_filter(ed, monkeypatch):
    # MCD43C3: time_start is the start of a 16-day window; the nominal day comes from the title
    pages = [[_entry(1, "2003-06-23", "MCD43C3.A2003182.061"), _entry(2, "2003-07-24", "MCD43C3.A2003213.061")]]
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 2, []))
    import datetime as dt
    day_of = lambda e: dt.datetime.strptime(e["title"].split(".")[1][1:], "%Y%j").strftime("%Y-%m-%d")  # noqa: E731
    g = ed.cmr_granules("C1", "2003-07-01", "2003-07-31", day_of=day_of)
    assert [x["day"] for x in g] == ["2003-07-01"]


def test_two_granules_one_day_raise(ed):
    a, b = _entry(1, "2003-07-01", "A.1"), _entry(2, "2003-07-01", "A.2")
    g = [{"title": x["title"], "id": x["id"], "updated": x["updated"], "day": "2003-07-01"} for x in (a, b)]
    with pytest.raises(ValueError, match=r"A\.1 \(G1-X.*A\.2 \(G2-X"):
        ed.by_day(g)


class _Resp:
    def __init__(self, body, ctype, status=200):
        self.status_code, self._b = status, body
        self.headers = {"content-type": ctype, "content-length": str(len(body))}

    def iter_content(self, n):
        yield self._b

    def close(self):
        pass


class _Sess:
    def __init__(self, resp):
        self.resp = resp

    def get(self, *a, **k):
        if isinstance(self.resp, Exception):
            raise self.resp
        return self.resp


@pytest.mark.parametrize("ctype", ["text/html; charset=utf-8", "application/octet-stream"])
def test_html_login_page_with_200_is_refused(ed, tmp_path, ctype):
    page = b"<!DOCTYPE html><html><body>Earthdata Login</body></html>"
    dest = tmp_path / "g.hdf"
    with pytest.raises(ed.FetchError, match="HTML"):
        ed.fetch_granule("https://h/g.hdf", dest, _Sess(_Resp(page, ctype)), retries=1, sleep=lambda s: None)
    assert not dest.exists() and not (tmp_path / "g.hdf.part").exists()


def test_signed_redirect_url_redacted_from_errors(ed, tmp_path):
    err = requests.ConnectionError("max retries for https://s3/x.hdf?X-Amz-Signature=SECRET123&code=TOKEN9")
    with pytest.raises(ed.FetchError) as ei:
        ed.fetch_granule("https://h/g.hdf", tmp_path / "g.hdf", _Sess(err), retries=1, sleep=lambda s: None)
    msg = str(ei.value)
    assert "SECRET123" not in msg and "TOKEN9" not in msg and "?<redacted>" in msg
    assert ei.value.__cause__ is None and ei.value.__suppress_context__


def test_session_reads_netrc_for_urs_only(ed, tmp_path, monkeypatch):
    nrc = tmp_path / "netrc"
    nrc.write_text("machine urs.earthdata.nasa.gov login someuser password pw-SECRET\n")
    nrc.chmod(0o600)
    monkeypatch.setenv("NETRC", str(nrc))
    s = ed.session()
    assert s.trust_env
    assert requests.utils.get_netrc_auth("https://urs.earthdata.nasa.gov/oauth/authorize") == ("someuser", "pw-SECRET")
    assert requests.utils.get_netrc_auth("https://data.lpdaac.earthdatacloud.nasa.gov/x.hdf") is None


# ----------------------------------------------------------------------------- modis_cmg.py
import json  # noqa: E402
import shutil  # noqa: E402

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402
import xarray as xr  # noqa: E402
import zarr  # noqa: E402


@pytest.fixture(scope="module")
def mc(ed):
    spec = importlib.util.spec_from_file_location("modis_cmg", _DL / "modis_cmg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_qc_masks_bit_patterns(mc):
    lst = mc.PRODUCTS["MOD11C1"]["good"]["LST_Day_CMG"]
    q = np.array([0b00, 0b01, 0b10, 0b11, 0b111101, 0b01000000, 0b10000000, 0b11000001], np.uint8)
    np.testing.assert_array_equal(lst({"QC_Day": q}), [1, 1, 0, 0, 1, 0, 0, 0])  # bits 2-5 ignored
    alb = mc.PRODUCTS["MCD43C3"]["good"]["Albedo_WSA_shortwave"]
    np.testing.assert_array_equal(alb({"Albedo_Quality": np.array([0, 1, 2, 5, 255], np.uint8)}), [1, 1, 0, 0, 0])
    snow = mc.PRODUCTS["MOD10C1"]["good"]["Day_CMG_Snow_Cover"]
    f = {"Snow_Spatial_QA": np.array([0, 1, 2, 252, 0, 1, 0], np.uint8),
         "Day_CMG_Clear_Index": np.array([80, 100, 100, 100, 79, 80, 100], np.uint8),
         "Day_CMG_Snow_Cover": np.array([0, 100, 50, 100, 50, 111, 239], np.uint8)}
    np.testing.assert_array_equal(snow(f), [1, 1, 0, 0, 0, 0, 0])


def test_good_mask_drops_fill_and_out_of_range(mc):
    # LST fill 0 carries QC 0 (= "good" bits): must not be averaged; codes outside valid_range neither
    at = {"_FillValue": 0, "valid_range": [7500, 65535]}
    flds = {"LST_Day_CMG": (np.array([0, 7499, 7500, 15000], np.uint16), at), "QC_Day": (np.zeros(4, np.uint8), {})}
    g = mc.good_mask(flds, "LST_Day_CMG", mc.PRODUCTS["MOD11C1"]["good"]["LST_Day_CMG"])
    np.testing.assert_array_equal(g, [0, 0, 1, 1])
    flds["LST_Day_CMG"] = (flds["LST_Day_CMG"][0], {"_FillValue": 0})  # no valid_range: fill still dropped
    g = mc.good_mask(flds, "LST_Day_CMG", mc.PRODUCTS["MOD11C1"]["good"]["LST_Day_CMG"])
    np.testing.assert_array_equal(g, [0, 1, 1, 1])


def test_pixel_centre_ties_straddling_row_and_dateline(mc):
    m = mc.era5_cell_of_pixel()
    i, j = m // 1440, m % 1440
    # rows: centre of row 2 (89.875) and row 7 (89.625) sit on ERA5 edges -> north cell
    np.testing.assert_array_equal(i[:9, 0], [0, 0, 0, 1, 1, 1, 1, 1, 2])
    assert i[3599, 0] == 720 and i[3598, 0] == 720 and i[3597, 0] == 719  # 3597: -89.875 is a tie -> north
    # cols: dateline (lon 180 = ERA5 col 720 spans 179.875..180.125); col 2 centre -179.875 and col 7197 centre
    # 179.875 are ties -> east; col 3602 centre 0.125 and col 3597 centre -0.125 likewise
    cols = [0, 1, 2, 7196, 7197, 7199, 3596, 3597, 3599, 3600, 3602]
    np.testing.assert_array_equal(j[0, cols], [720, 720, 721, 719, 720, 720, 1439, 0, 0, 0, 1])
    n = np.bincount(m.ravel(), minlength=721 * 1440).reshape(721, 1440)
    assert (n[1:720] == 25).all() and (n[0] == 15).all() and (n[720] == 10).all()


def test_mean_rounds_half_away_from_zero_and_counts(mc):
    groups = [[1, 2], [2, 3], [0, 1], [-1, -2], [-3, -4], [1, 2, 2], [7], [9, 9, 10, 10]]
    v = np.concatenate([np.array(x) for x in groups] + [np.array([5, 6])])
    pos = np.concatenate([np.full(len(x), k) for k, x in enumerate(groups)] + [np.array([8, -1])])
    good = np.ones(len(v), bool)
    good[-2] = False  # cell 8: its only pixel is not good -> fill, count 0; pixel at pos -1 ignored
    mean, cnt = mc.aggregate(v, good, pos.astype(np.int32), 9, -999)
    np.testing.assert_array_equal(mean, [2, 3, 1, -2, -4, 2, 7, 10, -999])
    np.testing.assert_array_equal(cnt, [2, 2, 2, 2, 2, 3, 1, 4, 0])
    assert mean.dtype == np.int16 and cnt.dtype == np.uint16
    with pytest.raises(ValueError, match="int16"):
        mc.aggregate(np.array([40000]), np.array([True]), np.array([0], np.int32), 1, 0)


def test_era5_grid_registration_checked(mc, tmp_path):
    g = zarr.open_group(tmp_path / "e.zarr", mode="w")
    g.attrs["grid_shape"] = [721, 1440]
    idx = np.array([5000, 1441])
    g.create_array("cell_index", data=idx)
    g.create_array("lat", data=90 - 0.25 * (idx // 1440))
    g.create_array("lon", data=0.25 * (idx % 1440))
    got, info = mc.era5_land(tmp_path / "e.zarr")
    np.testing.assert_array_equal(got, idx)  # store order kept
    g["lon"][:] = 0.25 * (idx % 1440) - 180.0
    with pytest.raises(ValueError, match="lat = 90"):
        mc.era5_land(tmp_path / "e.zarr")


def test_title_day(mc):
    assert mc.title_day({"title": "MCD43C3.A2003190.061.2020115203939"}) == "2003-07-09"


# synthetic product on a 4 x 8 grid, NetCDF file read by the same netCDF4 reader (HDF4 cannot be written here)
_IDX = np.array([1441, 1442, 5000])
_POS = np.array([-1 if k % 4 == 3 else k % 3 for k in range(32)], np.int32)  # pixel -> store cell, -1 = not land
_STRUCT = "GROUP=GridStructure\nUpperLeftPointMtrs=(-180000000.000000,90000000.000000)\n" \
          "LowerRightMtrs=(180000000.000000,-90000000.000000)\n"


def _write(path, a, q, scale=0.02):
    with netCDF4.Dataset(path, "w") as d:
        d.set_auto_maskandscale(False)  # write raw codes
        d.setncattr("StructMetadata.0", _STRUCT)
        d.createDimension("y", a.shape[0])
        d.createDimension("x", a.shape[1])
        v = d.createVariable("A", ">u2", ("y", "x"), endian="big", fill_value=0)
        v.set_auto_maskandscale(False)  # write raw codes (new variables default to auto scaling)
        v.setncatts({"scale_factor": scale, "add_offset": 0.0, "units": "K", "valid_range": np.array([1, 60000], "u2")})
        v[:] = a
        w = d.createVariable("Q", "u1", ("y", "x"), fill_value=255)
        w[:] = q
    return path


def _day_arrays(seed):
    a = (np.arange(32) * 7 + 100 * seed).astype("u2").reshape(4, 8)
    a[0, 1] = 0  # fill with good QC: never averaged
    return a, ((np.arange(32) + seed) % 3).astype("u1").reshape(4, 8)


def _expect(a, q):
    """Independent per-cell mean (Python floats, half away from zero) and count; fill 0."""
    m, c = [], []
    for k in range(3):
        x = [int(v) for v, qq, p in zip(a.ravel(), q.ravel(), _POS) if p == k and qq <= 1 and v != 0]
        c.append(len(x))
        m.append(int(sum(x) / len(x) + 0.5) if x else 0)
    return m, c


@pytest.fixture
def syn(mc, ed, tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "NY", 4)
    monkeypatch.setattr(mc, "NX", 8)
    monkeypatch.setattr(mc, "MAGIC", b"\x89HDF")
    monkeypatch.setattr(mc, "PERIOD", ("2003-06-01", "2003-07-31"))
    rule = {"A": lambda f: f["Q"] <= 1}
    monkeypatch.setitem(mc.PRODUCTS, "TST", {"concept": "C9", "read": ["A", "Q"], "good": rule, "note": "test."})
    monkeypatch.setitem(mc.PRODUCTS, "TSTB", {"concept": "C8", "read": ["A", "Q"], "good": rule, "note": "test.",
                                              "biweekly": True})
    st = {"real_pixel_pos": mc.pixel_pos}
    monkeypatch.setattr(mc, "era5_land", lambda p: (_IDX, {"era5_store": "x"}))
    monkeypatch.setattr(mc, "pixel_pos", lambda idx: _POS)
    monkeypatch.setattr(mc.ed, "collection_start", lambda c, session=None: "2003-07-01")
    src = tmp_path / "src"
    src.mkdir()
    st.update({"days": ["2003-07-01", "2003-07-02", "2003-07-04"], "scale": {}, "fetched": [], "make": None})

    def granules(concept, start, end, session=None, day_of=None):
        return [{"title": f"TST.A2003{181 + int(d[-2:]):03d}.061", "url": f"https://h/TST.{d}.hdf", "size_mb": 0.0,
                 "day": d, "id": f"G{d}", "updated": "u", "time_start": d, "time_end": d}
                for d in st["days"] if start <= d <= end]

    def fetch(url, dest, session, validate=None):
        day = url.split("TST.")[1][:10]
        st["fetched"].append(day)
        f = (st["make"] or (lambda p, d: _write(p, *_day_arrays(int(d[-2:])), st["scale"].get(d, 0.02))))(
            src / f"{day}.nc", day)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest)
        validate(dest)
        return dest

    monkeypatch.setattr(mc.ed, "cmr_granules", granules)
    monkeypatch.setattr(mc.ed, "fetch_granule", fetch)
    st["store"] = tmp_path / "TST.zarr"
    return st


def test_store_means_counts_status_and_absent_day(mc, syn):
    d = mc.run("TST", syn["store"], "2003-07-01", "2003-07-04", session=object())
    assert d == {"ok": ["2003-07-01", "2003-07-02", "2003-07-04"], "absent": ["2003-07-03"]}
    g = zarr.open_group(syn["store"])
    np.testing.assert_array_equal(g["day_status"][:4], [1, 1, 2, 1])
    assert g["A"].dtype == np.dtype("int16") and g["A_count"].dtype == np.dtype("uint16")
    assert g["A"].attrs["scale_factor"] == 0.02 and "Q" not in g  # raw QC not stored
    for k, seed in ((0, 1), (1, 2), (3, 4)):
        m, c = _expect(*_day_arrays(seed))
        np.testing.assert_array_equal(g["A"][k], m)
        np.testing.assert_array_equal(g["A_count"][k], c)
    np.testing.assert_array_equal(g["A"][2], [0, 0, 0])  # absent day = fill, count 0, not zero-filled data
    np.testing.assert_array_equal(g["A_count"][2], [0, 0, 0])
    assert (g["day_status"][4:] == 0).all()
    prov = syn["store"].with_name("TST.zarr.provenance")
    assert json.loads((prov / "2003-07-03.json").read_text())["status"] == "absent"
    assert json.loads((prov / "2003-07-01.json").read_text())["granule_id"] == "G2003-07-01"


def test_zero_good_pixels_give_fill_and_zero_count(mc, syn):
    def make(p, d):
        a, _ = _day_arrays(1)
        q = np.full((4, 8), 2, "u1")
        q[0, 0] = 0  # only pixel 0 (cell 0) is good
        return _write(p, a, q)
    syn["make"] = make
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    g = zarr.open_group(syn["store"])
    np.testing.assert_array_equal(g["A"][0], [100, 0, 0])
    np.testing.assert_array_equal(g["A_count"][0], [1, 0, 0])


def test_biweekly_samples_middle_day(mc, syn):
    # periods from PERIOD start 2003-06-01: middle days 06-08, 06-22, 07-06, 07-20; collection starts 07-01
    syn["days"] = ["2003-07-05", "2003-07-06", "2003-07-07", "2003-07-21"]
    d = mc.run("TSTB", syn["store"], "2003-07-01", "2003-07-31", session=object())
    assert d == {"ok": ["2003-07-06"], "absent": ["2003-07-20"]}
    assert set(syn["fetched"]) == {"2003-07-06"}  # init + loop fetch the same granule
    t = xr.open_zarr(syn["store"], consolidated=False).time.values
    assert [str(x)[:10] for x in t] == ["2003-07-06", "2003-07-20"]
    m, _ = _expect(*_day_arrays(6))
    np.testing.assert_array_equal(zarr.open_group(syn["store"])["A"][0], m)


def test_raw_deleted_after_commit_kept_on_failure(mc, syn):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    raw = syn["store"].with_name("TST.zarr.raw")
    assert list(raw.iterdir()) == []
    syn["scale"]["2003-07-02"] = 0.05
    with pytest.raises(ValueError, match="scale_factor"):
        mc.run("TST", syn["store"], "2003-07-02", "2003-07-02", session=object())
    assert [p.name for p in raw.iterdir()] == ["TST.2003-07-02.hdf"]  # not committed -> raw kept, status 0
    assert zarr.open_group(syn["store"])["day_status"][1] == 0


def test_resume_skips_ok_days(mc, syn):
    assert mc.run("TST", syn["store"], "2003-07-01", "2003-07-03", session=object())["absent"] == ["2003-07-03"]
    syn["fetched"].clear()
    syn["days"].append("2003-07-03")  # absent day reappears: status 2 is re-checked, status 1 is skipped
    d = mc.run("TST", syn["store"], "2003-07-01", "2003-07-04", session=object())
    assert syn["fetched"] == ["2003-07-03", "2003-07-04"] and d["ok"] == ["2003-07-03", "2003-07-04"]


def test_differing_scale_attr_raises(mc, syn):
    syn["scale"]["2003-07-02"] = 0.0200001
    with pytest.raises(ValueError, match="A: granule scale_factor"):
        mc.run("TST", syn["store"], "2003-07-01", "2003-07-02", session=object())


def test_duplicate_day_raises_before_any_write(mc, syn, monkeypatch):
    g = mc.ed.cmr_granules
    monkeypatch.setattr(mc.ed, "cmr_granules", lambda *a, **k: g(*a, **k) + [dict(g(*a, **k)[0], id="Gother")])
    with pytest.raises(ValueError, match="two granules for 2003-07-01"):
        mc.run("TST", syn["store"], "2003-07-01", "2003-07-02", session=object())
    assert not syn["store"].exists()


def test_html_or_non_hdf_payload_refused(mc, syn, tmp_path):
    p = tmp_path / "x.hdf"
    p.write_bytes(b"<!DOCTYPE html><html>Earthdata Login</html>")
    with pytest.raises(ValueError, match="not an HDF4"):
        mc._hdf4(p)


def test_missing_field_raises(mc, syn, monkeypatch):
    monkeypatch.setitem(mc.PRODUCTS, "TST", {"concept": "C9", "read": ["A", "Clear_sky_days"],
                                             "good": {"A": lambda f: f["A"] > 0}, "note": ""})
    with pytest.raises(KeyError, match="Clear_sky_days"):
        mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())


def test_parity_real_grid_against_granule(mc, syn, tmp_path, monkeypatch):
    """Full 0.05 deg grid: run (pixel_pos) and parity (independent coordinate selection) must agree."""
    monkeypatch.setattr(mc, "NY", 3600)
    monkeypatch.setattr(mc, "NX", 7200)
    monkeypatch.setattr(mc, "pixel_pos", syn["real_pixel_pos"])
    cells = np.array([1440 + 720, 2 * 1440 + 3, 400 * 1440 + 100])  # dateline row 1, row 2, mid-lat
    monkeypatch.setattr(mc, "era5_land", lambda p: (cells, {"era5_store": "x"}))
    cop = mc.era5_cell_of_pixel()
    rng = np.random.default_rng(3)
    a = rng.integers(7500, 20000, (3600, 7200)).astype("u2")
    q = np.zeros((3600, 7200), "u1")
    q[cop == cells[2]] = 2                      # empty cell
    q[(cop == cells[1]) & (rng.random((3600, 7200)) < 0.4)] = 3  # partial cell
    syn["make"] = lambda p, d: _write(p, a, q)
    mc.run("TST", syn["store"], "2003-07-02", "2003-07-02", keep_raw=True, session=object())
    hdf = tmp_path / "TST.A2003183.061.nc"  # nominal day 2003-07-02
    shutil.copy(syn["store"].with_name("TST.zarr.raw") / "TST.2003-07-02.hdf", hdf)
    rows = mc.parity("TST", syn["store"], hdf)
    got = {r["cell"]: (r["era5_row"] * 1440 + r["era5_col"], r["hdf_count"]) for r in rows}
    assert got["empty"] == (cells[2], 0) and got["full"] == (cells[0], 25) and got["partial"][0] == cells[1]
    assert 0 < got["partial"][1] < 25
    zarr.open_group(syn["store"])["A"][1, 0] += 1
    with pytest.raises(ValueError, match="parity"):
        mc.parity("TST", syn["store"], hdf)


def test_no_credential_in_outputs(mc, syn, tmp_path, monkeypatch, capsys):
    nrc = tmp_path / "netrc"
    nrc.write_text("machine urs.earthdata.nasa.gov login user-XYZ password pw-SECRET-42\n")
    monkeypatch.setenv("NETRC", str(nrc))
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-04", session=mc.ed.session())
    out = capsys.readouterr()
    blobs = [out.out, out.err] + [p.read_bytes().decode("latin-1") for d in tmp_path.iterdir() if d != nrc and d.is_dir()
                                  for p in d.rglob("*") if p.is_file()]
    assert not any(x in b for b in blobs for x in ("pw-SECRET-42", "user-XYZ", "netrc"))
