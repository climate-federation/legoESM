"""Unit tests for scripts/data/landbench/download/earthdata.py (mocked CMR / HTTP, no network)."""
from __future__ import annotations

import errno
import importlib.util
import io
import pathlib
import subprocess
import sys
from urllib.parse import urlsplit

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


def _cmr(pages, hits, calls, hits_seq=None, token=None):
    """Fake CMR: page k is served for CMR-Search-After token str(k) (no token = page 0); no paging param allowed.
    hits_seq: CMR-Hits per call (else `hits`); token(k): search-after token returned for page k (else str(k + 1))."""
    def fake(url, params=None, headers_out=None, headers=None, **kw):
        assert "page_num" not in params
        k = int((headers or {}).get("CMR-Search-After", 0))
        calls.append(k)
        v = hits_seq.pop(0) if hits_seq else hits
        if v is not None:  # None: header missing
            headers_out["CMR-Hits"] = str(v)
        headers_out["CMR-Search-After"] = token(k) if token else str(k + 1)
        return {"feed": {"entry": pages[k] if k < len(pages) else []}}
    return fake


def test_cmr_changed_hits_restarts_then_completes(ed, monkeypatch):
    calls = []
    pages = [[_entry(1, "2003-07-01")], [_entry(2, "2003-07-02")]]
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 2, calls, hits_seq=[3, 2, 2, 2]))
    g = ed.cmr_granules("C1", "2003-07-01", "2003-07-03")
    assert calls == [0, 1, 0, 1] and [x["day"] for x in g] == ["2003-07-01", "2003-07-02"]


def test_cmr_unstable_hits_or_stalled_token_raise(ed, monkeypatch):
    pages = [[_entry(1, "2003-07-01")], [_entry(2, "2003-07-02")], [_entry(3, "2003-07-03")]]
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 3, [], hits_seq=[3, 4] * 10))
    with pytest.raises(ed.FetchError, match="CMR-Hits changed"):
        ed.cmr_granules("C1", "2003-07-01", "2003-07-03")
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 3, [], token=lambda k: "1"))  # cursor never advances
    with pytest.raises(ed.FetchError, match="repeated CMR-Search-After"):
        ed.cmr_granules("C1", "2003-07-01", "2003-07-03")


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


def test_cmr_duplicate_id_substituting_a_missing_one_raises(ed, monkeypatch):
    e = _entry(1, "2003-07-01")
    calls = []
    monkeypatch.setattr(ed, "get_json", _cmr([[e], [e]], 2, calls))  # distinct tokens, 2 records, 1 unique id
    with pytest.raises(ed.FetchError, match="1 unique granule ids != 2 hits"):
        ed.cmr_granules("C1", "2003-07-01", "2003-07-01")
    assert calls.count(0) == ed.RETRIES  # each attempt restarted the search


def test_cmr_terminal_page_replay_raises(ed, monkeypatch):
    # distinct ids per page; the terminal page (fetched with cursor "1") hands back the same cursor "1", i.e. CMR
    # would replay it. The record count already equals CMR-Hits there, so only the cursor check can catch it.
    calls = []
    pages = [[_entry(1, "2003-07-01")], [_entry(2, "2003-07-02")]]
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 2, calls, token=lambda k: "1"))
    with pytest.raises(ed.FetchError, match="repeated CMR-Search-After"):
        ed.cmr_granules("C1", "2003-07-01", "2003-07-03")
    assert calls.count(0) == ed.RETRIES and calls == [0, 1] * ed.RETRIES  # every search restarted from page 0


@pytest.mark.parametrize("case,match", [("empty_page", "empty page after 1 of 3"), ("no_token", "no CMR-Search-After"),
                                        ("no_hits", "CMR-Hits header None"), ("bad_hits", "CMR-Hits header 'x'")])
def test_cmr_incomplete_search_restarts_then_raises(ed, monkeypatch, case, match):
    pages = [[_entry(1, "2003-07-01")], [_entry(2, "2003-07-02")], [_entry(3, "2003-07-03")]]
    calls = []
    kw = {"empty_page": dict(pages=pages[:1]), "no_token": dict(token=lambda k: ""),
          "no_hits": dict(hits_seq=[None] * 9), "bad_hits": dict(hits_seq=["x"] * 9)}[case]
    monkeypatch.setattr(ed, "get_json", _cmr(kw.pop("pages", pages), 3, calls, **kw))
    with pytest.raises(ed.FetchError, match=f"no complete search in {ed.RETRIES} attempts .*{match}"):
        ed.cmr_granules("C1", "2003-07-01", "2003-07-03")
    assert calls.count(0) == ed.RETRIES


def test_data_link_error_strips_quoted_queries(ed):
    e = _entry(1, "2003-07-01")
    e["links"].append({"rel": ed.DATA_REL, "href": "https://h/x.hdf?a='q r'&sig=\"SECRET\" tail=TOK"})
    with pytest.raises(ed.FetchError) as ei:
        ed._data_url(e)
    assert "https://h/x.hdf" in str(ei.value) and "SECRET" not in str(ei.value) and "TOK" not in str(ei.value)


def test_cmr_day_of_and_range_filter(ed, monkeypatch):
    # MCD43C3: time_start is the start of a 16-day window; the nominal day comes from the title
    pages = [[_entry(1, "2003-06-23", "MCD43C3.A2003182.061"), _entry(2, "2003-07-24", "MCD43C3.A2003213.061")]]
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 2, []))
    import datetime as dt
    day_of = lambda e: dt.datetime.strptime(e["title"].split(".")[1][1:], "%Y%j").strftime("%Y-%m-%d")  # noqa: E731
    g = ed.cmr_granules("C1", "2003-07-01", "2003-07-31", day_of=day_of)
    assert [x["day"] for x in g] == ["2003-07-01"]


def test_two_granules_one_day_raise(ed):
    a, b = _entry(1, "2003-07-01", "M.A2003182.061.2020150024124"), _entry(2, "2003-07-01", "M.A2003182.061.2021001000000")
    g = [{"title": x["title"], "id": x["id"], "updated": x["updated"], "day": "2003-07-01"} for x in (a, b)]
    with pytest.raises(ValueError, match=r"024124 \(G1-X, produced 2020150024124\).*000000 \(G2-X, produced 2021001000000\)"):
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


@pytest.mark.parametrize("statuses, error, delays", [
    ((400, 400, 200), None, [1, 2]),
    ((401, 200), None, [1]),
    ((404,), "HTTP 404", []),
    ((403,) * 5, "HTTP 403 after 5 attempts", [1, 2, 4, 8]),
])
def test_granule_auth_retry_uses_fresh_sessions(ed, tmp_path, monkeypatch, statuses, error, delays):
    url = "https://h/g.hdf?code=SECRET"
    dest = tmp_path / "g.hdf"
    http_statuses = iter(statuses)
    used, created, closed, slept = [], [], [], []

    def fresh_session():
        s = requests.Session()

        def get(*args, **kwargs):
            used.append(s)
            return _Resp(b"granule", "application/octet-stream", next(http_statuses))

        monkeypatch.setattr(s, "get", get)
        monkeypatch.setattr(s, "close", lambda: closed.append(s))
        created.append(s)
        return s

    initial = fresh_session()
    monkeypatch.setattr(ed, "session", fresh_session)
    if error is None:
        assert ed.fetch_granule(url, dest, session=initial, sleep=slept.append) == dest
        assert dest.read_bytes() == b"granule"
    else:
        with pytest.raises(ed.FetchError, match=error) as exc:
            ed.fetch_granule(url, dest, session=initial, sleep=slept.append)
        assert "SECRET" not in str(exc.value) and "?<redacted>" in str(exc.value)

    assert used == created and used[0] is initial
    assert len(set(used)) == len(statuses)
    assert closed == created[1:]
    assert slept == delays


def _home_netrc(tmp_path, monkeypatch, mode=0o600, pw="pw-SECRET"):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    (home / ".netrc").write_text(f"machine urs.earthdata.nasa.gov login user-XYZ password {pw}\n")
    (home / ".netrc").chmod(mode)
    decoy = tmp_path / "decoy_netrc"
    decoy.write_text("machine urs.earthdata.nasa.gov login decoy password DECOY\n")
    decoy.chmod(0o600)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("NETRC", str(decoy))  # must be ignored
    return home


def test_session_auth_from_home_netrc_for_urs_only(ed, tmp_path, monkeypatch):
    _home_netrc(tmp_path, monkeypatch)
    s = ed.session()
    assert not s.trust_env and s.auth is None
    for url, want in (("https://urs.earthdata.nasa.gov/oauth/authorize", True), ("http://urs.earthdata.nasa.gov/x", False),
                      ("https://data.lpdaac.earthdatacloud.nasa.gov/x.hdf", False), ("https://s3.x/y?sig=1", False)):
        prep = requests.Request("GET", url, headers={"Authorization": "stale"}).prepare()
        s.rebuild_auth(prep, None)
        assert ("Authorization" in prep.headers) == want, url
        if want:
            assert prep.headers["Authorization"] == requests.auth._basic_auth_str("user-XYZ", "pw-SECRET")  # not DECOY
    assert not ed.cmr_session().trust_env


@pytest.mark.parametrize("text,err", [
    ("default login user-XYZ password pw-SECRET\n", KeyError),                  # default entry only
    ("machine urs.earthdata.nasa.gov login user-XYZ\n", KeyError),              # empty password
    ("machine urs.earthdata.nasa.gov password pw-SECRET\n", KeyError),          # empty login
    ("machine urs.earthdata.nasa.gov login user-XYZ password pw-SECRET LEAKTOKEN\n", ValueError)])  # parse error
def test_session_needs_explicit_urs_entry_and_hides_parser_text(ed, tmp_path, monkeypatch, text, err):
    home = _home_netrc(tmp_path, monkeypatch)
    (home / ".netrc").write_text(text)
    with pytest.raises(err) as ei:
        ed.session()
    msg = str(ei.value)
    assert not any(x in msg for x in ("LEAKTOKEN", "pw-SECRET", "user-XYZ"))
    assert ei.value.__cause__ is None and (ei.value.__context__ is None or ei.value.__suppress_context__)


def test_session_refuses_netrc_not_0600(ed, tmp_path, monkeypatch):
    _home_netrc(tmp_path, monkeypatch, mode=0o644)
    with pytest.raises(PermissionError, match="0600"):
        ed.session()


def test_url_cleaning(ed):
    u = "https://h/a/MOD11C1.A2003182.061.2020.hdf?X-Amz-Signature=S#f"
    assert ed.clean_url(u) == "https://h/a/MOD11C1.A2003182.061.2020.hdf"
    assert ed.file_name(u) == "MOD11C1.A2003182.061.2020.hdf"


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
    monkeypatch.setattr(mc.ed, "HDF4_MAGIC", b"\x89HDF")
    monkeypatch.setattr(mc, "PERIOD", ("2003-06-01", "2003-07-31"))
    rule = {"A": lambda f: f["Q"] <= 1}
    monkeypatch.setitem(mc.PRODUCTS, "TST", {"concept": "C9", "read": ["A", "Q"], "good": rule, "note": "test."})
    monkeypatch.setitem(mc.PRODUCTS, "TSTB", {"concept": "C8", "read": ["A", "Q"], "good": rule, "note": "test.",
                                              "biweekly": True})
    st = {"real_pixel_pos": mc.pixel_pos, "real_fetch": mc.ed.fetch_granule}
    monkeypatch.setattr(mc, "era5_land", lambda p: (_IDX, {"era5_store": "x"}))
    monkeypatch.setattr(mc, "pixel_pos", lambda idx: _POS)
    monkeypatch.setattr(mc.ed, "collection_start", lambda c, session=None: "2003-07-01")
    src = tmp_path / "src"
    src.mkdir()
    st.update({"days": ["2003-07-01", "2003-07-02", "2003-07-04"], "scale": {}, "fetched": [], "make": None, "query": ""})

    def granules(concept, start, end, session=None, day_of=None):
        return [{"title": f"TST.A2003{181 + int(d[-2:]):03d}.061", "url": f"https://h/TST.{d}.hdf{st['query']}", "size_mb": 0.0,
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
    assert list(raw.iterdir()) == []  # mismatching granule dropped from the raw cache, not reused
    assert zarr.open_group(syn["store"])["day_status"][1] == 0


def test_rewrite_of_absent_day_resets_status_first(mc, syn, monkeypatch):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-03", session=object())
    assert zarr.open_group(syn["store"])["day_status"][2] == 2
    syn["days"].append("2003-07-03")
    seen, orig = [], zarr.Array.__setitem__

    def spy(self, key, value):  # status of the step when its first replacement data write starts
        if self.path in ("A", "A_count") and not seen:
            seen.append(int(zarr.open_group(syn["store"])["day_status"][2]))
        return orig(self, key, value)
    monkeypatch.setattr(zarr.Array, "__setitem__", spy)
    mc.run("TST", syn["store"], "2003-07-03", "2003-07-03", session=object())
    assert seen == [0] and zarr.open_group(syn["store"])["day_status"][2] == 1


def test_resume_deletes_raw_left_after_commit(mc, syn):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-02", keep_raw=True, session=object())
    raw = syn["store"].with_name("TST.zarr.raw")
    assert len(list(raw.iterdir())) == 2
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-02", keep_raw=True, session=object())
    assert len(list(raw.iterdir())) == 2  # keep_raw honoured
    syn["days"].remove("2003-07-02")  # CMR result changed: the committed day's granule is gone
    syn["query"] = "?v=2"
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-02", session=object())
    assert list(raw.iterdir()) == []  # names come from provenance, not the current CMR result


def test_corrupt_granule_evicted_valid_raw_kept_on_store_failure(mc, syn, monkeypatch):
    raw = syn["store"].with_name("TST.zarr.raw")
    syn["make"] = lambda p, d: (p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"junk" * 10), p)[1]  # magic ok, unreadable
    with pytest.raises(OSError):
        mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    assert list(raw.iterdir()) == [] and not syn["store"].exists()
    syn["make"] = None

    def full(*a, **k):
        raise OSError("Disk quota exceeded")
    monkeypatch.setattr(mc, "create_store", full)  # store creation fails: the valid granule stays cached
    with pytest.raises(OSError, match="quota"):
        mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    assert [p.name for p in raw.iterdir()] == ["TST.2003-07-01.hdf"]
    monkeypatch.undo()


def test_valid_raw_kept_when_store_write_fails(mc, syn, monkeypatch):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    orig = zarr.Array.__setitem__

    def full(self, key, value):  # the data array assignment hits the quota
        if self.path == "A":
            raise OSError("Disk quota exceeded")
        return orig(self, key, value)
    monkeypatch.setattr(zarr.Array, "__setitem__", full)
    with pytest.raises(OSError, match="quota"):
        mc.run("TST", syn["store"], "2003-07-02", "2003-07-02", session=object())
    monkeypatch.undo()
    assert [p.name for p in syn["store"].with_name("TST.zarr.raw").iterdir()] == ["TST.2003-07-02.hdf"]
    assert zarr.open_group(syn["store"])["day_status"][1] == 0


@pytest.mark.parametrize("change", ["shape", "dtype", "chunks"])
def test_resume_checks_array_layout(mc, syn, change):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    g = zarr.open_group(syn["store"])
    a = g["A_count"]
    kw = {"shape": a.shape, "chunks": a.chunks, "dtype": a.dtype}
    kw[change] = {"shape": (a.shape[0], a.shape[1] + 1), "dtype": np.dtype("uint32"), "chunks": (2, a.shape[1])}[change]
    g.create_array("A_count", fill_value=0, dimension_names=("time", "cell"), overwrite=True, **kw)
    with pytest.raises(ValueError, match="A_count shape/chunks/dtype"):
        mc.run("TST", syn["store"], "2003-07-02", "2003-07-02", session=object())


def test_resume_time_axis_from_cmr_not_store(mc, syn, monkeypatch):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    monkeypatch.setattr(mc.ed, "collection_start", lambda c, session=None: "2003-07-02")
    with pytest.raises(ValueError, match="time axis"):
        mc.run("TST", syn["store"], "2003-07-02", "2003-07-02", session=object())


def test_resume_validates_store_layout(mc, syn, monkeypatch):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    with pytest.raises(ValueError, match="does not match"):
        mc.run("TSTB", syn["store"], "2003-07-01", "2003-07-31", session=object())  # other product / time axis
    monkeypatch.setattr(mc, "era5_land", lambda p: (_IDX[::-1], {"era5_store": "x"}))
    with pytest.raises(ValueError, match="does not match"):
        mc.run("TST", syn["store"], "2003-07-02", "2003-07-02", session=object())  # other cell order
    assert list(zarr.open_group(syn["store"])["day_status"][:2]) == [1, 0]


def test_run_needs_a_year_or_explicit_window(mc):
    with pytest.raises(SystemExit):
        mc.main(["run", "--product", "MOD11C1"])
    with pytest.raises(SystemExit):
        mc.main(["run", "--product", "MOD11C1", "--start", "2003-01-01"])


def test_sbatch_run_requires_year(tmp_path):
    sb = _DL.parents[3] / "scripts/cluster/landbench/earthdata.sbatch"
    env = {"PATH": "/usr/bin:/bin", "SLURM_SUBMIT_DIR": str(tmp_path), "SRC": "nosuch", "CMD": "run", "EXTRA": ""}
    r = subprocess.run(["bash", str(sb)], env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "YEAR" in r.stderr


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
        mc.ed.check_hdf4(p)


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


class _Transport(requests.adapters.BaseAdapter):
    """Earthdata at the transport: data host -> URS (OAuth, query token) -> signed S3 link -> body (or a reset)."""

    def __init__(self, body, fail=False):
        super().__init__()
        self.body, self.fail, self.seen = body, fail, []

    def send(self, request, **kw):
        host = urlsplit(request.url).hostname
        self.seen.append((host, "Authorization" in request.headers))
        r = requests.Response()
        r.request, r.url, r.headers, body = request, request.url, requests.structures.CaseInsensitiveDict(), b""
        if host == "h":
            r.status_code, r.headers["Location"] = 302, "https://urs.earthdata.nasa.gov/oauth/authorize?state=STATE-SECRET"
        elif host == "urs.earthdata.nasa.gov":
            r.status_code, r.headers["Location"] = 302, "https://s3.x/TST.hdf?X-Amz-Signature=SIG-SECRET"
        elif self.fail:
            raise requests.ConnectionError(f"connection reset for {request.url}")
        else:
            r.status_code, body = 200, self.body
            r.headers.update({"content-type": "application/octet-stream", "content-length": str(len(body))})
        r.raw = io.BytesIO(body)
        return r

    def close(self):
        pass


def test_no_credential_or_signed_url_in_outputs(mc, syn, tmp_path, monkeypatch, capsys):
    home = _home_netrc(tmp_path, monkeypatch, pw="pw-SECRET-42")
    monkeypatch.setattr(mc.ed, "fetch_granule", syn["real_fetch"])
    monkeypatch.setattr(sys.modules["_common"].time, "sleep", lambda s: None)
    syn["query"] = "?token=CMR-SECRET"
    s = mc.ed.session()
    tr = _Transport(_write(tmp_path / "body.nc", *_day_arrays(1)).read_bytes())
    s.mount("https://", tr)
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-03", session=s)
    assert {h for h, auth in tr.seen if auth} == {"urs.earthdata.nasa.gov"} and ("h", False) in tr.seen
    tr.fail = True
    with pytest.raises(mc.ed.FetchError) as ei:
        mc.run("TST", syn["store"], "2003-07-04", "2003-07-04", session=s)
    out = capsys.readouterr()
    files = [p for d in tmp_path.iterdir() if d.is_dir() and d != home for p in d.rglob("*")]
    blobs = [out.out, out.err, str(ei.value), "\n".join(str(p) for p in files)] + \
        [p.read_bytes().decode("latin-1") for p in files if p.is_file()]
    assert "OK TST 2003-07-01" in out.out and "s3.x" in str(ei.value)  # the sentinels did reach the code
    for x in ("pw-SECRET-42", "user-XYZ", "CMR-SECRET", "STATE-SECRET", "SIG-SECRET", "netrc"):
        assert not any(x in b for b in blobs), x


def test_data_url_ignores_met_but_two_data_links_raise(ed):
    e = _entry(1, "2003-07-01", "CER_SYN1deg-Day_Terra-Aqua-NOAA20_Edition4B_401412.20030701")
    e["links"] = [{"rel": ed.DATA_REL, "href": "https://h/d/CER.20030701"},
                  {"rel": ed.DATA_REL, "href": "https://h/d/CER.20030701.met"}]
    assert ed._data_url(e) == "https://h/d/CER.20030701"
    e["links"].append({"rel": ed.DATA_REL, "href": "https://h/d/CER.20030701.nc"})
    with pytest.raises(ed.FetchError, match="2 https data links"):
        ed._data_url(e)


# ----------------------------------------------------------------------------- ceres_syn1deg.py
@pytest.fixture(scope="module")
def ce(ed):
    spec = importlib.util.spec_from_file_location("ceres_syn1deg", _DL / "ceres_syn1deg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _brute_ceres(E, r, c):
    """Degree-interval check: 1 deg cell (r, c) overlaps (positive area) an ERA5 cell set in E."""
    n, s, w = 90 - r, 89 - r, -180 + c
    for i, j in zip(*np.nonzero(E)):
        la, lo = 90 - 0.25 * i, 0.25 * j
        if min(n, la + 0.125, 90) - max(s, la - 0.125, -90) <= 1e-9:
            continue
        if any(min(w + 1, lo + 0.125 + sh) - max(w, lo - 0.125 + sh) > 1e-9 for sh in (-360, 0, 360)):
            return True
    return False


def test_ceres_land_cells_dateline_poles_straddle(ce):
    rc = lambda idx: {divmod(int(k), 360) for k in ce.land_cells(np.array(idx))}  # noqa: E731
    assert rc([720]) == {(0, 0), (0, 359)}                 # North Pole row, lon 180: both sides of the dateline
    assert rc([720 * 1440]) == {(179, 179), (179, 180)}    # South Pole row, lon 0: both sides of Greenwich
    assert rc([4 * 1440 + 4]) == {(0, 180), (0, 181), (1, 180), (1, 181)}  # lat 89 / lon 1 straddle 4 cells
    assert rc([5 * 1440 + 6]) == {(1, 181)}                # interior ERA5 cell: one 1 deg cell
    rng = np.random.default_rng(2)
    E = np.zeros((721, 1440), bool)
    E[rng.integers(0, 721, 30), rng.integers(0, 1440, 30)] = True
    kept = set(ce.land_cells(np.flatnonzero(E.ravel())).tolist())
    for k in list(kept) + rng.integers(0, 180 * 360, 200).tolist():
        assert (k in kept) == _brute_ceres(E, *divmod(int(k), 360)), divmod(int(k), 360)


_CMD = ("GROUP = RANGEDATETIME\n OBJECT = RANGEBEGINNINGTIME\n NUM_VAL = 1\n VALUE = \"{bt}\"\n END_OBJECT\n"
        " OBJECT = RANGEENDINGTIME\n NUM_VAL = 1\n VALUE = \"23:59:59.999999\"\n END_OBJECT\n"
        " OBJECT = RANGEBEGINNINGDATE\n NUM_VAL = 1\n VALUE = \"{day}\"\n END_OBJECT\n"
        " OBJECT = RANGEENDINGDATE\n NUM_VAL = 1\n VALUE = \"{day}\"\n END_OBJECT\nEND_GROUP\n")


def _ceres_file(path, seed=1, comment="1 = TOA (30 km), 2 = 70mb, 3 = 200mb, 4 = 500mb, 5 = 850mb, 6 = Surface",
                levels=(1, 2, 3, 4, 5, 6), fill_corner=True, day="2003-07-01", bt="00:00:00.000000", dtype=">f4"):
    with netCDF4.Dataset(path, "w") as d:
        d.set_auto_maskandscale(False)
        d.setncattr("coremetadata", _CMD.format(day=day, bt=bt))
        for n, k in (("level", 6), ("latitude", 180), ("longitude", 360)):
            d.createDimension(n, k)
        lv = d.createVariable("level", "i4", ("level",))
        lv.comment = comment
        lv[:] = np.array(levels, "i4")
        d.createVariable("latitude", "f4", ("latitude",))[:] = 89.5 - np.arange(180)
        d.createVariable("longitude", "f4", ("longitude",))[:] = -179.5 + np.arange(360)
        for q, f in enumerate(_CE_FIELDS):
            v = d.createVariable(f, dtype if q == 7 else ">f4", ("level", "latitude", "longitude"), endian="big",
                                 fill_value=np.dtype(dtype if q == 7 else ">f4").type(3.4028235e38))
            v.set_auto_maskandscale(False)
            v.setncatts({"units": "W m-2", "valid_range": np.array([0, 1500], "f4")})
            a = (np.arange(6)[:, None, None] * 1000 + np.arange(180)[None, :, None] + np.arange(360) / 1000
                 + q + seed * 0.25).astype("f4")
            if fill_corner:
                a[:, 0, 0] = np.float32(3.4028235e38)
            v[:] = a
    return path


_CE_FIELDS = [f"adj_{s}_{b}_{d}" for s in ("all", "clr") for b in ("sw", "lw") for d in ("up", "dn")]


def test_ceres_surface_level_found_by_label(ce, tmp_path):
    p = _ceres_file(tmp_path / "a.nc", comment="1 = Surface, 2 = 850mb, 3 = 500mb, 4 = 200mb, 5 = 70mb, 6 = TOA")
    f = ce.read_fields(p)
    assert f["adj_all_sw_up"][0][5, 7] == np.float32(0 * 1000 + 5 + 7 / 1000 + 0.25)  # level 1 -> position 0
    p = _ceres_file(tmp_path / "b.nc", levels=(6, 5, 4, 3, 2, 1))  # label 6 = Surface sits at position 0
    assert ce.read_fields(p)["adj_clr_lw_dn"][0][5, 7] == np.float32(5 + 7 / 1000 + 7 + 0.25)
    p = _ceres_file(tmp_path / "c.nc", comment="1 = TOA, 2 = 70mb, 3 = 200mb, 4 = 500mb, 5 = 850mb, 6 = Sfc")
    with pytest.raises(ValueError, match="no unique Surface"):
        ce.read_fields(p)


_CE_ERA5 = np.array([720, 4 * 1440 + 4, 5 * 1440 + 6, 720 * 1440])  # dateline/pole, straddle, interior, S pole


@pytest.fixture
def cesyn(ce, tmp_path, monkeypatch):
    monkeypatch.setattr(ce.ed, "HDF4_MAGIC", b"\x89HDF")
    monkeypatch.setattr(ce, "PERIOD", ("2003-06-01", "2003-07-31"))
    monkeypatch.setattr(ce, "era5_land", lambda p: (_CE_ERA5, {"era5_store": "x"}))
    monkeypatch.setattr(ce.ed, "collection_start", lambda c: "2003-07-01")
    st = {"days": ["2003-07-01", "2003-07-02", "2003-07-04"], "fetched": [], "src": tmp_path / "src", "cov": {}}
    st["src"].mkdir()

    def granules(concept, start, end, session=None, day_of=None):
        return [{"title": f"CER.{d}", "url": f"https://h/CER.{d}", "size_mb": 0.0, "day": d, "id": f"G{d}",
                 "updated": "u", "time_start": d, "time_end": d} for d in st["days"] if start <= d <= end]

    def fetch(url, dest, session, validate=None):
        day = url.rsplit("CER.", 1)[1]
        st["fetched"].append(day)
        f = _ceres_file(st["src"] / f"{day}.nc", seed=int(day[-2:]), day=st["cov"].get(day, day))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest)
        validate(dest)
        return dest
    monkeypatch.setattr(ce.ed, "cmr_granules", granules)
    monkeypatch.setattr(ce.ed, "fetch_granule", fetch)
    st["store"] = tmp_path / "ceres.zarr"
    return st


def test_ceres_values_absent_day_and_resume(ce, cesyn):
    d = ce.run(cesyn["store"], "2003-07-01", "2003-07-04", session=object())
    assert d == {"ok": ["2003-07-01", "2003-07-02", "2003-07-04"], "absent": ["2003-07-03"]}
    g = zarr.open_group(cesyn["store"])
    cells = g["cell_index"][:]
    np.testing.assert_array_equal(cells, ce.land_cells(_CE_ERA5))
    assert 0 in cells and g["adj_all_sw_up"].dtype == np.float32
    np.testing.assert_array_equal(g["day_status"][:4], [1, 1, 2, 1])
    src = netCDF4.Dataset(_ceres_file(cesyn["src"] / "ref.nc", seed=2))
    for f in _CE_FIELDS:  # values as served at the Surface level (position 5), incl. the unmasked fill at cell 0
        np.testing.assert_array_equal(g[f][1], np.asarray(src[f][5]).ravel()[cells])
    src.close()
    assert g["adj_all_sw_up"][1, 0] == np.float32(3.4028235e38) and g["adj_all_sw_up"].attrs["units"] == "W m-2"
    src = netCDF4.Dataset(cesyn["src"] / "ref.nc")
    for f in _CE_FIELDS:  # fill and valid_range attrs copied verbatim
        for a in ("_FillValue", "valid_range"):
            assert g[f].attrs[a] == np.asarray(src[f].getncattr(a)).tolist(), (f, a)
    src.close()
    assert (g["adj_clr_lw_dn"][2] == np.float32(3.4028235e38)).all()  # absent day = fill
    cesyn["fetched"].clear()
    assert ce.run(cesyn["store"], "2003-07-01", "2003-07-04", session=object())["ok"] == []
    assert cesyn["fetched"] == []  # resume: status 1 days skipped, still-absent day re-checked only


def test_ceres_parity(ce, cesyn):
    ce.run(cesyn["store"], "2003-07-02", "2003-07-02", keep_raw=True, session=object())
    hdf = cesyn["store"].with_name("ceres.zarr.raw") / "CER.2003-07-02"
    rows = ce.parity(cesyn["store"], hdf, "2003-07-02")
    lc = ce.land_cells(_CE_ERA5)
    assert len(rows) == 3 * 8 and {r["cell"] for r in rows} == {int(lc[0]), int(lc[len(lc) // 2]), int(lc[-1])}
    zarr.open_group(cesyn["store"])["adj_clr_sw_dn"][1, -1] += 1
    with pytest.raises(ValueError, match="parity"):
        ce.parity(cesyn["store"], hdf, "2003-07-02")


def test_ceres_granule_must_cover_the_target_day(ce, cesyn):
    ce.run(cesyn["store"], "2003-07-01", "2003-07-01", session=object())
    cesyn["cov"]["2003-07-02"] = "2003-07-03"  # CMR says 07-02, the file covers 07-03
    with pytest.raises(ValueError, match="not the UTC day 2003-07-02"):
        ce.run(cesyn["store"], "2003-07-02", "2003-07-02", session=object())
    assert list(cesyn["store"].with_name("ceres.zarr.raw").iterdir()) == []  # evicted
    assert zarr.open_group(cesyn["store"])["day_status"][1] == 0
    p = _ceres_file(cesyn["src"] / "late.nc", day="2003-07-02", bt="03:00:00.000000")  # partial day
    with pytest.raises(ValueError, match="not the UTC day"):
        ce.read_fields(p, "2003-07-02")


@pytest.mark.parametrize("bt,et,ok", [("00:00:00.500000", "23:59:59.999999", False),
                                      ("00:00:00.000000", "23:59:59junk", False),
                                      ("00:00:00.000000", "23:59:59.", False), ("00:00:00.", "23:59:59.9", False),
                                      ("00:00:00", "23:59:59.\u0669\u0669", False),  # Arabic-Indic digits
                                      ("00:00:00", "23:59:59.25", True), ("00:00:00.000000", "23:59:59", True)])
def test_ceres_coverage_times_strict(ce, tmp_path, bt, et, ok):
    p = _ceres_file(tmp_path / "c.nc", day="2003-07-02", bt=bt)
    with netCDF4.Dataset(p, "a") as d:
        d.setncattr("coremetadata", d.getncattr("coremetadata").replace("23:59:59.999999", et))
    if ok:
        assert len(ce.read_fields(p, "2003-07-02")) == 8
    else:
        with pytest.raises(ValueError, match="not the UTC day"):
            ce.read_fields(p, "2003-07-02")


def test_ceres_wrong_day_first_granule_publishes_nothing(ce, cesyn):
    cesyn["cov"]["2003-07-01"] = "2003-06-30"
    with pytest.raises(ValueError, match="not the UTC day 2003-07-01"):
        ce.run(cesyn["store"], "2003-07-01", "2003-07-01", session=object())
    assert not cesyn["store"].exists() and list(cesyn["store"].with_name("ceres.zarr.raw").iterdir()) == []


def test_publish_cleans_temp_on_construction_failure(ed, tmp_path, monkeypatch):
    coords = {"lat": np.array([1.0]), "lon": np.array([2.0]), "cell_index": np.array([3])}

    real, seen = zarr.Group.create_array, []

    def boom(self, name, *a, **k):  # fail at publish_store's own data array, after the xarray template is written
        seen.append(name)
        if name == "x":
            raise RuntimeError("injected")
        return real(self, name, *a, **k)
    monkeypatch.setattr(zarr.Group, "create_array", boom)
    with pytest.raises(RuntimeError, match="injected"):
        ed.publish_store(tmp_path / "s.zarr", ["2003-07-01"], coords, {}, {"x": ("f4", 0.0, {})})
    assert seen[-1] == "x" and list(tmp_path.iterdir()) == []


def test_publish_construction_oserror_reraises_even_if_dest_exists(ed, tmp_path, monkeypatch):
    coords = {"lat": np.array([1.0]), "lon": np.array([2.0]), "cell_index": np.array([3])}
    real = zarr.Group.create_array

    def quota(self, name, *a, **k):  # a competitor publishes meanwhile, then our construction hits the quota
        if name == "x":
            (tmp_path / "s.zarr").mkdir(exist_ok=True)
            raise OSError(122, "Disk quota exceeded")
        return real(self, name, *a, **k)
    monkeypatch.setattr(zarr.Group, "create_array", quota)
    with pytest.raises(OSError, match="quota"):
        ed.publish_store(tmp_path / "s.zarr", ["2003-07-01"], coords, {}, {"x": ("f4", 0.0, {})})
    assert [p.name for p in tmp_path.iterdir()] == ["s.zarr"]  # temp removed

    for code in (errno.ENOTEMPTY, errno.EEXIST):  # collision errnos from construction are not a competitor either
        def collide(self, name, *a, code=code, **k):
            if name == "x":
                raise OSError(code, "collision during construction")
            return real(self, name, *a, **k)
        monkeypatch.setattr(zarr.Group, "create_array", collide)
        with pytest.raises(OSError, match="collision during construction"):
            ed.publish_store(tmp_path / "s.zarr", ["2003-07-01"], coords, {}, {"x": ("f4", 0.0, {})})
        assert [p.name for p in tmp_path.iterdir()] == ["s.zarr"]  # temp removed


def test_ceres_requires_float32(ce, tmp_path):
    with pytest.raises(ValueError, match="adj_clr_lw_dn dtype .*f8 is not float32"):
        ce.read_fields(_ceres_file(tmp_path / "f8.nc", dtype=">f8"))


@pytest.mark.parametrize("coord", ["lat", "lon"])
def test_ceres_resume_checks_cell_coordinates(ce, cesyn, coord):
    ce.run(cesyn["store"], "2003-07-01", "2003-07-01", session=object())
    g = zarr.open_group(cesyn["store"])
    g[coord][0] = g[coord][0] + 0.5
    with pytest.raises(ValueError, match="does not match"):
        ce.run(cesyn["store"], "2003-07-02", "2003-07-02", session=object())


@pytest.mark.parametrize("coord", ["lat", "lon"])
def test_modis_resume_checks_cell_coordinates(mc, syn, coord):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())
    g = zarr.open_group(syn["store"])
    g[coord][0] = g[coord][0] + 0.25
    with pytest.raises(ValueError, match="does not match"):
        mc.run("TST", syn["store"], "2003-07-02", "2003-07-02", session=object())


def test_publish_reraises_unless_destination_exists(ed, tmp_path, monkeypatch):
    times = ["2003-07-01"]
    coords = {"lat": np.array([1.0]), "lon": np.array([2.0]), "cell_index": np.array([3])}
    real = ed.os.rename

    def fail(a, b):
        raise OSError(122, "Disk quota exceeded")
    monkeypatch.setattr(ed.os, "rename", fail)
    with pytest.raises(OSError, match="quota"):
        ed.publish_store(tmp_path / "s.zarr", times, coords, {}, {"x": ("f4", 0.0, {})})
    assert list(tmp_path.iterdir()) == []  # temp dir removed, nothing published

    def race(a, b):  # another job published first
        (tmp_path / "s.zarr").mkdir()
        raise OSError(errno.ENOTEMPTY, "Directory not empty")
    monkeypatch.setattr(ed.os, "rename", race)
    assert ed.publish_store(tmp_path / "s.zarr", times, coords, {}, {"x": ("f4", 0.0, {})}) is False

    def io_err(a, b):  # dest exists, but the rename failed for another reason: not a competitor
        raise OSError(errno.EIO, "Input/output error")
    monkeypatch.setattr(ed.os, "rename", io_err)
    with pytest.raises(OSError, match="Input/output"):
        ed.publish_store(tmp_path / "s.zarr", times, coords, {}, {"x": ("f4", 0.0, {})})
    assert [p.name for p in tmp_path.iterdir()] == ["s.zarr"]
    monkeypatch.setattr(ed.os, "rename", real)
    with pytest.raises(Exception):
        ed.validate_store(tmp_path / "none.zarr", times, coords, {}, {})
    assert not (tmp_path / "none.zarr").exists()  # r+: never created by validation


def test_duplicate_day_without_title_timestamp_reports_cmr_update(ed):
    g = [{"title": "CER_SYN1deg-Day_Terra-Aqua-NOAA20_Edition4B_401412.20030701", "id": f"G{i}",
          "updated": f"2025-06-1{i}T00:00:00Z", "day": "2003-07-01"} for i in (1, 2)]
    with pytest.raises(ValueError, match=r"G1, cmr updated 2025-06-11T00:00:00Z\).*G2, cmr updated 2025-06-12"):
        ed.by_day(g)
