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
import zarr  # noqa: E402


@pytest.fixture(scope="module")
def mc(ed):
    spec = importlib.util.spec_from_file_location("modis_cmg", _DL / "modis_cmg.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _brute_kept(E, r, c):
    """Independent degree-interval check: MODIS cell (r, c) overlaps (positive area) an ERA5 land cell."""
    n, s = 90 - 0.05 * r, 90 - 0.05 * (r + 1)
    w = -180 + 0.05 * c
    for i in range(721):
        lat = 90 - 0.25 * i
        if min(n, lat + 0.125, 90) - max(s, lat - 0.125, -90) <= 1e-9:
            continue
        for j in np.flatnonzero(E[i]):
            lon = 0.25 * j
            for sh in (-360, 0, 360):
                if min(w + 0.05, lon + 0.125 + sh) - max(w, lon - 0.125 + sh) > 1e-9:
                    return True
    return False


def _cells(mc, E):
    kept = set(mc.modis_land_index(E).tolist())
    return {divmod(k, mc.NX) for k in kept}


def test_mask_straddling_rows_and_cols(mc):
    E = np.zeros((721, 1440), bool)
    E[1, 1] = True  # lat 89.75 (89.625..89.875), lon 0.25 (0.125..0.375)
    rc = _cells(mc, E)
    # rows 2 and 7 straddle ERA5 rows (89.875 and 89.625 are MODIS cell centres); cols 3602 and 3607 straddle in lon
    assert {r for r, _ in rc} == set(range(2, 8)) and {c for _, c in rc} == set(range(3602, 3608))
    assert len(rc) == 36


def test_mask_dateline_and_pole(mc):
    E = np.zeros((721, 1440), bool)
    E[0, 720] = True  # North Pole row (90..89.875), lon 180 (179.875..180.125)
    rc = _cells(mc, E)
    assert {r for r, _ in rc} == {0, 1, 2}
    assert {c for _, c in rc} == {0, 1, 2, 7197, 7198, 7199}
    E[:] = False
    E[720, 0] = True  # South Pole, lon 0
    rc = _cells(mc, E)
    assert {r for r, _ in rc} == {3597, 3598, 3599} and {c for _, c in rc} == {3597, 3598, 3599, 3600, 3601, 3602}


def test_mask_matches_brute_force(mc):
    rng = np.random.default_rng(1)
    E = np.zeros((721, 1440), bool)
    for i, j in zip(rng.integers(0, 721, 40), rng.integers(0, 1440, 40)):
        E[i, j] = True
    kept = np.zeros(mc.NY * mc.NX, bool)
    kept[mc.modis_land_index(E)] = True
    sample = list(np.flatnonzero(kept)[::7]) + list(rng.integers(0, mc.NY * mc.NX, 300))
    for k in sample:
        r, c = divmod(int(k), mc.NX)
        assert kept[k] == _brute_kept(E, r, c), (r, c)


def test_era5_grid_registration_checked(mc, tmp_path):
    g = zarr.open_group(tmp_path / "e.zarr", mode="w")
    g.attrs["grid_shape"] = [721, 1440]
    idx = np.array([1441, 5000])
    g.create_array("cell_index", data=idx)
    g.create_array("lat", data=90 - 0.25 * (idx // 1440))
    g.create_array("lon", data=0.25 * (idx % 1440))
    E, info = mc.era5_land(tmp_path / "e.zarr")
    assert E.sum() == 2 and E[1, 1]
    g["lon"][:] = 0.25 * (idx % 1440) - 180.0
    with pytest.raises(ValueError, match="lat = 90"):
        mc.era5_land(tmp_path / "e.zarr")


def test_title_day(mc):
    assert mc.title_day({"title": "MCD43C3.A2003190.061.2020115203939"}) == "2003-07-09"


# synthetic product on a 4 x 8 grid, NetCDF file read by the same netCDF4 reader (HDF4 cannot be written here)
_IDX = np.array([1, 5, 10, 11, 12, 30])  # cell 11 has kept E/W neighbours (not coastal)
_STRUCT = "GROUP=GridStructure\nUpperLeftPointMtrs=(-180000000.000000,90000000.000000)\n" \
          "LowerRightMtrs=(180000000.000000,-90000000.000000)\n"


def _granule(path, day_seed, scale=0.02):
    with netCDF4.Dataset(path, "w") as d:
        d.set_auto_maskandscale(False)  # write raw codes
        d.setncattr("StructMetadata.0", _STRUCT)
        d.createDimension("y", 4)
        d.createDimension("x", 8)
        a = d.createVariable("A", ">u2", ("y", "x"), endian="big", fill_value=0)
        a.set_auto_maskandscale(False)  # write raw codes (new variables default to auto scaling)
        a.setncatts({"scale_factor": scale, "add_offset": 0.0, "units": "K"})
        a[:] = (np.arange(32).reshape(4, 8) + 100 * day_seed).astype("u2")
        q = d.createVariable("Q", "u1", ("y", "x"), fill_value=255)
        q.setncatts({"valid_range": np.array([0, 254], "u1")})
        q[:] = np.full((4, 8), day_seed, "u1")
    return path


@pytest.fixture
def syn(mc, ed, tmp_path, monkeypatch):
    monkeypatch.setattr(mc, "NY", 4)
    monkeypatch.setattr(mc, "NX", 8)
    monkeypatch.setattr(mc, "MAGIC", b"\x89HDF")
    monkeypatch.setattr(mc, "PERIOD", ("2003-06-01", "2003-07-31"))
    monkeypatch.setitem(mc.PRODUCTS, "TST", {"concept": "C9", "fields": ["A", "Q"], "note": "test."})
    monkeypatch.setattr(mc, "era5_land", lambda p: (None, {"era5_store": "x"}))
    monkeypatch.setattr(mc, "modis_land_index", lambda E: _IDX)
    monkeypatch.setattr(mc.ed, "collection_start", lambda c, session=None: "2003-07-01")
    src = tmp_path / "src"
    src.mkdir()
    st = {"days": ["2003-07-01", "2003-07-02", "2003-07-04"], "scale": {}, "fetched": []}

    def granules(concept, start, end, session=None, day_of=None):
        return [{"title": f"TST.A2003{181 + int(d[-2:]):03d}.061", "url": f"https://h/TST.{d}.hdf", "size_mb": 0.0,
                 "day": d, "id": f"G{d}", "updated": "u", "time_start": d, "time_end": d}
                for d in st["days"] if start <= d <= end]

    def fetch(url, dest, session, validate=None):
        day = url.split("TST.")[1][:10]
        st["fetched"].append(day)
        f = _granule(src / f"{day}.nc", int(day[-2:]), st["scale"].get(day, 0.02))
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest)
        validate(dest)
        return dest

    monkeypatch.setattr(mc.ed, "cmr_granules", granules)
    monkeypatch.setattr(mc.ed, "fetch_granule", fetch)
    st["store"] = tmp_path / "TST.zarr"
    return st


def test_store_values_status_and_absent_day(mc, syn):
    d = mc.run("TST", syn["store"], "2003-07-01", "2003-07-04", session=object())
    assert d == {"ok": ["2003-07-01", "2003-07-02", "2003-07-04"], "absent": ["2003-07-03"]}
    g = zarr.open_group(syn["store"])
    np.testing.assert_array_equal(g["day_status"][:4], [1, 1, 2, 1])
    assert g["A"].dtype == np.dtype("uint16") and g["A"].attrs["scale_factor"] == 0.02
    np.testing.assert_array_equal(g["A"][1], (np.arange(32) + 200)[_IDX])  # codes as served, land cells only
    np.testing.assert_array_equal(g["A"][2], [0] * len(_IDX))  # absent day = fill, not zero-filled data
    np.testing.assert_array_equal(g["Q"][2], [255] * len(_IDX))
    assert (g["day_status"][4:] == 0).all()
    prov = syn["store"].with_name("TST.zarr.provenance")
    assert json.loads((prov / "2003-07-03.json").read_text())["status"] == "absent"
    assert json.loads((prov / "2003-07-01.json").read_text())["granule_id"] == "G2003-07-01"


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
    monkeypatch.setitem(mc.PRODUCTS, "TST", {"concept": "C9", "fields": ["A", "Clear_sky_days"], "note": ""})
    with pytest.raises(KeyError, match="Clear_sky_days"):
        mc.run("TST", syn["store"], "2003-07-01", "2003-07-01", session=object())


def test_parity_checks_store_against_granule(mc, syn, tmp_path):
    mc.run("TST", syn["store"], "2003-07-01", "2003-07-02", keep_raw=True, session=object())
    hdf = tmp_path / "TST.A2003183.061.nc"  # nominal day 2003-07-02
    _granule(hdf, 2)
    with netCDF4.Dataset(hdf, "a") as d:
        d.set_auto_maskandscale(False)
        d["A"][0, 1] = 0  # first kept cell becomes fill in the HDF and in the store
    g = zarr.open_group(syn["store"])
    g["A"][1, 0] = 0
    rows = mc.parity("TST", syn["store"], hdf)
    assert {(r["cell"], r["row"], r["col"]) for r in rows} == {("fill", 0, 1), ("valid", 1, 3), ("coastal", 0, 5)}
    g["Q"][1, 1] = 7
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
