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
    def fake(url, params=None, headers_out=None, **kw):
        calls.append(params["page_num"])
        headers_out["CMR-Hits"] = str(hits)
        return {"feed": {"entry": pages[params["page_num"] - 1] if params["page_num"] <= len(pages) else []}}
    return fake


def test_cmr_reads_every_page(ed, monkeypatch):
    calls = []
    pages = [[_entry(1, "2003-07-01"), _entry(2, "2003-07-02")], [_entry(3, "2003-07-03")]]
    monkeypatch.setattr(ed, "get_json", _cmr(pages, 3, calls))
    g = ed.cmr_granules("C1", "2003-07-01", "2003-07-03")
    assert calls == [1, 2]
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
