"""Unit tests for the open-source LandBench downloaders (mocked HTTP, no network)."""
from __future__ import annotations

import csv
import gzip
import hashlib
import importlib
import io
import json
import os
import pathlib
import sys
import tarfile

import pytest
import requests

_DIR = pathlib.Path(os.environ.get("LB_DL_DIR", pathlib.Path(__file__).resolve().parents[4] / "scripts/data/landbench/download"))


def _load(name):
    if str(_DIR) not in sys.path:
        sys.path.insert(0, str(_DIR))
    return importlib.import_module(name)


C = _load("_common")


class Resp:
    def __init__(self, body=b"", status=200, headers=None, cut=None, json_obj=None):
        self.content, self.status_code = body, status
        self.headers = {"content-length": str(len(body)), **(headers or {})}
        self._cut, self._json = cut, json_obj

    def iter_content(self, n):
        b = self.content if self._cut is None else self.content[:self._cut]
        yield from (b[i:i + n] for i in range(0, len(b), n))
        if self._cut is not None:
            raise requests.ConnectionError("cut")

    @property
    def text(self):
        return self.content.decode()

    def json(self):
        if self._json is None:
            raise ValueError("no json")
        return self._json

    def close(self):
        pass


class Sess:
    """Serves queued responses (callables get (url, headers, params)); records calls."""
    def __init__(self, *resps):
        self.q, self.calls = list(resps), []

    def get(self, url, headers=None, params=None, **kw):
        self.calls.append((url, dict(headers or {}), params))
        r = self.q.pop(0) if len(self.q) > 1 else self.q[0]
        return r(url, headers, params) if callable(r) else r


DATA = bytes(range(256)) * 40
nosleep = lambda s: None  # noqa: E731


def ranged(body):
    def f(url, h, p):
        if "Range" in h:
            s = int(h["Range"].split("=")[1].rstrip("-"))
            return Resp(body[s:], 206, {"content-range": f"bytes {s}-{len(body) - 1}/{len(body)}"})
        return Resp(body)
    return f


# ---- fetch (Review Focus 1, 2) ----
@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(C.time, "sleep", lambda s: None)


def cr(a, b, total):
    return {"content-range": f"bytes {a}-{b}/{total}"}


def parts(tmp, name="a.bin", data=b""):
    d = tmp / name
    d.with_name(name + ".part").write_bytes(data)
    return d, d.with_name(name + ".part")


N = len(DATA)


# ---- fetch: size known (resume allowed) ----
def test_fetch_atomic_roundtrip(tmp_path):
    d = tmp_path / "a.bin"
    C.fetch("u", d, expect_bytes=N, sha256=hashlib.sha256(DATA).hexdigest(), session=Sess(Resp(DATA)))
    assert d.read_bytes() == DATA and not d.with_name("a.bin.part").exists()


def test_truncated_stream_resumes_with_range(tmp_path):
    d = tmp_path / "a.bin"
    s = Sess(Resp(DATA, cut=3000), ranged(DATA))
    C.fetch("u", d, expect_bytes=N, session=s)
    assert d.read_bytes() == DATA and s.calls[1][1]["Range"] == "bytes=3000-"


def test_interrupted_job_rerun_resumes_and_complete_file_not_refetched(tmp_path):
    d, _ = parts(tmp_path, data=DATA[:1000])
    s = Sess(ranged(DATA))
    C.fetch("u", d, expect_bytes=N, session=s)
    assert d.read_bytes() == DATA and s.calls[0][1]["Range"] == "bytes=1000-"
    s2 = Sess(Resp(b"WRONG"))
    C.fetch("u", d, expect_bytes=N, session=s2)
    assert s2.calls == []


def test_capped_206_ranges_complete_across_requests(tmp_path):
    d, _ = parts(tmp_path, data=DATA[:1000])
    # retries=2 would be exhausted by 3 capped ranges if progress counted as a failed attempt
    s = Sess(Resp(DATA[1000:3000], 206, cr(1000, 2999, N)), Resp(DATA[3000:6000], 206, cr(3000, 5999, N)),
             ranged(DATA))
    C.fetch("u", d, expect_bytes=N, session=s, retries=2)
    assert d.read_bytes() == DATA and [c[1].get("Range") for c in s.calls] == ["bytes=1000-", "bytes=3000-", "bytes=6000-"]


@pytest.mark.parametrize("hdr", [cr(500, N - 1, N), {}, cr(1000, N - 1, N + 7), {"content-range": f"bytes 1000-{N - 1}/*"}])
def test_bad_206_discarded_and_restarted_from_zero(tmp_path, hdr):
    d, _ = parts(tmp_path, data=DATA[:1000])
    s = Sess(Resp(b"X" * (N - 1000), 206, hdr), Resp(DATA))
    C.fetch("u", d, expect_bytes=N, session=s)
    assert d.read_bytes() == DATA and "Range" not in s.calls[1][1]


def test_html_at_offset_zero_after_part_exists_rejected(tmp_path):
    d, part = parts(tmp_path, "a.nc", DATA[:10])
    with pytest.raises(C.FetchError, match="HTML"):
        C.fetch("u", d, session=Sess(Resp(b"<html>nope</html>")))
    assert not d.exists() and not part.exists()


def test_200_restarts_from_zero_and_needs_matching_content_length(tmp_path):
    d, _ = parts(tmp_path, data=b"junk-prefix")
    C.fetch("u", d, expect_bytes=N, session=Sess(Resp(DATA)))  # server ignored Range
    assert d.read_bytes() == DATA
    d2, part2 = parts(tmp_path, "b.bin", DATA[:100])
    with pytest.raises(C.FetchError):  # complete 200 shorter than expect_bytes: rejected, nothing resumable left
        C.fetch("u", d2, expect_bytes=N, session=Sess(Resp(DATA[:2000])), retries=2)
    assert not d2.exists() and not part2.exists()
    short = Resp(DATA)
    del short.headers["content-length"]
    with pytest.raises(C.FetchError, match="Content-Length"):
        C.fetch("u", tmp_path / "c.bin", expect_bytes=N, session=Sess(short), retries=1)


def test_body_longer_than_expected_raises_and_drops_part(tmp_path):
    d, part = parts(tmp_path, data=DATA[:1000])
    long = Resp(DATA[1000:] + b"EXTRA", 206, cr(1000, N - 1, N))
    del long.headers["content-length"]
    with pytest.raises(C.FetchError, match="expected"):
        C.fetch("u", d, expect_bytes=N, session=Sess(long))
    assert not d.exists() and not part.exists()


def test_short_206_body_without_content_length_resumes(tmp_path):
    d, _ = parts(tmp_path, data=DATA[:1000])
    short = Resp(DATA[1000:5000], 206, cr(1000, N - 1, N))
    del short.headers["content-length"]
    s = Sess(short, ranged(DATA))
    C.fetch("u", d, expect_bytes=N, session=s)
    assert d.read_bytes() == DATA and s.calls[1][1]["Range"] == "bytes=5000-"


def test_size_and_checksum_mismatch_leave_nothing(tmp_path):
    with pytest.raises(C.FetchError):
        C.fetch("u", tmp_path / "a.bin", expect_bytes=N + 1, session=Sess(Resp(DATA)), retries=1)
    with pytest.raises(C.FetchError, match="md5"):
        C.fetch("u", tmp_path / "b.bin", expect_bytes=N, md5="0" * 32, session=Sess(Resp(DATA)))
    for n in "ab":
        assert not (tmp_path / f"{n}.bin").exists() and not (tmp_path / f"{n}.bin.part").exists()


# ---- fetch: size unknown (never resumes) ----
def test_unknown_size_never_sends_range_and_restarts_from_zero(tmp_path):
    d, _ = parts(tmp_path, data=DATA[:1000])  # stale .part from an old run
    s = Sess(Resp(DATA, cut=1500), Resp(DATA))
    C.fetch("u", d, session=s)
    assert d.read_bytes() == DATA and all("Range" not in c[1] for c in s.calls) and len(s.calls) == 2


def test_unknown_size_requires_content_length_and_full_body(tmp_path):
    nocl = Resp(DATA)
    del nocl.headers["content-length"]
    with pytest.raises(C.FetchError, match="Content-Length"):
        C.fetch("u", tmp_path / "a.bin", session=Sess(nocl), retries=2)
    liar = Resp(DATA)
    liar.headers["content-length"] = str(N + 10)  # clean EOF after fewer bytes than advertised
    with pytest.raises(C.FetchError, match="Content-Length"):
        C.fetch("u", tmp_path / "b.bin", session=Sess(liar), retries=2)
    for n in "ab":
        assert not (tmp_path / f"{n}.bin").exists() and not (tmp_path / f"{n}.bin.part").exists()


def test_later_smaller_200_never_mixed_with_earlier_prefix(tmp_path):
    d = tmp_path / "a.bin"
    C.fetch("u", d, session=Sess(Resp(DATA, cut=1500), Resp(DATA[:2000])))
    assert d.read_bytes() == DATA[:2000]


def test_validate_existing_bad_file_refetched_and_fresh_bad_file_raises(tmp_path):
    d = tmp_path / "a.bin"
    d.write_bytes(b"bad")
    ok = lambda p: None if p.read_bytes() == DATA else (_ for _ in ()).throw(ValueError("x"))  # noqa: E731
    C.fetch("u", d, validate=ok, session=Sess(Resp(DATA)))
    assert d.read_bytes() == DATA
    with pytest.raises(C.FetchError, match="validation"):
        C.fetch("u", tmp_path / "b.bin", validate=ok, session=Sess(Resp(b"wrong")), retries=2)
    assert not (tmp_path / "b.bin").exists() and not (tmp_path / "b.bin.part").exists()


def test_checksum_mismatch_raises(tmp_path):
    with pytest.raises(C.FetchError, match="md5"):
        C.fetch("u", tmp_path / "a.bin", md5="0" * 32, session=Sess(Resp(DATA)))
    assert not (tmp_path / "a.bin").exists() and not (tmp_path / "a.bin.part").exists()


@pytest.mark.parametrize("resp", [
    Resp(b"<!DOCTYPE html><html>Service unavailable</html>"),
    Resp(b"<html><body>Error</body></html>"),
    Resp(b"anything", headers={"content-type": "text/html; charset=utf-8"}),
])
def test_html_error_page_with_http_200_rejected(tmp_path, resp):
    d = tmp_path / "x.nc"
    with pytest.raises(C.FetchError, match="HTML"):
        C.fetch("u", d, session=Sess(resp))
    assert not d.exists() and not d.with_name("x.nc.part").exists()


def test_http_error_raises_and_5xx_retried(tmp_path):
    with pytest.raises(C.FetchError, match="404"):
        C.fetch("u", tmp_path / "a", session=Sess(Resp(b"", 404)))
    s = Sess(Resp(b"", 503), Resp(DATA))
    C.fetch("u", tmp_path / "b", session=s)
    assert (tmp_path / "b").read_bytes() == DATA


def test_get_json_rejects_html_with_200():
    with pytest.raises(C.FetchError, match="not JSON"):
        C.get_json("u", session=Sess(Resp(b"<html></html>")))


def test_manifest_roundtrip_and_sha_reuse(tmp_path):
    f = tmp_path / "f.bin"
    f.write_bytes(DATA)
    e = C.file_entry(f, "http://x/f.bin")
    assert e["sha256"] == hashlib.sha256(DATA).hexdigest() and e["bytes"] == len(DATA) and e["git_sha"]
    prev = {**e, "retrieved_utc": "2020-01-01T00:00:00Z", "git_sha": "orig"}
    e2 = C.file_entry(f, "http://x/f.bin", previous=prev)  # same content: original provenance kept
    assert e2["retrieved_utc"] == "2020-01-01T00:00:00Z" and e2["git_sha"] == "orig" and e2["verified_utc"] != prev["retrieved_utc"]
    f.write_bytes(DATA + b"x")  # same size class irrelevant: content changed -> always rehashed, new provenance
    e3 = C.file_entry(f, "http://x/f.bin", previous=prev)
    assert e3["sha256"] == hashlib.sha256(DATA + b"x").hexdigest() and e3["retrieved_utc"] != "2020-01-01T00:00:00Z"
    f.write_bytes(DATA)
    f.write_bytes(b"?" * len(DATA))  # same size, different content: rehash must catch it
    assert C.file_entry(f, "u", previous=prev)["sha256"] != prev["sha256"]
    f.write_bytes(DATA)
    C.write_manifest(tmp_path, "s", "v1", [e])
    assert C.read_manifest_rows(tmp_path)["f.bin"]["bytes"] == len(DATA)


# ---- ESA CCI SM ----
def _nc_bytes(shape=(1, 720, 1440)):
    import numpy as np
    import xarray as xr
    f = pathlib.Path(__import__("tempfile").mkdtemp()) / "t.nc"
    xr.Dataset({"sm": (("time", "lat", "lon"), np.zeros(shape, np.float32))}).to_netcdf(
        f, encoding={"sm": {"zlib": True}})
    return f.read_bytes()


def test_esacci_urls_and_run(tmp_path):
    m = _load("esacci_sm")
    import datetime as dt
    assert m.day_url(dt.date(2023, 1, 1)) == (
        "https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/COMBINED/v09.2/2023/"
        "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-20230101000000-fv09.2.nc")
    assert len(list(m.days(2000, 2023))) == 8766
    s = Sess(Resp(_nc_bytes()))
    assert m.run(tmp_path, 2000, 2000, limit=3, session=s) == 0
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert len(man["files"]) == 3 and man["version"] == "COMBINED v09.2" and man["failed"] == []


def test_esacci_validation_never_opens_two_files_at_once(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace
    m = _load("esacci_sm")
    live, peak, guard = [0], [0], threading.Lock()

    class Ds:
        def __enter__(self):
            with guard:
                live[0] += 1
                peak[0] = max(peak[0], live[0])
            threading.Event().wait(0.05)  # time.sleep is stubbed in this module
            return {"sm": SimpleNamespace(shape=m.SM_SHAPE)}

        def __exit__(self, *exc):
            with guard:
                live[0] -= 1

    monkeypatch.setattr("xarray.open_dataset", lambda path: Ds())
    assert m.run(tmp_path, 2000, 2000, limit=4, threads=4, session=Sess(Resp(_nc_bytes()))) == 0
    assert peak[0] == 1


def test_esacci_failed_day_listed_and_exit_nonzero(tmp_path):
    m = _load("esacci_sm")
    assert m.run(tmp_path, 2000, 2000, limit=2, session=Sess(Resp(b"", 404))) == 1
    assert len(json.loads((tmp_path / "manifest.json").read_text())["failed"]) == 2


def test_esacci_truncated_existing_file_refetched(tmp_path):
    m = _load("esacci_sm")
    good = _nc_bytes()
    f = tmp_path / "2000" / "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-20000101000000-fv09.2.nc"
    f.parent.mkdir()
    f.write_bytes(good[:len(good) // 2])
    s = Sess(Resp(good))
    assert m.run(tmp_path, 2000, 2000, limit=1, session=s) == 0
    assert len(s.calls) == 1 and f.read_bytes() == good


def test_esacci_html_under_nc_name_refetched_and_complete_file_kept(tmp_path):
    m = _load("esacci_sm")
    good = _nc_bytes()
    f = tmp_path / "2000" / "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-20000101000000-fv09.2.nc"
    f.parent.mkdir()
    f.write_bytes(b"<html>Service Unavailable</html>")
    s = Sess(Resp(good))
    assert m.run(tmp_path, 2000, 2000, limit=1, session=s) == 0 and f.read_bytes() == good
    s2 = Sess(Resp(b"WRONG"))
    assert m.run(tmp_path, 2000, 2000, limit=1, session=s2) == 0 and s2.calls == []


def test_esacci_wrong_shape_and_garbage_with_200_rejected(tmp_path):
    m = _load("esacci_sm")
    assert m.run(tmp_path, 2000, 2000, limit=1, session=Sess(Resp(_nc_bytes((1, 10, 10))))) == 1
    assert m.run(tmp_path / "g", 2000, 2000, limit=1, session=Sess(Resp(b"\x89HDF\r\n\x1a\n" + b"0" * 50))) == 1


# ---- Caravan ----
def test_caravan_records_md5_and_doi(tmp_path):
    m = _load("caravan")
    body = b"zipdata" * 10
    api = {"doi": "10.5281/zenodo.15529786", "metadata": {"version": "1.6"}, "files": [
        {"key": "Caravan-code.zip", "size": len(body), "checksum": "md5:" + hashlib.md5(body).hexdigest(),
         "links": {"self": "https://zenodo.org/api/records/15529786/files/Caravan-code.zip/content"}}]}

    def route(url, h, p):
        return Resp(json_obj=api) if url.endswith("15529786") else Resp(body)
    assert m.run(tmp_path, session=Sess(route)) == 0
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["doi"] == "10.5281/zenodo.15529786" and man["version"] == "v1.6"
    assert man["files"][0]["zenodo_md5"] == hashlib.md5(body).hexdigest()


def test_caravan_wrong_checksum_refused(tmp_path):
    m = _load("caravan")
    api = {"doi": "d", "metadata": {"version": "1.6"}, "files": [
        {"key": "a.zip", "size": 3, "checksum": "md5:" + "0" * 32, "links": {"self": "u/a"}}]}
    with pytest.raises(C.FetchError):
        m.run(tmp_path, session=Sess(lambda u, h, p: Resp(json_obj=api) if u.startswith("https://zenodo") else Resp(b"abc")))


# ---- NWIS (Review Focus 5) ----
def _nwis_doc():
    def ts(site, vals, stat="00003"):
        return {"sourceInfo": {"siteCode": [{"value": site}]}, "variable": {"noDataValue": -999999.0, "options": {"option": [
                    {"name": "Statistic", "optionCode": stat}]}},
                "values": [{"method": [{"methodID": 17}], "value": vals}]}
    return {"value": {"timeSeries": [ts("01013500", [
        {"value": "8.5", "qualifiers": ["A"], "dateTime": "2015-01-01T00:00:00.000"},
        {"value": "9.1", "qualifiers": ["P"], "dateTime": "2015-01-02T00:00:00.000"},
        {"value": "7.0", "qualifiers": ["A", "e"], "dateTime": "2015-01-03T00:00:00.000"},
        {"value": "-999999.0", "qualifiers": ["P", "Ice"], "dateTime": "2015-01-04T00:00:00.000"}])]}}


def test_nwis_keeps_qualifiers_alongside_values():
    m = _load("nwis_camels")
    rows = m.rows_from_response(_nwis_doc())
    assert rows == [["01013500", "2015-01-01", "8.5", "A", 17], ["01013500", "2015-01-02", "9.1", "P", 17],
                    ["01013500", "2015-01-03", "7.0", "A e", 17], ["01013500", "2015-01-04", "", "P Ice", 17]]


def test_nwis_non_mean_series_rejected():
    m = _load("nwis_camels")
    doc = _nwis_doc()
    doc["value"]["timeSeries"][0]["variable"]["options"]["option"][0]["optionCode"] = "00001"  # daily max
    with pytest.raises(C.FetchError, match="00003"):
        m.rows_from_response(doc)
    del doc["value"]["timeSeries"][0]["variable"]["options"]
    with pytest.raises(C.FetchError, match="00003"):
        m.rows_from_response(doc)


def test_nwis_duplicate_site_date_from_two_methods_both_kept():
    m = _load("nwis_camels")
    doc = _nwis_doc()
    blk = doc["value"]["timeSeries"][0]["values"]
    blk.append({"method": [{"methodID": 99}], "value": [
        {"value": "8.9", "qualifiers": ["P"], "dateTime": "2015-01-01T00:00:00.000"}]})
    rows = [r for r in m.rows_from_response(doc) if r[1] == "2015-01-01"]
    assert rows == [["01013500", "2015-01-01", "8.5", "A", 17], ["01013500", "2015-01-01", "8.9", "P", 99]]


def test_nwis_batch_reused_only_for_identical_request(tmp_path):
    m = _load("nwis_camels")
    s = Sess(Resp(json_obj=_nwis_doc()))
    m.run(tmp_path, ["01013500", "09999999"], session=s, sleep=nosleep)
    assert len(s.calls) == 1 and s.calls[0][2]["statCd"] == "00003"
    m.run(tmp_path, ["01013500", "09999999"], session=s, sleep=nosleep)
    assert len(s.calls) == 1  # identical params: reused, no request
    assert json.loads((tmp_path / "manifest.json").read_text())["sites_without_data"] == ["09999999"]
    m.run(tmp_path, ["01013500", "01022500"], session=s, sleep=nosleep)
    assert len(s.calls) == 2  # same file name nwis_dv_000.csv, different membership: refetched
    m.run(tmp_path, ["01013500", "01022500"], start="2016-01-01", session=s, sleep=nosleep)
    assert len(s.calls) == 3  # different dates: refetched
    (tmp_path / "nwis_dv_000.csv.request.json").unlink()
    m.run(tmp_path, ["01013500", "01022500"], start="2016-01-01", session=s, sleep=nosleep)
    assert len(s.calls) == 4  # no sidecar: never reused
    (tmp_path / "nwis_dv_000.csv").write_text("tampered\n")
    m.run(tmp_path, ["01013500", "01022500"], start="2016-01-01", session=s, sleep=nosleep)
    assert len(s.calls) == 5  # params match but file content differs from recorded sha256: refetched


def test_nwis_run_csv_and_missing_gauge_reported(tmp_path):
    m = _load("nwis_camels")
    assert m.run(tmp_path, ["01013500", "09999999"], session=Sess(Resp(json_obj=_nwis_doc())), sleep=nosleep) == 0
    rows = list(csv.DictReader(open(tmp_path / "nwis_dv_000.csv")))
    assert [r["qualifiers"] for r in rows] == ["A", "P", "A e", "P Ice"]
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["sites_without_data"] == ["09999999"] and man["start"] == "2015-01-01" and man["end"] == "2023-12-31"


def test_nwis_ids_from_caravan_tar(tmp_path):
    m = _load("nwis_camels")
    t = tmp_path / "c.tar.gz"
    csvb = b"gauge_id,x\ncamels_01013500,1\ncamels_01022500,2\n"
    with tarfile.open(t, "w:gz") as tf:
        for name, b in [("Caravan/attributes/camels/attributes_other_camels.csv", csvb),
                        ("Caravan/attributes/hysets/attributes_other_hysets.csv", b"gauge_id\nhysets_1\n")]:
            ti = tarfile.TarInfo(name)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
    assert m.camels_ids_from_tar(t) == ["01013500", "01022500"]


# ---- SNOTEL (Review Focus 4) ----
def _awdb(unit="in", trip="1000:OR:SNTL"):
    el = lambda code, vals: {"stationElement": {"elementCode": code, "ordinal": 1, "storedUnitCode": unit},  # noqa: E731
                             "values": vals}
    return [{"stationTriplet": trip, "data": [
        el("WTEQ", [{"date": "2023-01-01", "value": 18.4, "qcFlag": "V"}, {"date": "2023-01-02", "value": None, "qcFlag": "S"}]),
        el("SNWD", [{"date": "2023-01-01", "value": 54, "qcFlag": "E"}]),
        el("PREC", [{"date": "2023-01-01", "value": 24.0, "qcFlag": "V"}])]}]


def test_snotel_inches_to_mm_recorded_and_raw_kept():
    m = _load("snotel")
    rows = m.rows_from_response(_awdb())
    assert m.IN_TO_MM == 25.4
    assert rows[0] == ["1000:OR:SNTL", "WTEQ", 1, "2023-01-01", 18.4, "467.3600", "V"]
    assert rows[1] == ["1000:OR:SNTL", "WTEQ", 1, "2023-01-02", "", "", "S"]  # flagged null kept, not dropped
    assert rows[2][4:] == [54, "1371.6000", "E"] and rows[3][1] == "PREC" and rows[3][5] == "609.6000" and len(rows) == 4


def test_snotel_non_inch_unit_aborts_never_mixed():
    m = _load("snotel")
    with pytest.raises(C.FetchError, match="refusing to mix units"):
        m.rows_from_response(_awdb(unit="cm"))


def test_snotel_run_filters_to_sntl_and_records_conversion(tmp_path):
    m = _load("snotel")
    stations = [{"stationTriplet": "ABY:CA:SNOW", "networkCode": "SNOW"},
                {"stationTriplet": "1000:OR:SNTL", "networkCode": "SNTL"}]
    s = Sess(lambda u, h, p: Resp(json_obj=stations) if u.endswith("/stations") else Resp(json_obj=_awdb()))
    assert m.run(tmp_path, session=s, sleep=nosleep) == 0
    assert [x["stationTriplet"] for x in json.loads((tmp_path / "stations.json").read_text())] == ["1000:OR:SNTL"]
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["unit_conversion"] == {"in_to_mm": 25.4} and man["source_unit"] == "in"
    assert s.calls[-1][2]["stationTriplets"] == "1000:OR:SNTL" and s.calls[-1][2]["endDate"] == "2023-12-31"
    assert list(csv.reader(open(tmp_path / "snotel_daily_000.csv")))[0][4:6] == ["value_in", "value_mm"]
    assert "stations.json" in {f["file"] for f in man["files"]} and man["pairs_without_data"] == []


def test_snotel_all_null_pair_counts_as_no_data(tmp_path):
    m = _load("snotel")
    doc = _awdb()
    doc[0]["data"][1]["values"] = [{"date": "2023-01-01", "value": None, "qcFlag": "S"}]  # SNWD all null
    st = [{"stationTriplet": "1000:OR:SNTL", "networkCode": "SNTL"}]
    s = Sess(lambda u, h, p: Resp(json_obj=st) if u.endswith("/stations") else Resp(json_obj=doc))
    m.run(tmp_path, session=s, sleep=nosleep)
    assert json.loads((tmp_path / "manifest.json").read_text())["pairs_without_data"] == ["1000:OR:SNTL:SNWD"]
    assert "1000:OR:SNTL,SNWD,1,2023-01-01,,,S" in (tmp_path / "snotel_daily_000.csv").read_text().replace("\r", "")


def test_snotel_pairs_without_data_listed_and_batch_reuse_checks_membership(tmp_path):
    m = _load("snotel")
    two = [{"stationTriplet": t, "networkCode": "SNTL"} for t in ("1000:OR:SNTL", "2000:WA:SNTL")]
    def route(stations):
        return lambda u, h, p: Resp(json_obj=stations) if u.endswith("/stations") else Resp(json_obj=_awdb())
    s = Sess(route(two))
    m.run(tmp_path, session=s, sleep=nosleep)  # 2000:WA:SNTL absent from response
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["pairs_without_data"] == ["2000:WA:SNTL:WTEQ", "2000:WA:SNTL:SNWD", "2000:WA:SNTL:PREC"]
    n = len(s.calls)
    m.run(tmp_path, session=s, sleep=nosleep)
    assert len(s.calls) == n + 1  # only the (cheap) station list; batch reused
    assert json.loads((tmp_path / "manifest.json").read_text())["pairs_without_data"] == man["pairs_without_data"]
    s2 = Sess(route(two[:1] + [{"stationTriplet": "3000:MT:SNTL", "networkCode": "SNTL"}]))
    m.run(tmp_path, session=s2, sleep=nosleep)  # same file name, different membership
    assert len(s2.calls) == 2


# ---- GRDC-Caravan (caravan.py --source grdc_caravan) ----
def test_grdc_caravan_fetches_only_nc_zip_from_its_record(tmp_path):
    m = _load("caravan")
    body = b"nc" * 20
    def f(key, data):
        return {"key": key, "size": len(data), "checksum": "md5:" + hashlib.md5(data).hexdigest(),
                "links": {"self": f"https://zenodo.org/api/records/15349031/files/{key}/content"}}
    api = {"doi": "10.5281/zenodo.15349031", "metadata": {"version": "0.6"},
           "files": [f("GRDC_Caravan_extension_nc.zip", body), f("GRDC_Caravan_extension_csv.zip", b"csv" * 9)]}
    s = Sess(lambda u, h, p: Resp(json_obj=api) if u.endswith("records/15349031") else Resp(body))
    assert m.run(tmp_path, session=s, source="grdc_caravan") == 0
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["source"] == "grdc_caravan" and man["record"] == "15349031" and man["doi"] == "10.5281/zenodo.15349031"
    assert [x["file"] for x in man["files"]] == ["GRDC_Caravan_extension_nc.zip"]
    assert not (tmp_path / "GRDC_Caravan_extension_csv.zip").exists()


def test_caravan_unknown_source_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown source"):
        _load("caravan").run(tmp_path, source="grdc")


# ---- SCAN (snotel.py --network SCAN) ----
def _awdb_scan(unit="pct"):
    def el(depth, vals):
        return {"stationElement": {"elementCode": "SMS", "ordinal": 1, "heightDepth": depth, "storedUnitCode": unit},
                "values": vals}
    return [{"stationTriplet": "2057:AL:SCAN", "data": [
        el(-2, [{"date": "2023-06-01", "value": 16.7, "qcFlag": "V"}, {"date": "2023-06-02", "value": None, "qcFlag": "S"}]),
        el(-4, [{"date": "2023-06-01", "value": 26.2, "qcFlag": "V"}])]}]


def test_scan_rows_keep_depth_raw_pct_no_conversion():
    rows = _load("snotel").rows_from_response(_awdb_scan(), "SCAN")
    assert rows == [["2057:AL:SCAN", "SMS", 1, -2, "2023-06-01", 16.7, "V"],
                    ["2057:AL:SCAN", "SMS", 1, -2, "2023-06-02", "", "S"],  # flagged null kept
                    ["2057:AL:SCAN", "SMS", 1, -4, "2023-06-01", 26.2, "V"]]


def test_scan_non_pct_unit_aborts():
    with pytest.raises(C.FetchError, match="refusing to mix units"):
        _load("snotel").rows_from_response(_awdb_scan(unit="in"), "SCAN")


def test_scan_run_filters_to_scan_requests_sms_all_depths(tmp_path):
    m = _load("snotel")
    stations = [{"stationTriplet": "1000:OR:SNTL", "networkCode": "SNTL"},
                {"stationTriplet": "2057:AL:SCAN", "networkCode": "SCAN", "stationElements": []},
                {"stationTriplet": "2058:AL:SCAN", "networkCode": "SCAN", "stationElements": []}]
    s = Sess(lambda u, h, p: Resp(json_obj=stations) if u.endswith("/stations") else Resp(json_obj=_awdb_scan()))
    assert m.run(tmp_path, session=s, sleep=nosleep, network="SCAN") == 0
    assert [x["stationTriplet"] for x in json.loads((tmp_path / "stations.json").read_text())] == ["2057:AL:SCAN", "2058:AL:SCAN"]
    q = s.calls[-1][2]
    assert q["stationTriplets"] == "2057:AL:SCAN,2058:AL:SCAN" and q["elements"] == "SMS:*" and q["duration"] == "DAILY"
    assert (q["beginDate"], q["endDate"]) == ("2000-01-01", "2023-12-31") and s.calls[0][2]["networkCds"] == "SCAN"
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["source"] == "scan" and man["source_unit"] == "pct" and man["unit_conversion"] is None
    assert man["pairs_without_data"] == ["2058:AL:SCAN:SMS"]  # 2058 absent from response
    assert list(csv.reader(open(tmp_path / "scan_daily_000.csv")))[0] == m.HEADER_SCAN
    assert not (tmp_path / "snotel_daily_000.csv").exists()


def test_snotel_unknown_network_raises(tmp_path):
    with pytest.raises(ValueError, match="unknown network"):
        _load("snotel").run(tmp_path, network="COOP")


# ---- USCRN ----
def _index(rows):
    return "<table>" + "".join(
        f'<tr><td><a href="{n}">{n}</a></td><td align="right">2026-05-14 11:41</td><td align="right">{z}</td><td> </td></tr>'
        for n, z in rows) + "</table>"


def _uscrn_site(years, idx_override=None):
    files = {f"{y}/CRND0103-{y}-AK_A_1_N.txt": f"{y} data\n".encode() * 3 for y in years}
    def route(u, h, p):
        tail = u.split("daily01/")[1]
        if tail in ("HEADERS.txt", "README.txt"):
            return Resp(tail.encode())
        if tail.endswith("/"):
            y = tail.rstrip("/")
            rows = [(k.split("/")[1], len(v)) for k, v in files.items() if k.startswith(y)]
            if not rows and not idx_override:
                return Resp(b"", 404)
            r = Resp(_index(idx_override or rows).encode(), headers={"content-type": "text/html"})
            del r.headers["content-length"]  # NCEI directory indexes are served without Content-Length
            return r
        return Resp(files[tail])
    return files, route


def test_uscrn_downloads_year_files_with_listing_size_and_manifest(tmp_path):
    m = _load("uscrn")
    files, route = _uscrn_site([2000, 2001])
    s = Sess(route)
    assert m.run(tmp_path, 2000, 2001, session=s) == 0
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert [x["file"] for x in man["files"]] == ["HEADERS.txt", "README.txt", "2000/CRND0103-2000-AK_A_1_N.txt",
                                                 "2001/CRND0103-2001-AK_A_1_N.txt"]
    assert (tmp_path / "2001/CRND0103-2001-AK_A_1_N.txt").read_bytes() == files["2001/CRND0103-2001-AK_A_1_N.txt"]
    assert man["files"][2]["year"] == 2000 and man["source"] == "uscrn"


def test_uscrn_limit_and_size_mismatch_and_empty_index(tmp_path):
    m = _load("uscrn")
    _, route = _uscrn_site([2000])
    two = [("CRND0103-2000-AK_A_1_N.txt", 30), ("CRND0103-2000-ZZ_B_1_N.txt", 30)]
    _, r2 = _uscrn_site([2000], idx_override=two)
    s = Sess(r2)
    m.run(tmp_path / "a", 2000, 2000, limit=1, session=s)
    assert not (tmp_path / "a/2000/CRND0103-2000-ZZ_B_1_N.txt").exists()
    _, r3 = _uscrn_site([2000], idx_override=[("CRND0103-2000-AK_A_1_N.txt", 5)])  # listing says 5, file is 30 bytes
    with pytest.raises(C.FetchError):
        m.run(tmp_path / "b", 2000, 2000, session=Sess(r3))
    with pytest.raises(C.FetchError, match="no CRND0103 files"):
        m.run(tmp_path / "c", 2005, 2005, session=Sess(lambda u, h, p: Resp(b"x") if u.endswith(".txt") else Resp(b"<table></table>")))


def test_uscrn_parse_index_ignores_non_data_links():
    m = _load("uscrn")
    html = '<a href="..">Parent</a></td><td></td><td align="right">-</td>' + _index([("snapshot-2023-x.txt", 7), ("CRND0103-2023-AK_A.txt", 79205)])
    assert m.parse_index(html) == [("CRND0103-2023-AK_A.txt", 79205)]


# ---- review round 1 ----
def test_uscrn_years_before_first_files_recorded_gap_after_is_error(tmp_path):
    m = _load("uscrn")
    _, route = _uscrn_site([2002, 2003])
    assert m.run(tmp_path / "a", 2000, 2003, session=Sess(route)) == 0  # 2000, 2001 -> 404
    man = json.loads((tmp_path / "a/manifest.json").read_text())
    assert man["years_without_files"] == [2000, 2001]
    assert [x["year"] for x in man["files"][2:]] == [2002, 2003]
    _, route = _uscrn_site([2002, 2004])
    with pytest.raises(C.FetchError, match="2003"):  # 2003 missing after files began
        m.run(tmp_path / "b", 2000, 2004, session=Sess(route))
    _, route = _uscrn_site([])
    with pytest.raises(C.FetchError, match="any year"):
        m.run(tmp_path / "c", 2000, 2001, session=Sess(route))


def test_uscrn_non_404_http_error_is_not_a_missing_year(tmp_path):
    m = _load("uscrn")
    with pytest.raises(C.FetchError, match="HTTP 403"):
        m.run(tmp_path, 2000, 2000, session=Sess(lambda u, h, p: Resp(b"x") if u.endswith(".txt") else Resp(b"", 403)))


def test_uscrn_parse_index_rowwise():
    m = _load("uscrn")
    same = _index([("CRND0103-2023-AK_A.txt", 100), ("CRND0103-2023-AK_B.txt", 100)])
    assert m.parse_index(same) == [("CRND0103-2023-AK_A.txt", 100), ("CRND0103-2023-AK_B.txt", 100)]  # equal sizes kept
    with pytest.raises(C.FetchError, match="truncated"):
        m.parse_index(same.replace("</table>", ""))
    nosize = '<table><tr><td><a href="CRND0103-2023-AK_A.txt">x</a></td><td align="right">2026-05-14 11:41</td><td align="right">-</td></tr></table>'
    with pytest.raises(C.FetchError, match="unparseable"):
        m.parse_index(nosize)
    two = '<table><tr><td><a href="CRND0103-2023-AK_A.txt">x</a><a href="CRND0103-2023-AK_B.txt">y</a></td><td>d</td><td>55</td></tr></table>'
    with pytest.raises(C.FetchError, match="unparseable"):
        m.parse_index(two)
    cut = '<table><tr><td><a href="CRND0103-2023-AK_A.txt">x</a></td><td>2026</td></tr><tr><td><a href="CRND0103-2023-AK_B.txt">y</a></td><td>d</td><td>55</td></tr></table>'
    with pytest.raises(C.FetchError, match="unparseable"):  # A has no size cell; must not borrow B's
        m.parse_index(cut)


def test_caravan_requested_file_absent_from_record_is_error(tmp_path):
    m = _load("caravan")
    api = {"doi": "d", "metadata": {"version": "0.6"}, "files": [
        {"key": "a.zip", "size": 3, "checksum": "md5:" + hashlib.md5(b"abc").hexdigest(), "links": {"self": "u/a"}}]}
    with pytest.raises(C.FetchError, match="no file"):
        m.run(tmp_path, only=["GRDC_Caravan_extension_nc.zip"], session=Sess(Resp(json_obj=api)), source="grdc_caravan")
    assert not (tmp_path / "manifest.json").exists()


def test_caravan_zip_checked_against_api_size_and_md5(tmp_path):
    m = _load("caravan")
    body = b"abcdef"
    def api(size, md5):
        return {"doi": "d", "metadata": {"version": "0.6"}, "files": [
            {"key": "GRDC_Caravan_extension_nc.zip", "size": size, "checksum": "md5:" + md5, "links": {"self": "u/a"}}]}
    serve = lambda a: Sess(lambda u, h, p: Resp(json_obj=a) if u.startswith("https://zenodo") else Resp(body))
    good = hashlib.md5(body).hexdigest()
    with pytest.raises(C.FetchError):
        m.run(tmp_path / "s", session=serve(api(len(body) + 1, good)), source="grdc_caravan")  # size
    with pytest.raises(C.FetchError, match="md5"):
        m.run(tmp_path / "m", session=serve(api(len(body), "0" * 32)), source="grdc_caravan")  # md5
    assert m.run(tmp_path / "ok", session=serve(api(len(body), good)), source="grdc_caravan") == 0


def awdb_site(stations, data):
    """Strict AWDB mock: answers depend on the request params (inactive stations only with activeOnly=false,
    qcFlag only with returnFlags=true; other required params must be present)."""
    def route(u, h, p):
        if u.endswith("/stations"):
            els = p.get("returnStationElements") == "true"
            if els and "stationTriplets" not in p:  # live API: too many elements for a whole network
                return Resp(status=400)
            rows = [s for s in stations if (p.get("activeOnly") == "false" or s.get("active", True))  # live: inactive hidden by default
                    and ("stationTriplets" not in p or s["stationTriplet"] in p["stationTriplets"].split(","))]
            return Resp(json_obj=[{k: v for k, v in s.items() if k != "active" and (k != "stationElements" or els)} for s in rows])
        assert u.endswith("/data") and p["duration"] == "DAILY" and p["beginDate"] and p["endDate"] and p["elements"]
        want = set(p["stationTriplets"].split(","))
        doc = json.loads(json.dumps([d for d in data if d["stationTriplet"] in want]))
        if p.get("returnFlags") != "true":
            for d in doc:
                for el in d["data"]:
                    for v in el["values"]:
                        v.pop("qcFlag", None)
        return Resp(json_obj=doc)
    return route


def test_snotel_request_params_honored_inactive_kept_flags_kept_rows_written(tmp_path):
    m = _load("snotel")
    st = [{"stationTriplet": "1000:OR:SNTL", "networkCode": "SNTL"},
          {"stationTriplet": "3000:MT:SNTL", "networkCode": "SNTL", "active": False}]
    data = _awdb() + [{**_awdb()[0], "stationTriplet": "3000:MT:SNTL"}]
    m.run(tmp_path, session=Sess(awdb_site(st, data)), sleep=nosleep)
    assert [x["stationTriplet"] for x in json.loads((tmp_path / "stations.json").read_text())] == ["1000:OR:SNTL", "3000:MT:SNTL"]
    rows = list(csv.reader(open(tmp_path / "snotel_daily_000.csv")))[1:]
    assert len(rows) == 8 and {r[0] for r in rows} == {"1000:OR:SNTL", "3000:MT:SNTL"}
    assert {r[6] for r in rows} == {"V", "S", "E"}


def _scan_meta(depths, daily="DAILY", begin="2002-02-23 13:00", end="2100-01-01 00:00"):
    return [{"elementCode": "SMS", "ordinal": 1, "heightDepth": d, "durationName": daily, "beginDate": begin, "endDate": end}
            for d in depths]


def _scan_site():
    st = [{"stationTriplet": "2057:AL:SCAN", "networkCode": "SCAN", "stationElements":
           _scan_meta([-2, -4, -8]) + _scan_meta([-20], "HOURLY") + _scan_meta([-40], end="1999-12-31 00:00")},
          {"stationTriplet": "2058:AL:SCAN", "networkCode": "SCAN", "active": False, "stationElements": []}]
    def el(d, vals):
        return {"stationElement": {"elementCode": "SMS", "ordinal": 1, "heightDepth": d, "storedUnitCode": "pct"}, "values": vals}
    data = [{"stationTriplet": "2057:AL:SCAN", "data": [
        el(-2, [{"date": "2023-06-01", "value": 16.7, "qcFlag": "V"}]),
        el(-4, [{"date": "2023-06-01", "value": None, "qcFlag": "S"}])]}]
    return st, data


def test_scan_depth_audit_nodata_keys_and_expected_depths_from_metadata(tmp_path):
    m = _load("snotel")
    st, data = _scan_site()
    s = Sess(awdb_site(st, data))
    m.run(tmp_path, session=s, sleep=nosleep, network="SCAN")
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["pairs_without_data"] == ["2058:AL:SCAN:SMS", "2057:AL:SCAN:SMS:-4",
                                         "2057:AL:SCAN:SMS:-8"]  # no series; all-null depth; expected depth with no series
    assert man["expected_depths_without_series"] == ["2057:AL:SCAN:SMS:-8"]  # HOURLY and pre-2000 depths not expected
    assert man["stations_without_metadata"] == []
    assert any(c[2].get("returnStationElements") == "true" and c[2].get("stationTriplets") == "2057:AL:SCAN,2058:AL:SCAN"
               for c in s.calls)
    n = len(s.calls)
    m.run(tmp_path, session=s, sleep=nosleep, network="SCAN")  # batch reused: audit must still run from CSV + metadata
    assert len(s.calls) == n + 2  # station list + element metadata; data batch reused
    man2 = json.loads((tmp_path / "manifest.json").read_text())
    assert (man2["pairs_without_data"], man2["expected_depths_without_series"]) == (
        man["pairs_without_data"], man["expected_depths_without_series"])


def test_scan_series_must_be_sms_with_depth():
    m = _load("snotel")
    bad = _awdb_scan()
    bad[0]["data"][0]["stationElement"]["elementCode"] = "SMV"
    with pytest.raises(C.FetchError, match="must be SMS"):
        m.rows_from_response(bad, "SCAN")
    bad = _awdb_scan()
    bad[0]["data"][0]["stationElement"]["heightDepth"] = None
    with pytest.raises(C.FetchError, match="must be SMS"):
        m.rows_from_response(bad, "SCAN")


# ---- review round 2 ----
def test_uscrn_data_link_count_must_equal_parsed_rows():
    m = _load("uscrn")
    ok = _index([("CRND0103-2023-AK_A.txt", 5), ("CRND0103-2023-AK_B.txt", 6)])
    i = ok.rindex("<tr>")
    broken = ok[:i] + '<tr class="x">' + ok[i + 4:]  # last data row's <tr> altered: row invisible to the row regex
    assert broken.count("<tr>") == 1
    with pytest.raises(C.FetchError, match="data links"):
        m.parse_index(broken)


def test_scan_zero_value_series_still_validated_and_cached_rows_checked(tmp_path):
    m = _load("snotel")
    doc = _awdb_scan()
    doc[0]["data"].append({"stationElement": {"elementCode": "SMV", "ordinal": 1, "heightDepth": -8, "storedUnitCode": "pct"},
                           "values": []})
    with pytest.raises(C.FetchError, match="must be SMS"):
        m.rows_from_response(doc, "SCAN")
    doc = _awdb_scan()
    doc[0]["data"].append({"stationElement": {"elementCode": "SMS", "ordinal": 1, "heightDepth": None, "storedUnitCode": "pct"},
                           "values": []})
    with pytest.raises(C.FetchError, match="must be SMS"):
        m.rows_from_response(doc, "SCAN")
    p = tmp_path / "c.csv"
    p.write_text(",".join(m.HEADER_SCAN) + "\n2057:AL:SCAN,SMV,1,-2,2023-06-01,1.0,V\n")
    with pytest.raises(C.FetchError, match="expected 'SMS'"):
        m.scan_audit(p, [{"stationTriplet": "2057:AL:SCAN"}], "2000-01-01", "2023-12-31")


def test_scan_failed_rerun_leaves_stations_json_untouched(tmp_path):
    m = _load("snotel")
    st, data = _scan_site()
    m.run(tmp_path, session=Sess(awdb_site(st, data)), sleep=nosleep, network="SCAN")
    good = (tmp_path / "stations.json").read_text()
    assert "stationElements" in good
    def boom(u, h, p):  # failure at the data call of a later run
        if u.endswith("/data"):
            return Resp(status=403)
        return awdb_site(st, data)(u, h, p)
    (tmp_path / "scan_daily_000.csv").unlink()
    with pytest.raises(C.FetchError):
        m.run(tmp_path, session=Sess(boom), sleep=nosleep, network="SCAN")
    assert (tmp_path / "stations.json").read_text() == good


# ---- task 4: SCAN stations without stationElements ----
def _scan_route_2057(st, data, detail):
    """Network list carries every station's stationElements key (so a stale key must be removed); the per-batch
    metadata response for 2057 is rewritten by `detail`."""
    def route(u, h, p):
        if u.endswith("/stations") and "stationTriplets" not in p:
            return Resp(json_obj=[{k: v for k, v in x.items() if k != "active"} for x in st])
        r = awdb_site(st, data)(u, h, p)
        if "returnStationElements" in p:
            r = Resp(json_obj=[y for y in (detail(x) if x["stationTriplet"] == "2057:AL:SCAN" else x for x in r.json())
                               if y is not None])
        return r
    return route


@pytest.mark.parametrize("detail", [lambda x: {k: v for k, v in x.items() if k != "stationElements"},
                                    lambda x: {**x, "stationElements": None}], ids=["missing", "null"])
def test_scan_station_without_stationelements_downloaded_unaudited_and_listed(tmp_path, detail):
    m = _load("snotel")
    st, data = _scan_site()
    st.append({"stationTriplet": "2059:AL:SCAN", "networkCode": "SCAN", "stationElements": _scan_meta([-2, -8])})
    data.append({**data[0], "stationTriplet": "2059:AL:SCAN"})
    assert m.run(tmp_path, session=Sess(_scan_route_2057(st, data, detail)), sleep=nosleep, network="SCAN") == 0
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["stations_without_metadata"] == ["2057:AL:SCAN"]
    rows = list(csv.reader(open(tmp_path / "scan_daily_000.csv")))[1:]
    assert sorted((r[0], r[3]) for r in rows) == [("2057:AL:SCAN", "-2"), ("2057:AL:SCAN", "-4"),
                                                  ("2059:AL:SCAN", "-2"), ("2059:AL:SCAN", "-4")]
    assert man["expected_depths_without_series"] == ["2059:AL:SCAN:SMS:-8"]  # 2057's list-response depths not audited
    assert man["pairs_without_data"] == ["2058:AL:SCAN:SMS", "2057:AL:SCAN:SMS:-4", "2059:AL:SCAN:SMS:-4",
                                         "2059:AL:SCAN:SMS:-8"]
    js = {x["stationTriplet"]: x for x in json.loads((tmp_path / "stations.json").read_text())}
    assert "stationElements" not in js["2057:AL:SCAN"] and js["2059:AL:SCAN"]["stationElements"] == _scan_meta([-2, -8])
    assert js["2058:AL:SCAN"]["stationElements"] == []  # explicit empty list is valid metadata, not listed


def test_scan_station_absent_from_metadata_response_raises(tmp_path):
    m = _load("snotel")
    st, data = _scan_site()
    with pytest.raises(C.FetchError, match="absent from the station metadata"):
        m.run(tmp_path, session=Sess(_scan_route_2057(st, data, lambda x: None)), sleep=nosleep, network="SCAN")
    assert not (tmp_path / "stations.json").exists()
