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
            return Resp(body[s:], 206)
        return Resp(body)
    return f


# ---- fetch (Review Focus 1, 2) ----
def test_fetch_atomic_roundtrip(tmp_path):
    d = tmp_path / "a.bin"
    C.fetch("u", d, expect_bytes=len(DATA), sha256=hashlib.sha256(DATA).hexdigest(), session=Sess(Resp(DATA)))
    assert d.read_bytes() == DATA and not d.with_name("a.bin.part").exists()


def test_truncated_stream_never_becomes_dest_and_resumes(tmp_path):
    d = tmp_path / "a.bin"
    s = Sess(Resp(DATA, cut=3000), ranged(DATA))
    C.fetch("u", d, expect_bytes=len(DATA), session=s, sleep=nosleep)
    assert d.read_bytes() == DATA
    assert s.calls[1][1]["Range"] == "bytes=3000-"  # resumed, not restarted


def test_interrupted_job_rerun_resumes_and_complete_file_not_refetched(tmp_path):
    d = tmp_path / "a.bin"
    d.with_name("a.bin.part").write_bytes(DATA[:1000])
    s = Sess(ranged(DATA))
    C.fetch("u", d, expect_bytes=len(DATA), session=s)
    assert d.read_bytes() == DATA and s.calls[0][1]["Range"] == "bytes=1000-"
    s2 = Sess(Resp(b"WRONG"))
    C.fetch("u", d, expect_bytes=len(DATA), session=s2)
    assert s2.calls == []  # complete file: no request at all


def test_server_ignoring_range_restarts_from_zero(tmp_path):
    d = tmp_path / "a.bin"
    d.with_name("a.bin.part").write_bytes(b"junk-prefix")
    C.fetch("u", d, expect_bytes=len(DATA), session=Sess(Resp(DATA)))
    assert d.read_bytes() == DATA


def test_size_mismatch_deletes_part_and_raises(tmp_path):
    d = tmp_path / "a.bin"
    with pytest.raises(C.FetchError):
        C.fetch("u", d, expect_bytes=len(DATA) + 1, session=Sess(Resp(DATA)), retries=1)
    assert not d.exists()


def test_checksum_mismatch_raises(tmp_path):
    with pytest.raises(C.FetchError):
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
    C.fetch("u", tmp_path / "b", session=s, sleep=nosleep)
    assert (tmp_path / "b").read_bytes() == DATA


def test_get_json_rejects_html_with_200():
    with pytest.raises(C.FetchError, match="not JSON"):
        C.get_json("u", session=Sess(Resp(b"<html></html>")))


def test_manifest_roundtrip_and_sha_reuse(tmp_path):
    f = tmp_path / "f.bin"
    f.write_bytes(DATA)
    e = C.file_entry(f, "http://x/f.bin")
    assert e["sha256"] == hashlib.sha256(DATA).hexdigest() and e["bytes"] == len(DATA) and e["git_sha"]
    e2 = C.file_entry(f, "http://x/f.bin", previous={"bytes": len(DATA), "sha256": "reused"})
    assert e2["sha256"] == "reused"
    C.write_manifest(tmp_path, "s", "v1", [e])
    assert C.read_manifest_rows(tmp_path)["f.bin"]["bytes"] == len(DATA)


# ---- ESA CCI SM ----
def test_esacci_urls_and_run(tmp_path):
    m = _load("esacci_sm")
    import datetime as dt
    assert m.day_url(dt.date(2023, 1, 1)) == (
        "https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/COMBINED/v09.2/2023/"
        "ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-20230101000000-fv09.2.nc")
    assert len(list(m.days(2000, 2023))) == 8766
    s = Sess(Resp(b"\x89HDF" + b"0" * 100))
    assert m.run(tmp_path, 2000, 2000, limit=3, session=s) == 0
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert len(man["files"]) == 3 and man["version"] == "COMBINED v09.2" and man["failed"] == []


def test_esacci_failed_day_listed_and_exit_nonzero(tmp_path):
    m = _load("esacci_sm")
    assert m.run(tmp_path, 2000, 2000, limit=2, session=Sess(Resp(b"", 404))) == 1
    assert len(json.loads((tmp_path / "manifest.json").read_text())["failed"]) == 2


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
    def ts(site, vals):
        return {"sourceInfo": {"siteCode": [{"value": site}]}, "variable": {"noDataValue": -999999.0},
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


def test_nwis_run_csv_and_missing_gauge_reported(tmp_path):
    m = _load("nwis_camels")
    assert m.run(tmp_path, ["01013500", "09999999"], session=Sess(Resp(json_obj=_nwis_doc())), sleep=nosleep) == 0
    rows = list(csv.DictReader(open(tmp_path / "nwis_dv_000.csv")))
    assert [r["qualifiers"] for r in rows] == ["A", "P", "A e", "P Ice"]
    man = json.loads((tmp_path / "manifest.json").read_text())
    assert man["sites_without_data_this_run"] == ["09999999"] and man["start"] == "2015-01-01" and man["end"] == "2023-12-31"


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
def _awdb(unit="in"):
    el = lambda code, vals: {"stationElement": {"elementCode": code, "ordinal": 1, "storedUnitCode": unit},  # noqa: E731
                             "values": vals}
    return [{"stationTriplet": "1000:OR:SNTL", "data": [
        el("WTEQ", [{"date": "2023-01-01", "value": 18.4, "qcFlag": "V"}, {"date": "2023-01-02", "value": None}]),
        el("SNWD", [{"date": "2023-01-01", "value": 54, "qcFlag": "E"}])]}]


def test_snotel_inches_to_mm_recorded_and_raw_kept():
    m = _load("snotel")
    rows = m.rows_from_response(_awdb())
    assert m.IN_TO_MM == 25.4
    assert rows[0] == ["1000:OR:SNTL", "WTEQ", 1, "2023-01-01", 18.4, "467.3600", "V"]
    assert rows[1][4:] == [54, "1371.6000", "E"] and len(rows) == 2  # null value dropped, flags kept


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


# ---- TROPOMI SIF (Caltech) ----
def test_tropomi_year_selection_and_probe():
    m = _load("tropomi_sif_caltech")
    ent = {f"TROPO_SIF_ARCHIVE_{y}.tar.gz": {"key": f"TROPO_SIF_ARCHIVE_{y}.tar.gz", "size": 5,
                                             "links": {"content": "u/" + y}} for y in ("2018-2019", "2020", "2022")}
    assert [e["key"] for e in m.select(ent, [2019])] == ["TROPO_SIF_ARCHIVE_2018-2019.tar.gz"]
    assert len(m.select(ent, None)) == 3 and m.select(ent, [2023]) == []
    e = next(iter(ent.values()))
    assert m.probe(e, Sess(Resp(b"\x1f\x8b\x08rest", 206)))["gzip_magic"]
    with pytest.raises(C.FetchError):
        m.probe(e, Sess(Resp(b"<html>", 200)))


def test_tropomi_large_selection_needs_flag(tmp_path):
    m = _load("tropomi_sif_caltech")
    api = {"metadata": {"version": "1.0"}, "files": {"entries": {"TROPO_SIF_ARCHIVE_2020.tar.gz": {
        "key": "TROPO_SIF_ARCHIVE_2020.tar.gz", "size": int(70e9), "checksum": "md5:0" * 1,
        "links": {"content": "u"}}}}}
    with pytest.raises(SystemExit, match="allow-large"):
        m.run(tmp_path, session=Sess(Resp(json_obj=api)))
