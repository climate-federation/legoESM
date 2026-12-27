import hashlib
import io
import json
import pathlib
import sys
import tarfile

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench/download"))
import tropomi_sif_caltech as ts  # noqa: E402

# hand-computed ERA5 flat indices (row = (90 - lat) / 0.25, col = lon / 0.25 mod 1440, row * 1440 + col),
# deliberately in non-sorted store order
C_10N_20E, C_30S_140E, C_10N_20W = 320 * 1440 + 80, 480 * 1440 + 560, 320 * 1440 + 1360
LAND = np.array([C_30S_140E, C_10N_20W, C_10N_20E])
T0 = pd.Timestamp("1970-01-01")


def secs(day):
    return (pd.Timestamp(day) - T0).total_seconds()


def nc_bytes(tmp_path, rows):
    p = tmp_path / "x.nc"
    with netCDF4.Dataset(p, "w") as d:
        d.createDimension("TIME", len(rows))
        for v in ts.READ:
            var = d.createVariable(v, "f8" if v == "TIME" else "f4", ("TIME",), fill_value=-999.0)
            if v == "TIME":
                var.units = ts.TIME_UNITS
            var[:] = [r[v] for r in rows]
    return p.read_bytes()


def row(**kw):
    r = {"dcSIF": 1.0, "sif": 2.0, "cloud_fraction": 0.1, "sza": 30.0, "lat": 10.0, "lon": 20.0,
         "TIME": secs("2018-01-03")}
    r.update(kw)
    return r


def test_periods_are_modis_8day():
    s, e = ts.periods()
    assert len(s) == 3 * 46
    assert s[0] == pd.Timestamp("2018-01-01") and s[1] == pd.Timestamp("2018-01-09")
    assert s[45] == pd.Timestamp("2018-12-27") and e[45] == pd.Timestamp("2019-01-01")
    assert s[46] == pd.Timestamp("2019-01-01") and e[-1] == pd.Timestamp("2021-01-01")


def test_aggregate_screening(tmp_path):
    rows = [row(), row(dcSIF=-1.0, sif=-2.0, cloud_fraction=0.15),  # kept (negative, cloud at bound), mean 0
            row(lon=-20.0, dcSIF=5.0),                              # negative longitude wraps to col 1360
            row(cloud_fraction=0.2), row(sza=75.0),                 # cloud / sza rejected
            row(TIME=secs("2017-12-31T23:00")), row(lat=0.0, lon=0.0),  # outside window / not land
            row(dcSIF=-999.0),                                      # fill
            row(lat=-30.0, lon=140.0, TIME=secs("2018-01-10") + 0.346999884)]  # 2nd cell+period, sub-us time
    f = ts.read_nc(nc_bytes(tmp_path, rows), "x.nc")
    starts, _ = ts.periods()
    out = ts.aggregate(f, ts.land_lookup(LAND), starts)
    got = {(int(p), int(c)): (int(n), d, s) for p, c, n, d, s in
           zip(out["period"], out["cell"], out["count"], out["dcSIF"], out["sif"])}
    assert got == {(0, 2): (2, 0.0, 0.0), (0, 1): (1, 5.0, 2.0), (1, 0): (1, 1.0, 2.0)}


class _Resp:
    def __init__(self, data):
        self.status_code, self.raw = 200, io.BytesIO(data)


class _Session:
    def __init__(self, data):
        self.data, self.calls = data, 0

    def get(self, *a, **k):
        self.calls += 1
        return _Resp(self.data)


def nested_archive(tmp_path):
    def tar_of(members, gz):
        b = io.BytesIO()
        with tarfile.open(fileobj=b, mode="w:gz" if gz else "w") as t:
            for name, data in members:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                t.addfile(ti, io.BytesIO(data))
        return b.getvalue()
    inner = tar_of([("TROPO_SIF_2018-01-03_ungridded.nc", nc_bytes(tmp_path, [row()]))], gz=True)
    flat = nc_bytes(tmp_path, [row(dcSIF=3.0, sif=4.0, TIME=secs("2018-01-04"))])
    return tar_of([("TROPO_SIF_2018-01.tar.gz", inner), ("TROPO_SIF_2018-01-04_ungridded.nc", flat)], gz=True)


def entry(data, md5=None):
    return {"key": "TROPO_SIF_ARCHIVE_2018-2019.tar.gz", "size": len(data),
            "checksum": "md5:" + (md5 or hashlib.md5(data).hexdigest()), "links": {"content": "u"}}


def test_stream_publish_and_resume(tmp_path):
    data = nested_archive(tmp_path)
    e, pdir = entry(data), tmp_path / "s.zarr.partials"
    starts, ends = ts.periods()
    s = _Session(data)
    ts.stream_archive(e, pdir, ts.land_lookup(LAND), starts, s)
    v = json.loads((pdir / f"{e['key']}.verified.json").read_text())
    assert sorted(v["members"]) == ["TROPO_SIF_2018-01-04_ungridded.nc",
                                    "TROPO_SIF_2018-01.tar.gz/TROPO_SIF_2018-01-03_ungridded.nc"]
    ts.stream_archive(e, pdir, ts.land_lookup(LAND), starts, s)
    assert s.calls == 1  # verified archive is not re-streamed
    ts.publish(tmp_path / "s.zarr", pdir, [e], LAND, {}, starts, ends, "1.0")
    ds = xr.open_zarr(tmp_path / "s.zarr", consolidated=False)
    first = 2
    assert int(ds["count"][0, first]) == 2 and float(ds["dcSIF"][0, first]) == 2.0 and float(ds["sif"][0, first]) == 3.0
    assert int(ds["count"].sum()) == 2 and np.isnan(float(ds["dcSIF"][1, first]))


def test_md5_mismatch_deletes_partials(tmp_path):
    data = nested_archive(tmp_path)
    e, pdir = entry(data, md5="0" * 32), tmp_path / "p"
    with pytest.raises(ts.FetchError, match="md5"):
        ts.stream_archive(e, pdir, ts.land_lookup(LAND), ts.periods()[0], _Session(data))
    assert not (pdir / e["key"]).exists() and not (pdir / f"{e['key']}.verified.json").exists()


def test_rerun_replaces_partial_from_a_different_member(tmp_path):
    """A partial left by an interrupted run is reused only if its member MD5 matches the re-streamed member."""
    data = nested_archive(tmp_path)
    e, pdir = entry(data), tmp_path / "p"
    starts, _ = ts.periods()
    stale = {k: np.array(v) for k, v in {"period": [0], "cell": [2], "count": np.array([9], np.uint32),
                                         "dcSIF": [90.0], "sif": [90.0]}.items()}
    (pdir / e["key"]).mkdir(parents=True)
    npz = pdir / e["key"] / ts.partial_name("TROPO_SIF_2018-01.tar.gz/TROPO_SIF_2018-01-03_ungridded.nc")
    ts.save_atomic_npz(npz, {**stale, "src_md5": "0" * 32})
    ts.stream_archive(e, pdir, ts.land_lookup(LAND), starts, _Session(data))
    z = np.load(npz)
    assert z["count"].tolist() == [1] and z["dcSIF"].tolist() == [1.0]


def test_tar_ending_early_raises(tmp_path):
    good = io.BytesIO()
    with tarfile.open(fileobj=good, mode="w") as t:
        for name in ("a.nc", "b.nc"):
            ti = tarfile.TarInfo(name)
            ti.size = 4
            t.addfile(ti, io.BytesIO(b"abcd"))
    raw = bytearray(good.getvalue())
    raw[512 + 512 + 100: 512 + 512 + 108] = b"garbage!"  # second member's header mode field -> bad checksum
    import gzip
    with pytest.raises(ValueError, match="ended early"):
        ts._walk(tarfile.open(fileobj=io.BytesIO(gzip.compress(bytes(raw))), mode="r|gz"), lambda n, b: None)


class _Flaky(_Session):
    """First transfer is cut halfway (truncated gzip), the second is complete."""
    def get(self, *a, **k):
        self.calls += 1
        return _Resp(self.data[: len(self.data) // 2] if self.calls == 1 else self.data)


def test_dropped_stream_is_retried(tmp_path):
    data = nested_archive(tmp_path)
    e, pdir, s = entry(data), tmp_path / "p", _Flaky(data)
    ts.stream_with_retry(e, pdir, ts.land_lookup(LAND), ts.periods()[0], s, sleep=lambda x: None)
    assert s.calls == 2 and (pdir / f"{e['key']}.verified.json").exists()


def test_partial_names_do_not_collide():
    assert ts.partial_name("a/b.nc") != ts.partial_name("a__b.nc")
    assert ts.partial_name("caf\udce9.nc") != ts.partial_name("caf.nc")  # non-UTF-8 tar name (surrogateescape)


def test_disk_full_is_not_retried(tmp_path, monkeypatch):
    calls = []
    def boom(*a):
        calls.append(1)
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(ts, "stream_archive", boom)
    with pytest.raises(OSError):
        ts.stream_with_retry({"key": "k"}, tmp_path, None, None, None, sleep=lambda x: None)
    assert calls == [1]
