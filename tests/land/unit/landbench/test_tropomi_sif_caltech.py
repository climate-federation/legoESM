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
from modis_lai import era5_cell  # noqa: E402

LAND = np.array(sorted({int(era5_cell(10.0, 20.0)), int(era5_cell(-30.0, 140.0))}))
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
    rows = [row(), row(dcSIF=-1.0, sif=-2.0),                     # kept (negative kept), same cell -> mean 0
            row(cloud_fraction=0.2), row(sza=75.0),                 # cloud / sza rejected
            row(TIME=secs("2017-12-31T23:00")), row(lat=0.0, lon=0.0),  # outside window / not land
            row(dcSIF=-999.0),                                      # fill
            row(lat=-30.0, lon=140.0, TIME=secs("2018-01-10"))]     # second cell, second period
    f = ts.read_nc(nc_bytes(tmp_path, rows), "x.nc")
    starts, _ = ts.periods()
    out = ts.aggregate(f, ts.land_lookup(LAND), starts)
    got = {(int(p), int(c)): (int(n), d, s) for p, c, n, d, s in
           zip(out["period"], out["cell"], out["count"], out["dcSIF"], out["sif"])}
    first = int(np.searchsorted(LAND, era5_cell(10.0, 20.0)))
    second = int(np.searchsorted(LAND, era5_cell(-30.0, 140.0)))
    assert got == {(0, first): (2, 0.0, 0.0), (1, second): (1, 1.0, 2.0)}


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
    assert sorted(v["members"]) == ["TROPO_SIF_2018-01-03_ungridded.nc", "TROPO_SIF_2018-01-04_ungridded.nc"]
    ts.stream_archive(e, pdir, ts.land_lookup(LAND), starts, s)
    assert s.calls == 1  # verified archive is not re-streamed
    ts.publish(tmp_path / "s.zarr", pdir, [e], LAND, {}, starts, ends, "1.0")
    ds = xr.open_zarr(tmp_path / "s.zarr", consolidated=False)
    first = int(np.searchsorted(LAND, era5_cell(10.0, 20.0)))
    assert int(ds["count"][0, first]) == 2 and float(ds["dcSIF"][0, first]) == 2.0 and float(ds["sif"][0, first]) == 3.0
    assert int(ds["count"].sum()) == 2 and np.isnan(float(ds["dcSIF"][1, first]))


def test_md5_mismatch_deletes_partials(tmp_path):
    data = nested_archive(tmp_path)
    e, pdir = entry(data, md5="0" * 32), tmp_path / "p"
    with pytest.raises(ts.FetchError, match="md5"):
        ts.stream_archive(e, pdir, ts.land_lookup(LAND), ts.periods()[0], _Session(data))
    assert not (pdir / e["key"]).exists() and not (pdir / f"{e['key']}.verified.json").exists()
