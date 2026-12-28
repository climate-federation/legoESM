"""River target: which days count, units, months, outlines on the ERA5 cells, from made-up files of both agencies."""
import json
import pathlib
import sqlite3
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest
import shapefile
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import runoff_rivers as rr  # noqa: E402

US, CA, OFF, SMALL, TIDE, MEXICO = "01234567", "05AB001", "07654321", "00000009", "08888888", "10037"
ASKED = [SMALL, US, OFF, TIDE]
BOX = {US: (-100.125, 40.125, -99.625, 40.625), CA: (-110.0, 50.0, -109.0, 50.5), OFF: (-90.0, 40.0, -89.0, 41.0), SMALL: (-95.0, 40.0, -94.9, 40.1), TIDE: (-105.0, 45.0, -104.5, 45.5), MEXICO: (-100.0, 40.0, -99.0, 41.0)}
KM2 = {k: (x1 - x0) * (y1 - y0) * np.cos(np.deg2rad((y0 + y1) / 2)) * 111.195 ** 2 for k, (x0, y0, x1, y1) in BOX.items()}
MARCH = pd.date_range("2000-03-01", "2000-03-31")


def test_straight_runs():
    t = np.arange(40.0)
    slope, short = np.full(40, 5.0), np.full(40, 5.0)
    slope[10:20], short[10:19] = 7 + t[:10], 7 + t[:9]
    slope[20:], short[19:] = 30 + 3 * np.sin(t[20:]), 30 + 3 * np.sin(t[19:])
    x = np.stack([slope, 2000 - slope / 10, short, np.full(40, 5.0), np.zeros(40), 9 * 0.98 ** t, np.where(t == 14, np.nan, slope)], 1)
    s = rr.straight(x)
    assert np.flatnonzero(s[:, 0]).tolist() == list(range(10, 20)) == np.flatnonzero(s[:, 1]).tolist()  # ten days on a line, however flat; nine are not enough
    assert not s[:, 2:].any()  # constant, dry, a natural recession, a line with a gap: all stay
    bent = lambda r: 50 + np.cumsum(r ** np.arange(12.0))[:, None]  # noqa: E731  steps that grow by the factor r
    assert rr.straight(bent(1.0005)).all() and not rr.straight(bent(1.005)).any()


def test_months():
    day = pd.date_range("2001-02-01", "2001-03-31")
    x = pd.DataFrame({"a": np.arange(59.0), "b": np.arange(59.0)}, day)
    x.iloc[[0, 1], 0], x.iloc[[0, 1, 2], 1] = np.nan, np.nan  # 26 of 28 days are enough, 25 are not
    m, valid = rr.monthly(x)
    assert m.iloc[0].tolist()[0] == np.arange(2, 28).mean() and np.isnan(m.iloc[0, 1]) and m.iloc[1].tolist() == [43, 43]
    assert valid[:3, 0].tolist() == [False, False, True] and not valid[:28, 1].any() and valid[28:].all()


def test_shares():
    cell, km2 = rr.shares({"type": "Polygon", "coordinates": [[(-100.125, 40.125), (-99.625, 40.125), (-99.625, 40.625), (-100.125, 40.625), (-100.125, 40.125)]]})
    lat, lon = 90 - cell // 1440 / 4, cell % 1440 / 4
    assert sorted(zip(lat, lon)) == [(40.25, 260.0), (40.25, 260.25), (40.5, 260.0), (40.5, 260.25)]
    assert km2 == pytest.approx(0.0625 * np.cos(np.deg2rad(lat)) * 111.195 ** 2, rel=1e-4)
    west = rr.shares({"type": "Polygon", "coordinates": [[(-0.5, 0.0), (0.5, 0.0), (0.5, 0.1), (-0.5, 0.1), (-0.5, 0.0)]]})[0]
    assert sorted(west % 1440) == [0, 1, 2, 1438, 1439]  # across the meridian of Greenwich


@pytest.fixture
def root(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    monkeypatch.setattr(rr, "ROOT", str(tmp_path))
    monkeypatch.setattr(rr, "RAW", raw)
    monkeypatch.setattr(rr, "DAYS", pd.date_range("2000-01-01", "2000-12-31"))
    monkeypatch.setattr(rr, "TEST", "2000-08-01")
    sets = {"hysets": (US, CA, SMALL), "camels": (US, OFF, TIDE, MEXICO)}
    for s, ids in sets.items():
        a, o = raw / f"caravan_outlines/attributes/{s}", raw / f"caravan_outlines/shapefiles/{s}"
        a.mkdir(parents=True), o.mkdir(parents=True)
        pd.DataFrame({"gauge_id": [f"{s}_{i}" for i in ids], "gauge_lat": [BOX[i][1] for i in ids], "gauge_lon": [BOX[i][0] for i in ids], "area": [max(KM2[i], 950) for i in ids]}).to_csv(a / f"attributes_other_{s}.csv", index=False)
        pd.DataFrame({"gauge_id": [f"{s}_{i}" for i in ids], "dor_pc_pva": [100] * len(ids)}).to_csv(a / f"attributes_hydroatlas_{s}.csv", index=False)
        with shapefile.Writer(str(o / f"{s}_basin_shapes"), shapeType=shapefile.POLYGON) as w:
            w.field("gauge_id", "C", 40)
            for i in ids:
                x0, y0, x1, y1 = BOX[i] if s == "hysets" or i != US else (0, 0, 1, 1)  # the CAMELS outline of US is not the one to take
                w.poly([[(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]])
                w.record(f"{s}_{i}")
    n = raw / "nwis_rivers"
    n.mkdir()
    rows = [[i, str(d.date()), 100 + k % 3, "A", 1] for i in ASKED for k, d in enumerate(rr.DAYS)]
    late = {f"{US} 2000-04-{d:02d}": q for d, q in ((1, "A e"), (2, "P"), (3, "A [4]"))}  # 27 of 30 days left
    ramp = {str(d.date()): 200 + 7 * k for first in ("2000-07-27", "2000-09-05") for k, d in enumerate(pd.date_range(first, periods=10))}  # the first one crosses into the test years
    rows = [[a, b, 9e5 if f"{a} {b}" in late else ramp.get(b, v), late.get(f"{a} {b}", q), m] for a, b, v, q, m in rows]
    next(r for r in rows if r[:2] == [TIDE, "2000-10-10"])[2] = -0.5  # the river turns once
    rows += [[US, "2000-05-04", 77, "A", 2], [US, "2000-05-05", 102, "A", 2]]  # a second method: another value (neither counts), the same value
    pd.DataFrame(rows, columns=rr.nwis.HEADER).to_csv(n / "nwis_dv_000.csv", index=False)
    rr.write_manifest(n, "test", "1", [{"file": "nwis_dv_000.csv", "sha256": rr.sha256_file(n / "nwis_dv_000.csv"), "sites": ASKED}], start="2000-01-01", end="2000-12-31", parameterCd="00060", statCd="00003")
    pd.DataFrame({"site_no": ASKED, "drain_area_va": [KM2[k] / 1.609344 ** 2 * {US: 1.105, OFF: 1.12}.get(k, 1) for k in ASKED]}).to_csv(n / "sites.tsv", sep="\t", index=False)
    (raw / "hydat").mkdir()
    db = sqlite3.connect(tmp_path / "x.sqlite3")
    flow = {"STATION_NUMBER": CA, "YEAR": 2000}
    months = [{**flow, "MONTH": m, **{f"FLOW{k}": 50.0 if k <= pd.Period(f"2000-{m}").days_in_month else None for k in range(1, 32)}, **{f"FLOW_SYMBOL{k}": None for k in range(1, 32)}} for m in (3, 4, 7, 8)]
    months[3].update({f"FLOW{k}": 0.0 for k in range(1, 32)})  # a dry month
    months[0].update(FLOW1=0.0, FLOW_SYMBOL1="D", FLOW2=9e5, FLOW_SYMBOL2="E", FLOW3=9e5, FLOW_SYMBOL3="A", FLOW4=9e5, FLOW_SYMBOL4="B", FLOW_SYMBOL5="")
    months[1].update({f"FLOW_SYMBOL{k}": "B" for k in range(1, 5)})  # 26 of 30 days: no April
    pd.DataFrame(months).to_sql("DLY_FLOWS", db, index=False)
    pd.DataFrame({"STATION_NUMBER": [CA], "DRAINAGE_AREA_GROSS": [KM2[CA]]}).to_sql("STATIONS", db, index=False)
    db.close()
    with zipfile.ZipFile(raw / "hydat" / rr.HYDAT.rsplit("/", 1)[1], "w") as z:
        z.write(tmp_path / "x.sqlite3", "Hydat.sqlite3")
    lat, lon = (x.ravel() for x in np.meshgrid(np.arange(39, 52, 0.25), np.arange(-112, -88, 0.25), indexing="ij"))
    cell = np.sort(((90 - lat) * 4 * 1440 + lon % 360 * 4).astype(int))
    cell = cell[cell != rr.shares(rr.outlines(rr.gauges())[CA])[0][0]]  # a cell of the Canadian basin is no land
    monkeypatch.setattr(rr.ed, "era5_land", lambda p: (cell[::-1], {"land": "test"}))
    monkeypatch.setattr(rr.ws, "glacier_share", lambda d, c: d.assign(x=c[d.land_cell]).groupby("mascon").x.max())  # not a glacier: which cells it is asked for
    return tmp_path


def test_store(root):
    rr.main(["build", "--store", str(root / "s.zarr")])
    g = xr.open_zarr(root / "s.zarr", consolidated=False).load()
    assert g.gauge.values.tolist() == [US, CA] and g.country.values.tolist() == ["US", "CA"]  # one basin too small, one 12 % off the stated area, one with a tide
    assert g.area.values == pytest.approx([KM2[US], KM2[CA]], rel=1e-3)
    u, c = g.runoff.sel(cell=0).to_series(), g.runoff.sel(cell=1).to_series()
    mm = lambda q, k: q * 86400 / KM2[k] / 1000  # noqa: E731
    at = {pd.Timestamp(t).month: t for t in g.time.values}
    k = np.arange(366) % 3
    may = [100 + k[i] for i, d in enumerate(rr.DAYS) if d.month == 5 and d.day != 4]
    april = [100 + k[i] for i, d in enumerate(rr.DAYS) if d.month == 4 and d.day > 3]
    assert u[at[5]] == pytest.approx(mm(np.mean(may) * 0.3048 ** 3, US), rel=1e-3) and u[at[4]] == pytest.approx(mm(np.mean(april) * 0.3048 ** 3, US), rel=1e-3)
    assert c[at[3]] == pytest.approx(mm(50 * 27 / 28, CA), rel=1e-3) and c[at[7]] == pytest.approx(mm(50, CA), rel=1e-3) and c[at[8]] == 0 and c.notna().sum() == 3
    assert np.isnan(zarr.open_group(root / "s.zarr", mode="r")["runoff"].fill_value)  # 0 is a value, not a gap
    v = g.valid.sel(day=MARCH).values
    assert g.valid.sel(cell=0, day=["2000-05-03", "2000-05-04", "2000-05-05"]).values.tolist() == [1, 0, 1]
    assert g.valid.sel(cell=0, day=slice("2000-07-01", "2000-08-31")).values.all() and np.isnan(u[at[9]])  # a line through the end of the training years stays; the other one takes September away
    assert g.glacier.values.tolist() == g.land_cell.max("part").values.tolist()
    assert v[:6, 1].tolist() == [1, 0, 0, 0, 1, 1] and v[:, 0].all() and g.valid.sel(day="2000-04").values[:, 1].sum() == 0
    assert g.period_start.values[2] == np.datetime64("2000-03-01") and g.period_end.values[2] == np.datetime64("2000-04-01")
    _, km2 = rr.shares(rr.outlines(rr.gauges())[CA])
    assert g.weight.values[0].sum() == pytest.approx(1) and g.weight.values[1].sum() == pytest.approx(1 - km2[0] / km2.sum()) and km2[0] > 0.03 * km2.sum() and (g.land_cell.values[0][g.weight.values[0] == 0] == -1).all()
    rr.check(root / "s.zarr", n=1)
    def day_lost(b):
        b.valid.values[125, 0] = 0
        b.runoff.values[4, 0] = mm(np.mean([100 + k[i] for i in range(121, 152) if i not in (124, 125)]) * 0.3048 ** 3, US)

    def cell_lost(b):
        b.weight.values[:, 0] = 0
    for name, change in (("runoff", lambda b: b.runoff.values.__imul__(1.001)), ("weight", lambda b: b.weight.values.__imul__(0.9)), ("shave", lambda b: b.weight.values.__imul__(0.985)), ("moved", lambda b: b.weight.values.__setitem__((1, slice(0, 6)), np.roll(b.weight.values[1, :6], 1))), ("day", day_lost), ("mask", lambda b: b.valid.values.__setitem__((125, 0), 0)), ("number", lambda b: b.days.values.__iadd__(1)), ("cell", cell_lost)):
        bad = g.copy(deep=True)
        change(bad)
        bad.to_zarr(root / f"{name}.zarr", consolidated=False)
        with pytest.raises(RuntimeError, match="differ"):
            [rr.check(root / f"{name}.zarr", n=1, seed=s) for s in range(4)]


def test_incomplete_download(root):
    n = root / "raw/nwis_rivers"
    assert len(rr.batches(ASKED)) == 1
    with pytest.raises(ValueError, match="not the finished download"):
        rr.batches([*ASKED, "09999999"])
    m = json.loads((n / "manifest.json").read_text())
    for k, other in (("start", "2015-01-01"), ("end", "2000-06-30"), ("statCd", "00001"), ("parameterCd", "00065")):
        (n / "manifest.json").write_text(json.dumps({**m, k: other}))
        with pytest.raises(ValueError, match="not the finished download"):
            rr.batches(ASKED)
    (n / "manifest.json").write_text(json.dumps(m))
    (n / "sites.tsv").write_text(f"site_no\tdrain_area_va\n{US}\t100\n")
    with pytest.raises(ValueError, match="other gauges"):
        rr.united_states(ASKED)
    (n / "nwis_dv_001.csv").write_text("left over")
    with pytest.raises(ValueError, match="not the finished download"):
        rr.batches(ASKED)
    (n / "nwis_dv_001.csv").unlink()
    (n / "nwis_dv_000.csv").write_text("cut")
    with pytest.raises(ValueError, match="not the finished download"):
        rr.batches(ASKED)


def test_candidates(root):
    g = rr.gauges()
    assert g.index.tolist() == sorted([CA, *ASKED]) and g.set[US] == "hysets"  # a gauge in both sets once
    p = root / "raw/caravan_outlines/attributes/hysets/attributes_hydroatlas_hysets.csv"
    d = pd.read_csv(p)
    d.loc[d.gauge_id == f"hysets_{CA}", "dor_pc_pva"] = 101  # 10.1 %
    d.to_csv(p, index=False)
    assert CA not in rr.gauges().index


def test_damaged_archive(tmp_path):
    p = tmp_path / "a.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x", b"river" * 100)
    rr.whole(p)
    p.write_bytes(p.read_bytes().replace(b"riverriver", b"riverRiver", 1))
    with pytest.raises(ValueError, match="x is damaged"):
        rr.whole(p)


def test_fetch(root, monkeypatch):
    raw, asked = root / "raw", []
    (raw / "caravan_outlines/done").write_text("")
    (raw / "nwis_rivers/sites.tsv").unlink()
    monkeypatch.setattr(rr, "fetch", lambda url, dest, session, validate: asked.append(url) or validate(dest) or dest)
    monkeypatch.setattr(rr.nwis, "run", lambda out, ids, a, b, session=None: asked.append((ids, a, b)))
    text, last = "# comment\nagency_cd\tsite_no\tdrain_area_va\n5s\t15s\t8s\n", [3]
    monkeypatch.setattr(rr, "get_json", lambda url, params, session=None, as_text=False: text + "".join(f"USGS\t{s}\t{a}\n" for s, a in list(zip(params["sites"].split(","), ("10.5", "", "7", "8")))[:last[0]]))
    with pytest.raises(ValueError, match=f"no site record for .'{TIDE}'"):
        rr.main(["fetch"])
    asked.clear(), last.__setitem__(0, 4)
    rr.main(["fetch"])
    assert asked == [rr.HYDAT, (ASKED, "2000-01-01", "2000-12-31")]
    assert (raw / "nwis_rivers/sites.tsv").read_text().splitlines() == ["site_no\tdrain_area_va", f"{SMALL}\t10.5", f"{US}\t", f"{OFF}\t7", f"{TIDE}\t8"]
    assert json.loads((raw / "hydat/manifest.json").read_text())["source"] == "hydat"
