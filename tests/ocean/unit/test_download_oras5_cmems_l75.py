"""Direct test of ``scripts/data/download_oras5_cmems_l75.py`` (no network).

Synthetic 0.25-degree month through the builder's conservative remap: channel order, the
model-grid alignment (row 0 = 89.5S, column i centred on i degrees E -- the value stored at a
centre is the source mean ABOUT that centre, not 0.125 deg west/south of it), NaN on land,
the store/loader remap contract, and the day-file validator.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from legoesm.training import oras5_ocean as O  # noqa: E402
from scripts.data import download_oras5_cmems_l75 as dl  # noqa: E402

LAT = np.arange(-80.0, 90.001, 0.25)
LON = np.arange(-180.0, 180.0, 0.25)


def _month():
    nz = dl.NLEV
    lon2 = np.broadcast_to(LON, (LAT.size, LON.size))
    lat2 = np.broadcast_to(LAT[:, None], (LAT.size, LON.size))
    land = (lat2 > 10) & (lat2 < 20) & (lon2 > 30) & (lon2 < 40)       # a 10x10 deg island
    ds3, ds2 = {}, {}
    for n, v in enumerate(dl.VARS_3D):
        base = {"thetao": np.mod(lon2, 360.0), "so": lat2}.get(v, np.full(lon2.shape, float(n)))
        x = base[None, None] + 1000.0 * np.arange(nz)[None, :, None, None] + np.zeros((2, nz, 1, 1))
        x = np.where(land, np.nan, x)
        ds3[v] = xr.Dataset({f"{v}_oras": (("time", "depth", "latitude", "longitude"), x)},
                            coords={"time": np.array(["2000-01-01", "2000-01-02"], "M8[ns]"),
                                    "depth": np.arange(nz, dtype=float), "latitude": LAT,
                                    "longitude": LON})
    for n, v in enumerate(dl.VARS_2D):
        x = np.where(land, np.nan, np.full((2,) + lon2.shape, 10.0 + n))
        ds2[v] = xr.Dataset({f"{v}_oras": (("time", "latitude", "longitude"), x)},
                            coords={"time": ds3["thetao"].time, "latitude": LAT, "longitude": LON})
    return ds3, ds2


def test_day_stack_layout_and_alignment():
    ds3, ds2 = _month()
    a = dl.day_stack(ds3, ds2, 1, LAT, LON)
    assert a.shape == (304, 180, 360) and a.dtype == np.float32
    t = a[:75]                                    # thetao block: lon + 1000*k
    # column i = area mean over [i-0.5, i+0.5]: points i-0.5 and i+0.5 half each, so exactly i
    # (the old block remap gave i - 0.125)
    assert np.allclose(t[0, 100, 200], 200.0, atol=1e-4)
    assert np.allclose(t[7, 100, 200], 7000 + 200.0, atol=1e-3)
    s = a[75:150]                                 # so block: lat; row 100 = 10.5N
    assert np.allclose(s[0, 100, 200], 10.5, atol=1e-3)
    assert np.allclose(a[150, 100, 200], 2.0) and np.allclose(a[225, 100, 200], 3.0)
    assert np.allclose(a[300:, 100, 200], [10, 11, 12, 13])
    assert np.isnan(a[:, 105, 35]).all()          # inside the island
    assert np.isnan(a[:, 5, 200]).all()           # south of 80S: no source
    assert np.isfinite(a[:, 95, 200]).all()
    assert np.allclose(a[150, 100, [0, 359]], 2.0)          # seam columns wrap, both filled
    assert np.allclose(s[0, 100, [0, 359]], 10.5, atol=1e-3)
    # conservative, sin(lat) area: row 100 = [10, 11] overlaps the 0.25-degree cells centred at
    # 10.0 and 11.0 by an eighth of a degree each and 10.25..10.75 fully
    edges = [(10.0, 10.125), (10.125, 10.375), (10.375, 10.625), (10.625, 10.875), (10.875, 11.0)]
    wts = np.array([np.sin(np.deg2rad(e1)) - np.sin(np.deg2rad(e0)) for e0, e1 in edges])
    want = np.sum(wts * np.array([10.0, 10.25, 10.5, 10.75, 11.0])) / wts.sum()
    assert abs(float(s[0, 100, 200]) - want) < 2e-6, (s[0, 100, 200], want)
    # partial land: column 30 at 15.5N = [29.5, 30.5]; the island is lon > 30, so the source
    # cells at 30.25 and 30.5 are NaN and the mean is over 29.5 (half), 29.75 and 30 -- the old
    # block remap gave 29.75
    assert abs(float(t[0, 105, 30]) - (0.5 * 29.5 + 29.75 + 30.0) / 2.5) < 1e-5, t[0, 105, 30]


def test_loader_refuses_a_store_not_remapped_onto_the_model_centres(tmp_path):
    lat_c, lon_c = dl.LAT_C, dl.LON_C
    meta = {"depths_m": [1.0], "lat_centres": list(lat_c), "lon_centres": list(lon_c),
            "remap": O.REMAP}
    (tmp_path / "meta.json").write_text(__import__("json").dumps(meta))
    O.check_grid(tmp_path, lat_c, lon_c)
    with pytest.raises(ValueError, match="centres differ"):
        O.check_grid(tmp_path, lat_c, lon_c + 0.5)
    meta["remap"] = "S2S_model s2s.cmems._block_index/_remap, lat0=-89.5 lon0=0.0"  # old store
    (tmp_path / "meta.json").write_text(__import__("json").dumps(meta))
    with pytest.raises(ValueError, match="rebuild it"):
        O.check_grid(tmp_path, lat_c, lon_c)


def test_month_span_and_validator(tmp_path):
    assert dl.month_span(0) == ("1993-01-01", "1993-01-31")
    assert dl.month_span(361) == ("2023-02-01", "2023-02-28")
    assert dl.month_span(37) == ("1996-02-01", "1996-02-29")
    good, bad = tmp_path / "g.npy", tmp_path / "b.npy"
    np.save(good, np.zeros((dl.NCHAN, 180, 360), np.float32))
    np.save(bad, np.zeros((dl.NCHAN, 180, 360), np.float64))
    nan = tmp_path / "n.npy"
    np.save(nan, np.full((dl.NCHAN, 180, 360), np.nan, np.float32))
    assert dl.done_ok(good) and not dl.done_ok(bad) and not dl.done_ok(tmp_path / "none.npy")
    assert not dl.done_ok(nan)
    assert len(dl.channel_names(np.arange(75.0))) == dl.NCHAN
