"""Unit tests for the HWSD2 SMU->soil-property join and soil aggregation.

The SHARE-weighted component reduction and the missing-data (-9) masking are
tested on a synthetic attribute table; a small synthetic raster exercises the
full lookup->aggregate path.  No real HWSD files required.
"""

import numpy as np
import pandas as pd
import pytest

from legoesm.land.surface_data.sources.hwsd2 import (
    build_smu_lookup,
    aggregate_hwsd2_soil,
    read_hwsd2_layers,
    SmuLookup,
    _PROP_NAMES,
)
from legoesm.land.surface_data.raster import EnviBilHeader, write_envi_bil, open_bil_memmap


def _toy_layers():
    # SMU 5, layer D1: two components -> SHARE-weighted; BULK of comp 2 is missing.
    # SMU 7, layer D1: single component.  SMU 5 D2 present, others absent.
    rows = [
        # smu, seq, share, layer, sand, clay, orgc, bulk
        (5, 1, 70, "D1", 80, 10, 1.0, 1.40),
        (5, 2, 30, "D1", 40, 30, 2.0, -9.0),     # BULK missing for this component
        (5, 1, 100, "D2", 50, 20, 0.5, 1.30),
        (7, 1, 100, "D1", 20, 60, 3.0, 1.10),
        (9, 1, 100, "D1", -9, -9, -9.0, -9.0),   # SMU with all-missing texture (-9)
        (11, 1, 100, "D1", -5, -5, -5.0, -5.0),  # non-soil unit (water/ice, code -5)
    ]
    return pd.DataFrame(
        rows,
        columns=["HWSD2_SMU_ID", "SEQUENCE", "SHARE", "LAYER",
                 "SAND", "CLAY", "ORG_CARBON", "BULK"],
    ).assign(COARSE=0.0)


def test_share_weighted_join_and_missing():
    lut = build_smu_lookup(_toy_layers())
    assert isinstance(lut, SmuLookup)
    assert lut.prop_names == _PROP_NAMES
    s, c, o, b, m = range(5)               # sand, clay, organic carbon, bulk density, organic matter

    # SMU 5, D1 sand = (70*80 + 30*40)/100 = 68 ; clay = (70*10+30*30)/100 = 16
    assert np.isclose(lut.table[5, 0, s], 68.0)
    assert np.isclose(lut.table[5, 0, c], 16.0)
    # BULK: comp 2 missing (-9) -> only comp 1 counts -> 1.40 g/cm3 -> 1400 kg/m3
    assert np.isclose(lut.table[5, 0, b], 1400.0)
    # organic = (70*1 + 30*2)/100 = 1.3 %
    assert np.isclose(lut.table[5, 0, o], 1.3, atol=1e-5)
    # organic matter: comp 2 has no density and does not count -> 1 % of 1400 kg/m3, 58 % carbon
    assert np.isclose(lut.table[5, 0, m], 0.01 * 1400.0 / 0.58)
    # SMU 7 D1 single comp
    assert np.isclose(lut.table[7, 0, s], 20.0)
    # SMU 5 D2 present, D3.. absent -> NaN
    assert np.isclose(lut.table[5, 1, s], 50.0)
    assert np.isnan(lut.table[5, 2, s])
    # SMU 9: all texture missing -> NaN (not -9 leaking through)
    assert np.isnan(lut.table[9, 0, s])
    # SMU 11: non-soil code -5 also masked -> NaN (no negative leaks into means)
    assert np.isnan(lut.table[11, 0, s])
    assert np.isnan(lut.table[11, 0, b])
    # index 0 forced NaN (out-of-range gather sentinel)
    assert np.isnan(lut.table[0, 0, s])


def test_wrb_negative_codes_filled_or_masked():
    # Arenosol (AR, code -4) -> filled to sandy; Open Water (WR, -1) -> stays NaN.
    rows = [
        (20, 1, 100, "D1", -4, -4, -4.0, -4.0, "AR"),   # sandy fill
        (21, 1, 100, "D1", -1, -1, -1.0, -1.0, "WR"),   # water -> no soil
        (22, 1, 100, "D1", -3, -3, -3.0, -3.0, "LP"),   # leptosol fill
    ]
    df = pd.DataFrame(rows, columns=[
        "HWSD2_SMU_ID", "SEQUENCE", "SHARE", "LAYER",
        "SAND", "CLAY", "ORG_CARBON", "BULK", "WRB2"]).assign(COARSE=-9.0)
    lut = build_smu_lookup(df)
    s, b = 0, 3
    # AR -> representative sand (92) and bulk 1.55 g/cm3 -> 1550 kg/m3
    assert np.isclose(lut.table[20, 0, s], 92.0)
    assert np.isclose(lut.table[20, 0, b], 1550.0, atol=1.0)
    # WR (open water) -> no soil -> NaN
    assert np.isnan(lut.table[21, 0, s])
    # LP (leptosol) -> filled (not NaN), sandier-loam
    assert np.isclose(lut.table[22, 0, s], 45.0)


def _toy_raster(tmp_path, res=1.0):
    n_lat, n_lon = int(180 / res), int(360 / res)
    hdr = EnviBilHeader(
        nrows=n_lat, ncols=n_lon, nbands=1, dtype=np.dtype("<u2"), nodata=65535.0,
        ulxmap=-180.0 + 0.5 * res, ulymap=90.0 - 0.5 * res, xdim=res, ydim=res,
        layout="BIL",
    )
    smu = np.full((n_lat, n_lon), 65535, dtype="<u2")
    smu[40:60, 100:140] = 5          # a block of SMU 5
    smu[40:60, 140:180] = 7          # adjacent block of SMU 7
    bil = str(tmp_path / "toy_smu.bil")
    write_envi_bil(bil, smu, hdr)
    return bil


def test_aggregate_hwsd2_soil_maps_lookup_values(tmp_path):
    lut = build_smu_lookup(_toy_layers())
    bil = _toy_raster(tmp_path, res=1.0)
    soil = aggregate_hwsd2_soil(bil, lut, res_deg=2.0, coarse_rows_per_chunk=10)

    assert soil["sand_pct"].shape == (7, 90, 180)        # (n_layer, nlat, nlon)
    mm, hdr = open_bil_memmap(bil)
    # A coarse cell fully inside the SMU-5 block must read SMU-5's D1 sand (68).
    # fine block rows 40:60, cols 100:140 -> coarse (res 2) rows 20:30, cols 50:70.
    assert np.isclose(soil["sand_pct"][0, 25, 55], 68.0)
    assert np.isclose(soil["bulk_density"][0, 25, 55], 1400.0)
    # SMU-7 region
    assert np.isclose(soil["sand_pct"][0, 25, 80], 20.0)
    # ocean stays NaN; soil-data fraction is 0 there, 1 inside the blocks
    assert np.isnan(soil["sand_pct"][0, 0, 0])
    assert np.isclose(soil["soil_data_frac"][25, 55], 1.0)
    assert np.isclose(soil["soil_data_frac"][0, 0], 0.0)


_PEAT, _MINERAL = (40.0, 0.2), (1.0, 1.4)          # organic carbon [%], bulk density [g/cm3]
_HALF_PEAT = 0.5 * (0.40 * 200.0 + 0.01 * 1400.0) / 0.58            # 81.0 kg/m3 of organic matter


def _soils(*rows):
    """(map unit, share, layer, carbon, bulk, stones, group) -> the columns the builder reads."""
    unit, share, layer, carbon, bulk, coarse, wrb = zip(*rows)
    return pd.DataFrame(dict(HWSD2_SMU_ID=unit, SEQUENCE=1, SHARE=share, LAYER=layer, SAND=40.0, CLAY=20.0,
                             ORG_CARBON=carbon, BULK=bulk, COARSE=coarse, WRB2=wrb))


@pytest.mark.parametrize("where", ["one map unit", "two map units of a cell"])
def test_half_peat_half_mineral_soil(tmp_path, where):
    """Light peat beside heavy mineral soil: carbon times density per soil, then the mean (#3455)."""
    second = 5 if where == "one map unit" else 7
    lut = build_smu_lookup(_soils((5, 50, "D1", *_PEAT, 0.0, "HS"), (second, 50, "D1", *_MINERAL, 0.0, "CM")))
    hdr = EnviBilHeader(nrows=180, ncols=360, nbands=1, dtype=np.dtype("<u2"), nodata=65535.0, ulxmap=-179.5,
                        ulymap=89.5, xdim=1.0, ydim=1.0, layout="BIL")
    smu = np.full((180, 360), 5, dtype="<u2")
    smu[:, 1::2] = second                                    # every coarse cell holds half of each
    bil = str(tmp_path / "s.bil")
    write_envi_bil(bil, smu, hdr)
    soil = {k: v[0] for k, v in aggregate_hwsd2_soil(bil, lut, res_deg=2.0, coarse_rows_per_chunk=10).items()
            if k in _PROP_NAMES}
    np.testing.assert_allclose(soil["organic_matter_kg_m3"], _HALF_PEAT, rtol=1e-5)
    np.testing.assert_allclose(soil["organic_carbon_pct"], 20.5, rtol=1e-5)       # the means are as they were
    np.testing.assert_allclose(soil["bulk_density"], 800.0, rtol=1e-5)
    assert (soil["organic_carbon_pct"] / 100.0 * soil["bulk_density"] / 0.58 > 3.4 * _HALF_PEAT).all()


def test_no_organic_matter_in_stones_and_below_the_soil():
    lut = build_smu_lookup(_soils(
        (5, 100, "D1", *_MINERAL, 25.0, "CM"),              # a quarter stones
        (6, 60, "D3", *_MINERAL, 0.0, "CM"), (6, 40, "D3", -7.0, -7.0, -7.0, "LP"),   # 40 % ends above this layer
        (8, 100, "D3", -7.0, -7.0, -7.0, "CR"),
        (9, 50, "D1", *_MINERAL, 0.0, "CM"), (9, 50, "D1", -1.0, -1.0, -1.0, "WR"),   # water is no soil: left out
        (10, 100, "D1", -4.0, -4.0, -4.0, "AR"),            # dunes: the representative soil of the group
        (12, 50, "D1", *_MINERAL, 0.0, "CM"), (12, 50, "D1", np.nan, -4.0, -4.0, "AR"),   # the code in one column only
        (13, 50, "D3", *_MINERAL, 0.0, "CM"), (13, 50, "D3", np.nan, -7.0, -7.0, "LP"),
        (11, 100, "D1", 1.0, 1.4, -9.0, "CM")))             # stones not known: no density
    m, whole = _PROP_NAMES.index("organic_matter_kg_m3"), 0.01 * 1400.0 / 0.58
    np.testing.assert_allclose([lut.table[5, 0, m], lut.table[6, 2, m], lut.table[8, 2, m], lut.table[9, 0, m],
                                lut.table[10, 0, m], lut.table[12, 0, m], lut.table[13, 2, m], lut.table[11, 0, m]],
                               [0.75 * whole, 0.6 * whole, 0.0, whole, 0.003 * 1550.0 / 0.58,
                                0.5 * (whole + 0.003 * 1550.0 / 0.58), 0.5 * whole, np.nan], rtol=1e-6)


def test_layers_from_sqlite_and_csv_are_the_same(tmp_path):
    import sqlite3
    from contextlib import closing
    df = _soils((5, 50, "D1", *_PEAT, 0.0, "HS"), (5, 50, "D1", *_MINERAL, 10.0, "CM"))
    with closing(sqlite3.connect(tmp_path / "h.sqlite")) as con:
        df.assign(ORG_CARBON=df.ORG_CARBON.astype(str), OTHER=1).to_sql("HWSD2_LAYERS", con)     # text, as in the real file
    df.to_csv(tmp_path / "h.csv", index=False)
    a, b = (build_smu_lookup(read_hwsd2_layers(str(tmp_path / f"h.{e}"))).table for e in ("sqlite", "csv"))
    np.testing.assert_array_equal(a, b)
    assert np.isclose(a[5, 0, _PROP_NAMES.index("organic_matter_kg_m3")], 0.5 * (80.0 + 0.9 * 14.0) / 0.58)
