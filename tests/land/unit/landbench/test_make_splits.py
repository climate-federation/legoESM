"""Unit tests for scripts/data/landbench/make_splits.py (synthetic site tables)."""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[4]
_spec = importlib.util.spec_from_file_location("make_splits", _REPO / "scripts/data/landbench/make_splits.py")
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)

KM = 1 / 111.195  # degrees of latitude


def _sites():
    """Lone towers 5 deg apart, and next to some of them others at the given distances."""
    rows, place = [], iter((a, o) for a in range(-60, 61, 5) for o in range(-180, 180, 10))

    def add(name, n, koppen, igbp, offsets=(0,)):
        for i in range(n):
            lat, lon = next(place)
            rows.extend((f"{name}{i:02d}{chr(97 + j)}", lat + k * KM, lon, koppen, igbp) for j, k in enumerate(offsets))
    add("A", 14, "Dfb", "ENF")
    add("P", 6, "Dfc", "ENF", (0, 30))            # pairs: D|ENF has 14 + 12 = 26 towers -> 5 held out
    add("Q", 1, "Dfc", "ENF", (0, 39, 78, 117))   # a chain, its ends 117 km apart: 30 towers -> 6
    add("C", 7, "Cfa", "GRA")                     # 1 held out
    add("D", 4, "Aw", "SAV")                      # fewer than 5: train
    add("U", 5, "Dfb", "")                        # no vegetation class: a stratum of its own, 1 held out
    add("N", 6, "", "CRO")                        # no climate class: "?|CRO", 1 held out
    add("F", 5, "BSk", "OSH", (0, 41))            # 41 km apart: ten clusters of one
    rows += [("E00a", np.nan, np.nan, "Dfb", "GRA"), ("E01a", 10.0, np.nan, "", "")]
    return pd.DataFrame(rows, columns=["site", "lat", "lon", "koppen", "igbp"]).set_index("site")


def test_deterministic_and_input_order_irrelevant():
    s = _sites()
    a = ms.draw_site_split(s, 0.2, 1)
    assert a == ms.draw_site_split(s.iloc[::-1], 0.2, 1)
    assert a["test_space"] != ms.draw_site_split(s, 0.2, 2)["test_space"]


@pytest.mark.parametrize("seed", range(20))
def test_clusters_stay_together_and_far_from_training(seed):
    s, r = _sites(), ms.draw_site_split(_sites(), 0.2, seed)
    test = set(r["test_space"])
    assert sorted(r["train"] + r["test_space"] + r["no_coordinates"]) == sorted(s.index)
    assert r["no_coordinates"] == ["E00a", "E01a"] and not test & set(r["train"])
    for i in range(6):
        assert len(test & {f"P{i:02d}a", f"P{i:02d}b"}) in (0, 2)
    assert len(test & {f"Q00{c}" for c in "abcd"}) in (0, 4)
    d = ms.distances(s.lat, s.lon)[np.ix_(s.index.isin(test), s.index.isin(r["train"]))]
    assert d.min() >= ms.CLUSTER_KM and r["min_distance_km_test_to_train"] == pytest.approx(d.min(), abs=0.06)
    assert r["strata"]["D|ENF"] == {"n": 30, "n_clusters": 21, "n_test": 6}
    assert {k: v["n_test"] for k, v in r["strata"].items()} == {"?|CRO": 1, "A|SAV": 0, "B|OSH": 2, "C|GRA": 1, "D|ENF": 6, "D|unknown": 1}
    assert r["strata"]["B|OSH"]["n_clusters"] == 10 and len(r["clusters"]) == 7


def test_every_cluster_that_fits_can_be_drawn():
    drawn = set().union(*(ms.draw_site_split(_sites(), 0.2, s)["test_space"] for s in range(200)))
    assert {x for x in _sites().index if x[0] in "APQCUNF"} == drawn


def test_a_cluster_takes_the_stratum_of_most_of_its_towers():
    s = pd.DataFrame({"lat": [0, 10 * KM, 20 * KM, *range(10, 60, 10)], "lon": 0.0, "koppen": "Cfa", "igbp": ["GRA", "WET", "WET"] + ["GRA"] * 5},
                     index=list("abcdefgh"))
    assert {k: v["n"] for k, v in ms.draw_site_split(s)["strata"].items()} == {"C|GRA": 5, "C|WET": 3}
