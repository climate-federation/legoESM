"""Unit tests for scripts/data/landbench/make_splits.py (synthetic site tables)."""

from __future__ import annotations

import importlib.util
import pathlib

import pandas as pd

_REPO = pathlib.Path(__file__).resolve().parents[4]
_spec = importlib.util.spec_from_file_location("make_splits", _REPO / "scripts/data/landbench/make_splits.py")
ms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ms)


def _sites():
    rows = []
    for i in range(20):  # Dfb x ENF, n=20 -> 4 held out
        rows.append((f"A{i:02d}", "Dfb", "ENF"))
    for i in range(12):  # Dfc x ENF, n=12 -> round(2.4)=2
        rows.append((f"B{i:02d}", "Dfc", "ENF"))
    for i in range(7):  # Cfa x GRA, n=7 -> round(1.4)=1
        rows.append((f"C{i:02d}", "Cfa", "GRA"))
    for i in range(4):  # n=4 < 5 -> train
        rows.append((f"D{i:02d}", "Aw", "SAV"))
    rows += [("E00", "", "GRA"), ("E01", "Dfb", ""), ("E02", "", "")]  # unstratified
    return pd.DataFrame(rows, columns=["site", "koppen", "igbp"]).set_index("site")


def test_deterministic_and_seed_sensitive():
    a, b = ms.draw_site_split(_sites(), 0.2, 1), ms.draw_site_split(_sites(), 0.2, 1)
    assert a == b
    assert a["test_space"] != ms.draw_site_split(_sites(), 0.2, 2)["test_space"]


def test_input_order_irrelevant():
    s = _sites()
    assert ms.draw_site_split(s, 0.2, 1) == ms.draw_site_split(s.iloc[::-1], 0.2, 1)


def test_partition_union_and_disjoint():
    s, r = _sites(), ms.draw_site_split(_sites(), 0.2, 1)
    assert not set(r["train"]) & set(r["test_space"])
    assert not set(r["train_unstratified"]) & set(r["test_space"] + r["train"])
    assert sorted(r["train"] + r["test_space"] + r["train_unstratified"]) == sorted(s.index)


def test_stratum_counts_within_one():
    s, r = _sites(), ms.draw_site_split(_sites(), 0.2, 1)
    key = s.koppen.str[0] + "|" + s.igbp
    for k, n in (("D|ENF", 32), ("C|GRA", 7)):  # Dfb+Dfc merge to main class D
        n_test = sum(key[x] == k for x in r["test_space"])
        assert abs(n_test - 0.2 * n) <= 1
    assert r["strata"]["D|ENF"] == {"n": 32, "n_test": 6}


def test_small_stratum_goes_to_train():
    r = ms.draw_site_split(_sites(), 0.2, 1)
    assert {f"D{i:02d}" for i in range(4)} <= set(r["train"])
    assert not any(x.startswith("D") for x in r["test_space"])
    assert "A|SAV" not in {k for k, v in r["strata"].items() if v["n_test"]}


def test_unstratified_to_train_unstratified_with_reason():
    r = ms.draw_site_split(_sites(), 0.2, 1)
    assert sorted(r["train_unstratified"]) == ["E00", "E01", "E02"]
    assert r["unstratified_reason"] == {"E00": "no koppen", "E01": "no igbp", "E02": "no koppen, no igbp"}
