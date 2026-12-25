import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import make_grid_split as mg  # noqa: E402

LAT, LON = (a.ravel() for a in np.meshgrid(90 - np.arange(0.5, 180), np.arange(0.5, 360), indexing="ij"))
AREA = np.cos(np.deg2rad(LAT))
KM = 111.19  # per degree of latitude


def test_blocks_are_contiguous_and_of_equal_area():
    b = mg.blocks(LAT, LON)
    size = np.bincount(b, AREA) / AREA.sum() * 4 * np.pi * mg.radius_km() ** 2
    assert len(size) == b.max() + 1 and size.min() > 0.7e6 and size.max() < 1.3e6
    for k in (0, 40, 200, b.max()):
        i = b == k
        assert i.sum() == len(np.unique(LAT[i])) * len(np.unique(LON[i])) and np.ptp(LAT[i]) == 8  # a full box of 9 rows
    assert (mg.blocks(LAT, LON - 360) == b).all()


def test_draw_is_reproducible_and_keeps_the_bands():
    b, climate = mg.blocks(LAT, LON), np.where(np.abs(LAT) < 25, "A", np.where(np.abs(LAT) < 60, "C", ""))
    seed, held, f = mg.draw(b, AREA, climate)
    again = mg.draw(b, AREA, climate)
    assert again[0] == seed and (again[1] == held).all() and seed >= mg.SEED
    out = np.isin(b, held)
    for c in "AC":
        k = climate == c
        assert f[c] == pytest.approx(AREA[k & out].sum() / AREA[k].sum(), abs=1e-4) and 0.15 <= f[c] <= 0.25
    assert 0.18 <= AREA[out].sum() / AREA.sum() <= 0.22
    with pytest.raises(RuntimeError, match="no draw"):  # one class inside one block: all or nothing
        mg.draw(b[b < 30], AREA[b < 30], np.where(b[b < 30] == 3, "A", ""))


def test_codes(monkeypatch):
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(20, -20.1, -0.25), np.arange(0, 360, 0.25), indexing="ij"))
    cell = np.arange(280 * 1440, 280 * 1440 + len(lat))  # row 280 is 20 N
    held = (np.abs(lat) <= 5) & ((lon >= 355) | (lon < 5))
    ice = held & (lat > 4) & (lon == 0)
    pos = {(a, o): i for i, (a, o) in enumerate(zip(lat, lon))}
    towers = np.array([pos[18.0, 0.0], pos[0.0, 2.0], pos[6.0, 100.0]])
    code = mg.codes(lat, lon, cell, ice, held, towers)
    assert (code[ice] == mg.ICE).all() and (code[held & ~ice] == mg.HELD_OUT).all()
    p = mg.xyz(lat, lon)
    d = np.array([np.arccos(np.clip(p[held & ~ice] @ q, -1, 1)).min() for q in p[::97]]) * mg.radius_km()
    want = (d <= mg.BUFFER_KM) & ~held[::97]
    assert ((code[::97] == mg.BUFFER) == want).all() and want.sum() > 20 and (~want).sum() > 100
    assert code[pos[0.0, 7.0]] == mg.BUFFER and code[pos[0.0, 352.0]] == mg.BUFFER and code[pos[0.0, 10.0]] == mg.TRAIN  # 3 and 5 deg away
    near = code == mg.NEAR_TOWER
    assert near.sum() == 18 and near[pos[18.25, 359.75]] and near[pos[17.75, 0.25]] and near[pos[6.0, 100.0]]  # across the seam
    assert code[pos[18.5, 0.0]] == mg.TRAIN and code[pos[0.0, 2.25]] == mg.HELD_OUT  # a tower inside a held-out block adds nothing
