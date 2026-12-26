"""Frozen LandBench held-out regions for the gridded targets, on the 394,899 ERA5 land cells.

Blocks: 20 rows of 9 deg latitude, each cut into columns of about 1000 km (equal area).  About 20 % of the land area is held
out for ALL years, by whole blocks: seeds SEED, SEED + 1, ... until every main climate class (A-E) has 15-25 % of its area
held out; the first that does is frozen.  1000 km because anomalies stay correlated (r > 1/e) over 180 km (albedo), 310-340 km
(snow, leaf area, soil moisture) and 820-1040 km (day and night surface temperature), measured on 2000-2014; so for
temperature "new place" is not fully independent.
Codes per cell: 0 train; 1 held out; 2 buffer, within 350 km of a held-out cell: neither trained on nor scored; 3 within one
cell of a held-out tower: hidden from training, scored as nothing; 4 permanent ice (Koppen EF) and Antarctica: not used.
Training towers inside held-out blocks and in the buffer are listed: hide both when training on gridded data and towers together.
Detail votes (author + codex + GLM, 2026-12-25): all of the above unanimous; both reviewers corrected the author on two
points (buffer cells are not scored as new time; training towers inside held-out blocks are listed; GLM: those in the
buffer too).

Run: make_grid_split.py [--out docs/landbench/grid_split_v1.json] [--store STORE] [--png MAP.png]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from scipy.spatial import cKDTree

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import build_tower_store as bt  # noqa: E402

DOCS = _HERE.parents[2] / "docs/landbench"
CELLS = "/burg/glab/projects/LandBench/raw/era5_land_hourly.zarr"
STORE = "/burg/glab/projects/LandBench/grid_split_v1.zarr"
SEED, FRACTION, BAND, TOTAL = 20261225, 0.20, (0.15, 0.25), (0.18, 0.22)
BLOCK_KM, BUFFER_KM = 1000.0, 350.0
TRAIN, HELD_OUT, BUFFER, NEAR_TOWER, ICE = range(5)
NAMES = ["train", "held_out", "buffer", "near_held_out_tower", "ice"]


def radius_km() -> float:
    from legoesm import constants
    return constants.R_earth / 1000


def blocks(lat, lon) -> np.ndarray:
    """Block number of each point; rows of equal height, columns of equal width in km."""
    r = radius_km()
    rows = round(np.pi * r / BLOCK_KM)
    row = np.minimum(((90 - np.asarray(lat)) * rows / 180).astype(int), rows - 1)
    n = np.maximum(np.round(2 * np.pi * r * np.sin((np.arange(rows) + 0.5) * np.pi / rows) / BLOCK_KM).astype(int), 1)
    return (np.cumsum(n) - n)[row] + (np.mod(lon, 360) / 360 * n[row]).astype(int)


def draw(block, area, climate) -> tuple[int, np.ndarray, dict]:
    """(seed, held-out block numbers, held-out area fraction per class): the first seed that meets the bands.
    climate: main class letter per cell, "" if unknown (counted in the total only)."""
    ids, b = np.unique(block, return_inverse=True)
    size = np.bincount(b, area)
    classes = sorted(set(climate) - {""})
    share = np.stack([np.bincount(b, area * (climate == c), len(ids)) for c in classes])
    for seed in range(SEED, SEED + 100_000):
        order = np.random.default_rng(seed).permutation(len(ids))
        total = np.cumsum(size[order]) / size.sum()
        pick = order[:np.abs(total - FRACTION).argmin() + 1]
        f = share[:, pick].sum(1) / share.sum(1)
        if (f >= BAND[0]).all() and (f <= BAND[1]).all() and TOTAL[0] <= size[pick].sum() / size.sum() <= TOTAL[1]:
            return seed, np.sort(ids[pick]), dict(zip(classes, f.round(4).tolist()))
    raise RuntimeError("no draw meets the climate bands")


def xyz(lat, lon) -> np.ndarray:
    a, o = np.deg2rad(lat), np.deg2rad(lon)
    return np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)], -1)


def codes(lat, lon, cell_index, ice, held, tower_cells) -> np.ndarray:
    """Code per cell.  held: bool, inside a held-out block; tower_cells: positions of the held-out towers' cells."""
    code = np.full(len(lat), TRAIN, np.uint8)
    row, col = np.divmod(cell_index[tower_cells], 1440)
    near = [(row + i) * 1440 + (col + j) % 1440 for i in (-1, 0, 1) for j in (-1, 0, 1)]
    code[np.isin(cell_index, near)] = NEAR_TOWER
    out, p = held & ~ice, xyz(lat, lon)
    d, _ = cKDTree(p[out]).query(p, distance_upper_bound=2 * np.sin(BUFFER_KM / radius_km() / 2))
    code[np.isfinite(d)] = BUFFER
    code[out] = HELD_OUT
    code[ice] = ICE
    return code


def climate(lat, lon) -> np.ndarray:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    img = Image.open(bt.HOLDINGS["beck_koppen"]["glob"])
    img.load()
    return np.array([bt.koppen_of(img, a, (o + 180) % 360 - 180) for a, o in zip(lat, lon)])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DOCS / "grid_split_v1.json")
    ap.add_argument("--store", default=STORE)
    ap.add_argument("--png")
    a = ap.parse_args(argv)
    g = zarr.open_group(CELLS, mode="r")
    lat, lon, cell = (g[k][:] for k in ("lat", "lon", "cell_index"))
    kop, area, block = climate(lat, lon), np.cos(np.deg2rad(lat)), blocks(lat, lon)
    ice = (kop == "EF") | (lat < -60)
    main_class = np.array([k[:1] for k in kop])
    seed, held_blocks, fraction = draw(block[~ice], area[~ice], main_class[~ice])
    if sorted(fraction) != list("ABCDE"):
        raise ValueError(f"climate classes {sorted(fraction)}, expected A-E")
    towers = pd.read_csv(DOCS / "tower_sites.csv", index_col="site")
    test = set(json.loads((DOCS / "splits_v2.json").read_text())["test_space"])
    if test - set(towers.index):
        raise ValueError(f"held-out towers without coordinates: {sorted(test - set(towers.index))}")
    d = 2 * radius_km() * np.arcsin(np.linalg.norm(xyz(towers.lat, towers.lon) - xyz(lat, lon)[towers.era5_cell], axis=1) / 2)
    if not np.allclose(d, towers.era5_km, atol=0.1):
        raise ValueError("tower_sites.csv was made for another order of the land cells")
    out = towers.index.isin(test)
    code = codes(lat, lon, cell, ice, np.isin(block, held_blocks), towers.era5_cell.values[out])
    at = code[towers.era5_cell.values]
    r = {"seed": seed, "first_seed": SEED, "block_km": BLOCK_KM, "buffer_km": BUFFER_KM, "held_out_blocks": held_blocks.tolist(),
         "n_blocks": len(np.unique(block[~ice])), "held_out_area_fraction_by_climate": fraction,
         "area_fraction": {n: round(float(area[(code == i) & ~ice].sum() / area[~ice].sum()), 4) for i, n in enumerate(NAMES[:4])},
         "cells": {n: int((code == i).sum()) for i, n in enumerate(NAMES)},
         "training_towers_in_held_out_blocks": sorted(towers.index[~out & (at == HELD_OUT)]),
         "training_towers_in_buffer": sorted(towers.index[~out & (at == BUFFER)]),
         "code_sha256": hashlib.sha256(code.tobytes()).hexdigest(), "git_sha": bt._git_sha()}
    xr.Dataset({"code": ("cell", code), "block": ("cell", block.astype(np.int16))},
               coords={"lat": ("cell", lat), "lon": ("cell", lon), "cell_index": ("cell", cell)},
               attrs={"codes": ", ".join(f"{i} {n}" for i, n in enumerate(NAMES)), "seed": seed, "git_sha": r["git_sha"]}).to_zarr(a.store, mode="w-")
    pathlib.Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: v for k, v in r.items() if not isinstance(v, list)}, indent=1), len(held_blocks), "blocks;",
          len(r["training_towers_in_held_out_blocks"]), "training towers inside them,", len(r["training_towers_in_buffer"]), "in the buffer, of", int((~out).sum()))
    if a.png:
        plot(a.png, code, cell, towers, out)


def plot(png, code, cell, towers, out) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    colors = ["#d9d9d9", "#257de0", "#f6c9ae", "#00b894", "#f3f3f3"]
    m = np.full(721 * 1440, np.nan)
    m[cell] = code
    fig, ax = plt.subplots(figsize=(14, 6.6), layout="constrained", facecolor="white")
    x, y = np.arange(-180.125, 180, 0.25), np.arange(90.125, -90.2, -0.25)
    ax.pcolormesh(x, y, np.roll(m.reshape(721, 1440), 720, 1), cmap=ListedColormap(colors), vmin=-.5, vmax=4.5, rasterized=True)
    ax.plot(towers.lon[out], towers.lat[out], "o", ms=5, color="#191919", mec="white", mew=.8)
    ax.set(xlim=(-180, 180), ylim=(-60, 84), xticks=[], yticks=[], aspect="equal")
    ax.spines[:].set_visible(False)
    area = np.cos(np.deg2rad(90 - 0.25 * (cell // 1440))) * (code != ICE)
    f = [100 * area[code == i].sum() / area.sum() for i in range(4)]
    for c, t in ((colors[0], f"training ({f[0]:.0f} % of ice-free land)"), (colors[1], f"held out, all years ({f[1]:.0f} %)"), (colors[2], f"buffer, not used ({f[2]:.0f} %)"),
                 (colors[3], f"around held-out towers, not used ({f[3]:.1f} %)")):
        ax.plot([], [], "s", ms=11, color=c, label=t)
    ax.plot([], [], "o", ms=6, color="#191919", label="held-out tower")
    ax.legend(loc="lower left", frameon=False, labelcolor="#191919")
    ax.set_title("LandBench held-out regions", loc="left", color="#191919", fontsize=14)
    fig.savefig(png, dpi=130)


if __name__ == "__main__":
    main()
