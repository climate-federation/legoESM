"""Frozen LandBench tower split v2: whole clusters of towers held out, stratified by Koppen main class x IGBP, seeded.

Towers closer than CLUSTER_KM to each other (chained) form a cluster, and a cluster is held out or trained on as a whole.
Version 1 ignored distances: 33 of its 64 held-out towers had a training tower within 25 km, and the seasonal cycle of the
nearest training tower alone beat the class climatology there (skill 0.13-0.41 for LE, H, soil water and soil temperature
within 40 km, about 0 beyond, except 0.10 for soil temperature).  It was withdrawn before any model was scored.
A cluster belongs to the stratum of most of its towers (ties: first in the alphabet).  In each stratum of at least MIN_STRATUM
towers, clusters are taken in random order as long as they fit into round(20 %) of its towers.  So small clusters are held out
more often, and one larger than that never (the two of 16 towers); kept 2:1, codex preferred balanced folds.  Towers without a vegetation class form strata of
their own ("D|unknown"); a missing climate class is read from the Beck map.  Towers without coordinates (hence without
forcing) are in neither set.
Votes (author + codex + GLM, 2026-12-25), unanimous: re-draw, 40 km, unclassified towers take part.

What to keep in mind when reading scores: the 80 held-out towers are 59 separate places, 24 of the towers are in Canada, and
42 have latent heat in the test years.  "strata" counts towers by the stratum of their cluster (n, n_test) and by their own
class (n_own, n_test_own).

Usage: make_splits.py [--store STORE_DAILY] [--out docs/landbench/splits_v2.json]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import build_tower_store as bt  # noqa: E402

FRAC = 0.2
SEED = 20261225
CLUSTER_KM = 40.0
MIN_STRATUM = 5  # strata smaller than this stay in train
TEST_YEARS = [2015, 2016, 2017, 2018, 2019, 2020]  # main new-time test; train = 2000-2014
LATE_TEST_YEARS = [2021, 2022, 2023]  # scored only on LATE_TEST_NETWORKS (most other point records end by 2020)
LATE_TEST_NETWORKS = ["nwis_camels", "snotel", "scan", "uscrn"]
DAILY_STORE = "/burg/glab/projects/LandBench/towers_daily.zarr"
DOCS = _HERE.parents[2] / "docs/landbench"


def distances(lat, lon) -> np.ndarray:
    """(site, site) great-circle distance [km]."""
    from legoesm import constants
    a, o = np.deg2rad(np.asarray(lat, float)), np.deg2rad(np.asarray(lon, float))
    p = np.stack([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)], 1)
    return 2 * constants.R_earth / 1000 * np.arcsin(np.minimum(np.linalg.norm(p[:, None] - p[None], axis=2) / 2, 1))


def draw_site_split(sites: pd.DataFrame, frac: float = FRAC, seed: int = SEED) -> dict:
    """sites: index = site id; columns lat, lon (NaN if unknown), koppen (e.g. 'Dfb', '' if none), igbp ('' if none)."""
    if not sites.index.is_unique:
        raise ValueError("a site is listed twice")
    sites = sites.sort_index()
    located = sites.lat.notna() & sites.lon.notna()
    s = sites[located]
    d = distances(s.lat, s.lon)
    _, cluster = connected_components(d < CLUSTER_KM, directed=False)
    key = s.koppen.fillna("").str[:1].replace("", "?") + "|" + s.igbp.fillna("").replace("", "unknown")
    stratum = key.groupby(cluster).agg(lambda k: k.value_counts().sort_index().idxmax())  # ties: first in the alphabet
    size, rng = np.bincount(cluster), np.random.default_rng(seed)
    held, strata = [], {}
    for k in sorted(stratum.unique()):
        members = stratum.index[stratum == k].to_numpy()
        n, taken = int(size[members].sum()), 0
        target = round(frac * n) if n >= MIN_STRATUM else 0
        for c in rng.permutation(members):
            if taken + size[c] <= target:
                held.append(c)
                taken += int(size[c])
        strata[k] = {"n": n, "n_clusters": len(members), "n_test": taken}
    out = np.isin(cluster, held)
    for k, n in key.value_counts().items():
        strata.setdefault(k, {"n": 0, "n_clusters": 0, "n_test": 0}).update(n_own=int(n), n_test_own=int((key[out] == k).sum()))
    groups = [sorted(s.index[cluster == c]) for c in np.flatnonzero(size > 1)]
    return {"train": sorted(s.index[~out]), "test_space": sorted(s.index[out]), "no_coordinates": sorted(sites.index[~located]),
            "min_distance_km_test_to_train": round(float(d[out][:, ~out].min()), 1), "n_test_clusters": len(held), "clusters": sorted(groups),
            "strata": {k: {"n_own": 0, "n_test_own": 0, **strata[k]} for k in sorted(strata)}}


def site_table(ds) -> pd.DataFrame:
    """Site attributes of the tower store, completed by the coordinates of tower_sites.csv and the climate map."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    img = Image.open(bt.HOLDINGS["beck_koppen"]["glob"])
    s = pd.DataFrame({"koppen": ds.koppen.values.astype(str), "igbp": ds.igbp.values.astype(str)}, index=ds.site.values.astype(str))
    s = s.join(pd.read_csv(DOCS / "tower_sites.csv", index_col="site")[["lat", "lon"]])
    s["koppen"] = [k or bt.koppen_of(img, a, o) for k, a, o in zip(s.koppen, s.lat, s.lon)]
    return s


def main():
    import xarray as xr
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=DAILY_STORE)
    ap.add_argument("--out", default=DOCS / "splits_v2.json")
    a = ap.parse_args()
    ds = xr.open_zarr(a.store)
    r = draw_site_split(site_table(ds))
    le = ds["LE_F_MDS"].sel(time=slice(f"{TEST_YEARS[0]}-01-01", f"{TEST_YEARS[-1]}-12-31"))
    has = le.notnull().any("time").to_series()
    r["test_space_has_le_in_test_years"] = {s: bool(has[s]) for s in r["test_space"]}
    r.update(version=2, test_years=TEST_YEARS, late_test_years=LATE_TEST_YEARS, late_test_networks=LATE_TEST_NETWORKS, seed=SEED, frac=FRAC,
             min_stratum=MIN_STRATUM, cluster_km=CLUSTER_KM, git_sha=bt._git_sha(), source_store=a.store,
             utc_time=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1)
    print({k: len(r[k]) for k in ("train", "test_space", "no_coordinates", "clusters")}, "largest cluster", max(map(len, r["clusters"])),
          "| nearest training tower to a held-out one", r["min_distance_km_test_to_train"], "km | test with LE:", sum(r["test_space_has_le_in_test_years"].values()))


if __name__ == "__main__":
    main()
