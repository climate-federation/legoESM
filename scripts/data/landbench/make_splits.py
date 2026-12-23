"""Frozen LandBench site split: stratified by Koppen main class x IGBP, seeded, deterministic.

Usage: make_splits.py [--store STORE_HH_DAILY] [--out docs/landbench/splits_v1.json]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess

import numpy as np
import pandas as pd

FRAC = 0.2
SEED = 20261211
MIN_STRATUM = 5  # strata smaller than this stay in train
TEST_YEARS = [2015, 2016, 2017, 2018, 2019, 2020]  # main new-time test; train = 2000-2014
LATE_TEST_YEARS = [2021, 2022, 2023]  # scored only on LATE_TEST_NETWORKS (most other point records end by 2020)
LATE_TEST_NETWORKS = ["nwis_camels", "snotel", "scan", "uscrn"]
DAILY_STORE = "/burg/glab/projects/LandBench/towers_daily.zarr"
OUT = "docs/landbench/splits_v1.json"


def draw_site_split(sites: pd.DataFrame, frac: float = FRAC, seed: int = SEED) -> dict:
    """sites: index = site id, columns koppen (e.g. 'Dfb', '' if none), igbp ('' if none)."""
    sites = sites.sort_index()
    kop, igbp = sites["koppen"].fillna(""), sites["igbp"].fillna("")
    reason = {}
    for s in sites.index:
        r = [m for m, v in (("no koppen", kop[s]), ("no igbp", igbp[s])) if not v]
        if r:
            reason[s] = ", ".join(r)
    rng = np.random.default_rng(seed)
    ok = sites.index[~sites.index.isin(list(reason))]
    key = kop[ok].str[0] + "|" + igbp[ok]
    test, strata = [], {}
    for k in sorted(key.unique()):
        members = list(key.index[key == k])
        n_test = round(frac * len(members)) if len(members) >= MIN_STRATUM else 0
        test += list(rng.choice(members, n_test, replace=False))
        strata[k] = {"n": len(members), "n_test": n_test}
    test = sorted(test)
    return {"train": sorted(set(ok) - set(test)), "test_space": test,
            "train_unstratified": sorted(reason), "unstratified_reason": reason, "strata": strata}


def main():
    import xarray as xr
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=DAILY_STORE)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    ds = xr.open_zarr(a.store)
    sites = pd.DataFrame({"koppen": ds.koppen.values, "igbp": ds.igbp.values}, index=ds.site.values)
    r = draw_site_split(sites)
    le = ds["LE_F_MDS"].sel(time=slice(f"{TEST_YEARS[0]}-01-01", f"{TEST_YEARS[-1]}-12-31"))
    has = le.notnull().any("time").to_series()
    r["test_space_has_le_in_test_years"] = {s: bool(has[s]) for s in r["test_space"]}
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    r.update(test_years=TEST_YEARS, late_test_years=LATE_TEST_YEARS, late_test_networks=LATE_TEST_NETWORKS, seed=SEED, frac=FRAC, min_stratum=MIN_STRATUM, git_sha=git,
             source_store=a.store, utc_time=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
    with open(a.out, "w") as f:
        json.dump(r, f, indent=1)
    print({k: len(r[k]) for k in ("train", "test_space", "train_unstratified")},
          "test with LE:", sum(r["test_space_has_le_in_test_years"].values()))


if __name__ == "__main__":
    main()
