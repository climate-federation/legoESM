"""USGS NWIS daily mean discharge (00060, ft3/s as served, no unit conversion) for the CAMELS-US gauges,
2015-01-01..2023-12-31, with qualifier codes kept (A approved, P provisional, e estimated, ...).
Gauge ids: Caravan v1.6 `attributes/camels/*.csv` gauge_id (prefix `camels_`), read from Caravan-nc.tar.gz, or --ids.
Only statCd 00003 (mean) series are accepted; several method blocks for one site/date are all kept (method_id).
A batch file is reused only if its `.request.json` sidecar records identical request params.
Output: <out>/nwis_dv_<batch>.csv rows site_no,date,value_cfs,qualifiers,method_id (blank value = NWIS no-data);
sequential requests, one connection. Run: nwis_camels.py --out DIR (--caravan-tar F | --ids ID ...)"""
from __future__ import annotations

import argparse
import csv
import io
import pathlib
import sys
import tarfile
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import (FetchError, batch_current, file_entry, get_json, read_manifest_rows, write_batch,  # noqa: E402
                     write_manifest)

URL = "https://waterservices.usgs.gov/nwis/dv/"
START, END = "2015-01-01", "2023-12-31"
BATCH = 20
PAUSE_S = 1.0
STAT_MEAN = "00003"  # NWIS statistic code: daily mean
HEADER = ["site_no", "date", "value_cfs", "qualifiers", "method_id"]


def camels_ids_from_tar(tar_path) -> list[str]:
    """gauge_id column of the first Caravan `attributes/camels/*.csv`, `camels_` prefix stripped (= USGS site_no)."""
    with tarfile.open(tar_path, "r|gz") as t:
        for m in t:
            if m.isfile() and "attributes/camels/" in m.name and m.name.endswith(".csv"):
                ids = pd.read_csv(io.BytesIO(t.extractfile(m).read()), dtype=str)["gauge_id"]
                out = sorted({i.removeprefix("camels_") for i in ids})
                if out:
                    return out
    raise FetchError(f"{tar_path}: no attributes/camels/*.csv with gauge_id")


def rows_from_response(doc: dict) -> list[list]:
    """NWIS JSON -> [site_no, date, value, qualifiers (space-joined, kept verbatim), method_id]."""
    rows = []
    for ts in doc["value"]["timeSeries"]:
        site = ts["sourceInfo"]["siteCode"][0]["value"]
        stats = {o.get("optionCode") for o in ts["variable"].get("options", {}).get("option", [])
                 if o.get("name") == "Statistic"}
        if stats != {STAT_MEAN}:
            raise FetchError(f"{site}: statistic {sorted(map(str, stats))} != {STAT_MEAN} (daily mean)")
        nodata = ts["variable"]["noDataValue"]
        for block in ts["values"]:
            mid = block["method"][0]["methodID"] if block.get("method") else ""
            for v in block["value"]:
                val = "" if float(v["value"]) == nodata else v["value"]
                rows.append([site, v["dateTime"][:10], val, " ".join(v.get("qualifiers", [])), mid])
    return rows


def run(out, ids, start=START, end=END, session=None, sleep=time.sleep) -> int:
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prev = read_manifest_rows(out)
    files, empty = [], []
    for i in range(0, len(ids), BATCH):
        b = ids[i:i + BATCH]
        p = out / f"nwis_dv_{i // BATCH:03d}.csv"
        params = {"format": "json", "sites": ",".join(b), "parameterCd": "00060", "statCd": STAT_MEAN,
                  "startDT": start, "endDT": end, "siteStatus": "all"}
        rec = batch_current(p, params)
        if rec is None:
            rows = rows_from_response(get_json(URL, params, session=session))
            buf = io.StringIO()
            csv.writer(buf).writerows([HEADER] + rows)
            rec = write_batch(p, buf.getvalue(), params, sites_without_data=sorted(set(b) - {r[0] for r in rows}))
            sleep(PAUSE_S)
        empty += rec["sites_without_data"]
        files.append(file_entry(p, URL + "?" + "&".join(f"{k}={v}" for k, v in params.items()), prev.get(p.name),
                                sites=b))
    write_manifest(out, "nwis_camels", "NWIS dv live service (provisional data subject to revision)", files,
                   parameterCd="00060", units="ft3/s (as served)", start=start, end=end, n_sites=len(ids),
                   sites_without_data=empty, statCd=STAT_MEAN, qualifiers="kept verbatim in `qualifiers` column")
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--caravan-tar")
    g.add_argument("--ids", nargs="+")
    x = a.parse_args()
    sys.exit(run(x.out, x.ids or camels_ids_from_tar(x.caravan_tar)))
