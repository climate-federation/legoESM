"""SNOTEL (NRCS AWDB REST) daily WTEQ (SWE), SNWD (snow depth), PREC (accumulated precip), 2000-01-01..2023-12-31,
all SNTL stations incl. inactive. Source units must be inches (storedUnitCode == "in", else abort); stored as
value_in (raw) and value_mm = value_in * 25.4 (exact factor), never mixed. qcFlag kept.
Null values are kept as blank value with their qcFlag. A batch file is reused only if its
`.request.json` sidecar records identical request params. Output: <out>/stations.json, <out>/snotel_daily_<batch>.csv. Sequential requests, one connection.
--network SCAN: same AWDB endpoint for the SCAN soil-climate network, element SMS:* (daily soil moisture, every
sensor depth; unit must be "pct" volumetric, stored as value_pct as served, heightDepth kept raw in column
height_depth; AWDB gives it in inches, negative below surface). Output <out>/scan_daily_<batch>.csv.
Run: snotel.py --out DIR [--limit-stations N] [--network SNTL|SCAN]"""
from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import (FetchError, batch_current, file_entry, get_json, read_manifest_rows, write_atomic,  # noqa: E402
                     write_batch, write_manifest)

BASE = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
ELEMENTS = "WTEQ,SNWD,PREC"
NETWORKS = {"SNTL": dict(prefix="snotel", elements=ELEMENTS, unit="in"),
            "SCAN": dict(prefix="scan", elements="SMS:*", unit="pct")}
START, END = "2000-01-01", "2023-12-31"
IN_TO_MM = 25.4  # exact by definition of the inch
BATCH = 10
PAUSE_S = 1.0
HEADER = ["station", "element", "ordinal", "date", "value_in", "value_mm", "qc_flag"]
HEADER_SCAN = ["station", "element", "ordinal", "height_depth", "date", "value_pct", "qc_flag"]


def snotel_stations(session=None, network="SNTL") -> list[dict]:
    """All stations of one network (the endpoint also returns SNOW courses etc.; filtered client-side)."""
    st = get_json(f"{BASE}/stations", {"activeOnly": "false", "networkCds": network}, session=session)
    return sorted((s for s in st if s["networkCode"] == network), key=lambda s: s["stationTriplet"])


def rows_from_response(doc: list, network="SNTL") -> list[list]:
    rows = []
    want = NETWORKS[network]["unit"]
    for st in doc:
        for el in st.get("data", []):
            se = el["stationElement"]
            if se["storedUnitCode"] != want:
                raise FetchError(f"{st['stationTriplet']} {se['elementCode']}: unit {se['storedUnitCode']!r}, "
                                 f"expected {want!r} (refusing to mix units)")
            for v in el["values"]:
                val = v.get("value")  # flagged nulls kept: blank value, flag retained
                if network == "SCAN":
                    rows.append([st["stationTriplet"], se["elementCode"], se["ordinal"], se["heightDepth"], v["date"],
                                 "" if val is None else val, v.get("qcFlag", "")])
                    continue
                rows.append([st["stationTriplet"], se["elementCode"], se["ordinal"], v["date"],
                             "" if val is None else val, "" if val is None else f"{val * IN_TO_MM:.4f}",
                             v.get("qcFlag", "")])
    return rows


def run(out, limit=None, start=START, end=END, session=None, sleep=time.sleep, network="SNTL") -> int:
    if network not in NETWORKS:
        raise ValueError(f"unknown network {network!r}; expected one of {sorted(NETWORKS)}")
    net = NETWORKS[network]
    elements, prefix, scan = net["elements"], net["prefix"], network == "SCAN"
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stations = snotel_stations(session, network)[:limit]
    write_atomic(out / "stations.json", json.dumps(stations))
    prev = read_manifest_rows(out)
    files, nodata = [], []
    for i in range(0, len(stations), BATCH):
        trip = [s["stationTriplet"] for s in stations[i:i + BATCH]]
        p = out / f"{prefix}_daily_{i // BATCH:03d}.csv"
        params = {"stationTriplets": ",".join(trip), "elements": elements, "duration": "DAILY",
                  "beginDate": start, "endDate": end, "returnFlags": "true"}
        rec = batch_current(p, params)
        if rec is None:
            rows = rows_from_response(get_json(f"{BASE}/data", params, session=session), network)
            got = {(r[0], r[1]) for r in rows if r[5 if scan else 4] != ""}  # pairs with at least one non-null value
            buf = io.StringIO()
            csv.writer(buf).writerows([HEADER_SCAN if scan else HEADER] + rows)
            rec = write_batch(p, buf.getvalue(), params, pairs_without_data=[
                f"{t}:{e}" for t in trip for e in (x.split(":")[0] for x in elements.split(",")) if (t, e) not in got])
            sleep(PAUSE_S)
        nodata += rec["pairs_without_data"]
        files.append(file_entry(p, f"{BASE}/data", prev.get(p.name), stations=trip))
    files.append(file_entry(out / "stations.json", f"{BASE}/stations", prev.get("stations.json")))
    extra = ({"unit_conversion": None, "note": "SMS = daily soil moisture, percent volumetric, one series per sensor depth "
             "(height_depth, inches below surface as negative), as served; no conversion"} if scan else
             {"unit_conversion": {"in_to_mm": IN_TO_MM},
              "note": "PREC is accumulated water-year precipitation as served, not a daily amount"})
    write_manifest(out, prefix, "NRCS AWDB REST v1 (live)", files, elements=elements, start=start, end=end,
                   n_stations=len(stations), pairs_without_data=nodata, source_unit=net["unit"], **extra)
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit-stations", type=int)
    a.add_argument("--network", default="SNTL", choices=sorted(NETWORKS))
    x = a.parse_args()
    sys.exit(run(x.out, x.limit_stations, network=x.network))
