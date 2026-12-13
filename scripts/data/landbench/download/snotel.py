"""SNOTEL (NRCS AWDB REST) daily WTEQ (SWE), SNWD (snow depth), PREC (accumulated precip), 2000-01-01..2023-12-31,
all SNTL stations incl. inactive. Source units must be inches (storedUnitCode == "in", else abort); stored as
value_in (raw) and value_mm = value_in * 25.4 (exact factor), never mixed. qcFlag kept.
Null values are kept as blank value with their qcFlag. A batch file is reused only if its
`.request.json` sidecar records identical request params. Output: <out>/stations.json, <out>/snotel_daily_<batch>.csv. Sequential requests, one connection.
Run: snotel.py --out DIR [--limit-stations N]"""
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
START, END = "2000-01-01", "2023-12-31"
IN_TO_MM = 25.4  # exact by definition of the inch
BATCH = 10
PAUSE_S = 1.0
HEADER = ["station", "element", "ordinal", "date", "value_in", "value_mm", "qc_flag"]


def snotel_stations(session=None) -> list[dict]:
    """All SNTL-network stations (the endpoint also returns SNOW courses etc.; filtered client-side)."""
    st = get_json(f"{BASE}/stations", {"activeOnly": "false", "networkCds": "SNTL"}, session=session)
    return sorted((s for s in st if s["networkCode"] == "SNTL"), key=lambda s: s["stationTriplet"])


def rows_from_response(doc: list) -> list[list]:
    rows = []
    for st in doc:
        for el in st.get("data", []):
            se = el["stationElement"]
            if se["storedUnitCode"] != "in":
                raise FetchError(f"{st['stationTriplet']} {se['elementCode']}: unit {se['storedUnitCode']!r}, "
                                 "expected 'in' (refusing to mix units)")
            for v in el["values"]:
                val = v.get("value")  # flagged nulls kept: blank value, flag retained
                rows.append([st["stationTriplet"], se["elementCode"], se["ordinal"], v["date"],
                             "" if val is None else val, "" if val is None else f"{val * IN_TO_MM:.4f}",
                             v.get("qcFlag", "")])
    return rows


def run(out, limit=None, start=START, end=END, session=None, sleep=time.sleep) -> int:
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stations = snotel_stations(session)[:limit]
    write_atomic(out / "stations.json", json.dumps(stations))
    prev = read_manifest_rows(out)
    files, nodata = [], []
    for i in range(0, len(stations), BATCH):
        trip = [s["stationTriplet"] for s in stations[i:i + BATCH]]
        p = out / f"snotel_daily_{i // BATCH:03d}.csv"
        params = {"stationTriplets": ",".join(trip), "elements": ELEMENTS, "duration": "DAILY",
                  "beginDate": start, "endDate": end, "returnFlags": "true"}
        rec = batch_current(p, params)
        if rec is None:
            rows = rows_from_response(get_json(f"{BASE}/data", params, session=session))
            got = {(r[0], r[1]) for r in rows if r[4] != ""}  # pairs with at least one non-null value
            buf = io.StringIO()
            csv.writer(buf).writerows([HEADER] + rows)
            rec = write_batch(p, buf.getvalue(), params, pairs_without_data=[
                f"{t}:{e}" for t in trip for e in ELEMENTS.split(",") if (t, e) not in got])
            sleep(PAUSE_S)
        nodata += rec["pairs_without_data"]
        files.append(file_entry(p, f"{BASE}/data", prev.get(p.name), stations=trip))
    files.append(file_entry(out / "stations.json", f"{BASE}/stations", prev.get("stations.json")))
    write_manifest(out, "snotel", "NRCS AWDB REST v1 (live)", files, elements=ELEMENTS, start=start, end=end,
                   n_stations=len(stations), pairs_without_data=nodata, source_unit="in", unit_conversion={"in_to_mm": IN_TO_MM},
                   note="PREC is accumulated water-year precipitation as served, not a daily amount")
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit-stations", type=int)
    x = a.parse_args()
    sys.exit(run(x.out, x.limit_stations))
