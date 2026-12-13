"""SNOTEL (NRCS AWDB REST) daily WTEQ (SWE), SNWD (snow depth), PREC (accumulated precip), 2000-01-01..2023-12-31,
all SNTL stations incl. inactive. Source units must be inches (storedUnitCode == "in", else abort); stored as
value_in (raw) and value_mm = value_in * 25.4 (exact factor), never mixed. qcFlag kept.
Output: <out>/stations.json, <out>/snotel_daily_<batch>.csv. Sequential requests, one connection.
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
from _common import FetchError, file_entry, get_json, read_manifest_rows, write_manifest  # noqa: E402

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
                if v.get("value") is None:
                    continue
                rows.append([st["stationTriplet"], se["elementCode"], se["ordinal"], v["date"], v["value"],
                             f"{v['value'] * IN_TO_MM:.4f}", v.get("qcFlag", "")])
    return rows


def run(out, limit=None, start=START, end=END, session=None, sleep=time.sleep) -> int:
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stations = snotel_stations(session)[:limit]
    (out / "stations.json").write_text(json.dumps(stations))
    prev = read_manifest_rows(out)
    files = []
    for i in range(0, len(stations), BATCH):
        trip = [s["stationTriplet"] for s in stations[i:i + BATCH]]
        p = out / f"snotel_daily_{i // BATCH:03d}.csv"
        params = {"stationTriplets": ",".join(trip), "elements": ELEMENTS, "duration": "DAILY",
                  "beginDate": start, "endDate": end, "returnFlags": "true"}
        if not p.exists():
            rows = rows_from_response(get_json(f"{BASE}/data", params, session=session))
            buf = io.StringIO()
            csv.writer(buf).writerows([HEADER] + rows)
            p.with_name(p.name + ".part").write_text(buf.getvalue())
            p.with_name(p.name + ".part").replace(p)
            sleep(PAUSE_S)
        files.append(file_entry(p, f"{BASE}/data", prev.get(p.name), stations=trip))
    write_manifest(out, "snotel", "NRCS AWDB REST v1 (live)", files, elements=ELEMENTS, start=start, end=end,
                   n_stations=len(stations), source_unit="in", unit_conversion={"in_to_mm": IN_TO_MM},
                   note="PREC is accumulated water-year precipitation as served, not a daily amount")
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--limit-stations", type=int)
    x = a.parse_args()
    sys.exit(run(x.out, x.limit_stations))
