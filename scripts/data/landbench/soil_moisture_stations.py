"""LandBench soil moisture at 5 cm of the SCAN and USCRN stations (United States), daily, 2000-2023.

Kept: volumetric values above 0 and up to MAX_SM (exact zeros are mostly dead sensors), on days when the soil at the same depth is
above 0 C: the sensors see liquid water only, and a model's soil moisture may include ice.  A day without a soil temperature is
left out.  SCAN: flags V (valid) and E (edited), first sensor at 2 inches.  USCRN: the columns SOIL_MOISTURE_5_DAILY and
SOIL_TEMP_5_DAILY; its provider leaves out most frozen soil already.  Days are the station's local days.
Store: as swe_snotel.py, variable sm [m3 m-3]; cell_index = station number (SCAN) or WBAN number (USCRN).

Run: soil_moisture_stations.py fetch (SCAN soil temperature, needs the network) | build | check
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import xarray as xr

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE / "download")]
import earthdata as ed  # noqa: E402
import snotel as awdb  # noqa: E402
import swe_snotel as sw  # noqa: E402
from _common import batch_current, file_entry, get_json, write_batch, write_manifest  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
STORE = f"{ROOT}/targets/soil_moisture_stations.zarr"
MAX_SM = 0.6      # m3 m-3
FREEZING_F = 32.0
INCHES = -2       # depth of the first SCAN sensors
USCRN = {0: "station", 1: "date", 3: "longitude", 4: "latitude", 18: "sm", 23: "soil_c"}  # columns of a CRND0103 daily file


def fetch(out) -> None:
    """Daily soil temperature [degF, as served] at 2 inches of every SCAN station."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names, files = [s["stationTriplet"] for s in json.loads(pathlib.Path(f"{ROOT}/raw/scan/stations.json").read_text())], []
    for i in range(0, len(names), awdb.BATCH):
        params = {"stationTriplets": ",".join(names[i:i + awdb.BATCH]), "elements": f"STO:{INCHES}", "duration": "DAILY", "beginDate": awdb.START, "endDate": awdb.END, "returnFlags": "true"}
        p = out / f"scan_soil_temperature_{i // awdb.BATCH:03d}.csv"
        if batch_current(p, params) is None:
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["station", "ordinal", "date", "value_degF", "qc_flag"])
            for s in get_json(f"{awdb.BASE}/data", params):
                for e in s.get("data", []):
                    k = e["stationElement"]
                    if (k["elementCode"], k["heightDepth"], k["storedUnitCode"]) != ("STO", INCHES, "degF"):
                        raise ValueError(f"{s['stationTriplet']}: not soil temperature at 2 inches in degF: {k}")
                    w.writerows([s["stationTriplet"], k["ordinal"], v["date"], v.get("value"), v.get("qcFlag", "")] for v in e["values"])
            write_batch(p, buf.getvalue(), params)
        files.append(file_entry(p, f"{awdb.BASE}/data", None))
    write_manifest(out, "scan_soil_temperature", "NRCS AWDB REST v1 (live)", files, elements=f"STO:{INCHES}", start=awdb.START, end=awdb.END, n_stations=len(names), source_unit="degF")
    print("files", len(files))


def scan() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(day, station) soil moisture; stations with latitude, longitude, number."""
    def series(files, value):
        d = pd.concat([pd.read_csv(f).query(f"ordinal == 1 and {'height_depth == @INCHES and ' if value == 'value_pct' else ''}qc_flag in @awdb_flags", local_dict={"awdb_flags": sw.FLAGS, "INCHES": INCHES}) for f in files])
        return d.dropna(subset=[value]).set_index(["station", "date"])[value]
    files = [sorted(glob.glob(f"{ROOT}/raw/{k}_*.csv")) for k in ("scan/scan_daily", "scan_soil_temperature/scan_soil_temperature")]
    d = pd.concat({"sm": series(files[0], "value_pct") / 100, "warm": series(files[1], "value_degF") > FREEZING_F}, axis=1, join="inner").reset_index()
    s = pd.DataFrame(json.loads(pathlib.Path(f"{ROOT}/raw/scan/stations.json").read_text())).set_index("stationTriplet")
    return d[d.warm.astype(bool)], s.assign(number=s.stationId.astype(int))[["latitude", "longitude", "number"]]


def uscrn() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.concat([pd.read_csv(f, sep=r"\s+", header=None, usecols=list(USCRN)).rename(columns=USCRN) for f in sorted(glob.glob(f"{ROOT}/raw/uscrn/*/*.txt"))], ignore_index=True)
    d = d.dropna(subset=["station"]).astype({"station": int})  # two rows of 2000 have no number
    s = d[["station", "latitude", "longitude"]].drop_duplicates().set_index("station")  # one that moved is there twice: values() refuses it
    d["date"] = pd.to_datetime(d.date.astype(str)).dt.strftime("%Y-%m-%d")
    return d[(d.soil_c > 0)].assign(station="USCRN:" + d.station.astype(str)), s.assign(number=s.index).rename(index="USCRN:{}".format)


def values() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(day, station) soil moisture of unfrozen soil, and the stations in the same order."""
    d, s = (pd.concat(x) for x in zip(scan(), uscrn()))
    d = d[(d.sm > 0) & (d.sm <= MAX_SM)]
    if s.index.has_duplicates:
        raise ValueError(f"stations with several places: {s.index[s.index.duplicated()].tolist()}")
    x = d.assign(date=pd.to_datetime(d.date)).pivot(index="date", columns="station", values="sm").reindex(sw.DAYS)  # a day given twice is an error
    return x, s.loc[x.columns]


def build(store) -> None:
    x, s = values()
    land, info = ed.era5_land(f"{ROOT}/raw/era5_land_hourly.zarr")
    s = s.assign(cell=sw.locate(s))
    keep = (s.cell.isin(land) & s.latitude.notna()).values
    sw.publish(store, "sm", x.loc[:, keep], s[keep], "m3 m-3", title="LandBench soil moisture stations, 5 cm", source="SCAN (NRCS AWDB, SMS and STO at 2 inches) and USCRN (NOAA CRND0103)", **info)
    print("stations", len(keep), "| in ERA5 land cells", int(keep.sum()), "| cells", s[keep].cell.nunique())


def check(store, n=10, seed=0) -> None:
    """Every value of n random stations of each network against the files read line by line; every station lies in its cell."""
    g = xr.open_zarr(store, consolidated=False).load()
    sw.in_place(g)
    names, rng = g.station.values.astype(str), np.random.default_rng(seed)
    us = np.char.startswith(names, "USCRN:")
    pick = {names[k]: k for m in (us, ~us) for k in rng.permutation(np.flatnonzero(m))[:n]}
    sm, warm = {}, set()
    for f in glob.glob(f"{ROOT}/raw/uscrn/*/*.txt"):
        for r in map(str.split, open(f)):
            if (k := "USCRN:" + r[0].lstrip("0")) in pick:  # 04222 is station 4222
                sm[k, f"{r[1][:4]}-{r[1][4:6]}-{r[1][6:]}"] = float(r[18])
                if float(r[23]) > 0:
                    warm.add((k, f"{r[1][:4]}-{r[1][4:6]}-{r[1][6:]}"))
    for f in glob.glob(f"{ROOT}/raw/scan/scan_daily_*.csv"):
        for r in csv.DictReader(open(f, newline="")):
            if r["station"] in pick and r["ordinal"] == "1" and float(r["height_depth"]) == INCHES and r["qc_flag"] in sw.FLAGS and r["value_pct"]:
                sm[r["station"], r["date"]] = float(r["value_pct"]) / 100
    for f in glob.glob(f"{ROOT}/raw/scan_soil_temperature/*.csv"):
        for r in csv.DictReader(open(f, newline="")):
            if r["station"] in pick and r["ordinal"] == "1" and r["qc_flag"] in sw.FLAGS and r["value_degF"] and float(r["value_degF"]) > FREEZING_F:
                warm.add((r["station"], r["date"]))
    day = {f"{d:%Y-%m-%d}": i for i, d in enumerate(sw.DAYS)}
    want = np.full((len(day), len(names)), np.nan)
    for (k, d), v in sm.items():
        if d in day and (k, d) in warm and 0 < v <= MAX_SM:
            want[day[d], pick[k]] = v
    for k, j in pick.items():
        if not np.allclose(g.sm.values[:, j], want[:, j], atol=1e-5, equal_nan=True):
            raise RuntimeError(f"station {k} differs from the files")
    print(f"check: {len(pick)} stations agree with the files, all {len(names)} lie in their cells")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fetch", "build", "check"])
    p.add_argument("--store", default=STORE)
    a = p.parse_args(argv)
    fetch(f"{ROOT}/raw/scan_soil_temperature") if a.cmd == "fetch" else {"build": build, "check": check}[a.cmd](a.store)


if __name__ == "__main__":
    main()
