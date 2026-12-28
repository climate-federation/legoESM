#!/usr/bin/env python
"""Check one spin-up cycle, record it, and choose the restart of the next (docs/land/gcb2026_trendy_spinup_loop.md).

An analytic reset does not count as net land uptake (NBP): acceptance concerns the
physical integration before the reset. Drift compares consecutive reset-free cycles.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data.spinup_slow_pool_reset import cell_area_m2
from scripts.validate.land_carbon_flux_closure import (
    DAYS, DEFAULT_TOL, FLUXES, POOLS, closure, flux_budget,
)

YEARS = np.arange(1901, 1921)


def accepts_cycle(nbp_mean_pgc_yr, drift_pgc_yr_century):
    """Both strict thresholds must pass; unknown metrics never pass."""
    values = np.asarray([nbp_mean_pgc_yr, drift_pgc_yr_century], dtype=float)
    return bool(np.all(np.isfinite(values))
                and abs(values[0]) < 0.10 and abs(values[1]) < 0.05)


def checked_annual_nbp(cycle_dir):
    """Read all 20 annual tapes after independent per-year carbon closure.

    Reuse each segment's actual configured restart, including the first cycle
    seed. Driver clocks restart at zero per segment, so the existing single-
    window CLI's clock subtraction cannot span segment boundaries. Budgets
    instead use the annual slots and adjacent saved stocks. No reset enters
    these differences. Returns the annual global NBP series and tape paths.
    """
    import xarray as xr
    import yaml

    cycle_dir = Path(cycle_dir)
    expected = [cycle_dir / f"seg{1901 + ((int(y) - 1901) // 5) * 5}"
                / f"lmip_biophys.annual.{y}.nc" for y in YEARS]
    found = sorted(cycle_dir.glob("seg*/lmip_biophys.annual.*.nc"))
    if sorted(expected) != found:
        raise ValueError(f"{cycle_dir}: require exactly the 20 annual tapes for 1901-1920")
    nbp = []
    previous_end = None
    for path, year in zip(expected, YEARS):
        segment_start = 1901 + ((int(year) - 1901) // 5) * 5
        if year == segment_start:
            cfg = yaml.safe_load((path.parent / "config.yaml").read_text())
            start = Path(cfg["restart"]["from"])
            if not start.is_absolute():
                raise ValueError("cycle restart paths must be absolute")
            if previous_end is not None and start.resolve() != previous_end.resolve():
                raise ValueError(f"{path.parent}: restart does not chain from previous segment")
        else:
            start = previous_end
        end = path.parent / f"restart_{year + 1}_d000h00.npz"
        with xr.open_dataset(path, decode_times=False) as ds:
            if ds.sizes.get("time") != 1:
                raise ValueError(f"{path}: expected one annual slot")
            land = ds.land_fraction.transpose("lat", "lon").values.reshape(-1) > 0
            area = (cell_area_m2(ds.lat.values, ds.lon.values)
                    * ds.land_fraction.transpose("lat", "lon").values).reshape(-1)
            rates = {k: np.asarray(ds[k].transpose("time", "lat", "lon").values,
                                   dtype=np.float64).reshape(-1)
                     for k in FLUXES + ("c_fire", "NBP")}
        with np.load(start, allow_pickle=False) as a, np.load(end, allow_pickle=False) as b:
            delta = sum(np.asarray(b[f"carbon_{p}"], dtype=float)
                        - np.asarray(a[f"carbon_{p}"], dtype=float) for p in POOLS)
            expected_time = (int(year) - segment_start + 1) * DAYS * 86400
            if float(b["t_end_s"]) != expected_time:
                raise ValueError(f"{end}: restart clock does not cover the annual tape")
        budget = flux_budget(*(rates[k] for k in FLUXES), days=DAYS, fire=rates["c_fire"])
        _, relative = closure(delta[land], budget[land], rates["c_gpp"][land] * DAYS)
        if relative.max() > DEFAULT_TOL:
            raise ValueError(f"{path}: FAIL carbon closure {relative.max():.6g} > {DEFAULT_TOL}")
        nbp.append(float(np.sum((rates["NBP"] * area)[land]) * DAYS / 1e15))      # PgC
        previous_end = end
    return np.asarray(nbp), expected


def cycle_metrics(annual_nbp, *, drift_method="cycle-means", previous_mean=None):
    """Cycle-mean difference per century; caller supplies only a free predecessor.

    Unknown/ineligible previous cycles cannot certify acceptance. Annual trends
    are deliberately rejected: deterministic forcing variability dominates them.
    """
    values = np.asarray(annual_nbp, dtype=np.float64)
    if values.shape != YEARS.shape or not np.all(np.isfinite(values)):
        raise ValueError("need 20 finite annual NBP values")
    if drift_method != "cycle-means":
        raise ValueError(f"unknown drift method: {drift_method}")
    mean = float(values.mean())
    drift = (float("nan") if previous_mean is None
             else (mean - previous_mean) * 100.0 / YEARS.size)
    return mean, drift


def physical_restart(directory):
    """The existing submitter's physical cycle-end checkpoint."""
    return Path(directory) / "seg1916/restart_1921_d000h00.npz"


def start_kind(directory, previous):
    """Classify the actual input, never infer a reset from its signed ledger.

    A zero-net reset can still change individual pools. Only the predecessor's
    physical end restart certifies a reset-free cycle. Other seeds are external.
    """
    import yaml

    cfg = yaml.safe_load((Path(directory) / "seg1901/config.yaml").read_text())
    start = Path(cfg["restart"]["from"])
    if not start.is_absolute():
        raise ValueError("cycle restart paths must be absolute")
    if start.resolve() == physical_restart(previous).resolve():
        return "free"
    reset = Path(previous) / f"reset_after_{Path(previous).name}.npz"
    return "reset" if start.resolve() == reset.resolve() else "external"


CSV_FIELDS = ["cycle", "nbp_mean_PgC_yr", "drift_PgC_yr_century", "drift_method",
              "analytic_reset_PgC", "accepted", "start_kind", "status",
              "reset_nonimprovements", "physical_restart", "next_restart",
              "best_cycle", "best_restart", "best_nbp_mean_PgC_yr",
              "best_drift_PgC_yr_century", "error"]


def read_records(path):
    """Read the controller ledger, retaining the existing strict schema guard."""
    if not path.exists():
        return {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(f"{path}: incompatible CSV schema")
        return {int(row["cycle"]): row for row in reader}


def record_cycle(path, cycle, mean, drift, method, reset, accepted, **state):
    """Atomically replace a retry row and publish best-so-far in CSV and Markdown.

    Only independently closure-checked free cycles are eligible for best-so-far;
    their status may still fail drift or the cap. No eligible cycle => NONE.
    The SLURM driver holds the existing root lock throughout the hand-off.
    """
    rows = read_records(path)
    rows.pop(cycle, None)  # exclude this cycle's stale retry row
    row = dict.fromkeys(CSV_FIELDS, "")
    row.update(cycle=cycle, nbp_mean_PgC_yr=mean, drift_PgC_yr_century=drift,
               drift_method=method, analytic_reset_PgC=reset, accepted=accepted,
               **state)
    rows[cycle] = row
    eligible = [r for r in rows.values() if r["start_kind"] == "free"
                and np.isfinite(float(r["nbp_mean_PgC_yr"]))]
    best = min(eligible, key=lambda r: (abs(float(r["nbp_mean_PgC_yr"])), int(r["cycle"])),
               default=None)
    row.update(best_cycle=best["cycle"] if best else "NONE",
               best_restart=best["physical_restart"] if best else "NONE",
               best_nbp_mean_PgC_yr=best["nbp_mean_PgC_yr"] if best else "nan",
               best_drift_PgC_yr_century=best["drift_PgC_yr_century"] if best else "nan")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows[k] for k in sorted(rows))
    os.replace(temporary, path)
    document = path.with_suffix(".md")
    temporary = document.with_name(document.name + ".tmp")
    temporary.write_text(
        f"# Spin-up controller status\n\nCycle {cycle}: {row['status']}. "
        f"{row['error']}\n\n"
        f"NBP mean: {mean} PgC/yr; drift: {drift} PgC/yr/century.\n"
        f"Input: {row['start_kind']}; reset ledger: {reset} PgC; "
        f"consecutive reset non-improvements: {row['reset_nonimprovements']}.\n\n"
        f"Best-so-far free cycle: {row['best_cycle']}\n\n"
        f"Physical restart: {row['best_restart']}\n\n"
        f"NBP mean: {row['best_nbp_mean_PgC_yr']} PgC/yr; "
        f"drift: {row['best_drift_PgC_yr_century']} PgC/yr/century.\n\n"
        "Best-so-far is a recovery pointer, not an acceptance verdict. "
        "NONE means no closure-checked free cycle has been recorded.\n")
    os.replace(temporary, document)


def main(argv=None):
    """Check and record: 0=accepted, 3=continue, 1=cap/guard/validation failure.

    The cap remains required. Reset only at |mean| >= 0.3; continuation below
    that threshold uses the physical restart. Acceptance needs TWO consecutive
    cycles which both started from their predecessor's physical end restart.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cycle", type=int, required=True)
    parser.add_argument("--max-cycle", type=int, required=True)
    parser.add_argument("--drift-method", choices=["cycle-means"], default="cycle-means")
    parser.add_argument("--failure", help="record a scheduler/hand-off failure without running physics")
    args = parser.parse_args(argv)
    if not 1 <= args.cycle <= args.max_cycle:
        parser.error("require 1 <= cycle <= max-cycle")
    if not args.root.is_absolute():
        parser.error("--root must be absolute")
    directory = args.root / f"cycle{args.cycle}"
    previous = args.root / f"cycle{args.cycle - 1}"
    ledger = args.root / "spinup_convergence.csv"
    if args.failure:
        row = read_records(ledger).get(args.cycle, {})
        if row.get("status") in ("cap", "failure", "non-improvement"):
            # Evaluation already wrote the more informative failure and pointer.
            return 1
        record_cycle(
            ledger, args.cycle, float(row.get("nbp_mean_PgC_yr", "nan")),
            float(row.get("drift_PgC_yr_century", "nan")), args.drift_method,
            float(row.get("analytic_reset_PgC", 0.0)), False,
            start_kind=row.get("start_kind", "unknown"), status="failure",
            reset_nonimprovements=row.get("reset_nonimprovements", 0),
            physical_restart=str(physical_restart(directory)), next_restart="",
            error=args.failure)
        return 1
    mean = drift = float("nan")
    reset, accepted, kind, streak = 0.0, False, "unknown", 0
    next_restart, status, error, code = "", "failure", "", 1
    try:
        history = read_records(ledger)
        # Re-evaluate the predecessor, not the retry row for this cycle.
        streak = int(history.get(args.cycle - 1, {}).get("reset_nonimprovements", 0))
        values, tapes = checked_annual_nbp(directory)
        mean, _ = cycle_metrics(values)
        kind = start_kind(directory, previous)
        if kind != "reset":
            streak = 0
        previous_mean = None
        if previous.exists() and kind in ("free", "reset"):
            previous_values, _ = checked_annual_nbp(previous)
            previous_mean, _ = cycle_metrics(previous_values)
        if kind == "free" and previous_mean is not None:
            if start_kind(previous, args.root / f"cycle{args.cycle - 2}") == "free":
                _, drift = cycle_metrics(values, previous_mean=previous_mean)
        if kind == "reset" and previous_mean is not None:
            streak = streak + 1 if abs(mean) >= abs(previous_mean) else 0
        accepted = kind == "free" and accepts_cycle(mean, drift)
        if accepted:
            status, code = "accepted", 0
        elif streak >= 2:
            status, error = "non-improvement", "two consecutive reset non-improvements"
        elif args.cycle == args.max_cycle:
            status, error = "cap", f"maximum cycle {args.max_cycle} reached without acceptance"
        else:
            next_restart = str(physical_restart(directory))
            if abs(mean) >= 0.3:
                from scripts.data.spinup_slow_pool_reset import main as reset_main

                output = directory / f"reset_after_cycle{args.cycle}.npz"
                command = ["--restart", next_restart, "--tapes", *map(str, tapes),
                           "--output", str(output)]
                if reset_main(command) != 0:
                    raise RuntimeError("slow-pool reset refused; loop stopped")
                reset = float("nan")  # unknown until the written ledger is read
                with np.load(output, allow_pickle=False) as restart:
                    meta = json.loads(str(restart["metadata_json"]))
                reset = meta["carbon_slow_pool_reset"]["ledger"]["analytic_reset_PgC"]
                if not np.isfinite(reset):
                    raise ValueError("non-finite reset ledger")
                next_restart = str(output)
            status, code = "continue", 3
    except Exception as exc:
        accepted, status, error, code = False, "failure", str(exc), 1
        next_restart = ""
    record_cycle(ledger, args.cycle, mean, drift, args.drift_method, reset, accepted,
                 start_kind=kind, status=status, reset_nonimprovements=streak,
                 physical_restart=str(physical_restart(directory)),
                 next_restart=next_restart, error=error)
    print(f"cycle {args.cycle}: NBP={mean:+.9g} PgC/yr; drift={drift:+.9g} "
          f"PgC/yr/century (cycle-means); input={kind}; analytic_reset={reset:+.9g} PgC")
    if code == 0:
        print(f"CONVERGED: use {physical_restart(directory)}")
    elif code == 3:
        (directory / "next_restart.txt").write_text(next_restart + "\n")
        print(f"CONTINUE: use {next_restart}")
    else:
        print(f"FAIL: {error}; best-so-far: {ledger.with_suffix('.md')}", file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
