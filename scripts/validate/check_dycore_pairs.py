#!/usr/bin/env python
"""Acceptance check of generated dycore pairs against pre-registered bars.

``--dir SHIFT=PATH`` (repeatable) names the directory of each temperature
shift; every training start of that shift in ``--manifest`` must be there,
nothing else, finite and with its native input.  Conservation is read from
the fp64 end-point budgets in the attributes (computed before the fp32
write): dry air, vapour, and energy plus the lid's p*V as a global-mean flux.
Seconds are the stored stages (ERA5 read to final diagnostics, not the store
write); the first start of each directory compiles and is left out.
Exit status 1 when any bar is missed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

NATIVE = {f"state_{k}" for k in ("delp", "delz", "pt", "q", "u", "v", "w")}


def check(dirs, manifest, *, mass_rel, energy_w_m2, warm_seconds, total_bytes, n_planned):
    """``(rows, summary, failures)`` for ``dirs`` = {shift in K: directory}."""
    want = {}
    for r in json.loads(Path(manifest).read_text())["rows"]:
        if r["split"] == "train":
            want.setdefault(float(r["shift_k"]), []).append(r["start"])
    failures = []
    if set(want) != set(dirs):
        failures.append(f"shifts {sorted(dirs)} given, manifest has {sorted(want)}")
    rows, warm = [], []
    for shift, d in sorted(dirs.items()):
        d = Path(d)
        starts = sorted(want.get(shift, []))
        found = sorted(p.stem for p in d.glob("*.zarr"))
        if found != starts:
            failures.append(f"{d.name}: starts {found} are not the manifest's {starts}")
        if bad := sorted(p.stem for p in d.glob("*.NONFINITE")):
            failures.append(f"{d.name}: non-finite runs {bad}")
        area = float(np.load(d / "grid_static.npz")["area_m2"].astype(np.float64).sum())
        for i, t in enumerate(found):
            ds = xr.open_zarr(str(d / f"{t}.zarr"))
            a = json.loads(ds.attrs["sample"])
            b0, b1 = a["budgets_start"], a["budgets_end"]
            native = [k for k in ds if k.startswith(("in_state_", "state_"))]
            inputs = {k[3:] for k in native if k.startswith("in_")}
            outputs = {k for k in native if not k.startswith("in_")}
            row = dict(
                shift_k=shift, start=t, seconds=sum(a["seconds"].values()), cold=i == 0,
                bytes=sum(f.stat().st_size for f in (d / f"{t}.zarr").rglob("*") if f.is_file()),
                dry_rel=b1["dry_mass"] / b0["dry_mass"] - 1,
                vapour_rel=b1["vapour_mass"] / b0["vapour_mass"] - 1,
                energy_w_m2=(b1["closed_energy"] - b0["closed_energy"])
                / (area * 3600.0 * ds.attrs["hours"]))
            rows.append(row)
            if ds.attrs["delta_t_k"] != shift:
                failures.append(f"{shift:+g} K {t}: store was made with {ds.attrs['delta_t_k']} K")
            if not inputs == outputs == NATIVE:
                failures.append(f"{shift:+g} K {t}: native input {sorted(inputs)} "
                                f"and output {sorted(outputs)} are not {sorted(NATIVE)}")
            if not all(np.isfinite(ds[k].values).all() for k in native):
                failures.append(f"{shift:+g} K {t}: non-finite native state")
            for k, bar in (("dry_rel", mass_rel), ("vapour_rel", mass_rel),
                           ("energy_w_m2", energy_w_m2)):
                if not abs(row[k]) <= bar:             # NaN fails
                    failures.append(f"{shift:+g} K {t}: {k} {row[k]:.3e} beyond {bar:g}")
            if i:
                warm.append(row["seconds"])
    summary = dict(n=len(rows), n_warm=len(warm),
                   warm_median_s=float(np.median(warm)) if warm else float("nan"),
                   planned_bytes=n_planned * max((r["bytes"] for r in rows), default=0))
    if not summary["warm_median_s"] <= warm_seconds:
        failures.append(f"warm median {summary['warm_median_s']:.1f} s beyond {warm_seconds:g} s")
    if not 0 < summary["planned_bytes"] <= total_bytes:
        failures.append(f"{n_planned} samples need {summary['planned_bytes']:.3e} B, "
                        f"limit {total_bytes:.3e} B")
    return rows, summary, failures


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", action="append", required=True, metavar="SHIFT=PATH")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-json", required=True)
    for name in ("--mass-rel", "--energy-w-m2", "--warm-seconds", "--total-bytes"):
        ap.add_argument(name, type=float, required=True)
    ap.add_argument("--n-planned", type=int, required=True)
    a = ap.parse_args(argv)
    dirs = {float(k): v for k, v in (d.split("=", 1) for d in a.dir)}
    bars = dict(mass_rel=a.mass_rel, energy_w_m2=a.energy_w_m2, warm_seconds=a.warm_seconds,
                total_bytes=a.total_bytes, n_planned=a.n_planned)
    rows, summary, failures = check(dirs, a.manifest, **bars)
    Path(a.out_json).write_text(json.dumps(
        dict(bars=bars, summary=summary, failures=failures, rows=rows), indent=1))
    for r in rows:
        print(f"{r['shift_k']:+g} K {r['start']} {r['seconds']:7.1f} s{' cold' if r['cold'] else ''} "
              f"{r['bytes'] / 1e6:.0f} MB dry {r['dry_rel']:+.1e} vapour {r['vapour_rel']:+.1e} "
              f"energy+lid {r['energy_w_m2']:+.2e} W/m2")
    print(summary)
    print("\n".join(f"MISSED {f}" for f in failures) or f"all bars met, {len(rows)} samples")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
