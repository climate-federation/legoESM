"""Issue #1354 status figure: global temperature over a multi-year MPAS AMIP
chain vs the July-2026 runaway control.

Reads the per-day log lines (``Day N: T=[min,max]K mean=..K ... CWV=..``) of
a year-1 run and its continuation links, stitched to absolute days by
``monitor_century_amip.parse_day_lines``.  The July control is the
issue-comment table (log values of job 26488303), and
its twin's death (day 165.6, T_max 349.4 K then NaN) from the issue body.

Usage (repo root on sys.path, e.g. from the repo root):
  python -m scripts.plot.plot_mpas_thermal_runaway_status YEAR1_RUN_DIR CHAIN_LINKS_DIR OUT.png \
      --expected-start-day 1 --expected-end-day 1825

Different configurations are shown for context, not a controlled reproduction.
The July runaway remains investigated/open; no rerun is authorized (B18).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from legoesm.io.git_provenance import git_provenance
from scripts.validate.monitor_century_amip import parse_day_lines

# Okabe-Ito.
_BLUE, _ORANGE, _VERM = "#0072B2", "#E69F00", "#D55E00"

# Issue #1354 comments (control job 26488303, sink OFF): absolute day -> K.
JULY_CONTROL_DAY = np.array([30.0, 40.0, 53.1, 150, 180, 210, 240, 270])
JULY_CONTROL_TMEAN = np.array([249.8, 250.1, 251.8, 253.2, 258.1, 262.9,
                               265.0, 265.1])
TWIN_DEATH_DAY, TWIN_DEATH_TMAX = 165.6, 349.4
_RAW_DAY_RE = re.compile(r"^\s*Day\s+\S+:")
_PS_RE = re.compile(r"\bp_s=(\S+?)hPa(?:\s|$)")


def load_chain(year1: Path, links: Path, *, expected_start_day: int,
               expected_end_day: int) -> np.ndarray:
    """(day, T_min, T_max, T_mean, u_max, CWV) rows, absolute days."""
    if expected_start_day < 1 or expected_end_day < expected_start_day:
        raise SystemExit("invalid expected day range")
    for directory, pattern in ((year1, "run.log"), (links, "run_link*.log")):
        if not directory.is_dir() or not list(directory.glob(pattern)):
            raise SystemExit(f"missing input logs: {directory} / {pattern}")
    a = parse_day_lines(year1, pattern="run.log")
    b = parse_day_lines(links, pattern="run_link*.log")
    arr = np.concatenate([a, b])
    # The shared parser's regex skips a Day line with a nan/inf field, which
    # would hide exactly the blow-up this figure is for: count raw Day lines.
    raw_lines = [
        line for d, pat in ((year1, "run.log"), (links, "run_link*.log"))
        for log in d.glob(pat)
        for line in log.read_text(errors="replace").splitlines()
        if _RAW_DAY_RE.match(line)]
    n_raw = len(raw_lines)
    if n_raw != len(arr):
        raise SystemExit(f"{n_raw - len(arr)} Day line(s) not parseable "
                         "(non-finite value?)")
    # p_s is skipped by the shared parser; do not hide a pressure blow-up.
    for line in raw_lines:
        pressure = _PS_RE.search(line)
        try:
            finite_pressure = pressure is not None and np.isfinite(float(pressure[1]))
        except ValueError:
            finite_pressure = False
        if not finite_pressure:
            raise SystemExit("missing, malformed or non-finite p_s in Day line")
    if arr.size == 0:
        raise SystemExit(f"no Day lines under {year1} / {links}")
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    # A mis-stitched link would silently shift the day axis the claim rests
    # on, so the stitched days must be one per day with no gap or repeat.
    if not np.all(np.diff(arr[:, 0]) == 1.0):
        raise SystemExit("stitched days are not contiguous daily samples")
    if (arr[0, 0] != expected_start_day or arr[-1, 0] != expected_end_day):
        raise SystemExit(f"expected days {expected_start_day}-{expected_end_day}, "
                         f"got {arr[0, 0]:g}-{arr[-1, 0]:g}")
    return arr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("year1", type=Path)
    ap.add_argument("links", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--expected-start-day", type=int, required=True)
    ap.add_argument("--expected-end-day", type=int, required=True)
    ap.add_argument("--label", default=None,
                    help="user-supplied description; configuration is not verified")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = load_chain(args.year1, args.links,
                     expected_start_day=args.expected_start_day,
                     expected_end_day=args.expected_end_day)
    if not np.all(np.isfinite(arr)):
        raise SystemExit("non-finite value in the parsed log rows")
    day, tmax, tmean, cwv = arr[:, 0], arr[:, 2], arr[:, 3], arr[:, 5]
    label = (f"User label (unverified): {args.label}" if args.label
             else "AMIP chain (configuration unverified)")
    inputs = sorted([args.year1 / "run.log", *args.links.glob("run_link*.log")])
    provenance = {
        "plotting_code": git_provenance(__file__)._asdict(),
        "simulation_code": "not inferred from daily log lines",
        "inputs": [{"path": str(p.resolve()),
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs],
        "arguments": {k: str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()},
        "july_sources": [
            "https://github.com/climate-federation/legoESM/issues/1354",
            "https://github.com/climate-federation/legoESM/issues/1354#issuecomment-5090097447",
            "https://github.com/climate-federation/legoESM/issues/1354#issuecomment-5097411729",
        ],
    }
    provenance_json = json.dumps(provenance, sort_keys=True)
    print(f"provenance={provenance_json}")
    print(f"rows={len(day)} days {day.min():.1f}-{day.max():.1f}")
    for lo, hi in [(130, 260), (0, day.max())]:
        m = (day >= lo) & (day <= hi)
        if not m.any():
            continue
        print(f"days {lo}-{hi:.0f}: T_mean {tmean[m].min():.2f}-"
              f"{tmean[m].max():.2f} K, T_max peak {tmax[m].max():.1f} K, "
              f"CWV {cwv[m].min():.1f}-{cwv[m].max():.1f} kg/m2")

    fig, ax = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True)
    ax[0].plot(day, tmean, color=_BLUE, lw=0.8, label=label)
    ax[0].plot(JULY_CONTROL_DAY, JULY_CONTROL_TMEAN, "o-", color=_ORANGE,
               label="Jul-2026 control, L30 sigma, Bechtold+Louis, dt 75 s "
               "(issue table, job 26488303)")
    ax[0].axvspan(130, 260, color="0.9", zorder=0,
                  label="original runaway window, days 130-260")
    ax[0].set_ylabel("dp-weighted mean T [K]\n(equal cell weights)")
    ax[0].legend(fontsize=8, loc="center right")
    ax[1].plot(day, tmax, color=_BLUE, lw=0.8, label=label)
    ax[1].plot([TWIN_DEATH_DAY], [TWIN_DEATH_TMAX], "X", ms=10, color=_VERM,
               label="Jul-2026 twin: T_max 349 K then NaN, day 165.6")
    ax[1].axvspan(130, 260, color="0.9", zorder=0)
    ax[1].set_ylabel("global max T [K]")
    ax[1].set_xlabel("simulated day (absolute)")
    ax[1].legend(fontsize=8, loc="center right")
    fig.suptitle("#1354 July runaway unresolved: different configurations\n"
                 f"days {day.min():.0f}-{day.max():.0f}, n={len(day)} daily "
                 f"log samples (real model output)", fontsize=10)
    code = provenance["plotting_code"]
    fig.text(0.01, 0.01,
             f"Plot code: {code['commit'] or 'unknown'}; dirty={code['dirty']}; "
             f"{len(inputs)} input logs (paths, hashes, flags in PNG metadata)", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130, metadata={"Description": provenance_json})
    plt.close(fig)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
