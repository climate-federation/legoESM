#!/usr/bin/env python
"""Global TRENDY spin-up totals against forcing year, with one curve per cycle.

Read <runs>/trendy_spinup/cycle*/seg*/lmip_biophys.annual.<YYYY>.nc.
Fluxes are annual-mean gC m-2 day-1 per land area; pools are annual-mean
gC m-2 per land area. Integrals use cell area times land_fraction over ALL
latitudes. Fluxes use the driver's 365-day noleap year. NBP is read directly
(positive = land gaining carbon), not reconstructed from process fluxes.

Usage::

    python scripts/plot/plot_gcb2026_spinup_cycles.py --runs-dir /path/to/runs

The default output is <runs>/trendy_spinup/spinup_cycles.png and a sibling
CSV with units in the headers. Missing years remain NaN in curves and blank
in the CSV. Colours identify cycles (palette repeats); line styles identify
quantities. Empty cycle directories are retained with n=0.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

# Also support execution by absolute path from outside the repository.
if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.plot.plot_gcb2026_baseline_maps import (
    DAYS_PER_YEAR, cell_area_m2, to_global_ascending,
)
from scripts.plot.plot_gcb2026_reference import OKABE_ITO

DEFAULT_RUNS_DIR = Path("/work/bb1596/b381103/diffESM/data/gcb2026/runs")
YEARS = np.arange(1901, 1921)
FLUXES = ("c_gpp", "c_r_auto", "c_r_het", "NBP")
SOM_POOLS = ("C_som_active", "C_som_slow", "C_som_passive")
SOM_LABEL = "+".join(SOM_POOLS)
POOLS = ("C_total", "C_wood", SOM_LABEL)
VARIABLES = FLUXES + POOLS
LINE_STYLES = ("-", "--", "-.", ":")
GRAMS_PER_PGC = 1e15  # exact unit conversion


def global_total_pgc(field, lat, lon, land_fraction, *, year, variable):
    """Integrate a per-land-area field; daily flux inputs still need days/year.

    Reuse the baseline map's grid ordering and spherical cell areas, but not
    its total helper's Antarctica exclusion or its silent land-NaN skipping.
    Non-finite ocean fields are ignored only where land_fraction is zero.
    """
    field, _, edges, longitude = to_global_ascending(field, lat, lon)
    fraction = to_global_ascending(land_fraction, lat, lon)[0]
    if not np.all(np.isfinite(fraction) & (fraction >= 0) & (fraction <= 1)):
        raise ValueError(f"year {year}: land_fraction must be finite and in [0, 1]")
    land = fraction > 0
    bad = land & ~np.isfinite(field)
    if np.any(bad):
        raise ValueError(
            f"year {year}: {variable}: {np.count_nonzero(bad)} land cell(s) "
            "contain NaN or infinity")
    weights = cell_area_m2(edges, longitude) * fraction
    return float(np.sum(np.where(land, field, 0.0) * weights) / GRAMS_PER_PGC)


def annual_totals(path: Path, year: int) -> dict[str, float]:
    """Read one annual slot and integrate each requested field before summing SOM."""
    import xarray as xr

    with xr.open_dataset(path, decode_times=False) as ds:
        if ds.sizes.get("time") != 1:
            raise ValueError(f"{path}: expected exactly one annual time slot")
        ds = ds.isel(time=0, drop=True)
        land_fraction = ds.land_fraction.transpose("lat", "lon").values
        totals = {}
        for variable in FLUXES + ("C_total", "C_wood") + SOM_POOLS:
            totals[variable] = global_total_pgc(
                ds[variable].transpose("lat", "lon").values,
                ds.lat.values, ds.lon.values, land_fraction,
                year=year, variable=variable,
            ) * (DAYS_PER_YEAR if variable in FLUXES else 1.0)
    totals[SOM_LABEL] = sum(totals.pop(variable) for variable in SOM_POOLS)
    return totals


def load_cycles(runs_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Discover numerically ordered cycles; leave missing years as NaN gaps."""
    root = Path(runs_dir) / "trendy_spinup"
    cycles = sorted(
        (p for p in root.glob("cycle*") if p.is_dir() and re.fullmatch(r"cycle\d+", p.name)),
        key=lambda p: (int(p.name[5:]), p.name),
    )
    result = {}
    n_files = 0
    for cycle in cycles:
        series = {variable: np.full(YEARS.size, np.nan) for variable in VARIABLES}
        seen = {}
        for path in sorted(cycle.glob("seg*/lmip_biophys.annual.[0-9][0-9][0-9][0-9].nc")):
            year = int(path.name.split(".")[-2])
            if year in seen:
                raise ValueError(f"{cycle.name}: two annual tapes for {year}: {seen[year]} and {path}")
            if year not in YEARS:
                raise ValueError(f"{path}: forcing year {year} outside {YEARS[0]}-{YEARS[-1]}")
            seen[year] = path
            for variable, total in annual_totals(path, year).items():
                series[variable][year - YEARS[0]] = total
            n_files += 1
        result[cycle.name] = series
    if not n_files:
        raise FileNotFoundError(f"no cycle*/seg*/lmip_biophys.annual.<YYYY>.nc under {root}")
    return result


def write_outputs(cycles, output: Path, run_name: str):
    """Write a two-panel PNG and a CSV containing exactly the plotted series."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(13, 9), layout="constrained")
    cycle_handles = []
    counts = []
    for index, (cycle, series) in enumerate(cycles.items()):
        colour = OKABE_ITO[index % len(OKABE_ITO)]
        count = np.count_nonzero(np.isfinite(series["C_total"]))
        counts.append(f"{cycle}: n={count} years")
        cycle_handles.append(Line2D([], [], color=colour, label=cycle))
        for axis, variables in zip(axes, (FLUXES, POOLS)):
            for variable, style in zip(variables, LINE_STYLES):
                axis.plot(YEARS, series[variable], color=colour, linestyle=style, marker=".")
    for axis, variables, units in zip(axes, (FLUXES, POOLS), ("PgC/yr", "PgC")):
        handles = [Line2D([], [], color="black", linestyle=style, label=variable)
                   for variable, style in zip(variables, LINE_STYLES)]
        quantity_legend = axis.legend(handles=handles, loc="upper left")
        axis.add_artist(quantity_legend)
        axis.legend(handles=cycle_handles, loc="upper right")
        axis.set_ylabel(f"Global {'flux' if variables == FLUXES else 'pool'} ({units})")
        axis.grid(alpha=0.25)
    axes[0].set_title("Annual carbon fluxes (NBP positive into land)")
    axes[1].set_title("Annual mean carbon pools")
    axes[1].set_xlabel("Forcing year")
    axes[1].set_xlim(YEARS[0], YEARS[-1])
    axes[1].set_xticks(YEARS)
    fig.suptitle(f"{run_name} | forcing {YEARS[0]}-{YEARS[-1]}\n" + "; ".join(counts), wrap=True)
    try:
        fig.savefig(output, dpi=160)
    finally:
        plt.close(fig)

    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cycle", "forcing_year"] +
                        [f"{v} ({'PgC/yr' if v in FLUXES else 'PgC'})" for v in VARIABLES])
        for cycle, series in cycles.items():
            for index, year in enumerate(YEARS):
                values = [series[v][index] for v in VARIABLES]
                writer.writerow([cycle, year] + ["" if np.isnan(v) else v for v in values])
    return output, csv_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--output", type=Path, help="PNG path; CSV uses the same stem")
    parser.add_argument("--run-name", help="title prefix; default: trendy_spinup")
    args = parser.parse_args(argv)
    output = args.output or args.runs_dir / "trendy_spinup" / "spinup_cycles.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must have a .png suffix")
    cycles = load_cycles(args.runs_dir)
    for path in write_outputs(cycles, output, args.run_name or "trendy_spinup"):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
