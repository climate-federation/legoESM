#!/usr/bin/env python
"""Dycore acceptance gate, tier 2: the atmosphere test matrix, validated strictly.

    JAX_ENABLE_X64=1 python scripts/matrix/dycore_gate.py --grid latlon
    python scripts/matrix/dycore_gate.py --grid latlon --validate-only DIR

Runs ``run_atmosphere_test_matrix.py --quick --grid G`` (fp64) and then checks
its ``summary.json`` + per-case ``conservation_timeseries.csv`` against the
committed manifest ``tests/dycore_gate/matrix_manifest.json``.  Exits nonzero
on ANY of:

* the matrix run timing out (``--timeout-min``) or leaving no summary;
* a case whose status is not PASS, unless the manifest allow-lists it as a
  SKIP with a reason AND the run's skip note starts with the recorded note
  (any ``NotImplementedError`` inside a runner becomes a SKIP, so an
  allow-list keyed on the case alone would excuse a new, unrelated one);
* a missing, unexpected or duplicate case versus the manifest (keyed
  ``equation_set/test/vertical_coord``), or a resolution change;
* a non-finite metric (wall time, a ``nan``/``inf`` token in the notes, a
  non-finite conservation sample, NaN/Inf in the snapshots or mean series via
  ``validate_matrix_report``'s checks);
* a case whose conservation series is missing although the manifest records
  one, or whose max drift over the run exceeds the committed budget.

Budget of a case = max over the run of ``|X(t) - X(0)| / |X(0)|`` for the
matrix's ``mass_proxy`` / ``energy_proxy`` columns (``abs`` mode, the absolute
change, when ``|X(0)| < 1e-10``: the matrix's own perturbation-variable rule).
See ``docs/dycore_acceptance.md``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "tests" / "dycore_gate" / "matrix_manifest.json"
MATRIX = REPO / "scripts" / "matrix" / "run_atmosphere_test_matrix.py"
GRIDS = ("cubed_sphere", "latlon", "icosahedral", "spectral")

#: the matrix's perturbation-mode threshold (``_PERTURBATION_THRESHOLD`` in
#: run_atmosphere_test_matrix.py): below it the drift is absolute
PERTURBATION_THRESHOLD = 1e-10
#: legacy headroom on a measured max drift, and the floor below which the
#: matrix CSV (``%.12e``, 13 significant digits) cannot resolve a change
LEGACY_HEADROOM = 1.25
CSV_RESOLUTION_FLOOR = 1e-12

_NONFINITE = re.compile(r"(?<![A-Za-z])(nan|[+-]?inf(inity)?)(?![A-Za-z])",
                        re.IGNORECASE)


def case_key(rec: dict) -> str:
    return f"{rec['equation_set']}/{rec['test']}/{rec['vertical_coord']}"


def case_dir(run_dir: Path, rec: dict) -> Path:
    p = (run_dir / rec["equation_set"] / rec["test"] / rec["grid"]
         / rec["resolution"])
    vert = rec.get("vertical_coord") or "none"
    return p / vert if vert != "none" else p


def round_up_2sig(x: float) -> float:
    """Round a positive number UP to 2 significant digits."""
    if x <= 0.0:
        return 0.0
    e = math.floor(math.log10(x)) - 1
    m = math.ceil(round(x / 10.0 ** e, 9))
    return float(f"{m}e{e}")


def legacy_budget(measured: float) -> float:
    return max(round_up_2sig(measured * LEGACY_HEADROOM), CSV_RESOLUTION_FLOOR)


def read_conservation(csv_path: Path) -> dict | None:
    """Max drift of the matrix's mass/energy proxies; None if no series.
    Non-finite samples give NaN drift (fails every budget); the sample
    count, end time and time ordering are returned for the schedule check."""
    if not csv_path.is_file():
        return None
    text = csv_path.read_text()
    if not text.startswith("time_days"):
        return None
    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        return None
    times = [float(r["time_days"]) for r in rows]
    out = {"n_samples": len(rows), "t_end_days": times[-1],
           "times_ok": all(math.isfinite(t) for t in times)
           and all(t1 > t0 for t0, t1 in zip(times, times[1:]))}
    for col, label in (("mass_proxy", "mass"), ("energy_proxy", "energy")):
        vals = [float(r[col]) for r in rows]
        x0 = vals[0]
        mode = "abs" if abs(x0) < PERTURBATION_THRESHOLD else "rel"
        if not all(math.isfinite(v) for v in vals):
            drift = math.nan
        else:
            drift = max(abs(v - x0) for v in vals)
            if mode == "rel":
                drift /= abs(x0)
        out[f"{label}_mode"] = mode
        out[f"{label}_max"] = drift
    return out


#: per-case artifacts whose presence the manifest records from the baseline
ARTIFACTS = ("snapshots_latlon.npz", "snapshots_native.npz",
             "mean_timeseries.csv", "conservation_timeseries.csv")


def present_artifacts(cdir: Path) -> list[str]:
    """Artifacts that exist WITH data (the runner writes ``# No data
    produced`` placeholders for CSVs it did not fill)."""
    out = []
    for name in ARTIFACTS:
        f = cdir / name
        if not f.is_file():
            continue
        if name.endswith(".csv") and f.read_text().startswith("#"):
            continue
        out.append(name)
    return out


def artifact_findings(cdir: Path, rec: dict) -> tuple[list[str], set[str]]:
    """(non-finite findings, range-FAIL keys) from validate_matrix_report's
    checks (reused) over EVERY snapshot representation present.

    Any NaN/Inf is fatal (the report only FAILs above 1 % of cells).  Range
    FAILs come back as ``"<file>:<field>"`` keys: the gate fails on one the
    manifest does not waive (the baselines legitimately trip some, e.g.
    DCMIP upper-level T < 150 K)."""
    from scripts.matrix import validate_matrix_report as vmr
    nonfinite: list[str] = []
    ranges: set[str] = set()
    for npz in ("snapshots_latlon.npz", "snapshots_native.npz"):
        path = cdir / npz
        if not path.is_file():
            continue
        arrays = vmr._load_npz_safely(path)
        if arrays is None:
            nonfinite.append(f"unreadable {npz}")
            continue
        findings: list = []
        vmr._range_check(findings, "atmosphere", rec["test"], rec["grid"],
                         arrays, vmr.ATMO_RANGES, rec.get("equation_set", ""))
        for f in findings:
            if " NaN, " in f.message:
                nonfinite.append(f"{npz}: {f.message}")
            elif " range [" in f.message and f.severity == "FAIL":
                ranges.add(f"{npz}:{f.message.split()[0]}")
    findings = []
    vmr._mean_sanity(findings, "atmosphere", rec["test"], rec["grid"], cdir)
    # ``first_nonfinite_*`` columns are NaN BY DESIGN while the run is finite
    # (the location of the first non-finite wind, none yet); their companion
    # count ``n_nonfinite_*`` is checked to be zero instead.
    nonfinite += [f.message for f in findings if "non-finite" in f.message
                  and "first_nonfinite_" not in f.message]
    mean_csv = cdir / "mean_timeseries.csv"
    if mean_csv.is_file() and mean_csv.read_text().startswith("step"):
        for row in csv.DictReader(mean_csv.read_text().splitlines()):
            for k, v in row.items():
                if k.startswith("n_nonfinite") and not float(v) == 0.0:
                    nonfinite.append(
                        f"mean_timeseries {k}={v} at step {row['step']}")
    return nonfinite, ranges


def validate(run_dir: Path, grid: str, manifest: dict,
             *, check_artifacts: bool = True) -> list[str]:
    """All gate failures for one grid's matrix output (empty = pass)."""
    fails: list[str] = []
    expected = manifest["grids"].get(grid)
    if expected is None:
        return [f"grid {grid!r} has no manifest entry"]
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return [f"no summary.json in {run_dir} (matrix did not finish)"]
    summary = json.loads(summary_path.read_text())
    if summary.get("quick_mode") is not True:
        fails.append("summary.json is not a --quick run")
    records = summary.get("results", [])
    seen: dict[str, dict] = {}
    for rec in records:
        key = case_key(rec)
        if rec.get("grid") != grid:
            fails.append(f"{key}: grid {rec.get('grid')!r} != {grid!r}")
        if key in seen:
            fails.append(f"{key}: duplicate case")
        seen[key] = rec
    cases = expected["cases"]
    for key in sorted(set(cases) - set(seen)):
        fails.append(f"{key}: expected case missing from the run")
    for key in sorted(set(seen) - set(cases)):
        fails.append(f"{key}: case not in the manifest (add it, with budgets)")
    for key in sorted(set(seen) & set(cases)):
        fails += [f"{key}: {m}" for m in
                  _validate_case(run_dir, seen[key], cases[key],
                                 check_artifacts)]
    return fails


def _validate_case(run_dir: Path, rec: dict, exp: dict,
                   check_artifacts: bool) -> list[str]:
    fails: list[str] = []
    status = rec.get("status")
    if rec.get("resolution") != exp["resolution"]:
        fails.append(f"resolution {rec.get('resolution')!r} != manifest "
                     f"{exp['resolution']!r}")
    wall = rec.get("wall_time")
    if not isinstance(wall, (int, float)) or not math.isfinite(wall):
        fails.append(f"non-finite wall_time {wall!r}")
    if _NONFINITE.search(str(rec.get("notes", ""))):
        fails.append(f"non-finite metric in notes: "
                     f"{str(rec.get('notes'))[:160]}")
    skip = exp.get("allowed_skip")
    if status == "SKIP":
        if skip is None:
            fails.append(f"SKIP not allow-listed: {rec.get('notes')}")
        elif str(rec.get("notes", "")) != skip["note_prefix"]:
            fails.append(f"SKIP note changed (allow-list covers exactly "
                         f"{skip['note_prefix']!r}): {rec.get('notes')}")
        return fails
    if status != "PASS":
        return fails + [f"status {status}: {str(rec.get('notes'))[:200]}"]
    if skip is not None:
        return fails + ["allow-listed SKIP now PASSES: register its "
                        "artifacts and budgets in the manifest"]
    cdir = case_dir(run_dir, rec)
    if check_artifacts:
        missing = sorted(set(exp.get("artifacts", ())) -
                         set(present_artifacts(cdir)))
        if missing:
            fails.append(f"missing artifacts {missing}")
        nonfinite, ranges = artifact_findings(cdir, rec)
        fails += nonfinite
        new = sorted(ranges - set(exp.get("range_waivers", ())))
        if new:
            fails.append(f"physical-range FAIL not waived by the baseline: "
                         f"{new}")
    budget = exp.get("conservation")
    got = read_conservation(cdir / "conservation_timeseries.csv")
    if budget is None:
        if got is not None:
            fails.append("conservation series present but not budgeted in "
                         "the manifest (register it)")
        return fails
    if got is None:
        return fails + ["conservation_timeseries.csv missing or empty"]
    if not got["times_ok"]:
        fails.append("conservation times non-finite or not increasing")
    if got["n_samples"] != budget["n_samples_baseline"]:
        fails.append(f"conservation series has {got['n_samples']} samples, "
                     f"baseline {budget['n_samples_baseline']}")
    if not math.isclose(got["t_end_days"], budget["t_end_days"],
                        rel_tol=1e-9, abs_tol=1e-9):
        fails.append(f"conservation series ends at {got['t_end_days']} d, "
                     f"baseline {budget['t_end_days']} d")
    for q in ("mass", "energy"):
        b = budget[q]
        if got[f"{q}_mode"] != b["mode"]:
            fails.append(f"{q} drift mode {got[f'{q}_mode']} != manifest "
                         f"{b['mode']}")
        val = got[f"{q}_max"]
        if not (val <= b["max"]):          # NaN fails
            fails.append(f"{q} max drift {val:.3e} ({b['mode']}) exceeds "
                         f"budget {b['max']:.3e}")
    return fails


def build_grid_entry(run_dir: Path, grid: str, skip_reasons: dict) -> dict:
    """Manifest entry for one grid from a complete fp64 quick-matrix run.
    Every case must be PASS, or SKIP with a reason in ``skip_reasons``."""
    summary = json.loads((run_dir / "summary.json").read_text())
    if summary.get("quick_mode") is not True:
        raise ValueError(f"{run_dir}: not a --quick run")
    cases = {}
    for rec in summary["results"]:
        key = case_key(rec)
        if key in cases:
            raise ValueError(f"{key}: duplicate case")
        entry = {"resolution": rec["resolution"]}
        if rec["status"] == "SKIP":
            if key not in skip_reasons:
                raise ValueError(f"{key}: SKIP with no reason given")
            entry["allowed_skip"] = {"reason": skip_reasons[key],
                                     "note_prefix": rec["notes"]}
        elif rec["status"] != "PASS":
            raise ValueError(f"{key}: baseline status {rec['status']}")
        cdir = case_dir(run_dir, rec)
        if rec["status"] == "PASS":
            entry["artifacts"] = present_artifacts(cdir)
            nonfinite, ranges = artifact_findings(cdir, rec)
            if nonfinite:
                raise ValueError(f"{key}: non-finite baseline {nonfinite}")
            if ranges:
                entry["range_waivers"] = sorted(ranges)
        got = read_conservation(cdir / "conservation_timeseries.csv")
        if got is not None:
            if not got["times_ok"]:
                raise ValueError(f"{key}: bad baseline conservation times")
            cons = {"n_samples_baseline": got["n_samples"],
                    "t_end_days": got["t_end_days"]}
            for q in ("mass", "energy"):
                m = got[f"{q}_max"]
                if not math.isfinite(m):
                    raise ValueError(f"{key}: non-finite baseline {q} drift")
                cons[q] = {"mode": got[f"{q}_mode"], "measured": m,
                           "max": legacy_budget(m)}
            entry["conservation"] = cons
        cases[key] = entry
    return {"cases": cases}


#: PR paths that ALWAYS trigger tier 2 (checked first)
TIER2_RELEVANT = (
    re.compile(r"^packages/[^/]+/legoesm/[^/]+/dynamics/"),
    re.compile(r"^packages/[^/]+/legoesm/(.+/)?grids?/"),
    re.compile(r"^packages/core/"),
    re.compile(r"^packages/coupler/legoesm/driver/"),
    re.compile(r"^src/legoesm/"),
    re.compile(r"^scripts/matrix/"),
    re.compile(r"^tests/dycore_gate/"),
    re.compile(r"(^|/)test_cases/"),
    re.compile(r"^\.github/workflows/dycore-gate\.yml$"),
    re.compile(r"^(pyproject\.toml|uv\.lock|requirements.*\.txt)$"),
)
#: PR paths that provably cannot change the atmosphere matrix: prose and
#: images only (code, data, tests and workflows all can).  Anything that
#: matches neither list RUNS tier 2 (fail-closed: when unsure, run).
TIER2_SAFE = (
    re.compile(r"\.(md|rst|png|jpg|pdf|svg|gif)$"),
    re.compile(r"^\.claude/"),
)


def needs_tier2(paths) -> bool:
    """Fail-closed path classifier: True unless EVERY changed path is safe.
    An empty/unknown change list runs."""
    paths = [p.strip() for p in paths if p.strip()]
    if not paths:
        return True
    for path in paths:
        if any(r.search(path) for r in TIER2_RELEVANT):
            return True
        if not any(r.search(path) for r in TIER2_SAFE):
            return True
    return False


def run_matrix(grid: str, out_dir: Path, timeout_min: float) -> str | None:
    """Run the quick matrix into a FRESH directory; a failure string or None.
    A timeout, a nonzero exit, or a summary.json older than this run fails
    (no stale or partial output can be validated as this run's)."""
    if (out_dir / "summary.json").exists():
        return (f"{out_dir} already holds a summary.json: use a fresh "
                f"--output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, JAX_ENABLE_X64="1")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    cmd = [sys.executable, str(MATRIX), "--quick", "--grid", grid,
           "--output", str(out_dir), "--no-cross-grid-plots"]
    print("+", " ".join(cmd), flush=True)
    start = time.time()
    try:
        proc = subprocess.run(cmd, cwd=REPO, env=env, timeout=timeout_min * 60)
    except subprocess.TimeoutExpired:
        return f"TIMEOUT: matrix exceeded {timeout_min:g} min"
    if proc.returncode != 0:
        return f"matrix exited {proc.returncode}"
    summary = out_dir / "summary.json"
    if not summary.is_file() or summary.stat().st_mtime < start:
        return "matrix left no summary.json from this run"
    return None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--grid", choices=GRIDS)
    p.add_argument("--classify", action="store_true",
                   help="read changed paths on stdin; print true/false "
                        "(does this change need tier 2?)")
    p.add_argument("--output", default=None,
                   help="matrix output dir (default results/dycore_gate/<grid>)")
    p.add_argument("--validate-only", default=None, metavar="DIR",
                   help="skip the run; validate an existing matrix output")
    p.add_argument("--manifest", default=str(MANIFEST))
    p.add_argument("--timeout-min", type=float, default=330.0)
    args = p.parse_args(argv)
    if str(REPO) not in sys.path:       # run as a file: make `scripts` importable
        sys.path.insert(0, str(REPO))
    if args.classify:
        print("true" if needs_tier2(sys.stdin.read().splitlines()) else "false")
        return 0
    if args.grid is None:
        p.error("--grid is required")
    manifest = json.loads(Path(args.manifest).read_text())
    if args.validate_only:
        run_dir = Path(args.validate_only)
    else:
        run_dir = Path(args.output or REPO / "results" / "dycore_gate" / args.grid)
        err = run_matrix(args.grid, run_dir, args.timeout_min)
        if err:
            print(f"DYCORE GATE FAIL [{args.grid}]: {err}")
            if (run_dir / "summary.json").is_file():
                for f in validate(run_dir, args.grid, manifest):
                    print(f"FAIL {args.grid}: {f}")
            return 1
    fails = validate(run_dir, args.grid, manifest)
    for f in fails:
        print(f"FAIL {args.grid}: {f}")
    n = len(manifest["grids"][args.grid]["cases"]) if args.grid in \
        manifest["grids"] else 0
    print(f"DYCORE GATE {'FAIL' if fails else 'PASS'} [{args.grid}]: "
          f"{len(fails)} failure(s), {n} manifest cases")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
