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
  SKIP with a reason AND the run's (120-character truncated) skip note
  equals the recorded one exactly
  (any ``NotImplementedError`` inside a runner becomes a SKIP, so an
  allow-list keyed on the case alone would excuse a new, unrelated one);
* a missing, unexpected or duplicate case versus the manifest (keyed
  ``equation_set/test/vertical_coord``), or a resolution change;
* a non-finite metric (wall time, a ``nan``/``inf`` token in the notes, a
  non-finite conservation sample, NaN/Inf in the snapshots or mean series via
  ``validate_matrix_report``'s checks);
* a case whose conservation series is missing although the manifest records
  one, or whose max drift over the run exceeds the committed budget;
* a cube case's FV3 ``te0_2d`` energy drift above its own budget
  (``fv3_te``, in addition to the energy budget);
* an analytic error norm above its frozen limit, including the gate's own
  norms re-computed from the saved snapshots (``recomputed_errors``).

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
#: the matrix entry point: the solver-identity recording shim around
#: run_atmosphere_test_matrix.py
MATRIX = REPO / "scripts" / "matrix" / "_gate_matrix_shim.py"
GRIDS = ("cubed_sphere", "latlon", "icosahedral", "spectral", "speedy",
         "icon")

#: the matrix's perturbation-mode threshold (``_PERTURBATION_THRESHOLD`` in
#: run_atmosphere_test_matrix.py): below it the drift is absolute
PERTURBATION_THRESHOLD = 1e-10
#: legacy headroom on a measured max drift, and the floor below which the
#: matrix CSV (``%.12e``, 13 significant digits) cannot resolve a change
LEGACY_HEADROOM = 1.25
CSV_RESOLUTION_FLOOR = 1e-12

_NONFINITE = re.compile(r"(?<![A-Za-z])(nan|[+-]?inf(inity)?)(?![A-Za-z])",
                        re.IGNORECASE)


def _vert(rec: dict) -> str:
    """The vertical coordinate, normalised the same way for the case key
    and the artifact directory (None / "" / "none" are one value)."""
    return rec.get("vertical_coord") or "none"


def case_key(rec: dict) -> str:
    return f"{rec['equation_set']}/{rec['test']}/{_vert(rec)}"


def case_dir(run_dir: Path, rec: dict) -> Path:
    p = (run_dir / rec["equation_set"] / rec["test"] / rec["grid"]
         / rec["resolution"])
    vert = _vert(rec)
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


#: a baseline drift above this is resolved dynamics, not round-off: the run
#: must then show at least EVOLUTION_FRACTION of it (a run that did not
#: integrate -- a frozen series on the right timestamps -- fails)
EVOLUTION_THRESHOLD = 100 * CSV_RESOLUTION_FLOOR
EVOLUTION_FRACTION = 0.5


def evolution_floor(measured: float) -> float:
    return EVOLUTION_FRACTION * measured if measured > EVOLUTION_THRESHOLD \
        else 0.0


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
    out = {"n_samples": len(rows), "t_end_days": times[-1], "times": times,
           "times_ok": all(math.isfinite(t) for t in times)
           and all(t1 > t0 for t0, t1 in zip(times, times[1:]))}
    for col, label in (("mass_proxy", "mass"), ("energy_proxy", "energy")):
        d = _series_drift([float(r[col]) for r in rows])
        out[f"{label}_mode"] = d["mode"]
        out[f"{label}_max"] = d["max"]
        out[f"{label}_x0"] = d["x0"]
    return out


def _series_drift(vals: list[float]) -> dict:
    """``{mode, max, x0}``: max ``|X(t) - X(0)|`` over the series, relative
    to ``|X(0)|`` (``rel``) unless ``|X(0)| < PERTURBATION_THRESHOLD``
    (``abs``); a non-finite sample makes it NaN."""
    x0 = vals[0]
    mode = "abs" if abs(x0) < PERTURBATION_THRESHOLD else "rel"
    if not all(math.isfinite(v) for v in vals):
        drift = math.nan
    else:
        drift = max(abs(v - x0) for v in vals)
        if mode == "rel":
            drift /= abs(x0)
    return {"mode": mode, "max": drift, "x0": x0}


#: FV3's own total-energy measure (``te0_2d``, compute_total_energy, no lid
#: work) that the cube rows write NEXT TO the gated ``H = te + p_top Phi_top``
#: in ``mean_timeseries.csv``: budgeted separately (manifest ``fv3_te``)
FV3_TE_COLUMN = "total_energy_fv3_te"


def read_scalar_drift(csv_path: Path, column: str = FV3_TE_COLUMN) -> dict | None:
    """:func:`_series_drift` of the requested column of a
    case's ``mean_timeseries.csv``; None if the file or column is absent
    (an unparsable sample reads NaN and fails)."""
    if not csv_path.is_file():
        return None
    rows = list(csv.DictReader(csv_path.read_text().splitlines()))
    if not rows or column not in rows[0]:
        return None
    vals, times = [], []
    for r in rows:
        for col, out in ((column, vals), ("time_days", times)):
            try:
                out.append(float(r[col]))
            except (KeyError, TypeError, ValueError):
                out.append(math.nan)
    return {**_series_drift(vals), "times": times}


def freeze_scalar_entry(got: dict, column: str = FV3_TE_COLUMN) -> dict:
    """A scalar's reviewed drift contract; dry total energy uses exact x1.25,
    from the CSV's resolution up."""
    m = got["max"]
    if not math.isfinite(m):
        raise ValueError(f"non-finite baseline {column} drift ({m!r})")
    maximum = (max(m * LEGACY_HEADROOM, CSV_RESOLUTION_FLOOR)
               if column == "total_energy" else legacy_budget(m))
    return {"column": column, "mode": got["mode"], "measured": m,
            "max": maximum, "min": evolution_floor(m),
            "x0": got["x0"], "times_days": got["times"]}


def scalar_budget_failures(frozen: dict | None, got: dict | None,
                           allow_unfrozen: bool = False, *,
                           label: str = "FV3 te",
                           column: str = FV3_TE_COLUMN) -> list[str]:
    """The scalar drift within its own frozen budget (in ADDITION to the
    energy budget on H); a series the manifest does not budget, or a
    budgeted one that disappeared, fails."""
    if got is None:
        return [] if frozen is None else [
            f"{label} series ({column}) missing although budgeted"]
    if frozen is None:
        return [] if allow_unfrozen else [
            f"{label} series ({column}) present but not budgeted in "
            "the manifest"]
    fails = []
    want = frozen["times_days"]
    if len(got["times"]) != len(want) or not all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            for a, b in zip(got["times"], want)):
        fails.append(f"{label} sample times differ from the baseline")
    if not math.isclose(got["x0"], frozen["x0"], rel_tol=IC_RTOL,
                        abs_tol=1e-300):
        fails.append(f"{label} initial integral {got['x0']!r} != baseline "
                     f"{frozen['x0']!r} (initial condition changed)")
    if got["mode"] != frozen["mode"]:
        fails.append(f"{label} drift mode {got['mode']} != manifest "
                     f"{frozen['mode']}")
    if not (got["max"] <= frozen["max"]):          # NaN fails
        fails.append(f"{label} max drift {got['max']:.3e} ({frozen['mode']}) "
                     f"exceeds its budget {frozen['max']:.3e}")
    if not (got["max"] >= frozen.get("min", 0.0)):
        fails.append(f"{label} max drift {got['max']:.3e} below the evolution "
                     f"floor {frozen['min']:.3e}")
    return fails


#: per-case artifacts whose schema the manifest records from the baseline
ARTIFACTS = ("snapshots_latlon.npz", "snapshots_native.npz",
             "mean_timeseries.csv", "conservation_timeseries.csv")
#: SCOPE: the gate validates exactly these four per-case files (the ones
#: every matrix runner writes through the shared output path).  Other files
#: a runner may add (plots, matched_timeseries.csv, namelists) are outside
#: the gate's contract and are neither required nor checked.


def _array_schema(a) -> list:
    """[shape, n_nonfinite, dtype, sha of the non-finite mask or None]: the
    mask digest pins WHERE values are non-finite, not just how many."""
    import hashlib

    import numpy as np
    if a.dtype.kind in "fc":
        bad = ~np.isfinite(a)
        n = int(bad.sum())
        sha = hashlib.sha256(np.packbits(bad.ravel()).tobytes()).hexdigest()[
            :16] if n else None
    else:
        n, sha = 0, None
    return [list(a.shape), n, a.dtype.str, sha]


def artifact_schema(cdir: Path) -> dict:
    """Schema of each artifact present WITH data (the runner writes a
    ``# No data produced`` placeholder for a CSV it did not fill):
    npz -> {array: [shape, n_nonfinite, dtype]}; csv -> {columns, rows,
    nonfinite: {column: count}, ragged_rows}.  An unreadable file is
    ``{"error": ...}``."""
    import numpy as np
    out: dict = {}
    for name in ARTIFACTS:
        f = cdir / name
        if not f.is_file():
            continue
        if name.endswith(".npz"):
            try:
                with np.load(f, allow_pickle=False) as d:
                    out[name] = {k: _array_schema(d[k]) for k in d.files}
            except Exception as exc:  # noqa: BLE001 -- reported as a failure
                out[name] = {"error": str(exc)[:120]}
            continue
        text = f.read_text()
        if text.startswith("#"):
            continue
        rows = list(csv.reader(text.splitlines()))
        if not rows:
            continue
        cols, body = rows[0], rows[1:]
        nonfinite = {}
        for j, c in enumerate(cols):
            rows_bad = []
            for i, r in enumerate(body):
                try:
                    ok = math.isfinite(float(r[j]))
                except (ValueError, IndexError):
                    ok = False
                if not ok:
                    rows_bad.append(i)
            if rows_bad:
                nonfinite[c] = rows_bad      # WHERE, not how many
        out[name] = {"columns": cols, "rows": len(body), "nonfinite": nonfinite,
                     "ragged_rows": sum(len(r) != len(cols) for r in body)}
    return out


def schema_failures(base: dict, got: dict) -> list[str]:
    """Artifacts, arrays, columns, shapes, dtypes or sizes that differ from
    the baseline (exact key sets), more non-finite values than the
    baseline, ragged CSV rows, or ANY unreadable artifact."""
    fails = [f"{n} unreadable: {g['error']}" for n, g in got.items()
             if "error" in g]
    fails += [f"unexpected artifact {n} (no baseline schema)"
              for n in sorted(set(got) - set(base))]
    for name, bs in base.items():
        gs = got.get(name)
        if gs is None:
            fails.append(f"missing artifact {name}")
            continue
        if "error" in gs:
            continue
        if name.endswith(".npz"):
            if set(gs) != set(bs):
                fails.append(f"{name}: arrays {sorted(set(gs) ^ set(bs))} "
                             f"missing or unexpected")
            for arr, (shape, nbad, dtype, sha) in bs.items():
                if arr not in gs:
                    continue
                gshape, gbad, gdtype, gsha = gs[arr]
                if gshape != shape or gdtype != dtype:
                    fails.append(f"{name}: {arr} {gshape} {gdtype} != "
                                 f"baseline {shape} {dtype}")
                elif gbad and (gbad > nbad or gsha != sha):
                    fails.append(f"{name}: {arr} has {gbad} non-finite "
                                 f"values at locations the baseline does "
                                 f"not ({nbad} baseline)")
        else:
            if gs["columns"] != bs["columns"] or gs["rows"] != bs["rows"] \
                    or gs["ragged_rows"]:
                fails.append(f"{name}: columns/rows changed or ragged "
                             f"({gs['rows']} rows, baseline {bs['rows']})")
            for c in gs["columns"]:
                new = sorted(set(gs["nonfinite"].get(c, []))
                             - set(bs["nonfinite"].get(c, [])))
                if new:
                    fails.append(f"{name}: column {c} non-finite at rows "
                                 f"{new[:10]} where the baseline is finite")
    return fails


#: relative tolerance for initial-condition fingerprints (the IC and its
#: integrals are deterministic fp64; only round-off may differ)
IC_RTOL = 1e-9


#: an inter-frame RMS change must exceed this many storage-dtype ulps of
#: the field's scale to count as evolution
EVOLUTION_ULPS = 64


def _frame_changed(prev, cur) -> bool:
    import numpy as np
    ok = np.isfinite(prev) & np.isfinite(cur)
    if not ok.any():
        return False
    p, c = prev[ok].astype(np.float64), cur[ok].astype(np.float64)
    scale = max(float(np.max(np.abs(p))), float(np.max(np.abs(c))), 1e-300)
    tol = EVOLUTION_ULPS * float(np.finfo(prev.dtype).eps) * scale
    return bool(np.sqrt(np.mean((c - p) ** 2)) > tol)


def snapshot_checks(cdir: Path) -> dict:
    """Per snapshot file: the saved ``steps`` / ``times_days`` schedule, the
    first frame's (nan)mean and (nan)std of every time-major float array
    (an initial-condition fingerprint), and each evolving array's
    frame-to-frame change pattern (``_frame_changed``)."""
    import numpy as np
    out = {}
    for name in ("snapshots_latlon.npz", "snapshots_native.npz"):
        f = cdir / name
        if not f.is_file():
            continue
        try:
            d = np.load(f, allow_pickle=False)
        except Exception:  # noqa: BLE001 -- schema_failures reports it
            continue
        with d:
            n_t = int(d["steps"].shape[0]) if "steps" in d.files else None
            entry = {"steps": d["steps"].tolist() if n_t else None,
                     "times_days": d["times_days"].tolist()
                     if "times_days" in d.files else None,
                     "first": {}, "evolves": []}
            for k in d.files:
                a = d[k]
                if k in ("steps", "times_days") or a.dtype.kind != "f" or \
                        not n_t or a.ndim < 2 or a.shape[0] != n_t:
                    continue
                first = a[0].astype(np.float64)
                if np.isfinite(first).any():
                    entry["first"][k] = [float(np.nanmean(first)),
                                         float(np.nanstd(first))]
                # frame-to-frame change pattern: the RMS change over paired
                # finite cells must exceed EVOLUTION_ULPS storage-dtype ulps
                # of the field scale (a repeated frame or a one-ULP change
                # is "no change"; a large change, even in one cell, counts)
                pattern = [_frame_changed(a[i - 1], a[i])
                           for i in range(1, n_t)]
                if any(pattern):
                    entry["evolves"].append(k)
                    entry.setdefault("changes", {})[k] = pattern
            out[name] = entry
    return out


def snapshot_failures(base: dict, got: dict) -> list[str]:
    """Schedule, initial-condition fingerprint and evolution vs baseline."""
    fails = []
    for name, b in base.items():
        g = got.get(name)
        if g is None:
            fails.append(f"{name}: no snapshot checks (missing/unreadable)")
            continue
        for k in ("steps", "times_days"):
            if g[k] != b[k]:
                fails.append(f"{name}: saved {k} differ from the baseline")
        for arr, (mean, std) in b["first"].items():
            gm = g["first"].get(arr)
            if gm is None or not all(
                    math.isclose(x, y, rel_tol=IC_RTOL, abs_tol=1e-12)
                    for x, y in zip(gm, (mean, std))):
                fails.append(f"{name}: {arr} first frame {gm} != baseline "
                             f"{[mean, std]} (initial condition changed)")
        for arr in b["evolves"]:
            want = b.get("changes", {}).get(arr, [])
            have = g.get("changes", {}).get(arr, [])
            if arr not in g["evolves"] or len(have) != len(want) or any(
                    w and not h for w, h in zip(want, have)):
                fails.append(f"{name}: {arr} stopped evolving between saved "
                             f"frames where the baseline changed")
    return fails


# ---- reference (analytic) errors of the evolved fields --------------------

#: an analytic / reference error norm the matrix runner records in a case's
#: notes (Williamson 2 ``L2=``/``Linf=``, the cosine bell's ``L1=/L2=/Linf=``,
#: DCMIP 1-2 ``q1 L1=...``, the DCMIP 1-x ``IC-projection qN L2=``)
_ERR_TOKEN = re.compile(r"^(L1|L2|Linf)=([^\s,;()]+)$")
#: exact steady solutions: the analytic reference is the initial state, so
#: the error is the departure of the last saved frame from the first
#: (JW06 steady state and its rotated form; DCMIP 2012 2-0 rest over
#: terrain)
STEADY_CASES = ("baroclinic_steady", "rotated_steady", "rest_state_topo")
#: the evolved-field error norms each analytic case MUST report (a run, or
#: a freeze, missing one fails): Williamson 2 against its steady analytic
#: solution, the cosine bells after one revolution, DCMIP 1-2 against its
#: analytic final tracer.  DCMIP 1-1 and 1-3 report only an IC-projection
#: norm on the quick deck (no evolved reference): gated as frozen, not
#: required here.
EXPECTED_REFERENCE_NOTES = {
    "williamson2": ("L2", "Linf"),
    "cosine_bell": ("L1", "L2", "Linf"),
    "cosine_bell_a0": ("L1", "L2", "Linf"),
    "dcmip_transport_12": ("q1 L1", "q1 L2", "q1 Linf"),
}


def note_errors(notes) -> dict[str, float]:
    """``{name: value}`` of the error norms in a case's notes.  The name is
    the norm with up to two words before it in its comma-separated
    segment (``"q1 L2"``, ``"IC-projection q1 L2"``); a repeated name gets
    ``#2``, ``#3``.  An unparsable value reads NaN (and fails)."""
    out: dict[str, float] = {}
    for seg in str(notes or "").split(","):
        words: list[str] = []
        for tok in seg.split():
            m = _ERR_TOKEN.match(tok)
            if m is None:
                words.append(tok)
                continue
            name = " ".join(words[-2:] + [m.group(1)])
            key, i = name, 1
            while key in out:
                i += 1
                key = f"{name}#{i}"
            try:
                out[key] = float(m.group(2))
            except ValueError:
                out[key] = math.nan
    return out


def steady_errors(cdir: Path) -> dict[str, tuple[float, str]]:
    """``{"steady <file>:<array>": (error, "abs")}``: the RMS departure of
    the last saved frame from the first, in the field's units (absolute: a
    relative norm is undefined for a reference at rest, such as the
    rest-state winds or the JW06 meridional wind).  Non-finite cells make
    the error NaN (and fail)."""
    import numpy as np
    out = {}
    for name in ("snapshots_latlon.npz", "snapshots_native.npz"):
        f = cdir / name
        if not f.is_file():
            continue
        try:
            d = np.load(f, allow_pickle=False)
        except Exception:  # noqa: BLE001 -- schema_failures reports it
            continue
        with d:
            n_t = int(d["steps"].shape[0]) if "steps" in d.files else 0
            for k in d.files:
                a = d[k]
                if k in ("steps", "times_days") or a.dtype.kind != "f" or \
                        n_t < 2 or a.ndim < 2 or a.shape[0] != n_t:
                    continue
                first = a[0].astype(np.float64)
                last = a[-1].astype(np.float64)
                err = float(np.sqrt(np.mean((last - first) ** 2)))
                out[f"steady {name}:{k}"] = (err if math.isfinite(err)
                                             else math.nan, "abs")
    return out


#: analytic cases whose evolved-field error the gate RE-COMPUTES itself from
#: the saved regridded snapshots (``snapshots_latlon.npz``, which carries
#: its lat/lon), instead of trusting the norm the runner wrote in the notes:
#: ``test -> (saved array, analytic reference)``.  Reference ``initial`` =
#: the first saved frame (Williamson 2 is steady, DCMIP 1-2 is a flow
#: reversal whose exact final tracer is the IC -- the runner's own
#: references; the first frame is pinned by the snapshot IC fingerprint);
#: ``cosine_bell`` = ``legoesm.atmosphere.idealized.cosine_bell.cosine_bell_exact`` at
#: the last saved time, with the matrix case's rotation angle.
RECOMPUTED_REFERENCE = {
    "williamson2": ("height", "initial"),
    "cosine_bell": ("height", "cosine_bell"),
    "cosine_bell_a0": ("height", "cosine_bell"),
    "dcmip_transport_12": ("q1_3d", "initial"),
}
_NORMS = ("L1", "L2", "Linf")


def _cosine_bell_kwargs(rec: dict) -> dict:
    """``cosine_bell_exact`` keyword arguments of the matrix case: its
    ``alpha`` run kwarg as ``beta`` when set (else the function's default,
    which is also the runner's)."""
    from scripts.matrix.run_atmosphere_test_matrix import _build_test_matrix
    for tc in _build_test_matrix():
        if (tc.case, tc.grid_type, tc.equation_set) == (
                rec.get("test"), rec.get("grid"), rec.get("equation_set")):
            return ({"beta": float(tc.run_kwargs["alpha"])}
                    if "alpha" in tc.run_kwargs else {})
    raise KeyError(f"{case_key(rec)} on {rec.get('grid')} is not a matrix "
                   f"case")


def recomputed_errors(cdir: Path, rec: dict) -> dict[str, tuple[float, str]]:
    """``{"recomputed <array> L1|L2|Linf": (norm, "recomputed")}`` for a
    :data:`RECOMPUTED_REFERENCE` case: the last saved frame of the regridded
    lat/lon snapshot against its analytic reference, with cos(lat) area
    weights and the runner's own norm functions (relative area-weighted L1
    and L2, max-normalised Linf: ``cosine_bell_error_norms`` for 2-D height,
    ``compute_tracer_error_norms`` for the 3-D tracer).  A missing file or
    array, a non-finite field, or a run without fp64 gives NaN (fails)."""
    spec = RECOMPUTED_REFERENCE.get(rec.get("test"))
    if spec is None:
        return {}
    import numpy as np
    arr, kind = spec
    label = arr.removesuffix("_3d")
    nan = {f"recomputed {label} {n}": (math.nan, "recomputed")
           for n in _NORMS}
    import jax
    if not jax.config.jax_enable_x64:
        return nan                      # the norms are fp64 records
    try:
        with np.load(cdir / "snapshots_latlon.npz", allow_pickle=False) as d:
            a = np.asarray(d[arr], np.float64)
            lat = np.asarray(d["lat"], np.float64)
            lon = np.asarray(d["lon"], np.float64)
            t_days = float(d["times_days"][-1])
    except Exception:  # noqa: BLE001 -- NaN norms fail the gate
        return nan
    if a.ndim < 3 or a.shape[0] < 2 or a.shape[1:3] != (lat.size, lon.size):
        return nan
    # the quadrature reads the saved coordinates: they must be the runner's
    # canonical comparison canvas (a moved latitude would reweight rows)
    from scripts.matrix.run_atmosphere_test_matrix import (_canvas_lat,
                                                           _canvas_lon)
    if not (np.allclose(lat, _canvas_lat(lat.size), rtol=0.0, atol=1e-9)
            and np.allclose(lon, _canvas_lon(lon.size), rtol=0.0, atol=1e-9)):
        return nan
    final = a[-1]
    if kind == "initial":
        exact = a[0]
    else:
        from legoesm import constants
        from legoesm.atmosphere.idealized.cosine_bell import cosine_bell_exact
        lon2d, lat2d = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
        exact = np.asarray(cosine_bell_exact(
            lon2d, lat2d, constants.R_earth, t_days * 86400.0,
            **_cosine_bell_kwargs(rec)), np.float64)
    area = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None],
                           (lat.size, lon.size))
    if final.ndim == 2:
        from legoesm.atmosphere.idealized.cosine_bell import cosine_bell_error_norms
        norms = cosine_bell_error_norms(final, exact, area)
    else:
        from types import SimpleNamespace as NS
        from tests.test_cases.dcmip_transport import \
            compute_tracer_error_norms
        norms = {k: float(np.asarray(v)[0]) for k, v in
                 compute_tracer_error_norms(
                     NS(tracers=NS(data=final[..., None])),
                     NS(tracers=NS(data=exact[..., None])),
                     NS(area=area)).items()}
    out = {}
    for n in _NORMS:
        v = float(norms[n.lower()])
        out[f"recomputed {label} {n}"] = (v if math.isfinite(v) else math.nan,
                                          "recomputed")
    return out


def expected_reference_failures(rec: dict, got: dict) -> list[str]:
    """The required evolved-field norms of an analytic case
    (:data:`EXPECTED_REFERENCE_NOTES`, from the notes, and the
    :data:`RECOMPUTED_REFERENCE` re-computation) all reported."""
    test = rec.get("test")
    want = [(k, "notes") for k in EXPECTED_REFERENCE_NOTES.get(test, ())]
    if test in RECOMPUTED_REFERENCE:
        label = RECOMPUTED_REFERENCE[test][0].removesuffix("_3d")
        want += [(f"recomputed {label} {n}", "recomputed") for n in _NORMS]
    return [f"analytic error norm {k!r} not reported (required for "
            f"{test})" for k, mode in want
            if got.get(k, (None, None))[1] != mode]


def reference_errors(cdir: Path, rec: dict) -> dict[str, tuple[float, str]]:
    """Every reference error the gate reads for one case:
    :func:`note_errors` (mode ``notes``: the runner's record, kept as a
    cross-check), :func:`recomputed_errors` (mode ``recomputed``: the
    gate's own norms from the saved fields) and, for
    :data:`STEADY_CASES`, :func:`steady_errors`."""
    out = {k: (v, "notes") for k, v in note_errors(rec.get("notes")).items()}
    out.update(recomputed_errors(cdir, rec))
    if rec.get("test") in STEADY_CASES:
        out.update(steady_errors(cdir))
    return out


def freeze_reference_entry(got: dict) -> dict:
    """Manifest ``reference_errors`` of a reviewed run: the legacy rule
    (measured x1.25, 2 significant digits up, 1e-12 floor), shrink-only
    under the ratchet."""
    out = {}
    for k, (v, mode) in sorted(got.items()):
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"reference error {k!r} is not a finite "
                             f"non-negative norm ({v!r})")
        out[k] = {"mode": mode, "measured": v, "max": legacy_budget(v)}
    return out


def reference_error_failures(frozen: dict | None, got: dict) -> list[str]:
    """Each frozen reference error reported, finite and within its limit;
    no new, unregistered one."""
    frozen = frozen or {}
    fails = []
    for k, b in sorted(frozen.items()):
        if k not in got:
            fails.append(f"reference error {k!r} no longer reported")
            continue
        v, mode = got[k]
        if mode != b["mode"]:
            fails.append(f"reference error {k!r} mode {mode} != manifest "
                         f"{b['mode']}")
        if not (0.0 <= v <= b["max"]):     # NaN and negative norms fail
            fails.append(f"reference error {k!r} = {v!r} exceeds its "
                         f"frozen limit {b['max']!r} (measured "
                         f"{b['measured']!r})")
    for k in sorted(set(got) - set(frozen)):
        fails.append(f"reference error {k!r} = {got[k][0]!r} is not in the "
                     f"manifest (register it from a reviewed run)")
    return fails


#: the gate's own physical-range policy (frozen copy of the matrix report's
#: ATMO_RANGES on 2026-12-01) and its FAIL threshold (out-of-range fraction
#: of finite values, the report's rule); computed here directly so a
#: change to the report's severity or wording cannot hide a violation
GATE_RANGES = {
    "T": (150.0, 350.0), "T_3d": (150.0, 350.0),
    "temperature": (150.0, 350.0), "p_s": (7.5e4, 1.1e5),
    "surface_pressure": (7.5e4, 1.1e5), "u": (-200.0, 200.0),
    "v": (-200.0, 200.0), "wind_speed": (0.0, 250.0), "q_v": (0.0, 0.04)}
RANGE_FAIL_FRACTION = 1e-4


def range_fails(cdir: Path, rec: dict, waived=()) -> dict:
    """Range measurements ``"<file>:<field>" -> {min, max, frac, bounds}``
    for every snapshot field that violates GATE_RANGES above
    RANGE_FAIL_FRACTION, and for every field named in ``waived`` (so a
    waiver's caps apply even below the FAIL threshold).  Shallow-water
    ``p_s`` is a plotting-only derived field (the report skips it too)."""
    import numpy as np
    out = {}
    for npz in ("snapshots_latlon.npz", "snapshots_native.npz"):
        path = cdir / npz
        if not path.is_file():
            continue
        try:
            d = np.load(path, allow_pickle=False)
        except Exception:  # noqa: BLE001 -- schema_failures reports it
            continue
        with d:
            for field, (lo, hi) in GATE_RANGES.items():
                if field not in d.files or (
                        rec.get("equation_set") == "shallow_water"
                        and field in ("p_s", "surface_pressure")):
                    continue
                a = np.asarray(d[field], dtype=np.float64)
                fin = a[np.isfinite(a)]
                if fin.size == 0:
                    continue
                frac = float(((fin < lo) | (fin > hi)).mean())
                key = f"{npz}:{field}"
                if frac > RANGE_FAIL_FRACTION or key in waived:
                    out[key] = {"min": float(fin.min()),
                                "max": float(fin.max()), "frac": frac,
                                "bounds": [lo, hi]}
    return out


def waiver_failures(waivers: dict, got: dict) -> list[str]:
    """A range FAIL must be waived and no worse than the baseline's
    excursion beyond the bound and out-of-range fraction (x LEGACY_HEADROOM)."""
    fails = []
    for key, g in got.items():
        w = waivers.get(key)
        if w is None:
            fails.append(f"physical-range FAIL not waived by the baseline: "
                         f"{key} [{g['min']:.4g}, {g['max']:.4g}]")
            continue
        if g["bounds"] != w["bounds"]:
            fails.append(f"{key}: physical range policy {g['bounds']} != "
                         f"the waiver's {w['bounds']}")
            continue
        lo, hi = w["bounds"]
        min_ok = lo - LEGACY_HEADROOM * max(lo - w["min"], 0.0)
        max_ok = hi + LEGACY_HEADROOM * max(w["max"] - hi, 0.0)
        if g["min"] < min_ok or g["max"] > max_ok or \
                g["frac"] > LEGACY_HEADROOM * w["frac"]:
            fails.append(f"{key} worse than its waiver: [{g['min']:.4g}, "
                         f"{g['max']:.4g}] frac {g['frac']:.3g} vs baseline "
                         f"[{w['min']:.4g}, {w['max']:.4g}] frac "
                         f"{w['frac']:.3g}")
    return fails


def identity_failures(records: list[dict], grid: str, registry,
                      cases: dict | None = None,
                      allow_missing: bool = False) -> list[str]:
    """Solver identity of the run (``solvers`` / ``solver_steps``, written
    by _gate_matrix_shim.py):

    * no record (SKIPs included) may step an unregistered or RETIRED core,
      and a PASS case may step a GATED core only of this grid;
    * a PASS case must record its identity, and when the manifest case has a
      frozen ``identity`` the recorded ``solver_steps`` must equal it (the
      case steps exactly the frozen cores/variants, the frozen number of
      times); a case without one fails (freeze it with --freeze-identity);
    * every GATED variant registered for this grid (and not a reviewed
      no_matrix exception) is stepped by at least one PASS case."""
    fails = []
    stepped: set[str] = set()
    for rec in records:
        key = case_key(rec)
        steps = rec.get("solver_steps")
        # ONE source of truth: the shim's step-count map, on EVERY record
        if not isinstance(steps, dict):
            fails.append(f"{key}: no solver_steps recorded "
                         f"(run through _gate_matrix_shim.py)")
            continue
        if sorted(steps) != list(rec.get("solvers") or []):
            fails.append(f"{key}: solvers {rec.get('solvers')} disagree with "
                         f"solver_steps {sorted(steps)}")
        for item, n in steps.items():
            cls, sep, variant = item.partition("|")
            if not sep or type(n) is not int or n < 1:
                fails.append(f"{key}: malformed identity {item!r}: {n!r}")
                continue
            e = registry.get(cls)
            if e is None:
                fails.append(f"{key}: stepped unregistered core {cls}")
            elif e.status == "RETIRED_ATMOSPHERE":
                fails.append(f"{key}: stepped RETIRED atmosphere solver {cls}")
            elif e.status == "GATED" and e.matrix_grid != grid \
                    and rec.get("status") == "PASS":
                fails.append(f"{key}: stepped {cls}, registered for matrix "
                             f"grid {e.matrix_grid!r}, not {grid!r}")
        if rec.get("status") != "PASS":
            continue
        from tests.dycore_gate.registry import CASE_FAMILIES, case_family
        fam_name = case_family(rec["equation_set"], rec["test"])
        family = CASE_FAMILIES.get(grid, {}).get(fam_name)
        if family is None:
            fails.append(f"{key}: no reviewed solver family for this case")
            continue
        stray = sorted(set(steps) - family)
        if stray:
            fails.append(f"{key}: stepped {stray} outside its reviewed "
                         f"family {sorted(family)}")
        if family and not set(steps) & family:
            fails.append(f"{key}: PASS case stepped none of its family "
                         f"{sorted(family)}")
        stepped.update(steps)
        if cases is not None and key in cases:
            frozen = cases[key].get("identity")
            if frozen is None:
                if not allow_missing:
                    fails.append(f"{key}: no frozen identity in the manifest "
                                 f"(record it with --freeze-identity)")
            elif steps != frozen and not allow_missing:
                # (--freeze-identity re-freezes a changed identity: the
                # change is then a reviewed manifest diff, and the ratchet
                # flags it against the base branch)
                fails.append(f"{key}: stepped {steps}, frozen identity "
                             f"{frozen}")
    for cls, e in registry.items():
        if e.status != "GATED" or e.matrix_grid != grid:
            continue
        for variant in e.probes:
            if variant in e.no_matrix:
                continue
            if not any(it.partition("|")[0] == cls
                       and it.partition("|")[2].startswith(variant)
                       for it in stepped):
                fails.append(f"{cls} [{variant or 'any'}] is registered for "
                             f"the {grid} matrix but no PASS case stepped it")
    return fails


def freeze_identity(run_dir: Path, grid: str, manifest: dict) -> dict:
    """Copy each PASS case's recorded ``solver_steps`` into the manifest as
    its frozen ``identity`` (only for a run that passes every other check)."""
    summary = json.loads((run_dir / "summary.json").read_text())
    cases = manifest["grids"][grid]["cases"]
    for rec in summary["results"]:
        key = case_key(rec)
        if rec.get("status") == "PASS" and key in cases:
            steps = rec.get("solver_steps")
            if not isinstance(steps, dict) or \
                    sorted(steps) != list(rec.get("solvers") or []):
                raise ValueError(f"{key}: missing/inconsistent solver_steps")
            cases[key]["identity"] = steps
    return manifest


def freeze_reference_errors(run_dir: Path, grid: str, manifest: dict) -> dict:
    """Write each PASS case's :func:`reference_errors` into the manifest as
    its frozen ``reference_errors`` (only for a run that passes every other
    check)."""
    summary = json.loads((run_dir / "summary.json").read_text())
    cases = manifest["grids"][grid]["cases"]
    for rec in summary["results"]:
        key = case_key(rec)
        if rec.get("status") == "PASS" and key in cases:
            got = reference_errors(case_dir(run_dir, rec), rec)
            if got:
                cases[key]["reference_errors"] = freeze_reference_entry(got)
            else:
                cases[key].pop("reference_errors", None)
    return manifest


def freeze_fv3_te(run_dir: Path, grid: str, manifest: dict) -> dict:
    """Write each PASS case's FV3 te budget (:func:`freeze_scalar_entry`)
    into the manifest (only for a run that passes every other check)."""
    summary = json.loads((run_dir / "summary.json").read_text())
    cases = manifest["grids"][grid]["cases"]
    for rec in summary["results"]:
        key = case_key(rec)
        if rec.get("status") == "PASS" and key in cases:
            got = read_scalar_drift(case_dir(run_dir, rec) / "mean_timeseries.csv")
            if got is not None:
                cases[key]["fv3_te"] = freeze_scalar_entry(got)
            else:
                cases[key].pop("fv3_te", None)
    return manifest


def validate(run_dir: Path, grid: str, manifest: dict,
             *, check_artifacts: bool = True,
             require_identity: bool = True,
             allow_missing_identity: bool = False,
             allow_unfrozen_reference: bool = False,
             allow_unfrozen_fv3_te: bool = False) -> list[str]:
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
    dirs: dict[Path, str] = {}
    for rec in records:
        key = case_key(rec)
        if rec.get("grid") != grid:
            fails.append(f"{key}: grid {rec.get('grid')!r} != {grid!r}")
        if key in seen:
            fails.append(f"{key}: duplicate case")
        seen[key] = rec
        d = case_dir(run_dir, rec).resolve()
        if run_dir.resolve() not in d.parents:
            fails.append(f"{key}: artifact directory escapes the run "
                         f"directory")
        if d in dirs and dirs[d] != key:
            fails.append(f"{key}: shares its artifact directory with "
                         f"{dirs[d]}")
        dirs[d] = key
    cases = expected["cases"]
    for key in sorted(set(cases) - set(seen)):
        fails.append(f"{key}: expected case missing from the run")
    for key in sorted(set(seen) - set(cases)):
        fails.append(f"{key}: case not in the manifest (add it, with budgets)")
    for key in sorted(set(seen) & set(cases)):
        fails += [f"{key}: {m}" for m in
                  _validate_case(run_dir, seen[key], cases[key],
                                 check_artifacts, allow_unfrozen_reference,
                                 allow_unfrozen_fv3_te)]
    if require_identity:
        from tests.dycore_gate.registry import REGISTRY
        fails += identity_failures(records, grid, REGISTRY, cases,
                                   allow_missing=allow_missing_identity)
    return fails


def _validate_case(run_dir: Path, rec: dict, exp: dict,
                   check_artifacts: bool,
                   allow_unfrozen_reference: bool = False,
                   allow_unfrozen_fv3_te: bool = False) -> list[str]:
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
        elif str(rec.get("notes", "")) != skip["skip_note"]:
            fails.append(f"SKIP note changed (allow-list covers exactly "
                         f"{skip['skip_note']!r}): {rec.get('notes')}")
        return fails
    if status != "PASS":
        return fails + [f"status {status}: {str(rec.get('notes'))[:200]}"]
    if skip is not None:
        return fails + ["allow-listed SKIP now PASSES: register its "
                        "artifacts and budgets in the manifest"]
    cdir = case_dir(run_dir, rec)
    if check_artifacts:
        fails += schema_failures(exp.get("artifacts", {}),
                                 artifact_schema(cdir))
        waivers = exp.get("range_waivers", {})
        fails += waiver_failures(waivers, range_fails(cdir, rec, waivers))
        fails += snapshot_failures(exp.get("snapshot_checks", {}),
                                   snapshot_checks(cdir))
    # the evolved fields' error against the analytic / reference solution
    # (skipped only while freezing them: the strict re-validation checks)
    refs = reference_errors(cdir, rec)
    fails += expected_reference_failures(rec, refs)
    if not allow_unfrozen_reference:
        fails += reference_error_failures(exp.get("reference_errors"), refs)
    # FV3's native te0_2d energy (cube rows): its own budget, besides H's
    fails += scalar_budget_failures(exp.get("fv3_te"),
                             read_scalar_drift(cdir / "mean_timeseries.csv"),
                             allow_unfrozen_fv3_te)
    if (rec.get("grid"), case_key(rec)) == (
            "icosahedral", "nonhydrostatic/legoesm_mountain_gap/height"):
        total = exp.get("nh_total_energy")
        if total is None:
            fails.append("dry total energy has no reviewed budget")
        else:
            fails += scalar_budget_failures(
                total, read_scalar_drift(cdir / "mean_timeseries.csv", "total_energy"),
                label="dry total energy", column="total_energy")
        detector = (exp.get("conservation") or {}).get("energy", {})
        if detector.get("quantity") != "mean_theta_prime" or \
                detector.get("role") != "change_detector":
            fails.append("theta mean must be labelled as a change detector")
    budget = exp.get("conservation")
    got = read_conservation(cdir / "conservation_timeseries.csv")
    if budget is None and "no_conservation" not in exp:
        return fails + ["manifest case has neither conservation budgets nor "
                        "a no_conservation exception"]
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
    if len(got["times"]) != len(budget["times_days"]) or not all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
            for a, b in zip(got["times"], budget["times_days"])):
        fails.append(f"conservation sample times differ from the baseline "
                     f"(first {got['times'][:1]}, end {got['t_end_days']} d; "
                     f"baseline end {budget['t_end_days']} d)")
    for q in ("mass", "energy"):
        b = budget[q]
        label = b.get("quantity", q)
        if not math.isclose(got[f"{q}_x0"], b["x0"], rel_tol=IC_RTOL,
                            abs_tol=1e-300):
            fails.append(f"{label} initial integral {got[f'{q}_x0']!r} != "
                         f"baseline {b['x0']!r} (initial condition changed)")
        if got[f"{q}_mode"] != b["mode"]:
            fails.append(f"{label} drift mode {got[f'{q}_mode']} != manifest "
                         f"{b['mode']}")
        val = got[f"{q}_max"]
        if not (val <= b["max"]):          # NaN fails
            fails.append(f"{label} max drift {val:.3e} ({b['mode']}) exceeds "
                         f"budget {b['max']:.3e}")
        if not (val >= b.get("min", 0.0)):
            fails.append(f"{label} max drift {val:.3e} below the evolution floor "
                         f"{b['min']:.3e}: the case did not integrate like "
                         f"its baseline")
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
                                     "skip_note": rec["notes"]}
        elif rec["status"] != "PASS":
            raise ValueError(f"{key}: baseline status {rec['status']}")
        cdir = case_dir(run_dir, rec)
        if rec["status"] == "PASS":
            entry["artifacts"] = artifact_schema(cdir)
            if any("error" in v for v in entry["artifacts"].values()):
                raise ValueError(f"{key}: unreadable baseline artifact")
            ranges = range_fails(cdir, rec)
            if ranges:
                entry["range_waivers"] = ranges
            entry["snapshot_checks"] = snapshot_checks(cdir)
            if not any(v["evolves"] for v in entry["snapshot_checks"].values()):
                raise ValueError(f"{key}: PASS case without snapshot evolution "
                                 f"coverage (no saved frames, or no field "
                                 f"that changes between frames)")
            refs = reference_errors(cdir, rec)
            if refs:
                entry["reference_errors"] = freeze_reference_entry(refs)
            fv3 = read_scalar_drift(cdir / "mean_timeseries.csv")
            if fv3 is not None:
                entry["fv3_te"] = freeze_scalar_entry(fv3)
        got = read_conservation(cdir / "conservation_timeseries.csv")
        if got is not None:
            if not got["times_ok"] or got["n_samples"] < 2:
                raise ValueError(f"{key}: baseline conservation series needs "
                                 f">= 2 increasing samples")
            cons = {"n_samples_baseline": got["n_samples"],
                    "t_end_days": got["t_end_days"],
                    "times_days": got["times"]}
            for q in ("mass", "energy"):
                m = got[f"{q}_max"]
                if not math.isfinite(m):
                    raise ValueError(f"{key}: non-finite baseline {q} drift")
                cons[q] = {"mode": got[f"{q}_mode"], "measured": m,
                           "max": legacy_budget(m), "min": evolution_floor(m),
                           "x0": got[f"{q}_x0"]}
            entry["conservation"] = cons
        elif rec["status"] == "PASS":
            entry["no_conservation"] = (
                "the matrix writes no conservation series for this case "
                "(baseline); conservation is not gated for it")
        if (grid, key) == ("icosahedral", "nonhydrostatic/legoesm_mountain_gap/height"):
            total = read_scalar_drift(cdir / "mean_timeseries.csv", "total_energy")
            if total is None or total["mode"] != "rel":
                raise ValueError(f"{key}: dry total energy needs a relative series")
            entry["nh_total_energy"] = freeze_scalar_entry(total, "total_energy")
            entry["conservation"]["energy"].update(
                quantity="mean_theta_prime", units="K", role="change_detector")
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
#: images under docs/ and top-level prose only (code, data, tests,
#: workflows and tool config all can).  Anything that
#: matches neither list RUNS tier 2 (fail-closed: when unsure, run).
TIER2_SAFE = (
    re.compile(r"^docs/.*\.(md|rst|png|jpg|pdf|svg|gif)$"),
    re.compile(r"^[^/]+\.(md|rst)$"),        # top-level prose (README, ...)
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
    out_dir = out_dir.resolve()
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return f"{out_dir} already exists: the run needs a fresh --output"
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
    p.add_argument("--freeze-identity", action="store_true",
                   help="with --validate-only on a shim run that passes every "
                        "other check: write each case's recorded solver "
                        "identity into --manifest as its frozen identity "
                        "(a missing one, or a changed one: re-freeze; the "
                        "ratchet flags a changed identity against the base)")
    p.add_argument("--freeze-reference-errors", action="store_true",
                   help="with --validate-only on a run that passes every "
                        "other check: write each case's analytic/reference "
                        "errors into --manifest (legacy rule x1.25; the "
                        "ratchet then only lets them shrink)")
    p.add_argument("--freeze-fv3-te", action="store_true",
                   help="with --validate-only on a run that passes every "
                        "other check: write each cube case's FV3 te0_2d "
                        "energy budget into --manifest (legacy rule x1.25; "
                        "the ratchet then only lets it shrink)")
    p.add_argument("--legacy-output", action="store_true",
                   help="--validate-only of output written WITHOUT the "
                        "identity shim (the committed baselines): skips the "
                        "solver-identity check.  Never used by CI.")
    args = p.parse_args(argv)
    if str(REPO) not in sys.path:       # run as a file: make `scripts` importable
        sys.path.insert(0, str(REPO))
    if args.classify:
        print("true" if needs_tier2(sys.stdin.read().splitlines()) else "false")
        return 0
    if args.grid is None:
        p.error("--grid is required")
    if args.legacy_output and not args.validate_only:
        p.error("--legacy-output only applies to --validate-only")
    if args.freeze_identity and (not args.validate_only or args.legacy_output):
        p.error("--freeze-identity needs --validate-only of a shim run")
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
    if args.freeze_reference_errors and (not args.validate_only
                                         or args.legacy_output):
        p.error("--freeze-reference-errors needs --validate-only of a shim "
                "run")
    if args.freeze_fv3_te and (not args.validate_only or args.legacy_output):
        p.error("--freeze-fv3-te needs --validate-only of a shim run")
    if args.freeze_identity or args.freeze_reference_errors or \
            args.freeze_fv3_te:
        fails = validate(run_dir, args.grid, manifest,
                         allow_missing_identity=args.freeze_identity,
                         allow_unfrozen_reference=args.freeze_reference_errors,
                         allow_unfrozen_fv3_te=args.freeze_fv3_te)
        if not fails:
            if args.freeze_identity:
                freeze_identity(run_dir, args.grid, manifest)
            if args.freeze_reference_errors:
                freeze_reference_errors(run_dir, args.grid, manifest)
            if args.freeze_fv3_te:
                freeze_fv3_te(run_dir, args.grid, manifest)
            Path(args.manifest).write_text(json.dumps(manifest, indent=1))
            print(f"froze {'solver identities ' if args.freeze_identity else ''}"
                  f"{'reference errors ' if args.freeze_reference_errors else ''}"
                  f"{'FV3 te budgets ' if args.freeze_fv3_te else ''}"
                  f"for {args.grid} into {args.manifest}")
    else:
        fails = validate(run_dir, args.grid, manifest,
                         require_identity=not args.legacy_output)
    for f in fails:
        print(f"FAIL {args.grid}: {f}")
    n = len(manifest["grids"][args.grid]["cases"]) if args.grid in \
        manifest["grids"] else 0
    print(f"DYCORE GATE {'FAIL' if fails else 'PASS'} [{args.grid}]: "
          f"{len(fails)} failure(s), {n} manifest cases")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
