"""Tier 2 validator (scripts/matrix/dycore_gate.py): the committed manifest
is well-formed, and planted failures on small synthetic matrix outputs are
caught."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts.matrix import dycore_gate as dg

MANIFEST = json.loads(dg.MANIFEST.read_text())


# ---- the committed manifest ----------------------------------------------

#: reviewed per-grid case-count floor (default 20)
MIN_CASES = {"speedy": 3, "icon": 5}


def test_manifest_covers_every_matrix_grid():
    assert set(MANIFEST["grids"]) == set(dg.GRIDS)
    for grid, entry in MANIFEST["grids"].items():
        # SPEEDY's variant lane runs its 3 dry PE cases only (the matrix's
        # speedy grid: held_suarez, baroclinic, baroclinic_steady)
        assert len(entry["cases"]) >= MIN_CASES.get(grid, 20), grid


def test_manifest_budgets_follow_the_legacy_rule():
    for grid, entry in MANIFEST["grids"].items():
        for key, case in entry["cases"].items():
            cons = case.get("conservation")
            if cons is None:
                continue
            for q in ("mass", "energy"):
                b = cons[q]
                assert b["mode"] in ("rel", "abs"), (grid, key)
                assert math.isfinite(b["measured"]), (grid, key)
                assert b["max"] <= dg.legacy_budget(b["measured"]), (
                    f"{grid}:{key} {q} budget {b['max']} above the legacy "
                    f"rule for measured {b['measured']}")


def test_manifest_skips_have_reasons():
    skips = {(g, k) for g, e in MANIFEST["grids"].items()
             for k, c in e["cases"].items() if "allowed_skip" in c}
    # the frozen SKIP debt may only shrink
    assert skips <= {("cubed_sphere", "hydrostatic/amip/hybrid"),
                     ("cubed_sphere", "nonhydrostatic/dcmip_tc1/height"),
                     ("cubed_sphere", "nonhydrostatic/legoesm_mountain_gap/height"),
                     ("cubed_sphere", "nonhydrostatic/dcmip_tc3/height")}
    for g, k in skips:
        s = MANIFEST["grids"][g]["cases"][k]["allowed_skip"]
        assert s["reason"].strip() and s["skip_note"].strip()


#: the physical-range policy the committed waivers were measured under
FROZEN_ATMO_RANGES = {
    "T": (150.0, 350.0), "T_3d": (150.0, 350.0),
    "temperature": (150.0, 350.0), "p_s": (7.5e4, 1.1e5),
    "surface_pressure": (7.5e4, 1.1e5), "u": (-200.0, 200.0),
    "v": (-200.0, 200.0), "wind_speed": (0.0, 250.0), "q_v": (0.0, 0.04)}


def test_gate_range_policy_is_the_frozen_one():
    """Widening a bound or raising the FAIL fraction would make a range
    violation vanish without a manifest change."""
    assert dg.GATE_RANGES == FROZEN_ATMO_RANGES
    assert dg.RANGE_FAIL_FRACTION == 1e-4


def test_manifest_pass_cases_are_fully_specified():
    for grid, entry in MANIFEST["grids"].items():
        for key, case in entry["cases"].items():
            if "allowed_skip" in case:
                continue
            assert case.get("artifacts"), (grid, key)
            # the builder's evolution requirement, enforced on the committed
            # entry itself (a hand-written CSV-only case cannot bypass it)
            assert any(v.get("evolves") for v in
                       case.get("snapshot_checks", {}).values()), (grid, key)
            cons = case.get("conservation")
            assert (cons is None) != ("no_conservation" not in case), (grid, key)
            if cons is not None:
                assert len(cons["times_days"]) == cons["n_samples_baseline"] >= 2
                assert cons["times_days"][-1] == cons["t_end_days"]
                for q in ("mass", "energy"):
                    assert isinstance(cons[q]["x0"], float), (grid, key, q)
                    assert cons[q]["min"] == dg.evolution_floor(
                        cons[q]["measured"]), (grid, key, q)
                    assert 0.0 <= cons[q]["min"] <= cons[q]["measured"] \
                        <= cons[q]["max"], (grid, key, q)


def test_round_up_2sig():
    assert dg.round_up_2sig(1.2345e-7) == 1.3e-7
    assert dg.round_up_2sig(1.2e-7) == 1.2e-7
    assert dg.legacy_budget(0.0) == dg.CSV_RESOLUTION_FLOOR
    assert dg.legacy_budget(8.0e-3) == 1.0e-2


# ---- synthetic outputs ------------------------------------------------------

GRID = "latlon"


_LL = "legoesm.atmosphere.dynamics.gcm."
_SOLVERS = {"williamson2": [_LL + "shallow_water_latlon_cgrid."
                            "CGridLatLonShallowWaterModel|"],
            "baroclinic": [_LL + "primitive_eq_latlon_cgrid."
                           "CGridLatLonPrimitiveEquationModel|"]}


def _ids(solvers):
    return {"solvers": sorted(solvers),
            "solver_steps": {k: 40 for k in solvers}}


#: notes of a planted case: the required analytic norms where the case has
#: them (dg.EXPECTED_REFERENCE_NOTES), else a plain "ok"
_W2_NOTES = "L2=1.00e-05, Linf=2.00e-05"


def _case(eq, test, vert, status="PASS", notes=None, wall=1.0, solvers=None):
    if notes is None:
        notes = _W2_NOTES if test == "williamson2" else "ok"
    return {"test": test, "grid": GRID, "equation_set": eq,
            "resolution": "72x144", "vertical_coord": vert,
            "status": status, "wall_time": wall, "notes": notes,
            "solvers": _SOLVERS.get(test, []) if solvers is None else solvers,
            "solver_steps": {k: 40 for k in (_SOLVERS.get(test, [])
                                             if solvers is None else solvers)}}


#: a small regridded lat/lon canvas for the planted snapshots
_LAT = tuple(-90.0 + 60.0 * i for i in range(4))       # _canvas_lat(4)
_LON = tuple(-157.5 + 45.0 * i for i in range(8))     # _canvas_lon(8)


def _canvas_fields(rec, last=None):
    """The canvas coordinates and, for a :data:`dg.RECOMPUTED_REFERENCE`
    case, its evolving saved array (3 frames, a smooth 1e-3 departure from
    the first by default; ``last`` replaces the final frame)."""
    import numpy as np
    out = {"lat": np.asarray(_LAT), "lon": np.asarray(_LON)}
    spec = dg.RECOMPUTED_REFERENCE.get(rec.get("test"))
    if spec is not None:
        lon2d, lat2d = np.meshgrid(np.deg2rad(_LON), np.deg2rad(_LAT))
        h0 = 1000.0 + 100.0 * np.cos(lat2d) * (1.0 + 0.5 * np.cos(lon2d))
        if spec[0].endswith("_3d"):
            h0 = np.stack([h0, 0.5 * h0], axis=-1)
        frames = [h0, h0 * (1 + 5e-4), h0 * (1 + 1e-3)]
        if last is not None:
            frames[-1] = last
        out[spec[0]] = np.stack(frames)
    return out


def _write(run_dir: Path, records, series=None, snapshots=True):
    import numpy as np
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(
        {"results": records, "quick_mode": True}))
    series = series or {}
    for rec in records:
        d = dg.case_dir(run_dir, rec)
        d.mkdir(parents=True, exist_ok=True)
        if snapshots and rec.get("status") == "PASS":
            t = np.arange(3.0)
            np.savez(d / "snapshots_latlon.npz", steps=t, times_days=t / 4,
                     u=np.stack([np.full((4, 8), 1.0 + i) for i in range(3)]),
                     **_canvas_fields(rec))
        rows = series.get(dg.case_key(rec))
        if rows is None:
            (d / "conservation_timeseries.csv").write_text("# No data produced\n")
            continue
        lines = ["time_days,mass_proxy,energy_proxy,mass_plot,energy_plot"]
        lines += [f"{i},{m!r},{e!r},0,0" for i, (m, e) in enumerate(rows)]
        (d / "conservation_timeseries.csv").write_text("\n".join(lines) + "\n")


BASE = [_case("shallow_water", "williamson2", "none"),
        _case("hydrostatic", "baroclinic", "sigma"),
        _case("nonhydrostatic", "dcmip_tc1", "height", status="SKIP",
              notes="dcmip_tc1 on latlon: no adapter")]
SERIES = {"shallow_water/williamson2/none": [(1.0, 10.0), (1.0, 10.0 + 1e-6)],
          "hydrostatic/baroclinic/sigma": [(5.0, 2.0), (5.0 + 5e-13, 2.0)]}
SKIPS = {"nonhydrostatic/dcmip_tc1/height": "no NH adapter on this grid"}


@pytest.fixture
def baseline(tmp_path):
    _write(tmp_path / "base", BASE, SERIES)
    manifest = {"grids": {GRID: dg.build_grid_entry(tmp_path / "base", GRID,
                                                    SKIPS)}}
    dg.freeze_identity(tmp_path / "base", GRID, manifest)
    return tmp_path, manifest


def _validate(tmp_path, manifest, records, series=SERIES):
    _write(tmp_path / "run", records, series)
    return dg.validate(tmp_path / "run", GRID, manifest, check_artifacts=False)


def test_baseline_passes(baseline):
    tmp_path, manifest = baseline
    assert _validate(tmp_path, manifest, BASE) == []
    b = manifest["grids"][GRID]["cases"]["shallow_water/williamson2/none"]
    assert b["conservation"]["energy"]["max"] == pytest.approx(1.3e-7)


@pytest.mark.parametrize("mutate,expect", [
    (lambda r: [_case("shallow_water", "williamson2", "none", "FAIL")] + r[1:],
     "status FAIL"),
    (lambda r: [_case("shallow_water", "williamson2", "none", "ERROR")] + r[1:],
     "status ERROR"),
    (lambda r: r[1:], "expected case missing"),
    (lambda r: r + [r[0]], "duplicate case"),
    (lambda r: r + [_case("hydrostatic", "new_case", "sigma")],
     "case not in the manifest"),
    (lambda r: [_case("shallow_water", "williamson2", "none",
                      notes="L2=nan")] + r[1:], "non-finite metric"),
    (lambda r: [_case("shallow_water", "williamson2", "none",
                      wall=float("inf"))] + r[1:], "non-finite wall_time"),
    (lambda r: [_case("shallow_water", "williamson2", "none", "SKIP",
                      notes="x")] + r[1:], "SKIP not allow-listed"),
    (lambda r: r[:2] + [_case("nonhydrostatic", "dcmip_tc1", "height", "SKIP",
                              notes="some new NotImplementedError")],
     "SKIP note changed"),
    (lambda r: [dict(r[0], resolution="36x72")] + r[1:], "resolution"),
    # same prefix, extra text: an unrelated NotImplementedError
    (lambda r: r[:2] + [_case("nonhydrostatic", "dcmip_tc1", "height", "SKIP",
                              notes="dcmip_tc1 on latlon: no adapter; boom")],
     "SKIP note changed"),
    (lambda r: r[:2] + [_case("nonhydrostatic", "dcmip_tc1", "height")],
     "allow-listed SKIP now PASSES"),
])
def test_planted_status_failures(baseline, mutate, expect):
    tmp_path, manifest = baseline
    errs = _validate(tmp_path, manifest, mutate(list(BASE)))
    assert any(expect in e for e in errs), errs


@pytest.mark.parametrize("series,expect", [
    ({**SERIES, "shallow_water/williamson2/none": [(1.0, 10.0),
                                                   (1.0, 10.0 + 1e-5)]},
     "energy max drift"),
    # an excursion that returns: the MAX over the run is gated, not the end
    ({**SERIES, "hydrostatic/baroclinic/sigma": [(5.0, 2.0), (5.0 + 1e-9, 2.0),
                                                 (5.0, 2.0)]},
     "mass max drift"),
    ({**SERIES, "hydrostatic/baroclinic/sigma": [(5.0, 2.0),
                                                 (float("nan"), 2.0)]},
     "mass max drift nan"),
    ({k: v for k, v in SERIES.items() if k != "hydrostatic/baroclinic/sigma"},
     "conservation_timeseries.csv missing"),
    # truncated to the initial sample: zero drift, but not the baseline run
    ({**SERIES, "hydrostatic/baroclinic/sigma": [(5.0, 2.0)]}, "samples"),
    # the same drift from a scaled initial integral (wrong IC)
    ({**SERIES, "shallow_water/williamson2/none": [(2.0, 20.0),
                                                   (2.0, 20.0 + 2e-6)]},
     "initial integral"),
    # the right timestamps but a frozen (non-integrated) series
    ({**SERIES, "shallow_water/williamson2/none": [(1.0, 10.0), (1.0, 10.0)]},
     "below the evolution floor"),
    # a series where the baseline had none: unbudgeted, nonfinite
    ({**SERIES, "nonhydrostatic/dcmip_tc1/height": [(1.0, float("nan"))]},
     None),
])
def test_planted_conservation_failures(baseline, series, expect):
    tmp_path, manifest = baseline
    recs = list(BASE)
    if expect is None:      # the unbudgeted-series case runs dcmip_tc1 as PASS
        case = manifest["grids"][GRID]["cases"]["nonhydrostatic/dcmip_tc1/height"]
        case.pop("allowed_skip")
        case["no_conservation"] = "x"
        recs = BASE[:2] + [_case("nonhydrostatic", "dcmip_tc1", "height")]
        expect = "not budgeted"
    errs = _validate(tmp_path, manifest, recs, series)
    assert any(expect in e for e in errs), errs


def test_planted_reordered_times(baseline):
    tmp_path, manifest = baseline
    _write(tmp_path / "run", BASE, SERIES)
    f = dg.case_dir(tmp_path / "run", BASE[0]) / "conservation_timeseries.csv"
    lines = f.read_text().splitlines()
    f.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
    errs = dg.validate(tmp_path / "run", GRID, manifest, check_artifacts=False)
    assert any("not increasing" in e for e in errs), errs


def _npz(path, **arrays):
    import numpy as np
    np.savez(path, **{k: np.asarray(v, dtype=float) for k, v in arrays.items()})


def test_planted_artifact_schema_failures(tmp_path):
    import numpy as np
    base, run = tmp_path / "b", tmp_path / "r"
    base.mkdir()
    run.mkdir()
    _npz(base / "snapshots_latlon.npz", u=np.zeros((2, 4, 8)),
         v=np.zeros((2, 4, 8)))
    (base / "mean_timeseries.csv").write_text("step,mean_T\n0,1.0\n1,1.0\n")
    schema = dg.artifact_schema(base)
    assert dg.schema_failures(schema, dg.artifact_schema(base)) == []
    fails = dg.schema_failures(schema, dg.artifact_schema(run))
    assert any("missing artifact snapshots_latlon.npz" in f for f in fails)
    # an unexpected data-bearing artifact
    (run / "snapshots_native.npz").write_bytes(b"")
    fails = "\n".join(dg.schema_failures(schema, dg.artifact_schema(run)))
    assert "unexpected artifact snapshots_native.npz" in fails
    (run / "snapshots_native.npz").unlink()
    # an empty npz / a dropped array / a changed shape / a new NaN
    _npz(run / "snapshots_latlon.npz", u=np.zeros((1, 4, 8)),
         extra=np.zeros(3))
    (run / "mean_timeseries.csv").write_text("step,mean_T\n0,1.0\n")
    fails = "\n".join(dg.schema_failures(schema, dg.artifact_schema(run)))
    assert "['extra', 'v'] missing or unexpected" in fails
    assert "u [1, 4, 8] <f8 != baseline [2, 4, 8] <f8" in fails
    assert "columns/rows changed" in fails
    _npz(run / "snapshots_latlon.npz", u=np.full((2, 4, 8), np.nan),
         v=np.zeros((2, 4, 8)))
    (run / "mean_timeseries.csv").write_text("step,mean_T\n0,1.0\n1,nan\n")
    fails = "\n".join(dg.schema_failures(schema, dg.artifact_schema(run)))
    assert "u has 64 non-finite" in fails and "column mean_T non-finite" in fails


def test_planted_nonfinite_location_change(tmp_path):
    """Same NaN COUNT at a different location fails (round-8)."""
    import numpy as np
    base, run = tmp_path / "b", tmp_path / "r"
    base.mkdir()
    run.mkdir()
    a = np.zeros((2, 4, 8))
    a[0, 0, 0] = np.nan
    _npz(base / "snapshots_latlon.npz", u=a)
    (base / "mean_timeseries.csv").write_text("step,x\n0,nan\n1,1.0\n")
    schema = dg.artifact_schema(base)
    b = np.zeros((2, 4, 8))
    b[1, 3, 7] = np.nan
    _npz(run / "snapshots_latlon.npz", u=b)
    (run / "mean_timeseries.csv").write_text("step,x\n0,1.0\n1,nan\n")
    fails = "\n".join(dg.schema_failures(schema, dg.artifact_schema(run)))
    assert "locations the baseline does not" in fails
    assert "non-finite at rows [1]" in fails
    _npz(run / "snapshots_latlon.npz", u=a)
    (run / "mean_timeseries.csv").write_text("step,x\n0,nan\n1,1.0\n")
    assert dg.schema_failures(schema, dg.artifact_schema(run)) == []


def test_builder_requires_snapshot_evolution_coverage(tmp_path):
    import numpy as np
    _write(tmp_path / "base", BASE, SERIES, snapshots=False)
    with pytest.raises(ValueError, match="snapshot evolution coverage"):
        dg.build_grid_entry(tmp_path / "base", GRID, SKIPS)   # CSV-only
    for rec in BASE[:2]:
        t = np.arange(1.0)                                    # one frame
        _npz(dg.case_dir(tmp_path / "base", rec) / "snapshots_latlon.npz",
             steps=t, times_days=t, u=np.ones((1, 4, 8)))
    with pytest.raises(ValueError, match="snapshot evolution coverage"):
        dg.build_grid_entry(tmp_path / "base", GRID, SKIPS)


def test_planted_range_policy_change(tmp_path):
    import numpy as np
    rec = _case("hydrostatic", "baroclinic", "sigma")
    _npz(tmp_path / "snapshots_latlon.npz",
         T_3d=np.r_[np.full(99, 250.0), 120.0])
    got = dg.range_fails(tmp_path, rec)
    waivers = {k: dict(v, bounds=[100.0, 350.0]) for k, v in got.items()}
    assert any("range policy" in f for f in dg.waiver_failures(waivers, got))


def test_planted_range_waiver_failures(tmp_path):
    import numpy as np
    rec = _case("hydrostatic", "baroclinic", "sigma")
    _npz(tmp_path / "snapshots_latlon.npz",
         T_3d=np.r_[np.full(99, 250.0), 120.0])          # 1 % below 150 K
    got = dg.range_fails(tmp_path, rec)
    assert set(got) == {"snapshots_latlon.npz:T_3d"}
    fails = dg.waiver_failures({}, got)
    assert any("not waived" in f for f in fails)
    assert dg.waiver_failures(got, got) == []            # its own baseline
    worse = {k: dict(v, min=v["min"] - 20.0) for k, v in got.items()}
    assert any("worse than its waiver" in f
               for f in dg.waiver_failures(got, worse))
    wider = {k: dict(v, frac=2 * v["frac"]) for k, v in got.items()}
    assert any("worse than its waiver" in f
               for f in dg.waiver_failures(got, wider))


def test_planted_identity_failures():
    from tests.dycore_gate.registry import REGISTRY, RETIRED, Entry
    REGISTRY = {**REGISTRY, "legoesm.x.OldModel": Entry(RETIRED, reason="r")}
    recs = [dict(r) for r in BASE[:2]]
    assert dg.identity_failures(recs, GRID, REGISTRY) == []
    # no identity recorded
    errs = dg.identity_failures(
        [dict(recs[0], solvers=[], solver_steps={})] + recs[1:], GRID, REGISTRY)
    assert any("stepped none of its family" in e for e in errs)
    errs = dg.identity_failures(
        [{k: v for k, v in recs[0].items() if k != "solver_steps"}] + recs[1:],
        GRID, REGISTRY)
    assert any("no solver_steps recorded" in e for e in errs)
    # `solvers` lists an approved core while the count map hides another one
    retired = "legoesm.x.OldModel|"
    errs = dg.identity_failures(
        [dict(recs[0], solver_steps={**recs[0]["solver_steps"], retired: 5})]
        + recs[1:], GRID, REGISTRY)
    assert any("disagree with solver_steps" in e for e in errs)
    assert any("RETIRED atmosphere solver" in e for e in errs)
    # the PE case now steps another grid's core: wrong grid + PE uncovered
    swapped = [recs[0], dict(recs[1], **_ids([
        _LL + "primitive_eq_mpas.MPASPrimitiveEquationModel|"]))]
    errs = "\n".join(dg.identity_failures(swapped, GRID, REGISTRY))
    assert "registered for matrix grid 'icosahedral'" in errs
    assert "CGridLatLonPrimitiveEquationModel [any] is registered" in errs
    errs = dg.identity_failures(
        [recs[0], dict(recs[1], **_ids(["legoesm.x.NewCore|"]))], GRID,
        REGISTRY)
    assert any("unregistered core legoesm.x.NewCore" in e for e in errs)
    # a registered core plus an unregistered one in the same case
    errs = dg.identity_failures(
        [recs[0], dict(recs[1], **_ids(recs[1]["solvers"]
                                       + ["legoesm.x.NewCore|"]))],
        GRID, REGISTRY)
    assert any("unregistered core legoesm.x.NewCore" in e for e in errs)
    # a retired solver stepped, then the case SKIPs
    retired = "legoesm.x.OldModel|"
    errs = dg.identity_failures(
        recs + [_case("nonhydrostatic", "dcmip_tc1", "height", "SKIP",
                      solvers=[retired])], GRID, REGISTRY)
    assert any("RETIRED atmosphere solver" in e for e in errs)


def test_planted_same_grid_swap_without_frozen_identity():
    """Before any identity is frozen, the reviewed case families still catch
    a SW case stepping the PE core (and vice versa)."""
    from tests.dycore_gate.registry import REGISTRY, RETIRED, Entry
    REGISTRY = {**REGISTRY, "legoesm.x.OldModel": Entry(RETIRED, reason="r")}
    recs = [dict(r) for r in BASE[:2]]
    sw, pe = recs[0]["solvers"], recs[1]["solvers"]
    swapped = [dict(recs[0], **_ids(pe)), dict(recs[1], **_ids(sw))]
    errs = "\n".join(dg.identity_failures(swapped, GRID, REGISTRY))
    assert "outside its reviewed family" in errs
    # a legitimate core plus an extra registered one
    extra = [dict(recs[0], **_ids(sw + pe)), recs[1]]
    errs = "\n".join(dg.identity_failures(extra, GRID, REGISTRY))
    assert "outside its reviewed family" in errs


def test_planted_snapshot_and_ic_failures(tmp_path):
    import numpy as np
    base, run = tmp_path / "b", tmp_path / "r"
    base.mkdir()
    run.mkdir()
    t = np.arange(3.0)
    u = np.stack([np.full((4, 8), 1.0), np.full((4, 8), 2.0),
                  np.full((4, 8), 3.0)])
    _npz(base / "snapshots_latlon.npz", steps=t, times_days=t / 2, u=u)
    ref = dg.snapshot_checks(base)
    assert dg.snapshot_failures(ref, ref) == []
    # a repeated initial snapshot: right schema, no evolution
    _npz(run / "snapshots_latlon.npz", steps=t, times_days=t / 2,
         u=np.stack([u[0]] * 3))
    assert any("stopped evolving" in f
               for f in dg.snapshot_failures(ref, dg.snapshot_checks(run)))
    # one advanced frame repeated (first != last, but a stalled trajectory)
    _npz(run / "snapshots_latlon.npz", steps=t, times_days=t / 2,
         u=np.stack([u[0], u[1], u[1]]))
    assert any("stopped evolving" in f
               for f in dg.snapshot_failures(ref, dg.snapshot_checks(run)))
    # a one-ULP change is not evolution
    _npz(run / "snapshots_latlon.npz", steps=t, times_days=t / 2,
         u=np.stack([u[0], u[0], np.nextafter(u[0], 9.0)]))
    assert any("stopped evolving" in f
               for f in dg.snapshot_failures(ref, dg.snapshot_checks(run)))
    # a different initial condition
    _npz(run / "snapshots_latlon.npz", steps=t, times_days=t / 2, u=u * 1.01)
    assert any("initial condition changed" in f
               for f in dg.snapshot_failures(ref, dg.snapshot_checks(run)))
    # a shifted save schedule
    _npz(run / "snapshots_latlon.npz", steps=t + 1, times_days=t / 2, u=u)
    assert any("saved steps differ" in f
               for f in dg.snapshot_failures(ref, dg.snapshot_checks(run)))


def test_planted_fp32_roundoff_is_not_evolution(tmp_path):
    import numpy as np
    t = np.arange(3.0)
    base = np.ones((4, 8), dtype=np.float32)
    real = np.stack([base, base * 1.01, base * 1.02]).astype(np.float32)
    np.savez(tmp_path / "snapshots_latlon.npz", steps=t, times_days=t, u=real)
    ref = dg.snapshot_checks(tmp_path)
    assert ref["snapshots_latlon.npz"]["changes"]["u"] == [True, True]
    ulp = np.stack([base, np.nextafter(base, 2.0, dtype=np.float32),
                    np.nextafter(np.nextafter(base, 2.0, dtype=np.float32),
                                 2.0, dtype=np.float32)])
    np.savez(tmp_path / "snapshots_latlon.npz", steps=t, times_days=t, u=ulp)
    got = dg.snapshot_checks(tmp_path)
    assert any("stopped evolving" in f for f in dg.snapshot_failures(ref, got))
    one_cell = np.stack([base] * 3)
    one_cell[1, 0, 0] = 1.5
    one_cell[2, 0, 0] = 2.0
    np.savez(tmp_path / "snapshots_latlon.npz", steps=t, times_days=t,
             u=one_cell.astype(np.float32))
    got = dg.snapshot_checks(tmp_path)
    # a large change in one cell is a real change (above the round-off
    # floor); only sub-round-off changes are rejected
    assert got["snapshots_latlon.npz"]["changes"]["u"] == [True, True]


def test_planted_frozen_identity_failures(baseline):
    """Same-grid substitution and a short run (fewer step calls) fail
    against the frozen per-case identity."""
    from tests.dycore_gate.registry import REGISTRY
    _, manifest = baseline
    cases = manifest["grids"][GRID]["cases"]
    recs = [dict(r) for r in BASE[:2]]
    assert dg.identity_failures(recs, GRID, REGISTRY, cases) == []
    sw, pe = recs[0]["solvers"][0], recs[1]["solvers"][0]
    swapped = [dict(recs[0], solvers=[pe], solver_steps={pe: 40}), recs[1]]
    errs = dg.identity_failures(swapped, GRID, REGISTRY, cases)
    assert any("frozen identity" in e for e in errs), errs
    short = [dict(recs[0], solver_steps={sw: 3}), recs[1]]
    errs = dg.identity_failures(short, GRID, REGISTRY, cases)
    assert any("frozen identity" in e for e in errs), errs
    # the re-freeze path (--freeze-identity) tolerates the changed count
    # (then written by freeze_identity; the ratchet flags the diff)
    assert not any("frozen identity" in e for e in dg.identity_failures(
        short, GRID, REGISTRY, cases, allow_missing=True))
    cases["shallow_water/williamson2/none"].pop("identity")
    errs = dg.identity_failures(recs, GRID, REGISTRY, cases)
    assert any("no frozen identity" in e for e in errs), errs


def test_no_summary_fails(tmp_path, baseline):
    _, manifest = baseline
    (tmp_path / "empty").mkdir()
    errs = dg.validate(tmp_path / "empty", GRID, manifest)
    assert errs and "no summary.json" in errs[0]


@pytest.mark.parametrize("body,expect", [
    ("import time\ntime.sleep(30)\n", "TIMEOUT"),
    # writes a valid-looking summary, then fails
    ("import sys, pathlib\n"
     "out = pathlib.Path(sys.argv[sys.argv.index('--output') + 1])\n"
     "(out / 'summary.json').write_text('{}')\nsys.exit(3)\n",
     "matrix exited 3"),
    ("pass\n", "no summary.json from this run"),
])
def test_planted_run_failures(tmp_path, monkeypatch, body, expect):
    fake = tmp_path / "fake_matrix.py"
    fake.write_text(body)
    monkeypatch.setattr(dg, "MATRIX", fake)     # the gate's own knob
    err = dg.run_matrix(GRID, tmp_path / "out", timeout_min=0.02)
    assert err is not None and expect in err, err


def test_planted_stale_output_dir(tmp_path):
    """A pre-existing directory (e.g. a partial run's CSVs) is refused."""
    (tmp_path / "out" / "shallow_water").mkdir(parents=True)
    err = dg.run_matrix(GRID, tmp_path / "out", timeout_min=0.02)
    assert err is not None and "fresh" in err


def test_cli_exit_code(baseline, tmp_path):
    _, manifest = baseline
    _write(tmp_path / "run", BASE[1:], SERIES)       # a case missing
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(manifest))
    rc = dg.main(["--grid", GRID, "--validate-only", str(tmp_path / "run"),
                  "--manifest", str(mpath)])
    assert rc == 1
    _write(tmp_path / "ok", BASE, SERIES)
    # the CLI checks artifacts against the synthetic baseline's own schema
    assert dg.main(["--grid", GRID, "--validate-only", str(tmp_path / "ok"),
                    "--manifest", str(mpath)]) == 0


@pytest.mark.parametrize("paths,run", [
    ([], True),                                             # unknown -> run
    (["docs/x.md"], False),
    (["README.md", "docs/fig.png"], False),
    (["tests/atmosphere/notes.md"], True),       # prose under tests/: runs
    ([".github/workflows/README.md"], True),
    ([".claude/settings.json"], True),
    (["tests/unit/test_foo.py"], True),                     # tests are code
    (["docs/data.txt"], True),
    (["packages/atmosphere/legoesm/atmosphere/dynamics/gcm/spectral_pe.py"], True),
    (["packages/core/legoesm/core/conservation.py"], True),
    (["packages/core/legoesm/grids/latlon.py"], True),
    (["packages/coupler/legoesm/driver/config.py"], True),
    (["tests/test_cases/dcmip2008/x.py"], True),
    (["tests/dycore_gate/budgets.json"], True),
    (["scripts/matrix/run_atmosphere_test_matrix.py"], True),
    (["packages/land/legoesm/land/slab_land.py"], True),    # unsure -> run
    ([".github/workflows/dycore-gate.yml"], True),
    ([".github/workflows/ci.yml"], True),
    (["docs/a.md", "packages/ocean/legoesm/ocean/eos.py"], True),
])
def test_tier2_path_classifier(paths, run):
    assert dg.needs_tier2(paths) is run


def test_planted_case_directory_collision(tmp_path, baseline):
    _, manifest = baseline
    recs = BASE + [dict(_case("shallow_water", "williamson2", ""),
                        test="williamson2")]
    recs[-1]["vertical_coord"] = None          # same key AND dir as 'none'
    _write(tmp_path / "run", recs, SERIES)
    errs = dg.validate(tmp_path / "run", GRID, manifest,
                       check_artifacts=False)
    assert any("duplicate case" in e for e in errs), errs


def test_planted_resolved_directory_collision(tmp_path, baseline):
    """Two distinct case keys whose artifact paths resolve to one directory."""
    _, manifest = baseline
    alias = dict(BASE[0], test="williamson2/../williamson2")
    errs = dg.validate(_write(tmp_path / "run", BASE + [alias], SERIES)
                       or tmp_path / "run", GRID, manifest,
                       check_artifacts=False)
    assert any("shares its artifact directory" in e for e in errs), errs


# ---- reference (analytic) errors of the evolved fields ---------------------

def test_note_errors_parse_the_matrix_notes():
    """The runner's real note strings (2026-12-01 tier-2 run)."""
    assert dg.note_errors("L2=3.61e-08, Linf=4.78e-08") == {
        "L2": 3.61e-08, "Linf": 4.78e-08}
    assert dg.note_errors(
        "q1 L1=3.2416e-01 L2=2.4836e-01 Linf=4.0551e-01, IC-projection q1 "
        "L2=1.0324e-07, mass[q dsigma] q1 M0=5.86e+13 rel=+3.7e-04") == {
        "q1 L1": 0.32416, "q1 L2": 0.24836, "q1 Linf": 0.40551,
        "IC-projection q1 L2": 1.0324e-07}
    assert dg.note_errors(
        "IC-projection q1 L2=9.8203e-02, q2 L2=4.5146e-03, mass q1 M0=1") == {
        "IC-projection q1 L2": 0.098203, "q2 L2": 0.0045146}
    # a vertical table label is not an error norm
    assert dg.note_errors("vertical table: dcmip2012_gw31_l10 (L10, 10 km "
                          "lid), max|v|=20.4") == {}
    assert math.isnan(dg.note_errors("L2=oops")["L2"])


_STEADY = _case("hydrostatic", "baroclinic_steady", "sigma",
                notes="mass drift=0.0, max|v|=27", solvers=[])
_W2 = _case("shallow_water", "williamson2", "none",
            notes="L2=1.00e-05, Linf=2.00e-05", solvers=[])


def _steady_frames(last_offset):
    import numpy as np
    x = np.linspace(0.0, 1.0, 32).reshape(4, 8)
    u0 = 10.0 + np.sin(2 * np.pi * x)
    frames = [u0, u0 + 1e-3, u0 + last_offset]
    return np.stack(frames)


def _write_ref(run_dir, recs, last_offset):
    import numpy as np
    _write(run_dir, recs, {})
    t = np.arange(3.0)
    for rec in recs:
        np.savez(dg.case_dir(run_dir, rec) / "snapshots_latlon.npz",
                 steps=t, times_days=t / 4, u=_steady_frames(last_offset),
                 **_canvas_fields(rec))


@pytest.fixture
def ref_baseline(tmp_path):
    import numpy as np
    _write_ref(tmp_path / "base", [_W2, _STEADY], 2e-3 * np.ones((4, 8)))
    entry = dg.build_grid_entry(tmp_path / "base", GRID, {})
    return tmp_path, {"grids": {GRID: entry}}


def test_reference_errors_are_frozen_by_the_builder(ref_baseline):
    _, manifest = ref_baseline
    cases = manifest["grids"][GRID]["cases"]
    w2 = cases["shallow_water/williamson2/none"]["reference_errors"]
    assert {k: v for k, v in w2.items() if v["mode"] == "notes"} == {
        "L2": {"mode": "notes", "measured": 1e-05, "max": 1.3e-05},
        "Linf": {"mode": "notes", "measured": 2e-05, "max": 2.5e-05}}
    # the gate's own norms of the saved height (final frame = 1.001 x first)
    rec = {k: v for k, v in w2.items() if v["mode"] == "recomputed"}
    assert set(rec) == {f"recomputed height {n}" for n in ("L1", "L2", "Linf")}
    for b in rec.values():
        assert b["measured"] == pytest.approx(1e-3, rel=1e-9)
        assert b["max"] == dg.legacy_budget(b["measured"])
    st = cases["hydrostatic/baroclinic_steady/sigma"]["reference_errors"]
    assert set(st) == {"steady snapshots_latlon.npz:u"}
    assert st["steady snapshots_latlon.npz:u"]["measured"] == \
        pytest.approx(2e-3)


def _ref_validate(tmp_path, manifest, recs, last_offset):
    _write_ref(tmp_path / "run", recs, last_offset)
    return [e for e in dg.validate(tmp_path / "run", GRID, manifest,
                                   check_artifacts=False,
                                   require_identity=False)
            if "reference error" in e]


def test_reference_errors_baseline_passes(ref_baseline):
    import numpy as np
    tmp_path, manifest = ref_baseline
    assert _ref_validate(tmp_path, manifest, [_W2, _STEADY],
                         2e-3 * np.ones((4, 8))) == []


def test_planted_corrupted_steady_field_fails(ref_baseline):
    """A spatial distortion of the evolved field that keeps its mean (the
    global integral the conservation check reads) and the initial frame
    (the IC fingerprint) fails on the reference error alone."""
    import numpy as np
    tmp_path, manifest = ref_baseline
    d = 2e-3 * np.ones((4, 8))
    d[:, :4] += 0.05
    d[:, 4:] -= 0.05                  # zero-mean distortion
    errs = _ref_validate(tmp_path, manifest, [_W2, _STEADY], d)
    assert any("baroclinic_steady" in e and "exceeds its frozen limit" in e
               for e in errs), errs


@pytest.mark.parametrize("notes,expect", [
    ("L2=5.00e-05, Linf=2.00e-05", "exceeds its frozen limit"),
    ("L2=nan, Linf=2.00e-05", "exceeds its frozen limit"),
    ("L2=-1.00e-05, Linf=2.00e-05", "exceeds its frozen limit"),
    ("Linf=2.00e-05", "no longer reported"),
    ("L2=1.00e-05, Linf=2.00e-05, L1=1.0e-06", "not in the manifest"),
])
def test_planted_reference_note_failures(ref_baseline, notes, expect):
    import numpy as np
    tmp_path, manifest = ref_baseline
    errs = _ref_validate(tmp_path, manifest, [dict(_W2, notes=notes), _STEADY],
                         2e-3 * np.ones((4, 8)))
    assert any(expect in e for e in errs), errs


def test_reference_error_limits_only_shrink():
    from tests.dycore_gate.checks import check_ratchet
    base = {"grids": {GRID: {"cases": {"c": {"reference_errors": {
        "L2": {"mode": "notes", "measured": 1e-5, "max": 1.3e-5}}}}}}}
    import copy
    raised = copy.deepcopy(base)
    raised["grids"][GRID]["cases"]["c"]["reference_errors"]["L2"]["max"] = 2e-5
    assert any("raised" in e for e in check_ratchet(base, raised, "m"))
    dropped = copy.deepcopy(base)
    dropped["grids"][GRID]["cases"]["c"]["reference_errors"].pop("L2")
    assert any("removed" in e for e in check_ratchet(base, dropped, "m"))
    gone = copy.deepcopy(base)
    gone["grids"][GRID]["cases"]["c"].pop("reference_errors")
    assert any("removed" in e for e in check_ratchet(base, gone, "m"))
    mode = copy.deepcopy(base)
    mode["grids"][GRID]["cases"]["c"]["reference_errors"]["L2"]["mode"] = "x"
    assert any("changed contract" in e for e in check_ratchet(base, mode, "m"))
    tight = copy.deepcopy(base)
    tight["grids"][GRID]["cases"]["c"]["reference_errors"]["L2"]["max"] = 1e-5
    assert check_ratchet(base, tight, "m") == []


def test_manifest_reference_errors_follow_the_legacy_rule():
    """Every committed reference-error limit is the legacy rule of its
    measured value, and every steady case and every PASS case whose notes
    carry an error norm has them frozen."""
    for grid, entry in MANIFEST["grids"].items():
        for key, case in entry["cases"].items():
            if "allowed_skip" in case:
                continue
            refs = case.get("reference_errors", {})
            for name, b in refs.items():
                assert b["mode"] in ("notes", "abs", "recomputed"), (
                    grid, key, name)
                assert math.isfinite(b["measured"]), (grid, key, name)
                assert b["max"] <= dg.legacy_budget(b["measured"]), (
                    grid, key, name)
            if key.split("/")[1] in dg.STEADY_CASES:
                assert any(n.startswith("steady ") for n in refs), (grid, key)
            for name in dg.EXPECTED_REFERENCE_NOTES.get(key.split("/")[1],
                                                         ()):
                assert refs.get(name, {}).get("mode") == "notes", (
                    grid, key, name)
            spec = dg.RECOMPUTED_REFERENCE.get(key.split("/")[1])
            for n in (("L1", "L2", "Linf") if spec else ()):
                name = f"recomputed {spec[0].removesuffix('_3d')} {n}"
                assert refs.get(name, {}).get("mode") == "recomputed", (
                    grid, key, name)


def test_planted_missing_required_analytic_norm_fails(ref_baseline):
    """A Williamson 2 run that stops reporting a required norm fails even
    when the manifest never froze it (a freeze cannot drop it)."""
    import numpy as np
    tmp_path, manifest = ref_baseline
    case = manifest["grids"][GRID]["cases"]["shallow_water/williamson2/none"]
    case["reference_errors"].pop("Linf")
    _write_ref(tmp_path / "run", [dict(_W2, notes="L2=1.00e-05"), _STEADY],
               2e-3 * np.ones((4, 8)))
    errs = dg.validate(tmp_path / "run", GRID, manifest,
                       check_artifacts=False, require_identity=False)
    assert any("'Linf' not reported" in e for e in errs), errs


def test_freeze_refuses_a_negative_norm():
    with pytest.raises(ValueError, match="non-negative"):
        dg.freeze_reference_entry({"L2": (-1e-5, "notes")})


# ---- reference errors RE-COMPUTED from the saved fields --------------------

_BELL = _case("shallow_water", "cosine_bell", "none", solvers=[],
              notes="L1=2.00e-02, L2=2.00e-02, Linf=3.00e-02")
_BELL_A0 = _case("shallow_water", "cosine_bell_a0", "none", solvers=[],
                 notes="L1=2.00e-02, L2=2.00e-02, Linf=3.00e-02")
_DC12 = _case("hydrostatic", "dcmip_transport_12", "sigma", solvers=[],
              notes="q1 L1=1.0e-01 L2=1.0e-01 Linf=2.0e-01")


def _bell_frames(rec, times_days, last_scale=1.0):
    """The analytic bell on the planted canvas at every saved time (the
    shared ``cosine_bell_exact``, the case's rotation angle), plus a 1 m
    smooth departure; the final frame scaled by ``last_scale``."""
    import numpy as np
    from legoesm import constants
    from legoesm.atmosphere.idealized.cosine_bell import cosine_bell_exact
    lat = np.linspace(-90.0, 90.0, 37)                     # _canvas_lat(37)
    lon = np.linspace(-180.0, 180.0, 72, endpoint=False) + 2.5
    lon2d, lat2d = np.meshgrid(np.deg2rad(lon), np.deg2rad(lat))
    # the matrix angles, independent of the gate's resolver: the default
    # (pi/4) bell and the alpha = 0 bell
    kw = {"cosine_bell": {}, "cosine_bell_a0": {"beta": 0.0}}[rec["test"]]
    h = np.stack([np.asarray(cosine_bell_exact(
        lon2d, lat2d, constants.R_earth, t * 86400.0, **kw)) +
        np.cos(lat2d) for t in times_days])
    h[-1] *= last_scale
    return lat, lon, h


def _write_bells(run_dir, recs, last_scale=1.0):
    import numpy as np
    _write(run_dir, recs, {})
    t = np.arange(3.0) / 2
    for rec in recs:
        lat, lon, h = _bell_frames(rec, t, last_scale)
        np.savez(dg.case_dir(run_dir, rec) / "snapshots_latlon.npz",
                 steps=np.arange(3.0), times_days=t, lat=lat, lon=lon,
                 height=h)


@pytest.fixture
def bell_baseline(tmp_path):
    _write_bells(tmp_path / "base", [_BELL, _BELL_A0])
    return tmp_path, {"grids": {GRID: dg.build_grid_entry(tmp_path / "base",
                                                          GRID, {})}}


def test_recomputed_bell_norms_are_the_shared_norms(bell_baseline):
    """The recomputed norm is ``cosine_bell_error_norms`` of the final saved
    frame against ``cosine_bell_exact`` at the final saved time with cos(lat)
    weights (each case's own rotation angle: the a0 bell against the
    default-angle bell would not match)."""
    import numpy as np
    from legoesm.atmosphere.idealized.cosine_bell import cosine_bell_error_norms
    tmp_path, _ = bell_baseline
    for rec in (_BELL, _BELL_A0):
        lat, lon, h = _bell_frames(rec, np.arange(3.0) / 2)
        ex = h[-1] - np.cos(np.deg2rad(lat))[:, None]      # the exact bell
        want = cosine_bell_error_norms(
            h[-1], ex, np.broadcast_to(np.cos(np.deg2rad(lat))[:, None],
                                       ex.shape))
        got = dg.recomputed_errors(dg.case_dir(tmp_path / "base", rec), rec)
        for n in ("L1", "L2", "Linf"):
            assert got[f"recomputed height {n}"] == (
                pytest.approx(want[n.lower()], rel=1e-12), "recomputed")
    assert dg._cosine_bell_kwargs(_BELL) == {}
    assert dg._cosine_bell_kwargs(_BELL_A0) == {"beta": 0.0}
    # the alpha=0 bell scored against the default (pi/4) bell is far off
    wrong = dg.recomputed_errors(dg.case_dir(tmp_path / "base", _BELL_A0),
                                 _BELL)
    assert wrong["recomputed height L2"][0] > 10 * got["recomputed height L2"][0]


def test_planted_corrupted_bell_fails_with_the_note_unchanged(bell_baseline):
    """A corrupted saved bell whose runner note still reads the frozen norms
    fails on the recomputed norm alone (the note-based checks pass)."""
    tmp_path, manifest = bell_baseline
    _write_bells(tmp_path / "run", [_BELL, _BELL_A0])
    ok = dg.validate(tmp_path / "run", GRID, manifest, check_artifacts=False,
                     require_identity=False)
    assert [e for e in ok if "reference error" in e] == []
    _write_bells(tmp_path / "run2", [_BELL, _BELL_A0], last_scale=0.9)
    errs = [e for e in dg.validate(tmp_path / "run2", GRID, manifest,
                                   check_artifacts=False,
                                   require_identity=False)
            if "reference error" in e]
    assert any("cosine_bell/none" in e and "'recomputed height L2'" in e
               and "exceeds its frozen limit" in e for e in errs), errs
    # the runner's (unchanged) notes are not what failed
    assert not any("'L2'" in e or "'L1'" in e or "'Linf'" in e for e in errs)


def test_planted_recompute_removed_fails(bell_baseline, monkeypatch):
    """Non-vacuity: a gate whose recompute is removed (returns nothing)
    fails every analytic case on the required recomputed norms."""
    tmp_path, manifest = bell_baseline
    _write_bells(tmp_path / "run", [_BELL, _BELL_A0])
    monkeypatch.setattr(dg, "recomputed_errors", lambda cdir, rec: {})
    errs = dg.validate(tmp_path / "run", GRID, manifest, check_artifacts=False,
                       require_identity=False)
    assert any("'recomputed height L2' not reported" in e for e in errs), errs
    assert any("'recomputed height L2' no longer reported" in e
               for e in errs), errs


@pytest.mark.parametrize("damage", ["missing_array", "nan", "no_coords",
                                    "moved_lat"])
def test_planted_unreadable_saved_field_fails(bell_baseline, damage):
    import numpy as np
    tmp_path, manifest = bell_baseline
    _write_bells(tmp_path / "run", [_BELL, _BELL_A0])
    f = dg.case_dir(tmp_path / "run", _BELL) / "snapshots_latlon.npz"
    d = dict(np.load(f))
    if damage == "missing_array":
        d.pop("height")
    elif damage == "nan":
        d["height"][-1, 3, 3] = np.nan
    elif damage == "no_coords":
        d.pop("lat")
    else:                       # same shape, rows reweighted
        d["lat"] = np.linspace(-89.0, 89.0, d["lat"].size)
    np.savez(f, **d)
    errs = dg.validate(tmp_path / "run", GRID, manifest, check_artifacts=False,
                       require_identity=False)
    assert any("cosine_bell/none" in e and "'recomputed height L2' = nan"
               in e for e in errs), errs


def test_recomputed_dcmip12_tracer_norms(tmp_path):
    """DCMIP 1-2: the final 3-D tracer against the first saved frame (its
    exact final state, the flow reversal), via compute_tracer_error_norms;
    a corrupted level fails while the note is unchanged."""
    import numpy as np
    _write(tmp_path / "base", [_DC12], {})
    entry = dg.build_grid_entry(tmp_path / "base", GRID, {})
    refs = entry["cases"]["hydrostatic/dcmip_transport_12/sigma"][
        "reference_errors"]
    for n in ("L1", "L2", "Linf"):
        assert refs[f"recomputed q1 {n}"]["measured"] == pytest.approx(
            1e-3, rel=1e-9)
    manifest = {"grids": {GRID: entry}}
    f = dg.case_dir(tmp_path / "base", _DC12) / "snapshots_latlon.npz"
    d = dict(np.load(f))
    d["q1_3d"][-1, ..., 1] *= 1.1                 # one level corrupted
    _write(tmp_path / "run", [_DC12], {})
    np.savez(dg.case_dir(tmp_path / "run", _DC12) / "snapshots_latlon.npz",
             **d)
    errs = dg.validate(tmp_path / "run", GRID, manifest, check_artifacts=False,
                       require_identity=False)
    assert any("'recomputed q1 L2'" in e and "exceeds its frozen limit" in e
               for e in errs), errs


# ---- FV3's native te0_2d energy budget (cube rows) -------------------------

_FV3 = _case("hydrostatic", "baroclinic", "sigma", solvers=[])
_FV3_SERIES = {"hydrostatic/baroclinic/sigma": [(5.0, 2.0), (5.0, 2.0 + 2e-8)]}


def _write_fv3(run_dir, te_rows, h_rows=(2.0, 2.0 + 2e-8)):
    _write(run_dir, [_FV3], {"hydrostatic/baroclinic/sigma":
                             [(5.0, h) for h in h_rows]})
    lines = ["step,time_days,mass,total_energy,total_energy_fv3_te"]
    lines += [f"{i},{i},5.0,{h!r},{te!r}"
              for i, (h, te) in enumerate(zip(h_rows, te_rows))]
    (dg.case_dir(run_dir, _FV3) / "mean_timeseries.csv").write_text(
        "\n".join(lines) + "\n")


@pytest.fixture
def fv3_baseline(tmp_path):
    _write_fv3(tmp_path / "base", (3.0, 3.0 + 3e-8))
    return tmp_path, {"grids": {GRID: dg.build_grid_entry(tmp_path / "base",
                                                          GRID, {})}}


def _fv3_validate(tmp_path, manifest, te_rows, **kw):
    _write_fv3(tmp_path / "run", te_rows, **kw)
    return dg.validate(tmp_path / "run", GRID, manifest, check_artifacts=False,
                       require_identity=False)


def test_fv3_te_budget_is_frozen_with_the_legacy_rule(fv3_baseline):
    tmp_path, manifest = fv3_baseline
    b = manifest["grids"][GRID]["cases"]["hydrostatic/baroclinic/sigma"][
        "fv3_te"]
    assert b["column"] == dg.FV3_TE_COLUMN and b["mode"] == "rel"
    assert b["measured"] == pytest.approx(1e-8, rel=1e-6)
    assert b["max"] == dg.legacy_budget(b["measured"])
    assert b["min"] == dg.evolution_floor(b["measured"]) and b["x0"] == 3.0
    assert _fv3_validate(tmp_path, manifest, (3.0, 3.0 + 3e-8)) == []


@pytest.mark.parametrize("te_rows,expect", [
    # ONLY the FV3 te drift exceeds its limit: H (the energy budget) is the
    # baseline's
    ((3.0, 3.0 + 6e-8), "FV3 te max drift"),
    ((3.0, float("nan")), "FV3 te max drift nan"),
    ((3.3, 3.3 + 3.3e-8), "FV3 te initial integral"),
    ((3.0, 3.0), "below the evolution floor"),
    ("shifted_times", "sample times differ"),
])
def test_planted_fv3_te_failures(fv3_baseline, te_rows, expect):
    tmp_path, manifest = fv3_baseline
    if te_rows == "shifted_times":
        _write_fv3(tmp_path / "run", (3.0, 3.0 + 3e-8))
        f = dg.case_dir(tmp_path / "run", _FV3) / "mean_timeseries.csv"
        f.write_text(f.read_text().replace("\n1,1,", "\n1,2,"))
        errs = dg.validate(tmp_path / "run", GRID, manifest,
                           check_artifacts=False, require_identity=False)
    else:
        errs = _fv3_validate(tmp_path, manifest, te_rows)
    assert errs and all("FV3 te" in e for e in errs), errs
    assert any(expect in e for e in errs), errs


def test_planted_fv3_te_unbudgeted_or_missing(fv3_baseline):
    tmp_path, manifest = fv3_baseline
    case = manifest["grids"][GRID]["cases"]["hydrostatic/baroclinic/sigma"]
    fv3 = case.pop("fv3_te")
    errs = _fv3_validate(tmp_path, manifest, (3.0, 3.0 + 3e-8))
    assert any("present but not budgeted" in e for e in errs), errs
    case["fv3_te"] = fv3
    _write(tmp_path / "run2", [_FV3], _FV3_SERIES)     # no FV3 column
    (dg.case_dir(tmp_path / "run2", _FV3) / "mean_timeseries.csv").write_text(
        "step,time_days,mass,total_energy\n0,0,5.0,2.0\n1,1,5.0,2.00000002\n")
    errs = dg.validate(tmp_path / "run2", GRID, manifest,
                       check_artifacts=False, require_identity=False)
    assert any("missing although budgeted" in e for e in errs), errs


def test_manifest_fv3_te_budgets_follow_the_legacy_rule():
    """Every committed FV3 te budget is the legacy rule of its measured
    drift, and every case whose frozen mean-series schema carries the FV3
    te column has one."""
    n = 0
    for grid, entry in MANIFEST["grids"].items():
        for key, case in entry["cases"].items():
            b = case.get("fv3_te")
            cols = ((case.get("artifacts") or {}).get("mean_timeseries.csv")
                    or {}).get("columns") or []
            assert (b is not None) == (dg.FV3_TE_COLUMN in cols), (grid, key)
            if b is None:
                continue
            n += 1
            assert grid == "cubed_sphere", (grid, key)
            assert b["column"] == dg.FV3_TE_COLUMN and b["mode"] == "rel"
            assert math.isfinite(b["measured"]), (grid, key)
            assert b["max"] <= dg.legacy_budget(b["measured"]), (grid, key)
            assert b["min"] == dg.evolution_floor(b["measured"]), (grid, key)
            assert isinstance(b["x0"], float), (grid, key)
            assert b["times_days"] == case["conservation"]["times_days"], (
                grid, key)
    assert n >= 1


def test_tc2_total_energy_and_theta_detector_are_independent(tmp_path):
    """A theta match cannot hide a total-energy violation (or vice versa)."""
    from copy import deepcopy
    rec = dict(_case("nonhydrostatic", "legoesm_mountain_gap", "height"), grid="icosahedral")
    key = dg.case_key(rec)
    root = tmp_path / "tc2"
    _write(root, [rec], {key: [(1.0, 0.0), (1.0, 0.005)]})
    cdir = dg.case_dir(root, rec)
    scalar = cdir / "mean_timeseries.csv"
    scalar.write_text("time_days,total_energy\n0,1e20\n1,9.99999e19\n")
    exp = dg.build_grid_entry(root, "icosahedral", {})["cases"][key]
    energy = dg.read_scalar_drift(scalar, "total_energy")
    exp["nh_total_energy"] = {
        "column": "total_energy", "mode": "rel", "measured": energy["max"],
        "min": dg.evolution_floor(energy["max"]),
        "max": 1.25 * energy["max"], "x0": energy["x0"],
        "times_days": energy["times"]}
    exp["conservation"]["energy"].update(
        quantity="mean_theta_prime", units="K", role="change_detector")
    def check(e):
        return dg._validate_case(root, rec, e, False)

    assert check(exp) == []
    scalar.write_text("time_days,total_energy\n0,1e20\n1,9.99998e19\n")
    assert any("dry total energy max drift" in e for e in check(exp))
    scalar.write_text("time_days,total_energy\n0,1e20\n1,9.99999e19\n")
    path = cdir / "conservation_timeseries.csv"
    path.write_text(path.read_text().replace("0.005", "0.01"))
    assert any("mean_theta_prime max drift" in e for e in check(exp))
    # Removing both declaration and series cannot erase the requirement.
    del exp["nh_total_energy"]
    scalar.write_text("time_days,mean_theta_prime\n0,0\n1,0.005\n")
    assert any("no reviewed budget" in e for e in check(exp))
    missing = deepcopy(exp)
    missing["nh_total_energy"] = {**energy, "times_days": energy["times"]}
    assert any("total_energy) missing" in e for e in check(missing))
