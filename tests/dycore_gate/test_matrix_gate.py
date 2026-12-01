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

def test_manifest_covers_every_matrix_grid():
    assert set(MANIFEST["grids"]) == set(dg.GRIDS)
    for grid, entry in MANIFEST["grids"].items():
        assert len(entry["cases"]) >= 20, grid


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
    assert skips == {("cubed_sphere", "hydrostatic/amip/hybrid"),
                     ("cubed_sphere", "nonhydrostatic/dcmip_tc1/height"),
                     ("cubed_sphere", "nonhydrostatic/dcmip_tc2/height"),
                     ("cubed_sphere", "nonhydrostatic/dcmip_tc3/height")}
    for g, k in skips:
        s = MANIFEST["grids"][g]["cases"][k]["allowed_skip"]
        assert s["reason"].strip() and s["note_prefix"].strip()


def test_round_up_2sig():
    assert dg.round_up_2sig(1.2345e-7) == 1.3e-7
    assert dg.round_up_2sig(1.2e-7) == 1.2e-7
    assert dg.legacy_budget(0.0) == dg.CSV_RESOLUTION_FLOOR
    assert dg.legacy_budget(8.0e-3) == 1.0e-2


# ---- synthetic outputs ------------------------------------------------------

GRID = "latlon"


def _case(eq, test, vert, status="PASS", notes="ok", wall=1.0):
    return {"test": test, "grid": GRID, "equation_set": eq,
            "resolution": "72x144", "vertical_coord": vert,
            "status": status, "wall_time": wall, "notes": notes}


def _write(run_dir: Path, records, series=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(
        {"results": records, "quick_mode": True}))
    series = series or {}
    for rec in records:
        d = dg.case_dir(run_dir, rec)
        d.mkdir(parents=True, exist_ok=True)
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
    # a series where the baseline had none: unbudgeted, nonfinite
    ({**SERIES, "nonhydrostatic/dcmip_tc1/height": [(1.0, float("nan"))]},
     None),
])
def test_planted_conservation_failures(baseline, series, expect):
    tmp_path, manifest = baseline
    recs = list(BASE)
    if expect is None:      # the unbudgeted-series case runs dcmip_tc1 as PASS
        manifest["grids"][GRID]["cases"]["nonhydrostatic/dcmip_tc1/height"]\
            .pop("allowed_skip")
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


def test_planted_missing_artifact_and_new_range_fail(baseline):
    import numpy as np
    tmp_path, manifest = baseline
    _write(tmp_path / "run", BASE, SERIES)
    case = manifest["grids"][GRID]["cases"]["shallow_water/williamson2/none"]
    case["artifacts"] = ["conservation_timeseries.csv", "snapshots_latlon.npz"]
    errs = dg.validate(tmp_path / "run", GRID, manifest)
    assert any("missing artifacts ['snapshots_latlon.npz']" in e
               for e in errs), errs
    cdir = dg.case_dir(tmp_path / "run", BASE[0])
    np.savez(cdir / "snapshots_latlon.npz", u=np.full((4, 8), 500.0),
             v=np.array([0.0, np.nan] * 8).reshape(2, 8))
    errs = dg.validate(tmp_path / "run", GRID, manifest)
    assert any("not waived" in e and "snapshots_latlon.npz:u" in e
               for e in errs), errs
    assert any("NaN" in e for e in errs), errs
    case["range_waivers"] = ["snapshots_latlon.npz:u"]
    errs = dg.validate(tmp_path / "run", GRID, manifest)
    assert not any("not waived" in e for e in errs), errs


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
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "summary.json").write_text("{}")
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
    # the CLI checks artifacts; the synthetic baseline recorded only the CSVs
    assert dg.main(["--grid", GRID, "--validate-only", str(tmp_path / "ok"),
                    "--manifest", str(mpath)]) == 0


@pytest.mark.parametrize("paths,run", [
    ([], True),                                             # unknown -> run
    (["docs/x.md"], False),
    (["README.md", "docs/fig.png"], False),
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
