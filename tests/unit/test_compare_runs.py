"""Direct tests for scripts/validate/amip_bias/compare_runs.py.

Synthetic run directories: the runs-table rows (commit, start/length, wall
time per day from results.txt and from a slurm log), the settings-diff filter,
the CMIP6 rank parsing, and the Markdown marker replacement (idempotent).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import pathlib

import numpy as np
import pytest

xr = pytest.importorskip("xarray")       # regional_bias imports it

_P = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate"
      / "amip_bias" / "compare_runs.py")


@pytest.fixture
def cr(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("compare_runs", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.rb, "ROOT", str(tmp_path))
    return mod


def _rsut(d, nlat=36, nlon=72, value=None):
    lat = -90.0 + (180.0 / nlat) * (np.arange(nlat) + 0.5)
    lon = (360.0 / nlon) * (np.arange(nlon) + 0.5)
    v = (np.zeros((1, nlat, nlon)) if value is None else value)
    a = d / "cmor" / "Amon"
    a.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"rsut": (("time", "lat", "lon"), v)},
               coords={"time": [15.5], "lat": lat, "lon": lon}).to_netcdf(
        a / "rsut_Amon_legoESM-1-0_amip_r1i1p1f1_gr_197901-197901.nc")


def _run(root, name, cfg, commit="0123456789abcdef", wall=None, slurm=None,
         nlat=36):
    d = root / name
    d.mkdir()
    _rsut(d, nlat, 2 * nlat)
    (d / "run_manifest.json").write_text(json.dumps(
        {"legoESM": {"commit": commit}, "reproducibility": {"git_dirty": False}}))
    (d / "experiment_config.json").write_text(json.dumps(cfg))
    if wall is not None:
        (d / "results.txt").write_text(f"Status: COMPLETED\n\nWall time: {wall}s\n")
    if slurm is not None:
        (d / "slurm-1.out").write_text(slurm)
    return d


BASE = {"days": 30, "start_year": 1979, "start_day": 0.0, "zm_alfa": 0.1,
        "output": {"output_dir": "/a"}, "dycore": {"adv": "upwind"}}


def test_parse_runs_relative_and_refuses_outside(cr, tmp_path):
    (tmp_path / "a").mkdir()
    assert cr.parse_runs([f"x={tmp_path}/a", "y=a"]) == {"x": "a", "y": "a"}
    with pytest.raises(SystemExit):
        cr.parse_runs(["z=/elsewhere/run"])
    with pytest.raises(SystemExit):
        cr.parse_runs(["noequals"])


def test_settings_filter_drops_output_and_dirs(cr):
    assert not cr.settings_filter("output.output_dir")
    assert not cr.settings_filter("output.anything")
    assert not cr.settings_filter("restart_dir")
    assert cr.settings_filter("dycore.mpas_tracer_advection")
    assert cr.settings_filter("forcing_path")


def test_run_rows_and_settings_diff(cr, tmp_path):
    _run(tmp_path, "ctl", BASE, wall=3000.0)
    arm = dict(BASE, zm_alfa=0.2, output={"output_dir": "/b"},
               dycore={"adv": "fct", "sharp": 8.0})
    _run(tmp_path, "arm", arm, commit="fedcba9876543210", nlat=72,
         slurm="x\n[a] exit=0 wall=100s\n[a] exit=0 wall=6000s\n")
    ctl = cr.run_meta("ctl")
    m = cr.run_meta("arm", BASE)
    assert ctl["commit"] == "0123456789" and ctl["wall_src"] == "results.txt"
    assert ctl["wall_per_day_s"] == pytest.approx(100.0)
    assert m["commit"] == "fedcba9876"
    assert m["wall_src"] == "slurm wall=" and m["wall_per_day_s"] == 200.0
    assert m["start"] == "1979 day 0.0" and m["days"] == 30
    assert ctl["grid"] == "5 deg"
    assert m["grid"] == "2.5 deg, area-weighted binned to 5 deg"
    assert m["changed"] == [("dycore.adv", "upwind", "fct"),
                            ("zm_alfa", 0.1, 0.2)]
    assert m["new"] == [("dycore.sharp", 8.0)] and m["dropped"] == []
    txt = cr.diff_text(m)
    assert "output_dir" not in txt
    assert txt == ("dycore.adv: 'upwind'->'fct'; zm_alfa: 0.1->0.2; "
                   "dycore.sharp: new = 8.0")
    summary = {"arm": {v: {r: {"ctl_bias": 1.0, "run_bias": 0.5,
                               "run_minus_ctl": -0.5} for r in cr.rb.REGIONS}
                       for v in ("rsut", "tas")}}
    tab = cr.tables({"ctl": ctl, "arm": m}, "ctl", summary,
                    {"ctl": {"rsut": (3, 40, 9.0)},
                     "arm": {"rsut": (2, 40, 8.0)}})
    head, rows = tab["runs"]
    assert rows[0][:5] == ["ctl (control)", "0123456789", "1979 day 0.0 / 30",
                           "100", "5 deg"]
    assert rows[1][3] == "200"
    assert tab["bias_head"] == ["variable", "ctl bias", "arm bias", "arm - ctl"]
    assert tab["bias"]["GLOBAL"] == [["rsut", "+1", "+0.5", "-0.5"],
                                     ["tas", "+1", "+0.5", "-0.5"]]
    assert tab["ranks"] == (["run", "rsut"], [["ctl", "3 of 40"],
                                              ["arm", "2 of 40"]])


def test_wall_missing(cr, tmp_path):
    _run(tmp_path, "r", BASE)
    assert cr.run_meta("r")["wall_per_day_s"] is None


def test_parse_ranks(cr, tmp_path):
    p = tmp_path / "cmip6_rms_r.csv"
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variable", "model", "member", "grid_version", "correction",
                    "status", "global_mean_bias", "rms_bias_area_weighted"])
        w.writerow(["rsut", "legoESM", "", "", "", "included", "1", "5.0"])
        for name, rms in (("A", 4.0), ("B", 6.0), ("C", 4.9)):
            w.writerow(["rsut", name, "r1", "v", "", "included", "0", rms])
        w.writerow(["rsut", "D", "r1", "", "", "excluded: no Amon rsut", "", ""])
        w.writerow(["pr", "legoESM", "", "", "", "included", "0", "1.0"])
        w.writerow(["pr", "A", "r1", "v", "", "included", "0", "2.0"])
    r = cr.parse_ranks(p)
    assert r["rsut"] == (3, 4, 5.0)     # A, C smaller; D excluded
    assert r["pr"] == (1, 2, 1.0)


def test_markdown_marker_replacement_idempotent(cr, tmp_path):
    tab = {"runs": (["run"], [["ctl"]]), "bias_head": ["variable", "ctl bias"],
           "bias": {r: [["rsut", "+1"]] for r in cr.rb.REGIONS},
           "ranks": (["run", "rsut"], [["ctl", "1 of 2"]])}
    fig = tmp_path / "out" / "maps" / "maps_ctl.png"
    sec = cr.markdown(tab, "ctl", [1], [fig], "2026-10-30",
                      "clear-sky ref: total-region",
                      report=tmp_path / "out" / "report.html")
    assert "## Test-run comparison (generated 2026-10-30 by compare_runs.py" in sec
    assert f"({fig})" in sec and "scored calendar month(s) [1] only" in sec
    doc = "# AMIP\n\ntext\n"
    once = cr.insert_section(doc, sec)
    assert once.startswith(doc) and once.count(cr.MARK_BEGIN) == 1
    assert cr.insert_section(once, sec) == once
    after = once + "\n## Later section\n"
    sec2 = sec.replace("+1", "+2")
    twice = cr.insert_section(after, sec2)
    assert twice.count(cr.MARK_BEGIN) == 1 and "+2" in twice
    assert "| rsut | +1 |" not in twice and twice.endswith("## Later section\n")
    with pytest.raises(SystemExit):
        cr.insert_section(cr.MARK_BEGIN + "\n", sec)


def test_scoring_grid_bins_finer_and_refuses_odd(cr, tmp_path):
    # 2.5 deg field = latitude row index; each 5-deg cell is the cos-lat
    # weighted mean of its two rows (lon pairs identical)
    lat = -90.0 + 2.5 * (np.arange(72) + 0.5)
    v = np.broadcast_to(np.arange(72.0)[:, None], (72, 144))[None].copy()
    _rsut(tmp_path / "r", 72, 144, v)
    d = cr.rb._load_model("r", "rsut")
    assert d.attrs["scoring_regrid"] == "area-weighted bin 2.5 deg -> 5 deg"
    assert d["rsut"].shape == (1, 36, 72)
    w = np.cos(np.deg2rad(lat)).reshape(36, 2)
    want = (np.arange(72.0).reshape(36, 2) * w).sum(1) / w.sum(1)
    np.testing.assert_allclose(np.asarray(d["rsut"])[0, :, 0], want, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(d.lat), cr.rb.scoring_axes()[0])
    # 5-deg file passes through unchanged
    _rsut(tmp_path / "f", 36, 72)
    assert "scoring_regrid" not in cr.rb._load_model("f", "rsut").attrs
    # a grid that is not an integer refinement is refused, not mis-scored
    _rsut(tmp_path / "bad", 48, 96)
    with pytest.raises(SystemExit, match="refusing to score"):
        cr.rb._load_model("bad", "rsut")


def test_month_restriction_refuses_other_months(cr, tmp_path, monkeypatch):
    lat, lon = cr.rb.scoring_axes()
    monkeypatch.setattr(cr.pm, "model_fields",
                        lambda run, v, mesh: ({}, [1, 2], lat, lon))
    monkeypatch.setattr(cr, "mesh_matches", lambda run, mesh: False)
    with pytest.raises(SystemExit, match="scores only"):
        cr.map_biases({"c": "c"}, "c", None, tmp_path, month=1)
