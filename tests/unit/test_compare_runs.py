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

import pytest

pytest.importorskip("xarray")            # regional_bias imports it

_P = (pathlib.Path(__file__).resolve().parents[2] / "scripts" / "validate"
      / "amip_bias" / "compare_runs.py")


@pytest.fixture
def cr(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("compare_runs", _P)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod.rb, "ROOT", str(tmp_path))
    return mod


def _run(root, name, cfg, commit="0123456789abcdef", wall=None, slurm=None):
    d = root / name
    d.mkdir()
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
    _run(tmp_path, "arm", arm, commit="fedcba9876543210",
         slurm="x\n[a] exit=0 wall=100s\n[a] exit=0 wall=6000s\n")
    ctl = cr.run_meta("ctl")
    m = cr.run_meta("arm", BASE)
    assert ctl["commit"] == "0123456789" and ctl["wall_src"] == "results.txt"
    assert ctl["wall_per_day_s"] == pytest.approx(100.0)
    assert m["commit"] == "fedcba9876"
    assert m["wall_src"] == "slurm wall=" and m["wall_per_day_s"] == 200.0
    assert m["start"] == "1979 day 0.0" and m["days"] == 30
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
    assert rows[0][:4] == ["ctl (control)", "0123456789", "1979 day 0.0 / 30",
                           "100"]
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
    doc_dir = tmp_path / "docs" / "user-guide"
    fig = tmp_path / "docs" / "figures" / "amip_compare" / "maps_ctl.png"
    sec = cr.markdown(tab, "ctl", [1], [fig], doc_dir, "2026-10-30",
                      "clear-sky ref: total-region")
    assert "## Test-run comparison (generated 2026-10-30 by compare_runs.py" in sec
    assert "(../figures/amip_compare/maps_ctl.png)" in sec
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
