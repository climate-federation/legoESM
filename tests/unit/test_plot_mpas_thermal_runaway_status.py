"""Direct test for the #1354 thermal-runaway status plotter: the year-1 log
and the continuation links must stitch onto one absolute-day axis."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.plot.plot_mpas_thermal_runaway_status import load_chain, main

_LINE = ("  Day {d:6.1f}: T=[185.0,{tx:.1f}]K mean={tm:.1f}K  p_s=985.0hPa  "
         "|u|_max=90.0m/s  CWV=24.0kg/m2")


def _write(tmp_path):
    y1, links = tmp_path / "y1", tmp_path / "links"
    y1.mkdir(), links.mkdir()
    (y1 / "run.log").write_text("\n".join(
        _LINE.format(d=d, tx=308.0, tm=250.0) for d in (1.0, 2.0)))
    (links / "run_link1.log").write_text(
        "Loading checkpoint: /s/seed_day2/checkpoint_day_0002.npz\n"
        + "\n".join(_LINE.format(d=d, tx=309.0, tm=251.0) for d in (1.0, 2.0)))
    return y1, links


def test_chain_is_stitched_to_absolute_days(tmp_path):
    arr = load_chain(*_write(tmp_path), expected_start_day=1, expected_end_day=4)
    assert arr[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert arr[:, 3].tolist() == [250.0, 250.0, 251.0, 251.0]


def test_main_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    y1, links = _write(tmp_path)
    out = tmp_path / "f.png"
    assert main([str(y1), str(links), str(out), "--expected-start-day", "1",
                 "--expected-end-day", "4"]) == 0
    assert out.stat().st_size > 0


def test_empty_logs_refused(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    with pytest.raises(SystemExit):
        load_chain(tmp_path / "a", tmp_path / "b",
                   expected_start_day=1, expected_end_day=4)


def test_gap_in_stitched_days_refused(tmp_path):
    y1, links = _write(tmp_path)
    (links / "run_link1.log").write_text(
        "Loading checkpoint: /s/seed/checkpoint_day_0005.npz\n"
        + _LINE.format(d=1.0, tx=309.0, tm=251.0))
    with pytest.raises(SystemExit):
        load_chain(y1, links, expected_start_day=1, expected_end_day=4)


def test_nan_day_line_refused(tmp_path):
    y1, links = _write(tmp_path)
    with open(links / "run_link1.log", "a") as f:
        f.write("\n  Day    3.0: T=[185.0,nan]K mean=nanK  p_s=985.0hPa  "
                "|u|_max=nanm/s  CWV=nankg/m2")
    with pytest.raises(SystemExit):
        load_chain(y1, links, expected_start_day=1, expected_end_day=4)


@pytest.mark.parametrize("start,end", [(1, 5), (2, 4), (0, 4), (4, 1)])
def test_declared_coverage_refused(tmp_path, start, end):
    message = "invalid expected" if start < 1 or end < start else "expected days"
    with pytest.raises(SystemExit, match=message):
        load_chain(*_write(tmp_path), expected_start_day=start, expected_end_day=end)


@pytest.mark.parametrize("missing", ["year1", "links", "empty_links"])
def test_missing_input_logs_refused(tmp_path, missing):
    y1, links = _write(tmp_path)
    if missing == "year1":
        y1 = tmp_path / "typo"
    elif missing == "links":
        links = tmp_path / "typo"
    else:
        (links / "run_link1.log").unlink()
    # Otherwise the surviving contiguous subset would look valid.
    with pytest.raises(SystemExit, match="missing input logs"):
        load_chain(y1, links, expected_start_day=3 if missing == "year1" else 1,
                   expected_end_day=4 if missing == "year1" else 2)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "broken"])
def test_bad_pressure_refused(tmp_path, value):
    y1, links = _write(tmp_path)
    log = y1 / "run.log"
    log.write_text(log.read_text().replace("p_s=985.0hPa", f"p_s={value}hPa"))
    with pytest.raises(SystemExit, match="p_s"):
        load_chain(y1, links, expected_start_day=1, expected_end_day=4)


def test_malformed_day_counter_refused(tmp_path):
    y1, links = _write(tmp_path)
    with (links / "run_link1.log").open("a") as f:
        f.write("\n" + _LINE.format(d=3.0, tx=309.0, tm=251.0).replace("3.0:", "nan:"))
    with pytest.raises(SystemExit, match="not parseable"):
        load_chain(y1, links, expected_start_day=1, expected_end_day=4)


@pytest.mark.parametrize("label", [None, "Synthetic fixture"])
def test_figure_provenance_and_honest_labels(tmp_path, capsys, monkeypatch, label):
    pytest.importorskip("matplotlib")
    from PIL import Image
    import matplotlib.pyplot as plt

    y1, links = _write(tmp_path)
    out = tmp_path / "figure.png"
    figures = []
    monkeypatch.setattr(plt, "close", lambda fig: figures.append(fig))
    args = [str(y1), str(links), str(out), "--expected-start-day", "1",
            "--expected-end-day", "4"]
    if label:
        args += ["--label", label]
    assert main(args) == 0
    with Image.open(out) as png:
        provenance = json.loads(png.info["Description"])
    assert f"provenance={json.dumps(provenance, sort_keys=True)}" in capsys.readouterr().out
    assert provenance["plotting_code"]["anchor"] == str(
        Path(__file__).resolve().parents[2] / "scripts/plot/plot_mpas_thermal_runaway_status.py")
    assert provenance["plotting_code"]["commit"]
    assert provenance["simulation_code"] == "not inferred from daily log lines"
    assert provenance["arguments"]["expected_end_day"] == 4
    assert provenance["arguments"]["label"] == label
    assert provenance["inputs"] == [
        {"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sorted([y1 / "run.log", links / "run_link1.log"])]
    fig = next(fig for fig in reversed(figures) if hasattr(fig, "axes"))
    assert "dp-weighted" in fig.axes[0].get_ylabel()
    assert "equal cell weights" in fig.axes[0].get_ylabel()
    assert "unresolved: different configurations" in fig._suptitle.get_text()
    legend = fig.axes[0].get_legend().get_texts()[0].get_text()
    assert legend == (f"User label (unverified): {label}" if label
                      else "AMIP chain (configuration unverified)")
    assert any("Plot code:" in text.get_text() for text in fig.texts)


def test_module_cli_integration(tmp_path):
    """Exercise the documented driver invocation, including required coverage."""
    pytest.importorskip("matplotlib")
    y1, links = _write(tmp_path)
    out = tmp_path / "cli.png"
    command = [sys.executable, "-m", "scripts.plot.plot_mpas_thermal_runaway_status",
               str(y1), str(links), str(out)]
    env = dict(os.environ, MPLBACKEND="Agg")
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert "--expected-start-day" in result.stderr
    result = subprocess.run(command + ["--expected-start-day", "1",
                                       "--expected-end-day", "4"],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert "rows=4 days 1.0-4.0" in result.stdout
    assert "provenance=" in result.stdout
    assert out.stat().st_size > 0
    result = subprocess.run(command + ["--expected-start-day", "1",
                                       "--expected-end-day", "5"],
                            capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert "expected days 1-5, got 1-4" in result.stderr
