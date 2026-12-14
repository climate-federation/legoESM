"""Direct test for the #1354 thermal-runaway status plotter: the year-1 log
and the continuation links must stitch onto one absolute-day axis."""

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
    arr = load_chain(*_write(tmp_path))
    assert arr[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert arr[:, 3].tolist() == [250.0, 250.0, 251.0, 251.0]


def test_main_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    y1, links = _write(tmp_path)
    out = tmp_path / "f.png"
    assert main([str(y1), str(links), str(out)]) == 0
    assert out.stat().st_size > 0


def test_empty_logs_refused(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    with pytest.raises(SystemExit):
        load_chain(tmp_path / "a", tmp_path / "b")


def test_gap_in_stitched_days_refused(tmp_path):
    y1, links = _write(tmp_path)
    (links / "run_link1.log").write_text(
        "Loading checkpoint: /s/seed/checkpoint_day_0005.npz\n"
        + _LINE.format(d=1.0, tx=309.0, tm=251.0))
    with pytest.raises(SystemExit):
        load_chain(y1, links)


def test_nan_day_line_refused(tmp_path):
    y1, links = _write(tmp_path)
    with open(links / "run_link1.log", "a") as f:
        f.write("\n  Day    3.0: T=[185.0,nan]K mean=nanK  p_s=985.0hPa  "
                "|u|_max=nanm/s  CWV=nankg/m2")
    with pytest.raises(SystemExit):
        load_chain(y1, links)
