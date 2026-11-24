"""Direct test of ``scripts/validate/ocean_bench/verify_oras5_store.py`` on a two-day synthetic
store (loader replaced by in-memory days): one passing store, one whose surface T moved by
0.1 K (> the 0.05 K check), one that lost an ocean cell the old store had."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from legoesm.training import oras5_ocean as O  # noqa: E402
from scripts.validate.ocean_bench import verify_oras5_store as V  # noqa: E402

ARGS = ["--first", "1993-01-01", "--last", "1993-01-02", "--n-sample", "2"]


def _store(path, remap):
    (path / "done").mkdir(parents=True)
    (path / "done" / "1993-01.DONE").write_text("")
    (path / "meta.json").write_text(json.dumps({
        "depths_m": [1.0], "lat_centres": list(np.arange(-89.5, 90.0)),
        "lon_centres": list(np.arange(360.0)), "remap": remap,
        "built_by": {"git_sha": "abc", "git_dirty": False}}))
    return path


def _day():
    a = np.ones((2 * O.NLEV, O.NLAT, O.NLON), np.float32)
    a[0] = 15.0
    a[:, 80:90, 100:120] = np.nan                     # land
    return a


def _run(tmp_path, monkeypatch, new_day, day2=None, markers=True):
    old = _store(tmp_path / "old", "S2S_model s2s.cmems._block_index/_remap, lat0=-89.5 lon0=0.0")
    new = _store(tmp_path / "new", O.REMAP)
    if not markers:
        (new / "done" / "1993-01.DONE").unlink()
    days = {old: _day(), new: new_day}

    def load(store, date):
        if Path(store) == new and day2 is not None and str(date) == "1993-01-02":
            return day2
        return days[Path(store)]
    monkeypatch.setattr(V.O, "load_day", load)
    return V.main([str(new), "--old", str(old), *ARGS])


def test_a_good_store_passes(tmp_path, monkeypatch, capsys):
    assert _run(tmp_path, monkeypatch, _day()) == 0
    assert "VERIFY_DONE ALL PASS" in capsys.readouterr().out


def test_a_shifted_surface_temperature_fails(tmp_path, monkeypatch, capsys):
    d = _day()
    d[0] += 0.1
    assert _run(tmp_path, monkeypatch, d) == 1
    out = capsys.readouterr().out
    assert "FAIL surface-T area mean vs old store: max |new - old| 0.1000 K" in out
    assert "PASS no lost ocean" in out


def test_a_lost_ocean_cell_fails(tmp_path, monkeypatch, capsys):
    d = _day()
    d[:, 30, 40] = np.nan                             # ocean in the old store
    assert _run(tmp_path, monkeypatch, d) == 1
    out = capsys.readouterr().out
    assert "FAIL no lost ocean vs old store" in out
    assert "PASS surface-T area mean" in out


def test_a_missing_month_marker_fails(tmp_path, monkeypatch, capsys):
    assert _run(tmp_path, monkeypatch, _day(), markers=False) == 1
    assert "FAIL done markers: 0 of 1; missing ['1993-01.DONE']" in capsys.readouterr().out


def test_a_land_mask_that_changes_between_days_fails(tmp_path, monkeypatch, capsys):
    d2 = _day()
    d2[O.NLEV, 50, 50] = np.nan                       # salinity cell gone on day 2 only
    assert _run(tmp_path, monkeypatch, _day(), day2=d2) == 1
    assert "FAIL T/S land mask fixed: 1 days differ from day 0" in capsys.readouterr().out


def test_a_float64_day_fails(tmp_path, monkeypatch, capsys):
    assert _run(tmp_path, monkeypatch, _day().astype(np.float64)) == 1
    assert "FAIL day files" in capsys.readouterr().out


@pytest.mark.parametrize("extra", (["--old", "SAME"], ["--n-sample", "1"],
                                   ["--first", "1993-01-02", "--last", "1993-01-01"]))
def test_vacuous_settings_are_refused(tmp_path, extra):
    old = str(tmp_path) if extra[1] == "SAME" else str(tmp_path / "other")
    args = [str(tmp_path), "--old", old, *ARGS] + ([] if extra[0] == "--old" else extra)
    with pytest.raises(SystemExit, match="n-sample|--old"):
        V.main(args)
