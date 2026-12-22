"""The status figure scores only finished dates and renders partial runs."""
import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/plot/plot_oceanbench_energy_status.py"
_spec = importlib.util.spec_from_file_location("oceanbench_energy_status", _SCRIPT)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def _eval(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"per_date": rows}))


def _row(date, det, energy, status="COMPLETE"):
    return {"date": date, "status": status, "deterministic_loss": det, "energy_loss": energy}


def test_load_eval_drops_unfinished_dates(tmp_path):
    p = tmp_path / "energy_eval.json"
    assert M.load_eval(p) is None
    _eval(p, [_row("2018-01-05", 0.1, 1.0), {"date": "2018-02-05", "status": "UNMEASURED"}])
    det, energy, _ = M.load_eval(p)
    assert det == {"2018-01-05": 0.1}
    assert energy == {"2018-01-05": 1.0}


@pytest.mark.parametrize("with_final", [False, True])
def test_figure_compares_matched_dates(tmp_path, monkeypatch, with_final):
    train = tmp_path / "train"
    train.mkdir()
    (train / "start_ema.jsonl").write_text(json.dumps({"params": {"A_v": 2.0}}) + "\n")
    (train / "training_history.jsonl").write_text(
        json.dumps({"epoch": 35, "train_loss": 0.99, "ema_params": {"A_v": 2.2}}) + "\n")
    _eval(tmp_path / "before/energy_eval.json", [_row("a", 0.1, 1.0), _row("b", 0.2, 3.0)])
    if with_final:
        _eval(tmp_path / "final/energy_eval.json", [_row("a", 0.1, 0.9)])
    figs = []
    real = M.plt.subplots
    monkeypatch.setattr(M.plt, "subplots", lambda *a, **k: figs.append(real(*a, **k)) or figs[-1])
    out = tmp_path / "status.png"
    M.main([str(tmp_path), "--out", str(out)])
    assert out.stat().st_size > 0
    ax = figs[0][1]
    assert ax[0, 1].lines[0].get_ydata()[-1] == pytest.approx(10.0)
    heights = [b.get_height() for b in ax[1, 1].patches]
    assert heights == pytest.approx([1.0, 0.9] if with_final else [2.0])
