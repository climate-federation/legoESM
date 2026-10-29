"""Direct test of scripts/plot/plot_amip_calib.py on a synthetic log."""
from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "plot_amip_calib", ROOT / "scripts/plot/plot_amip_calib.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def test_plot_writes_png_and_reads_columns(tmp_path):
    cols = ["stage", "hours", "iter", "loss", "L_T", "L_q_v", "L_u", "L_v",
            "grad_l2", "wall_s", "box_a", "box_b"]
    with open(tmp_path / "trajectory.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(4):
            w.writerow([i // 2, 1.0 if i < 2 else 6.0, i % 2, 1.0 / (i + 1),
                        0.1, 0.2, 0.3, 0.4, 1.0, 5.0, 0.5, 0.25 + 0.1 * i])
    t = M.read_trajectory(tmp_path / "trajectory.csv")
    assert t["stage"] == [0, 0, 1, 1] and t["box_b"][-1] == 0.55
    assert M.plot(tmp_path).stat().st_size > 0
