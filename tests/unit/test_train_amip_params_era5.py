"""Direct tests of scripts/run/train_amip_params_era5.py (CLI plumbing; the
numerics live in legoesm.training.amip_calib, tests/ml/test_amip_calib.py)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "train_amip_params_era5", ROOT / "scripts/run/train_amip_params_era5.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def test_launch_argv_replaces_the_window_flags(tmp_path):
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"run": {"argv": [
        "scripts/run/run_amip.py", "--config", "c.yaml", "--ic-path", "old.zarr",
        "--distributed", "--days", "30", "--land-ic", "old.npz",
        "--start-day", "0", "--checkpoint-days", "5", "--output", "o",
        "--precision", "fp64"]}}))
    a = T.launch_argv(man, ic_path="new.zarr", land_ic="new.npz",
                      start_day=4.0, out="out")
    assert a == ["--config", "c.yaml", "--precision", "fp64",
                 "--ic-path", "new.zarr", "--land-ic", "new.npz",
                 "--start-day", "4.0", "--days", "1", "--output", "out"]
    b = T.launch_argv(man, ic_path="z", land_ic=None, start_day=1.0, out="o",
                      extra=["--resolution", "2"])
    assert b[b.index("--land-ic") + 1] == "" and b[-2:] == ["--resolution", "2"]


def test_start_day_of_noleap():
    assert T.start_day_of("1979-01-05") == 4.0
    assert T.start_day_of("1979-07-05") == 185.0
    with pytest.raises(ValueError):
        T.start_day_of("1980-02-29")


def test_train_mode_requires_explicit_optimizer_settings(tmp_path):
    with pytest.raises(SystemExit):
        T.main(["--mode", "train", "--run-manifest", "m", "--members", "x",
                "--date", "1979-01-05", "--land-ic", "none", "--era5-dir", "e",
                "--prefix-steps", "32", "--stages", "1", "--out", str(tmp_path)])
