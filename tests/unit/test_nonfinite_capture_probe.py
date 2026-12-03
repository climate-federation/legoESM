"""The non-finite stage probe (scripts/validate/nonfinite_capture): its patch still applies to the
model source, and its recorder names the first bad record and saves the bad column."""
import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "validate" / "nonfinite_capture"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, TOOL / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_patch_applies_to_the_current_source(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not available")
    tool = _load("apply_stage_probe")
    targets = [ln.split(" b/")[1] for ln in (TOOL / "stage_probe.patch").read_text().splitlines()
               if ln.startswith("diff --git ")]
    assert len(targets) == 4
    for rel in targets:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, tmp_path / rel)
    try:
        tool.apply(tmp_path)
    except subprocess.CalledProcessError as exc:  # pragma: no cover - the failure message
        pytest.fail("stage_probe.patch no longer applies: regenerate it against the edited files "
                    f"({exc})")
    for rel in targets:
        assert "LEGOESM_NF_PROBE" in (tmp_path / rel).read_text() or "LEGOESM_NF_REPLAY" in (tmp_path / rel).read_text()
        assert "LEGOESM_NF_" not in (ROOT / rel).read_text(), "probe hooks must stay out of the model source"
    assert (tmp_path / tool.RECORDER_DEST).exists()


def test_recorder_names_the_first_bad_record_and_saves_its_column(tmp_path):
    rec = _load("nf_probe_recorder")
    clean = {"in_N_r": np.ones((5, 3)), "d_N_r": np.zeros((5, 3)), "in_q_s": -np.ones((5, 3))}
    bad = {k: v.copy() for k, v in clean.items()}
    bad["d_N_r"][3, 1] = np.nan
    rec.record("PHYS convection", clean)
    rec.record("PHYS microphysics", bad)
    rec.flush(str(tmp_path), 2, {"owned": np.ones(5, bool), "lat": np.arange(5.0)})
    txt = (tmp_path / "nf_replay_rank2.txt").read_text().splitlines()
    assert txt[0].startswith("rec 000 PHYS convection") and txt[0].endswith("non-finite: none")
    assert "in_q_s': '15 cells, min -1.00e+00'" in txt[1]
    assert "non-finite: {'d_N_r': 1}" in txt[2]
    assert "d_N_r in record 1 (PHYS microphysics); columns [3], levels of the first [1]" in txt[4]
    z = np.load(tmp_path / "nf_replay_rank2.npz")
    assert z["cols"].tolist() == [3]
    assert np.isnan(z["r001_d_N_r"][0, 1]) and z["r000_in_N_r"].shape == (1, 3)
    assert z["host_lat"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    rec.flush(str(tmp_path), 3, {"owned": np.ones(5, bool)})   # records were cleared
    assert (tmp_path / "nf_replay_rank3.txt").read_text().strip() == ""
