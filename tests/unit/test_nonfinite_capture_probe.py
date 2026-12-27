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


def test_installer_refuses_the_checkout_it_lives_in():
    with pytest.raises(SystemExit, match="throw-away"):
        _load("apply_stage_probe").apply(ROOT)
    assert "LEGOESM_NF_" not in (ROOT / "packages/core/legoesm/parallel/voronoi_mpi.py").read_text()


def test_recorder_names_the_first_bad_record_in_model_order_and_saves_owned_columns(tmp_path):
    rec = _load("nf_probe_recorder")
    clean = {"in_N_r": np.ones((5, 3)), "d_N_r": np.zeros((5, 3)), "in_q_s": -np.ones((5, 3))}
    bad = {k: v.copy() for k, v in clean.items()}
    bad["d_N_r"][0, 2] = np.nan            # a halo column fails in the physics ...
    bad["d_N_r"][3, 1] = np.nan            # ... and an owned one
    late = {"N_r": np.ones((5, 3)), "p_s": np.ones(5)}
    late["N_r"][4, 0] = np.inf             # a later failure in another owned column is saved too
    dyn = {"N_r": np.ones((5, 3)), "p_s": np.ones(5)}
    dyn["p_s"][1] = np.nan                 # the dynamics broke surface pressure first (a 1-D array)
    rec.record("PHYS convection", clean)   # callbacks arrive physics first, stages after
    rec.record("PHYS microphysics", bad)
    rec.record("STAGE 1_postdyn", dyn)
    rec.record("STAGE 4_out", late)
    owned = np.array([False, True, True, True, True])
    rec.flush(str(tmp_path), 2, {"owned": owned, "lat": np.arange(5.0)})
    txt = (tmp_path / "nf_replay_rank2.txt").read_text()
    lines = txt.splitlines()
    assert lines[0].startswith("rec 000 STAGE 1_postdyn") and "non-finite: {'p_s': 1}" in lines[0]
    assert "first non-finite array in model order: p_s in record 0 (STAGE 1_postdyn)" in txt
    assert txt.count("first non-finite array") == 1
    assert "in_q_s': '15 cells, min -1.00e+00'" in txt and "non-finite: {'d_N_r': 2}" in txt
    z = np.load(tmp_path / "nf_replay_rank2.npz")
    assert z["cols"].tolist() == [1, 3, 4, 0]          # owned first, union over records
    assert z["tags"].tolist()[:2] == ["STAGE 1_postdyn", "PHYS convection"]
    assert np.isnan(z["r002_d_N_r"][1, 1]) and np.isinf(z["r003_N_r"][2, 0])
    assert z["host_lat"].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    rec.flush(str(tmp_path), 3, {"owned": np.ones(5, bool)})   # records were cleared
