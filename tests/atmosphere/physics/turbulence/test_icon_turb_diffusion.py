"""ICON turbdiff port (icon_turb_diffusion) vs the compiled ICON oracle (gfortran 10.2 -O0)
on the six banked turbdiff calls in ``.physics-validator/icon_oracle/turbdiff/banked``
(subprocess ``compare_port.py --libm --routine turbdiff``, as test_icon_turb_transfer)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from legoesm.atmosphere.physics.turbulence import icon_turb_diffusion as td
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as tu

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"


def _compare(*extra, bank=PV / "banked"):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "compare_port.py"), str(bank), "--libm",
                        "--routine", "turbdiff", *extra],
                       env=env, capture_output=True, text=True, timeout=1200)
    return r, [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]


def test_turbdiff_bitwise_vs_oracle():
    r, result = _compare()
    assert result == ["RESULT turbdiff: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


def test_wrong_turbdiff_is_caught():
    r, result = _compare("--mutant", "c_diff")
    assert len(result) == 1 and result[0].startswith("RESULT turbdiff: DIFFER"), \
        r.stdout + r.stderr
    assert r.returncode == 10


def test_mismatched_bank_cfg_is_refused(tmp_path):
    shutil.copytree(PV / "banked" / "calls", tmp_path / "calls")
    j = json.loads((tmp_path / "calls" / "calls.json").read_text())
    j["cfg"]["turb"]["c_diff"] = 0.3
    (tmp_path / "calls" / "calls.json").write_text(json.dumps(j))
    r, result = _compare(bank=tmp_path)
    assert len(result) == 1 and result[0].startswith("RESULT turbdiff: INVALID"), \
        r.stdout + r.stderr
    assert r.returncode == 11


@pytest.mark.parametrize("field,value", [("imode_tkediff", 1), ("ltkecon", True),
                                         ("frcsmot", 0.1), ("c_diff", 0.0)])
def test_unported_path_raises(field, value):
    with pytest.raises(ValueError, match="turbdiff port covers only"):
        td.check_path(tu.IconTurbConfig()._replace(**{field: value}))
