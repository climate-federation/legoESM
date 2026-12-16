"""ICON turbtran port (icon_turb_transfer) vs the compiled ICON oracle (gfortran 10.2 -O0)
on the six banked turbtran calls in ``.physics-validator/icon_oracle/turbdiff/banked``.
Bitwise needs glibc exp/log/pow and no FMA contraction or quotient reassociation, so the
comparison runs in a subprocess (``compare_port.py --libm --routine turbtran``) with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as tu

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"

# Selectors the port fixes at ICON's load_turbdiff_config defaults (vote V22).
FIXED = {"icldm_tran": 2, "ilow_def_cond": 2, "imode_charpar": 2, "imode_lamdiff": 1,
         "imode_suradap": 0, "imode_tkemini": 1, "imode_tran": 0, "imode_trancnf": 2,
         "imode_vel_min": 2, "it_end": 1, "itype_2m_diag": 1, "itype_sher": 0, "itype_wcld": 2,
         "imode_stadlim": 2, "imode_stbcalc": 1, "imode_nsf_wind": 1, "rsur_sher": 0.0,
         "rlam_mom": 0.0, "ditsmot": 0.0, "a_stab": 0.0, "lcpfluc": 0.0, "lexpcor": 0.0,
         "ltmpcor": 0.0, "lfreeslip": 0.0}


def _compare(*extra):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "compare_port.py"), str(PV / "banked"), "--libm",
                        "--routine", "turbtran", *extra],
                       env=env, capture_output=True, text=True, timeout=1200)
    return r, [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]


def test_turbtran_bitwise_vs_oracle():
    r, result = _compare()
    assert result == ["RESULT turbtran: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


@pytest.mark.parametrize("mutant", ["akt", "rim"])
def test_wrong_turbtran_is_caught(mutant):
    r, result = _compare("--mutant", mutant)
    want = "RESULT turbtran: DIFFER ['00_turbtran.npz:"
    assert len(result) == 1 and result[0].startswith(want), \
        r.stdout + r.stderr
    assert r.returncode == 10


def test_config_defaults_equal_oracle():
    turb = json.loads((PV / "banked" / "calls" / "calls.json").read_text())["cfg"]["turb"]
    cfg = tu.IconTurbConfig()
    assert {k: turb[k] for k in cfg._fields} == cfg._asdict()
    assert {k: turb[k] for k in FIXED} == FIXED
