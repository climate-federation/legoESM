"""ICON 2-moment Seifert-Beheng warm-chain port vs the compiled ICON oracle (gfortran -O0).

Fixtures: ``.physics-validator/icon_oracle/sb2m/banked/fixtures`` (inputs before / outputs
after the oracle calls; see ``banked/MANIFEST.txt``).  Bitwise needs glibc ``exp`` / ``log``
/ ``pow`` / ``tanh`` and no FMA contraction, so that comparison runs in a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``.
"""
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "sb2m"
FIX = PV / "banked" / "fixtures"


def test_icon_2mom_warm_oracle_bitwise():
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm"],
                       env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0 and "ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]


def _fixture_state(**over):
    z = np.load(FIX / "mcrph_dt30.npz")
    s = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    s.update(over)
    return s


@pytest.mark.parametrize("over", ["cold", "ice"])
def test_outside_stage1_domain_raises(over):
    s = _fixture_state()
    if over == "cold":
        s["tk"] = s["tk"].copy()
        s["tk"][0, -1] = m.constants.T_freeze
    else:
        s["qs"] = np.full_like(s["qv"], 1e-6)
    with pytest.raises(Exception, match="stage-1 warm chain"):
        jax.block_until_ready(m.icon_2mom_warm(s, m.icon_2mom_constants(), 30.0))
