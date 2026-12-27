"""ICON AES graupel port (mo_aes_graupel graupel_run) vs the compiled oracle.

Fixtures: ``.physics-validator/icon_oracle/aes_muphys/banked/fixtures``
(inputs before / outputs after the oracle call, banked by job 11774351; every
graupel line executed, gcov; the branch arms the fixtures never take are listed
UNCOVERED in port/RULES.md).  The bitwise run is a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and
glibc exp / log / pow hooks, as the NWP port's (port/RULES.md).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "aes_muphys"
FIX = PV / "banked" / "fixtures"
META = json.loads((FIX / "meta.json").read_text())
GRAUPEL_CASES = [n for n in META if not n.startswith(("satad", "cloud_mig"))]


def test_constants_are_icons():
    """ICON's rv / cpd / tmelt are the repo's; rd / cpv / clw / ci are ICON's own."""
    c = ag.icon_aes_graupel_constants()
    assert (c["rv"], c["tmelt"]) == (constants.R_v, constants.T_freeze)
    assert c["rd"] == ag._ICON_RD and c["cvd"] == constants.c_pd - ag._ICON_RD
    assert c["clw"] == (ag._ICON_RCPL + 1.0) * constants.c_pd
    assert c["lvc"] == ag._ICON_ALV - (ag._ICON_CPV - c["clw"]) * constants.T_freeze


def test_icon_aes_graupel_oracle_bitwise():
    """All banked graupel_run fixtures, every OUT/INOUT array, bitwise."""
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm"],
                       capture_output=True, text=True, env=env, timeout=1800)
    line = f"RESULT port-vs-oracle (hard, libm=True): {len(GRAUPEL_CASES)} fixtures, ALL BITWISE"
    assert r.returncode == 0 and line in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
