"""ICON COSMO turbulence port (stage 2a: turb_utilities' public pure helpers) vs the
compiled ICON oracle (gfortran 10.2 -O0), banked in
``.physics-validator/icon_oracle/turbdiff/banked``.  Bitwise needs glibc ``exp``/``log``
and no FMA contraction or quotient reassociation, so the comparison runs in a subprocess
with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and the
module's ``_exp``/``_log`` hooks swapped for glibc's (``compare_port.py --libm``).
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"


def _compare(*extra):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    cmd = [sys.executable, str(PV / "compare_port.py"), str(PV / "banked"), "--libm", *extra]
    r = subprocess.run(cmd,
                       env=env, capture_output=True, text=True, timeout=600)
    return r, [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]


def test_pure_helpers_bitwise_vs_oracle():
    r, result = _compare()
    assert result == ["RESULT pure: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


@pytest.mark.parametrize("mutant, differs", [("c4les", "zpsat_w"), ("zbnd_cross", "zbnd_val")])
def test_wrong_port_is_caught(mutant, differs):
    r, result = _compare("--mutant", mutant)
    assert result == [f"RESULT pure: DIFFER ['{differs}']"], r.stdout + r.stderr
    assert r.returncode == 10


def test_pure_helpers_exact_anchors():
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it

    from legoesm import constants

    jax.config.update("jax_enable_x64", True)
    assert float(it.zexner(jnp.array(constants.p0ref_icon))) == 1.0
    assert float(it.zpsat_w(jnp.array(constants.T_freeze))) == it._B1


def test_pure_helpers_check_grads():
    import jax
    import jax.numpy as jnp
    from jax.test_util import check_grads
    from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it

    from legoesm import constants

    jax.config.update("jax_enable_x64", True)
    t = jnp.array([210.0, constants.T_freeze, 305.0])
    p = jnp.array([2.0e4, 8.5e4, 1.02e5])
    check_grads(it.zpsat_w, (t,), order=2, modes=("fwd", "rev"))
    check_grads(it.zexner, (p,), order=2, modes=("fwd", "rev"))
    check_grads(it.zbnd_val, (t, t + 1.0, p * 1e-3, p * 2e-3), order=2, modes=("fwd", "rev"))
