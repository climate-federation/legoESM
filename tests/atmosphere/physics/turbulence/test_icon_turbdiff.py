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

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"


def test_pure_helpers_bitwise_vs_oracle():
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "compare_port.py"), str(PV / "banked"), "--libm"],
                       env=env, capture_output=True, text=True, timeout=600)
    result = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert result == ["RESULT pure: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


def test_pure_helpers_check_grads():
    import jax
    import jax.numpy as jnp
    from jax.test_util import check_grads

    from legoesm import constants
    from legoesm.atmosphere.physics.turbulence import icon_turbdiff as it

    jax.config.update("jax_enable_x64", True)
    t = jnp.array([210.0, constants.T_freeze, 305.0])
    p = jnp.array([2.0e4, 8.5e4, 1.02e5])
    check_grads(it.zpsat_w, (t,), order=2, modes=("fwd", "rev"))
    check_grads(it.zexner, (p,), order=2, modes=("fwd", "rev"))
    check_grads(it.zbnd_val, (t, t + 1.0, p * 1e-3, p * 2e-3), order=2, modes=("fwd", "rev"))
