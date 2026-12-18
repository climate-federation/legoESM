"""Default-config outputs of Morrison (sam flavour, the gSAM column fixture) and
Seifert-Beheng (gSAM SB fixture, every group) for a before/after comparison of the
shared saturation adjustment, x64.  Measures and prints; asserts nothing.

    python scheme_delta_probe.py dump OUT.npz      # with the tree under test on PYTHONPATH
    python scheme_delta_probe.py diff A.npz B.npz  # max |B - A| per scheme and field

Inputs come from the tests' own builders (tests/atmosphere/microphysics/unit/
test_gsam_satadj_liquid_oracle.py::_columns and test_gsam_sb_liquid_oracle.py::_inputs,
hard=False), imported from the tree given by TESTS_ROOT (default: this file's repo).
"""
import os
import sys
from pathlib import Path

import numpy as np

if sys.argv[1] == "diff":
    a, b = dict(np.load(sys.argv[2])), dict(np.load(sys.argv[3]))
    for k in sorted(a):
        d = np.abs(b[k] - a[k])
        print(f"{k:28s} max|delta| {d.max():.4e}  (max|value| {np.abs(a[k]).max():.4e})")
    sys.exit(0)

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

ROOT = Path(os.environ.get("TESTS_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "tests/atmosphere/microphysics/unit"))
import test_gsam_satadj_liquid_oracle as tm  # noqa: E402
import test_gsam_sb_liquid_oracle as tsb  # noqa: E402
from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics  # noqa: E402
from legoesm.atmosphere.physics.microphysics.seifert_beheng import (  # noqa: E402
    seifert_beheng_microphysics)

res = {}
T, q_v, hyd, pf, ph, rho, dz, dt = tm._columns(tm._fx())
out = morrison_microphysics(T, q_v, hyd, pf, ph, rho, dz, dt, tm._sam())
res["morrison_sam/T"] = np.asarray(T + dt * out.dT_dt)
res["morrison_sam/q_v"] = np.asarray(q_v + dt * out.dq_v_dt)
res["morrison_sam/q_c"] = np.asarray(hyd.q_c + dt * out.dq_c_dt)
fx = tsb._fx()
for g in tsb.GROUPS:
    T, q_v, hyd, pf, ph, rho, dz, dt, cfg = tsb._inputs(fx, g, hard=False)
    out = seifert_beheng_microphysics(T, q_v, hyd, pf, ph, rho, dz, dt, cfg)
    res[f"sb_{g}/T"] = np.asarray(T + dt * out.dT_dt)
    res[f"sb_{g}/q_v"] = np.asarray(q_v + dt * out.dq_v_dt)
    res[f"sb_{g}/q_c"] = np.asarray(hyd.q_c + dt * out.dq_c_dt)
np.savez(sys.argv[2], **res)
print("wrote", sys.argv[2], len(res), "arrays")
