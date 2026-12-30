"""CAM6 MG2 mode without a snow number freezes droplets AFTER sedimentation (#3416).

micro_mg2_0.F90 sediments ``qi + qitend*dt`` (:2206-2209) and freezes cloud water
at -40 C only afterwards (:2650-2672), so a step's homogeneously frozen droplets
do not fall in that step.  Turning the freezing on must therefore change nothing
that falls: only cloud water into cloud ice, in place, with its latent heat.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import numpy as np

from legoesm import constants

jax.config.update("jax_enable_x64", True)

GEN = (Path(__file__).resolve().parents[4]
       / "scripts/validate/oracle/morrison_mg2_warm_rain/make_switch_off_golden.py")


def test_homogeneous_freezing_does_not_fall_in_its_own_step():
    spec = importlib.util.spec_from_file_location("make_switch_off_golden", GEN)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    sets, dt = gen.column_sets()
    cfg = gen.CONFIGS["kk2000_cam6_incloud"]
    on, off = (gen.run(dict(cfg, do_homogeneous_freezing=flag), sets["frozen"], dt)
               for flag in (True, False))

    for name in ("precipitation", "precip_frozen", "dq_v_dt", "dq_r_dt", "dq_s_dt"):
        np.testing.assert_array_equal(np.asarray(getattr(on, name)),
                                      np.asarray(getattr(off, name)), err_msg=name)
    frozen = np.asarray(on.dq_i_dt - off.dq_i_dt) * dt
    assert frozen.max() > 1.0e-4, "no droplet froze: the check is vacuous"
    # water: what the cloud lost the ice gained; energy: its latent heat of fusion
    np.testing.assert_allclose(np.asarray(off.dq_c_dt - on.dq_c_dt) * dt, frozen,
                               rtol=0.0, atol=1.0e-15)
    np.testing.assert_allclose(
        np.asarray(on.dT_dt - off.dT_dt) * dt, constants.L_f / constants.c_pd * frozen,
        rtol=0.0, atol=1.0e-11)
