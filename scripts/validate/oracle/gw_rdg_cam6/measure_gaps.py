"""Measure the RULE 5 KNOWN-DIFFERENCE gaps of ``ridge_beta_gwd`` vs the CAM6
oracle fixture and write them, per fixture column, to
``tests/atmosphere/oracle_fixtures/gw_rdg_cam6_default_gaps.json``.

One entry per smoothing field of ``RidgeBetaConfig`` (that field at its
default, every other field at CAM's hard limit) plus ``"all"`` (every field at
its default, the production setting) and ``"hard"`` (every field at CAM's
switch: the round-off floor each gap is read against).  Per column the max-norm absolute
difference ``max_k |ours - CAM|`` of du/dt [m/s^2], dv/dt [m/s^2], dT/dt [K/s]
and dq_v/dt [1/s].  Run with JAX_ENABLE_X64=1 (sbatch, not the login node):

    python scripts/validate/oracle/gw_rdg_cam6/measure_gaps.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.gravity_wave_drag.config import RidgeBetaConfig
from legoesm.atmosphere.physics.gravity_wave_drag.ridge_beta import ridge_beta_gwd

REPO = Path(__file__).resolve().parents[4]
FIXTURE = REPO / "tests/atmosphere/oracle_fixtures/gw_rdg_cam6.npz"
OUT = REPO / "tests/atmosphere/oracle_fixtures/gw_rdg_cam6_default_gaps.json"
# smoothing field -> its CAM hard-switch value
SMOOTHING = {"height_width_m": 0.0, "wind_width_ms": 0.0, "m2_width": 0.0,
             "froude_width": 0.0, "phase_width_rad": 0.0,
             "softmin_sharpness": math.inf, "taumin_ramp_width_pa": 0.0}
OUTPUTS = (("du_dt", "oracle_utgw"), ("dv_dt", "oracle_vtgw"),
           ("dT_dt", "oracle_ttgw"), ("dq_v_dt", "oracle_qtgw1"))


def hard_config():
    return RidgeBetaConfig()._replace(**SMOOTHING)


def run(f, cfg):
    j = {k: jnp.asarray(f[k]) for k in ("u", "v", "T", "p_full", "p_half", "z_full",
                                        "z_half", "rho", "lat", "q", "ridge")}
    return ridge_beta_gwd(
        j["u"], j["v"], j["T"], j["p_full"], j["p_half"], j["z_full"], j["z_half"],
        j["rho"], j["lat"], float(f["dt"]), cfg, ridge=j["ridge"],
        tracers={"q_v": j["q"]}, return_stress=True)


def column_gaps(f, cfg):
    out, _ = run(f, cfg)
    got = {"du_dt": out.du_dt, "dv_dt": out.dv_dt, "dT_dt": out.dT_dt,
           "dq_v_dt": out.dq_dt["q_v"]}
    return {k: np.abs(np.asarray(got[k]) - f[o]).max(axis=-1).tolist()
            for k, o in OUTPUTS}


def configs():
    d = RidgeBetaConfig()
    cfgs = {name: hard_config()._replace(**{name: getattr(d, name)}) for name in SMOOTHING}
    cfgs["all"] = d
    cfgs["hard"] = hard_config()
    return cfgs


def main():
    if not jax.config.jax_enable_x64:
        raise SystemExit("run with JAX_ENABLE_X64=1")
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("run via sbatch; never compute on the login node")
    f = dict(np.load(FIXTURE))
    gaps = {name: column_gaps(f, cfg) for name, cfg in configs().items()}
    gaps["_meta"] = {
        "defaults": {k: (None if math.isinf(v) else v)
                     for k, v in RidgeBetaConfig()._asdict().items() if k in SMOOTHING},
        "metric": "per column max_k |ours - CAM6 oracle| (absolute)",
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip(),
        "slurm_job": os.environ["SLURM_JOB_ID"],
    }
    OUT.write_text(json.dumps(gaps, indent=1) + "\n")
    for name in SMOOTHING:
        print(f"{name:22s} max du gap {max(gaps[name]['du_dt']):.3e} "
              f"max dT gap {max(gaps[name]['dT_dt']):.3e} "
              f"cols>1e-12 {sum(x > 1e-12 for x in gaps[name]['du_dt'])}")
    print("all", max(gaps["all"]["du_dt"]), max(gaps["all"]["dT_dt"]))
    print("GAPS_OK", OUT)


if __name__ == "__main__":
    main()
