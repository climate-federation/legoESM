"""KNOWN DIFFERENCE of microphysics="icon_aes_graupel" vs ICON's cloud_mig.

ICON (banked compiled-oracle outputs, ``cloud_mig_*`` fixtures): AES
``saturation_adjustment`` -> ``graupel_run`` -> ``saturation_adjustment``,
tendencies (mo_cloud_mig.f90:108-235).  Port: the scheme call
``icon_aes_graupel_microphysics`` (repo ``saturation_adjustment_gsam``, user
2026-12-15).  Same inputs, dt, cia 1, all columns and levels.

Arms: hard (graupel ICON_AES_GRAUPEL_HARD_LIMIT, gsam (inf, inf, 0)); default
(IconAesGraupelConfig(), the production setting); satad (the first adjustment
alone, gsam hard vs ICON's, ``satad_base``).

Gap per output = max |port - icon| / max |icon| over the fixture; also
max |dT| [K] after one step (tend_ta * dt).  Default XLA path, x64.

    python sequence_gap.py FIXTURE_DIR [--json OUT]
"""
import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam  # noqa: E402
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState  # noqa: E402

HERE = Path(__file__).resolve().parent
GSAM_HARD = dict(gsam_satadj_excess_sharpness=math.inf, gsam_satadj_qc_floor_sharpness=math.inf,
                 gsam_satadj_p_min_width_pa=0.0)
PAIRS = (("dT_dt", "tend_ta"), ("dq_v_dt", "tend_qv"), ("dq_c_dt", "tend_qc"), ("dq_i_dt", "tend_qi"),
         ("dq_r_dt", "tend_qr"), ("dq_s_dt", "tend_qs"), ("dq_g_dt", "tend_qg"))


def rel(p, i):
    p, i = np.asarray(p), np.asarray(i)
    if not (np.isfinite(p).all() and np.isfinite(i).all()):
        raise FloatingPointError("non-finite port or icon output")
    return float(np.abs(p - i).max() / max(float(np.abs(i).max()), 1e-300))


def scheme(z, dt, cfg):
    g = {k: jnp.asarray(z[f"in_{k}"]) for k in ("dz", "rho", "pf", "ta", "qv", "qc", "qi", "qr", "qs", "qg")}
    zero = jnp.zeros_like(g["ta"])
    h = HydrometeorState(q_c=g["qc"], q_r=g["qr"], q_i=g["qi"], q_s=g["qs"], q_g=g["qg"],
                         **{f: zero for f in HydrometeorState._fields if f not in ("q_c", "q_r", "q_i", "q_s", "q_g")})
    return ag.icon_aes_graupel_microphysics(g["ta"], g["qv"], h, g["pf"], None, g["rho"], g["dz"], dt, cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--json")
    a = ap.parse_args()
    fdir = Path(a.fixture_dir)
    meta = json.loads((fdir / "meta.json").read_text())
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__}", flush=True)
    cfgs = {"hard": ag.IconAesGraupelConfig(**GSAM_HARD)._replace(**ag.ICON_AES_GRAUPEL_HARD_LIMIT),
            "default": ag.IconAesGraupelConfig()}
    report = {}
    for name, m in meta.items():
        if not name.startswith("cloud_mig"):
            continue
        z, dt = np.load(fdir / f"{name}.npz"), float(m["pdtime"])
        report[name] = {}
        for arm, cfg in cfgs.items():
            o = scheme(z, dt, cfg)
            r = {pk: rel(getattr(o, pk), z[f"out_{ik}"]) for pk, ik in PAIRS}
            icon_pr = z["out_pr_rain"] + z["out_pr_ice"] + z["out_pr_snow"] + z["out_pr_grpl"]
            r["precipitation"] = rel(o.precipitation, icon_pr)
            r["max_abs_dT_K"] = float(np.abs(np.asarray(o.dT_dt) - z["out_tend_ta"]).max() * dt)
            report[name][arm] = r
            worst = max((k for k in r if k != "max_abs_dT_K"), key=r.get)
            print(f"RESULT seq {name} {arm}: worst {worst} {r[worst]:.3e}  dT {r['dT_dt']:.2e}  "
                  f"qv {r['dq_v_dt']:.2e}  qc {r['dq_c_dt']:.2e}  precip {r['precipitation']:.2e}  "
                  f"max|dT| {r['max_abs_dT_K']:.3e} K", flush=True)
    z = np.load(fdir / "satad_base.npz")
    t, qv, qc = saturation_adjustment_gsam(
        jnp.asarray(z["in_te"]), jnp.asarray(z["in_qve"]), jnp.asarray(z["in_qce"]),
        jnp.asarray(np.load(fdir / "base.npz")["in_p"]), excess_sharpness=math.inf, qc_floor_sharpness=math.inf,
        p_min_width_pa=0.0)
    r = {"t": rel(t, z["out_te"]), "qv": rel(qv, z["out_qve"]), "qc": rel(qc, z["out_qce"]),
         "max_abs_dT_K": float(np.abs(np.asarray(t) - z["out_te"]).max())}
    report["satad_base"] = r
    print(f"RESULT satad_base gsam-hard vs ICON satad: t {r['t']:.2e} qv {r['qv']:.2e} qc {r['qc']:.2e} "
          f"max|dT| {r['max_abs_dT_K']:.3e} K", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
