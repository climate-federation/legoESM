"""Compare two coupled MPAS-ocean arms resumed from one checkpoint, one with
the depth-dependent tracer time step (``ocean_tracer_dt_level_ratio``) and
one without.

Per ocean level k, over wet cells weighted by area x layer thickness:
  slope_k   least-squares slope (through 0) of the ON temperature change
            against the OFF change; expected ~ r_k while the two states stay
            close (deep levels; the surface feels the atmosphere's noise);
  dH_k      heat change of each arm [J].
Global: heat change of each arm as W/m2 over the wet area, and the ON
change predicted from the OFF arm's per-level heat changes, sum_k r_k dH_k,off.

Usage:
  python tracer_dt_accel_smoke.py --config DECK --off DIR --on DIR \
      --day0 360 --day1 362
The deck builds the model (mesh, vertical coordinate, ratio profile); the
arms' coupled_day_NNNN.npz give T, eta, H_bathy, land mask.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
_K = "ocean3d_.{}.[<flat index 0>]"


def level_stats(T0, T_off, T_on, h0, area, wet, ratio, rho_cp):
    """Per-level slope of the ON change on the OFF change and heat changes."""
    w = area[:, None] * h0 * wet[:, None]
    d_off, d_on = T_off - T0, T_on - T0
    den = np.sum(w * d_off * d_off, axis=0)
    slope = np.where(den > 0, np.sum(w * d_on * d_off, axis=0) / np.where(den > 0, den, 1.0),
                     np.nan)
    dH_off = rho_cp * np.sum(w * d_off, axis=0)
    dH_on = rho_cp * np.sum(w * d_on, axis=0)
    return slope, dH_off, dH_on, float(np.sum(dH_off)), float(np.sum(dH_on)), \
        float(np.sum(np.asarray(ratio) * dH_off))


def _load(path):
    z = np.load(path)
    return {k: np.asarray(z[_K.format(k)]) for k in ("T", "eta", "H_bathy", "land_mask")}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--off", required=True)
    p.add_argument("--on", required=True)
    p.add_argument("--day0", type=int, required=True)
    p.add_argument("--day1", type=int, required=True)
    a = p.parse_args(argv)

    from legoesm import constants
    from legoesm.ocean.vertical import compute_layer_thickness
    spec = importlib.util.spec_from_file_location("_rc", REPO / "scripts/run/run_coupled.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    d = rc.main(["--config", a.config, "--output", str(Path(a.on) / "_probe_build"),
                 "--days", "1"], build_only=True)
    d.setup()                       # builds the ocean model the run steps
    m = d._ocean_model
    ratio = m._tracer_dt_ratio
    if ratio is None:
        raise SystemExit(f"{a.config} selects no tracer_dt_level_ratio")

    s0 = _load(Path(a.off) / f"coupled_day_{a.day0:04d}.npz")
    s0_on = _load(Path(a.on) / f"coupled_day_{a.day0:04d}.npz")
    if not all(np.array_equal(s0[k], s0_on[k]) for k in s0):
        raise SystemExit("the two arms do not start from the same state")
    off = _load(Path(a.off) / f"coupled_day_{a.day1:04d}.npz")
    on = _load(Path(a.on) / f"coupled_day_{a.day1:04d}.npz")
    h0 = np.asarray(compute_layer_thickness(
        s0["eta"], s0["H_bathy"], m.z_coord,
        min_water_column_m=m.config.min_water_column_m))
    area = np.asarray(m.mesh.areaCell)
    wet = (s0["land_mask"] > 0.5).astype(float)
    for arr in (s0["T"], off["T"], on["T"]):
        if not np.all(np.isfinite(arr)):
            raise SystemExit("non-finite ocean temperature")

    slope, dH_off, dH_on, tot_off, tot_on, pred_on = level_stats(
        s0["T"], off["T"], on["T"], h0, area, wet, ratio,
        constants.rho_ocean * constants.c_sw)
    to_wm2 = 1.0 / (float(np.sum(area * wet)) * (a.day1 - a.day0) * 86400.0)
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    print(f"# git {sha}  off={a.off}  on={a.on}  days {a.day0}->{a.day1}")
    print("k  r_k      slope     dH_off[W/m2]  dH_on[W/m2]")
    for k in range(len(ratio)):
        print(f"{k:2d} {ratio[k]:7.4f} {slope[k]:9.4f} {dH_off[k] * to_wm2:13.4e} "
              f"{dH_on[k] * to_wm2:12.4e}")
    out = dict(sha=sha, ratio=[float(r) for r in ratio], slope=slope.tolist(),
               dOHC_off_wm2=tot_off * to_wm2, dOHC_on_wm2=tot_on * to_wm2,
               dOHC_on_predicted_wm2=pred_on * to_wm2)
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main()
