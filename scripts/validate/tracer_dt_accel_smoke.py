"""Compare two coupled MPAS-ocean arms resumed from one checkpoint, one with
the depth-dependent tracer time step (``ocean_tracer_dt_level_ratio``) and
one without.

Per ocean level k, over wet cells weighted by area x layer thickness:
  slope_k   least-squares slope (through 0) of the ON temperature change
            against the OFF change; expected ~ r_k while the two states stay
            close (deep levels; the surface feels the atmosphere's noise);
  dH_k      heat change of each arm [J].
Global: heat change of each arm as W/m2 over the wet area.  The surface
levels are not accelerated, so both arms take nearly the same surface flux and
dOHC_on - dOHC_off estimates the heat the acceleration creates.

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
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
_K = "ocean3d_.{}.[<flat index 0>]"


def level_stats(T0, T_off, T_on, h0, h_off, h_on, area, wet, rho_cp):
    """Per-level slope of the ON change on the OFF change (weights area*h0)
    and heat-content changes rho_cp * sum(area * (h1*T1 - h0*T0))."""
    a = area[:, None] * wet[:, None]
    w = a * h0
    d_off, d_on = T_off - T0, T_on - T0
    den = np.sum(w * d_off * d_off, axis=0)
    slope = np.where(den > 0, np.sum(w * d_on * d_off, axis=0) / np.where(den > 0, den, 1.0),
                     np.nan)
    dH_off = rho_cp * np.sum(a * (h_off * T_off - h0 * T0), axis=0)
    dH_on = rho_cp * np.sum(a * (h_on * T_on - h0 * T0), axis=0)
    return slope, dH_off, dH_on, float(np.sum(dH_off)), float(np.sum(dH_on))


def max_vertical_courant(w, h, wet, dt_level):
    """Per interior face k (above level k): max over wet cells of
    |w| * dt_level[k] / min(h[k-1], h[k]); faces next to an empty layer skipped.
    An estimate from one saved state: min(h) bounds the TVD limiter's donor
    thickness from below, but the steps between saved states are not seen."""
    hmin = np.minimum(h[:, :-1], h[:, 1:])
    ok = (hmin > 0) & (wet[:, None] > 0.5)
    c = np.abs(w[:, 1:-1]) * np.asarray(dt_level)[1:] / np.where(ok, hmin, 1.0)
    return np.max(np.where(ok, c, 0.0), axis=0)


def _load(path):
    z = np.load(path)
    out = {k: np.asarray(z[_K.format(k)]) for k in ("T", "eta", "H_bathy", "land_mask", "w")}
    out["atm_step"] = int(z["_atm_step"])
    return out


def _same_file_arrays(p1, p2):
    a, b = np.load(p1), np.load(p2)
    return sorted(a.files) == sorted(b.files) and all(
        a[k].dtype == b[k].dtype and a[k].tobytes() == b[k].tobytes() for k in a.files)


def _flat(d, p=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(_flat(v, f"{p}.{k}" if p else str(k)))
        return out
    return {p: d}


def config_diff(m_off, m_on, off_dir, on_dir):
    """Resolved-config keys (config + built physics) that differ between the
    arms, ignoring the ratio itself and output-path fields that differ only by
    the arm's own directory."""
    f_off = _flat({k: m_off["config"][k] for k in ("resolved_config", "resolved_physics")})
    f_on = _flat({k: m_on["config"][k] for k in ("resolved_config", "resolved_physics")})
    bad = []
    for k in sorted(set(f_off) | set(f_on)):
        a, b = f_off.get(k), f_on.get(k)
        if "tracer_dt_level_ratio" in k or a == b:
            continue
        if "output" in k.rsplit(".", 1)[-1] and isinstance(a, str) and isinstance(b, str) \
                and a.replace(str(off_dir), "<ARM>") == b.replace(str(on_dir), "<ARM>"):
            continue
        bad.append(k)
    return bad


def _manifest(arm):
    return json.loads((Path(arm) / "coupled" / "run_manifest.json").read_text())


def _built_ratio(m):
    r = m["config"]["resolved_physics"]["ocean"]["tracer_dt_level_ratio"]
    return None if r is None else np.asarray(r, dtype=float)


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
    d = rc.main(["--config", a.config, "--output", tempfile.mkdtemp(prefix="accel_probe_"),
                 "--days", "1"], build_only=True)
    d.setup()                       # builds the ocean model the run steps
    m = d._ocean_model
    ratio = m._tracer_dt_ratio
    if ratio is None or d._ocean_step.__self__ is not m:
        raise SystemExit(f"{a.config}: the stepped ocean model carries no ratio")
    m_on, m_off = _manifest(a.on), _manifest(a.off)
    r_on, r_off = _built_ratio(m_on), _built_ratio(m_off)
    if r_on is None or not np.array_equal(r_on, ratio):
        raise SystemExit(f"ON arm built {r_on}, the deck builds {ratio}")
    if r_off is not None and not np.all(r_off == 1.0):
        raise SystemExit(f"OFF arm built {r_off}")
    sha_on, sha_off = m_on["legoESM"]["commit"], m_off["legoESM"]["commit"]
    if sha_on != sha_off:
        raise SystemExit(f"arms ran different code: off {sha_off}, on {sha_on}")
    for mm in (m_on, m_off):
        rep = mm["reproducibility"]
        if rep.get("git_dirty") is not False or rep.get("patches"):
            raise SystemExit(f"an arm ran a dirty or patched tree: {rep}")
    rc_on = m_on["config"]["resolved_config"]["coupled"]
    for k in ("ocean_dt_s", "ocean_nlev", "ocean_H_max_m"):
        if getattr(d.coupled_cfg, k) != rc_on[k]:
            raise SystemExit(f"probe build {k}={getattr(d.coupled_cfg, k)}, arms ran {rc_on[k]}")
    bad = config_diff(m_off, m_on, a.off, a.on)
    if bad:
        raise SystemExit(f"arms differ beyond the ratio: {bad}")
    f0 = f"coupled_day_{a.day0:04d}.npz"
    for f in (f0, f"checkpoint_day_{a.day0:04d}.npz"):
        if not _same_file_arrays(Path(a.off) / f, Path(a.on) / f):
            raise SystemExit(f"the two arms do not start from the same {f}")

    s0 = _load(Path(a.off) / f0)
    for k in ("H_bathy", "land_mask"):      # the probe's geometry is the arms'
        if not np.array_equal(np.asarray(getattr(d._ocean_state, k).data), s0[k]):
            raise SystemExit(f"probe build {k} differs from the arms' checkpoint")
    off = _load(Path(a.off) / f"coupled_day_{a.day1:04d}.npz")
    on = _load(Path(a.on) / f"coupled_day_{a.day1:04d}.npz")
    def thick(s):
        return np.asarray(compute_layer_thickness(
            s["eta"], s["H_bathy"], m.z_coord,
            min_water_column_m=m.config.min_water_column_m))
    h0 = thick(s0)
    area = np.asarray(m.mesh.areaCell)
    wet = (s0["land_mask"] > 0.5).astype(float)
    for arr in (s0["T"], off["T"], on["T"]):
        if not np.all(np.isfinite(arr)):
            raise SystemExit("non-finite ocean temperature")

    slope, dH_off, dH_on, tot_off, tot_on = level_stats(
        s0["T"], off["T"], on["T"], h0, thick(off), thick(on), area, wet,
        constants.rho_ocean * constants.c_sw)
    # elapsed time from the arms' own atmosphere checkpoints (saved day), each
    # bound to its coupled snapshot by the saved step
    days = {}
    for arm, snap in ((a.off, off), (a.on, on)):
        for day, st in ((a.day0, s0), (a.day1, snap)):
            z = np.load(Path(arm) / f"checkpoint_day_{day:04d}.npz")
            if int(z["step"]) != st["atm_step"]:
                raise SystemExit(f"{arm} day {day}: checkpoint step {int(z['step'])} "
                                 f"!= coupled snapshot step {st['atm_step']}")
            days[arm, day] = float(z["day"])
    if days[a.off, a.day1] != days[a.on, a.day1]:
        raise SystemExit("the arms' end states are at different times")
    elapsed_s = (days[a.on, a.day1] - days[a.on, a.day0]) * 86400.0
    to_wm2 = 1.0 / (float(np.sum(area * wet)) * elapsed_s)
    dt_level = d.coupled_cfg.ocean_dt_s * np.asarray(ratio)
    vcfl = np.maximum(max_vertical_courant(s0["w"], h0, wet, dt_level),
                      max_vertical_courant(on["w"], thick(on), wet, dt_level))
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    print(f"# arms ran {sha_on}; probe {sha}  off={a.off}  on={a.on}  "
          f"days {a.day0}->{a.day1} ({elapsed_s / 86400.0:.4f} d elapsed)")
    print("k  r_k      slope     dH_off[W/m2]  dH_on[W/m2]  "
          "maxCourant_top_face(saved states, min h)")
    for k in range(len(ratio)):
        c = f"{vcfl[k - 1]:.3e}" if k else "-"
        print(f"{k:2d} {ratio[k]:7.4f} {slope[k]:9.4f} {dH_off[k] * to_wm2:13.4e} "
              f"{dH_on[k] * to_wm2:12.4e}  {c}")
    out = dict(arms_sha=sha_on, probe_sha=sha, ratio=[float(r) for r in ratio],
               slope=slope.tolist(),
               dOHC_off_wm2=tot_off * to_wm2, dOHC_on_wm2=tot_on * to_wm2,
               max_vertical_courant_saved_states_min_h=vcfl.tolist())
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main()
