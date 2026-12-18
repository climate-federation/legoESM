"""KNOWN DIFFERENCE of microphysics="icon_graupel" vs ICON's driver sequence.

ICON (compiled oracle, ``liboracle.so``): ``satad_v_3D`` (maxiter 10, tol 1e-3,
tune_supsat_limfac 0, as mo_nh_interface_nwp / mo_nwp_gscp_interface pass) ->
``graupel_run`` -> ``satad_v_3D``.  Port: the repo
``saturation_adjustment_gsam`` (user 2026-12-15) -> ``icon_graupel`` ->
``saturation_adjustment_gsam``.  Same fixture inputs, options and index ranges
on both sides (satad over graupel's ivstart..ivend, kstart..ke, as ICON passes
i_startidx..i_endidx, kstart_moist..nlev); the fixture's qnc / zninc are used
on both sides, so only the adjustment differs.

Arms (graupel widths / gsam fields):
  hard     graupel ICON_GRAUPEL_HARD_LIMIT, gsam (inf, inf, 0)
  default  IconGraupelConfig() widths and gsam fields (the production setting)
  satad    the first adjustment alone, gsam hard vs ICON satad

Gap per output array = max |port - icon| / max |icon| over the fixture; also
the max |dT| [K] and max |dqc| [kg/kg].  Default XLA path, x64.

--driver-input NC adds case ``real_driver``: ICON's driver input file with the
arguments the NWP driver passes (qnc = cloud_num 200e6, ithermo_water 0, zninc
= Cooper on each side's own post-adjustment T), i.e. the scheme as wired vs
ICON.  There ``hard`` runs l_cv = 1 on both sides (isolates the adjustment);
``default`` runs the scheme's defaults (l_cv = 0) against ICON's l_cv = 1.
NOT measured: ICON rediagnoses pressure after satad #1 and passes it to graupel
(mo_nh_interface_nwp.f90:710-726); both sides here pass the input pfull.  The
input's 30 s step and kstart = 1 are kept (no kstart_moist > 1 case).
The synthetic fixtures hold unphysical cells (e.g. T 197 K, qv 2.3e-2) that
ICON's satad heats by ~73 K; their gaps measure that regime, not the wiring.

    python sequence_gap.py FIXTURE_DIR LIBORACLE [--driver-input NC] [--json OUT]
"""
import argparse
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import oracle as orc  # noqa: E402
from smooth_gaps import cases, run  # noqa: E402

STATE = ("t", "qv", "qc", "qi", "qr", "qs", "qg")
FLUX = ("prr_gsp", "prs_gsp", "pri_gsp", "prg_gsp")
SATAD = dict(maxiter=10, tol=1.0e-3, supsat_limfac=0.0)   # mo_nwp_gscp_interface.f90:1024-1025
GSAM_HARD = dict(excess_sharpness=math.inf, qc_floor_sharpness=math.inf, p_min_width_pa=0.0)
_C = ig.IconGraupelConfig()
GSAM_DEFAULT = dict(excess_sharpness=_C.gsam_satadj_excess_sharpness,
                    qc_floor_sharpness=_C.gsam_satadj_qc_floor_sharpness,
                    p_min_width_pa=_C.gsam_satadj_p_min_width_pa)


def icon_satad(o, a, opts):
    w = np.zeros((a["t"].shape[0], a["t"].shape[1] + 1))
    r = o.satad(a["t"], a["qv"], a["qc"], a["rho"], w, ilo=opts["ivstart"], iup=opts["ivend"],
                klo=opts["kstart"], kup=a["t"].shape[1], **SATAD)
    return dict(a, t=r["te"], qv=r["qve"], qc=r["qce"])


def port_satad(a, opts, gsam):
    t, qv, qc = (np.asarray(x) for x in saturation_adjustment_gsam(
        jnp.asarray(a["t"]), jnp.asarray(a["qv"]), jnp.asarray(a["qc"]), jnp.asarray(a["p"]), **gsam))
    m = np.zeros(a["t"].shape, bool)
    m[opts["ivstart"] - 1:opts["ivend"], opts["kstart"] - 1:] = True   # satad's index range only
    return dict(a, t=np.where(m, t, a["t"]), qv=np.where(m, qv, a["qv"]), qc=np.where(m, qc, a["qc"]))


def cooper(a):
    return dict(a, zninc=ig._COOPER_A * np.exp(ig._COOPER_B * (constants.T_freeze - a["t"])))


def icon_sequence(o, arrays, init, opts, coop=False):
    o.init(**init)
    a = icon_satad(o, arrays, opts)
    a = cooper(a) if coop else a
    _, g = o.graupel(a, opts)
    a = icon_satad(o, dict(a, **g), opts)
    return {k: a[k] for k in STATE + FLUX}


def port_sequence(arrays, init, opts, widths, gsam, coop=False):
    a = port_satad(arrays, opts, gsam)
    a = cooper(a) if coop else a
    g = run(a, init, opts, widths)
    a = port_satad(dict(a, **{k: np.asarray(v) for k, v in g.items()}), opts, gsam)
    return dict({k: a[k] for k in STATE}, **{k: np.asarray(g[k]) for k in FLUX})


def gaps(port, icon):
    rec = {}
    for k in STATE + FLUX:
        p, i = np.asarray(port[k]), np.asarray(icon[k])
        if not (np.isfinite(p).all() and np.isfinite(i).all()):
            raise FloatingPointError(f"non-finite port or icon {k}")
        rec[k] = float(np.abs(p - i).max() / max(float(np.abs(i).max()), 1e-300))
    rec["max_abs_dT_K"] = float(np.abs(np.asarray(port["t"]) - np.asarray(icon["t"])).max())
    rec["max_abs_dqc"] = float(np.abs(np.asarray(port["qc"]) - np.asarray(icon["qc"])).max())
    rec["max_icon_qc"] = float(np.abs(np.asarray(icon["qc"])).max())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("liboracle")
    ap.add_argument("--json")
    ap.add_argument("--driver-input")
    a = ap.parse_args()
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} lib {a.liboracle} "
          f"XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} node {platform.node()}", flush=True)
    o = orc.Oracle(a.liboracle)
    widths = {"hard": ig.ICON_GRAUPEL_HARD_LIMIT, "default": ig.icon_graupel_widths(_C)}
    gsams = {"hard": GSAM_HARD, "default": GSAM_DEFAULT}
    report = {}
    for name, arrays, init, opts in cases(a.fixture_dir):
        icon = icon_sequence(o, arrays, init, opts)
        rec = {arm: gaps(port_sequence(arrays, init, opts, widths[arm], gsams[arm]), icon)
               for arm in ("hard", "default")}
        o.init(**init)
        s_icon, s_port = icon_satad(o, arrays, opts), port_satad(arrays, opts, GSAM_HARD)
        rec["satad"] = gaps(dict(s_port, **{k: icon[k] for k in FLUX}),
                            dict(s_icon, **{k: icon[k] for k in FLUX}))
        report[name] = rec
        for arm, r in rec.items():
            worst = max(STATE + FLUX, key=lambda k: r[k])
            print(f"RESULT seq {name} {arm}: worst {worst} {r[worst]:.3e}  max|dT| "
                  f"{r['max_abs_dT_K']:.3e} K  qv {r['qv']:.3e} qc {r['qc']:.3e}", flush=True)
    if a.driver_input:
        arrays = orc.driver_arrays(orc.read_driver_input(a.driver_input), qnc=ig._ICON_CLOUD_NUM)
        opts = dict(orc.driver_opts("graupel_1.nc", arrays["t"].shape[0]), ithermo_water=0, l_cv=1)
        init = dict(orc.DRIVER_INIT)
        icon = icon_sequence(o, arrays, init, opts, coop=True)
        rec = {"hard": gaps(port_sequence(arrays, init, opts, widths["hard"], gsams["hard"], True), icon),
               "default": gaps(port_sequence(arrays, init, dict(opts, l_cv=int(_C.l_cv)),
                                            widths["default"], gsams["default"], True), icon)}
        o.init(**init)
        s_icon, s_port = icon_satad(o, arrays, opts), port_satad(arrays, opts, GSAM_HARD)
        rec["satad"] = gaps(dict(s_port, **{k: icon[k] for k in FLUX}),
                            dict(s_icon, **{k: icon[k] for k in FLUX}))
        report["real_driver"] = rec
        for arm, r in rec.items():
            print(f"RESULT seq real_driver {arm}: " + " ".join(f"{k} {r[k]:.2e}" for k in STATE + FLUX)
                  + f"  max|dT| {r['max_abs_dT_K']:.3e} K  max|dqc| {r['max_abs_dqc']:.2e} "
                  f"(icon max qc {r['max_icon_qc']:.2e})", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
