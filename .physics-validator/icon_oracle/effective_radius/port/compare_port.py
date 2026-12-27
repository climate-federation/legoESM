"""Compare the JAX ICON effective-radius port with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm] [--widths hard|default] [--gap-json OUT]
                           [--mutant NAME]

--libm     swap the port's _exp/_log/_pow hooks for glibc's (host callbacks); run with
           XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'.
--widths   hard (default): ICON_REFF_HARD_LIMIT; default: the config's widths (RULE 5 gap
           measurement, no bitwise verdict).
--mutant   deliberately broken port (control): 'pow' (x**y as exp(y log x)), 'qcrit'
           (combine_reff's single-precision 5e-5 taken as the double 5e-5).

Also checked: the static coefficients against the oracle's t_reff_calc readback, and that
the port raises ValueError exactly where ICON returns return_fct = .FALSE. (e_* fixtures).
The glibc hook and the difference statistics are the AES graupel harness's, reused.
Verdict lines start with RESULT; bitwise = identical bytes except cells where both sides
are subnormal (XLA FTZ)."""
import argparse
import importlib.util
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_effective_radius as ire  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)
glibc_hook, stats = aes.glibc_hook, aes.stats
MISMATCH_EXIT = 4
_INIT_KEYS = ("ncn_param", "dsd_type", "reff_param", "reff_fac", "x_min", "x_max", "mu", "nu",
              "r_max", "r_min")


def init_calc(m):
    o = m["opt"]
    return ire.icon_init_reff_calc(o["hydrometeor"], o["grid_scope"], o["microph_param"],
                                   has_qtot=m["qtot"] is not None, has_ncn3d=m["ncn3d"] is not None,
                                   has_ncn2d=bool(m["ncn2d"]), **{k: o[k] for k in _INIT_KEYS if k in o})


def coef_arrays(calc):
    return (np.array(list(calc.reff_coeff) + list(calc.ncn_coeff)
                     + [calc.x_min, calc.x_max, calc.r_min, calc.r_max, calc.mu, calc.nu, calc.reff_fac]),
            np.array([calc.hydrometeor, calc.microph_param, calc.reff_param, calc.dsd_type,
                      calc.ncn_param, calc.grid_scope, calc.ncn_param_incloud], np.float64))


def reff_kernel(calc, m, widths):
    o, r = m["opt"], m["rng"]

    def kern(a, c):
        qtot = a["qtot"] if calc.has_qtot else None
        w = ire.icon_reff_mapping(calc, a["q"], qtot, gscp3=bool(o.get("gscp3", False)),
                                  iv_start=r["is_"] - 1, iv_end=r["ie"], k_start=r["k_start"] - 1,
                                  widths=widths)
        ncn = ire.icon_calculate_ncn(calc, c, w, q=a["q"], qtot=qtot,
                                     ncn3d=a["ncn3d"] if calc.has_ncn3d else None,
                                     ncn2d=a["ncn2d"] if calc.has_ncn2d else None, rho=a["rho"],
                                     t=a["t"], z_ifc=a["z_ifc"], cams5=a["cams5"], cams6=a["cams6"],
                                     aer_dust=a["aer_dust"], icpl_aero_ice=o.get("icpl_aero_ice", 0),
                                     irad_aero=o.get("irad_aero", 0), widths=widths)
        reff, ncn = ire.icon_calculate_reff(calc, c, w, rho=a["rho"], q=a["q"], qtot=qtot, ncn=ncn,
                                            reff_in=a["reff"], clc=a["clc"], fr_gl=a["fr_gl"],
                                            fr_land=a["fr_land"], widths=widths)
        return dict(mask=jnp.asarray(w, jnp.float64), ncn=ncn, reff=reff)
    return kern


def run_reff(z, m, widths):
    rc = m["rc"]
    a = {k[3:]: jnp.asarray(z[k]) for k in z.files if k.startswith("in_")}
    try:
        calc = init_calc(m)
    except ValueError:
        return {}, {}, {"raises at init where ICON's init fails": rc[0] == 0}
    if rc[0] == 0:
        return {}, {}, {"raises at init where ICON's init fails": False}
    coef, icoef = coef_arrays(calc)
    res = dict(coef=coef, icoef=icoef)
    ref = dict(coef=z["out_coef"], icoef=z["out_icoef"].astype(np.float64))
    try:
        out = jax.jit(reff_kernel(calc, m, widths))(a, ire.icon_reff_constants(calc))
    except ValueError:
        return res, ref, {"raises in calculate_ncn where ICON fails": rc[2] == 0}
    if not all(rc):
        return res, ref, {"raises where ICON fails": False}
    res.update({k: np.asarray(v) for k, v in out.items()})
    ref.update({k: z[f"out_{k}"] for k in ("mask", "ncn", "reff")})
    return res, ref, {}


def _rng(r):
    return dict(iv_start=r["is_"] - 1, iv_end=r["ie"], k_start=r["k_start"] - 1)


def run_combine(z, m, widths):
    a = [jnp.asarray(z[f"in_{k}"]) for k in ("q1", "reff1", "q2", "reff2", "clc")]
    out = jax.jit(lambda *x: ire.icon_combine_reff(*x, **_rng(m["rng"]), widths=widths))(*a)
    keys = ("q1", "reff1", "clc")
    return {k: np.asarray(v) for k, v in zip(keys, out)}, {k: z[f"out_{k}"] for k in keys}, {}


def run_set_max(z, m, widths):
    out = jax.jit(lambda q, r, mx: ire.icon_set_max_reff(q, r, mx, **_rng(m["rng"]), widths=widths))(
        jnp.asarray(z["in_q"]), jnp.asarray(z["in_reff"]), jnp.asarray(m["reff_max"]))
    keys = ("q", "reff")
    return {k: np.asarray(v) for k, v in zip(keys, out)}, {k: z[f"out_{k}"] for k in keys}, {}


RUNNERS = {"reff": run_reff, "combine": run_combine, "set_max": run_set_max}


def apply_mutant(name):
    if name == "pow":
        e, lg = ire._exp, ire._log
        ire._pow = lambda x, y: e(y * lg(x))
    elif name == "qcrit":
        ire._COMB_QCRIT = 5e-5
    elif name:
        raise ValueError(f"unknown mutant {name!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--widths", choices=["hard", "default"], default="hard")
    ap.add_argument("--gap-json")
    ap.add_argument("--mutant", default="")
    a = ap.parse_args()
    if a.libm:
        ire._exp, ire._log, ire._pow = glibc_hook("exp", 1), glibc_hook("log", 1), glibc_hook("pow", 2)
    apply_mutant(a.mutant)
    fdir = Path(a.fixture_dir)
    meta = json.loads((fdir / "meta.json").read_text())
    if not meta:
        raise SystemExit("empty fixture set")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={a.libm} widths={a.widths} mutant={a.mutant!r} node {platform.node()}")
    report, all_ok = {}, True
    for name, m in meta.items():
        z = np.load(fdir / f"{name}.npz")
        widths = ire.ICON_REFF_HARD_LIMIT if a.widths == "hard" else None
        res, ref, extra = RUNNERS[m["kind"]](z, m, widths)
        for k in res:
            if np.shape(res[k]) != np.shape(ref[k]):
                raise AssertionError(f"{name} {k}: port shape {np.shape(res[k])} vs oracle {np.shape(ref[k])}")
        rec = {k: stats(np.asarray(res[k], np.float64), np.asarray(ref[k], np.float64)) for k in res}
        ok = all(r["n_not_bitwise"] == r["n_subnormal_only"] for r in rec.values()) and all(extra.values())
        report[name] = dict(rec, **{f"check {k}": v for k, v in extra.items()})
        all_ok &= ok
        bad = {k: (r["n_not_bitwise"], r["max_ulp"], r["max_abs"], r["max_rel"]) for k, r in rec.items()
               if r["n_not_bitwise"]}
        n_sub = sum(r["n_subnormal_only"] for r in rec.values())
        print(f"RESULT {name}: " + (("BITWISE" + (f" except {n_sub} subnormal-only cells" if n_sub else "")
                                     + (f" checks {extra}" if extra else "")) if ok
                                    else f"DIFF {json.dumps(bad)} checks {extra}"))
    if a.gap_json:
        Path(a.gap_json).write_text(json.dumps(report, indent=1))
    print(f"RESULT port-vs-oracle ({a.widths}, libm={a.libm}, mutant={a.mutant!r}): {len(meta)} fixtures, "
          f"{'ALL BITWISE' if all_ok else 'NOT ALL BITWISE'}")
    return 0 if (all_ok or a.widths == "default") else MISMATCH_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
