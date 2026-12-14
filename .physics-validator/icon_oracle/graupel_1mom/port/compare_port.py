"""Compare the JAX ICON graupel port with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm-exp] [--input INPUT_NC] [--gap-json OUT]

--libm-exp   swap the port's ``_exp`` hook for glibc exp (host callback); run
             with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
             (no FMA contraction, no quotient reassociation).
--input      ICON driver input-data.nc: also compares icon_input_graupel_2
             (its inputs are not banked; rebuilt as the ICON driver builds them).
--gap-json   write per-fixture / per-array difference statistics.

Every verdict line starts with RESULT.  Bitwise = identical bytes.
"""
import argparse
import hashlib
import ctypes
import ctypes.util
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import oracle as orc  # noqa: E402  (COEF_NAMES, driver replicas)

OUT_KEYS = ["t", "qv", "qc", "qi", "qr", "qs", "qg", "zninc", "qrsflux", "ddt_tend_t", "ddt_tend_qv",
            "ddt_tend_qc", "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs", "qnc", "prr_gsp", "prs_gsp",
            "pri_gsp", "prg_gsp"]
SKIP_COEFS = {"zxiconv", "lvariable_rain_n0"}  # gscp3-only; static flag (checked against the config)


def glibc_exp_hook():
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    libm.exp.restype, libm.exp.argtypes = ctypes.c_double, [ctypes.c_double]
    vexp = np.frompyfunc(libm.exp, 1, 1)

    def host(a):
        a = np.asarray(a, dtype=np.float64)
        return np.asarray(vexp(a), dtype=np.float64).reshape(a.shape)

    def exp(x):
        return jax.pure_callback(host, jax.ShapeDtypeStruct(x.shape, x.dtype), x,
                                 vmap_method="expand_dims")
    return exp


def config_of(init):
    return ig.IconGraupelConfig(
        tune_zceff_min=init["tune_zceff_min"], tune_v0snow=init["tune_v0snow"],
        tune_zcsg=init["tune_zcsg"], tune_zvz0i=init["tune_zvz0i"], tune_mu_rain=init["tune_mu_rain"],
        tune_icesedi_exp=init["tune_icesedi_exp"], tune_rain_n0_factor=init["tune_rain_n0_factor"],
        lvariable_rain_n0=bool(init["lvariable_rain_n0"]), itype_satpres=int(init["itype_satpres"]))


def run_port(arrays, init, opts):
    if init["igscp"] != 2:
        raise ValueError("only igscp=2 is ported")
    coefs = ig.icon_graupel_coefficients(config_of(init))
    fields = ig.IconGraupelFields(**{k: jnp.asarray(arrays[k]) for k in ig.IconGraupelFields._fields})
    static = dict(iv_start=opts["ivstart"] - 1, iv_end=opts["ivend"], k_start=opts["kstart"] - 1,
                  use3dcdnc=bool(opts["use3dcdnc"]), l_cv=bool(opts["l_cv"]),
                  ldass_lhn=bool(opts["ldass_lhn"]), ldiag_ttend=bool(opts["ldiag_ttend"]),
                  ldiag_qtend=bool(opts["ldiag_qtend"]), ithermo_water=int(opts["ithermo_water"]),
                  lvariable_rain_n0=bool(init["lvariable_rain_n0"]), widths=ig.ICON_GRAUPEL_HARD_LIMIT)
    fn = jax.jit(lambda f, c, zdt, qi0, qc0: ig.icon_graupel(f, c, zdt=zdt, qi0=qi0, qc0=qc0, **static))
    out = fn(fields, coefs, opts["zdt"], opts["qi0"], opts["qc0"])
    return coefs, {k: np.asarray(getattr(out, k)) for k in OUT_KEYS}


def stats(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ne = a.view(np.int64) != b.view(np.int64)
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(b), 1e-300)
    ulp = np.abs(a.view(np.int64) - b.view(np.int64))
    return dict(n=int(a.size), n_not_bitwise=int(ne.sum()), max_abs=float(np.nanmax(d) if d.size else 0.0),
                max_rel=float(np.nanmax(np.where(ne, rel, 0.0)) if d.size else 0.0),
                max_ulp=int(ulp.max() if ne.any() else 0), nan_mismatch=int((np.isnan(a) != np.isnan(b)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--libm-exp", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--gap-json")
    a = ap.parse_args()
    if a.libm_exp:
        ig._exp = glibc_exp_hook()
    fdir = Path(a.fixture_dir)
    meta = json.loads((fdir / "meta.json").read_text())
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm_exp={a.libm_exp} node {platform.node()} cpu {platform.processor()}")
    report, all_ok, n_cases = {}, True, 0
    for name, m in meta.items():
        if "satad" in m:
            print(f"  skip {name}: satad is not part of this port")
            continue
        if name == "icon_input_graupel_2":
            if not a.input:
                print(f"  skip {name}: --input not given")
                continue
            arrays = orc.driver_arrays(orc.read_driver_input(a.input))
        else:
            z = np.load(fdir / f"{name}.npz")
            arrays = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        z = np.load(fdir / f"{name}.npz")
        bad_in = [k for k, h in m.get("sha256", {}).items() if k.startswith("in_") and
                  hashlib.sha256(np.ascontiguousarray(arrays[k[3:]]).tobytes()).hexdigest() != h]
        if bad_in:
            print(f"RESULT {name}: INPUT MISMATCH vs banked sha256 {bad_in}")
            all_ok = False
            continue
        coefs, out = run_port(arrays, m["init"], m["opts"])
        n_cases += 1
        rec, ok = {}, True
        for k in OUT_KEYS:
            s = stats(out[k], z[f"out_{k}"])
            rec[k] = s
            ok &= s["n_not_bitwise"] == 0
        coef_bad = [cn for i, cn in enumerate(orc.COEF_NAMES)
                    if cn not in SKIP_COEFS and np.float64(coefs[cn]).view(np.int64) != z["coefs"][i].view(np.int64)]
        if z["coefs"][orc.COEF_NAMES.index("lvariable_rain_n0")] != float(bool(m["init"]["lvariable_rain_n0"])):
            coef_bad.append("lvariable_rain_n0")
        ok &= not coef_bad
        rec["coef_mismatch"] = coef_bad
        report[name] = rec
        all_ok &= ok
        worst = max(OUT_KEYS, key=lambda k: rec[k]["max_rel"])
        print(f"RESULT {name}: {'BITWISE' if ok else 'DIFFERS'} "
              f"({sum(rec[k]['n_not_bitwise'] == 0 for k in OUT_KEYS)}/{len(OUT_KEYS)} arrays bitwise; "
              f"coefs mismatched {coef_bad}; worst {worst} n={rec[worst]['n_not_bitwise']} "
              f"max_rel={rec[worst]['max_rel']:.3e} max_ulp={rec[worst]['max_ulp']}; "
              f"max_abs over arrays {max(rec[k]['max_abs'] for k in OUT_KEYS):.3e})")
        if not ok:  # where: first differing (cell, level) per array, 0-based
            for k in OUT_KEYS:
                ne = np.argwhere(out[k].view(np.int64) != z[f"out_{k}"].view(np.int64))
                if ne.size:
                    print(f"    {k}: {len(ne)} differ, first {[tuple(int(i) for i in e) for e in ne[:6]]}")
    if n_cases == 0:
        all_ok = False
    print(f"RESULT port-vs-oracle ({n_cases} graupel fixtures, libm_exp={a.libm_exp}): "
          f"{'ALL BITWISE' if all_ok else 'NOT ALL BITWISE'}")
    if a.gap_json:
        Path(a.gap_json).write_text(json.dumps(dict(
            provenance=dict(git=sha, jax=jax.__version__, xla_flags=os.environ.get("XLA_FLAGS", ""),
                            libm_exp=a.libm_exp, node=platform.node()), fixtures=report), indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
