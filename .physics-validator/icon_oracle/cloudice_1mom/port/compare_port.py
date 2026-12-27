"""Compare the JAX ICON cloudice port with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm-exp] [--input INPUT_NC] [--gap-json OUT]

--libm-exp   swap the port's ``_exp`` hook for glibc exp (host callback); run
             with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
             (no FMA contraction, no quotient reassociation).
--input      ICON driver input-data.nc: also compares icon_input_cloudice_2
             (required for the real-input fixture, unless its inputs are banked).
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
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_cloudice as ig  # noqa: E402

HERE = Path(__file__).resolve().parent
ORACLE = runpy.run_path(str(HERE.parent / "oracle.py"))

OUT_KEYS = ["t", "qv", "qc", "qi", "qr", "qs", "zninc", "qrsflux", "ddt_tend_t", "ddt_tend_qv",
            "ddt_tend_qc", "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs", "qnc", "prr_gsp", "prs_gsp",
            "pri_gsp"]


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
    return ig.IconCloudiceConfig(
        tune_zceff_min=init["tune_zceff_min"], tune_v0snow=init["tune_v0snow"],
        tune_zcsg=init["tune_zcsg"], tune_zvz0i=init["tune_zvz0i"], tune_mu_rain=init["tune_mu_rain"],
        tune_icesedi_exp=init["tune_icesedi_exp"], tune_rain_n0_factor=init["tune_rain_n0_factor"],
        tune_dice_conv=init["tune_dice_conv"], itype_satpres=int(init["itype_satpres"]))


def run_port(arrays, init, opts):
    if init["igscp"] != 1:
        raise ValueError("only igscp=1 is ported")
    coefs = ig.icon_cloudice_coefficients(config_of(init))
    fields = ig.IconCloudiceFields(**{k: jnp.asarray(arrays[k]) for k in ig.IconCloudiceFields._fields})
    static = dict(iv_start=opts["ivstart"] - 1, iv_end=opts["ivend"], k_start=opts["kstart"] - 1,
                  l_cv=bool(opts["l_cv"]),
                  ldass_lhn=bool(opts["ldass_lhn"]), ldiag_ttend=bool(opts["ldiag_ttend"]),
                  ldiag_qtend=bool(opts["ldiag_qtend"]), ithermo_water=int(opts["ithermo_water"]),
                  widths=ig.ICON_CLOUDICE_HARD_LIMIT)
    fn = jax.jit(lambda f, c, zdt, qi0, qc0: ig.icon_cloudice(f, c, zdt=zdt, qi0=qi0, qc0=qc0, **static))
    out = fn(fields, coefs, opts["zdt"], opts["qi0"], opts["qc0"])
    return coefs, {k: np.asarray(getattr(out, k)) for k in OUT_KEYS}


def stats(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ne = a.view(np.int64) != b.view(np.int64)
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(b), 1e-300)
    ulp = np.abs(a.view(np.int64) - b.view(np.int64))
    # R16: count any difference involving a normal magnitude separately.
    # Signed zero differences are still counted as bit differences.
    normal = np.maximum(np.abs(a), np.abs(b)) >= np.finfo(np.float64).tiny
    outside_ftz = ne & (normal | ~np.isfinite(a) | ~np.isfinite(b))
    return dict(n_not_bitwise_normal=int(outside_ftz.sum()), n=int(a.size), n_not_bitwise=int(ne.sum()), max_abs=float(np.nanmax(d) if d.size else 0.0),
                max_rel=float(np.nanmax(np.where(ne, rel, 0.0)) if d.size else 0.0),
                max_ulp=int(ulp.max() if ne.any() else 0), nan_mismatch=int((np.isnan(a) != np.isnan(b)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--libm-exp", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--gap-json")
    ap.add_argument("--case", action="append", help="Run only the listed fixture(s)")
    ap.add_argument("--mutant", action="store_true", help="Perturb the rain evaporation process rate")
    a = ap.parse_args()
    if a.mutant:
        original = ig.icon_rain_evaporation

        def mutant_evaporation(*args):
            return 1.01 * original(*args)

        ig.icon_rain_evaporation = mutant_evaporation
        print("CONTROL: rain evaporation process rate increased by 1%")
    if a.libm_exp:
        ig._exp = glibc_exp_hook()
    fdir = Path(a.fixture_dir)
    meta = json.loads((fdir / "meta.json").read_text())
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm_exp={a.libm_exp} node {platform.node()} cpu {platform.processor()}")
    report, all_ok, n_cases = {}, True, 0
    for name in a.case or meta:
        m = meta[name]
        z = np.load(fdir / f"{name}.npz")
        if "in_t" not in z.files:
            if not a.input:
                raise ValueError(f"{name} requires --input")
            arrays = ORACLE["driver_arrays"](ORACLE["read_driver_input"](a.input))
        else:
            arrays = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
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
        coef_bad = [cn for i, cn in enumerate(ORACLE["COEF_NAMES"])
                    if np.float64(coefs[cn]).view(np.int64) != z["coefs"][i].view(np.int64)]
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
        if not ok and not coef_bad:
            normal_diff = sum(rec[k]["n_not_bitwise_normal"] for k in OUT_KEYS)
            all_diff = sum(rec[k]["n_not_bitwise"] for k in OUT_KEYS)
            print(f"    {all_diff} differing values, {normal_diff} outside the subnormal/zero range")
        if not ok:  # where: first differing (cell, level) per array, 0-based
            for k in OUT_KEYS:
                ne = np.argwhere(out[k].view(np.int64) != z[f"out_{k}"].view(np.int64))
                if ne.size:
                    print(f"    {k}: {len(ne)} differ, first {[tuple(int(i) for i in e) for e in ne[:6]]}")
    if n_cases == 0:
        all_ok = False
    print(f"RESULT port-vs-oracle ({n_cases} cloudice fixtures, libm_exp={a.libm_exp}): "
          f"{'ALL BITWISE' if all_ok else 'NOT ALL BITWISE'}")
    if a.gap_json:
        Path(a.gap_json).write_text(json.dumps(dict(
            provenance=dict(git=sha, jax=jax.__version__, xla_flags=os.environ.get("XLA_FLAGS", ""),
                            libm_exp=a.libm_exp, node=platform.node()), fixtures=report), indent=1))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
