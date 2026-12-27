"""Compare the JAX ICON cloud-cover port with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm] [--widths hard|default] [--gap-json OUT]
                           [--mutant NAME]

--libm     swap the port's _exp/_log/_pow hooks for glibc's (host callbacks); run with
           XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'.
--widths   hard (default): ICON_CLOUD_COVER_HARD_LIMIT; default: the config's widths
           (RULE 5 gap measurement, no bitwise verdict).
--mutant   deliberately broken port (control): 'pow' (x**y as exp(y log x)),
           'dqsdt' (squared denominator as exp(2 log d); glibc pow(d, 2) is exact, so no control).

The glibc hook and the difference statistics are the AES graupel harness's
(../../aes_muphys/port/compare_port.py), reused.  Verdict lines start with RESULT;
bitwise = identical bytes except cells where both sides are subnormal (R16, XLA FTZ).
"""
import argparse
import importlib.util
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

from legoesm.atmosphere.physics.clouds import icon_cloud_cover as icc  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)
glibc_hook, stats = aes.glibc_hook, aes.stats
MISMATCH_EXIT = 4

KOE_OUT = ["qc_sgs", "ttend_clcov", "cc_tot", "qc_tot", "qi_tot", "qx_conv", "lstratocumulus"]
COSMO_OUT = ["clc_sgs", "clc_con", "zwv", "zclc", "zclwc", "zciwc"]
SIMPLE_OUT = ["cc_tot", "qc_tot", "qi_tot"]


def koe_config(m):
    cfg = icc.IconCloudCoverConfig()._replace(**m["config"])
    if m["opts"]["reinit"]:
        b, a, t = m["reinit_values"]
        new = cfg._replace(tune_box_liq=b, tune_box_liq_asy=a, tune_thicklayfac=t, tune_sgsclifac=-1.0)
        cfg = icc.icon_koe_config_update(cfg, new, first_init=False)
    return cfg


def run_koe(z, m, widths):
    cfg = koe_config(m)
    o = m["opts"]
    a = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    a["lstratocumulus"] = a.pop("lstrato") != 0
    f = icc.KoeFields(**{k: jnp.asarray(a[k]) for k in icc.KoeFields._fields})
    fn = jax.jit(lambda f, c, dt: icc.icon_cldcov_koe(
        f, c, cfg, linit=bool(o["linit"]), dtime=dt, iv_start=o["kidia"] - 1, iv_end=o["kfdia"],
        k_start=o["kstart"] - 1, widths=widths))
    out = fn(f, icc.icon_cloud_cover_constants(cfg), jnp.asarray(o["dtime"]))
    res = {k: np.asarray(getattr(out, k)) for k in KOE_OUT}
    ref = {k: z[f"out_{k}"] for k in KOE_OUT if k != "lstratocumulus"}
    ref["lstratocumulus"] = z["out_lstrato"] != 0
    extra = {"qv_tot untouched": bool(np.array_equal(z["out_qv_tot"], z["in_qv_tot"]))}
    return res, ref, extra


def run_cosmo(z, m, widths):
    cfg = icc.IconCloudCoverConfig(itype_satpres=m["opts"]["itype_satpres"])
    o = m["opts"]
    a = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    for k in ("llandmask", "ldcum"):
        a[k] = a[k] != 0
    f = icc.CosmoFields(**{k: jnp.asarray(a[k]) for k in icc.CosmoFields._fields})
    fn = jax.jit(lambda f, c: icc.icon_cover_cosmo(f, c, cfg, iv_start=o["istartrad"] - 1,
                                                   iv_end=o["iendparrad"], k_start=o["kstart"] - 1,
                                                   widths=widths))
    out = fn(f, icc.icon_cloud_cover_constants(cfg))
    return ({k: np.asarray(getattr(out, k)) for k in COSMO_OUT}, {k: z[f"out_{k}"] for k in COSMO_OUT}, {})


def run_simple(z, m, widths):
    cfg = icc.IconCloudCoverConfig(zcldlim=m["zcldlim"])
    o = m["opts"]
    fn = jax.jit(lambda qc, qi, cc, ql, qf, c: icc.icon_cloud_cover_simple(
        o["inwp_cldcover"], qc, qi, cc, ql, qf, c, cfg, iv_start=o["kidia"] - 1, iv_end=o["kfdia"],
        k_start=o["kstart"] - 1, widths=widths))
    out = fn(*[jnp.asarray(z[f"in_{k}"]) for k in ("qc", "qi", "cc_tot", "qc_tot", "qi_tot")],
             icc.icon_cloud_cover_constants(cfg))
    extra = {"qv_tot untouched": bool(np.array_equal(z["out_qv_tot"], z["in_qv_tot"]))}
    return ({k: np.asarray(getattr(out, k)) for k in SIMPLE_OUT}, {k: z[f"out_{k}"] for k in SIMPLE_OUT}, extra)


RUNNERS = {"koe": run_koe, "cosmo": run_cosmo, "simple": run_simple}


def apply_mutant(name):
    if name == "pow":
        e, lg = icc._exp, icc._log
        icc._pow = lambda x, y: e(y * lg(x))
    elif name == "dqsdt":
        def bad(c, t, zqs):
            d = t - c["c4les"]
            return c["c5les"] * (1.0 - zqs) * zqs / icc._exp(2.0 * icc._log(d))
        icc._dqsdt = bad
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
        icc._exp, icc._log, icc._pow = glibc_hook("exp", 1), glibc_hook("log", 1), glibc_hook("pow", 2)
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
        widths = icc.ICON_CLOUD_COVER_HARD_LIMIT if a.widths == "hard" else None
        res, ref, extra = RUNNERS[m["kind"]](z, m, widths)
        for k in res:
            # dtype must match at the hard limit; smooth mode returns the logical output as a weight
            rd, fd = np.asarray(res[k]).dtype, np.asarray(ref[k]).dtype
            bad_dtype = rd != fd if a.widths == "hard" else (k != "lstratocumulus" and (rd == np.bool_) != (fd == np.bool_))
            if np.shape(res[k]) != np.shape(ref[k]) or bad_dtype:
                raise AssertionError(f"{name} {k}: port {np.shape(res[k])} {np.asarray(res[k]).dtype} vs oracle "
                                     f"{np.shape(ref[k])} {np.asarray(ref[k]).dtype}")
        rec = {k: stats(np.asarray(res[k], np.float64), np.asarray(ref[k], np.float64)) for k in res}
        ok = all(r["n_not_bitwise"] == r["n_subnormal_only"] for r in rec.values()) and all(extra.values())
        report[name] = dict(rec, **{f"check {k}": v for k, v in extra.items()})
        all_ok &= ok
        bad = {k: (r["n_not_bitwise"], r["max_ulp"], r["max_abs"]) for k, r in rec.items() if r["n_not_bitwise"]}
        n_sub = sum(r["n_subnormal_only"] for r in rec.values())
        print(f"RESULT {name}: " + (("BITWISE" + (f" except {n_sub} subnormal-only cells" if n_sub else ""))
                                    if ok else f"DIFF {json.dumps(bad)} checks {extra}"))
    if a.gap_json:
        Path(a.gap_json).write_text(json.dumps(report, indent=1))
    print(f"RESULT port-vs-oracle ({a.widths}, libm={a.libm}, mutant={a.mutant!r}): {len(meta)} fixtures, "
          f"{'ALL BITWISE' if all_ok else 'NOT ALL BITWISE'}")
    return 0 if (all_ok or a.widths == "default") else MISMATCH_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
