"""Compare the JAX ICON AES graupel port with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm] [--widths default|hard] [--gap-json OUT]

--libm     swap the port's ``_exp`` / ``_log`` / ``_pow`` hooks for glibc's (host
           callbacks); run with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
           --xla_disable_hlo_passes=algsimp'.
--widths   hard (default): ICON_AES_GRAUPEL_HARD_LIMIT; default: IconAesGraupelConfig()
           widths (RULE 5 gap measurement, no bitwise verdict).
--gap-json per-fixture / per-array difference statistics.

graupel_run fixtures only (satad / cloud_mig are not ported: user 2026-12-15).
Every verdict line starts with RESULT.  Bitwise = identical bytes, except cells
where both port and oracle are subnormal (rule R16 of the NWP port: XLA CPU
executes with FTZ+DAZ); those are counted and named on the verdict line.
"""
import argparse
import ctypes
import ctypes.util
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_KEYS = ["t", "qv", "qc", "qi", "qr", "qs", "qg", "pflx", "prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp",
            "pre_gsp"]


def glibc_hook(name, nargs):
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    fn = getattr(libm, name)
    fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double] * nargs
    vf = np.frompyfunc(fn, nargs, 1)

    def host(*a):
        a = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64) for x in a])
        return np.asarray(vf(*a), dtype=np.float64).reshape(a[0].shape)

    def hook(*x):
        x = jnp.broadcast_arrays(*[jnp.asarray(v, jnp.float64) for v in x])
        return jax.pure_callback(host, jax.ShapeDtypeStruct(x[0].shape, x[0].dtype), *x,
                                 vmap_method="expand_dims")
    return hook


def run_port(arrays, opts, widths):
    f = ag.AesGraupelFields(**{k: jnp.asarray(arrays[k if k != "qnc" else "qnc"]) for k in ag.AesGraupelFields._fields})
    static = dict(iv_start=opts["ivstart"] - 1, iv_end=opts["ivend"], k_start=opts["kstart"] - 1, widths=widths)
    fn = jax.jit(lambda f, c, dt, cia: ag.icon_aes_graupel(f, c, dt=dt, cia=cia, **static))
    out = fn(f, ag.icon_aes_graupel_constants(), opts["dt"], opts["cia"])
    return {k: np.asarray(getattr(out, k)) for k in OUT_KEYS}


MISMATCH_EXIT = 4   # a completed comparison that is not bitwise; a crash exits 1 (the mutant control needs 4)


def stats(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ne = a.view(np.int64) != b.view(np.int64)
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(b), 1e-300)
    def ordered(x):   # sign-magnitude bits -> ordered Python ints (exact, no int64 overflow; +0 == -0)
        i = x.view(np.int64)
        return np.where(i < 0, -(i & np.int64(0x7FFFFFFFFFFFFFFF)), i).astype(object)
    ulp = np.abs(ordered(a) - ordered(b))
    tiny = np.finfo(np.float64).tiny
    # R16: XLA CPU runs FTZ+DAZ (NWP port/RULES.md); a +0/-0 pair is not a subnormal cell
    sub = ne & (np.abs(a) < tiny) & (np.abs(b) < tiny) & ((a != 0.0) | (b != 0.0))
    return dict(n=int(a.size), n_not_bitwise=int(ne.sum()), n_subnormal_only=int(sub.sum()), max_abs=float(np.max(d) if d.size else 0.0),
                max_rel=float(np.max(np.where(ne, rel, 0.0)) if d.size else 0.0),
                max_ulp=int(ulp.max() if ne.any() else 0), nan_mismatch=int((np.isnan(a) != np.isnan(b)).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--widths", choices=["hard", "default"], default="hard")
    ap.add_argument("--gap-json")
    a = ap.parse_args()
    if a.libm:
        ag._exp, ag._log, ag._pow = glibc_hook("exp", 1), glibc_hook("log", 1), glibc_hook("pow", 2)
    widths = ag.ICON_AES_GRAUPEL_HARD_LIMIT if a.widths == "hard" else ag.icon_aes_graupel_widths(
        ag.IconAesGraupelConfig())
    fdir = Path(a.fixture_dir)
    meta = json.loads((fdir / "meta.json").read_text())
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={a.libm} widths={a.widths} node {platform.node()}")
    report, all_ok, n = {}, True, 0
    for name, m in meta.items():
        if name.startswith(("satad", "cloud_mig")):
            print(f"  skip {name}: not ported (repo saturation adjustment, user 2026-12-15)")
            continue
        z = np.load(fdir / f"{name}.npz")
        arrays = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        out = run_port(arrays, dict(m), widths)
        n += 1
        rec = {k: stats(out[k], z[f"out_{k}"]) for k in OUT_KEYS}
        ok = all(r["n_not_bitwise"] == r["n_subnormal_only"] for r in rec.values())
        n_sub = sum(r["n_subnormal_only"] for r in rec.values())
        report[name] = rec
        all_ok &= ok
        bad = {k: (r["n_not_bitwise"], r["max_ulp"], r["max_rel"]) for k, r in rec.items() if r["n_not_bitwise"]}
        verdict = ("BITWISE" + (f" except {n_sub} subnormal-only cells (R16 FTZ)" if n_sub else "")) if ok \
            else "DIFF " + json.dumps(bad)
        print(f"RESULT {name}: {verdict}")
    if a.gap_json:
        Path(a.gap_json).write_text(json.dumps(report, indent=1))
    print(f"RESULT port-vs-oracle ({a.widths}, libm={a.libm}): {n} fixtures, "
          f"{'ALL BITWISE' if all_ok else 'NOT ALL BITWISE'}")
    return 0 if (all_ok or a.widths == "default") else MISMATCH_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
