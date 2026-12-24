"""Bitwise comparison against the banked compiled CPU oracle."""
import argparse
import ctypes
import ctypes.util
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics import icon_cloudice2mom as port

HERE = Path(__file__).resolve().parent
ORACLE = runpy.run_path(str(HERE.parent / "oracle.py"))
COEF_NAMES, OUT_KEYS, driver_arrays = (ORACLE[k] for k in ("COEF_NAMES", "OUT_KEYS", "driver_arrays"))

STAGE1 = runpy.run_path(str(HERE.parents[1] / "cloudice_1mom" / "port" / "compare_port.py"))
XLA_FLAGS = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def glibc_hook(name):
    if name == "exp":
        return STAGE1["glibc_exp_hook"]()
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    fn = getattr(libm, name)
    fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double]
    vector = np.frompyfunc(fn, 1, 1)

    def host(a):
        return np.asarray(vector(a), dtype=np.float64).reshape(a.shape)

    return lambda x: jax.pure_callback(host, jax.ShapeDtypeStruct(x.shape, x.dtype), x,
                                        vmap_method="expand_dims")


def case_inputs(path, name, input_nc=None):
    meta = json.loads((path / "meta.json").read_text())[name]
    z = np.load(path / f"{name}.npz")
    fields = ({k[3:]: z[k] for k in z.files if k.startswith("in_")}
              if "in_t" in z.files else driver_arrays(input_nc))
    for k, digest in meta["sha256"].items():
        assert hashlib.sha256(np.ascontiguousarray(fields[k[3:]]).tobytes()).hexdigest() == digest, k
    return meta, fields, z


def run_port(fields, meta, widths):
    init, opts = meta["init"], meta["opts"]
    assert init["igscp"] == 3
    cfg = port.IconCloudice2momConfig(**{k: v for k, v in init.items() if k in port.IconCloudice2momConfig._fields})
    c = port.icon_cloudice2mom_coefficients(cfg)
    f = port.IconCloudice2momFields(**{key: jnp.asarray(fields[key]) for key in port.IconCloudice2momFields._fields})
    static = dict(iv_start=opts["ivstart"] - 1, iv_end=opts["ivend"], k_start=opts["kstart"] - 1,
                  l_cv=bool(opts["l_cv"]), ldass_lhn=bool(opts["ldass_lhn"]),
                  ldiag_ttend=bool(opts["ldiag_ttend"]), ldiag_qtend=bool(opts["ldiag_qtend"]),
                  ithermo_water=opts["ithermo_water"])
    fn = runner(tuple(static.items()), tuple(widths.items()))
    return fn(f, c, opts["zdt"], opts["qi0"], opts["qc0"]), c


@lru_cache(maxsize=32)
def runner(static, widths):
    return jax.jit(lambda f, c, dt, qi0, qc0: port.cloudice2mom_run(
        f, c, zdt=dt, qi0=qi0, qc0=qc0, **dict(static), widths=dict(widths)))


def reference_bits(path, name, key, data):
    """Apply the exact, independently measured MXCSR changes for the real input."""
    correction = path / f"{name}_ftz.npz"
    if not correction.exists():
        return data
    with np.load(correction) as changes:
        ref = np.ascontiguousarray(data).copy()
        ref.view(np.uint64).ravel()[changes[f"{key}_index"]] = changes[f"{key}_bits"]
        return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixtures", type=Path)
    ap.add_argument("--input", type=Path)
    ap.add_argument("--case", action="append")
    ap.add_argument("--mutant", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    assert jax.config.jax_enable_x64 and os.environ.get("XLA_FLAGS") == XLA_FLAGS
    for name, hook in (("exp", "_exp"), ("atan", "_atan"), ("cos", "_cos")):
        setattr(port, hook, glibc_hook(name))
    if args.mutant:
        original = port.icon_rain_evaporation
        port.icon_rain_evaporation = lambda *xs: 1.01 * original(*xs)
    report = {}
    for name in args.case or json.loads((args.fixtures / "meta.json").read_text()):
        meta, fields, z = case_inputs(args.fixtures, name, args.input)
        out, c = run_port(fields, meta, port.ICON_CLOUDICE2MOM_HARD_LIMIT)
        bad_coefs = [key for key, a in zip(COEF_NAMES, z["coefs"]) if np.float64(c[key]).view(np.uint64) != a.view(np.uint64)]
        stats = {}
        for key in OUT_KEYS:
            ref = z[f"out_{key}"]
            ref = reference_bits(args.fixtures, name, key, ref)
            stats[key] = STAGE1["stats"](getattr(out, key), ref)
        total = sum(s["n_not_bitwise"] for s in stats.values())
        normal = sum(s["n_not_bitwise_normal"] for s in stats.values())
        bitwise = sum(s["n_not_bitwise"] == 0 for s in stats.values())
        n = sum(s["n"] for s in stats.values())
        print(f"RESULT {name}: {bitwise}/{len(stats)} arrays, {n-total}/{n} values bitwise, "
              f"{normal} normal differences, coefficient mismatches {bad_coefs}", flush=True)
        if total:
            print({k: (s["n_not_bitwise"], s["max_abs"]) for k, s in stats.items() if s["n_not_bitwise"]})
        accepted = not bad_coefs and total == 0
        report[name] = dict(stats=stats, coefficient_mismatches=bad_coefs, accepted=accepted)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if all(x["accepted"] for x in report.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
