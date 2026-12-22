"""Compare ICON Kessler to the banked oracle with SSE4.2 and algsimp disabled."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics import kessler as port

HERE = Path(__file__).resolve().parent
ORACLE = runpy.run_path(str(HERE.parent / "oracle.py"))
OUT_KEYS, COEF_NAMES, bits = (ORACLE[k] for k in ("OUT_KEYS", "COEF_NAMES", "bits"))


def glibc_exp_hook():
    reference = HERE.parents[1] / "cloudice_1mom" / "port" / "compare_port.py"
    return runpy.run_path(str(reference))["glibc_exp_hook"]()


def read_case(directory, name, meta):
    with np.load(directory / f"{name}.npz") as data:
        arrays = {k: data[f"in_{k}"] for k in ORACLE["ARRAYS"]}
        for k, v in arrays.items():
            assert hashlib.sha256(bits(v).tobytes()).hexdigest() == meta["sha256"][f"in_{k}"], k
        return arrays, {k: data[f"out_{k}"] for k in OUT_KEYS}, data["coefs"]


def with_ftz(directory, name, expected):
    """Replay the independent compiled-ICON FTZ corrections without masking bits."""
    correction = directory / f"{name}_ftz.npz"
    if not correction.exists():
        return expected
    with np.load(correction) as data:
        result = {}
        for key, values in expected.items():
            patched = bits(values).copy()
            patched.ravel()[data[f"{key}_index"]] = data[f"{key}_bits"]
            result[key] = patched.view(np.float64)
    return result


def config_of(init):
    return port.KesslerConfig(variant="icon", itype_satpres=init["itype_satpres"],
                              tune_mu_rain=init["tune_mu_rain"],
                              tune_rain_n0_factor=init["tune_rain_n0_factor"])


def run_port(arrays, meta, widths=port.ICON_KESSLER_HARD_LIMIT):
    fields = port.IconKesslerFields(**{k: jnp.asarray(arrays[k]) for k in port.IconKesslerFields._fields})
    coefs = port.icon_kessler_coefficients(config_of(meta["init"]))
    opts = meta["opts"]
    static = dict(iv_start=opts["ivstart"] - 1, iv_end=opts["ivend"], k_start=opts["kstart"] - 1,
                  widths=widths, **{k: bool(opts[k]) for k in ORACLE["STAGE1"]["G_FLAG_OPTS"]})
    fn = jax.jit(lambda f, c, dt, qc0: port.icon_kessler_run(f, c, zdt=dt, qc0=qc0, **static))
    out = fn(fields, coefs, opts["zdt"], opts["qc0"])
    return coefs, {k: np.asarray(getattr(out, k)) for k in OUT_KEYS}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--case", action="append")
    parser.add_argument("--mutant", action="store_true")
    parser.add_argument("--ieee", action="store_true", help="Compare against raw IEEE oracle bits")
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        parser.error("the hard-limit comparison requires JAX_ENABLE_X64=1")
    port._exp = glibc_exp_hook()
    if args.mutant:
        evaporation = port._icon_evaporation
        port._icon_evaporation = lambda *a: 1.01 * evaporation(*a)
    print(f"JAX {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS')} "
          f"glibc-exp=True mutant={args.mutant}", flush=True)
    meta = json.loads((args.directory / "meta.json").read_text())
    ok = True
    for name in args.case or meta:
        case = meta[name]
        arrays, expected, want_coefs = read_case(args.directory, name, case)
        if not args.ieee:
            expected = with_ftz(args.directory, name, expected)
        coefs, actual = run_port(arrays, case)
        match = {k: int(np.count_nonzero(bits(actual[k]) == bits(expected[k]))) for k in OUT_KEYS}
        total = sum(v.size for v in expected.values())
        mismatches = {k: expected[k].size - n for k, n in match.items() if n != expected[k].size}
        bad_coefs = [k for k, a, b in zip(COEF_NAMES, bits([coefs[k] for k in COEF_NAMES]), bits(want_coefs)) if a != b]
        ok &= not (mismatches or bad_coefs)
        print(f"RESULT {name} {sum(match.values())}/{total} bitwise"
              f" coefs={len(COEF_NAMES) - len(bad_coefs)}/{len(COEF_NAMES)}"
              f" mismatches={mismatches} coefficients={bad_coefs}", flush=True)
        for k in mismatches:
            idx = tuple(np.argwhere(bits(actual[k]) != bits(expected[k]))[0])
            print(f"  {k}{idx}: {actual[k][idx]:.18e} vs {expected[k][idx]:.18e}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
