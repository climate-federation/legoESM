"""Compare the JAX port (legoesm ... turbulence/icon_turbdiff.py) with the banked oracle.

    python compare_port.py BANK_DIR [--libm]

--libm swaps the port's ``_exp``/``_log`` hooks for glibc's (the AES port's glibc_hook);
run with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'.
--mutant c4les | zbnd_cross: a deliberately wrong port (c4les +1 ULP; zbnd_val with
the depth weights crossed) that must exit 10 (sensitivity control).
Prints one RESULT line per bank; exit 0 bitwise equal, 10 any difference.
"""
import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np

from legoesm.atmosphere.physics.turbulence import icon_turbdiff as it

jax.config.update("jax_enable_x64", True)

_AES = Path(__file__).resolve().parents[1] / "aes_muphys" / "port" / "compare_port.py"


def glibc_hook(name, nargs):
    spec = importlib.util.spec_from_file_location("aes_compare_port", _AES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.glibc_hook(name, nargs)


def main():
    bank = Path(sys.argv[1])
    if "--libm" in sys.argv:
        it._exp, it._log = glibc_hook("exp", 1), glibc_hook("log", 1)
    if "--mutant" in sys.argv:
        m = sys.argv[sys.argv.index("--mutant") + 1]
        if m == "c4les":
            it._B4W = float(np.nextafter(it._B4W, np.inf))
        elif m == "zbnd_cross":
            it.zbnd_val = lambda v1, v2, d1, d2: (v1 * d1 + v2 * d2) / (d1 + d2)
        else:
            raise ValueError(f"unknown mutant {m}")
    d = np.load(bank / "pure.npz")
    got = {"zbnd_val": jax.jit(it.zbnd_val)(d["in_val1"], d["in_val2"], d["in_dep1"], d["in_dep2"]),
           "zexner": jax.jit(it.zexner)(d["in_pres"]),
           "zpsat_w": jax.jit(it.zpsat_w)(d["in_temp"])}
    bad = [k for k, v in got.items() if np.asarray(v).dtype != np.float64 or np.shape(v) != d[f"out_{k}"].shape
           or np.asarray(v).tobytes() != d[f"out_{k}"].tobytes()]
    for k, v in got.items():
        if np.shape(v) != d[f"out_{k}"].shape:
            print(f"{k}: shape {np.shape(v)} != oracle {d[f'out_{k}'].shape}")
            continue
        print(f"{k}: max |port - oracle| = {np.max(np.abs(np.asarray(v) - d[f'out_{k}'])):.3e}")
    print("RESULT pure: " + ("BITWISE_EQUAL" if not bad else f"DIFFER {bad}"))
    sys.exit(10 if bad else 0)


if __name__ == "__main__":
    main()
